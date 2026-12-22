//! OFA (One For All): a GPU inference runtime on Vulkan Compute.
//!
//! One code path for every vendor's card: what a device gets is decided by what it reports,
//! not by its name.

mod bench;
mod chat;
mod check;
mod cpu;
mod ctrl_c;
mod engine;
mod gguf;
mod gpu;
mod half;
mod model;
mod pack;
mod probe;
mod quant;
mod report;
mod run;
mod sample;
mod tokenizer;

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

const USAGE: &str = "\
usage: ofa <command> [arguments] [options]

commands:
  probe                      list the Vulkan devices, their kernel tier and memory budget
  bench                      run and verify the matrix multiply kernels on every device
  check                      verify the unpacking of every weight format on every device
  inspect <model.gguf>       show what is inside a model file
  tokenize <model.gguf> <text>   print the token ids of a text
  run <model.gguf> --prompt <text>   generate text
  chat <model.gguf>          talk to the model, which remembers the conversation: every line is
                             a message, /new starts over, /exit leaves, Ctrl+C stops an answer
  report [model.gguf]        run probe, check, bench and, with a model, a check of the whole
                             model and its speed, and write all of it to one text file
                             (ofa-report-<date>-<time>.txt) to send back from a new card

options:
  --device <index>     use this device (index as printed by probe)
  --validate           turn on the Vulkan validation layer (needs the Vulkan SDK)
  --prompt <text>      the user's message (run)
  --raw                feed the prompt as written, without the chat wrapping (run)
  --max-tokens <n>     stop after this many generated tokens, default 128 (run); the same for
                       every answer, by default as long as the model likes (chat)
  --ctx <n>            context size in tokens, default 2048; a chat has to fit in it (run, chat)
  --temp <t>           draw every token at random by its probability, at this temperature: 1
                       leaves the probabilities as they are, less favours the likely tokens,
                       more the unlikely ones; 0 takes the likeliest token every time, and so do
                       run and chat with none of these five options (run, chat)
  --top-k <n>          draw from the n likeliest tokens only (run, chat)
  --top-p <p>          draw from the fewest likeliest tokens whose probabilities add up to p,
                       from 0 to 1 (run, chat)
  --min-p <p>          draw from the tokens at least p times as probable as the likeliest one,
                       from 0 to 1 (run, chat)
  --seed <n>           start the random numbers here, to get the same answer again; add --exact
                       for that, since the kernels that round are chosen by timing and may
                       differ from run to run. Any of these four without --temp means a
                       temperature of 1 (run, chat)
  --batch <n>          prompt tokens that go through the layers together, default 256;
                       1 feeds the prompt one token at a time (run, chat)
  --tune               search for the fastest batch kernel on this card before the prompt,
                       instead of the quick choice between a few; done unasked for prompts of
                       4096 tokens and more, where it pays (run, chat)
  --batch-kernel <t>x<r>  use this batch kernel for every matrix: t tokens (4, 8, 16, 32) by
                       r rows (1, 2, 4) per thread, e.g. 16x2; the same with the inputs rounded
                       to 8-bit integers, e.g. 16x2i8; or a tile of matrix blocks, 32 or 64
                       tokens by 64 or 128 rows, e.g. 64x128; for testing (run, chat)
  --exact              multiply the prompt in 32-bit floats only: no matrix blocks, which round
                       to 16-bit floats on the way in, and no 8-bit kernel, which rounds the
                       inputs to 8-bit integers; both are several times faster (run, chat)
  --cpu                run on the processor reference instead of a GPU (run)
  --verify             run the processor reference alongside the GPU and compare every step (run)
  --ids                print token ids (run)
  --top <n>            print the n most likely tokens with probabilities at every step (run)
  --profile            print where the GPU's time goes, for a token and for a batch of the prompt (run)
  --segment-mb <n>     target size of one weights buffer, default 1024; small values are for testing (run, chat)
";

struct Args {
    positional: Vec<String>,
    flags: Vec<String>,
    values: Vec<(String, String)>,
}

fn parse(args: Vec<String>) -> Result<Args, String> {
    const WITH_VALUE: [&str; 13] = [
        "--device",
        "--prompt",
        "--max-tokens",
        "--ctx",
        "--temp",
        "--top-k",
        "--top-p",
        "--min-p",
        "--seed",
        "--top",
        "--segment-mb",
        "--batch",
        "--batch-kernel",
    ];
    const SWITCHES: [&str; 8] = ["--validate", "--raw", "--cpu", "--verify", "--ids", "--profile", "--tune", "--exact"];
    let mut parsed = Args { positional: Vec::new(), flags: Vec::new(), values: Vec::new() };
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if WITH_VALUE.contains(&arg.as_str()) {
            let value = iter.next().ok_or_else(|| format!("{arg} needs a value"))?;
            parsed.values.push((arg, value));
        } else if SWITCHES.contains(&arg.as_str()) {
            parsed.flags.push(arg);
        } else if arg.starts_with("--") {
            return Err(format!("unknown option {arg}"));
        } else {
            parsed.positional.push(arg);
        }
    }
    Ok(parsed)
}

impl Args {
    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }
    fn value(&self, name: &str) -> Option<&str> {
        self.values.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    fn number(&self, name: &str) -> Result<Option<usize>, String> {
        self.parsed(name, "a whole number")
    }
    fn fraction(&self, name: &str) -> Result<Option<f32>, String> {
        self.parsed(name, "a number such as 0.7")
    }
    fn parsed<T: FromStr>(&self, name: &str, needed: &str) -> Result<Option<T>, String> {
        match self.value(name) {
            Some(text) => text.parse().map(Some).map_err(|_| format!("{name} needs {needed}, got \"{text}\"")),
            None => Ok(None),
        }
    }
}

/// A text argument; "@path" means "the contents of that file" (handy for text with line breaks).
fn text_argument(arg: &str) -> Result<String, String> {
    match arg.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}")),
        None => Ok(arg.to_string()),
    }
}

fn model(args: &Args) -> Result<PathBuf, String> {
    args.positional.get(1).map(PathBuf::from).ok_or_else(|| "a model file is needed".to_string())
}

/// What the options say about the model, the card and how to use it.
fn setup(args: &Args) -> Result<run::Setup, String> {
    Ok(run::Setup {
        model: model(args)?,
        device: args.number("--device")?,
        ctx: args.number("--ctx")?.unwrap_or(2048),
        validate: args.flag("--validate"),
        segment_mb: args.number("--segment-mb")?,
        profile: args.flag("--profile"),
        batch: args.number("--batch")?,
        batch_kernel: match args.value("--batch-kernel") {
            Some(text) => Some(engine::Variant::parse(text).ok_or_else(|| {
                format!("--batch-kernel needs <tokens>x<rows>, perhaps with i8 at the end, got \"{text}\"")
            })?),
            None => None,
        },
        tune: args.flag("--tune"),
        exact: args.flag("--exact"),
    })
}

/// What the options say about picking tokens: the likeliest one every time, unless one of them
/// asks for a random choice.
fn sampling(args: &Args) -> Result<sample::Sampling, String> {
    let (top_k, top_p, min_p) = (args.number("--top-k")?, args.fraction("--top-p")?, args.fraction("--min-p")?);
    let seed = args.parsed("--seed", "a whole number")?;
    let random = top_k.is_some() || top_p.is_some() || min_p.is_some() || seed.is_some();
    Ok(sample::Sampling {
        temp: args.fraction("--temp")?.unwrap_or(if random { 1.0 } else { 0.0 }),
        top_k: top_k.unwrap_or(0),
        top_p: top_p.unwrap_or(1.0),
        min_p: min_p.unwrap_or(0.0),
        seed,
    })
}

fn dispatch(args: &Args) -> Result<(), String> {
    let command = args.positional.first().map(String::as_str);
    match command {
        Some("probe") => probe::run(&gpu::Gpu::new(args.flag("--validate"))?),
        Some("bench") => bench::run(&gpu::Gpu::new(args.flag("--validate"))?, args.number("--device")?),
        Some("check") => check::run(&gpu::Gpu::new(args.flag("--validate"))?, args.number("--device")?),
        Some("report") => report::run(&report::ReportOptions {
            model: args.positional.get(1).map(PathBuf::from),
            device: args.number("--device")?,
        }),
        Some("inspect") => run::inspect(&model(args)?),
        Some("tokenize") => {
            let text = text_argument(args.positional.get(2).ok_or("a text is needed")?)?;
            run::tokenize(&model(args)?, &text)
        }
        Some("run") => run::run(&run::RunOptions {
            setup: setup(args)?,
            prompt: text_argument(args.value("--prompt").ok_or("--prompt is needed")?)?,
            raw: args.flag("--raw"),
            cpu: args.flag("--cpu"),
            max_tokens: args.number("--max-tokens")?.unwrap_or(128),
            sampling: sampling(args)?,
            show_ids: args.flag("--ids"),
            verify: args.flag("--verify"),
            top: args.number("--top")?.unwrap_or(0),
        }),
        Some("chat") => {
            // an option that would change nothing here is better refused than believed
            let for_run = ["--prompt", "--raw", "--cpu", "--verify", "--ids", "--top", "--profile"];
            if let Some(name) = for_run.iter().find(|name| args.flag(name) || args.value(name).is_some()) {
                return Err(format!("{name} is an option of ofa run, not of ofa chat"));
            }
            chat::chat(&chat::ChatOptions {
                setup: setup(args)?,
                max_tokens: args.number("--max-tokens")?.unwrap_or(usize::MAX),
                sampling: sampling(args)?,
            })
        }
        Some(other) => Err(format!("unknown command {other}\n\n{USAGE}")),
        None => {
            print!("{USAGE}");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.iter().any(|a| a == "-h" || a == "--help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match parse(raw).and_then(|args| dispatch(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
