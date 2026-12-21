//! OFA (One For All): a GPU inference runtime on Vulkan Compute.
//!
//! One code path for every vendor's card: what a device gets is decided by what it reports,
//! not by its name.

mod bench;
mod check;
mod cpu;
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
mod tokenizer;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: ofa <command> [arguments] [options]

commands:
  probe                      list the Vulkan devices, their kernel tier and memory budget
  bench                      run and verify the matrix multiply kernels on every device
  check                      verify the unpacking of every weight format on every device
  inspect <model.gguf>       show what is inside a model file
  tokenize <model.gguf> <text>   print the token ids of a text
  run <model.gguf> --prompt <text>   generate text
  report [model.gguf]        run probe, check, bench and, with a model, a check of the whole
                             model and its speed, and write all of it to one text file
                             (ofa-report-<date>-<time>.txt) to send back from a new card

options:
  --device <index>     use this device (index as printed by probe)
  --validate           turn on the Vulkan validation layer (needs the Vulkan SDK)
  --prompt <text>      the user's message (run)
  --raw                feed the prompt as written, without the chat wrapping (run)
  --max-tokens <n>     stop after this many generated tokens, default 128 (run)
  --ctx <n>            context size in tokens, default 2048 (run)
  --batch <n>          prompt tokens that go through the layers together, default 256;
                       1 feeds the prompt one token at a time (run)
  --tune               search for the fastest batch kernel on this card before the prompt,
                       instead of the quick choice between two; done unasked for prompts of
                       4096 tokens and more, where it pays (run)
  --batch-kernel <t>x<r>  use this batch kernel for every matrix: t tokens (4, 8, 16, 32) by
                       r rows (1, 2, 4) per thread, e.g. 16x2; the same with the inputs rounded
                       to 8-bit integers, e.g. 16x2i8; or a tile of matrix blocks, 32 or 64
                       tokens by 64 or 128 rows, e.g. 64x128; for testing (run)
  --exact              multiply the prompt in 32-bit floats only: no matrix blocks, which round
                       to 16-bit floats on the way in, and no 8-bit kernel, which rounds the
                       inputs to 8-bit integers; both are several times faster (run)
  --cpu                run on the processor reference instead of a GPU (run)
  --verify             run the processor reference alongside the GPU and compare every step (run)
  --ids                print token ids (run)
  --top <n>            print the n most likely tokens with probabilities at every step (run)
  --profile            print where the GPU's time goes, for a token and for a batch of the prompt (run)
  --segment-mb <n>     target size of one weights buffer, default 1024; small values are for testing (run)
";

struct Args {
    positional: Vec<String>,
    flags: Vec<String>,
    values: Vec<(String, String)>,
}

fn parse(args: Vec<String>) -> Result<Args, String> {
    const WITH_VALUE: [&str; 8] =
        ["--device", "--prompt", "--max-tokens", "--ctx", "--top", "--segment-mb", "--batch", "--batch-kernel"];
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
        match self.value(name) {
            Some(text) => text.parse().map(Some).map_err(|_| format!("{name} needs a whole number, got \"{text}\"")),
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

fn dispatch(args: &Args) -> Result<(), String> {
    let command = args.positional.first().map(String::as_str);
    let model = || args.positional.get(1).map(PathBuf::from).ok_or_else(|| "a model file is needed".to_string());
    match command {
        Some("probe") => probe::run(&gpu::Gpu::new(args.flag("--validate"))?),
        Some("bench") => bench::run(&gpu::Gpu::new(args.flag("--validate"))?, args.number("--device")?),
        Some("check") => check::run(&gpu::Gpu::new(args.flag("--validate"))?, args.number("--device")?),
        Some("report") => report::run(&report::ReportOptions {
            model: args.positional.get(1).map(PathBuf::from),
            device: args.number("--device")?,
        }),
        Some("inspect") => run::inspect(&model()?),
        Some("tokenize") => {
            let text = text_argument(args.positional.get(2).ok_or("a text is needed")?)?;
            run::tokenize(&model()?, &text)
        }
        Some("run") => run::run(&run::RunOptions {
            model: model()?,
            prompt: text_argument(args.value("--prompt").ok_or("--prompt is needed")?)?,
            raw: args.flag("--raw"),
            cpu: args.flag("--cpu"),
            device: args.number("--device")?,
            max_tokens: args.number("--max-tokens")?.unwrap_or(128),
            ctx: args.number("--ctx")?.unwrap_or(2048),
            show_ids: args.flag("--ids"),
            verify: args.flag("--verify"),
            validate: args.flag("--validate"),
            top: args.number("--top")?.unwrap_or(0),
            segment_mb: args.number("--segment-mb")?,
            profile: args.flag("--profile"),
            batch: args.number("--batch")?,
            tune: args.flag("--tune"),
            exact: args.flag("--exact"),
            batch_kernel: match args.value("--batch-kernel") {
                Some(text) => Some(engine::Variant::parse(text).ok_or_else(|| {
                    format!("--batch-kernel needs <tokens>x<rows>, perhaps with i8 at the end, got \"{text}\"")
                })?),
                None => None,
            },
        }),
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
