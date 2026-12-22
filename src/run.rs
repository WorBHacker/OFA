//! `ofa run`, `ofa inspect`, `ofa tokenize`: loading a model and generating text.

use crate::cpu::{CpuEngine, argmax};
use crate::engine::GpuEngine;
use crate::gguf::{Gguf, TensorType};
use crate::gpu::{Gpu, Res};
use crate::model::{self, Config};
use crate::sample::{Sampler, Sampling};
use crate::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// The model, the card and how to use it: what `ofa run` and `ofa chat` both ask.
pub struct Setup {
    pub model: PathBuf,
    pub device: Option<usize>,
    pub ctx: usize,
    pub validate: bool,
    /// Target size of one weights segment in megabytes; None for the default. A testing knob:
    /// a small value spreads even a small model over many segments.
    pub segment_mb: Option<usize>,
    /// Measure and print where the GPU's time per token goes.
    pub profile: bool,
    /// The most prompt tokens to put through the layers together; None for the default,
    /// 1 to feed the prompt one token at a time.
    pub batch: Option<usize>,
    /// The batch kernel variant to use for every matrix; None for the engine's own choice.
    /// A testing knob.
    pub batch_kernel: Option<crate::engine::Variant>,
    /// Measure the batch kernel for this card before the prompt, however short the prompt is.
    pub tune: bool,
    /// Multiply the prompt in 32-bit floats only, without the card's matrix blocks and without
    /// rounding the inputs to 8 bits.
    pub exact: bool,
}

pub struct RunOptions {
    pub setup: Setup,
    pub prompt: String,
    /// Feed the prompt as written, without the chat wrapping.
    pub raw: bool,
    pub cpu: bool,
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// Print the token ids instead of streaming text only.
    pub show_ids: bool,
    /// Run the processor reference alongside the GPU and compare every step.
    pub verify: bool,
    /// Print this many most likely tokens with their probabilities at every step (0 = off).
    pub top: usize,
}

// The ChatML wrapping the Qwen instruct models were trained with, in the pieces a conversation
// is put together from.

/// What a conversation starts with.
pub const CHAT_START: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
/// What comes after an answer, before the next message.
pub const CHAT_ANSWER_END: &str = "<|im_end|>\n";

/// A user's message, up to where the model's answer begins.
pub fn chat_message(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

/// A conversation of a single message.
pub fn chat_prompt(user: &str) -> String {
    format!("{CHAT_START}{}", chat_message(user))
}

/// The tokens a model ends its answer with.
pub fn stop_tokens(tokenizer: &Tokenizer) -> Vec<u32> {
    let mut stop: Vec<u32> = tokenizer.eos.into_iter().collect();
    stop.extend(["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tokenizer.id_of(t)));
    stop
}

pub fn describe(cfg: &Config) -> String {
    format!(
        "{} ({}): {} layers, width {}, {} heads ({} stored), feed-forward {}, vocabulary {}",
        cfg.name, cfg.arch, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.n_ff, cfg.n_vocab
    )
}

pub fn inspect(path: &PathBuf) -> Res<()> {
    let gguf = Gguf::open(path)?;
    println!("{}: GGUF v{}, {} tensors, {} metadata entries", path.display(), gguf.version, gguf.tensors.len(), gguf.meta.len());
    for (key, value) in &gguf.meta {
        let shown = match value {
            crate::gguf::Value::Array(items) => format!("[{} items]", items.len()),
            crate::gguf::Value::Str(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                if text.chars().count() > 70 { format!("{}...", text.chars().take(70).collect::<String>()) } else { text.into_owned() }
            }
            crate::gguf::Value::Uint(v) => v.to_string(),
            crate::gguf::Value::Int(v) => v.to_string(),
            crate::gguf::Value::Float(v) => v.to_string(),
            crate::gguf::Value::Bool(v) => v.to_string(),
        };
        println!("  {key} = {}", shown.replace('\n', "\\n"));
    }
    let mut by_type: BTreeMap<TensorType, (usize, u64, u64)> = BTreeMap::new();
    for t in &gguf.tensors {
        let entry = by_type.entry(t.ty).or_default();
        entry.0 += 1;
        entry.1 += t.elements;
        entry.2 += t.bytes;
    }
    println!("tensors by type:");
    for (ty, (count, elements, bytes)) in &by_type {
        println!(
            "  {:<6} {:>4} tensors {:>12} values {:>8.1} MB  ({:.2} bits per value)",
            ty.name(),
            count,
            elements,
            *bytes as f64 / 1e6,
            *bytes as f64 * 8.0 / *elements as f64
        );
    }
    match model::config(&gguf) {
        Ok(cfg) => println!("OFA can run it: {}", describe(&cfg)),
        Err(e) => println!("OFA cannot run it yet: {e}"),
    }
    Ok(())
}

pub fn tokenize(path: &PathBuf, text: &str) -> Res<()> {
    let gguf = Gguf::open(path)?;
    let tokenizer = Tokenizer::load(&gguf)?;
    let ids = tokenizer.encode(text);
    println!("{}", ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

/// The `count` most likely next tokens with their probabilities, for comparing engines by numbers.
fn top_tokens(logits: &[f32], count: usize, tokenizer: &Tokenizer) -> String {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let total: f64 = logits.iter().map(|l| ((*l - max) as f64).exp()).sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    order
        .iter()
        .take(count)
        .map(|&id| {
            let p = ((logits[id] - max) as f64).exp() / total;
            format!("{:?} {:.4}", String::from_utf8_lossy(&tokenizer.bytes_of(id as u32)), p)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Prints text as soon as whole characters are available: one character can span several tokens.
#[derive(Default)]
pub struct Stream {
    pending: Vec<u8>,
}

impl Stream {
    pub fn push(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(text) => text.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(), // an unfinished character at the end
            Err(_) => self.pending.len(),                         // broken bytes: print them as replacement marks
        };
        if valid > 0 {
            print!("{}", String::from_utf8_lossy(&self.pending[..valid]));
            let _ = std::io::stdout().flush();
            self.pending.drain(..valid);
        }
    }
}

/// Puts the model on the card and finds the kernels that suit the card best. The batch kernels
/// are looked for as thoroughly as a prompt of `prompt_tokens` is worth, and here or never: the
/// search writes into the context, so it has to come before the first token.
pub fn open_engine(setup: &Setup, gguf: &Gguf, cfg: &Config, n_ctx: usize, prompt_tokens: usize) -> Res<GpuEngine> {
    let gpu = Gpu::new(setup.validate)?;
    let devices = gpu.devices()?;
    let index = match setup.device {
        Some(index) => index,
        None => devices.iter().position(|d| d.usable()).ok_or("no usable Vulkan device")?,
    };
    let info = devices.get(index).ok_or_else(|| format!("there is no device {index}"))?;
    eprintln!("device: [{index}] {} ({})", info.name, info.vendor());
    let mut engine_opts = crate::engine::EngineOptions::default();
    if let Some(mb) = setup.segment_mb {
        engine_opts.segment_bytes = (mb as u64) << 20;
    }
    if let Some(batch) = setup.batch {
        engine_opts.batch = batch;
    }
    engine_opts.gemm_variant = setup.batch_kernel;
    engine_opts.exact = setup.exact;
    let load_started = Instant::now();
    let mut engine = GpuEngine::new(gpu, info, gguf, cfg, n_ctx, engine_opts)?;
    eprintln!("weights on the device in {:.1} s", load_started.elapsed().as_secs_f64());
    let tune_started = Instant::now();
    let tuned = engine.tune_gemv()?;
    eprintln!(
        "matrix kernel tuned for this card in {:.2} s ({} matrix shapes)",
        tune_started.elapsed().as_secs_f64(),
        tuned.len()
    );
    if setup.profile {
        for t in &tuned {
            eprintln!(
                "  {:<5} {:>7} x {:<6} {} row(s) at once, {:>2} threads each  {:>8.4} ms   (first guess, 1 row and {:>2} threads: {:>8.4} ms)",
                t.format.name(),
                t.rows,
                t.cols,
                t.at_once,
                t.threads,
                t.ms,
                t.guess,
                t.guess_ms
            );
            if let Some((threads, at_once, ms)) = t.pair {
                eprintln!(
                    "        gate and up together: {} row(s) of each at once, {:>2} threads each  {:>8.4} ms for both   ({})",
                    at_once,
                    threads,
                    ms,
                    if ms <= 2.0 * t.ms { "used" } else { "not used: apart is faster" }
                );
            }
        }
    }
    let thorough = setup.tune || prompt_tokens >= crate::engine::TUNE_WORTH_TOKENS;
    if engine.batch() > 0 && (thorough || prompt_tokens >= crate::engine::TUNE_QUICK_TOKENS) {
        let tune_started = Instant::now();
        let tuning = engine.tune_gemm(thorough)?;
        let tuned = &tuning.shapes;
        if !tuned.is_empty() {
            eprintln!(
                "batch kernel {} for this card in {:.2} s ({} matrix shapes, batches of {})",
                if thorough { "tuned" } else { "chosen" },
                tune_started.elapsed().as_secs_f64(),
                tuned.len(),
                engine.batch()
            );
        }
        if setup.profile {
            for t in tuned {
                let tried: Vec<String> = t.tried.iter().map(|(v, ms)| format!("{} {ms:.3}", v.name())).collect();
                let pieces: Vec<String> = t.tried_pieces.iter().map(|(p, ms)| format!("{p}: {ms:.3}")).collect();
                let pieces = if pieces.is_empty() { String::new() } else { format!("; pieces {}", pieces.join(", ")) };
                let v = t.variant;
                let kernel = match v.kind {
                    crate::engine::Kind::Blocks => format!("matrix blocks, tiles of {} tokens x {} rows", v.tokens, v.rows),
                    crate::engine::Kind::Int8 => {
                        format!("{:>2} tokens x {} rows per thread, inputs rounded to 8 bits", v.tokens, v.rows)
                    }
                    crate::engine::Kind::Float => {
                        format!("{:>2} tokens x {} rows per thread, rows in {:>2} piece(s)", v.tokens, v.rows, t.pieces)
                    }
                };
                eprintln!(
                    "  {:<5} {:>7} x {:<6} {kernel}   (ms: {}{pieces})",
                    t.format.name(),
                    t.rows,
                    t.cols,
                    tried.join(", ")
                );
            }
            if let Some(trial) = &tuning.trial {
                eprintln!(
                    "  the first {} layer(s) as a prompt runs them: {:.1} ms with the kernels chosen shape by shape, {:.1} ms with {}; the {} stay",
                    trial.layers,
                    trial.chosen_ms,
                    trial.other_ms,
                    trial.other,
                    if trial.other_ms < trial.chosen_ms { "latter" } else { "former" }
                );
            }
        }
    }
    Ok(engine)
}

pub fn run(opts: &RunOptions) -> Res<()> {
    let mut sampler = Sampler::new(opts.sampling)?;
    let started = Instant::now();
    let gguf = Gguf::open(&opts.setup.model)?;
    let cfg = model::config(&gguf)?;
    let tokenizer = Tokenizer::load(&gguf)?;
    // the unpacked copy of the weights is only for the processor reference
    let weights = if opts.cpu || opts.verify { Some(model::load(&gguf, &cfg)?) } else { None };
    eprintln!("model : {}", describe(&cfg));
    eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());

    let text = if opts.raw { opts.prompt.clone() } else { chat_prompt(&opts.prompt) };
    let prompt = tokenizer.encode(&text);
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }
    let n_ctx = opts.setup.ctx.min(cfg.n_ctx_train);
    if prompt.len() + 1 > n_ctx {
        return Err(format!("the prompt has {} tokens, the context holds {n_ctx}", prompt.len()));
    }
    let stop = stop_tokens(&tokenizer);

    let mut reference = weights.as_ref().map(|w| CpuEngine::new(&cfg, w, n_ctx));
    let mut gpu_engine =
        if opts.cpu { None } else { Some(open_engine(&opts.setup, &gguf, &cfg, n_ctx, prompt.len())?) };
    if opts.cpu {
        eprintln!("device: processor (reference implementation)");
    }
    if let Some(how) = sampler.describe() {
        eprintln!("sampling: {how}");
    }

    let mut worst_gap = 0f32;
    let mut disagreements = 0usize;
    // Feeds tokens and returns the scores for the token after the last one. The GPU takes a
    // prompt in batches; the processor reference always goes one token at a time, so a
    // comparison of the two also checks the batched path against the plain one.
    let mut feed = |tokens: &[u32]| -> Res<Option<Vec<f32>>> {
        let mut expected = None;
        if let Some(cpu) = reference.as_mut() {
            for (i, token) in tokens.iter().enumerate() {
                expected = cpu.step(*token, i + 1 == tokens.len())?;
            }
        }
        let Some(gpu) = gpu_engine.as_mut() else {
            return Ok(expected);
        };
        let got = gpu.feed(tokens, true)?;
        if let (Some(got), Some(expected)) = (&got, &expected) {
            let gap = got.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d > m || d.is_nan() { d } else { m });
            if gap.is_nan() || gap > worst_gap {
                worst_gap = gap;
            }
            if argmax(got) != argmax(expected) {
                disagreements += 1;
            }
        }
        Ok(got)
    };

    // the prompt: only the last token's scores are needed
    let prompt_started = Instant::now();
    let mut logits = feed(&prompt)?;
    let prompt_time = prompt_started.elapsed();

    let mut stream = Stream::default();
    let mut produced: Vec<u32> = Vec::new();
    let generation_started = Instant::now();
    let mut stopped_by = "the token limit";
    while produced.len() < opts.max_tokens {
        let scores = logits.as_ref().ok_or("the engine returned no scores")?;
        if opts.top > 0 {
            eprintln!("step {}: {}", produced.len(), top_tokens(scores, opts.top, &tokenizer));
        }
        let next = sampler.pick(scores);
        if stop.contains(&next) {
            stopped_by = "the model's end-of-turn token";
            break;
        }
        produced.push(next);
        if !opts.show_ids {
            stream.push(&tokenizer.bytes_of(next));
        }
        if prompt.len() + produced.len() >= n_ctx {
            stopped_by = "a full context";
            break;
        }
        logits = feed(&[next])?;
    }
    let generation_time = generation_started.elapsed();
    if opts.show_ids {
        println!("prompt ids   : {}", prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        println!("produced ids : {}", produced.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        println!("produced text: {}", tokenizer.decode(&produced));
    } else {
        println!();
    }
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.1} tokens/s) | generated: {} tokens in {:.2} s ({:.1} tokens/s) | stopped by {stopped_by}",
        prompt.len(),
        prompt_time.as_secs_f64(),
        prompt.len() as f64 / prompt_time.as_secs_f64(),
        produced.len(),
        generation_time.as_secs_f64(),
        produced.len() as f64 / generation_time.as_secs_f64().max(1e-9),
    );
    if opts.setup.profile {
        if let Some(engine) = gpu_engine.as_mut() {
            if let Some(contest) = engine.contest_result() {
                eprintln!(
                    "batch kernels compared on the prompt, {} tokens each: {:.1} ms as chosen shape by shape, {:.1} ms with tiles \
                     of {} wherever tiles were chosen; the {} stay",
                    contest.tokens,
                    contest.chosen_ms,
                    contest.largest_ms,
                    contest.largest.name(),
                    if contest.largest_ms < contest.chosen_ms { "latter" } else { "former" }
                );
            }
            let print = |report: &crate::engine::ProfileReport, repeats: usize| {
                let sum: f64 = report.stages.iter().map(|(_, ms)| ms).sum();
                let what = if report.tokens == 1 {
                    format!("one token at position {}", report.position)
                } else {
                    format!("a batch of {} prompt tokens starting at position {}", report.tokens, report.position)
                };
                eprintln!(
                    "time of {what}, each stage measured alone (median of {repeats}; \
                     {:.0} microseconds of submission cost removed):",
                    report.empty_us
                );
                for (label, ms) in &report.stages {
                    eprintln!("  {:<42} {:>9.3} ms {:>5.1}%", label, ms, ms / sum.max(1e-12) * 100.0);
                }
                eprintln!("  {:<42} {:>9.3} ms", "sum of the stages", sum);
                let rate = report.tokens as f64 / (report.total_ms / 1e3).max(1e-12);
                let whole = match report.submissions {
                    1 => "all of it in one submission".to_string(),
                    count => format!("all of it in {count} submissions"),
                };
                eprintln!("  {:<42} {:>9.3} ms  ({rate:.0} tokens/s)", whole, report.total_ms);
            };
            print(&engine.profile(25)?, 25);
            if let Some(report) = engine.profile_batch(engine.batch(), 7)? {
                print(&report, 7);
            }
        }
    }
    if opts.verify && !opts.cpu {
        eprintln!(
            "verify: largest score difference GPU vs processor {worst_gap:.4}; steps where they picked different tokens: {disagreements}"
        );
        if disagreements > 0 || !worst_gap.is_finite() {
            return Err("the GPU and the processor reference disagree".into());
        }
    }
    Ok(())
}
