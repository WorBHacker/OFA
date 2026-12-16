//! `ofa run`, `ofa inspect`, `ofa tokenize`: loading a model and generating text.

use crate::cpu::{CpuEngine, argmax};
use crate::gguf::{Gguf, TensorType};
use crate::gpu::{Gpu, Res};
use crate::model::{self, Config};
use crate::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

pub struct RunOptions {
    pub model: PathBuf,
    pub prompt: String,
    /// Feed the prompt as written, without the chat wrapping.
    pub raw: bool,
    pub cpu: bool,
    pub device: Option<usize>,
    pub max_tokens: usize,
    pub ctx: usize,
    /// Print the token ids instead of streaming text only.
    pub show_ids: bool,
    /// Run the processor reference alongside the GPU and compare every step.
    pub verify: bool,
    pub validate: bool,
    /// Target size of one weights segment in megabytes; None for the default. A testing knob:
    /// a small value spreads even a small model over many segments.
    pub segment_mb: Option<usize>,
    /// Measure and print where the GPU's time per token goes.
    pub profile: bool,
    /// Print this many most likely tokens with their probabilities at every step (0 = off).
    pub top: usize,
}

/// The ChatML wrapping the Qwen instruct models were trained with.
pub fn chat_prompt(user: &str) -> String {
    format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )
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
struct Stream {
    pending: Vec<u8>,
}

impl Stream {
    fn push(&mut self, bytes: &[u8]) {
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

pub fn run(opts: &RunOptions) -> Res<()> {
    let started = Instant::now();
    let gguf = Gguf::open(&opts.model)?;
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
    let n_ctx = opts.ctx.min(cfg.n_ctx_train);
    if prompt.len() + 1 > n_ctx {
        return Err(format!("the prompt has {} tokens, the context holds {n_ctx}", prompt.len()));
    }
    let mut stop: Vec<u32> = tokenizer.eos.into_iter().collect();
    stop.extend(["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tokenizer.id_of(t)));

    let mut reference = weights.as_ref().map(|w| CpuEngine::new(&cfg, w, n_ctx));
    let mut gpu_engine = if opts.cpu {
        None
    } else {
        let gpu = Gpu::new(opts.validate)?;
        let devices = gpu.devices()?;
        let index = match opts.device {
            Some(index) => index,
            None => devices.iter().position(|d| d.usable()).ok_or("no usable Vulkan device")?,
        };
        let info = devices.get(index).ok_or_else(|| format!("there is no device {index}"))?;
        eprintln!("device: [{index}] {} ({})", info.name, info.vendor());
        let segment = opts.segment_mb.map_or(crate::engine::SEGMENT_BYTES, |mb| (mb as u64) << 20);
        let load_started = Instant::now();
        let mut engine = crate::engine::GpuEngine::new(gpu, info, &gguf, &cfg, n_ctx, segment)?;
        eprintln!("weights on the device in {:.1} s", load_started.elapsed().as_secs_f64());
        let tune_started = Instant::now();
        let tuned = engine.tune_gemv()?;
        eprintln!(
            "matrix kernel tuned for this card in {:.2} s ({} matrix shapes)",
            tune_started.elapsed().as_secs_f64(),
            tuned.len()
        );
        if opts.profile {
            for t in &tuned {
                eprintln!(
                    "  {:<5} {:>7} x {:<6} {:>2} threads per row  {:>8.4} ms   (first guess {:>2}: {:>8.4} ms)",
                    t.format.name(),
                    t.rows,
                    t.cols,
                    t.threads,
                    t.ms,
                    t.guess,
                    t.guess_ms
                );
            }
        }
        Some(engine)
    };
    if opts.cpu {
        eprintln!("device: processor (reference implementation)");
    }

    let mut worst_gap = 0f32;
    let mut disagreements = 0usize;
    let mut step = |token: u32, want_logits: bool| -> Res<Option<Vec<f32>>> {
        let expected = match reference.as_mut() {
            Some(cpu) => cpu.step(token, want_logits)?,
            None => None,
        };
        let Some(gpu) = gpu_engine.as_mut() else {
            return Ok(expected);
        };
        let got = gpu.step(token, want_logits)?;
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
    let mut logits = None;
    for (i, token) in prompt.iter().enumerate() {
        logits = step(*token, i + 1 == prompt.len())?;
    }
    let prompt_time = prompt_started.elapsed();

    let mut stream = Stream { pending: Vec::new() };
    let mut produced: Vec<u32> = Vec::new();
    let generation_started = Instant::now();
    let mut stopped_by = "the token limit";
    while produced.len() < opts.max_tokens {
        let scores = logits.as_ref().ok_or("the engine returned no scores")?;
        if opts.top > 0 {
            eprintln!("step {}: {}", produced.len(), top_tokens(scores, opts.top, &tokenizer));
        }
        let next = argmax(scores);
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
        logits = step(next, true)?;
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
    if opts.profile {
        if let Some(engine) = gpu_engine.as_mut() {
            let report = engine.profile(25)?;
            let sum: f64 = report.stages.iter().map(|(_, ms)| ms).sum();
            eprintln!(
                "time of one token at position {}, each stage measured alone (median of 25; \
                 {:.0} microseconds of submission cost removed):",
                report.position, report.empty_us
            );
            for (label, ms) in &report.stages {
                eprintln!("  {:<42} {:>8.3} ms {:>5.1}%", label, ms, ms / sum.max(1e-12) * 100.0);
            }
            eprintln!("  {:<42} {:>8.3} ms", "sum of the stages", sum);
            eprintln!("  {:<42} {:>8.3} ms", "whole token in one submission", report.token_ms);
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
