//! A model as OFA sees it: its shape (Config) and its weights unpacked to 32-bit floats.
//!
//! Supported so far: the qwen2 architecture (a standard pre-norm decoder: RMSNorm, grouped
//! attention with rotary positions, SwiGLU feed-forward). The weights here are the reference
//! copy on the processor; the GPU engine builds its own buffers from them.

use crate::gguf::Gguf;
use crate::gpu::Res;
use crate::quant::dequantize;

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_base: f32,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
}

impl Config {
    /// Width of the keys (and of the values) one position stores per layer.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

/// Row-major matrix: `rows` outputs, `cols` inputs.
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Mat,
    pub bq: Option<Vec<f32>>,
    pub wk: Mat,
    pub bk: Option<Vec<f32>>,
    pub wv: Mat,
    pub bv: Option<Vec<f32>>,
    pub wo: Mat,
    pub bo: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Mat,
    pub w_up: Mat,
    pub w_down: Mat,
}

pub struct Weights {
    pub tok_embd: Mat,
    pub layers: Vec<Layer>,
    pub out_norm: Vec<f32>,
    /// None when the output matrix is the token embedding matrix (tied weights).
    pub output: Option<Mat>,
}

impl Weights {
    pub fn output(&self) -> &Mat {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }
}

fn vector(gguf: &Gguf, name: &str, len: usize) -> Res<Vec<f32>> {
    let info = gguf.tensor(name).ok_or_else(|| format!("the model file has no tensor {name}"))?;
    if info.elements != len as u64 {
        return Err(format!("tensor {name} has {} elements, expected {len}", info.elements));
    }
    dequantize(info.ty, &gguf.read(info)?, len)
}

fn optional_vector(gguf: &Gguf, name: &str, len: usize) -> Res<Option<Vec<f32>>> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    vector(gguf, name, len).map(Some)
}

fn matrix(gguf: &Gguf, name: &str, rows: usize, cols: usize) -> Res<Mat> {
    let info = gguf.tensor(name).ok_or_else(|| format!("the model file has no tensor {name}"))?;
    if info.dims != [cols as u64, rows as u64] {
        return Err(format!("tensor {name} has shape {:?}, expected [{cols}, {rows}]", info.dims));
    }
    Ok(Mat { rows, cols, data: dequantize(info.ty, &gguf.read(info)?, rows * cols)? })
}

pub fn config(gguf: &Gguf) -> Res<Config> {
    let arch = gguf.text("general.architecture")?.to_string();
    if arch != "qwen2" {
        return Err(format!("architecture \"{arch}\" is not supported yet (only qwen2)"));
    }
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let n_embd = gguf.uint(&key("embedding_length"))? as usize;
    let n_head = gguf.uint(&key("attention.head_count"))? as usize;
    let n_head_kv = gguf.uint(&key("attention.head_count_kv")).unwrap_or(n_head as u64) as usize;
    if n_head == 0 || n_head_kv == 0 || n_embd % n_head != 0 || n_head % n_head_kv != 0 {
        return Err("the attention head counts in the model file do not fit together".into());
    }
    let head_dim = n_embd / n_head;
    if head_dim % 2 != 0 {
        return Err("the attention head size must be even".into());
    }
    let n_vocab = gguf
        .meta
        .get("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .ok_or("the model file has no vocabulary")?;
    let config = Config {
        name: gguf.text("general.name").unwrap_or("unnamed").to_string(),
        n_layer: gguf.uint(&key("block_count"))? as usize,
        n_embd,
        n_ff: gguf.uint(&key("feed_forward_length"))? as usize,
        n_head,
        n_head_kv,
        head_dim,
        norm_eps: gguf.float(&key("attention.layer_norm_rms_epsilon"))? as f32,
        rope_base: gguf.float(&key("rope.freq_base")).unwrap_or(10000.0) as f32,
        n_ctx_train: gguf.uint(&key("context_length"))? as usize,
        n_vocab,
        arch,
    };
    if config.n_layer == 0 || config.n_layer > 1024 || config.n_embd > 1 << 16 || config.n_ff > 1 << 20 {
        return Err("the model dimensions in the file are out of range".into());
    }
    Ok(config)
}

pub fn load(gguf: &Gguf, cfg: &Config) -> Res<Weights> {
    let (e, ff, kv) = (cfg.n_embd, cfg.n_ff, cfg.kv_dim());
    let tok_embd = matrix(gguf, "token_embd.weight", cfg.n_vocab, e)?;
    let mut layers = Vec::with_capacity(cfg.n_layer);
    for i in 0..cfg.n_layer {
        let name = |part: &str| format!("blk.{i}.{part}");
        layers.push(Layer {
            attn_norm: vector(gguf, &name("attn_norm.weight"), e)?,
            wq: matrix(gguf, &name("attn_q.weight"), e, e)?,
            bq: optional_vector(gguf, &name("attn_q.bias"), e)?,
            wk: matrix(gguf, &name("attn_k.weight"), kv, e)?,
            bk: optional_vector(gguf, &name("attn_k.bias"), kv)?,
            wv: matrix(gguf, &name("attn_v.weight"), kv, e)?,
            bv: optional_vector(gguf, &name("attn_v.bias"), kv)?,
            wo: matrix(gguf, &name("attn_output.weight"), e, e)?,
            bo: optional_vector(gguf, &name("attn_output.bias"), e)?,
            ffn_norm: vector(gguf, &name("ffn_norm.weight"), e)?,
            w_gate: matrix(gguf, &name("ffn_gate.weight"), ff, e)?,
            w_up: matrix(gguf, &name("ffn_up.weight"), ff, e)?,
            w_down: matrix(gguf, &name("ffn_down.weight"), e, ff)?,
        });
    }
    let output = if gguf.tensor("output.weight").is_some() {
        Some(matrix(gguf, "output.weight", cfg.n_vocab, e)?)
    } else {
        None
    };
    if gguf.tensor("output.bias").is_some() {
        return Err("an output bias is not supported yet".into());
    }
    Ok(Weights { tok_embd, layers, out_norm: vector(gguf, "output_norm.weight", e)?, output })
}

/// Rounds every matrix to the nearest 16-bit float value, in place. After this the processor
/// reference computes with exactly the numbers the GPU holds in its 16-bit weights buffer.
pub fn round_to_half(w: &mut Weights) {
    use crate::half::{f16_to_f32, f32_to_f16};
    let round = |mat: &mut Mat| {
        for value in mat.data.iter_mut() {
            *value = f16_to_f32(f32_to_f16(*value));
        }
    };
    round(&mut w.tok_embd);
    if let Some(output) = w.output.as_mut() {
        round(output);
    }
    for layer in w.layers.iter_mut() {
        for mat in [
            &mut layer.wq,
            &mut layer.wk,
            &mut layer.wv,
            &mut layer.wo,
            &mut layer.w_gate,
            &mut layer.w_up,
            &mut layer.w_down,
        ] {
            round(mat);
        }
    }
}
