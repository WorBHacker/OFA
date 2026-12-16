//! The GPU engine: a model's weights and working state in device buffers, and one command
//! buffer per token that walks through every layer.
//!
//! The weights stay in the compressed format of the model file. They are re-laid out into
//! whole 32-bit words (src/pack.rs) and unpacked by the shader while it multiplies
//! (shaders/formats.glsl); nothing is expanded to floats on the card. Tensors go straight
//! from the file to the card one at a time, so loading needs little system memory.
//!
//! Buffers, bound the same way for every shader:
//!   0 weights - one of several segments holding the matrices (a shader sees one segment at a time)
//!   1 params  - small 32-bit vectors: norm weights, biases, and the rotary sine/cosine table
//!   2 state   - the working vectors of the current token, and its scores for the next token
//!   3 cache   - keys and values of every position seen so far, per layer
//!
//! Memory is planned before anything is allocated: the sizes are added up and compared with
//! what the driver says is free, so a model that does not fit is refused, not half-loaded.

use crate::cpu::rope_sin_cos;
use crate::gguf::{Gguf, TensorType};
use crate::gpu::{Buffer, Device, DeviceInfo, Gpu, Pipeline, Recorder, Res};
use crate::model::Config;
use crate::pack;
use crate::quant::dequantize;

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")) as &'static [u8]
    };
}

/// The matrix-times-vector shader for a weight format.
pub fn gemv_shader(ty: TensorType) -> Option<&'static [u8]> {
    Some(match ty {
        TensorType::F32 => shader!("gemv_f32"),
        TensorType::F16 => shader!("gemv_f16"),
        TensorType::Q4_0 => shader!("gemv_q4_0"),
        TensorType::Q5_0 => shader!("gemv_q5_0"),
        TensorType::Q8_0 => shader!("gemv_q8_0"),
        TensorType::Q4K => shader!("gemv_q4_k"),
        TensorType::Q6K => shader!("gemv_q6_k"),
        TensorType::Q5K | TensorType::Other(_) => return None,
    })
}

/// The row-unpacking shader for a weight format.
pub fn embed_shader(ty: TensorType) -> Option<&'static [u8]> {
    Some(match ty {
        TensorType::F32 => shader!("embed_f32"),
        TensorType::F16 => shader!("embed_f16"),
        TensorType::Q4_0 => shader!("embed_q4_0"),
        TensorType::Q5_0 => shader!("embed_q5_0"),
        TensorType::Q8_0 => shader!("embed_q8_0"),
        TensorType::Q4K => shader!("embed_q4_k"),
        TensorType::Q6K => shader!("embed_q6_k"),
        TensorType::Q5K | TensorType::Other(_) => return None,
    })
}

// flags of gemv.comp
pub const HAS_BIAS: u32 = 1;
pub const ADD_TO_DST: u32 = 2;
pub const DST_IS_CACHE: u32 = 4;

/// Memory kept free on the device beyond the plan, for the driver's own needs.
const RESERVE_BYTES: u64 = 256 << 20;
/// Weights are spread over segments of about this size: a shader can address only a few
/// gigabytes in one buffer, and a large model has more than that.
pub const SEGMENT_BYTES: u64 = 1 << 30;

/// A matrix on the device.
#[derive(Clone, Copy)]
struct MatRef {
    segment: u32,
    /// First word inside the segment.
    word: u32,
    rows: u32,
    /// Blocks per row.
    blocks: u32,
    block_words: u32,
    ty: TensorType,
}

struct LayerRefs {
    attn_norm: u32,
    wq: MatRef,
    bq: Option<u32>,
    wk: MatRef,
    bk: Option<u32>,
    wv: MatRef,
    bv: Option<u32>,
    wo: MatRef,
    bo: Option<u32>,
    ffn_norm: u32,
    w_gate: MatRef,
    w_up: MatRef,
    w_down: MatRef,
}

/// Where each working vector lives in the state buffer (offsets in floats).
struct StateMap {
    x: u32,
    h: u32,
    q: u32,
    mixed: u32,
    gate: u32,
    up: u32,
    scores: u32,
    logits: u32,
    len: u32,
}

struct Planned {
    name: String,
    segment: usize,
    word: u64,
}

/// Decides where every matrix goes before any memory is taken.
struct WeightPlan<'a> {
    gguf: &'a Gguf,
    items: Vec<Planned>,
    /// Words used in each segment.
    segments: Vec<u64>,
    max_words: u64,
    target_words: u64,
    file_bytes: u64,
    values: u64,
}

impl WeightPlan<'_> {
    fn add(&mut self, name: &str, rows: usize, cols: usize) -> Res<MatRef> {
        let info = self.gguf.tensor(name).ok_or_else(|| format!("the model file has no tensor {name}"))?;
        if info.dims != [cols as u64, rows as u64] {
            return Err(format!("tensor {name} has shape {:?}, expected [{cols}, {rows}]", info.dims));
        }
        let layout = pack::layout(info.ty)
            .ok_or_else(|| format!("tensor {name}: weight format {} cannot run on the GPU yet", info.ty.name()))?;
        if cols % layout.elems as usize != 0 {
            return Err(format!("tensor {name}: rows of {cols} values do not split into {} blocks", info.ty.name()));
        }
        let blocks = (cols / layout.elems as usize) as u64;
        let words = rows as u64 * blocks * layout.words as u64;
        if words > self.max_words {
            return Err(format!("tensor {name} needs {} MB in one buffer, more than the device allows", words >> 18));
        }
        // a new segment when this one would grow past the target; a tensor larger than the
        // target gets a segment of its own
        let target = self.target_words.min(self.max_words);
        if self.segments.last().is_none_or(|used| *used > 0 && used + words > target) {
            self.segments.push(0);
        }
        let segment = self.segments.len() - 1;
        let word = self.segments[segment];
        self.segments[segment] += words;
        self.items.push(Planned { name: name.to_string(), segment, word });
        self.file_bytes += info.bytes;
        self.values += info.elements;
        Ok(MatRef {
            segment: segment as u32,
            word: u32::try_from(word).map_err(|_| "a weights segment is too large".to_string())?,
            rows: rows as u32,
            blocks: blocks as u32,
            block_words: layout.words,
            ty: info.ty,
        })
    }
}

pub struct GpuEngine {
    // declared before `gpu` on purpose: the device must be destroyed before the instance
    dev: Device,
    _gpu: Gpu,
    cfg: Config,
    n_ctx: usize,
    pos: usize,
    /// Every pipeline created, for cleanup; the fields below index into it.
    pipelines: Vec<Pipeline>,
    p_embed: usize,
    p_rmsnorm: usize,
    p_rope: usize,
    p_scores: usize,
    p_mix: usize,
    p_silu: usize,
    p_gemv: Vec<(TensorType, usize)>,
    /// Weight segments first, then params, state, cache and the readback buffer.
    buffers: Vec<Buffer>,
    n_segments: usize,
    readback: *const u8,
    embd: MatRef,
    output: MatRef,
    out_norm: u32,
    rope_table: u32,
    layers: Vec<LayerRefs>,
    map: StateMap,
}

fn groups(count: u32) -> (u32, u32, u32) {
    (count.div_ceil(64), 1, 1)
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn float_bytes(data: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

impl GpuEngine {
    /// `segment_bytes` is the target size of one weights segment (SEGMENT_BYTES unless testing).
    pub fn new(
        gpu: Gpu,
        info: &DeviceInfo,
        gguf: &Gguf,
        cfg: &Config,
        n_ctx: usize,
        segment_bytes: u64,
    ) -> Res<Self> {
        if info.max_push_constant_bytes < 36 {
            return Err(format!("{} allows too few push constant bytes", info.name));
        }
        let (e, ff, kv) = (cfg.n_embd, cfg.n_ff, cfg.kv_dim());

        // 1. the plan: where everything goes and how much memory it takes
        let mut plan = WeightPlan {
            gguf,
            items: Vec::new(),
            segments: Vec::new(),
            max_words: info.max_buffer_bytes / 4,
            target_words: (segment_bytes / 4).max(1),
            file_bytes: 0,
            values: 0,
        };
        let mut params: Vec<f32> = Vec::new();
        let mut vector = |name: &str, len: usize| -> Res<u32> {
            let tensor = gguf.tensor(name).ok_or_else(|| format!("the model file has no tensor {name}"))?;
            if tensor.elements != len as u64 {
                return Err(format!("tensor {name} has {} values, expected {len}", tensor.elements));
            }
            let offset = params.len() as u32;
            params.extend(dequantize(tensor.ty, &gguf.read(tensor)?, len)?);
            Ok(offset)
        };
        let mut optional = |name: &str, len: usize| -> Res<Option<u32>> {
            if gguf.tensor(name).is_none() { Ok(None) } else { vector(name, len).map(Some) }
        };

        let embd = plan.add("token_embd.weight", cfg.n_vocab, e)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let name = |part: &str| format!("blk.{i}.{part}");
            layers.push(LayerRefs {
                attn_norm: optional(&name("attn_norm.weight"), e)?.ok_or("a layer has no attention norm")?,
                wq: plan.add(&name("attn_q.weight"), e, e)?,
                bq: optional(&name("attn_q.bias"), e)?,
                wk: plan.add(&name("attn_k.weight"), kv, e)?,
                bk: optional(&name("attn_k.bias"), kv)?,
                wv: plan.add(&name("attn_v.weight"), kv, e)?,
                bv: optional(&name("attn_v.bias"), kv)?,
                wo: plan.add(&name("attn_output.weight"), e, e)?,
                bo: optional(&name("attn_output.bias"), e)?,
                ffn_norm: optional(&name("ffn_norm.weight"), e)?.ok_or("a layer has no feed-forward norm")?,
                w_gate: plan.add(&name("ffn_gate.weight"), ff, e)?,
                w_up: plan.add(&name("ffn_up.weight"), ff, e)?,
                w_down: plan.add(&name("ffn_down.weight"), e, ff)?,
            });
        }
        let output = if gguf.tensor("output.weight").is_some() {
            plan.add("output.weight", cfg.n_vocab, e)?
        } else {
            embd // tied: the output matrix is the embedding matrix
        };
        if gguf.tensor("output.bias").is_some() {
            return Err("an output bias is not supported yet".into());
        }
        let out_norm = optional("output_norm.weight", e)?.ok_or("the model has no output norm")?;
        // rotary table: for every position, head_dim/2 pairs of (cos, sin)
        let rope_table = params.len() as u32;
        for pos in 0..n_ctx {
            for i in 0..cfg.head_dim / 2 {
                let (sin, cos) = rope_sin_cos(pos, i, cfg.head_dim, cfg.rope_base);
                params.push(cos);
                params.push(sin);
            }
        }

        let mut next = 0u32;
        let mut region = |len: usize| -> u32 {
            let offset = next;
            next += (len as u32).div_ceil(4) * 4;
            offset
        };
        let map = StateMap {
            x: region(e),
            h: region(e),
            q: region(e),
            mixed: region(e),
            gate: region(ff),
            up: region(ff),
            scores: region(cfg.n_head * n_ctx),
            logits: region(cfg.n_vocab),
            len: 0,
        };
        let map = StateMap { len: next, ..map };

        let weight_bytes: u64 = plan.segments.iter().map(|w| w * 4).sum();
        let param_bytes = params.len() as u64 * 4;
        let state_bytes = map.len as u64 * 4;
        let cache_floats = cfg.n_layer as u64 * 2 * n_ctx as u64 * kv as u64;
        let cache_bytes = cache_floats * 4;
        if cache_floats > u32::MAX as u64 || cache_bytes > info.max_buffer_bytes {
            return Err("the context is too large for one cache buffer on this device".into());
        }
        let total = weight_bytes + param_bytes + state_bytes + cache_bytes;
        let mb = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        eprintln!(
            "memory: weights {:.0} MB in {} segment(s), {:.2} bits per weight on the card ({:.2} in the file)",
            mb(weight_bytes),
            plan.segments.len(),
            weight_bytes as f64 * 8.0 / plan.values as f64,
            plan.file_bytes as f64 * 8.0 / plan.values as f64
        );
        eprintln!(
            "memory: + cache {:.0} MB ({} tokens) + state {:.1} MB + params {:.1} MB = {:.0} MB on the device",
            mb(cache_bytes),
            n_ctx,
            mb(state_bytes),
            mb(param_bytes),
            mb(total)
        );
        match info.free_device_memory() {
            Some(free) => {
                eprintln!("memory: the driver reports {:.0} MB free on the device", mb(free));
                if total + RESERVE_BYTES > free {
                    return Err(format!(
                        "the model needs {:.0} MB plus a {:.0} MB reserve, only {:.0} MB are free on {}",
                        mb(total),
                        mb(RESERVE_BYTES),
                        mb(free),
                        info.name
                    ));
                }
            }
            None => eprintln!("memory: the driver reports no budget, loading without a check"),
        }

        // 2. buffers and data
        let dev = gpu.open(info)?;
        let n_segments = plan.segments.len();
        let mut engine = Self {
            dev,
            _gpu: gpu,
            cfg: cfg.clone(),
            n_ctx,
            pos: 0,
            pipelines: Vec::new(),
            p_embed: 0,
            p_rmsnorm: 0,
            p_rope: 0,
            p_scores: 0,
            p_mix: 0,
            p_silu: 0,
            p_gemv: Vec::new(),
            buffers: Vec::new(),
            n_segments,
            readback: std::ptr::null(),
            embd,
            output,
            out_norm,
            rope_table,
            layers,
            map,
        };
        // from here on a failure drops `engine`, which frees whatever was created
        let sizes: Vec<u64> =
            plan.segments.iter().map(|w| w * 4).chain([param_bytes, state_bytes, cache_bytes]).collect();
        for bytes in sizes {
            let buffer = engine.dev.card_buffer(bytes)?;
            engine.buffers.push(buffer);
        }
        let readback = engine.dev.host_buffer(cfg.n_vocab as u64 * 4)?;
        engine.readback = engine.dev.map(&readback)? as *const u8;
        engine.buffers.push(readback);

        // straight from the file to the card, one tensor at a time
        for item in &plan.items {
            let tensor = gguf.tensor(&item.name).expect("planned tensors exist");
            let packed = pack::pack(tensor.ty, &gguf.read(tensor)?, tensor.elements as usize)?;
            engine.dev.upload_words(&engine.buffers[item.segment], item.word, &packed)?;
        }
        engine.dev.upload(&engine.buffers[n_segments], float_bytes(&params))?;

        // 3. pipelines; every shader sees the same four bindings, one descriptor set per weights segment
        let mut formats: Vec<TensorType> = vec![engine.output.ty];
        for layer in &engine.layers {
            formats.extend([layer.wq, layer.wk, layer.wv, layer.wo, layer.w_gate, layer.w_up, layer.w_down].map(|m| m.ty));
        }
        formats.sort();
        formats.dedup();

        engine.p_embed = engine.add_pipeline(embed_shader(engine.embd.ty).ok_or("no shader for the embedding format")?, 3)?;
        engine.p_rmsnorm = engine.add_pipeline(shader!("rmsnorm"), 5)?;
        engine.p_rope = engine.add_pipeline(shader!("rope"), 5)?;
        engine.p_scores = engine.add_pipeline(shader!("attn_scores"), 9)?;
        engine.p_mix = engine.add_pipeline(shader!("attn_mix"), 8)?;
        engine.p_silu = engine.add_pipeline(shader!("silu_mul"), 3)?;
        for ty in formats {
            let spirv = gemv_shader(ty).ok_or_else(|| format!("no shader for the weight format {}", ty.name()))?;
            let index = engine.add_pipeline(spirv, 7)?;
            engine.p_gemv.push((ty, index));
        }
        Ok(engine)
    }

    /// Creates a pipeline with one descriptor set per weights segment and returns its index.
    fn add_pipeline(&mut self, spirv: &[u8], push_values: u32) -> Res<usize> {
        let pipeline = self.dev.pipeline(spirv, &[], 4, None, push_values * 4, self.n_segments as u32)?;
        let n = self.n_segments;
        for segment in 0..n {
            let b = &self.buffers;
            self.dev.bind(&pipeline, segment, &[&b[segment], &b[n], &b[n + 1], &b[n + 2]]);
        }
        self.pipelines.push(pipeline);
        Ok(self.pipelines.len() - 1)
    }

    fn keys(&self, layer: usize) -> u32 {
        (layer * 2 * self.n_ctx * self.cfg.kv_dim()) as u32
    }

    fn values(&self, layer: usize) -> u32 {
        ((layer * 2 + 1) * self.n_ctx * self.cfg.kv_dim()) as u32
    }

    /// Feeds one token at the next position. Returns the scores for the following token when asked.
    pub fn step(&mut self, token: u32, want_logits: bool) -> Res<Option<Vec<f32>>> {
        if self.pos >= self.n_ctx {
            return Err(format!("the context of {} tokens is full", self.n_ctx));
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        self.dev.record(|r| self.record_token(r, token, want_logits))?;
        self.pos += 1;
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.cfg.n_vocab];
        // the readback buffer is host memory mapped for the engine's lifetime; the GPU finished writing it
        unsafe {
            std::ptr::copy_nonoverlapping(self.readback, logits.as_mut_ptr() as *mut u8, logits.len() * 4);
        }
        Ok(Some(logits))
    }

    fn record_token(&self, r: &Recorder, token: u32, want_logits: bool) {
        let cfg = &self.cfg;
        let p = |index: usize| &self.pipelines[index];
        let m = &self.map;
        let (e, ff, hd, kv) = (cfg.n_embd as u32, cfg.n_ff as u32, cfg.head_dim as u32, cfg.kv_dim() as u32);
        let (n_head, n_head_kv, n_ctx) = (cfg.n_head as u32, cfg.n_head_kv as u32, self.n_ctx as u32);
        let pos = self.pos as u32;
        let group = n_head / n_head_kv;
        let table = self.rope_table + pos * hd; // head_dim/2 pairs of two floats per position

        let norm = |src: u32, dst: u32, weight: u32| {
            let mut push = words(&[src, dst, weight, e]);
            push.extend_from_slice(&cfg.norm_eps.to_ne_bytes());
            r.dispatch(p(self.p_rmsnorm), 0, &push, (1, 1, 1));
        };
        let gemv = |mat: MatRef, x: u32, dst: u32, bias: Option<u32>, flags: u32| {
            let pipeline = self.p_gemv.iter().find(|(ty, _)| *ty == mat.ty).expect("a pipeline exists for every format").1;
            let flags = flags | if bias.is_some() { HAS_BIAS } else { 0 };
            let push = words(&[mat.word, x, dst, bias.unwrap_or(0), mat.rows, mat.blocks, flags]);
            r.dispatch(p(pipeline), mat.segment as usize, &push, groups(mat.rows));
        };

        // the token's embedding becomes the running vector x
        let row = self.embd.word + token * self.embd.blocks * self.embd.block_words;
        r.dispatch(p(self.p_embed), self.embd.segment as usize, &words(&[row, m.x, e]), groups(e));
        r.barrier();

        for (il, layer) in self.layers.iter().enumerate() {
            let key_here = self.keys(il) + pos * kv;
            let value_here = self.values(il) + pos * kv;

            // attention: query, and this position's key and value straight into the cache
            norm(m.x, m.h, layer.attn_norm);
            r.barrier();
            gemv(layer.wq, m.h, m.q, layer.bq, 0);
            gemv(layer.wk, m.h, key_here, layer.bk, DST_IS_CACHE);
            gemv(layer.wv, m.h, value_here, layer.bv, DST_IS_CACHE);
            r.barrier();
            r.dispatch(p(self.p_rope), 0, &words(&[m.q, n_head, hd, table, 0]), groups(n_head * hd / 2));
            r.dispatch(p(self.p_rope), 0, &words(&[key_here, n_head_kv, hd, table, 1]), groups(n_head_kv * hd / 2));
            r.barrier();

            let mut push = words(&[m.q, self.keys(il), m.scores, pos + 1, hd, kv, group, n_ctx]);
            push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_ne_bytes());
            r.dispatch(p(self.p_scores), 0, &push, ((pos + 1).div_ceil(64), n_head, 1));
            r.barrier();
            let push = words(&[m.scores, self.values(il), m.mixed, pos + 1, hd, kv, group, n_ctx]);
            r.dispatch(p(self.p_mix), 0, &push, (hd.div_ceil(64), n_head, 1));
            r.barrier();
            gemv(layer.wo, m.mixed, m.x, layer.bo, ADD_TO_DST);
            r.barrier();

            // feed-forward
            norm(m.x, m.h, layer.ffn_norm);
            r.barrier();
            gemv(layer.w_gate, m.h, m.gate, None, 0);
            gemv(layer.w_up, m.h, m.up, None, 0);
            r.barrier();
            r.dispatch(p(self.p_silu), 0, &words(&[m.gate, m.up, ff]), groups(ff));
            r.barrier();
            gemv(layer.w_down, m.gate, m.x, None, ADD_TO_DST);
            r.barrier();
        }

        if want_logits {
            norm(m.x, m.h, self.out_norm);
            r.barrier();
            gemv(self.output, m.h, m.logits, None, 0);
            r.barrier();
            let n = self.n_segments;
            r.copy(&self.buffers[n + 1], m.logits as u64 * 4, &self.buffers[n + 3], 0, cfg.n_vocab as u64 * 4);
        }
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        for pipeline in self.pipelines.drain(..) {
            self.dev.destroy(pipeline);
        }
        for buffer in self.buffers.drain(..) {
            self.dev.free(buffer);
        }
    }
}
