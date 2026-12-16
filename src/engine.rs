//! The GPU engine: a model's weights and working state in device buffers, and one command
//! buffer per token that walks through every layer.
//!
//! Four buffers, bound the same way for every shader:
//!   0 weights - all matrices, row by row (16-bit floats by default, 32-bit with `wide`)
//!   1 params  - small 32-bit vectors: norm weights, biases, and the rotary sine/cosine table
//!   2 state   - the working vectors of the current token, and its scores for the next token
//!   3 cache   - keys and values of every position seen so far, per layer
//!
//! Memory is planned before anything is allocated: the sizes are added up and compared with
//! what the driver says is free, so a model that does not fit is refused, not half-loaded.

use crate::cpu::rope_sin_cos;
use crate::gpu::{Buffer, Device, DeviceInfo, Gpu, Pipeline, Recorder, Res};
use crate::half::f32_to_f16;
use crate::model::{Config, Mat, Weights};

const EMBED_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embed_f16.spv"));
const EMBED_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embed_f32.spv"));
const GEMV_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_f16.spv"));
const GEMV_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_f32.spv"));
const RMSNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
const ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv"));
const ATTN_SCORES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_scores.spv"));
const ATTN_MIX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_mix.spv"));
const SILU_MUL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silu_mul.spv"));

// flags of gemv.comp
const HAS_BIAS: u32 = 1;
const ADD_TO_DST: u32 = 2;
const DST_IS_CACHE: u32 = 4;

/// Memory kept free on the device beyond the plan, for the driver's own needs.
const RESERVE_BYTES: u64 = 256 << 20;

/// A matrix inside the weights buffer, addressed in groups of four values.
#[derive(Clone, Copy)]
struct MatRef {
    w4: u32,
    rows: u32,
    cols4: u32,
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

struct Pipelines {
    embed: Pipeline,
    rmsnorm: Pipeline,
    gemv: Pipeline,
    rope: Pipeline,
    scores: Pipeline,
    mix: Pipeline,
    silu: Pipeline,
}

pub struct GpuEngine {
    // declared before `gpu` on purpose: the device must be destroyed before the instance
    dev: Device,
    _gpu: Gpu,
    cfg: Config,
    n_ctx: usize,
    pos: usize,
    pipes: Option<Pipelines>,
    buffers: Vec<Buffer>,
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

/// Collects the matrices in upload order and assigns each its place in the weights buffer.
struct WeightPlan<'a> {
    items: Vec<(&'a Mat, u64)>, // matrix and its offset in values
    len: u64,
}

impl<'a> WeightPlan<'a> {
    fn add(&mut self, mat: &'a Mat) -> Res<MatRef> {
        if mat.cols % 4 != 0 {
            return Err(format!("a matrix with {} columns is not supported (must be a multiple of 4)", mat.cols));
        }
        let offset = self.len;
        self.items.push((mat, offset));
        self.len += (mat.rows * mat.cols) as u64;
        let w4 = u32::try_from(offset / 4).map_err(|_| "the model is too large for one weights buffer".to_string())?;
        Ok(MatRef { w4, rows: mat.rows as u32, cols4: (mat.cols / 4) as u32 })
    }
}

fn half_bytes(data: &[f32]) -> Res<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &value in data {
        let half = f32_to_f16(value);
        if value.is_finite() && half & 0x7fff == 0x7c00 {
            return Err(format!("the weight {value} does not fit in a 16-bit float; run with --wide"));
        }
        out.extend_from_slice(&half.to_ne_bytes());
    }
    Ok(out)
}

fn float_bytes(data: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

impl GpuEngine {
    pub fn new(gpu: Gpu, info: &DeviceInfo, cfg: &Config, w: &Weights, n_ctx: usize, wide: bool) -> Res<Self> {
        if !wide && !info.feat.storage16 {
            return Err(format!("{} cannot store 16-bit floats; run with --wide", info.name));
        }
        if cfg.n_embd % 4 != 0 || cfg.n_ff % 4 != 0 {
            return Err("the model's layer widths must be multiples of 4".into());
        }
        if info.max_push_constant_bytes < 36 {
            return Err(format!("{} allows too few push constant bytes", info.name));
        }
        let (e, ff, kv) = (cfg.n_embd as u32, cfg.n_ff as u32, cfg.kv_dim() as u32);

        // 1. the plan: where everything goes and how much memory it takes
        let mut plan = WeightPlan { items: Vec::new(), len: 0 };
        let mut params: Vec<f32> = Vec::new();
        let mut vector = |values: &[f32]| -> u32 {
            let offset = params.len() as u32;
            params.extend_from_slice(values);
            offset
        };
        let embd = plan.add(&w.tok_embd)?;
        let mut layers = Vec::with_capacity(w.layers.len());
        for layer in &w.layers {
            layers.push(LayerRefs {
                attn_norm: vector(&layer.attn_norm),
                wq: plan.add(&layer.wq)?,
                bq: layer.bq.as_deref().map(&mut vector),
                wk: plan.add(&layer.wk)?,
                bk: layer.bk.as_deref().map(&mut vector),
                wv: plan.add(&layer.wv)?,
                bv: layer.bv.as_deref().map(&mut vector),
                wo: plan.add(&layer.wo)?,
                bo: layer.bo.as_deref().map(&mut vector),
                ffn_norm: vector(&layer.ffn_norm),
                w_gate: plan.add(&layer.w_gate)?,
                w_up: plan.add(&layer.w_up)?,
                w_down: plan.add(&layer.w_down)?,
            });
        }
        let output = match &w.output {
            Some(mat) => plan.add(mat)?,
            None => embd, // tied: the output matrix is the embedding matrix
        };
        let out_norm = vector(&w.out_norm);
        // rotary table: for every position, head_dim/2 pairs of (cos, sin)
        let rope_table = params.len() as u32;
        for pos in 0..n_ctx {
            for i in 0..cfg.head_dim / 2 {
                let (sin, cos) = rope_sin_cos(pos, i, cfg.head_dim, cfg.rope_base);
                params.push(cos);
                params.push(sin);
            }
        }

        let n_head = cfg.n_head as u32;
        let mut next = 0u32;
        let mut region = |len: u32| -> u32 {
            let offset = next;
            next += len.div_ceil(4) * 4;
            offset
        };
        let map = StateMap {
            x: region(e),
            h: region(e),
            q: region(e),
            mixed: region(e),
            gate: region(ff),
            up: region(ff),
            scores: region(n_head * n_ctx as u32),
            logits: region(cfg.n_vocab as u32),
            len: 0,
        };
        let map = StateMap { len: next, ..map };

        let value_bytes: u64 = if wide { 4 } else { 2 };
        let weight_bytes = plan.len * value_bytes;
        let param_bytes = params.len() as u64 * 4;
        let state_bytes = map.len as u64 * 4;
        let cache_floats = cfg.n_layer as u64 * 2 * n_ctx as u64 * kv as u64;
        let cache_bytes = cache_floats * 4;
        if cache_floats > u32::MAX as u64 {
            return Err("the context is too large for one cache buffer".into());
        }
        let total = weight_bytes + param_bytes + state_bytes + cache_bytes;
        let mb = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        eprintln!(
            "memory: weights {:.0} MB ({}-bit) + cache {:.0} MB ({} tokens) + state {:.1} MB + params {:.1} MB = {:.0} MB",
            mb(weight_bytes),
            value_bytes * 8,
            mb(cache_bytes),
            n_ctx,
            mb(state_bytes),
            mb(param_bytes),
            mb(total)
        );
        for (what, bytes) in [("weights", weight_bytes), ("cache", cache_bytes)] {
            if bytes > info.max_buffer_bytes {
                return Err(format!(
                    "the {what} need {:.0} MB in one buffer, {} allows {:.0} MB",
                    mb(bytes),
                    info.name,
                    mb(info.max_buffer_bytes)
                ));
            }
        }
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
        let mut engine = Self {
            dev,
            _gpu: gpu,
            cfg: cfg.clone(),
            n_ctx,
            pos: 0,
            pipes: None,
            buffers: Vec::new(),
            readback: std::ptr::null(),
            embd,
            output,
            out_norm,
            rope_table,
            layers,
            map,
        };
        // from here on a failure drops `engine`, which frees whatever was created
        for bytes in [weight_bytes, param_bytes, state_bytes, cache_bytes] {
            let buffer = engine.dev.card_buffer(bytes)?;
            engine.buffers.push(buffer);
        }
        let readback = engine.dev.host_buffer(cfg.n_vocab as u64 * 4)?;
        engine.readback = engine.dev.map(&readback)? as *const u8;
        engine.buffers.push(readback);

        for (mat, offset) in &plan.items {
            if wide {
                engine.dev.upload_at(&engine.buffers[0], offset * 4, float_bytes(&mat.data))?;
            } else {
                engine.dev.upload_at(&engine.buffers[0], offset * 2, &half_bytes(&mat.data)?)?;
            }
        }
        engine.dev.upload(&engine.buffers[1], float_bytes(&params))?;

        // 3. pipelines; every shader sees the same four buffers
        let make = |spirv: &[u8], push_values: u32| -> Res<Pipeline> {
            let pipeline = engine.dev.pipeline(spirv, &[], 4, None, push_values * 4)?;
            let b = &engine.buffers;
            engine.dev.bind(&pipeline, &[&b[0], &b[1], &b[2], &b[3]]);
            Ok(pipeline)
        };
        // created one by one so that a failure part-way leaves nothing behind
        let embed = make(if wide { EMBED_F32 } else { EMBED_F16 }, 3)?;
        let made: Res<Vec<Pipeline>> = [
            (RMSNORM, 5u32),
            (if wide { GEMV_F32 } else { GEMV_F16 }, 7),
            (ROPE, 5),
            (ATTN_SCORES, 9),
            (ATTN_MIX, 8),
            (SILU_MUL, 3),
        ]
        .iter()
        .map(|(spirv, push)| make(spirv, *push))
        .collect();
        match made {
            Ok(list) => {
                let mut it = list.into_iter();
                engine.pipes = Some(Pipelines {
                    embed,
                    rmsnorm: it.next().unwrap(),
                    gemv: it.next().unwrap(),
                    rope: it.next().unwrap(),
                    scores: it.next().unwrap(),
                    mix: it.next().unwrap(),
                    silu: it.next().unwrap(),
                });
            }
            Err(e) => {
                engine.dev.destroy(embed);
                return Err(e);
            }
        }
        Ok(engine)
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
        let p = self.pipes.as_ref().expect("pipelines exist after construction");
        let m = &self.map;
        let (e, ff, hd, kv) = (cfg.n_embd as u32, cfg.n_ff as u32, cfg.head_dim as u32, cfg.kv_dim() as u32);
        let (n_head, n_head_kv, n_ctx) = (cfg.n_head as u32, cfg.n_head_kv as u32, self.n_ctx as u32);
        let pos = self.pos as u32;
        let group = n_head / n_head_kv;
        let table = self.rope_table + pos * hd; // head_dim/2 pairs of two floats per position

        let norm = |src: u32, dst: u32, weight: u32| {
            let mut push = words(&[src, dst, weight, e]);
            push.extend_from_slice(&cfg.norm_eps.to_ne_bytes());
            r.dispatch(&p.rmsnorm, &push, (1, 1, 1));
        };
        let gemv = |mat: MatRef, x: u32, dst: u32, bias: Option<u32>, flags: u32| {
            let flags = flags | if bias.is_some() { HAS_BIAS } else { 0 };
            let push = words(&[mat.w4, x, dst, bias.unwrap_or(0), mat.rows, mat.cols4, flags]);
            r.dispatch(&p.gemv, &push, groups(mat.rows));
        };

        // the token's embedding becomes the running vector x
        r.dispatch(&p.embed, &words(&[self.embd.w4 + token * self.embd.cols4, m.x, e / 4]), groups(e / 4));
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
            r.dispatch(&p.rope, &words(&[m.q, n_head, hd, table, 0]), groups(n_head * hd / 2));
            r.dispatch(&p.rope, &words(&[key_here, n_head_kv, hd, table, 1]), groups(n_head_kv * hd / 2));
            r.barrier();

            let mut push = words(&[m.q, self.keys(il), m.scores, pos + 1, hd, kv, group, n_ctx]);
            push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_ne_bytes());
            r.dispatch(&p.scores, &push, ((pos + 1).div_ceil(64), n_head, 1));
            r.barrier();
            let push = words(&[m.scores, self.values(il), m.mixed, pos + 1, hd, kv, group, n_ctx]);
            r.dispatch(&p.mix, &push, (hd.div_ceil(64), n_head, 1));
            r.barrier();
            gemv(layer.wo, m.mixed, m.x, layer.bo, ADD_TO_DST);
            r.barrier();

            // feed-forward
            norm(m.x, m.h, layer.ffn_norm);
            r.barrier();
            gemv(layer.w_gate, m.h, m.gate, None, 0);
            gemv(layer.w_up, m.h, m.up, None, 0);
            r.barrier();
            r.dispatch(&p.silu, &words(&[m.gate, m.up, ff]), groups(ff));
            r.barrier();
            gemv(layer.w_down, m.gate, m.x, None, ADD_TO_DST);
            r.barrier();
        }

        if want_logits {
            norm(m.x, m.h, self.out_norm);
            r.barrier();
            gemv(self.output, m.h, m.logits, None, 0);
            r.barrier();
            r.copy(&self.buffers[2], m.logits as u64 * 4, &self.buffers[4], 0, cfg.n_vocab as u64 * 4);
        }
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        if let Some(p) = self.pipes.take() {
            for pipeline in [p.embed, p.rmsnorm, p.gemv, p.rope, p.scores, p.mix, p.silu] {
                self.dev.destroy(pipeline);
            }
        }
        for buffer in self.buffers.drain(..) {
            self.dev.free(buffer);
        }
    }
}
