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
use crate::gpu::{Buffer, Device, DeviceInfo, Gpu, Pipeline, Res};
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
/// Workgroups one dimension of a dispatch is guaranteed to take (Vulkan's minimum limit).
pub const MAX_GROUPS_X: u32 = 65535;

/// The numbers of invocations that may share one row in gemv.comp: powers of two up to the
/// workgroup size.
pub const GEMV_THREAD_CHOICES: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];

/// A first guess at how many invocations should share one row of a matrix-times-vector
/// product: about eight parts each. The engine replaces it with a measured choice per matrix
/// shape (`GpuEngine::tune_gemv`), because the best value depends on the shape and the card.
pub fn gemv_threads(parts_per_row: u32) -> u32 {
    parts_per_row.div_ceil(8).next_power_of_two().clamp(1, 64)
}

/// The most invocations worth trying for a row of `parts_per_row` parts: more would sit idle.
pub fn gemv_max_threads(parts_per_row: u32) -> u32 {
    parts_per_row.next_power_of_two().clamp(1, 64)
}

/// The workgroups of a matrix-times-vector product: one per 64 / threads rows, in two dimensions
/// when there are more than `max_x` of them.
pub fn gemv_groups(rows: u32, threads: u32, max_x: u32) -> (u32, u32, u32) {
    let total = rows.div_ceil(64 / threads).max(1);
    let x = total.min(max_x.max(1));
    (x, total.div_ceil(x), 1)
}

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
    /// Parts per row (blocks times the format's parts per block), see shaders/formats.glsl.
    parts: u32,
    /// Values per row.
    cols: u32,
    /// Invocations that share one row in gemv.comp.
    threads: u32,
    ty: TensorType,
}

impl MatRef {
    fn same_shape(&self, other: &MatRef) -> bool {
        (self.ty, self.rows, self.blocks) == (other.ty, other.rows, other.blocks)
    }
}

/// One matrix shape of the model and the thread count measured to be fastest for it.
pub struct TunedShape {
    pub format: TensorType,
    pub rows: u32,
    pub cols: u32,
    pub threads: u32,
    /// Milliseconds per product with the chosen thread count.
    pub ms: f64,
    /// The first guess (`gemv_threads`) and its milliseconds per product.
    pub guess: u32,
    pub guess_ms: f64,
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

/// What a group of dispatches does, for the time breakdown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Embed,
    Norm,
    AttnProject,
    Rope,
    Scores,
    Mix,
    AttnOut,
    FfnIn,
    Activation,
    FfnOut,
    Output,
    Readback,
}

impl Stage {
    pub const ALL: [Stage; 12] = [
        Stage::Embed,
        Stage::Norm,
        Stage::AttnProject,
        Stage::Rope,
        Stage::Scores,
        Stage::Mix,
        Stage::AttnOut,
        Stage::FfnIn,
        Stage::Activation,
        Stage::FfnOut,
        Stage::Output,
        Stage::Readback,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Stage::Embed => "embedding lookup",
            Stage::Norm => "normalisation",
            Stage::AttnProject => "attention: query/key/value matrices",
            Stage::Rope => "attention: rotary positions",
            Stage::Scores => "attention: scores",
            Stage::Mix => "attention: softmax and mix",
            Stage::AttnOut => "attention: output matrix",
            Stage::FfnIn => "feed-forward: gate and up matrices",
            Stage::Activation => "feed-forward: activation",
            Stage::FfnOut => "feed-forward: down matrix",
            Stage::Output => "output matrix (scores of every token)",
            Stage::Readback => "copy of the scores to the processor",
        }
    }
}

struct Op {
    pipeline: usize,
    set: usize,
    push: Vec<u8>,
    groups: (u32, u32, u32),
}

/// Dispatches that do not depend on each other. A barrier follows every group.
struct Group {
    stage: Stage,
    ops: Vec<Op>,
}

/// Where the time of one token goes, measured by `GpuEngine::profile`.
pub struct ProfileReport {
    /// The position the token was measured at (attention cost grows with it).
    pub position: usize,
    /// Median time of an empty submission, microseconds; already subtracted below.
    pub empty_us: f64,
    /// Median time of a whole token, milliseconds.
    pub token_ms: f64,
    /// Median time of each stage alone (all its layers in one submission), milliseconds.
    pub stages: Vec<(&'static str, f64)>,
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
            parts: blocks as u32 * layout.parts,
            cols: cols as u32,
            threads: gemv_threads(blocks as u32 * layout.parts),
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
            // every vector starts at a multiple of 4, so shaders can read four values at a time
            params.resize(params.len().div_ceil(4) * 4, 0.0);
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
        let readback = engine.dev.readback_buffer(cfg.n_vocab as u64 * 4)?;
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
            let index = engine.add_pipeline(spirv, 8)?;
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

    /// Calls `f` on every matrix that goes through gemv.comp.
    fn for_each_gemv(&mut self, mut f: impl FnMut(&mut MatRef)) {
        f(&mut self.output);
        for layer in &mut self.layers {
            for mat in [
                &mut layer.wq,
                &mut layer.wk,
                &mut layer.wv,
                &mut layer.wo,
                &mut layer.w_gate,
                &mut layer.w_up,
                &mut layer.w_down,
            ] {
                f(mat);
            }
        }
    }

    /// Measures, for every distinct matrix shape of the model, how many invocations per row make
    /// gemv.comp fastest on this card, and uses that from now on. Runs on the real weights
    /// before generation starts; the scratch vectors it writes are overwritten by the first
    /// token.
    ///
    /// A candidate is timed by running the products of up to eight matrices of that shape (from
    /// different layers) in one submission, so the weights come from video memory as they do in
    /// real use; repeating one matrix would keep it in the card's cache and favour the wrong
    /// choice. Short measurements are repeated three times and the fastest is kept; the cost of
    /// an empty submission is taken off.
    pub fn tune_gemv(&mut self) -> Res<Vec<TunedShape>> {
        // every matrix, grouped by shape in order of first appearance
        const SAMPLE: usize = 8;
        let mut shapes: Vec<Vec<MatRef>> = Vec::new();
        self.for_each_gemv(|mat| match shapes.iter_mut().find(|group| group[0].same_shape(mat)) {
            Some(group) if group.len() < SAMPLE => group.push(*mat),
            Some(_) => {}
            None => shapes.push(vec![*mat]),
        });
        // scratch: the input is read from the feed-forward region, the result written over the scores
        let (x, x_len, dst, dst_len) =
            (self.map.gate, self.cfg.n_ff as u32, self.map.logits, self.cfg.n_vocab as u32);
        let mut empty = Vec::with_capacity(50);
        for _ in 0..50 {
            empty.push(self.dev.record(|_| {})?.as_secs_f64() * 1e3);
        }
        empty.sort_by(|a, b| a.total_cmp(b));
        let empty_ms = empty[25];

        let mut tuned = Vec::with_capacity(shapes.len());
        for group in shapes {
            let shape = group[0];
            let guess = shape.threads;
            if shape.cols > x_len || shape.rows > dst_len {
                // no scratch space large enough: keep the guess
                tuned.push(TunedShape {
                    format: shape.ty,
                    rows: shape.rows,
                    cols: shape.cols,
                    threads: guess,
                    ms: f64::NAN,
                    guess,
                    guess_ms: f64::NAN,
                });
                continue;
            }
            let pipeline = self.p_gemv.iter().find(|(ty, _)| *ty == shape.ty).expect("a pipeline exists for every format").1;
            // milliseconds per product: `rounds` passes over every matrix of the shape
            let time = |threads: u32, rounds: u32| -> Res<f64> {
                let groups = gemv_groups(shape.rows, threads, MAX_GROUPS_X);
                let elapsed = self.dev.record(|r| {
                    for _ in 0..rounds {
                        for mat in &group {
                            let push = words(&[mat.word, x, dst, 0, mat.rows, mat.blocks, 0, threads]);
                            r.dispatch(&self.pipelines[pipeline], mat.segment as usize, &push, groups);
                            r.barrier();
                        }
                    }
                })?;
                let products = rounds as f64 * group.len() as f64;
                Ok((elapsed.as_secs_f64() * 1e3 - empty_ms).max(0.0) / products)
            };
            let (mut best, mut best_ms, mut guess_ms) = (guess, f64::INFINITY, f64::NAN);
            for threads in GEMV_THREAD_CHOICES.into_iter().filter(|t| *t <= gemv_max_threads(shape.parts)) {
                let first = time(threads, 1)?; // also the warm-up for this choice
                // enough passes for about 1.5 ms of work per submission, so timing noise stays small;
                // a long measurement is already steady, so it is not repeated
                let pass_ms = first * group.len() as f64;
                let rounds = ((1.5 / pass_ms.max(1e-3)).ceil() as u32).clamp(1, 64);
                let repeats = if pass_ms > 5.0 { 1 } else { 3 };
                let mut ms = f64::INFINITY;
                for _ in 0..repeats {
                    ms = ms.min(time(threads, rounds)?);
                }
                if threads == guess {
                    guess_ms = ms;
                }
                if ms < best_ms {
                    (best, best_ms) = (threads, ms);
                }
            }
            tuned.push(TunedShape {
                format: shape.ty,
                rows: shape.rows,
                cols: shape.cols,
                threads: best,
                ms: best_ms,
                guess,
                guess_ms,
            });
        }
        self.for_each_gemv(|mat| {
            if let Some(t) = tuned.iter().find(|t| (t.format, t.rows, t.cols) == (mat.ty, mat.rows, mat.cols)) {
                mat.threads = t.threads;
            }
        });
        Ok(tuned)
    }

    fn keys(&self, layer: usize) -> u32 {
        (layer * 2 * self.n_ctx * self.cfg.kv_dim()) as u32
    }

    fn values(&self, layer: usize) -> u32 {
        ((layer * 2 + 1) * self.n_ctx * self.cfg.kv_dim()) as u32
    }

    /// Measures where the time of one token goes, at the current position. Each measurement is
    /// one submission timed from submit to completion, repeated `repeats` times; the median is
    /// kept and the median cost of an empty submission is subtracted. Every stage is measured
    /// with all of its layers in one submission, so the fixed cost of a submission is paid once.
    ///
    /// The working state is overwritten while measuring: call it when generation is over.
    /// (Two other ways were tried and rejected: GPU timestamps inside the token's command buffer
    /// put the time on the wrong stage, and one submission per stage instance mostly measured
    /// the submissions themselves.)
    pub fn profile(&mut self, repeats: usize) -> Res<ProfileReport> {
        if self.pos >= self.n_ctx {
            return Err("the context is full: no position left to measure at".into());
        }
        let repeats = repeats.max(3);
        let work = self.build_token(0, true);
        let n = self.n_segments;
        let (logit_offset, logit_bytes) = (self.map.logits as u64 * 4, self.cfg.n_vocab as u64 * 4);
        let run_groups = |only: Option<Stage>| -> Res<f64> {
            let mut times = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let time = self.dev.record(|r| {
                    for group in work.iter().filter(|g| only.is_none_or(|stage| g.stage == stage)) {
                        for op in &group.ops {
                            r.dispatch(&self.pipelines[op.pipeline], op.set, &op.push, op.groups);
                        }
                        r.barrier();
                    }
                    if only.is_none() || only == Some(Stage::Readback) {
                        r.copy(&self.buffers[n + 1], logit_offset, &self.buffers[n + 3], 0, logit_bytes);
                    }
                })?;
                times.push(time.as_secs_f64() * 1e3);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            Ok(times[times.len() / 2])
        };
        let mut empty = Vec::with_capacity(100);
        for _ in 0..100 {
            empty.push(self.dev.record(|_| {})?.as_secs_f64() * 1e3);
        }
        empty.sort_by(|a, b| a.total_cmp(b));
        let empty_ms = empty[50];
        run_groups(None)?; // warm-up: the card raises its clocks
        let token_ms = (run_groups(None)? - empty_ms).max(0.0);
        let mut stages = Vec::new();
        for stage in Stage::ALL {
            if stage != Stage::Readback && !work.iter().any(|g| g.stage == stage) {
                continue;
            }
            stages.push((stage.label(), (run_groups(Some(stage))? - empty_ms).max(0.0)));
        }
        Ok(ProfileReport { position: self.pos, empty_us: empty_ms * 1e3, token_ms, stages })
    }

    /// Feeds one token at the next position. Returns the scores for the following token when asked.
    pub fn step(&mut self, token: u32, want_logits: bool) -> Res<Option<Vec<f32>>> {
        if self.pos >= self.n_ctx {
            return Err(format!("the context of {} tokens is full", self.n_ctx));
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let work = self.build_token(token, want_logits);
        let n = self.n_segments;
        let (logit_offset, logit_bytes) = (self.map.logits as u64 * 4, self.cfg.n_vocab as u64 * 4);
        self.dev.record(|r| {
            for group in &work {
                for op in &group.ops {
                    r.dispatch(&self.pipelines[op.pipeline], op.set, &op.push, op.groups);
                }
                r.barrier();
            }
            if want_logits {
                r.copy(&self.buffers[n + 1], logit_offset, &self.buffers[n + 3], 0, logit_bytes);
            }
        })?;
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

    /// Everything the card has to do for one token, as groups of independent dispatches in order.
    fn build_token(&self, token: u32, want_logits: bool) -> Vec<Group> {
        let cfg = &self.cfg;
        let m = &self.map;
        let (e, ff, hd, kv) = (cfg.n_embd as u32, cfg.n_ff as u32, cfg.head_dim as u32, cfg.kv_dim() as u32);
        let (n_head, n_head_kv, n_ctx) = (cfg.n_head as u32, cfg.n_head_kv as u32, self.n_ctx as u32);
        let pos = self.pos as u32;
        let group = n_head / n_head_kv;
        let table = self.rope_table + pos * hd; // head_dim/2 pairs of two floats per position

        let norm = |src: u32, dst: u32, weight: u32| {
            let mut push = words(&[src, dst, weight, e]);
            push.extend_from_slice(&cfg.norm_eps.to_ne_bytes());
            Op { pipeline: self.p_rmsnorm, set: 0, push, groups: (1, 1, 1) }
        };
        let gemv = |mat: MatRef, x: u32, dst: u32, bias: Option<u32>, flags: u32| {
            let pipeline = self.p_gemv.iter().find(|(ty, _)| *ty == mat.ty).expect("a pipeline exists for every format").1;
            let flags = flags | if bias.is_some() { HAS_BIAS } else { 0 };
            let push = words(&[mat.word, x, dst, bias.unwrap_or(0), mat.rows, mat.blocks, flags, mat.threads]);
            let groups = gemv_groups(mat.rows, mat.threads, MAX_GROUPS_X);
            Op { pipeline, set: mat.segment as usize, push, groups }
        };
        let simple = |pipeline: usize, push: Vec<u8>, groups: (u32, u32, u32)| Op { pipeline, set: 0, push, groups };

        let mut work: Vec<Group> = Vec::with_capacity(3 + 10 * self.layers.len());
        let mut add = |stage: Stage, ops: Vec<Op>| work.push(Group { stage, ops });

        // the token's embedding becomes the running vector x
        let row = self.embd.word + token * self.embd.blocks * self.embd.block_words;
        add(
            Stage::Embed,
            vec![Op { pipeline: self.p_embed, set: self.embd.segment as usize, push: words(&[row, m.x, e]), groups: groups(e) }],
        );

        for (il, layer) in self.layers.iter().enumerate() {
            let key_here = self.keys(il) + pos * kv;
            let value_here = self.values(il) + pos * kv;

            // attention: query, and this position's key and value straight into the cache
            add(Stage::Norm, vec![norm(m.x, m.h, layer.attn_norm)]);
            add(
                Stage::AttnProject,
                vec![
                    gemv(layer.wq, m.h, m.q, layer.bq, 0),
                    gemv(layer.wk, m.h, key_here, layer.bk, DST_IS_CACHE),
                    gemv(layer.wv, m.h, value_here, layer.bv, DST_IS_CACHE),
                ],
            );
            add(
                Stage::Rope,
                vec![
                    simple(self.p_rope, words(&[m.q, n_head, hd, table, 0]), groups(n_head * hd / 2)),
                    simple(self.p_rope, words(&[key_here, n_head_kv, hd, table, 1]), groups(n_head_kv * hd / 2)),
                ],
            );
            let mut push = words(&[m.q, self.keys(il), m.scores, pos + 1, hd, kv, group, n_ctx]);
            push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_ne_bytes());
            add(Stage::Scores, vec![simple(self.p_scores, push, ((pos + 1).div_ceil(64), n_head, 1))]);
            let push = words(&[m.scores, self.values(il), m.mixed, pos + 1, hd, kv, group, n_ctx]);
            add(Stage::Mix, vec![simple(self.p_mix, push, (hd.div_ceil(64), n_head, 1))]);
            add(Stage::AttnOut, vec![gemv(layer.wo, m.mixed, m.x, layer.bo, ADD_TO_DST)]);

            // feed-forward
            add(Stage::Norm, vec![norm(m.x, m.h, layer.ffn_norm)]);
            add(Stage::FfnIn, vec![gemv(layer.w_gate, m.h, m.gate, None, 0), gemv(layer.w_up, m.h, m.up, None, 0)]);
            add(Stage::Activation, vec![simple(self.p_silu, words(&[m.gate, m.up, ff]), groups(ff))]);
            add(Stage::FfnOut, vec![gemv(layer.w_down, m.gate, m.x, None, ADD_TO_DST)]);
        }

        if want_logits {
            add(Stage::Norm, vec![norm(m.x, m.h, self.out_norm)]);
            add(Stage::Output, vec![gemv(self.output, m.h, m.logits, None, 0)]);
        }
        work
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
