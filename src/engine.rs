//! The GPU engine: a model's weights and working state in device buffers, and a command
//! buffer that walks through every layer: one recorded once and run for every token, and one
//! recorded for every batch of prompt tokens.
//!
//! A prompt is known in advance, so its tokens go through the layers together: every matrix is
//! read and unpacked once for a whole group of tokens (shaders/gemm.comp) instead of once per
//! token. On a card with matrix blocks the multiplying is theirs (shaders/gemm_blocks.comp),
//! which is several times faster and rounds the weights and the inputs to 16-bit floats. On a
//! card with a hardware 8-bit dot product the inputs are rounded to 8-bit integers
//! (shaders/quantize.comp) and multiplied by the weights' own small integers four at a time
//! (shaders/gemm_int8.comp). Which of them a matrix gets is measured on the card.
//! Generation feeds one token at a time (shaders/gemv.comp), where reading the weights is
//! the cost. Every dispatch that needs the one before it waits for it to finish, and that wait
//! costs microseconds each time, so a token's layer is eight such steps and no more: the
//! attention of a token is one dispatch (shaders/attn.comp), and the gate and up matrices of
//! the feed-forward block are multiplied, and the activation applied, in one. The recorded
//! work is made again once, when the context outgrows the small attention kernel.
//!
//! The weights stay in the compressed format of the model file. They are re-laid out into
//! whole 32-bit words (src/pack.rs) and unpacked by the shader while it multiplies
//! (shaders/formats.glsl); nothing is expanded to floats on the card. Tensors go straight
//! from the file to the card one at a time, so loading needs little system memory.
//!
//! Buffers, bound the same way for every shader:
//!   0 weights - one of several segments holding the matrices (a shader sees one segment at a
//!               time); for the attention scores of a batch, the cache: the keys are the matrix
//!   1 params  - the step record (the token being computed and its position: what changes from
//!               one run of the recorded token work to the next), then small 32-bit vectors:
//!               norm weights, biases, and the rotary sine/cosine table
//!   2 state   - the working vectors of the current token and its scores for the next token,
//!               then the same working vectors for every token of a batch
//!   3 cache   - keys and values of every position seen so far, per layer
//!
//! Memory is planned before anything is allocated: the sizes are added up and compared with
//! what the driver says is free, so a model that does not fit is refused, not half-loaded.

use crate::cpu::rope_sin_cos;
use crate::gguf::{Gguf, TensorType};
use crate::gpu::{Buffer, Device, DeviceInfo, Gpu, MATRIX_SUBGROUP, Pipeline, Recorded, Res};
use crate::model::Config;
use crate::pack;
use crate::quant::dequantize;
use ash::vk;

macro_rules! shader {
    ($($part:expr),+) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $($part,)+ ".spv")) as &'static [u8]
    };
}

/// How many rows of a matrix one invocation of gemv.comp may multiply at once: one shader per
/// number and weight format (GEMV_ROWS in build.rs). More rows share the reading of the input
/// better and leave the card fewer invocations to run side by side.
pub const GEMV_ROWS: [u32; 3] = [1, 2, 4];

macro_rules! gemv_variants {
    ($rows:expr, $pair:expr, $prefix:literal) => {
        match ($rows, $pair) {
            (1, false) => shader!($prefix, "_r1"),
            (2, false) => shader!($prefix, "_r2"),
            (4, false) => shader!($prefix, "_r4"),
            (1, true) => shader!($prefix, "_r1_pair"),
            (2, true) => shader!($prefix, "_r2_pair"),
            (4, true) => shader!($prefix, "_r4_pair"),
            _ => return None,
        }
    };
}

/// The matrix-times-vector shader for a weight format, `rows` rows per invocation. With `pair`
/// it multiplies the gate and the up matrix of a feed-forward block together and applies the
/// activation.
pub fn gemv_shader(ty: TensorType, rows: u32, pair: bool) -> Option<&'static [u8]> {
    Some(match ty {
        TensorType::F32 => gemv_variants!(rows, pair, "gemv_f32"),
        TensorType::F16 => gemv_variants!(rows, pair, "gemv_f16"),
        TensorType::Q4_0 => gemv_variants!(rows, pair, "gemv_q4_0"),
        TensorType::Q5_0 => gemv_variants!(rows, pair, "gemv_q5_0"),
        TensorType::Q8_0 => gemv_variants!(rows, pair, "gemv_q8_0"),
        TensorType::Q4K => gemv_variants!(rows, pair, "gemv_q4_k"),
        TensorType::Q6K => gemv_variants!(rows, pair, "gemv_q6_k"),
        TensorType::Q5K | TensorType::Other(_) => return None,
    })
}

/// The sizes of gemm.comp and of gemm_int8.comp: (tokens, rows) one invocation multiplies at
/// once. One shader per size and weight format (GEMM_VARIANTS in build.rs). More tokens share
/// the unpacking of the weights better, more rows share the reading of the inputs, and both
/// leave the card fewer invocations to run side by side and need more registers; 32 tokens by
/// 4 rows is left out because it ran several times slower than its neighbours on every card tried.
pub const GEMM_VARIANTS: [(u32, u32); 10] =
    [(4, 1), (8, 1), (16, 1), (32, 1), (4, 2), (8, 2), (16, 2), (32, 2), (8, 4), (16, 4)];
/// The most tokens one invocation of any variant takes: the state holds whole groups of this size.
const GEMM_MAX_TOKENS: usize = 32;

/// The sizes of gemm_blocks.comp, which multiplies with the card's matrix blocks: (tokens, rows)
/// of the tile one workgroup computes. BLOCK_VARIANTS in build.rs gives each its threads and
/// what a subgroup of them takes. From the largest down; of two as large, the one of more
/// tokens first: it reads and unpacks the weights fewer times for a batch.
pub const BLOCK_VARIANTS: [(u32, u32); 4] = [(64, 128), (64, 64), (32, 128), (32, 64)];

/// Which shader multiplies a matrix by a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// gemm.comp: 32-bit floats; runs on every card.
    Float,
    /// gemm_int8.comp: the inputs rounded to 8-bit integers and multiplied by the card's packed
    /// 8-bit dot product; for the quantized weight formats only.
    Int8,
    /// gemm_blocks.comp: the card's matrix blocks, which round the weights and the inputs to
    /// 16-bit floats.
    Blocks,
}

/// A batch kernel: its shader and its size, tokens by rows per invocation (of a tile of
/// matrix blocks for `Kind::Blocks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub kind: Kind,
    pub tokens: u32,
    pub rows: u32,
}

impl Variant {
    pub const fn float(tokens: u32, rows: u32) -> Self {
        Self { kind: Kind::Float, tokens, rows }
    }

    pub const fn int8(tokens: u32, rows: u32) -> Self {
        Self { kind: Kind::Int8, tokens, rows }
    }

    pub const fn blocks(tokens: u32, rows: u32) -> Self {
        Self { kind: Kind::Blocks, tokens, rows }
    }

    /// The same size of another kind.
    const fn as_kind(self, kind: Kind) -> Self {
        Self { kind, ..self }
    }

    /// As `--batch-kernel` takes it: 16x2, 16x2i8 or 64x128.
    pub fn name(&self) -> String {
        let suffix = if self.kind == Kind::Int8 { "i8" } else { "" };
        format!("{}x{}{suffix}", self.tokens, self.rows)
    }

    /// Reads the form `name` writes: a second number of 16 or more means a tile of matrix
    /// blocks, "i8" at the end the 8-bit kernel.
    pub fn parse(text: &str) -> Option<Self> {
        let (tokens, rest) = text.split_once('x')?;
        let (rows, int8) = match rest.strip_suffix("i8") {
            Some(rows) => (rows, true),
            None => (rest, false),
        };
        let (tokens, rows): (u32, u32) = (tokens.parse().ok()?, rows.parse().ok()?);
        Some(match (int8, rows >= 16) {
            (false, false) => Self::float(tokens, rows),
            (false, true) => Self::blocks(tokens, rows),
            (true, false) => Self::int8(tokens, rows),
            (true, true) => return None,
        })
    }

    /// Whether there is a shader of this kind and size.
    pub fn known(&self) -> bool {
        let size = (self.tokens, self.rows);
        match self.kind {
            Kind::Float | Kind::Int8 => GEMM_VARIANTS.contains(&size),
            Kind::Blocks => BLOCK_VARIANTS.contains(&size),
        }
    }

    /// This variant for a matrix of format `ty`: the 8-bit kernel reads only the quantized
    /// formats, so another one gets gemm.comp of the same size.
    fn for_format(self, ty: TensorType) -> Self {
        if self.kind == Kind::Int8 && !int8_format(ty) { self.as_kind(Kind::Float) } else { self }
    }
}

/// Threads of a workgroup of a matrix-block variant, and the 16 x 16 sums each subgroup of 32
/// of them keeps.
fn block_shape(variant: Variant) -> (u32, u32) {
    match (variant.tokens, variant.rows) {
        (32, 64) => (64, 4),
        (64, 128) => (128, 8),
        _ => (64, 8),
    }
}

/// Whether the device multiplies four pairs of 8-bit integers in hardware, so that
/// gemm_int8.comp is worth running there: signed by signed bytes, or at least signed by
/// unsigned ones (some cards accelerate only that form, and the kernel has a way to use it).
pub fn int8_ready(info: &DeviceInfo) -> bool {
    info.feat.int_dot && (info.dot_accelerated || info.dot_mixed_accelerated)
}

/// gemm_int8.comp's specialization constants on a device: MIXED where the card multiplies
/// signed by unsigned bytes in hardware but not signed by signed ones.
pub fn int8_spec(info: &DeviceInfo) -> [u32; 1] {
    [u32::from(!info.dot_accelerated && info.dot_mixed_accelerated)]
}

/// Whether gemm_int8.comp reads a weight format.
pub fn int8_format(ty: TensorType) -> bool {
    matches!(ty, TensorType::Q4_0 | TensorType::Q5_0 | TensorType::Q8_0 | TensorType::Q4K | TensorType::Q6K)
}

macro_rules! block_variants {
    ($variant:expr, $prefix:literal) => {
        block_variants!($variant, $prefix; (32, 64), (64, 64), (32, 128), (64, 128))
    };
    ($variant:expr, $prefix:literal; $(($tokens:literal, $rows:literal)),+) => {
        match $variant {
            $(($tokens, $rows) => shader!($prefix, "_n", stringify!($tokens), "_m", stringify!($rows)),)+
            _ => return None,
        }
    };
}

/// Whether the device can run a variant: every one of gemm.comp's; gemm_int8.comp's where the
/// card has the 8-bit dot product in hardware; and gemm_blocks.comp's where the card
/// multiplies 16 x 16 x 16 matrices of 16-bit floats into 32-bit sums, can run subgroups of 32
/// threads (AMD's cards report 64 by default, and their matrix blocks are used through a
/// requested 32), and its shared memory holds the tile (20 pairs of 16-bit floats per row and
/// per token) and the sums.
pub fn variant_fits(variant: Variant, info: &DeviceInfo) -> bool {
    match variant.kind {
        Kind::Float => return true,
        Kind::Int8 => return int8_ready(info),
        Kind::Blocks => {}
    }
    let (threads, sums) = block_shape(variant);
    let shared_bytes = (variant.tokens + variant.rows) * 20 * 4 + threads / 32 * sums * 1024;
    info.coop_in_compute
        && info.feat.float16
        && info.runs_subgroups_of(MATRIX_SUBGROUP)
        && info.coop.iter().any(|c| {
            (c.m, c.n, c.k) == (16, 16, 16)
                && (c.a, c.b) == (vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT16)
                && (c.c, c.result) == (vk::ComponentTypeKHR::FLOAT32, vk::ComponentTypeKHR::FLOAT32)
                && c.scope == vk::ScopeKHR::SUBGROUP
        })
        && shared_bytes <= info.max_shared_memory_bytes
        && threads <= info.max_workgroup_invocations
}

/// The subgroup size a variant's pipeline must be created with, when it needs one.
pub fn gemm_subgroup(variant: Variant) -> Option<u32> {
    (variant.kind == Kind::Blocks).then_some(MATRIX_SUBGROUP)
}

/// 32-bit values of a variant's push constants: gemm_int8.comp takes one more than the others.
pub fn gemm_push_values(variant: Variant) -> u32 {
    if variant.kind == Kind::Int8 { 13 } else { 12 }
}

macro_rules! gemm_variants {
    ($variant:expr, $prefix:literal) => {
        gemm_variants!($variant, $prefix; (4, 1), (8, 1), (16, 1), (32, 1), (4, 2), (8, 2), (16, 2), (32, 2), (8, 4), (16, 4))
    };
    ($variant:expr, $prefix:literal; $(($tokens:literal, $rows:literal)),+) => {
        match $variant {
            $(($tokens, $rows) => shader!($prefix, "_t", stringify!($tokens), "_r", stringify!($rows)),)+
            _ => return None,
        }
    };
}

/// The matrix-times-batch shader for a weight format and a variant.
pub fn gemm_shader(ty: TensorType, variant: Variant) -> Option<&'static [u8]> {
    let size = (variant.tokens, variant.rows);
    Some(match variant.kind {
        Kind::Blocks => match ty {
            TensorType::F32 => block_variants!(size, "gemb_f32"),
            TensorType::F16 => block_variants!(size, "gemb_f16"),
            TensorType::Q4_0 => block_variants!(size, "gemb_q4_0"),
            TensorType::Q5_0 => block_variants!(size, "gemb_q5_0"),
            TensorType::Q8_0 => block_variants!(size, "gemb_q8_0"),
            TensorType::Q4K => block_variants!(size, "gemb_q4_k"),
            TensorType::Q6K => block_variants!(size, "gemb_q6_k"),
            TensorType::Q5K | TensorType::Other(_) => return None,
        },
        Kind::Int8 => match ty {
            TensorType::Q4_0 => gemm_variants!(size, "gemi_q4_0"),
            TensorType::Q5_0 => gemm_variants!(size, "gemi_q5_0"),
            TensorType::Q8_0 => gemm_variants!(size, "gemi_q8_0"),
            TensorType::Q4K => gemm_variants!(size, "gemi_q4_k"),
            TensorType::Q6K => gemm_variants!(size, "gemi_q6_k"),
            TensorType::F32 | TensorType::F16 | TensorType::Q5K | TensorType::Other(_) => return None,
        },
        Kind::Float => match ty {
            TensorType::F32 => gemm_variants!(size, "gemm_f32"),
            TensorType::F16 => gemm_variants!(size, "gemm_f16"),
            TensorType::Q4_0 => gemm_variants!(size, "gemm_q4_0"),
            TensorType::Q5_0 => gemm_variants!(size, "gemm_q5_0"),
            TensorType::Q8_0 => gemm_variants!(size, "gemm_q8_0"),
            TensorType::Q4K => gemm_variants!(size, "gemm_q4_k"),
            TensorType::Q6K => gemm_variants!(size, "gemm_q6_k"),
            TensorType::Q5K | TensorType::Other(_) => return None,
        },
    })
}

/// The shader that rounds a batch's inputs to 8-bit integers for gemm_int8.comp.
pub fn quantize_shader() -> &'static [u8] {
    shader!("quantize")
}

/// The attention-scores shader of a batch: gemm.comp reading the stored keys as its matrix.
fn heads_shader(variant: Variant) -> Option<&'static [u8]> {
    Some(gemm_variants!((variant.tokens, variant.rows), "gemm_heads"))
}

/// The variant to use for `n` tokens when `tuned` was measured to be the fastest for a full
/// batch of `full`. A smaller batch gives the card fewer invocations to run side by side, so it
/// takes smaller groups of tokens; and no group needs to be larger than the batch.
fn gemm_variant_for(tuned: Variant, n: u32, full: u32) -> Variant {
    if tuned.kind == Kind::Blocks {
        // a tile computes all of its tokens, real or not: no more of them than the batch needs
        return if n <= 32 { Variant { tokens: 32, ..tuned } } else { tuned };
    }
    let (mut tokens, mut rows) = (tuned.tokens, tuned.rows);
    if n * 4 <= full {
        tokens /= 2;
    }
    if n * 16 <= full {
        tokens /= 2;
    }
    let holds_all = [4, 8, 16, 32].into_iter().find(|c| *c >= n).unwrap_or(32);
    tokens = tokens.max(4).min(holds_all);
    while !GEMM_VARIANTS.contains(&(tokens, rows)) && rows > 1 {
        rows /= 2;
    }
    Variant { tokens, rows, ..tuned }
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

// flags of gemv.comp and gemm.comp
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
/// Prompt tokens that go through the layers together, unless the caller asks otherwise.
/// Measured on a GeForce RTX 5080 and on Intel integrated graphics: 256 is 30-50% faster per
/// token than 64, and 512 adds little.
pub const DEFAULT_BATCH: usize = 256;
/// A prompt of at least this many tokens is worth the thorough form of `GpuEngine::tune_gemm`.
/// It costs about as much as one to several full batches, and on the two cards it was tried
/// on it made the batches after it 0 to 15% faster, so a shorter prompt is better off with
/// the quick form.
pub const TUNE_WORTH_TOKENS: usize = 4096;
/// A prompt of at least this many tokens is worth the quick form.
pub const TUNE_QUICK_TOKENS: usize = 64;
/// A batch expected to take longer than this is sent to the card in several submissions, each
/// expected to take no longer, so that none keeps the card busy for long: Windows resets a
/// card that does not answer for two seconds. No more submissions are made than that takes:
/// on a GeForce RTX 5080 a batch of the 7B model in 56 submissions of half a layer took 9%
/// longer than in one, and 35% longer with a kernel variant the card likes less.
const SUBMISSION_MS: f64 = 400.0;
/// The time of a batch is first guessed as this many times the matrix products `tune_gemm`
/// timed one by one: the rest of a layer's work and the products' cost next to each other
/// come on top.
const BATCH_OVER_PRODUCTS: f64 = 1.25;
/// A stretch of layers `tune_gemm` runs as a batch runs them, to compare two choices of
/// kernels where it counts, is kept to about this long, and to this many layers.
const TRIAL_MS: f64 = 200.0;
const TRIAL_LAYERS: usize = 6;
/// A larger kernel variant replaces a smaller one in the thorough search only when it is
/// faster by more than this: timed alone the two are often level, and inside a batch the
/// larger one is then the slower.
const GEMM_CLEARLY_FASTER: f64 = 0.97;
/// The variants of gemm.comp the attention scores of a batch may use (a full batch takes the
/// last one), see `gemm_variant_for`.
const HEADS_VARIANTS: [Variant; 3] = [Variant::float(4, 1), Variant::float(8, 1), Variant::float(16, 1)];
/// The attention scores of a batch take one float per token, head and position. They are kept
/// to about this many floats: a batch whose scores would take more goes through attention a
/// few tokens at a time.
const SCORE_FLOATS: u64 = 8 << 20;

/// What the caller may choose about an engine.
#[derive(Clone, Copy)]
pub struct EngineOptions {
    /// Target size of one weights segment (SEGMENT_BYTES unless testing).
    pub segment_bytes: u64,
    /// The most prompt tokens to put through the layers together; 0 or 1 feeds them one by one.
    pub batch: usize,
    /// The batch kernel variant to use for every matrix (a matrix whose format the 8-bit kernel
    /// does not read gets gemm.comp of the same size). None leaves the choice to the engine: a
    /// first guess, and what `GpuEngine::tune_gemm` measures.
    pub gemm_variant: Option<Variant>,
    /// Multiply a batch in 32-bit floats only: no matrix blocks, which round the weights and
    /// the inputs to 16-bit floats, and no 8-bit kernel, which rounds the inputs to 8 bits.
    pub exact: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self { segment_bytes: SEGMENT_BYTES, batch: DEFAULT_BATCH, gemm_variant: None, exact: false }
    }
}

/// The batch kernel variant used until something is measured: on a GeForce RTX 5080 and on
/// Intel integrated graphics it was the fastest or within a fifth of the fastest for every
/// matrix shape of the models tried.
const GEMM_GUESS: Variant = Variant::float(16, 2);
/// A variant that asks little of a card: few sums to keep in registers. The quick form of
/// `GpuEngine::tune_gemm` times it against the guess, because a variant too large for a card's
/// registers runs several times slower there, and which ones are too large differs by card.
/// The same two sizes of the 8-bit kernel are timed too.
const GEMM_MODEST: Variant = Variant::float(8, 1);
/// A third size the quick form times for the 8-bit kernel: on Intel integrated graphics the
/// thorough search chose it for four of the six matrix shapes of Qwen2.5 0.5B, and for the
/// down matrices of the 7B.
const INT8_QUICK_ALSO: Variant = Variant::int8(16, 1);

/// A kernel that rounds (matrix blocks, the weights and the inputs to 16-bit floats; the 8-bit
/// kernel, the inputs to 8-bit integers) replaces an exact one only when it takes less than
/// this much of the exact one's time.
const ROUNDING_CLEARLY_FASTER: f64 = 0.9;
/// The 8-bit kernel replaces matrix blocks only when it takes less than this much of their
/// time: it rounds the inputs more coarsely. On Qwen2.5 0.5B and 7B the token scores of a
/// prompt moved from the exact ones by up to 1.2 with it, and by up to 0.03 with matrix blocks.
const INT8_CLEARLY_FASTER: f64 = 0.75;
/// Tiles are tried from the largest down, and a smaller one replaces a larger only when it
/// takes less than this much of its time. On a GeForce RTX 5080 the smallest and the largest
/// tile timed level on the widest matrices of a 7B model, product by product, and a batch
/// with the smallest took 40% longer.
const TILE_CLEARLY_FASTER: f64 = 0.95;

/// A way of multiplying a matrix by a vector is not timed with care when one quick run of it
/// took this many times as long as the best way found so far.
const TUNE_HOPELESS: f64 = 1.5;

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

/// The workgroups of a matrix-times-vector product: one per at_once * 64 / threads rows, in two
/// dimensions when there are more than `max_x` of them.
pub fn gemv_groups(rows: u32, threads: u32, at_once: u32, max_x: u32) -> (u32, u32, u32) {
    let total = rows.div_ceil(64 / threads * at_once).max(1);
    let x = total.min(max_x.max(1));
    (x, total.div_ceil(x), 1)
}

/// The workgroups of a matrix-times-batch product: x = groups of tokens, y = 64 threads of
/// `variant.rows` rows each, or a tile of that many rows.
pub fn gemm_groups(tokens: u32, rows: u32, variant: Variant) -> (u32, u32, u32) {
    let rows_per_group = if variant.kind == Kind::Blocks { variant.rows } else { 64 * variant.rows };
    (tokens.div_ceil(variant.tokens).max(1), rows.div_ceil(rows_per_group).max(1), 1)
}

/// The workgroups of quantize.comp for `tokens` vectors of `k` values.
pub fn quantize_groups(k: u32, tokens: u32) -> (u32, u32, u32) {
    ((k / 32).div_ceil(64).max(1), tokens.max(1), 1)
}

/// The numbers of dispatches a matrix with long rows may be multiplied in by gemm.comp.
pub const GEMM_PIECE_CHOICES: [u32; 5] = [1, 2, 4, 8, 16];
/// The fewest values of a row one of those dispatches should take.
const GEMM_PIECE_VALUES: u32 = 1024;

/// The part of every row (first block, blocks) that dispatch `piece` of `pieces` takes.
pub fn gemm_piece(blocks: u32, pieces: u32, piece: u32) -> (u32, u32) {
    let at = |i: u32| (i as u64 * blocks as u64 / pieces as u64) as u32;
    (at(piece), at(piece + 1) - at(piece))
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
    /// Invocations that share one set of rows in gemv.comp.
    threads: u32,
    /// Rows one invocation of gemv.comp multiplies at once.
    at_once: u32,
    /// The batch kernel for this matrix.
    variant: Variant,
    /// Dispatches the batch kernel multiplies this matrix in, each taking a part of every row.
    pieces: u32,
    ty: TensorType,
}

impl MatRef {
    fn same_shape(&self, other: &MatRef) -> bool {
        (self.ty, self.rows, self.blocks) == (other.ty, other.rows, other.blocks)
    }
}

/// One matrix shape of the model and the batch kernel variant chosen for it.
pub struct TunedBatchShape {
    pub format: TensorType,
    pub rows: u32,
    pub cols: u32,
    /// The chosen variant.
    pub variant: Variant,
    /// Dispatches the rows are split over, each taking a part of every row.
    pub pieces: u32,
    /// Every variant tried, in one dispatch, and its milliseconds per product of a full batch.
    pub tried: Vec<(Variant, f64)>,
    /// Every number of dispatches tried with the variant the search settled on.
    pub tried_pieces: Vec<(u32, f64)>,
}

/// What `GpuEngine::tune_gemm` chose.
pub struct BatchTuning {
    pub shapes: Vec<TunedBatchShape>,
    /// Set when the kernels chosen shape by shape were also run on whole layers against
    /// another choice; `shapes` holds the faster of the two.
    pub trial: Option<LayerTrial>,
}

/// The first layers of the model run for a full batch, as a prompt runs them, with the
/// kernels a thorough search chose shape by shape and with another choice, the quick form's.
pub struct LayerTrial {
    pub layers: usize,
    pub chosen_ms: f64,
    pub other_ms: f64,
    /// What the other choice was, in words.
    pub other: &'static str,
}

/// Two choices of batch kernels that take turns at the first full batches of a prompt long
/// enough for all of them; the one that took less time stays. The work has to be done anyway,
/// and nothing shorter ranks tiles of matrix blocks reliably: on a GeForce RTX 5080 tiles of 32
/// tokens by 64 rows were the fastest for most matrices of a 7B model timed alone and level with
/// larger ones over its first 6 layers, while whole batches with them took 12% longer.
struct Contest {
    /// The kernel and the number of dispatches of every matrix of the layers, in the order of
    /// `GpuEngine::for_each_layer_matrix`: as chosen shape by shape, and with the largest tile
    /// wherever a tile was chosen.
    sides: [Vec<(Variant, u32)>; 2],
    largest: Variant,
    /// Milliseconds of the batches run so far, in the order of `TURNS`.
    ms: Vec<f64>,
}

impl Contest {
    /// Whose turn each batch is. A batch takes longer the further into the context it is, and
    /// in this order that weighs on both sides alike.
    const TURNS: [usize; 4] = [0, 1, 1, 0];

    /// None when both sides would be the same.
    fn new(chosen: Vec<(Variant, u32)>, largest: Variant) -> Option<Self> {
        let other: Vec<_> = chosen.iter().map(|k| if k.0.kind == Kind::Blocks { (largest, 1) } else { *k }).collect();
        (other != chosen).then(|| Self { sides: [chosen, other], largest, ms: Vec::new() })
    }

    /// The side the next batch goes to; None once every turn is over.
    fn turn(&self) -> Option<usize> {
        Self::TURNS.get(self.ms.len()).copied()
    }

    /// Milliseconds of all the batches of a side.
    fn total(&self, side: usize) -> f64 {
        self.ms.iter().zip(Self::TURNS).filter(|(_, turn)| *turn == side).map(|(ms, _)| ms).sum()
    }

    fn winner(&self) -> usize {
        usize::from(self.total(1) < self.total(0))
    }
}

/// What came of comparing two choices of batch kernels on a prompt's own batches.
pub struct ContestResult {
    /// Tokens of the prompt each choice went over.
    pub tokens: usize,
    pub chosen_ms: f64,
    /// With tiles of `largest` wherever tiles of matrix blocks were chosen.
    pub largest_ms: f64,
    pub largest: Variant,
}

/// Of two variants of gemm.comp (or of gemm_int8.comp) and their times, the one that takes
/// fewer values per invocation, unless the other is clearly faster.
fn prefer(a: (Variant, f64), b: (Variant, f64)) -> (Variant, f64) {
    let (small, large) = if a.0.tokens * a.0.rows <= b.0.tokens * b.0.rows { (a, b) } else { (b, a) };
    if large.1 < small.1 * GEMM_CLEARLY_FASTER { large } else { small }
}

/// Times a variant of a batch kernel for one matrix shape (milliseconds per product).
type Timer<'a> = dyn FnMut(Variant) -> Res<f64> + 'a;

/// The search of `GpuEngine::tune_gemm` through the sizes of gemm.comp or gemm_int8.comp: the
/// number of tokens with one row per invocation (4 only when 8 were not slower than 16), then
/// two rows with that many tokens and with twice as many, then four rows if two were better.
fn search_sizes(kind: Kind, timed: &mut Timer) -> Res<(Variant, f64)> {
    let v = |tokens, rows| Variant { kind, tokens, rows };
    let (ms16, ms8, ms32) = (timed(v(16, 1))?, timed(v(8, 1))?, timed(v(32, 1))?);
    let mut best = prefer(prefer((v(8, 1), ms8), (v(16, 1), ms16)), (v(32, 1), ms32));
    if ms8 <= ms16 {
        best = prefer(best, (v(4, 1), timed(v(4, 1))?));
    }
    for rows in [2, 4] {
        let tokens = best.0.tokens;
        let mut improved = false;
        for variant in [v(tokens, rows), v(tokens * 2, rows)].into_iter().filter(|v| v.known()) {
            let chosen = prefer(best, (variant, timed(variant)?));
            improved |= chosen.0 != best.0;
            best = chosen;
        }
        if !improved {
            break;
        }
    }
    Ok(best)
}

/// The quick form's choice of a kind: the fastest of the first guess, the modest variant and,
/// for the 8-bit kernel, `INT8_QUICK_ALSO`; on a tie the one tried first.
fn quick_size(kind: Kind, timed: &mut Timer) -> Res<(Variant, f64)> {
    let mut sizes = vec![GEMM_GUESS.as_kind(kind), GEMM_MODEST.as_kind(kind)];
    if kind == Kind::Int8 {
        sizes.push(INT8_QUICK_ALSO);
    }
    let mut fastest: Option<(Variant, f64)> = None;
    for variant in sizes {
        let ms = timed(variant)?;
        if fastest.is_none_or(|f| ms < f.1) {
            fastest = Some((variant, ms));
        }
    }
    Ok(fastest.expect("there is a size to try"))
}

/// The tiles of matrix blocks the quick form of `GpuEngine::tune_gemm` times, out of all those
/// the card runs, which come from the largest down: the largest and the smallest where the card
/// runs even the largest of `BLOCK_VARIANTS`, and every one of them where it does not. AMD's
/// driver for Windows gives a workgroup 32 KB of shared memory and the largest tile takes 47;
/// which of the others suits such a card best has to be measured there.
fn quick_tiles(tiles: &[Variant]) -> Vec<Variant> {
    match tiles {
        [first, .., last] if (first.tokens, first.rows) == BLOCK_VARIANTS[0] => vec![*first, *last],
        _ => tiles.to_vec(),
    }
}

/// Of some tiles of matrix blocks, the first, unless a later one is clearly faster.
fn fastest_tile(tiles: &[Variant], timed: &mut Timer) -> Res<Option<(Variant, f64)>> {
    let mut fastest: Option<(Variant, f64)> = None;
    for variant in tiles.iter().copied() {
        let ms = timed(variant)?;
        if fastest.is_none_or(|f| ms < f.1 * TILE_CLEARLY_FASTER) {
            fastest = Some((variant, ms));
        }
    }
    Ok(fastest)
}

/// Of the two kernels that round, matrix blocks unless the 8-bit kernel is clearly faster.
fn rounding_choice(tiles: Option<(Variant, f64)>, int8: Option<(Variant, f64)>) -> Option<(Variant, f64)> {
    match (tiles, int8) {
        (Some(tiles), Some(int8)) => Some(if int8.1 < tiles.1 * INT8_CLEARLY_FASTER { int8 } else { tiles }),
        (tiles, int8) => tiles.or(int8),
    }
}

/// One matrix shape of the model and the way of multiplying it measured to be fastest.
pub struct TunedShape {
    pub format: TensorType,
    pub rows: u32,
    pub cols: u32,
    /// Invocations that share one set of rows.
    pub threads: u32,
    /// Rows one invocation multiplies at once.
    pub at_once: u32,
    /// Milliseconds per product with that choice.
    pub ms: f64,
    /// The first guess (`gemv_threads`, one row at once) and its milliseconds per product.
    pub guess: u32,
    pub guess_ms: f64,
    /// For the gate and up matrices of the feed-forward blocks, when one dispatch can multiply
    /// both: the best (threads, rows of each at once) of that and its milliseconds, to compare
    /// with twice `ms`. The engine uses the pair where it is not slower.
    pub pair: Option<(u32, u32, f64)>,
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
    /// Set when one dispatch multiplies the gate and the up matrix together and applies the
    /// activation: (invocations per set of rows, rows of each matrix per invocation).
    ffn_pair: Option<(u32, u32)>,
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
    /// The same working vectors for a batch: token t's start t vector lengths after the first's.
    bx: u32,
    bh: u32,
    bq: u32,
    bmixed: u32,
    bgate: u32,
    bup: u32,
    /// Attention scores of `attn_tokens` tokens: one row per token and head.
    bscores: u32,
    /// One input of a batch's products as quantize.comp writes it for gemm_int8.comp, room for
    /// the widest: the bytes (in words) and the scales and sums. Empty when the 8-bit kernel
    /// is not used on this device.
    bqx: u32,
    bqd: u32,
    len: u32,
}

/// What a group of dispatches does, for the time breakdown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Embed,
    Norm,
    Quantize,
    AttnProject,
    Rope,
    Scores,
    Mix,
    Attend,
    AttnOut,
    FfnIn,
    Activation,
    FfnOut,
    Output,
    Readback,
}

impl Stage {
    pub const ALL: [Stage; 14] = [
        Stage::Embed,
        Stage::Norm,
        Stage::Quantize,
        Stage::AttnProject,
        Stage::Rope,
        Stage::Scores,
        Stage::Mix,
        Stage::Attend,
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
            Stage::Quantize => "inputs rounded to 8 bits",
            Stage::AttnProject => "attention: query/key/value matrices",
            Stage::Rope => "attention: rotary positions",
            Stage::Scores => "attention: scores",
            Stage::Mix => "attention: softmax and mix",
            Stage::Attend => "attention: scores, softmax and mix",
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
    /// A normalisation of a batch, which starts each half of a layer: a long batch may be
    /// submitted in pieces that end just before these.
    cut: bool,
}

/// Where the time of one token, or of one batch of prompt tokens, goes: measured by
/// `GpuEngine::profile` and `GpuEngine::profile_batch`.
pub struct ProfileReport {
    /// The position the token, or the first token of the batch, was measured at (attention
    /// cost grows with it).
    pub position: usize,
    /// Tokens measured together: 1, or the size of the batch.
    pub tokens: usize,
    /// Median time of an empty submission, microseconds; already subtracted below.
    pub empty_us: f64,
    /// Median time of the whole token or batch, milliseconds.
    pub total_ms: f64,
    /// Submissions the whole token or batch went to the card in: one, unless that would keep
    /// a slow card busy for too long (see `SUBMISSION_MS`).
    pub submissions: usize,
    /// Median time of each stage alone (all its layers together), milliseconds.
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
        // every matrix starts at a multiple of four words, so a shader can read four at a time
        let target = self.target_words.min(self.max_words);
        if self.segments.last().is_none_or(|used| *used > 0 && used.next_multiple_of(4) + words > target) {
            self.segments.push(0);
        }
        let segment = self.segments.len() - 1;
        let word = self.segments[segment].next_multiple_of(4);
        self.segments[segment] = word + words;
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
            at_once: 1,
            variant: GEMM_GUESS,
            pieces: 1,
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
    /// The attention of one token with a small workgroup per head and with a large one, and
    /// the positions up to which the small one is used: its size, one position per thread.
    /// More threads share out a long context better and cost a little when it is short.
    p_attn: [usize; 2],
    attn_small: u32,
    p_silu: usize,
    p_gemv: Vec<(TensorType, u32, bool, usize)>,
    /// The work of one token recorded once, without and with the scores of the next token,
    /// and the attention pipeline it was recorded with: made when first needed, made again
    /// when the context outgrows the small attention kernel, dropped when the kernels chosen
    /// for the matrices change.
    recorded: [Option<(usize, Recorded)>; 2],
    /// Format, variant, pipeline.
    p_gemm: Vec<(TensorType, Variant, usize)>,
    /// Variant, pipeline: gemm.comp with the key/value cache as its matrix (attention scores).
    p_heads: Vec<(Variant, usize)>,
    p_softmax: usize,
    p_mix_batch: usize,
    /// quantize.comp, where the 8-bit kernel may be used.
    p_quantize: Option<usize>,
    /// The most tokens of a prompt that go through the layers together (0: one by one).
    batch: usize,
    /// The batch kernel variant forced on every matrix, when the caller chose one.
    gemm_forced: Option<Variant>,
    /// Tokens of a batch whose attention scores fit in the state at once.
    attn_tokens: usize,
    /// Milliseconds per token the last batch took, to decide how the next one is submitted.
    batch_ms_per_token: Option<f64>,
    /// Two choices of batch kernels to compare on the batches of a long enough prompt, or
    /// already compared.
    contest: Option<Contest>,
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
    pub fn new(gpu: Gpu, info: &DeviceInfo, gguf: &Gguf, cfg: &Config, n_ctx: usize, opts: EngineOptions) -> Res<Self> {
        if info.max_push_constant_bytes < 64 {
            return Err(format!("{} allows too few push constant bytes", info.name));
        }
        if let Some(v) = opts.gemm_variant.filter(|v| !v.known()) {
            return Err(format!("there is no batch kernel {}", v.name()));
        }
        if let Some(v) = opts.gemm_variant.filter(|v| !variant_fits(*v, info)) {
            return Err(match v.kind {
                Kind::Int8 => format!("{} has no hardware 8-bit dot product for the kernel {}", info.name, v.name()),
                _ => format!("{} cannot run the matrix-block kernel {}", info.name, v.name()),
            });
        }
        if let (true, Some(_)) = (opts.exact, opts.gemm_variant.filter(|v| v.kind != Kind::Float)) {
            return Err("an exact run multiplies in 32-bit floats only: no matrix blocks and no 8-bit kernel".into());
        }
        let (e, ff, kv) = (cfg.n_embd, cfg.n_ff, cfg.kv_dim());
        // The batch shaders read four values at a time, so every vector length must be a
        // multiple of 4. The state holds whole groups of gemm.comp's tokens.
        let per = GEMM_MAX_TOKENS;
        let mut batch = if opts.batch < 2 { 0 } else { opts.batch.min(n_ctx).div_ceil(per) * per };
        if batch > 0 && (cfg.head_dim % 4 != 0 || e % 4 != 0 || ff % 4 != 0) {
            eprintln!("batch: this model's vector sizes are not multiples of 4, the prompt goes one token at a time");
            batch = 0;
        }
        // the 8-bit kernel: where the card has the dot product in hardware, the caller did not
        // ask for exact arithmetic or another kernel, and the inputs split into 32-value pieces
        let int8 = batch > 0
            && !opts.exact
            && int8_ready(info)
            && opts.gemm_variant.is_none_or(|v| v.kind == Kind::Int8)
            && e % 32 == 0
            && ff % 32 == 0;
        if let (true, false, Some(v)) = (batch > 0, int8, opts.gemm_variant.filter(|v| v.kind == Kind::Int8)) {
            return Err(format!("the kernel {} needs vectors of a multiple of 32 values, this model's are not", v.name()));
        }
        let score_row = n_ctx.div_ceil(4) * 4;
        // whole groups of the batch kernel's tokens where that many fit, so that a group of
        // queries never starts in the middle of the batch's last group
        let fit = (SCORE_FLOATS / (cfg.n_head * score_row) as u64).max(1) as usize;
        let attn_tokens = batch.min(if fit >= per { fit / per * per } else { fit });

        // 1. the plan: where everything goes and how much memory it takes
        let mut plan = WeightPlan {
            gguf,
            items: Vec::new(),
            segments: Vec::new(),
            max_words: info.max_buffer_bytes / 4,
            target_words: (opts.segment_bytes / 4).max(1),
            file_bytes: 0,
            values: 0,
        };
        // the first four words are the step record: the token being computed and its position
        let mut params: Vec<f32> = vec![0.0; 4];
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
                ffn_pair: None,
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

        let mut next = 0u64;
        let mut region = |len: usize| -> u32 {
            let offset = next;
            next += (len as u64).div_ceil(4) * 4;
            offset.min(u32::MAX as u64) as u32 // a state this large is refused just below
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
            bx: region(batch * e),
            bh: region(batch * e),
            bq: region(batch * e),
            bmixed: region(batch * e),
            bgate: region(batch * ff),
            bup: region(batch * ff),
            bscores: region(attn_tokens * cfg.n_head * score_row),
            // a word of bytes for every 4 values, a scale and a sum for every 32
            bqx: region(if int8 { batch * e.max(ff) / 4 } else { 0 }),
            bqd: region(if int8 { batch * e.max(ff) / 16 } else { 0 }),
            len: 0,
        };
        if next > u32::MAX as u64 || next * 4 > info.max_buffer_bytes {
            return Err("the working state is too large for one buffer on this device: use a smaller context or batch".into());
        }
        let map = StateMap { len: next as u32, ..map };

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
            "memory: + cache {:.0} MB ({} tokens) + state {:.1} MB (batches of {}) + params {:.1} MB = {:.0} MB on the device",
            mb(cache_bytes),
            n_ctx,
            mb(state_bytes),
            batch.max(1),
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
            p_attn: [0, 0],
            attn_small: 0,
            p_silu: 0,
            p_gemv: Vec::new(),
            recorded: [None, None],
            p_gemm: Vec::new(),
            p_heads: Vec::new(),
            p_softmax: 0,
            p_mix_batch: 0,
            p_quantize: None,
            batch,
            gemm_forced: opts.gemm_variant,
            attn_tokens,
            batch_ms_per_token: None,
            contest: None,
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

        engine.p_embed = engine.add_pipeline(embed_shader(engine.embd.ty).ok_or("no shader for the embedding format")?, 4)?;
        engine.p_rmsnorm = engine.add_pipeline(shader!("rmsnorm"), 6)?;
        engine.p_rope = engine.add_pipeline(shader!("rope"), 8)?;
        // attention of one token: a workgroup per head, of 256 threads while every position
        // has a thread of its own, and beyond that as large as the device runs, up to 1024
        // threads; a thread needs 20 bytes of shared memory, and the workgroup 64 more
        let fits = |l: &u32| *l <= info.max_workgroup_invocations && 20 * l + 64 <= info.max_shared_memory_bytes;
        let large = [1024u32, 512, 256].into_iter().find(fits).unwrap_or(128);
        let small = large.min(256);
        if cfg.head_dim % 4 != 0 || cfg.head_dim > 4 * small as usize {
            return Err(format!("attention heads of {} values are not supported on this device", cfg.head_dim));
        }
        let p_small = engine.add_pipeline_spec(shader!("attn"), 12, &[small])?;
        let p_large = if large > small { engine.add_pipeline_spec(shader!("attn"), 12, &[large])? } else { p_small };
        (engine.p_attn, engine.attn_small) = ([p_small, p_large], small);
        engine.p_silu = engine.add_pipeline(shader!("silu_mul"), 3)?;
        for ty in formats {
            for rows in GEMV_ROWS {
                for pair in [false, true] {
                    let spirv =
                        gemv_shader(ty, rows, pair).ok_or_else(|| format!("no shader for the weight format {}", ty.name()))?;
                    let index = engine.add_pipeline(spirv, if pair { 10 } else { 9 })?;
                    engine.p_gemv.push((ty, rows, pair, index));
                }
            }
        }
        if engine.batch > 0 {
            for variant in HEADS_VARIANTS {
                let spirv = heads_shader(variant).ok_or("no attention shader for a batch")?;
                let index = engine.add_pipeline_over(spirv, 16, true)?;
                engine.p_heads.push((variant, index));
            }
            engine.p_softmax = engine.add_pipeline(shader!("attn_softmax"), 5)?;
            engine.p_mix_batch = engine.add_pipeline(shader!("attn_mix_batch"), 10)?;
            // the output matrix is only ever multiplied by one token
            let mut formats: Vec<TensorType> = Vec::new();
            for layer in &engine.layers {
                formats.extend([layer.wq, layer.wk, layer.wv, layer.wo, layer.w_gate, layer.w_up, layer.w_down].map(|m| m.ty));
            }
            formats.sort();
            formats.dedup();
            if int8 && formats.iter().any(|ty| int8_format(*ty)) {
                engine.p_quantize = Some(engine.add_pipeline(quantize_shader(), 6)?);
            }
            let int8_spec = int8_spec(info);
            for ty in formats {
                // a forced variant still needs its smaller relatives for short batches
                let forced = opts.gemm_variant.map(|v| v.for_format(ty));
                let wanted = |v: &Variant| {
                    forced.is_none_or(|only| v.kind == only.kind && v.tokens <= only.tokens && v.rows <= only.rows)
                };
                let floats = GEMM_VARIANTS.map(|(t, r)| Variant::float(t, r));
                let blocks = BLOCK_VARIANTS.map(|(t, r)| Variant::blocks(t, r));
                let blocks = blocks.into_iter().filter(|v| !opts.exact && variant_fits(*v, info));
                let with_int8 = engine.p_quantize.is_some() && int8_format(ty);
                let int8s = GEMM_VARIANTS.map(|(t, r)| Variant::int8(t, r));
                let int8s = int8s.into_iter().filter(|_| with_int8);
                let variants: Vec<Variant> = floats.into_iter().chain(blocks).chain(int8s).filter(wanted).collect();
                for variant in variants {
                    let spirv = gemm_shader(ty, variant)
                        .ok_or_else(|| format!("no batch shader {} for the weight format {}", variant.name(), ty.name()))?;
                    let spec: &[u32] = if variant.kind == Kind::Int8 { &int8_spec } else { &[] };
                    let index =
                        engine.add_pipeline_full(spirv, gemm_push_values(variant), false, gemm_subgroup(variant), spec)?;
                    engine.p_gemm.push((ty, variant, index));
                }
            }
            if let Some(variant) = opts.gemm_variant {
                engine.for_each_layer_matrix(|mat| mat.variant = variant.for_format(mat.ty));
            }
        }
        Ok(engine)
    }

    /// The most prompt tokens that go through the layers together (0: one at a time).
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Creates a pipeline with one descriptor set per weights segment and returns its index.
    fn add_pipeline(&mut self, spirv: &[u8], push_values: u32) -> Res<usize> {
        self.add_pipeline_over(spirv, push_values, false)
    }

    /// The same, or with `keys_as_weights` a pipeline with a single descriptor set whose weights
    /// binding is the key/value cache: attention scores are a product with the stored keys.
    fn add_pipeline_over(&mut self, spirv: &[u8], push_values: u32, keys_as_weights: bool) -> Res<usize> {
        self.add_pipeline_with(spirv, push_values, keys_as_weights, None)
    }

    /// The same, for a shader that must run in full subgroups of `subgroup` threads.
    fn add_pipeline_with(&mut self, spirv: &[u8], push_values: u32, keys_as_weights: bool, subgroup: Option<u32>) -> Res<usize> {
        self.add_pipeline_full(spirv, push_values, keys_as_weights, subgroup, &[])
    }

    /// A pipeline of a shader with specialization constants 0..n.
    fn add_pipeline_spec(&mut self, spirv: &[u8], push_values: u32, spec: &[u32]) -> Res<usize> {
        self.add_pipeline_full(spirv, push_values, false, None, spec)
    }

    fn add_pipeline_full(
        &mut self,
        spirv: &[u8],
        push_values: u32,
        keys_as_weights: bool,
        subgroup: Option<u32>,
        spec: &[u32],
    ) -> Res<usize> {
        let n = self.n_segments;
        let sets = if keys_as_weights { 1 } else { n };
        let pipeline = self.dev.pipeline(spirv, spec, 4, subgroup, push_values * 4, sets as u32)?;
        for set in 0..sets {
            let b = &self.buffers;
            let weights = if keys_as_weights { &b[n + 2] } else { &b[set] };
            self.dev.bind(&pipeline, set, &[weights, &b[n], &b[n + 1], &b[n + 2]]);
        }
        self.pipelines.push(pipeline);
        Ok(self.pipelines.len() - 1)
    }

    /// Calls `f` on every matrix that goes through gemv.comp.
    fn for_each_gemv(&mut self, mut f: impl FnMut(&mut MatRef)) {
        f(&mut self.output);
        self.for_each_layer_matrix(f);
    }

    /// Calls `f` on every matrix of the layers: the ones a batch goes through gemm.comp with.
    fn for_each_layer_matrix(&mut self, mut f: impl FnMut(&mut MatRef)) {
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

    /// Measures, for every distinct matrix shape of the model, which way of running gemv.comp is
    /// fastest on this card (how many rows an invocation multiplies at once and how many
    /// invocations share them) and uses that from now on. For the gate and up matrices of the
    /// feed-forward blocks it also measures the kernel that multiplies both in one dispatch,
    /// and uses it where it is not slower than the two apart. Runs on the real weights before
    /// generation starts; the scratch vectors it writes are overwritten by the first token.
    ///
    /// A candidate is timed by running the products of several matrices of that shape (from
    /// different layers) in one submission: as many as hold 256 MB, so that the weights come
    /// from video memory as they do in real use. Fewer would stay in the card's cache and
    /// favour the wrong choice. A candidate that one quick run shows to be far behind the best
    /// so far is dropped; the others are repeated three times and the fastest run is kept; the
    /// cost of an empty submission is taken off.
    pub fn tune_gemv(&mut self) -> Res<Vec<TunedShape>> {
        // every matrix, grouped by shape in order of first appearance; of each shape as many as
        // make up SAMPLE_BYTES, so that a pass over them does not fit in the card's cache
        const SAMPLE_BYTES: u64 = 256 << 20;
        let bytes = |mat: &MatRef| mat.rows as u64 * mat.blocks as u64 * mat.block_words as u64 * 4;
        let enough = |mat: &MatRef| (SAMPLE_BYTES.div_ceil(bytes(mat).max(1)) as usize).max(1);
        let mut shapes: Vec<Vec<MatRef>> = Vec::new();
        self.for_each_gemv(|mat| match shapes.iter_mut().find(|group| group[0].same_shape(mat)) {
            Some(group) if group.len() < enough(mat) => group.push(*mat),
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

        // the fastest (threads, rows at once) of a kernel and its milliseconds per product, and
        // the first guess's; `time(at_once, threads, rounds)` runs `rounds` passes over `sample`
        // products
        let search = |parts: u32, sample: usize, guess: u32, time: &dyn Fn(u32, u32, u32) -> Res<f64>| -> Res<((u32, u32), f64, f64)> {
            let (mut best, mut best_ms, mut guess_ms) = ((guess, 1), f64::INFINITY, f64::NAN);
            for at_once in GEMV_ROWS {
                for threads in GEMV_THREAD_CHOICES.into_iter().filter(|t| *t <= gemv_max_threads(parts)) {
                    time(at_once, threads, 1)?; // the warm-up for this choice
                    let first = time(at_once, threads, 1)?;
                    let is_guess = (threads, at_once) == (guess, 1);
                    if first > best_ms * TUNE_HOPELESS && !is_guess {
                        continue;
                    }
                    // enough passes for about 1.5 ms of work per submission, so timing noise stays small;
                    // a long measurement is already steady, so it is not repeated
                    let pass_ms = first * sample as f64;
                    let rounds = ((1.5 / pass_ms.max(1e-3)).ceil() as u32).clamp(1, 64);
                    let repeats = if pass_ms > 5.0 { 1 } else { 3 };
                    let mut ms = if rounds == 1 { first } else { f64::INFINITY };
                    for _ in 0..repeats {
                        ms = ms.min(time(at_once, threads, rounds)?);
                    }
                    if is_guess {
                        guess_ms = ms;
                    }
                    if ms < best_ms {
                        (best, best_ms) = ((threads, at_once), ms);
                    }
                }
            }
            Ok((best, best_ms, guess_ms))
        };

        let mut tuned = Vec::with_capacity(shapes.len());
        for group in shapes {
            let shape = group[0];
            let guess = shape.threads;
            let mut entry = TunedShape {
                format: shape.ty,
                rows: shape.rows,
                cols: shape.cols,
                threads: guess,
                at_once: 1,
                ms: f64::NAN,
                guess,
                guess_ms: f64::NAN,
                pair: None,
            };
            if shape.cols > x_len || shape.rows > dst_len {
                // no scratch space large enough: keep the guess
                tuned.push(entry);
                continue;
            }
            // milliseconds per product: `rounds` passes over every matrix of the shape
            let time = |at_once: u32, threads: u32, rounds: u32| -> Res<f64> {
                let pipeline = self.gemv_pipeline(shape.ty, at_once, false);
                let groups = gemv_groups(shape.rows, threads, at_once, MAX_GROUPS_X);
                let elapsed = self.dev.record(|r| {
                    for _ in 0..rounds {
                        for mat in &group {
                            let push = words(&[mat.word, x, dst, 0, mat.rows, mat.blocks, 0, threads, 0]);
                            r.dispatch(&self.pipelines[pipeline], mat.segment as usize, &push, groups);
                            r.barrier();
                        }
                    }
                })?;
                let products = rounds as f64 * group.len() as f64;
                Ok((elapsed.as_secs_f64() * 1e3 - empty_ms).max(0.0) / products)
            };
            let (best, ms, guess_ms) = search(shape.parts, group.len(), guess, &time)?;
            (entry.threads, entry.at_once, entry.ms, entry.guess_ms) = (best.0, best.1, ms, guess_ms);

            // the gate and up matrices of this shape that one dispatch can multiply together:
            // those of a layer that are alike and in the same buffer
            let pairs: Vec<(MatRef, MatRef)> = self
                .layers
                .iter()
                .filter(|l| l.w_gate.same_shape(&shape) && l.w_up.same_shape(&shape) && l.w_gate.segment == l.w_up.segment)
                .map(|l| (l.w_gate, l.w_up))
                .take(enough(&shape).div_ceil(2))
                .collect();
            if !pairs.is_empty() {
                let time = |at_once: u32, threads: u32, rounds: u32| -> Res<f64> {
                    let pipeline = self.gemv_pipeline(shape.ty, at_once, true);
                    let groups = gemv_groups(shape.rows, threads, at_once, MAX_GROUPS_X);
                    let elapsed = self.dev.record(|r| {
                        for _ in 0..rounds {
                            for (gate, up) in &pairs {
                                let push = words(&[gate.word, x, dst, 0, gate.rows, gate.blocks, 0, threads, 0, up.word]);
                                r.dispatch(&self.pipelines[pipeline], gate.segment as usize, &push, groups);
                                r.barrier();
                            }
                        }
                    })?;
                    let products = rounds as f64 * pairs.len() as f64;
                    Ok((elapsed.as_secs_f64() * 1e3 - empty_ms).max(0.0) / products)
                };
                let (best, ms, _) = search(shape.parts, pairs.len(), guess, &time)?;
                entry.pair = Some((best.0, best.1, ms));
            }
            tuned.push(entry);
        }
        self.for_each_gemv(|mat| {
            if let Some(t) = tuned.iter().find(|t| (t.format, t.rows, t.cols) == (mat.ty, mat.rows, mat.cols)) {
                (mat.threads, mat.at_once) = (t.threads, t.at_once);
            }
        });
        self.forget_recorded();
        for layer in &mut self.layers {
            let (gate, up) = (layer.w_gate, layer.w_up);
            layer.ffn_pair = None;
            if gate.same_shape(&up) && gate.segment == up.segment {
                let shape = tuned.iter().find(|t| (t.format, t.rows, t.cols) == (gate.ty, gate.rows, gate.cols));
                if let Some((threads, at_once, _)) = shape.and_then(|t| t.pair.filter(|p| p.2 <= 2.0 * t.ms)) {
                    layer.ffn_pair = Some((threads, at_once));
                }
            }
        }
        Ok(tuned)
    }

    /// Chooses, for every distinct matrix shape of the layers, which batch kernel multiplies a
    /// full batch on this card and in how many dispatches, and uses that from now on. Where the
    /// balance lies depends on the shape, the batch and the card.
    ///
    /// The quick form only times the first guess against a modest variant, so that a card the
    /// guess is too large for does not run it. The thorough form searches, though not every
    /// combination: first the number of tokens with one row per invocation, then two rows with
    /// that many tokens and with twice as many, then four rows if two were better, and last
    /// the number of dispatches, doubling while it helps.
    ///
    /// Where the card has matrix blocks and the caller did not ask for exact arithmetic, the
    /// kernels of gemm_blocks.comp are timed too, those of `quick_tiles` in the quick form and
    /// all in the thorough one; where it has the 8-bit dot product, gemm_int8.comp's, the same
    /// two sizes as gemm.comp's and `INT8_QUICK_ALSO` in the quick form and the same search as
    /// gemm.comp's in the thorough one. The faster of the two kinds that round (matrix blocks
    /// unless the 8-bit kernel is clearly faster) replaces the exact choice when it is clearly
    /// faster.
    ///
    /// A product timed alone is not the whole truth: on a GeForce RTX 5080 the variants of 16
    /// and of 32 tokens came out level that way for the largest matrices, and a batch with the
    /// larger one took 7% longer in one submission and 40% longer in 56. So near ties go one
    /// set way (the smaller variant of gemm.comp, the larger tile of gemm_blocks.comp), and
    /// after a thorough search the kernels chosen shape by shape run the first layers as a
    /// prompt runs them against the quick form's choice, the faster of the two staying. Tiles of
    /// matrix blocks are then compared with the largest one on the prompt itself (`Contest`).
    ///
    /// Runs on the real weights before a prompt is fed; the scratch vectors and the cache
    /// entries it writes are overwritten by the first batch. On a slow card one run of a product
    /// is long enough to stand as its time; on a fast card it is run again over two matrices of
    /// the shape from different layers, repeated to about 2 ms of work, and the faster of two
    /// such runs is kept.
    pub fn tune_gemm(&mut self, thorough: bool) -> Res<BatchTuning> {
        if self.batch == 0 || self.gemm_forced.is_some() {
            return Ok(BatchTuning { shapes: Vec::new(), trial: None });
        }
        const SAMPLE: usize = 2;
        let mut shapes: Vec<Vec<MatRef>> = Vec::new();
        self.for_each_layer_matrix(|mat| match shapes.iter_mut().find(|group| group[0].same_shape(mat)) {
            Some(group) if group.len() < SAMPLE => group.push(*mat),
            Some(_) => {}
            None => shapes.push(vec![*mat]),
        });
        let (e, ff, n) = (self.cfg.n_embd as u32, self.cfg.n_ff as u32, self.batch as u32);
        let mut empty = Vec::with_capacity(50);
        for _ in 0..50 {
            empty.push(self.dev.record(|_| {})?.as_secs_f64() * 1e3);
        }
        empty.sort_by(|a, b| a.total_cmp(b));
        let empty_ms = empty[25];

        // one choice for a shape: the variant, the dispatches and the milliseconds of a product
        type Choice = (Variant, u32, f64);
        let mut tuned = Vec::with_capacity(shapes.len());
        let mut choices: Vec<(Choice, Choice)> = Vec::with_capacity(shapes.len()); // (chosen, what it is tried against)
        for group in shapes {
            let shape = group[0];
            // scratch: inputs from the batch's normalised or gate vectors, results over its queries or up vectors
            let (x, x_stride) = if shape.cols == ff { (self.map.bgate, ff) } else { (self.map.bh, e) };
            let (dst, dst_stride) = if shape.rows == ff { (self.map.bup, ff) } else { (self.map.bq, shape.rows) };
            if (shape.cols != ff && shape.cols != e) || (shape.rows != ff && shape.rows > e) {
                continue; // no scratch space of this shape: the first guess stays
            }
            // milliseconds per product of a full batch: `rounds` passes over `mats`; the 8-bit
            // kernel reads whatever lies in the space for its inputs, which takes as long
            let time = |variant: Variant, pieces: u32, mats: &[MatRef], rounds: u32| -> Res<f64> {
                let pipeline = self.gemm_pipeline(shape.ty, variant);
                let groups = gemm_groups(n, shape.rows, variant);
                let elapsed = self.dev.record(|r| {
                    for _ in 0..rounds {
                        for mat in mats {
                            for piece in 0..pieces {
                                let (first, count) = gemm_piece(mat.blocks, pieces, piece);
                                let flags = if piece > 0 { ADD_TO_DST } else { 0 };
                                let push = self.gemm_push(variant, mat, x, x_stride, dst, dst_stride, 0, flags, n, first, count);
                                r.dispatch(&self.pipelines[pipeline], mat.segment as usize, &push, groups);
                                r.barrier();
                            }
                        }
                    }
                })?;
                Ok((elapsed.as_secs_f64() * 1e3 - empty_ms).max(0.0) / (rounds as f64 * mats.len() as f64))
            };
            let measure = |variant: Variant, pieces: u32| -> Res<f64> {
                let first = time(variant, pieces, &group[..1], 1)?;
                if first >= 30.0 {
                    return Ok(first);
                }
                // the first run of a pipeline includes work the driver does once
                let pass_ms = time(variant, pieces, &group[..1], 1)? * group.len() as f64;
                let rounds = ((2.0 / pass_ms.max(1e-3)).ceil() as u32).clamp(1, 16);
                Ok(time(variant, pieces, &group, rounds)?.min(time(variant, pieces, &group, rounds)?))
            };
            let mut tried: Vec<(Variant, f64)> = Vec::with_capacity(16);
            // the time of a variant in one dispatch, measured once
            let mut timed = |variant: Variant| -> Res<f64> {
                if let Some(known) = tried.iter().find(|t| t.0 == variant) {
                    return Ok(known.1);
                }
                let ms = measure(variant, 1)?;
                tried.push((variant, ms));
                Ok(ms)
            };
            let has = |variant: Variant| self.p_gemm.iter().any(|(t, v, _)| (*t, *v) == (shape.ty, variant));
            // the exact kernel: searched, then the same product in more dispatches, each over a
            // part of every row; and the quick form's choice
            let mut tried_pieces = Vec::new();
            let searched = if thorough {
                let (best, mut ms) = search_sizes(Kind::Float, &mut timed)?;
                let mut pieces = 1;
                tried_pieces.push((1, ms));
                let mut fastest = ms;
                for candidate in GEMM_PIECE_CHOICES.into_iter().skip(1) {
                    if shape.cols / candidate < GEMM_PIECE_VALUES || candidate > shape.blocks {
                        break;
                    }
                    let candidate_ms = measure(best, candidate)?;
                    tried_pieces.push((candidate, candidate_ms));
                    if candidate_ms < ms * GEMM_CLEARLY_FASTER {
                        (pieces, ms) = (candidate, candidate_ms);
                    }
                    if candidate_ms > fastest * 1.03 {
                        break;
                    }
                    fastest = fastest.min(candidate_ms);
                }
                Some((best, pieces, ms))
            } else {
                None
            };
            let quick = quick_size(Kind::Float, &mut timed)?;
            let quick: Choice = (quick.0, 1, quick.1);
            let searched = searched.unwrap_or(quick);
            // the kernels that round, where the card has them and they are allowed: tiles of
            // matrix blocks (`quick_tiles` in the quick form, all in the thorough one) and the
            // 8-bit kernel, its quick choice or its search
            let tiles: Vec<Variant> = BLOCK_VARIANTS.map(|(t, r)| Variant::blocks(t, r)).into_iter().filter(|v| has(*v)).collect();
            let quick_tiles = quick_tiles(&tiles);
            let int8 = has(GEMM_GUESS.as_kind(Kind::Int8));
            let or_rounding = |exact: Choice, rounding: Option<(Variant, f64)>| match rounding {
                Some((variant, ms)) if ms < exact.2 * ROUNDING_CLEARLY_FASTER => (variant, 1, ms),
                _ => exact,
            };
            let quick_int8 = if int8 { Some(quick_size(Kind::Int8, &mut timed)?) } else { None };
            let quick = or_rounding(quick, rounding_choice(fastest_tile(&quick_tiles, &mut timed)?, quick_int8));
            let chosen = if thorough {
                let int8 = if int8 { Some(search_sizes(Kind::Int8, &mut timed)?) } else { None };
                or_rounding(searched, rounding_choice(fastest_tile(&tiles, &mut timed)?, int8))
            } else {
                quick
            };
            choices.push((chosen, quick));
            tuned.push(TunedBatchShape {
                format: shape.ty,
                rows: shape.rows,
                cols: shape.cols,
                variant: chosen.0,
                pieces: chosen.1,
                tried,
                tried_pieces,
            });
        }

        // gives every matrix of the layers its shape's choice, the chosen one or the other;
        // returns the milliseconds of all their products for a full batch, when every one of
        // them has a choice
        let apply = |engine: &mut Self, other: bool| -> Option<f64> {
            let (mut total, mut all) = (0.0, true);
            engine.for_each_layer_matrix(|mat| {
                match tuned.iter().position(|t| (t.format, t.rows, t.cols) == (mat.ty, mat.rows, mat.cols)) {
                    Some(i) => {
                        let (variant, pieces, ms) = if other { choices[i].1 } else { choices[i].0 };
                        (mat.variant, mat.pieces) = (variant, pieces);
                        total += ms;
                    }
                    None => all = false,
                }
            });
            all.then_some(total)
        };
        let other_products = apply(self, true);
        let products = apply(self, false);

        let mut trial = None;
        let disagree = choices.iter().any(|(chosen, other)| (chosen.0, chosen.1) != (other.0, other.1));
        let n_layers = self.layers.len();
        if let (true, Some(products), true, true) = (disagree, products, n_layers > 1, self.pos + self.batch <= self.n_ctx) {
            let layer_ms = products * BATCH_OVER_PRODUCTS / n_layers as f64;
            let layers = ((TRIAL_MS / layer_ms.max(1e-3)) as usize).clamp(1, TRIAL_LAYERS.min(n_layers - 1));
            let parts = (layer_ms * layers as f64 / SUBMISSION_MS).ceil().max(1.0) as usize;
            let run = |engine: &Self| -> Res<f64> {
                let work = engine.build_batch(&vec![0; engine.batch], false);
                // the first group is the embeddings; a layer is two stretches, each starting at a cut
                let end = work.iter().enumerate().skip(1).filter(|(_, g)| g.cut).map(|(i, _)| i).nth(2 * layers);
                Ok(engine.submit(&work[..end.unwrap_or(work.len())], false, parts)?.as_secs_f64() * 1e3)
            };
            let (mut chosen_ms, mut other_ms) = (f64::INFINITY, f64::INFINITY);
            for _ in 0..2 {
                apply(self, false);
                chosen_ms = chosen_ms.min(run(self)?);
                apply(self, true);
                other_ms = other_ms.min(run(self)?);
            }
            if chosen_ms <= other_ms {
                apply(self, false);
            } else {
                for (shape, (_, other)) in tuned.iter_mut().zip(&choices) {
                    (shape.variant, shape.pieces) = (other.0, other.1);
                }
            }
            trial = Some(LayerTrial { layers, chosen_ms, other_ms, other: "the quick choice" });
        }
        // a first idea of how long a batch takes, for `feed` to size its submissions by
        let kept_other = trial.as_ref().is_some_and(|t| t.other_ms < t.chosen_ms);
        if let (None, Some(products)) = (self.batch_ms_per_token, if kept_other { other_products } else { products }) {
            self.batch_ms_per_token = Some(products * BATCH_OVER_PRODUCTS / self.batch as f64);
        }
        let mut kernels = Vec::new();
        self.for_each_layer_matrix(|mat| kernels.push((mat.variant, mat.pieces)));
        let tiles = BLOCK_VARIANTS.map(|(t, r)| Variant::blocks(t, r));
        let largest = tiles.into_iter().find(|tile| self.p_gemm.iter().any(|(_, v, _)| v == tile));
        self.contest = largest.and_then(|tile| Contest::new(kernels, tile));
        Ok(BatchTuning { shapes: tuned, trial })
    }

    /// How the kernels compared on a prompt came out, once one was long enough for it.
    pub fn contest_result(&self) -> Option<ContestResult> {
        let contest = self.contest.as_ref().filter(|c| c.turn().is_none())?;
        Some(ContestResult {
            tokens: Contest::TURNS.len() / 2 * self.batch,
            chosen_ms: contest.total(0),
            largest_ms: contest.total(1),
            largest: contest.largest,
        })
    }

    /// Gives every matrix of the layers its batch kernel and number of dispatches.
    fn use_kernels(&mut self, kernels: &[(Variant, u32)]) {
        let mut kernels = kernels.iter();
        self.for_each_layer_matrix(|mat| {
            if let Some(kernel) = kernels.next() {
                (mat.variant, mat.pieces) = *kernel;
            }
        });
    }

    fn gemv_pipeline(&self, ty: TensorType, at_once: u32, pair: bool) -> usize {
        self.p_gemv.iter().find(|(t, r, p, _)| (*t, *r, *p) == (ty, at_once, pair)).expect("a pipeline exists for every format").3
    }

    fn gemm_pipeline(&self, ty: TensorType, variant: Variant) -> usize {
        self.p_gemm.iter().find(|(t, v, _)| (*t, *v) == (ty, variant)).expect("a pipeline exists for every format and variant").2
    }

    /// The push constants of one dispatch of a batch kernel: the part `first`, `count` of every
    /// row of `mat`, for `n` tokens whose inputs start at `x`, `x_stride` apart. gemm_int8.comp
    /// reads the inputs where quantize.comp left them and is given their length instead.
    #[allow(clippy::too_many_arguments)]
    fn gemm_push(
        &self,
        variant: Variant,
        mat: &MatRef,
        x: u32,
        x_stride: u32,
        dst: u32,
        dst_stride: u32,
        bias: u32,
        flags: u32,
        n: u32,
        first: u32,
        count: u32,
    ) -> Vec<u8> {
        let (rows, blocks) = (mat.rows, mat.blocks);
        match variant.kind {
            Kind::Int8 => words(&[
                mat.word, self.map.bqx, self.map.bqd, mat.cols, dst, dst_stride, bias, rows, blocks, flags, n, first, count,
            ]),
            Kind::Float | Kind::Blocks => {
                words(&[mat.word, x, x_stride, dst, dst_stride, bias, rows, blocks, flags, n, first, count])
            }
        }
    }

    /// The batch kernel a matrix is multiplied with for `n` tokens.
    fn batch_variant(&self, mat: &MatRef, n: u32) -> Variant {
        // a forced variant is the same for every batch, but for the size of its token groups
        let full = if self.gemm_forced.is_some() { n } else { self.batch as u32 };
        gemm_variant_for(mat.variant, n, full)
    }

    /// The 8-bit copy of `n` input vectors of `k` values, `x_stride` apart from `x`, that
    /// gemm_int8.comp reads.
    fn quantize_op(&self, x: u32, x_stride: u32, k: u32, n: u32) -> Op {
        let pipeline = self.p_quantize.expect("the 8-bit kernel is only chosen where quantize.comp exists");
        let push = words(&[x, x_stride, self.map.bqx, self.map.bqd, k, n]);
        Op { pipeline, set: 0, push, groups: quantize_groups(k, n) }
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
    /// with all of its layers in one submission, so the fixed cost of a submission is paid once
    /// (a batch on a slow card takes several, each no longer than `feed` would make it).
    ///
    /// The working state is overwritten while measuring: call it when generation is over.
    /// (Two other ways were tried and rejected: GPU timestamps inside the token's command buffer
    /// put the time on the wrong stage, and one submission per stage instance mostly measured
    /// the submissions themselves.)
    pub fn profile(&mut self, repeats: usize) -> Res<ProfileReport> {
        if self.pos >= self.n_ctx {
            return Err("the context is full: no position left to measure at".into());
        }
        let work = self.build_token(true);
        let step = self.step_record(0);
        self.dev.record(|r| r.update(&self.buffers[self.n_segments], &step))?;
        self.profile_work(&work, 1, repeats)
    }

    /// The same measurement for a batch of `tokens` prompt tokens at the current position.
    /// None when the engine feeds prompts one token at a time or the context has no room left
    /// for a batch of two.
    pub fn profile_batch(&mut self, tokens: usize, repeats: usize) -> Res<Option<ProfileReport>> {
        let tokens = tokens.min(self.batch).min(self.n_ctx.saturating_sub(self.pos));
        if tokens < 2 {
            return Ok(None);
        }
        let work = self.build_batch(&vec![0; tokens], true);
        self.profile_work(&work, tokens, repeats).map(Some)
    }

    fn profile_work(&self, work: &[Group], tokens: usize, repeats: usize) -> Res<ProfileReport> {
        let repeats = repeats.max(3);
        let n = self.n_segments;
        let (logit_offset, logit_bytes) = (self.map.logits as u64 * 4, self.cfg.n_vocab as u64 * 4);
        let mut empty = Vec::with_capacity(100);
        for _ in 0..100 {
            empty.push(self.dev.record(|_| {})?.as_secs_f64() * 1e3);
        }
        empty.sort_by(|a, b| a.total_cmp(b));
        let empty_ms = empty[50];
        // a batch that would keep the card busy for long goes in several submissions, as in `feed`
        let parts = match (tokens, self.batch_ms_per_token) {
            (1, _) => 1,
            (_, Some(ms)) => (ms * tokens as f64 / SUBMISSION_MS).ceil().max(1.0) as usize,
            (_, None) => usize::MAX,
        };
        // median milliseconds of the groups of one stage, or of all of them, and the submissions it took
        let run_groups = |only: Option<Stage>| -> Res<(f64, usize)> {
            let groups: Vec<&Group> = work.iter().filter(|g| only.is_none_or(|stage| g.stage == stage)).collect();
            let per_part = groups.len().div_ceil(parts.clamp(1, groups.len().max(1))).max(1);
            let submissions = groups.len().div_ceil(per_part).max(1);
            let mut times = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let mut ms = 0.0;
                for part in 0..submissions {
                    let from = (part * per_part).min(groups.len());
                    let to = (from + per_part).min(groups.len());
                    let time = self.dev.record(|r| {
                        for group in &groups[from..to] {
                            for op in &group.ops {
                                r.dispatch(&self.pipelines[op.pipeline], op.set, &op.push, op.groups);
                            }
                            r.barrier();
                        }
                        if part + 1 == submissions && (only.is_none() || only == Some(Stage::Readback)) {
                            r.copy(&self.buffers[n + 1], logit_offset, &self.buffers[n + 3], 0, logit_bytes);
                        }
                    })?;
                    ms += time.as_secs_f64() * 1e3 - empty_ms;
                }
                times.push(ms.max(0.0));
            }
            times.sort_by(|a, b| a.total_cmp(b));
            Ok((times[times.len() / 2], submissions))
        };
        run_groups(None)?; // warm-up: the card raises its clocks
        let (total_ms, submissions) = run_groups(None)?;
        let mut stages = Vec::new();
        for stage in Stage::ALL {
            if stage != Stage::Readback && !work.iter().any(|g| g.stage == stage) {
                continue;
            }
            stages.push((stage.label(), run_groups(Some(stage))?.0));
        }
        Ok(ProfileReport { position: self.pos, tokens, empty_us: empty_ms * 1e3, total_ms, submissions, stages })
    }

    /// Runs the dispatches in order, with a barrier after every group, and copies the scores of
    /// the next token to the processor's side when asked. The work goes to the card in `parts`
    /// submissions of about the same number of stretches between the groups marked `cut`, or
    /// in as many as there are such stretches when that is fewer. Returns the time it took.
    fn submit(&self, work: &[Group], copy_logits: bool, parts: usize) -> Res<std::time::Duration> {
        let n = self.n_segments;
        let (logit_offset, logit_bytes) = (self.map.logits as u64 * 4, self.cfg.n_vocab as u64 * 4);
        let cuts: Vec<usize> = work.iter().enumerate().skip(1).filter(|(_, g)| g.cut).map(|(i, _)| i).collect();
        let stretches = cuts.len() + 1;
        let parts = parts.clamp(1, stretches);
        // part p ends where stretch number p * stretches / parts ends
        let ends = (1..parts).map(|p| cuts[p * stretches / parts - 1]).chain([work.len()]);
        let mut total = std::time::Duration::ZERO;
        let mut start = 0;
        for end in ends {
            let last = end == work.len();
            total += self.dev.record(|r| {
                for group in &work[start..end] {
                    for op in &group.ops {
                        r.dispatch(&self.pipelines[op.pipeline], op.set, &op.push, op.groups);
                    }
                    r.barrier();
                }
                if copy_logits && last {
                    r.copy(&self.buffers[n + 1], logit_offset, &self.buffers[n + 3], 0, logit_bytes);
                }
            })?;
            start = end;
        }
        Ok(total)
    }

    fn read_logits(&self) -> Vec<f32> {
        let mut logits = vec![0f32; self.cfg.n_vocab];
        // the readback buffer is host memory mapped for the engine's lifetime; the GPU finished writing it
        unsafe {
            std::ptr::copy_nonoverlapping(self.readback, logits.as_mut_ptr() as *mut u8, logits.len() * 4);
        }
        logits
    }

    /// Feeds one token at the next position. Returns the scores for the following token when asked.
    pub fn step(&mut self, token: u32, want_logits: bool) -> Res<Option<Vec<f32>>> {
        if self.pos >= self.n_ctx {
            return Err(format!("the context of {} tokens is full", self.n_ctx));
        }
        if token as usize >= self.cfg.n_vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let step = self.step_record(token);
        self.recorded_token(want_logits)?;
        let (_, recorded) = self.recorded[want_logits as usize].as_ref().expect("recorded just above");
        self.dev.run_recorded(recorded, &self.buffers[self.n_segments], &step)?;
        self.pos += 1;
        Ok(want_logits.then(|| self.read_logits()))
    }

    /// Forgets the tokens fed after the first `pos` ones: the next one goes to position `pos`.
    /// What they left in the cache is written over before anything reads it.
    pub fn rewind(&mut self, pos: usize) {
        assert!(pos <= self.pos, "position {pos} has not been reached yet");
        self.pos = pos;
    }

    /// Feeds several tokens at the next positions, a batch at a time. Returns the scores for
    /// the token that follows the last one when asked.
    pub fn feed(&mut self, tokens: &[u32], want_logits: bool) -> Res<Option<Vec<f32>>> {
        if self.pos + tokens.len() > self.n_ctx {
            return Err(format!("{} more tokens do not fit in the context of {}", tokens.len(), self.n_ctx));
        }
        if let Some(token) = tokens.iter().find(|t| **t as usize >= self.cfg.n_vocab) {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        // kernels still to be compared take turns at the first batches, when all of those are full
        let mut contest = self.contest.take_if(|c| c.turn().is_some() && tokens.len() >= Contest::TURNS.len() * self.batch);
        let mut logits = None;
        let mut rest = tokens;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min(self.batch.max(1)));
            let want = want_logits && later.is_empty();
            if now.len() == 1 {
                logits = self.step(now[0], want)?;
            } else {
                if let Some((contest, side)) = contest.as_ref().and_then(|c| Some((c, c.turn()?))) {
                    self.use_kernels(&contest.sides[side]);
                }
                let work = self.build_batch(now, want);
                // a card of unknown speed gets the batch in the smallest parts
                let parts = match self.batch_ms_per_token {
                    Some(ms) => (ms * now.len() as f64 / SUBMISSION_MS).ceil().max(1.0) as usize,
                    None => usize::MAX,
                };
                let ms = self.submit(&work, want, parts)?.as_secs_f64() * 1e3;
                self.batch_ms_per_token = Some(ms / now.len() as f64);
                if let Some(running) = contest.as_mut() {
                    running.ms.push(ms);
                    if running.turn().is_none() {
                        self.use_kernels(&running.sides[running.winner()]);
                        self.contest = contest.take();
                    }
                }
                self.pos += now.len();
                logits = want.then(|| self.read_logits());
            }
            rest = later;
        }
        Ok(logits)
    }

    fn norm_op(&self, src: u32, dst: u32, weight: u32, vectors: u32) -> Op {
        let e = self.cfg.n_embd as u32;
        let mut push = words(&[src, dst, weight, e]);
        push.extend_from_slice(&self.cfg.norm_eps.to_ne_bytes());
        push.extend_from_slice(&e.to_ne_bytes()); // from one token's vector to the next
        Op { pipeline: self.p_rmsnorm, set: 0, push, groups: (vectors, 1, 1) }
    }

    /// A matrix-times-vector product. `pos_dst` is added to `dst` for every position of the
    /// step record: 0 when `dst` is where the result goes.
    fn gemv_op(&self, mat: MatRef, x: u32, dst: u32, pos_dst: u32, bias: Option<u32>, flags: u32) -> Op {
        let pipeline = self.gemv_pipeline(mat.ty, mat.at_once, false);
        let flags = flags | if bias.is_some() { HAS_BIAS } else { 0 };
        let push = words(&[mat.word, x, dst, bias.unwrap_or(0), mat.rows, mat.blocks, flags, mat.threads, pos_dst]);
        let groups = gemv_groups(mat.rows, mat.threads, mat.at_once, MAX_GROUPS_X);
        Op { pipeline, set: mat.segment as usize, push, groups }
    }

    /// Everything the card has to do for a batch of tokens at the next positions. Only the
    /// last token's scores for the following token are computed, and only when asked.
    ///
    /// What a layer computes for a token is needed by the layers above it and, as key and
    /// value, by the tokens after it. Above the last layer there is only the output matrix,
    /// which is applied to the last token alone, so the last layer stores the keys and values
    /// of the whole batch and does the rest of its work for that one token.
    fn build_batch(&self, tokens: &[u32], want_logits: bool) -> Vec<Group> {
        let cfg = &self.cfg;
        let m = &self.map;
        let (e, ff, hd, kv) = (cfg.n_embd as u32, cfg.n_ff as u32, cfg.head_dim as u32, cfg.kv_dim() as u32);
        let (n_head, n_head_kv) = (cfg.n_head as u32, cfg.n_head_kv as u32);
        let n = tokens.len() as u32;
        let pos = self.pos as u32;
        let group = n_head / n_head_kv;
        let table = self.rope_table + pos * hd; // head_dim/2 pairs of two floats per position
        let row = (pos + n).div_ceil(4) * 4; // floats in one row of attention scores

        // The dispatches of one matrix-times-batch product, to run one after another: each takes
        // a part of every row and all but the first add to what is already there.
        let gemm = |mat: MatRef, x: u32, x_stride: u32, dst: u32, dst_stride: u32, bias: Option<u32>, flags: u32| {
            let variant = self.batch_variant(&mat, n);
            let pipeline = self.gemm_pipeline(mat.ty, variant);
            let mut ops = Vec::with_capacity(mat.pieces as usize);
            for piece in 0..mat.pieces {
                let (first, count) = gemm_piece(mat.blocks, mat.pieces, piece);
                let (bias, flags) = if piece == 0 {
                    (bias.unwrap_or(0), flags | if bias.is_some() { HAS_BIAS } else { 0 })
                } else {
                    (0, (flags & DST_IS_CACHE) | ADD_TO_DST)
                };
                let push = self.gemm_push(variant, &mat, x, x_stride, dst, dst_stride, bias, flags, n, first, count);
                ops.push(Op { pipeline, set: mat.segment as usize, push, groups: gemm_groups(n, mat.rows, variant) });
            }
            ops
        };
        // The 8-bit copy of the inputs at x, when one of the matrices they go into takes it: a
        // dispatch of its own before the products. One copy at a time lives in the state, so
        // it is made again for every set of products that share an input.
        let quantize = |mats: &[MatRef], x: u32, x_stride: u32| -> Option<Op> {
            let wanted = mats.iter().any(|mat| self.batch_variant(mat, n).kind == Kind::Int8);
            wanted.then(|| self.quantize_op(x, x_stride, x_stride, n))
        };
        let simple = |pipeline: usize, push: Vec<u8>, groups: (u32, u32, u32)| Op { pipeline, set: 0, push, groups };

        let mut work: Vec<Group> = Vec::with_capacity(3 + 16 * self.layers.len());
        let mut add = |stage: Stage, ops: Vec<Op>| work.push(Group { stage, ops, cut: stage == Stage::Norm });
        // Products that do not depend on each other: their first dispatches form one group,
        // their second dispatches the next, and so on.
        fn in_rounds(products: Vec<Vec<Op>>) -> Vec<Vec<Op>> {
            let mut products: Vec<_> = products.into_iter().map(|ops| ops.into_iter()).collect();
            let mut rounds = Vec::new();
            loop {
                let ops: Vec<Op> = products.iter_mut().filter_map(|p| p.next()).collect();
                if ops.is_empty() {
                    return rounds;
                }
                rounds.push(ops);
            }
        }

        // every token's embedding becomes its running vector x
        let embed = tokens.iter().enumerate().map(|(t, token)| {
            let row = self.embd.word + token * self.embd.blocks * self.embd.block_words;
            let push = words(&[row, m.bx + t as u32 * e, e, 0]);
            Op { pipeline: self.p_embed, set: self.embd.segment as usize, push, groups: groups(e) }
        });
        add(Stage::Embed, embed.collect());

        for (il, layer) in self.layers.iter().enumerate() {
            let keys_here = self.keys(il) + pos * kv;
            let values_here = self.values(il) + pos * kv;

            if il + 1 == self.layers.len() {
                // the last layer: keys and values for every token, the rest for the last token only
                add(Stage::Norm, vec![self.norm_op(m.bx, m.bh, layer.attn_norm, n)]);
                if let Some(op) = quantize(&[layer.wk, layer.wv], m.bh, e) {
                    add(Stage::Quantize, vec![op]);
                }
                let products = vec![
                    gemm(layer.wk, m.bh, e, keys_here, kv, layer.bk, DST_IS_CACHE),
                    gemm(layer.wv, m.bh, e, values_here, kv, layer.bv, DST_IS_CACHE),
                ];
                for ops in in_rounds(products) {
                    add(Stage::AttnProject, ops);
                }
                let rotate = simple(
                    self.p_rope,
                    words(&[keys_here, n_head_kv, hd, table, 1, kv, 0, 0]),
                    ((n_head_kv * hd / 2).div_ceil(64), n, 1),
                );
                add(Stage::Rope, vec![rotate]);
                break;
            }

            // attention: queries, and the batch's keys and values straight into the cache
            add(Stage::Norm, vec![self.norm_op(m.bx, m.bh, layer.attn_norm, n)]);
            if let Some(op) = quantize(&[layer.wq, layer.wk, layer.wv], m.bh, e) {
                add(Stage::Quantize, vec![op]);
            }
            let products = vec![
                gemm(layer.wq, m.bh, e, m.bq, e, layer.bq, 0),
                gemm(layer.wk, m.bh, e, keys_here, kv, layer.bk, DST_IS_CACHE),
                gemm(layer.wv, m.bh, e, values_here, kv, layer.bv, DST_IS_CACHE),
            ];
            for ops in in_rounds(products) {
                add(Stage::AttnProject, ops);
            }
            add(
                Stage::Rope,
                vec![
                    simple(self.p_rope, words(&[m.bq, n_head, hd, table, 0, e, 0, 0]), ((n_head * hd / 2).div_ceil(64), n, 1)),
                    simple(
                        self.p_rope,
                        words(&[keys_here, n_head_kv, hd, table, 1, kv, 0, 0]),
                        ((n_head_kv * hd / 2).div_ceil(64), n, 1),
                    ),
                ],
            );
            // scores, softmax and mix, for as many tokens at a time as the scores region holds
            let mut first = 0u32;
            while first < n {
                let count = (self.attn_tokens as u32).min(n - first);
                let at = pos + first; // position of the first of these tokens
                // the scores are a product of the stored keys (one row per position, of which a
                // head takes head_dim values) with the queries; workgroup z is the query head
                let variant = gemm_variant_for(HEADS_VARIANTS[HEADS_VARIANTS.len() - 1], count, self.batch as u32);
                debug_assert_eq!(variant.kind, Kind::Float);
                let pipeline = self.p_heads.iter().find(|(v, _)| *v == variant).expect("a pipeline exists for every variant").1;
                let positions = at + count;
                let push = words(&[
                    self.keys(il),
                    m.bq + first * e,
                    e,
                    m.bscores,
                    n_head * row,
                    0,
                    positions,
                    kv / 4,
                    0,
                    count,
                    0,
                    hd / 4,
                    hd,
                    group,
                    row,
                    at,
                ]);
                let (gx, gy, _) = gemm_groups(count, positions, variant);
                add(Stage::Scores, vec![simple(pipeline, push, (gx, gy, n_head))]);
                let mut push = words(&[m.bscores, row, at, n_head]);
                push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_ne_bytes());
                add(Stage::Mix, vec![simple(self.p_softmax, push, (1, n_head, count))]);
                let push = words(&[m.bscores, row, self.values(il), m.bmixed + first * e, e, at, hd, kv, group, n_head]);
                add(Stage::Mix, vec![simple(self.p_mix_batch, push, ((e / 4).div_ceil(64), count, 1))]);
                first += count;
            }
            if let Some(op) = quantize(&[layer.wo], m.bmixed, e) {
                add(Stage::Quantize, vec![op]);
            }
            for ops in in_rounds(vec![gemm(layer.wo, m.bmixed, e, m.bx, e, layer.bo, ADD_TO_DST)]) {
                add(Stage::AttnOut, ops);
            }

            // feed-forward
            add(Stage::Norm, vec![self.norm_op(m.bx, m.bh, layer.ffn_norm, n)]);
            if let Some(op) = quantize(&[layer.w_gate, layer.w_up], m.bh, e) {
                add(Stage::Quantize, vec![op]);
            }
            let products =
                vec![gemm(layer.w_gate, m.bh, e, m.bgate, ff, None, 0), gemm(layer.w_up, m.bh, e, m.bup, ff, None, 0)];
            for ops in in_rounds(products) {
                add(Stage::FfnIn, ops);
            }
            // the batch's gate vectors lie one after another: one long vector, in pieces that
            // fit one dimension of a dispatch
            let mut activation = Vec::new();
            let (mut done, total) = (0u32, n * ff);
            while done < total {
                let len = (total - done).min(MAX_GROUPS_X * 64);
                activation.push(simple(self.p_silu, words(&[m.bgate + done, m.bup + done, len]), groups(len)));
                done += len;
            }
            add(Stage::Activation, activation);
            if let Some(op) = quantize(&[layer.w_down], m.bgate, ff) {
                add(Stage::Quantize, vec![op]);
            }
            for ops in in_rounds(vec![gemm(layer.w_down, m.bgate, ff, m.bx, e, None, ADD_TO_DST)]) {
                add(Stage::FfnOut, ops);
            }
        }

        if want_logits {
            let last = m.bx + (n - 1) * e;
            self.token_layer(&mut work, self.layers.len() - 1, last, Some(pos + n - 1), false);
            work.push(Group { stage: Stage::Norm, ops: vec![self.norm_op(last, m.h, self.out_norm, 1)], cut: false });
            let output = self.gemv_op(self.output, m.h, m.logits, 0, None, 0);
            work.push(Group { stage: Stage::Output, ops: vec![output], cut: false });
        }
        work
    }

    /// Everything the card has to do for one token, as groups of independent dispatches in
    /// order. Which token it is and where it stands is not in the work: the shaders take both
    /// from the step record, so the same work serves every token.
    fn build_token(&self, want_logits: bool) -> Vec<Group> {
        let m = &self.map;
        let e = self.cfg.n_embd as u32;
        let mut work: Vec<Group> = Vec::with_capacity(3 + 10 * self.layers.len());

        // the token's embedding becomes the running vector x
        let row_words = self.embd.blocks * self.embd.block_words;
        let push = words(&[self.embd.word, m.x, e, row_words]);
        let embed = Op { pipeline: self.p_embed, set: self.embd.segment as usize, push, groups: groups(e) };
        work.push(Group { stage: Stage::Embed, ops: vec![embed], cut: false });
        for il in 0..self.layers.len() {
            self.token_layer(&mut work, il, m.x, None, true);
        }
        if want_logits {
            work.push(Group { stage: Stage::Norm, ops: vec![self.norm_op(m.x, m.h, self.out_norm, 1)], cut: false });
            let output = self.gemv_op(self.output, m.h, m.logits, 0, None, 0);
            work.push(Group { stage: Stage::Output, ops: vec![output], cut: false });
        }
        work
    }

    /// The step record for a token at the next position: the first words of the parameter buffer.
    fn step_record(&self, token: u32) -> Vec<u8> {
        words(&[token, self.pos as u32, 0, 0])
    }

    /// The attention pipeline for a token that sees `positions` positions.
    fn attn_pipeline(&self, positions: u32) -> usize {
        self.p_attn[(positions > self.attn_small) as usize]
    }

    /// Makes sure the work of one token at the next position is recorded: on first use, and
    /// again when the context has outgrown the attention kernel it was recorded with.
    fn recorded_token(&mut self, want_logits: bool) -> Res<()> {
        let slot = want_logits as usize;
        let attn = self.attn_pipeline(self.pos as u32 + 1);
        if self.recorded[slot].as_ref().is_some_and(|(with, _)| *with == attn) {
            return Ok(());
        }
        let work = self.build_token(want_logits);
        let n = self.n_segments;
        let (logit_offset, logit_bytes) = (self.map.logits as u64 * 4, self.cfg.n_vocab as u64 * 4);
        let recorded = self.dev.prerecord(|r| {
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
        if let Some((_, old)) = self.recorded[slot].replace((attn, recorded)) {
            self.dev.free_recorded(old);
        }
        Ok(())
    }

    /// Drops the recorded work of a token: what it was recorded from has changed.
    fn forget_recorded(&mut self) {
        for slot in &mut self.recorded {
            if let Some((_, recorded)) = slot.take() {
                self.dev.free_recorded(recorded);
            }
        }
    }

    /// One token through one layer: the token's running vector is at `x` in the state and is
    /// updated in place; the other working vectors are the single-token ones. `pos` is the
    /// token's position, or None for the position in the step record. With `project_kv` the
    /// token's key and value are computed and stored at that position in the cache; without,
    /// they are taken to be there already (a batch stores them for all its tokens).
    fn token_layer(&self, work: &mut Vec<Group>, il: usize, x: u32, pos: Option<u32>, project_kv: bool) {
        let cfg = &self.cfg;
        let m = &self.map;
        let layer = &self.layers[il];
        let (ff, hd, kv) = (cfg.n_ff as u32, cfg.head_dim as u32, cfg.kv_dim() as u32);
        let (n_head, n_head_kv, n_ctx) = (cfg.n_head as u32, cfg.n_head_kv as u32, self.n_ctx as u32);
        let group = n_head / n_head_kv;
        // what depends on the position is given for position 0 together with how much every
        // position adds, when the position comes from the step record; or as it is, adding nothing
        let (at, per_pos) = match pos {
            Some(pos) => (pos, 0),
            None => (0, 1),
        };
        let table = self.rope_table + at * hd; // head_dim/2 pairs of two floats per position
        let key_here = self.keys(il) + at * kv;
        let value_here = self.values(il) + at * kv;

        let norm = |src: u32, dst: u32, weight: u32| self.norm_op(src, dst, weight, 1);
        let gemv = |mat: MatRef, x: u32, dst: u32, bias: Option<u32>, flags: u32| self.gemv_op(mat, x, dst, 0, bias, flags);
        let simple = |pipeline: usize, push: Vec<u8>, groups: (u32, u32, u32)| Op { pipeline, set: 0, push, groups };
        let mut add = |stage: Stage, ops: Vec<Op>| work.push(Group { stage, ops, cut: false });

        // attention: query, and this position's key and value straight into the cache
        add(Stage::Norm, vec![norm(x, m.h, layer.attn_norm)]);
        let mut project = vec![gemv(layer.wq, m.h, m.q, layer.bq, 0)];
        let rotate_q = words(&[m.q, n_head, hd, table, 0, 0, 0, per_pos * hd]);
        let mut rotate = vec![simple(self.p_rope, rotate_q, groups(n_head * hd / 2))];
        if project_kv {
            project.push(self.gemv_op(layer.wk, m.h, key_here, per_pos * kv, layer.bk, DST_IS_CACHE));
            project.push(self.gemv_op(layer.wv, m.h, value_here, per_pos * kv, layer.bv, DST_IS_CACHE));
            let rotate_k = words(&[key_here, n_head_kv, hd, table, 1, 0, per_pos * kv, per_pos * hd]);
            rotate.push(simple(self.p_rope, rotate_k, groups(n_head_kv * hd / 2)));
        }
        add(Stage::AttnProject, project);
        add(Stage::Rope, rotate);
        let mut push = words(&[m.q, self.keys(il), self.values(il), m.scores, m.mixed, at + 1, hd, kv, group, n_ctx]);
        push.extend_from_slice(&(1.0 / (hd as f32).sqrt()).to_ne_bytes());
        push.extend_from_slice(&per_pos.to_ne_bytes());
        // for the position in the step record, the kernel that suits the next position: the
        // work is recorded again when that changes
        let attn = self.attn_pipeline(pos.unwrap_or(self.pos as u32) + 1);
        add(Stage::Attend, vec![simple(attn, push, (n_head, 1, 1))]);
        add(Stage::AttnOut, vec![gemv(layer.wo, m.mixed, x, layer.bo, ADD_TO_DST)]);

        // feed-forward
        add(Stage::Norm, vec![norm(x, m.h, layer.ffn_norm)]);
        match layer.ffn_pair {
            Some((threads, at_once)) => {
                // gate, up and the activation in one dispatch
                let (gate, up) = (layer.w_gate, layer.w_up);
                let push = words(&[gate.word, m.h, m.gate, 0, gate.rows, gate.blocks, 0, threads, 0, up.word]);
                let op = Op {
                    pipeline: self.gemv_pipeline(gate.ty, at_once, true),
                    set: gate.segment as usize,
                    push,
                    groups: gemv_groups(gate.rows, threads, at_once, MAX_GROUPS_X),
                };
                add(Stage::FfnIn, vec![op]);
            }
            None => {
                add(Stage::FfnIn, vec![gemv(layer.w_gate, m.h, m.gate, None, 0), gemv(layer.w_up, m.h, m.up, None, 0)]);
                add(Stage::Activation, vec![simple(self.p_silu, words(&[m.gate, m.up, ff]), groups(ff))]);
            }
        }
        add(Stage::FfnOut, vec![gemv(layer.w_down, m.gate, x, None, ADD_TO_DST)]);
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        self.forget_recorded();
        for pipeline in self.pipelines.drain(..) {
            self.dev.destroy(pipeline);
        }
        for buffer in self.buffers.drain(..) {
            self.dev.free(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_names_read_back() {
        for (tokens, rows) in GEMM_VARIANTS {
            for variant in [Variant::float(tokens, rows), Variant::int8(tokens, rows)] {
                assert_eq!(Variant::parse(&variant.name()), Some(variant));
            }
        }
        for (tokens, rows) in BLOCK_VARIANTS {
            assert_eq!(Variant::parse(&format!("{tokens}x{rows}")), Some(Variant::blocks(tokens, rows)));
        }
        assert_eq!(Variant::parse("64x128i8"), None);
        assert_eq!(Variant::parse("16x"), None);
        assert!(!Variant::int8(32, 4).known());
    }

    #[test]
    fn the_8_bit_kernel_falls_back_for_unquantized_formats() {
        let v = Variant::int8(16, 2);
        assert_eq!(v.for_format(TensorType::Q4K), v);
        assert_eq!(v.for_format(TensorType::F16), Variant::float(16, 2));
        assert_eq!(Variant::blocks(64, 128).for_format(TensorType::F32), Variant::blocks(64, 128));
    }

    #[test]
    fn small_batches_take_smaller_groups_of_the_same_kind() {
        let tuned = Variant::int8(32, 2);
        assert_eq!(gemm_variant_for(tuned, 256, 256), tuned);
        assert_eq!(gemm_variant_for(tuned, 3, 256), Variant::int8(4, 2));
        assert_eq!(gemm_variant_for(Variant::blocks(64, 128), 20, 256), Variant::blocks(32, 128));
    }

    /// A device with 16 x 16 x 16 matrix blocks of 16-bit floats and 32-bit sums whose subgroups
    /// are `default` invocations unless a pipeline asks for another size from `min` to `max`.
    fn matrix_device(default: u32, min: u32, max: u32) -> DeviceInfo {
        let mut info = DeviceInfo {
            subgroup_size: default,
            min_subgroup_size: min,
            max_subgroup_size: max,
            required_subgroup_in_compute: true,
            coop_in_compute: true,
            max_shared_memory_bytes: 65536,
            max_workgroup_invocations: 1024,
            ..DeviceInfo::default()
        };
        info.feat.float16 = true;
        info.feat.subgroup_size_control = true;
        info.feat.full_subgroups = true;
        info.coop.push(crate::gpu::CoopCfg {
            m: 16,
            n: 16,
            k: 16,
            a: vk::ComponentTypeKHR::FLOAT16,
            b: vk::ComponentTypeKHR::FLOAT16,
            c: vk::ComponentTypeKHR::FLOAT32,
            result: vk::ComponentTypeKHR::FLOAT32,
            saturating: false,
            scope: vk::ScopeKHR::SUBGROUP,
        });
        info
    }

    #[test]
    fn matrix_blocks_run_where_subgroups_of_32_can_be_had() {
        let tile = Variant::blocks(64, 128);
        // NVIDIA: 32 and nothing else
        assert!(variant_fits(tile, &matrix_device(32, 32, 32)));
        // AMD's RDNA cards: 64 unless asked, 32 when asked
        assert!(variant_fits(tile, &matrix_device(64, 32, 64)));
        // 64 and nothing else, as on AMD's GCN cards
        assert!(!variant_fits(tile, &matrix_device(64, 64, 64)));
        // a card that does not take a required size: only its default can be counted on
        let mut unasked = matrix_device(64, 32, 64);
        unasked.required_subgroup_in_compute = false;
        assert!(!variant_fits(tile, &unasked));
        // without full subgroups the tile's subgroups could come out short
        let mut partial = matrix_device(32, 32, 32);
        partial.feat.full_subgroups = false;
        assert!(!variant_fits(tile, &partial));
    }

    #[test]
    fn a_card_too_small_for_the_largest_tile_has_all_the_others_tried() {
        let tried = |shared_bytes: u32| {
            let mut info = matrix_device(64, 32, 64);
            info.max_shared_memory_bytes = shared_bytes;
            let tiles = BLOCK_VARIANTS.map(|(t, r)| Variant::blocks(t, r));
            let tiles: Vec<_> = tiles.into_iter().filter(|v| variant_fits(*v, &info)).collect();
            quick_tiles(&tiles).iter().map(Variant::name).collect::<Vec<_>>()
        };
        // a GeForce RTX 5080, and a Radeon on Windows
        assert_eq!(tried(49152), ["64x128", "32x64"]);
        assert_eq!(tried(32768), ["64x64", "32x128", "32x64"]);
        assert_eq!(tried(16384), ["32x64"]);
        assert!(tried(8192).is_empty());
    }

    #[test]
    fn choices_of_batch_kernels_are_compared_over_four_batches() {
        let (small, large, exact) = (Variant::blocks(32, 64), Variant::blocks(64, 64), Variant::float(8, 2));
        assert!(Contest::new(vec![(large, 1), (exact, 2)], large).is_none(), "nothing to compare");
        let run = |ms: [f64; 4]| {
            let mut contest = Contest::new(vec![(small, 1), (exact, 2)], large).expect("the sides differ");
            assert_eq!(contest.sides[1], [(large, 1), (exact, 2)], "only tiles give way to the largest");
            let mut turns = Vec::new();
            for ms in ms {
                turns.push(contest.turn().expect("a turn is left"));
                contest.ms.push(ms);
            }
            assert_eq!(turns, [0, 1, 1, 0]);
            assert_eq!(contest.turn(), None);
            contest.winner()
        };
        assert_eq!(run([10.0, 9.0, 9.5, 11.5]), 1);
        assert_eq!(run([10.0, 12.0, 12.5, 11.5]), 0);
        // batches that only take longer the further they are: level, and the choice stays
        assert_eq!(run([10.0, 11.0, 12.0, 13.0]), 0);
    }

    #[test]
    fn the_8_bit_kernel_takes_either_form_of_the_dot_product() {
        let mut info = DeviceInfo::default();
        info.feat.int_dot = true;
        assert!(!int8_ready(&info), "a dot product the driver emulates is not worth the rounding");
        info.dot_mixed_accelerated = true;
        assert!(int8_ready(&info));
        assert_eq!(int8_spec(&info), [1], "signed by unsigned bytes only: the kernel's mixed form");
        info.dot_accelerated = true;
        assert_eq!(int8_spec(&info), [0], "signed by signed where the card has it");
    }
}
