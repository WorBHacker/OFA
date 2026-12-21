//! `ofa check`: the weight-reading shaders against the processor, format by format.
//!
//! For every weight format a matrix of random but valid file-format blocks is packed and
//! uploaded, then the GPU multiplies it by a random vector and unpacks one of its rows. Both
//! results are compared with the processor's unpacking of the same bytes. Several matrix shapes
//! are tried, each with every number of invocations per row the engine's tuner may pick,
//! because the matrix-times-vector shader splits rows and lays its workgroups out differently
//! for each. The matrix-times-batch shader is checked the same way: every variant the tuner
//! may pick multiplies the matrix by a batch of vectors, in one dispatch and in several.
//! The 8-bit kernel is checked twice: against the processor's product with the inputs rounded
//! as quantize.comp rounds them, which must agree to float precision, and against the exact
//! product, which only has to be as close as rounding the inputs to 8 bits allows.
//! This tests packing and every shader variant on a device without needing a model that
//! happens to use them all.

use crate::engine::{
    ADD_TO_DST, BLOCK_VARIANTS, DST_IS_CACHE, GEMM_VARIANTS, GEMV_ROWS, GEMV_THREAD_CHOICES, HAS_BIAS, MAX_GROUPS_X, Variant,
    embed_shader, gemm_groups, gemm_piece, gemm_push_values, gemm_shader, gemm_subgroup, gemv_groups, gemv_max_threads,
    gemv_shader, int8_format, int8_ready, quantize_groups, quantize_shader, variant_fits,
};
use crate::gguf::TensorType;
use crate::gpu::{Device, Gpu, Res};
use crate::half::f32_to_f16;
use crate::pack;
use crate::quant::dequantize;

const FORMATS: [TensorType; 7] = [
    TensorType::F32,
    TensorType::F16,
    TensorType::Q4_0,
    TensorType::Q5_0,
    TensorType::Q8_0,
    TensorType::Q4K,
    TensorType::Q6K,
];

/// A matrix shape to try, and the largest number of workgroups in the first dimension of the
/// dispatch: a small value forces the two-dimensional layout without a huge matrix.
struct Shape {
    rows: usize,
    cols: usize,
    max_groups_x: u32,
    what: &'static str,
}

const SHAPES: [Shape; 3] = [
    Shape { rows: 37, cols: 512, max_groups_x: MAX_GROUPS_X, what: "short rows" },
    Shape { rows: 6, cols: 4864, max_groups_x: MAX_GROUPS_X, what: "long rows" },
    Shape { rows: 37, cols: 512, max_groups_x: 3, what: "2-D grid" },
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 32) as u8
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    /// A small positive scale as a 16-bit float.
    fn scale(&mut self) -> [u8; 2] {
        f32_to_f16(0.001 + 0.005 * (self.unit() + 1.0)).to_le_bytes()
    }
}

/// Random bytes in the file's layout for `elements` values of a format. Every bit pattern of
/// the quantized fields is valid, so only the scales are chosen with care.
fn random_raw(ty: TensorType, elements: usize, rng: &mut Rng) -> Vec<u8> {
    let (per_block, block_bytes) = ty.block().expect("checked formats have a file layout");
    let mut raw = Vec::with_capacity(elements / per_block as usize * block_bytes as usize);
    for _ in 0..elements / per_block as usize {
        match ty {
            TensorType::F32 => raw.extend(rng.unit().to_le_bytes()),
            TensorType::F16 => raw.extend(f32_to_f16(rng.unit()).to_le_bytes()),
            TensorType::Q4_0 | TensorType::Q5_0 | TensorType::Q8_0 => {
                raw.extend(rng.scale());
                raw.extend((0..block_bytes - 2).map(|_| rng.byte()));
            }
            TensorType::Q4K => {
                raw.extend(rng.scale());
                raw.extend(rng.scale());
                raw.extend((0..140).map(|_| rng.byte()));
            }
            TensorType::Q6K => {
                raw.extend((0..208).map(|_| rng.byte()));
                raw.extend(rng.scale());
            }
            TensorType::Q5K | TensorType::Other(_) => unreachable!("not in the list of checked formats"),
        }
    }
    raw
}

fn float_bytes(data: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect()
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// Largest error of the product relative to its magnitude, and largest relative error of the
/// unpacked row, with `threads` invocations per set of `at_once` rows. The product is checked
/// three ways: plain, with a bias into the cache, and as the paired kernel computes it for a
/// feed-forward block, silu(A x) * (B x) with a second random matrix B.
fn check_format(dev: &Device, ty: TensorType, shape: &Shape, threads: u32, at_once: u32, rng: &mut Rng) -> Res<(f64, f64)> {
    let (rows, cols) = (shape.rows, shape.cols);
    let layout = pack::layout(ty).ok_or("no device layout")?;
    let raw = random_raw(ty, rows * cols, rng);
    let expect = dequantize(ty, &raw, rows * cols)?;
    let mut packed = pack::pack(ty, &raw, rows * cols)?;
    packed.resize(packed.len().next_multiple_of(4), 0); // a matrix starts at a multiple of four words
    let second_at = packed.len() as u32;
    let raw_second = random_raw(ty, rows * cols, rng);
    let expect_second = dequantize(ty, &raw_second, rows * cols)?;
    packed.extend(pack::pack(ty, &raw_second, rows * cols)?);
    let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
    let bias: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
    let embed_row = 5.min(rows - 1);

    // the state holds the input, the product, the unpacked row and the paired product, one
    // after the other
    let (x_at, y_at, row_at, pair_at) = (0, cols, cols + rows, cols + rows + cols);
    let state_len = cols + rows + cols + rows;

    let weights = dev.card_buffer(packed.len() as u64 * 4)?;
    let params = dev.card_buffer(rows as u64 * 4)?;
    let state = dev.card_buffer(state_len as u64 * 4)?;
    let cache = dev.card_buffer(rows as u64 * 4)?;
    let result = (|| {
        dev.upload_words(&weights, 0, &packed)?;
        dev.upload(&params, float_bytes(&bias))?;
        let mut initial = vec![f32::NAN; state_len]; // anything the shaders fail to write stays NaN
        initial[x_at..x_at + cols].copy_from_slice(&x);
        dev.upload(&state, float_bytes(&initial))?;
        dev.upload(&cache, float_bytes(&vec![f32::NAN; rows]))?;

        let mut made = Vec::with_capacity(3);
        for (spirv, push_bytes) in
            [(gemv_shader(ty, at_once, false), 36), (gemv_shader(ty, at_once, true), 40), (embed_shader(ty), 16)]
        {
            match spirv.ok_or("no shader".to_string()).and_then(|spirv| dev.pipeline(spirv, &[], 4, None, push_bytes, 1)) {
                Ok(pipeline) => made.push(pipeline),
                Err(e) => {
                    made.into_iter().for_each(|pipeline| dev.destroy(pipeline));
                    return Err(e);
                }
            }
        }
        let [gemv, pair, embed]: [_; 3] = made.try_into().ok().expect("three pipelines were made");
        for pipeline in [&gemv, &pair, &embed] {
            dev.bind(pipeline, 0, &[&weights, &params, &state, &cache]);
        }
        let blocks = cols as u32 / layout.elems;
        let groups = gemv_groups(rows as u32, threads, at_once, shape.max_groups_x);
        let (r, b) = (rows as u32, blocks);
        let ran = dev.record(|rec| {
            // plain product into the state, and the same product plus a bias into the cache
            rec.dispatch(&gemv, 0, &words(&[0, x_at as u32, y_at as u32, 0, r, b, 0, threads, 0]), groups);
            rec.dispatch(&gemv, 0, &words(&[0, x_at as u32, 0, 0, r, b, HAS_BIAS | DST_IS_CACHE, threads, 0]), groups);
            rec.dispatch(&pair, 0, &words(&[0, x_at as u32, pair_at as u32, 0, r, b, 0, threads, 0, second_at]), groups);
            let first = embed_row as u32 * blocks * layout.words;
            let push = words(&[first, row_at as u32, cols as u32, 0]);
            rec.dispatch(&embed, 0, &push, ((cols as u32).div_ceil(64), 1, 1));
        });
        for pipeline in [gemv, pair, embed] {
            dev.destroy(pipeline);
        }
        ran?;
        Ok((floats(&dev.download(&state)?), floats(&dev.download(&cache)?)))
    })();
    for buffer in [weights, params, state, cache] {
        dev.free(buffer);
    }
    let (state_out, cache_out) = result?;

    // a row's product with the input, and the sum of the magnitudes of its terms
    let dot = |matrix: &[f32], r: usize| -> (f64, f64) {
        let (mut sum, mut magnitude) = (0f64, 0f64);
        for (wv, xv) in matrix[r * cols..(r + 1) * cols].iter().zip(&x) {
            let product = *wv as f64 * *xv as f64;
            sum += product;
            magnitude += product.abs();
        }
        (sum, magnitude)
    };
    let mut product_error = 0f64;
    for r in 0..rows {
        let (sum, magnitude) = dot(&expect, r);
        for (got, want) in [(state_out[y_at + r] as f64, sum), (cache_out[r] as f64, sum + bias[r] as f64)] {
            let error = (got - want).abs() / magnitude.max(1e-30);
            product_error = if error.is_finite() { product_error.max(error) } else { f64::INFINITY };
        }
        // the paired kernel: an error of each product within its bound moves silu(a) * b by at
        // most this much (the slope of silu is below 1.1), with a little room where both are small
        let (up, up_magnitude) = dot(&expect_second, r);
        let gate = sum / (1.0 + (-sum).exp());
        let room = 1.1 * magnitude * (up.abs() + 1e-3 * up_magnitude) + up_magnitude * (gate.abs() + 1e-3 * magnitude);
        let error = (state_out[pair_at + r] as f64 - gate * up).abs() / room.max(1e-30);
        product_error = if error.is_finite() { product_error.max(error) } else { f64::INFINITY };
    }
    let mut row_error = 0f64;
    for c in 0..cols {
        let want = expect[embed_row * cols + c] as f64;
        let error = (state_out[row_at + c] as f64 - want).abs() / (want.abs() + 1e-6);
        row_error = if error.is_finite() { row_error.max(error) } else { f64::INFINITY };
    }
    Ok((product_error, row_error))
}

/// Tokens in the batch the matrix-times-batch shader is checked with: not a multiple of any
/// group size, so every variant has a group that is only partly real.
const BATCH_TOKENS: usize = 21;
/// Room for a whole number of groups of the largest variant.
const BATCH_ROOM: usize = 32;

/// Largest error, relative to its magnitude, of the product of a random matrix with a batch of
/// random vectors, for one variant of the batch shader over every shape, in one dispatch and
/// in `pieces` dispatches. Each product is computed twice: plain into the state, and with a
/// bias into the cache.
fn check_batch(dev: &Device, ty: TensorType, variant: Variant, rng: &mut Rng) -> Res<f64> {
    let layout = pack::layout(ty).ok_or("no device layout")?;
    let spirv = gemm_shader(ty, variant).ok_or("no shader")?;
    let gemm = dev.pipeline(spirv, &[], 4, gemm_subgroup(variant), gemm_push_values(variant) * 4, 1)?;
    let mut worst = 0f64;
    let mut run_shape = |shape: &Shape, pieces: u32| -> Res<()> {
        let (rows, cols) = (shape.rows, shape.cols);
        let raw = random_raw(ty, rows * cols, rng);
        let expect = dequantize(ty, &raw, rows * cols)?;
        let packed = pack::pack(ty, &raw, rows * cols)?;
        let bias: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
        // the state holds the batch's inputs, then its products; whatever is not a real input
        // or is not written stays NaN, so a token past the end must not leak into a result
        let (x_at, y_at) = (0, BATCH_ROOM * cols);
        let mut initial = vec![f32::NAN; BATCH_ROOM * (cols + rows)];
        for v in &mut initial[..BATCH_TOKENS * cols] {
            *v = rng.unit();
        }
        let weights = dev.card_buffer(packed.len() as u64 * 4)?;
        let params = dev.card_buffer(rows as u64 * 4)?;
        let state = dev.card_buffer(initial.len() as u64 * 4)?;
        let cache = dev.card_buffer((BATCH_ROOM * rows) as u64 * 4)?;
        let result: Res<(Vec<f32>, Vec<f32>)> = (|| {
            dev.upload_words(&weights, 0, &packed)?;
            dev.upload(&params, float_bytes(&bias))?;
            dev.upload(&state, float_bytes(&initial))?;
            dev.upload(&cache, float_bytes(&vec![f32::NAN; BATCH_ROOM * rows]))?;
            dev.bind(&gemm, 0, &[&weights, &params, &state, &cache]);
            let blocks = cols as u32 / layout.elems;
            let (r, c, n) = (rows as u32, cols as u32, BATCH_TOKENS as u32);
            let groups = gemm_groups(n, r, variant);
            for piece in 0..pieces {
                let (first, count) = gemm_piece(blocks, pieces, piece);
                let (plain, biased) =
                    if piece == 0 { (0, HAS_BIAS | DST_IS_CACHE) } else { (ADD_TO_DST, ADD_TO_DST | DST_IS_CACHE) };
                dev.record(|rec| {
                    rec.dispatch(&gemm, 0, &words(&[0, x_at as u32, c, y_at as u32, r, 0, r, blocks, plain, n, first, count]), groups);
                    rec.dispatch(&gemm, 0, &words(&[0, x_at as u32, c, 0, r, 0, r, blocks, biased, n, first, count]), groups);
                })?;
            }
            Ok((floats(&dev.download(&state)?), floats(&dev.download(&cache)?)))
        })();
        for buffer in [weights, params, state, cache] {
            dev.free(buffer);
        }
        let (state_out, cache_out) = result?;
        for t in 0..BATCH_TOKENS {
            let x = &initial[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let row = &expect[r * cols..(r + 1) * cols];
                let (mut sum, mut magnitude) = (0f64, 0f64);
                for (wv, xv) in row.iter().zip(x) {
                    let product = *wv as f64 * *xv as f64;
                    sum += product;
                    magnitude += product.abs();
                }
                let got = [(state_out[y_at + t * rows + r] as f64, sum), (cache_out[t * rows + r] as f64, sum + bias[r] as f64)];
                for (got, want) in got {
                    let error = (got - want).abs() / magnitude.max(1e-30);
                    worst = if error.is_finite() { worst.max(error) } else { f64::INFINITY };
                }
            }
        }
        Ok(())
    };
    let mut result = Ok(());
    for shape in &SHAPES[..2] {
        for pieces in [1, 3] {
            if result.is_ok() {
                result = run_shape(shape, pieces);
            }
        }
    }
    dev.destroy(gemm);
    result.map(|()| worst)
}

/// What `check_int8` measures, each the worst case.
#[derive(Default)]
struct Int8Errors {
    /// quantize.comp: how far a byte is from its value divided by the scale, in steps of the
    /// scale (at most a half, and a hair more for a value that falls on a half); infinite when
    /// a scale or a sum is not what the bytes make.
    step: f64,
    /// gemm_int8.comp against the processor's product with the bytes quantize.comp wrote,
    /// relative to the magnitude of the product.
    own: f64,
    /// The same against the exact product: what rounding the inputs costs.
    cost: f64,
}

fn worse(worst: &mut f64, error: f64) {
    *worst = if error.is_finite() { worst.max(error) } else { f64::INFINITY };
}

/// One token's inputs as quantize.comp wrote them, back as floats (bytes times their scale),
/// with the worst distance of a byte from its value divided by the scale. `words` are the
/// token's bytes, four to a word, `pairs` its scale and sum for every 32 values.
fn read_8_bits(x: &[f32], words: &[u32], pairs: &[f32]) -> (Vec<f32>, f64) {
    let mut out = Vec::with_capacity(x.len());
    let mut step = 0f64;
    for (j, piece) in x.chunks(32).enumerate() {
        let (scale, sum) = (pairs[2 * j] as f64, pairs[2 * j + 1] as f64);
        let largest = piece.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
        let mut byte_sum = 0f64;
        for (i, v) in piece.iter().enumerate() {
            let byte = (words[j * 8 + i / 4] >> ((i % 4) * 8)) as u8 as i8 as f64;
            byte_sum += byte;
            let off = if scale > 0.0 { (byte - *v as f64 / scale).abs() } else if byte == 0.0 { 0.0 } else { f64::INFINITY };
            worse(&mut step, off);
            out.push((byte * scale) as f32);
        }
        // the scale is the largest magnitude over 127, the sum the scale times the bytes' sum
        let scale_off = (scale - largest / 127.0).abs() > 1e-6 * largest / 127.0 + 1e-30;
        let sum_off = (sum - scale * byte_sum).abs() > 1e-5 * scale * 32.0 * 127.0 + 1e-30;
        if scale_off || sum_off {
            step = f64::INFINITY;
        }
    }
    (out, step)
}

/// The 8-bit kernel of one size: the inputs of the batch go through quantize.comp, then the
/// kernel multiplies them, over every shape, in one dispatch and in `pieces`, plain into the
/// state and with a bias into the cache. With `mixed` the kernel multiplies signed by unsigned
/// bytes, as on cards that do only that in hardware.
fn check_int8(dev: &Device, ty: TensorType, variant: Variant, mixed: bool, rng: &mut Rng) -> Res<Int8Errors> {
    let layout = pack::layout(ty).ok_or("no device layout")?;
    let quantize = dev.pipeline(quantize_shader(), &[], 4, None, 24, 1)?;
    let spirv = gemm_shader(ty, variant).ok_or("no shader")?;
    let gemm = match dev.pipeline(spirv, &[u32::from(mixed)], 4, None, gemm_push_values(variant) * 4, 1) {
        Ok(gemm) => gemm,
        Err(e) => {
            dev.destroy(quantize);
            return Err(e);
        }
    };
    let mut worst = Int8Errors::default();
    let mut run_shape = |shape: &Shape, pieces: u32| -> Res<()> {
        let (rows, cols) = (shape.rows, shape.cols);
        let raw = random_raw(ty, rows * cols, rng);
        let expect = dequantize(ty, &raw, rows * cols)?;
        let packed = pack::pack(ty, &raw, rows * cols)?;
        let bias: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
        // the state holds the batch's inputs, its products, then the inputs' bytes (a word per
        // 4 values) and their scales and sums (a pair per 32 values); whatever is not written
        // stays NaN, so a token past the end must not leak into a result
        let (x_at, y_at) = (0, BATCH_ROOM * cols);
        let qx_at = y_at + BATCH_ROOM * rows;
        let qd_at = qx_at + BATCH_ROOM * cols / 4;
        let mut initial = vec![f32::NAN; qd_at + BATCH_ROOM * cols / 16];
        for v in &mut initial[..BATCH_TOKENS * cols] {
            *v = rng.unit();
        }
        let weights = dev.card_buffer(packed.len() as u64 * 4)?;
        let params = dev.card_buffer(rows as u64 * 4)?;
        let state = dev.card_buffer(initial.len() as u64 * 4)?;
        let cache = dev.card_buffer((BATCH_ROOM * rows) as u64 * 4)?;
        let result: Res<(Vec<f32>, Vec<f32>)> = (|| {
            dev.upload_words(&weights, 0, &packed)?;
            dev.upload(&params, float_bytes(&bias))?;
            dev.upload(&state, float_bytes(&initial))?;
            dev.upload(&cache, float_bytes(&vec![f32::NAN; BATCH_ROOM * rows]))?;
            for pipeline in [&quantize, &gemm] {
                dev.bind(pipeline, 0, &[&weights, &params, &state, &cache]);
            }
            let blocks = cols as u32 / layout.elems;
            let (r, c, n) = (rows as u32, cols as u32, BATCH_TOKENS as u32);
            let (qx, qd) = (qx_at as u32, qd_at as u32);
            let push = words(&[x_at as u32, c, qx, qd, c, n]);
            dev.record(|rec| rec.dispatch(&quantize, 0, &push, quantize_groups(c, n)))?;
            let groups = gemm_groups(n, r, variant);
            for piece in 0..pieces {
                let (first, count) = gemm_piece(blocks, pieces, piece);
                let (plain, biased) =
                    if piece == 0 { (0, HAS_BIAS | DST_IS_CACHE) } else { (ADD_TO_DST, ADD_TO_DST | DST_IS_CACHE) };
                dev.record(|rec| {
                    let y = y_at as u32;
                    rec.dispatch(&gemm, 0, &words(&[0, qx, qd, c, y, r, 0, r, blocks, plain, n, first, count]), groups);
                    rec.dispatch(&gemm, 0, &words(&[0, qx, qd, c, 0, r, 0, r, blocks, biased, n, first, count]), groups);
                })?;
            }
            Ok((floats(&dev.download(&state)?), floats(&dev.download(&cache)?)))
        })();
        for buffer in [weights, params, state, cache] {
            dev.free(buffer);
        }
        let (state_out, cache_out) = result?;
        let as_words: Vec<u32> = state_out.iter().map(|v| v.to_bits()).collect();
        for t in 0..BATCH_TOKENS {
            let x = &initial[t * cols..(t + 1) * cols];
            let words_at = qx_at + t * cols / 4;
            let pairs_at = qd_at + t * cols / 16;
            let (x8, step) =
                read_8_bits(x, &as_words[words_at..words_at + cols / 4], &state_out[pairs_at..pairs_at + cols / 16]);
            worse(&mut worst.step, step);
            for r in 0..rows {
                let row = &expect[r * cols..(r + 1) * cols];
                let (mut exact, mut same, mut magnitude) = (0f64, 0f64, 0f64);
                for ((wv, xv), x8v) in row.iter().zip(x).zip(&x8) {
                    exact += *wv as f64 * *xv as f64;
                    same += *wv as f64 * *x8v as f64;
                    magnitude += (*wv as f64 * *xv as f64).abs();
                }
                let got = [(state_out[y_at + t * rows + r] as f64, 0.0), (cache_out[t * rows + r] as f64, bias[r] as f64)];
                for (got, plus) in got {
                    worse(&mut worst.own, (got - (same + plus)).abs() / magnitude.max(1e-30));
                    worse(&mut worst.cost, (got - (exact + plus)).abs() / magnitude.max(1e-30));
                }
            }
        }
        Ok(())
    };
    let mut result = Ok(());
    for shape in &SHAPES[..2] {
        for pieces in [1, 3] {
            if result.is_ok() {
                result = run_shape(shape, pieces);
            }
        }
    }
    dev.destroy(gemm);
    dev.destroy(quantize);
    result.map(|()| worst)
}

pub fn run(gpu: &Gpu, only: Option<usize>) -> Res<()> {
    let devices = gpu.devices()?;
    let mut failures = 0usize;
    let mut ran = 0usize;
    for (index, info) in devices.iter().enumerate() {
        if only.is_some_and(|wanted| wanted != index) {
            continue;
        }
        println!("[{index}] {}  ({}, {})", info.name, info.vendor(), info.kind());
        if !info.usable() {
            println!("  skipped: needs Vulkan 1.3 and a compute queue\n");
            continue;
        }
        let dev = match gpu.open(info) {
            Ok(dev) => dev,
            Err(e) => {
                println!("  could not open: {e}\n");
                failures += 1;
                continue;
            }
        };
        ran += 1;
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        println!("  {:<6} {:<12} {:>13} {:>9} {:>15} {:>12}  result", "format", "shape", "rows x cols", "threads", "product error", "row error");
        for ty in FORMATS {
            for shape in &SHAPES {
                let layout = pack::layout(ty).expect("checked formats have a device layout");
                let most = gemv_max_threads(shape.cols as u32 / layout.elems * layout.parts);
                let choices: Vec<u32> = GEMV_THREAD_CHOICES.into_iter().filter(|t| *t <= most).collect();
                let size = format!("{} x {}", shape.rows, shape.cols);
                let (mut product, mut row, mut error) = (0f64, 0f64, None);
                'kinds: for at_once in GEMV_ROWS {
                    for threads in &choices {
                        match check_format(&dev, ty, shape, *threads, at_once, &mut rng) {
                            Ok((p, r)) => {
                                product = if p.is_finite() { product.max(p) } else { f64::INFINITY };
                                row = if r.is_finite() { row.max(r) } else { f64::INFINITY };
                            }
                            Err(e) => {
                                error = Some(format!("{threads} threads, {at_once} rows at once: {e}"));
                                break 'kinds;
                            }
                        }
                    }
                }
                let span = format!("1-{}", choices.last().copied().unwrap_or(1));
                match error {
                    None => {
                        let pass = product <= 1e-5 && row <= 1e-5;
                        if !pass {
                            failures += 1;
                        }
                        println!(
                            "  {:<6} {:<12} {:>13} {:>9} {:>15.1e} {:>12.1e}  {}",
                            ty.name(),
                            shape.what,
                            size,
                            span,
                            product,
                            row,
                            if pass { "ok" } else { "FAILED" }
                        );
                    }
                    Some(e) => {
                        failures += 1;
                        println!("  {:<6} {:<12} {:>13} could not run: {e}", ty.name(), shape.what, size);
                    }
                }
            }
            // the batch shaders: every variant, over the first two shapes, in one dispatch and in
            // three; then the matrix-block variants where the device has them, which round the
            // weights and the inputs to 16-bit floats and so are held to a looser bound
            let floats: Vec<Variant> = GEMM_VARIANTS.into_iter().map(|(t, r)| Variant::float(t, r)).collect();
            let blocks: Vec<Variant> =
                BLOCK_VARIANTS.into_iter().map(|(t, r)| Variant::blocks(t, r)).filter(|v| variant_fits(*v, info)).collect();
            for (what, variants, bound) in [("batch of 21", &floats[..], 1e-5), ("matrix blocks", &blocks[..], 1e-3)] {
                if variants.is_empty() {
                    continue;
                }
                let (mut product, mut error) = (0f64, None);
                for variant in variants.iter().copied() {
                    match check_batch(&dev, ty, variant, &mut rng) {
                        Ok(p) => product = if p.is_finite() { product.max(p) } else { f64::INFINITY },
                        Err(e) => {
                            error = Some(format!("{}: {e}", variant.name()));
                            break;
                        }
                    }
                }
                match error {
                    None => {
                        let pass = product <= bound;
                        if !pass {
                            failures += 1;
                        }
                        println!(
                            "  {:<6} {:<12} {:>13} {:>9} {:>15.1e} {:>12}  {}",
                            ty.name(),
                            what,
                            "both shapes",
                            format!("{} kinds", variants.len()),
                            product,
                            "",
                            if pass { "ok" } else { "FAILED" }
                        );
                    }
                    Some(e) => {
                        failures += 1;
                        println!("  {:<6} {:<12} could not run: {e}", ty.name(), what);
                    }
                }
            }
            // the 8-bit kernel where the device has the dot product in hardware: the rounding of
            // the inputs, in steps of their scale (a hair over a half is a value that fell on a
            // half); the kernel against the processor with the same bytes, held to float
            // precision; and what the rounding costs against the exact product. Each form of
            // the kernel the card does in hardware is checked: signed by signed bytes ("8-bit
            // kernel") and signed by unsigned ones ("8-bit mixed"); the inputs and their cost
            // are the same for both and shown once
            if int8_ready(info) && int8_format(ty) {
                let forms = [(false, "8-bit kernel", info.dot_accelerated), (true, "8-bit mixed", info.dot_mixed_accelerated)];
                let mut first = true;
                for (mixed, kernel_line, _) in forms.into_iter().filter(|form| form.2) {
                    let (mut worst, mut error) = (Int8Errors::default(), None);
                    for (t, r) in GEMM_VARIANTS {
                        let variant = Variant::int8(t, r);
                        match check_int8(&dev, ty, variant, mixed, &mut rng) {
                            Ok(found) => {
                                worse(&mut worst.step, found.step);
                                worse(&mut worst.own, found.own);
                                worse(&mut worst.cost, found.cost);
                            }
                            Err(e) => {
                                error = Some(format!("{}: {e}", variant.name()));
                                break;
                            }
                        }
                    }
                    match error {
                        None => {
                            let mut lines = vec![(kernel_line, worst.own, 1e-5)];
                            if first {
                                lines.insert(0, ("8-bit inputs", worst.step, 0.5001));
                                lines.push(("8-bit cost", worst.cost, 1e-2));
                            }
                            for (what, value, bound) in lines {
                                let pass = value <= bound;
                                if !pass {
                                    failures += 1;
                                }
                                println!(
                                    "  {:<6} {:<12} {:>13} {:>9} {:>15.1e} {:>12}  {}",
                                    ty.name(),
                                    what,
                                    "both shapes",
                                    format!("{} kinds", GEMM_VARIANTS.len()),
                                    value,
                                    "",
                                    if pass { "ok" } else { "FAILED" }
                                );
                            }
                        }
                        Some(e) => {
                            failures += 1;
                            println!("  {:<6} {:<12} could not run: {e}", ty.name(), kernel_line);
                        }
                    }
                    first = false;
                }
            }
        }
        println!();
    }
    if ran == 0 {
        return Err("no device was checked".into());
    }
    if failures > 0 {
        return Err(format!("{failures} format check(s) failed"));
    }
    println!("every weight format unpacks correctly on every device");
    Ok(())
}
