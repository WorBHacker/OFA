//! `ofa check`: the weight-reading shaders against the processor, format by format.
//!
//! For every weight format a small matrix of random but valid file-format blocks is packed and
//! uploaded, then the GPU multiplies it by a random vector and unpacks one of its rows. Both
//! results are compared with the processor's unpacking of the same bytes. This tests packing
//! and every shader variant on a device without needing a model that happens to use them all.

use crate::engine::{DST_IS_CACHE, HAS_BIAS, embed_shader, gemv_shader};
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

const ROWS: usize = 37;
const COLS: usize = 512;
const EMBED_ROW: usize = 5;

// places in the state buffer
const X: usize = 0;
const Y: usize = 1024;
const ROW_OUT: usize = 2048;
const STATE_LEN: usize = 4096;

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

/// (largest error of the product relative to its magnitude, largest relative error of the unpacked row)
fn check_format(dev: &Device, ty: TensorType, rng: &mut Rng) -> Res<(f64, f64)> {
    let layout = pack::layout(ty).ok_or("no device layout")?;
    let raw = random_raw(ty, ROWS * COLS, rng);
    let expect = dequantize(ty, &raw, ROWS * COLS)?;
    let packed = pack::pack(ty, &raw, ROWS * COLS)?;
    let x: Vec<f32> = (0..COLS).map(|_| rng.unit()).collect();
    let bias: Vec<f32> = (0..ROWS).map(|_| rng.unit()).collect();

    let weights = dev.card_buffer(packed.len() as u64 * 4)?;
    let params = dev.card_buffer(ROWS as u64 * 4)?;
    let state = dev.card_buffer(STATE_LEN as u64 * 4)?;
    let cache = dev.card_buffer(ROWS as u64 * 4)?;
    let result = (|| {
        dev.upload_words(&weights, 0, &packed)?;
        dev.upload(&params, float_bytes(&bias))?;
        let mut initial = vec![f32::NAN; STATE_LEN]; // anything the shaders fail to write stays NaN
        initial[X..X + COLS].copy_from_slice(&x);
        dev.upload(&state, float_bytes(&initial))?;
        dev.upload(&cache, float_bytes(&vec![f32::NAN; ROWS]))?;

        let gemv = dev.pipeline(gemv_shader(ty).ok_or("no shader")?, &[], 4, None, 28, 1)?;
        let embed = match dev.pipeline(embed_shader(ty).ok_or("no shader")?, &[], 4, None, 12, 1) {
            Ok(pipeline) => pipeline,
            Err(e) => {
                dev.destroy(gemv);
                return Err(e);
            }
        };
        for pipeline in [&gemv, &embed] {
            dev.bind(pipeline, 0, &[&weights, &params, &state, &cache]);
        }
        let blocks = (COLS as u32) / layout.elems;
        let ran = dev.record(|r| {
            let groups = ((ROWS as u32).div_ceil(64), 1, 1);
            // plain product into the state, and the same product plus a bias into the cache
            r.dispatch(&gemv, 0, &words(&[0, X as u32, Y as u32, 0, ROWS as u32, blocks, 0]), groups);
            r.dispatch(&gemv, 0, &words(&[0, X as u32, 0, 0, ROWS as u32, blocks, HAS_BIAS | DST_IS_CACHE]), groups);
            let row = EMBED_ROW as u32 * blocks * layout.words;
            r.dispatch(&embed, 0, &words(&[row, ROW_OUT as u32, COLS as u32]), ((COLS as u32).div_ceil(64), 1, 1));
        });
        dev.destroy(gemv);
        dev.destroy(embed);
        ran?;
        Ok((floats(&dev.download(&state)?), floats(&dev.download(&cache)?)))
    })();
    for buffer in [weights, params, state, cache] {
        dev.free(buffer);
    }
    let (state_out, cache_out) = result?;

    let mut product_error = 0f64;
    for r in 0..ROWS {
        let row = &expect[r * COLS..(r + 1) * COLS];
        let (mut sum, mut magnitude) = (0f64, 0f64);
        for (wv, xv) in row.iter().zip(&x) {
            let product = *wv as f64 * *xv as f64;
            sum += product;
            magnitude += product.abs();
        }
        for (got, want) in [(state_out[Y + r] as f64, sum), (cache_out[r] as f64, sum + bias[r] as f64)] {
            let error = (got - want).abs() / magnitude.max(1e-30);
            product_error = if error.is_finite() { product_error.max(error) } else { f64::INFINITY };
        }
    }
    let mut row_error = 0f64;
    for c in 0..COLS {
        let want = expect[EMBED_ROW * COLS + c] as f64;
        let error = (state_out[ROW_OUT + c] as f64 - want).abs() / (want.abs() + 1e-6);
        row_error = if error.is_finite() { row_error.max(error) } else { f64::INFINITY };
    }
    Ok((product_error, row_error))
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
        println!("  {:<6} {:>16} {:>16}  result", "format", "product error", "row error");
        for ty in FORMATS {
            match check_format(&dev, ty, &mut rng) {
                Ok((product, row)) => {
                    let pass = product <= 1e-5 && row <= 1e-5;
                    if !pass {
                        failures += 1;
                    }
                    println!("  {:<6} {:>16.1e} {:>16.1e}  {}", ty.name(), product, row, if pass { "ok" } else { "FAILED" });
                }
                Err(e) => {
                    failures += 1;
                    println!("  {:<6} could not run: {e}", ty.name());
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
