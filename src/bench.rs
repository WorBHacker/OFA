//! `ofa bench`: runs the matrix multiply kernels of every tier a device supports, checks each
//! result against the processor and reports the speed.
//!
//! C[M x N] = A[M x K] * B[K x N], B stored transposed as Bt[N x K]. In a linear layer A is the
//! activations (one row per token), Bt the weights, so two shapes matter:
//!   prefill - many tokens at once (M in the hundreds), limited by arithmetic;
//!   decode  - one token (M = 1), limited by how fast the weights can be read.

use crate::gpu::{Device, Gpu, Pipeline, Res};
use crate::half::{f16_to_f32, f32_to_f16};
use crate::probe;
use ash::vk;
use std::time::Duration;

const BASE_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_base_f16.spv"));
const BASE_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_base_f32.spv"));
const DOT_I8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_dot_i8.spv"));
const COOP_F32: [(usize, &[u8]); 3] = [
    (1, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f32_t1.spv"))),
    (2, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f32_t2.spv"))),
    (4, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f32_t4.spv"))),
];
const COOP_F16: [(usize, &[u8]); 3] = [
    (1, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f16_t1.spv"))),
    (2, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f16_t2.spv"))),
    (4, include_bytes!(concat!(env!("OUT_DIR"), "/gemm_coop_f16_t4.spv"))),
];

/// One dispatch must stay well under the Windows GPU watchdog (2 seconds by default).
const MAX_DISPATCH_SECONDS: f64 = 0.8;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl Shape {
    fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.n as f64 * self.k as f64
    }
    fn text(&self) -> String {
        format!("{}x{}x{}", self.m, self.n, self.k)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Float inputs, already rounded to 16-bit floats so every kernel and the processor see the same numbers.
struct FloatData {
    a16: Vec<u16>,
    b16: Vec<u16>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl FloatData {
    fn new(shape: Shape, rng: &mut Rng) -> Self {
        let mut make = |len: usize| -> (Vec<u16>, Vec<f32>) {
            let halves: Vec<u16> = (0..len).map(|_| f32_to_f16(rng.unit())).collect();
            let floats = halves.iter().map(|&h| f16_to_f32(h)).collect();
            (halves, floats)
        };
        let (a16, a) = make(shape.m * shape.k);
        let (b16, b) = make(shape.n * shape.k);
        Self { a16, b16, a, b }
    }
}

struct IntData {
    a: Vec<i8>,
    b: Vec<i8>,
}

impl IntData {
    fn new(shape: Shape, rng: &mut Rng) -> Self {
        let mut make = |len: usize| -> Vec<i8> { (0..len).map(|_| (rng.below(255) as i32 - 127) as i8).collect() };
        Self { a: make(shape.m * shape.k), b: make(shape.n * shape.k) }
    }
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // plain numeric slices only: every bit pattern is a valid byte sequence
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

struct Timing {
    best: Duration,
    median: Duration,
}

fn time_runs(dev: &Device, pipeline: &Pipeline, groups: (u32, u32, u32)) -> Res<Timing> {
    let first = dev.run(pipeline, groups)?; // warm-up: the first run also pays for one-time setup
    let runs = if first > Duration::from_millis(300) {
        3
    } else if first > Duration::from_millis(40) {
        7
    } else {
        21
    };
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        times.push(dev.run(pipeline, groups)?);
    }
    times.sort();
    Ok(Timing { best: times[0], median: times[runs / 2] })
}

/// Uploads A and Bt, runs the kernel, returns the raw bytes of C and the timing.
/// C starts filled with 0xFF bytes (NaN as a float, -1 as an integer), so an element the kernel
/// fails to write cannot pass the check by accident.
fn run_gemm(
    dev: &Device,
    spirv: &[u8],
    spec: &[u32],
    one_subgroup: Option<u32>,
    a: &[u8],
    b: &[u8],
    c_bytes: usize,
    groups: (u32, u32, u32),
) -> Res<(Vec<u8>, Timing)> {
    let buf_a = dev.card_buffer(a.len() as u64)?;
    let buf_b = match dev.card_buffer(b.len() as u64) {
        Ok(buf) => buf,
        Err(e) => {
            dev.free(buf_a);
            return Err(e);
        }
    };
    let buf_c = match dev.card_buffer(c_bytes as u64) {
        Ok(buf) => buf,
        Err(e) => {
            dev.free(buf_a);
            dev.free(buf_b);
            return Err(e);
        }
    };
    let result = (|| {
        dev.upload(&buf_a, a)?;
        dev.upload(&buf_b, b)?;
        dev.upload(&buf_c, &vec![0xFFu8; c_bytes])?;
        let pipeline = dev.pipeline(spirv, spec, 3, one_subgroup, 0, 1)?;
        dev.bind(&pipeline, 0, &[&buf_a, &buf_b, &buf_c]);
        let timed = time_runs(dev, &pipeline, groups);
        dev.destroy(pipeline);
        let timing = timed?;
        Ok((dev.download(&buf_c)?, timing))
    })();
    dev.free(buf_a);
    dev.free(buf_b);
    dev.free(buf_c);
    result
}

/// Which elements of C to compare with the processor: all of them when C is small, otherwise
/// the four corners plus a random sample.
fn positions(shape: Shape, rng: &mut Rng) -> Vec<(usize, usize)> {
    if shape.m * shape.n <= 1 << 16 {
        return (0..shape.m).flat_map(|i| (0..shape.n).map(move |j| (i, j))).collect();
    }
    let mut list = vec![(0, 0), (0, shape.n - 1), (shape.m - 1, 0), (shape.m - 1, shape.n - 1)];
    for _ in 0..4096 {
        list.push((rng.below(shape.m), rng.below(shape.n)));
    }
    list
}

/// Largest error of the checked elements, relative to the sum of the absolute products of that element.
fn float_error(data: &FloatData, shape: Shape, checked: &[(usize, usize)], got: impl Fn(usize) -> f64) -> f64 {
    let mut worst = 0.0f64;
    for &(i, j) in checked {
        let row_a = &data.a[i * shape.k..(i + 1) * shape.k];
        let row_b = &data.b[j * shape.k..(j + 1) * shape.k];
        let mut sum = 0.0f64;
        let mut magnitude = 0.0f64;
        for (x, y) in row_a.iter().zip(row_b) {
            let product = *x as f64 * *y as f64;
            sum += product;
            magnitude += product.abs();
        }
        let error = (got(i * shape.n + j) - sum).abs() / magnitude.max(1e-30);
        if !error.is_finite() {
            return f64::INFINITY;
        }
        worst = worst.max(error);
    }
    worst
}

pub struct Outcome {
    pub kernel: String,
    pub shape: Shape,
    timing: Timing,
    /// Largest relative error found (float kernels) or the share of wrong elements (integer kernel).
    pub error: f64,
    pub limit: f64,
    pub checked: usize,
    /// Bytes of Bt, the "weights" the kernel has to read once per run.
    pub weight_bytes: usize,
}

impl Outcome {
    pub fn pass(&self) -> bool {
        self.error <= self.limit
    }
    pub fn gflops(&self) -> f64 {
        self.shape.flops() / self.timing.best.as_secs_f64() / 1e9
    }
    pub fn weights_gb_per_s(&self) -> f64 {
        self.weight_bytes as f64 / self.timing.best.as_secs_f64() / 1e9
    }
}

fn base_kernel(dev: &Device, shape: Shape, data: &FloatData, rng: &mut Rng, f16: bool) -> Res<Outcome> {
    let (spirv, a, b, name) = if f16 {
        (BASE_F16, bytes(&data.a16), bytes(&data.b16), "base  f16 in, f32 sum")
    } else {
        (BASE_F32, bytes(&data.a), bytes(&data.b), "base  f32 in, f32 sum")
    };
    let spec = [shape.m as u32, shape.n as u32, shape.k as u32];
    let groups = ((shape.n / 4).div_ceil(64) as u32, shape.m as u32, 1);
    let (raw, timing) = run_gemm(dev, spirv, &spec, None, a, b, shape.m * shape.n * 4, groups)?;
    let c: Vec<f32> = raw.chunks_exact(4).map(|x| f32::from_ne_bytes(x.try_into().unwrap())).collect();
    let checked = positions(shape, rng);
    let error = float_error(data, shape, &checked, |i| c[i] as f64);
    Ok(Outcome { kernel: name.into(), shape, timing, error, limit: 1e-4, checked: checked.len(), weight_bytes: b.len() })
}

fn dot_kernel(dev: &Device, shape: Shape, data: &IntData, rng: &mut Rng) -> Res<Outcome> {
    let spec = [shape.m as u32, shape.n as u32, shape.k as u32];
    let groups = ((shape.n / 4).div_ceil(64) as u32, shape.m as u32, 1);
    let (raw, timing) =
        run_gemm(dev, DOT_I8, &spec, None, bytes(&data.a), bytes(&data.b), shape.m * shape.n * 4, groups)?;
    let c: Vec<i32> = raw.chunks_exact(4).map(|x| i32::from_ne_bytes(x.try_into().unwrap())).collect();
    let checked = positions(shape, rng);
    let mut wrong = 0usize;
    for &(i, j) in &checked {
        let row_a = &data.a[i * shape.k..(i + 1) * shape.k];
        let row_b = &data.b[j * shape.k..(j + 1) * shape.k];
        let expect: i32 = row_a.iter().zip(row_b).map(|(x, y)| *x as i32 * *y as i32).sum();
        if c[i * shape.n + j] != expect {
            wrong += 1;
        }
    }
    Ok(Outcome {
        kernel: "dot   i8 in, i32 sum".into(),
        shape,
        timing,
        error: wrong as f64 / checked.len() as f64,
        limit: 0.0,
        checked: checked.len(),
        weight_bytes: data.b.len(),
    })
}

/// The matrix-tier kernel with a tile of `tile` x `tile` hardware matrices per workgroup.
/// None when the shape does not divide into such tiles.
fn coop_kernel(dev: &Device, shape: Shape, data: &FloatData, rng: &mut Rng, tile: usize) -> Res<Option<Outcome>> {
    let cfg = dev.info.coop_f16().ok_or("no f16 matrix configuration")?;
    let (lm, ln, lk) = (cfg.m as usize, cfg.n as usize, cfg.k as usize);
    if shape.m % (tile * lm) != 0 || shape.n % (tile * ln) != 0 || shape.k % lk != 0 {
        return Ok(None);
    }
    let wide = cfg.result == vk::ComponentTypeKHR::FLOAT32;
    let table = if wide { &COOP_F32 } else { &COOP_F16 };
    let spirv = table.iter().find(|(t, _)| *t == tile).ok_or("no shader for this tile size")?.1;
    // one subgroup per workgroup, of the size the engine's matrix-block kernels use
    let subgroup = crate::gpu::MATRIX_SUBGROUP;
    let spec = [shape.m as u32, shape.n as u32, shape.k as u32, cfg.m, cfg.n, cfg.k, subgroup];
    let groups = ((shape.n / (tile * ln)) as u32, (shape.m / (tile * lm)) as u32, 1);
    let element = if wide { 4 } else { 2 };
    let (raw, timing) = run_gemm(
        dev,
        spirv,
        &spec,
        Some(subgroup),
        bytes(&data.a16),
        bytes(&data.b16),
        shape.m * shape.n * element,
        groups,
    )?;
    let c: Vec<f64> = if wide {
        raw.chunks_exact(4).map(|x| f32::from_ne_bytes(x.try_into().unwrap()) as f64).collect()
    } else {
        raw.chunks_exact(2).map(|x| f16_to_f32(u16::from_ne_bytes(x.try_into().unwrap())) as f64).collect()
    };
    let checked = positions(shape, rng);
    let error = float_error(data, shape, &checked, |i| c[i]);
    Ok(Some(Outcome {
        kernel: format!("matrix {tile}x{tile} tile, {} sum", if wide { "f32" } else { "f16" }),
        shape,
        timing,
        error,
        // a 16-bit accumulator rounds at every step, so its honest error bound is much looser
        limit: if wide { 1e-4 } else { 5e-2 },
        checked: checked.len(),
        weight_bytes: data.b16.len() * 2,
    }))
}

fn print_header() {
    println!(
        "    {:<26} {:>15} {:>10} {:>10} {:>9} {:>9}  {}",
        "kernel", "M x N x K", "best ms", "median ms", "GFLOPS", "GB/s", "check"
    );
}

fn print_outcome(o: &Outcome) {
    let check = if o.pass() {
        format!("ok  ({} elements, error {:.1e})", o.checked, o.error)
    } else {
        format!("FAILED  (error {:.3e}, limit {:.0e})", o.error, o.limit)
    };
    // the weights-read rate only means something when they are read once per run: one token
    let read_rate = if o.shape.m == 1 { format!("{:.1}", o.weights_gb_per_s()) } else { "-".into() };
    println!(
        "    {:<26} {:>15} {:>10.3} {:>10.3} {:>9.1} {:>9}  {}",
        o.kernel,
        o.shape.text(),
        o.timing.best.as_secs_f64() * 1e3,
        o.timing.median.as_secs_f64() * 1e3,
        o.gflops(),
        read_rate,
        check
    );
}

fn report(result: Res<Outcome>, failures: &mut usize) -> Option<Outcome> {
    match result {
        Ok(outcome) => {
            print_outcome(&outcome);
            if !outcome.pass() {
                *failures += 1;
            }
            Some(outcome)
        }
        Err(e) => {
            println!("    could not run: {e}");
            *failures += 1;
            None
        }
    }
}

/// Shrinks M until one dispatch is predicted to fit under the watchdog, using the speed just measured.
fn fit(mut shape: Shape, gflops: f64, multiple: usize) -> Shape {
    while shape.flops() / (gflops * 1e9) > MAX_DISPATCH_SECONDS && shape.m / 2 >= multiple && (shape.m / 2) % multiple == 0
    {
        shape.m /= 2;
    }
    shape
}

fn bench_device(dev: &Device, failures: &mut usize) {
    let info = &dev.info;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let has_matrix = info.tier() == crate::gpu::Tier::Matrix;

    // 1. correctness: a shape small enough to compare every element of C with the processor
    let small = Shape { m: 64, n: 1024, k: 1024 };
    println!("  every element checked:");
    print_header();
    let floats = FloatData::new(small, &mut rng);
    let ints = IntData::new(small, &mut rng);
    let base32 = report(base_kernel(dev, small, &floats, &mut rng, false), failures);
    let base16 = if info.feat.storage16 {
        report(base_kernel(dev, small, &floats, &mut rng, true), failures)
    } else {
        None
    };
    let dot = if info.feat.int_dot { report(dot_kernel(dev, small, &ints, &mut rng), failures) } else { None };
    let mut matrix_speed: Vec<(usize, f64)> = Vec::new();
    if has_matrix {
        for tile in [1, 2, 4] {
            match coop_kernel(dev, small, &floats, &mut rng, tile) {
                Ok(Some(outcome)) => {
                    if let Some(o) = report(Ok(outcome), failures) {
                        matrix_speed.push((tile, o.gflops()));
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    report(Err(e), failures);
                }
            }
        }
    }

    // 2. prefill: many tokens through a 4096x4096 layer
    let prefill = Shape { m: 512, n: 4096, k: 4096 };
    println!("  prefill shape (many tokens at once), sampled check:");
    print_header();
    let slowest = [base32.as_ref(), base16.as_ref(), dot.as_ref()]
        .into_iter()
        .flatten()
        .map(|o| o.gflops())
        .fold(f64::INFINITY, f64::min);
    let lm = info.coop_f16().map(|c| c.m as usize * 4).unwrap_or(1);
    let shape = fit(prefill, slowest, lm.max(64));
    let floats = FloatData::new(shape, &mut rng);
    let ints = IntData::new(shape, &mut rng);
    if base16.is_some() {
        report(base_kernel(dev, shape, &floats, &mut rng, true), failures);
    } else if base32.is_some() {
        report(base_kernel(dev, shape, &floats, &mut rng, false), failures);
    }
    if dot.is_some() {
        report(dot_kernel(dev, shape, &ints, &mut rng), failures);
    }
    for (tile, _) in &matrix_speed {
        if let Ok(Some(outcome)) = coop_kernel(dev, shape, &floats, &mut rng, *tile) {
            report(Ok(outcome), failures);
        }
    }

    // 3. decode: one token through a layer, the weights are read exactly once
    let decode = Shape { m: 1, n: 8192, k: 4096 };
    println!("  decode shape (one token), sampled check; GB/s = weights read per second:");
    print_header();
    let floats = FloatData::new(decode, &mut rng);
    let ints = IntData::new(decode, &mut rng);
    if base16.is_some() {
        report(base_kernel(dev, decode, &floats, &mut rng, true), failures);
    }
    if dot.is_some() {
        report(dot_kernel(dev, decode, &ints, &mut rng), failures);
    }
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
        println!("  tier: {}", probe::tier_line(info));
        if !info.usable() {
            println!("  skipped\n");
            continue;
        }
        match gpu.open(info) {
            Ok(dev) => {
                bench_device(&dev, &mut failures);
                ran += 1;
            }
            Err(e) => {
                println!("  could not open: {e}");
                failures += 1;
            }
        }
        println!();
    }
    if ran == 0 {
        return Err("no device was benchmarked".into());
    }
    if failures > 0 {
        return Err(format!("{failures} kernel run(s) failed or gave wrong results"));
    }
    println!("all kernels gave correct results");
    Ok(())
}
