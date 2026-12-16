//! Reference implementation on the processor, one token at a time, in plain 32-bit floats.
//!
//! This is what the GPU engine is checked against, and what is itself checked against
//! llama.cpp. It is written for clarity, not speed.

use crate::gpu::Res;
use crate::model::{Config, Mat, Weights};

pub struct CpuEngine<'a> {
    cfg: &'a Config,
    w: &'a Weights,
    n_ctx: usize,
    /// Per layer: keys and values of every position seen so far, kv_dim floats each.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pos: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (a8.remainder(), b8.remainder());
    for (x, y) in a8.zip(b8) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// out = m * x (+ bias). Each row is unpacked from the compressed weights just before it is
/// used. Large matrices are split over the processor's cores.
pub fn gemv(m: &Mat, x: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
    debug_assert!(x.len() == m.cols && out.len() == m.rows);
    let rows_from = |first: usize, part: &mut [f32]| {
        let mut row = vec![0f32; m.cols];
        for (i, o) in part.iter_mut().enumerate() {
            let r = first + i;
            m.row(r, &mut row);
            *o = dot(&row, x) + bias.map_or(0.0, |b| b[r]);
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(32);
    if threads < 2 || m.rows * m.cols < 1_000_000 {
        rows_from(0, out);
        return;
    }
    let per_thread = m.rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk, part) in out.chunks_mut(per_thread).enumerate() {
            let rows_from = &rows_from;
            scope.spawn(move || rows_from(chunk * per_thread, part));
        }
    });
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// Sine and cosine of the rotation of pair `i` at position `pos`. The GPU engine builds its
/// table with this same function, so both sides rotate by exactly the same numbers.
pub fn rope_sin_cos(pos: usize, i: usize, head_dim: usize, base: f32) -> (f32, f32) {
    let theta = pos as f32 * base.powf(-2.0 * i as f32 / head_dim as f32);
    theta.sin_cos()
}

/// Rotary position encoding in place, pairing element i with element i + head_dim/2.
pub fn rope(heads: &mut [f32], head_dim: usize, pos: usize, base: f32) {
    let half = head_dim / 2;
    for head in heads.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let (sin, cos) = rope_sin_cos(pos, i, head_dim, base);
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl<'a> CpuEngine<'a> {
    pub fn new(cfg: &'a Config, w: &'a Weights, n_ctx: usize) -> Self {
        let per_layer = n_ctx * cfg.kv_dim();
        Self {
            cfg,
            w,
            n_ctx,
            keys: (0..cfg.n_layer).map(|_| vec![0.0; per_layer]).collect(),
            values: (0..cfg.n_layer).map(|_| vec![0.0; per_layer]).collect(),
            pos: 0,
        }
    }

    /// Feeds one token at the next position. Returns the logits for the following token when asked.
    pub fn step(&mut self, token: u32, want_logits: bool) -> Res<Option<Vec<f32>>> {
        let cfg = self.cfg;
        if self.pos >= self.n_ctx {
            return Err(format!("the context of {} tokens is full", self.n_ctx));
        }
        if token as usize >= cfg.n_vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let (e, hd, kv) = (cfg.n_embd, cfg.head_dim, cfg.kv_dim());
        let pos = self.pos;
        let group = cfg.n_head / cfg.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0f32; e];
        self.w.tok_embd.row(token as usize, &mut x);
        let mut h = vec![0f32; e];
        let mut q = vec![0f32; e];
        let mut k = vec![0f32; kv];
        let mut v = vec![0f32; kv];
        let mut mixed = vec![0f32; e];
        let mut proj = vec![0f32; e];
        let mut gate = vec![0f32; cfg.n_ff];
        let mut up = vec![0f32; cfg.n_ff];
        let mut scores = vec![0f32; pos + 1];

        for (il, layer) in self.w.layers.iter().enumerate() {
            // attention
            rms_norm(&x, &layer.attn_norm, cfg.norm_eps, &mut h);
            gemv(&layer.wq, &h, layer.bq.as_deref(), &mut q);
            gemv(&layer.wk, &h, layer.bk.as_deref(), &mut k);
            gemv(&layer.wv, &h, layer.bv.as_deref(), &mut v);
            rope(&mut q, hd, pos, cfg.rope_base);
            rope(&mut k, hd, pos, cfg.rope_base);
            self.keys[il][pos * kv..(pos + 1) * kv].copy_from_slice(&k);
            self.values[il][pos * kv..(pos + 1) * kv].copy_from_slice(&v);

            for head in 0..cfg.n_head {
                let g = head / group; // which stored key/value head this query head reads
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, score) in scores.iter_mut().enumerate() {
                    let key = &self.keys[il][t * kv + g * hd..t * kv + (g + 1) * hd];
                    *score = dot(qh, key) * scale;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0f32;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    total += *score;
                }
                let out = &mut mixed[head * hd..(head + 1) * hd];
                out.fill(0.0);
                for (t, weight) in scores.iter().enumerate() {
                    let value = &self.values[il][t * kv + g * hd..t * kv + (g + 1) * hd];
                    let p = weight / total;
                    for (o, val) in out.iter_mut().zip(value) {
                        *o += p * val;
                    }
                }
            }
            gemv(&layer.wo, &mixed, layer.bo.as_deref(), &mut proj);
            for (xi, pi) in x.iter_mut().zip(&proj) {
                *xi += pi;
            }

            // feed-forward
            rms_norm(&x, &layer.ffn_norm, cfg.norm_eps, &mut h);
            gemv(&layer.w_gate, &h, None, &mut gate);
            gemv(&layer.w_up, &h, None, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = silu(*g) * u;
            }
            gemv(&layer.w_down, &gate, None, &mut proj);
            for (xi, pi) in x.iter_mut().zip(&proj) {
                *xi += pi;
            }
        }
        self.pos += 1;

        if !want_logits {
            return Ok(None);
        }
        rms_norm(&x, &self.w.out_norm, cfg.norm_eps, &mut h);
        let output = self.w.output();
        let mut logits = vec![0f32; output.rows];
        gemv(output, &h, None, &mut logits);
        Ok(Some(logits))
    }
}

pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_handles_any_length() {
        let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
        let b = vec![2f32; 19];
        assert_eq!(dot(&a, &b), 2.0 * (0..19).sum::<i32>() as f32);
    }

    #[test]
    fn gemv_threaded_matches_simple() {
        let (rows, cols) = (3000, 800); // large enough to take the threaded path
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i * 7 % 13) as f32) - 6.0).collect();
        let m = Mat::from_f32(rows, cols, &data);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 5) as f32) - 2.0).collect();
        let bias: Vec<f32> = (0..rows).map(|i| i as f32).collect();
        let mut out = vec![0f32; rows];
        gemv(&m, &x, Some(&bias), &mut out);
        for r in [0, 1, 1499, 2999] {
            let expect = dot(&data[r * cols..(r + 1) * cols], &x) + bias[r];
            assert_eq!(out[r], expect);
        }
    }

    #[test]
    fn rope_at_position_zero_changes_nothing() {
        let mut v: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let before = v.clone();
        rope(&mut v, 8, 0, 10000.0);
        assert_eq!(v, before);
    }

    #[test]
    fn rope_first_pair_rotates_by_the_position() {
        // pair 0 has frequency 1, so position p rotates (x0, x1) by p radians
        let mut v = vec![0f32; 4];
        v[0] = 1.0;
        rope(&mut v, 4, 1, 10000.0);
        assert!((v[0] - 1f32.cos()).abs() < 1e-6);
        assert!((v[2] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_gives_unit_mean_square() {
        let x = [3f32, -4.0, 0.0, 0.0];
        let mut out = [0f32; 4];
        rms_norm(&x, &[1.0; 4], 0.0, &mut out);
        let mean_square: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_square - 1.0).abs() < 1e-6);
    }
}
