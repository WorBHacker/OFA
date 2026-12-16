//! Unpacking of quantized GGUF tensors to 32-bit floats.
//!
//! The block layouts and the arithmetic order follow ggml (ggml-common.h, ggml-quants.c),
//! so the values are bit-for-bit what llama.cpp computes with.

use crate::gguf::TensorType;
use crate::gpu::Res;
use crate::half::f16_to_f32;

fn half(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub fn dequantize(ty: TensorType, data: &[u8], elements: usize) -> Res<Vec<f32>> {
    let mut out = vec![0f32; elements];
    dequantize_into(ty, data, &mut out)?;
    Ok(out)
}

/// Unpacks `data` into `out`; `out.len()` is the number of values.
pub fn dequantize_into(ty: TensorType, data: &[u8], out: &mut [f32]) -> Res<()> {
    let elements = out.len();
    let (per_block, block_bytes) = ty.block().ok_or_else(|| format!("type {} is not supported yet", ty.name()))?;
    let (per_block, block_bytes) = (per_block as usize, block_bytes as usize);
    if elements % per_block != 0 || data.len() != elements / per_block * block_bytes {
        return Err(format!("{} data has the wrong size for {elements} elements", ty.name()));
    }
    let blocks = data.chunks_exact(block_bytes).zip(out.chunks_exact_mut(per_block));
    match ty {
        TensorType::F32 => {
            for (b, y) in blocks {
                y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        TensorType::F16 => {
            for (b, y) in blocks {
                y[0] = half(b);
            }
        }
        TensorType::Q8_0 => {
            // half scale, 32 signed bytes
            for (b, y) in blocks {
                let d = half(b);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        TensorType::Q4_0 => {
            // half scale, 16 bytes of 4-bit values offset by 8
            for (b, y) in blocks {
                let d = half(b);
                let qs = &b[2..18];
                for j in 0..16 {
                    y[j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
                    y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        TensorType::Q5_0 => {
            // half scale, 32 fifth bits, 16 bytes of low nibbles
            for (b, y) in blocks {
                let d = half(b);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                let qs = &b[6..22];
                for j in 0..16 {
                    let high0 = (((qh >> j) << 4) & 0x10) as u8;
                    let high1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let x0 = ((qs[j] & 0x0F) | high0) as i32 - 16;
                    let x1 = ((qs[j] >> 4) | high1) as i32 - 16;
                    y[j] = x0 as f32 * d;
                    y[j + 16] = x1 as f32 * d;
                }
            }
        }
        TensorType::Q4K => {
            // half d, half dmin, 12 bytes of 6-bit scales and mins, 128 bytes of 4-bit values
            for (b, y) in blocks {
                let d = half(&b[0..2]);
                let min = half(&b[2..4]);
                let scales = &b[4..16];
                let qs = &b[16..144];
                for group in 0..4 {
                    let (sc1, m1) = scale_min_k4(group * 2, scales);
                    let (sc2, m2) = scale_min_k4(group * 2 + 1, scales);
                    let (d1, min1) = (d * sc1 as f32, min * m1 as f32);
                    let (d2, min2) = (d * sc2 as f32, min * m2 as f32);
                    let q = &qs[group * 32..group * 32 + 32];
                    let out = &mut y[group * 64..group * 64 + 64];
                    for l in 0..32 {
                        out[l] = d1 * (q[l] & 0x0F) as f32 - min1;
                        out[l + 32] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                }
            }
        }
        TensorType::Q6K => {
            // 128 bytes of low nibbles, 64 bytes of high 2-bit pairs, 16 signed scales, half d
            for (b, y) in blocks {
                let d = half(&b[208..210]);
                for part in 0..2 {
                    let ql = &b[part * 64..part * 64 + 64];
                    let qh = &b[128 + part * 32..128 + part * 32 + 32];
                    let sc = &b[192 + part * 8..192 + part * 8 + 8];
                    let out = &mut y[part * 128..part * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        out[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        out[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        out[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        TensorType::Q5K | TensorType::Other(_) => {
            return Err(format!("type {} is not supported yet", ty.name()));
        }
    }
    Ok(())
}

/// The 6-bit scale and min of sub-block `j` of a Q4_K block (ggml: get_scale_min_k4).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_block() {
        let mut block = vec![0u8; 34];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // scale 0.5
        block[2] = 4;
        block[3] = (-6i8) as u8;
        let y = dequantize(TensorType::Q8_0, &block, 32).unwrap();
        assert_eq!(y[0], 2.0);
        assert_eq!(y[1], -3.0);
        assert_eq!(y[2], 0.0);
    }

    #[test]
    fn q5_0_block() {
        let mut block = vec![0u8; 22];
        block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // scale 1.0
        block[2..6].copy_from_slice(&((1u32) | (1 << 16)).to_le_bytes()); // fifth bit of elements 0 and 16
        block[6] = 0x21; // element 0 low nibble 1, element 16 low nibble 2
        let y = dequantize(TensorType::Q5_0, &block, 32).unwrap();
        assert_eq!(y[0], (0x11 - 16) as f32); // 1
        assert_eq!(y[16], (0x12 - 16) as f32); // 2
        assert_eq!(y[1], -16.0); // all bits zero
    }

    #[test]
    fn q4_k_block() {
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        block[2..4].copy_from_slice(&0x3c00u16.to_le_bytes()); // dmin = 1
        block[4] = 3; // scale of sub-block 0
        block[8] = 2; // min of sub-block 0
        block[16] = 0x05; // first value 5
        let y = dequantize(TensorType::Q4K, &block, 256).unwrap();
        assert_eq!(y[0], 3.0 * 5.0 - 2.0);
        assert_eq!(y[1], -2.0);
        assert_eq!(y[32], 0.0); // sub-block 1 has scale 0 and min 0
    }

    #[test]
    fn q6_k_block() {
        let mut block = vec![0u8; 210];
        block[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        block[192] = 2; // scale of the first 16 values
        block[0] = 0x0F; // low nibble 15
        block[128] = 0b11; // high bits 3 -> 63
        let y = dequantize(TensorType::Q6K, &block, 256).unwrap();
        assert_eq!(y[0], 2.0 * (63 - 32) as f32);
        assert_eq!(y[1], 2.0 * -32.0);
    }

    #[test]
    fn wrong_size_is_rejected() {
        assert!(dequantize(TensorType::Q8_0, &[0u8; 33], 32).is_err());
        assert!(dequantize(TensorType::Q4K, &[0u8; 144], 255).is_err());
    }
}
