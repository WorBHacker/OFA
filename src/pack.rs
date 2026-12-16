//! Re-laying a GGUF tensor out for the GPU without changing a single weight.
//!
//! The file's quantized blocks have sizes such as 22 or 34 bytes, which a shader cannot read
//! in whole 32-bit words. Packing keeps every quantized value and every scale exactly as it
//! is and only reorders and pads a block to a whole number of words, so the shader can unpack
//! the weights while it multiplies. Nothing is expanded to floats.
//!
//! Block layouts on the device, in 32-bit words:
//!   F32   4 values:  4 words
//!   F16   4 values:  2 words (two halves per word)
//!   Q4_0  32 values: scale as f32, 4 words of nibbles
//!   Q5_0  32 values: scale as f32, 1 word of fifth bits, 4 words of nibbles
//!   Q8_0  32 values: scale as f32, 8 words of bytes
//!   Q4_K  256 values: the file's 144 bytes unchanged (36 words)
//!   Q6_K  256 values: scale as f32, 4 words of sub-scales, 32 words low nibbles, 16 words high bits

use crate::gguf::TensorType;
use crate::gpu::Res;
use crate::half::f16_to_f32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Weights per block.
    pub elems: u32,
    /// 32-bit words per block on the device.
    pub words: u32,
    /// Parts one block splits into, so that several invocations can share a row
    /// (PARTS in shaders/formats.glsl).
    pub parts: u32,
}

/// The device layout of a tensor type; None for a type the shaders cannot read yet.
pub fn layout(ty: TensorType) -> Option<Layout> {
    let (elems, words, parts) = match ty {
        TensorType::F32 => (4, 4, 1),
        TensorType::F16 => (4, 2, 1),
        TensorType::Q4_0 => (32, 5, 1),
        TensorType::Q5_0 => (32, 6, 1),
        TensorType::Q8_0 => (32, 9, 1),
        TensorType::Q4K => (256, 36, 4),
        TensorType::Q6K => (256, 53, 4),
        TensorType::Q5K | TensorType::Other(_) => return None,
    };
    Some(Layout { elems, words, parts })
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn scale_bits(half: &[u8]) -> u32 {
    f16_to_f32(u16::from_le_bytes([half[0], half[1]])).to_bits()
}

/// Packs the raw bytes of a tensor (as stored in the file) into device words.
pub fn pack(ty: TensorType, raw: &[u8], elements: usize) -> Res<Vec<u32>> {
    let layout = layout(ty).ok_or_else(|| format!("type {} cannot be used on the GPU yet", ty.name()))?;
    let (_, file_bytes) = ty.block().expect("a type with a device layout has a file layout");
    // file blocks of F32/F16 hold one value; group them by four to match the device block
    let file_block = match ty {
        TensorType::F32 => 16,
        TensorType::F16 => 8,
        _ => file_bytes as usize,
    };
    let elems = layout.elems as usize;
    if elements % elems != 0 || raw.len() != elements / elems * file_block {
        return Err(format!("{} data has the wrong size for {elements} values", ty.name()));
    }
    let mut out = Vec::with_capacity(elements / elems * layout.words as usize);
    for b in raw.chunks_exact(file_block) {
        match ty {
            TensorType::F32 | TensorType::F16 | TensorType::Q4K => out.extend(b.chunks_exact(4).map(word)),
            TensorType::Q4_0 => {
                out.push(scale_bits(&b[0..2]));
                out.extend(b[2..18].chunks_exact(4).map(word));
            }
            TensorType::Q5_0 => {
                out.push(scale_bits(&b[0..2]));
                out.push(word(&b[2..6]));
                out.extend(b[6..22].chunks_exact(4).map(word));
            }
            TensorType::Q8_0 => {
                out.push(scale_bits(&b[0..2]));
                out.extend(b[2..34].chunks_exact(4).map(word));
            }
            TensorType::Q6K => {
                out.push(scale_bits(&b[208..210]));
                out.extend(b[192..208].chunks_exact(4).map(word));
                out.extend(b[0..128].chunks_exact(4).map(word));
                out.extend(b[128..192].chunks_exact(4).map(word));
            }
            TensorType::Q5K | TensorType::Other(_) => unreachable!("rejected above"),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_layout() {
        for (ty, elements) in [
            (TensorType::F32, 8),
            (TensorType::F16, 8),
            (TensorType::Q4_0, 64),
            (TensorType::Q5_0, 64),
            (TensorType::Q8_0, 64),
            (TensorType::Q4K, 512),
            (TensorType::Q6K, 512),
        ] {
            let (per_block, bytes) = ty.block().unwrap();
            let raw = vec![0u8; elements / per_block as usize * bytes as usize];
            let l = layout(ty).unwrap();
            let packed = pack(ty, &raw, elements).unwrap();
            assert_eq!(packed.len(), elements / l.elems as usize * l.words as usize, "{}", ty.name());
        }
    }

    #[test]
    fn q8_0_keeps_scale_and_bytes() {
        let mut raw = vec![0u8; 34];
        raw[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        raw[2] = 7;
        raw[5] = 0x80;
        let packed = pack(TensorType::Q8_0, &raw, 32).unwrap();
        assert_eq!(f32::from_bits(packed[0]), 0.5);
        assert_eq!(packed[1], 0x8000_0007);
    }

    #[test]
    fn q6_k_reorders_fields() {
        let mut raw = vec![0u8; 210];
        raw[0] = 0xAB; // first low-nibble byte
        raw[128] = 0xCD; // first high-bits byte
        raw[192] = 0x11; // first sub-scale
        raw[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
        let packed = pack(TensorType::Q6K, &raw, 256).unwrap();
        assert_eq!(f32::from_bits(packed[0]), 1.0);
        assert_eq!(packed[1] & 0xFF, 0x11);
        assert_eq!(packed[5] & 0xFF, 0xAB);
        assert_eq!(packed[37] & 0xFF, 0xCD);
    }

    #[test]
    fn unsupported_and_wrong_sizes_are_rejected() {
        assert!(pack(TensorType::Q5K, &[0u8; 176], 256).is_err());
        assert!(pack(TensorType::Q8_0, &[0u8; 33], 32).is_err());
        assert!(pack(TensorType::F32, &[0u8; 12], 3).is_err());
    }
}
