// Weight formats, unpacked while multiplying.
//
// Included by shaders that read the weights buffer. The including shader declares
//   uint  w[]   the weights, as packed by src/pack.rs
//   float s[]   the state
// and is compiled once per format with one of FMT_F32, FMT_F16, FMT_Q4_0, FMT_Q5_0, FMT_Q8_0,
// FMT_Q4_K, FMT_Q6_K defined. Every format provides
//   BLOCK_ELEMS, BLOCK_WORDS        weights and 32-bit words per block
//   block_dot(base, xo)             dot product of one block with the state vector at xo
//   block_elem(base, j)             weight j of one block
// The arithmetic follows ggml's dequantization, so the values are the ones llama.cpp uses.

uvec4 bytes4(uint v) {
    return (uvec4(v) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu;
}

ivec4 signed_bytes4(uint v) {
    return (ivec4(int(v)) << ivec4(24, 16, 8, 0)) >> 24;
}

// byte i of the byte sequence that starts at word `first`
uint byte_at(uint first, uint i) {
    return (w[first + (i >> 2)] >> ((i & 3u) * 8u)) & 0xFFu;
}

vec4 x4(uint o) {
    return vec4(s[o], s[o + 1u], s[o + 2u], s[o + 3u]);
}

float hsum(vec4 v) {
    return v.x + v.y + v.z + v.w;
}

#if defined(FMT_F32)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 4u;

float block_dot(uint b, uint xo) {
    vec4 v = vec4(uintBitsToFloat(w[b]), uintBitsToFloat(w[b + 1u]), uintBitsToFloat(w[b + 2u]),
                  uintBitsToFloat(w[b + 3u]));
    return hsum(v * x4(xo));
}

float block_elem(uint b, uint j) {
    return uintBitsToFloat(w[b + j]);
}

#elif defined(FMT_F16)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 2u;

float block_dot(uint b, uint xo) {
    return hsum(vec4(unpackHalf2x16(w[b]), unpackHalf2x16(w[b + 1u])) * x4(xo));
}

float block_elem(uint b, uint j) {
    vec2 pair = unpackHalf2x16(w[b + (j >> 1)]);
    return (j & 1u) == 0u ? pair.x : pair.y;
}

#elif defined(FMT_Q4_0)

// word 0: scale; words 1-4: 16 bytes, low nibble = value j, high nibble = value j + 16; value = (q - 8) * scale
const uint BLOCK_ELEMS = 32u;
const uint BLOCK_WORDS = 5u;

float block_dot(uint b, uint xo) {
    vec4 acc = vec4(0.0);
    for (uint k = 0u; k < 4u; ++k) {
        uvec4 by = bytes4(w[b + 1u + k]);
        acc += vec4(ivec4(by & 0xFu) - 8) * x4(xo + k * 4u);
        acc += vec4(ivec4(by >> 4) - 8) * x4(xo + 16u + k * 4u);
    }
    return uintBitsToFloat(w[b]) * hsum(acc);
}

float block_elem(uint b, uint j) {
    uint by = byte_at(b + 1u, j & 15u);
    uint q = j < 16u ? (by & 0xFu) : (by >> 4);
    return float(int(q) - 8) * uintBitsToFloat(w[b]);
}

#elif defined(FMT_Q5_0)

// word 0: scale; word 1: the fifth bit of every value (bit j belongs to value j);
// words 2-5: 16 bytes, low nibble = value j, high nibble = value j + 16; value = (q - 16) * scale
const uint BLOCK_ELEMS = 32u;
const uint BLOCK_WORDS = 6u;

float block_dot(uint b, uint xo) {
    uint fifth = w[b + 1u];
    vec4 acc = vec4(0.0);
    for (uint k = 0u; k < 4u; ++k) {
        uvec4 by = bytes4(w[b + 2u + k]);
        uvec4 top_lo = (uvec4(fifth >> (k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
        uvec4 top_hi = (uvec4(fifth >> (16u + k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
        acc += vec4(ivec4((by & 0xFu) | (top_lo << 4)) - 16) * x4(xo + k * 4u);
        acc += vec4(ivec4((by >> 4) | (top_hi << 4)) - 16) * x4(xo + 16u + k * 4u);
    }
    return uintBitsToFloat(w[b]) * hsum(acc);
}

float block_elem(uint b, uint j) {
    uint by = byte_at(b + 2u, j & 15u);
    uint nibble = j < 16u ? (by & 0xFu) : (by >> 4);
    uint top = (w[b + 1u] >> j) & 1u;
    return float(int(nibble | (top << 4)) - 16) * uintBitsToFloat(w[b]);
}

#elif defined(FMT_Q8_0)

// word 0: scale; words 1-8: 32 signed bytes; value = q * scale
const uint BLOCK_ELEMS = 32u;
const uint BLOCK_WORDS = 9u;

float block_dot(uint b, uint xo) {
    vec4 acc = vec4(0.0);
    for (uint k = 0u; k < 8u; ++k) {
        acc += vec4(signed_bytes4(w[b + 1u + k])) * x4(xo + k * 4u);
    }
    return uintBitsToFloat(w[b]) * hsum(acc);
}

float block_elem(uint b, uint j) {
    return float(signed_bytes4(w[b + 1u + (j >> 2)])[j & 3u]) * uintBitsToFloat(w[b]);
}

#elif defined(FMT_Q4_K)

// word 0: two halves, d and dmin; words 1-3: 12 bytes of 6-bit scales and mins for the eight
// sub-blocks of 32 values; words 4-35: 128 bytes of nibbles. Sub-blocks 2g and 2g+1 share the
// 32 bytes of group g: low nibbles belong to 2g, high nibbles to 2g+1.
// value = d * scale * q - dmin * min
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_WORDS = 36u;

// the 6-bit scale and min of sub-block j (ggml: get_scale_min_k4)
void scale_min(uint b, uint j, out float scale, out float low) {
    uint sc;
    uint mn;
    if (j < 4u) {
        sc = byte_at(b + 1u, j) & 63u;
        mn = byte_at(b + 1u, j + 4u) & 63u;
    } else {
        uint packed = byte_at(b + 1u, j + 4u);
        sc = (packed & 0xFu) | ((byte_at(b + 1u, j - 4u) >> 6) << 4);
        mn = (packed >> 4) | ((byte_at(b + 1u, j) >> 6) << 4);
    }
    scale = float(sc);
    low = float(mn);
}

float block_dot(uint b, uint xo) {
    vec2 dd = unpackHalf2x16(w[b]);  // d, dmin
    float total = 0.0;
    for (uint g = 0u; g < 4u; ++g) {
        float sc0, mn0, sc1, mn1;
        scale_min(b, g * 2u, sc0, mn0);
        scale_min(b, g * 2u + 1u, sc1, mn1);
        vec4 q0 = vec4(0.0);  // sum of q * x over sub-block 2g
        vec4 q1 = vec4(0.0);  // ... over sub-block 2g+1
        vec4 x0 = vec4(0.0);  // sum of x over sub-block 2g
        vec4 x1 = vec4(0.0);
        uint qs = b + 4u + g * 8u;
        uint xg = xo + g * 64u;
        for (uint k = 0u; k < 8u; ++k) {
            uvec4 by = bytes4(w[qs + k]);
            vec4 a = x4(xg + k * 4u);
            vec4 c = x4(xg + 32u + k * 4u);
            q0 += vec4(by & 0xFu) * a;
            x0 += a;
            q1 += vec4(by >> 4) * c;
            x1 += c;
        }
        total += dd.x * sc0 * hsum(q0) - dd.y * mn0 * hsum(x0);
        total += dd.x * sc1 * hsum(q1) - dd.y * mn1 * hsum(x1);
    }
    return total;
}

float block_elem(uint b, uint j) {
    vec2 dd = unpackHalf2x16(w[b]);
    uint sub = j >> 5;
    uint by = byte_at(b + 4u, (sub >> 1) * 32u + (j & 31u));
    uint q = (sub & 1u) == 0u ? (by & 0xFu) : (by >> 4);
    float sc, mn;
    scale_min(b, sub, sc, mn);
    return dd.x * sc * float(q) - dd.y * mn;
}

#elif defined(FMT_Q6_K)

// word 0: scale d; words 1-4: 16 signed sub-scales, one per 16 values; words 5-36: 128 bytes of
// low nibbles; words 37-52: 64 bytes of high 2-bit pairs. The block is two parts of 128 values;
// in a part, value quarter*32 + l takes nibble (quarter >= 2 ? high : low) of low-byte
// l + (quarter odd ? 32 : 0) and bit pair `quarter` of high-byte l. value = d * subscale * (q - 32)
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_WORDS = 53u;

float subscale(uint b, uint i) {
    return float((int(byte_at(b + 1u, i)) << 24) >> 24);
}

float block_dot(uint b, uint xo) {
    float total = 0.0;
    for (uint part = 0u; part < 2u; ++part) {
        uint lo = b + 5u + part * 16u;
        uint hi = b + 37u + part * 8u;
        uint xp = xo + part * 128u;
        // run 0 covers l = 0..15, run 1 covers l = 16..31; each run has its own four sub-scales
        for (uint run = 0u; run < 2u; ++run) {
            vec4 a0 = vec4(0.0);
            vec4 a1 = vec4(0.0);
            vec4 a2 = vec4(0.0);
            vec4 a3 = vec4(0.0);
            for (uint k = 0u; k < 4u; ++k) {
                uint lw = run * 4u + k;
                uint l = lw * 4u;
                uvec4 A = bytes4(w[lo + lw]);
                uvec4 B = bytes4(w[lo + 8u + lw]);
                uvec4 H = bytes4(w[hi + lw]);
                a0 += vec4(ivec4((A & 0xFu) | ((H & 3u) << 4)) - 32) * x4(xp + l);
                a1 += vec4(ivec4((B & 0xFu) | (((H >> 2) & 3u) << 4)) - 32) * x4(xp + 32u + l);
                a2 += vec4(ivec4((A >> 4) | (((H >> 4) & 3u) << 4)) - 32) * x4(xp + 64u + l);
                a3 += vec4(ivec4((B >> 4) | (((H >> 6) & 3u) << 4)) - 32) * x4(xp + 96u + l);
            }
            uint sc = part * 8u + run;
            total += subscale(b, sc) * hsum(a0) + subscale(b, sc + 2u) * hsum(a1);
            total += subscale(b, sc + 4u) * hsum(a2) + subscale(b, sc + 6u) * hsum(a3);
        }
    }
    return uintBitsToFloat(w[b]) * total;
}

float block_elem(uint b, uint j) {
    uint part = j >> 7;
    uint quarter = (j & 127u) >> 5;
    uint l = j & 31u;
    uint low = byte_at(b + 5u, part * 64u + l + ((quarter & 1u) != 0u ? 32u : 0u));
    uint high = byte_at(b + 37u, part * 32u + l);
    uint nibble = quarter < 2u ? (low & 0xFu) : (low >> 4);
    int q = int(nibble | (((high >> (quarter * 2u)) & 3u) << 4)) - 32;
    return uintBitsToFloat(w[b]) * subscale(b, part * 8u + (l >> 4) + quarter * 2u) * float(q);
}

#else
#error no weight format selected
#endif
