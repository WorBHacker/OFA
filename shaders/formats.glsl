// Weight formats, unpacked while multiplying.
//
// Included by shaders that read the weights buffer. The including shader declares
//   uint  w[]   the weights, as packed by src/pack.rs
//   vec4  s4[]  the state, read four values at a time
// and is compiled once per format with one of FMT_F32, FMT_F16, FMT_Q4_0, FMT_Q5_0, FMT_Q8_0,
// FMT_Q4_K, FMT_Q6_K defined. Every format provides
//   BLOCK_ELEMS, BLOCK_WORDS   weights and 32-bit words per block
//   PARTS                      how many parts one block splits into, so that several invocations
//                              can share a row; must match Layout::parts in src/pack.rs
//   part_dot(b, part, xo)      dot product of one part of the block at word b with the state,
//                              where xo is the position of the block's first value in the state
//   block_elem(b, j)           weight j of one block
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

// four values of the state starting at o, a multiple of 4: one 16-byte read
vec4 x4(uint o) {
    return s4[o >> 2];
}

float hsum(vec4 v) {
    return v.x + v.y + v.z + v.w;
}

#if defined(FMT_F32)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 4u;
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
    return hsum(uintBitsToFloat(uvec4(w[b], w[b + 1u], w[b + 2u], w[b + 3u])) * x4(xo));
}

float block_elem(uint b, uint j) {
    return uintBitsToFloat(w[b + j]);
}

#elif defined(FMT_F16)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 2u;
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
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
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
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
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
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
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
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
// Part g is group g: values g*64 .. g*64+63, eight words of nibbles.
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_WORDS = 36u;
const uint PARTS = 4u;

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

float part_dot(uint b, uint g, uint xo) {
    vec2 dd = unpackHalf2x16(w[b]);  // d, dmin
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
    return dd.x * sc0 * hsum(q0) - dd.y * mn0 * hsum(x0) + dd.x * sc1 * hsum(q1) - dd.y * mn1 * hsum(x1);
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
// low nibbles; words 37-52: 64 bytes of high 2-bit pairs. The block is two halves of 128 values;
// in a half, value quarter*32 + l takes nibble (quarter >= 2 ? high : low) of low-byte
// l + (quarter odd ? 32 : 0) and bit pair `quarter` of high-byte l. value = d * subscale * (q - 32)
// Part p is half p/2, run p%2: l = run*16 .. run*16+15 of all four quarters (64 values,
// four sub-scales).
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_WORDS = 53u;
const uint PARTS = 4u;

float subscale(uint b, uint i) {
    return float((int(byte_at(b + 1u, i)) << 24) >> 24);
}

float part_dot(uint b, uint p, uint xo) {
    uint half_index = p >> 1;
    uint run = p & 1u;
    uint lo = b + 5u + half_index * 16u;
    uint hi = b + 37u + half_index * 8u;
    uint xp = xo + half_index * 128u;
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
    uint sc = half_index * 8u + run;
    float total = subscale(b, sc) * hsum(a0) + subscale(b, sc + 2u) * hsum(a1);
    total += subscale(b, sc + 4u) * hsum(a2) + subscale(b, sc + 6u) * hsum(a3);
    return uintBitsToFloat(w[b]) * total;
}

float block_elem(uint b, uint j) {
    uint half_index = j >> 7;
    uint quarter = (j & 127u) >> 5;
    uint l = j & 31u;
    uint low = byte_at(b + 5u, half_index * 64u + l + ((quarter & 1u) != 0u ? 32u : 0u));
    uint high = byte_at(b + 37u, half_index * 32u + l);
    uint nibble = quarter < 2u ? (low & 0xFu) : (low >> 4);
    int q = int(nibble | (((high >> (quarter * 2u)) & 3u) << 4)) - 32;
    return uintBitsToFloat(w[b]) * subscale(b, half_index * 8u + (l >> 4) + quarter * 2u) * float(q);
}

#else
#error no weight format selected
#endif
