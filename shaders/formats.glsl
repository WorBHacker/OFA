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
// A shader that multiplies a batch of tokens (gemm.comp) defines TQ, RB and X_STRIDE and declares
//   vec4 acc[RB][TQ]   one sum per row and token, four tokens to a vector
// before including this file, and gets
//   block_accum(b, xo)         adds to acc, for each of RB rows and each of the 4 * TQ tokens,
//                              the dot product of the row's block at word b[row] with that
//                              token's values; xo is where the first token's values for this
//                              block start, token t's are t * X_STRIDE further on
// A shader that also declares
//   uvec4 w4[]  the weights read four words at a time, every matrix starting at a multiple of four
// defines W4, and the formats whose blocks are a whole number of such reads (Q4_K) use them.
// A shader that multiplies several rows by one vector (gemv.comp) defines STREAMS and gets
//   part_dots(b, part, xo, sum)  adds to sum[], for each of STREAMS rows, the dot product of one
//                              part of the row's block at word b[row] with the state at xo; the
//                              state is read once for all the rows
// A shader that multiplies in tiles (gemm_blocks.comp) defines TILE and gets
//   unpack32(b, i, left, v)    32 weights of a row as eight vectors: values i * 32 .. i * 32 + 31
//                              of the block at word b (for the formats with 4-value blocks, of
//                              the eight blocks starting there, of which only the first `left`
//                              values exist: the rest come out as zeros)
// A shader that multiplies with 8-bit integers (gemm_int8.comp) defines INT8, declares
//   bool MIXED   whether the weights' bytes are multiplied as unsigned ones
// and gets, for the quantized formats only:
//   SUBS                       sub-blocks of 32 values per block
//   BYTE_OFFSET                0, or with MIXED what every byte of a format whose values can
//                              be negative was raised by to make it unsigned
//   sub_int8(b, i, q, d, m)    sub-block i of the block at word b as eight words of four signed
//                              bytes (with MIXED unsigned ones), value 4j + c in byte c of word
//                              j. With an input whose 32 values are bytes times a scale, the
//                              sub-block's product is the scale times d.x * (dot product of
//                              words 0-3 with the input's bytes, less BYTE_OFFSET times the
//                              sum of those bytes) + d.y * (the same of words 4-7) - m * (sum
//                              of all the bytes): m takes off an offset or a minimum the format
//                              subtracts from every value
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

#ifdef TQ
// Four unpacked weights of each of the RB rows, times the four values at o of every token of
// the group. The inputs are read once and used for all the rows.
void accum(vec4 wv[RB], uint o) {
    for (uint q = 0u; q < TQ; ++q) {
        vec4 x0 = x4(o);
        vec4 x1 = x4(o + X_STRIDE);
        vec4 x2 = x4(o + 2u * X_STRIDE);
        vec4 x3 = x4(o + 3u * X_STRIDE);
        for (uint r = 0u; r < RB; ++r) {
            acc[r][q] += vec4(dot(wv[r], x0), dot(wv[r], x1), dot(wv[r], x2), dot(wv[r], x3));
        }
        o += 4u * X_STRIDE;
    }
}
#endif

#if defined(FMT_F32)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 4u;
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
    return hsum(uintBitsToFloat(uvec4(w[b], w[b + 1u], w[b + 2u], w[b + 3u])) * x4(xo));
}

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    vec4 x = x4(xo);
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += dot(uintBitsToFloat(uvec4(w[b[r]], w[b[r] + 1u], w[b[r] + 2u], w[b[r] + 3u])), x);
    }
}
#endif
#endif

float block_elem(uint b, uint j) {
    return uintBitsToFloat(w[b + j]);
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    vec4 wv[RB];
    for (uint r = 0u; r < RB; ++r) {
        wv[r] = uintBitsToFloat(uvec4(w[b[r]], w[b[r] + 1u], w[b[r] + 2u], w[b[r] + 3u]));
    }
    accum(wv, xo);
}
#endif

#ifdef TILE
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    for (uint j = 0u; j < 8u; ++j) {
        uint p = b + j * 4u;
        v[j] = j * 4u < left ? uintBitsToFloat(uvec4(w[p], w[p + 1u], w[p + 2u], w[p + 3u])) : vec4(0.0);
    }
}
#endif

#elif defined(FMT_F16)

const uint BLOCK_ELEMS = 4u;
const uint BLOCK_WORDS = 2u;
const uint PARTS = 1u;

float part_dot(uint b, uint part, uint xo) {
    return hsum(vec4(unpackHalf2x16(w[b]), unpackHalf2x16(w[b + 1u])) * x4(xo));
}

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    vec4 x = x4(xo);
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += dot(vec4(unpackHalf2x16(w[b[r]]), unpackHalf2x16(w[b[r] + 1u])), x);
    }
}
#endif
#endif

float block_elem(uint b, uint j) {
    vec2 pair = unpackHalf2x16(w[b + (j >> 1)]);
    return (j & 1u) == 0u ? pair.x : pair.y;
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    vec4 wv[RB];
    for (uint r = 0u; r < RB; ++r) {
        wv[r] = vec4(unpackHalf2x16(w[b[r]]), unpackHalf2x16(w[b[r] + 1u]));
    }
    accum(wv, xo);
}
#endif

#ifdef TILE
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    for (uint j = 0u; j < 8u; ++j) {
        uint p = b + j * 2u;
        v[j] = j * 4u < left ? vec4(unpackHalf2x16(w[p]), unpackHalf2x16(w[p + 1u])) : vec4(0.0);
    }
}
#endif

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

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    float acc[STREAMS];
    for (uint r = 0u; r < STREAMS; ++r) {
        acc[r] = 0.0;
    }
    for (uint k = 0u; k < 4u; ++k) {
        vec4 lo = x4(xo + k * 4u);
        vec4 hi = x4(xo + 16u + k * 4u);
        for (uint r = 0u; r < STREAMS; ++r) {
            uvec4 by = bytes4(w[b[r] + 1u + k]);
            acc[r] += dot(vec4(ivec4(by & 0xFu) - 8), lo) + dot(vec4(ivec4(by >> 4) - 8), hi);
        }
    }
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += uintBitsToFloat(w[b[r]]) * acc[r];
    }
}
#endif
#endif

float block_elem(uint b, uint j) {
    uint by = byte_at(b + 1u, j & 15u);
    uint q = j < 16u ? (by & 0xFu) : (by >> 4);
    return float(int(q) - 8) * uintBitsToFloat(w[b]);
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    for (uint k = 0u; k < 4u; ++k) {
        vec4 lo[RB];
        vec4 hi[RB];
        for (uint r = 0u; r < RB; ++r) {
            float d = uintBitsToFloat(w[b[r]]);
            uvec4 by = bytes4(w[b[r] + 1u + k]);
            lo[r] = vec4(ivec4(by & 0xFu) - 8) * d;
            hi[r] = vec4(ivec4(by >> 4) - 8) * d;
        }
        accum(lo, xo + k * 4u);
        accum(hi, xo + 16u + k * 4u);
    }
}
#endif

#ifdef TILE
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    float d = uintBitsToFloat(w[b]);
    for (uint k = 0u; k < 4u; ++k) {
        uvec4 by = bytes4(w[b + 1u + k]);
        v[k] = vec4(ivec4(by & 0xFu) - 8) * d;
        v[4u + k] = vec4(ivec4(by >> 4) - 8) * d;
    }
}
#endif

#ifdef INT8
const uint SUBS = 1u;
const int BYTE_OFFSET = 0;

// the nibbles as they are, 0-15; the offset of 8 is taken off through the input's sum
void sub_int8(uint b, uint i, out uint q[8], out vec2 d, out float m) {
    for (uint k = 0u; k < 4u; ++k) {
        uint v = w[b + 1u + k];
        q[k] = v & 0x0F0F0F0Fu;
        q[4u + k] = (v >> 4) & 0x0F0F0F0Fu;
    }
    float scale = uintBitsToFloat(w[b]);
    d = vec2(scale);
    m = 8.0 * scale;
}
#endif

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

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    float acc[STREAMS];
    for (uint r = 0u; r < STREAMS; ++r) {
        acc[r] = 0.0;
    }
    for (uint k = 0u; k < 4u; ++k) {
        vec4 lo = x4(xo + k * 4u);
        vec4 hi = x4(xo + 16u + k * 4u);
        for (uint r = 0u; r < STREAMS; ++r) {
            uint fifth = w[b[r] + 1u];
            uvec4 by = bytes4(w[b[r] + 2u + k]);
            uvec4 top_lo = (uvec4(fifth >> (k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
            uvec4 top_hi = (uvec4(fifth >> (16u + k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
            acc[r] += dot(vec4(ivec4((by & 0xFu) | (top_lo << 4)) - 16), lo);
            acc[r] += dot(vec4(ivec4((by >> 4) | (top_hi << 4)) - 16), hi);
        }
    }
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += uintBitsToFloat(w[b[r]]) * acc[r];
    }
}
#endif
#endif

float block_elem(uint b, uint j) {
    uint by = byte_at(b + 2u, j & 15u);
    uint nibble = j < 16u ? (by & 0xFu) : (by >> 4);
    uint top = (w[b + 1u] >> j) & 1u;
    return float(int(nibble | (top << 4)) - 16) * uintBitsToFloat(w[b]);
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    for (uint k = 0u; k < 4u; ++k) {
        vec4 lo[RB];
        vec4 hi[RB];
        for (uint r = 0u; r < RB; ++r) {
            float d = uintBitsToFloat(w[b[r]]);
            uint fifth = w[b[r] + 1u];
            uvec4 by = bytes4(w[b[r] + 2u + k]);
            uvec4 top_lo = (uvec4(fifth >> (k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
            uvec4 top_hi = (uvec4(fifth >> (16u + k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
            lo[r] = vec4(ivec4((by & 0xFu) | (top_lo << 4)) - 16) * d;
            hi[r] = vec4(ivec4((by >> 4) | (top_hi << 4)) - 16) * d;
        }
        accum(lo, xo + k * 4u);
        accum(hi, xo + 16u + k * 4u);
    }
}
#endif

#ifdef TILE
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    float d = uintBitsToFloat(w[b]);
    uint fifth = w[b + 1u];
    for (uint k = 0u; k < 4u; ++k) {
        uvec4 by = bytes4(w[b + 2u + k]);
        uvec4 top_lo = (uvec4(fifth >> (k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
        uvec4 top_hi = (uvec4(fifth >> (16u + k * 4u)) >> uvec4(0u, 1u, 2u, 3u)) & 1u;
        v[k] = vec4(ivec4((by & 0xFu) | (top_lo << 4)) - 16) * d;
        v[4u + k] = vec4(ivec4((by >> 4) | (top_hi << 4)) - 16) * d;
    }
}
#endif

#ifdef INT8
const uint SUBS = 1u;
const int BYTE_OFFSET = 0;

// bit c of t to bit 4 of byte c: the four copies of t the product makes do not overlap
uint fifth_bits(uint t) {
    return ((t * 0x00204081u) & 0x01010101u) << 4;
}

// the 5-bit values as they are, 0-31; the offset of 16 is taken off through the input's sum
void sub_int8(uint b, uint i, out uint q[8], out vec2 d, out float m) {
    uint fifth = w[b + 1u];
    for (uint k = 0u; k < 4u; ++k) {
        uint v = w[b + 2u + k];
        q[k] = (v & 0x0F0F0F0Fu) | fifth_bits((fifth >> (k * 4u)) & 0xFu);
        q[4u + k] = ((v >> 4) & 0x0F0F0F0Fu) | fifth_bits((fifth >> (16u + k * 4u)) & 0xFu);
    }
    float scale = uintBitsToFloat(w[b]);
    d = vec2(scale);
    m = 16.0 * scale;
}
#endif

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

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    float acc[STREAMS];
    for (uint r = 0u; r < STREAMS; ++r) {
        acc[r] = 0.0;
    }
    for (uint k = 0u; k < 8u; ++k) {
        vec4 x = x4(xo + k * 4u);
        for (uint r = 0u; r < STREAMS; ++r) {
            acc[r] += dot(vec4(signed_bytes4(w[b[r] + 1u + k])), x);
        }
    }
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += uintBitsToFloat(w[b[r]]) * acc[r];
    }
}
#endif
#endif

float block_elem(uint b, uint j) {
    return float(signed_bytes4(w[b + 1u + (j >> 2)])[j & 3u]) * uintBitsToFloat(w[b]);
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    for (uint k = 0u; k < 8u; ++k) {
        vec4 wv[RB];
        for (uint r = 0u; r < RB; ++r) {
            wv[r] = vec4(signed_bytes4(w[b[r] + 1u + k])) * uintBitsToFloat(w[b[r]]);
        }
        accum(wv, xo + k * 4u);
    }
}
#endif

#ifdef TILE
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    float d = uintBitsToFloat(w[b]);
    for (uint k = 0u; k < 8u; ++k) {
        v[k] = vec4(signed_bytes4(w[b + 1u + k])) * d;
    }
}
#endif

#ifdef INT8
const uint SUBS = 1u;
const int BYTE_OFFSET = MIXED ? 128 : 0;

// the signed bytes as they are; with MIXED their top bits flipped, which raises each by 128
void sub_int8(uint b, uint i, out uint q[8], out vec2 d, out float m) {
    uint flip = MIXED ? 0x80808080u : 0u;
    for (uint k = 0u; k < 8u; ++k) {
        q[k] = w[b + 1u + k] ^ flip;
    }
    d = vec2(uintBitsToFloat(w[b]));
    m = 0.0;
}
#endif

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

#ifdef W4
// The same with the weights read four words at a time (w4[], the block starting at a multiple
// of four words): the block's first four words, which hold d, dmin and every scale and min,
// are one read, and a part's eight words of nibbles are two.
void scale_min(uvec4 head, uint j, out float scale, out float low) {
    // byte i of the twelve bytes that follow the first word
#define HEAD_BYTE(i) ((head[1u + ((i) >> 2)] >> (((i) & 3u) * 8u)) & 0xFFu)
    uint sc;
    uint mn;
    if (j < 4u) {
        sc = HEAD_BYTE(j) & 63u;
        mn = HEAD_BYTE(j + 4u) & 63u;
    } else {
        uint packed = HEAD_BYTE(j + 4u);
        sc = (packed & 0xFu) | ((HEAD_BYTE(j - 4u) >> 6) << 4);
        mn = (packed >> 4) | ((HEAD_BYTE(j) >> 6) << 4);
    }
#undef HEAD_BYTE
    scale = float(sc);
    low = float(mn);
}

float part_dot(uint b, uint g, uint xo) {
    uvec4 head = w4[b >> 2];
    vec2 dd = unpackHalf2x16(head.x);  // d, dmin
    float sc0, mn0, sc1, mn1;
    scale_min(head, g * 2u, sc0, mn0);
    scale_min(head, g * 2u + 1u, sc1, mn1);
    vec4 q0 = vec4(0.0);  // sum of q * x over sub-block 2g
    vec4 q1 = vec4(0.0);  // ... over sub-block 2g+1
    vec4 x0 = vec4(0.0);  // sum of x over sub-block 2g
    vec4 x1 = vec4(0.0);
    uint qs = (b >> 2) + 1u + g * 2u;
    uint xg = xo + g * 64u;
    for (uint h = 0u; h < 2u; ++h) {
        uvec4 words = w4[qs + h];
        for (uint k = 0u; k < 4u; ++k) {
            uvec4 by = bytes4(words[k]);
            vec4 a = x4(xg + h * 16u + k * 4u);
            vec4 c = x4(xg + 32u + h * 16u + k * 4u);
            q0 += vec4(by & 0xFu) * a;
            x0 += a;
            q1 += vec4(by >> 4) * c;
            x1 += c;
        }
    }
    return dd.x * sc0 * hsum(q0) - dd.y * mn0 * hsum(x0) + dd.x * sc1 * hsum(q1) - dd.y * mn1 * hsum(x1);
}
#else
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
#endif

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint g, uint xo, inout float sum[STREAMS]) {
    float q0[STREAMS];  // sum of q * x over sub-block 2g, per row
    float q1[STREAMS];  // ... over sub-block 2g+1
    for (uint r = 0u; r < STREAMS; ++r) {
        q0[r] = 0.0;
        q1[r] = 0.0;
    }
    vec4 x0 = vec4(0.0);  // sum of x over sub-block 2g
    vec4 x1 = vec4(0.0);
    uint xg = xo + g * 64u;
#ifdef W4
    uint qs = 1u + g * 2u;
    for (uint h = 0u; h < 2u; ++h) {
        uvec4 words[STREAMS];
        for (uint r = 0u; r < STREAMS; ++r) {
            words[r] = w4[(b[r] >> 2) + qs + h];
        }
        for (uint k = 0u; k < 4u; ++k) {
            vec4 a = x4(xg + h * 16u + k * 4u);
            vec4 c = x4(xg + 32u + h * 16u + k * 4u);
            x0 += a;
            x1 += c;
            for (uint r = 0u; r < STREAMS; ++r) {
                uvec4 by = bytes4(words[r][k]);
                q0[r] += dot(vec4(by & 0xFu), a);
                q1[r] += dot(vec4(by >> 4), c);
            }
        }
    }
    float s0 = hsum(x0);
    float s1 = hsum(x1);
    for (uint r = 0u; r < STREAMS; ++r) {
        uvec4 head = w4[b[r] >> 2];
        vec2 dd = unpackHalf2x16(head.x);  // d, dmin
        float sc0, mn0, sc1, mn1;
        scale_min(head, g * 2u, sc0, mn0);
        scale_min(head, g * 2u + 1u, sc1, mn1);
        sum[r] += dd.x * (sc0 * q0[r] + sc1 * q1[r]) - dd.y * (mn0 * s0 + mn1 * s1);
    }
#else
    uint qs = 4u + g * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        vec4 a = x4(xg + k * 4u);
        vec4 c = x4(xg + 32u + k * 4u);
        x0 += a;
        x1 += c;
        for (uint r = 0u; r < STREAMS; ++r) {
            uvec4 by = bytes4(w[b[r] + qs + k]);
            q0[r] += dot(vec4(by & 0xFu), a);
            q1[r] += dot(vec4(by >> 4), c);
        }
    }
    float s0 = hsum(x0);
    float s1 = hsum(x1);
    for (uint r = 0u; r < STREAMS; ++r) {
        vec2 dd = unpackHalf2x16(w[b[r]]);  // d, dmin
        float sc0, mn0, sc1, mn1;
        scale_min(b[r], g * 2u, sc0, mn0);
        scale_min(b[r], g * 2u + 1u, sc1, mn1);
        sum[r] += dd.x * (sc0 * q0[r] + sc1 * q1[r]) - dd.y * (mn0 * s0 + mn1 * s1);
    }
#endif
}
#endif
#endif

float block_elem(uint b, uint j) {
    vec2 dd = unpackHalf2x16(w[b]);
    uint sub = j >> 5;
    uint by = byte_at(b + 4u, (sub >> 1) * 32u + (j & 31u));
    uint q = (sub & 1u) == 0u ? (by & 0xFu) : (by >> 4);
    float sc, mn;
    scale_min(b, sub, sc, mn);
    return dd.x * sc * float(q) - dd.y * mn;
}

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    for (uint g = 0u; g < 4u; ++g) {
        float d0[RB];
        float m0[RB];
        float d1[RB];
        float m1[RB];
        for (uint r = 0u; r < RB; ++r) {
            vec2 dd = unpackHalf2x16(w[b[r]]);  // d, dmin
            float sc0, mn0, sc1, mn1;
            scale_min(b[r], g * 2u, sc0, mn0);
            scale_min(b[r], g * 2u + 1u, sc1, mn1);
            d0[r] = dd.x * sc0;
            m0[r] = dd.y * mn0;
            d1[r] = dd.x * sc1;
            m1[r] = dd.y * mn1;
        }
        uint xg = xo + g * 64u;
        for (uint k = 0u; k < 8u; ++k) {
            vec4 lo[RB];
            vec4 hi[RB];
            for (uint r = 0u; r < RB; ++r) {
                uvec4 by = bytes4(w[b[r] + 4u + g * 8u + k]);
                lo[r] = vec4(by & 0xFu) * d0[r] - m0[r];
                hi[r] = vec4(by >> 4) * d1[r] - m1[r];
            }
            accum(lo, xg + k * 4u);
            accum(hi, xg + 32u + k * 4u);
        }
    }
}
#endif

#ifdef TILE
// sub-block i: the low (i even) or high (i odd) nibbles of the 32 bytes of group i / 2
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    vec2 dd = unpackHalf2x16(w[b]);  // d, dmin
    float sc, mn;
    scale_min(b, i, sc, mn);
    float d = dd.x * sc;
    float m = dd.y * mn;
    uint qs = b + 4u + (i >> 1) * 8u;
    uint shift = (i & 1u) * 4u;
    for (uint k = 0u; k < 8u; ++k) {
        v[k] = vec4((bytes4(w[qs + k]) >> shift) & 0xFu) * d - m;
    }
}
#endif

#ifdef INT8
const uint SUBS = 8u;
const int BYTE_OFFSET = 0;

// sub-block i: the low (i even) or high (i odd) nibbles of the 32 bytes of group i / 2, as
// they are; the minimum is taken off through the input's sum
void sub_int8(uint b, uint i, out uint q[8], out vec2 d, out float m) {
    uint shift = (i & 1u) * 4u;
    float sc, mn;
#ifdef W4
    uvec4 head = w4[b >> 2];
    vec2 dd = unpackHalf2x16(head.x);  // d, dmin
    scale_min(head, i, sc, mn);
    uint qs = (b >> 2) + 1u + (i >> 1) * 2u;
    for (uint h = 0u; h < 2u; ++h) {
        uvec4 words = w4[qs + h];
        for (uint k = 0u; k < 4u; ++k) {
            q[h * 4u + k] = (words[k] >> shift) & 0x0F0F0F0Fu;
        }
    }
#else
    vec2 dd = unpackHalf2x16(w[b]);  // d, dmin
    scale_min(b, i, sc, mn);
    uint qs = b + 4u + (i >> 1) * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        q[k] = (w[qs + k] >> shift) & 0x0F0F0F0Fu;
    }
#endif
    d = vec2(dd.x * sc);
    m = dd.y * mn;
}
#endif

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

#ifdef STREAMS
#if STREAMS > 1
#define HAS_PART_DOTS
void part_dots(uint b[STREAMS], uint p, uint xo, inout float sum[STREAMS]) {
    uint half_index = p >> 1;
    uint run = p & 1u;
    uint lo = 5u + half_index * 16u;
    uint hi = 37u + half_index * 8u;
    uint xp = xo + half_index * 128u;
    float a0[STREAMS];
    float a1[STREAMS];
    float a2[STREAMS];
    float a3[STREAMS];
    for (uint r = 0u; r < STREAMS; ++r) {
        a0[r] = 0.0;
        a1[r] = 0.0;
        a2[r] = 0.0;
        a3[r] = 0.0;
    }
    for (uint k = 0u; k < 4u; ++k) {
        uint lw = run * 4u + k;
        uint l = lw * 4u;
        vec4 v0 = x4(xp + l);
        vec4 v1 = x4(xp + 32u + l);
        vec4 v2 = x4(xp + 64u + l);
        vec4 v3 = x4(xp + 96u + l);
        for (uint r = 0u; r < STREAMS; ++r) {
            uvec4 A = bytes4(w[b[r] + lo + lw]);
            uvec4 B = bytes4(w[b[r] + lo + 8u + lw]);
            uvec4 H = bytes4(w[b[r] + hi + lw]);
            a0[r] += dot(vec4(ivec4((A & 0xFu) | ((H & 3u) << 4)) - 32), v0);
            a1[r] += dot(vec4(ivec4((B & 0xFu) | (((H >> 2) & 3u) << 4)) - 32), v1);
            a2[r] += dot(vec4(ivec4((A >> 4) | (((H >> 4) & 3u) << 4)) - 32), v2);
            a3[r] += dot(vec4(ivec4((B >> 4) | (((H >> 6) & 3u) << 4)) - 32), v3);
        }
    }
    uint sc = half_index * 8u + run;
    for (uint r = 0u; r < STREAMS; ++r) {
        float total = subscale(b[r], sc) * a0[r] + subscale(b[r], sc + 2u) * a1[r];
        total += subscale(b[r], sc + 4u) * a2[r] + subscale(b[r], sc + 6u) * a3[r];
        sum[r] += uintBitsToFloat(w[b[r]]) * total;
    }
}
#endif
#endif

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

#ifdef TQ
void block_accum(uint b[RB], uint xo) {
    for (uint p = 0u; p < 4u; ++p) {
        uint half_index = p >> 1;
        uint run = p & 1u;
        uint sc = half_index * 8u + run;
        float d0[RB];
        float d1[RB];
        float d2[RB];
        float d3[RB];
        for (uint r = 0u; r < RB; ++r) {
            float d = uintBitsToFloat(w[b[r]]);
            d0[r] = d * subscale(b[r], sc);
            d1[r] = d * subscale(b[r], sc + 2u);
            d2[r] = d * subscale(b[r], sc + 4u);
            d3[r] = d * subscale(b[r], sc + 6u);
        }
        uint xp = xo + half_index * 128u;
        for (uint k = 0u; k < 4u; ++k) {
            uint lw = run * 4u + k;
            uint l = lw * 4u;
            vec4 v0[RB];
            vec4 v1[RB];
            vec4 v2[RB];
            vec4 v3[RB];
            for (uint r = 0u; r < RB; ++r) {
                uint lo = b[r] + 5u + half_index * 16u;
                uint hi = b[r] + 37u + half_index * 8u;
                uvec4 A = bytes4(w[lo + lw]);
                uvec4 B = bytes4(w[lo + 8u + lw]);
                uvec4 H = bytes4(w[hi + lw]);
                v0[r] = vec4(ivec4((A & 0xFu) | ((H & 3u) << 4)) - 32) * d0[r];
                v1[r] = vec4(ivec4((B & 0xFu) | (((H >> 2) & 3u) << 4)) - 32) * d1[r];
                v2[r] = vec4(ivec4((A >> 4) | (((H >> 4) & 3u) << 4)) - 32) * d2[r];
                v3[r] = vec4(ivec4((B >> 4) | (((H >> 6) & 3u) << 4)) - 32) * d3[r];
            }
            accum(v0, xp + l);
            accum(v1, xp + 32u + l);
            accum(v2, xp + 64u + l);
            accum(v3, xp + 96u + l);
        }
    }
}
#endif

#ifdef TILE
// run i: quarter i % 4 of half i / 4, all 32 values of it; its first 16 take one sub-scale
// and its last 16 the next
void unpack32(uint b, uint i, uint left, out vec4 v[8]) {
    uint half_index = i >> 2;
    uint quarter = i & 3u;
    uint lo = b + 5u + half_index * 16u + (quarter & 1u) * 8u;
    uint hi = b + 37u + half_index * 8u;
    uint nibble = (quarter >> 1) * 4u;
    uint pair = quarter * 2u;
    float d = uintBitsToFloat(w[b]);
    uint sc = half_index * 8u + quarter * 2u;
    float d0 = d * subscale(b, sc);
    float d1 = d * subscale(b, sc + 1u);
    for (uint k = 0u; k < 8u; ++k) {
        uvec4 low = (bytes4(w[lo + k]) >> nibble) & 0xFu;
        uvec4 high = (bytes4(w[hi + k]) >> pair) & 3u;
        v[k] = vec4(ivec4(low | (high << 4)) - 32) * (k < 4u ? d0 : d1);
    }
}
#endif

#ifdef INT8
const uint SUBS = 8u;
const int BYTE_OFFSET = MIXED ? 128 : 0;

// run i, as unpack32 takes it. The offset of 32 comes off byte by byte: for q from 0 to 63,
// q + 96 stays within its byte, and flipping the top bit of that leaves q - 32 as a signed
// byte; with MIXED the unflipped q + 96 is q - 32 raised by 128. The two halves of the run
// have sub-scales of their own, hence d.x and d.y.
void sub_int8(uint b, uint i, out uint q[8], out vec2 d, out float m) {
    uint half_index = i >> 2;
    uint quarter = i & 3u;
    uint lo = b + 5u + half_index * 16u + (quarter & 1u) * 8u;
    uint hi = b + 37u + half_index * 8u;
    uint nibble = (quarter >> 1) * 4u;
    uint pair = quarter * 2u;
    for (uint k = 0u; k < 8u; ++k) {
        uint v = ((w[lo + k] >> nibble) & 0x0F0F0F0Fu) | (((w[hi + k] >> pair) & 0x03030303u) << 4);
        q[k] = (v + 0x60606060u) ^ (MIXED ? 0u : 0x80808080u);
    }
    float scale = uintBitsToFloat(w[b]);
    uint sc = half_index * 8u + quarter * 2u;
    d = vec2(scale * subscale(b, sc), scale * subscale(b, sc + 1u));
    m = 0.0;
}
#endif

#else
#error no weight format selected
#endif

#ifdef STREAMS
#ifndef HAS_PART_DOTS
// a single row
void part_dots(uint b[STREAMS], uint part, uint xo, inout float sum[STREAMS]) {
    for (uint r = 0u; r < STREAMS; ++r) {
        sum[r] += part_dot(b[r], part, xo);
    }
}
#endif
#endif
