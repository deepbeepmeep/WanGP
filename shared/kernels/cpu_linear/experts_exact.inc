// Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0 (see LICENSE.txt)
// Block layouts and dequantization formulas are ggml's (MIT, LICENSE_GGML.txt).
//
// Routed experts in GGUF storage, or in NVFP4 rows, computed as the GPU's precise kernels compute them (GGUF kernels, csrc/routed_exact.cuh), bit for bit, included by linear.cpp:
// the experts of a pass that have no GPU copy. Per pair (token, slot): its down rows times its probability, which the GPU reads in the pair's slot of the
// token's sum, so that a token's result does not depend on where its experts are computed.
// The arithmetic to reproduce, for a row of weights and a row of activations:
//   - each weight decoded to float32 as ggml does (one multiplication; Q4_K / Q5_K: one fused multiply-add);
//   - a row's 8-value chunks taken by 32 lanes in turn (chunk c by lane c % 32); a chunk's dot is a chain of 8 fused multiply-adds in column order, from 0;
//     a lane adds its chunks' dots in order;
//   - the 32 lanes summed by a butterfly: lane l with lane l ^ 16, then ^ 8, ^ 4, ^ 2, ^ 1; lane 0's value is the row's;
//   - SwiGLU: gate / (1 + exp(-gate)) * up with the exp of exact_math.h; a down row's value times the pair's probability.
// Here 8 lanes run in one AVX2 register: the codes of 64 values (8 chunks) are spread as bytes so that register i holds element i of the 8 chunks, then
// converted and scaled, and the chain is 8 fused multiply-adds of registers (8 rows at a time). Every operation is an intrinsic or a single IEEE operation: nothing for a compiler to
// contract. A change here or in routed_exact.cuh must be made in both (tests/qwen4/exact_pairs_check.py compares them on every format).
#include "exact_math.h"

#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

extern "C" const uint64_t * wgp_iq_grid64(int type);  // ggml_x86_port.c: ggml's grids of IQ2_XXS / IQ2_XS / IQ2_S (8 bytes an entry), of IQ3_XXS / IQ3_S (4 bytes)
extern "C" const uint32_t * wgp_iq_grid32(int type);

namespace exact {

#if defined(_MSC_VER)
#define EXACT_INLINE static __forceinline
#else
#define EXACT_INLINE static inline __attribute__((always_inline))
#endif

struct Format { int type, values, bytes; };  // ggml type, values and bytes of a block
static const int NVFP4_ROWS = 1000;  // not a ggml type: the NVFP4 row banks (codes: 128 bytes per 256 values; their E4M3 scales and float32 factors in tensors of their own)
static const Format FORMATS[] = {{8, 32, 34}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {23, 256, 136}, {NVFP4_ROWS, 256, 128},  // Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, NVFP4 rows
                                 {16, 256, 66}, {17, 256, 74}, {22, 256, 82}, {18, 256, 98}, {21, 256, 110}};  // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S

static const Format * format_of(int type) {
    for (const Format & format : FORMATS)
        if (format.type == type) return &format;
    return nullptr;
}

static inline float half_at(const uint8_t * p) {
    uint16_t bits;
    memcpy(&bits, p, sizeof(bits));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

static inline __m256 floats_i8(const uint8_t * p) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)p))); }
static inline __m256 floats_u8(const uint8_t * p) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p))); }

static inline void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {  // ggml get_scale_min_k4
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// 64 codes of a row (2 units of 32: 8 chunks of 8, units a then b, each as 4 chunks one after the other) into 4 registers of 16 bytes: register n holds, in
// its two halves, element 2n then 2n + 1 of the 8 chunks (chunks 0-3 of a, then of b).
static inline void spread(__m256i a, __m256i b, __m128i * out) {
    const __m256i pairs = _mm256_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    a = _mm256_shuffle_epi8(a, pairs);  // per half: (chunk 0, chunk 1) of element 0, of element 1 ...; the other half: chunks 2 and 3
    b = _mm256_shuffle_epi8(b, pairs);
    const __m128i a0 = _mm256_castsi256_si128(a), a1 = _mm256_extracti128_si256(a, 1), b0 = _mm256_castsi256_si128(b), b1 = _mm256_extracti128_si256(b, 1);
    const __m128i a_low = _mm_unpacklo_epi16(a0, a1), a_high = _mm_unpackhi_epi16(a0, a1), b_low = _mm_unpacklo_epi16(b0, b1), b_high = _mm_unpackhi_epi16(b0, b1);  // 4 chunks of elements 0-3, 4-7
    out[0] = _mm_unpacklo_epi32(a_low, b_low);
    out[1] = _mm_unpackhi_epi32(a_low, b_low);
    out[2] = _mm_unpacklo_epi32(a_high, b_high);
    out[3] = _mm_unpackhi_epi32(a_high, b_high);
}

static inline __m256 lanes_of(float a0, float a1, float b0, float b1) { return _mm256_setr_ps(a0, a0, a1, a1, b0, b0, b1, b1); }  // a value per 2 chunks: units a and b

// The grid formats (routed_exact.cuh, chunk<IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S>): chunk l of a unit is an entry of ggml's grid (8 bytes, or two
// entries of 4 for IQ3) with 8 sign bits, times a scale (per unit, or per 2 chunks for IQ2_XS / IQ2_S). The grid bytes are below 64, so a signed code is
// the byte negated, and scale * (-code) is the GPU's -(scale * code): every product is exact (16 + 6 significant bits).

struct SignMasks { uint64_t bytes[256], even[128]; };  // a byte 0xFF per set bit: of a sign byte, of 7 sign bits and their parity (ggml ksigns_iq2xs)
static constexpr SignMasks make_sign_masks() {
    SignMasks masks{};
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 8; ++j)
            if ((i >> j) & 1) masks.bytes[i] |= uint64_t(0xFF) << (8 * j);
    for (int i = 0; i < 128; ++i) {
        int parity = 0;
        for (int j = 0; j < 7; ++j) parity ^= (i >> j) & 1;
        masks.even[i] = masks.bytes[i | (parity << 7)];
    }
    return masks;
}
static constexpr SignMasks SIGN_MASKS = make_sign_masks();  // (computed by the compiler)

struct Unit { uint64_t grid[4], signs[4]; float scale[2]; };  // a unit's 4 chunks: grid bytes, sign masks, scales of chunks 0-1 and 2-3

struct Grids { const uint64_t * iq2_xxs, * iq2_xs, * iq2_s; const uint32_t * iq3_xxs, * iq3_s; };
static const Grids & grids() {  // the port's tables, asked once
    static const Grids tables{wgp_iq_grid64(16), wgp_iq_grid64(17), wgp_iq_grid64(22), wgp_iq_grid32(18), wgp_iq_grid32(21)};
    return tables;
}

static inline void grid_unit(int type, const uint8_t * b, int unit, Unit & u) {
    const float d = half_at(b);
    const Grids & g = grids();
    if (type == 16 || type == 18) {  // IQ2_XXS, IQ3_XXS: the 4 x 7 sign bits and the 4-bit scale in a word after the indices
        const bool three = type == 18;
        uint32_t aux;
        memcpy(&aux, three ? b + 66 + 4 * unit : b + 2 + 8 * unit + 4, sizeof(aux));
        u.scale[0] = u.scale[1] = d * (0.5f + float(aux >> 28)) * (three ? 0.5f : 0.25f);
        for (int l = 0; l < 4; ++l) {
            u.signs[l] = SIGN_MASKS.even[(aux >> (7 * l)) & 127];
            if (three) { const uint8_t * q = b + 2 + 8 * unit + 2 * l; u.grid[l] = uint64_t(g.iq3_xxs[q[0]]) | (uint64_t(g.iq3_xxs[q[1]]) << 32); }
            else u.grid[l] = g.iq2_xxs[b[2 + 8 * unit + l]];
        }
    } else if (type == 17 || type == 22) {  // IQ2_XS: 9-bit index and 7 sign bits per chunk; IQ2_S: 8 + 2 index bits, a sign byte per chunk
        const uint8_t scales = b[(type == 17 ? 66 : 74) + unit];
        u.scale[0] = d * (0.5f + float(scales & 0xF)) * 0.25f;
        u.scale[1] = d * (0.5f + float(scales >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            if (type == 17) {
                uint16_t q;
                memcpy(&q, b + 2 + 2 * (4 * unit + l), sizeof(q));
                u.grid[l] = g.iq2_xs[q & 511];
                u.signs[l] = SIGN_MASKS.even[q >> 9];
            } else {
                u.grid[l] = g.iq2_s[b[2 + 4 * unit + l] | ((b[66 + unit] << (8 - 2 * l)) & 0x300)];
                u.signs[l] = SIGN_MASKS.bytes[b[34 + 4 * unit + l]];
            }
        }
    } else {  // IQ3_S: 8 + 1 index bits per entry, a sign byte per chunk, a 4-bit scale per unit
        u.scale[0] = u.scale[1] = d * float(1 + 2 * ((b[106 + unit / 2] >> (4 * (unit & 1))) & 0xF));
        const int high = b[66 + unit];
        for (int l = 0; l < 4; ++l) {
            const uint8_t * q = b + 2 + 8 * unit + 2 * l;
            u.grid[l] = uint64_t(g.iq3_s[q[0] | ((high << (8 - 2 * l)) & 256)]) | (uint64_t(g.iq3_s[q[1] | ((high << (7 - 2 * l)) & 256)]) << 32);
            u.signs[l] = SIGN_MASKS.bytes[b[74 + 4 * unit + l]];
        }
    }
}

// A unit's 32 signed codes, chunk after chunk (spread()'s input): grid bytes negated where their sign bit is set.
static inline __m256i grid_codes(const Unit & u) {
    const __m256i codes = _mm256_setr_epi64x(int64_t(u.grid[0]), int64_t(u.grid[1]), int64_t(u.grid[2]), int64_t(u.grid[3]));
    const __m256i negative = _mm256_setr_epi64x(int64_t(u.signs[0]), int64_t(u.signs[1]), int64_t(u.signs[2]), int64_t(u.signs[3]));
    return _mm256_sub_epi8(_mm256_xor_si256(codes, negative), negative);
}

// The float32 values of group `group` (64 values: 8 chunks) of block `block` (256 values) of a row, as routed_exact's chunk<T> gives them, in the layout the dots
// read: out[i] holds element i of the 8 chunks. The codes are spread as bytes, then converted and scaled: the operations on each value are ggml's.
static inline void decode_group(int type, const uint8_t * row, int block, int group, __m256 * out) {
    const __m256i low = _mm256_set1_epi8(0x0F);
    __m256i a, b;
    __m256 scale, offset = _mm256_setzero_ps();
    bool is_signed = true, fused = false;
    if (type == 8) {  // Q8_0: d * q, a block per unit
        const uint8_t * first = row + (8 * block + 2 * group) * 34, * second = first + 34;
        a = _mm256_loadu_si256((const __m256i *)(first + 2));
        b = _mm256_loadu_si256((const __m256i *)(second + 2));
        const float da = half_at(first), db = half_at(second);
        scale = lanes_of(da, da, db, db);
    } else if (type == 12 || type == 13) {  // Q4_K, Q5_K: fma(d * scale, code, -(dmin * min)); units 2g and 2g + 1 are the low and high nibbles of the same 32 bytes
        const bool fifth = type == 13;
        const uint8_t * base = row + block * (fifth ? 176 : 144);
        const __m256i q = _mm256_loadu_si256((const __m256i *)(base + (fifth ? 48 : 16) + group * 32));
        a = _mm256_and_si256(q, low);
        b = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
        if (fifth) {
            const __m256i high = _mm256_loadu_si256((const __m256i *)(base + 16)), one = _mm256_set1_epi8(1);
            a = _mm256_or_si256(a, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(2 * group)), one), 4));
            b = _mm256_or_si256(b, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(2 * group + 1)), one), 4));
        }
        int sa, ma, sb, mb;
        scale_min_k4(2 * group, base + 4, sa, ma);
        scale_min_k4(2 * group + 1, base + 4, sb, mb);
        const float d = half_at(base), dmin = half_at(base + 2);
        const float da = d * float(sa), db = d * float(sb), oa = -(dmin * float(ma)), ob = -(dmin * float(mb));
        scale = lanes_of(da, da, db, db);
        offset = lanes_of(oa, oa, ob, ob);
        is_signed = false;
        fused = true;
    } else if (type == 14) {  // Q6_K: (d * scale) * (code - 32), a scale per 16 values; units 2g and 2g + 1 read two halves of 64 bytes, by low (k < 2) or high nibbles
        const uint8_t * base = row + block * 210;
        const int half = group >> 1, k = (2 * group) & 3;
        const __m256i qa = _mm256_loadu_si256((const __m256i *)(base + 64 * half)), qb = _mm256_loadu_si256((const __m256i *)(base + 64 * half + 32));
        const __m256i qh = _mm256_loadu_si256((const __m256i *)(base + 128 + 32 * half)), three = _mm256_set1_epi8(3), bias = _mm256_set1_epi8(32);
        a = _mm256_and_si256(k ? _mm256_srli_epi16(qa, 4) : qa, low);
        b = _mm256_and_si256(k ? _mm256_srli_epi16(qb, 4) : qb, low);
        a = _mm256_sub_epi8(_mm256_or_si256(a, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * k)), three), 4)), bias);
        b = _mm256_sub_epi8(_mm256_or_si256(b, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * k + 2)), three), 4)), bias);
        const float d = half_at(base + 208);
        const int8_t * scales = (const int8_t *)(base + 192) + 8 * half + 2 * k;
        scale = lanes_of(d * float(scales[0]), d * float(scales[1]), d * float(scales[2]), d * float(scales[3]));
    } else if (type == 16 || type == 17 || type == 22 || type == 18 || type == 21) {  // the grid formats: scale * signed grid byte
        const Format & format = *format_of(type);
        Unit ua, ub;
        grid_unit(type, row + block * format.bytes, 2 * group, ua);
        grid_unit(type, row + block * format.bytes, 2 * group + 1, ub);
        a = grid_codes(ua);
        b = grid_codes(ub);
        scale = lanes_of(ua.scale[0], ua.scale[1], ub.scale[0], ub.scale[1]);
    } else {  // IQ4_XS: (d * (scale - 32)) * value; a unit's values are the low nibbles of its 16 bytes then their high nibbles
        const uint8_t * base = row + block * 136;
        uint16_t scales_h;
        memcpy(&scales_h, base + 2, sizeof(scales_h));
        const __m128i table = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113), nibble = _mm_set1_epi8(0x0F);
        float dl[2];
        __m256i units[2];
        for (int n = 0; n < 2; ++n) {
            const int unit = 2 * group + n;
            const int ls = ((base[4 + unit / 2] >> (4 * (unit % 2))) & 0xF) | (((scales_h >> (2 * unit)) & 3) << 4);
            dl[n] = half_at(base) * float(ls - 32);
            const __m128i q = _mm_loadu_si128((const __m128i *)(base + 8 + 16 * unit));
            units[n] = _mm256_set_m128i(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), nibble)), _mm_shuffle_epi8(table, _mm_and_si128(q, nibble)));
        }
        a = units[0];
        b = units[1];
        scale = lanes_of(dl[0], dl[0], dl[1], dl[1]);
    }
    __m128i spreaded[4];
    spread(a, b, spreaded);
    for (int n = 0; n < 4; ++n) {
        const __m128i first = spreaded[n], second = _mm_unpackhi_epi64(spreaded[n], spreaded[n]);
        const __m256 v0 = _mm256_cvtepi32_ps(is_signed ? _mm256_cvtepi8_epi32(first) : _mm256_cvtepu8_epi32(first)), v1 = _mm256_cvtepi32_ps(is_signed ? _mm256_cvtepi8_epi32(second) : _mm256_cvtepu8_epi32(second));
        out[2 * n] = fused ? _mm256_fmadd_ps(scale, v0, offset) : _mm256_mul_ps(scale, v0);
        out[2 * n + 1] = fused ? _mm256_fmadd_ps(scale, v1, offset) : _mm256_mul_ps(scale, v1);
    }
}

// The formats of Qwen4's routed experts (IQ4_XS gate / up rows, Q4_K down rows), a block of 256 values at once into decode_group's layout (out[8 g + i]: element
// i of the 8 chunks of group g) with a third of its operations: a block's 8 unit scales come from one register, a unit's 4 chunks are gathered inside a 128-bit
// lane (bytes c0[i], c1[i], c2[i], c3[i] one after the other), and each output register is one byte shuffle, one conversion and one fused multiply-add.
// The values are decode_group's, bit for bit (exact_pairs_check.py compares the kernels on both formats):
//   - Q4_K: fma(d * scale, code, -(dmin * min)), the operation of decode_group and of the GPU;
//   - IQ4_XS: the table holds value + 128 (a byte, zero-extended) and the register is fma(dl, value + 128, -(128 dl)). dl = d (11 bits) * (scale - 32) (6 bits)
//     and dl * value (7 more bits) fit the 24 bits of a float32: both products are exact, so the fused operation returns dl * value itself, the GPU's weight
//     (a zero may differ by its sign, which no sum keeps: every chain starts from +0).
// (plain tables, loaded where used: nothing runs when the library loads, whatever the CPU)
alignas(32) static const uint8_t PAIRS[32] = {0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
alignas(32) static const uint8_t SELECT[4][32] = {{0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 2, 0x80, 0x80, 0x80, 3, 0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 2, 0x80, 0x80, 0x80, 3, 0x80, 0x80, 0x80}, {4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80, 4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80}, {8, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80, 8, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80}, {12, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80, 12, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80}};  // dword k of a lane: byte 4 i + k of the lane, zero-extended
alignas(32) static const int32_t UNITS[4][8] = {{0, 0, 0, 0, 1, 1, 1, 1}, {2, 2, 2, 2, 3, 3, 3, 3}, {4, 4, 4, 4, 5, 5, 5, 5}, {6, 6, 6, 6, 7, 7, 7, 7}};  // the units of group g: a for its 4 chunks, then b
alignas(32) static const int64_t K4_SHIFTS[4] = {0, 0, 4, 4};

// The 8 registers of a group from its two units' values gathered per lane: low = (c0[i], c1[i]) words, high = (c2[i], c3[i]) words, lane 0 unit a, lane 1 unit b.
EXACT_INLINE void emit_group(__m256i low, __m256i high, __m256 scale, __m256 offset, __m256 * out) {
    const __m256i first = _mm256_unpacklo_epi16(low, high), second = _mm256_unpackhi_epi16(low, high);  // dwords (c0, c1, c2, c3)[i]: i = 0-3, then 4-7
    for (int i = 0; i < 4; ++i) {
        out[i] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(_mm256_shuffle_epi8(first, _mm256_load_si256((const __m256i *)SELECT[i]))), offset);
        out[4 + i] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(_mm256_shuffle_epi8(second, _mm256_load_si256((const __m256i *)SELECT[i]))), offset);
    }
}

EXACT_INLINE void decode_block_iq4_xs(const uint8_t * b, __m256 * out) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 24, 45, 63, 79, 93, 106, 118, (char)129, (char)141, (char)153, (char)166, (char)181, (char)197, (char)217, (char)241));  // kvalues_iq4nl + 128
    uint32_t scales_l;
    uint16_t scales_h;
    memcpy(&scales_l, b + 4, sizeof(scales_l));
    memcpy(&scales_h, b + 2, sizeof(scales_h));
    const __m128i bytes = _mm_cvtsi32_si128((int)scales_l), four = _mm_set1_epi8(0x0F);
    const __m128i low_bits = _mm_unpacklo_epi8(_mm_and_si128(bytes, four), _mm_and_si128(_mm_srli_epi16(bytes, 4), four));  // unit u: bits 0-3 of its scale
    const __m256i high_bits = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(scales_h), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
    const __m256i ls = _mm256_or_si256(_mm256_cvtepu8_epi32(low_bits), _mm256_slli_epi32(high_bits, 4));
    const __m256 dl = _mm256_mul_ps(_mm256_set1_ps(half_at(b)), _mm256_cvtepi32_ps(_mm256_sub_epi32(ls, _mm256_set1_epi32(32))));  // d * (scale - 32) of the 8 units
    const __m256 bias = _mm256_xor_ps(_mm256_mul_ps(dl, _mm256_set1_ps(128.0f)), _mm256_set1_ps(-0.0f));  // -(128 dl): exact
    const __m256i pairs = _mm256_load_si256((const __m256i *)PAIRS), nibble = _mm256_set1_epi8(0x0F);
    for (int g = 0; g < 4; ++g) {
        const __m256i units = _mm256_load_si256((const __m256i *)UNITS[g]);
        const __m256i q = _mm256_loadu_si256((const __m256i *)(b + 8 + 32 * g));  // lane 0: unit 2g, lane 1: unit 2g + 1; a unit's values: its low nibbles, then its high ones
        const __m256i low = _mm256_shuffle_epi8(table, _mm256_and_si256(q, nibble)), high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble));
        emit_group(_mm256_shuffle_epi8(low, pairs), _mm256_shuffle_epi8(high, pairs), _mm256_permutevar8x32_ps(dl, units),
                   _mm256_permutevar8x32_ps(bias, units), out + 8 * g);
    }
}

// The grid formats a block at a time (decode_group's values, bit for bit): a group's two units as codes + 128 (bytes), gathered per lane as emit_group takes
// them, and fma(scale, code + 128, -(128 scale)): scale * code holds at most 17 + 6 bits, so the fused operation returns it exactly, as decode_group's product.
EXACT_INLINE void decode_block_grid(int type, const uint8_t * b, __m256 * out) {
    const __m256i pairs = _mm256_load_si256((const __m256i *)PAIRS), flip = _mm256_set1_epi8((char)0x80);
    for (int g = 0; g < 4; ++g) {
        Unit ua, ub;
        grid_unit(type, b, 2 * g, ua);
        grid_unit(type, b, 2 * g + 1, ub);
        const __m256i a = _mm256_xor_si256(grid_codes(ua), flip), c = _mm256_xor_si256(grid_codes(ub), flip);  // lane 0: chunks 0-1 of the unit, lane 1: chunks 2-3
        const __m256 scale = lanes_of(ua.scale[0], ua.scale[1], ub.scale[0], ub.scale[1]);
        emit_group(_mm256_shuffle_epi8(_mm256_permute2x128_si256(a, c, 0x20), pairs), _mm256_shuffle_epi8(_mm256_permute2x128_si256(a, c, 0x31), pairs), scale,
                   _mm256_xor_ps(_mm256_mul_ps(scale, _mm256_set1_ps(128.0f)), _mm256_set1_ps(-0.0f)), out + 8 * g);
    }
}

// decode_block_grid for unsloth's UD-IQ2_XS experts (IQ2_XS, IQ2_S, IQ3_XXS), the group's 8 chunks at once: indices and sign bits read with vector operations,
// the grid entries gathered (one gather per unit: its 4 chunks, 32 bytes), a sign byte broadcast to its chunk's 8 bytes by a shuffle. The same values, bit for bit.
alignas(32) static const uint8_t SIGN_SPREAD[2][32] = {{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
                                                       {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7}};
alignas(32) static const uint8_t DWORD_LOW_BYTES[32] = {0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                                                        0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};

template<typename V> static inline V with_parity(V bits);  // 7 sign bits per lane and their parity as bit 7 (ggml ksigns_iq2xs)
template<> inline __m128i with_parity(__m128i s) {
    __m128i p = _mm_xor_si128(s, _mm_srli_epi16(s, 4));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 2));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 1));
    return _mm_or_si128(s, _mm_slli_epi16(_mm_and_si128(p, _mm_set1_epi16(1)), 7));
}
template<> inline __m256i with_parity(__m256i s) {
    __m256i p = _mm256_xor_si256(s, _mm256_srli_epi32(s, 4));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 2));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 1));
    return _mm256_or_si256(s, _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(1)), 7));
}

EXACT_INLINE void decode_block_grid_vec(int type, const uint8_t * b, __m256 * out) {
    const Grids & tables = grids();
    const __m256i pairs = _mm256_load_si256((const __m256i *)PAIRS), flip = _mm256_set1_epi8((char)0x80), bit = _mm256_set1_epi64x(int64_t(0x8040201008040201ull));
    const __m256i spread_a = _mm256_load_si256((const __m256i *)SIGN_SPREAD[0]), spread_b = _mm256_load_si256((const __m256i *)SIGN_SPREAD[1]);
    const float d = half_at(b);
    // the block's scales once: first (chunks 0-1 of each unit) and second (chunks 2-3), d (0.5 + nibble) 0.25; IQ3_XXS: d (0.5 + scale) 0.5 per unit
    __m256 first, second;
    __m256i words = _mm256_setzero_si256();  // IQ3_XXS: the 8 units' words (4 x 7 sign bits, the scale)
    if (type == 18) {
        words = _mm256_loadu_si256((const __m256i *)(b + 66));
        first = second = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_cvtepi32_ps(_mm256_srli_epi32(words, 28)))), _mm256_set1_ps(0.5f));
    } else {
        const __m256i bytes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b + (type == 17 ? 66 : 74))));
        const __m256 quarter = _mm256_set1_ps(0.25f), half = _mm256_set1_ps(0.5f), dv = _mm256_set1_ps(d);
        first = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_and_si256(bytes, _mm256_set1_epi32(15))))), quarter);
        second = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(bytes, 4)))), quarter);
    }
    const __m256 big = _mm256_set1_ps(128.0f), negative_zero = _mm256_set1_ps(-0.0f);
    for (int g = 0; g < 4; ++g) {
        __m256i ga, gb;  // the grid bytes of units 2g and 2g + 1, chunk after chunk
        __m128i signs;   // the 8 chunks' sign bytes (low 8 bytes)
        if (type == 17) {  // IQ2_XS: a uint16 per chunk, 9-bit index and 7 sign bits; a scale nibble per 2 chunks
            const __m128i q = _mm_loadu_si128((const __m128i *)(b + 2 + 16 * g));
            const __m256i index = _mm256_cvtepu16_epi32(_mm_and_si128(q, _mm_set1_epi16(511)));
            ga = _mm256_i32gather_epi64((const long long *)tables.iq2_xs, _mm256_castsi256_si128(index), 8);
            gb = _mm256_i32gather_epi64((const long long *)tables.iq2_xs, _mm256_extracti128_si256(index, 1), 8);
            const __m128i s = with_parity(_mm_srli_epi16(q, 9));
            signs = _mm_packus_epi16(s, s);
        } else if (type == 22) {  // IQ2_S: 8 + 2 index bits, a sign byte per chunk; a scale nibble per 2 chunks
            uint64_t low;
            memcpy(&low, b + 2 + 8 * g, sizeof(low));
            const int qa = b[66 + 2 * g], qb = b[67 + 2 * g];
            const __m256i high = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(qa, qa, qa, qa, qb, qb, qb, qb), _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            const __m256i index = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(low))), high);
            ga = _mm256_i32gather_epi64((const long long *)tables.iq2_s, _mm256_castsi256_si128(index), 8);
            gb = _mm256_i32gather_epi64((const long long *)tables.iq2_s, _mm256_extracti128_si256(index, 1), 8);
            signs = _mm_loadl_epi64((const __m128i *)(b + 34 + 8 * g));
        } else {  // IQ3_XXS: two 4-byte entries per chunk (8 index bytes a unit); a word per unit: 4 x 7 sign bits and the scale
            ga = _mm256_i32gather_epi32((const int *)tables.iq3_xxs, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b + 2 + 16 * g))), 4);
            gb = _mm256_i32gather_epi32((const int *)tables.iq3_xxs, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(b + 10 + 16 * g))), 4);
            const __m256i unit_words = _mm256_permutevar8x32_epi32(words, _mm256_load_si256((const __m256i *)UNITS[g]));  // units 2g x 4, 2g + 1 x 4
            const __m256i s = with_parity(_mm256_and_si256(_mm256_srlv_epi32(unit_words, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127)));
            const __m256i lows = _mm256_shuffle_epi8(s, _mm256_load_si256((const __m256i *)DWORD_LOW_BYTES));  // per lane: its 4 chunks' bytes
            signs = _mm_unpacklo_epi32(_mm256_castsi256_si128(lows), _mm256_extracti128_si256(lows, 1));
        }
        const __m256i all = _mm256_broadcastq_epi64(signs);
        const __m256i ma = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(all, spread_a), bit), bit), mb = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(all, spread_b), bit), bit);
        const __m256i one = _mm256_set1_epi8(1);  // sign_epi8 by -1 where the bit is set, by +1 elsewhere (grid bytes are never 0)
        const __m256i a = _mm256_xor_si256(_mm256_sign_epi8(ga, _mm256_or_si256(ma, one)), flip), c = _mm256_xor_si256(_mm256_sign_epi8(gb, _mm256_or_si256(mb, one)), flip);
        const __m256i units = _mm256_load_si256((const __m256i *)UNITS[g]);  // lanes of chunks 0-1 of a unit: first, of chunks 2-3: second
        const __m256 scale = _mm256_blend_ps(_mm256_permutevar8x32_ps(first, units), _mm256_permutevar8x32_ps(second, units), 0xCC);
        emit_group(_mm256_shuffle_epi8(_mm256_permute2x128_si256(a, c, 0x20), pairs), _mm256_shuffle_epi8(_mm256_permute2x128_si256(a, c, 0x31), pairs), scale,
                   _mm256_xor_ps(_mm256_mul_ps(scale, big), negative_zero), out + 8 * g);
    }
}

EXACT_INLINE void decode_block_q4_k(const uint8_t * b, __m256 * out) {
    int32_t head;
    memcpy(&head, b, sizeof(head));
    const __m128 halves = _mm_cvtph_ps(_mm_cvtsi32_si128(head));  // d, dmin
    const __m128i s = _mm_loadu_si128((const __m128i *)(b + 4));  // the 12 scale bytes (ggml get_scale_min_k4 on the 8 units at once)
    const __m128i s0 = _mm_cvtepu8_epi32(s), s1 = _mm_cvtepu8_epi32(_mm_srli_si128(s, 4)), s2 = _mm_cvtepu8_epi32(_mm_srli_si128(s, 8)), six = _mm_set1_epi32(63);
    const __m128i scale_high = _mm_or_si128(_mm_and_si128(s2, _mm_set1_epi32(15)), _mm_slli_epi32(_mm_srli_epi32(s0, 6), 4));
    const __m128i min_high = _mm_or_si128(_mm_srli_epi32(s2, 4), _mm_slli_epi32(_mm_srli_epi32(s1, 6), 4));
    const __m256 d1 = _mm256_mul_ps(_mm256_broadcastss_ps(halves), _mm256_cvtepi32_ps(_mm256_set_m128i(scale_high, _mm_and_si128(s0, six))));
    const __m256 m1 = _mm256_mul_ps(_mm256_broadcastss_ps(_mm_movehdup_ps(halves)), _mm256_cvtepi32_ps(_mm256_set_m128i(min_high, _mm_and_si128(s1, six))));
    const __m256 minus = _mm256_xor_ps(m1, _mm256_set1_ps(-0.0f));
    const __m256i pairs = _mm256_load_si256((const __m256i *)PAIRS), nibble = _mm256_set1_epi8(0x0F), shifts = _mm256_load_si256((const __m256i *)K4_SHIFTS);
    for (int g = 0; g < 4; ++g) {  // 32 bytes: unit 2g in their low nibbles, unit 2g + 1 in their high ones
        const __m256i units = _mm256_load_si256((const __m256i *)UNITS[g]);
        const __m256i q0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(b + 16 + 32 * g))), q1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(b + 32 + 32 * g)));
        const __m256i first = _mm256_and_si256(_mm256_srlv_epi64(q0, shifts), nibble), second = _mm256_and_si256(_mm256_srlv_epi64(q1, shifts), nibble);
        emit_group(_mm256_shuffle_epi8(first, pairs), _mm256_shuffle_epi8(second, pairs), _mm256_permutevar8x32_ps(d1, units),
                   _mm256_permutevar8x32_ps(minus, units), out + 8 * g);
    }
}

// NVFP4 rows (routed_exact.cuh, gate_up_nv / down_nv): two E2M1 codes per byte, the even column in the low nibble, an E4M3 scale per 16 columns; a weight is its
// E2M1 value times its scale (exact: 7 bits). The table holds 2 value + 128 and the register is fma(scale / 2, 2 value + 128, -64 scale): both products are
// exact, so the fused operation returns scale * value itself. A chunk's 8 values are 4 bytes: element 2m of the 8 chunks is the low nibble of byte m of each
// chunk, element 2m + 1 its high nibble; chunks 2k and 2k + 1 share a scale.
alignas(32) static const uint8_t NV_SELECT[4][32] = {{0, 0x80, 0x80, 0x80, 4, 0x80, 0x80, 0x80, 8, 0x80, 0x80, 0x80, 12, 0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 4, 0x80, 0x80, 0x80, 8, 0x80, 0x80, 0x80, 12, 0x80, 0x80, 0x80},
                                                     {1, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80},
                                                     {2, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80, 2, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80},
                                                     {3, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80, 3, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80}};
alignas(32) static const int32_t NV_SCALES[2][8] = {{0, 0, 1, 1, 2, 2, 3, 3}, {4, 4, 5, 5, 6, 6, 7, 7}};

static const float * e4m3_values() {  // the 256 E4M3 values, exact (routed_exact.cuh e4m3_value), built at the first job
    static float table[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int b = 0; b < 256; ++b) {
            const int e = (b >> 3) & 15, m = b & 7;
            const float magnitude = e ? std::ldexp(1.0f + (float)m / 8.0f, e - 7) : (float)m * 0.001953125f;
            table[b] = (b & 0x80) ? -magnitude : magnitude;
        }
    });
    return table;
}

EXACT_INLINE void decode_block_nvfp4(const uint8_t * codes, const uint8_t * scales, const float * e4m3, __m256 * out) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8((char)128, (char)129, (char)130, (char)131, (char)132, (char)134, (char)136, (char)140, (char)128, 127, 126, 125, 124, 122, 120, 116));
    const __m256i nibble = _mm256_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), bias = _mm256_set1_ps(-64.0f);
    const __m256 first = _mm256_i32gather_ps(e4m3, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)scales)), 4);  // the block's 16 scales
    const __m256 second = _mm256_i32gather_ps(e4m3, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(scales + 8))), 4);
    for (int g = 0; g < 4; ++g) {
        const __m256 s = _mm256_permutevar8x32_ps(g < 2 ? first : second, _mm256_load_si256((const __m256i *)NV_SCALES[g & 1]));  // the scales of the group's 8 chunks
        const __m256 scale = _mm256_mul_ps(s, half), offset = _mm256_mul_ps(s, bias);
        const __m256i q = _mm256_loadu_si256((const __m256i *)(codes + 32 * g));  // lane 0: chunks 0-3, lane 1: chunks 4-7
        const __m256i low = _mm256_shuffle_epi8(table, _mm256_and_si256(q, nibble)), high = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble));
        for (int m = 0; m < 4; ++m) {
            const __m256i select = _mm256_load_si256((const __m256i *)NV_SELECT[m]);
            out[8 * g + 2 * m] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(_mm256_shuffle_epi8(low, select)), offset);
            out[8 * g + 2 * m + 1] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(_mm256_shuffle_epi8(high, select)), offset);
        }
    }
}

struct Row { const uint8_t * data, * scales; };  // a row of weights; scales: the row's E4M3 scales (NVFP4 rows), else unused

// A block (256 values) of a row into 32 registers.
EXACT_INLINE void decode_block(int type, const Row & row, int block, const float * e4m3, __m256 * out) {
    if (type == 23) decode_block_iq4_xs(row.data + block * 136, out);
    else if (type == 12) decode_block_q4_k(row.data + block * 144, out);
    else if (type == 17) decode_block_grid_vec(17, row.data + block * 74, out);
    else if (type == 22) decode_block_grid_vec(22, row.data + block * 82, out);
    else if (type == 18) decode_block_grid_vec(18, row.data + block * 98, out);
    else if (type == 16 || type == 21) decode_block_grid(type, row.data + block * format_of(type)->bytes, out);
    else if (type == NVFP4_ROWS) decode_block_nvfp4(row.data + block * 128, row.scales + block * 16, e4m3, out);
    else for (int group = 0; group < 4; ++group) decode_group(type, row.data, block, group, out + 8 * group);
}

// 64 values (8 chunks of 8, one after the other) into 8 registers: register i holds element i of the 8 chunks (the activations).
static inline void transpose(const float * values, __m256 * out) {
    const __m256 r0 = _mm256_loadu_ps(values), r1 = _mm256_loadu_ps(values + 8), r2 = _mm256_loadu_ps(values + 16), r3 = _mm256_loadu_ps(values + 24);
    const __m256 r4 = _mm256_loadu_ps(values + 32), r5 = _mm256_loadu_ps(values + 40), r6 = _mm256_loadu_ps(values + 48), r7 = _mm256_loadu_ps(values + 56);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5), t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE), s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE), s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    out[0] = _mm256_permute2f128_ps(s0, s4, 0x20); out[1] = _mm256_permute2f128_ps(s1, s5, 0x20); out[2] = _mm256_permute2f128_ps(s2, s6, 0x20); out[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
    out[4] = _mm256_permute2f128_ps(s0, s4, 0x31); out[5] = _mm256_permute2f128_ps(s1, s5, 0x31); out[6] = _mm256_permute2f128_ps(s2, s6, 0x31); out[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// A row of `columns` float32 values (a multiple of 256) in the layout the dots read: per 64 values, 8 registers (transpose).
static inline void transpose_row(const float * values, int64_t columns, __m256 * out) {
    for (int64_t c = 0; c < columns; c += 64) transpose(values + c, out + c / 8);
}

// The butterfly over the 32 lanes (4 registers), lane 0's value.
EXACT_INLINE float lanes_sum(const __m256 * lanes) {
    alignas(32) float b[8];
    _mm256_store_ps(b, _mm256_add_ps(_mm256_add_ps(lanes[0], lanes[2]), _mm256_add_ps(lanes[1], lanes[3])));  // l ^ 16, then l ^ 8
    const float c0 = b[0] + b[4], c1 = b[1] + b[5], c2 = b[2] + b[6], c3 = b[3] + b[7];  // l ^ 4
    const float e0 = c0 + c2, e1 = c1 + c3;  // l ^ 2
    return e0 + e1;  // l ^ 1
}

// The same block of 8 decoded rows against that block of a row of activations: per row, the dots of its 32 chunks, each added to its lane. Group by group
// (8 chunks: one register of lanes per row): the group's 8 registers of activations and the 8 rows' chains fill the 16 registers, a weight is the only memory
// operand of a fused multiply-add, and the 8 chains advance together (a chain's steps wait for each other, the chains do not).
EXACT_INLINE void block_dots(const __m256 (* weights)[32], const __m256 * activations, __m256 * lanes) {  // weights [8][32], lanes [8][4]
    for (int g = 0; g < 4; ++g) {
        const __m256 * x = activations + 8 * g;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
#define STEP(e) { const __m256 v = x[e];         a0 = _mm256_fmadd_ps(weights[0][8 * g + e], v, a0); a1 = _mm256_fmadd_ps(weights[1][8 * g + e], v, a1); a2 = _mm256_fmadd_ps(weights[2][8 * g + e], v, a2); a3 = _mm256_fmadd_ps(weights[3][8 * g + e], v, a3);         a4 = _mm256_fmadd_ps(weights[4][8 * g + e], v, a4); a5 = _mm256_fmadd_ps(weights[5][8 * g + e], v, a5); a6 = _mm256_fmadd_ps(weights[6][8 * g + e], v, a6); a7 = _mm256_fmadd_ps(weights[7][8 * g + e], v, a7); }
        STEP(0);
        STEP(1);
        STEP(2);
        STEP(3);
        STEP(4);
        STEP(5);
        STEP(6);
        STEP(7);
#undef STEP
        lanes[g] = _mm256_add_ps(lanes[g], a0); lanes[4 + g] = _mm256_add_ps(lanes[4 + g], a1); lanes[8 + g] = _mm256_add_ps(lanes[8 + g], a2); lanes[12 + g] = _mm256_add_ps(lanes[12 + g], a3);
        lanes[16 + g] = _mm256_add_ps(lanes[16 + g], a4); lanes[20 + g] = _mm256_add_ps(lanes[20 + g], a5); lanes[24 + g] = _mm256_add_ps(lanes[24 + g], a6); lanes[28 + g] = _mm256_add_ps(lanes[28 + g], a7);
    }
}

struct Pair { int32_t token, slot; float probability; };

struct Call {
    const uint8_t * gate, * up, * down;
    const uint8_t * gate_scales, * down_scales;  // NVFP4 rows: gate is w13 (an expert's rows alternate gate and up), down is w2; else unused
    const float * gate_factor, * down_factor;    // NVFP4 rows: per expert
    const float * e4m3;
    bool rows_bank;
    const Format * gate_format, * down_format;
    int64_t tokens, h, i, topk, gate_bytes, down_bytes, pair_count, most_pairs;
    const float * x;
    float * out;                              // [tokens * topk, h]
    std::vector<int64_t> expert_ids, expert_start;
    std::vector<Pair> pairs;                  // grouped by expert
    std::vector<uint8_t> token_used;
    std::vector<__m256> x_t;                  // [tokens, h / 8]: the activations, transposed
    std::vector<__m256> mid_t;                // [pairs, i / 8]: silu(gate) * up, transposed
    std::vector<float> gate_up;               // [pairs, 2 i]
    int threads;
    int64_t gate_items, down_items;
    alignas(64) std::atomic<int64_t> next_gate{0};
    alignas(64) std::atomic<int64_t> next_down{0};
    alignas(64) std::atomic<int> barrier{0};
};

static const int64_t GATE_ROWS = 16, DOWN_ROWS = 32;

static inline void wait_all(Call & c, int target) {
    c.barrier.fetch_add(1, std::memory_order_acq_rel);
    while (c.barrier.load(std::memory_order_acquire) < target) cpu_relax();
}

// 8 rows of weights against the activations of the pairs [first, last) of their expert: each pair's value of each row (the lanes' butterfly). The rows are
// decoded once, block by block. lanes: the worker's scratch, [pairs of the expert, 8 rows, 4]. (Asking for the next call's bytes while decoding brought nothing
// in the model with a third of its experts in VRAM: 139 / 135 / 160 tokens/s against 146 / 145 / 183.)
template<typename Activations, typename Store>
EXACT_INLINE void rows_dots(const Format & format, const Row * rows, const float * e4m3, int64_t columns, int64_t first, int64_t last, __m256 * lanes, Activations activations, Store store) {
    __m256 weights[8][32];
    const __m256 zero = _mm256_setzero_ps();
    for (int64_t n = 0; n < 32 * (last - first); ++n) lanes[n] = zero;
    for (int64_t block = 0; block < columns / 256; ++block) {
        for (int r = 0; r < 8; ++r) decode_block(format.type, rows[r], (int)block, e4m3, weights[r]);
        for (int64_t p = first; p < last; ++p) block_dots(weights, activations(p) + 32 * block, lanes + 32 * (p - first));
    }
    for (int64_t p = first; p < last; ++p) {
        float values[8];
        for (int r = 0; r < 8; ++r) values[r] = lanes_sum(lanes + 32 * (p - first) + 4 * r);
        store(p, values);
    }
}

static void run(void * context, int worker) {
    Call & c = *(Call *)context;
    if (worker >= c.threads) return;
    const int threads = c.threads;
    static thread_local std::vector<__m256> scratch;  // the lanes of an expert's pairs
    scratch.resize((size_t)(32 * c.most_pairs));
    __m256 * lanes = scratch.data();
    for (int64_t t = c.tokens * worker / threads; t < c.tokens * (worker + 1) / threads; ++t)
        if (c.token_used[t]) transpose_row(c.x + t * c.h, c.h, c.x_t.data() + t * (c.h / 8));
    wait_all(c, threads);
    const int64_t * ids = c.expert_ids.data(), * start = c.expert_start.data();
    const int64_t gate_chunks = (c.i + GATE_ROWS - 1) / GATE_ROWS, down_chunks = (c.h + DOWN_ROWS - 1) / DOWN_ROWS;
    const auto token_activations = [&](int64_t p) { return c.x_t.data() + c.pairs[p].token * (c.h / 8); };
    for (int64_t item; (item = c.next_gate.fetch_add(1, std::memory_order_relaxed)) < c.gate_items;) {
        const int64_t e = item / gate_chunks, j0 = (item % gate_chunks) * GATE_ROWS, j1 = std::min(c.i, j0 + GATE_ROWS);
        const int64_t gate_rows = c.rows_bank ? 2 * c.i : c.i;
        const uint8_t * gate = c.gate + ids[e] * gate_rows * c.gate_bytes, * up = c.rows_bank ? nullptr : c.up + ids[e] * c.i * c.gate_bytes;
        const uint8_t * gate_scales = c.rows_bank ? c.gate_scales + ids[e] * gate_rows * (c.h / 16) : nullptr;
        const float gate_factor = c.rows_bank ? c.gate_factor[ids[e]] : 1.0f;
        for (int64_t j = j0; j < j1; j += 4) {  // the gate rows and the up rows of 4 neurons together (i is a multiple of 256)
            Row rows[8];
            for (int k = 0; k < 4; ++k) {
                if (c.rows_bank) {  // rows 2 n and 2 n + 1 of w13: the gate and the up row of neuron n
                    rows[k] = {gate + 2 * (j + k) * c.gate_bytes, gate_scales + 2 * (j + k) * (c.h / 16)};
                    rows[4 + k] = {gate + (2 * (j + k) + 1) * c.gate_bytes, gate_scales + (2 * (j + k) + 1) * (c.h / 16)};
                } else {
                    rows[k] = {gate + (j + k) * c.gate_bytes, nullptr};
                    rows[4 + k] = {up + (j + k) * c.gate_bytes, nullptr};
                }
            }
            rows_dots(*c.gate_format, rows, c.e4m3, c.h, start[e], start[e + 1], lanes, token_activations, [&](int64_t p, const float * values) {
                float * target = c.gate_up.data() + p * 2 * c.i + j;
                if (c.rows_bank) for (int k = 0; k < 4; ++k) { target[k] = values[k] * gate_factor; target[c.i + k] = values[4 + k] * gate_factor; }  // the row's sum times the expert's factor
                else for (int k = 0; k < 4; ++k) { target[k] = values[k]; target[c.i + k] = values[4 + k]; }
            });
        }
    }
    wait_all(c, 2 * threads);
    for (int64_t p = c.pair_count * worker / threads; p < c.pair_count * (worker + 1) / threads; ++p) {
        float * gate = c.gate_up.data() + p * 2 * c.i;
        const float * up = gate + c.i;
        for (int64_t j = 0; j < c.i; ++j) gate[j] = gate[j] / (1.0f + wgp_exact_expf(-gate[j])) * up[j];
        transpose_row(gate, c.i, c.mid_t.data() + p * (c.i / 8));
    }
    wait_all(c, 3 * threads);
    const auto pair_activations = [&](int64_t p) { return c.mid_t.data() + p * (c.i / 8); };
    for (int64_t item; (item = c.next_down.fetch_add(1, std::memory_order_relaxed)) < c.down_items;) {
        const int64_t e = item / down_chunks, j0 = (item % down_chunks) * DOWN_ROWS, j1 = std::min(c.h, j0 + DOWN_ROWS);
        const uint8_t * down = c.down + ids[e] * c.h * c.down_bytes, * down_scales = c.rows_bank ? c.down_scales + ids[e] * c.h * (c.i / 16) : nullptr;
        const float down_factor = c.rows_bank ? c.down_factor[ids[e]] : 1.0f;
        for (int64_t j = j0; j < j1; j += 8) {  // 8 output rows together (h is a multiple of 256)
            Row rows[8];
            for (int k = 0; k < 8; ++k) rows[k] = {down + (j + k) * c.down_bytes, c.rows_bank ? down_scales + (j + k) * (c.i / 16) : nullptr};
            rows_dots(*c.down_format, rows, c.e4m3, c.i, start[e], start[e + 1], lanes, pair_activations, [&](int64_t p, const float * values) {
                float * out = c.out + (c.pairs[p].token * c.topk + c.pairs[p].slot) * c.h + j;
                if (c.rows_bank) for (int k = 0; k < 8; ++k) { const float scaled = values[k] * down_factor; out[k] = scaled * c.pairs[p].probability; }  // the factor, then the probability
                else for (int k = 0; k < 8; ++k) out[k] = values[k] * c.pairs[p].probability;
            });
        }
    }
}

// The pairs of a pass whose expert is not resident (resident[id] == 0; every pair when resident is null): out[(token * topk + slot) * h + row] = the pair's down
// row `row` times its probability, with the GPU's arithmetic. The other pairs' rows of out are left as they are. Returns the pairs computed, -2 for formats
// or widths the GPU's precise kernels do not take either.
// NVFP4 rows (the three types NVFP4_ROWS): gate is w13, down is w2, rows = {w13 scales, w2 scales, w13 factors, w2 factors}; up is unused.
static int64_t pairs(const void * gate, const void * up, const void * down, int gate_type, int up_type, int down_type, const float * x, const float * probabilities, const int32_t * ids,
                     const uint8_t * resident, float * out, int64_t tokens, int64_t h, int64_t i, int64_t experts, int64_t topk, int threads, const void * const * rows = nullptr) {
    const Format * gate_format = format_of(gate_type), * down_format = format_of(down_type);
    if (!cpu_ok() || gate_format == nullptr || down_format == nullptr || gate_type != up_type || h % 256 || i % 256) return -2;
    if ((gate_type == NVFP4_ROWS) != (down_type == NVFP4_ROWS) || (gate_type == NVFP4_ROWS) != (rows != nullptr)) return -2;
    static std::mutex serial;
    std::lock_guard<std::mutex> guard(serial);
    static Call * storage = new Call();  // its vectors keep their capacity between the passes of a generation
    Call & c = *storage;
    static std::vector<int32_t> counts, slot_of;
    const auto runs_here = [&](int32_t id) { return id >= 0 && (resident == nullptr || !resident[id]); };
    counts.assign((size_t)experts, 0);
    int64_t count = 0;
    for (int64_t n = 0; n < tokens * topk; ++n)
        if (runs_here(ids[n])) {
            ++counts[ids[n]];
            ++count;
        }
    if (!count) return 0;
    c.expert_ids.clear();
    c.expert_start.clear();
    slot_of.assign((size_t)experts, 0);
    for (int64_t e = 0, position = 0; e < experts; ++e)
        if (counts[e]) {
            c.expert_ids.push_back(e);
            c.expert_start.push_back(position);
            slot_of[e] = (int32_t)position;
            position += counts[e];
        }
    c.expert_start.push_back(count);
    c.most_pairs = *std::max_element(counts.begin(), counts.end());
    c.pairs.resize((size_t)count);
    c.token_used.assign((size_t)tokens, 0);
    for (int64_t n = 0; n < tokens * topk; ++n)
        if (runs_here(ids[n])) {
            c.pairs[slot_of[ids[n]]++] = {(int32_t)(n / topk), (int32_t)(n % topk), probabilities[n]};
            c.token_used[n / topk] = 1;
        }
    c.gate = (const uint8_t *)gate; c.up = (const uint8_t *)up; c.down = (const uint8_t *)down;
    c.rows_bank = rows != nullptr;
    c.gate_scales = c.rows_bank ? (const uint8_t *)rows[0] : nullptr; c.down_scales = c.rows_bank ? (const uint8_t *)rows[1] : nullptr;
    c.gate_factor = c.rows_bank ? (const float *)rows[2] : nullptr; c.down_factor = c.rows_bank ? (const float *)rows[3] : nullptr;
    c.e4m3 = c.rows_bank ? e4m3_values() : nullptr;
    c.gate_format = gate_format; c.down_format = down_format;
    c.tokens = tokens; c.h = h; c.i = i; c.topk = topk; c.pair_count = count;
    c.gate_bytes = h / gate_format->values * gate_format->bytes;
    c.down_bytes = i / down_format->values * down_format->bytes;
    c.x = x; c.out = out;
    c.x_t.resize((size_t)(tokens * (h / 8)));
    c.mid_t.resize((size_t)(count * (i / 8)));
    c.gate_up.resize((size_t)(count * 2 * i));
    const int64_t used = (int64_t)c.expert_ids.size();
    c.gate_items = used * ((i + GATE_ROWS - 1) / GATE_ROWS);
    c.down_items = used * ((h + DOWN_ROWS - 1) / DOWN_ROWS);
    c.next_gate.store(0);
    c.next_down.store(0);
    c.barrier.store(0);
    Pool & pool = workers(threads);
    c.threads = std::min(std::max(1, threads), pool.size);
    run_workers(pool, run, &c);
    return count;
}

}  // namespace exact

// The pairs of a pass with the arithmetic of the GPU's precise kernels (exact::pairs): x float32 [tokens, h], probabilities float32 [tokens, topk], ids int32
// [tokens, topk], resident uint8 [experts] or null, out float32 [tokens * topk, h].
CPU_LINEAR_API int64_t gguf_moe_exact_pairs(const void * gate, const void * up, const void * down, int gate_type, int up_type, int down_type, const float * x, const float * probabilities,
                                            const int32_t * ids, const uint8_t * resident, float * out, int64_t tokens, int64_t h, int64_t i, int64_t experts, int64_t topk, int threads) {
    return exact::pairs(gate, up, down, gate_type, up_type, down_type, x, probabilities, ids, resident, out, tokens, h, i, experts, topk, threads);
}

// exact::pairs on NVFP4 row banks: w13 uint8 [experts, 2 i, h / 2], w2 uint8 [experts, h, i / 2], their E4M3 scales [experts, rows, columns / 16] and float32
// factors [experts]; the other arguments are gguf_moe_exact_pairs'.
CPU_LINEAR_API int64_t rows_moe_exact_pairs(const void * w13, const void * w2, const void * s13, const void * s2, const void * f13, const void * f2, const float * x, const float * probabilities,
                                            const int32_t * ids, const uint8_t * resident, float * out, int64_t tokens, int64_t h, int64_t i, int64_t experts, int64_t topk, int threads) {
    const void * rows[4] = {s13, s2, f13, f2};
    return exact::pairs(w13, nullptr, w2, exact::NVFP4_ROWS, exact::NVFP4_ROWS, exact::NVFP4_ROWS, x, probabilities, ids, resident, out, tokens, h, i, experts, topk, threads, rows);
}

// Whether exact::pairs takes these formats and widths.
CPU_LINEAR_API int gguf_moe_exact_supported(int gate_type, int up_type, int down_type, int64_t h, int64_t i) {
    return cpu_ok() && exact::format_of(gate_type) != nullptr && exact::format_of(down_type) != nullptr && gate_type == up_type && h % 256 == 0 && i % 256 == 0;
}

// wgp_exact_expf over an array: checked against the GPU's (the GGUF kernels' iq_exact_exp) on any set of float32 values.
CPU_LINEAR_API void gguf_exact_exp(const float * x, float * out, int64_t count) {
    for (int64_t n = 0; n < count; ++n) out[n] = wgp_exact_expf(x[n]);
}
