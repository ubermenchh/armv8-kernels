#ifndef Q4K_COMMON_H
#define Q4K_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
#define Q4K_RESTRICT      __restrict__
#define Q4K_STATIC_ASSERT static_assert
extern "C" {
#else
#define Q4K_RESTRICT      restrict
#define Q4K_STATIC_ASSERT _Static_assert
#endif

#define QK_K 256
#define K_SCALE_SIZE 12

/* Exact byte layout of ggml's block_q4_K (144 bytes for 256 weights = 4.5 bpw) */
typedef struct {
    uint16_t d;                    /* FP16 super-block scale for quantized scales */
    uint16_t dmin;                 /* FP16 super-block scale for quantized mins   */
    uint8_t  scales[K_SCALE_SIZE]; /* 8x 6-bit scales + 8x 6-bit mins             */
    uint8_t  qs[QK_K / 2];         /* 4-bit unsigned weights (2 per byte)         */
} block_q4_K;

/* Exact byte layout for ggml's block_q8_K (292 bytes for 256 activations) */
typedef struct {
    float   d;                     /* FP32 super-block activation scale           */
    int8_t  qs[QK_K];              /* 8-bit signed quantized activations          */
    int16_t bsums[QK_K / 16];      /* precomputed sum of qs in groups of 16       */
} block_q8_K;

Q4K_STATIC_ASSERT(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
Q4K_STATIC_ASSERT(sizeof(block_q8_K) == 292, "block_q8_K must be 292 bytes");

/* Hardware ARMv8.0 scalar FP16 <-> FP32 conversion (emits single fcvt on AArch64) */
static inline float fp16_to_fp32(uint16_t u) {
#if defined(__aarch64__) || defined(__FLT16_MANT_DIG__)
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h;
#else
    /* Portable IEEE-754 binary16 -> float fallback for non-ARM hosts */
    uint32_t sign = ((uint32_t)(u & 0x8000u)) << 16;
    uint32_t exp  = (u >> 10) & 0x1Fu;
    uint32_t frac = u & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

static inline uint16_t fp32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

/* Unpack 6-bit scale (d) and 6-bit min (m) for sub-block j in [0..7] */
static inline void get_scale_min_k4(int j, const uint8_t *Q4K_RESTRICT q,
                                    uint8_t *Q4K_RESTRICT d, uint8_t *Q4K_RESTRICT m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

/* Common signature for single-row Q4_K x Q8_K dot-product kernels */
typedef float (*q4k_dot_fn)(int n_blocks,
                            const block_q4_K *Q4K_RESTRICT x,
                            const block_q8_K *Q4K_RESTRICT y);

float q4k_dot_scalar(int n_blocks, const block_q4_K *Q4K_RESTRICT x, const block_q8_K *Q4K_RESTRICT y);
float q4k_dot_ggml_ref(int n_blocks, const block_q4_K *Q4K_RESTRICT x, const block_q8_K *Q4K_RESTRICT y);
float q4k_dot_neon_v1(int n_blocks, const block_q4_K *Q4K_RESTRICT x, const block_q8_K *Q4K_RESTRICT y);
float q4k_dot_neon_v2(int n_blocks, const block_q4_K *Q4K_RESTRICT x, const block_q8_K *Q4K_RESTRICT y);

/* Multi-row GEMV kernels: share block_q8_K loads across 2 or 4 weight rows */
void q4k_gemv_2row_neon_v2(int n_blocks,
                           const block_q4_K *Q4K_RESTRICT x0,
                           const block_q4_K *Q4K_RESTRICT x1,
                           const block_q8_K *Q4K_RESTRICT y,
                           float *Q4K_RESTRICT out0,
                           float *Q4K_RESTRICT out1);

void q4k_gemv_4row_neon_v2(int n_blocks,
                           const block_q4_K *Q4K_RESTRICT x0,
                           const block_q4_K *Q4K_RESTRICT x1,
                           const block_q4_K *Q4K_RESTRICT x2,
                           const block_q4_K *Q4K_RESTRICT x3,
                           const block_q8_K *Q4K_RESTRICT y,
                           float *Q4K_RESTRICT out);

#ifdef __cplusplus
}
#endif

#endif /* Q4K_COMMON_H */
