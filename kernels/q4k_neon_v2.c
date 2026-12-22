#include "q4k_common.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

/*
 * Custom ARMv8.0 NEON Q4_K x Q8_K tuned kernels (v2):
 *  Key disassembly-driven fixes over v1:
 *  1. Replaces vld1q_{u8,s8}_x2 (GCC OI-mode tuple -> 12+ spurious `mov vX.16b, vY.16b` copies)
 *     with independent vld1q_{u8,s8}(p) + vld1q_{u8,s8}(p+16), which GCC fuses into `ldp qA, qB`
 *     with ZERO register-copy overhead.
 *  2. Accumulates all 32 weights of a sub-block directly into ONE int16x8_t via
 *     vmull_s8 + vmlal_high_s8 + vmlal_s8 + vmlal_high_s8, interleaving low-nibble (p_lo)
 *     and high-nibble (p_hi) chains to hide Cortex-A73's 4-cycle smlal latency while
 *     eliminating all 8 `add v.8h` instructions per super-block.
 *  3. Provides both a tuned 1-row kernel (q4k_dot_neon_v2) and spill-free 2-row GEMV
 *     (q4k_gemv_2row_neon_v2) that shares block_q8_K loads across 2 weight rows.
 */

static inline void unpack_scales_mins_vec(const uint8_t *Q4K_RESTRICT sc_bytes,
                                          int16x8_t *Q4K_RESTRICT scales16,
                                          int16x8_t *Q4K_RESTRICT mins16) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t u0, u1, u2;
    memcpy(&u0, sc_bytes + 0, 4);
    memcpy(&u1, sc_bytes + 4, 4);
    memcpy(&u2, sc_bytes + 8, 4);

    const uint32_t sc0 = u0 & kmask1;
    const uint32_t sc1 = (u2 & kmask2) | (((u0 >> 6) & kmask3) << 4);
    const uint32_t mn0 = u1 & kmask1;
    const uint32_t mn1 = ((u2 >> 4) & kmask2) | (((u1 >> 6) & kmask3) << 4);

    const uint32x2_t sc_u32 = vset_lane_u32(sc1, vdup_n_u32(sc0), 1);
    const uint32x2_t mn_u32 = vset_lane_u32(mn1, vdup_n_u32(mn0), 1);

    *scales16 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(sc_u32)));
    *mins16   = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mn_u32)));
}

/* Interleaved 64-weight pair: zero OI tuple copies, zero vaddq_s16 */
#define Q4K_V2_PAIR(idx_lo, idx_hi)                                               \
    do {                                                                          \
        const uint8x16_t q4_0 = vld1q_u8(q4);                                     \
        const uint8x16_t q4_1 = vld1q_u8(q4 + 16);                                \
        q4 += 32;                                                                 \
                                                                                  \
        const int8x16_t q8a0 = vld1q_s8(q8);                                      \
        const int8x16_t q8a1 = vld1q_s8(q8 + 16);                                 \
        const int8x16_t q8b0 = vld1q_s8(q8 + 32);                                 \
        const int8x16_t q8b1 = vld1q_s8(q8 + 48);                                 \
        q8 += 64;                                                                 \
                                                                                  \
        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(q4_0, m4b));           \
        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q4_0, 4));           \
        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(q4_1, m4b));           \
        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q4_1, 4));           \
                                                                                  \
        int16x8_t p_lo = vmull_s8(vget_low_s8(lo0), vget_low_s8(q8a0));           \
        int16x8_t p_hi = vmull_s8(vget_low_s8(hi0), vget_low_s8(q8b0));           \
        p_lo = vmlal_high_s8(p_lo, lo0, q8a0);                                    \
        p_hi = vmlal_high_s8(p_hi, hi0, q8b0);                                    \
        p_lo = vmlal_s8(p_lo, vget_low_s8(lo1), vget_low_s8(q8a1));               \
        p_hi = vmlal_s8(p_hi, vget_low_s8(hi1), vget_low_s8(q8b1));               \
        p_lo = vmlal_high_s8(p_lo, lo1, q8a1);                                    \
        p_hi = vmlal_high_s8(p_hi, hi1, q8b1);                                    \
                                                                                  \
        const int16x8_t both = vpaddq_s16(p_lo, p_hi);                            \
        acc0 = vmlal_laneq_s16(acc0, vget_low_s16(both), scales16, idx_lo);       \
        acc1 = vmlal_high_laneq_s16(acc1, both, scales16, idx_hi);                \
    } while (0)

float q4k_dot_neon_v2(int n_blocks,
                      const block_q4_K *Q4K_RESTRICT x,
                      const block_q8_K *Q4K_RESTRICT y) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float sumf = 0.0f;

    for (int i = 0; i < n_blocks; ++i) {
        int16x8_t scales16, mins16;
        unpack_scales_mins_vec(x[i].scales, &scales16, &mins16);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums),
                                            vld1q_s16(y[i].bsums + 8));
        const int32x4_t mprod = vmlal_high_s16(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins16)), q8sums, mins16);

        const float yd = y[i].d;
        sumf -= (yd * fp16_to_fp32(x[i].dmin)) * (float)vaddvq_s32(mprod);

        const uint8_t *Q4K_RESTRICT q4 = x[i].qs;
        const int8_t  *Q4K_RESTRICT q8 = y[i].qs;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);

        Q4K_V2_PAIR(0, 1);
        Q4K_V2_PAIR(2, 3);
        Q4K_V2_PAIR(4, 5);
        Q4K_V2_PAIR(6, 7);

        sumf += (yd * fp16_to_fp32(x[i].d)) * (float)vaddvq_s32(vaddq_s32(acc0, acc1));
    }

    return sumf;
}

/* Clean spill-free 2-row GEMV using independent vld1q (ldp) + rotating scale vector */
#define Q4K_V2_2ROW_STEP(q4p, sc_v, acc_a, acc_b)                                 \
    do {                                                                          \
        const uint8x16_t vq4_0 = vld1q_u8(q4p);                                   \
        const uint8x16_t vq4_1 = vld1q_u8((q4p) + 16);                            \
        (q4p) += 32;                                                              \
                                                                                  \
        const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(vq4_0, m4b));          \
        const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(vq4_0, 4));          \
        const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(vq4_1, m4b));          \
        const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(vq4_1, 4));          \
                                                                                  \
        int16x8_t p_lo = vmull_s8(vget_low_s8(lo0), vget_low_s8(q8a0));           \
        int16x8_t p_hi = vmull_s8(vget_low_s8(hi0), vget_low_s8(q8b0));           \
        p_lo = vmlal_high_s8(p_lo, lo0, q8a0);                                    \
        p_hi = vmlal_high_s8(p_hi, hi0, q8b0);                                    \
        p_lo = vmlal_s8(p_lo, vget_low_s8(lo1), vget_low_s8(q8a1));               \
        p_hi = vmlal_s8(p_hi, vget_low_s8(hi1), vget_low_s8(q8b1));               \
        p_lo = vmlal_high_s8(p_lo, lo1, q8a1);                                    \
        p_hi = vmlal_high_s8(p_hi, hi1, q8b1);                                    \
                                                                                  \
        const int16x8_t both = vpaddq_s16(p_lo, p_hi);                            \
        (acc_a) = vmlal_laneq_s16((acc_a), vget_low_s16(both), (sc_v), 0);        \
        (acc_b) = vmlal_high_laneq_s16((acc_b), both, (sc_v), 1);                 \
        (sc_v)  = vextq_s16((sc_v), (sc_v), 2);                                   \
    } while (0)

void q4k_gemv_2row_neon_v2(int n_blocks,
                           const block_q4_K *Q4K_RESTRICT x0,
                           const block_q4_K *Q4K_RESTRICT x1,
                           const block_q8_K *Q4K_RESTRICT y,
                           float *Q4K_RESTRICT out0,
                           float *Q4K_RESTRICT out1) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float sumf0 = 0.0f;
    float sumf1 = 0.0f;

    for (int i = 0; i < n_blocks; ++i) {
        int16x8_t sc0, mn0, sc1, mn1;
        unpack_scales_mins_vec(x0[i].scales, &sc0, &mn0);
        unpack_scales_mins_vec(x1[i].scales, &sc1, &mn1);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums),
                                            vld1q_s16(y[i].bsums + 8));
        const int32x4_t mp0 = vmlal_high_s16(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mn0)), q8sums, mn0);
        const int32x4_t mp1 = vmlal_high_s16(
            vmull_s16(vget_low_s16(q8sums), vget_low_s16(mn1)), q8sums, mn1);

        const float yd = y[i].d;
        sumf0 -= (yd * fp16_to_fp32(x0[i].dmin)) * (float)vaddvq_s32(mp0);
        sumf1 -= (yd * fp16_to_fp32(x1[i].dmin)) * (float)vaddvq_s32(mp1);

        const uint8_t *Q4K_RESTRICT q4_0 = x0[i].qs;
        const uint8_t *Q4K_RESTRICT q4_1 = x1[i].qs;
        const int8_t  *Q4K_RESTRICT q8   = y[i].qs;

        int32x4_t acc0a = vdupq_n_s32(0), acc0b = vdupq_n_s32(0);
        int32x4_t acc1a = vdupq_n_s32(0), acc1b = vdupq_n_s32(0);

        #pragma GCC unroll 0
        for (int j = 0; j < 4; ++j) {
            const int8x16_t q8a0 = vld1q_s8(q8);
            const int8x16_t q8a1 = vld1q_s8(q8 + 16);
            const int8x16_t q8b0 = vld1q_s8(q8 + 32);
            const int8x16_t q8b1 = vld1q_s8(q8 + 48);
            q8 += 64;

            Q4K_V2_2ROW_STEP(q4_0, sc0, acc0a, acc0b);
            Q4K_V2_2ROW_STEP(q4_1, sc1, acc1a, acc1b);
        }

        sumf0 += (yd * fp16_to_fp32(x0[i].d)) * (float)vaddvq_s32(vaddq_s32(acc0a, acc0b));
        sumf1 += (yd * fp16_to_fp32(x1[i].d)) * (float)vaddvq_s32(vaddq_s32(acc1a, acc1b));
    }

    *out0 = sumf0;
    *out1 = sumf1;
}

void q4k_gemv_4row_neon_v2(int n_blocks,
                           const block_q4_K *Q4K_RESTRICT x0,
                           const block_q4_K *Q4K_RESTRICT x1,
                           const block_q4_K *Q4K_RESTRICT x2,
                           const block_q4_K *Q4K_RESTRICT x3,
                           const block_q8_K *Q4K_RESTRICT y,
                           float *Q4K_RESTRICT out) {
    q4k_gemv_2row_neon_v2(n_blocks, x0, x1, y, &out[0], &out[1]);
    q4k_gemv_2row_neon_v2(n_blocks, x2, x3, y, &out[2], &out[3]);
}
#endif /* defined(__aarch64__) && defined(__ARM_NEON) */
