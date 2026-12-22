#include "q4k_common.h"
#include <arm_neon.h>

/*
 * Custom ARMv8.0 NEON Q4_K x Q8_K kernel (v1):
 *  - Stays in int16 for 8-product sums (max |sum| = 8 * 15 * 128 = 15,360 < 32,767)
 *  - Uses smull + smlal2 (vmull_s8 + vmlal_high_s8) with zero per-16-weight 32-bit widening
 *  - Collapses both low- and high-nibble 32-weight sub-blocks in one addp (vpaddq_s16)
 *  - Multiplies by 6-bit scales directly in NEON via indexed smlal/smlal2 (vmlal_laneq_s16)
 *  - Only ONE vaddvq_s32 per 256-weight super-block (down from 8 horizontal stalls)
 */
#define Q4K_SUBBLOCK_PAIR(idx_lo, idx_hi)                                         \
    do {                                                                          \
        const uint8x16x2_t q4bits = vld1q_u8_x2(q4);                              \
        q4 += 32;                                                                 \
                                                                                  \
        /* Low nibbles -> sub-block idx_lo (32 weights) */                        \
        const int8x16x2_t q8a = vld1q_s8_x2(q8);                                  \
        q8 += 32;                                                                 \
        const int8x16_t q4a0 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[0], m4b)); \
        const int8x16_t q4a1 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[1], m4b)); \
                                                                                  \
        int16x8_t pa0 = vmull_s8(vget_low_s8(q4a0), vget_low_s8(q8a.val[0]));     \
        int16x8_t pa1 = vmull_s8(vget_low_s8(q4a1), vget_low_s8(q8a.val[1]));     \
        pa0 = vmlal_high_s8(pa0, q4a0, q8a.val[0]);                               \
        pa1 = vmlal_high_s8(pa1, q4a1, q8a.val[1]);                               \
        const int16x8_t sum_lo = vaddq_s16(pa0, pa1);                             \
                                                                                  \
        /* High nibbles -> sub-block idx_hi (32 weights) */                       \
        const int8x16x2_t q8b = vld1q_s8_x2(q8);                                  \
        q8 += 32;                                                                 \
        const int8x16_t q4b0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4)); \
        const int8x16_t q4b1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4)); \
                                                                                  \
        int16x8_t pb0 = vmull_s8(vget_low_s8(q4b0), vget_low_s8(q8b.val[0]));     \
        int16x8_t pb1 = vmull_s8(vget_low_s8(q4b1), vget_low_s8(q8b.val[1]));     \
        pb0 = vmlal_high_s8(pb0, q4b0, q8b.val[0]);                               \
        pb1 = vmlal_high_s8(pb1, q4b1, q8b.val[1]);                               \
        const int16x8_t sum_hi = vaddq_s16(pb0, pb1);                             \
                                                                                  \
        /* Collapse both 8-lane sums into one 4+4 lane int16x8_t (|lane| <= 15360) */ \
        const int16x8_t both = vpaddq_s16(sum_lo, sum_hi);                        \
        acc0 = vmlal_laneq_s16(acc0, vget_low_s16(both), scales16, idx_lo);       \
        acc1 = vmlal_high_laneq_s16(acc1, both, scales16, idx_hi);                \
    } while (0)

float q4k_dot_neon_v1(int n_blocks,
                      const block_q4_K *restrict x,
                      const block_q8_K *restrict y) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float sumf = 0.0f;

    for (int i = 0; i < n_blocks; ++i) {
        const float d    = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        /* Unpack 8x 6-bit scales and 8x 6-bit mins directly into NEON registers */
        uint32_t u0, u1, u2;
        memcpy(&u0, x[i].scales + 0, 4);
        memcpy(&u1, x[i].scales + 4, 4);
        memcpy(&u2, x[i].scales + 8, 4);

        const uint32_t sc0 = u0 & kmask1;
        const uint32_t sc1 = (u2 & kmask2) | (((u0 >> 6) & kmask3) << 4);
        const uint32_t mn0 = u1 & kmask1;
        const uint32_t mn1 = ((u2 >> 4) & kmask2) | (((u1 >> 6) & kmask3) << 4);

        uint32x2_t sc_u32 = vset_lane_u32(sc1, vdup_n_u32(sc0), 1);
        uint32x2_t mn_u32 = vset_lane_u32(mn1, vdup_n_u32(mn0), 1);

        const int16x8_t scales16 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(sc_u32)));
        const int16x8_t mins16   = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mn_u32)));

        /* Min offset term: -dmin * dot(mins16, pairwise_sum(bsums)) */
        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums),
                                            vld1q_s16(y[i].bsums + 8));
        int32x4_t mprod = vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins16));
        mprod = vmlal_high_s16(mprod, q8sums, mins16);
        sumf -= dmin * (float)vaddvq_s32(mprod);

        /* 4 pairs of 64 weights = 256 weights, zero horizontal stalls inside */
        const uint8_t *restrict q4 = x[i].qs;
        const int8_t  *restrict q8 = y[i].qs;
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);

        Q4K_SUBBLOCK_PAIR(0, 1);
        Q4K_SUBBLOCK_PAIR(2, 3);
        Q4K_SUBBLOCK_PAIR(4, 5);
        Q4K_SUBBLOCK_PAIR(6, 7);

        const int32_t sumi = vaddvq_s32(vaddq_s32(acc0, acc1));
        sumf += d * (float)sumi;
    }

    return sumf;
}
