#include "q4k_common.h"
#include <arm_neon.h>

/* Exact fallback from llama.cpp ggml-cpu-impl.h:310 when __ARM_FEATURE_DOTPROD is unset */
static inline int32x4_t ggml_vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    const int16x8_t p0 = vmull_s8(vget_low_s8(a),  vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
}

/* Exact ARMv8.0 NEON Q4_K x Q8_K kernel from llama.cpp quants.c:3025-3084 */
float q4k_dot_ggml_ref(int n_blocks,
                       const block_q4_K *restrict x,
                       const block_q8_K *restrict y) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    const int32x4_t  mzero = vdupq_n_s32(0);

    uint32_t utmp[4];
    float sumf = 0.0f;

    for (int i = 0; i < n_blocks; ++i) {
        const float d    = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        /* Pairwise-add 16x int16 bsums -> 8x int16 (one 32-elem sum per sub-block) */
        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums),
                                            vld1q_s16(y[i].bsums + 8));

        /* SWAR unpack of 8x 6-bit scales and 8x 6-bit mins from 12 bytes */
        memcpy(utmp, x[i].scales, 12);

        uint32x2_t mins8 = vdup_n_u32(0);
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);

        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8sums),  vget_low_s16(mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * (float)vaddvq_s32(prod);

        const uint8_t *scales = (const uint8_t *)utmp;
        const uint8_t *restrict q4 = x[i].qs;
        const int8_t  *restrict q8 = y[i].qs;

        int32_t sumi1 = 0;
        int32_t sumi2 = 0;

        for (int j = 0; j < QK_K / 64; ++j) {
            const uint8x16x2_t q4bits = vld1q_u8_x2(q4); q4 += 32;

            /* Sub-block 2*j (low nibbles) */
            int8x16x2_t q8bytes = vld1q_s8_x2(q8); q8 += 32;
            int8x16_t q4_0 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[0], m4b));
            int8x16_t q4_1 = vreinterpretq_s8_u8(vandq_u8(q4bits.val[1], m4b));

            const int32x4_t p1 = ggml_vdotq_s32(
                ggml_vdotq_s32(mzero, q4_0, q8bytes.val[0]),
                q4_1, q8bytes.val[1]);
            sumi1 += vaddvq_s32(p1) * scales[2 * j + 0];

            /* Sub-block 2*j + 1 (high nibbles) */
            q8bytes = vld1q_s8_x2(q8); q8 += 32;
            q4_0 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4));
            q4_1 = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4));

            const int32x4_t p2 = ggml_vdotq_s32(
                ggml_vdotq_s32(mzero, q4_0, q8bytes.val[0]),
                q4_1, q8bytes.val[1]);
            sumi2 += vaddvq_s32(p2) * scales[2 * j + 1];
        }

        sumf += d * (float)(sumi1 + sumi2);
    }

    return sumf;
}
