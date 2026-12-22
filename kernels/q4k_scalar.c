#include "q4k_common.h"

float q4k_dot_scalar(int n_blocks,
                     const block_q4_K *Q4K_RESTRICT x,
                     const block_q8_K *Q4K_RESTRICT y) {
    float sumf = 0.0f;

    for (int i = 0; i < n_blocks; ++i) {
        const float d    = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);

        uint8_t sc[8], m[8];
        int32_t sum_m = 0;
        for (int j = 0; j < 8; ++j) {
            get_scale_min_k4(j, x[i].scales, &sc[j], &m[j]);
            int32_t q8sum = (int32_t)y[i].bsums[2 * j] + (int32_t)y[i].bsums[2 * j + 1];
            sum_m += (int32_t)m[j] * q8sum;
        }
        sumf -= dmin * (float)sum_m;

        int32_t sum_sc = 0;
        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        for (int j = 0; j < QK_K / 64; ++j) {
            int32_t dot_lo = 0;
            int32_t dot_hi = 0;
            for (int l = 0; l < 32; ++l) {
                dot_lo += (int32_t)(q4[l] & 0x0F) * (int32_t)q8[l];
                dot_hi += (int32_t)(q4[l] >> 4)   * (int32_t)q8[l + 32];
            }
            sum_sc += dot_lo * (int32_t)sc[2 * j] + dot_hi * (int32_t)sc[2 * j + 1];
            q4 += 32;
            q8 += 64;
        }
        sumf += d * (float)sum_sc;
    }

    return sumf;
}
