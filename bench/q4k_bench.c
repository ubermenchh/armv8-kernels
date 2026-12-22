#define _POSIX_C_SOURCE 200809L
#include "q4k_common.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define M_ROWS      65536
#define K_COLS      2048
#define NB_PER_ROW  (K_COLS / QK_K)
#define VERIFY_ROWS 1024
#define TIMED_RUNS  8
#define LFM25_GIB   (694.76 / 1024.0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545f4914f6cdd1dULL) >> 32);
}

static void init_data(block_q4_K *W, block_q8_K *act) {
    for (int b = 0; b < NB_PER_ROW; ++b) {
        act[b].d = 0.01f + (float)(xorshift32() & 255) * 1e-4f;
        for (int g = 0; g < QK_K / 16; ++g) {
            int16_t s = 0;
            for (int k = 0; k < 16; ++k) {
                int8_t v = (int8_t)((int32_t)(xorshift32() & 255) - 128);
                act[b].qs[g * 16 + k] = v;
                s += v;
            }
            act[b].bsums[g] = s;
        }
    }

    const size_t total_blocks = (size_t)M_ROWS * NB_PER_ROW;
    for (size_t i = 0; i < total_blocks; ++i) {
        W[i].d    = fp32_to_fp16(0.005f + (float)(xorshift32() & 127) * 1e-4f);
        W[i].dmin = fp32_to_fp16(0.002f + (float)(xorshift32() & 63)  * 1e-4f);
        for (int j = 0; j < K_SCALE_SIZE; ++j) {
            W[i].scales[j] = (uint8_t)(xorshift32() & 0xFF);
        }
        uint32_t *q32 = (uint32_t *)W[i].qs;
        for (int j = 0; j < (QK_K / 2) / 4; ++j) {
            q32[j] = xorshift32();
        }
    }
}

static void print_bar(double pct, int width) {
    int filled = (int)llround((pct / 100.0) * width);
    if (filled < 0) filled = 0;
    if (filled > width) filled = width;
    putchar('[');
    for (int i = 0; i < width; ++i) putchar(i < filled ? '#' : '-');
    putchar(']');
}

typedef enum {
    SCHED_STATIC = 0,
    SCHED_DYNAMIC,
    SCHED_GUIDED,
} sched_mode_t;

typedef enum {
    K_ROW1 = 1,
    K_ROW2 = 2,
    K_ROW4 = 4,
} k_rows_t;

typedef struct {
    const char *name;
    k_rows_t    rows_per_call;
    q4k_dot_fn  fn1;
} kernel_spec;

static void run_gemv(const kernel_spec *ks, int rows,
                     const block_q4_K *W, const block_q8_K *act, float *out,
                     int threads, sched_mode_t sched) {
    const int step = (int)ks->rows_per_call;
    const int n_chunks = rows / step;

    if (sched == SCHED_DYNAMIC) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
        for (int c = 0; c < n_chunks; ++c) {
            int r = c * step;
            const block_q4_K *row0 = W + (size_t)r * NB_PER_ROW;
            if (step == 1) {
                out[r] = ks->fn1(NB_PER_ROW, row0, act);
            } else if (step == 2) {
                q4k_gemv_2row_neon_v2(NB_PER_ROW, row0, row0 + NB_PER_ROW,
                                      act, &out[r], &out[r + 1]);
            } else {
                q4k_gemv_4row_neon_v2(NB_PER_ROW,
                                      row0, row0 + NB_PER_ROW,
                                      row0 + 2 * NB_PER_ROW, row0 + 3 * NB_PER_ROW,
                                      act, &out[r]);
            }
        }
    } else if (sched == SCHED_GUIDED) {
        #pragma omp parallel for num_threads(threads) schedule(guided, 32)
        for (int c = 0; c < n_chunks; ++c) {
            int r = c * step;
            const block_q4_K *row0 = W + (size_t)r * NB_PER_ROW;
            if (step == 1) {
                out[r] = ks->fn1(NB_PER_ROW, row0, act);
            } else if (step == 2) {
                q4k_gemv_2row_neon_v2(NB_PER_ROW, row0, row0 + NB_PER_ROW,
                                      act, &out[r], &out[r + 1]);
            } else {
                q4k_gemv_4row_neon_v2(NB_PER_ROW,
                                      row0, row0 + NB_PER_ROW,
                                      row0 + 2 * NB_PER_ROW, row0 + 3 * NB_PER_ROW,
                                      act, &out[r]);
            }
        }
    } else {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int c = 0; c < n_chunks; ++c) {
            int r = c * step;
            const block_q4_K *row0 = W + (size_t)r * NB_PER_ROW;
            if (step == 1) {
                out[r] = ks->fn1(NB_PER_ROW, row0, act);
            } else if (step == 2) {
                q4k_gemv_2row_neon_v2(NB_PER_ROW, row0, row0 + NB_PER_ROW,
                                      act, &out[r], &out[r + 1]);
            } else {
                q4k_gemv_4row_neon_v2(NB_PER_ROW,
                                      row0, row0 + NB_PER_ROW,
                                      row0 + 2 * NB_PER_ROW, row0 + 3 * NB_PER_ROW,
                                      act, &out[r]);
            }
        }
    }
}

int main(int argc, char **argv) {
    int threads          = (argc > 1) ? atoi(argv[1]) : 4;
    double ceiling_gibs  = (argc > 2) ? atof(argv[2]) : 10.19;
    const char *sched_s  = (argc > 3) ? argv[3] : "static";
    const char *tag      = (argc > 4) ? argv[4] : "4xA73";
    int append_csv       = (argc > 5 && strcmp(argv[5], "--append") == 0);

    sched_mode_t sched = SCHED_STATIC;
    if (strcmp(sched_s, "dynamic") == 0) sched = SCHED_DYNAMIC;
    else if (strcmp(sched_s, "guided") == 0) sched = SCHED_GUIDED;

    const size_t w_bytes = (size_t)M_ROWS * NB_PER_ROW * sizeof(block_q4_K);
    block_q4_K *W   = NULL;
    block_q8_K *act = NULL;
    float *out      = NULL;
    float *ref      = NULL;

    if (posix_memalign((void **)&W,   64, w_bytes) != 0) return 1;
    if (posix_memalign((void **)&act, 64, NB_PER_ROW * sizeof(block_q8_K)) != 0) return 1;
    if (posix_memalign((void **)&out, 64, M_ROWS * sizeof(float)) != 0) return 1;
    if (posix_memalign((void **)&ref, 64, VERIFY_ROWS * sizeof(float)) != 0) return 1;

    init_data(W, act);

    for (int r = 0; r < VERIFY_ROWS; ++r) {
        ref[r] = q4k_dot_scalar(NB_PER_ROW, W + (size_t)r * NB_PER_ROW, act);
    }

    const kernel_spec kernels[] = {
        { "q4k_scalar",      K_ROW1, q4k_dot_scalar   },
        { "q4k_ggml_ref",    K_ROW1, q4k_dot_ggml_ref },
        { "q4k_neon_v1",     K_ROW1, q4k_dot_neon_v1  },
        { "q4k_neon_v2_1r",  K_ROW1, q4k_dot_neon_v2  },
        { "q4k_neon_v2_2r",  K_ROW2, NULL             },
    };
    const int n_kernels = (int)(sizeof(kernels) / sizeof(kernels[0]));

    FILE *csv = fopen("results.csv", append_csv ? "a" : "w");
    if (csv && !append_csv) {
        fprintf(csv, "config,sched,kernel,threads,gibs,ceiling_gibs,pct_ceiling,est_tok_s,max_rel_err\n");
    }

    printf("Q4_K x Q8_K GEMV | M=%d K=%d (%.2f MiB) | %s (%dt, %s) | DRAM ceiling=%.2f GiB/s\n",
           M_ROWS, K_COLS, w_bytes / (1024.0 * 1024.0), tag, threads, sched_s, ceiling_gibs);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("%-16s %-5s %9s %9s  %-24s %10s\n",
           "Kernel", "Check", "GiB/s", "%Ceiling", "Progress", "Est tok/s");
    printf("-----------------------------------------------------------------------------------------\n");

    for (int k = 0; k < n_kernels; ++k) {
        /* Verify first VERIFY_ROWS against scalar truth oracle */
        run_gemv(&kernels[k], VERIFY_ROWS, W, act, out, 1, SCHED_STATIC);
        double max_rel = 0.0;
        for (int r = 0; r < VERIFY_ROWS; ++r) {
            double denom = fmax(fabs((double)ref[r]), 1e-6);
            double rel   = fabs((double)out[r] - (double)ref[r]) / denom;
            if (rel > max_rel) max_rel = rel;
        }
        const char *status = (max_rel < 1e-4) ? "PASS" : "FAIL";

        /* 1 warmup pass */
        run_gemv(&kernels[k], M_ROWS, W, act, out, threads, sched);

        double best_gibs = 0.0;
        for (int run = 0; run < TIMED_RUNS; ++run) {
            double t0 = now_s();
            run_gemv(&kernels[k], M_ROWS, W, act, out, threads, sched);
            double dt = now_s() - t0;
            double gibs = (w_bytes / (1024.0 * 1024.0 * 1024.0)) / dt;
            if (gibs > best_gibs) best_gibs = gibs;
        }

        double pct   = 100.0 * best_gibs / ceiling_gibs;
        double tok_s = best_gibs / LFM25_GIB;

        printf("%-16s %-5s %8.2f %8.1f%%  ", kernels[k].name, status, best_gibs, pct);
        print_bar(pct, 22);
        printf("  %7.1f t/s\n", tok_s);

        if (csv) {
            fprintf(csv, "%s,%s,%s,%d,%.3f,%.2f,%.2f,%.2f,%.3e\n",
                    tag, sched_s, kernels[k].name, threads, best_gibs, ceiling_gibs, pct, tok_s, max_rel);
        }
    }

    if (csv) fclose(csv);
    free(ref); free(out); free(act); free(W);
    return 0;
}
