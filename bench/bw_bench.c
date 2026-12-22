#define _POSIX_C_SOURCE 200809L
#include <arm_neon.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int threads = (argc > 1) ? atoi(argv[1]) : 4;
    const size_t bytes = 128ULL * 1024 * 1024; // 128 MiB (>> L2 cache)
    const size_t n_u64 = bytes / sizeof(uint64_t);
    uint64_t *buf = NULL;
    if (posix_memalign((void **)&buf, 64, bytes) != 0) return 1;

    // Touch every page first so page faults aren't timed
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < n_u64; i++) buf[i] = i;

    volatile uint64_t sink = 0;
    double best_gibs = 0.0;

    for (int run = 0; run < 6; run++) {
        uint64_t total = 0;
        double t0 = now_s();
        #pragma omp parallel num_threads(threads) reduction(+:total)
        {
            uint64x2_t a0 = vdupq_n_u64(0), a1 = vdupq_n_u64(0);
            uint64x2_t a2 = vdupq_n_u64(0), a3 = vdupq_n_u64(0);
            #pragma omp for schedule(static)
            for (size_t i = 0; i < n_u64; i += 8) {
                a0 = vaddq_u64(a0, vld1q_u64(buf + i));
                a1 = vaddq_u64(a1, vld1q_u64(buf + i + 2));
                a2 = vaddq_u64(a2, vld1q_u64(buf + i + 4));
                a3 = vaddq_u64(a3, vld1q_u64(buf + i + 6));
            }
            uint64x2_t s = vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3));
            total += vgetq_lane_u64(s, 0) + vgetq_lane_u64(s, 1);
        }
        double dt = now_s() - t0;
        double gibs = (bytes / (1024.0 * 1024.0 * 1024.0)) / dt;
        if (gibs > best_gibs) best_gibs = gibs;
        sink ^= total;
    }

    double max_tok_s = best_gibs / (694.76 / 1024.0);
    printf("threads=%d | peak_read=%.2f GiB/s (%.2f GB/s) | hard_ceiling_LFM2.5=%.1f tok/s\n",
           threads, best_gibs, best_gibs * 1.073741824, max_tok_s);
    free(buf);
    return (int)(sink == 42);
}
