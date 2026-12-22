# armv8-kernels — Custom ARMv8.0-A NEON LLM Kernels

Hand-tuned **baseline ARMv8.0-A NEON** (`fp asimd` only — **no `dotprod`, no `i8mm`, no `fp16` vector math, no `SVE`**) quantized matrix-vector (`Q4_K × Q8_K` and `Q6_K × Q8_K`) kernels, roofline benchmarks, and a drop-in upstream `llama.cpp` patch targeting older ARMv8.0 SoCs (Cortex-A53 / Cortex-A72 / Cortex-A73: Exynos 9611, Raspberry Pi 3/4, RK3399, etc.).

Built and measured on a **Samsung Galaxy M31s (Exynos 9611)**: 4× Cortex-A53 @ 1.74 GHz + 4× Cortex-A73 @ 2.31 GHz, LPDDR4X, Debian 12 ARM64, GCC 12.2.0.

---

## Headline Results

- **1.83× faster single-core `Q4_K × Q8_K` compute** vs `llama.cpp`'s ARMv8.0 fallback (`2.11 → 3.87 GiB/s` on 1× Cortex-A73, `232 → 140` instructions, `0` NEON stack spills).
- **89–99% of measured LPDDR4X read ceiling** across 4× A73 (`9.07 GiB/s`) and heterogeneous big.LITTLE (`10.08 GiB/s` on 6 cores, `10.23 GiB/s` on 8 cores with dynamic scheduling).
- **+26.4% to +32.9% real end-to-end `llama.cpp` decode speedup** (`tg128`) on `LFM3-1.7B-Q4_K_M` (`5.41 → 7.19 t/s`), **+18.3% to +21.5%** on `LFM2.5-1.2B-Instruct-Q4_K_M` (`8.89 → 10.80 t/s`, `11.88 t/s` live HTTP), and **+11.9%** on `Qwen3.5-2B-Q4_K_M` via [`patch/llama.cpp-a73.patch`](patch/llama.cpp-a73.patch).

![Kernel Progression](assets/progression.svg)

![Exynos 9611 Roofline Model](assets/roofline.svg)

---

## Why `llama.cpp` Was Compute-Bound on ARMv8.0-A

Without ARMv8.2's `sdot` (`__ARM_FEATURE_DOTPROD`), `llama.cpp` falls back to `ggml_vdotq_s32` in `ggml/src/ggml-cpu/ggml-cpu-impl.h`:

```c
// Executed twice per 32 weights in Q4_K (and 16x per super-block in Q6_K)
inline static int32x4_t ggml_vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    const int16x8_t p0 = vmull_s8(vget_low_s8 (a), vget_low_s8 (b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
}
```

Inspecting the generated AArch64 disassembly revealed **three compounding bottlenecks**:

1. **Premature 32-bit widening (`vpaddlq_s16` + `vaddq_s32` every 16 weights):**
   - For `Q4_K`, $q_4 \in [0, 15]$ and $q_8 \in [-128, 127]$, so each product is in $[-1920, +1905]$.
   - Summing **8 products** in `int16` stays inside $[-15360, +15240]$ — safely within `int16` ($[-32768, +32767]$) with **>2× overflow margin**.
   - For `Q6_K`, $q_6 \in [0, 63]$ and $q_8 \in [-128, 127]$, so summing **4 products** stays inside $[-32256, +32004]$ — also **100% overflow-free in `int16`**.
2. **Per-subblock NEON→GPR horizontal stalls (`vaddvq_s32`):**
   - `llama.cpp` ran **`addv` + scalar multiply** **8× per 256-weight super-block** in `Q4_K` and **16× per super-block** in `Q6_K` just to apply sub-block scales.
   - Keeping the unpacked 6-bit scales in a single `int16x8_t` NEON register (`scales16`) and applying them via indexed `vmlal_laneq_s16` / `vmlal_high_laneq_s16` (`smlal` / `smlal2`) into two independent `int32x4_t` accumulators cuts horizontal reductions from **8 (or 16) down to 1 per super-block**.
3. **GCC `vld1q_*_x2` tuple register-copy spam:**
   - `objdump -d` on `q4k_neon_v1` caught GCC 12.2 emitting 12+ spurious `mov vX.16b, vY.16b` copies around `vld1q_s8_x2` (treated as a 256-bit `OI` super-register).
   - Replacing `vld1q_*_x2` with independent `vld1q_u8(p)` + `vld1q_u8(p + 16)` (still fused to `ldp qA, qB` by GCC) and interleaving `p_lo` / `p_hi` via `vmull_s8` + `vmlal_high_s8` + `vmlal_s8` + `vmlal_high_s8` eliminated all `vaddq_s16` and nearly all `mov` copies:

| Kernel | Total Insns | `addv` Stalls | `mov v.16b` | Stack Spills (`q`) | 1× A73 (`GiB/s`) |
|---|---:|---:|---:|---:|---:|
| `q4k_ggml_ref` (`llama.cpp`) | 232 | 9 | — | 0* | `2.11` (1.00×) |
| `q4k_neon_v1` (`vld1q_x2` + `add`) | 166 | 2 | 12 | 0 | `3.03` (1.44×) |
| **`q4k_neon_v2_1r` (`ldp` + fused)** | **140** | **2** | **2** | **0** | **`3.87` (1.83×)** |

---

## Standalone Benchmark Results (`M=65536, K=2048`, `72.00 MiB`)

### Measured LPDDR4X Read Ceilings (`bench/bw_bench`, `128 MiB`)

| Topology | Threads | Peak Read BW | Hard Decode Ceiling (`LFM2.5-1.2B`, `694.76 MiB`) |
|---|---:|---:|---:|
| `1× Cortex-A73` (`cpu4`) | 1 | `8.59 GiB/s` (`9.22 GB/s`) | `12.7 tok/s` |
| `4× Cortex-A73` (`cpu4–7`) | 4 | `10.19 GiB/s` (`10.94 GB/s`) | `15.0 tok/s` |
| `4× Cortex-A53` (`cpu0–3`) | 4 | `4.63 GiB/s` (`4.97 GB/s`) | `6.8 tok/s` *(2.2× slower than A73)* |
| `4× A73 + 4× A53` (`cpu0–7`) | 8 | `11.47 GiB/s` (`12.31 GB/s`) | `16.9 tok/s` |

### `Q4_K × Q8_K` GEMV Throughput (`bench/q4k_bench`)

All kernels pass `< 1e-4` relative error verification against `q4k_scalar`.

| Config | Schedule | `q4k_scalar` | `q4k_ggml_ref` | `q4k_neon_v1` | **`q4k_neon_v2_1r`** | `q4k_neon_v2_2r` |
|---|---|---:|---:|---:|---:|---:|
| `1× A73` (`1t`) | `static` | `1.36` | `2.11` | `3.03` | **`3.87 GiB/s`** | `2.45` |
| `4× A73` (`4t`) | `static` | `5.45` | `7.92` | `8.91` | **`9.07 GiB/s`** | `8.34` |
| `4× A73 + 2× A53` (`6t`) | `static` | `4.48` | `6.01` | `7.46` | `7.70 GiB/s` | `6.44` |
| `4× A73 + 2× A53` (`6t`) | **`dynamic`** | `6.34` | `9.07` | `9.68` | **`10.08 GiB/s`** | `8.78` |
| `4× A73 + 4× A53` (`8t`) | `static` | `4.60` | `6.52` | `7.54` | `9.01 GiB/s` | `7.37` |
| `4× A73 + 4× A53` (`8t`) | **`dynamic`** | `6.73` | `8.87` | `8.72` | **`10.23 GiB/s`** | `8.62` |

### Key Microarchitectural Takeaways
- **Why 1-row (`v2_1r`) beat 2-row (`v2_2r`) on Cortex-A73:** For `K=2048`, the entire `block_q8_K` activation vector is only `2.3 KiB` — permanently hot in Cortex-A73's `32 KiB` L1D cache. A73 overlaps L1D `ldp` loads with ASIMD multiply-accumulates for free, so streaming a **single contiguous weight row** with unrolled constant-lane `smlal`/`smlal2` beat multi-row register blocking (which adds `vextq_s16` scale rotations and splits the hardware stride prefetcher across two streams).
- **Why `schedule(dynamic, 32)` matters on big.LITTLE:** Equal `static` slicing across heterogeneous A73 (`2.31 GHz` OoO) + A53 (`1.74 GHz` in-order) clusters loses ~25% to A53 barrier stragglers (`7.70 GiB/s`). Dynamic chunk stealing lets A73 cores naturally take ~2.2× more rows while A53s contribute extra DRAM queue depth (`10.08–10.23 GiB/s`).

---

## Real End-to-End `llama.cpp` Speedup

Applying [`patch/llama.cpp-a73.patch`](patch/llama.cpp-a73.patch) (which optimizes both `ggml_vec_dot_q4_K_q8_K` and `ggml_vec_dot_q6_K_q8_K` under `#if !defined(__ARM_FEATURE_DOTPROD)` without touching ARMv8.2+ `dotprod` paths):

| Model | Cores / Threads | Baseline `tg128` | Patched `tg128` | Speedup |
|---|---|---:|---:|---:|
| `LFM2.5-1.2B-Instruct-Q4_K_M` (`694.76 MiB`) | `4× A73` (`-t 4 -fa 1`) | `8.56 ± 0.12 t/s` | **`10.13 ± 0.07 t/s`** | **+18.3%** |
| `LFM2.5-1.2B-Instruct-Q4_K_M` (`694.76 MiB`) | `4× A73 + 2× A53` (`-t 6 -fa 1`) | `8.89 ± 0.31 t/s` | **`10.80 ± 0.38 t/s`** | **+21.5%** |
| **`LFM3-1.7B-Q4_K_M`** (`1.02 GiB`) | `4× A73` (`-t 4 -fa 1`) | `5.31 ± 0.04 t/s` | **`6.71 ± 0.04 t/s`** | **+26.4%** |
| **`LFM3-1.7B-Q4_K_M`** (`1.02 GiB`) | `4× A73 + 2× A53` (`-t 6 -fa 1`) | `5.41 ± 0.07 t/s` | **`7.19 ± 0.10 t/s`** | **+32.9%** |
| `Qwen3.5-2B-Q4_K_M` (`1.18 GiB`) | `4× A73` (`-t 4 -fa 1`) | `4.45 ± 0.04 t/s` | **`4.98 ± 0.02 t/s`** | **+11.9%** |

*(Prompt processing `pp128` runs via OpenBLAS SGEMM when built with `GGML_BLAS=ON`; decode `tg128` runs directly through our patched `Q4_K` + `Q6_K` NEON kernels. Greedy `temp=0` generation verified coherent at `11.3 t/s` on 4× A73.)*

### Hardware-Aware big.LITTLE Guided Work-Stealing (`ggml-cpu.c`)

[`patch/llama.cpp-a73.patch`](patch/llama.cpp-a73.patch) also includes a sysfs-detected (`cpuinfo_max_freq` + process affinity mask) big.LITTLE guided row-stealer for `ggml_compute_forward_mul_mat` (`nr1 == 1`): big cores pull 32–256 row sequential chunks, while LITTLE cores pull smaller 16–64 row chunks and stop claiming inside a tail guard so they never stall fast cores at `ggml_barrier` (zero overhead on homogeneous CPUs).

Warm A/B test (`taskset -c 0–7`, `--poll 0`, `tg128`, `r=3`, both runs with our patched NEON kernels):

| Model | Threads | Upstream `ggml-cpu.c` | **big.LITTLE Guided** | Delta |
|---|---:|---:|---:|---:|
| `LFM2.5-1.2B-Instruct-Q4_K_M` | `6t` | `11.01 ± 0.25 t/s` | **`11.21 ± 0.76 t/s`** (`11.63` cool) | **+1.8%** |
| `LFM2.5-1.2B-Instruct-Q4_K_M` | `7t` | `10.37 ± 0.49 t/s` | **`11.03 ± 0.09 t/s`** | **+6.4%** *(5× tighter σ)* |
| `LFM3-1.7B-Q4_K_M` | `6t` | `7.05 ± 0.04 t/s` | **`7.14 ± 0.04 t/s`** (`7.34` cool) | **+1.3%** |
| `LFM3-1.7B-Q4_K_M` | `7t` | `6.63 ± 0.12 t/s` | **`6.99 ± 0.19 t/s`** | **+5.4%** |

**Why `-t 6` beats `-t 8` on Exynos 9611:** Even pure `bw_bench` peaks at 7 cores (`10.41 GiB/s`) and drops at 8 cores (`8.02 GiB/s`) because `cpu0` services Android/Linux IRQs and background daemons; saturating all 8 cores with 8 busy threads triggers global barrier stalls on OS preemptions. Leaving 1–2 LITTLE cores free (`-t 6 --poll 0`) is the physical sweet spot.

---

## Roofline Reality Check: Why Speculative Decoding (`LFM3-DFlash2`) Loses on ARMv8.0

Hardware-aware speculative decoding ([LFM3-DFlash2](https://www.liquid.ai/blog/lfm3-dflash2)) delivers 3.4×–4.5× speedups on Apple M5 Max GPUs and Snapdragon 8 Elite NPUs because their compute ridge points sit at 30–100+ Ops/Byte — verifying a draft tree of 15–34 tokens takes nearly the same wall time as 1 token.

On **ARMv8.0-A CPU (`argus`, Exynos 9611)**, the Roofline model predicts the opposite, and A/B testing on `LFM3-1.7B-Q4_K_M` (`--temp 0`, `cpu2–7`, `-t 6 -tb 4`) confirms it:

| Mode | Prompt (`pp`) | Generation (`tg`) | vs. Baseline | Output |
|---|---:|---:|---:|---|
| **Baseline (no drafter, custom NEON kernels)** | `14.4 t/s` | **`7.2 t/s`** | **1.00× (Winner)** | Exact match |
| `DFlash2` (`--spec-draft-n-max 3`) | `13.1 t/s` | `3.2 t/s` | `0.44× (-56%)` | Exact match |
| `DFlash2` (`--spec-draft-n-max 5`) | `12.6 t/s` | `2.1 t/s` | `0.29× (-71%)` | Exact match |
| `DFlash2` (`--spec-draft-n-max 7`) | `12.8 t/s` | `1.6 t/s` | `0.22× (-78%)` | Exact match |

**Why:**
1. **Low ARMv8.0 compute ridge point (`~6.8 Ops/Byte`):** Without `dotprod`/`i8mm`/NPU, single-token `Q4_K` decode (`3.56 Ops/Byte`) is already halfway to the compute ceiling — there is almost no spare matrix FLOP budget to verify multi-token trees "for free".
2. **Column-by-column verification below SGEMM threshold:** Batches of `4–8` tokens fall below OpenBLAS's SGEMM threshold (`n >= 32`), and `llama.cpp` uses `nrc == 1` on non-`i8mm` ARMv8.0, so verifying `n` drafted tokens re-streams the `1.02 GiB` model `n` times through `vec_dot` — **plus** the `197 MB` drafter on every step. On legacy ARMv8.0 CPUs, faster single-token NEON kernels beat speculative decoding outright.

---

## Repository Layout

```text
├── Makefile                        # make all | bench | sweep | bw | asm | plot
├── LICENSE                         # MIT
├── build.toml                      # Hugging Face Kernels (edition 6, cpp-cpu) manifest
├── flake.nix                       # Hermetic Nix flake for aarch64-linux PyTorch builds
├── .github/workflows/
│   └── build-kernel.yml            # Native ubuntu-24.04-arm CI build & HF Hub upload
├── bench/
│   ├── bw_bench.c                  # LPDDR4X streaming read bandwidth ceiling
│   └── q4k_bench.c                 # Bit-exact verifier + GiB/s + ASCII bars + results.csv
├── kernels/
│   ├── q4k_common.h                # Exact 144B block_q4_K & 292B block_q8_K + scalar fcvt
│   ├── q4k_scalar.c                # Plain C truth oracle
│   ├── q4k_ggml_ref.c              # Exact copy of upstream llama.cpp ARMv8.0 fallback
│   ├── q4k_neon_v1.c               # Custom v1: int16 smull/smlal2 + vpaddq_s16 + lane smlal
│   └── q4k_neon_v2.c               # Custom v2: ldp-fused 1-row winner + 2-row comparison
├── csrc/
│   └── q4k_gemv_cpu.cpp            # PyTorch CPU op wrapper (at::parallel_for)
├── torch-ext/
│   ├── torch_binding.{h,cpp}       # TORCH_LIBRARY_EXPAND registration
│   └── armv8_q4k/__init__.py       # Python entrypoint for kernels.get_kernel()
├── tools/
│   ├── hud.py                      # Live Exynos 9611 terminal HUD (MHz, load, RAM, W, °C)
│   └── plot_svg.py                 # Zero-dependency SVG progression & roofline generator
├── assets/
│   ├── progression.svg             # Generated from results.csv
│   └── roofline.svg                # Generated from results.csv
└── patch/
    └── llama.cpp-a73.patch         # Clean upstream-style patch for llama.cpp (Q4_K + Q6_K)
```

---

## Quick Start & Reproducing

```bash
# 1. Measure your board's LPDDR read bandwidth ceiling
make bw

# 2. Build & run the Q4_K kernel benchmark suite + regenerate SVG charts
make sweep && make plot

# 3. Inspect generated NEON disassembly for spills / instruction count
make asm

# 4. Watch live per-core clocks, load, Watts, and temperature in another pane
python3 tools/hud.py

# 5. Apply the patch to llama.cpp (baseline ARMv8.0-A build)
cd /path/to/llama.cpp
git apply /path/to/armv8-kernels/patch/llama.cpp-a73.patch
cmake --build build -j4 --target llama-bench llama-server
```

## License

[MIT](LICENSE)
