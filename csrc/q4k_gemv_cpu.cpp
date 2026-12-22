#include <torch/torch.h>
#include <ATen/Parallel.h>

#include "q4k_common.h"
/* kernel-builder CMake enables LANGUAGES CXX only; include C kernels directly */
#include "q4k_scalar.c"
#include "q4k_neon_v2.c"

void q4k_gemv_cpu(torch::Tensor &out,
                  const torch::Tensor &w_q4k,
                  const torch::Tensor &act_q8k) {
    TORCH_CHECK(w_q4k.device().is_cpu() && act_q8k.device().is_cpu(), "CPU tensors required");
    TORCH_CHECK(w_q4k.dtype() == torch::kUInt8 && act_q8k.dtype() == torch::kUInt8, "Packed uint8 blocks required");
    TORCH_CHECK(out.dtype() == torch::kFloat32 && out.is_contiguous(), "Contiguous float32 out required");
    TORCH_CHECK(w_q4k.dim() == 2 && w_q4k.size(1) % sizeof(block_q4_K) == 0, "w_q4k shape must be [M, nb*144]");

    const int64_t M  = w_q4k.size(0);
    const int64_t nb = w_q4k.size(1) / sizeof(block_q4_K);
    TORCH_CHECK(act_q8k.numel() == nb * (int64_t)sizeof(block_q8_K), "act_q8k size mismatch");
    TORCH_CHECK(out.numel() == M, "out size must equal M");

    const auto *W   = reinterpret_cast<const block_q4_K *>(w_q4k.data_ptr<uint8_t>());
    const auto *act = reinterpret_cast<const block_q8_K *>(act_q8k.data_ptr<uint8_t>());
    float *y        = out.data_ptr<float>();

    at::parallel_for(0, M, 32, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            y[r] = q4k_dot_neon_v2((int)nb, W + r * nb, act);
#else
            y[r] = q4k_dot_scalar((int)nb, W + r * nb, act);
#endif
        }
    });
}