#include <torch/library.h>
#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    ops.def("q4k_gemv(Tensor! out, Tensor w_q4k, Tensor act_q8k) -> ()");
    ops.impl("q4k_gemv", torch::kCPU, &q4k_gemv_cpu);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)