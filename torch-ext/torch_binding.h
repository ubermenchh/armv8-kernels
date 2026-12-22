#pragma once
#include <torch/torch.h>

void q4k_gemv_cpu(torch::Tensor &out,
                  const torch::Tensor &w_q4k,
                  const torch::Tensor &act_q8k);