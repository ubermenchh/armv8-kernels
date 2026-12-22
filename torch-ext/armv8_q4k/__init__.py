import torch
from ._ops import ops


def q4k_gemv(w_q4k: torch.Tensor, act_q8k: torch.Tensor) -> torch.Tensor:
    out = torch.empty((w_q4k.shape[0],), dtype=torch.float32, device="cpu")
    ops.q4k_gemv(out, w_q4k.contiguous(), act_q8k.contiguous())
    return out