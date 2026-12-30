# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for per-row softmax statistics (``kernels/softmax_stats.py``)."""

import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.softmax_stats import is_supported
from vllm_torchtpu.kernels.softmax_stats import softmax_stats as _softmax_stats_jax

# Registered at import: the sampler calls it inside a compiled region.
_op = pallas.jax_op("pallas::softmax_stats", _softmax_stats_jax)
_op.register_fake(
    lambda logits, temperatures, tokens: tuple(
        torch.empty_like(temperatures) for _ in range(3)
    )
)


def token_logprobs(
    logits: torch.Tensor, temperatures: torch.Tensor, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of [rows, vocab] ``logits`` / [rows] f32 ``temperatures`` (> 0):
    its logsumexp, and the log probability of its int32 token."""
    if (
        logits.device.type == "tpu"
        and logits.dtype == torch.bfloat16
        and is_supported(tuple(logits.shape))
    ):
        top, total, z = _op(logits, temperatures, tokens)
    else:
        rows = logits.to(torch.float32)
        top = rows.amax(dim=1)
        scaled = (rows - top.unsqueeze(1)) / temperatures.unsqueeze(1)
        total = torch.exp(scaled).sum(dim=1)
        z = rows.gather(1, tokens.to(torch.int64).unsqueeze(1)).squeeze(1)
    lse = top / temperatures + torch.log(total)
    return lse, z / temperatures - lse
