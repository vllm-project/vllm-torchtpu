# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gumbel-max sampling of one token per row, shared by the runner's samplers."""

import torch

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p

SAMPLING_EPS = 1e-5


def apply_temperature(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    return logits / safe_temperatures


def gumbel_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """[num_rows, 1] token ids: argmax of the temperature-scaled, top-k/top-p
    masked logits plus Gumbel noise from `u`; rows with temperature 0 take the
    argmax of the raw logits."""
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = apply_temperature(logits, temperatures)
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p)
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)
