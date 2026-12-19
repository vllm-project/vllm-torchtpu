# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Torch entry of the decode q / relative-state / sink projection kernel
(``kernels/q_rel_sink.py``) and the weights it reads."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.inkling2_mini.kernels import q_rel_sink as kernel

# Projections of at most this many rows (the decode buckets) run the kernel.
KERNEL_MAX_ROWS = 32
# The kernel holds the whole stacked weight in one VMEM block: 4.7 MB at TP16,
# 8.3 MB at TP8; wider stacks (TP1, TP2) take the XLA projection.
KERNEL_MAX_WEIGHT_BYTES = 16 * 1024 * 1024

stacked_columns = kernel.stacked_columns


def kernel_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the projection of ``x`` with the stacked ``weight`` runs the
    kernel; decided from static shapes, so every rank decides alike."""
    rows, hidden = x.shape
    return (
        x.device.type == "tpu"
        and shape_variants.can_branch_on_token_count()
        and rows <= KERNEL_MAX_ROWS
        and weight.numel() * weight.element_size() <= KERNEL_MAX_WEIGHT_BYTES
        and kernel.supports(rows, hidden)
    )


def q_rel_sink(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    tau: torch.Tensor | None,
    *,
    num_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 q ``[T, 1, H * D]`` and ``rel | sink`` ``[T, 1, H * (R + 1)]`` of
    ``x`` (``kernels/q_rel_sink.py``); ``scale`` is ``[width]`` (kept flat: a
    ``[1, width]`` buffer is re-laid out by a program of its own on every
    step), ``tau`` is ``[T]``."""
    taus = []
    if tau is not None:
        # The op's fake does not tie tau's length to x's rows; without this the
        # trace keeps the positions' length as a symbol of its own, an input
        # the traces of the larger buckets (whose broadcast ties the two) do
        # not take (compilation/shape_variants.py hands buckets between them).
        torch._check(tau.shape[0] == x.shape[0])
        taus = [tau[None]]
    return _q_rel_sink_op(
        x, weight, scale, taus, num_heads, head_dim, d_rel, qk_clip, rel_clip
    )


@pallas.jax_op("pallas::inkling2_mini_q_rel_sink")
def _q_rel_sink_op(
    x: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    taus: Sequence[jax.Array],
    num_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
) -> tuple[jax.Array, jax.Array]:
    return kernel.q_rel_sink(
        x,
        weight,
        scale.reshape(1, -1),
        *taus,
        num_heads=num_heads,
        head_dim=head_dim,
        d_rel=d_rel,
        qk_clip=qk_clip,
        rel_clip=rel_clip,
    )


@_q_rel_sink_op.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    taus: Sequence[torch.Tensor],
    num_heads: int,
    head_dim: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        x.new_empty((rows, 1, num_heads * head_dim), dtype=torch.float32),
        x.new_empty((rows, 1, num_heads * (d_rel + 1)), dtype=torch.float32),
    )
