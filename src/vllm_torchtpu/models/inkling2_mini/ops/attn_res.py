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
"""Inkling2 block attention residual.

Each query mixes the unweighted-RMS-normalized sources (the block states and
the partial block) with softmax weights of ``query . normed / sqrt(hidden)``
over the sources, in fp32. ``block_attn_res`` is plain torch, traced into the
model graph; ``attn_res_norm_kernel`` runs a mix and the RMSNorm after it as
one Pallas kernel (``kernels/attn_res_norm.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.inkling2_mini.kernels import attn_res_norm


def block_attn_res(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Returns one fp32 ``[T, hidden]`` mix per query.

    Args:
      blocks: block states, each ``[T, hidden]``.
      partial: ``[T, hidden]`` partial block, the last source.
      queries: ``[num_queries, hidden]`` raw checkpoint queries (not pre-scaled).
      eps: RMSNorm epsilon.
    """
    hidden = partial.shape[-1]
    queries = queries.float().reshape(-1, hidden)
    # Per source: the normalized values stay implicit as source * inv_rms, so
    # no [T, sources, hidden] stack is materialized.
    sources = [s.float() for s in (*blocks, partial)]
    inv_rms = [torch.rsqrt(s.square().mean(-1, keepdim=True) + eps) for s in sources]
    logits = torch.stack(
        [
            (s.unsqueeze(1) * queries).sum(-1) * (r * hidden**-0.5)
            for s, r in zip(sources, inv_rms, strict=True)
        ],
        dim=-1,
    )  # [T, num_queries, sources]
    # Softmax weight times the source's inverse RMS, per [T, query, source].
    weights = logits.softmax(dim=-1) * torch.stack(inv_rms, dim=-1)
    out = weights[..., :1] * sources[0].unsqueeze(1)
    for i in range(1, len(sources)):
        out = out + weights[..., i : i + 1] * sources[i].unsqueeze(1)
    return tuple(out.unbind(1))


def kernel_applies(x: torch.Tensor) -> bool:
    """Whether a mix whose sources are shaped like ``x`` runs the kernel;
    decided from the static shape, so every rank decides alike."""
    rows, hidden = x.shape
    return (
        x.device.type == "tpu"
        and shape_variants.can_branch_on_token_count()
        and attn_res_norm.supports(rows, hidden)
    )


def attn_res_norm_kernel(
    blocks: Sequence[torch.Tensor],
    last: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    eps: float,
    block_inv_rms: Sequence[torch.Tensor] = (),
    last_inv_rms: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``rms_norm(block_attn_res(blocks, sum(last), queries), w)`` per norm
    weight, in ``last[0]``'s dtype; ``last`` (one or two tensors) is summed in
    fp32 into the last source, and output ``o`` normalizes mix ``o`` (mix 0
    with one query). ``block_inv_rms`` holds the inverse RMS of the leading
    blocks as earlier calls returned them; also returns those of the other
    blocks, then the last source's if ``last_inv_rms``
    (``kernels/attn_res_norm.py``)."""
    outs = _attn_res_norm_op(
        list(blocks),
        list(last),
        queries,
        list(norm_weights),
        eps,
        list(block_inv_rms),
        last_inv_rms,
    )
    return outs[: len(norm_weights)], outs[len(norm_weights) :]


@pallas.jax_op("pallas::inkling2_mini_attn_res_norm")
def _attn_res_norm_op(
    blocks: Sequence[jax.Array],
    last: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    eps: float,
    block_inv_rms: Sequence[jax.Array],
    last_inv_rms: bool,
) -> list[jax.Array]:
    outs, inv_rms = attn_res_norm.attn_res_norm(
        blocks,
        last,
        queries,
        norm_weights,
        eps=eps,
        block_inv_rms=block_inv_rms,
        last_inv_rms=last_inv_rms,
    )
    return [*outs, *inv_rms]


@_attn_res_norm_op.register_fake
def _(
    blocks: Sequence[torch.Tensor],
    last: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    eps: float,
    block_inv_rms: Sequence[torch.Tensor],
    last_inv_rms: bool,
) -> list[torch.Tensor]:
    rows = last[0].shape[0]
    num_returned = len(blocks) - len(block_inv_rms) + last_inv_rms
    return [torch.empty_like(last[0]) for _ in norm_weights] + [
        last[0].new_empty((rows, attn_res_norm.INV_RMS_LANES), dtype=torch.float32)
        for _ in range(num_returned)
    ]


def prefix_applies(x: torch.Tensor) -> bool:
    """Whether a mix whose sources are shaped like ``x`` may run as
    ``attn_res_prefix_kernel`` and ``attn_res_norm_prefixed_kernel``: the
    row-tile grid's sizes; decided from the static shape."""
    return kernel_applies(x) and x.shape[0] > attn_res_norm.WHOLE_MAX_ROWS


def attn_res_prefix_kernel(
    blocks: Sequence[torch.Tensor],
    queries: Sequence[torch.Tensor],
    eps: float,
    block_inv_rms: Sequence[torch.Tensor] = (),
) -> tuple[tuple[list[torch.Tensor], list[torch.Tensor]], list[torch.Tensor]]:
    """The blocks' part of the mix of each query of ``queries`` (fp32 ``[n,
    hidden]`` each), for ``attn_res_norm_prefixed_kernel``: per query its fp32
    mix of the blocks and the log-sum-exp of their logits; and the inverse RMS
    of ``blocks[len(block_inv_rms):]`` (``kernels/attn_res_norm.py``)."""
    num_queries = sum(q.shape[0] for q in queries)
    outs = _attn_res_prefix_op(list(blocks), list(queries), eps, list(block_inv_rms))
    mixes, lses = outs[:num_queries], outs[num_queries : 2 * num_queries]
    return (mixes, lses), outs[2 * num_queries :]


def attn_res_norm_prefixed_kernel(
    prefix: tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]],
    last: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    eps: float,
    last_inv_rms: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``attn_res_norm_kernel`` of the blocks mixed into ``prefix``
    (``attn_res_prefix_kernel``'s, for these ``queries``) and ``last``."""
    mixes, lses = prefix
    outs = _attn_res_norm_prefixed_op(
        list(mixes),
        list(lses),
        list(last),
        queries,
        list(norm_weights),
        eps,
        last_inv_rms,
    )
    return outs[: len(norm_weights)], outs[len(norm_weights) :]


@pallas.jax_op("pallas::inkling2_mini_attn_res_prefix")
def _attn_res_prefix_op(
    blocks: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    eps: float,
    block_inv_rms: Sequence[jax.Array],
) -> list[jax.Array]:
    mixes, lses, inv_rms = attn_res_norm.attn_res_prefix(
        blocks, queries, eps=eps, block_inv_rms=block_inv_rms
    )
    return [*mixes, *lses, *inv_rms]


@_attn_res_prefix_op.register_fake
def _(
    blocks: Sequence[torch.Tensor],
    queries: Sequence[torch.Tensor],
    eps: float,
    block_inv_rms: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    rows = blocks[0].shape[0]
    num_queries = sum(q.shape[0] for q in queries)
    num_lanes = num_queries + len(blocks) - len(block_inv_rms)
    lanes = attn_res_norm.INV_RMS_LANES
    return [
        blocks[0].new_empty(blocks[0].shape, dtype=torch.float32)
        for _ in range(num_queries)
    ] + [
        blocks[0].new_empty((rows, lanes), dtype=torch.float32)
        for _ in range(num_lanes)
    ]


@pallas.jax_op("pallas::inkling2_mini_attn_res_norm_prefixed")
def _attn_res_norm_prefixed_op(
    mixes: Sequence[jax.Array],
    lses: Sequence[jax.Array],
    last: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    eps: float,
    last_inv_rms: bool,
) -> list[jax.Array]:
    outs, inv_rms = attn_res_norm.attn_res_norm_prefixed(
        (mixes, lses), last, queries, norm_weights, eps=eps, last_inv_rms=last_inv_rms
    )
    return [*outs, *inv_rms]


@_attn_res_norm_prefixed_op.register_fake
def _(
    mixes: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    last: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    eps: float,
    last_inv_rms: bool,
) -> list[torch.Tensor]:
    rows = last[0].shape[0]
    return [torch.empty_like(last[0]) for _ in norm_weights] + [
        last[0].new_empty((rows, attn_res_norm.INV_RMS_LANES), dtype=torch.float32)
        for _ in range(last_inv_rms)
    ]
