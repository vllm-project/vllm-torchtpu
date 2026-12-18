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
model graph; ``fused_layer_input`` runs a layer input's mix, message gates and
RMSNorms as one Pallas kernel (``kernels/attn_res_mix.py``): message-gated
inputs on every bucket, ungated ones on the large buckets.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.models.inkling2_mini.kernels.attn_res_mix import (
    MessageGates,
    attn_res_mix,
)
from vllm_torchtpu.models.inkling2_mini.kernels.attn_res_mix import (
    supports as attn_res_mix_supports,
)

# Ungated layer inputs of at least this many tokens run the fused kernel. On
# the decode buckets (16, 32 tokens) a call's fixed cost exceeds the few XLA
# fusions of an ungated input; a gated input (four messages, three gates and
# their projections) is cheaper fused at every size.
FUSED_MIN_TOKENS = 64
# Block sources the fused ops take (Mini's layers read at most 4 blocks);
# unused slots carry a dummy the kernel never reads.
_MAX_BLOCKS = 4
_MAX_MESSAGE_BLOCKS = 2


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


def supports(hidden: int, max_blocks: int, max_message_blocks: int) -> bool:
    """Whether the fused ops take a model's layer inputs."""
    return (
        attn_res_mix_supports(hidden)
        and max_blocks <= _MAX_BLOCKS
        and max_message_blocks <= _MAX_MESSAGE_BLOCKS
    )


def use_fused(num_tokens: int | torch.SymInt) -> bool:
    """Whether an ungated layer input of ``num_tokens`` (padded) runs the
    fused kernel; message-gated ones always do."""
    return shape_variants.can_branch_on_token_count() and num_tokens >= FUSED_MIN_TOKENS


def real_tokens(
    query_start_loc: torch.Tensor | None,
    request_distribution: torch.Tensor | None,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """int32 ``[1]``: the step's real tokens (all of them without metadata,
    e.g. in the profile run)."""
    if query_start_loc is None or request_distribution is None:
        return torch.full((1,), num_tokens, dtype=torch.int32, device=device)
    num_seqs = query_start_loc.shape[0] - 1
    # A gather, not an index: Dynamo cannot specialize on the active count.
    active = request_distribution[2:3].clamp(0, num_seqs).long()
    total = query_start_loc.gather(0, active)
    return torch.minimum(total, torch.full_like(total, num_tokens)).to(torch.int32)


def fused_layer_input(
    blocks: Sequence[torch.Tensor],
    partial: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    total: torch.Tensor,
    eps: float,
    gates: MessageGates | None = None,
    row_part: tuple[int, int] = (0, 1),
) -> list[torch.Tensor]:
    """``rms_norm(gate(block_attn_res(blocks, sum(partial), queries)), w)``,
    one ``[T, H]`` per norm weight, in ``partial``'s dtype; rows past
    ``total`` are 0. ``row_part`` ``(p, n)`` gives only the rows of part
    ``p`` of ``n`` equal row parts, ``[T / n, H]``; a ``partial`` term may
    then hold just those rows, as long as the first block (or, with no
    blocks, the first ``partial`` term) holds all ``T``.

    ``partial`` (one or two tensors, summed in fp32) is the last source;
    output ``o`` takes mix ``o``, or mix 0 with one query. ``gates`` holds
    torch tensors here.
    """
    if len(blocks) > _MAX_BLOCKS or len(partial) not in (1, 2):
        raise ValueError(f"{len(blocks)} blocks, {len(partial)} partial terms")
    num_outputs = len(norm_weights)
    if num_outputs not in (1, 3):
        raise ValueError(f"{num_outputs} outputs")
    pad = partial[0]
    sources = [*blocks, *[pad] * (_MAX_BLOCKS - len(blocks))]
    sources += [partial[0], partial[-1]]
    static = (len(blocks), len(partial), eps)
    if gates is None:
        if num_outputs == 1:
            return [
                _norm1_op(*sources, queries, *norm_weights, total, *static, *row_part)
            ]
        return list(
            _norm3_op(*sources, queries, *norm_weights, total, *static, *row_part)
        )
    if len(gates.blocks) > _MAX_MESSAGE_BLOCKS:
        raise ValueError(f"{len(gates.blocks)} message blocks")
    messages = [
        *gates.blocks,
        *[gates.last] * (_MAX_MESSAGE_BLOCKS - len(gates.blocks)),
        gates.last,
    ]
    weights = [*gates.down, *gates.forget_gain]
    static += (len(gates.blocks), gates.query_offset)
    args = (*sources, queries, *norm_weights, total, *messages, gates.queries)
    if num_outputs == 1:
        return [_gated1_op(*args, *weights, *static, *row_part)]
    return list(_gated3_op(*args, *weights, *static, *row_part))


def _mix(
    sources: Sequence[jax.Array],
    queries: jax.Array,
    norm_weights: Sequence[jax.Array],
    total: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    messages: Sequence[jax.Array] = (),
    message_queries: jax.Array | None = None,
    gate_weights: Sequence[jax.Array] = (),
    num_message_blocks: int = 0,
    query_offset: int = 0,
    row_part: tuple[int, int] = (0, 1),
) -> list[jax.Array]:
    gates = None
    if message_queries is not None:
        num_gates = len(gate_weights) // 2
        gates = MessageGates(
            blocks=messages[:num_message_blocks],
            last=messages[-1],
            queries=message_queries,
            query_offset=query_offset,
            down=gate_weights[:num_gates],
            forget_gain=gate_weights[num_gates:],
        )
    partial = sources[_MAX_BLOCKS : _MAX_BLOCKS + num_partial]
    return attn_res_mix(
        sources[:num_blocks],
        partial,
        queries,
        norm_weights,
        total,
        eps=eps,
        gates=gates,
        row_part=row_part,
    )


def _norm1(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    queries: jax.Array,
    w0: jax.Array,
    total: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    part: int,
    num_parts: int,
) -> jax.Array:
    (out,) = _mix(
        (b0, b1, b2, b3, p0, p1),
        queries,
        (w0,),
        total,
        num_blocks,
        num_partial,
        eps,
        row_part=(part, num_parts),
    )
    return out


def _norm3(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    queries: jax.Array,
    w0: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    total: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    part: int,
    num_parts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return tuple(
        _mix(
            (b0, b1, b2, b3, p0, p1),
            queries,
            (w0, w1, w2),
            total,
            num_blocks,
            num_partial,
            eps,
            row_part=(part, num_parts),
        )
    )


def _gated1(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    queries: jax.Array,
    w0: jax.Array,
    total: jax.Array,
    mb0: jax.Array,
    mb1: jax.Array,
    m_last: jax.Array,
    message_queries: jax.Array,
    down0: jax.Array,
    forget_gain0: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    num_message_blocks: int,
    query_offset: int,
    part: int,
    num_parts: int,
) -> jax.Array:
    (out,) = _mix(
        (b0, b1, b2, b3, p0, p1),
        queries,
        (w0,),
        total,
        num_blocks,
        num_partial,
        eps,
        (mb0, mb1, m_last),
        message_queries,
        (down0, forget_gain0),
        num_message_blocks,
        query_offset,
        row_part=(part, num_parts),
    )
    return out


def _gated3(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    queries: jax.Array,
    w0: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    total: jax.Array,
    mb0: jax.Array,
    mb1: jax.Array,
    m_last: jax.Array,
    message_queries: jax.Array,
    down0: jax.Array,
    down1: jax.Array,
    down2: jax.Array,
    forget_gain0: jax.Array,
    forget_gain1: jax.Array,
    forget_gain2: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    num_message_blocks: int,
    query_offset: int,
    part: int,
    num_parts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return tuple(
        _mix(
            (b0, b1, b2, b3, p0, p1),
            queries,
            (w0, w1, w2),
            total,
            num_blocks,
            num_partial,
            eps,
            (mb0, mb1, m_last),
            message_queries,
            (down0, down1, down2, forget_gain0, forget_gain1, forget_gain2),
            num_message_blocks,
            query_offset,
            row_part=(part, num_parts),
        )
    )


# The jax functions stay importable (tests run them on the host).
_norm1_op = pallas.jax_op("pallas::inkling2_mini_attn_res_norm1", _norm1)
_norm3_op = pallas.jax_op("pallas::inkling2_mini_attn_res_norm3", _norm3)
_gated1_op = pallas.jax_op("pallas::inkling2_mini_attn_res_gated1", _gated1)
_gated3_op = pallas.jax_op("pallas::inkling2_mini_attn_res_gated3", _gated3)


def _fake_out(b0: torch.Tensor, part: int, num_parts: int) -> torch.Tensor:
    assert isinstance(num_parts, int) and 0 <= part < num_parts, (part, num_parts)
    # Sized as torch.chunk sizes the part (equal on the steps the kernel
    # takes), so traced row parts of a step add up to its token count.
    rows = b0.chunk(num_parts)[part]
    return rows.new_empty(rows.shape)


# The first source holds the step's every row (``fused_layer_input``); the
# ops end in the row part (part, num_parts).
_norm1_op.register_fake(lambda *a: _fake_out(a[0], *a[-2:]))
_norm3_op.register_fake(lambda *a: tuple(_fake_out(a[0], *a[-2:]) for _ in range(3)))
_gated1_op.register_fake(lambda *a: _fake_out(a[0], *a[-2:]))
_gated3_op.register_fake(lambda *a: tuple(_fake_out(a[0], *a[-2:]) for _ in range(3)))
