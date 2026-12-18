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
RMSNorms as one Pallas kernel (``kernels/attn_res_mix.py``), on every bucket.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.inkling2_mini.kernels.attn_res_mix import (
    MessageGates,
    attn_res_mix,
)
from vllm_torchtpu.models.inkling2_mini.kernels.attn_res_mix import (
    supports as attn_res_mix_supports,
)

# Block sources the fused ops take (Mini's layers read at most 4 blocks);
# unused slots carry a dummy the kernel never reads.
_MAX_BLOCKS = 4
_MAX_MESSAGE_BLOCKS = 2
# Terms of a residual stream state the pending ops sum (h + a + out).
_MAX_PENDING = 3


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
    pending: bool = False,
) -> list[torch.Tensor]:
    """``rms_norm(gate(block_attn_res(blocks, sum(partial), queries)), w)``,
    one ``[T, H]`` per norm weight, in ``partial``'s dtype; rows past
    ``total`` are 0. ``row_part`` ``(p, n)`` gives only the rows of part
    ``p`` of ``n`` equal row parts, ``[T / n, H]``; a ``partial`` term may
    then hold just those rows, as long as the first block (or, with no
    blocks, the first ``partial`` term) holds all ``T``.

    ``partial`` (one or two tensors, summed in fp32) is the last source;
    output ``o`` takes mix ``o``, or mix 0 with one query. ``gates`` holds
    torch tensors here. With ``pending``, ``partial`` is instead the residual
    stream's pending terms (``h + a + out``, up to three): their sum is
    rounded as the residual add rounds it and returned after the outputs
    (attention inputs only).
    """
    num_outputs = len(norm_weights)
    if num_outputs not in (1, 3):
        raise ValueError(f"{num_outputs} outputs")
    pad = partial[0]
    sources = [*blocks, *[pad] * (_MAX_BLOCKS - len(blocks))]
    if pending:
        return _pending_layer_input(
            sources, len(blocks), partial, queries, norm_weights, total, eps, gates,
            row_part,
        )  # fmt: skip
    if len(blocks) > _MAX_BLOCKS or len(partial) not in (1, 2):
        raise ValueError(f"{len(blocks)} blocks, {len(partial)} partial terms")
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


def _pending_layer_input(
    sources: list[torch.Tensor],
    num_blocks: int,
    terms: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weights: Sequence[torch.Tensor],
    total: torch.Tensor,
    eps: float,
    gates: MessageGates | None,
    row_part: tuple[int, int],
) -> list[torch.Tensor]:
    """``fused_layer_input`` of a residual stream state given as its pending
    terms: the outputs, then the state."""
    if num_blocks > _MAX_BLOCKS or not 1 <= len(terms) <= _MAX_PENDING:
        raise ValueError(f"{num_blocks} blocks, {len(terms)} pending terms")
    sources = [*sources, *terms, *[terms[-1]] * (_MAX_PENDING - len(terms))]
    static = (num_blocks, len(terms), eps)
    args = (*sources, queries, *norm_weights, total)
    if gates is None:
        op = _norm1_pending_op if len(norm_weights) == 1 else _norm3_pending_op
        return list(op(*args, *static, *row_part))
    if len(norm_weights) != 3 or len(gates.blocks) > _MAX_MESSAGE_BLOCKS:
        raise ValueError("Pending terms take a three-output gated input.")
    messages = [
        *gates.blocks,
        *[gates.last] * (_MAX_MESSAGE_BLOCKS - len(gates.blocks)),
        gates.last,
    ]
    return list(
        _gated3_pending_op(
            *args, *messages, gates.queries, *gates.down, *gates.forget_gain,
            *static, len(gates.blocks), gates.query_offset, *row_part,
        )
    )  # fmt: skip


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
    pending: bool = False,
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
        pending=pending,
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


def _norm1_pending(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    p2: jax.Array,
    queries: jax.Array,
    w0: jax.Array,
    total: jax.Array,
    num_blocks: int,
    num_partial: int,
    eps: float,
    part: int,
    num_parts: int,
) -> tuple[jax.Array, jax.Array]:
    out, state = _mix(
        (b0, b1, b2, b3, p0, p1, p2),
        queries,
        (w0,),
        total,
        num_blocks,
        num_partial,
        eps,
        row_part=(part, num_parts),
        pending=True,
    )
    return out, state


def _norm3_pending(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    p2: jax.Array,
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    q, k, v, state = _mix(
        (b0, b1, b2, b3, p0, p1, p2),
        queries,
        (w0, w1, w2),
        total,
        num_blocks,
        num_partial,
        eps,
        row_part=(part, num_parts),
        pending=True,
    )
    return q, k, v, state


def _gated3_pending(
    b0: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    b3: jax.Array,
    p0: jax.Array,
    p1: jax.Array,
    p2: jax.Array,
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    q, k, v, state = _mix(
        (b0, b1, b2, b3, p0, p1, p2),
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
        pending=True,
    )
    return q, k, v, state


# The jax functions stay importable (tests run them on the host).
_norm1_op = pallas.jax_op("pallas::inkling2_mini_attn_res_norm1", _norm1)
_norm3_op = pallas.jax_op("pallas::inkling2_mini_attn_res_norm3", _norm3)
_gated1_op = pallas.jax_op("pallas::inkling2_mini_attn_res_gated1", _gated1)
_gated3_op = pallas.jax_op("pallas::inkling2_mini_attn_res_gated3", _gated3)
_norm1_pending_op = pallas.jax_op(
    "pallas::inkling2_mini_attn_res_norm1_pending", _norm1_pending
)
_norm3_pending_op = pallas.jax_op(
    "pallas::inkling2_mini_attn_res_norm3_pending", _norm3_pending
)
_gated3_pending_op = pallas.jax_op(
    "pallas::inkling2_mini_attn_res_gated3_pending", _gated3_pending
)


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
# The pending ops return the summed state after the outputs.
_norm1_pending_op.register_fake(
    lambda *a: tuple(_fake_out(a[0], *a[-2:]) for _ in range(2))
)
_norm3_pending_op.register_fake(
    lambda *a: tuple(_fake_out(a[0], *a[-2:]) for _ in range(4))
)
_gated3_pending_op.register_fake(
    lambda *a: tuple(_fake_out(a[0], *a[-2:]) for _ in range(4))
)
