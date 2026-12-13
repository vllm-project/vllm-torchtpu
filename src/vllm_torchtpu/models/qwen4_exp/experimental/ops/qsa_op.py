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

# Provenance: copied from src/vllm_torchtpu/layers/adapter/custom_ops/qsa_op.py
#   at 7e63451d8625852becf8159b6eb295f3d539b300.
#   Owned by models/qwen4_exp from this copy on.
"""Torch custom-op boundaries for sparse attention and its native pool."""

import functools
import sys
from collections.abc import Callable

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch_tpu._internal import pallas

from .. import envs
from ..kernels.pooled_qsa import (
    pooled_qsa_rows_step,
    pooled_qsa_select_step,
    pooled_qsa_shard_attend_rows_step,
    pooled_qsa_shard_attend_step,
    pooled_qsa_shard_merge,
    pooled_qsa_shard_pages_step,
    pooled_qsa_shard_select_rows_step,
    pooled_qsa_shard_select_step,
    pooled_qsa_shared_main_kv_step,
    pooled_qsa_shared_rows_step,
    pooled_qsa_shared_step,
    pooled_qsa_step,
    pooled_qsa_token_select_step,
    token_shard_unpermute,
)
from ..kernels.qsa_rpa import qsa_step
from . import qsa_dcp_decode

try:
    from vllm_torchtpu.compilation import shape_variants as _shape_variants
except Exception:  # pragma: no cover - standalone CPU tests without vllm
    _shape_variants = None

# Main-KV DCP variants, set by the model plan through `configure` before the
# first op is built (the defaults are the small-batch / non-c48 choices).
_OPTIONS = {
    # Exchange only each rank's heads of the pair's partials (all-to-all).
    "QSA_DCP_HEAD_EXCHANGE": False,
    # The DCP combine slices the gate half of q/gate itself.
    "QSA_DCP_GATE_IN_COMBINE": False,
    # Gather only the q halves of the pair's q/gate for DCP prefill.
    "QSA_DCP_Q_GATHER": False,
    # Rank-major [pair, T, C] q/gate gather for steps that join the heads.
    "QSA_DCP_QGATE_PAIR_MAJOR": False,
    # Split the token-sharded compressed-DCP merge over the ranks.
    "QSA_DCP_SHARD_MERGE": False,
}


def configure(**options) -> None:
    """Set `_OPTIONS` entries; unknown keys raise."""
    unknown = set(options) - set(_OPTIONS)
    if unknown:
        raise KeyError(f"unknown qsa_op options: {sorted(unknown)}")
    _OPTIONS.update(options)


@functools.cache
def build_qsa_op() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    op = pallas.jax_op(
        "qwen4_exp::qsa",
        qsa_step,
        donate_argnums=(10, 11, 12, 13),
    )

    @op.register_fake
    def fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        packed_kv,
        compressed,
        ring,
        tags,
        starts,
        context,
        slots,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
    ):
        return (
            *(torch.empty_like(x) for x in (packed_kv, compressed, ring, tags)),
            qgate.new_empty((qgate.shape[0], qgate.shape[1] // 2)),
            positions.new_empty((qgate.shape[0], token_topk + compress_ratio - 1)),
        )

    def run(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        packed_kv,
        compressed,
        ring,
        tags,
        starts,
        context,
        slots,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
    ):
        planes = torch.stack((tags.to(torch.int32), (tags >> 32).to(torch.int32)), -1)
        packed, c, r, p, output, selected = op(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions.to(torch.int32),
            trig,
            packed_kv,
            compressed,
            ring,
            planes,
            starts.to(torch.int32),
            context.to(torch.int32),
            slots.to(torch.int32),
            main_table.to(torch.int32),
            compressed_table.to(torch.int32),
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            k_scale,
            v_scale,
        )
        for owner, updated in zip((packed_kv, compressed, ring), (packed, c, r)):
            owner.copy_(updated)
        tags.copy_(
            (p[..., 1].to(torch.int64) << 32) | (p[..., 0].to(torch.int64) & 0xFFFFFFFF)
        )
        return output, selected

    return run


@functools.cache
def build_pooled_qsa_op():
    op = pallas.jax_op("qwen4_exp::pooled_qsa", pooled_qsa_step, donate_argnums=(10,))

    @op.register_fake
    def fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        return (
            torch.empty_like(pool),
            qgate.new_empty((qgate.shape[0], qgate.shape[-1] // 2)),
            positions.new_empty(
                (qgate.shape[0], token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    def run(*args, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        updated, output, blocks = op(*args, **kwargs)
        args[10].copy_(updated)
        return output, blocks

    return run


@functools.cache
def build_pooled_qsa_nocond_op() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``build_pooled_qsa_op`` for ``VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND``:
    ``indexer_group_base`` is a static argument so each QSA layer gets its own
    scheduling-group range."""
    from ..kernels.pooled_qsa import pooled_qsa_nocond_step

    op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_nocond", pooled_qsa_nocond_step, donate_argnums=(10,)
    )

    @op.register_fake
    def fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        indexer_group_base=0,
    ):
        return (
            torch.empty_like(pool),
            qgate.new_empty((qgate.shape[0], qgate.shape[-1] // 2)),
            positions.new_empty(
                (qgate.shape[0], token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    def run(*args, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        updated, output, blocks = op(*args, **kwargs)
        args[10].copy_(updated)
        return output, blocks

    return run


@functools.cache
def build_pooled_qsa_select_op() -> Callable[..., tuple[torch.Tensor, ...]]:
    """``build_pooled_qsa_op`` up to the indexer, for an attention computed in the
    Qwen3.8 segment megakernel: returns ``(q, gate, pages, kv_lens)``."""
    op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_select", pooled_qsa_select_step, donate_argnums=(10,)
    )

    @op.register_fake
    def fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens, dim = qgate.shape[0], nq.shape[-1]
        heads = qgate.shape[-1] // 2 // dim
        budget = token_topk // compress_ratio
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, dim), dtype=torch.bfloat16),
            qgate.new_empty((tokens, heads, dim), dtype=torch.bfloat16),
            positions.new_empty((tokens, budget + 1), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
        )

    def run(*args, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        updated, q, gate, pages, kv_lens = op(*args, **kwargs)
        args[10].copy_(updated)
        return q, gate, pages, kv_lens

    return run


@functools.cache
def build_pooled_qsa_rows_op() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``build_pooled_qsa_op`` attending only the trailing ``rows`` operand."""
    op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_rows", pooled_qsa_rows_step, donate_argnums=(10,)
    )

    @op.register_fake
    def fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        rows,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        return (
            torch.empty_like(pool),
            qgate.new_empty((rows.shape[0], qgate.shape[-1] // 2)),
            positions.new_empty(
                (rows.shape[0], token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    def run(*args, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15, 16):
            args[index] = args[index].to(torch.int32)
        updated, output, blocks = op(*args, **kwargs)
        args[10].copy_(updated)
        return output, blocks

    return run


@functools.cache
def build_pooled_qsa_shared_op(
    with_rows: bool, main_kv_only: bool = False, index_state: bool = True
):
    """``build_pooled_qsa_op`` (``with_rows``: ``build_pooled_qsa_rows_op``)
    taking a trailing ``shared`` operand: another layer's ``selected`` for
    the attended rows, used in place of this layer's indexer selection.
    ``main_kv_only`` (all-token only): ``pooled_qsa_shared_main_kv_step``.
    ``index_state=False`` (``VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE``): ``_noidx``
    op writing main K/V only."""
    assert not (with_rows and main_kv_only)
    if not index_state:
        assert not main_kv_only
        from ..kernels.pooled_qsa import (
            pooled_qsa_shared_noidx_step,
            pooled_qsa_shared_rows_noidx_step,
        )

        suffix = "_rows_noidx" if with_rows else "_noidx"
        step = (
            pooled_qsa_shared_rows_noidx_step
            if with_rows
            else pooled_qsa_shared_noidx_step
        )
    elif with_rows:
        suffix, step = "_rows", pooled_qsa_shared_rows_step
    elif main_kv_only:
        suffix, step = "_main_kv_only", pooled_qsa_shared_main_kv_step
    else:
        suffix, step = "", pooled_qsa_shared_step
    op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared{suffix}", step, donate_argnums=(10,)
    )

    def shapes(qgate, positions, pool, shared, compress_ratio, token_topk):
        rows = shared.shape[0]
        return (
            torch.empty_like(pool),
            qgate.new_empty((rows, qgate.shape[-1] // 2)),
            positions.new_empty(
                (rows, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    if with_rows:

        @op.register_fake
        def fake_rows(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            rows,
            shared,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            k_scale=1.0,
            v_scale=1.0,
            compressed_slot=0,
            main_slot=-1,
            max_query_len=1,
            indexer_writes=True,
        ):
            return shapes(qgate, positions, pool, shared, compress_ratio, token_topk)

    elif main_kv_only:

        @op.register_fake
        def fake_main_kv_only(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            shared,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            k_scale=1.0,
            v_scale=1.0,
            compressed_slot=0,
            main_slot=-1,
            max_query_len=1,
        ):
            return shapes(qgate, positions, pool, shared, compress_ratio, token_topk)

    else:

        @op.register_fake
        def fake(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            shared,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            k_scale=1.0,
            v_scale=1.0,
            compressed_slot=0,
            main_slot=-1,
            max_query_len=1,
            indexer_writes=True,
        ):
            return shapes(qgate, positions, pool, shared, compress_ratio, token_topk)

    ints = (8, 11, 12, 13, 14, 15, 16, 17) if with_rows else (8, 11, 12, 13, 14, 15, 16)

    def run(*args, **kwargs):
        args = list(args)
        for index in ints:
            args[index] = args[index].to(torch.int32)
        updated, output, blocks = op(*args, **kwargs)
        args[10].copy_(updated)
        return output, blocks

    return run


def _qgate_dims(qgate: torch.Tensor) -> tuple[int, int]:
    """(tokens, joined width) of a ``_pair_qgate`` result."""
    if qgate.dim() == 4:  # rank-major q heads only (VLLM_TPU_QSA_DCP_Q_GATHER)
        return qgate.shape[1], qgate.shape[0] * qgate.shape[2] * qgate.shape[3] * 2
    if qgate.dim() == 3:
        return qgate.shape[1], qgate.shape[0] * qgate.shape[2]
    return qgate.shape[0], qgate.shape[1]


def _all_gather_ranks(x: torch.Tensor, group) -> torch.Tensor:
    """``[...]`` on every rank -> ``[ranks, ...]`` in rank order."""
    return group.all_gather(x.unsqueeze(0).contiguous(), dim=0)


def _all_to_all(x: torch.Tensor, group) -> torch.Tensor:
    """Block ``d`` of the leading axis goes to rank ``d``; block ``r`` of the
    result came from rank ``r``."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


@functools.cache
def _shard_ops(with_rows: bool):
    suffix = "_rows" if with_rows else ""
    select = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shard_select{suffix}",
        (
            pooled_qsa_shard_select_rows_step
            if with_rows
            else pooled_qsa_shard_select_step
        ),
        donate_argnums=(10,),
    )
    attend = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shard_attend{suffix}",
        (
            pooled_qsa_shard_attend_rows_step
            if with_rows
            else pooled_qsa_shard_attend_step
        ),
        donate_argnums=(7,),
    )

    def select_shapes(qgate, nq, positions, pool, starts, context, rows, ratio, topk):
        tokens, slots = qgate.shape[0], starts.shape[0]
        if rows is not None and rows.shape[0] <= context.shape[0]:
            tokens, slots = rows.shape[0], rows.shape[0] + 1
        head_dim = nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((slots,), dtype=torch.int32),
            positions.new_empty((tokens, topk // ratio, 2), dtype=torch.int32),
        )

    def attend_shapes(q, lengths, context, pool, rows, ratio, topk):
        tokens = q.shape[0]
        if rows is not None and rows.shape[0] > context.shape[0]:
            tokens = rows.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1] * q.shape[2])),
            lengths.new_empty((tokens, topk + ratio - 1), dtype=torch.int32),
        )

    if with_rows:

        @select.register_fake
        def select_rows_fake(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            rows,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            shard_rank,
            shard_size,
            k_scale=1.0,
            v_scale=1.0,
            compressed_slot=0,
            main_slot=-1,
            max_query_len=1,
        ):
            return select_shapes(
                qgate,
                nq,
                positions,
                pool,
                starts,
                context,
                rows,
                compress_ratio,
                token_topk,
            )

        @attend.register_fake
        def attend_rows_fake(
            q,
            gate,
            lengths,
            req,
            starts,
            main_table,
            context,
            pool,
            gathered,
            rows,
            kv_heads,
            compress_ratio,
            token_topk,
            k_scale=1.0,
            v_scale=1.0,
            main_slot=-1,
            max_query_len=1,
            merged=False,
        ):
            return attend_shapes(
                q, lengths, context, pool, rows, compress_ratio, token_topk
            )

    else:

        @select.register_fake
        def select_fake(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            shard_rank,
            shard_size,
            k_scale=1.0,
            v_scale=1.0,
            compressed_slot=0,
            main_slot=-1,
            max_query_len=1,
        ):
            return select_shapes(
                qgate,
                nq,
                positions,
                pool,
                starts,
                context,
                None,
                compress_ratio,
                token_topk,
            )

        @attend.register_fake
        def attend_fake(
            q,
            gate,
            lengths,
            req,
            starts,
            main_table,
            context,
            pool,
            gathered,
            kv_heads,
            compress_ratio,
            token_topk,
            k_scale=1.0,
            v_scale=1.0,
            main_slot=-1,
            max_query_len=1,
            merged=False,
        ):
            return attend_shapes(
                q, lengths, context, pool, None, compress_ratio, token_topk
            )

    return select, attend


@functools.cache
def _merge_op():
    merge = pallas.jax_op("qwen4_exp::pooled_qsa_shard_merge", pooled_qsa_shard_merge)

    @merge.register_fake
    def merge_fake(received, compress_ratio, token_topk):
        return received.new_empty(
            (received.shape[1], token_topk // compress_ratio), dtype=torch.int32
        )

    return merge


def _exchange_candidates(candidates, tp_group, a2a_min_tokens, merge_op, ratio, topk):
    """Cross the TP group with every rank's local top-k candidates.

    Returns ``(gathered, merged)``: ``[ranks, tokens, k, 2]`` candidates, or,
    for steps of at least ``a2a_min_tokens`` tokens (0: never), ``[tokens, k]``
    blocks merged per 1/TP token block after an all-to-all and all-gathered.
    """
    world = int(tp_group.world_size)
    tokens = candidates.shape[0]
    # Fixed at trace time: each token bucket compiles its own graph.
    if a2a_min_tokens and tokens >= a2a_min_tokens and tokens % world == 0:
        received = _all_to_all(
            candidates.reshape(world, tokens // world, *candidates.shape[1:]),
            tp_group,
        )
        blocks = merge_op(received, ratio, topk)
        return _all_gather_ranks(blocks, tp_group).reshape(tokens, -1), True
    return _all_gather_ranks(candidates, tp_group), False


def build_pooled_qsa_shard_op(tp_group, a2a_min_tokens: int = 0):
    """``build_pooled_qsa_op`` with the indexer split across ``tp_group``.

    Each rank scores an interleaved 1/TP of every request's compressed keys
    and keeps its local top-k (scores and global positions). The candidates
    cross the TP group once, then every rank merges the exact global top-k
    and attends its own heads. Steps of at least ``a2a_min_tokens`` tokens
    (0: never) instead merge a 1/TP token block per rank after an
    all-to-all, then all-gather the merged blocks.

    The returned callable takes the pooled op's operands plus an optional
    trailing ``rows`` operand (as ``build_pooled_qsa_rows_op``) and a
    ``kv_heads`` keyword.
    """
    world = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    # Build the Pallas ops now, at layer construction: jax_op inspects the
    # step function's signature, which Dynamo cannot trace inside forward.
    shard_ops = {with_rows: _shard_ops(with_rows) for with_rows in (False, True)}
    merge_op = _merge_op()

    def run(*args, kv_heads, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15, 16):
            if index < len(args):
                args[index] = args[index].to(torch.int32)
        with_rows = len(args) == 17
        select, attend = shard_ops[with_rows]
        pool = args[10]
        updated, q, gate, lengths, req, starts, candidates = select(
            *args, shard_rank=rank, shard_size=world, **kwargs
        )
        pool.copy_(updated)
        ratio, topk = kwargs["compress_ratio"], kwargs["token_topk"]
        gathered, merged = _exchange_candidates(
            candidates, tp_group, a2a_min_tokens, merge_op, ratio, topk
        )
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, output, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            gathered,
            *args[16:],
            kv_heads=kv_heads,
            compress_ratio=ratio,
            token_topk=topk,
            merged=merged,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return output, selected

    return run


@functools.cache
def _token_select_op():
    select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_token_select",
        pooled_qsa_token_select_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        shard_size,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            positions.new_empty(
                (tokens // shard_size, token_topk // compress_ratio), dtype=torch.int32
            ),
        )

    return select


@functools.cache
def _unpermute_op():
    op = pallas.jax_op("qwen4_exp::token_shard_unpermute", token_shard_unpermute)

    @op.register_fake
    def fake(gathered, starts, context, size):
        return torch.empty_like(gathered)

    return op


def _token_shard_step_order(gathered, starts, context, world: int, unpermute):
    """The all-gathered token-shard blocks in step order.

    Under VLLM_TPU_QSA_INDEXER_BALANCED_SHARD the shards wider than the
    request slots hold the balanced layout (``balanced_token_shard_plan``);
    narrower ones (decode buckets) keep the contiguous one.
    """
    tokens, slots = gathered.shape[0], context.shape[0]
    if unpermute is None or tokens % world or tokens // world <= slots:
        return gathered
    return unpermute(gathered, starts, context, size=world)


def build_pooled_qsa_token_shard_op(tp_group):
    """``build_pooled_qsa_op`` with the indexer split over the step's tokens.

    For the prefill sequence-parallel backbone, whose QSA input is the whole
    gathered step on every rank: rank ``r`` indexes token rows
    ``[r * T / TP, (r + 1) * T / TP)``, the ``[T / TP, k]`` blocks are
    all-gathered (16 MB per layer at T = 8192, TP 8) and every rank attends its
    heads over all tokens. The selection is the replicated indexer's.

    The returned callable takes the pooled op's operands plus a trailing
    ``shard_index`` operand (int32 ``[1]``, the rank) and a ``kv_heads``
    keyword. Use it for every bucket of a graph or none (the buckets share
    traced artifacts, and the all-gather moves the graph's split points):
    each bucket's ``T`` must divide by TP and its shard must keep the ragged
    prefill indexer (more rows than request slots), as the module checks
    once for the graph's smallest bucket.
    """
    world = int(tp_group.world_size)
    select = _token_select_op()
    _, attend = _shard_ops(False)
    # Built here: Dynamo traces run() and does not see functools.cache hits.
    unpermute = _unpermute_op() if envs.VLLM_TPU_QSA_INDEXER_BALANCED_SHARD else None

    def run(*args, shard_index, kv_heads, **kwargs):
        tokens, slots = args[0].shape[0], args[12].shape[0]
        assert tokens % world == 0 and tokens // world > slots, (
            f"token-sharded indexer: {tokens} tokens do not shard over TP "
            f"{world} with more rows than {slots} request slots"
        )
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        pool = args[10]
        updated, q, gate, lengths, req, starts, blocks = select(
            *args, shard_index, shard_size=world, **kwargs
        )
        pool.copy_(updated)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, output, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            _token_shard_step_order(
                _all_gather_ranks(blocks, tp_group).reshape(tokens, -1),
                args[11],
                args[12],
                world,
                unpermute,
            ),
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            merged=True,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return output, selected

    return run


@functools.cache
def _shard_pages_op():
    pages = pallas.jax_op(
        "qwen4_exp::pooled_qsa_shard_pages", pooled_qsa_shard_pages_step
    )

    @pages.register_fake
    def pages_fake(
        q,
        gate,
        lengths,
        req,
        main_table,
        context,
        gathered,
        compress_ratio,
        token_topk,
        page_size,
        merged=False,
    ):
        tokens = q.shape[0]
        return (
            q.new_empty(q.shape, dtype=torch.bfloat16),
            gate.new_empty(gate.shape, dtype=torch.bfloat16),
            lengths.new_empty((tokens, token_topk // compress_ratio + 1)),
            lengths.new_empty((tokens,)),
        )

    return pages


def build_pooled_qsa_shard_select_op(tp_group, a2a_min_tokens: int = 0):
    """``build_pooled_qsa_select_op`` with the indexer split across ``tp_group``
    (as ``build_pooled_qsa_shard_op``): returns ``(q, gate, pages, kv_lens)``
    for an attention computed in the Qwen3.8 segment megakernel."""
    world = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    # Build the Pallas ops now, at layer construction (see build_pooled_qsa_shard_op).
    select, _ = _shard_ops(False)
    merge_op = _merge_op()
    pages_op = _shard_pages_op()

    def run(*args, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        pool = args[10]
        updated, q, gate, lengths, req, starts, candidates = select(
            *args, shard_rank=rank, shard_size=world, **kwargs
        )
        pool.copy_(updated)
        ratio, topk = kwargs["compress_ratio"], kwargs["token_topk"]
        gathered, merged = _exchange_candidates(
            candidates, tp_group, a2a_min_tokens, merge_op, ratio, topk
        )
        return pages_op(
            q,
            gate,
            lengths,
            req,
            args[14],
            args[12],
            gathered,
            ratio,
            topk,
            pool.shape[1],
            merged=merged,
        )

    return run


def _union_zb_tag() -> str:
    return "_zb16" if envs.VLLM_TPU_QSA_UNION_BURST_ZERO else ""


def _dcp_ops():
    return _dcp_ops_cached(_union_zb_tag())


@functools.cache
def _dcp_ops_cached(zb_tag: str = ""):
    """The DCP-2 main-KV ops (VLLM_TPU_QSA_MAIN_KV_DCP): the all-token step,
    the token-sharded select/attend pair, and the pair combine."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_dcp_step,
        pooled_qsa_shard_attend_dcp_step,
        pooled_qsa_token_select_dcp_step,
    )
    from ..kernels.qsa_rpa import (
        dcp_combine_own_step,
        dcp_combine_step,
    )

    step = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_dcp{zb_tag}", pooled_qsa_dcp_step, donate_argnums=(10,)
    )

    def partial_shapes(qgate, nq, positions, pool, ratio, topk):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim), dtype=torch.float32),
            qgate.new_empty((tokens, heads), dtype=torch.float32),
            positions.new_empty((tokens, topk + ratio - 1), dtype=torch.int32),
        )

    @step.register_fake
    def step_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
    ):
        return partial_shapes(qgate, nq, positions, pool, compress_ratio, token_topk)

    select = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_token_select_dcp{zb_tag}",
        pooled_qsa_token_select_dcp_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        shard_size,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            positions.new_empty(
                (tokens // shard_size, token_topk // compress_ratio), dtype=torch.int32
            ),
        )

    attend = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shard_attend_dcp{zb_tag}",
        pooled_qsa_shard_attend_dcp_step,
        donate_argnums=(7,),
    )

    @attend.register_fake
    def attend_fake(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        gathered,
        dcp_rank,
        kv_heads,
        compress_ratio,
        token_topk,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        main_slot=-1,
        max_query_len=1,
        merged=False,
    ):
        tokens = q.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty(
                (tokens, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    combine = pallas.jax_op(f"qwen4_exp::qsa_dcp_combine{zb_tag}", dcp_combine_step)

    @combine.register_fake
    def combine_fake(out_pair, lse_pair, gate, rank):
        # ``gate`` may be the whole q/gate row (QSA_DCP_GATE_IN_COMBINE).
        return gate.new_empty(
            (*gate.shape[:-1], out_pair.shape[-1]), dtype=torch.bfloat16
        )

    if _OPTIONS["QSA_DCP_HEAD_EXCHANGE"]:
        own = pallas.jax_op(
            f"qwen4_exp::qsa_dcp_combine_own{zb_tag}", dcp_combine_own_step
        )

        @own.register_fake
        def own_fake(out_pair, lse_pair, gate):
            return gate.new_empty(
                (*gate.shape[:-1], out_pair.shape[-1]), dtype=torch.bfloat16
            )

        # _dcp_finish exchanges heads instead of gathering every partial.
        combine = (combine, own)

    return step, select, attend, combine


@functools.cache
def _dcp_merge_ops():
    """The VLLM_TPU_QSA_DCP_MERGE ops: the rank's reduce-scatter addend (f32
    and bf16), the merge finish, and the projected share."""
    from ..kernels.qsa_rpa import (
        dcp_merge_finish_step,
        dcp_merge_proj_share_step,
        dcp_merge_scale_bf16_step,
        dcp_merge_scale_step,
    )

    def addend_shape(out, lse_all):
        size = lse_all.shape[0]
        tokens, heads_all, dim = out.shape
        return (size, tokens, heads_all // size, dim)

    scale = pallas.jax_op("qwen4_exp::qsa_dcp_merge_scale", dcp_merge_scale_step)

    @scale.register_fake
    def scale_fake(out, lse, lse_all):
        return out.new_empty(addend_shape(out, lse_all), dtype=torch.float32)

    scale_bf16 = pallas.jax_op(
        "qwen4_exp::qsa_dcp_merge_scale_bf16", dcp_merge_scale_bf16_step
    )

    @scale_bf16.register_fake
    def scale_bf16_fake(out, lse, lse_all):
        return out.new_empty(addend_shape(out, lse_all), dtype=torch.bfloat16)

    finish = pallas.jax_op("qwen4_exp::qsa_dcp_merge_finish", dcp_merge_finish_step)

    @finish.register_fake
    def finish_fake(summed, lse_all, gate, rank):
        return gate.new_empty(
            (*gate.shape[:-1], summed.shape[-1]), dtype=torch.bfloat16
        )

    share = pallas.jax_op(
        "qwen4_exp::qsa_dcp_merge_proj_share", dcp_merge_proj_share_step
    )

    @share.register_fake
    def share_fake(out, lse, lse_all, gate_all):
        return gate_all.new_empty(out.shape, dtype=torch.bfloat16)

    return scale, scale_bf16, finish, share


def _dcp_merge_setup():
    """``(mode, ops)`` for ``_dcp_finish`` under VLLM_TPU_QSA_DCP_MERGE, else
    None. Called when an op is built: dynamo cannot trace the ops' construction
    inside a forward."""
    if envs.VLLM_TPU_QSA_DCP_MERGE:
        return envs.VLLM_TPU_QSA_DCP_MERGE, _dcp_merge_ops()
    return None


def _reduce_scatter_heads(addends, pair_group):
    """Sum ``[S, T, H, D]`` addends over the group; rank ``r`` gets block ``r``."""
    size, tokens, heads, dim = addends.shape
    return pair_group.reduce_scatter(addends.reshape(size * tokens, heads, dim), dim=0)


def _dcp_gather_partials(out, lse, pair_group, one_gather: bool):
    """All-gather the pair's partial outputs ``out`` [T, H, D] and LSEs
    ``lse`` [T, H] along a new leading axis.

    ``one_gather`` (``VLLM_TPU_QSA_DCP_ONE_GATHER``) packs the LSEs as
    ``ceil(H / D)`` extra zero-padded rows of ``out`` ([T, H + r, D]), gathers
    once, and slices them back out: same values, one collective instead of two.
    """
    if not one_gather or out.dtype != lse.dtype:
        out_pair = pair_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
        lse_pair = pair_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        return out_pair, lse_pair
    tokens, heads, head_dim = out.shape
    rows = -(-heads // head_dim)
    lse_rows = torch.nn.functional.pad(lse, (0, rows * head_dim - heads))
    packed = torch.cat([out, lse_rows.reshape(tokens, rows, head_dim)], dim=1)
    pair = pair_group.all_gather(packed.unsqueeze(0).contiguous(), dim=0)
    out_pair = pair[:, :, :heads]
    lse_pair = pair[:, :, heads:].reshape(pair.shape[0], tokens, rows * head_dim)[
        ..., :heads
    ]
    return out_pair, lse_pair


def _dim_eq(dim_val, expected: int) -> bool:
    """Compare a tensor shape dim to ``expected`` without guarding non-matching
    symbolic dims (e.g. token count ``s0``)."""
    if bool(envs.VLLM_TPU_B128_HC_DECODE_SAFE):
        return bool(statically_known_true(dim_val == expected))
    if isinstance(dim_val, torch.SymInt):
        hint = getattr(getattr(dim_val, "node", None), "hint", None)
        if hint is None or isinstance(hint, bool) or int(hint) != expected:
            return False
    return int(dim_val) == expected


def _normalize_proj_gate_all(
    qgate_all: torch.Tensor | None,
    *,
    size: int,
    tokens,
    heads: int,
    head_dim: int,
    slice_2d_gate: bool,
) -> torch.Tensor:
    """Validate and normalize ``qgate_all`` for ``mode == 'proj'`` without touching
    symbolic token dims (``SymInt``). Rejects Q-only tensors missing gate channels."""
    if qgate_all is None:
        raise ValueError("the proj merge needs the group's gates (qgate_all is None)")
    dim = qgate_all.dim()
    if dim == 4:
        if not (
            _dim_eq(qgate_all.shape[0], size)
            and _dim_eq(qgate_all.shape[2], heads)
            and _dim_eq(qgate_all.shape[3], 2 * head_dim)
        ):
            raise ValueError(
                f"4D qgate_all for proj merge must be [size={size}, T, "
                f"heads={heads}, 2*head_dim={2 * head_dim}], got "
                f"{tuple(qgate_all.shape)} (4D Q-only tensors lack gate channels)"
            )
        return qgate_all
    if dim == 3:
        if _dim_eq(qgate_all.shape[0], size) and _dim_eq(
            qgate_all.shape[2], heads * 2 * head_dim
        ):
            return qgate_all.reshape(size, tokens, heads, 2 * head_dim)
        if _dim_eq(qgate_all.shape[1], size * heads) and (
            _dim_eq(qgate_all.shape[2], head_dim)
            or _dim_eq(qgate_all.shape[2], 2 * head_dim)
        ):
            return qgate_all
        raise ValueError(
            f"3D qgate_all for proj merge must be rank-major "
            f"[size={size}, T, {heads * 2 * head_dim}] or token-major "
            f"[T, {size * heads}, {head_dim}|{2 * head_dim}], got "
            f"{tuple(qgate_all.shape)}"
        )
    if dim == 2:
        if not _dim_eq(qgate_all.shape[1], size * heads * 2 * head_dim):
            raise ValueError(
                f"2D qgate_all for proj merge must have width "
                f"{size * heads * 2 * head_dim}, got {tuple(qgate_all.shape)}"
            )
        gate_all = qgate_all.reshape(tokens, size * heads, 2 * head_dim)
        if slice_2d_gate:
            gate_all = gate_all[..., head_dim:]
        return gate_all
    raise ValueError(
        f"qgate_all for proj merge must be 2D, 3D, or 4D, got {tuple(qgate_all.shape)}"
    )


def _dcp_finish(
    out,
    lse,
    qgate,
    head_dim,
    dcp_rank,
    pair_group,
    combine,
    merge=None,
    qgate_all=None,
):
    """Gather the pair's partial attention and merge this rank's heads.

    ``out`` [T, S * H, D] and ``lse`` [T, S * H] are this rank's partials over
    the group's heads; ``qgate`` [T, H * 2D] this rank's query and gate rows.
    VLLM_TPU_QSA_DCP_MERGE picks the collectives: unset, all-gather the
    partials and LSEs and combine (or all-to-all under QSA_DCP_HEAD_EXCHANGE);
    "rs" / "rs_bf16", all-gather the LSEs and reduce-scatter the weighted
    partials; "proj", return this rank's share of the gated merge of all
    S * H heads, [T, S * H * D] (``qgate_all``, the group's ``qgate`` rows,
    gives their gates), for a projection over those heads whose TP sum adds the
    shares. ``merge`` is ``_dcp_merge_setup()``.
    """
    tokens = qgate.shape[0]
    heads = qgate.shape[1] // (2 * head_dim)
    gate = qgate.reshape(tokens, heads, 2 * head_dim)
    if not _OPTIONS["QSA_DCP_GATE_IN_COMBINE"]:
        # The strided gate half runs as a standalone slice plus a relayout
        # copy; with the flag the combine slices it, fused with its consumer.
        gate = gate[..., head_dim:]
    if merge is not None:
        mode, (scale, scale_bf16, finish, share) = merge
        slice_2d_gate = not (
            _OPTIONS["QSA_DCP_GATE_IN_COMBINE"]
            or envs.VLLM_TPU_QSA_FAST_DCP_STEP
            or envs.VLLM_TPU_C128_FAST_COLLECTIVES
        )
        if mode == "proj" and qsa_dcp_decode.use_lse_proj_share(
            out, lse, qgate_all, pair_group
        ):
            size = qsa_dcp_decode.armed_dcp_size()
            gate_norm = _normalize_proj_gate_all(
                qgate_all,
                size=size,
                tokens=tokens,
                heads=heads,
                head_dim=head_dim,
                slice_2d_gate=slice_2d_gate,
            )
            return qsa_dcp_decode.kernel_lse_proj_share(
                out,
                lse,
                gate_norm,
                heads=heads,
                head_dim=head_dim,
            ).reshape(tokens, size * heads * head_dim)
        lse_all = pair_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        size = int(lse_all.shape[0])
        if mode == "proj":
            gate_all = _normalize_proj_gate_all(
                qgate_all,
                size=size,
                tokens=tokens,
                heads=heads,
                head_dim=head_dim,
                slice_2d_gate=slice_2d_gate,
            )
            return share(out, lse, lse_all, gate_all).reshape(
                tokens, size * heads * head_dim
            )
        addend = scale_bf16 if mode == "rs_bf16" else scale
        summed = _reduce_scatter_heads(addend(out, lse, lse_all), pair_group)
        return finish(summed, lse_all, gate, dcp_rank).reshape(tokens, heads * head_dim)
    if isinstance(combine, tuple):
        # QSA_DCP_HEAD_EXCHANGE: each rank sends every other rank
        # only that rank's heads of its partials (an all-to-all over the
        # pair), half the bytes of gathering all of them; same values.
        size = out.shape[1] // heads
        out_mine = _all_to_all(
            out.reshape(tokens, size, heads, head_dim)
            .transpose(0, 1)
            .reshape(size * tokens, heads, head_dim),
            pair_group,
        ).reshape(size, tokens, heads, head_dim)
        lse_mine = _all_to_all(
            lse.reshape(tokens, size, heads)
            .transpose(0, 1)
            .reshape(size * tokens, heads),
            pair_group,
        ).reshape(size, tokens, heads)
        return combine[1](out_mine, lse_mine, gate).reshape(tokens, heads * head_dim)
    out_pair, lse_pair = _dcp_gather_partials(
        out, lse, pair_group, bool(envs.VLLM_TPU_QSA_DCP_ONE_GATHER)
    )
    return combine(out_pair, lse_pair, gate, dcp_rank).reshape(tokens, heads * head_dim)


@functools.cache
def _pcp_combine_op():
    from ..kernels.qsa_rpa import pcp_combine_step

    combine = pallas.jax_op("qwen4_exp::qsa_pcp_combine", pcp_combine_step)

    @combine.register_fake
    def combine_fake(out_pair, lse_pair, gate):
        return gate.new_empty(gate.shape, dtype=torch.bfloat16)

    return combine


def build_pooled_qsa_pcp_op(pcp_group, size: int, interleave: int):
    """``build_pooled_qsa_op`` for a prefill-context-parallel group.

    Every rank of ``pcp_group`` runs the step on all of its tokens and heads
    (qwen4_exp replicates the token work under PCP) but stores and attends only
    the main-KV rows it owns: units of ``interleave`` tokens alternate over
    the ranks (``qsa_rpa.dcp_owner_row``). The ranks' partial attention is then
    merged over every head (``qsa_rpa.pcp_combine``). Takes a trailing
    ``dcp_rank`` (int32 ``[1]``, the PCP rank) keyword."""
    step = _dcp_ops()[0]
    combine = _pcp_combine_op()

    def run(*args, dcp_rank, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        updated, out, lse, blocks = step(
            *args, dcp_rank, dcp_size=size, dcp_interleave=interleave, **kwargs
        )
        args[10].copy_(updated)
        tokens = qgate.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        gate = qgate.reshape(tokens, heads, 2 * head_dim)[..., head_dim:]
        out_pair = pcp_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
        lse_pair = pcp_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        return (
            combine(out_pair, lse_pair, gate).reshape(tokens, heads * head_dim),
            blocks,
        )

    return run


def build_pooled_qsa_pcp_compressed_dcp_op(pcp_group, size: int, interleave: int):
    """``build_pooled_qsa_pcp_op`` with the compressed keys split over the PCP
    group too (QWEN4_EXP_PCP_SPLIT_COMPRESSED_K, merged keys): each rank keeps
    and scores the keys of the pages it owns, the group gathers the local
    top-k lists and both ranks merge them into the global selection, then
    attend their owned main-KV rows (``interleave`` units) and merge every
    head as ``build_pooled_qsa_pcp_op`` does. Takes ``dcp_rank`` and
    ``kv_heads`` keywords."""
    select, attend, _ = _compressed_dcp_ops()
    combine = _pcp_combine_op()

    def run(*args, dcp_rank, kv_heads, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        tokens = qgate.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        pool = args[10]
        updated, q, gate, lengths, req, starts, vals, pos = select(
            *args, dcp_rank, dcp_size=size, dcp_interleave=interleave, **kwargs
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, pcp_group, size, tokens)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            vals_pair,
            pos_pair,
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            dcp_interleave=interleave,
            **attend_kwargs,
        )
        pool.copy_(updated)
        qg = qgate.reshape(tokens, heads, 2 * head_dim)[..., head_dim:]
        out_pair = pcp_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
        lse_pair = pcp_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        return (
            combine(out_pair, lse_pair, qg).reshape(tokens, heads * head_dim),
            selected,
        )

    return run


def build_pooled_qsa_dcp_op(pair_group, size: int):
    """``build_pooled_qsa_op`` with the main KV split over ``pair_group``
    (VLLM_TPU_QSA_MAIN_KV_DCP): the pair's q heads are gathered, each rank
    attends its owned main-KV rows for all of them, and ``dcp_combine`` merges
    this rank's heads. Takes a trailing ``dcp_rank`` (int32 ``[1]``) keyword."""
    step, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, dcp_rank, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=False,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        updated, out, lse, blocks = step(*args, dcp_rank, dcp_size=size, **kwargs)
        args[10].copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), blocks

    return run


def _draft_fqsa_tag() -> str:
    tag = "_fqsa" if envs.VLLM_TPU_MTP_DRAFT_FAST_QSA else ""
    if envs.VLLM_TPU_QSA_DRAFT_FUSED_DIRECT:
        tag += "_fdir"
    if envs.VLLM_TPU_MTP_DRAFT_NO_PREPICK:
        tag += "_noprep"
    if envs.VLLM_TPU_QSA_FAST_DCP_STEP:
        tag += "_fdcp"
    return tag


def _dcp_draft_ops():
    return _dcp_draft_ops_cached(_draft_fqsa_tag())


@functools.cache
def _dcp_draft_ops_cached(fqsa_tag: str = ""):
    """The MTP draft's DCP steps (VLLM_TPU_QSA_MTP_KV_DCP): ``rows``, ``shared``
    and ``shared_rows``, each returning ``(pool, out, lse, selected)``."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_rows_dcp_step,
        pooled_qsa_shared_dcp_step,
        pooled_qsa_shared_rows_dcp_step,
    )

    def shapes(
        qgate,
        nq,
        positions,
        pool,
        rows,
        compress_ratio,
        token_topk,
        need_selected=True,
    ):
        head_dim = nq.shape[0]
        _, qgate_width = _qgate_dims(qgate)
        heads = qgate_width // (2 * head_dim)
        sel_shape = (
            (rows, token_topk + compress_ratio - 1) if need_selected else (1, 1)
        )
        return (
            torch.empty_like(pool),
            qgate.new_empty((rows, heads, head_dim), dtype=torch.float32),
            qgate.new_empty((rows, heads), dtype=torch.float32),
            positions.new_empty(sel_shape, dtype=torch.int32),
        )

    rows_op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_rows_dcp{fqsa_tag}",
        pooled_qsa_rows_dcp_step,
        donate_argnums=(10,),
    )

    @rows_op.register_fake
    def rows_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        rows,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        return shapes(
            qgate, nq, positions, pool, rows.shape[0], compress_ratio, token_topk
        )

    shared_op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared_dcp{fqsa_tag}",
        pooled_qsa_shared_dcp_step,
        donate_argnums=(10,),
    )

    @shared_op.register_fake
    def shared_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shared,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        compressed_dcp=False,
        indexer_writes=True,
        need_selected=True,
    ):
        return shapes(
            qgate,
            nq,
            positions,
            pool,
            shared.shape[0],
            compress_ratio,
            token_topk,
            need_selected=need_selected,
        )

    shared_rows_op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared_rows_dcp{fqsa_tag}",
        pooled_qsa_shared_rows_dcp_step,
        donate_argnums=(10,),
    )

    @shared_rows_op.register_fake
    def shared_rows_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        rows,
        shared,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        compressed_dcp=False,
        indexer_writes=True,
        q_already_picked=False,
        need_selected=True,
    ):
        return shapes(
            qgate,
            nq,
            positions,
            pool,
            shared.shape[0],
            compress_ratio,
            token_topk,
            need_selected=need_selected,
        )

    return rows_op, shared_op, shared_rows_op


def _dcp_draft_noidx_ops():
    return _dcp_draft_noidx_ops_cached(_draft_fqsa_tag())


@functools.cache
def _dcp_draft_noidx_ops_cached(fqsa_tag: str = ""):
    """``VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE``: ``_dcp_draft_ops``'s ``shared``
    and ``shared_rows`` steps without indexer state (main K/V writes only)."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_shared_dcp_noidx_step,
        pooled_qsa_shared_rows_dcp_noidx_step,
    )

    def shapes(
        qgate,
        nq,
        positions,
        pool,
        rows,
        compress_ratio,
        token_topk,
        need_selected=True,
    ):
        head_dim = nq.shape[0]
        _, qgate_width = _qgate_dims(qgate)
        heads = qgate_width // (2 * head_dim)
        sel_shape = (
            (rows, token_topk + compress_ratio - 1) if need_selected else (1, 1)
        )
        return (
            torch.empty_like(pool),
            qgate.new_empty((rows, heads, head_dim), dtype=torch.float32),
            qgate.new_empty((rows, heads), dtype=torch.float32),
            positions.new_empty(sel_shape, dtype=torch.int32),
        )

    shared_op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared_dcp_noidx{fqsa_tag}",
        pooled_qsa_shared_dcp_noidx_step,
        donate_argnums=(10,),
    )

    @shared_op.register_fake
    def shared_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shared,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        compressed_dcp=False,
        need_selected=True,
    ):
        return shapes(
            qgate,
            nq,
            positions,
            pool,
            shared.shape[0],
            compress_ratio,
            token_topk,
            need_selected=need_selected,
        )

    shared_rows_op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared_rows_dcp_noidx{fqsa_tag}",
        pooled_qsa_shared_rows_dcp_noidx_step,
        donate_argnums=(10,),
    )

    @shared_rows_op.register_fake
    def shared_rows_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        rows,
        shared,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        compressed_dcp=False,
        q_already_picked=False,
        need_selected=True,
    ):
        return shapes(
            qgate,
            nq,
            positions,
            pool,
            shared.shape[0],
            compress_ratio,
            token_topk,
            need_selected=need_selected,
        )

    return shared_op, shared_rows_op


def build_pooled_qsa_draft_dcp_op(
    pair_group, size: int, *, shared: bool, with_rows: bool, index_state: bool = True
):
    """The MTP draft's ops under VLLM_TPU_QSA_MTP_KV_DCP, as
    ``build_pooled_qsa_rows_op`` (``with_rows``, not ``shared``) or
    ``build_pooled_qsa_shared_op(with_rows)`` (``shared``), with the main KV
    split over ``pair_group`` like ``build_pooled_qsa_dcp_op``. Takes a
    trailing ``dcp_rank`` (int32 ``[1]``) keyword. ``index_state=False``
    (``shared`` only): ``_dcp_draft_noidx_ops``."""
    assert shared or with_rows, "the all-token draft step is build_pooled_qsa_dcp_op"
    assert index_state or shared, "index_state=False needs the shared selection"
    rows_op, shared_op, shared_rows_op = _dcp_draft_ops()
    if not index_state:
        shared_op, shared_rows_op = _dcp_draft_noidx_ops()
    step = (shared_rows_op if with_rows else shared_op) if shared else rows_op
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()
    extra = int(with_rows) + int(shared)
    ints = (8, 11, 12, 13, 14, 15) + tuple(range(16, 16 + extra))
    fast_qsa = bool(envs.VLLM_TPU_MTP_DRAFT_FAST_QSA)
    no_prepick = bool(envs.VLLM_TPU_MTP_DRAFT_NO_PREPICK)
    fast_dcp = bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)
    fast_coll = bool(envs.VLLM_TPU_C128_FAST_COLLECTIVES)

    def run(*args, dcp_rank, **kwargs):
        args = list(args)
        for index in ints:
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        need_gates = merge is not None and merge[0] == "proj"
        prepicked = False
        rows_len = args[16].shape[0] if with_rows else 0
        ctx_len = args[12].shape[0]
        rows_fit_ctx = with_rows and (
            rows_len is ctx_len
            or (
                not isinstance(rows_len, torch.SymInt)
                and not isinstance(ctx_len, torch.SymInt)
                and int(rows_len) <= int(ctx_len)
            )
        )
        if (
            fast_qsa
            and not no_prepick
            and with_rows
            and shared
            and rows_fit_ctx
            and (not index_state or not kwargs.get("indexer_writes", True))
        ):
            qgate = qgate[args[16].clamp(0, args[1].shape[0] - 1)]
            prepicked = True
        if fast_qsa and not need_gates:
            q_in = qgate.reshape(qgate.shape[0], -1, 2 * head_dim)[..., :head_dim]
            args[0] = pair_group.all_gather(q_in.contiguous().unsqueeze(0), dim=0)
        else:
            qgate, args[0] = _pair_qgate(
                qgate,
                head_dim,
                pair_group,
                dcp_rank,
                size,
                pair_major=fast_dcp or fast_coll,
                q_gather=False,
                need_gates=need_gates,
            )
        step_kwargs = (
            {**kwargs, "q_already_picked": True} if prepicked else kwargs
        )
        updated, out, lse, blocks = step(
            *args, dcp_rank, dcp_size=size, **step_kwargs
        )
        args[10].copy_(updated)
        # The combine gates each attended row with its token's gate.
        if prepicked:
            gate_rows = qgate
            gate_all = args[0] if need_gates else None
        else:
            picked = (
                args[16].clamp(0, qgate.shape[0] - 1) if with_rows else None
            )
            gate_rows = qgate[picked] if with_rows else qgate
            gate_all = None
            if need_gates:
                if with_rows:
                    gate_all = (
                        args[0][:, picked]
                        if args[0].dim() in (3, 4)
                        else args[0][picked]
                    )
                else:
                    gate_all = args[0]
        return _dcp_finish(
            out,
            lse,
            gate_rows,
            head_dim,
            dcp_rank,
            pair_group,
            combine,
            merge,
            gate_all,
        ), blocks

    return run


@functools.cache
def _compressed_dcp_ops():
    """VLLM_TPU_QSA_COMPRESSED_DCP: the owned-group select step and the
    merge-and-attend step around the pair's gather of local top-k lists."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_compressed_dcp_attend_step,
        pooled_qsa_compressed_dcp_select_step,
        pooled_qsa_token_select_compressed_dcp_step,
    )

    select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_select",
        pooled_qsa_compressed_dcp_select_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
        skip_gate_out=False,
    ):
        (tokens, width), head_dim = _qgate_dims(qgate), nq.shape[0]
        heads = width // (2 * head_dim)
        k = token_topk // compress_ratio
        gate_shape = (1, 1, 1) if skip_gate_out else (tokens, heads, head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty(gate_shape),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((tokens, k), dtype=torch.float32),
            positions.new_empty((tokens, k), dtype=torch.int32),
        )

    attend = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_attend",
        pooled_qsa_compressed_dcp_attend_step,
        donate_argnums=(7,),
    )

    @attend.register_fake
    def attend_fake(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        vals_pair,
        pos_pair,
        dcp_rank,
        kv_heads,
        compress_ratio,
        token_topk,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
        local_merge=False,
        need_selected=True,
    ):
        tokens = q.shape[0]
        sel_shape = (
            (tokens, token_topk + compress_ratio - 1) if need_selected else (1, 1)
        )
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty(sel_shape, dtype=torch.int32),
        )

    token_select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_token_select_compressed_dcp",
        pooled_qsa_token_select_compressed_dcp_step,
        donate_argnums=(10,),
    )

    @token_select.register_fake
    def token_select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        shard_size,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        decode_rows=False,
        skip_gate_out=False,
    ):
        out = select_fake(
            qgate,
            key,
            value,
            index_qk,
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
            pool,
            starts,
            context,
            ring_ids,
            main_table,
            compressed_table,
            dcp_rank,
            compress_ratio,
            token_topk,
            norm_eps,
            rotary_dim,
            skip_gate_out=skip_gate_out,
        )
        rows = _qgate_dims(qgate)[0] // shard_size
        return (*out[:6], out[6][:rows], out[7][:rows])

    return select, attend, token_select


@functools.cache
def _shard_merge_ops():
    """VLLM_TPU_QSA_DCP_SHARD_MERGE: the pair merge of a subset of rows and
    the attend step from the merged selection."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_compressed_dcp_attend_blocks_step,
        pooled_qsa_compressed_dcp_merge_step,
    )

    merge = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_merge",
        pooled_qsa_compressed_dcp_merge_step,
    )

    @merge.register_fake
    def merge_fake(vals_pair, pos_pair, block_topk):
        return pos_pair.new_empty((pos_pair.shape[1], block_topk), dtype=torch.int32)

    attend_blocks = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_attend_blocks",
        pooled_qsa_compressed_dcp_attend_blocks_step,
        donate_argnums=(7,),
    )

    @attend_blocks.register_fake
    def attend_blocks_fake(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        blocks,
        dcp_rank,
        kv_heads,
        compress_ratio,
        token_topk,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
        local_merge=False,
        need_selected=True,
    ):
        tokens = q.shape[0]
        sel_shape = (
            (tokens, token_topk + compress_ratio - 1) if need_selected else (1, 1)
        )
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty(sel_shape, dtype=torch.int32),
        )

    return merge, attend_blocks


@functools.cache
def _row_plain_compressed_dcp_op():
    """VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD: the owned-group select step of a
    row-sharded module's graphs that do not take the row shard, with an unused
    ``shard_index`` operand where the row-shard select takes it
    (``pooled_qsa_row_plain_compressed_dcp_step``)."""
    from ..kernels.pooled_qsa import pooled_qsa_row_plain_compressed_dcp_step

    plain = pallas.jax_op(
        "qwen4_exp::pooled_qsa_row_plain_compressed_dcp",
        pooled_qsa_row_plain_compressed_dcp_step,
        donate_argnums=(10,),
    )

    @plain.register_fake
    def plain_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        skip_gate_out=False,
    ):
        (tokens, width), head_dim = _qgate_dims(qgate), nq.shape[0]
        heads = width // (2 * head_dim)
        k = token_topk // compress_ratio
        gate_shape = (1, 1, 1) if skip_gate_out else (tokens, heads, head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty(gate_shape),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((tokens, k), dtype=torch.float32),
            positions.new_empty((tokens, k), dtype=torch.int32),
        )

    return plain


def _shard_merged_blocks(
    merge, vals, pos, dcp_rank, tp_group, pair_group, size, tokens, block_topk
):
    """The global selection [tokens, block_topk] from this pair's shard lists
    ``vals`` / ``pos`` [rows, k]: the pair gathers its shard's lists, rank
    ``dcp_rank`` merges rows [dcp_rank * rows / size, ...) of them, and a TP
    all-gather of the merged rows restores token order (TP rank r = pair
    r // size, DCP rank r % size, holding rows r * rows / size onward)."""
    rows, k = vals.shape
    part = rows // size

    def mine(x):
        width = x.shape[-1]
        pair = pair_group.all_gather(x.unsqueeze(0).contiguous(), dim=0)
        # index_select keeps the traced graph free of a data-dependent index.
        pair = pair.reshape(size, size, part, width)
        return torch.index_select(pair, 1, dcp_rank.reshape(1).long()).squeeze(1)

    if (
        envs.VLLM_TPU_C128_FAST_COLLECTIVES
        and vals.dtype == torch.float32
        and pos.dtype == torch.int32
    ):
        both = mine(torch.cat((vals.contiguous().view(torch.int32), pos), dim=-1))
        blocks = merge(
            both[..., :k].contiguous().view(torch.float32),
            both[..., k:].contiguous(),
            block_topk=block_topk,
        )
    else:
        blocks = merge(mine(vals), mine(pos), block_topk=block_topk)
    gathered = tp_group.all_gather(blocks.unsqueeze(0).contiguous(), dim=0)
    return gathered.reshape(-1, block_topk)[:tokens]


def _gathered_lists(vals, pos, group, size, tokens):
    """``[size, tokens, k]`` lists per pair rank from a ``group`` all-gather:
    rank ``r`` = pair ``r // size``'s DCP rank ``r % size``, each holding its
    pair's token shard (one shard for the whole step when ``group`` is the
    pair). Under VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER or
    VLLM_TPU_QSA_DCP_PACK_LISTS one all-gather carries both lists."""
    k = vals.shape[-1]

    def gather(x):
        width = x.shape[-1]
        g = group.all_gather(x.unsqueeze(0).contiguous(), dim=0)
        g = g.reshape(-1, size, *x.shape).permute(1, 0, 2, 3)
        return g.reshape(size, -1, width)[:, :tokens]

    if envs.VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER:
        assert vals.dtype == torch.float32 and pos.dtype == torch.int32, (
            vals.dtype,
            pos.dtype,
        )
        both = gather(torch.cat((vals.contiguous().view(torch.int32), pos), dim=-1))
        return both[..., :k].contiguous().view(torch.float32), both[..., k:]
    if (
        envs.VLLM_TPU_QSA_DCP_PACK_LISTS
        and vals.dtype == torch.float32
        and pos.dtype == torch.int32
    ):
        # One all-gather for both lists: the f32 values ride as their int32 bits.
        both = torch.stack([vals.view(torch.int32), pos], dim=-2)  # [rows, 2, k]
        g = group.all_gather(both.unsqueeze(0).contiguous(), dim=0)
        g = g.reshape(-1, size, *both.shape).permute(1, 0, 2, 3, 4)
        g = g.reshape(size, -1, 2, k)[:, :tokens]
        return g[:, :, 0].contiguous().view(torch.float32), g[:, :, 1].contiguous()
    return gather(vals), gather(pos)


def _local_merge(global_selection: bool) -> bool:
    """VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE, unless the caller needs the
    whole selection back (the MTP draft's shared-selection source)."""
    return bool(envs.VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE) and not global_selection


def build_pooled_qsa_compressed_dcp_op(pair_group, size: int):
    """``build_pooled_qsa_dcp_op`` with the compressed keys split too
    (VLLM_TPU_QSA_COMPRESSED_DCP): each rank scores its owned groups, the
    pair gathers the local top-k lists (values and group ids, ``2 * T * k``
    words per rank), and both ranks merge them into the global selection
    before attending their owned main KV. Takes ``dcp_rank`` and ``kv_heads``
    keywords, and ``global_selection`` (the returned ``selected`` must be the
    whole selection even under VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE)."""
    select, attend, _ = _compressed_dcp_ops()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()
    fast_dcp = bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)

    def run(
        *args,
        dcp_rank,
        kv_heads,
        global_selection=False,
        need_selected: bool | None = None,
        **kwargs,
    ):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=True,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        skip_kw = {"skip_gate_out": True} if fast_dcp else {}
        updated, q, gate, lengths, req, starts, vals, pos = select(
            *args, dcp_rank, dcp_size=size, **skip_kw, **kwargs
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(
            vals, pos, pair_group, size, qgate.shape[0]
        )
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        use_local = _local_merge(global_selection)
        want_sel = (
            (not (fast_dcp and use_local))
            if need_selected is None
            else bool(need_selected)
        )
        sel_kw = {} if want_sel else {"need_selected": False}
        updated, out, lse, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            vals_pair,
            pos_pair,
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            local_merge=use_local,
            **sel_kw,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), selected

    return run


@functools.cache
def _compressed_dcp_rows_ops():
    """VLLM_TPU_QSA_COMPRESSED_DCP rows select/attend ops for the MTP draft."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_compressed_dcp_attend_rows_step,
        pooled_qsa_compressed_dcp_select_rows_step,
    )

    select_rows = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_select_rows",
        pooled_qsa_compressed_dcp_select_rows_step,
        donate_argnums=(10,),
    )

    @select_rows.register_fake
    def select_rows_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        rows,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
    ):
        (tokens, width), head_dim = _qgate_dims(qgate), nq.shape[0]
        slots = starts.shape[0]
        if rows.shape[0] <= context.shape[0]:
            tokens, slots = rows.shape[0], rows.shape[0] + 1
        heads = width // (2 * head_dim)
        k = token_topk // compress_ratio
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((slots,), dtype=torch.int32),
            qgate.new_empty((tokens, k), dtype=torch.float32),
            positions.new_empty((tokens, k), dtype=torch.int32),
        )

    attend_rows = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_attend_rows",
        pooled_qsa_compressed_dcp_attend_rows_step,
        donate_argnums=(7,),
    )

    @attend_rows.register_fake
    def attend_rows_fake(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        vals_pair,
        pos_pair,
        rows,
        dcp_rank,
        kv_heads,
        compress_ratio,
        token_topk,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        main_slot=-1,
        max_query_len=1,
        dcp_interleave=0,
        local_merge=False,
    ):
        out_rows = rows.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((out_rows, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((out_rows, q.shape[1]), dtype=torch.float32),
            lengths.new_empty(
                (out_rows, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    return select_rows, attend_rows


def build_pooled_qsa_compressed_dcp_rows_op(pair_group, size: int):
    """``build_pooled_qsa_compressed_dcp_op`` restricted to ``rows`` (the MTP
    draft running its own indexer under ``VLLM_TPU_QSA_COMPRESSED_DCP``)."""
    select_rows, attend_rows = _compressed_dcp_rows_ops()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, dcp_rank, kv_heads, global_selection=False, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15, 16):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        rows = args[16]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=True,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        updated, q, gate, lengths, req, starts, vals, pos = select_rows(
            *args, dcp_rank, dcp_size=size, **kwargs
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, pair_group, size, q.shape[0])
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend_rows(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            vals_pair,
            pos_pair,
            rows,
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            local_merge=_local_merge(global_selection),
            **attend_kwargs,
        )
        pool.copy_(updated)
        picked = rows.clamp_min(0)
        gate_rows = qgate[picked]
        gate_all = (
            args[0][picked] if (merge is not None and merge[0] == "proj") else None
        )
        return _dcp_finish(
            out,
            lse,
            gate_rows,
            head_dim,
            dcp_rank,
            pair_group,
            combine,
            merge,
            gate_all,
        ), selected

    return run


def _pair_qgate(
    qgate,
    head_dim,
    pair_group,
    dcp_rank,
    size: int,
    *,
    pair_major: bool = False,
    q_gather: bool = True,
    need_gates: bool = False,
):
    """Return ``(own_qgate, group_qgate_for_step)``.

    ``qgate`` is this rank's and the group's is all-gathered:
    ``[T, pair * C]`` (heads joined by a dim -1 all-gather).

    QSA_DCP_Q_GATHER: gather only the q halves and zero the gates (when not
    ``need_gates``); the DCP attention returns ungated partials and
    ``_dcp_finish`` gates with this rank's own ``qgate``.
    ``pair_major`` with QSA_DCP_QGATE_PAIR_MAJOR (when not ``need_gates``):
    the dim-0 gather's rank-major ``[pair, T, C]``, or with the q gather
    ``[pair, T, H, D]`` q heads whose zero gates the step adds.
    """
    tokens = qgate.shape[0]
    q_only = q_gather and not need_gates and _OPTIONS["QSA_DCP_Q_GATHER"]
    gather_in = qgate
    if q_only:
        gather_in = qgate.reshape(tokens, -1, 2 * head_dim)[..., :head_dim]
    if pair_major and (
        bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)
        or bool(envs.VLLM_TPU_C128_FAST_COLLECTIVES)
        or (not need_gates and _OPTIONS["QSA_DCP_QGATE_PAIR_MAJOR"])
    ):
        if qsa_dcp_decode.use_qgate_gather(gather_in, pair_group, size):
            return qgate, qsa_dcp_decode.kernel_qgate_gather(gather_in)
        return qgate, pair_group.all_gather(gather_in.contiguous().unsqueeze(0), dim=0)
    if not q_only:
        return qgate, pair_group.all_gather(gather_in.contiguous(), dim=-1)
    q_pair = pair_group.all_gather(gather_in.contiguous(), dim=1)
    return qgate, torch.cat([q_pair, torch.zeros_like(q_pair)], dim=-1).reshape(
        tokens, -1
    )


def _jnp_dtype(dtype: torch.dtype):
    """The jax dtype of a torch dtype the step plan's fakes see (shapes only)."""
    import jax.numpy as jnp

    table = {
        torch.int32: jnp.int32,
        torch.int64: jnp.int64,
        torch.bool: jnp.bool_,
        torch.uint8: jnp.uint8,
        torch.int8: jnp.int8,
        torch.bfloat16: jnp.bfloat16,
        torch.float16: jnp.float16,
        torch.float32: jnp.float32,
        torch.float8_e4m3fn: jnp.float8_e4m3fn,
    }
    if dtype not in table:
        raise ValueError(f"step plan fake: no jax dtype for {dtype}")
    return table[dtype]


@functools.cache
def _step_plan_ops():
    """VLLM_TPU_QSA_STEP_PLAN (default off): the per-step plan op and the
    row-shard select op that consumes it (``qsa_step_plan``). Built only when
    the key is on; the default ops are untouched."""
    import fractions
    import operator

    import jax

    from ..kernels import qsa_step_plan
    from ..kernels.pooled_qsa import pooled_qsa_token_select_compressed_dcp_plan_step

    plan_op = pallas.jax_op(
        "qwen4_exp::qsa_step_plan", qsa_step_plan.qsa_step_plan_step
    )

    layouts: dict = {}

    def layout(shapes, dtypes, statics):
        key = (shapes, dtypes, statics)
        if key not in layouts:
            specs, treedef = qsa_step_plan.plan_specs(
                *(jax.ShapeDtypeStruct(s, d) for s, d in zip(shapes, dtypes)),
                **dict(statics),
            )
            layouts[key] = (
                treedef,
                tuple(
                    (tuple(int(n) for n in spec.shape), spec.dtype) for spec in specs
                ),
            )
        return layouts[key]

    @plan_op.register_fake
    def plan_fake(
        starts,
        context,
        positions,
        pool,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        shard_size,
        dcp_size,
        compressed_slot,
        main_slot,
        max_query_len,
        index_heads,
        index_dim,
    ):
        """The plan's leaves (shapes only), keeping SymInt token dims symbolic."""
        operands = (
            starts,
            context,
            positions,
            pool,
            compressed_table,
            shard_index,
            dcp_rank,
        )
        statics = (
            ("compress_ratio", compress_ratio),
            ("token_topk", token_topk),
            ("shard_size", shard_size),
            ("dcp_size", dcp_size),
            ("compressed_slot", compressed_slot),
            ("main_slot", main_slot),
            ("max_query_len", max_query_len),
            ("index_heads", index_heads),
            ("index_dim", index_dim),
        )
        dtypes = tuple(_jnp_dtype(t.dtype) for t in operands)
        tokens = positions.shape[0]
        for i, t in enumerate(operands):
            for j, d in enumerate(t.shape):
                if isinstance(d, torch.SymInt) and (i, j) != (2, 0):
                    raise RuntimeError(
                        f"step plan fake: operand {i} dim {j} is symbolic; only the "
                        "token dim (positions dim 0) may be"
                    )

        def shapes_at(count):
            return tuple(
                (count, *positions.shape[1:]) if i == 2 else tuple(t.shape)
                for i, t in enumerate(operands)
            )

        def empties(leaves):
            return [
                positions.new_empty(
                    shape,
                    dtype=torch.bool if dtype == jax.numpy.bool_ else torch.int32,
                )
                for shape, dtype in leaves
            ]

        if not isinstance(tokens, torch.SymInt):
            return empties(layout(shapes_at(tokens), dtypes, statics)[1])
        hint = getattr(getattr(tokens, "node", None), "hint", None)
        if hint is None or isinstance(hint, bool):
            raise RuntimeError(
                f"step plan fake: token dim {tokens!r} has no backed hint "
                "(node.hint); the plan layout needs the trace's example token count"
            )
        hint = operator.index(hint)
        treedef, exact = layout(shapes_at(hint), dtypes, statics)
        form = [(len(shape), dtype) for shape, dtype in exact]
        step = 8 * int(shard_size)
        points = [(hint, exact)]
        for k in (-2, -1, 1, 2):
            count = hint + k * step
            if count <= 0:
                continue
            try:
                probe_treedef, probe = layout(shapes_at(count), dtypes, statics)
            except Exception:  # noqa: BLE001 - a count the builder rejects is no probe
                continue
            if probe_treedef == treedef and [(len(s), d) for s, d in probe] == form:
                points.append((count, probe))
        if len(points) < 3:
            raise RuntimeError(
                f"step plan fake: {len(points) - 1} probe token count(s) near {hint} "
                "give this bucket's plan layout; 2 are needed to keep the token dim "
                "symbolic"
            )
        leaves = []
        for i, (shape, dtype) in enumerate(exact):
            dims = []
            for j, d0 in enumerate(shape):
                values = [(count, probe[i][0][j]) for count, probe in points]
                if all(d == d0 for _, d in values):
                    dims.append(d0)
                    continue
                count1, d1 = values[1]
                slope = fractions.Fraction(d1 - d0, count1 - hint)
                p, q = slope.numerator, slope.denominator
                c = q * d0 - p * hint
                if p <= 0 or any(q * d != p * count + c for count, d in values):
                    raise RuntimeError(
                        f"step plan fake: leaf {i} dim {j} is not affine in the token "
                        f"count (count, dim): {values}"
                    )
                dim = tokens if (p, c) == (1, 0) else p * tokens + c
                dims.append(dim if q == 1 else dim // q)
            leaves.append((tuple(dims), dtype))
        return empties(leaves)

    select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_token_select_compressed_dcp_plan",
        pooled_qsa_token_select_compressed_dcp_plan_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        plan,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        shard_size,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
        decode_rows=False,
        skip_gate_out=False,
    ):
        (tokens, width), head_dim = _qgate_dims(qgate), nq.shape[0]
        heads = width // (2 * head_dim)
        k = token_topk // compress_ratio
        rows = tokens // shard_size
        gate_shape = (1, 1, 1) if skip_gate_out else (tokens, heads, head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty(gate_shape),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((rows, k), dtype=torch.float32),
            positions.new_empty((rows, k), dtype=torch.int32),
        )

    return plan_op, select


def build_qsa_step_plan_op():
    """``plan(starts, context, positions, pool, compressed_table, pair_shard,
    dcp_rank, **statics)`` -> the step plan's tensors (a list), for the
    ``qsa_plan`` keyword of the row-shard op."""
    plan_op, _ = _step_plan_ops()

    def plan(
        starts,
        context,
        positions,
        pool,
        compressed_table,
        pair_shard,
        dcp_rank,
        **statics,
    ):
        return plan_op(
            starts.to(torch.int32),
            context.to(torch.int32),
            positions.to(torch.int32),
            pool,
            compressed_table.to(torch.int32),
            pair_shard,
            dcp_rank,
            **statics,
        )

    return plan


def build_qsa_step_plan_select_op():
    """The row-shard select op that consumes the step plan, built at bind time
    so Dynamo never traces ``pallas.jax_op`` construction inside forward."""
    _, select = _step_plan_ops()
    return select


def build_pooled_qsa_token_shard_compressed_dcp_op(
    tp_group,
    pair_group,
    size: int,
    shard_merge: bool | None = None,
    decode_rows: bool = False,
    plan_select=None,
):
    """``build_pooled_qsa_compressed_dcp_op`` for the prefill sequence-parallel
    graph (and, with VLLM_TPU_QSA_DECODE_TOKEN_SHARD or
    VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD, the replicated backbone): each DCP
    pair scores one token shard (``TP / size`` shards, both ranks over their
    owned groups), one TP all-gather brings every pair's local lists, and every
    rank merges all rows. Takes ``shard_index`` (the TP rank), ``dcp_rank``,
    ``kv_heads`` and ``global_selection`` keywords.

    ``shard_merge`` (default QSA_DCP_SHARD_MERGE): split the merge over the
    ranks; graphs traced with symbolic rows build the op without it.
    ``decode_rows`` (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): each shard keeps
    the decode indexer (``pooled_qsa_token_select_compressed_dcp_step``)."""
    world = int(tp_group.world_size)
    row_kwargs = {"decode_rows": True} if decode_rows else {}
    _, attend, token_select = _compressed_dcp_ops()
    _, _, _, combine = _dcp_ops()
    dcp_merge = _dcp_merge_setup()
    if shard_merge is None:
        shard_merge = _OPTIONS["QSA_DCP_SHARD_MERGE"] and not decode_rows
    # Built here, outside the traced forward: jax_op inspects the step.
    merge, attend_blocks = _shard_merge_ops() if shard_merge else (None, None)
    fast_dcp = bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)

    def run(
        *args,
        shard_index,
        dcp_rank,
        kv_heads,
        global_selection=False,
        need_selected: bool | None = None,
        **kwargs,
    ):
        qsa_plan = kwargs.pop("qsa_plan", None)
        if qsa_plan is not None and not decode_rows:
            raise ValueError("qsa_plan covers the row-shard op with decode_rows")
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        tokens, head_dim = qgate.shape[0], args[4].shape[0]
        assert tokens % (world // size) == 0, (
            f"token-sharded indexer: {tokens} rows do not split over "
            f"{world // size} DCP pairs"
        )
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=True,
            q_gather=not decode_rows,
            need_gates=dcp_merge is not None and dcp_merge[0] == "proj",
        )
        pool = args[10]
        skip_kw = {"skip_gate_out": True} if fast_dcp else {}
        if qsa_plan is not None:
            if plan_select is None:
                raise ValueError(
                    "qsa_plan needs plan_select "
                    "(build_qsa_step_plan_select_op at bind)"
                )
            updated, q, gate, lengths, req, starts, vals, pos = plan_select(
                *args,
                torch.div(shard_index, size, rounding_mode="floor"),
                dcp_rank,
                list(qsa_plan),
                shard_size=world // size,
                dcp_size=size,
                **row_kwargs,
                **skip_kw,
                **kwargs,
            )
        else:
            updated, q, gate, lengths, req, starts, vals, pos = token_select(
                *args,
                torch.div(shard_index, size, rounding_mode="floor"),
                dcp_rank,
                shard_size=world // size,
                dcp_size=size,
                **row_kwargs,
                **skip_kw,
                **kwargs,
            )
        pool.copy_(updated)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        use_local = _local_merge(global_selection)
        want_sel = (
            (not (fast_dcp and use_local))
            if need_selected is None
            else bool(need_selected)
        )
        sel_kw = {} if want_sel else {"need_selected": False}
        if merge is not None and not use_local:
            blocks = _shard_merged_blocks(
                merge,
                vals,
                pos,
                dcp_rank,
                tp_group,
                pair_group,
                size,
                tokens,
                kwargs["token_topk"] // kwargs["compress_ratio"],
            )
            # pyrefly: ignore[not-callable]
            updated, out, lse, selected = attend_blocks(
                q,
                gate,
                lengths,
                req,
                starts,
                args[14],
                args[12],
                pool,
                blocks,
                dcp_rank,
                kv_heads=kv_heads,
                compress_ratio=kwargs["compress_ratio"],
                token_topk=kwargs["token_topk"],
                dcp_size=size,
                **sel_kw,
                **attend_kwargs,
            )
        else:
            vals_pair, pos_pair = _gathered_lists(vals, pos, tp_group, size, tokens)
            updated, out, lse, selected = attend(
                q,
                gate,
                lengths,
                req,
                starts,
                args[14],
                args[12],
                pool,
                vals_pair,
                pos_pair,
                dcp_rank,
                kv_heads=kv_heads,
                compress_ratio=kwargs["compress_ratio"],
                token_topk=kwargs["token_topk"],
                dcp_size=size,
                local_merge=use_local,
                **sel_kw,
                **attend_kwargs,
            )
        pool.copy_(updated)
        return _dcp_finish(
            out,
            lse,
            qgate,
            head_dim,
            dcp_rank,
            pair_group,
            combine,
            dcp_merge,
            args[0],
        ), selected

    return run


def build_pooled_qsa_row_plain_compressed_dcp_op(pair_group, size: int):
    """``build_pooled_qsa_compressed_dcp_op`` for the graphs of a row-sharded
    module (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD) that do not take the row
    shard. Same keywords as the row-shard op
    (``build_pooled_qsa_token_shard_compressed_dcp_op`` with ``decode_rows``):
    ``shard_index`` goes through the same ``torch.div`` into the select step's
    ``shard_index`` position, just before ``dcp_rank``, so both graphs first
    use every input in the same order and their compile ranges share one input
    list."""
    _, attend, _ = _compressed_dcp_ops()
    select = _row_plain_compressed_dcp_op()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()
    fast_dcp = bool(envs.VLLM_TPU_QSA_FAST_DCP_STEP)

    def run(
        *args,
        shard_index,
        dcp_rank,
        kv_heads,
        global_selection=False,
        need_selected: bool | None = None,
        **kwargs,
    ):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        tokens, head_dim = qgate.shape[0], args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=True,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        skip_kw = {"skip_gate_out": True} if fast_dcp else {}
        updated, q, gate, lengths, req, starts, vals, pos = select(
            *args,
            torch.div(shard_index, size, rounding_mode="floor"),
            dcp_rank,
            dcp_size=size,
            **skip_kw,
            **kwargs,
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, pair_group, size, tokens)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        use_local = _local_merge(global_selection)
        want_sel = (
            (not (fast_dcp and use_local))
            if need_selected is None
            else bool(need_selected)
        )
        sel_kw = {} if want_sel else {"need_selected": False}
        updated, out, lse, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            vals_pair,
            pos_pair,
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            local_merge=use_local,
            **sel_kw,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), selected

    return run


def build_pooled_qsa_token_shard_dcp_op(tp_group, pair_group, size: int):
    """``build_pooled_qsa_token_shard_op`` with the DCP main-KV split."""
    world = int(tp_group.world_size)
    _, select, attend, combine = _dcp_ops()
    merge = _dcp_merge_setup()
    # Built here: Dynamo traces run() and does not see functools.cache hits.
    unpermute = _unpermute_op() if envs.VLLM_TPU_QSA_INDEXER_BALANCED_SHARD else None

    def run(*args, shard_index, dcp_rank, kv_heads, **kwargs):
        tokens = args[0].shape[0]
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        updated, q, gate, lengths, req, starts, blocks = select(
            *args, shard_index, dcp_rank, shard_size=world, dcp_size=size, **kwargs
        )
        pool.copy_(updated)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            _token_shard_step_order(
                _all_gather_ranks(blocks, tp_group).reshape(-1, blocks.shape[-1])[
                    :tokens
                ],
                args[11],
                args[12],
                world,
                unpermute,
            ),
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            merged=True,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), selected

    return run


def _request_dcp_ops():
    return _request_dcp_ops_cached(_union_zb_tag())


@functools.cache
def _request_dcp_ops_cached(zb_tag: str = ""):
    """O1s (VLLM_TPU_QSA_DECODE_REQUEST_SHARD): the request-shard select
    and the attend over the gathered shards, both under main-KV DCP."""
    from ..kernels.pooled_qsa import (
        pooled_qsa_request_attend_dcp_step,
        pooled_qsa_request_select_dcp_step,
    )

    select = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_request_select_dcp{zb_tag}",
        pooled_qsa_request_select_dcp_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        shard_size,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            positions.new_empty(
                (tokens // shard_size, token_topk // compress_ratio), dtype=torch.int32
            ),
        )

    attend = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_request_attend_dcp{zb_tag}",
        pooled_qsa_request_attend_dcp_step,
        donate_argnums=(7,),
    )

    @attend.register_fake
    def attend_fake(
        q,
        gate,
        lengths,
        req,
        starts,
        main_table,
        context,
        pool,
        gathered,
        dcp_rank,
        kv_heads,
        compress_ratio,
        token_topk,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens = q.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty(
                (tokens, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    return select, attend


def _request_plain_dcp_op():
    return _request_plain_dcp_op_cached(_union_zb_tag())


@functools.cache
def _request_plain_dcp_op_cached(zb_tag: str = ""):
    """O1s: the DCP step of a request-sharded module's non-request-sharded
    graphs, ``pooled_qsa_dcp`` plus an unused ``shard_index`` operand."""
    from ..kernels.pooled_qsa import pooled_qsa_request_plain_dcp_step

    plain = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_request_plain_dcp{zb_tag}",
        pooled_qsa_request_plain_dcp_step,
        donate_argnums=(10,),
    )

    @plain.register_fake
    def plain_fake(
        qgate,
        key,
        value,
        index_qk,
        nq,
        nk,
        niq,
        nik,
        positions,
        trig,
        pool,
        starts,
        context,
        ring_ids,
        main_table,
        compressed_table,
        shard_index,
        dcp_rank,
        compress_ratio,
        token_topk,
        norm_eps,
        rotary_dim,
        dcp_size=2,
        k_scale=1.0,
        v_scale=1.0,
        compressed_slot=0,
        main_slot=-1,
        max_query_len=1,
    ):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim), dtype=torch.float32),
            qgate.new_empty((tokens, heads), dtype=torch.float32),
            positions.new_empty(
                (tokens, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    return plain


def build_pooled_qsa_request_plain_dcp_op(pair_group, size: int):
    """O1s: ``build_pooled_qsa_dcp_op`` for graphs of a request-sharded module
    that do not take the request shard. Shares the input order with
    ``build_pooled_qsa_request_shard_dcp_op`` so compile ranges share one input
    list."""
    step = _request_plain_dcp_op()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, shard_index, dcp_rank, kv_heads, **kwargs):
        del kv_heads
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=False,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        updated, out, lse, selected = step(
            *args, shard_index, dcp_rank, dcp_size=size, **kwargs
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), selected

    return run


def _in_shape_variants_session() -> bool:
    sv = _shape_variants
    if sv is None:
        sv = sys.modules.get("vllm_torchtpu.compilation.shape_variants")
    return sv is not None and sv._session is not None


def request_shard_applies(
    tokens: int, slots: int, world: int, max_query_len: int, min_rows: int = 0
) -> bool:
    """Whether a graph of ``tokens`` rows over ``slots`` request slots takes
    the O1s request-sharded selection: decode-shaped (at most
    ``max_query_len`` rows per slot), ``tokens`` divisible by TP ``world``, and
    at least ``min_rows`` (0 = no gate). Static per graph."""
    if world <= 1 or max_query_len <= 0:
        return False
    compiling = torch.compiler.is_compiling()
    if compiling:
        if not _in_shape_variants_session():
            return False
    elif isinstance(tokens, torch.SymInt) or isinstance(slots, torch.SymInt):
        return False
    if slots <= 0:
        return False
    max_rows = slots * max_query_len
    if min_rows > 0 and max_rows <= min_rows:
        return False
    if compiling:
        # Half-open upper bound at the next world-aligned count strictly above
        # max_rows: exact for world-aligned counts while avoiding inclusive
        # `s0 <= max_rows` pinching into `Eq(s0, max_rows)` under TorchDynamo.
        upper_exclusive = (max_rows // world + 1) * world
        within_upper = tokens < upper_exclusive
    else:
        within_upper = tokens <= max_rows
    return bool(
        tokens >= min_rows
        and within_upper
        and tokens % world == 0
    )


def build_pooled_qsa_request_shard_dcp_op(tp_group, pair_group, size: int):
    """O1s: ``build_pooled_qsa_dcp_op`` with the decode indexer split by request
    over ``tp_group`` (VLLM_TPU_QSA_DECODE_REQUEST_SHARD)."""
    world = int(tp_group.world_size)
    select, attend = _request_dcp_ops()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, shard_index, dcp_rank, kv_heads, **kwargs):
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0] = _pair_qgate(
            qgate,
            head_dim,
            pair_group,
            dcp_rank,
            size,
            pair_major=False,
            q_gather=False,
            need_gates=merge is not None and merge[0] == "proj",
        )
        pool = args[10]
        updated, q, gate, lengths, req, starts, blocks = select(
            *args, shard_index, dcp_rank, shard_size=world, dcp_size=size, **kwargs
        )
        pool.copy_(updated)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q,
            gate,
            lengths,
            req,
            starts,
            args[14],
            args[12],
            pool,
            _all_gather_ranks(blocks, tp_group),
            dcp_rank,
            kv_heads=kv_heads,
            compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"],
            dcp_size=size,
            **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0]
        ), selected

    return run
