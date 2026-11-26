# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op boundaries for sparse attention and its native pool."""

import functools
from collections.abc import Callable

import torch
from torch_tpu._internal import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
    pooled_qsa_rows_step,
    pooled_qsa_shard_attend_rows_step,
    pooled_qsa_shard_attend_step,
    pooled_qsa_shard_merge,
    pooled_qsa_shard_pages_step,
    pooled_qsa_shard_select_rows_step,
    pooled_qsa_shard_select_step,
    pooled_qsa_shared_rows_step,
    pooled_qsa_shared_step,
    pooled_qsa_step,
    pooled_qsa_token_select_step,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import qsa_step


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
def build_pooled_qsa_nocond_op():
    """``build_pooled_qsa_op`` for VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND (q38 PSTEP-IDX):
    its own op, so the flag-off op, its schema and its kernel keys stay as they
    are. ``indexer_group_base`` (the layer's scheduling-group range) is a static
    argument, so each QSA layer gets its own exported module."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import pooled_qsa_nocond_step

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
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import pooled_qsa_select_step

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
def build_pooled_qsa_shared_op(with_rows: bool):
    """``build_pooled_qsa_op`` (``with_rows``: ``build_pooled_qsa_rows_op``)
    taking a trailing ``shared`` operand: another layer's ``selected`` for
    the attended rows, used in place of this layer's indexer selection."""
    suffix = "_rows" if with_rows else ""
    op = pallas.jax_op(
        f"qwen4_exp::pooled_qsa_shared{suffix}",
        pooled_qsa_shared_rows_step if with_rows else pooled_qsa_shared_step,
        donate_argnums=(10,),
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
            _all_gather_ranks(blocks, tp_group).reshape(tokens, -1),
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


@functools.cache
def _dcp_ops():
    """The DCP-2 main-KV ops (VLLM_TPU_QSA_MAIN_KV_DCP): the all-token step,
    the token-sharded select/attend pair, and the pair combine."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
        pooled_qsa_dcp_step,
        pooled_qsa_shard_attend_dcp_step,
        pooled_qsa_token_select_dcp_step,
    )
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import dcp_combine_step

    step = pallas.jax_op("qwen4_exp::pooled_qsa_dcp", pooled_qsa_dcp_step, donate_argnums=(10,))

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
    def step_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                  starts, context, ring_ids, main_table, compressed_table, dcp_rank,
                  compress_ratio, token_topk, norm_eps, rotary_dim, dcp_size=2, k_scale=1.0,
                  v_scale=1.0, compressed_slot=0, main_slot=-1, max_query_len=1,
                  dcp_interleave=0):
        return partial_shapes(qgate, nq, positions, pool, compress_ratio, token_topk)

    select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_token_select_dcp", pooled_qsa_token_select_dcp_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                    starts, context, ring_ids, main_table, compressed_table, shard_index,
                    dcp_rank, compress_ratio, token_topk, norm_eps, rotary_dim, shard_size,
                    dcp_size=2, k_scale=1.0, v_scale=1.0, compressed_slot=0, main_slot=-1,
                    max_query_len=1):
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
        "qwen4_exp::pooled_qsa_shard_attend_dcp", pooled_qsa_shard_attend_dcp_step,
        donate_argnums=(7,),
    )

    @attend.register_fake
    def attend_fake(q, gate, lengths, req, starts, main_table, context, pool, gathered,
                    dcp_rank, kv_heads, compress_ratio, token_topk, dcp_size=2, k_scale=1.0,
                    v_scale=1.0, main_slot=-1, max_query_len=1, merged=False):
        tokens = q.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty((tokens, token_topk + compress_ratio - 1), dtype=torch.int32),
        )

    combine = pallas.jax_op("qwen4_exp::qsa_dcp_combine", dcp_combine_step)

    @combine.register_fake
    def combine_fake(out_pair, lse_pair, gate, rank):
        return gate.new_empty(gate.shape, dtype=torch.bfloat16)

    return step, select, attend, combine


@functools.cache
def _dcp_merge_ops():
    """The VLLM_TPU_QSA_DCP_MERGE ops: the rank's reduce-scatter addend (f32
    and bf16), the merge finish, the projected share, and the check stats."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import (
        dcp_merge_check_stats_step,
        dcp_qgate_check_stats_step,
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
        return gate.new_empty(gate.shape, dtype=torch.bfloat16)

    share = pallas.jax_op("qwen4_exp::qsa_dcp_merge_proj_share", dcp_merge_proj_share_step)

    @share.register_fake
    def share_fake(out, lse, lse_all, gate_all):
        return gate_all.new_empty(gate_all.shape, dtype=torch.bfloat16)

    stats = pallas.jax_op("qwen4_exp::qsa_dcp_merge_check_stats", dcp_merge_check_stats_step)

    @stats.register_fake
    def stats_fake(new, old, lse_all):
        return new.new_empty((8,), dtype=torch.float32)

    qgate_stats = pallas.jax_op("qwen4_exp::qsa_dcp_qgate_check_stats", dcp_qgate_check_stats_step)

    @qgate_stats.register_fake
    def qgate_stats_fake(new, old, head_dim):
        return new.new_empty((8,), dtype=torch.float32)

    return scale, scale_bf16, finish, share, stats, qgate_stats


def _dcp_merge_setup():
    """``(mode, ops)`` for ``_dcp_finish`` under VLLM_TPU_QSA_DCP_MERGE or
    VLLM_TPU_QSA_DCP_MERGE_CHECK (mode "check"), else None. Called when an op
    is built: dynamo cannot trace the ops' construction inside a forward."""
    if envs.VLLM_TPU_QSA_DCP_MERGE_CHECK:
        return "check", _dcp_merge_ops()
    if envs.VLLM_TPU_QSA_DCP_MERGE:
        return envs.VLLM_TPU_QSA_DCP_MERGE, _dcp_merge_ops()
    return None


def _pair_qgate(qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim):
    """This rank's and the DCP group's query/gate rows (heads in group-rank
    order), and the check row for ``_dcp_finish`` (None outside check mode).

    ``group_qgate`` (VLLM_TPU_QSA_DCP_LOCAL_QGATE): ``qgate`` is already the
    group's [T, S * H * 2D], projected locally with the group's q_proj rows, and
    this rank's [T, H * 2D] is its block ``dcp_rank``; otherwise ``qgate`` is
    this rank's and the group's is all-gathered. Pops ``qgate_check`` from
    ``kwargs``: under VLLM_TPU_QSA_DCP_MERGE_CHECK the locally projected group
    rows, compared with the all-gathered ones (which the step then uses).
    """
    qgate_check = kwargs.pop("qgate_check", None)
    if group_qgate:
        tokens = qgate.shape[0]
        own = qgate.reshape(tokens, size, -1).index_select(1, dcp_rank.reshape(1).long())
        return own.reshape(tokens, -1), qgate, None
    gathered = pair_group.all_gather(qgate.contiguous(), dim=-1)
    if qgate_check is None or merge is None:
        return qgate, gathered, None
    stats = merge[1][5](qgate_check, gathered, head_dim=head_dim)
    return qgate, gathered, stats.unsqueeze(0)


def _reduce_scatter_heads(addends, pair_group):
    """Sum ``[S, T, H, D]`` addends over the group; rank ``r`` gets block ``r``."""
    size, tokens, heads, dim = addends.shape
    return pair_group.reduce_scatter(addends.reshape(size * tokens, heads, dim), dim=0)


def _dcp_finish(
    out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge=None, qgate_all=None,
    check=None, extra=None,
):
    """Merge the group's partial attention for this rank's heads.

    ``extra`` ([1, 8], check mode only): the local q/gate check row
    (``_pair_qgate``), folded into ``check``'s last row.

    ``out`` [T, S * H, D] and ``lse`` [T, S * H] are this rank's partials over
    the group's heads; ``qgate`` [T, H * 2D] this rank's query and gate rows.
    VLLM_TPU_QSA_DCP_MERGE picks the collectives: unset, all-gather the
    partials and LSEs and combine; "rs" / "rs_bf16", all-gather the LSEs and
    reduce-scatter the weighted partials; "proj", return this rank's share of
    the gated merge of all S * H heads, [T, S * H * D] (``qgate_all``, the
    group's ``qgate`` rows, gives their gates), for a projection over those
    heads whose TP sum adds the shares. ``merge`` is ``_dcp_merge_setup()``.
    ``check`` (an f32 [4, 8] buffer, VLLM_TPU_QSA_DCP_MERGE_CHECK): return the
    all-gather merge, and fold the rs, rs_bf16 and proj merges' disagreement
    with it into the buffer's rows.
    """
    tokens = qgate.shape[0]
    heads = qgate.shape[1] // (2 * head_dim)
    gate = qgate.reshape(tokens, heads, 2 * head_dim)[..., head_dim:]
    if merge is None or (merge[0] == "check" and check is None):
        out_pair = pair_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
        lse_pair = pair_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        return combine(out_pair, lse_pair, gate, dcp_rank).reshape(tokens, heads * head_dim)
    mode, (scale, scale_bf16, finish, share, stats, qgate_stats) = merge
    lse_all = pair_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
    size = int(lse_all.shape[0])

    def shares():
        assert qgate_all is not None, "the proj merge needs the group's gates"
        gate_all = qgate_all.reshape(tokens, size * heads, 2 * head_dim)[..., head_dim:]
        return share(out, lse, lse_all, gate_all)

    def reduce_scattered(addend):
        summed = _reduce_scatter_heads(addend(out, lse, lse_all), pair_group)
        return finish(summed, lse_all, gate, dcp_rank)

    if mode != "check":
        if mode == "proj":
            return shares().reshape(tokens, size * heads * head_dim)
        merged = reduce_scattered(scale_bf16 if mode == "rs_bf16" else scale)
        return merged.reshape(tokens, heads * head_dim)
    out_pair = pair_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
    merged = combine(out_pair, lse_all, gate, dcp_rank)
    # The proj path adds the shares after projecting them; here the group's
    # shares of this rank's heads are added before, in f32.
    proj_heads = _reduce_scatter_heads(
        shares().float().reshape(tokens, size, heads, head_dim).transpose(0, 1),
        pair_group,
    ).to(torch.bfloat16)
    rows = torch.stack(
        [
            stats(reduce_scattered(scale), merged, lse_all),
            stats(reduce_scattered(scale_bf16), merged, lse_all),
            stats(proj_heads, merged, lse_all),
        ]
    )
    # Row 3 (local q/gate) stays zero when the layer projects no group q/gate.
    rows = torch.cat([rows, extra if extra is not None else torch.zeros_like(rows[:1])])
    check.copy_(
        torch.cat([torch.maximum(check[:, :6], rows[:, :6]), check[:, 6:] + rows[:, 6:]], dim=1)
    )
    return merged.reshape(tokens, heads * head_dim)


@functools.cache
def _pcp_combine_op():
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pcp_combine_step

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
        return combine(out_pair, lse_pair, gate).reshape(tokens, heads * head_dim), blocks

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
            q, gate, lengths, req, starts, args[14], args[12], pool, vals_pair, pos_pair,
            dcp_rank, kv_heads=kv_heads, compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"], dcp_size=size, dcp_interleave=interleave,
            **attend_kwargs,
        )
        pool.copy_(updated)
        qg = qgate.reshape(tokens, heads, 2 * head_dim)[..., head_dim:]
        out_pair = pcp_group.all_gather(out.unsqueeze(0).contiguous(), dim=0)
        lse_pair = pcp_group.all_gather(lse.unsqueeze(0).contiguous(), dim=0)
        return combine(out_pair, lse_pair, qg).reshape(tokens, heads * head_dim), selected

    return run


def build_pooled_qsa_dcp_op(pair_group, size: int):
    """``build_pooled_qsa_op`` with the main KV split over ``pair_group``
    (VLLM_TPU_QSA_MAIN_KV_DCP): the pair's q heads are gathered, each rank
    attends its owned main-KV rows for all of them, and ``dcp_combine`` merges
    this rank's heads. Takes a trailing ``dcp_rank`` (int32 ``[1]``) keyword."""
    step, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, dcp_rank, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
        )
        updated, out, lse, blocks = step(*args, dcp_rank, dcp_size=size, **kwargs)
        args[10].copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0], check,
            extra,
        ), blocks

    return run



@functools.cache
def _dcp_draft_ops():
    """The MTP draft's DCP steps (VLLM_TPU_QSA_MTP_KV_DCP): ``rows``, ``shared``
    and ``shared_rows``, each returning ``(pool, out, lse, selected)``."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
        pooled_qsa_rows_dcp_step,
        pooled_qsa_shared_dcp_step,
        pooled_qsa_shared_rows_dcp_step,
    )

    def shapes(qgate, nq, positions, pool, rows, compress_ratio, token_topk):
        head_dim = nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        return (
            torch.empty_like(pool),
            qgate.new_empty((rows, heads, head_dim), dtype=torch.float32),
            qgate.new_empty((rows, heads), dtype=torch.float32),
            positions.new_empty(
                (rows, token_topk + compress_ratio - 1), dtype=torch.int32
            ),
        )

    rows_op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_rows_dcp", pooled_qsa_rows_dcp_step, donate_argnums=(10,)
    )

    @rows_op.register_fake
    def rows_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                  starts, context, ring_ids, main_table, compressed_table, rows, dcp_rank,
                  compress_ratio, token_topk, norm_eps, rotary_dim, dcp_size=2, k_scale=1.0,
                  v_scale=1.0, compressed_slot=0, main_slot=-1, max_query_len=1):
        return shapes(qgate, nq, positions, pool, rows.shape[0], compress_ratio, token_topk)

    shared_op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_shared_dcp", pooled_qsa_shared_dcp_step, donate_argnums=(10,)
    )

    @shared_op.register_fake
    def shared_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                    starts, context, ring_ids, main_table, compressed_table, shared, dcp_rank,
                    compress_ratio, token_topk, norm_eps, rotary_dim, dcp_size=2, k_scale=1.0,
                    v_scale=1.0, compressed_slot=0, main_slot=-1, max_query_len=1, compressed_dcp=False,
                    indexer_writes=True):
        return shapes(qgate, nq, positions, pool, shared.shape[0], compress_ratio, token_topk)

    shared_rows_op = pallas.jax_op(
        "qwen4_exp::pooled_qsa_shared_rows_dcp", pooled_qsa_shared_rows_dcp_step,
        donate_argnums=(10,),
    )

    @shared_rows_op.register_fake
    def shared_rows_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig,
                         pool, starts, context, ring_ids, main_table, compressed_table, rows,
                         shared, dcp_rank, compress_ratio, token_topk, norm_eps, rotary_dim,
                         dcp_size=2, k_scale=1.0, v_scale=1.0, compressed_slot=0,
                         main_slot=-1, max_query_len=1, compressed_dcp=False,
                         indexer_writes=True):
        return shapes(qgate, nq, positions, pool, shared.shape[0], compress_ratio, token_topk)

    return rows_op, shared_op, shared_rows_op


def build_pooled_qsa_draft_dcp_op(pair_group, size: int, *, shared: bool, with_rows: bool):
    """The MTP draft's ops under VLLM_TPU_QSA_MTP_KV_DCP, as
    ``build_pooled_qsa_rows_op`` (``with_rows``, not ``shared``) or
    ``build_pooled_qsa_shared_op(with_rows)`` (``shared``), with the main KV
    split over ``pair_group`` like ``build_pooled_qsa_dcp_op``. Takes a
    trailing ``dcp_rank`` (int32 ``[1]``) keyword."""
    assert shared or with_rows, "the all-token draft step is build_pooled_qsa_dcp_op"
    rows_op, shared_op, shared_rows_op = _dcp_draft_ops()
    step = (shared_rows_op if with_rows else shared_op) if shared else rows_op
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()
    extra = int(with_rows) + int(shared)
    ints = (8, 11, 12, 13, 14, 15) + tuple(range(16, 16 + extra))

    def run(*args, dcp_rank, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        args = list(args)
        for index in ints:
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
        )
        updated, out, lse, blocks = step(*args, dcp_rank, dcp_size=size, **kwargs)
        args[10].copy_(updated)
        # The combine gates each attended row with its token's gate.
        picked = args[16].clamp_min(0) if with_rows else None
        gate_rows = qgate[picked] if with_rows else qgate
        gate_all = None
        if merge is not None and (check is not None or merge[0] == "proj"):
            gate_all = args[0][picked] if with_rows else args[0]
        return _dcp_finish(
            out, lse, gate_rows, head_dim, dcp_rank, pair_group, combine, merge, gate_all, check,
            extra,
        ), blocks

    return run


@functools.cache
def _compressed_dcp_ops():
    """VLLM_TPU_QSA_COMPRESSED_DCP: the owned-group select step and the
    merge-and-attend step around the pair's gather of local top-k lists."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
        pooled_qsa_compressed_dcp_attend_step,
        pooled_qsa_compressed_dcp_select_step,
        pooled_qsa_token_select_compressed_dcp_step,
    )

    select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_select", pooled_qsa_compressed_dcp_select_step,
        donate_argnums=(10,),
    )

    @select.register_fake
    def select_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                    starts, context, ring_ids, main_table, compressed_table, dcp_rank,
                    compress_ratio, token_topk, norm_eps, rotary_dim, dcp_size=2, k_scale=1.0,
                    v_scale=1.0, compressed_slot=0, main_slot=-1, max_query_len=1,
                    dcp_interleave=0):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        k = token_topk // compress_ratio
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((tokens, k), dtype=torch.float32),
            positions.new_empty((tokens, k), dtype=torch.int32),
        )

    attend = pallas.jax_op(
        "qwen4_exp::pooled_qsa_compressed_dcp_attend", pooled_qsa_compressed_dcp_attend_step,
        donate_argnums=(7,),
    )

    @attend.register_fake
    def attend_fake(q, gate, lengths, req, starts, main_table, context, pool, vals_pair,
                    pos_pair, dcp_rank, kv_heads, compress_ratio, token_topk, dcp_size=2,
                    k_scale=1.0, v_scale=1.0, main_slot=-1, max_query_len=1,
                    dcp_interleave=0, local_merge=False):
        tokens = q.shape[0]
        return (
            torch.empty_like(pool),
            q.new_empty((tokens, q.shape[1], q.shape[2]), dtype=torch.float32),
            q.new_empty((tokens, q.shape[1]), dtype=torch.float32),
            lengths.new_empty((tokens, token_topk + compress_ratio - 1), dtype=torch.int32),
        )

    token_select = pallas.jax_op(
        "qwen4_exp::pooled_qsa_token_select_compressed_dcp",
        pooled_qsa_token_select_compressed_dcp_step,
        donate_argnums=(10,),
    )

    @token_select.register_fake
    def token_select_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig,
                          pool, starts, context, ring_ids, main_table, compressed_table,
                          shard_index, dcp_rank, compress_ratio, token_topk, norm_eps,
                          rotary_dim, shard_size, dcp_size=2, k_scale=1.0, v_scale=1.0,
                          compressed_slot=0, main_slot=-1, max_query_len=1, decode_rows=False):
        out = select_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig,
                          pool, starts, context, ring_ids, main_table, compressed_table,
                          dcp_rank, compress_ratio, token_topk, norm_eps, rotary_dim)
        rows = qgate.shape[0] // shard_size
        return (*out[:6], out[6][:rows], out[7][:rows])

    return select, attend, token_select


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
    """q38 QSAGLUE-2 (VLLM_TPU_QSA_STEP_PLAN, default off): the per-step plan op
    and the row-shard select op that consumes it (``qsa_step_plan``). Built only
    when the key is on; the default ops are untouched."""
    import jax

    from vllm_torchtpu.kernels.qwen4_exp import qsa_step_plan
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
        pooled_qsa_token_select_compressed_dcp_plan_step,
    )

    import fractions
    import operator

    plan_op = pallas.jax_op("qwen4_exp::qsa_step_plan", qsa_step_plan.qsa_step_plan_step)

    # q38 QSAGLUE-6 (U1): the plan's layout for concrete operand shapes, i.e. the
    # real builder under jax.eval_shape (ints only), cached across fake calls.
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
                tuple((tuple(int(n) for n in spec.shape), spec.dtype) for spec in specs),
            )
        return layouts[key]

    @plan_op.register_fake
    def plan_fake(starts, context, positions, pool, compressed_table, shard_index, dcp_rank,
                  compress_ratio, token_topk, shard_size, dcp_size, compressed_slot,
                  main_slot, max_query_len, index_heads, index_dim):
        """The plan's leaves (shapes only).

        q38 QSAGLUE-6 (U1): under the served Dynamo trace the token dim
        (``positions`` dim 0) is a SymInt. It is never converted to int here:
        jax.ShapeDtypeStruct would int() it, which specializes the trace to the
        example bucket (torch_tpu's default fake refuses SymInt dims for the same
        reason, pallas.py fake_fn). Instead the layout is the real builder's at
        the trace's example token count (the SymInt's backed hint, ``node.hint``:
        no guard) and at nearby
        counts (+-1, +-2 steps of 8 rows per shard) that give the same layout;
        each leaf dim is a constant or ``(p * tokens + c) // q``, exact at every
        probe including the example count, else this raises (fail closed)."""
        operands = (starts, context, positions, pool, compressed_table, shard_index, dcp_rank)
        statics = (
            ("compress_ratio", compress_ratio), ("token_topk", token_topk),
            ("shard_size", shard_size), ("dcp_size", dcp_size),
            ("compressed_slot", compressed_slot), ("main_slot", main_slot),
            ("max_query_len", max_query_len), ("index_heads", index_heads),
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
                    shape, dtype=torch.bool if dtype == jax.numpy.bool_ else torch.int32
                )
                for shape, dtype in leaves
            ]

        if not isinstance(tokens, torch.SymInt):
            return empties(layout(shapes_at(tokens), dtypes, statics)[1])
        # q38 QSAGLUE-8 (U1 fix2): torch 2.13.0 has no symbolic_shapes.hint_int
        # (p2fr ImportError). The example count is the backed SymInt's hint, read
        # as torch_tpu's dynamic-shape passes read it (``val.node.hint``; no
        # guard). An unbacked dim (hint None) or a non-integer hint fails closed.
        hint = getattr(getattr(tokens, "node", None), "hint", None)
        if hint is None or isinstance(hint, bool):
            raise RuntimeError(
                f"step plan fake: token dim {tokens!r} has no backed hint (node.hint); "
                "the plan layout needs the trace's example token count"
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
                f"step plan fake: {len(points) - 1} probe token count(s) near {hint} give "
                "this bucket's plan layout; 2 are needed to keep the token dim symbolic"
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
    def select_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                    starts, context, ring_ids, main_table, compressed_table, shard_index,
                    dcp_rank, plan, compress_ratio, token_topk, norm_eps, rotary_dim,
                    shard_size, dcp_size=2, k_scale=1.0, v_scale=1.0, compressed_slot=0,
                    main_slot=-1, max_query_len=1, decode_rows=False):
        # pooled_qsa_token_select_compressed_dcp's outputs (the plan changes none).
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        k = token_topk // compress_ratio
        rows = tokens // shard_size
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((rows, k), dtype=torch.float32),
            positions.new_empty((rows, k), dtype=torch.int32),
        )

    return plan_op, select


def build_qsa_step_plan_op():
    """q38 QSAGLUE-2: ``plan(starts, context, positions, pool, compressed_table,
    pair_shard, dcp_rank, **statics)`` -> the step plan's tensors (a list), for
    the ``qsa_plan`` keyword of the row-shard op
    (``build_pooled_qsa_token_shard_compressed_dcp_op`` with ``decode_rows``)."""
    plan_op, _ = _step_plan_ops()

    def plan(starts, context, positions, pool, compressed_table, pair_shard, dcp_rank,
             **statics):
        return plan_op(
            starts.to(torch.int32), context.to(torch.int32), positions.to(torch.int32),
            pool, compressed_table.to(torch.int32), pair_shard, dcp_rank, **statics,
        )

    return plan


def build_qsa_step_plan_select_op():
    """q38 QSAGLUE-8 (U3, VLLM_TPU_QSA_STEP_PLAN): the row-shard select op that
    consumes the step plan (``_step_plan_ops``' second op), for the
    ``plan_select`` argument of ``build_pooled_qsa_token_shard_compressed_dcp_op``.
    Called when the layer binds (eager), like ``build_qsa_step_plan_op``: dynamo
    ignores the functools.cache wrapper and would re-trace the op's construction
    (pallas.jax_op) if a forward called ``_step_plan_ops``."""
    _, select = _step_plan_ops()
    return select


@functools.cache
def _row_plain_compressed_dcp_op():
    """q38 BLSTACK-IDX (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): the owned-group
    select step of a row-sharded module's graphs that do not take the row shard,
    with an unused ``shard_index`` operand where the row-shard select takes it
    (``pooled_qsa_row_plain_compressed_dcp_step``)."""
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import (
        pooled_qsa_row_plain_compressed_dcp_step,
    )

    plain = pallas.jax_op(
        "qwen4_exp::pooled_qsa_row_plain_compressed_dcp",
        pooled_qsa_row_plain_compressed_dcp_step,
        donate_argnums=(10,),
    )

    @plain.register_fake
    def plain_fake(qgate, key, value, index_qk, nq, nk, niq, nik, positions, trig, pool,
                   starts, context, ring_ids, main_table, compressed_table, shard_index,
                   dcp_rank, compress_ratio, token_topk, norm_eps, rotary_dim, dcp_size=2,
                   k_scale=1.0, v_scale=1.0, compressed_slot=0, main_slot=-1, max_query_len=1):
        tokens, head_dim = qgate.shape[0], nq.shape[0]
        heads = qgate.shape[1] // (2 * head_dim)
        k = token_topk // compress_ratio
        return (
            torch.empty_like(pool),
            qgate.new_empty((tokens, heads, head_dim)),
            qgate.new_empty((tokens, heads, head_dim)),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((tokens,), dtype=torch.int32),
            positions.new_empty((starts.shape[0],), dtype=torch.int32),
            qgate.new_empty((tokens, k), dtype=torch.float32),
            positions.new_empty((tokens, k), dtype=torch.int32),
        )

    return plain


def _gathered_lists(vals, pos, group, size, tokens):
    """``[size, tokens, k]`` lists per pair rank from a ``group`` all-gather:
    rank ``r`` = pair ``r // size``'s DCP rank ``r % size``, each holding its
    pair's token shard (one shard for the whole step when ``group`` is the
    pair). Under VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER one all-gather
    carries both lists: the values' f32 bits and the group ids side by side
    in one int32 ``[T, 2k]`` buffer."""
    from vllm_torchtpu import envs

    k = vals.shape[-1]

    def gather(x):
        width = x.shape[-1]
        g = group.all_gather(x.unsqueeze(0).contiguous(), dim=0)
        g = g.reshape(-1, size, *x.shape).permute(1, 0, 2, 3)
        return g.reshape(size, -1, width)[:, :tokens]

    if envs.VLLM_TPU_QSA_COMPRESSED_DCP_PACKED_GATHER:
        assert vals.dtype == torch.float32 and pos.dtype == torch.int32, (vals.dtype, pos.dtype)
        both = gather(torch.cat((vals.contiguous().view(torch.int32), pos), dim=-1))
        return both[..., :k].contiguous().view(torch.float32), both[..., k:]
    return gather(vals), gather(pos)


def _local_merge(global_selection: bool) -> bool:
    """VLLM_TPU_QSA_COMPRESSED_DCP_LOCAL_MERGE, unless the caller needs the
    whole selection back (the MTP draft's shared-selection source)."""
    from vllm_torchtpu import envs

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

    def run(*args, dcp_rank, kv_heads, global_selection=False, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
        )
        pool = args[10]
        updated, q, gate, lengths, req, starts, vals, pos = select(
            *args, dcp_rank, dcp_size=size, **kwargs
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, pair_group, size, qgate.shape[0])
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q, gate, lengths, req, starts, args[14], args[12], pool, vals_pair, pos_pair,
            dcp_rank, kv_heads=kv_heads, compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"], dcp_size=size,
            local_merge=_local_merge(global_selection), **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0], check,
            extra,
        ), selected

    return run


def build_pooled_qsa_token_shard_compressed_dcp_op(
    tp_group, pair_group, size: int, decode_rows: bool = False, plan_select=None
):
    """``build_pooled_qsa_compressed_dcp_op`` for the prefill sequence-parallel
    graph: each DCP pair scores one token shard (``TP / size`` shards, both
    ranks over their owned groups), one TP all-gather brings every pair's
    local lists, and every rank merges all rows. Takes ``shard_index`` (the
    TP rank), ``dcp_rank``, ``kv_heads`` and ``global_selection`` keywords.

    ``decode_rows`` (q38 BLSTACK-IDX, VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD): the
    same op on the target layers' decode / verify-shaped graphs; each shard
    keeps the decode indexer (``pooled_qsa_token_select_compressed_dcp_step``).

    ``plan_select`` (q38 QSAGLUE-8 U3, VLLM_TPU_QSA_STEP_PLAN): the plan's select
    op from ``build_qsa_step_plan_select_op``, built at bind time. A call with
    ``qsa_plan`` runs it and raises without it; no op is built in a forward."""
    world = int(tp_group.world_size)
    row_kwargs = {"decode_rows": True} if decode_rows else {}
    _, attend, token_select = _compressed_dcp_ops()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, shard_index, dcp_rank, kv_heads, global_selection=False, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        # q38 QSAGLUE-2 (VLLM_TPU_QSA_STEP_PLAN): the step plan's tensors, only
        # on decode-shaped graphs (decode_rows) whose plan the caller built.
        qsa_plan = kwargs.pop("qsa_plan", None)
        if qsa_plan is not None and not decode_rows:
            raise ValueError("qsa_plan covers the row-shard op with decode_rows")
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        tokens, head_dim = qgate.shape[0], args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
        )
        pool = args[10]
        if qsa_plan is not None:
            # q38 QSAGLUE-8 (U3): the select op bound at build time (plan_select),
            # never the cached op builder here: this runs inside the compiled forward.
            if plan_select is None:
                raise ValueError(
                    "qsa_plan needs plan_select (build_qsa_step_plan_select_op at bind)"
                )
            updated, q, gate, lengths, req, starts, vals, pos = plan_select(
                *args, torch.div(shard_index, size, rounding_mode="floor"), dcp_rank,
                list(qsa_plan), shard_size=world // size, dcp_size=size, **row_kwargs,
                **kwargs,
            )
        else:
            updated, q, gate, lengths, req, starts, vals, pos = token_select(
                *args, torch.div(shard_index, size, rounding_mode="floor"), dcp_rank,
                shard_size=world // size, dcp_size=size, **row_kwargs, **kwargs,
            )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, tp_group, size, tokens)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q, gate, lengths, req, starts, args[14], args[12], pool, vals_pair, pos_pair,
            dcp_rank, kv_heads=kv_heads, compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"], dcp_size=size,
            local_merge=_local_merge(global_selection), **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0], check,
            extra,
        ), selected

    return run

def build_pooled_qsa_row_plain_compressed_dcp_op(pair_group, size: int):
    """q38 BLSTACK-IDX: ``build_pooled_qsa_compressed_dcp_op`` for the graphs
    of a row-sharded module (VLLM_TPU_QSA_COMPRESSED_DCP_ROW_SHARD) that do not
    take the row shard. Same keywords as the row-shard op
    (``build_pooled_qsa_token_shard_compressed_dcp_op`` with ``decode_rows``):
    ``shard_index`` goes through the same ``torch.div`` into the select step's
    ``shard_index`` position, just before ``dcp_rank``, so both graphs first
    use every input in the same order and their compile ranges share one input
    list (``shape_variants``)."""
    _, attend, _ = _compressed_dcp_ops()
    select = _row_plain_compressed_dcp_op()
    _, _, _, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, shard_index, dcp_rank, kv_heads, global_selection=False, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        tokens, head_dim = qgate.shape[0], args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
        )
        pool = args[10]
        updated, q, gate, lengths, req, starts, vals, pos = select(
            *args, torch.div(shard_index, size, rounding_mode="floor"), dcp_rank,
            dcp_size=size, **kwargs,
        )
        pool.copy_(updated)
        vals_pair, pos_pair = _gathered_lists(vals, pos, pair_group, size, tokens)
        attend_kwargs = {
            name: kwargs[name]
            for name in ("k_scale", "v_scale", "main_slot", "max_query_len")
            if name in kwargs
        }
        updated, out, lse, selected = attend(
            q, gate, lengths, req, starts, args[14], args[12], pool, vals_pair, pos_pair,
            dcp_rank, kv_heads=kv_heads, compress_ratio=kwargs["compress_ratio"],
            token_topk=kwargs["token_topk"], dcp_size=size,
            local_merge=_local_merge(global_selection), **attend_kwargs,
        )
        pool.copy_(updated)
        return _dcp_finish(
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0], check,
            extra,
        ), selected

    return run


def build_pooled_qsa_token_shard_dcp_op(tp_group, pair_group, size: int):
    """``build_pooled_qsa_token_shard_op`` with the DCP main-KV split."""
    world = int(tp_group.world_size)
    _, select, attend, combine = _dcp_ops()
    merge = _dcp_merge_setup()

    def run(*args, shard_index, dcp_rank, kv_heads, **kwargs):
        check = kwargs.pop("merge_check", None)
        group_qgate = kwargs.pop("group_qgate", False)
        tokens = args[0].shape[0]
        args = list(args)
        for index in (8, 11, 12, 13, 14, 15):
            args[index] = args[index].to(torch.int32)
        qgate = args[0]
        head_dim = args[4].shape[0]
        qgate, args[0], extra = _pair_qgate(
            qgate, pair_group, dcp_rank, size, group_qgate, kwargs, merge, head_dim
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
            _all_gather_ranks(blocks, tp_group).reshape(-1, blocks.shape[-1])[:tokens],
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
            out, lse, qgate, head_dim, dcp_rank, pair_group, combine, merge, args[0], check,
            extra,
        ), selected

    return run
