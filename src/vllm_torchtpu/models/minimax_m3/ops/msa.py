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
"""Torch entry point for the JAX MSA forward."""

import functools
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import torch
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import dcp_pack
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_dcp_gather,
    msa_dcp_heads,
    msa_dcp_owner_write,
    msa_fp4,
    msa_indexer,
    msa_prefill_pairs,
    msa_write,
    sp_quant_rows,
)

_KV_CACHE_ARG = 5
_INDEX_CACHE_ARG = 6
_SHARD_KV_CACHE_ARG = 4
_SHARD_INDEX_CACHE_ARG = 5
# 4-bit caches (`msa_fp4`): the scale cache follows the index cache.
_SCALE_CACHE_ARG = 7
_DCP_SCALE_CACHE_ARG = 6

logger = init_logger(__name__)


def _packed_merge(num_tokens: int) -> bool:
    """Whether a DCP step of `num_tokens` merges with one packed all-to-all
    (``TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS``). Compared while tracing:
    the backbone is re-traced per token-bucket group."""
    return 0 < num_tokens <= envs.TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS


def _packed_gather(num_tokens: int) -> bool:
    """Whether a DCP step of `num_tokens` gathers its query heads and
    candidates in one all-gather (``TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS``)."""
    return 0 < num_tokens <= envs.TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS


# The packed merge's XLA fusion fence, built by the op builder: building a
# `pallas.jax_op` inside the compiled forward fails under Dynamo.
_FENCE: list[Callable[[torch.Tensor], torch.Tensor] | None] = [None]


def _log_packed_collectives() -> None:
    """Once per process, from the op builders (outside the traced forward:
    a logging call under Dynamo breaks the graph); also builds `_FENCE`."""
    merge = envs.TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS
    gather = envs.TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS
    if merge and _FENCE[0] is None:
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_op,
        )

        _FENCE[0] = optimization_barrier_op()
    if merge:
        logger.info_once(
            "TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS=%d: MSA DCP partials merge "
            "with one packed all-to-all on steps of at most %d tokens.",
            merge,
            merge,
        )
    if envs.TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT:
        logger.info_once(
            "TPU_MINIMAX_M3_DCP_MERGE_LANE_SELECT=1 on: MSA DCP candidate merge "
            "selects each slot with a lane-axis max."
        )
    if gather:
        logger.info_once(
            "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS=%d: MSA DCP query heads "
            "and candidates share one all-gather on steps of at most %d tokens.",
            gather,
            gather,
        )


def _packed_collectives_enabled() -> bool:
    """Whether either packed DCP collective env is set (fixed per process)."""
    return bool(
        envs.TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS
        or envs.TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS
    )


def kv_first_step(num_tokens: int) -> bool:
    """Whether an SP step of `num_tokens` projects qkv's KV columns before the
    query ones (``TPU_MINIMAX_M3_SP_KV_FIRST_MIN_TOKENS``), so the group KV
    all-gather can run under the query product. Compared while tracing."""
    first = envs.TPU_MINIMAX_M3_SP_KV_FIRST_MIN_TOKENS
    return 0 < first <= num_tokens


def _packed_step(num_tokens: int) -> bool:
    """Whether a one-KV-head DCP step of `num_tokens` takes a packed DCP
    collective, and so the separate attend + `merge_head_partials` instead of
    the fused `msa_dcp.attend_and_merge`."""
    return _packed_gather(num_tokens) or _packed_merge(num_tokens)


@functools.cache
def get_msa_op(
    sm_scale: float, topk: int, init_blocks: int, local_blocks: int, fp4: bool = False
) -> Callable[..., torch.Tensor]:
    """Build (once per config) the op that runs `msa.msa_forward` in place.

    Built eagerly from module `__init__`: `pallas.jax_op` inspects the
    function signature, which Dynamo cannot trace inside a compiled forward.
    With `fp4` (4-bit caches, `msa_fp4`) the op also takes and updates the
    layer's ``scale_cache``.
    """
    if fp4:
        return _get_msa_fp4_op(sm_scale, topk, init_blocks, local_blocks)

    def _msa_jax(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return msa.msa_forward(
            q,
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            sm_scale=sm_scale,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )

    op_name = (
        f"pallas::minimax_m3_msa_t{topk}_i{init_blocks}_l{local_blocks}"
        f"_s{sm_scale:.8f}".replace(".", "p")
    )
    jax_op = pallas.jax_op(
        op_name, _msa_jax, donate_argnums=(_KV_CACHE_ARG, _INDEX_CACHE_ARG)
    )

    def _fake(q, k, v, index_q, index_k, kv_cache, index_cache, *args):
        return (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            (torch.empty_like(q)),
        )

    jax_op.register_fake(_fake)

    def op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        new_kv_cache, new_index_cache, out = jax_op(
            q,
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            metadata.request_distribution,
        )
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        return out

    return op


def _get_msa_fp4_op(
    sm_scale: float, topk: int, init_blocks: int, local_blocks: int
) -> Callable[..., torch.Tensor]:
    def _msa_jax(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return msa.msa_forward(
            q,
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            sm_scale=sm_scale,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            scale_cache=scale_cache,
        )

    op_name = (
        f"pallas::minimax_m3_msa_fp4_t{topk}_i{init_blocks}_l{local_blocks}"
        f"_s{sm_scale:.8f}".replace(".", "p")
    )
    jax_op = pallas.jax_op(
        op_name,
        _msa_jax,
        donate_argnums=(_KV_CACHE_ARG, _INDEX_CACHE_ARG, _SCALE_CACHE_ARG),
    )

    def _fake(q, k, v, index_q, index_k, kv_cache, index_cache, scale_cache, *args):
        return (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            torch.empty_like(scale_cache),
            torch.empty_like(q),
        )

    jax_op.register_fake(_fake)

    def op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        metadata: AttentionMetadata,
        *,
        scale_cache: torch.Tensor,
    ) -> torch.Tensor:
        new_kv_cache, new_index_cache, new_scale_cache, out = jax_op(
            q,
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            metadata.request_distribution,
        )
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        scale_cache.copy_(new_scale_cache)
        return out

    return op


@functools.cache
def get_msa_sharded_op(
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    rank: int,
    shards: int,
) -> Callable[..., torch.Tensor]:
    """`get_msa_op` for an index cache sharded over the tensor-parallel group.

    Two JAX ops around one all-to-all: the first writes K/V and this rank's
    index keys and scores every index head on them; the all-to-all brings
    each rank the per-rank partials of its own head, whose max is the exact
    block score; the second selects blocks and attends. ``index_q`` passed
    to the op holds all ``shards`` heads.
    """

    def _score_jax(
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return msa.msa_write_and_score_sharded(
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            rank=rank,
            shards=shards,
        )

    def _attend_jax(
        q: jax.Array,
        kv_cache: jax.Array,
        scores: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
    ) -> jax.Array:
        return msa.msa_attend_sharded(
            q,
            kv_cache,
            scores,
            seq_lens,
            block_tables,
            query_start_loc,
            sm_scale=sm_scale,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )

    suffix = (
        f"t{topk}_i{init_blocks}_l{local_blocks}_s{sm_scale:.8f}_r{rank}of{shards}"
    ).replace(".", "p")
    score_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_shard_score_{suffix}",
        _score_jax,
        donate_argnums=(_SHARD_KV_CACHE_ARG, _SHARD_INDEX_CACHE_ARG),
    )
    attend_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_shard_attend_{suffix}", _attend_jax
    )

    def _score_fake(
        k, v, index_q, index_k, kv_cache, index_cache, seq_lens, block_tables, *args
    ):
        # block_scores pads both tile classes to the wider page-group multiple.
        pages_per_seq = block_tables.shape[0] // seq_lens.shape[0]
        padded_pages = max(
            -(-pages_per_seq // step) * step
            for step in (
                msa_indexer.DEFAULT_PAGES_PER_STEP,
                msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP,
            )
        )
        return (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            torch.empty(
                (shards, k.shape[0], padded_pages), dtype=torch.float32, device=k.device
            ),
        )

    score_op.register_fake(_score_fake)
    attend_op.register_fake(lambda q, *args: torch.empty_like(q))

    def op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        metadata: AttentionMetadata,
    ) -> torch.Tensor:
        new_kv_cache, new_index_cache, partial = score_op(
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            metadata.request_distribution,
        )
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        # Row r of the result came from rank r: its partial for this head.
        scores = _all_to_all(partial, get_tp_group()).amax(dim=0)
        return attend_op(
            q,
            kv_cache,
            scores[:, None, :],
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
        )

    return op


def _head_major_attend_fake(q, *args):
    """Shapes of a DCP attend op's head-major ``(out [H, T, D], lse [H, T])``
    for token-major ``q [T, H, D]`` (`msa_dcp.msa_attend_dcp`)."""
    num_tokens, num_heads, head_dim = q.shape
    return (
        torch.empty((num_heads, num_tokens, head_dim), dtype=q.dtype, device=q.device),
        torch.empty((num_heads, num_tokens), dtype=torch.float32, device=q.device),
    )


def _rotate_heads(x: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
    """``x @ H / n`` over the head dim, for the bf16 Sylvester ``hadamard``:
    `msa_fp4.rotate_queries` (and, ``H`` being symmetric,
    `msa_fp4.unrotate_output`), bit for bit (the bf16 dot accumulates in f32;
    the scale is a power of two)."""
    return torch.matmul(x, hadamard) * (1.0 / x.shape[-1])


def _at_scale_row(fn: Callable[..., Any], arg: int, row0: int) -> Callable[..., Any]:
    """`fn` with its positional argument `arg`, a scale page array, viewed at
    a shared page's row `row0` (`msa_fp4.SharedScales`,
    TPU_MINIMAX_M3_KV4_SHARED_SCALES); `fn` itself at row 0."""
    if not row0:
        return fn

    def at_row(*args, **kwargs):
        args = list(args)
        args[arg] = msa_fp4.with_row0(args[arg], row0)
        return fn(*args, **kwargs)

    return at_row


def gather_query_heads(q: torch.Tensor, group: Any) -> torch.Tensor:
    """The DCP group's query heads ``[T, dcp * q_heads, D]``, gathered as
    they leave the rope: any op on `q` before the gather (a head-major
    transpose, a 4-bit rotation of this rank's heads) made XLA re-lay out
    the qkv / rope fusions that produce it (+0.25-0.3 ms per layer at 8K
    tokens, c48 / c64 twins j-4371707e, j-65bccede, j-c5c4bdfc); the
    attention op rotates the gathered queries itself."""
    return group.all_gather(q.contiguous(), dim=1)


def merge_head_partials(
    out: torch.Tensor,
    lse: torch.Tensor,
    group: Any,
    hadamard: torch.Tensor | None = None,
) -> torch.Tensor:
    """`cp_mla_attention.merge_lse_partials_scatter_heads` for head-major
    partials ``out [H, T, D]``, ``lse [H, T]``: the reduce-scatter keeps
    this rank's heads along the leading axis, and only that ``1 / DCP``
    share is transposed back to ``[T, H / DCP, D]`` (and, with a 4-bit
    cache's `hadamard`, unrotated: the rotation is linear, so the merged sum
    unrotates as its terms would, up to bf16 rounding order). It merges DCP
    groups over several KV heads, always by reduce-scatter
    (`TPU_DCP_LSE_MERGE_A2A`, the MLA merge's all-to-all for small steps,
    does not apply); over one KV head the attention op merges, in f32
    (`msa_dcp.attend_and_merge`; `TPU_DCP_RS_OUT_PRECISION` does not apply
    there), unless the packed DCP collectives are on: steps of at most
    ``TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS`` tokens take one packed
    all-to-all here (`dcp_pack.merge_head_partials_all_to_all`)."""
    if _packed_merge(out.shape[1]):
        merged = dcp_pack.merge_head_partials_all_to_all(
            out, lse, group, _all_to_all, envs.TPU_DCP_RS_OUT_PRECISION, _FENCE[0]
        )
        if hadamard is not None:
            merged = _rotate_heads(merged, hadamard)
        return merged.transpose(0, 1)
    # The LSEs cross the all-gather token-major ([T, H], as the MLA merge
    # sends them): gathered head-major they took 2x as long (c48 / c64
    # twins, j-fe812c28, j-c5c4bdfc).
    lse = lse.to(torch.float32).transpose(0, 1).contiguous()
    lses = group.all_gather(lse.unsqueeze(0), dim=0)
    weight = torch.exp(lse - torch.logsumexp(lses, dim=0)).transpose(0, 1)
    weight = weight.unsqueeze(-1)
    # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
    weighted = out.to(torch.float32) * weight
    weighted = torch.where(weight > 0, weighted, torch.zeros_like(weighted))
    if envs.TPU_DCP_RS_OUT_PRECISION:
        weighted = weighted.to(out.dtype)
    merged = group.reduce_scatter(weighted.contiguous(), dim=0).to(out.dtype)
    if hadamard is not None:
        merged = _rotate_heads(merged, hadamard)
    return merged.transpose(0, 1)


def gather_group_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    group: Any,
    dcp: int,
    kv_head_replicas: int,
    dcp_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The DCP group's query heads ``[T, dcp * q_heads, D]``
    (`gather_query_heads`) and its KV heads' ``k``/``v``/``index_q``
    (`gather_group_kv`).

    Two gathers: only the scoring op needs the K/V and index queries, and
    the attention op needs the queries after it, so the query gather (8 of a
    rank's 11 heads at DCP 8) can run while the scoring op computes instead
    of before it, and needs no strided split of a combined gather."""
    return gather_query_heads(q, group), *gather_group_kv(
        k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
    )


def gather_group_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    group: Any,
    dcp: int,
    kv_head_replicas: int,
    dcp_rank: torch.Tensor,
    gather_op: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ``k``/``v``/``index_q [T, dcp // kv_head_replicas, D]`` of the DCP
    group's KV heads. Rank ``i = h * kv_head_replicas + j`` holds KV head
    ``h``, as its other replicas do, so it sends only part ``j`` of the
    tokens: a replica-split all-gather moves ``1 / kv_head_replicas`` of the
    bytes of gathering every rank's rows and keeping one replica's (c64
    decode twin j-c4bfc418: 17.3 us per layer for ``bf16[4096, 3, 128]``)."""
    return _gather_group_rows(
        (k, v, index_q), group, dcp, kv_head_replicas, dcp_rank, gather_op
    )


def _projected_group_rows(rows: torch.Tensor, dcp: int, kv_head_replicas: int) -> bool:
    """Whether rows ``[T, h, D]`` already hold every KV head of the DCP group
    (TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ: this rank's qkv_proj projected them),
    so there is nothing to gather."""
    return rows.shape[1] == dcp // kv_head_replicas > 1


def _gather_group_rows(
    tensors: tuple[torch.Tensor, ...],
    group: Any,
    dcp: int,
    kv_head_replicas: int,
    dcp_rank: torch.Tensor,
    gather_op: Callable[..., torch.Tensor] | None = None,
    route: str = "rows",
    q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """`gather_group_kv` of any ``n`` rows ``[T, 1, D]`` (a Shared layer of
    MSA index reuse gathers only its ``k``/``v``, `route` "shared").
    `gather_op` (`_get_dcp_rows_gather_op`) gathers the rows of the steps
    `msa_dcp_gather.routes` gives to `route`. With ``q`` (this rank's query
    heads ``[T, Hl, D]``, `gather_op` from ``_get_dcp_rows_gather_op(dcp,
    True)`` on a Pallas step whose tokens split over the replicas) the same
    call also gathers the group's heads ``[T, dcp * Hl, D]`` (a head-major
    view), returned last. Rows this rank projected for the whole group
    (`_projected_group_rows`) are handed on as they are."""
    if _projected_group_rows(tensors[0], dcp, kv_head_replicas):
        assert q is None, "projected group rows carry no query heads"
        return tensors
    num_tokens, _, head_dim = tensors[0].shape
    n = len(tensors)
    pallas = gather_op is not None and msa_dcp_gather.routes(route, num_tokens)
    assert q is None or (pallas and num_tokens % kv_head_replicas == 0)
    # Lane-dense [T, n * D] rows for the Pallas gather: [T, n, D] pads n to a
    # sublane tile, which its DMAs would move too.
    rows = torch.cat(tensors, dim=-1 if pallas else 1)
    reps = kv_head_replicas
    if num_tokens % reps:
        rows = rows.view(num_tokens, n, head_dim)
        per_rank = group.all_gather(rows.contiguous(), dim=1)
        per_head = per_rank.view(num_tokens, dcp, n, head_dim)[:, ::reps]
        return tuple(per_head[:, :, i].contiguous() for i in range(n))
    part = num_tokens // reps
    q_all = ()
    if pallas:
        rows = rows.view(reps, part, n * head_dim)
        mine = torch.index_select(rows, 0, dcp_rank % reps)
        if q is None:
            parts = gather_op(dcp_rank, mine[0].contiguous())  # [dcp, part, n * D]
        else:
            # The heads cross head-major, the layout the rope kernel writes
            # and the attention reads: [dcp, Hl, T, D] is the group's
            # [dcp * Hl, T, D] with no relayout copy on either side.
            parts, q_parts = gather_op(
                dcp_rank, mine[0].contiguous(), q.transpose(0, 1).contiguous()
            )
            # A head-major view: the heads op reads it so (no .contiguous()).
            q_all = (q_parts.reshape(-1, num_tokens, q.shape[2]).transpose(0, 1),)
    else:
        rows = rows.view(reps, part, n, head_dim)
        mine = torch.index_select(rows, 0, dcp_rank % reps)
        parts = group.all_gather(mine.contiguous(), dim=0)  # [dcp, part, n, D]
    per_head = (
        parts.view(dcp // reps, reps, part, n, head_dim)
        .permute(1, 2, 0, 3, 4)
        .reshape(num_tokens, dcp // reps, n, head_dim)
    )
    return tuple(per_head[:, :, i].contiguous() for i in range(n)) + q_all


def _dcp_chip_peers(mesh, dcp: int) -> np.ndarray | None:
    """`msa_dcp_gather.chip_peers` of the DCP mesh when the group is the 8
    cores of a 2x2x1, else None (TPU_MINIMAX_M3_DCP_GATHER_PARTNERS_MIN_BYTES
    then has no effect)."""
    devices = pallas_all_reduce.device_layout(mesh)
    if dcp != 8 or not msa_dcp_gather.chip_layout_ok(devices):
        return None
    return msa_dcp_gather.chip_peers(devices)


@functools.cache
def _get_dcp_rows_gather_op(
    dcp: int, with_q: bool = False
) -> Callable[..., torch.Tensor]:
    """The DCP all-gather of this rank's rows ``x`` (``dcp_rank [1]``) as
    ``[dcp, *x.shape]`` in rank order, by `msa_dcp_gather.all_gather`.
    `with_q`: the op also takes this rank's query heads ``q`` and returns
    their gather too, from the same call (`msa_dcp_gather.all_gather_many`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded = PartitionSpec(DCP_AXIS_NAME)
    peers = _dcp_chip_peers(mesh, dcp)
    min_bytes = envs.TPU_MINIMAX_M3_DCP_GATHER_PARTNERS_MIN_BYTES

    def via(*xs):
        # A per-rank output of at least min_bytes goes through chip partners.
        out_bytes = dcp * sum(x.size * x.dtype.itemsize for x in xs)
        return peers if 0 < min_bytes <= out_bytes else None

    if with_q:

        def gather(rank, x, q):
            return msa_dcp_gather.all_gather_many(
                (x, q), rank, axis=DCP_AXIS_NAME, dcp=dcp, peers=via(x, q)
            )

        specs, out_specs = (sharded,) * 3, (sharded, sharded)
    else:

        def gather(rank, x):
            return msa_dcp_gather.all_gather(
                x, rank, axis=DCP_AXIS_NAME, dcp=dcp, peers=via(x)
            )

        specs, out_specs = (sharded,) * 2, (sharded,)
    body = jax.shard_map(
        gather,
        mesh=mesh,
        in_specs=specs,
        out_specs=out_specs if with_q else sharded,
        check_vma=False,
    )

    def put(*args):
        return (jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))

    # torch_tpu types the op's schema from these annotations.
    def _gather_jax(dcp_rank: jax.Array, x: jax.Array) -> jax.Array:
        return body(*put(dcp_rank, x))

    def _gather_q_jax(
        dcp_rank: jax.Array, x: jax.Array, q: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return body(*put(dcp_rank, x, q))

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_rows_gather_dcp{dcp}" + ("_q" if with_q else ""),
        _gather_q_jax if with_q else _gather_jax,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )
    if with_q:
        op.register_fake(
            lambda dcp_rank, x, q: (
                x.new_empty((dcp, *x.shape)),
                q.new_empty((dcp, *q.shape)),
            )
        )
    else:
        op.register_fake(lambda dcp_rank, x: x.new_empty((dcp, *x.shape)))
    return op


def owner_write_takes(
    num_tokens: int,
    k: torch.Tensor,
    index_k: torch.Tensor,
    kv_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    kv_heads: int,
    kv_head_replicas: int,
    scale_row0: int,
    queries_prerotated: bool,
) -> bool:
    """Whether a DCP-attention decode step writes its K/V by
    `_get_dcp_owner_write_op` (`msa_dcp_owner_write.routes`) instead of
    all-gathering them for the write; the shape checks of
    `msa_dcp_owner_write.fits`, on the torch operands. Pre-rotated queries
    only: neither replaced op then rotates them."""
    head_dim = k.shape[-1]
    return (
        kv_heads > 1
        and msa_dcp_owner_write.routes(num_tokens)
        and msa_fp4.queries_prerotated(queries_prerotated, num_tokens)
        and num_tokens % (kv_head_replicas * msa_dcp_owner_write.CHUNK) == 0
        and num_tokens % msa_dcp_owner_write.TOKEN_ALIGN == 0
        and k.dtype == torch.bfloat16
        and kv_cache.dtype == torch.uint8
        and head_dim == index_k.shape[-1] == 128
        and scale_row0 + 2 * kv_heads <= min(scale_cache.shape[1], 128)
    )


def _owner_rows(
    tensors: tuple[torch.Tensor, ...], kv_head_replicas: int, dcp_rank: torch.Tensor
) -> torch.Tensor:
    """This rank's part of its KV head's lane-dense rows ``[T / replicas, n *
    D]`` of ``n`` tensors ``[T, 1, D]``: the block `_gather_group_rows` sends."""
    num_tokens, _, head_dim = tensors[0].shape
    rows = torch.cat(tensors, dim=-1)
    part = num_tokens // kv_head_replicas
    rows = rows.view(kv_head_replicas, part, len(tensors) * head_dim)
    return torch.index_select(rows, 0, dcp_rank % kv_head_replicas)[0].contiguous()


@functools.cache
def _get_dcp_owner_write_op(
    dcp: int, kv_head_replicas: int, scale_row0: int, full: bool, with_q: bool
) -> Callable[..., Any]:
    """`msa_dcp_owner_write.owner_write` as an SPMD op over the DCP mesh:
    ``(dcp_rank, rows, index_k[, q], kv_cache, index_cache, scale_cache,
    seq_lens, block_tables, query_start_loc)`` -> the caches (donated), then
    the gathered index queries ``[dcp, T / replicas, D]`` when `full` (rows
    ``[k | v | index_q]``, else ``[k | v]``), then the gathered query heads
    ``[dcp, *q.shape]`` when `with_q`."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    peers = _dcp_chip_peers(mesh, dcp)
    min_bytes = envs.TPU_MINIMAX_M3_DCP_GATHER_PARTNERS_MIN_BYTES
    nq = int(with_q)
    specs = (sharded,) * (6 + nq) + (replicated,) * 3
    num_out = 3 + int(full) + nq

    def body(rank, rows, index_k, *rest):
        q, (kv_cache, index_cache, scale_cache, seq_lens, tables, qsl) = (
            rest[:nq],
            rest[nq:],
        )
        head_dim = index_k.shape[-1]
        extras = ((rows[:, 2 * head_dim :],) if full else ()) + tuple(q)
        out_bytes = dcp * sum(x.size * x.dtype.itemsize for x in extras)
        return msa_dcp_owner_write.owner_write(
            rows[:, : 2 * head_dim],
            index_k,
            extras,
            kv_cache,
            index_cache,
            msa_fp4.with_row0(scale_cache, scale_row0),
            seq_lens,
            tables,
            qsl,
            rank,
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            reps=kv_head_replicas,
            peers=peers if extras and 0 < min_bytes <= out_bytes else None,
        )

    sm = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=specs,
        out_specs=(sharded,) * num_out,
        check_vma=False,
    )

    def put(*args):
        return (jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))

    # torch_tpu types the op's schema from these annotations.
    if with_q:

        def _jax(
            dcp_rank: jax.Array,
            rows: jax.Array,
            index_k: jax.Array,
            q: jax.Array,
            kv_cache: jax.Array,
            index_cache: jax.Array,
            scale_cache: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return sm(
                *put(
                    dcp_rank, rows, index_k, q, kv_cache, index_cache, scale_cache,
                    seq_lens, block_tables, query_start_loc,
                )
            )  # fmt: skip

    else:

        def _jax(
            dcp_rank: jax.Array,
            rows: jax.Array,
            index_k: jax.Array,
            kv_cache: jax.Array,
            index_cache: jax.Array,
            scale_cache: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
        ) -> tuple[jax.Array, ...]:
            return sm(
                *put(
                    dcp_rank, rows, index_k, kv_cache, index_cache, scale_cache,
                    seq_lens, block_tables, query_start_loc,
                )
            )  # fmt: skip

    _jax.__annotations__["return"] = tuple[(jax.Array,) * num_out]
    name = "pallas::minimax_m3_msa_dcp_owner_write_dcp{}_r{}{}{}{}".format(
        dcp,
        kv_head_replicas,
        "_full" if full else "",
        "_q" if with_q else "",
        f"_sr{scale_row0}" if scale_row0 else "",
    )
    first_cache = 3 + nq
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        _jax,
        mesh=mesh,
        donate_argnums=(first_cache, first_cache + 1, first_cache + 2),
        input_partition_specs=specs,
        output_partition_specs=(sharded,) * num_out,
    )

    def _fake(dcp_rank, rows, index_k, *args):
        q, caches = args[:nq], args[nq : nq + 3]
        out = [torch.empty_like(c) for c in caches]
        if full:
            head_dim = index_k.shape[-1]
            out.append(rows.new_empty((dcp, rows.shape[0], head_dim)))
        out += [x.new_empty((dcp, *x.shape)) for x in q]
        return tuple(out)

    op.register_fake(_fake)
    return op


def kv4_gather_step(k: torch.Tensor, kv_head_replicas: int) -> bool:
    """Whether a head-parallel step's group KV all-gather of ``k [T, 1, D]``
    (and its ``v`` / ``index_q``) sends its K/V in the 4-bit cache form
    (``TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS``, `msa_write.kv4_pack_ok`).
    Compared while tracing."""
    num_tokens, _, head_dim = k.shape
    first = envs.TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS
    return (
        0 < first <= num_tokens
        and num_tokens > msa_fp4.PREROTATED_MAX_TOKENS
        and k.dtype == torch.bfloat16
        and msa_write.kv4_pack_ok(num_tokens, kv_head_replicas, head_dim)
    )


@functools.cache
def _get_kv4_pack_op(replicas: int) -> Callable[..., torch.Tensor]:
    """`msa_write.pack_kv4_rows` of this rank's replica part as a torch op
    (built with the DCP op, not in its traced forward: `get_msa_op`)."""

    def _pack_jax(
        k: jax.Array, v: jax.Array, index_q: jax.Array, dcp_rank: jax.Array
    ) -> jax.Array:
        return msa_write.pack_kv4_rows(k, v, index_q, dcp_rank, replicas)

    op = pallas.jax_op(f"pallas::minimax_m3_msa_kv4_pack_r{replicas}", _pack_jax)
    op.register_fake(
        lambda k, v, index_q, dcp_rank: k.new_empty(
            (msa_write.kv4_packed_rows(k.shape[0] // replicas), k.shape[1])
        )
    )
    return op


def gather_group_kv_head_major(
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    group: Any,
    dcp: int,
    kv_head_replicas: int,
    dcp_rank: torch.Tensor,
    *,
    kv4_pack_op: Callable[..., torch.Tensor] | None = None,
    gather_op: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """`gather_group_kv` as one head-major tensor ``[dcp // kv_head_replicas,
    T, 3 * D]`` (``[k | v | index_q]`` per row), or None when the tokens do
    not split over the replicas. The rows go lane-dense into the replica-split
    all-gather, whose ``[dcp, T / replicas, 3 * D]`` result is already this
    layout (rank ``h * replicas + j`` sent part ``j`` of KV head ``h``), so
    nothing is relaid out before the scoring op (`gather_group_kv` returns
    three token-major ``[T, G, D]`` copies of a ``[.., 3, 128]``-padded
    gather). Same values bit for bit.

    With `kv4_pack_op` (`_get_kv4_pack_op`, on a `kv4_gather_step`) each
    rank sends its part in the 4-bit form instead (`msa_write.pack_kv4_rows`:
    K/V as the cache's nibbles and scales): ``[dcp, kv4_packed_rows(T /
    replicas), D]``, whose width (not a multiple of 3) tells its readers
    (`msa_write.is_kv4_packed`). Rows this rank projected for the whole
    group (`_projected_group_rows`) are only relaid out."""
    if _projected_group_rows(k, dcp, kv_head_replicas):
        return torch.cat((k, v, index_q), dim=-1).transpose(0, 1).contiguous()
    num_tokens, _, head_dim = k.shape
    reps = kv_head_replicas
    if num_tokens % reps:
        return None
    # The cat before `part`: the traced graph then takes ``k`` before the
    # token-count SymInt, as `_gather_group_rows` does, so the compiled
    # region's inputs keep the flag-off order (TPU_MINIMAX_M3_K29_GLUE
    # "kvhm"; tests/utils/placeholder_signature.py). The split check is a
    # guard only and adds no input.
    rows = torch.cat((k, v, index_q), dim=-1)  # [T, 1, 3D], lane-dense
    if kv4_pack_op is not None:
        # The pack reads k / v / index_q as they are; the cat above is then
        # unused (dropped from the program) and only unifies the three
        # token counts, as on the other paths (test_k29_placeholders).
        flat = [x.view(num_tokens, head_dim) for x in (k, v, index_q)]
        mine = kv4_pack_op(*flat, dcp_rank)
        return group.all_gather(mine.unsqueeze(0), dim=0)
    part = num_tokens // reps
    mine = torch.index_select(rows.view(reps, part, 3 * head_dim), 0, dcp_rank % reps)
    if gather_op is not None and msa_dcp_gather.routes("rows", num_tokens):
        parts = gather_op(dcp_rank, mine[0].contiguous())  # [dcp, part, 3D]
    else:
        parts = group.all_gather(mine.contiguous(), dim=0)  # [dcp, part, 3D]
    return parts.view(dcp // reps, num_tokens, 3 * head_dim)


def split_head_major_kv(kvq: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`gather_group_kv_head_major`'s ``[G, T, 3 * D]`` -> ``k``, ``v``,
    ``index_q [T, G, D]`` (inside the scoring op, where XLA fuses the split
    into its consumers)."""
    head_dim = kvq.shape[2] // 3
    rows = kvq.transpose(1, 0, 2)
    return tuple(rows[:, :, i * head_dim : (i + 1) * head_dim] for i in range(3))


@functools.cache
def get_msa_dcp_op(
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    kv_head_replicas: int = 1,
    fp4: bool = False,
    decode_rows: int = 1,
    index_reuse: bool = False,
    scale_row0: int = 0,
    queries_prerotated: bool = False,
) -> Callable[..., torch.Tensor]:
    """`get_msa_op` for a KV head's context split over ``dcp`` ranks
    (`kernels.msa_dcp`).

    With ``index_reuse`` (`models.minimax_m3.index_reuse`) the op also
    takes ``index_reuse`` (a dict shared by a decode step's layers) and
    ``full``: a Full layer runs as without it and leaves its selection in
    the dict; a Shared layer writes its K/V and index keys and attends over
    the dict's selection, with no scoring, top-k or candidate merge. The op's
    ``index_reuse`` attribute says whether its paths support reuse (else it
    is refused at build time, logged, and the op ignores the dict). Without
    ``index_reuse`` no reuse op is built (same op set as before).

    ``decode_rows`` is the most query rows of a decode request (1 + the
    speculative tokens): with 4-bit caches and a group of several KV heads,
    longer requests may attend head-parallel (`kernels.msa_dcp_heads`).

    With `fp4` (4-bit caches, one KV head per rank) the op also takes and
    updates the layer's ``scale_cache``; ``scale_row0`` > 0: the layer's K/V
    scale rows start there in a scale page it shares with other layers
    (TPU_MINIMAX_M3_KV4_SHARED_SCALES). ``queries_prerotated`` (`fp4`): the
    caller's q and index_q come rotated on steps that
    `msa_fp4.queries_prerotated` (`qk_norm_rope(rotate=True)`), so the op
    does not rotate them again.

    The returned op takes this rank's DCP rank as an ``int32[1]`` device
    tensor (``dcp_rank``, a module buffer of the caller), not a Python int:
    the rank then reaches the kernels as an input, every rank lowers to the
    same program, and one compile and one cache entry serve all ranks.

    ``kv_head_replicas`` is the TP ranks per KV head. A DCP group wider than
    that spans ``dcp // kv_head_replicas`` KV heads; all-gathers then also
    bring every rank the group's new K/V and index queries
    (`gather_group_heads`), and the LSE merge and reduce-scatter go out.

    Two JAX ops: the first writes this rank's tokens and returns its local
    top-k candidates; an all-gather over the DCP group brings every rank all
    ``dcp * topk`` candidates and the query heads of the whole group; the
    second merges the candidates into the exact selection and attends over
    the selected blocks this rank holds; a log-sum-exp merge (shared with the
    MLA DCP path) combines the ranks' partials and keeps this rank's heads.
    """
    from vllm_torchtpu.distributed.dcp import get_dcp_group

    if dcp % kv_head_replicas and kv_head_replicas % dcp:
        raise ValueError(
            f"DCP size {dcp} and the {kv_head_replicas} replicas of a KV head "
            "must divide one another."
        )
    kv_heads = max(1, dcp // kv_head_replicas)
    _log_packed_collectives()
    if fp4:
        return _get_msa_dcp_fp4_op(
            sm_scale,
            topk,
            init_blocks,
            local_blocks,
            dcp,
            kv_head_replicas,
            decode_rows,
            index_reuse,
            scale_row0,
            queries_prerotated,
        )
    if scale_row0 or queries_prerotated:
        raise ValueError(
            "shared scale pages and pre-rotated queries need 4-bit caches"
        )

    def _score_jax(
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return msa_dcp.msa_write_and_candidates_dcp(
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=dcp_rank,
            dcp=dcp,
            decode_rows=decode_rows,
        )

    def _attend_jax(
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return msa_dcp.msa_attend_dcp(
            q,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            sm_scale=sm_scale,
            topk=topk,
            rank=dcp_rank,
            dcp=dcp,
        )

    # No rank in the name: the op (and the program it lowers to) is the same
    # on every rank of the group.
    suffix = (
        f"t{topk}_i{init_blocks}_l{local_blocks}_s{sm_scale:.8f}_dcp{dcp}_g{kv_heads}"
    ).replace(".", "p")
    score_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_score_{suffix}",
        _score_jax,
        donate_argnums=(_SHARD_KV_CACHE_ARG, _SHARD_INDEX_CACHE_ARG),
    )

    def _score_fake(k, v, index_q, index_k, kv_cache, index_cache, *args):
        return (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            torch.empty(
                (k.shape[0], k.shape[1] * 2 * topk),
                dtype=torch.float32,
                device=k.device,
            ),
        )

    score_op.register_fake(_score_fake)
    attend_merge_op = attend_op = None
    if kv_heads == 1:
        attend_merge_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, False, suffix
        )
    fused_max, fused_op = _fused_decode_op(sm_scale, topk, dcp, kv_heads, False, suffix)
    if kv_heads > 1 or _packed_collectives_enabled():
        attend_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_attend_{suffix}", _attend_jax
        )
        attend_op.register_fake(_head_major_attend_fake)
    # MSA index reuse: one KV head attends and merges in one op (the served
    # DCP 2 path); the Full layers' program also returns the merged
    # selection, the Shared layers' takes it.
    reuse = index_reuse and _reuse_supported(
        kv_heads == 1 and not _packed_collectives_enabled(),
        "8/16-bit caches",
        dcp,
        kv_heads,
        "needs one KV head per DCP group and the packed DCP collectives "
        "(TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS / "
        "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS) off",
    )
    write_op = am_select_op = am_given_op = None
    if reuse:
        write_op = _get_msa_dcp_write_op(dcp, suffix, False)
        am_select_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, False, suffix, "return"
        )
        am_given_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, False, suffix, "given"
        )

    def op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        metadata: AttentionMetadata,
        *,
        dcp_rank: torch.Tensor,
        index_reuse: dict | None = None,
        full: bool = True,
    ) -> torch.Tensor:
        group = get_dcp_group()
        assert group is not None, "DCP group is not initialized"
        if reuse and index_reuse is not None and not full:
            # Shared layer: write, then attend over the Full layer's selection.
            new_kv_cache, new_index_cache = write_op(
                k,
                v,
                index_k,
                kv_cache,
                index_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                dcp_rank,
            )
            kv_cache.copy_(new_kv_cache)
            index_cache.copy_(new_index_cache)
            return am_given_op(
                dcp_rank,
                q,
                kv_cache,
                index_reuse["selected"],
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
            )
        # The packed DCP collectives (TPU_MINIMAX_M3_DCP_QCAND_GATHER /
        # MERGE_A2A_MAX_TOKENS) keep the separate attend + merge for their
        # steps; otherwise one KV head attends and merges in one op.
        packed_step = kv_heads == 1 and _packed_step(q.shape[0])
        packed = packed_step and _packed_gather(q.shape[0])
        if packed:
            q_all = None
        elif packed_step:
            q_all = gather_query_heads(q, group)
        elif kv_heads > 1:
            q_all, k, v, index_q = gather_group_heads(
                q, k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
            )
        new_kv_cache, new_index_cache, candidates = score_op(
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            metadata.request_distribution,
            dcp_rank,
        )
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        if reuse and index_reuse is not None:
            out, index_reuse["selected"] = am_select_op(
                dcp_rank,
                q,
                kv_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
            )
            return out
        if not packed_step and attend_merge_op is not None:
            if fused_op is not None and msa_dcp_fused.eligible(
                k.shape[0], fused_max, dcp=dcp, kv_heads=kv_heads
            ):
                return fused_op(
                    dcp_rank,
                    q,
                    kv_cache,
                    candidates,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                )
            return attend_merge_op(
                dcp_rank,
                q,
                kv_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
            )
        if packed:
            q_all, candidates = dcp_pack.gather_queries_and_candidates(
                q.contiguous(), candidates, group
            )
        else:
            candidates = group.all_gather(candidates.unsqueeze(0), dim=0)
        out, lse = attend_op(
            q_all,
            kv_cache,
            candidates,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            dcp_rank,
        )
        return merge_head_partials(out, lse, group)

    op.index_reuse = reuse
    return op


def _reuse_supported(
    ok: bool, caches: str, dcp: int, kv_heads: int, needs: str
) -> bool:
    """Log (once per op config) whether MSA index reuse runs on this DCP
    op's decode path; refused paths keep every layer Full."""
    if ok:
        logger.info(
            "MSA DCP index reuse active (%s, DCP %d, %d KV heads per group): "
            "decode-step Shared layers attend over the preceding Full layer's "
            "selection",
            caches,
            dcp,
            kv_heads,
        )
    else:
        logger.warning(
            "MSA DCP index reuse (%s) refused (%s, DCP %d, %d KV heads per "
            "group): it %s; every layer stays Full.",
            _index_reuse_env(),
            caches,
            dcp,
            kv_heads,
            needs,
        )
    return ok


def _index_reuse_env() -> str:
    from vllm_torchtpu.models.minimax_m3 import index_reuse

    return f"{index_reuse.ENV}={envs.TPU_MINIMAX_M3_MSA_INDEX_REUSE_DECODE!r}"


def _get_msa_dcp_write_op(
    dcp: int,
    suffix: str,
    fp4: bool,
    scale_row0: int = 0,
    head_major: bool = False,
    queries_prerotated: bool = False,
    q_sent: bool = False,
    fold_queries: bool = False,
) -> Callable[..., Any]:
    """A Shared layer's writes of MSA index reuse (`msa_dcp.msa_write_dcp`:
    the score op's writes alone, the same bytes). With `fp4` it also takes
    and updates the scale cache and rotates this rank's queries, as the
    4-bit score op does. `head_major` (fp4; TPU_MINIMAX_M3_K29_GLUE "kvhm"):
    it takes `gather_group_kv_head_major`'s ``[G, T, 3 * D]`` in place of
    ``k`` and ``v``. `queries_prerotated`: as `get_msa_dcp_op`'s. `q_sent`
    (fp4, `head_major`): the queries come rotated and exchanged
    (`msa_dcp_heads.rotate_queries_exchange`) and pass through unchanged.
    `fold_queries` (fp4, `head_major`; only for a 4-bit gather that
    `msa_write.fold_queries_ok`): the write kernel also folds the gather's
    index queries, rotated, into token-major rows ``[T * G, D]``, returned
    last, for the attention op (`_get_msa_dcp_heads_indexed_op`)."""

    def _write_jax(
        k: jax.Array,
        v: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return msa_dcp.msa_write_dcp(
            k,
            v,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            rank=dcp_rank,
            dcp=dcp,
        )

    def _write_fp4_jax(
        k: jax.Array,
        v: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        if not head_major and msa_fp4.k29_glue("kvhm"):
            msa_fp4.k29_route(
                "kvhm", False, k.shape, "token-major write (reuse layer or T % replicas)"
            )
        return _write_fp4(
            k,
            v,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
            q,
        )

    def _write_fp4(
        k,
        v,
        index_k,
        kv_cache,
        index_cache,
        scale_cache,
        seq_lens,
        block_tables,
        query_start_loc,
        dcp_rank,
        q,
        kv_head_major=None,
        kv_packed=None,
    ):
        """The token-major and head-major write ops' shared body
        (`kv_head_major` / `kv_packed` as `msa.write_fp4`)."""
        kv_cache, index_cache, scale_cache, *folded = msa_dcp.msa_write_dcp(
            k,
            v,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            rank=dcp_rank,
            dcp=dcp,
            scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
            kv_head_major=kv_head_major,
            kv_packed=kv_packed,
            fold_queries=fold_queries,
        )
        rotated = q_sent or msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
        return (
            kv_cache,
            index_cache,
            msa_fp4.pages_of(scale_cache),
            msa_fp4.rotate_queries_unless(q, rotated),
            *folded,
        )

    def _write_fp4_hm_jax(
        kvq: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, ...]:
        if fold_queries and not msa_write.is_kv4_packed(kvq):
            raise ValueError(f"fold_queries takes a 4-bit gather, got {kvq.shape}")
        if msa_write.is_kv4_packed(kvq):
            msa_fp4.k29_route(
                "kvhm-kv4" + ("-fold" if fold_queries else ""), True, kvq.shape
            )
            return _write_fp4(
                None,
                None,
                index_k,
                kv_cache,
                index_cache,
                scale_cache,
                seq_lens,
                block_tables,
                query_start_loc,
                dcp_rank,
                q,
                kv_packed=kvq,
            )
        msa_fp4.k29_route("kvhm", True, kvq.shape)
        k, v, _ = split_head_major_kv(kvq)
        return _write_fp4(
            k,
            v,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
            q,
            kv_head_major=kvq,
        )

    if fp4 and head_major:
        op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_reuse_write_hm_{suffix}"
            + ("_qs" if q_sent else "")
            + ("_fq" if fold_queries else ""),
            _write_fp4_hm_jax,
            donate_argnums=(2, 3, 4),
        )

        def _fake_hm(kvq, index_k, kv_cache, index_cache, scale_cache, *args):
            out = (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
                torch.empty_like(scale_cache),
                torch.empty_like(args[-1]),
            )
            if fold_queries:  # [T * G, D]: G = dcp / replicas heads
                rows = msa_write.kv4_packed_part(kvq.shape[1]) * kvq.shape[0]
                out += (kvq.new_empty((rows, kvq.shape[2])),)
            return out

        op.register_fake(_fake_hm)
    elif fp4:
        op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_reuse_write_{suffix}",
            _write_fp4_jax,
            donate_argnums=(3, 4, 5),
        )
        op.register_fake(
            lambda k, v, index_k, kv_cache, index_cache, scale_cache, *args: (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
                torch.empty_like(scale_cache),
                torch.empty_like(args[-1]),
            )
        )
    else:
        op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_reuse_write_{suffix}",
            _write_jax,
            donate_argnums=(3, 4),
        )
        op.register_fake(
            lambda k, v, index_k, kv_cache, index_cache, *args: (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
            )
        )
    return op


# TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD: the page buffers a layer's attention op
# exchanged for the next layer, by layer id, until that layer's op takes
# them (within one forward).
_exchanged_ahead: dict[int, tuple[torch.Tensor, ...]] = {}


def _get_msa_dcp_fp4_op(
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    kv_head_replicas: int,
    decode_rows: int,
    index_reuse: bool = False,
    scale_row0: int = 0,
    queries_prerotated: bool = False,
) -> Callable[..., torch.Tensor]:
    """`get_msa_dcp_op` for 4-bit caches."""
    kv_heads = max(1, dcp // kv_head_replicas)
    from vllm_torchtpu.distributed.dcp import get_dcp_group

    def _score_jax(
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        # This rank's queries are rotated here, a 1 / DCP share of the
        # group's heads: inside a JAX op the rotation leaves the rope
        # fusions that produce q alone (a torch matmul on q re-laid them
        # out, +0.3 ms per layer at 8K tokens, j-c5c4bdfc). Pre-rotated
        # queries (`msa_fp4.queries_prerotated`) pass through.
        rotated = msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
        kv_cache, index_cache, scale_cache, packed = (
            msa_dcp.msa_write_and_candidates_dcp(
                k,
                v,
                index_q,
                index_k,
                kv_cache,
                index_cache,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                topk=topk,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                rank=dcp_rank,
                dcp=dcp,
                scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
                decode_rows=decode_rows,
                index_q_rotated=rotated,
            )
        )
        return (
            kv_cache,
            index_cache,
            msa_fp4.pages_of(scale_cache),
            packed,
            msa_fp4.rotate_queries_unless(q, rotated),
        )

    def _score_hm_jax(
        kvq: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        # `kvq`: the group's head-major [G, T, 3 * D] rows
        # (`gather_group_kv_head_major`).
        k, v, index_q = split_head_major_kv(kvq)
        return _score_jax(
            k,
            v,
            index_q,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            dcp_rank,
            q,
        )

    def _attend_jax(
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return msa_dcp.msa_attend_dcp(
            q,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            sm_scale=sm_scale,
            topk=topk,
            rank=dcp_rank,
            dcp=dcp,
            scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
        )

    def _attend_rot_jax(
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        # `q`: the group's unrotated heads (early gather); per-row rotation.
        rotated = msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
        return _attend_jax(
            msa_fp4.rotate_queries_unless(q, rotated),
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
        )

    def _decode_rows_q_jax(
        q: jax.Array, query_start_loc: jax.Array, request_distribution: jax.Array
    ) -> jax.Array:
        src_row = msa_dcp_heads.decode_row_plan(
            query_start_loc,
            request_distribution,
            query_start_loc.shape[0] - 1,
            decode_rows,
        )[3]
        return q[src_row]

    suffix = (
        f"t{topk}_i{init_blocks}_l{local_blocks}_s{sm_scale:.8f}_dcp{dcp}_g{kv_heads}"
    ).replace(".", "p")
    if scale_row0:  # one op set per row of a shared scale page
        suffix += f"_sr{scale_row0}"
    qr = {}
    if queries_prerotated:
        if kv_heads == 1:
            raise ValueError(
                "pre-rotated queries need a DCP group over several KV heads"
            )
        suffix += "_qr"
        qr = {"queries_prerotated": True}
    early = msa_dcp_heads.early_q_gather_enabled()
    attend_rot_op = None
    if early and kv_heads == 1:
        attend_rot_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_attend_rot_{suffix}", _attend_rot_jax
        )
        attend_rot_op.register_fake(_head_major_attend_fake)
    decode_rows_q_op = None
    if early and kv_heads > 1:
        decode_rows_q_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_decode_rows_q_r{decode_rows}",
            _decode_rows_q_jax,
        )
        decode_rows_q_op.register_fake(
            lambda q, qsl, dist: q.new_empty(
                ((qsl.shape[0] - 1) * decode_rows, q.shape[1], q.shape[2])
            )
        )
    score_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_fp4_score_{suffix}",
        _score_jax,
        donate_argnums=(
            _SHARD_KV_CACHE_ARG,
            _SHARD_INDEX_CACHE_ARG,
            _DCP_SCALE_CACHE_ARG,
        ),
    )

    def _score_fake(k, v, index_q, index_k, kv_cache, index_cache, scale_cache, *args):
        return (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            torch.empty_like(scale_cache),
            torch.empty(
                (k.shape[0], k.shape[1] * 2 * topk),
                dtype=torch.float32,
                device=k.device,
            ),
            torch.empty_like(args[-1]),
        )

    score_op.register_fake(_score_fake)

    def _score_owned_jax(
        index_q_parts: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        # `_score_jax` over caches the owner write already holds the step's
        # writes in (`_get_dcp_owner_write_op`), whose gathered index queries
        # ``[dcp, T / replicas, D]`` `group_rows` lays out as [T, G, D].
        index_q = msa_dcp_owner_write.group_rows(index_q_parts, kv_heads)
        rotated = msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
        packed = msa_dcp.candidates_dcp(
            index_q,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            block_size=msa.page_size(index_cache),
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=dcp_rank,
            dcp=dcp,
            scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
            decode_rows=decode_rows,
            index_q_rotated=rotated,
        )
        return packed, msa_fp4.rotate_queries_unless(q, rotated)

    score_owned_op = None
    if kv_heads > 1:
        score_owned_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_score_owned_{suffix}", _score_owned_jax
        )
        score_owned_op.register_fake(
            lambda parts, *args: (
                torch.empty(
                    (parts.shape[0] * parts.shape[1] // kv_heads, kv_heads * 2 * topk),
                    dtype=torch.float32,
                    device=parts.device,
                ),
                torch.empty_like(args[-1]),
            )
        )
    score_hm_op = None
    if kv_heads > 1 and envs.TPU_MINIMAX_M3_DCP_KV_GATHER_HEAD_MAJOR:
        score_hm_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_score_hm_{suffix}",
            _score_hm_jax,
            # kv_cache, index_cache, scale_cache: two inputs fewer ahead of them.
            donate_argnums=(
                _SHARD_KV_CACHE_ARG - 2,
                _SHARD_INDEX_CACHE_ARG - 2,
                _DCP_SCALE_CACHE_ARG - 2,
            ),
        )

        def _score_hm_fake(kvq, index_k, kv_cache, index_cache, scale_cache, *args):
            return (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
                torch.empty_like(scale_cache),
                torch.empty(
                    (kvq.shape[1], kvq.shape[0] * 2 * topk),
                    dtype=torch.float32,
                    device=kvq.device,
                ),
                torch.empty_like(args[-1]),
            )

        score_hm_op.register_fake(_score_hm_fake)
    attend_merge_op = (
        _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, True, suffix, scale_row0=scale_row0
        )
        if kv_heads == 1
        else None
    )
    fused_max, fused_op = _fused_decode_op(
        sm_scale,
        topk,
        dcp,
        kv_heads,
        True,
        suffix,
        **({"scale_row0": scale_row0} if scale_row0 else {}),
    )
    attend_op = None
    if kv_heads == 1 and _packed_collectives_enabled():
        attend_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_attend_{suffix}", _attend_jax
        )
        attend_op.register_fake(_head_major_attend_fake)
    heads_op = (
        _get_msa_dcp_heads_op(
            sm_scale,
            topk,
            dcp,
            kv_head_replicas,
            decode_rows,
            suffix,
            scale_row0=scale_row0,
            **qr,
        )
        if kv_heads > 1
        else None
    )
    pallas_rows = msa_dcp_gather.token_ranges(envs.TPU_MINIMAX_M3_DCP_PALLAS_GATHER)
    # TPU_MINIMAX_M3_DCP_KV_OWNER_WRITE: (Full layer, query heads riding) ->
    # the owner write op (`owner_write_takes` picks the steps).
    owner_ops = {}
    if kv_heads > 1 and envs.TPU_MINIMAX_M3_DCP_KV_OWNER_WRITE:
        owner_ops = {
            (full, with_q): _get_dcp_owner_write_op(
                dcp, kv_head_replicas, scale_row0, full, with_q
            )
            for full in (False, True)
            for with_q in (False, True)
        }
    rows_gather_op = (
        _get_dcp_rows_gather_op(dcp)
        if kv_heads > 1 and ("rows" in pallas_rows or "shared" in pallas_rows)
        else None
    )
    early_q_op = early_dec_op = None
    if kv_heads > 1 and early:
        early_q_op = _get_msa_dcp_heads_op(
            sm_scale,
            topk,
            dcp,
            kv_head_replicas,
            decode_rows,
            suffix,
            q_gathered=True,
            scale_row0=scale_row0,
            **qr,
        )
        early_dec_op = _get_msa_dcp_heads_op(
            sm_scale,
            topk,
            dcp,
            kv_head_replicas,
            decode_rows,
            suffix,
            q_dec=True,
            scale_row0=scale_row0,
            **qr,
        )
    # TPU_MINIMAX_M3_DCP_PALLAS_GATHER "kvq" (and "skvq", Shared layers only):
    # on DCP-attention steps whose K/V rows take the Pallas gather, the query
    # heads ride the same call (one entry barrier, not two) and the attention
    # op takes them gathered.
    rows_q_gather_op = None
    gathered_q_op = early_q_op
    if kv_heads > 1 and ("kvq" in pallas_rows or "skvq" in pallas_rows):
        rows_q_gather_op = _get_dcp_rows_gather_op(dcp, True)
        gathered_q_op = early_q_op or _get_msa_dcp_heads_op(
            sm_scale,
            topk,
            dcp,
            kv_head_replicas,
            decode_rows,
            suffix,
            q_gathered=True,
            scale_row0=scale_row0,
            **qr,
        )
    # MSA index reuse. One KV head (DCP 2): attend+merge, whose Full program
    # also returns the merged selection and whose Shared program takes it.
    # Several KV heads (head-parallel op): a Shared layer hands the op the
    # Full layer's local candidates, which the op gathers and merges into
    # the Full layer's selection (no scoring or top-k).
    reuse = index_reuse and _reuse_supported(
        kv_heads > 1 or (attend_rot_op is None and not _packed_collectives_enabled()),
        "4-bit caches",
        dcp,
        kv_heads,
        "needs, with one KV head per DCP group, "
        f"{msa_dcp_heads.EARLY_Q_GATHER_ENV} and the packed DCP collectives "
        "(TPU_MINIMAX_M3_DCP_MERGE_A2A_MAX_TOKENS / "
        "TPU_MINIMAX_M3_DCP_QCAND_GATHER_MAX_TOKENS) off",
    )
    write_op = am_select_op = am_given_op = None
    # TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER: head-parallel steps write
    # (write_op) and run the indexer inside the attention op, under the page
    # exchange.
    def indexed_ops(group=None, cached=0, ahead=0, next_row0=0):
        """The indexer-running head-parallel op, token-major and (K29
        "kvhm") head-major, and the head-major one taking the queries rotated
        and exchanged across the row split (K29 "qsend", else None), with XLA
        scheduling group `group` (`cached` / `ahead` / `next_row0`:
        `_get_msa_dcp_heads_indexed_op`'s)."""
        return tuple(
            _get_msa_dcp_heads_indexed_op(
                sm_scale,
                topk,
                init_blocks,
                local_blocks,
                dcp,
                kv_head_replicas,
                decode_rows,
                suffix,
                scale_row0=scale_row0,
                head_major=head_major,
                scheduling_group=group,
                q_sent=q_sent,
                cached=cached,
                ahead=ahead,
                next_row0=next_row0,
                **qr,
            )
            if (not head_major or msa_fp4.k29_glue("kvhm"))
            and (not q_sent or q_send_on)
            else None
            for head_major, q_sent in ((False, False), (True, False), (True, True))
        )

    # TPU_MINIMAX_M3_K29_GLUE "qsend": a kv-first row split step rotates its
    # queries and exchanges them across the row split's replicas while the KV
    # all-gather is in flight (`msa_dcp_heads.rotate_queries_exchange`), not
    # after it.
    q_send_on = (
        msa_fp4.rotate_send_enabled()
        and msa_fp4.k29_glue("kvhm")
        and bool(envs.TPU_MINIMAX_M3_SP_KV_FIRST_MIN_TOKENS)
        and kv_head_replicas > 1
        and msa_dcp_heads.hp_row_split()
    )
    indexed_op = indexed_hm_op = indexed_hm_qs_op = None
    if kv_heads > 1 and msa_dcp_heads.exchange_overlap_indexer():
        indexed_op, indexed_hm_op, indexed_hm_qs_op = indexed_ops()
        logger.info_once(
            "MiniMax M3 DCP: head-parallel steps run the indexer under the "
            "page exchange (%s)",
            msa_dcp_heads.OVERLAP_INDEXER_ENV,
        )
    if reuse or indexed_op is not None:
        write_op = _get_msa_dcp_write_op(
            dcp,
            suffix,
            True,
            **({"scale_row0": scale_row0} if scale_row0 else {}),
            **qr,
        )
    # TPU_MINIMAX_M3_K29_GLUE "kvhm": that path's group K/V and index
    # queries cross one lane-dense head-major all-gather
    # (`gather_group_kv_head_major`) instead of three token-major copies of a
    # padded [T, 3, 128] gather; the same values.
    write_hm_op = write_hm_qs_op = q_send_op = query_fence = None
    # 4-bit gather steps: the same writes, also folding the index queries
    # for the attention op (`fold_queries`), by q_sent.
    write_fold_ops = {}
    kv4_pack_op = None
    if indexed_hm_op is not None:
        # TPU_MINIMAX_M3_KV4_GATHER_MIN_TOKENS: that gather's K/V as 4-bit
        # nibbles and scales (`kv4_gather_step`).
        kv4_pack_op = _get_kv4_pack_op(kv_head_replicas)
        if envs.TPU_MINIMAX_M3_SP_KV_FIRST_MIN_TOKENS:
            from vllm_torchtpu.layers.adapter.custom_ops import (
                optimization_barrier_op as barrier,
            )

            query_fence = barrier.optimization_barrier_pair_op()
        write_hm_op = _get_msa_dcp_write_op(
            dcp, suffix, True, scale_row0=scale_row0, head_major=True, **qr
        )
        write_fold_ops[False] = _get_msa_dcp_write_op(
            dcp,
            suffix,
            True,
            scale_row0=scale_row0,
            head_major=True,
            fold_queries=True,
            **qr,
        )
        if indexed_hm_qs_op is not None and query_fence is not None:
            write_hm_qs_op, write_fold_ops[True] = (
                _get_msa_dcp_write_op(
                    dcp,
                    suffix,
                    True,
                    scale_row0=scale_row0,
                    head_major=True,
                    q_sent=True,
                    fold_queries=fold,
                    **qr,
                )
                for fold in (False, True)
            )
            q_send_op = _get_q_rotate_exchange_op(dcp, kv_head_replicas)
    # Under the SparseCore page exchange, each layer's own indexer ops
    # (`prepare_layer`), whose scheduling group ids differ between the
    # layers of a program; the shared ops otherwise (nothing to group).
    # The ids are fixed when the ops are built (layer id + 1), not drawn from
    # `streamindex_topk.config.reserve_scheduling_group_ids`: that counter
    # restarts for every traced program, while these ops are built once at
    # model init and reused by every bucket's program.
    layer_indexed_ops: dict[int, tuple] = {}
    # TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD: each layer's indexer ops that take
    # the buffers the previous layer exchanged for it (not on the first
    # layer) and the next layer's caches, whose exchange they return (not on
    # the last layer).
    layer_ahead_ops: dict[int, tuple] = {}

    def prepare_layer(
        layer_id: int, num_layers: int | None = None, next_row0: int = 0
    ) -> None:
        """`next_row0`: the next layer's first scale row (`scale_row0`)."""
        replicas = kv_head_replicas
        if indexed_op is None or not msa_dcp_heads.exchange_sc(
            replicas, msa_dcp_heads.exchange_direct(replicas)
        ):
            return
        layer_indexed_ops[layer_id] = indexed_ops(group=layer_id + 1)
        pct = envs.TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD
        if not pct or num_layers is None:
            return
        if msa_dcp_heads.exchange_sc_in_kernel_pages():
            return
        if not msa_prefill_pairs.always(envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS):
            logger.warning_once(
                "%s refused: it needs every MSA prefill call page-major "
                "(TPU_MINIMAX_M3_MSA_PREFILL_PAIRS in (0, 1)).",
                msa_dcp_heads.EXCHANGE_AHEAD_ENV,
            )
            return
        logger.info_once(
            "%s=%d: on head-parallel steps of < %d tokens, each layer's attention "
            "op exchanges %d%% of the next layer's cached pages; that layer "
            "exchanges the rest and the step's own pages after its KV write.",
            msa_dcp_heads.EXCHANGE_AHEAD_ENV,
            pct,
            envs.TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD_BELOW_TOKENS,
            pct,
        )
        last = layer_id + 1 == num_layers
        layer_ahead_ops[layer_id] = (
            indexed_ops(
                group=layer_id + 1,
                cached=pct if layer_id else 0,
                ahead=0 if last else pct,
                next_row0=next_row0,
            ),
            not last,
        )
    split_max = index_split_max_tokens()
    split_score_op = split_merge_op = split_merge_mine_op = None
    if split_max:
        split_score_op, split_merge_op, split_merge_mine_op = _get_msa_dcp_split_ops(
            topk,
            init_blocks,
            local_blocks,
            dcp,
            kv_heads,
            suffix,
            scale_row0=scale_row0,
            **qr,
        )
        logger.info_once(
            "MiniMax M3 DCP decode: steps of <= %d tokens score the index keys "
            "split over the DCP groups (TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS)",
            split_max,
        )
    if reuse and kv_heads == 1:
        am_select_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, True, suffix, "return", scale_row0=scale_row0
        )
        am_given_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, True, suffix, "given", scale_row0=scale_row0
        )
    fused_select_op = fused_given_op = None
    if (
        am_given_op is not None
        and fused_op is not None
        and envs.TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE
    ):
        fused_select_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, True, suffix, "return", fused=True,
            scale_row0=scale_row0,
        )
        fused_given_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, True, suffix, "given", fused=True,
            scale_row0=scale_row0,
        )
        logger.info_once(
            "MiniMax M3 DCP decode: MSA index reuse steps of <= %d tokens run the "
            "fused attention call (TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE=1)",
            min(fused_max, msa_dcp_fused.MAX_TOKENS),
        )

    q_fence = None
    if kv_heads > 1 and msa_dcp_heads.q_after_kv_enabled():
        from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
            optimization_barrier_pair_op,
        )

        q_fence = optimization_barrier_pair_op()
        logger.info_once(
            "%s=1: a Full layer's e4m3 MSA DCP query all-gather starts after its "
            "K/V all-gather.",
            msa_dcp_heads.Q_AFTER_KV_ENV,
        )

    def _fused_reuse(unfused, fused, num_tokens):
        """The fused reuse op for a step of `num_tokens` rows when eligible."""
        if fused is not None and msa_dcp_fused.eligible(
            num_tokens, fused_max, dcp=dcp, kv_heads=kv_heads
        ):
            return fused
        return unfused

    def op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index_q: torch.Tensor,
        index_k: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor,
        metadata: AttentionMetadata,
        *,
        dcp_rank: torch.Tensor,
        scale_cache: torch.Tensor,
        hadamard: torch.Tensor,
        index_reuse: dict | None = None,
        full: bool = True,
        dcp_lane: torch.Tensor | None = None,
        layer_id: int | None = None,
        row_amax: bool = False,
        next_caches: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # `row_amax`: a head-parallel step's indexer-running op also returns
        # the output rows' amax (`_get_msa_dcp_heads_indexed_op`): ``(out,
        # amax)`` then. `next_caches`: the next layer's KV and scale caches
        # (TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD).
        group = get_dcp_group()
        assert group is not None, "DCP group is not initialized"
        indexed, indexed_hm, indexed_hm_qs = layer_indexed_ops.get(
            layer_id, (indexed_op, indexed_hm_op, indexed_hm_qs_op)
        )
        if next_caches is not None:
            # Only the steps that exchange pages ahead read the next layer's
            # caches; read them on every step, here first (as dcp_lane
            # below), so every trace takes its inputs in one order.
            # (A word of each, converted and then multiplied by 0: whatever
            # its bits, dcp_rank keeps its value.)
            touched = [c.reshape(-1)[:1].to(dcp_rank.dtype) for c in next_caches]
            dcp_rank = dcp_rank + sum(touched) * 0
        if dcp_lane is not None:
            # Only the split scoring reads dcp_lane, and only steps of
            # SPLIT_MIN..SPLIT_MAX rows take it. The warmup's shape-variant
            # traces then differ in whether the buffer is a graph input at
            # all, and the live (largest) trace cannot adopt the split-window
            # buckets compiled by an earlier trace (ShapeSpecializationError
            # "inputs differ"). Consume it on every step, at one place, so
            # every trace takes the same inputs in the same order. A (1,)
            # int op; the value of dcp_rank is unchanged.
            dcp_rank = dcp_rank + dcp_lane * 0
        projected = _projected_group_rows(k, dcp, kv_head_replicas)
        if projected:
            # TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ: nothing to gather, but the
            # rows and then dcp_rank are read first, where the gathers read
            # them: the decode and head-parallel traces then take the compiled
            # region's inputs in one order (shape_variants;
            # tests/utils/placeholder_signature.py). Slices of the concat
            # are its operands, so XLA keeps no copy.
            rows = torch.cat((k, v, index_q), dim=-1)
            k, v, index_q = rows.split(k.shape[-1], dim=-1)
            dcp_rank = dcp_rank.clone()
        if not reuse:
            index_reuse = None
        # A Full layer's attention op of an index-reuse step (the fused call
        # when eligible).
        select_op = (
            _fused_reuse(am_select_op, fused_select_op, k.shape[0])
            if index_reuse is not None and am_select_op is not None
            else None
        )
        shared = index_reuse is not None and not full
        if shared and am_given_op is not None:
            # Shared layer, one KV head: write (and rotate this rank's
            # queries), then attend over the Full layer's selection.
            new_kv_cache, new_index_cache, new_scale_cache, q = write_op(
                k,
                v,
                index_k,
                kv_cache,
                index_cache,
                scale_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                dcp_rank,
                q.contiguous(),
            )
            kv_cache.copy_(new_kv_cache)
            index_cache.copy_(new_index_cache)
            scale_cache.copy_(new_scale_cache)
            given_op = _fused_reuse(am_given_op, fused_given_op, k.shape[0])
            # The fused op also takes the Full layer's work list.
            fused = given_op is fused_given_op
            work = (index_reuse["work_list"],) if fused else ()
            return given_op(
                dcp_rank,
                q,
                kv_cache,
                index_reuse["selected"],
                *work,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                scale_cache,
                hadamard,
            )
        # Gathers ahead of the scoring op, which they do not feed, so they
        # can overlap the indexer (`msa_dcp_heads.EARLY_Q_GATHER_ENV`).
        q_all = q_dec = None
        if early_q_op is not None:
            if msa_dcp_heads.uses_dcp_attention(
                q.shape[0], metadata.seq_lens.shape[0], decode_rows
            ):
                q_all = gather_query_heads(q, group)
            else:  # head-parallel step: only its decode rows take the gather
                q_dec = gather_query_heads(
                    decode_rows_q_op(
                        q.contiguous(),
                        metadata.query_start_loc,
                        metadata.request_distribution,
                    ),
                    group,
                )
        elif attend_rot_op is not None:
            q_all = gather_query_heads(q, group)
        num_tokens = q.shape[0]
        # "skvq": a Shared layer's heads ride its K/V call where its whole
        # prologue would otherwise wait for the SparseCore query gather; a
        # Full layer's gather has its indexer to hide under.
        shared_rides = shared and msa_dcp_gather.routes("skvq", num_tokens)
        # Projected group rows cross no gather for the heads to ride.
        q_rides_rows = (
            rows_q_gather_op is not None
            and not projected
            and q_all is None
            and q_dec is None
            and (msa_dcp_gather.routes("kvq", num_tokens) or shared_rides)
            and num_tokens % kv_head_replicas == 0
            and msa_dcp_heads.uses_dcp_attention(
                num_tokens, metadata.seq_lens.shape[0], decode_rows
            )
        )
        # The heads cross a "kvq" gather as e4m3 where the attention's QK dot
        # takes e4m3 queries anyway (the same bits, half the bytes): already
        # rotated there, so the gathered-heads op does not rotate e4m3 values.
        q_wire = (
            q.to(torch.float8_e4m3fn)
            if q_rides_rows
            and (
                msa_dcp_heads.q_gather_fp8(num_tokens)
                or (shared_rides and msa_attention_lse.decode_qk8(num_tokens))
            )
            and msa_fp4.queries_prerotated(queries_prerotated, num_tokens)
            else q
        )
        # Projected group rows are written where they are, as gathered ones.
        owner_write = bool(owner_ops) and not projected and owner_write_takes(
            num_tokens,
            k,
            index_k,
            kv_cache,
            scale_cache,
            kv_heads=kv_heads,
            kv_head_replicas=kv_head_replicas,
            scale_row0=scale_row0,
            queries_prerotated=queries_prerotated,
        )
        if shared and owner_write:
            # Shared layer, several KV heads: each token's K/V rows to the
            # rank storing them, written there (the riding query heads
            # gathered in the same call), and the Full layer's candidates.
            with_q = q_rides_rows and msa_dcp_gather.routes("shared", num_tokens)
            rows = _owner_rows((k, v), kv_head_replicas, dcp_rank)
            q_in = (q_wire.transpose(0, 1).contiguous(),) if with_q else ()
            new_kv_cache, new_index_cache, new_scale_cache, *gathered = (
                owner_ops[False, with_q](
                    dcp_rank,
                    rows,
                    index_k,
                    *q_in,
                    kv_cache,
                    index_cache,
                    scale_cache,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                )
            )
            if gathered:
                q_all = gathered[0].reshape(-1, num_tokens, q.shape[2])
                q_all = q_all.transpose(0, 1)
            # The layout the replaced write op handed on (its q, pre-rotated).
            q = q.contiguous()
            candidates = index_reuse["candidates"]
        elif shared:
            # Shared layer, several KV heads: the group's K/V only (no index
            # queries), the writes, and the Full layer's local candidates.
            with_q = q_rides_rows and msa_dcp_gather.routes("shared", num_tokens)
            k, v, *gathered = _gather_group_rows(
                (k, v),
                group,
                dcp,
                kv_head_replicas,
                dcp_rank,
                rows_q_gather_op if with_q else rows_gather_op,
                route="shared",
                q=q_wire if with_q else None,
            )
            if gathered:
                q_all = gathered[0]
            new_kv_cache, new_index_cache, new_scale_cache, q = write_op(
                k,
                v,
                index_k,
                kv_cache,
                index_cache,
                scale_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                dcp_rank,
                q.contiguous(),
            )
            candidates = index_reuse["candidates"]
        elif (
            split_score_op is not None
            and dcp_lane is not None
            and max(1, envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MIN_TOKENS)
            <= k.shape[0]
            <= split_max
            and not msa_indexer.is_prefill_step(
                kv_heads * k.shape[0], metadata.seq_lens.shape[0]
            )
        ):
            # Index heads of every TP rank (rank i holds head
            # i // kv_head_replicas), this rank's write and its part of the
            # pages for all heads, then every part to every rank. Also the
            # Full layers of an index-reuse step (Shared layers took the
            # branch above): the merged candidates equal the score op's bit
            # for bit, so the reuse selection is unchanged.
            # Both exchanges are a few tens of KiB per rank: latency-bound, by
            # the Pallas group exchange among this DCP rank's members of the
            # lanes when armed (`tp_group_exchange`; each lane's members hold
            # the same index head), else the small all-gather (`tp_all_gather`).
            # Both fit their 256 KiB cap at every bucket of the split window
            # (<= 512 tokens), so the window's traces all take the same path.
            # Under the exchange's gate (one head per rank, replicated over the
            # DCP group) the index heads are the lanes.
            tp_size = get_tp_group().world_size
            heads_total = index_q.shape[1] * tp_size // kv_head_replicas
            stride = kv_head_replicas if index_q.shape[1] == 1 else 0
            heads = pallas_all_reduce.tp_group_exchange(
                index_q.contiguous(), stride, gather=True
            )
            if heads is not None:
                index_q = heads.squeeze(2).transpose(0, 1).contiguous()
            else:
                index_q = pallas_all_reduce.tp_all_gather(index_q.contiguous(), dim=1)[
                    :, ::kv_head_replicas
                ].contiguous()
            if kv_heads > 1:
                k, v = _gather_group_rows(
                    (k, v), group, dcp, kv_head_replicas, dcp_rank, rows_gather_op
                )
            new_kv_cache, new_index_cache, new_scale_cache, parts, q = split_score_op(
                k,
                v,
                index_q,
                index_k,
                kv_cache,
                index_cache,
                scale_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                metadata.request_distribution,
                dcp_rank,
                dcp_lane,
                q.contiguous(),
            )
            mine = None
            if heads is not None:
                by_lane = parts.reshape(heads_total, -1, *parts.shape[1:])
                mine = pallas_all_reduce.tp_group_exchange(
                    by_lane, stride, gather=False
                )
            # A Full layer's fused attention call merges the lanes' lists itself
            # (`msa_dcp_fused`: in the call, ahead of its barrier).
            parts_to_fused = (
                mine is not None
                and kv_heads == 1
                and select_op is not None
                and select_op is fused_select_op
            )
            if parts_to_fused:
                candidates = mine.squeeze(1)  # [lanes, T, 2 * topk]
            elif mine is not None:
                candidates = split_merge_mine_op(mine)
            else:
                parts = pallas_all_reduce.tp_all_gather(parts.unsqueeze(0), dim=0)
                candidates = split_merge_op(parts, dcp_rank, dcp_lane)
        elif (
            indexed_op is not None
            and index_reuse is None
            and score_hm_op is None
            and q_all is None
            and q_dec is None
            and not msa_dcp_heads.uses_dcp_attention(
                q.shape[0], metadata.seq_lens.shape[0], decode_rows
            )
        ):
            # Head-parallel step: the writes alone, then the indexer inside
            # the attention op (under the page exchange). The same caches,
            # candidates and output bits as the scoring op's path.
            ahead_in = ()
            if layer_id in layer_ahead_ops and msa_dcp_heads.exchange_ahead(
                q.shape[0],
                kv_cache.numel() * kv_cache.element_size(),  # this rank's shard
                kv_head_replicas,
            ):
                # TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD: this layer's buffers
                # exchanged by the previous layer, and the next layer's caches.
                ops, takes_next = layer_ahead_ops[layer_id]
                indexed, indexed_hm, indexed_hm_qs = ops
                if layer_id:
                    cached = _exchanged_ahead.pop(layer_id, None)
                    if cached is None:
                        raise RuntimeError(
                            f"layer {layer_id - 1} did not exchange layer {layer_id}'s "
                            "pages ahead: every layer of a step takes the same path"
                        )
                    ahead_in += cached
                if takes_next:
                    if next_caches is None:
                        raise ValueError(f"layer {layer_id} misses the next caches")
                    ahead_in += next_caches

            def attended(out):
                """The attention op's result (`row_amax`), after the next
                layer's exchanged buffers it may return are put aside."""
                if len(out) > 2:
                    _exchanged_ahead[layer_id + 1] = tuple(out[2:])
                return out[:2] if row_amax else out[0]

            kvq = None
            kv4 = write_hm_op is not None and kv4_gather_step(k, kv_head_replicas)
            if write_hm_op is not None:
                kvq = gather_group_kv_head_major(
                    k,
                    v,
                    index_q,
                    group,
                    dcp,
                    kv_head_replicas,
                    dcp_rank,
                    kv4_pack_op=kv4_pack_op if kv4 else None,
                )
            kv_first = query_fence is not None and kv_first_step(k.shape[0])
            q_sent = (
                kvq is not None
                and kv_first
                and q_send_op is not None
                and indexed_hm_qs is not None
                and msa_fp4.rotate_send_rows_ok(
                    q.shape[0],
                    kv_head_replicas,
                    msa_dcp_heads.q_send_run(q.shape[0], kv_head_replicas),
                )
            )
            if q_sent:
                q = q_send_op(dcp_rank, q.contiguous())
            if kvq is not None and kv_first:
                # A kv-first step's query heads are not inputs of the gather:
                # finish them before anything reads its result, so they run
                # while it is in flight.
                q, kvq = query_fence(q.contiguous(), kvq)
            if kvq is not None:
                write = write_hm_qs_op if q_sent else write_hm_op
                # A 4-bit gather's index queries folded by the write kernel
                # while its runs' copies are in flight, instead of by the
                # attention op.
                fold = (
                    kv4
                    and msa_write.is_kv4_packed(kvq)  # not this rank's own rows
                    and q_sent in write_fold_ops
                    and msa_write.fold_queries_ok(
                        k.shape[0], kv_head_replicas, kv_heads
                    )
                )
                if fold:
                    write = write_fold_ops[q_sent]
                new_kv_cache, new_index_cache, new_scale_cache, q, *folded = write(
                    kvq,
                    index_k,
                    kv_cache,
                    index_cache,
                    scale_cache,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                    dcp_rank,
                    q.contiguous(),
                )
                kv_cache.copy_(new_kv_cache)
                index_cache.copy_(new_index_cache)
                scale_cache.copy_(new_scale_cache)
                out = (indexed_hm_qs if q_sent else indexed_hm)(
                    dcp_rank,
                    q,
                    kv_cache,
                    scale_cache,
                    folded[0] if fold else kvq,
                    index_cache,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                    metadata.request_distribution,
                    *ahead_in,
                )
                return attended(out)
            k, v, index_q = gather_group_kv(
                k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
            )
            new_kv_cache, new_index_cache, new_scale_cache, q = write_op(
                k,
                v,
                index_k,
                kv_cache,
                index_cache,
                scale_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                dcp_rank,
                q.contiguous(),
            )
            kv_cache.copy_(new_kv_cache)
            index_cache.copy_(new_index_cache)
            scale_cache.copy_(new_scale_cache)
            out = indexed(
                dcp_rank,
                q,
                kv_cache,
                scale_cache,
                index_q.contiguous(),
                index_cache,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                metadata.request_distribution,
                *ahead_in,
            )
            return attended(out)
        else:
            kvq = None
            if score_hm_op is not None:
                kvq = gather_group_kv_head_major(
                    k,
                    v,
                    index_q,
                    group,
                    dcp,
                    kv_head_replicas,
                    dcp_rank,
                    gather_op=rows_gather_op,
                )
            if kvq is not None:
                score, score_in = score_hm_op, (kvq,)
            elif owner_write:
                # Each token's K/V rows to the rank storing them, written
                # there; the index queries (and riding query heads) gathered
                # in the same call; the scoring op then only scores.
                with_q = q_rides_rows and msa_dcp_gather.routes("rows", num_tokens)
                rows = _owner_rows((k, v, index_q), kv_head_replicas, dcp_rank)
                q_in = (q_wire.transpose(0, 1).contiguous(),) if with_q else ()
                owner_op = owner_ops[True, with_q]
                new_kv_cache, new_index_cache, new_scale_cache, *gathered = (
                    owner_op(
                        dcp_rank,
                        rows,
                        index_k,
                        *q_in,
                        kv_cache,
                        index_cache,
                        scale_cache,
                        metadata.seq_lens,
                        metadata.block_tables,
                        metadata.query_start_loc,
                    )
                )
                index_parts, *gathered = gathered
                if gathered:
                    q_all = gathered[0].reshape(-1, num_tokens, q.shape[2])
                    q_all = q_all.transpose(0, 1)
                score, score_in = score_owned_op, (index_parts,)
            else:
                if kv_heads > 1:
                    with_q = q_rides_rows and msa_dcp_gather.routes(
                        "rows", num_tokens
                    )
                    k, v, index_q, *gathered = _gather_group_rows(
                        (k, v, index_q),
                        group,
                        dcp,
                        kv_head_replicas,
                        dcp_rank,
                        rows_q_gather_op if with_q else rows_gather_op,
                        q=q_wire if with_q else None,
                    )
                    if gathered:
                        q_all = gathered[0]
                score, score_in = score_op, (k, v, index_q)
            if (
                q_fence is not None
                and q_all is None
                and msa_dcp_heads.q_after_kv(q.shape[0])
            ):
                # The query gather (in the heads op) has slack until the scoring
                # op ends: issue it once the K/V gather has landed, so the two
                # do not share the links.
                q, gathered = q_fence(q.contiguous(), score_in[0])
                score_in = (gathered, *score_in[1:])
            if score is score_owned_op:
                candidates, q = score(
                    *score_in,
                    new_index_cache,
                    new_scale_cache,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                    metadata.request_distribution,
                    dcp_rank,
                    q.contiguous(),
                )
            else:
                new_kv_cache, new_index_cache, new_scale_cache, candidates, q = score(
                    *score_in,
                    index_k,
                    kv_cache,
                    index_cache,
                    scale_cache,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                    metadata.request_distribution,
                    dcp_rank,
                    q.contiguous(),
                )
        if index_reuse is not None and not shared and kv_heads > 1:
            index_reuse["candidates"] = candidates
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        scale_cache.copy_(new_scale_cache)
        if select_op is not None:
            out, index_reuse["selected"], *work = select_op(
                dcp_rank,
                q,
                kv_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                scale_cache,
                hadamard,
            )
            if work:  # the fused op's work list, for the Shared layer's call
                index_reuse["work_list"] = work[0]
            return out
        if q_dec is not None:
            return early_dec_op(
                dcp_rank,
                q,
                kv_cache,
                scale_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                metadata.request_distribution,
                q_dec,
            )
        if q_all is not None and gathered_q_op is not None:
            return gathered_q_op(
                dcp_rank,
                q_all,
                kv_cache,
                scale_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                metadata.request_distribution,
            )
        if heads_op is not None:
            return heads_op(
                dcp_rank,
                q,
                kv_cache,
                scale_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                metadata.request_distribution,
            )
        if attend_rot_op is None and not _packed_step(q.shape[0]):
            assert attend_merge_op is not None
            if fused_op is not None and msa_dcp_fused.eligible(
                k.shape[0], fused_max, dcp=dcp, kv_heads=kv_heads
            ):
                return fused_op(
                    dcp_rank,
                    q,
                    kv_cache,
                    candidates,
                    metadata.seq_lens,
                    metadata.block_tables,
                    metadata.query_start_loc,
                    scale_cache,
                    hadamard,
                )
            return attend_merge_op(
                dcp_rank,
                q,
                kv_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
                scale_cache,
                hadamard,
            )
        # TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER (query heads gathered ahead of the
        # scoring op) or the packed DCP collectives: attend, then merge.
        if q_all is None and _packed_gather(q.shape[0]):
            q_all, candidates = dcp_pack.gather_queries_and_candidates(
                q, candidates, group
            )
            attend = attend_op
        else:
            candidates = group.all_gather(candidates.unsqueeze(0), dim=0)
            if q_all is None:
                q_all = gather_query_heads(q, group)
                attend = attend_op
            else:
                attend = attend_rot_op
        out, lse = attend(
            q_all,
            kv_cache,
            scale_cache,
            candidates,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            dcp_rank,
        )
        return merge_head_partials(out, lse, group, hadamard)

    op.index_reuse = reuse
    op.prepare_layer = prepare_layer
    op.exchanges_ahead = lambda layer_id: layer_id in layer_ahead_ops
    return op


def index_split_max_tokens() -> int:
    """TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS (0 = off)."""
    return envs.TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS


def _get_msa_dcp_split_ops(
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    kv_heads: int,
    suffix: str,
    scale_row0: int = 0,
    queries_prerotated: bool = False,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS (`msa_dcp.split_candidates`):
    ``(score_op, merge_op)``. The score op writes this rank's tokens (4-bit
    caches), scores part ``lane`` of its pages for every index head and
    rotates its queries; the caller all-gathers the parts over the TP group;
    the merge op keeps this rank's member's parts of its group's heads and
    merges them into the candidates `msa_write_and_candidates_dcp` returns."""

    def _score_jax(
        k: jax.Array,
        v: jax.Array,
        index_q: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
        dcp_lane: jax.Array,
        q: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        rotated = msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
        kv_cache, index_cache, scale_cache = msa_dcp.msa_write_dcp(
            k,
            v,
            index_k,
            kv_cache,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            rank=dcp_rank,
            dcp=dcp,
            scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
        )
        parts = msa_dcp.split_candidates(
            index_q,
            index_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=dcp_rank,
            part=dcp_lane,
            parts=index_q.shape[1] // kv_heads,
            dcp=dcp,
            cache_heads=kv_heads,
            scale_cache=scale_cache,
            index_q_rotated=rotated,
        )
        return (
            kv_cache,
            index_cache,
            msa_fp4.pages_of(scale_cache),
            parts,
            msa_fp4.rotate_queries_unless(q, rotated),
        )

    def _merge_jax(
        parts: jax.Array, dcp_rank: jax.Array, dcp_lane: jax.Array
    ) -> jax.Array:
        # parts [tp, H, T, 2K] in TP-rank order (rank = lane * dcp + member):
        # this member's rank in every lane.
        lanes = parts.shape[0] // dcp
        member = msa_dcp.rank_array(dcp_rank)[0]
        mine = parts.reshape(lanes, dcp, *parts.shape[1:])
        mine = jax.lax.dynamic_index_in_dim(mine, member, 1, keepdims=False)
        return msa_dcp.split_merge(mine, dcp_lane, kv_heads, topk)

    score_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_fp4_split_score_{suffix}",
        _score_jax,
        donate_argnums=(
            _SHARD_KV_CACHE_ARG,
            _SHARD_INDEX_CACHE_ARG,
            _DCP_SCALE_CACHE_ARG,
        ),
    )
    score_op.register_fake(
        lambda k, v, index_q, index_k, kv_cache, index_cache, scale_cache, *args: (
            torch.empty_like(kv_cache),
            torch.empty_like(index_cache),
            torch.empty_like(scale_cache),
            torch.empty(
                (index_q.shape[1], k.shape[0], 2 * topk),
                dtype=torch.float32,
                device=k.device,
            ),
            torch.empty_like(args[-1]),
        )
    )
    merge_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_split_merge_{suffix}", _merge_jax
    )
    merge_op.register_fake(
        lambda parts, dcp_rank, dcp_lane: parts.new_empty(
            (parts.shape[2], kv_heads * 2 * topk)
        )
    )

    def _merge_mine_jax(mine: jax.Array) -> jax.Array:
        # mine [lanes, G, T, 2K]: this rank's heads from its member in every lane.
        return msa_dcp.split_merge(mine, 0, kv_heads, topk)

    merge_mine_op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_split_merge_mine_{suffix}", _merge_mine_jax
    )
    merge_mine_op.register_fake(
        lambda mine: mine.new_empty((mine.shape[2], kv_heads * 2 * topk))
    )
    return score_op, merge_op, merge_mine_op


def _fused_decode_op(
    sm_scale: float,
    topk: int,
    dcp: int,
    kv_heads: int,
    fp4: bool,
    suffix: str,
    scale_row0: int = 0,
) -> tuple[int, Callable[..., Any] | None]:
    """TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS: ``(max tokens, op)`` of
    the fused attention call (`msa_dcp_fused`) that small decode steps of a
    DCP pair over one KV head take in place of the attend+merge op; ``(0,
    None)`` when off or not applicable."""
    fused_max = envs.TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS
    if not fused_max or dcp != 2 or kv_heads != 1:
        return 0, None
    logger.info_once(
        "MiniMax M3 DCP decode: steps of <= %d tokens run the fused attention "
        "call (%s=%d)",
        min(fused_max, msa_dcp_fused.MAX_TOKENS),
        msa_dcp_fused.FUSED_ENV,
        fused_max,
    )
    return fused_max, _get_msa_dcp_attend_merge_op(
        sm_scale, topk, dcp, fp4, suffix, fused=True, scale_row0=scale_row0
    )


def _get_msa_dcp_attend_merge_op(
    sm_scale: float,
    topk: int,
    dcp: int,
    fp4: bool,
    suffix: str,
    selection: str = "candidates",
    fused: bool = False,
    scale_row0: int = 0,
) -> Callable[..., Any]:
    """The attention half of the DCP op over one KV head, as one SPMD op over
    the DCP mesh (`msa_dcp.attend_and_merge`): this rank's head-major
    queries and its candidates in, its heads' merged output ``[T, Hl * D]``
    out. With `fp4` it also takes the scale cache and the hadamard.

    ``selection`` (MSA index reuse, `msa_dcp.SELECTIONS`): "return" also
    returns this rank's copy of the merged selection ``[T, 1, topk]`` int32
    (two outputs: the JAX return annotation, from which torch_tpu derives
    the op schema, is a pair); "given" takes that selection in place of the
    candidates. The `fused` "return" op also returns this rank's work list
    over the selection (`msa_dcp_fused.work_list_length`), which the fused
    "given" op takes after the selection: the op's outputs after the first
    are the next Shared layer's selection arguments."""
    if selection not in msa_dcp.SELECTIONS:
        raise ValueError(
            f"selection must be one of {msa_dcp.SELECTIONS}, got {selection!r}"
        )
    two = selection == "return"
    work = fused and selection != "candidates"
    if fused and selection != "candidates" and not envs.TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE:
        raise ValueError(
            "the fused DCP attention takes a selection only with "
            "TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE=1"
        )
    if work and not fp4:
        raise ValueError(
            "the fused DCP attention reuses a selection on 4-bit caches only"
        )
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    # rank, q, kv_cache, candidates, (work: fused "given") | seq_lens,
    # block_tables, query_start_loc | (scale_cache, hadamard)
    given_work = work and selection == "given"
    specs = (
        (sharded,) * (4 + given_work)
        + (replicated,) * 3
        + ((sharded, replicated) if fp4 else ())
    )

    def fused_given(rank, q, kv_cache, selected, work_list, *args, **kwargs):
        return msa_dcp_fused.fused_attend_and_merge(
            rank, q, kv_cache, selected, *args, work=work_list, **kwargs
        )

    if given_work:
        attend = fused_given
    elif fused:
        attend = msa_dcp_fused.fused_attend_and_merge
    else:
        attend = msa_dcp.attend_and_merge
    body = jax.shard_map(
        functools.partial(
            _at_scale_row(attend, 7 + given_work, scale_row0),  # scale_cache
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            sm_scale=sm_scale,
            topk=topk,
            **({"selection": selection} if selection != "candidates" else {}),
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=(sharded,) * (2 + work) if two else sharded,
        check_vma=False,
    )

    def run(*args):
        return body(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # torch_tpu reads the operand types and the op's outputs from these
    # annotations ("return" has two outputs: `_attend_two_jax`).
    def _attend_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
    ) -> jax.Array:
        return run(
            dcp_rank, q, kv_cache, candidates, seq_lens, block_tables, query_start_loc
        )

    def _attend_two_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return run(
            dcp_rank, q, kv_cache, candidates, seq_lens, block_tables, query_start_loc
        )

    def _attend_fp4_two_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        scale_cache: jax.Array,
        hadamard: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return run(
            dcp_rank,
            q,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            scale_cache,
            hadamard,
        )

    def _attend_fp4_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        scale_cache: jax.Array,
        hadamard: jax.Array,
    ) -> jax.Array:
        return run(
            dcp_rank,
            q,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            scale_cache,
            hadamard,
        )

    def _attend_fp4_three_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        scale_cache: jax.Array,
        hadamard: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return run(
            dcp_rank,
            q,
            kv_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            scale_cache,
            hadamard,
        )

    def _attend_fp4_given_work_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        selected: jax.Array,
        work_list: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        scale_cache: jax.Array,
        hadamard: jax.Array,
    ) -> jax.Array:
        return run(
            dcp_rank,
            q,
            kv_cache,
            selected,
            work_list,
            seq_lens,
            block_tables,
            query_start_loc,
            scale_cache,
            hadamard,
        )

    name = f"pallas::minimax_m3_msa_dcp_attend_merge_{suffix}_fp4{int(fp4)}"
    if fused:
        name += "_fused"
    if selection != "candidates":
        name += f"_sel_{selection}"
    if work:
        fn = _attend_fp4_three_jax if two else _attend_fp4_given_work_jax
    elif two:
        fn = _attend_fp4_two_jax if fp4 else _attend_two_jax
    else:
        fn = _attend_fp4_jax if fp4 else _attend_jax
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        # A sequence, one spec per output (a bare spec reads as its axes).
        output_partition_specs=(sharded,) * (2 + work) if two else (sharded,),
    )

    def _fake(dcp_rank, q, *args):
        num_heads, num_tokens, head_dim = q.shape
        out = q.new_empty((num_tokens, num_heads * head_dim))
        if two:
            sel = torch.empty((num_tokens, 1, topk), dtype=torch.int32, device=q.device)
            if not work:
                return out, sel
            length = msa_dcp_fused.work_list_length(num_tokens, topk)
            work_list = torch.empty((1, length), dtype=torch.int32, device=q.device)
            return out, sel, work_list
        return out

    op.register_fake(_fake)
    return op


@functools.cache
def _merge_rh_table(mesh, dcp: int):
    """`msa_dcp_heads.merge_rh_table` of the DCP mesh (one DCP group: the
    whole mesh), else None."""
    if mesh.size != dcp:
        return None
    from vllm_torchtpu.distributed import pallas_all_reduce

    return msa_dcp_heads.merge_rh_table(pallas_all_reduce.device_layout(mesh), dcp)


def _get_msa_dcp_heads_op(
    sm_scale: float,
    topk: int,
    dcp: int,
    kv_head_replicas: int,
    decode_rows: int,
    suffix: str,
    q_gathered: bool = False,
    q_dec: bool = False,
    scale_row0: int = 0,
    queries_prerotated: bool = False,
) -> Callable[..., torch.Tensor]:
    """The attention half of the 4-bit DCP op over several KV heads, as one
    SPMD op over the DCP mesh (`msa_dcp_heads.attend_and_merge`): its
    collectives run inside the program, so a long step can pick its paths
    and their sizes from the step's requests. `q_gathered`: the op takes the
    group's unrotated query heads, gathered by the caller. `q_dec`: the op
    takes one more input, the gathered unrotated heads of a head-parallel
    step's compacted decode rows."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    specs = (sharded,) * 5 + (replicated,) * 4 + ((sharded,) if q_dec else ())
    fn = msa_dcp_heads.attend_and_merge
    if q_dec:

        def fn(*args, **kwargs):
            return msa_dcp_heads.attend_and_merge(*args[:9], q_dec=args[9], **kwargs)

    body = jax.shard_map(
        functools.partial(
            _at_scale_row(fn, 3, scale_row0),  # scale_cache: argument 3
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            sm_scale=sm_scale,
            topk=topk,
            decode_rows=decode_rows,
            rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION,
            q_gathered=q_gathered,
            queries_prerotated=queries_prerotated,
            rh_table=_merge_rh_table(mesh, dcp),
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=sharded,
        check_vma=False,
    )

    # torch_tpu reads the operand types from these annotations.
    def _attend_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> jax.Array:
        args = (
            dcp_rank,
            q,
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        return body(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    def _attend_dec_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        candidates: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        q_dec: jax.Array,
    ) -> jax.Array:
        args = (
            dcp_rank,
            q,
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            q_dec,
        )
        return body(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_heads_attend_{suffix}_r{decode_rows}"
        + ("_qg" if q_gathered else "")
        + ("_qd" if q_dec else ""),
        _attend_dec_jax if q_dec else _attend_jax,
        mesh=mesh,
        input_partition_specs=specs,
        # A sequence, one spec per output (a bare spec reads as its axes).
        output_partition_specs=(sharded,),
    )
    def _fake(dcp_rank, q, kv_cache, scale_cache, candidates, seq_lens, *args):
        # TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS: a folded decode step returns
        # every group head's partial, [T, dcp * Hl, D].
        heads = q.shape[1] if q_gathered else q.shape[1] * dcp
        if not msa_dcp_heads.heads_fold_applies(
            q.shape[0], seq_lens.shape[0], decode_rows
        ):
            heads //= dcp
        # e4m3 queries (decode qk8) attend into bf16 outputs.
        dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        return q.new_empty((q.shape[0], heads, q.shape[2]), dtype=dtype)

    op.register_fake(_fake)
    return op


@functools.cache
def _get_q_rotate_exchange_op(
    dcp: int, replicas: int
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """`msa_dcp_heads.rotate_queries_exchange` of this rank's queries ``[T,
    Hl, D]`` as a torch op over the DCP mesh (TPU_MINIMAX_M3_K29_GLUE
    "qsend")."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded = PartitionSpec(DCP_AXIS_NAME)
    body = jax.shard_map(
        functools.partial(
            msa_dcp_heads.rotate_queries_exchange, axis=DCP_AXIS_NAME, replicas=replicas
        ),
        mesh=mesh,
        in_specs=(sharded, sharded),
        out_specs=sharded,
        check_vma=False,
    )

    def _exchange_jax(dcp_rank: jax.Array, q: jax.Array) -> jax.Array:
        return body(
            jax.device_put(q, NamedSharding(mesh, sharded)),
            jax.device_put(dcp_rank, NamedSharding(mesh, sharded)),
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_q_rotate_exchange_d{dcp}_r{replicas}",
        _exchange_jax,
        mesh=mesh,
        input_partition_specs=(sharded, sharded),
        output_partition_specs=(sharded,),
    )
    op.register_fake(lambda dcp_rank, q: torch.empty_like(q))
    return op


def _get_msa_dcp_heads_indexed_op(
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    kv_head_replicas: int,
    decode_rows: int,
    suffix: str,
    scale_row0: int = 0,
    head_major: bool = False,
    queries_prerotated: bool = False,
    scheduling_group: int | None = None,
    q_sent: bool = False,
    cached: int = 0,
    ahead: int = 0,
    next_row0: int = 0,
) -> Callable[..., torch.Tensor]:
    """`_get_msa_dcp_heads_op` that also runs the indexer
    (`msa_dcp_heads.attend_and_merge_indexed`,
    TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER): it takes the group's index
    queries and the index cache in place of the candidates, after the
    write-only scoring op. `head_major` (TPU_MINIMAX_M3_K29_GLUE "kvhm"):
    the index queries come as `gather_group_kv_head_major`'s ``[G, T, 3 *
    D]`` (split here, where XLA fuses the split into its consumers).
    `scheduling_group`: the op's XLA scheduling group id for the SparseCore
    page exchange and the indexer work it overlaps; ids must differ between
    the op's calls in one program, so each layer takes its own op.
    `q_sent` (`head_major`): the queries come rotated and exchanged across
    the row split's replicas (`msa_dcp_heads.rotate_queries_exchange`).
    Returns the attention output and its rows' amax (`attend_and_merge`'s
    `row_amax`).

    TPU_MINIMAX_M3_HP_EXCHANGE_AHEAD (`msa_dcp_heads.exchange_ahead` steps
    only): `cached` (its percentage) takes two more operands, the page
    buffers the previous layer's op exchanged for this layer; `ahead` takes
    the next layer's KV and scale caches (its first scale row `next_row0`)
    after those and returns their exchanged buffers after the amax."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    extra_in = 2 * (bool(cached) + bool(ahead))
    specs = (sharded,) * 6 + (replicated,) * 4 + (sharded,) * extra_in
    out_specs = (sharded,) * (4 if ahead else 2)
    fn = msa_dcp_heads.attend_and_merge_indexed
    if head_major:

        def fn(rank, q, kv_cache, scale_cache, kvq, *args, **kwargs):
            # The index queries rotated straight from their head-major lanes
            # (or a 4-bit gather's index-query rows) into the token-major rows
            # the indexer folds (no relayout copy of the transposed view),
            # where that kernel applies. Rows ``[T * G, D]`` (2-D): the write
            # op folded and rotated them already (its `fold_queries`).
            if kvq.ndim == 2:
                return msa_dcp_heads.attend_and_merge_indexed(
                    rank,
                    q,
                    kv_cache,
                    scale_cache,
                    kvq.reshape(-1, dcp // kv_head_replicas, kvq.shape[1]),
                    *args,
                    index_q_rotated=True,
                    **kwargs,
                )
            packed = msa_write.is_kv4_packed(kvq)
            if packed:
                head_dim = kvq.shape[2]
                reps = kv_head_replicas
                num_tokens = msa_write.kv4_packed_part(kvq.shape[1]) * reps
                prerotated = msa_fp4.queries_prerotated(queries_prerotated, num_tokens)
                index_q = None
                if not prerotated:
                    index_q = msa_fp4.rotate_packed_head_major_queries(
                        kvq, reps, num_tokens
                    )
            else:
                head_dim = kvq.shape[2] // 3
                prerotated = msa_fp4.queries_prerotated(queries_prerotated, q.shape[0])
                index_q = (
                    msa_fp4.rotate_head_major_queries(kvq, lane_block=2)
                    if head_dim == 128 and not prerotated
                    else None
                )
            rotated = index_q is not None
            if not rotated and packed:
                index_q = msa_fp4.packed_head_major_queries(
                    kvq, kv_head_replicas, num_tokens
                ).transpose(1, 0, 2)
            elif not rotated:
                index_q = split_head_major_kv(kvq)[2]
            return msa_dcp_heads.attend_and_merge_indexed(
                rank,
                q,
                kv_cache,
                scale_cache,
                index_q,
                *args,
                index_q_rotated=rotated,
                **kwargs,
            )

    if extra_in:
        plain = fn

        def fn(*args, **kwargs):
            # The buffers and the next layer's caches ride last.
            args = list(args)
            if ahead:
                *args, next_kv, next_scales = args
                if next_row0:
                    next_scales = msa_fp4.with_row0(next_scales, next_row0)
                kwargs["ahead"] = (ahead, next_kv, next_scales)
            if cached:
                *args, cached_kv, cached_scales = args
                kwargs["cached"] = (cached, (cached_kv, cached_scales))
            return plain(*args, **kwargs)

    body = jax.shard_map(
        functools.partial(
            _at_scale_row(fn, 3, scale_row0),
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            sm_scale=sm_scale,
            topk=topk,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            decode_rows=decode_rows,
            rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION,
            queries_prerotated=queries_prerotated,
            scheduling_group_id=scheduling_group,
            row_amax=True,
            rh_table=_merge_rh_table(mesh, dcp),
            **({"q_sent": True} if q_sent else {}),
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=out_specs,
        check_vma=False,
    )

    def put(args):
        return body(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # torch_tpu reads the operand types from these annotations: one
    # signature per operand list (no *args).
    def _attend_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        index_q: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return put(
            (
                dcp_rank, q, kv_cache, scale_cache, index_q, index_cache, seq_lens,
                block_tables, query_start_loc, request_distribution,
            )
        )  # fmt: skip

    def _attend_first_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        index_q: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        next_kv_cache: jax.Array,
        next_scale_cache: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return put(
            (
                dcp_rank, q, kv_cache, scale_cache, index_q, index_cache, seq_lens,
                block_tables, query_start_loc, request_distribution, next_kv_cache,
                next_scale_cache,
            )
        )  # fmt: skip

    def _attend_between_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        index_q: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        cached_kv: jax.Array,
        cached_scales: jax.Array,
        next_kv_cache: jax.Array,
        next_scale_cache: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return put(
            (
                dcp_rank, q, kv_cache, scale_cache, index_q, index_cache, seq_lens,
                block_tables, query_start_loc, request_distribution, cached_kv,
                cached_scales, next_kv_cache, next_scale_cache,
            )
        )  # fmt: skip

    def _attend_last_jax(
        dcp_rank: jax.Array,
        q: jax.Array,
        kv_cache: jax.Array,
        scale_cache: jax.Array,
        index_q: jax.Array,
        index_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        cached_kv: jax.Array,
        cached_scales: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return put(
            (
                dcp_rank, q, kv_cache, scale_cache, index_q, index_cache, seq_lens,
                block_tables, query_start_loc, request_distribution, cached_kv,
                cached_scales,
            )
        )  # fmt: skip

    attend_jax = {
        (False, False): _attend_jax,
        (False, True): _attend_first_jax,
        (True, True): _attend_between_jax,
        (True, False): _attend_last_jax,
    }[bool(cached), bool(ahead)]
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_heads_attend_ix_{suffix}_r{decode_rows}"
        + ("_hm" if head_major else "")
        + ("_qr" if queries_prerotated else "")
        + ("_qs" if q_sent else "")
        + (f"_sg{scheduling_group}" if scheduling_group is not None else "")
        + (f"_c{cached}" if cached else "")
        + (f"_a{ahead}r{next_row0}" if ahead else ""),
        attend_jax,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )

    def fake(dcp_rank, q, kv_cache, scale_cache, index_q, index_cache, seq_lens,
             block_tables, *args):  # fmt: skip
        out = (
            torch.empty_like(q),
            q.new_empty(sp_quant_rows.amax_shape(q.shape[0]), dtype=torch.float32),
        )
        if not ahead:
            return out
        # This rank's exchanged buffers (op operands and results are
        # per-rank shards), as `msa_exchange_sc.exchange_head_pages_sc`'s.
        width = block_tables.numel() // seq_lens.shape[0]
        part = -(-width * msa_dcp_heads.hp_round_factor() // kv_head_replicas)
        lead = (kv_head_replicas, dcp, part)
        head_width = kv_cache.shape[3] * kv_head_replicas // dcp
        return out + (
            kv_cache.new_empty((*lead, *kv_cache.shape[1:3], head_width)),
            scale_cache.new_empty((*lead, *scale_cache.shape[1:])),
        )

    op.register_fake(fake)
    return op


def _all_to_all(x: torch.Tensor, group: Any) -> torch.Tensor:
    """Block ``d`` of ``x``'s leading axis goes to rank ``d``; block ``r`` of
    the result came from rank ``r``."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out
