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
import torch
from torch_tpu._internal import pallas
from vllm.distributed import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
    msa_indexer,
    msa_quantize,
)

_KV_CACHE_ARG = 5
_INDEX_CACHE_ARG = 6
_SHARD_KV_CACHE_ARG = 4
_SHARD_INDEX_CACHE_ARG = 5
# 4-bit caches (`msa_fp4`): the scale cache follows the index cache.
_SCALE_CACHE_ARG = 7
_DCP_SCALE_CACHE_ARG = 6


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
    there)."""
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ``k``/``v``/``index_q [T, dcp // kv_head_replicas, D]`` of the DCP
    group's KV heads. Rank ``i = h * kv_head_replicas + j`` holds KV head
    ``h``, as its other replicas do, so it sends only part ``j`` of the
    tokens: a replica-split all-gather moves ``1 / kv_head_replicas`` of the
    bytes of gathering every rank's rows and keeping one replica's (c64
    decode twin j-c4bfc418: 17.3 us per layer for ``bf16[4096, 3, 128]``)."""
    num_tokens, _, head_dim = k.shape
    reps = kv_head_replicas
    if num_tokens % reps:
        rows = torch.cat([k, v, index_q], dim=1)  # [T, 3, D]
        per_rank = group.all_gather(rows.contiguous(), dim=1)
        per_head = per_rank.view(num_tokens, dcp, 3, head_dim)[:, ::reps]
        return tuple(per_head[:, :, i].contiguous() for i in range(3))
    part = num_tokens // reps
    if num_tokens < msa_dcp_heads.HEAD_PARALLEL_MIN_TOKENS:
        # Decode-sized steps: the lane-dense rows below cost +4.4 us per
        # decode layer at c64 (twin j-899e03a2).
        rows = torch.cat([k, v, index_q], dim=1)  # [T, 3, D]
        mine = torch.index_select(
            rows.view(reps, part, 3, head_dim), 0, dcp_rank % reps
        )
        parts = group.all_gather(mine.contiguous(), dim=0)  # [dcp, part, 3, D]
        per_head = (
            parts.view(dcp // reps, reps, part, 3, head_dim)
            .permute(1, 2, 0, 3, 4)
            .reshape(num_tokens, dcp // reps, 3, head_dim)
        )
        return tuple(per_head[:, :, i].contiguous() for i in range(3))
    # Lane-dense [T, 3 * D] rows: re-laying gathered [T, 3, D] rows out per
    # head cost ~88 us per layer at c64 (twin j-9a9fccc2), these ~0 (j-899e03a2).
    rows = torch.cat([k, v, index_q], dim=-1).reshape(num_tokens, 3 * head_dim)
    mine = torch.index_select(rows.view(reps, part, -1), 0, dcp_rank % reps)
    parts = group.all_gather(mine.contiguous(), dim=0)  # [dcp, part, 3 * D]
    return tuple(
        parts[..., i * head_dim : (i + 1) * head_dim]
        .reshape(dcp // reps, reps, part, head_dim)
        .permute(1, 2, 0, 3)
        .reshape(num_tokens, dcp // reps, head_dim)
        .contiguous()
        for i in range(3)
    )


def _pack_kv_rows_jax(rows: jax.Array) -> jax.Array:
    return msa_quantize.pack_kv_rows(rows)


# Built at import: torch_tpu cannot create a jax_op inside a traced forward.
_pack_kv_rows = pallas.jax_op("pallas::minimax_m3_msa_pack_kv_rows", _pack_kv_rows_jax)
_pack_kv_rows.register_fake(
    lambda rows: rows.new_empty((rows.shape[0], rows.shape[1] // 3), dtype=torch.int32)
)


def packs_group_kv(num_tokens: int, kv_head_replicas: int) -> bool:
    """Whether a 4-bit cache's group gather sends K/V quantized
    (`gather_packed_group_kv`): the steps `gather_group_kv` sends as
    lane-dense rows."""
    return (
        num_tokens % kv_head_replicas == 0
        and num_tokens >= msa_dcp_heads.HEAD_PARALLEL_MIN_TOKENS
    )


def gather_packed_group_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    group: Any,
    dcp: int,
    kv_head_replicas: int,
    dcp_rank: torch.Tensor,
) -> torch.Tensor:
    """`gather_group_kv`'s replica-split gather for 4-bit caches, which only
    keep K/V rotated and quantized per row: each rank quantizes its part
    before the gather (`msa_quantize.pack_kv_rows`), so the group's int32
    words ``[dcp, T / kv_head_replicas, D]`` (`msa_quantize.unpack_group_rows`)
    move 2 / 3 of the bytes of the bf16 ``k | v | index_q`` rows."""
    num_tokens, _, head_dim = k.shape
    part = num_tokens // kv_head_replicas
    rows = torch.cat([k, v, index_q], dim=-1).reshape(num_tokens, 3 * head_dim)
    mine = torch.index_select(
        rows.view(kv_head_replicas, part, -1), 0, dcp_rank % kv_head_replicas
    )
    return group.all_gather(_pack_kv_rows(mine.view(part, -1)).unsqueeze(0), dim=0)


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
) -> Callable[..., torch.Tensor]:
    """`get_msa_op` for a KV head's context split over ``dcp`` ranks
    (`kernels.msa_dcp`).

    ``decode_rows`` is the most query rows of a decode request (1 + the
    speculative tokens): with 4-bit caches and a group of several KV heads,
    longer requests may attend head-parallel (`kernels.msa_dcp_heads`).

    With `fp4` (4-bit caches, one KV head per rank) the op also takes and
    updates the layer's ``scale_cache``.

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
    if fp4:
        return _get_msa_dcp_fp4_op(
            sm_scale,
            topk,
            init_blocks,
            local_blocks,
            dcp,
            kv_head_replicas,
            decode_rows,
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
    if kv_heads == 1:
        attend_merge_op = _get_msa_dcp_attend_merge_op(
            sm_scale, topk, dcp, False, suffix
        )
    else:
        attend_merge_op = None
        attend_op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_attend_{suffix}", _attend_jax
        )
        attend_op.register_fake(_head_major_attend_fake)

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
    ) -> torch.Tensor:
        group = get_dcp_group()
        assert group is not None, "DCP group is not initialized"
        if kv_heads > 1 and k.shape[1] != kv_heads:
            q_all, k, v, index_q = gather_group_heads(
                q, k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
            )
        elif kv_heads > 1:  # the caller projected the group's K/V heads (dcp_local_kv)
            q_all = gather_query_heads(q, group)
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
        if attend_merge_op is not None:
            return attend_merge_op(
                dcp_rank,
                q,
                kv_cache,
                candidates,
                metadata.seq_lens,
                metadata.block_tables,
                metadata.query_start_loc,
            )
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

    return op


def fp4_dcp_rotates_queries(dcp: int, kv_head_replicas: int) -> bool:
    """Whether the 4-bit DCP op takes q and index_q already rotated
    (`msa_fp4.rotate_queries`) by the norm + rope kernel (`qk_norm_rope`'s
    ``rotate``): a group over one KV head. A group of several KV heads
    rotates them inside the op: kernel-rotated q and index_q cost relayout
    copies around the group gathers (c64 twin j-afe31cf0)."""
    return max(1, dcp // kv_head_replicas) == 1


def _get_msa_dcp_fp4_op(
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    dcp: int,
    kv_head_replicas: int,
    decode_rows: int,
) -> Callable[..., torch.Tensor]:
    """`get_msa_dcp_op` for 4-bit caches."""
    kv_heads = max(1, dcp // kv_head_replicas)
    q_rotated = fp4_dcp_rotates_queries(dcp, kv_head_replicas)
    from vllm_torchtpu.distributed.dcp import get_dcp_group

    def _write_and_score_rows(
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
        kv_rows,
        after_write=None,
    ):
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
            scale_cache=scale_cache,
            index_q_rotated=q_rotated,
            kv_rows=kv_rows,
            after_write=after_write,
        )

    def _write_and_score(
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
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _write_and_score_rows(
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
            None,
        )

    def _write_and_score_packed(
        packed: jax.Array,
        index_k: jax.Array,
        kv_cache: jax.Array,
        index_cache: jax.Array,
        scale_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        dcp_rank: jax.Array,
        after_write: Callable[..., jax.Array] | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # `gather_packed_group_kv`'s words.
        index_q, *kv_rows = msa_quantize.unpack_group_rows(packed, kv_head_replicas)
        return _write_and_score_rows(
            None,
            None,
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
            tuple(kv_rows),
            after_write=after_write,
        )

    def _score_and_rotate_packed(
        packed: jax.Array,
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
        return *_write_and_score_packed(
            packed,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            dcp_rank,
        ), msa_fp4.rotate_queries(q)

    def _score_and_rotate(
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
        # This rank's queries, a 1 / DCP share of the group's heads: inside a
        # JAX op the rotation leaves the ops that produce q alone (a torch
        # matmul on q re-laid them out, +0.3 ms per layer at 8K tokens,
        # j-c5c4bdfc).
        return *_write_and_score(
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
        ), msa_fp4.rotate_queries(q)

    _score_jax = _write_and_score if q_rotated else _score_and_rotate

    suffix = (
        f"t{topk}_i{init_blocks}_l{local_blocks}_s{sm_scale:.8f}_dcp{dcp}_g{kv_heads}"
    ).replace(".", "p")

    def score_op_of(
        fn: Callable[..., Any], tag: str, rotates: bool, packed: bool = False
    ) -> Any:
        """The score op running `fn`; with `rotates` it takes q last and
        also returns it rotated. With `packed` it takes the
        `gather_packed_group_kv` words in place of ``k, v, index_q``."""
        shift = 2 if packed else 0
        op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_score_{tag}{suffix}",
            fn,
            donate_argnums=(
                _SHARD_KV_CACHE_ARG - shift,
                _SHARD_INDEX_CACHE_ARG - shift,
                _DCP_SCALE_CACHE_ARG - shift,
            ),
        )

        def fake(*args):
            kv_cache, index_cache, scale_cache = args[4 - shift : 7 - shift]
            first = args[0]
            num_tokens = first.shape[1] * kv_head_replicas if packed else first.shape[0]
            return (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
                torch.empty_like(scale_cache),
                torch.empty(
                    (num_tokens, kv_heads * 2 * topk),
                    dtype=torch.float32,
                    device=first.device,
                ),
                *((torch.empty_like(args[-1]),) if rotates else ()),
            )

        op.register_fake(fake)
        return op

    score_op = score_op_of(_score_jax, "rot_" if q_rotated else "", not q_rotated)
    # Head-parallel steps (`msa_dcp_heads.head_parallel`) of a group over
    # several KV heads rotate q in the heads op instead, as it lays q out for
    # the replica exchange (`msa_dcp_heads.replica_rows`): rotated here, q
    # left the score op head-major and took transposes to every consumer.
    late_score_op = (
        score_op_of(_write_and_score, "late_", False) if kv_heads > 1 else None
    )
    # Head-parallel steps with packed K/V run `packed_score_heads_op` below.
    packed_score_op = (
        score_op_of(_score_and_rotate_packed, "packed_", True, True)
        if kv_heads > 1
        else None
    )
    attend_merge_op = (
        _get_msa_dcp_attend_merge_op(sm_scale, topk, dcp, True, suffix)
        if kv_heads == 1
        else None
    )
    heads_op, late_heads_op = (
        (
            _get_msa_dcp_heads_op(
                sm_scale, topk, dcp, kv_head_replicas, decode_rows, suffix, q_in
            )
            for q_in in (True, False)
        )
        if kv_heads > 1
        else (None, None)
    )

    def _score_and_attend_packed(
        packed,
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
        *,
        axis,
    ):
        """A head-parallel step's packed late score and heads' attention in
        one program, the first page exchange started as soon as the cache is
        written: the pages cross the chips under the block scoring and the
        candidate pick instead of after them."""
        started = []

        def after_write(kv, index, scales):
            (pages_in_flight, *semaphores), recv_sc = (
                msa_dcp_heads.start_first_exchange(
                    kv,
                    scales,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    dcp_rank,
                    axis=axis,
                    dcp=dcp,
                    kv_head_replicas=kv_head_replicas,
                    decode_rows=decode_rows,
                )
            )
            # The scoring runs after the copies start.
            pages_in_flight, index = jax.lax.optimization_barrier(
                (pages_in_flight, index)
            )
            started.append(((pages_in_flight, *semaphores), recv_sc))
            return index

        kv_cache, index_cache, scale_cache, candidates = _write_and_score_packed(
            packed,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            dcp_rank,
            after_write=after_write,
        )
        out = msa_dcp_heads.attend_and_merge(
            dcp_rank,
            q,
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            axis=axis,
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            sm_scale=sm_scale,
            topk=topk,
            decode_rows=decode_rows,
            rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION,
            q_rotated=False,
            first_exchange=started[0],
        )
        return kv_cache, index_cache, scale_cache, out

    def score_heads_op_of() -> Any:
        """`_score_and_attend_packed` as one SPMD op over the DCP mesh."""
        from jax.sharding import NamedSharding, PartitionSpec

        from vllm_torchtpu.distributed.dcp import (
            DCP_AXIS_NAME,
            get_or_create_dcp_mesh,
        )

        mesh = get_or_create_dcp_mesh()
        sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
        specs = (sharded,) * 5 + (replicated,) * 4 + (sharded,) * 2
        body = jax.shard_map(
            functools.partial(_score_and_attend_packed, axis=DCP_AXIS_NAME),
            mesh=mesh,
            in_specs=specs,
            out_specs=(sharded,) * 4,
            check_vma=False,
        )

        # torch_tpu reads the operand types from these annotations.
        def _score_heads_jax(
            packed: jax.Array,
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
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            args = (
                packed,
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
            return body(
                *(
                    jax.device_put(a, NamedSharding(mesh, s))
                    for a, s in zip(args, specs)
                )
            )

        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            f"pallas::minimax_m3_msa_dcp_fp4_score_heads_{suffix}_r{decode_rows}",
            _score_heads_jax,
            donate_argnums=(2, 3, 4),
            mesh=mesh,
            input_partition_specs=specs,
            output_partition_specs=(sharded,) * 4,
        )

        def fake(packed, index_k, kv_cache, index_cache, scale_cache, *args):
            q = args[-1]
            return (
                torch.empty_like(kv_cache),
                torch.empty_like(index_cache),
                torch.empty_like(scale_cache),
                q.new_empty((q.shape[0], q.shape[1] * q.shape[2])),
            )

        op.register_fake(fake)
        return op

    packed_score_heads_op = score_heads_op_of() if kv_heads > 1 else None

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
    ) -> torch.Tensor:
        group = get_dcp_group()
        assert group is not None, "DCP group is not initialized"
        # The heads op's own test, at its (default) head-parallel size.
        late = late_heads_op is not None and msa_dcp_heads.head_parallel(
            q.shape[0], metadata.seq_lens.shape[0], decode_rows
        )
        ops, kv = (late_score_op, score_op), (k, v, index_q)
        if kv_heads > 1 and k.shape[1] != kv_heads:
            # Else the caller projected the group's K/V heads (dcp_local_kv).
            if packs_group_kv(k.shape[0], kv_head_replicas):
                ops = (None, packed_score_op)  # late steps return below
                kv = (
                    gather_packed_group_kv(
                        k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
                    ),
                )
                if late:
                    assert packed_score_heads_op is not None
                    new_kv_cache, new_index_cache, new_scale_cache, out = (
                        packed_score_heads_op(
                            *kv,
                            index_k,
                            kv_cache,
                            index_cache,
                            scale_cache,
                            metadata.seq_lens,
                            metadata.block_tables,
                            metadata.query_start_loc,
                            metadata.request_distribution,
                            dcp_rank,
                            q,
                        )
                    )
                    kv_cache.copy_(new_kv_cache)
                    index_cache.copy_(new_index_cache)
                    scale_cache.copy_(new_scale_cache)
                    return out
            else:
                kv = gather_group_kv(
                    k, v, index_q, group, dcp, kv_head_replicas, dcp_rank
                )
        score = ops[0] if late else ops[1]
        new_kv_cache, new_index_cache, new_scale_cache, candidates, *rotated = score(
            *kv,
            index_k,
            kv_cache,
            index_cache,
            scale_cache,
            metadata.seq_lens,
            metadata.block_tables,
            metadata.query_start_loc,
            metadata.request_distribution,
            dcp_rank,
            *(() if q_rotated or late else (q.contiguous(),)),
        )
        if rotated:
            (q,) = rotated
        kv_cache.copy_(new_kv_cache)
        index_cache.copy_(new_index_cache)
        scale_cache.copy_(new_scale_cache)
        if heads_op is not None:
            return (late_heads_op if late else heads_op)(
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
        assert attend_merge_op is not None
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

    return op


def _get_msa_dcp_attend_merge_op(
    sm_scale: float, topk: int, dcp: int, fp4: bool, suffix: str
) -> Callable[..., torch.Tensor]:
    """The attention half of the DCP op over one KV head, as one SPMD op over
    the DCP mesh (`msa_dcp.attend_and_merge`): this rank's head-major
    queries and its candidates in, its heads' merged output ``[T, Hl * D]``
    out. With `fp4` it also takes the scale cache and the hadamard."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    # rank, q, kv_cache, candidates | seq_lens, block_tables, query_start_loc
    # | (scale_cache, hadamard)
    specs = (sharded,) * 4 + (replicated,) * 3 + ((sharded, replicated) if fp4 else ())
    body = jax.shard_map(
        functools.partial(
            msa_dcp.attend_and_merge,
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            sm_scale=sm_scale,
            topk=topk,
        ),
        mesh=mesh,
        in_specs=specs,
        out_specs=sharded,
        check_vma=False,
    )

    def run(*args):
        return body(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # torch_tpu reads the operand types from these annotations.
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

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_attend_merge_{suffix}_fp4{int(fp4)}",
        _attend_fp4_jax if fp4 else _attend_jax,
        mesh=mesh,
        input_partition_specs=specs,
        # A sequence, one spec per output (a bare spec reads as its axes).
        output_partition_specs=(sharded,),
    )

    def _fake(dcp_rank, q, *args):
        num_heads, num_tokens, head_dim = q.shape
        return q.new_empty((num_tokens, num_heads * head_dim))

    op.register_fake(_fake)
    return op


def _get_msa_dcp_heads_op(
    sm_scale: float,
    topk: int,
    dcp: int,
    kv_head_replicas: int,
    decode_rows: int,
    suffix: str,
    q_rotated: bool = True,
) -> Callable[..., torch.Tensor]:
    """The attention half of the 4-bit DCP op over several KV heads, as one
    SPMD op over the DCP mesh (`msa_dcp_heads.attend_and_merge`): its
    collectives run inside the program, so a long step can pick its paths
    and their sizes from the step's requests. Without `q_rotated` it takes
    q unrotated and rotates it itself."""
    from jax.sharding import NamedSharding, PartitionSpec

    from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME, get_or_create_dcp_mesh

    mesh = get_or_create_dcp_mesh()
    sharded, replicated = PartitionSpec(DCP_AXIS_NAME), PartitionSpec()
    specs = (sharded,) * 5 + (replicated,) * 4
    body = jax.shard_map(
        functools.partial(
            msa_dcp_heads.attend_and_merge,
            axis=DCP_AXIS_NAME,
            dcp=dcp,
            kv_head_replicas=kv_head_replicas,
            sm_scale=sm_scale,
            topk=topk,
            decode_rows=decode_rows,
            rs_out_precision=envs.TPU_DCP_RS_OUT_PRECISION,
            q_rotated=q_rotated,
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

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::minimax_m3_msa_dcp_heads_attend_{suffix}_r{decode_rows}"
        f"{'' if q_rotated else '_qlate'}",
        _attend_jax,
        mesh=mesh,
        input_partition_specs=specs,
        # A sequence, one spec per output (a bare spec reads as its axes).
        output_partition_specs=(sharded,),
    )
    op.register_fake(
        lambda dcp_rank, q, *args: q.new_empty((q.shape[0], q.shape[1] * q.shape[2]))
    )
    return op


def _all_to_all(x: torch.Tensor, group: Any) -> torch.Tensor:
    """Block ``d`` of ``x``'s leading axis goes to rank ``d``; block ``r`` of
    the result came from rank ``r``."""
    from torch.distributed import _functional_collectives as funcol

    out = funcol.all_to_all_single(x.contiguous(), None, None, group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out
