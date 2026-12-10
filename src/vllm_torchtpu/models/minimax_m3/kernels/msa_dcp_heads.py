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
"""The attention half of the MSA DCP forward for a DCP group that spans
several KV heads (`msa_dcp`, ``G > 1``), as one SPMD program over the DCP
mesh axis: the per-rank body of a ``shard_map``.

The DCP attention gathers every query head of the group to every rank and
reduce-scatters the ranks' partial outputs back: ``2 * T * G * Hg * D``
bf16 per rank and layer, whatever the context. A prefill chunk's rows are
many and its context comparatively short (c64, DCP 8: 8K rows over a
149K-token context move 235 MB of queries and partials per rank, the
context's pages of one KV head 19 MB). So a long step attends prefill
requests head-parallel: each rank brings its own KV head's pages of those
requests from the other ranks (an all-to-all of whole pages) and attends
its own query heads over them, which needs no query gather and no merge.
Decode-sized requests (at most ``decode_rows`` query rows) keep the DCP
attention on their rows only, compacted to a static ``max_num_seqs *
decode_rows`` rows.

Both paths attend the same selection (`msa_dcp.merge_head_candidates` of
the ranks' candidates) over the same 4-bit pages; the head-parallel one
normalizes in one pass instead of merging bf16 partials.
"""

import functools
import os
import re

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import tp_all_reduce
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused4,
    msa_exchange_sc,
    msa_fp4,
    msa_prefill_pairs,
)

# Steps of at least this many tokens attend their prefill requests
# head-parallel. Each round moves a static page buffer (~35 MB per rank at
# max_model_len 256K), which a step's query gather and merge exceed from
# about 2K tokens (~0.16 us per token at c64 DCP 8, j-0a66fa2e).
HEAD_PARALLEL_MIN_TOKENS = 2048
# Tiles and pages per kernel step of the head-parallel calls (8 query heads
# each, every rank's pages): wide groups amortize the kernel's per-step cost
# (`msa_attention.PREFILL_BLOCK_Q_4BIT`). Standalone 8192-token call, 8 query
# heads over all pages: 3.91 -> 2.49 ms at served-c48-like dispersion, 2.40 ->
# 1.90 ms at lower (16-token tiles of 16 pages before; j-f7057d29).
_BLOCK_Q = 8
_PAGES_PER_STEP = 64

# TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER=1: on steps that take the DCP attention
# for every row (`uses_dcp_attention`), the caller gathers the group's query
# heads unrotated before the scoring op (`attend_and_merge(q_gathered=True)`)
# instead of this program gathering the rotated heads after it, so the
# gather (~7 MB per rank at c64 decode, DCP 8) can overlap the indexer and
# the KV write. The rotation is per row and per head, so rotating after the
# gather gives the same queries.
EARLY_Q_GATHER_ENV = "TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER"


def early_q_gather_enabled() -> bool:
    return os.environ.get(EARLY_Q_GATHER_ENV, "0") == "1"


if early_q_gather_enabled():
    init_logger(__name__).info(
        "%s=1: MSA DCP query heads gathered ahead of the scoring op.",
        EARLY_Q_GATHER_ENV,
    )


HP_PREFILL_CONFIG_ENV = "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG"
_hp_config_logged = False


def hp_prefill_kernel_kwargs() -> dict:
    """Kernel config of the head-parallel prefill attention from
    TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG ("<block_q>:<pages per step>:
    <widths w/w/...>:<page cache slots>[:<page cache tile pages>]"); empty ->
    `_BLOCK_Q` / `_PAGES_PER_STEP` and the kernel's widths, no page cache.
    The optional fifth field gives the head-parallel calls their own page
    cache tile limit, so the global
    TPU_MINIMAX_M3_MSA_PREFILL_PAGE_CACHE_TILE_PAGES can be tuned for the
    other prefill calls (c64 DCP 4: steps below 2048 tokens prefer 64, the
    head-parallel calls 192)."""
    global _hp_config_logged
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG
    if not spec:
        return dict(block_q=_BLOCK_Q, pages_per_step=_PAGES_PER_STEP)
    parts = spec.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(
            f"{HP_PREFILL_CONFIG_ENV}={spec!r}: want bq:pps:widths:slots[:tile_pages]"
        )
    block_q, pages_per_step, widths, slots = parts[:4]
    tile_pages = int(parts[4] or 0) if len(parts) == 5 else 0
    kw = dict(
        block_q=int(block_q or _BLOCK_Q),
        pages_per_step=int(pages_per_step or _PAGES_PER_STEP),
    )
    if widths:
        kw["step_widths"] = tuple(sorted(int(w) for w in widths.split("/")))
    elif (
        "k16:w4" in msa_attention_lse.k16_levers()
        or "k23:w4" in msa_attention_lse.k23_levers()
    ):
        kw["step_widths"] = msa_attention_lse.K16_HP_WIDTHS
    elif "w56" in msa_attention_lse.k1_levers():
        kw["step_widths"] = msa_attention_lse.K1_HP_WIDTHS
    if int(slots or 0):
        kw["page_cache_slots"] = int(slots)
        kw["page_cache_bf16"] = msa_attention_lse.PREFILL_PAGE_CACHE_BF16
        if tile_pages:
            kw["page_cache_tile_pages"] = tile_pages
        # K16 "k<N>": N page cache slots (fewer calls overflow into streaming).
        k16_slots = msa_attention_lse._k16_int(msa_attention_lse.k16_levers(), "k", 0)
        if k16_slots:
            kw["page_cache_slots"] = k16_slots
        # K19 "bq<N>": head-parallel tiles of N tokens (smaller page unions).
        k19_bq = next(
            (int(x[6:]) for x in msa_attention_lse.k19_levers() if x.startswith("k19:bq")),
            0,
        )
        if k19_bq:
            kw["block_q"] = k19_bq
    if not _hp_config_logged:
        _hp_config_logged = True
        init_logger(__name__).warning(
            "%s=%s: head-parallel MSA prefill attention kernel %s "
            "(page cache tile pages %d).",
            HP_PREFILL_CONFIG_ENV,
            spec,
            kw,
            tile_pages or msa_attention_lse.PAGE_CACHE_TILE_PAGES,
        )
    return kw


def uses_dcp_attention(
    num_tokens: int,
    max_num_seqs: int,
    decode_rows: int,
    head_parallel_min_tokens: int = HEAD_PARALLEL_MIN_TOKENS,
) -> bool:
    """Whether a step of `num_tokens` rows attends every row with the DCP
    attention (query gather + merge) rather than head-parallel."""
    return num_tokens < max(head_parallel_min_tokens, 2 * max_num_seqs * decode_rows)


def decode_row_plan(
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    max_num_seqs: int,
    decode_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``(dcp_req, hp_req, cu_d, src_row)`` of a head-parallel step: the
    decode-sized requests, the prefill ones, the decode requests' compacted
    ``cu_q_lens`` and the step row of each of the static
    ``max_num_seqs * decode_rows`` compacted rows."""
    seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    live = (seq_idx < distribution[2]) & (q_lens > 0)
    dcp_req = live & (q_lens <= decode_rows)
    hp_req = live & (q_lens > decode_rows)
    cu_d = jnp.concatenate(
        [jnp.zeros((1,), jnp.int32), jnp.cumsum(jnp.where(dcp_req, q_lens, 0))]
    ).astype(jnp.int32)
    p = jnp.arange(max_num_seqs * decode_rows, dtype=jnp.int32)
    # compare_all: the default scan lowers to a loop of small ops.
    req = jnp.searchsorted(cu_d[1:], p, side="right", method="compare_all")
    req = jnp.minimum(req, max_num_seqs - 1)
    src_row = jnp.where(p < cu_d[-1], cu_q_lens[req] + p - cu_d[req], 0)
    return dcp_req, hp_req, cu_d, src_row


def heads_fold_max_tokens() -> int:
    """TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS (read when a program is traced)."""
    from vllm_torchtpu import envs

    return envs.TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS


def heads_fold_applies(
    num_tokens: int,
    max_num_seqs: int,
    decode_rows: int,
    head_parallel_min_tokens: int | None = None,
) -> bool:
    """Whether `attend_and_merge` returns the group's unmerged partials
    ``[T, dcp * Hl, D]`` (TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS) for a step
    of these shapes: a DCP-attention (decode) step of at most that many rows."""
    limit = heads_fold_max_tokens()
    if head_parallel_min_tokens is None:
        head_parallel_min_tokens = HEAD_PARALLEL_MIN_TOKENS
    return 0 < num_tokens <= limit and uses_dcp_attention(
        num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
    )


def merge_partials(
    out: jax.Array,
    lse: jax.Array,
    axis: str,
    *,
    rs_out_precision: bool,
    a2a: bool = False,
    interpret: bool = False,
    fold: bool = False,
    rank: jax.Array | None = None,
) -> jax.Array:
    """`ops.msa.merge_head_partials` inside the SPMD program: head-major
    partials ``out [H, T, D]``, ``lse [H, T]`` -> this rank's heads,
    unrotated, ``[T, H / dcp, D]``. `a2a`: merge by `_merge_partials_a2a`
    whatever the row count. `fold` (TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS):
    no merge collective: every head's weighted partial of this rank,
    unrotated, ``[T, H, D]`` (summed over the ranks after o_proj).
    `rank` (this rank's index along `axis`, int32): allows the Pallas
    reduce-scatter (`_reduce_scatter_heads`)."""
    if not fold and (a2a or out.shape[1] <= _merge_a2a_max_tokens()):
        return _merge_partials_a2a(out, lse, axis, interpret=interpret)
    if not fold and fixed_offset_merge_applies(out):
        return _merge_partials_fixed_offset(
            out,
            lse,
            axis,
            rs_out_precision=rs_out_precision,
            interpret=interpret,
            rank=rank,
        )
    lse = lse.astype(jnp.float32).T  # token-major across the gather
    lses = jax.lax.all_gather(lse, axis, axis=0)
    weight = jnp.exp(lse - jax.nn.logsumexp(lses, axis=0)).T  # [H, T]
    if "merge" in msa.decode_glue_k25() and _weight_partials_fits(out):
        weighted = weight_partials(
            out,
            weight,
            out_dtype=out.dtype if rs_out_precision else jnp.float32,
            interpret=interpret,
        )
    else:
        weight = weight[..., None]
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        weighted = jnp.where(weight > 0, out.astype(jnp.float32) * weight, 0.0)
        if rs_out_precision:
            weighted = weighted.astype(out.dtype)
    if fold:
        return msa_fp4.unrotate_output(weighted.astype(out.dtype)).transpose(1, 0, 2)
    merged = _reduce_scatter_heads(weighted, axis, rank, out.shape[1])
    return msa_fp4.unrotate_output(merged.astype(out.dtype)).transpose(1, 0, 2)


def _reduce_scatter_heads(
    x: jax.Array, axis: str, rank: jax.Array | None, num_tokens: int
) -> jax.Array:
    """The tiled reduce-scatter of ``x [H, ...]`` over `axis` along heads: by
    the Pallas direct-copy reduce-scatter on steps of at most
    TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS rows when `rank` is given,
    else by XLA's."""
    from vllm_torchtpu import envs

    dcp = jax.lax.axis_size(axis)
    if (
        rank is not None
        and num_tokens <= envs.TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS
        and _small_collective_fits(x.size // dcp, x.dtype, dcp)
    ):
        return tp_all_reduce.reduce_scatter_small(x, rank, dcp, axis=axis)
    return jax.lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)


# The Pallas small collectives hold every rank's block in VMEM.
_PALLAS_SMALL_COLLECTIVE_MAX_BYTES = 4 << 20


def _small_collective_fits(block_numel: int, dtype, dcp: int) -> bool:
    """Whether a Pallas small collective moves blocks of `block_numel` with
    no padding (whole [tile, 128] views) within its VMEM cap."""
    itemsize = jnp.dtype(dtype).itemsize
    if itemsize not in (2, 4):
        return False
    rows, lanes = tp_all_reduce.small_view(block_numel, itemsize)
    return (
        0 < block_numel == rows * lanes
        and dcp * block_numel * itemsize <= _PALLAS_SMALL_COLLECTIVE_MAX_BYTES
    )


# TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE: the offset c every rank weights its
# partials by, exp(lse - c). With c = 0 the weight is the attention's row sum
# against 0, the sum the max-free softmax already holds in f32 under the same
# score bound (`msa_attention_lse.configure_max_free`). Its headroom assumes
# a sparse row: keys per row x dcp x max|v| within e^(88.7 - bound) (MiniMax
# M3: 2304 x 8 x ~50 under e^16.5). The clamp at the largest finite f32 exp
# only keeps a score past the bound finite.
FIXED_OFFSET = 0.0
_FIXED_OFFSET_EXP_MAX = 88.0
# The weight sums ride the reduce-scatter as one packed tile per head:
# `_FIXED_OFFSET_ROWS` rows of 128 lanes, a high and a low bf16 half of
# `_FIXED_OFFSET_ROWS // 2` rows each, so steps below 1024 rows.
_FIXED_OFFSET_ROWS = 16
_BF16_TILE_ROWS = 16
_LANES = 128
_fixed_offset_refusal: list[str] = []


def check_fixed_offset_bound(score_bound: float) -> None:
    """Refuses TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE for this process (the
    merge keeps the LSE all-gather) when the loaded model's score bound
    (`MiniMaxM3SparseAttention.score_bound`, bf16 queries) is past the limit
    of the max-free softmax's bf16-query kernels."""
    limit = msa_attention_lse._MAX_FREE_SCORE_BOUND
    if score_bound <= limit:
        init_logger(__name__).info_once(
            "TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE allowed: MSA score bound %.1f "
            "<= %.1f.",
            score_bound,
            limit,
        )
        return
    if _fixed_offset_refusal:
        return
    _fixed_offset_refusal.append(f"score bound {score_bound:.1f} > {limit:.1f}")
    init_logger(__name__).warning(
        "TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE refused: MSA score bound %.1f > "
        "%.1f, so exp(lse) may leave f32's range; the DCP merge keeps the LSE "
        "all-gather.",
        score_bound,
        limit,
    )


def fixed_offset_merge_applies(out: jax.Array) -> bool:
    """Whether `merge_partials` of head-major partials `out` merges with the
    fixed offset (TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE, read at trace time)."""
    from vllm_torchtpu import envs

    num_heads, num_tokens, head_dim = out.shape
    return (
        envs.TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE
        and not _fixed_offset_refusal
        and head_dim == _LANES
        # The packed tile follows the partials at a bf16 sublane-tile offset.
        and num_tokens % _BF16_TILE_ROWS == 0
        # From there the DCP attention may take fp8 queries ("qk8"), past the
        # bf16-query score bound.
        and num_tokens < msa_dcp._MIN_CANDIDATE_TOKENS
    )


def _merge_partials_fixed_offset(
    out: jax.Array,
    lse: jax.Array,
    axis: str,
    *,
    rs_out_precision: bool,
    interpret: bool = False,
    rank: jax.Array | None = None,
) -> jax.Array:
    """`merge_partials` without the LSE all-gather: ``sum_r out_r * w_r /
    sum_r w_r`` with ``w_r = exp(lse_r - FIXED_OFFSET)``, the numerators and
    the weights summed by one reduce-scatter. A rank that attended nothing
    for a row has ``lse = -inf``: weight 0."""
    num_heads, num_tokens, head_dim = out.shape
    rs_dtype = out.dtype if rs_out_precision else jnp.float32
    shifted = lse.astype(jnp.float32) - FIXED_OFFSET
    weight = jnp.exp(jnp.minimum(shifted, _FIXED_OFFSET_EXP_MAX))  # [H, T]
    if rank is not None and _merge_rs_pallas(out, rs_dtype, axis):
        return _merge_fixed_offset_pallas(
            out, weight, axis, rank, rs_dtype=rs_dtype, interpret=interpret
        )
    sums = _pack_weight_sums(weight, rs_dtype)  # [H, rows, D]
    if "merge" in msa.decode_glue_k25() and _weight_partials_fits(out):
        packed = weight_partials(
            out, weight, out_dtype=rs_dtype, tail=sums, interpret=interpret
        )
    else:
        w = weight[..., None]
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        weighted = jnp.where(w > 0, out.astype(jnp.float32) * w, 0.0)
        packed = jnp.concatenate([weighted.astype(rs_dtype), sums], axis=1)
    merged = _reduce_scatter_heads(packed, axis, rank, num_tokens)
    if (
        "unrot" in msa.decode_glue_k25()
        and num_tokens <= _FINISH_MAX_TOKENS
        and out.dtype == jnp.bfloat16
    ):
        rows = finish_fixed_offset(
            merged, num_tokens, out_dtype=out.dtype, interpret=interpret
        )
        return rows.reshape(num_tokens, merged.shape[0], head_dim)
    total = _unpack_weight_sums(merged[:, num_tokens:], num_tokens)  # [H / dcp, T]
    total = total[..., None]
    merged = merged[:, :num_tokens].astype(jnp.float32)
    merged = jnp.where(total > 0, merged / jnp.where(total > 0, total, 1.0), 0.0)
    return msa_fp4.unrotate_output(merged.astype(out.dtype)).transpose(1, 0, 2)


def _merge_rs_pallas(out: jax.Array, rs_dtype, axis: str) -> bool:
    """TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS: the fixed-offset merge
    of partials `out [H, T, D]` takes `_merge_fixed_offset_pallas`."""
    from vllm_torchtpu import envs

    num_heads, num_tokens, head_dim = out.shape
    dcp = jax.lax.axis_size(axis)
    weight_bytes = num_heads * -(-num_tokens // _LANES) * _LANES * 4
    return (
        num_tokens <= envs.TPU_MINIMAX_M3_DCP_MERGE_RS_PALLAS_MAX_TOKENS
        and num_heads % (8 * dcp) == 0
        and _small_collective_fits(out.size // dcp, rs_dtype, dcp)
        # The f32 weights (lanes padded) share the call's VMEM.
        and out.size * jnp.dtype(rs_dtype).itemsize + weight_bytes
        <= _PALLAS_SMALL_COLLECTIVE_MAX_BYTES
    )


def _merge_fixed_offset_pallas(
    out: jax.Array,
    weight: jax.Array,
    axis: str,
    rank: jax.Array,
    *,
    rs_dtype,
    interpret: bool = False,
) -> jax.Array:
    """`_merge_partials_fixed_offset` by one Pallas reduce-scatter
    (`tp_all_reduce.reduce_scatter_small_many`) of the weighted numerators
    ``[H, T, D]`` and the f32 weights ``[H, T]`` (lanes padded), summed in
    f32 in rank order: the weights travel as one f32 lane tile per 128
    tokens, not the 16 packed bf16 rows per head of `_pack_weight_sums`
    (a third of the bytes at 32 rows), and their sums are exact f32."""
    num_heads, num_tokens, head_dim = out.shape
    if "merge" in msa.decode_glue_k25() and _weight_partials_fits(out):
        weighted = weight_partials(out, weight, out_dtype=rs_dtype, interpret=interpret)
    else:
        w = weight[..., None]
        # where, not *: a zero-weight partial may be NaN (NaN * 0 = NaN).
        weighted = jnp.where(w > 0, out.astype(jnp.float32) * w, 0.0)
        weighted = weighted.astype(rs_dtype)
    padded = -(-num_tokens // _LANES) * _LANES
    weights = jnp.pad(weight, ((0, 0), (0, padded - num_tokens)))
    merged, total = tp_all_reduce.reduce_scatter_small_many(
        (weighted, weights), rank, jax.lax.axis_size(axis), axis=axis
    )
    local = merged.shape[0]
    if (
        "unrot" in msa.decode_glue_k25()
        and num_tokens <= _FINISH_MAX_TOKENS
        and out.dtype == jnp.bfloat16
    ):
        rows = finish_fixed_offset(
            merged,
            num_tokens,
            out_dtype=out.dtype,
            totals=_totals_tiles(total, local),
            interpret=interpret,
        )
        return rows.reshape(num_tokens, local, head_dim)
    total = total[:, :num_tokens, None]
    merged = merged.astype(jnp.float32)
    merged = jnp.where(total > 0, merged / jnp.where(total > 0, total, 1.0), 0.0)
    return msa_fp4.unrotate_output(merged.astype(out.dtype)).transpose(1, 0, 2)


def _totals_tiles(total: jax.Array, local: int) -> jax.Array:
    """Summed weights ``[Hl, k * 128]`` f32 as ``[Hl, k', 128]``, ``k'`` padded
    to whole 8-row tiles (zeros), so the finish kernel transposes whole f32
    tiles as with the packed rows."""
    k = total.shape[1] // _LANES
    rows = total.reshape(local, k, _LANES)
    return jnp.pad(rows, ((0, 0), (0, -k % 8), (0, 0)))


def _pack_weight_sums(weight: jax.Array, dtype) -> jax.Array:
    """Weights ``[H, T]`` f32 as ``[H, _FIXED_OFFSET_ROWS, 128]`` `dtype`
    rows: the first half holds them (in bf16, their high half), the second
    the bf16 rounding error, so only the bf16 reduce-scatter's own rounding of
    the sums is left, as on the numerators."""
    num_heads, num_tokens = weight.shape
    half = _FIXED_OFFSET_ROWS // 2
    rows = jnp.pad(weight, ((0, 0), (0, half * _LANES - num_tokens)))
    rows = rows.reshape(num_heads, half, _LANES)
    high = rows.astype(dtype)
    low = (rows - high.astype(jnp.float32)).astype(dtype)
    return jnp.concatenate([high, low], axis=1)


def _unpack_weight_sums(rows: jax.Array, num_tokens: int) -> jax.Array:
    """The summed weights ``[H, T]`` f32 of `_pack_weight_sums` rows."""
    half = _FIXED_OFFSET_ROWS // 2
    rows = rows.astype(jnp.float32)
    total = rows[:, :half] + rows[:, half:]
    return total.reshape(rows.shape[0], half * _LANES)[:, :num_tokens]


# K25 "unrot" (`finish_fixed_offset`): the whole step is one VMEM block.
_FINISH_MAX_TOKENS = 512


def _finish_fixed_offset_kernel(m_ref, h_ref, *refs, num_tokens):
    """``m_ref [Hl, T + R, D]``: each head's merged numerators, then its
    `_pack_weight_sums` rows; ``o_ref [T, Hl * D]``: the divided,
    unrotated rows, head ``i`` in lanes ``[D i, D (i + 1))``. With a
    ``t_ref [Hl, k, _LANES]`` f32 (``R`` = 0), the summed weights, token
    ``r * _LANES + l`` at ``[r, l]``."""
    t_ref, o_ref = refs if len(refs) == 2 else (None, refs[0])
    n = h_ref.shape[0]
    h = h_ref[...]
    half = _FIXED_OFFSET_ROWS // 2
    for i in range(m_ref.shape[0]):
        if t_ref is None:
            sums = m_ref[i, num_tokens:].astype(jnp.float32)
            rows = sums[:half] + sums[half:]
        else:
            rows = t_ref[i]
        # [_LANES, k]: token r * _LANES + l's total at [l, r] (exact XLU
        # transpose), so each block of _LANES tokens reads one column.
        total = rows.T
        for r, t0 in enumerate(range(0, num_tokens, _LANES)):
            t1 = min(t0 + _LANES, num_tokens)
            w = jnp.broadcast_to(total[: t1 - t0, r : r + 1], (t1 - t0, n))
            x = m_ref[i, t0:t1].astype(jnp.float32)
            x = jnp.where(w > 0, x / jnp.where(w > 0, w, 1.0), 0.0)
            y = jnp.dot(x.astype(o_ref.dtype), h, preferred_element_type=jnp.float32)
            o_ref[t0:t1, i * n : (i + 1) * n] = (y * (1.0 / n)).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("num_tokens", "out_dtype", "interpret"))
def finish_fixed_offset(
    merged: jax.Array,
    num_tokens: int,
    *,
    out_dtype,
    totals: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """The tail of `_merge_partials_fixed_offset` (TPU_MINIMAX_M3_DECODE_GLUE_K25
    "unrot") in one Pallas pass: the reduce-scattered ``merged [Hl, T + R,
    D]`` -> numerators over their weight sums (0 where a row's sum is 0),
    rounded to `out_dtype` and unrotated, as token-major rows ``[T, Hl * D]``
    (o_proj's input). XLA ran the sums' unpack, the division and the
    Hadamard dot as separate fusions, then relaid the head-major result out
    token-major. The same expression and rounding steps. XLA stages
    ``merged`` into VMEM ahead of the call whatever its memory space (ANY and
    HBM operands too, c64 twins j-381c594e, j-f47e7989), so a block operand
    is the cheapest."""
    heads, rows, head_dim = merged.shape
    h = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
    in_specs = [
        pl.BlockSpec((heads, rows, head_dim), lambda i: (0, 0, 0)),
        pl.BlockSpec((head_dim, head_dim), lambda i: (0, 0)),
    ]
    args = [merged, h]
    if totals is not None:  # `_merge_fixed_offset_pallas`'s f32 sums
        in_specs.append(pl.BlockSpec(totals.shape, lambda i: (0, 0, 0)))
        args.append(totals)
    return pl.pallas_call(
        functools.partial(_finish_fixed_offset_kernel, num_tokens=num_tokens),
        grid=(1,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((num_tokens, heads * head_dim), lambda i: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_tokens, heads * head_dim), out_dtype),
        interpret=interpret,
        name="minimax_m3_msa_dcp_finish_fixed_offset",
    )(*args)


# K25 (TPU_MINIMAX_M3_DECODE_GLUE_K25 "merge"): `weight_partials` on decode
# buckets of 64..1024 rows (at 32 rows it ties XLA's fusion, 1.05 us), all
# heads in one grid step up to 32 heads (K25 mb2: 1.76 us at T=128 vs 2.46 at
# 8 heads per step).
_WEIGHT_BLOCK_H = 32
_WEIGHT_MIN_TOKENS = 64
_WEIGHT_MAX_TOKENS = 1024


def _weight_partials_fits(out: jax.Array) -> bool:
    num_heads, num_tokens, head_dim = out.shape
    return (
        _WEIGHT_MIN_TOKENS <= num_tokens <= _WEIGHT_MAX_TOKENS
        and num_tokens % 16 == 0
        and head_dim % 128 == 0
        and num_heads % 8 == 0
    )


def _weight_partials_kernel(w_ref, x_ref, *refs):
    """``w_ref [Bh, Tp]`` f32 head-major weights (``Tp``: T padded to
    lanes), ``x_ref [Bh, T, D]``, ``o_ref [Bh, T + R, D]``; with a
    ``tail_ref [Bh, R, D]`` (R > 0), its rows follow each head's T rows."""
    tail_ref, o_ref = refs if len(refs) == 2 else (None, refs[0])
    num_heads, num_tokens, _ = x_ref.shape
    w = w_ref[...].T[:num_tokens]  # [T, Bh]: an exact XLU transpose
    for h in range(num_heads):
        wh = jnp.broadcast_to(w[:, h : h + 1], x_ref.shape[1:])
        prod = x_ref[h].astype(jnp.float32) * wh
        prod = jnp.where(wh > 0, prod, 0.0).astype(o_ref.dtype)
        if tail_ref is None:
            o_ref[h] = prod
        else:
            o_ref[h, :num_tokens] = prod
            o_ref[h, num_tokens:] = tail_ref[h]


@functools.partial(jax.jit, static_argnames=("out_dtype", "block", "interpret"))
def weight_partials(
    out: jax.Array,
    weight: jax.Array,
    *,
    out_dtype,
    block: int = _WEIGHT_BLOCK_H,
    tail: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """``where(w > 0, out * w, 0)`` in f32, rounded to `out_dtype`, for
    head-major partials ``out [H, T, D]`` and weights ``[H, T]`` f32: the
    reduce-scatter merge's input in one pass. XLA's fusion of the same
    expression broadcasts the weights across lanes (select_convert 4.2 us +
    broadcast_compare 0.8 us per layer at c64 T=128, 60 per step); here the
    weight tile is transposed in VMEM and each head's column broadcast.
    Same f32 product and rounding: bit-identical. The weights stay
    head-major as the flag-off path computes them: handing over the
    token-major [T, H] form changed the layout of the LSE all-gather and
    with it the logsumexp's summation order (1-ulp diffs at T=128, mb2).
    `tail` ``[H, R, D]`` `out_dtype` (TPU_MINIMAX_M3_DCP_FIXED_OFFSET_MERGE's
    weight sums): written after each head's rows, ``[H, T + R, D]``."""
    num_heads, num_tokens, head_dim = out.shape
    block_h = min(num_heads, block)
    padded = -(-num_tokens // 128) * 128
    weight = jnp.pad(weight.astype(jnp.float32), ((0, 0), (0, padded - num_tokens)))
    x_spec = pl.BlockSpec((block_h, num_tokens, head_dim), lambda i: (i, 0, 0))
    in_specs = [pl.BlockSpec((block_h, padded), lambda i: (i, 0)), x_spec]
    args = [weight, out]
    rows = num_tokens
    if tail is not None:
        in_specs.append(pl.BlockSpec((block_h, *tail.shape[1:]), lambda i: (i, 0, 0)))
        args.append(tail.astype(out_dtype))
        rows += tail.shape[1]
    return pl.pallas_call(
        _weight_partials_kernel,
        grid=(pl.cdiv(num_heads, block_h),),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block_h, rows, head_dim), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_heads, rows, head_dim), out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_weight_partials",
    )(*args)


_merge_a2a_logged = False


def _merge_a2a_max_tokens() -> int:
    """`TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS` (0 = off)."""
    global _merge_a2a_logged
    from vllm_torchtpu import envs

    limit = envs.TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS
    if limit and not _merge_a2a_logged:
        _merge_a2a_logged = True
        init_logger(__name__).warning(
            "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS=%d: MSA DCP partials "
            "of steps up to that many rows merged by all-to-all + f32 kernel.",
            limit,
        )
    return limit


_fused4_logged = False


def _fused4_max_tokens() -> int:
    """`TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS` (0 = off)."""
    global _fused4_logged
    from vllm_torchtpu import envs

    limit = envs.TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS
    if limit and not _fused4_logged:
        _fused4_logged = True
        init_logger(__name__).warning(
            "%s=%d: MSA DCP-4 decode-only steps of up to %d rows run the "
            "attention as one fused Pallas call (`msa_dcp_fused4`; bitwise "
            "equal to the all-to-all merge).",
            msa_dcp_fused4.FUSED_ENV,
            limit,
            min(limit, msa_dcp_fused4.MAX_TOKENS),
        )
    return limit


def _merge_partials_a2a(
    out: jax.Array, lse: jax.Array, axis: str, *, interpret: bool = False
) -> jax.Array:
    """`merge_partials` by one all-to-all of the partials' head blocks (and
    one of their LSEs) and `msa_dcp.merge_partials`, which weights and sums
    them in f32 and unrotates in one pass. The reduce-scatter path rounds
    each weighted partial to bf16 and sums in bf16, so the results differ
    in the last bits. The rank attended nothing for a token -> its partial
    is zero (`msa_sparse_attention_lse`), so the plain product is safe."""
    num_heads, num_tokens, head_dim = out.shape
    dcp = jax.lax.axis_size(axis)
    local = num_heads // dcp
    parts = out.reshape(dcp, local, num_tokens, head_dim)
    lses = lse.astype(jnp.float32).reshape(dcp, local, num_tokens).transpose(0, 2, 1)
    parts = jax.lax.all_to_all(parts, axis, 0, 0, tiled=True)
    lses = jax.lax.all_to_all(lses, axis, 0, 0, tiled=True)
    hadamard = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
    merged = msa_dcp.merge_partials(parts, lses, hadamard, interpret=interpret)
    return merged.reshape(num_tokens, local, head_dim)


# `tp_all_reduce.all_gather_small` holds the gathered candidates in VMEM
# (default scoped limit); the torch-side caller's cap.
_PALLAS_CAND_GATHER_MAX_BYTES = 2 << 20


def _gather_candidates(
    candidates: jax.Array, axis: str, rank: jax.Array, dcp: int
) -> jax.Array:
    """Every rank's packed ``candidates [R, C]`` f32, ``[dcp, R, C]``: by the
    Pallas direct-copy all-gather on steps of at most
    TPU_MINIMAX_M3_DCP_CAND_GATHER_PALLAS_MAX_TOKENS rows, else by XLA's.
    ``rank``: this rank's index along `axis` (an input, not `lax.axis_index`;
    see `attend_and_merge`)."""
    from vllm_torchtpu import envs

    rows = candidates.shape[0]
    if (
        rows <= envs.TPU_MINIMAX_M3_DCP_CAND_GATHER_PALLAS_MAX_TOKENS
        and dcp * candidates.size * candidates.dtype.itemsize
        <= _PALLAS_CAND_GATHER_MAX_BYTES
    ):
        gathered = tp_all_reduce.all_gather_small(candidates, rank, dcp, axis=axis)
        return gathered.reshape(dcp, *candidates.shape)
    return jax.lax.all_gather(candidates, axis, axis=0)


def _exchange_merge_applies(candidates: jax.Array, *, dcp: int, topk: int) -> bool:
    """TPU_MINIMAX_M3_DCP_EXCHANGE_MERGE_MAX_TOKENS: the candidate merge of
    this step runs as `msa_dcp.exchange_merge_candidates`."""
    from vllm_torchtpu import envs

    rows, width = candidates.shape
    return rows <= envs.TPU_MINIMAX_M3_DCP_EXCHANGE_MERGE_MAX_TOKENS and (
        msa_dcp.exchange_merge_supported(rows, width, dcp=dcp, topk=topk)
    )


def _dcp_attend(
    q,
    kv_cache,
    scale_cache,
    candidates,
    seq_lens,
    block_tables,
    cu,
    *,
    axis,
    rank,
    dcp,
    sm_scale,
    topk,
    rs_out_precision,
    interpret,
    q_gathered=False,
    merge_a2a=False,
    fold=False,
):
    """The DCP attention of rows ``q [R, Hl, D]`` (this rank's rotated query
    heads) with this rank's packed ``candidates [R, G * 2 * topk]``.
    `q_gathered`: ``q`` is already the group's heads ``[R, dcp * Hl, D]``,
    unrotated."""
    q_head_major = False
    if q_gathered:
        q_all = msa_fp4.rotate_queries(q)
    elif _q_gather_pallas(q, dcp):
        # Head-major blocks, as the attention kernel reads the queries.
        q_hm = q.transpose(1, 0, 2)
        q_all = tp_all_reduce.all_gather_small(q_hm, rank, dcp, axis=axis)
        q_head_major = True
    else:
        q_all = jax.lax.all_gather(q, axis, axis=1, tiled=True)
    if _exchange_merge_applies(candidates, dcp=dcp, topk=topk):
        selected = msa_dcp.exchange_merge_candidates(
            candidates, rank, dcp=dcp, topk=topk, axis=axis, interpret=interpret
        )
        out, lse = msa_dcp.msa_attend_selected_dcp(
            q_all,
            kv_cache,
            selected,
            seq_lens,
            block_tables,
            cu,
            sm_scale=sm_scale,
            rank=rank,
            dcp=dcp,
            scale_cache=scale_cache,
            q_head_major=q_head_major,
            interpret=interpret,
        )
    else:
        out, lse = msa_dcp.msa_attend_dcp(
            q_all,
            kv_cache,
            _gather_candidates(candidates, axis, rank, dcp),
            seq_lens,
            block_tables,
            cu,
            sm_scale=sm_scale,
            topk=topk,
            rank=rank,
            dcp=dcp,
            scale_cache=scale_cache,
            q_head_major=q_head_major,
            interpret=interpret,
        )
    return merge_partials(
        out,
        lse,
        axis,
        rs_out_precision=rs_out_precision,
        a2a=merge_a2a,
        interpret=interpret,
        fold=fold,
        rank=rank,
    )


def _q_gather_pallas(q: jax.Array, dcp: int) -> bool:
    """TPU_MINIMAX_M3_DCP_Q_GATHER_PALLAS_MAX_TOKENS: `_dcp_attend` gathers
    this step's query heads ``q [T, Hl, D]`` with the Pallas all-gather."""
    from vllm_torchtpu import envs

    return q.shape[0] <= envs.TPU_MINIMAX_M3_DCP_Q_GATHER_PALLAS_MAX_TOKENS and (
        _small_collective_fits(q.size, q.dtype, dcp)
    )


def _per_token(seq_id: jax.Array, table: jax.Array) -> jax.Array:
    """``table[seq_id]`` for a per-request table, by a one-hot over the
    requests: a gather of 8K tokens from a 64-entry table cost ~70 us."""
    onehot = seq_id[:, None] == jnp.arange(table.shape[0], dtype=jnp.int32)
    return jnp.sum(jnp.where(onehot, table[None, :].astype(jnp.int32), 0), axis=1)


# Pages whose head copies to every rank an exchange keeps in flight.
_EXCHANGE_PAGES_IN_FLIGHT = 8
# The exchange's barrier semaphore.
_EXCHANGE_COLLECTIVE_ID = 0
_exchange_logged = False


def live_part(live: jax.Array, replica, replicas: int, part: int) -> jax.Array:
    """Live pages of replica `replica`'s part when the first `live` logical
    blocks of a buffer are live and block ``l`` sits in part ``l % replicas``
    at index ``l // replicas``."""
    return jnp.clip((live - replica + replicas - 1) // replicas, 0, part)


def exchange_head_pages(
    kv_cache: jax.Array,
    pages: jax.Array,
    live: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    replicas: int,
    head_width: int,
    interpret: bool = False,
    in_flight: int = _EXCHANGE_PAGES_IN_FLIGHT,
    direct: bool = False,
    scale_cache: jax.Array | None = None,
    scale_row0: int = 0,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Inside a ``shard_map`` over `axis`: every rank's pages of the KV head
    this rank (``rank``, ``int32[1]``) owns, ``[replicas, dcp, L / replicas,
    R, P, head_width]``: ``[j, src, i]`` is rank ``src``'s page ``pages[j *
    L / replicas + i]``, for the `live_part` of ``live`` (``int32[1]``)
    pages of each part ``j``; the others are left unset.

    Rank ``src`` copies each live page's head-``h`` columns straight from its
    cache into rank ``h * replicas + j``'s output by remote DMA (one copy
    per page and destination, all destinations in flight at once), and
    every rank forwards what it received to the other replicas of its head
    (one chip's cores at c64). A static XLA gather, all-to-all and
    all-gather moved the whole buffer whatever the context, relaid the pages
    out around each collective and ran the all-to-all at one link's
    bandwidth.

    `in_flight`: pages whose copies a rank keeps in flight. `direct`: rank
    ``src`` copies every part straight to every replica of the head (no
    forwarding stage, ``replicas`` times the source's sends).

    `scale_cache` (``[pages, SCALE_ROWS, lanes]`` f32, the K / V rows of
    head ``h`` at ``scale_row0 + 2h`` / ``+ 1``; TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES):
    each page's copy is joined by a copy of those two rows of the
    destination's head into rows 0 / 1 of a second output ``[replicas, dcp,
    L / replicas, SCALE_ROWS, lanes]`` (same slots, same live pages; its
    other rows and slots are left unset). Returns ``(pages, scales)``
    then."""
    _, rows, packing, _ = kv_cache.shape
    with_scales = scale_cache is not None
    num_pages = pages.shape[0]
    part = num_pages // replicas
    # Slots past the live pages stay unset: harmless while no key reaches
    # them and while any byte pattern of the 4-bit cache dequantizes finite.
    if kv_cache.dtype != jnp.uint8:
        raise ValueError(f"4-bit (uint8) caches only, got {kv_cache.dtype}")

    def remote(src, dst, send_sem, recv_sem, device):
        return pltpu.make_async_remote_copy(
            src,
            dst,
            send_sem,
            recv_sem,
            device_id={axis: device},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def kernel(pages_ref, live_ref, rank_ref, kv_ref, *refs):
        if with_scales:
            sc_ref, out_ref, sc_out_ref, send_sem, recv_sem, fwd_sem = refs[:6]
            sc_send_sem, sc_recv_sem, sc_fwd_sem = refs[6:]
        else:
            out_ref, send_sem, recv_sem, fwd_sem = refs
        me = rank_ref[0]
        replica = me % replicas
        counts = [live_part(live_ref[0], j, replicas, part) for j in range(replicas)]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        # Every rank has entered the call: its output buffer is live.
        pl.semaphore_wait(barrier, dcp)

        def sends(i, op, j=None):
            for d in range(dcp):
                head, jd = divmod(d, replicas)
                jj = jd if j is None else j

                def send(d=d, head=head, jj=jj):
                    columns = pl.ds(head * head_width, head_width)
                    page = pages_ref[jj * part + i]
                    src = kv_ref.at[page, :, :, columns]
                    op(remote(src, out_ref.at[jj, me, i], send_sem, recv_sem, d))
                    if with_scales:
                        # Equal-sized copies on their own semaphores.
                        kv_rows = pl.ds(scale_row0 + 2 * head, 2)
                        op(
                            remote(
                                sc_ref.at[page, kv_rows],
                                sc_out_ref.at[jj, me, i, pl.ds(0, 2)],
                                sc_send_sem,
                                sc_recv_sem,
                                d,
                            )
                        )

                pl.when(i < counts[jj])(send)

        def pipelined(n, copies):
            """Start ``copies(i, op)`` for ``i < n``, a bounded number in
            flight (equal-sized copies on one semaphore: any wait retires
            one)."""
            ahead = in_flight

            def step(i, carry):
                copies(i, lambda c: c.start())
                pl.when(i >= ahead)(lambda: copies(i - ahead, lambda c: c.wait_send()))
                return carry

            def drain(i, carry):
                copies(i, lambda c: c.wait_send())
                return carry

            jax.lax.fori_loop(0, n, step, 0)
            jax.lax.fori_loop(jnp.maximum(n - ahead, 0), n, drain, 0)

        def page_wait(sem, sc_sem=None):
            def wait(i, carry):
                page = out_ref.at[0, 0, 0]
                pltpu.make_async_copy(page, page, sem).wait()
                if sc_sem is not None:
                    rows = sc_out_ref.at[0, 0, 0, pl.ds(0, 2)]
                    pltpu.make_async_copy(rows, rows, sc_sem).wait()
                return carry

            return wait

        sc_recv = sc_recv_sem if with_scales else None
        if direct:
            # Every part to every replica of its head: no forwarding stage.
            for j in range(replicas):
                pipelined(counts[j], functools.partial(sends, j=j))
            jax.lax.fori_loop(0, sum(counts) * dcp, page_wait(recv_sem, sc_recv), 0)
            return
        pipelined(counts[0], sends)

        mine = jnp.where(replica == 0, counts[0], counts[-1])
        for j in range(1, replicas - 1):
            mine = jnp.where(replica == j, counts[j], mine)
        jax.lax.fori_loop(0, mine * dcp, page_wait(recv_sem, sc_recv), 0)

        # Forward the received pages to the head's other replicas.
        def forwards(i, op):
            for k in range(1, replicas):
                peer = me - replica + (replica + k) % replicas
                for src in range(dcp):
                    page = out_ref.at[replica, src, i]
                    op(remote(page, page, send_sem, fwd_sem, peer))
                    if with_scales:
                        rows = sc_out_ref.at[replica, src, i, pl.ds(0, 2)]
                        op(remote(rows, rows, sc_send_sem, sc_fwd_sem, peer))

        pipelined(mine, forwards)
        theirs = sum(counts) - mine
        sc_fwd = sc_fwd_sem if with_scales else None
        jax.lax.fori_loop(0, theirs * dcp, page_wait(fwd_sem, sc_fwd), 0)

    out_shape = jax.ShapeDtypeStruct(
        (replicas, dcp, part, rows, packing, head_width), kv_cache.dtype
    )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    if not with_scales:
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(1,),
                in_specs=[any_spec],
                out_specs=any_spec,
                scratch_shapes=[pltpu.SemaphoreType.DMA(())] * 3,
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(collective_id=_EXCHANGE_COLLECTIVE_ID),
            interpret=pltpu.InterpretParams() if interpret else False,
            name="minimax_m3_msa_dcp_exchange_head_pages",
        )(pages, live, rank, kv_cache)
    if scale_cache.dtype != jnp.float32 or scale_cache.shape[1] < scale_row0 + 2 * (
        dcp // replicas
    ):
        raise ValueError(f"scale pages {scale_cache.shape} miss K/V rows")
    sc_shape = jax.ShapeDtypeStruct(
        (replicas, dcp, part, *scale_cache.shape[1:]), jnp.float32
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[any_spec, any_spec],
            out_specs=(any_spec, any_spec),
            scratch_shapes=[pltpu.SemaphoreType.DMA(())] * 6,
        ),
        out_shape=(out_shape, sc_shape),
        compiler_params=pltpu.CompilerParams(collective_id=_EXCHANGE_COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_exchange_head_pages_scales",
    )(pages, live, rank, kv_cache, scale_cache)


EXCHANGE_ASYNC_ENV = "TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC"
# Smallest per-rank cache the asynchronous exchange is used for (see
# `_head_parallel_attend`): a 16 MB cache was prefetched and broke, 33 MB and
# 134 MB were not.
_ASYNC_MIN_CACHE_BYTES = 64 << 20
_async_logged = False


def exchange_async() -> bool:
    """TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC, read at trace time via `envs`."""
    global _async_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_DCP_EXCHANGE_ASYNC)
    if on and not _async_logged:
        _async_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA page exchange started ahead of the "
            "decode-row attention and the selection merge, retired after them "
            "(the cache stays an operand until the wait).",
            EXCHANGE_ASYNC_ENV,
        )
    return on


OVERLAP_INDEXER_ENV = "TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER"
_overlap_logged = False


def exchange_overlap_indexer() -> bool:
    """TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER, read at trace time via
    `envs`: on a head-parallel step the attention op also runs the indexer
    (the scoring op only writes), and the page exchange is started ahead of
    the indexer and retired right before the attention."""
    global _overlap_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_HP_EXCHANGE_OVERLAP_INDEXER)
    if on and not _overlap_logged:
        _overlap_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA page exchange started ahead of the "
            "indexer, retired before the attention.",
            OVERLAP_INDEXER_ENV,
        )
    return on


_exchange_scales_logged = False


def exchange_scales() -> bool:
    """TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES, read at trace time via `envs`
    (the synchronous exchange only)."""
    global _exchange_scales_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES)
    if on and not _exchange_scales_logged:
        _exchange_scales_logged = True
        init_logger(__name__).warning(
            "TPU_MINIMAX_M3_DCP_EXCHANGE_SCALES=1: the MSA DCP page exchange "
            "copies the pages' K/V scale rows by remote DMA (no scale "
            "gather / all-to-all / all-gather)."
        )
    return on


def exchange_direct(replicas: int) -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_MINIMAX_M3_DCP_EXCHANGE_DIRECT) and replicas > 1


EXCHANGE_SC_ENV = "TPU_MINIMAX_M3_DCP_EXCHANGE_SC"
_exchange_sc_logged = False


def _exchange_sc_spec() -> tuple[int, bool]:
    from vllm_torchtpu import envs

    spec = str(envs.TPU_MINIMAX_M3_DCP_EXCHANGE_SC).strip().lower()
    match = re.fullmatch(r"(\d*)(e?)", spec)
    if match is None:
        raise ValueError(f"{EXCHANGE_SC_ENV}={spec!r}: expected <cores>[e]")
    return min(int(match[1] or 0), 2), bool(match[2])


def exchange_sc(replicas: int, direct: bool) -> int:
    """TPU_MINIMAX_M3_DCP_EXCHANGE_SC, read at trace time via `envs`: the
    number of SparseCore scalar subcores that issue the asynchronous
    head-parallel page exchange (`msa_exchange_sc`) when it forwards (not
    direct, two or more replicas) with the scale rows riding; 0 otherwise
    (the TensorCore start / wait pair)."""
    global _exchange_sc_logged
    cores, in_kernel = _exchange_sc_spec()
    if not cores or direct or replicas < 2 or not exchange_scales():
        return 0
    if not _exchange_sc_logged:
        _exchange_sc_logged = True
        init_logger(__name__).warning(
            "%s=%d%s: the asynchronous head-parallel MSA page exchange is issued "
            "by %d SparseCore scalar subcore(s)%s; the TensorCore runs the work "
            "in between.",
            EXCHANGE_SC_ENV,
            cores,
            "e" if in_kernel else "",
            cores,
            ", which build the page list from the block table" if in_kernel else "",
        )
    return cores


def exchange_sc_in_kernel_pages() -> bool:
    """TPU_MINIMAX_M3_DCP_EXCHANGE_SC ends in "e": the SparseCore kernel
    builds the round's page list from the block table (no block-table
    gather ahead of it)."""
    return _exchange_sc_spec()[1]


def exchange_head_pages_start(
    kv_cache: jax.Array,
    pages: jax.Array,
    live: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    replicas: int,
    head_width: int,
    direct: bool = True,
    interpret: bool = False,
    scale_cache: jax.Array | None = None,
    scale_row0: int = 0,
):
    """`exchange_head_pages` as a start / `exchange_head_pages_wait` pair:
    starts every page copy of this rank (`direct`: every part to every
    replica of its head; else part ``j`` to replica ``j``, forwarded by the
    wait) and returns the future ``(out, send_sem, recv_sem, fwd_sem)`` with the
    copies in flight, so the caller's work in between overlaps them. The
    pages are read from `kv_cache` until the wait: the caller keeps it
    unchanged (an operand of the program, written before the start).

    `scale_cache` / `scale_row0`: as `exchange_head_pages`, each page's two
    scale rows ride along on their own semaphores; the future is then
    ``(out, sc_out, send_sem, recv_sem, fwd_sem, sc_send_sem, sc_recv_sem,
    sc_fwd_sem)``."""
    _, rows, packing, _ = kv_cache.shape
    num_pages = pages.shape[0]
    part = num_pages // replicas
    with_scales = scale_cache is not None
    if kv_cache.dtype != jnp.uint8:
        raise ValueError(f"4-bit (uint8) caches only, got {kv_cache.dtype}")

    def kernel(pages_ref, live_ref, rank_ref, kv_ref, *refs):
        # The forwarding semaphores belong to the wait, live from here on.
        if with_scales:
            sc_ref, out_ref, sc_out_ref, send_sem, recv_sem, _ = refs[:6]
            sc_send_sem, sc_recv_sem, _ = refs[6:]
        else:
            out_ref, send_sem, recv_sem, _ = refs
        me = rank_ref[0]
        counts = [live_part(live_ref[0], j, replicas, part) for j in range(replicas)]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, dcp)

        def start_part(j, only=None):
            def body(i, carry):
                for d in range(dcp):
                    head, jd = divmod(d, replicas)
                    if only is not None and jd != j:
                        continue
                    columns = pl.ds(head * head_width, head_width)
                    page = pages_ref[j * part + i]
                    pltpu.make_async_remote_copy(
                        kv_ref.at[page, :, :, columns],
                        out_ref.at[j, me, i],
                        send_sem,
                        recv_sem,
                        device_id={axis: d},
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()
                    if with_scales:
                        pltpu.make_async_remote_copy(
                            sc_ref.at[page, pl.ds(scale_row0 + 2 * head, 2)],
                            sc_out_ref.at[j, me, i, pl.ds(0, 2)],
                            sc_send_sem,
                            sc_recv_sem,
                            device_id={axis: d},
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()
                return carry

            jax.lax.fori_loop(0, counts[j], body, 0)

        for j in range(replicas):
            start_part(j, only=None if direct else True)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    dma = pltpu.SemaphoreType.DMA(())
    out_shape = jax.ShapeDtypeStruct(
        (replicas, dcp, part, rows, packing, head_width), kv_cache.dtype
    )
    if with_scales:
        if scale_cache.dtype != jnp.float32 or scale_cache.shape[
            1
        ] < scale_row0 + 2 * (dcp // replicas):
            raise ValueError(f"scale pages {scale_cache.shape} miss K/V rows")
        sc_shape = jax.ShapeDtypeStruct(
            (replicas, dcp, part, *scale_cache.shape[1:]), jnp.float32
        )
        in_specs, operands = [hbm, hbm], (kv_cache, scale_cache)
        out_specs = (hbm, hbm) + (sem,) * 6
        out_shapes = (out_shape, sc_shape) + (dma,) * 6
    else:
        in_specs, operands = [hbm], (kv_cache,)
        out_specs = (hbm,) + (sem,) * 3
        out_shapes = (out_shape,) + (dma,) * 3
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
        ),
        out_shape=out_shapes,
        # No has_side_effects (here and in the wait): under the serving
        # shard_map the SPMD partitioner refuses a side-effecting custom call
        # without a sharding. The wait consumes every output, and the
        # optimization barriers order the work around the pair.
        compiler_params=pltpu.CompilerParams(collective_id=_EXCHANGE_COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name=(
            "minimax_m3_msa_dcp_exchange_start_scales"
            if with_scales
            else "minimax_m3_msa_dcp_exchange_start"
        ),
    )(pages, live, rank, *operands)


def exchange_head_pages_wait(
    future,
    live: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    replicas: int,
    direct: bool = True,
    in_flight: int = _EXCHANGE_PAGES_IN_FLIGHT,
    interpret: bool = False,
):
    """Retires `exchange_head_pages_start`'s copies (and, unless `direct`,
    forwards the received part to the head's other replicas): the same
    buffer `exchange_head_pages` returns. `future` is the start's outputs
    followed by the arrays the start read (the cache, and the scale pages
    when the start was given them; then ``(pages, scales)`` is returned)."""
    # fwd_sem comes from the start: a peer may forward pages before this
    # rank enters the wait, when a scratch semaphore would not exist yet.
    # The cache is an operand of the wait only to keep its buffer alive:
    # the start's copies read it until here, and XLA reuses the buffer of a
    # value whose last consumer has run. Both kernels also pin the cache and
    # the received buffer to HBM: with `pl.ANY`, memory-space assignment
    # prefetched a small cache into alternate memory for the start alone
    # and the copies then read a buffer XLA had already handed to the work
    # in between (wrong pages, deterministically, at DCP4).
    with_scales = len(future) == 10
    if with_scales:
        out, sc_out, send_sem, recv_sem, fwd_sem = future[:5]
        sc_send_sem, sc_recv_sem, sc_fwd_sem, src_cache, src_sc = future[5:]
        bufs, sems = (out, sc_out), (send_sem, recv_sem, fwd_sem)
        sems += (sc_send_sem, sc_recv_sem, sc_fwd_sem)
        srcs = (src_cache, src_sc)
    else:
        out, send_sem, recv_sem, fwd_sem, src_cache = future
        bufs, sems, srcs = (out,), (send_sem, recv_sem, fwd_sem), (src_cache,)
    part = out.shape[2]
    nb = len(bufs)

    def kernel(live_ref, rank_ref, *refs):
        # Inputs: the received buffers (aliased to the outputs), the
        # semaphores, the sources (kept alive only); then the outputs.
        sem_refs = refs[nb : nb + len(sems)]
        out_refs = refs[nb + len(sems) + len(srcs) :]
        send_sem, recv_sem, fwd_sem = sem_refs[:3]
        out_ref = out_refs[0]
        if with_scales:
            sc_send_sem, sc_recv_sem, sc_fwd_sem = sem_refs[3:]
            sc_out_ref = out_refs[1]
        me = rank_ref[0]
        replica = me % replicas
        counts = [live_part(live_ref[0], j, replicas, part) for j in range(replicas)]
        mine = jnp.where(replica == 0, counts[0], counts[-1])
        for j in range(1, replicas - 1):
            mine = jnp.where(replica == j, counts[j], mine)

        def page_wait(sem, sc_sem=None):
            def wait(i, carry):
                page = out_ref.at[0, 0, 0]
                pltpu.make_async_copy(page, page, sem).wait()
                if sc_sem is not None:
                    rows = sc_out_ref.at[0, 0, 0, pl.ds(0, 2)]
                    pltpu.make_async_copy(rows, rows, sc_sem).wait()
                return carry

            return wait

        # Our sends: one per page and destination (direct: every rank; else
        # the ranks of the page's part, one per head).
        issued = sum(counts) * (dcp if direct else dcp // replicas)
        sc_send = sc_send_sem if with_scales else None
        sc_recv = sc_recv_sem if with_scales else None
        jax.lax.fori_loop(0, issued, page_wait(send_sem, sc_send), 0)
        recv_n = sum(counts) if direct else mine
        jax.lax.fori_loop(0, recv_n * dcp, page_wait(recv_sem, sc_recv), 0)
        if direct:
            return

        def forwards(i, op):
            for k in range(1, replicas):
                peer = me - replica + (replica + k) % replicas
                for src in range(dcp):
                    page = out_ref.at[replica, src, i]
                    op(
                        pltpu.make_async_remote_copy(
                            page,
                            page,
                            send_sem,
                            fwd_sem,
                            device_id={axis: peer},
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    )
                    if with_scales:
                        rows = sc_out_ref.at[replica, src, i, pl.ds(0, 2)]
                        op(
                            pltpu.make_async_remote_copy(
                                rows,
                                rows,
                                sc_send_sem,
                                sc_fwd_sem,
                                device_id={axis: peer},
                                device_id_type=pl.DeviceIdType.MESH,
                            )
                        )

        ahead = in_flight

        def step(i, carry):
            forwards(i, lambda c: c.start())
            pl.when(i >= ahead)(lambda: forwards(i - ahead, lambda c: c.wait_send()))
            return carry

        def drain(i, carry):
            forwards(i, lambda c: c.wait_send())
            return carry

        jax.lax.fori_loop(0, mine, step, 0)
        jax.lax.fori_loop(jnp.maximum(mine - ahead, 0), mine, drain, 0)
        sc_fwd = sc_fwd_sem if with_scales else None
        jax.lax.fori_loop(0, (sum(counts) - mine) * dcp, page_wait(fwd_sem, sc_fwd), 0)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    out_shapes = tuple(jax.ShapeDtypeStruct(b.shape, b.dtype) for b in bufs)
    res = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[hbm] * nb + [sem] * len(sems) + [hbm] * len(srcs),
            out_specs=(hbm,) * nb if with_scales else hbm,
        ),
        out_shape=out_shapes if with_scales else out_shapes[0],
        input_output_aliases={2 + i: i for i in range(nb)},
        interpret=pltpu.InterpretParams() if interpret else False,
        name=(
            "minimax_m3_msa_dcp_exchange_wait_scales"
            if with_scales
            else "minimax_m3_msa_dcp_exchange_wait"
        ),
    )(live, rank, *bufs, *sems, *srcs)
    return res


def _exchange_pages(
    kv_cache,
    scale_cache,
    pages,
    live,
    rank,
    *,
    dcp,
    replicas,
    head_width,
    axis,
    interpret,
    future=None,
    deps=(),
):
    """Every rank's ``pages [L]`` of the KV head each rank owns:
    ``(kv [L * dcp, S / 8, 4, 2 * D], scales [L * dcp, SCALE_ROWS, 128])``,
    rank ``src``'s page ``pages[j * L / replicas + i]`` at slot ``(j * dcp +
    src) * L / replicas + i``; only the pages `exchange_head_pages` calls
    live (`live` logical blocks) are set.

    The pages move by `exchange_head_pages`. The ``replicas`` ranks of a KV
    head each receive a ``1 / replicas`` part of the scales over an
    all-to-all and share them with an all-gather inside the replica group
    (one chip's cores at c64).

    `future`: the pages' copies were started by `exchange_head_pages_start`
    (direct = `exchange_direct()`); they are retired here, after `deps`
    (an optimization barrier orders the wait after them)."""
    num_pages = pages.shape[0]
    part = num_pages // replicas
    _, rows, packing, _ = kv_cache.shape
    heads = dcp // replicas
    if kv_cache.shape[3] != heads * head_width:
        raise ValueError(
            f"cache rows {kv_cache.shape} do not hold {heads} KV heads of "
            f"{head_width} columns"
        )
    from vllm_torchtpu import envs

    in_flight = max(1, int(envs.TPU_MINIMAX_M3_DCP_EXCHANGE_IN_FLIGHT))
    direct = exchange_direct(replicas)
    global _exchange_logged
    if (direct or in_flight != _EXCHANGE_PAGES_IN_FLIGHT) and not _exchange_logged:
        _exchange_logged = True
        init_logger(__name__).warning(
            "MSA DCP page exchange: %d pages in flight, direct=%s "
            "(TPU_MINIMAX_M3_DCP_EXCHANGE_IN_FLIGHT / _DIRECT).",
            in_flight,
            direct,
        )
    if future is not None and len(future) == 2:
        # TPU_MINIMAX_M3_DCP_EXCHANGE_SC: the SparseCore call's received
        # buffers, used after `deps`.
        (recv, recv_sc), _ = jax.lax.optimization_barrier((future, deps))
        recv = recv.reshape(num_pages * dcp, rows, packing, head_width)
        return recv, recv_sc.reshape(num_pages * dcp, *recv_sc.shape[3:])
    if future is not None:
        future, _ = jax.lax.optimization_barrier((future, deps))
        recv = exchange_head_pages_wait(
            future,
            live.reshape(1),
            rank.reshape(1),
            axis=axis,
            dcp=dcp,
            replicas=replicas,
            direct=direct,
            in_flight=in_flight,
            interpret=interpret,
        )
        if isinstance(recv, tuple):  # the scale rows rode the page copies
            recv, recv_sc = recv
            recv = recv.reshape(num_pages * dcp, rows, packing, head_width)
            return recv, recv_sc.reshape(num_pages * dcp, *recv_sc.shape[3:])
        # The scales' XLA collectives run after the page copies retire.
        recv, scale_cache = jax.lax.optimization_barrier((recv, scale_cache))
    elif exchange_scales():
        # The scale rows ride the page copies: no gather, collectives or pad.
        pages_of, row0 = msa_fp4.split_scales(scale_cache)
        recv, recv_sc = exchange_head_pages(
            kv_cache,
            pages,
            live.reshape(1),
            rank.reshape(1),
            axis=axis,
            dcp=dcp,
            replicas=replicas,
            head_width=head_width,
            interpret=interpret,
            in_flight=in_flight,
            direct=direct,
            scale_cache=pages_of,
            scale_row0=row0,
        )
        recv = recv.reshape(num_pages * dcp, rows, packing, head_width)
        return recv, recv_sc.reshape(num_pages * dcp, *recv_sc.shape[3:])
    else:
        recv = exchange_head_pages(
            kv_cache,
            pages,
            live.reshape(1),
            rank.reshape(1),
            axis=axis,
            dcp=dcp,
            replicas=replicas,
            head_width=head_width,
            interpret=interpret,
            in_flight=in_flight,
            direct=direct,
        )
    # Destination rank d = h * replicas + j gets part j of head h.
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    sc = scale_cache[pages][:, row0 : row0 + 2 * heads]  # K/V rows of every head
    sc = sc.reshape(replicas, part, heads, 2, sc.shape[-1])
    # [dcp, part * 2, lanes]: a [.., 2, lanes] block pads its (8, 128) tiles
    # four times over.
    send_sc = jnp.moveaxis(sc, 2, 0).reshape(dcp, part * 2, sc.shape[-1])
    recv_sc = jax.lax.all_to_all(send_sc, axis, 0, 0, tiled=True)
    if replicas > 1:
        groups = [list(range(h * replicas, (h + 1) * replicas)) for h in range(heads)]
        recv_sc = jax.lax.all_gather(
            recv_sc, axis, axis_index_groups=groups, tiled=True
        )
    recv = recv.reshape(num_pages * dcp, rows, packing, head_width)
    recv_sc = recv_sc.reshape(num_pages * dcp, 2, recv_sc.shape[-1])
    recv_sc = jnp.pad(recv_sc, ((0, 0), (0, msa_fp4.SCALE_ROWS - 2), (0, 0)))
    return recv, recv_sc


def selection_send(candidates, *, dcp, replicas, topk):
    """`_own_selection`'s all-to-all operand ``[dcp, T / split, 2 * topk]``:
    destination ``d = h * replicas + j`` gets head ``h``'s tokens of share
    ``j`` (every share, when the tokens do not split)."""
    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    per_head = candidates.reshape(num_tokens, heads, 2 * topk).transpose(1, 0, 2)
    send = per_head.reshape(heads, split, part, 2 * topk)
    send = jnp.repeat(send, replicas // split, axis=1)
    return send.reshape(dcp, part, 2 * topk)


def selection_send_lanes(candidates, *, dcp, replicas, topk):
    """`selection_send` token-minor: ``[dcp, 2 * topk, T / split]``."""
    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    per_head = candidates.reshape(num_tokens, heads, 2 * topk).transpose(1, 2, 0)
    send = per_head.reshape(heads, 2 * topk, split, part).transpose(0, 2, 1, 3)
    send = jnp.repeat(send, replicas // split, axis=1)
    return send.reshape(dcp, 2 * topk, part)


def _own_selection(candidates, *, dcp, replicas, topk, axis, interpret):
    """The selection ``[T, topk]`` of this rank's KV head, from every rank's
    packed ``candidates [T, G * 2 * topk]``. Each replica of the head merges
    the candidates of a ``1 / replicas`` share of the tokens (an all-to-all
    of that share) and the replicas all-gather the merged selections, which
    are 1/8 the candidates' bytes."""
    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    if (
        msa_dcp.prefill_glue("lanes")
        and part % msa_dcp._TRANSPOSED_ROWS == 0
        and dcp * topk >= msa_dcp._KERNEL_MERGE_MIN_CANDIDATES
    ):
        # TPU_MINIMAX_M3_INDEXER_PREFILL_GLUE "lanes": the same exchange and
        # merge with the candidates token-minor (lane-dense all-to-all, no
        # relayouts around it, no transposes in the merge kernel).
        send = selection_send_lanes(candidates, dcp=dcp, replicas=replicas, topk=topk)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, 2K, T / split]
        selected = msa_dcp.merge_candidates_lanes(own, topk, interpret).T
    else:
        send = selection_send(candidates, dcp=dcp, replicas=replicas, topk=topk)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, T / split, 2K]
        selected = msa_dcp.merge_head_candidates(own, topk, interpret)[:, 0]
    if split > 1:
        groups = [list(range(h * replicas, (h + 1) * replicas)) for h in range(heads)]
        selected = jax.lax.all_gather(
            selected, axis, axis_index_groups=groups, tiled=True
        )
    return selected


HP_DECODE_MERGE_A2A_ENV = "TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A"
_hp_decode_merge_a2a_logged = False


def hp_decode_merge_a2a() -> bool:
    """TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A, read at trace time through
    `envs`: head-parallel steps merge their decode rows' partials by
    `_merge_partials_a2a`."""
    global _hp_decode_merge_a2a_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_DCP_HP_DECODE_MERGE_A2A)
    if on and not _hp_decode_merge_a2a_logged:
        _hp_decode_merge_a2a_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel steps merge the decode rows' DCP partials "
            "by all-to-all + f32 kernel.",
            HP_DECODE_MERGE_A2A_ENV,
        )
    return on


HP_ROUND_FACTOR_ENV = "TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR"
_round_factor_logged = False


def hp_round_factor() -> int:
    """Max-length requests' blocks per head-parallel round
    (TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR, read at trace time through `envs`)."""
    global _round_factor_logged
    from vllm_torchtpu import envs

    factor = max(1, int(envs.TPU_MINIMAX_M3_DCP_HP_ROUND_FACTOR))
    if factor > 1 and not _round_factor_logged:
        _round_factor_logged = True
        init_logger(__name__).warning(
            "%s=%d: head-parallel MSA prefill rounds of %d max-length "
            "requests' blocks.",
            HP_ROUND_FACTOR_ENV,
            factor,
            factor,
        )
    return factor


HP_ROUND_LADDER_ENV = "TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER"
_round_ladder_logged = False


def hp_round_ladder(block_size: int, dcp: int, replicas: int, capacity: int) -> list[int]:
    """Smaller head-parallel round buffers, in logical blocks per rank
    (multiples of ``replicas``, below ``capacity``), from
    TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER ("<tokens>/<tokens>/...": the step's
    prefill requests' summed context each rung holds; read at trace time
    through `envs`). Empty -> none."""
    global _round_ladder_logged
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER.replace(",", "/")
    rungs = set()
    for tok in filter(None, (x.strip() for x in spec.split("/"))):
        blocks = -(-int(tok) // (block_size * dcp))
        blocks = -(-blocks // replicas) * replicas
        if 0 < blocks < capacity:
            rungs.add(blocks)
    rungs = sorted(rungs)
    if rungs and not _round_ladder_logged:
        _round_ladder_logged = True
        init_logger(__name__).warning(
            "%s=%s: head-parallel MSA prefill steps whose prefill requests fit "
            "one round of %s logical blocks per rank (of %d) exchange and attend "
            "in that smaller buffer.",
            HP_ROUND_LADDER_ENV,
            spec,
            rungs,
            capacity,
        )
    return rungs


HP_DECODE_BUCKETS_ENV = "TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS"
_decode_buckets_logged = False


def hp_decode_buckets(rows: int) -> list[int]:
    """Smaller row counts for a head-parallel step's decode-row DCP attention
    (multiples of 8 below the static ``rows = max_num_seqs * decode_rows``;
    0: a step without decode rows skips it), from
    TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS ("<rows>/<rows>/...", read at trace
    time through `envs`). Empty -> none."""
    global _decode_buckets_logged
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS.replace(",", "/")
    buckets = sorted(
        {
            n
            for n in (int(x) for x in spec.split("/") if x.strip())
            if 0 <= n < rows and n % 8 == 0
        }
    )
    if buckets and not _decode_buckets_logged:
        _decode_buckets_logged = True
        init_logger(__name__).warning(
            "%s=%s: head-parallel steps attend their decode rows in the smallest "
            "of %s rows (of %d) that holds them.",
            HP_DECODE_BUCKETS_ENV,
            spec,
            buckets,
            rows,
        )
    return buckets


HP_ROW_SPLIT_ENV = "TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT"
_row_split_logged = False


def hp_row_split() -> bool:
    """TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT, read at trace time through `envs`."""
    global _row_split_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_DCP_HP_ROW_SPLIT)
    if on and not _row_split_logged:
        _row_split_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA prefill replicas split query tiles, "
            "each tile with all its KV head's query heads.",
            HP_ROW_SPLIT_ENV,
        )
    return on


def pairs_or_tiles(
    attend, q, kv, keys, local, limit, page_table, *, sm_scale, scale_cache, interpret
):
    """``attend`` (`msa_attention_lse.msa_sparse_attention_lse`, head-major
    results) of token-major ``q``, or the page-major kernel when the
    selections' 16-token tiles hold more than TPU_MINIMAX_M3_MSA_PREFILL_PAIRS
    times the pages their tokens select (as `msa_dcp._attend_selected`)."""
    threshold = msa_prefill_pairs.threshold()
    msa_attention_lse._proof(
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
        "head-parallel MSA prefill attention page-major in calls whose 16-token "
        f"tiles hold more than {threshold}x the pages their tokens select",
    )

    def pairs(ops):
        return msa_prefill_pairs.msa_sparse_attention_lse_pairs(
            *ops, sm_scale=sm_scale, scale_cache=scale_cache, interpret=interpret
        )

    return jax.lax.cond(
        msa_attention_lse.union_inflation(
            keys[:, None], msa_prefill_pairs.PAIR_BLOCK, threshold
        ),
        pairs,
        lambda ops: attend(*ops),
        (q, kv, keys, local, limit, page_table),
    )


def _attend_row_split(attend, q, kv, keys, local, limit, page_table, *, rank,
                      replicas, block_q, axis, dcp):
    """``attend`` (head-major out ``[Hl, T, D]``) with the rows split across
    the ``replicas`` ranks of this rank's KV head instead of the query
    heads: replica ``j`` takes the query tiles ``i`` with ``i % replicas ==
    j`` with every replica's query heads, ``[T / replicas, replicas * Hl,
    D]``. A tile then carries ``replicas`` times the rows over the same
    selected-page union (the pages are the tile's tokens' selections,
    whatever the heads). Queries and outputs move by an all-to-all inside
    the replica group; each (row, head) is attended over the same pages in
    the same order, so the outputs match the head split bit for bit.

    TPU_MINIMAX_M3_K29_GLUE "rs8": the replicas take runs of 8 rows (two
    4-row tiles) in turn, so splitting the rows into runs is a bitcast of
    the (8, 128)-tiled outputs (4-row runs relaid out every output before
    its all-to-all: bf16[2, 8, 1024, 4, 128], 25 us a layer at 8K tokens).
    The same tiles, each over its own pages; which replica runs a tile
    changes."""
    num_tokens, num_q_heads, head_dim = q.shape
    if msa_fp4.k29_glue("rs8"):
        if block_q < 8 and 8 % block_q == 0 and num_tokens % (replicas * 8) == 0:
            block_q = 8
            msa_fp4.k29_route("rs8", True, q.shape)
        else:
            msa_fp4.k29_route(
                "rs8", False, q.shape,
                f"block_q {block_q} / rows not a multiple of {replicas} x 8",
            )  # fmt: skip
    tiles = num_tokens // (replicas * block_q)
    groups = [list(range(h * replicas, (h + 1) * replicas))
              for h in range(dcp // replicas)]
    j = jnp.reshape(rank, (-1,))[0] % replicas

    def mine(x):
        # Rows of tiles i % replicas == j: [tiles * block_q, ...].
        x = x.reshape(tiles, replicas, block_q, *x.shape[1:])
        x = jax.lax.dynamic_index_in_dim(x, j, axis=1, keepdims=False)
        return x.reshape(tiles * block_q, *x.shape[2:])

    # [dst replica, tiles, block_q, Hl, D] -> [src replica, ...].
    send = q.reshape(tiles, replicas, block_q, num_q_heads, head_dim)
    send = jnp.moveaxis(send, 1, 0)
    recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
    # Query heads replica-major: [tiles * block_q, replicas * Hl, D].
    q_rows = jnp.moveaxis(recv, 0, 2).reshape(
        tiles * block_q, replicas * num_q_heads, head_dim
    )
    out, _ = attend(q_rows, kv, mine(keys), mine(local), mine(limit), page_table)
    # out [replicas * Hl, tiles * block_q, D] -> back to the heads' owners.
    send = out.reshape(replicas, num_q_heads, tiles, block_q, head_dim)
    recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
    # recv [src replica (= tile phase), Hl, tiles, block_q, D] -> [Hl, T, D].
    return jnp.moveaxis(recv, 0, 2).reshape(num_q_heads, num_tokens, head_dim)


def _head_parallel_attend(
    q,
    kv_cache,
    scale_cache,
    candidates,
    seq_lens,
    block_tables,
    cu,
    hp_req,
    tokens,
    *,
    axis,
    rank,
    dcp,
    kv_head_replicas,
    sm_scale,
    topk,
    interpret,
    between=None,
    indexer=None,
):
    """Head-major ``[Hl, T, D]`` attention (rotated basis) of the rows of the
    requests in ``hp_req`` over their pages of this rank's KV head; other
    rows are zero. ``tokens`` is `msa.token_positions` of the step.

    `indexer` (``(fn, args)``, with ``candidates`` None): the candidates are
    ``fn(*args)``, computed here after the first round's page copies have
    started (the asynchronous exchange) and before they are retired.

    `between` (``(q, candidates) -> x``, with `exchange_async()`): work the
    first round's page copies overlap (they start before it and are retired
    after it and the selection); returns ``(out, x)`` then.

    Requests are attended in rounds of at most ``pages_per_seq`` logical
    blocks (one max-length request): each round exchanges the live pages
    of one page buffer and attends the round's rows in windows of one
    kernel call."""
    num_tokens, num_q_heads, head_dim = q.shape
    block_size = msa.page_size(kv_cache)
    max_num_seqs = seq_lens.shape[0]
    block_tables_2d = block_tables.reshape(max_num_seqs, -1)
    width = block_tables_2d.shape[1]  # a max-length request's blocks
    capacity = width * hp_round_factor()  # logical blocks per round
    replicas = kv_head_replicas
    part = -(-capacity // replicas)  # each replica's share of the buffer

    seq_id, pos, valid = tokens
    seq_blocks = -(-seq_lens // (block_size * dcp))
    blocks = jnp.where(hp_req, seq_blocks, 0)
    seq_idx = jnp.arange(max_num_seqs, dtype=jnp.int32)
    # Rows per kernel call (the caller pads tokens to a block_q multiple).
    window = min(num_tokens, msa_attention.MAX_TOKENS_PER_CALL)
    own_block = pos // block_size
    limit = pos % block_size + 1
    head_width = 2 * head_dim

    def plan_round(first, capacity=capacity):
        csum = jnp.cumsum(jnp.where(seq_idx >= first, blocks, 0))
        # A request never exceeds the buffer (the block table's width); always
        # admitting `first` keeps the rounds moving if that ever broke.
        in_round = (
            hp_req & (seq_idx >= first) & ((csum <= capacity) | (seq_idx == first))
        )
        base = csum - blocks  # the request's first logical block in the buffer
        total = jnp.max(jnp.where(in_round, csum, 0))
        nxt = jnp.min(
            jnp.where((seq_idx >= first) & ~in_round & hp_req, seq_idx, max_num_seqs)
        )
        return csum, in_round, base, total, nxt

    def round_pages(plan, part=part):
        csum, _, base, total, _ = plan
        num_pages = part * replicas
        # Buffer page b holds logical block l = b % part * replicas + b //
        # part: logical block s - base[q] of request q.
        buf = jnp.arange(num_pages, dtype=jnp.int32)
        logical = buf % part * replicas + buf // part
        q_of = jnp.searchsorted(csum, logical, side="right", method="compare_all")
        q_of = jnp.minimum(q_of, max_num_seqs - 1)
        j = jnp.clip(logical - base[q_of], 0, width - 1)
        return jnp.where(logical < total, block_tables_2d[q_of, j], 0)

    def attend_round(plan, acc, merge, selected, future=None, deps=(), part=part):
        csum, in_round, base, total, _ = plan
        num_pages = part * replicas
        pages = round_pages(plan, part)
        sel_block = jnp.maximum(selected, 0)

        def slot(base, block):
            # Logical block l = base + block // dcp of rank block % dcp.
            logical = base + block // dcp
            j = logical % replicas
            return (j * dcp + block % dcp) * part + logical // replicas

        mine = valid & (_per_token(seq_id, in_round) > 0)
        tok_base = _per_token(seq_id, base)
        keys = jnp.where(
            mine[:, None] & (selected >= 0), slot(tok_base[:, None], sel_block), -1
        )
        local = jnp.where(mine, slot(tok_base, own_block), -1)
        kv, sc = _exchange_pages(
            kv_cache,
            scale_cache,
            pages,
            total,
            rank,
            dcp=dcp,
            replicas=replicas,
            head_width=head_width,
            axis=axis,
            interpret=interpret,
            future=future,
            deps=(keys, local, *deps),
        )
        lo = cu[jnp.min(jnp.where(in_round, seq_idx, max_num_seqs - 1))]
        hi = cu[jnp.max(jnp.where(in_round, seq_idx + 1, 0))]
        page_table = jnp.arange(dcp * num_pages, dtype=jnp.int32)

        attend = functools.partial(
            msa_attention_lse.msa_sparse_attention_lse,
            sm_scale=sm_scale,
            **hp_prefill_kernel_kwargs(),
            head=0,
            scale_cache=sc,
            k_scale_row=0,
            v_scale_row=1,
            head_major=True,
            interpret=interpret,
        )
        block_q = attend.keywords["block_q"]
        if msa_prefill_pairs.threshold():
            attend = functools.partial(
                pairs_or_tiles,
                attend,
                sm_scale=sm_scale,
                scale_cache=sc,
                interpret=interpret,
            )
        split = replicas > 1 and hp_row_split()

        def call(q, keys, local, limit):
            if split and q.shape[0] % (replicas * block_q) == 0:
                return _attend_row_split(
                    attend,
                    q,
                    kv,
                    keys,
                    local,
                    limit,
                    page_table,
                    rank=rank,
                    replicas=replicas,
                    block_q=block_q,
                    axis=axis,
                    dcp=dcp,
                )
            return attend(q, kv, keys, local, limit, page_table)[0]

        if not merge:
            # One call over every row: the kernel chunks the rows and writes
            # its output in place; rows outside the round see no page and
            # come back zero (cheap empty tiles).
            return call(q, keys, local, limit)

        def window_body(i, acc):
            start = jnp.minimum(lo + i * window, num_tokens - window)

            def sl(x):
                return jax.lax.dynamic_slice_in_dim(x, start, window, 0)

            out = call(sl(q), sl(keys), sl(local), sl(limit))
            old = jax.lax.dynamic_slice_in_dim(acc, start, window, 1)
            out = jnp.where(sl(mine)[None, :, None], out, old)  # earlier rounds
            return jax.lax.dynamic_update_slice_in_dim(acc, out, start, 1)

        return jax.lax.fori_loop(0, -(-(hi - lo) // window), window_body, acc)

    def more_rounds_from(first, acc, selected):
        # Further rounds sit under a cond: a while loop that reads the cache
        # makes XLA copy the whole cache ahead of it (0.45 ms per layer at
        # c64).
        def more_rounds(state):
            def body(s):
                plan = plan_round(s[0])
                return plan[4], attend_round(plan, s[1], merge=True, selected=selected)

            return jax.lax.while_loop(lambda s: s[0] < max_num_seqs, body, state)

        _, acc = jax.lax.cond(
            first < max_num_seqs, more_rounds, lambda s: s, (first, acc)
        )
        return acc

    first = jnp.min(jnp.where(hp_req, seq_idx, max_num_seqs))
    rungs = [] if exchange_async() or indexer is not None else hp_round_ladder(
        block_size, dcp, replicas, part * replicas
    )
    if rungs:
        # TPU_MINIMAX_M3_DCP_HP_ROUND_LADDER: a step whose prefill requests
        # all fit the smallest rung that holds them attends in one round of
        # that buffer (a `lax.switch` in the same program). The full buffer
        # would also take them in one round, with the same pages in the same
        # order: a key's slot ``(j * dcp + src) * part + i`` orders like ``(j,
        # src, i)`` whatever ``part``, so the kernel's sorts, unions and
        # page cache see the same sequence and the output is the same bits.
        # The scales' gather, all-to-all, all-gather and padding (static, the
        # whole buffer) shrink with it.
        extra = None if between is None else between(q, candidates)
        selected = _own_selection(
            candidates,
            dcp=dcp,
            replicas=replicas,
            topk=topk,
            axis=axis,
            interpret=interpret,
        )
        need = jnp.sum(blocks)
        branch = sum((need > r).astype(jnp.int32) for r in rungs)

        def rung(r):
            def run(selected):
                plan = plan_round(first, capacity=r)
                return attend_round(
                    plan, None, merge=False, selected=selected, part=r // replicas
                )

            return run

        def full(selected):
            plan = plan_round(first)
            acc = attend_round(plan, None, merge=False, selected=selected)
            return more_rounds_from(plan[4], acc, selected)

        acc = jax.lax.switch(branch, [rung(r) for r in rungs] + [full], selected)
        return acc if between is None else (acc, extra)

    plan = plan_round(first)
    future, extra = None, None
    # A cache small enough for XLA to prefetch into alternate memory for the
    # start alone is freed under the start's in-flight copies (the HBM
    # specs below are not honoured for it): such caches exchange
    # synchronously. Served caches are hundreds of MB per layer. Interpret
    # mode does not model DMA semaphores that outlive a kernel: synchronous.
    asynchronous = (
        ((between is not None and exchange_async()) or indexer is not None)
        and not interpret
        and kv_cache.size * kv_cache.dtype.itemsize >= _ASYNC_MIN_CACHE_BYTES
    )
    sc_cores = exchange_sc(replicas, exchange_direct(replicas)) if asynchronous else 0
    if sc_cores:
        # The SparseCore issues the copies, as an asynchronous SparseCore
        # call that XLA retires at the first use of its buffers.
        sc_pages, row0 = msa_fp4.split_scales(scale_cache)
        if exchange_sc_in_kernel_pages():
            # The kernel reads the round's block-table rows itself: its
            # operands are ready with the step, ahead of the indexer.
            pages = jax.ShapeDtypeStruct((part * replicas,), jnp.int32)
            table_kw = dict(
                block_tables=block_tables_2d,
                request_base=plan[2],
                request_blocks=jnp.where(plan[1], blocks, 0),
            )
        else:
            pages, table_kw = round_pages(plan), {}
        future = msa_exchange_sc.exchange_head_pages_sc(
            pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
            pltpu.with_memory_space_constraint(sc_pages, pltpu.HBM),
            pages,
            plan[3].reshape(1),
            axis=axis,
            dcp=dcp,
            replicas=replicas,
            head_width=head_width,
            scale_row0=row0,
            num_cores=sc_cores,
            **table_kw,
        )
        if indexer is not None:
            candidates = indexer[0](*indexer[1])
        if between is not None:
            extra = between(q, candidates)
    elif asynchronous:
        sc_kw, keep = {}, (kv_cache,)
        if exchange_scales():
            # The scale rows ride the page copies (pinned and kept alive
            # like the cache).
            sc_pages, row0 = msa_fp4.split_scales(scale_cache)
            sc_pages = pltpu.with_memory_space_constraint(sc_pages, pltpu.HBM)
            sc_kw = dict(scale_cache=sc_pages, scale_row0=row0)
            keep = (kv_cache, sc_pages)
        future = exchange_head_pages_start(
            pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
            round_pages(plan),
            plan[3].reshape(1),
            jnp.reshape(rank, (1,)),
            axis=axis,
            dcp=dcp,
            replicas=replicas,
            head_width=head_width,
            direct=exchange_direct(replicas),
            interpret=interpret,
            **sc_kw,
        ) + keep
        # The overlapped work starts after the copies.
        if indexer is not None:
            future, q, args = jax.lax.optimization_barrier((future, q, indexer[1]))
            candidates = indexer[0](*args)
        else:
            future, q, candidates = jax.lax.optimization_barrier(
                (future, q, candidates)
            )
        if between is not None:
            extra = between(q, candidates)
    else:
        if indexer is not None:
            candidates = indexer[0](*indexer[1])
        if between is not None:
            extra = between(q, candidates)
    selected = _own_selection(
        candidates,
        dcp=dcp,
        replicas=replicas,
        topk=topk,
        axis=axis,
        interpret=interpret,
    )
    acc = attend_round(
        plan,
        None,
        merge=False,
        selected=selected,
        future=future,
        deps=() if future is None or extra is None else (extra,),
    )
    acc = more_rounds_from(plan[4], acc, selected)
    return acc if between is None else (acc, extra)


def attend_and_merge(
    rank: jax.Array,
    q: jax.Array,
    kv_cache: jax.Array,
    scale_cache: jax.Array,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    axis: str,
    dcp: int,
    kv_head_replicas: int,
    sm_scale: float,
    topk: int,
    decode_rows: int,
    rs_out_precision: bool,
    head_parallel_min_tokens: int = HEAD_PARALLEL_MIN_TOKENS,
    interpret: bool = False,
    q_gathered: bool = False,
    q_dec: jax.Array | None = None,
    indexer=None,
) -> jax.Array:
    """This rank's (``rank``, ``int32[1]``) attention output ``[T, Hl, D]``
    (unrotated) for its rotated query heads ``q [T, Hl, D]`` and its packed
    ``candidates [T, G * 2 * topk]`` (`msa_dcp.msa_write_and_candidates_dcp`);
    4-bit caches. `q_gathered`: ``q`` is the group's unrotated query heads
    ``[T, dcp * Hl, D]`` (`EARLY_Q_GATHER_ENV`); only for steps that
    `uses_dcp_attention`. `q_dec`: on a head-parallel step, the group's
    unrotated query heads of the compacted decode rows ``[max_num_seqs *
    decode_rows, dcp * Hl, D]`` (`decode_row_plan`), gathered by the caller.
    Runs inside a ``shard_map`` over `axis` (the DCP group).

    `indexer` (``(fn, args)``, `attend_and_merge_indexed`): ``candidates``
    is None and is ``fn(*args)``; on a head-parallel step it runs under the
    page exchange."""
    num_tokens = q.shape[0]
    # The rank is an input: torch_tpu's SPMD partitioner refuses the
    # partition-id that `lax.axis_index` lowers to.
    rank = msa_dcp.rank_array(rank)[0]
    common = dict(
        axis=axis, rank=rank, dcp=dcp, sm_scale=sm_scale, topk=topk, interpret=interpret
    )
    max_num_seqs = seq_lens.shape[0]
    rows = max_num_seqs * decode_rows
    small = uses_dcp_attention(
        num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
    )
    if q_gathered and not small:
        raise ValueError(
            f"q_gathered needs a DCP-attention step, got {num_tokens} tokens"
        )
    if indexer is not None and small:
        candidates, indexer = indexer[0](*indexer[1]), None
    fold = small and heads_fold_applies(
        num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
    )
    if (
        small
        and not fold
        and dcp == msa_dcp_fused4.DCP
        and msa_dcp_fused4.eligible(num_tokens, _fused4_max_tokens(), dcp=dcp)
    ):
        return msa_dcp_fused4.fused_attend_and_merge(
            rank,
            q,
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            cu_q_lens,
            axis=axis,
            dcp=dcp,
            sm_scale=sm_scale,
            topk=topk,
            q_gathered=q_gathered,
            interpret=interpret,
        )
    if small:
        for lever in ("unrot2d", "rs8"):
            if msa_fp4.k29_glue(lever):
                msa_fp4.k29_route(lever, False, q.shape, "DCP-attention step (not head-parallel)")
        return _dcp_attend(
            q,
            kv_cache,
            scale_cache,
            candidates,
            seq_lens,
            block_tables,
            cu_q_lens,
            rs_out_precision=rs_out_precision,
            q_gathered=q_gathered,
            fold=fold,
            **common,
        )
    # The decode requests' rows, compacted: their own cu_q_lens.
    _, hp_req, cu_d, src_row = decode_row_plan(
        cu_q_lens, distribution, max_num_seqs, decode_rows
    )
    p = jnp.arange(rows, dtype=jnp.int32)

    buckets = hp_decode_buckets(rows)

    def decode_rows_attend(q, candidates, q_dec=q_dec):
        def attend(n):
            # The compacted decode rows are the first cu_d[-1] of `rows`: the
            # first `n` hold them all when cu_d[-1] <= n.
            def fn(q, candidates, q_dec):
                out = _dcp_attend(
                    q[src_row[:n]] if q_dec is None else q_dec[:n],
                    kv_cache,
                    scale_cache,
                    candidates[src_row[:n]],
                    seq_lens,
                    block_tables,
                    cu_d,
                    rs_out_precision=rs_out_precision,
                    q_gathered=q_dec is not None,
                    merge_a2a=hp_decode_merge_a2a(),
                    **common,
                )
                if n == rows:
                    return out
                return jnp.pad(out, ((0, rows - n),) + ((0, 0),) * (out.ndim - 1))

            return fn

        if not buckets:
            return attend(rows)(q, candidates, q_dec)
        if buckets[0] == 0:
            # No decode rows: the merge reads none of the output, so zeros.
            shape = jax.eval_shape(attend(rows), q, candidates, q_dec)
            fns = [lambda *_: jnp.zeros(shape.shape, shape.dtype)]
            fns += [attend(n) for n in (*buckets[1:], rows)]
        else:
            fns = [attend(n) for n in (*buckets, rows)]
        # TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS: the smallest bucket that
        # holds the step's decode rows (a lax.switch in the same program).
        index = sum((cu_d[-1] > b).astype(jnp.int32) for b in buckets)
        return jax.lax.switch(index, fns, q, candidates, q_dec)

    tokens = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    hp_args = (q, kv_cache, scale_cache, candidates, seq_lens, block_tables)
    hp_args += (cu_q_lens, hp_req, tokens)
    if exchange_async() or indexer is not None:
        # The page exchange overlaps the decode rows' attention (and the
        # indexer).
        hp_out, dcp_out = _head_parallel_attend(
            *hp_args,
            kv_head_replicas=kv_head_replicas,
            between=decode_rows_attend,
            indexer=indexer,
            **common,
        )
    else:
        dcp_out = decode_rows_attend(q, candidates)
        hp_out = _head_parallel_attend(
            *hp_args, kv_head_replicas=kv_head_replicas, **common
        )
    hp_rows = msa_fp4.unrotate_head_major_rows(hp_out)
    if hp_rows is not None:
        # TPU_MINIMAX_M3_K29_GLUE "unrot2d": the decode rows go into
        # token-major rows [T, Hl * D] (o_proj's input layout); the same
        # bits as below.
        out = merge_decode_rows_flat(hp_rows, dcp_out.reshape(rows, -1), src_row, cu_d[-1])
        return out.reshape(hp_out.shape[1], hp_out.shape[0], hp_out.shape[2])
    hp_out = msa_fp4.unrotate_head_major(hp_out)
    num_decode = cu_d[-1]

    def decode_prefix(out):
        # The runner orders decodes ahead of prefills: the decode rows are
        # then the step's first rows, one in-place update of `rows` rows.
        head = jnp.where((p < num_decode)[:, None, None], dcp_out, out[:rows])
        return jax.lax.dynamic_update_slice_in_dim(out, head, 0, 0)

    def scatter(out):
        # The decode rows go back to their places (the others are dropped):
        # a scatter of `rows` rows.
        dest = jnp.where(p < num_decode, src_row, num_tokens)
        return out.at[dest].set(dcp_out, mode="drop")

    prefix = jnp.all((p >= num_decode) | (src_row == p))
    return jax.lax.cond(prefix, decode_prefix, scatter, hp_out)


def merge_decode_rows_flat(out, dcp_out, src_row, num_decode):
    """`attend_and_merge`'s decode-row merge on token-major rows ``out [T,
    W]`` (TPU_MINIMAX_M3_K29_GLUE "unrot2d"): when the decode rows are the
    step's first rows, one in-place update of the ``R`` rows ``dcp_out [R,
    W]`` (live rows take ``dcp_out``); otherwise a scatter of the live rows
    to ``src_row``. Same bits as the head-major form; on rows written by
    the unrotation kernel the cond keeps their layout (no copy in or out of
    the branches), and the common branch avoids a scatter (30 us at 8K)."""
    num_tokens, rows = out.shape[0], dcp_out.shape[0]
    p = jnp.arange(rows, dtype=jnp.int32)
    live = p < num_decode

    def decode_prefix(out):
        head = jnp.where(live[:, None], dcp_out, out[:rows])
        return jax.lax.dynamic_update_slice_in_dim(out, head, 0, 0)

    def scatter(out):
        dest = jnp.where(live, src_row, num_tokens)
        return out.at[dest].set(dcp_out, mode="drop")

    prefix = jnp.all(~live | (src_row == p))
    return jax.lax.cond(prefix, decode_prefix, scatter, out)


def attend_and_merge_indexed(
    rank: jax.Array,
    q: jax.Array,
    kv_cache: jax.Array,
    scale_cache: jax.Array,
    index_q: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    init_blocks: int,
    local_blocks: int,
    **kwargs,
) -> jax.Array:
    """`attend_and_merge` that also runs the indexer
    (`msa_dcp.candidates_dcp` over ``index_q [T, G, D]``, unrotated, and
    the caches already written; OVERLAP_INDEXER_ENV): the same candidates,
    so the same output bits, with the head-parallel page exchange in flight
    under the indexer."""

    def fn(index_q, index_cache):
        return msa_dcp.candidates_dcp(
            index_q,
            index_cache,
            seq_lens,
            block_tables,
            cu_q_lens,
            distribution,
            block_size=msa.page_size(kv_cache),
            topk=kwargs["topk"],
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=msa_dcp.rank_array(rank)[0],
            dcp=kwargs["dcp"],
            scale_cache=scale_cache,
            interpret=kwargs.get("interpret", False),
        )

    return attend_and_merge(
        rank,
        q,
        kv_cache,
        scale_cache,
        None,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
        indexer=(fn, (index_q, index_cache)),
        **kwargs,
    )
