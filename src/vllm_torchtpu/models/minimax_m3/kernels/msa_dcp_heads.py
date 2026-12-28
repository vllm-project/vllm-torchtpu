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
import inspect
import os
import re

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import stacked as stacked_lib
from vllm_torchtpu.kernels.collectives import axis_all_gather
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_attention_pairs,
    msa_dcp,
    msa_dcp_fused4,
    msa_exchange_sc,
    msa_fp4,
    msa_prefill_pairs,
)


def _stk(layer, scale_share: int) -> dict:
    """The stacked-cache kwargs (`layer`, `scale_share`) for a callee, only
    with stacked caches: per-layer calls pass nothing new."""
    return {} if layer is None else dict(layer=layer, scale_share=scale_share)


def _view(cache, layer):
    """A cache's per-layer shape for shape reads: with `layer` the caches
    are ``[L, ...]`` layer stacks (scale pages ``[L / scale_share, ...]``)."""
    return cache if layer is None or cache is None else stacked_lib.layer_view(cache)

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


_small_ag_logged = False


def _small_ag_max_bytes() -> int:
    """`TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES` (0 = off)."""
    global _small_ag_logged
    from vllm_torchtpu import envs

    limit = envs.TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES
    if limit and not _small_ag_logged:
        _small_ag_logged = True
        init_logger(__name__).warning(
            "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES=%d: MSA DCP all-gathers of at "
            "most that many bytes per rank run as one-round Pallas remote DMAs.",
            limit,
        )
    return limit


def _small_gather(x: jax.Array, rank) -> bool:
    """Whether `_all_gather` takes `x` into the Pallas call."""
    limit = _small_ag_max_bytes() if rank is not None else 0
    return 0 < axis_all_gather.payload_bytes(x) <= limit


def _all_gather(xs, axis, rank, *, axes, tiled, interpret=False):
    """``[jax.lax.all_gather(x, axis, axis=a, tiled=t) ...]``: the arrays of
    at most `_small_ag_max_bytes` per rank in one Pallas call
    (`axis_all_gather`, needs `rank`), the others by XLA. The same bits."""
    small = [i for i, x in enumerate(xs) if _small_gather(x, rank)]
    out = [None] * len(xs)
    if small:
        got = axis_all_gather.all_gather(
            [xs[i] for i in small],
            rank,
            axis,
            axes=[axes[i] for i in small],
            tiled=[tiled[i] for i in small],
            interpret=interpret,
        )
        for i, y in zip(small, got):
            out[i] = y
    for i, x in enumerate(xs):
        if out[i] is None:
            out[i] = jax.lax.all_gather(x, axis, axis=axes[i], tiled=tiled[i])
    return out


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
    unrotated, ``[T, H, D]`` (summed over the ranks after o_proj). `rank`
    (this rank's index along `axis`): the LSE gather may take the Pallas
    call (TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES)."""
    if not fold and (a2a or out.shape[1] <= _merge_a2a_max_tokens()):
        return _merge_partials_a2a(out, lse, axis, interpret=interpret)
    lse = lse.astype(jnp.float32)
    if _small_gather(lse, rank):
        # Head-major across the Pallas gather, as XLA lays out its token-major
        # all-gather's output (f32[dcp, T, H]{1,2,0}): the logsumexp below
        # then reads the same layout (its summation order follows it).
        (lses,) = _all_gather(
            [lse], axis, rank, axes=[0], tiled=[False], interpret=interpret
        )
        lses, lse = lses.transpose(0, 2, 1), lse.T
    else:
        lse = lse.T  # token-major across the gather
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
    merged = jax.lax.psum_scatter(weighted, axis, scatter_dimension=0, tiled=True)
    return msa_fp4.unrotate_output(merged.astype(out.dtype)).transpose(1, 0, 2)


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


def _weight_partials_kernel(w_ref, x_ref, o_ref):
    """``w_ref [Bh, Tp]`` f32 head-major weights (``Tp``: T padded to
    lanes), ``x_ref / o_ref [Bh, T, D]``."""
    num_heads, num_tokens, _ = x_ref.shape
    w = w_ref[...].T[:num_tokens]  # [T, Bh]: an exact XLU transpose
    for h in range(num_heads):
        wh = jnp.broadcast_to(w[:, h : h + 1], x_ref.shape[1:])
        prod = x_ref[h].astype(jnp.float32) * wh
        o_ref[h] = jnp.where(wh > 0, prod, 0.0).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("out_dtype", "block", "interpret"))
def weight_partials(
    out: jax.Array,
    weight: jax.Array,
    *,
    out_dtype,
    block: int = _WEIGHT_BLOCK_H,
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
    with it the logsumexp's summation order (1-ulp diffs at T=128, mb2)."""
    num_heads, num_tokens, head_dim = out.shape
    block_h = min(num_heads, block)
    padded = -(-num_tokens // 128) * 128
    weight = jnp.pad(weight.astype(jnp.float32), ((0, 0), (0, padded - num_tokens)))
    x_spec = pl.BlockSpec((block_h, num_tokens, head_dim), lambda i: (i, 0, 0))
    return pl.pallas_call(
        _weight_partials_kernel,
        grid=(pl.cdiv(num_heads, block_h),),
        in_specs=[pl.BlockSpec((block_h, padded), lambda i: (i, 0)), x_spec],
        out_specs=x_spec,
        out_shape=jax.ShapeDtypeStruct(out.shape, out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_weight_partials",
    )(weight, out)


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


_stage_logged = False


def _stage_max_tokens() -> int:
    """`TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS` (0 = off)."""
    global _stage_logged
    from vllm_torchtpu import envs

    limit = envs.TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS
    if limit and not _stage_logged:
        _stage_logged = True
        init_logger(__name__).warning(
            "TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS=%d: MSA DCP-4 DCP-attention steps "
            "of up to %d rows run the gathers, attention and merge as one Pallas "
            "call (`mkb.dcp4_stage`; bitwise equal to the all-to-all merge).",
            limit,
            min(limit, 512),
        )
    return limit


def stage_takes_lane_parts(
    num_tokens: int,
    max_num_seqs: int,
    decode_rows: int,
    *,
    dcp: int,
    num_kv: int,
    num_heads: int,
    head_parallel_min_tokens: int = HEAD_PARALLEL_MIN_TOKENS,
) -> bool:
    """Whether `attend_and_merge` takes a step of these shapes with
    unexchanged split-scoring parts (``lanes`` > 1): the DCP-4 stage
    (TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS) takes it, the way
    `attend_and_merge` routes rotated queries and per-layer caches. The
    stage's exchange over the lanes then replaces the group exchange of the
    parts and their merge (`ops.msa`, the split index scoring)."""
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage

    limit = _stage_max_tokens()
    return (
        limit > 0
        and uses_dcp_attention(
            num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
        )
        and not heads_fold_applies(
            num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
        )
        and dcp4_stage.eligible(
            num_tokens, limit, dcp=dcp, scale_cache=True, num_kv=num_kv,
            num_heads=num_heads,
        )
    )


_fused4_logged = False


def _fused4_max_tokens() -> int:
    """`TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS` (0 = off)."""
    global _fused4_logged
    from vllm_torchtpu import envs

    limit = envs.TPU_MINIMAX_M3_DCP4_FUSED_DECODE_MAX_TOKENS
    if limit and not _fused4_logged:
        _fused4_logged = True
        init_logger(__name__).warning(
            "%s=%d: MSA DCP-4 DCP-attention steps of up to %d rows run the "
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
    layer=None,
    scale_share=1,
):
    """The DCP attention of rows ``q [R, Hl, D]`` (this rank's rotated query
    heads) with this rank's packed ``candidates [R, G * 2 * topk]``.
    `q_gathered`: ``q`` is already the group's heads ``[R, dcp * Hl, D]``,
    unrotated. With `layer`, stacked caches (`msa_dcp.msa_write_dcp`)."""
    # TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES: both are inputs of the program,
    # ready together, so the small ones share one Pallas call.
    if q_gathered:
        q_all = msa_fp4.rotate_queries(q)
        (cand_all,) = _all_gather(
            [candidates], axis, rank, axes=[0], tiled=[False], interpret=interpret
        )
    elif _small_gather(q, rank):
        # Head-major across the Pallas gather: XLA's all-gather lays its
        # output out head-major for the attention (tpu7x, T=192: bf16[192,
        # 32, 128]{2,0,1}); a token-major Pallas output took a 1.5 MB
        # relayout after the call, this one a bitcast (and the 0.4 MB
        # relayout of this rank's heads XLA's path makes before it).
        q_hm, cand_all = _all_gather(
            [q.transpose(1, 0, 2), candidates],
            axis,
            rank,
            axes=[0, 0],
            tiled=[True, False],
            interpret=interpret,
        )
        q_all = q_hm.transpose(1, 0, 2)
    else:
        q_all, cand_all = _all_gather(
            [q, candidates],
            axis,
            rank,
            axes=[1, 0],
            tiled=[True, False],
            interpret=interpret,
        )
    out, lse = msa_dcp.msa_attend_dcp(
        q_all,
        kv_cache,
        cand_all,
        seq_lens,
        block_tables,
        cu,
        sm_scale=sm_scale,
        topk=topk,
        rank=rank,
        dcp=dcp,
        scale_cache=scale_cache,
        interpret=interpret,
        **_stk(layer, scale_share),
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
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
    then.

    `layer` (int or traced int32): `kv_cache` is the ``[L, ...]`` layer
    stack and `scale_cache` the ``[L / scale_share, ...]`` scale stack; the
    pages are read in place at row `layer` (scales ``layer // scale_share``),
    the layer the last scalar prefetch (`stacked.layer_kernel`)."""
    _, rows, packing, _ = _view(kv_cache, layer).shape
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
    kernel, prefetch, num_prefetch = _layer_kernel(
        kernel, (pages, live, rank), layer, scale_share, with_scales
    )
    if not with_scales:
        return pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                grid=(1,),
                in_specs=[any_spec],
                out_specs=any_spec,
                scratch_shapes=[pltpu.SemaphoreType.DMA(())] * 3,
            ),
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(collective_id=_EXCHANGE_COLLECTIVE_ID),
            interpret=pltpu.InterpretParams() if interpret else False,
            name="minimax_m3_msa_dcp_exchange_head_pages",
        )(*prefetch, kv_cache)
    sc_view = _view(scale_cache, layer)
    if sc_view.dtype != jnp.float32 or sc_view.shape[1] < scale_row0 + 2 * (
        dcp // replicas
    ):
        raise ValueError(f"scale pages {sc_view.shape} miss K/V rows")
    sc_shape = jax.ShapeDtypeStruct(
        (replicas, dcp, part, *sc_view.shape[1:]), jnp.float32
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_prefetch,
            grid=(1,),
            in_specs=[any_spec, any_spec],
            out_specs=(any_spec, any_spec),
            scratch_shapes=[pltpu.SemaphoreType.DMA(())] * 6,
        ),
        out_shape=(out_shape, sc_shape),
        compiler_params=pltpu.CompilerParams(collective_id=_EXCHANGE_COLLECTIVE_ID),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_exchange_head_pages_scales",
    )(*prefetch, kv_cache, scale_cache)


def _layer_kernel(kernel, prefetch, layer, scale_share, with_scales):
    """``(kernel, prefetch, num_prefetch)`` of an exchange kernel whose refs
    after the scalar prefetch start with the cache (and the scale pages):
    as they are per layer; with `layer`, the stacks read at `layer` (the
    scale stack at ``layer // scale_share``), the layer one more (last)
    scalar prefetch."""
    if layer is None:
        return kernel, prefetch, len(prefetch)
    rows = (0, (1, scale_share)) if with_scales else (0,)
    kernel = stacked_lib.layer_kernel(kernel, len(prefetch), rows)
    prefetch = (*prefetch, stacked_lib.layer_index(layer))
    return kernel, prefetch, len(prefetch)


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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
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
    sc_fwd_sem)``. `layer` / `scale_share`: stacked caches read in place,
    as `exchange_head_pages` (the wait keeps the stacks alive)."""
    _, rows, packing, _ = _view(kv_cache, layer).shape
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
        sc_view = _view(scale_cache, layer)
        if sc_view.dtype != jnp.float32 or sc_view.shape[
            1
        ] < scale_row0 + 2 * (dcp // replicas):
            raise ValueError(f"scale pages {sc_view.shape} miss K/V rows")
        sc_shape = jax.ShapeDtypeStruct(
            (replicas, dcp, part, *sc_view.shape[1:]), jnp.float32
        )
        in_specs, operands = [hbm, hbm], (kv_cache, scale_cache)
        out_specs = (hbm, hbm) + (sem,) * 6
        out_shapes = (out_shape, sc_shape) + (dma,) * 6
    else:
        in_specs, operands = [hbm], (kv_cache,)
        out_specs = (hbm,) + (sem,) * 3
        out_shapes = (out_shape,) + (dma,) * 3
    kernel, prefetch, num_prefetch = _layer_kernel(
        kernel, (pages, live, rank), layer, scale_share, with_scales
    )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_prefetch,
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
    )(*prefetch, *operands)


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
    layer=None,
    scale_share=1,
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
    (an optimization barrier orders the wait after them).

    `layer` / `scale_share`: stacked caches (`exchange_head_pages`); the
    XLA scale gather indexes the stack with the layer in the gather itself."""
    num_pages = pages.shape[0]
    part = num_pages // replicas
    kv_view = _view(kv_cache, layer)
    _, rows, packing, _ = kv_view.shape
    heads = dcp // replicas
    if kv_view.shape[3] != heads * head_width:
        raise ValueError(
            f"cache rows {kv_view.shape} do not hold {heads} KV heads of "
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
            **_stk(layer, scale_share),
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
            **_stk(layer, scale_share),
        )
    # Destination rank d = h * replicas + j gets part j of head h.
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    if layer is None:
        sc = scale_cache[pages][:, row0 : row0 + 2 * heads]  # K/V rows of every head
    else:
        # One gather from the stack (no per-layer slice of it first).
        sc = scale_cache[layer // scale_share, pages, row0 : row0 + 2 * heads]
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


def _own_selection(candidates, *, dcp, replicas, topk, axis, interpret, max_blocks):
    """The selection ``[T, topk]`` of this rank's KV head, from every rank's
    packed ``candidates [T, G * 2 * topk]``. Each replica of the head merges
    the candidates of a ``1 / replicas`` share of the tokens (an all-to-all
    of that share) and the replicas all-gather the merged selections, which
    are 1/8 the candidates' bytes. `max_blocks`: a bound on the block ids
    (a max-length request's blocks)."""
    from vllm_torchtpu import envs

    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    lists = candidates.reshape(num_tokens, heads, 2 * topk)
    if (
        envs.TPU_MINIMAX_M3_HP_CANDIDATE_WORDS
        and topk % 2 == 0
        and max_blocks <= msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
    ):
        # The lists travel as candidate words (3/4 of the bytes), slot-major
        # with the tokens on lanes, as XLA lays out the all-to-all: the
        # merge kernel reads the received blocks as they are, where
        # token-major lists take a relayout on either side of it.
        # Destination rank d = h * replicas + j gets head h's tokens of
        # share j (every share, when the tokens do not split).
        send = None
        if split == replicas and not envs.TPU_MINIMAX_M3_DCP_CANDIDATES_T:
            # (TPU_MINIMAX_M3_DCP_CANDIDATES_T: the lists are tokens-minor
            # already, and the XLA words below are one lane-dense fusion.)
            send = msa_dcp.send_candidate_words(candidates, topk, split, interpret)
        if send is None:
            words = msa_dcp.candidate_words(lists, topk).transpose(1, 2, 0)
            width = words.shape[1]
            send = words.reshape(heads, width, split, part).transpose(0, 2, 1, 3)
            send = jnp.repeat(send, replicas // split, axis=1)
            send = send.reshape(dcp, width, part)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, W, T / split]
        selected = msa_dcp.merge_candidate_words(own, topk, interpret)
    else:
        # Destination rank d = h * replicas + j as above.
        send = lists.transpose(1, 0, 2).reshape(heads, split, part, 2 * topk)
        send = jnp.repeat(send, replicas // split, axis=1).reshape(dcp, part, 2 * topk)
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
    (multiples of 8 below the static ``rows = max_num_seqs * decode_rows``),
    from TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS ("<rows>/<rows>/...", read at
    trace time through `envs`). Empty -> none."""
    global _decode_buckets_logged
    from vllm_torchtpu import envs

    spec = envs.TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS.replace(",", "/")
    buckets = sorted(
        {
            n
            for n in (int(x) for x in spec.split("/") if x.strip())
            if 0 < n < rows and n % 8 == 0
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


HP_PAIRS_MAX_CTX_ENV = "TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX"


def hp_pairs_max_ctx() -> int:
    """TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX (read when the program is traced;
    0 = off): head-parallel rounds whose longest prefill request holds more
    tokens run the tile kernel whatever the selections' union inflation.
    With block_q 4 tiles over a page cache, the tile kernel beats the
    page-major one on every long-context KV head of the served selections
    (v2dump run2, 186K-344K: 0.60-0.85x, most on the scattered heads that
    the inflation sends to the page-major kernel and that set the slowest
    chip); at 21K the page-major one still wins by ~12% on scattered heads."""
    value = int(os.environ.get(HP_PAIRS_MAX_CTX_ENV, "0") or 0)
    if value:
        msa_attention_lse._proof(
            HP_PAIRS_MAX_CTX_ENV,
            "head-parallel MSA prefill attention runs tiles in rounds whose "
            f"longest prefill request holds more than {value} tokens",
        )
    return value


K27_PAIRS_ENV = "TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS"


def k27_pairs(attend, keys) -> bool:
    """TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS (read when the program is traced):
    True when the head-parallel call ``attend`` (a partial of
    `msa_attention_lse.msa_sparse_attention_lse`) of ``keys [T, K]`` takes
    the K27 page-major kernel (TPU_MINIMAX_M3_MSA_PREFILL_K27), so the calls
    `pairs_or_tiles` would send to `msa_prefill_pairs` run K27 instead. On
    the served c64 selections at 21K context, K27 beats the pairs kernel on
    the scattered heads the union inflation routes to it."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_k27

    if not envs.TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS:
        return False
    kw = getattr(attend, "keywords", None)
    if msa_attention_k27.levers() is None:
        reasons = [f"{msa_attention_k27.ENV} off"]
    elif kw is None:
        reasons = ["attend is not a partial"]
    else:
        reasons = msa_attention_lse.k27_skip_reasons(
            cache_size=kw.get("page_cache_slots", 0) if kw.get("scale_cache") is not None else 0,
            page_cache_bf16=kw.get("page_cache_bf16", False),
            num_heads=1,
            first_head=kw.get("head", 0),
            scale_rows=(kw.get("k_scale_row", 0), kw.get("v_scale_row", 1)),
            prefill_precision=kw.get("prefill_precision"),
            num_tokens=keys.shape[0],
        )
    if reasons:
        msa_attention_lse._proof(
            f"{K27_PAIRS_ENV}:skip {reasons} keys {tuple(keys.shape)}",
            "pairs-or-tiles cond kept",
        )
        return False
    msa_attention_lse._proof(
        K27_PAIRS_ENV,
        "head-parallel MSA prefill calls the union inflation routes to the "
        f"pairs kernel run K27 page-major (keys {tuple(keys.shape)})",
    )
    return True


def pairs_or_tiles(
    attend,
    q,
    kv,
    keys,
    local,
    limit,
    page_table,
    *,
    sm_scale,
    scale_cache,
    interpret,
    tiles=None,
    identity_table=False,
):
    """``attend`` (`msa_attention_lse.msa_sparse_attention_lse`, head-major
    results) of token-major ``q``, or the page-major kernel when the
    selections' 16-token tiles hold more than TPU_MINIMAX_M3_MSA_PREFILL_PAIRS
    times the pages their tokens select (as `msa_dcp._attend_selected`).

    With TPU_MINIMAX_M3_MSA_PREFILL_K27_PAIRS, every call runs ``attend``
    when its K27 page-major path applies (`k27_pairs`): K27 scores only the
    selected (page, token) pairs too, so it needs no union-inflation cond.

    With TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_PM2 (`msa_prefill_pairs.pm2`) and no
    ``tiles``: TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC, or a threshold below 1
    that every call exceeds (`msa_prefill_pairs.always`), runs the page-major
    kernel always. ``identity_table``: ``page_table`` maps every key to
    itself. ``tiles`` (TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX): a bool that keeps
    the tiles whatever the selections."""
    if k27_pairs(attend, keys):
        return attend(q, kv, keys, local, limit, page_table)
    threshold = msa_prefill_pairs.threshold()
    msa_attention_lse._proof(
        "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
        "head-parallel MSA prefill attention page-major in calls whose 16-token "
        f"tiles hold more than {threshold}x the pages their tokens select",
    )

    from vllm_torchtpu import envs

    sc_arr, _ = msa_fp4.split_scales(scale_cache)
    use_v2 = (
        envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2
        and msa_attention_pairs.supports(
            q.shape[1],
            q.shape[2],
            msa_attention.page_tokens(kv),
            page_table.shape[0],
            num_pages=sc_arr.shape[0],
            return_lse=True,
        )
    )
    if use_v2:
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_V2",
            "head-parallel MSA prefill attention using 1M-safe work-list "
            "msa_attention_pairs kernel",
        )

    def pairs(ops):
        if use_v2:
            return msa_attention_pairs.msa_sparse_attention_pairs(
                *ops,
                sm_scale=sm_scale,
                scale_cache=scale_cache,
                return_lse=True,
                interpret=interpret,
            )
        return msa_prefill_pairs.msa_sparse_attention_lse_pairs(
            *ops,
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            identity_table=identity_table,
            interpret=interpret,
        )

    operands = (q, kv, keys, local, limit, page_table)
    if tiles is None and msa_prefill_pairs.pm2():
        if msa_prefill_pairs.always(threshold):
            return pairs(operands)
        if envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC:
            msa_attention_lse._proof(
                "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_STATIC",
                "head-parallel MSA prefill attention page-major in every call "
                "(no union test, no conditional)",
            )
            return pairs(operands)
    use_pairs = msa_attention_lse.union_inflation(
        keys[:, None], msa_prefill_pairs.PAIR_BLOCK, threshold
    )
    if tiles is not None:  # TPU_MINIMAX_M3_DCP_HP_PAIRS_MAX_CTX
        use_pairs = use_pairs & ~tiles
    return jax.lax.cond(
        use_pairs,
        pairs,
        lambda ops: attend(*ops),
        operands,
    )


def _attend_row_split(attend, q, kv, keys, local, limit, page_table, *, rank,
                      replicas, block_q, axis, dcp, q_rows=None, landed=False):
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
    changes.

    `q_rows` (TPU_MINIMAX_M3_HP_Q_EXCHANGE): the queries as the all-to-all
    delivers them (`q_exchange`); ``q`` then only gives the shape.
    `landed` (TPU_MINIMAX_M3_HP_OUT_LANDED): the outputs as their
    all-to-all lands them, ``[R, Hl, tiles, block_q, D]`` (`to_landed`)."""
    num_tokens, num_q_heads, head_dim = q.shape
    if msa_fp4.k29_glue("rs8"):
        if row_split_run(block_q, num_tokens, replicas) == 8 != block_q:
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

    if q_rows is None:
        # [dst replica, tiles, block_q, Hl, D] -> [src replica, ...].
        send = q.reshape(tiles, replicas, block_q, num_q_heads, head_dim)
        send = jnp.moveaxis(send, 1, 0)
        recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
        # Query heads replica-major: [tiles * block_q, replicas * Hl, D].
        q_rows = jnp.moveaxis(recv, 0, 2).reshape(
            tiles * block_q, replicas * num_q_heads, head_dim
        )
    elif block_q != Q_EXCHANGE_RUN or q_rows.shape != (
        tiles * block_q, replicas * num_q_heads, head_dim
    ):
        raise ValueError(
            f"exchanged queries {q_rows.shape} need {Q_EXCHANGE_RUN}-row tiles, "
            f"got block_q {block_q} for {q.shape}"
        )
    out, _ = attend(q_rows, kv, mine(keys), mine(local), mine(limit), page_table)
    # out [replicas * Hl, tiles * block_q, D] -> back to the heads' owners.
    send = out.reshape(replicas, num_q_heads, tiles, block_q, head_dim)
    recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
    if landed:
        return recv
    # recv [src replica (= tile phase), Hl, tiles, block_q, D] -> [Hl, T, D].
    return from_landed(recv)


def from_landed(x):
    """A row split's landed outputs ``[R, Hl, tiles, run, D]`` -> head-major
    ``[Hl, T, D]``."""
    replicas, heads, tiles, run, head_dim = x.shape
    return jnp.moveaxis(x, 0, 2).reshape(heads, tiles * replicas * run, head_dim)


def to_landed(x, replicas, run=8):
    """`from_landed`'s inverse."""
    heads, num_tokens, head_dim = x.shape
    tiles = num_tokens // (replicas * run)
    return jnp.moveaxis(x.reshape(heads, tiles, replicas, run, head_dim), 2, 0)


HP_OUT_LANDED_ENV = "TPU_MINIMAX_M3_HP_OUT_LANDED"
_out_landed_logged = False


def hp_out_landed() -> bool:
    """TPU_MINIMAX_M3_HP_OUT_LANDED (with the row split), read at trace time
    through `envs`."""
    global _out_landed_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_HP_OUT_LANDED) and hp_row_split()
    if on and not _out_landed_logged:
        _out_landed_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel row split steps unrotate their outputs where "
            "the all-to-all lands them.",
            HP_OUT_LANDED_ENV,
        )
    return on


def row_split_run(block_q: int, num_tokens: int, replicas: int) -> int:
    """Rows per replica run of `_attend_row_split` for the prefill kernel's
    ``block_q``: 8 under TPU_MINIMAX_M3_K29_GLUE "rs8" where that tiles the
    step, else ``block_q``."""
    if (
        msa_fp4.k29_glue("rs8")
        and block_q < 8
        and 8 % block_q == 0
        and num_tokens % (replicas * 8) == 0
    ):
        return 8
    return block_q


HP_Q_EXCHANGE_ENV = "TPU_MINIMAX_M3_HP_Q_EXCHANGE"
# Rows per run of the exchange: `_attend_row_split`'s tiles at block_q 8.
Q_EXCHANGE_RUN = 8
# Rows per grid step of `q_exchange`.
_Q_EXCHANGE_BLOCK = 1024
# Its own barrier: no other kernel of the step shares it.
_Q_EXCHANGE_COLLECTIVE_ID = 9
_q_exchange_logged = False


def hp_q_exchange() -> bool:
    """TPU_MINIMAX_M3_HP_Q_EXCHANGE (with the row split), read at trace time
    through `envs`."""
    global _q_exchange_logged
    from vllm_torchtpu import envs

    on = bool(envs.TPU_MINIMAX_M3_HP_Q_EXCHANGE) and hp_row_split()
    if on and not _q_exchange_logged:
        _q_exchange_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel row split steps rotate and exchange their query "
            "heads in one Pallas call.",
            HP_Q_EXCHANGE_ENV,
        )
    return on


def q_exchange_applies(q_shape, dtype, replicas: int) -> bool:
    """Whether `q_exchange` tiles a head-parallel step's queries ``q_shape``
    ``[T, Hl, D]`` (static), with the row split's 8-row runs."""
    num_tokens, heads, head_dim = q_shape
    block_q = hp_prefill_kernel_kwargs()["block_q"]
    return (
        replicas > 1
        and dtype == jnp.bfloat16
        and head_dim == 128
        and heads % 8 == 0  # a token's heads fill whole f32 sublane tiles
        and row_split_run(block_q, num_tokens, replicas) == Q_EXCHANGE_RUN
        and num_tokens % _Q_EXCHANGE_BLOCK == 0
        and _Q_EXCHANGE_BLOCK % (replicas * Q_EXCHANGE_RUN) == 0
    )


def _q_exchange_kernel(
    rank_ref, src_ref, bounds_ref, x_ref, h_ref, out_hbm, dec_ref,
    buf, y_ref, local_sem, send_sem, recv_sem, *, axis, dcp,
):  # fmt: skip
    """One block of ``x [rows, Hl * 128]`` (token-major query rows): each
    row's heads ``(x @ H) / 128`` (`msa_fp4._hadamard_kernel`'s bits),
    interleaved token-major through the f32 rows ``y`` (32-bit strided
    stores), then run ``k`` of the block's 8-row runs copied to replica ``k %
    R``'s ``out_hbm [T / (R * 8), 8, R, Hl, D]`` at this replica's head slot,
    by local or remote DMA (``buf [2, runs / R, R, 8, Hl, D]`` double
    buffers them: a block's copies retire two blocks later, the received
    ones at the last block). The decode rows ``p`` in ``[bounds[step],
    bounds[step + 1])`` take token ``src[p]``'s rotated heads into ``dec
    [P * Hl, D]`` (f32, resident; first filled with token 0's, as a gather
    of the padding rows' ``src`` 0)."""
    step, steps = pl.program_id(0), pl.num_programs(0)
    me = rank_ref[0]
    _, per_block, replicas, run, heads, n = buf.shape
    rows = x_ref.shape[0]
    mine = me % replicas

    def dst(block):
        return out_hbm.at[pl.ds(block * per_block, per_block), :, mine]

    def remote(slot, block, k):
        peer = (mine + k) % replicas
        return pltpu.make_async_remote_copy(
            buf.at[slot, :, peer],
            dst(block),
            send_sem.at[slot],
            recv_sem,
            device_id={axis: me - mine + peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def copies(slot, block):
        local = pltpu.make_async_copy(
            buf.at[slot, :, mine], dst(block), local_sem.at[slot]
        )
        return local, [remote(slot, block, k) for k in range(1, replicas)]

    def retire(slot, block):
        local, sends = copies(slot, block)
        local.wait()
        for c in sends:
            c.wait_send()

    @pl.when(step == 0)
    def _():
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id={axis: jnp.int32(d)},
                device_id_type=pl.DeviceIdType.MESH,
            )
        # Every rank has entered the call: the replicas' outputs are live.
        pl.semaphore_wait(barrier, dcp)

    slot = step % 2
    pl.when(step >= 2)(lambda: retire(slot, step - 2))
    h = h_ref[...]
    for i in range(heads):
        y = jnp.dot(
            x_ref[:, i * n : (i + 1) * n], h, preferred_element_type=jnp.float32
        )
        y_ref[pl.ds(i, rows, stride=heads), :] = y * (1.0 / n)
    buf[slot] = y_ref[...].reshape(per_block, replicas, run, heads, n).astype(buf.dtype)
    local, sends = copies(slot, step)
    local.start()
    for c in sends:
        c.start()

    @pl.when(step == 0)
    def _():
        first = y_ref[pl.ds(0, heads), :]
        dec_ref[...] = jnp.broadcast_to(
            first[None], (dec_ref.shape[0] // heads, heads, n)
        ).reshape(dec_ref.shape)

    def pick(p, carry):
        t = src_ref[p] - step * rows
        dec_ref[pl.ds(pl.multiple_of(p * heads, heads), heads), :] = y_ref[
            pl.ds(pl.multiple_of(t * heads, heads), heads), :
        ]
        return carry

    jax.lax.fori_loop(bounds_ref[step], bounds_ref[step + 1], pick, 0)

    @pl.when(step == steps - 1)
    def _():
        pl.when(step >= 1)(lambda: retire(1 - slot, step - 1))
        retire(slot, step)

        def wait(_, carry):
            # Every block's copies are the same size.
            remote(slot, step, 1).wait_recv()
            return carry

        jax.lax.fori_loop(0, steps * (replicas - 1), wait, 0)


def q_exchange(
    q: jax.Array,
    rank: jax.Array,
    src_row: jax.Array,
    num_decode: jax.Array,
    *,
    axis: str,
    replicas: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Inside a ``shard_map`` over `axis` (TPU_MINIMAX_M3_HP_Q_EXCHANGE):
    from this rank's (``rank``, ``int32[1]``) unrotated token-major queries
    ``q [T, Hl, 128]``, ``(rows, dec)``:

    - ``rows [T / R, R * Hl, D]``: `msa_fp4.rotate_queries` of every
      replica's heads of this replica's 8-row runs, as
      `_attend_row_split`'s query all-to-all delivers them;
    - ``dec [P, Hl, D]``: this rank's rotated heads of rows ``src_row`` (the
      `decode_row_plan` rows: its live ones, ``p < num_decode``, ascending),
      as ``rotate_queries(q)[src_row]``.

    One pass over ``q`` in its own [T, Hl * D] layout, in place of the
    rotation's relayout, the rotation, the send relayout, the all-to-all,
    the receive relayout and the decode rows' row gather."""
    num_tokens, heads, n = q.shape
    if not q_exchange_applies(q.shape, q.dtype, replicas):
        raise ValueError(f"q_exchange: {q.shape} {q.dtype}, {replicas} replicas")
    block, run = _Q_EXCHANGE_BLOCK, Q_EXCHANGE_RUN
    steps, per_block = num_tokens // block, block // (replicas * run)
    num_rows = src_row.shape[0]
    live = jnp.arange(num_rows, dtype=jnp.int32) < num_decode
    starts = jnp.arange(steps + 1, dtype=jnp.int32) * block
    # Decode rows of each block (live rows ascend in src_row).
    bounds = jnp.sum(
        live[None, :] & (src_row[None, :] < starts[:, None]), axis=1, dtype=jnp.int32
    )
    h = jnp.asarray(msa_fp4.hadamard(n), jnp.bfloat16)
    rows, dec = pl.pallas_call(
        functools.partial(_q_exchange_kernel, axis=axis, dcp=jax.lax.axis_size(axis)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(steps,),
            in_specs=[
                pl.BlockSpec((block, heads * n), lambda i, *_: (i, 0)),
                pl.BlockSpec((n, n), lambda i, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec((num_rows * heads, n), lambda i, *_: (0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, per_block, replicas, run, heads, n), q.dtype),
                pltpu.VMEM((block * heads, n), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(
                (num_tokens // (replicas * run), run, replicas, heads, n), q.dtype
            ),
            jax.ShapeDtypeStruct((num_rows * heads, n), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=_Q_EXCHANGE_COLLECTIVE_ID,
            vmem_limit_bytes=40 << 20,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_msa_dcp_q_exchange",
    )(
        jnp.reshape(rank, (1,)).astype(jnp.int32),
        src_row.astype(jnp.int32),
        bounds,
        q.reshape(num_tokens, heads * n),
        h,
    )
    return (
        rows.reshape(num_tokens // replicas, replicas * heads, n),
        dec.astype(q.dtype).reshape(num_rows, heads, n),
    )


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
    layer=None,
    scale_share=1,
    q_rows=None,
    landed=False,
):
    """Head-major ``[Hl, T, D]`` attention (rotated basis) of the rows of the
    requests in ``hp_req`` over their pages of this rank's KV head; other
    rows are zero. ``tokens`` is `msa.token_positions` of the step.

    `q_rows` (`q_exchange`): the first round's row split call takes these
    exchanged rotated queries, and ``q`` is the unrotated queries, rotated
    only for further rounds (under their cond).

    `landed`: the first round's row split call returns its outputs as the
    all-to-all lands them (`to_landed`), and so does this function; further
    rounds relay them out and back inside their cond.

    `indexer` (``(fn, args)``, with ``candidates`` None): the candidates are
    ``fn(*args)``, computed here after the first round's page copies have
    started (the asynchronous exchange) and before they are retired.

    `between` (``(q, candidates) -> x``, with `exchange_async()`): work the
    first round's page copies overlap (they start before it and are retired
    after it and the selection); returns ``(out, x)`` then.

    Requests are attended in rounds of at most ``pages_per_seq`` logical
    blocks (one max-length request): each round exchanges the live pages
    of one page buffer and attends the round's rows in windows of one
    kernel call. `layer` / `scale_share`: stacked caches (`exchange_head_pages`);
    only the page exchange reads them."""
    num_tokens, num_q_heads, head_dim = q.shape
    block_size = msa.page_size(_view(kv_cache, layer))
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

    def attend_round(
        plan, acc, merge, selected, future=None, deps=(), part=part, round_q=None,
        q_rows=None, landed=False,
    ):
        # The queries at call time (after any barrier that rebinds them), or
        # the further rounds' own rotated ones.
        rq = q if round_q is None else round_q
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
            layer=layer,
            scale_share=scale_share,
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
            max_ctx = hp_pairs_max_ctx()
            attend = functools.partial(
                pairs_or_tiles,
                attend,
                sm_scale=sm_scale,
                scale_cache=sc,
                interpret=interpret,
                tiles=(
                    jnp.max(jnp.where(in_round, seq_lens, 0)) > max_ctx
                    if max_ctx
                    else None
                ),
                identity_table=True,  # the round's arange page_table
            )
        split = replicas > 1 and hp_row_split()

        def call(q, keys, local, limit, q_rows=None, landed=False):
            if q_rows is not None or landed or (
                split and q.shape[0] % (replicas * block_q) == 0
            ):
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
                    q_rows=q_rows,
                    landed=landed,
                )
            return attend(q, kv, keys, local, limit, page_table)[0]

        if not merge:
            # One call over every row: the kernel chunks the rows and writes
            # its output in place; rows outside the round see no page and
            # come back zero (cheap empty tiles).
            return call(rq, keys, local, limit, q_rows, landed)
        if q_rows is not None or landed:
            raise ValueError("exchanged queries serve the first round only")

        def window_body(i, acc):
            start = jnp.minimum(lo + i * window, num_tokens - window)

            def sl(x):
                return jax.lax.dynamic_slice_in_dim(x, start, window, 0)

            out = call(sl(rq), sl(keys), sl(local), sl(limit))
            old = jax.lax.dynamic_slice_in_dim(acc, start, window, 1)
            out = jnp.where(sl(mine)[None, :, None], out, old)  # earlier rounds
            return jax.lax.dynamic_update_slice_in_dim(acc, out, start, 1)

        return jax.lax.fori_loop(0, -(-(hi - lo) // window), window_body, acc)

    def more_rounds_from(first, acc, selected):
        # Further rounds sit under a cond: a while loop that reads the cache
        # makes XLA copy the whole cache ahead of it (0.45 ms per layer at
        # c64).
        def more_rounds(state):
            # Exchanged queries: these rounds rotate their own (rare path).
            q_rot = None if q_rows is None else msa_fp4.rotate_queries(q)

            def body(s):
                plan = plan_round(s[0])
                return plan[4], attend_round(
                    plan, s[1], merge=True, selected=selected, round_q=q_rot
                )

            first, acc = state
            if landed:
                acc = from_landed(acc)
            first, acc = jax.lax.while_loop(
                lambda s: s[0] < max_num_seqs, body, (first, acc)
            )
            return first, to_landed(acc, replicas) if landed else acc

        _, acc = jax.lax.cond(
            first < max_num_seqs, more_rounds, lambda s: s, (first, acc)
        )
        return acc

    first = jnp.min(jnp.where(hp_req, seq_idx, max_num_seqs))
    rungs = [] if exchange_async() or indexer is not None else hp_round_ladder(
        block_size, dcp, replicas, part * replicas
    )
    if rungs and (q_rows is not None or landed):
        raise ValueError("exchanged queries take no round ladder")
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
            max_blocks=width * dcp,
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
            **_stk(layer, scale_share),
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
            **_stk(layer, scale_share),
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
        max_blocks=width * dcp,
    )
    acc = attend_round(
        plan,
        None,
        merge=False,
        selected=selected,
        future=future,
        deps=() if future is None or extra is None else (extra,),
        q_rows=q_rows,
        landed=landed,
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
    layer: jax.Array | int | None = None,
    scale_share: int = 1,
    q_raw: bool = False,
    lane: jax.Array | None = None,
    lanes: int = 1,
    lane_axis: str | None = None,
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
    page exchange.

    `layer` (int or traced int32): the caches are ``[L, ...]`` layer stacks
    read at row `layer`, the scale pages ``[L / scale_share, ...]`` at
    ``layer // scale_share`` (`msa_dcp.msa_write_dcp`).

    `q_raw` (TPU_MINIMAX_M3_HP_Q_EXCHANGE): ``q`` is unrotated; a
    head-parallel step `q_exchange` tiles rotates and exchanges it in one
    call, any other step rotates it first (`msa_fp4.rotate_queries`).

    `lanes` > 1 (`stage_takes_lane_parts`): ``candidates [T, lanes * G * 2 *
    topk]`` are this rank's part of the split index scoring for every lane's
    heads, unexchanged; the DCP-4 stage exchanges them over the lanes
    (`lane_axis`, this rank's `lane`) and merges them in its call."""
    num_tokens = q.shape[0]
    # The rank is an input: torch_tpu's SPMD partitioner refuses the
    # partition-id that `lax.axis_index` lowers to.
    rank = msa_dcp.rank_array(rank)[0]
    common = dict(
        axis=axis, rank=rank, dcp=dcp, sm_scale=sm_scale, topk=topk, interpret=interpret,
        **_stk(layer, scale_share),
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
    exchange_q = (
        q_raw
        and not small
        and hp_q_exchange()
        and q_exchange_applies(q.shape, q.dtype, kv_head_replicas)
    )
    if q_raw:
        msa_fp4.k29_route(
            "qx", exchange_q, q.shape,
            "" if exchange_q else "not a head-parallel row split step q_exchange tiles",
        )  # fmt: skip
        if not exchange_q:
            q = msa_fp4.rotate_queries(q)
    fold = small and heads_fold_applies(
        num_tokens, max_num_seqs, decode_rows, head_parallel_min_tokens
    )
    # The stage reads per-layer caches only (no `layer` row of a stack).
    stage = small and not fold and not q_gathered and layer is None
    stage_limit = _stage_max_tokens() if stage else 0
    if stage_limit:
        from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage

        if dcp4_stage.eligible(
            num_tokens,
            stage_limit,
            dcp=dcp,
            scale_cache=scale_cache,
            num_kv=candidates.shape[1] // (2 * topk * lanes),
            num_heads=q.shape[1],
        ):
            from vllm_torchtpu import envs

            xla_q_min = envs.TPU_MINIMAX_M3_DCP4_STAGE_XLA_Q_MIN_TOKENS
            xla_q = 0 < xla_q_min <= num_tokens
            if xla_q:
                # This rank's rotated heads, gathered as `_dcp_attend` does,
                # head-major: the stage's layout, so the gather's output is
                # its operand as it is.
                q = jax.lax.all_gather(q.transpose(1, 0, 2), axis, axis=0, tiled=True)
            msa_attention_lse._proof(
                f"DCP4_STAGE_MAX_TOKENS@T{num_tokens}{'+xla_q' if xla_q else ''}",
                "MSA DCP-4 decode gathers + attention + merge in one call "
                "(mkb.dcp4_stage)",
            )
            return dcp4_stage.attend_merged(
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
                interpret=interpret,
                q_gathered=xla_q,
                q_head_major=xla_q,
                lane=lane,
                lanes=lanes,
                lane_axis=lane_axis,
            )
    if lanes > 1:
        raise ValueError(
            f"lane parts of a {num_tokens}-token step the DCP-4 stage does not take"
        )
    if (
        small
        and not fold
        and dcp == msa_dcp_fused4.DCP
        and msa_dcp_fused4.eligible(num_tokens, _fused4_max_tokens(), dcp=dcp)
    ):
        if layer is not None and "layer" not in inspect.signature(
            msa_dcp_fused4.fused_attend_and_merge
        ).parameters:
            raise NotImplementedError(
                "msa_dcp_fused4.fused_attend_and_merge reads no stacked caches yet"
            )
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
            **_stk(layer, scale_share),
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
    q_rows = q_dec_rot = None
    if exchange_q:
        q_rows, q_dec_rot = q_exchange(
            q, rank, src_row, cu_d[-1], axis=axis, replicas=kv_head_replicas,
            interpret=interpret,
        )  # fmt: skip

    buckets = hp_decode_buckets(rows)

    def decode_rows_attend(q, candidates, q_dec=q_dec):
        if q_dec_rot is not None:
            q = q_dec_rot  # the decode rows' rotated heads, src_row order

        def attend(n):
            # The compacted decode rows are the first cu_d[-1] of `rows`: the
            # first `n` hold them all when cu_d[-1] <= n.
            def fn(q, candidates, q_dec):
                if q_dec is not None:
                    rows_q = q_dec[:n]
                elif q_dec_rot is not None:
                    rows_q = q[:n]
                else:
                    rows_q = q[src_row[:n]]
                out = _dcp_attend(
                    rows_q,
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
        # TPU_MINIMAX_M3_DCP_HP_DECODE_BUCKETS: the smallest bucket that
        # holds the step's decode rows (a lax.switch in the same program).
        index = sum((cu_d[-1] > b).astype(jnp.int32) for b in buckets)
        return jax.lax.switch(
            index, [attend(n) for n in (*buckets, rows)], q, candidates, q_dec
        )

    # TPU_MINIMAX_M3_HP_OUT_LANDED: the row split's outputs stay as their
    # all-to-all lands them, unrotated (and the decode rows merged) by one
    # kernel reading that layout.
    landed = (
        hp_out_landed()
        and (exchange_async() or indexer is not None)  # the branch that takes it
        and kv_head_replicas > 1
        and num_tokens % (kv_head_replicas * 8) == 0
        and row_split_run(
            hp_prefill_kernel_kwargs()["block_q"], num_tokens, kv_head_replicas
        ) == 8
        and msa_fp4.landed_rows_ok(
            (kv_head_replicas, q.shape[1], num_tokens // (kv_head_replicas * 8), 8,
             q.shape[2]),
            q.dtype,
            rows,
        )
    )  # fmt: skip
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
            q_rows=q_rows,
            landed=landed,
            **common,
        )
    else:
        if q_rows is not None or landed:
            raise ValueError(
                "exchanged queries and landed outputs need the asynchronous exchange"
            )
        dcp_out = decode_rows_attend(q, candidates)
        hp_out = _head_parallel_attend(
            *hp_args, kv_head_replicas=kv_head_replicas, **common
        )
    if landed:
        out = msa_fp4.unrotate_landed_rows(
            hp_out, dcp_out.reshape(rows, -1), cu_d[-1], src_row
        )
        return out.reshape(num_tokens, q.shape[1], q.shape[2])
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
    under the indexer. A `layer` / `scale_share` in `kwargs` (stacked
    caches) reaches the indexer too."""
    stk = _stk(kwargs.get("layer"), kwargs.get("scale_share", 1))

    def fn(index_q, index_cache):
        return msa_dcp.candidates_dcp(
            index_q,
            index_cache,
            seq_lens,
            block_tables,
            cu_q_lens,
            distribution,
            block_size=msa.page_size(_view(kv_cache, kwargs.get("layer"))),
            topk=kwargs["topk"],
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=msa_dcp.rank_array(rank)[0],
            dcp=kwargs["dcp"],
            scale_cache=scale_cache,
            interpret=kwargs.get("interpret", False),
            decode_rows=kwargs["decode_rows"],
            **stk,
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
