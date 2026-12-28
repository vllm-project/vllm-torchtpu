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
import re

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import cost_hint
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_attention,
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused4,
    msa_dcp_gather,
    msa_dcp_merge_rh,
    msa_dcp_send_merge,
    msa_exchange_sc,
    msa_fp4,
    msa_prefill_pairs,
    sp_quant_rows,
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

# dcp_early_q_gather=1: on steps that take the DCP attention
# for every row (`uses_dcp_attention`), the caller gathers the group's query
# heads unrotated before the scoring op (`attend_and_merge(q_gathered=True)`)
# instead of this program gathering the rotated heads after it, so the
# gather (~7 MB per rank at c64 decode, DCP 8) can overlap the indexer and
# the KV write. The rotation is per row and per head, so rotating after the
# gather gives the same queries.
EARLY_Q_GATHER_SLOT = "dcp_early_q_gather"


def early_q_gather_enabled() -> bool:
    return model_plan.value(EARLY_Q_GATHER_SLOT) == "1"


if early_q_gather_enabled():
    init_logger(__name__).info(
        "%s=1: MSA DCP query heads gathered ahead of the scoring op.",
        EARLY_Q_GATHER_SLOT,
    )


HP_PREFILL_CONFIG_SLOT = "dcp_hp_prefill_config"
_hp_config_logged = False


def hp_prefill_kernel_kwargs() -> dict:
    """Kernel config of the head-parallel prefill attention from
    dcp_hp_prefill_config ("<block_q>:<pages per step>:
    <widths w/w/...>:<page cache slots>[:<page cache tile pages>]"); empty ->
    `_BLOCK_Q` / `_PAGES_PER_STEP` and the kernel's widths, no page cache.
    The optional fifth field gives the head-parallel calls their own page
    cache tile limit, so the global
    msa_prefill_page_cache_tile_pages can be tuned for the
    other prefill calls (c64 DCP 4: steps below 2048 tokens prefer 64, the
    head-parallel calls 192)."""
    global _hp_config_logged

    spec = model_plan.value("dcp_hp_prefill_config")
    if not spec:
        return dict(block_q=_BLOCK_Q, pages_per_step=_PAGES_PER_STEP)
    parts = spec.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(
            f"{HP_PREFILL_CONFIG_SLOT}={spec!r}: want bq:pps:widths:slots[:tile_pages]"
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
            HP_PREFILL_CONFIG_SLOT,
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
    """dcp_heads_fold_max_tokens (read when a program is traced)."""

    return model_plan.value("dcp_heads_fold_max_tokens")


def heads_fold_applies(
    num_tokens: int,
    max_num_seqs: int,
    decode_rows: int,
    head_parallel_min_tokens: int | None = None,
) -> bool:
    """Whether `attend_and_merge` returns the group's unmerged partials
    ``[T, dcp * Hl, D]`` (dcp_heads_fold_max_tokens) for a step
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
    rh_table: np.ndarray | None = None,
) -> jax.Array:
    """`ops.msa.merge_head_partials` inside the SPMD program: head-major
    partials ``out [H, T, D]``, ``lse [H, T]`` -> this rank's heads,
    unrotated, ``[T, H / dcp, D]``. `a2a`: merge by `_merge_partials_a2a`
    whatever the row count. `fold` (dcp_heads_fold_max_tokens):
    no merge collective: every head's weighted partial of this rank,
    unrotated, ``[T, H, D]`` (summed over the ranks after o_proj).
    `rh_table` (`merge_rh_table`, with this ``rank``): steps that
    `merge_rh_wire` takes merge by `msa_dcp_merge_rh`."""
    wire = None if (fold or a2a or rh_table is None) else merge_rh_wire(out)
    if wire is not None:
        return msa_dcp_merge_rh.merge(
            out, lse, rank, rh_table, axis, wire=wire, interpret=interpret,
            estimate=bool(model_plan.value("dcp_heads_merge_rh_cost_estimate")),
        )
    if not fold and (a2a or out.shape[1] <= _merge_a2a_max_tokens()):
        return _merge_partials_a2a(out, lse, axis, interpret=interpret)
    if not fold and lse_free_merge_applies(out):
        return _merge_partials_lse_free(
            out, lse, axis, rs_out_precision=rs_out_precision, interpret=interpret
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
    merged = jax.lax.psum_scatter(weighted, axis, scatter_dimension=0, tiled=True)
    return msa_fp4.unrotate_output(merged.astype(out.dtype)).transpose(1, 0, 2)


# K25 (decode_glue_k25 "merge"): `weight_partials` on decode
# buckets of 64..1024 rows (at 32 rows it ties XLA's fusion, 1.05 us), all
# heads in one grid step up to 32 heads (K25 mb2: 1.76 us at T=128 vs 2.46 at
# 8 heads per step).
_WEIGHT_BLOCK_H = 32
_WEIGHT_MIN_TOKENS = 64
_WEIGHT_MAX_TOKENS = 1024
# Bytes of one x / o block (the pipeline double-buffers both): wide decode
# steps of 1024 rows at 32 heads (8 MiB a block) ran out of scoped VMEM. Up to
# 256 rows (bf16) the blocks keep 32 heads.
_WEIGHT_BLOCK_BYTES = 2 << 20


def _weight_block_heads(num_heads: int, num_tokens: int, head_dim: int, itemsize: int, block: int) -> int:
    """Heads per grid step: at most `block`, a multiple of 8 dividing
    `num_heads` (or all of them), with the block within `_WEIGHT_BLOCK_BYTES`."""
    block_h = min(num_heads, block)
    while (
        block_h > 8
        and (block_h * num_tokens * head_dim * itemsize > _WEIGHT_BLOCK_BYTES or num_heads % block_h)
    ):
        block_h -= 8
    return block_h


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
    itemsize = max(jnp.dtype(out.dtype).itemsize, jnp.dtype(out_dtype).itemsize)
    block_h = _weight_block_heads(num_heads, num_tokens, head_dim, itemsize, block)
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


# Lse-free merge: with every score bounded, |s| <= B (`msa_attention_lse.
# SCORE_BOUND`, max-free), a rank's lse is in [-B, B + log(keys)] (at most
# 17 pages of 128 keys: +7.7), so ``e_r = exp(lse_r - _LSE_SHIFT)`` and
# ``e_r * o_r`` (|v| <= ~50: +3.9) stay normal floats for B up to
# `_LSE_FREE_MAX_BOUND` (e^-85 .. e^86.6 of f32 / bf16's e^-87.3 .. e^88.7).
# The ranks then share one scale with no exchange: the merge is
# ``sum_r e_r o_r / sum_r e_r``, one reduce-scatter of both, and the LSE
# all-gather (and the logsumexp over it) goes.
_LSE_SHIFT = 5.0
_LSE_FREE_MAX_BOUND = 80.0
# `scale_partials` blocks of 32 heads up to 512 bf16 rows (decode), else 8:
# 2 x 2 x [Bh, T, D] bf16 buffers within the scoped VMEM.
_SCALE_WIDE_MAX_TOKENS = 512
# The lse-free merge takes decode-sized steps only (the decode leg's batches,
# where it was measured); larger (prefill) steps keep the gather merge.
_SCALE_MAX_TOKENS = 512


LSE_FREE_MERGE_SLOT = "dcp_lse_free_merge"


def lse_free_merge_applies(out: jax.Array) -> bool:
    """Whether `merge_partials` merges head-major partials `out` by
    `_merge_partials_lse_free` (dcp_lse_free_merge; read when a program is
    traced, after the model's score bound is known)."""
    bound = msa_attention_lse.SCORE_BOUND
    num_heads, num_tokens, head_dim = out.shape
    return (
        bool(model_plan.value(LSE_FREE_MERGE_SLOT))
        and bound is not None
        and bound <= _LSE_FREE_MAX_BOUND
        and num_tokens % 16 == 0
        and num_tokens <= _SCALE_MAX_TOKENS
        and head_dim % 128 == 0
        and num_heads % 8 == 0
    )


def _denominator_rows(num_tokens: int, head_dim: int, dtype) -> int:
    """Rows of ``head_dim`` lanes after each head's ``T`` partial rows that
    carry its ``e_r`` (padded to lanes; bf16: a high and a low half)."""
    padded = -(-num_tokens // head_dim) * head_dim
    return (padded // head_dim) * (1 if dtype == jnp.float32 else 2)


def _scale_partials_kernel(lse_ref, x_ref, o_ref, *, shift):
    """``lse_ref [Bh, Tp]`` f32 head-major LSEs (``Tp``: T padded to lanes
    with -inf), ``x_ref [Bh, T, D]``, ``o_ref [Bh, T + R, D]``: rows ``:T``
    the partials times ``e = exp(lse - shift)``, rows ``T:`` each head's
    ``e`` as lane rows (`_denominator_rows`)."""
    num_heads, num_tokens, head_dim = x_ref.shape
    e = jnp.exp(lse_ref[...] - shift)  # [Bh, Tp]; a rank that saw nothing: 0
    w = e.T[:num_tokens]  # [T, Bh]: an exact XLU transpose
    for h in range(num_heads):
        wh = jnp.broadcast_to(w[:, h : h + 1], x_ref.shape[1:])
        prod = x_ref[h].astype(jnp.float32) * wh
        o_ref[h, :num_tokens] = jnp.where(wh > 0, prod, 0.0).astype(o_ref.dtype)
    halves = [e.astype(o_ref.dtype)]
    if o_ref.dtype != jnp.float32:  # bf16 sums: e = hi + lo keeps 16 bits
        halves.append((e - halves[0].astype(jnp.float32)).astype(o_ref.dtype))
    row = num_tokens
    for half in halves:
        for j in range(lse_ref.shape[1] // head_dim):
            for h in range(num_heads):
                o_ref[h, row : row + 1] = half[
                    h : h + 1, j * head_dim : (j + 1) * head_dim
                ]
            row += 1


@functools.partial(jax.jit, static_argnames=("out_dtype", "interpret"))
def scale_partials(
    out: jax.Array, lse: jax.Array, *, out_dtype, interpret: bool = False
) -> jax.Array:
    """`_merge_partials_lse_free`'s reduce-scatter operand for head-major
    partials ``out [H, T, D]`` and ``lse [H, T]``: ``[H, T + R, D]`` of
    `out_dtype`, the partials scaled by ``e = exp(lse - _LSE_SHIFT)`` (in
    f32, rounded once, as `weight_partials`) and then ``e`` itself."""
    num_heads, num_tokens, head_dim = out.shape
    wide = num_tokens <= _SCALE_WIDE_MAX_TOKENS and out_dtype != jnp.float32
    block = _WEIGHT_BLOCK_H if wide else 8
    block_h = min(num_heads, block)
    padded = -(-num_tokens // head_dim) * head_dim
    rows = num_tokens + _denominator_rows(num_tokens, head_dim, out_dtype)
    lse = jnp.pad(
        lse.astype(jnp.float32),
        ((0, 0), (0, padded - num_tokens)),
        constant_values=-jnp.inf,
    )
    return pl.pallas_call(
        functools.partial(_scale_partials_kernel, shift=_LSE_SHIFT),
        grid=(pl.cdiv(num_heads, block_h),),
        in_specs=[
            pl.BlockSpec((block_h, padded), lambda i: (i, 0)),
            pl.BlockSpec((block_h, num_tokens, head_dim), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((block_h, rows, head_dim), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_heads, rows, head_dim), out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="minimax_m3_msa_dcp_scale_partials",
    )(lse, out)


def _merge_partials_lse_free(
    out: jax.Array,
    lse: jax.Array,
    axis: str,
    *,
    rs_out_precision: bool,
    interpret: bool = False,
) -> jax.Array:
    """`merge_partials` with no LSE exchange (`lse_free_merge_applies`): one
    reduce-scatter of `scale_partials`, then ``sum e o / sum e`` for this
    rank's heads, unrotated, ``[T, H / dcp, D]``. A token no rank attended
    (every ``e`` 0) gets 0, as the weights' NaN -> 0 of the gather path."""
    num_heads, num_tokens, head_dim = out.shape
    dtype = out.dtype if rs_out_precision else jnp.float32
    operand = scale_partials(out, lse, out_dtype=dtype, interpret=interpret)
    merged = jax.lax.psum_scatter(operand, axis, scatter_dimension=0, tiled=True)
    local = merged.shape[0]
    padded = -(-num_tokens // head_dim) * head_dim
    den = merged[:, num_tokens:].astype(jnp.float32).reshape(local, -1)
    den = den[:, :padded] + (den[:, padded:] if dtype != jnp.float32 else 0.0)
    den = den[:, :num_tokens, None]
    num = merged[:, :num_tokens].astype(jnp.float32)
    o = jnp.where(den > 0, num / jnp.where(den > 0, den, 1.0), 0.0)
    return msa_fp4.unrotate_output(o.astype(out.dtype)).transpose(1, 0, 2)


def merge_rh_table(devices, dcp: int) -> np.ndarray | None:
    """`msa_dcp_merge_rh.layout_table` of the DCP mesh's devices (mesh order)
    when dcp_heads_merge_rh_max_tokens is set and the group is
    the 8 cores of a 2x2x1, else None (read when the op is built)."""
    if model_plan.value("dcp_heads_merge_rh_max_tokens") <= 0:
        return None
    if dcp != msa_dcp_merge_rh.DCP or not msa_dcp_merge_rh.layout_ok(devices):
        return None
    return msa_dcp_merge_rh.layout_table(devices)


def merge_rh_wire(out: jax.Array) -> str | None:
    """The `msa_dcp_merge_rh` wire of head-major partials `out` [H, T, D]
    (dcp_heads_merge_rh_max_tokens / _i8_min_tokens), or None
    when that merge does not take the step."""
    num_heads, num_tokens, head_dim = out.shape
    if not 0 < num_tokens <= model_plan.value("dcp_heads_merge_rh_max_tokens"):
        return None
    i8_min = model_plan.value("dcp_heads_merge_rh_i8_min_tokens")
    dcp = msa_dcp_merge_rh.DCP
    if 0 < i8_min <= num_tokens and msa_dcp_merge_rh.supported(
        num_heads, num_tokens, head_dim, dcp, "i8"
    ):
        return "i8"
    if msa_dcp_merge_rh.supported(num_heads, num_tokens, head_dim, dcp, "bf16"):
        return "bf16"
    return None


_merge_a2a_logged = False


def _merge_a2a_max_tokens() -> int:
    """`dcp_heads_merge_a2a_max_tokens` (0 = off)."""
    global _merge_a2a_logged

    limit = model_plan.value("dcp_heads_merge_a2a_max_tokens")
    if limit and not _merge_a2a_logged:
        _merge_a2a_logged = True
        init_logger(__name__).warning(
            "dcp_heads_merge_a2a_max_tokens=%d: MSA DCP partials "
            "of steps up to that many rows merged by all-to-all + f32 kernel.",
            limit,
        )
    return limit


_fused4_logged = False


def _fused4_max_tokens() -> int:
    """`dcp4_fused_decode_max_tokens` (0 = off)."""
    global _fused4_logged

    limit = model_plan.value("dcp4_fused_decode_max_tokens")
    if limit and not _fused4_logged:
        _fused4_logged = True
        init_logger(__name__).warning(
            "%s=%d: MSA DCP-4 decode-only steps of up to %d rows run the "
            "attention as one fused Pallas call (`msa_dcp_fused4`; bitwise "
            "equal to the all-to-all merge).",
            msa_dcp_fused4.FUSED_SLOT,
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


# dcp_fused_comms (B4): the token intervals whose DCP-attention steps run at
# most two DCP collective calls a layer.
FUSED_COMMS_SLOT = "dcp_fused_comms"
_fused_comms_logged = False


def fused_comms_spans(spec: str) -> list[tuple[int, int]]:
    """The ``[(lo, hi), ...]`` token intervals of a
    dcp_fused_comms spec (``"1-512"``, comma-separated; ``""`` / ``"none"``
    = none)."""
    if spec.strip().lower() == "none":
        return []
    spans = _token_intervals(FUSED_COMMS_SLOT, spec)
    if any(lo < 1 for lo, _ in spans):
        raise ValueError(f"{FUSED_COMMS_SLOT}={spec!r}: want 1 <= lo <= hi")
    return spans


def _fused_comms_spec() -> str:
    global _fused_comms_logged
    spec = model_plan.value(FUSED_COMMS_SLOT)
    # Dynamo cannot trace logging; the first call may come from inside a
    # traced forward, so log only outside tracing.
    import torch

    if (
        fused_comms_spans(spec)
        and not _fused_comms_logged
        and not torch.compiler.is_compiling()
    ):
        _fused_comms_logged = True
        init_logger(__name__).warning(
            "%s=%s: MSA DCP decode steps in those token intervals gather their "
            "query heads with the K/V rows and exchange the head merge's bf16 "
            "partials inside the attention call (all-to-all merge bits).",
            FUSED_COMMS_SLOT,
            spec,
        )
    return spec


def fused_comms_enabled() -> bool:
    """dcp_fused_comms names any interval (read when the ops
    are built)."""
    return bool(fused_comms_spans(_fused_comms_spec()))


def fused_comms(num_tokens: int) -> bool:
    """Whether a DCP-attention step of `num_tokens` rows is in a
    dcp_fused_comms interval (read when a program is traced):
    its query heads ride the K/V rows' Pallas gather (`ops.msa`), and its
    head merge's exchange runs inside the attention call
    (`fused_merge_applies`)."""
    spans = fused_comms_spans(_fused_comms_spec())
    return any(max(1, lo) <= num_tokens <= hi for lo, hi in spans)


def fused_merge_applies(
    num_tokens: int, num_kv_heads: int, dcp: int, num_q_heads: int, scale_cache
) -> bool:
    """Whether a DCP-attention step merges its head partials inside the
    attention call (dcp_fused_comms): a 4-bit decode step that runs as one
    call over every KV head (`msa_attention_lse.one_call_decode`), its KV
    heads' replicas tiling the group and its query heads."""
    replicas = dcp // num_kv_heads if num_kv_heads and dcp % num_kv_heads == 0 else 0
    return (
        fused_comms(num_tokens)
        and scale_cache is not None
        and replicas > 0
        and num_q_heads % dcp == 0
        and (num_q_heads // num_kv_heads) % replicas == 0
        and num_tokens <= msa_dcp.DCP_SMALL_BATCH_TOKENS
        and msa_attention_lse.one_call_decode(
            num_tokens, num_kv_heads, msa_attention.SMALL_BATCH_BLOCK_Q
        )
    )


def _whole_set_rows(
    num_tokens: int, num_q_heads: int, num_kv_heads: int, head_dim: int, dcp: int
) -> int:
    """The rows a sending decode call of `num_tokens` tokens runs
    (`msa_attention_lse.decode_whole_set_tokens`), or `num_tokens` when the
    padded count would take another branch of a choice keyed on the row
    count that changes the real rows' bits (send-merge pairs, fp8 queries,
    lean sets and widths, the decode pages per group)."""
    rows = msa_attention_lse.decode_whole_set_tokens(num_tokens)
    if rows == num_tokens:
        return num_tokens

    def choices(n):
        return (
            msa_dcp_send_merge.applies(n, num_q_heads, num_kv_heads, head_dim, dcp),
            msa_dcp_send_merge.pairs_apply(n),
            msa_dcp_send_merge.tight_vmem_applies(n),
            msa_attention_lse.decode_qk8(n),
            msa_attention_lse.decode_lean(n),
            msa_attention_lse.decode_wide_widths(n),
            n >= msa_dcp._DECODE_OPT_MIN_TOKENS,
        )

    return rows if choices(rows) == choices(num_tokens) else num_tokens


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
    q_rotated=False,
    rh_table=None,
    pallas_gather=False,
    pallas_q_gather=False,
    cand_exchange=False,
    fused_merge=False,
):
    """The DCP attention of rows ``q [R, Hl, D]`` (this rank's rotated query
    heads) with this rank's packed ``candidates [R, G * 2 * topk]``.
    `q_gathered`: ``q`` is already the group's heads ``[R, dcp * Hl, D]``,
    unrotated unless `q_rotated`. `pallas_gather` / `pallas_q_gather`: the
    candidates / query heads take `msa_dcp_gather` instead of XLA's
    all-gather (the same values). Steps that `q_gather_fp8` gather the query
    heads cast to e4m3, the cast the attention's fp8 QK dot applies anyway.
    `cand_exchange`: steps that `cand_exchange_applies` merge their candidates
    by `exchange_selection` (the same selection). `fused_merge`: steps that
    `fused_merge_applies` exchange the head partials inside the attention
    call and merge them as `_merge_partials_a2a` (the same bits), with no
    merge collective, ahead of the other merges (`merge_rh_wire` included).
    `cand_q_one_gather`: with both Pallas gathers and no candidate exchange,
    the candidates and query heads cross in one call (the same values)."""
    if not q_gathered and q_gather_fp8(q.shape[0]):
        q = q.astype(jnp.float8_e4m3fn)
    exchange = cand_exchange and cand_exchange_applies(
        candidates, block_tables, seq_lens, topk=topk, dcp=dcp
    )
    num_tokens, head_dim = q.shape[0], q.shape[2]
    num_q_heads = q.shape[1] if q_gathered else dcp * q.shape[1]
    num_kv_heads = candidates.shape[1] // (2 * topk)
    merge_to = None
    if (
        fused_merge
        and not fold
        and not merge_a2a
        and fused_merge_applies(num_tokens, num_kv_heads, dcp, num_q_heads, scale_cache)
    ):
        merge_to = (axis, dcp // num_kv_heads)
    # dcp_send_merge: the attention call sends the head blocks itself; not
    # with the fused merge (dcp_fused_comms), which takes the step first.
    send = (
        merge_to is None
        and not fold
        and not merge_a2a
        and scale_cache is not None
        and msa_dcp_send_merge.applies(
            num_tokens, num_q_heads, num_kv_heads, head_dim, dcp
        )
    )
    # Sending calls of merged selections run whole tile sets a KV head; the
    # padded rows hold no token and are dropped after the merge. The query
    # rows are padded ahead of their gather, which then lands them padded.
    rows = num_tokens
    if send and exchange:
        rows = _whole_set_rows(num_tokens, num_q_heads, num_kv_heads, head_dim, dcp)
        if rows != num_tokens:
            q = jnp.pad(q, ((0, rows - num_tokens), (0, 0), (0, 0)))
    cand_all = None
    if q_gathered:
        q_all = msa_fp4.rotate_queries_unless(q, q_rotated)
    elif pallas_q_gather and pallas_gather and not exchange and cand_q_one_gather():
        # The candidates and the query heads behind one entry barrier: the
        # query heads are ready long before the candidates, and each one-shot
        # gather costs ~5 us fixed at these sizes (same values).
        cand_all, parts = msa_dcp_gather.all_gather_many(
            (candidates, q), rank, axis=axis, dcp=dcp, interpret=interpret
        )
        q_all = parts.transpose(1, 0, 2, 3).reshape(q.shape[0], -1, q.shape[2])
    elif pallas_q_gather:
        # [dcp, R, Hl, D] -> [R, dcp * Hl, D]
        parts = msa_dcp_gather.all_gather(
            q, rank, axis=axis, dcp=dcp, interpret=interpret
        )
        q_all = parts.transpose(1, 0, 2, 3).reshape(q.shape[0], -1, q.shape[2])
    else:
        q_all = jax.lax.all_gather(q, axis, axis=1, tiled=True)
    attend = dict(
        sm_scale=sm_scale,
        rank=rank,
        dcp=dcp,
        scale_cache=scale_cache,
        interpret=interpret,
        merge_to=merge_to,
    )
    pairs = (
        send
        and msa_dcp_send_merge.pairs_apply(q_all.shape[0])
        and msa_dcp_send_merge.pairs_ok(rh_table)
    )
    if send:
        attend["dcp_send"] = (
            msa_dcp_send_merge.spec(
                axis, dcp, pairs,
                tight_vmem=msa_dcp_send_merge.tight_vmem_applies(q_all.shape[0]),
                defer=msa_dcp_send_merge.pair_defer_applies(q_all.shape[0]),
                send_first=msa_dcp_send_merge.pair_send_first_applies(q_all.shape[0]),
                early=msa_dcp_send_merge.pair_early_applies(q_all.shape[0]),
                chunks=msa_dcp_send_merge.pair_chunks(q_all.shape[0]),
            ),
            msa_dcp_send_merge.head_order(
                rank, rh_table, q_all.shape[1], num_kv_heads, dcp
            ),
        )
    if exchange:
        keys = selected = None
        if exchange_keys_apply(num_tokens, candidates.shape[1], dcp=dcp, topk=topk):
            # The exchange call writes the attention's page keys itself.
            seq_id, _, valid = msa.token_positions(num_tokens, seq_lens, cu)
            pages_per_seq = block_tables.size // seq_lens.shape[0]
            order = (
                attend["dcp_send"][1]
                if send
                else jnp.arange(num_kv_heads, dtype=jnp.int32)
            )
            keys = exchange_keys(
                candidates,
                rank,
                jnp.where(valid, seq_id * pages_per_seq, -1),
                order,
                rows=rows,
                axis=axis,
                dcp=dcp,
                topk=topk,
                interpret=interpret,
            )
        else:
            selected = exchange_selection(
                candidates, rank, axis=axis, dcp=dcp, topk=topk, interpret=interpret
            )
            if rows != num_tokens:
                selected = jnp.pad(
                    selected,
                    ((0, rows - num_tokens), (0, 0), (0, 0)),
                    constant_values=-1,
                )
        out, lse, *sent = msa_dcp.msa_attend_selected_dcp(
            q_all, kv_cache, selected, seq_lens, block_tables, cu, keys=keys, **attend
        )
    else:
        if cand_all is not None:
            pass  # gathered with the query heads
        elif pallas_gather:
            cand_all = msa_dcp_gather.all_gather(
                candidates, rank, axis=axis, dcp=dcp, interpret=interpret
            )
        else:
            cand_all = jax.lax.all_gather(candidates, axis, axis=0)
        out, lse, *sent = msa_dcp.msa_attend_dcp(
            q_all, kv_cache, cand_all, seq_lens, block_tables, cu, topk=topk, **attend
        )
    if merge_to is not None:
        # `_merge_partials_a2a` after its all-to-alls: (out, lse) are the
        # received ``parts [dcp, Hl, T, D]`` and ``lse [dcp, T, Hl]``.
        num_tokens, local, head_dim = out.shape[2], out.shape[1], out.shape[3]
        hadamard = jnp.asarray(msa_fp4.hadamard(head_dim), jnp.bfloat16)
        merged = msa_dcp.merge_partials(out, lse, hadamard, interpret=interpret)
        return merged.reshape(num_tokens, local, head_dim)
    if send:
        return msa_dcp_send_merge.finish(
            out, lse, *sent, rank, num_kv_heads=num_kv_heads, pairs=pairs,
            interpret=interpret,
        )[:num_tokens]
    return merge_partials(
        out,
        lse,
        axis,
        rs_out_precision=rs_out_precision,
        a2a=merge_a2a,
        interpret=interpret,
        fold=fold,
        rank=rank,
        rh_table=rh_table,
    )


CAND_EXCHANGE_SLOT = "dcp_cand_exchange"


def cand_exchange_applies(
    candidates: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    *,
    topk: int,
    dcp: int,
) -> bool:
    """Whether a DCP-attention step merges its candidates by
    `exchange_selection` (dcp_cand_exchange token intervals,
    read at trace time): its tokens split over each KV head's ranks and its
    block ids fit candidate words."""
    num_tokens, width = candidates.shape
    heads = width // (2 * topk)
    replicas = dcp // heads if heads and dcp % heads == 0 else 0
    # A request's logical blocks: its pages on this rank, times the ranks.
    max_blocks = block_tables.size // seq_lens.shape[0] * dcp
    spans = _token_intervals(CAND_EXCHANGE_SLOT, model_plan.value(CAND_EXCHANGE_SLOT))
    return (
        replicas > 0
        and num_tokens % replicas == 0
        and topk % 2 == 0
        and max_blocks <= msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
        and any(lo <= num_tokens <= hi for lo, hi in spans)
    )


@functools.cache
def _exchange_merge_call(
    dcp: int,
    width: int,
    lanes: int,
    topk: int,
    axis: str,
    interpret: bool,
    num_tokens: int = 0,
    in_pick_order: bool = False,
    share_rows: int = 0,
    keys_rows: int = 0,
):
    """One call of `exchange_selection`'s collectives and merge: ``words
    [dcp, width, lanes]`` int32 (block ``d`` for rank ``d``) ->
    ``[dcp, topk, lanes]`` int32 (rank ``s``'s merged selection at ``s``).
    The words land in VMEM scratch, where the merge reads them
    (`msa_dcp.merge_words_t`, with `in_pick_order`); the merged selections
    cross as block ids two per word, as the words carry them.

    `share_rows` > 0: the call takes the packed lists ``[T, G * 2 * topk]``
    f32 instead, shares of `share_rows` tokens, and builds the words in VMEM
    (`msa_dcp.share_words_t`) while its entry barrier's signals travel.

    `keys_rows` > 0 (with `share_rows`): the call also takes the heads'
    order ``[G]`` (scalar prefetch, after the rank) and each share's token
    bases ``[replicas, lanes]`` (`exchange_keys`), and returns the decode
    attention's page keys of this rank, ``[G, keys_rows, topk]``: slot ``p``
    holds head ``order[p]``, rows past the tokens -1."""

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    half = topk // 2

    def kernel(rank_ref, *refs):
        if keys_rows:
            order_ref, in_ref, base_ref, out_ref, *refs = refs
        else:
            in_ref, out_ref, *refs = refs
        landed, mine, landed_ids, sems, local, *words = refs
        me = rank_ref[0]
        barrier = pltpu.get_barrier_semaphore()
        for d in range(dcp):
            pl.semaphore_signal(
                barrier,
                inc=1,
                device_id=device(jnp.int32(d)),
                device_id_type=pl.DeviceIdType.MESH,
            )
        if share_rows:
            (words_ref,) = words
            replicas = in_ref.shape[0] // share_rows
            for j in range(replicas):
                rows = in_ref[pl.ds(j * share_rows, share_rows), :]
                for h, w in enumerate(msa_dcp.share_words_t(rows, lanes, topk)):
                    words_ref[h * replicas + j] = w
        else:
            words_ref = in_ref
        # Every rank has entered the call: its scratch and output are live
        # until it has received every rank's copies of both stages.
        pl.semaphore_wait(barrier, dcp)

        def stage(src_of, dst_ref, send, recv, local):
            copies = []
            for step in range(1, dcp):
                dst = lax.rem(me + step, dcp)
                copy = pltpu.make_async_remote_copy(
                    src_of(dst),
                    dst_ref.at[me],
                    send.at[step],
                    recv.at[me],
                    device_id=device(dst),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                copies.append(copy)
            own_copy = pltpu.make_async_copy(src_of(me), dst_ref.at[me], local)
            own_copy.start()
            own_copy.wait()
            for step in range(1, dcp):
                src = lax.rem(me + dcp - step, dcp)
                pltpu.make_async_copy(
                    dst_ref.at[src], dst_ref.at[src], recv.at[src]
                ).wait_recv()
            return copies

        # Stage 1: every rank's words for this rank's (head, share).
        sent = stage(
            lambda d: words_ref.at[d], landed, sems.at[0], sems.at[1], local.at[0]
        )
        picks = msa_dcp.merge_words_t(landed, topk, in_pick_order)
        mine[...] = (picks[:half] & 0xFFFF) | (picks[half:] << 16)
        # Stage 2: the merged selection to every rank.
        sent += stage(
            lambda d: mine, landed_ids, sems.at[2], sems.at[3], local.at[1]
        )

        def ids(d):
            pairs = landed_ids[d]
            return jnp.concatenate(
                [
                    lax.shift_right_arithmetic(pairs << 16, 16),
                    lax.shift_right_arithmetic(pairs, 16),
                ],
                axis=0,
            )

        if keys_rows:
            heads = dcp * share_rows // in_ref.shape[0]
            replicas = dcp // heads
            tokens = replicas * share_rows
            for p in range(heads):
                head = order_ref[p]
                for j in range(replicas):
                    sel = ids(head * replicas + j)  # [topk, lanes]
                    base = base_ref[pl.ds(j, 1), :]  # [1, lanes]
                    # `msa_dcp._attend_selected`'s keys, tokens on lanes.
                    held = (sel >= 0) & (sel % dcp == me) & (base >= 0)
                    keys = jnp.where(held, base + sel // dcp, -1)
                    rows = keys.T[:share_rows]  # [share_rows, topk]
                    out_ref[p, pl.ds(j * share_rows, share_rows), :] = rows
            if keys_rows > tokens:
                out_ref[:, pl.ds(tokens, keys_rows - tokens), :] = jnp.full(
                    (heads, keys_rows - tokens, topk), -1, jnp.int32
                )
        else:
            for d in range(dcp):
                out_ref[d] = ids(d)
        for copy in sent:
            copy.wait_send()

    if keys_rows and not share_rows:
        raise ValueError("exchange keys need the lists in the call (share_rows)")
    in_specs = [pl.BlockSpec(memory_space=pltpu.VMEM if share_rows else pl.ANY)]
    out_shape = jax.ShapeDtypeStruct((dcp, topk, lanes), jnp.int32)
    if keys_rows:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.VMEM))
        out_shape = jax.ShapeDtypeStruct(
            (dcp * share_rows // num_tokens, keys_rows, topk), jnp.int32
        )
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2 if keys_rows else 1,
            in_specs=in_specs,
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
            scratch_shapes=[
                pltpu.VMEM((dcp, width, lanes), jnp.int32),
                pltpu.VMEM((half, lanes), jnp.int32),
                pltpu.VMEM((dcp, half, lanes), jnp.int32),
                pltpu.SemaphoreType.DMA((4, dcp)),
                pltpu.SemaphoreType.DMA((2,)),
            ]
            + ([pltpu.VMEM((dcp, width, lanes), jnp.int32)] if share_rows else []),
        ),
        out_shape=[out_shape],
        # Every copy started is waited for: no exit check of the semaphores.
        compiler_params=pltpu.CompilerParams(
            collective_id=msa_dcp_gather.COLLECTIVE_ID, disable_semaphore_checks=True
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        cost_estimate=cost_hint.estimate("exchange", num_tokens),
        name="minimax_m3_msa_dcp_exchange_selection",
    )


def _exchange_in_pick_order(num_tokens: int, dcp: int, topk: int) -> bool:
    """Whether the exchange merges the landed lists as pick-ordered ones
    (`msa_dcp.merge_words_t`): dcp_merge_net, which takes `candidates_dcp`'s
    lists in pick order, where `msa_dcp.msa_attend_dcp`'s merge does too
    (`msa_dcp._net_merge_applies`)."""
    return bool(model_plan.value("dcp_merge_net")) and msa_dcp._net_merge_applies(
        num_tokens, dcp, topk
    )


def exchange_selection(
    candidates: jax.Array,
    rank: jax.Array,
    *,
    axis: str,
    dcp: int,
    topk: int,
    interpret: bool = False,
) -> jax.Array:
    """`msa_dcp.merge_head_candidates` of every rank's packed ``candidates
    [T, G * 2 * topk]`` (``[T, G, topk]``, the same bits) without gathering
    every rank's lists to every rank: in one call, rank ``d = h * replicas +
    j`` gets share ``j`` of the tokens of KV head ``h`` from every rank, as
    candidate words (3/4 of the lists' bytes), merges them, and sends its
    merged selection (1/8 the lists' bytes) to every rank. An all-gather of
    the lists moves every head's to every rank: ``dcp - 1`` blocks of ``T *
    G * 2 * topk`` f32 into each rank, where this moves ``dcp - 1`` blocks of
    ``T / replicas * 1.5 * topk`` words and then of ``T / replicas * topk``
    ids. Inside a ``shard_map`` over `axis`; the `cand_exchange_applies`
    steps."""
    num_tokens, width = candidates.shape
    heads = width // (2 * topk)
    replicas = dcp // heads
    part = num_tokens // replicas
    # Tokens on whole lane tiles; the padded lanes merge to picks sliced off.
    lanes = -(-part // 128) * 128
    call = functools.partial(
        _exchange_merge_call,
        dcp,
        3 * topk // 2,
        lanes,
        topk,
        axis,
        interpret,
        num_tokens,
        _exchange_in_pick_order(num_tokens, dcp, topk),
    )
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    if exchange_keys_apply(num_tokens, width, dcp=dcp, topk=topk):
        picks = call(share_rows=part)(rank, candidates)[0]
    else:
        send = msa_dcp.send_candidate_words(
            candidates, topk, replicas, interpret, pad_lanes=True
        )
        if send is None:  # no token block of the kernel tiles a share
            lists = candidates.reshape(num_tokens, heads, 2 * topk)
            words = msa_dcp.candidate_words(lists, topk)  # [T, G, W]
            send = (
                words.reshape(replicas, part, heads, -1)
                .transpose(2, 0, 3, 1)
                .reshape(dcp, -1, part)
            )
        send = jnp.pad(send, ((0, 0), (0, 0), (0, lanes - send.shape[-1])))
        picks = call()(rank, send)[0]
    picks = picks[:, :, :part]  # rank h * replicas + j: head h, share j
    return (
        picks.reshape(heads, replicas, topk, part)
        .transpose(1, 3, 0, 2)
        .reshape(num_tokens, heads, topk)
    )


def exchange_keys_apply(num_tokens: int, width: int, *, dcp: int, topk: int) -> bool:
    """Whether the exchange call takes a `cand_exchange_applies` step's
    ``candidates [num_tokens, width]`` themselves (`exchange_keys`, and
    `exchange_selection`'s words built in the call): each share's lists
    start on a sublane tile."""
    heads = width // (2 * topk)
    return (num_tokens // (dcp // heads)) % 8 == 0


def exchange_keys(
    candidates: jax.Array,
    rank: jax.Array,
    token_base: jax.Array,
    order: jax.Array,
    *,
    rows: int,
    axis: str,
    dcp: int,
    topk: int,
    interpret: bool = False,
) -> jax.Array:
    """`exchange_selection`'s selection as the page keys
    `msa_dcp.msa_attend_selected_dcp` attends over, ``[rows, G, topk]``,
    from the same call: ``token_base [T]`` each token's first page key
    (``seq_id * pages_per_seq``, -1 for a token of no request), ``order
    [G]`` the call's KV heads (`_attend_selected`'s `dcp_send` order), rows
    past ``T`` -1. The same keys as ``_attend_selected`` builds from
    `exchange_selection`, without the gather, the relayouts and the
    elementwise pass over the selection. `exchange_keys_apply` steps."""
    num_tokens, width = candidates.shape
    heads = width // (2 * topk)
    replicas = dcp // heads
    part = num_tokens // replicas
    lanes = -(-part // 128) * 128
    call = _exchange_merge_call(
        dcp,
        3 * topk // 2,
        lanes,
        topk,
        axis,
        interpret,
        num_tokens,
        _exchange_in_pick_order(num_tokens, dcp, topk),
        share_rows=part,
        keys_rows=rows,
    )
    base = jnp.pad(
        token_base.astype(jnp.int32).reshape(replicas, part),
        ((0, 0), (0, lanes - part)),
        constant_values=-1,
    )
    rank = jnp.asarray(rank, jnp.int32).reshape(1)
    keys = call(rank, jnp.asarray(order, jnp.int32).reshape(heads), candidates, base)[0]
    return keys.transpose(1, 0, 2)  # head-major in the call, as the attention takes it


Q_GATHER_FP8_SLOT = "dcp_q_gather_fp8"


def _token_intervals(name: str, spec: str) -> list[tuple[int, int]]:
    """Comma-separated ``<lo>-<hi>`` token intervals of slot `name`."""
    spans = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        lo, _, hi = (x.strip() for x in item.partition("-"))
        if not lo.isdigit() or not hi.isdigit() or int(lo) > int(hi):
            raise ValueError(f"{name}={spec!r}: want <lo>-<hi>[,<lo>-<hi>...] tokens")
        spans.append((int(lo), int(hi)))
    return spans


def q_gather_fp8(num_tokens: int) -> bool:
    """Whether a DCP-attention step of `num_tokens` rows gathers its query
    heads as e4m3 (dcp_q_gather_fp8, read at trace time): only
    where its attention runs the QK dot on e4m3 queries anyway
    (`msa_attention_lse.decode_qk8`), so the outputs are the same bits and
    the gather moves half the bytes."""
    spans = _token_intervals(Q_GATHER_FP8_SLOT, model_plan.value(Q_GATHER_FP8_SLOT))
    # The intervals first: an empty spec (the default) asks nothing else.
    return any(lo <= num_tokens <= hi for lo, hi in spans) and (
        msa_attention_lse.decode_qk8(num_tokens)
    )


def queries_arrive_e4m3(num_tokens: int, dcp: int) -> bool:
    """Whether a DCP group of `dcp` ranks can take a step's pre-rotated query
    heads already cast to e4m3: the step gathers them as e4m3
    (`q_gather_fp8`), and the fused DCP-4 call, which writes its output in
    the queries' dtype, does not take it."""
    return q_gather_fp8(num_tokens) and not msa_dcp_fused4.eligible(
        num_tokens, _fused4_max_tokens(), dcp=dcp
    )


CAND_Q_ONE_GATHER_SLOT = "dcp_cand_q_one_gather"


def cand_q_one_gather() -> bool:
    """dcp_cand_q_one_gather (read at trace time): a DCP-attention step whose
    candidates and query heads both take `msa_dcp_gather` (and no candidate
    exchange) gathers them in one `all_gather_many` call."""
    return bool(model_plan.value(CAND_Q_ONE_GATHER_SLOT))


Q_AFTER_KV_SLOT = "dcp_q_after_kv"


def q_after_kv_enabled() -> bool:
    """dcp_q_after_kv (fixed per process)."""
    return bool(model_plan.value(Q_AFTER_KV_SLOT))


def q_after_kv(num_tokens: int) -> bool:
    """Whether a Full layer's DCP-attention step of `num_tokens` rows issues its
    e4m3 query all-gather (`q_gather_fp8`) only after its K/V all-gather has
    landed (dcp_q_after_kv)."""
    return q_after_kv_enabled() and q_gather_fp8(num_tokens)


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
    head ``h`` at ``scale_row0 + 2h`` / ``+ 1``; dcp_exchange_scales):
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


EXCHANGE_ASYNC_SLOT = "dcp_exchange_async"
# Smallest per-rank cache the asynchronous exchange is used for (see
# `_head_parallel_attend`): a 16 MB cache was prefetched and broke, 33 MB and
# 134 MB were not.
_ASYNC_MIN_CACHE_BYTES = 64 << 20
_async_logged = False


def exchange_async() -> bool:
    """dcp_exchange_async, read at trace time via `envs`."""
    global _async_logged

    on = bool(model_plan.value("dcp_exchange_async"))
    if on and not _async_logged:
        _async_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA page exchange started ahead of the "
            "decode-row attention and the selection merge, retired after them "
            "(the cache stays an operand until the wait).",
            EXCHANGE_ASYNC_SLOT,
        )
    return on


OVERLAP_INDEXER_SLOT = "hp_exchange_overlap_indexer"
_overlap_logged = False


def exchange_overlap_indexer() -> bool:
    """hp_exchange_overlap_indexer, read at trace time via
    `envs`: on a head-parallel step the attention op also runs the indexer
    (the scoring op only writes), and the page exchange is started ahead of
    the indexer and retired right before the attention."""
    global _overlap_logged

    on = bool(model_plan.value("hp_exchange_overlap_indexer"))
    if on and not _overlap_logged:
        _overlap_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA page exchange started ahead of the "
            "indexer, retired before the attention.",
            OVERLAP_INDEXER_SLOT,
        )
    return on


_exchange_scales_logged = False


def exchange_scales() -> bool:
    """dcp_exchange_scales, read at trace time via `envs`
    (the synchronous exchange only)."""
    global _exchange_scales_logged

    on = bool(model_plan.value("dcp_exchange_scales"))
    if on and not _exchange_scales_logged:
        _exchange_scales_logged = True
        init_logger(__name__).warning(
            "dcp_exchange_scales=1: the MSA DCP page exchange "
            "copies the pages' K/V scale rows by remote DMA (no scale "
            "gather / all-to-all / all-gather)."
        )
    return on


def exchange_direct(replicas: int) -> bool:

    return bool(model_plan.value("dcp_exchange_direct")) and replicas > 1


EXCHANGE_SC_SLOT = "dcp_exchange_sc"
_exchange_sc_logged = False


def _exchange_sc_spec() -> tuple[int, bool]:

    spec = str(model_plan.value("dcp_exchange_sc")).strip().lower()
    match = re.fullmatch(r"(\d*)(e?)", spec)
    if match is None:
        raise ValueError(f"{EXCHANGE_SC_SLOT}={spec!r}: expected <cores>[e]")
    return min(int(match[1] or 0), 2), bool(match[2])


def exchange_sc(replicas: int, direct: bool) -> int:
    """dcp_exchange_sc, read at trace time via `envs`: the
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
            EXCHANGE_SC_SLOT,
            cores,
            "e" if in_kernel else "",
            cores,
            ", which build the page list from the block table" if in_kernel else "",
        )
    return cores


def exchange_sc_in_kernel_pages() -> bool:
    """dcp_exchange_sc ends in "e": the SparseCore kernel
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

    in_flight = max(1, int(model_plan.value("dcp_exchange_in_flight")))
    direct = exchange_direct(replicas)
    global _exchange_logged
    if (direct or in_flight != _EXCHANGE_PAGES_IN_FLIGHT) and not _exchange_logged:
        _exchange_logged = True
        init_logger(__name__).warning(
            "MSA DCP page exchange: %d pages in flight, direct=%s "
            "(dcp_exchange_in_flight / _DIRECT).",
            in_flight,
            direct,
        )
    if future is not None and len(future) == 2:
        # dcp_exchange_sc: the SparseCore call's received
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


def selection_send_lanes(candidates, *, dcp, replicas, topk):
    """`_own_selection`'s all-to-all operand of plain lists token-minor
    (indexer_prefill_glue "lanes"): ``[dcp, 2 * topk, T /
    split]``, destination ``d = h * replicas + j`` holding head ``h``'s
    tokens of share ``j`` (every share, when the tokens do not split)."""
    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    per_head = candidates.reshape(num_tokens, heads, 2 * topk).transpose(1, 2, 0)
    send = per_head.reshape(heads, 2 * topk, split, part).transpose(0, 2, 1, 3)
    send = jnp.repeat(send, replicas // split, axis=1)
    return send.reshape(dcp, 2 * topk, part)


def _own_selection(candidates, *, dcp, replicas, topk, axis, interpret, max_blocks):
    """The selection ``[T, topk]`` of this rank's KV head, from every rank's
    packed ``candidates [T, G * 2 * topk]``. Each replica of the head merges
    the candidates of a ``1 / replicas`` share of the tokens (an all-to-all
    of that share) and the replicas all-gather the merged selections, which
    are 1/8 the candidates' bytes. `max_blocks`: a bound on the block ids
    (a max-length request's blocks). The words exchange and the pick-order
    merge need dcp_hp_cand_words."""
    candidates = msa_dcp.candidate_rows(candidates)
    cand_words = hp_cand_words()
    num_tokens = candidates.shape[0]
    heads = dcp // replicas
    split = replicas if num_tokens % replicas == 0 else 1
    part = num_tokens // split
    lists = candidates.reshape(num_tokens, heads, 2 * topk)
    if (
        cand_words
        and topk % 2 == 0
        and max_blocks <= msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
    ):
        # The lists travel as candidate words (3/4 of the bytes), slot-major
        # with the tokens on lanes, as XLA lays out the all-to-all: the
        # merge kernel reads the received blocks as they are, where
        # token-major lists took a relayout on either side of it.
        # Destination rank d = h * replicas + j gets head h's tokens of
        # share j (every share, when the tokens do not split).
        send = None
        if split == replicas:
            send = msa_dcp.send_candidate_words(candidates, topk, split, interpret)
        if send is None:
            words = msa_dcp.candidate_words(lists, topk).transpose(1, 2, 0)
            width = words.shape[1]
            send = words.reshape(heads, width, split, part).transpose(0, 2, 1, 3)
            send = jnp.repeat(send, replicas // split, axis=1)
            send = send.reshape(dcp, width, part)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, W, T / split]
        selected = msa_dcp.merge_candidate_words(own, topk, interpret)
    elif (
        msa_dcp.prefill_glue("lanes")
        and part % msa_dcp._TRANSPOSED_ROWS == 0
        and dcp * topk >= msa_dcp._KERNEL_MERGE_MIN_CANDIDATES
    ):
        # indexer_prefill_glue "lanes": the same exchange and
        # merge with the candidates token-minor (lane-dense all-to-all, no
        # relayouts around it, no transposes in the merge kernel).
        send = selection_send_lanes(candidates, dcp=dcp, replicas=replicas, topk=topk)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, 2K, T / split]
        selected = msa_dcp.merge_candidates_lanes(own, topk, interpret).T
    else:
        # Destination rank d = h * replicas + j as above.
        send = lists.transpose(1, 0, 2).reshape(heads, split, part, 2 * topk)
        send = jnp.repeat(send, replicas // split, axis=1).reshape(dcp, part, 2 * topk)
        own = jax.lax.all_to_all(send, axis, 0, 0, tiled=True)  # [dcp, T / split, 2K]
        if cand_words:
            selected = msa_dcp.merge_head_candidates(
                own, topk, interpret, in_pick_order=True
            )[:, 0]
        else:
            selected = msa_dcp.merge_head_candidates(own, topk, interpret)[:, 0]
    if split > 1:
        groups = [list(range(h * replicas, (h + 1) * replicas)) for h in range(heads)]
        selected = jax.lax.all_gather(
            selected, axis, axis_index_groups=groups, tiled=True
        )
    return selected


def _run_split_words(candidates, *, replicas, topk, axis, interpret, run, key_bits=0):
    """Every rank's candidate words ``[dcp, 3 * topk // 2, T / replicas]`` of
    this rank's KV head for the tokens its row split attends (`replica_rows`
    of runs of ``run``): the candidates all-to-all of `_own_selection`, with
    the shares dealt in runs (`key_bits`: as keys, ``[dcp, topk, T /
    replicas]``). None where the send kernel does not tile."""
    send = msa_dcp.send_candidate_words(
        msa_dcp.candidate_rows(candidates), topk, replicas, interpret, run=run,
        key_bits=key_bits,
    )  # fmt: skip
    if send is None:
        return None
    return jax.lax.all_to_all(send, axis, 0, 0, tiled=True)


def _run_split_keys(
    candidates, exact, *, key_bits, replicas, topk, axis, interpret, run,
    slot_base, slots, rank=None,
):  # fmt: skip
    """`merge_candidate_words` with slots of `_run_split_words`' exchange,
    which carries the lists as `msa_dcp.list_keys` where `exact` (a traced
    bool the same on every rank: 2/3 of the words to move and a one-max
    pick), else as candidate words: the same keys either way. Keys of
    `msa_dcp.ClassPicks` go straight from the picks to their ranks
    (`ClassPicks.send_keys`' exchange), rotated per destination: this rank
    (``rank``, the exchange's destination index) undoes its rotation after
    the merge."""

    def exchange(bits):
        def run_exchange(candidates, slot_base):
            own = rotation = None
            if bits and isinstance(candidates, msa_dcp.ClassPicks):
                if rank is None:
                    raise ValueError("keys sent from the picks need the rank")
                if candidates.sent is not None:
                    # The picks sent them (`msa_dcp.KeysTo`).
                    if candidates.sent_bits != bits:
                        raise ValueError(
                            f"picks sent {candidates.sent_bits}-bit keys, not {bits}"
                        )
                    own = candidates.sent
                else:
                    # The send kernel copies each rank's keys to it itself.
                    own = candidates.send_keys(
                        replicas, run, bits,
                        exchange=(axis, rank, _EXCHANGE_COLLECTIVE_ID),
                    )  # fmt: skip
            if own is None:
                own = _run_split_words(
                    candidates, replicas=replicas, topk=topk, axis=axis,
                    interpret=interpret, run=run, key_bits=bits,
                )  # fmt: skip
            else:
                rotation = rank * (128 // own.shape[0])
            return msa_dcp.merge_candidate_words(
                own, topk, interpret, slot_base=slot_base, slots=slots,
                key_bits=bits, rotation=rotation,
            )  # fmt: skip

        return run_exchange

    return jax.lax.cond(
        exact, exchange(key_bits), exchange(0), candidates, slot_base
    )


def _run_split_selection(own, *, dcp, replicas, topk, axis, interpret, run):
    """`_own_selection` from `_run_split_words`' ``own``: each replica merges
    its runs and the replicas all-gather them back into token order."""
    selected = msa_dcp.merge_candidate_words(own, topk, interpret)
    groups = [list(range(h * replicas, (h + 1) * replicas))
              for h in range(dcp // replicas)]  # fmt: skip
    selected = jax.lax.all_gather(selected, axis, axis_index_groups=groups)
    runs = selected.shape[1] // run
    selected = selected.reshape(replicas, runs, run, topk).transpose(1, 0, 2, 3)
    return selected.reshape(replicas * runs * run, topk)


HP_DECODE_MERGE_A2A_SLOT = "dcp_hp_decode_merge_a2a"
_hp_decode_merge_a2a_logged = False


def hp_decode_merge_a2a() -> bool:
    """dcp_hp_decode_merge_a2a, read at trace time through
    `envs`: head-parallel steps merge their decode rows' partials by
    `_merge_partials_a2a`."""
    global _hp_decode_merge_a2a_logged

    on = bool(model_plan.value("dcp_hp_decode_merge_a2a"))
    if on and not _hp_decode_merge_a2a_logged:
        _hp_decode_merge_a2a_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel steps merge the decode rows' DCP partials "
            "by all-to-all + f32 kernel.",
            HP_DECODE_MERGE_A2A_SLOT,
        )
    return on


HP_ROUND_FACTOR_SLOT = "dcp_hp_round_factor"
_round_factor_logged = False


def hp_round_factor() -> int:
    """Max-length requests' blocks per head-parallel round
    (dcp_hp_round_factor, read at trace time through `envs`)."""
    global _round_factor_logged

    factor = max(1, int(model_plan.value("dcp_hp_round_factor")))
    if factor > 1 and not _round_factor_logged:
        _round_factor_logged = True
        init_logger(__name__).warning(
            "%s=%d: head-parallel MSA prefill rounds of %d max-length "
            "requests' blocks.",
            HP_ROUND_FACTOR_SLOT,
            factor,
            factor,
        )
    return factor


HP_ROUND_LADDER_SLOT = "dcp_hp_round_ladder"
_round_ladder_logged = False


def hp_round_ladder(block_size: int, dcp: int, replicas: int, capacity: int) -> list[int]:
    """Smaller head-parallel round buffers, in logical blocks per rank
    (multiples of ``replicas``, below ``capacity``), from
    dcp_hp_round_ladder ("<tokens>/<tokens>/...": the step's
    prefill requests' summed context each rung holds; read at trace time
    through `envs`). Empty -> none."""
    global _round_ladder_logged

    spec = model_plan.value("dcp_hp_round_ladder").replace(",", "/")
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
            HP_ROUND_LADDER_SLOT,
            spec,
            rungs,
            capacity,
        )
    return rungs


HP_DECODE_BUCKETS_SLOT = "dcp_hp_decode_buckets"
_decode_buckets_logged = False


def hp_decode_buckets(rows: int) -> list[int]:
    """Smaller row counts for a head-parallel step's decode-row DCP attention
    (multiples of 8 below the static ``rows = max_num_seqs * decode_rows``),
    from dcp_hp_decode_buckets ("<rows>/<rows>/...", read at
    trace time through `envs`). Empty -> none."""
    global _decode_buckets_logged

    spec = model_plan.value("dcp_hp_decode_buckets").replace(",", "/")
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
            HP_DECODE_BUCKETS_SLOT,
            spec,
            buckets,
            rows,
        )
    return buckets


HP_ROW_SPLIT_SLOT = "dcp_hp_row_split"
_row_split_logged = False


def hp_row_split() -> bool:
    """dcp_hp_row_split, read at trace time through `envs`."""
    global _row_split_logged

    on = bool(model_plan.value("dcp_hp_row_split"))
    if on and not _row_split_logged:
        _row_split_logged = True
        init_logger(__name__).warning(
            "%s=1: head-parallel MSA prefill replicas split query tiles, "
            "each tile with all its KV head's query heads.",
            HP_ROW_SPLIT_SLOT,
        )
    return on


# Head-parallel candidate and query exchanges of the decode tree (read at
# trace time; each off keeps the earlier code path):
# - dcp_hp_cand_words: `_own_selection` moves the lists as candidate words
#   (or token-minor lists, indexer_prefill_glue "lanes") and merges them in
#   pick order;
# - dcp_hp_run_split_keys: a row split's first round merges each replica's
#   own runs of candidates (or the indexer's keys) into its keys, with no
#   selection all-gather;
# - dcp_q_send_exchange: k29_glue "qsend" queries arrive rotated and already
#   exchanged (`rotate_queries_exchange`), not in the send layout;
# - dcp_hp_landed: with k29_glue "unrot2d", a row split's outputs stay where
#   their all-to-all landed them, unrotated there (`merge_decode_rows_landed`).
HP_CAND_WORDS_SLOT = "dcp_hp_cand_words"
HP_RUN_SPLIT_KEYS_SLOT = "dcp_hp_run_split_keys"
Q_SEND_EXCHANGE_SLOT = "dcp_q_send_exchange"
HP_LANDED_SLOT = "dcp_hp_landed"


def hp_cand_words() -> bool:
    return bool(model_plan.value(HP_CAND_WORDS_SLOT))


def hp_run_split_keys() -> bool:
    return bool(model_plan.value(HP_RUN_SPLIT_KEYS_SLOT))


def q_send_exchange() -> bool:
    return bool(model_plan.value(Q_SEND_EXCHANGE_SLOT))


def hp_landed() -> bool:
    return bool(model_plan.value(HP_LANDED_SLOT))


def pairs_or_tiles(
    attend, q, kv, keys, local, limit, page_table, *, sm_scale, scale_cache, interpret
):
    """``attend`` (`msa_attention_lse.msa_sparse_attention_lse`, head-major
    results) of token-major ``q``, or the page-major kernel when the
    selections' 16-token tiles hold more than msa_prefill_pairs
    times the pages their tokens select (as `msa_dcp._attend_selected`)."""
    threshold = msa_prefill_pairs.threshold()
    msa_attention_lse._proof(
        "msa_prefill_pairs",
        "head-parallel MSA prefill attention page-major in calls whose 16-token "
        f"tiles hold more than {threshold}x the pages their tokens select",
    )

    if hp_pairs_plan_ahead():
        return _pairs_or_tiles_planned(
            attend, q, kv, keys, local, limit, page_table, threshold=threshold,
            sm_scale=sm_scale, scale_cache=scale_cache, interpret=interpret,
        )  # fmt: skip

    def pairs(ops):
        return msa_prefill_pairs.kernel_module().msa_sparse_attention_lse_pairs(
            *ops, sm_scale=sm_scale, scale_cache=scale_cache, interpret=interpret
        )

    if msa_prefill_pairs.always():
        return pairs((q, kv, keys, local, limit, page_table))
    return jax.lax.cond(
        msa_attention_lse.union_inflation(
            keys[:, None], msa_prefill_pairs.PAIR_BLOCK, threshold
        ),
        pairs,
        lambda ops: attend(*ops),
        (q, kv, keys, local, limit, page_table),
    )


HP_PAIRS_PLAN_AHEAD_SLOT = "dcp_hp_pairs_plan_ahead"


def hp_pairs_plan_ahead() -> bool:
    """dcp_hp_pairs_plan_ahead (read at trace time): `pairs_or_tiles` plans
    the page-major call ahead of its branch (`_pairs_or_tiles_planned`)."""
    return bool(model_plan.value(HP_PAIRS_PLAN_AHEAD_SLOT))


def _pairs_or_tiles_planned(
    attend, q, kv, keys, local, limit, page_table, *, threshold, sm_scale,
    scale_cache, interpret,
):  # fmt: skip
    """`pairs_or_tiles` with the page-major plan (`msa_prefill_pairs.plan_pairs`)
    ahead of the branch, and no branch under a threshold below 1 (a 16-token
    tile holds at least the pages any one of its tokens selects, so the
    union inflation is never under 1)."""
    if model_plan.value("msa_prefill_pairs_v2"):
        raise ValueError(
            f"{HP_PAIRS_PLAN_AHEAD_SLOT} plans for this module's page-major "
            "kernel, not msa_prefill_pairs_v2"
        )
    # The plan runs ahead of the branch, so that only the kernel waits for
    # the branch's program; a step that keeps the tiles discards it.
    plan = msa_prefill_pairs.plan_pairs(
        q, keys, local, limit, page_table, interpret=interpret
    )

    def pairs(ops):
        return msa_prefill_pairs.msa_sparse_attention_lse_pairs(
            *ops[:-1],
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            interpret=interpret,
            plan=ops[-1],
        )

    ops = (q, kv, keys, local, limit, page_table, plan)
    if 0 < threshold < 1 or msa_prefill_pairs.always():
        return pairs(ops)
    return jax.lax.cond(
        msa_attention_lse.union_inflation(
            keys[:, None], msa_prefill_pairs.PAIR_BLOCK, threshold, interpret=interpret
        ),
        pairs,
        lambda ops: attend(*ops[:-1]),
        ops,
    )


def _row_split_run(block_q: int, num_tokens: int, replicas: int) -> int:
    """Rows per replica turn of `_attend_row_split` (rs8: runs of 8)."""
    if (
        msa_fp4.k29_glue("rs8")
        and block_q < 8
        and 8 % block_q == 0
        and num_tokens % (replicas * 8) == 0
    ):
        return 8
    return block_q


def _attend_row_split(attend, q, kv, keys, local, limit, page_table, *, rank,
                      replicas, block_q, axis, dcp, q_sent=False, keys_split=False,
                      out_split=False):
    """``attend`` (head-major out ``[Hl, T, D]``) with the rows split across
    the ``replicas`` ranks of this rank's KV head instead of the query
    heads: replica ``j`` takes the query tiles ``i`` with ``i % replicas ==
    j`` with every replica's query heads, ``[T / replicas, replicas * Hl,
    D]``. A tile then carries ``replicas`` times the rows over the same
    selected-page union (the pages are the tile's tokens' selections,
    whatever the heads). Queries and outputs move by an all-to-all inside
    the replica group; each (row, head) is attended over the same pages in
    the same order, so the outputs match the head split bit for bit.

    k29_glue "rs8": the replicas take runs of 8 rows (two
    4-row tiles) in turn, so splitting the rows into runs is a bitcast of
    the (8, 128)-tiled outputs (4-row runs relaid out every output before
    its all-to-all: bf16[2, 8, 1024, 4, 128], 25 us a layer at 8K tokens).
    The same tiles, each over its own pages; which replica runs a tile
    changes.

    `q_sent`: ``q`` holds the queries in the send layout
    (`msa_fp4.rotate_queries_send`, runs of `Q_SEND_RUN` rows), built ahead
    of the step's KV all-gather; with `q_send_exchange`, as the all-to-all
    would deliver them, rotated and exchanged ahead of the step's KV
    all-gather (`rotate_queries_exchange`).

    `keys_split`: ``keys`` holds this replica's rows only (`replica_rows`).

    `out_split`: return the outputs as their all-to-all lands them,
    ``[replicas, Hl, tiles, block_q, D]`` (`split_head_major` relays them out
    head-major)."""
    num_tokens, num_q_heads, head_dim = q.shape
    if msa_fp4.k29_glue("rs8"):
        if _row_split_run(block_q, num_tokens, replicas) != block_q:
            block_q = 8
            msa_fp4.k29_route("rs8", True, q.shape)
        else:
            msa_fp4.k29_route(
                "rs8", False, q.shape,
                f"block_q {block_q} / rows not a multiple of {replicas} x 8",
            )  # fmt: skip
    if q_sent and (block_q != Q_SEND_RUN or num_tokens % (replicas * block_q)):
        raise ValueError(
            f"queries sent in runs of {Q_SEND_RUN} rows, row split block {block_q}, "
            f"{num_tokens} rows over {replicas} replicas"
        )
    tiles = num_tokens // (replicas * block_q)
    groups = [list(range(h * replicas, (h + 1) * replicas))
              for h in range(dcp // replicas)]
    j = jnp.reshape(rank, (-1,))[0] % replicas

    def mine(x):
        # Rows of tiles i % replicas == j: [tiles * block_q, ...].
        return msa_dcp.replica_rows(x, j, replicas, block_q)

    if keys_split and keys.shape[0] != tiles * block_q:
        raise ValueError(f"split keys {keys.shape} for {tiles} tiles of {block_q} rows")

    exchanged = q_sent and q_send_exchange()
    if exchanged and q_exchange_token_major():
        # [tiles, block_q, src replica, Hl, D], exchanged with the rotation.
        recv = q.reshape(tiles, block_q, replicas, num_q_heads, head_dim)
    elif exchanged:
        # [src replica, Hl, tiles, block_q, D], exchanged with the rotation.
        recv = q.reshape(replicas, num_q_heads, tiles, block_q, head_dim)
        recv = jnp.transpose(recv, (2, 3, 0, 1, 4))
    elif q_sent:
        # [dst replica, Hl, tiles, block_q, D] -> [src replica, ...].
        send = q.reshape(replicas, num_q_heads, tiles, block_q, head_dim)
        recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
        recv = jnp.transpose(recv, (2, 3, 0, 1, 4))
    else:
        # [dst replica, tiles, block_q, Hl, D] -> [src replica, ...].
        send = q.reshape(tiles, replicas, block_q, num_q_heads, head_dim)
        send = jnp.moveaxis(send, 1, 0)
        recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
        recv = jnp.moveaxis(recv, 0, 2)
    # Query heads replica-major: [tiles * block_q, replicas * Hl, D].
    q_rows = recv.reshape(tiles * block_q, replicas * num_q_heads, head_dim)
    keys = keys if keys_split else mine(keys)
    out, _ = attend(q_rows, kv, keys, mine(local), mine(limit), page_table)
    # out [replicas * Hl, tiles * block_q, D] -> back to the heads' owners.
    send = out.reshape(replicas, num_q_heads, tiles, block_q, head_dim)
    recv = jax.lax.all_to_all(send, axis, 0, 0, axis_index_groups=groups)
    # recv [src replica (= tile phase), Hl, tiles, block_q, D].
    return recv if out_split else split_head_major(recv)


def split_head_major(x):
    """`_attend_row_split`'s landed outputs ``[R, Hl, tiles, run, D]`` (token
    ``(tile * R + r) * run + i`` at ``[r, :, tile, i]``) as head-major ``[Hl,
    T, D]`` (a relayout copy)."""
    replicas, heads, tiles, run, head_dim = x.shape
    return jnp.moveaxis(x, 0, 2).reshape(heads, replicas * tiles * run, head_dim)


def split_landed(x, shape):
    """The inverse of `split_head_major`: head-major ``x [Hl, T, D]`` as
    landed outputs of ``shape`` ``[R, Hl, tiles, run, D]``."""
    replicas, heads, tiles, run, head_dim = shape
    return jnp.moveaxis(x.reshape(heads, tiles, replicas, run, head_dim), 2, 0)


# Rows per run of the queries' send layout (`msa_fp4.rotate_queries_send`)
# and of `rotate_queries_exchange`'s replicas.
Q_SEND_RUN = 8


# Rows per grid step of `rotate_queries_exchange`.
_Q_EXCHANGE_BLOCK = 1024


def q_exchange_token_major() -> bool:
    """Whether `rotate_queries_exchange` delivers the queries token-major, as
    the page-major pairs kernel takes them (`msa_prefill_pairs.threshold`;
    read at trace time), or head-major as the all-to-all landed them, whose
    transpose the tile kernel's own head-major one folds away."""
    return msa_prefill_pairs.threshold() > 0


def _rotate_exchange_kernel(
    rank_ref, x_ref, h_ref, out_hbm, buf, *scratch, axis, dcp, token_major
):
    """One block of ``x [rows, Hl * 128]`` (token-major query rows): each
    row ``(x @ H) / 128`` per head (`msa_fp4._hadamard_kernel`'s bits) into
    ``buf``, then run ``k`` of the block's rows copied to replica ``k % R``'s
    ``out_hbm`` at this replica's slot, by local or remote DMA. With
    `token_major`, ``buf [2, tiles, R, run, Hl, D]`` (interleaved through the
    f32 rows ``scratch[0]``, 32-bit strided stores) and ``out_hbm [T / (R *
    run), run, R, Hl, D]`` (this replica's heads in slot R); else ``buf [2, R,
    Hl, tiles, run, D]`` and ``out_hbm [R, Hl, T / (R * run), run, D]`` (from
    this replica in slot R). The block's copies retire two blocks later
    (``buf`` is double-buffered) and the received ones at the last block."""
    *y_ref, local_sem, send_sem, recv_sem = scratch
    step, steps = pl.program_id(0), pl.num_programs(0)
    me = rank_ref[0]
    if token_major:
        _, run, replicas, heads, n = out_hbm.shape
        per_block = buf.shape[1]
    else:
        replicas, heads, _, run, n = out_hbm.shape
        per_block = buf.shape[3]
    mine = me % replicas

    def src(slot, replica):
        return buf.at[slot, :, replica] if token_major else buf.at[slot, replica]

    def dst(block):
        tiles = pl.ds(block * per_block, per_block)
        return out_hbm.at[tiles, :, mine] if token_major else out_hbm.at[mine, :, tiles]

    def remote(slot, block, k):
        peer = (mine + k) % replicas
        return pltpu.make_async_remote_copy(
            src(slot, peer),
            dst(block),
            send_sem.at[slot],
            recv_sem,
            device_id={axis: me - mine + peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def copies(slot, block):
        local = pltpu.make_async_copy(src(slot, mine), dst(block), local_sem.at[slot])
        return local, [remote(slot, block, k) for k in range(1, replicas)]

    def retire(slot, block):
        local, sends = copies(slot, block)
        local.wait()
        for c in sends:
            c.wait_send()

    @pl.when(step == 0)
    def _():
        # Every rank, not only the head's replicas: the barrier semaphore is
        # shared with the page exchange, which signals every rank.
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
    rows = x_ref.shape[0]
    for i in range(heads):
        y = jnp.dot(
            x_ref[:, i * n : (i + 1) * n], h, preferred_element_type=jnp.float32
        )
        y = y * (1.0 / n)
        if token_major:
            y_ref[0][pl.ds(i, rows, stride=heads), :] = y
        else:
            y = y.astype(buf.dtype).reshape(per_block, replicas, run, n)
            for r in range(replicas):
                buf[slot, r, i] = y[:, r]
    if token_major:
        y = y_ref[0][...].reshape(per_block, replicas, run, heads, n)
        buf[slot] = y.astype(buf.dtype)
    local, sends = copies(slot, step)
    local.start()
    for c in sends:
        c.start()

    @pl.when(step == steps - 1)
    def _():
        pl.when(step >= 1)(lambda: retire(1 - slot, step - 1))
        retire(slot, step)
        if replicas > 1:

            def wait(_, carry):
                # Every block's copies are the same size.
                remote(slot, step, 1).wait_recv()
                return carry

            jax.lax.fori_loop(0, steps * (replicas - 1), wait, 0)


def rotate_queries_exchange(
    q: jax.Array, rank: jax.Array, *, axis: str, replicas: int, interpret: bool = False
) -> jax.Array:
    """Inside a ``shard_map`` over `axis`: `msa_fp4.rotate_queries` of this
    rank's (``rank``, ``int32[1]``) token-major queries ``q [T, Hl, 128]``,
    as `_attend_row_split`'s query all-to-all delivers them (runs of
    `Q_SEND_RUN` rows to replica ``k % R`` in turn): this replica's tiles
    with every replica's heads, returned as ``[T, Hl, D]``
    (k29_glue "qsend"): ``[T / (R * run), run, R, Hl, D]``
    with `q_exchange_token_major`, else ``[R, Hl, T / (R * run), run, D]``.
    Each block is rotated into that layout once and its runs are copied
    straight into the replicas' outputs by DMA: a rotation into a head-major
    send layout, an XLA all-to-all and the relayouts around it (a sub-tile
    transpose for the token-major queries) cost ~2x this on the TensorCore
    at 8K tokens. Needs `msa_fp4.rotate_send_enabled` and
    `msa_fp4.rotate_send_rows_ok`."""
    rows, heads, n = q.shape
    run = Q_SEND_RUN
    if not (
        q.dtype == jnp.bfloat16
        and n == 128
        and msa_fp4.rotate_send_enabled()
        and msa_fp4.rotate_send_rows_ok(rows, replicas, run)
    ):
        raise ValueError(
            f"rotate_queries_exchange: {q.shape} {q.dtype}, {replicas} replicas"
        )
    block = _Q_EXCHANGE_BLOCK
    if rows % block:
        raise ValueError(f"rotate_queries_exchange: {rows} rows, blocks of {block}")
    token_major = q_exchange_token_major()
    msa_fp4.k29_route("qsend", True, q.shape, "token-major" if token_major else "")
    tiles, per_block = rows // (replicas * run), block // (replicas * run)
    if token_major:
        buf = (2, per_block, replicas, run, heads, n)
        interleave = [pltpu.VMEM((block * heads, n), jnp.float32)]
        out_shape = (tiles, run, replicas, heads, n)
    else:
        buf = (2, replicas, heads, per_block, run, n)
        interleave = []
        out_shape = (replicas, heads, tiles, run, n)
    h = jnp.asarray(msa_fp4.hadamard(n), jnp.bfloat16)
    out = pl.pallas_call(
        functools.partial(
            _rotate_exchange_kernel,
            axis=axis,
            dcp=jax.lax.axis_size(axis),
            token_major=token_major,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // block,),
            in_specs=[
                pl.BlockSpec((block, heads * n), lambda i, *_: (i, 0)),
                pl.BlockSpec((n, n), lambda i, *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[pltpu.VMEM(buf, q.dtype), *interleave]
            + [pltpu.SemaphoreType.DMA((2,))] * 2
            + [pltpu.SemaphoreType.DMA(())],
        ),
        out_shape=jax.ShapeDtypeStruct(out_shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=_EXCHANGE_COLLECTIVE_ID,
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="minimax_m3_q_rotate_exchange",
    )(jnp.reshape(rank, (1,)).astype(jnp.int32), q.reshape(rows, heads * n), h)
    return out.reshape(q.shape)


def q_exchanged_token_major(q, replicas, axis, dcp):
    """`rotate_queries_exchange`'s output back as this rank's heads of every
    row, token-major ``[T, Hl, D]`` (an all-to-all inside the replica
    group): for steps' rare paths that attend rows outside the row split."""
    rows, heads, n = q.shape
    tiles, run = rows // (replicas * Q_SEND_RUN), Q_SEND_RUN
    groups = [
        list(range(g * replicas, (g + 1) * replicas)) for g in range(dcp // replicas)
    ]
    if q_exchange_token_major():
        x = jnp.moveaxis(q.reshape(tiles, run, replicas, heads, n), 2, 0)
    else:
        x = q.reshape(replicas, heads, tiles, run, n)
    # [dst replica (= head owner), ...] -> [src replica (= tile phase), ...].
    recv = jax.lax.all_to_all(x, axis, 0, 0, axis_index_groups=groups)
    if q_exchange_token_major():
        recv = jnp.moveaxis(recv, 3, 1)  # [src, Hl, tiles, run, D]
    return jnp.transpose(recv, (2, 0, 3, 1, 4)).reshape(q.shape)


def _q_send_view(q, replicas):
    """`msa_fp4.rotate_queries_send`'s ``[T, Hl, D]`` as its ``[R, Hl, T / (R
    * run), run, D]`` (a bitcast)."""
    rows, heads, head_dim = q.shape
    return q.reshape(replicas, heads, rows // (replicas * Q_SEND_RUN), Q_SEND_RUN, head_dim)


def q_send_rows(q, idx, replicas):
    """Token rows ``idx`` ``[n, Hl, D]`` of queries in the send layout."""
    x = _q_send_view(q, replicas)
    run, phases = Q_SEND_RUN, replicas * Q_SEND_RUN
    return x[(idx // run) % replicas, :, idx // phases, idx % run]


def q_send_token_major(q, replicas):
    """Queries in the send layout as token-major ``[T, Hl, D]`` (a copy)."""
    x = _q_send_view(q, replicas)
    return jnp.transpose(x, (2, 0, 3, 1, 4)).reshape(q.shape)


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
    q_sent=False,
    landed=False,
    epilogue=None,
):
    """Head-major ``[Hl, T, D]`` attention (rotated basis) of the rows of the
    requests in ``hp_req`` over their pages of this rank's KV head; other
    rows are zero. ``tokens`` is `msa.token_positions` of the step.

    `indexer` (``(fn, args, group)``, with ``candidates`` None): the
    candidates and their `msa_dcp.CandidateKeys` (or None) are
    ``fn(*args, scheduling_group_id=..., keys_to=...)`` (`keys_to`: the
    first round's keys exchange, `msa_dcp.KeysTo`, or None), computed here
    after the first round's page copies have started (the asynchronous
    exchange) and before they are retired. `group` (an XLA scheduling group
    id, unique in the program, or None): under the SparseCore exchange, the
    call and the indexer's large-class scoring and picks form that group.

    `between` (``(q, candidates) -> x``, with `exchange_async()`): work the
    first round's page copies overlap (they start before it and are retired
    after it and the selection); returns ``(out, x)`` then.

    Requests are attended in rounds of at most ``pages_per_seq`` logical
    blocks (one max-length request): each round exchanges the live pages
    of one page buffer and attends the round's rows in windows of one
    kernel call.

    `q_sent`: ``q`` is in the row split's send layout
    (`msa_fp4.rotate_queries_send`), or with `q_send_exchange` as the row
    split's exchange delivers it (`rotate_queries_exchange`); the first
    round's call takes it as it is, further rounds (under a cond) attend
    token-major rows (a copy, or an exchange back).

    `landed`: when the first round is a row split call, the output comes as
    its all-to-all lands it, ``[replicas, Hl, tiles, run, D]``
    (`_attend_row_split`'s `out_split`): further rounds relay it out and
    back inside their cond, so the common branch passes it through as it
    is.

    `epilogue` (``(applies, fn)``, with `landed`): where ``applies(out)``
    holds for the landed outputs, both branches of the further rounds' cond
    end in ``fn(out, x)`` (``x`` `between`'s result, or None), and its
    result is returned in place of the outputs: XLA moves a 16 MiB cond
    result that stays in VMEM out to HBM and back before its consumer,
    while the cond's operand is read where the all-to-all wrote it."""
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

    def attend_round(plan, acc, merge, selected, future=None, deps=(), part=part,
                     rows_q=None, words=None, out_split=False):
        # `rows_q`: token-major queries for this round in place of `q` (as
        # the step left it, e.g. after the exchange's barrier).
        # `words` (``(merge, run)``, with ``selected`` None): the row split
        # call's keys straight from the merge kernel, ``merge(slot_base=,
        # slots=)`` (`msa_dcp.merge_candidate_words` of `_run_split_words`).
        sent = q_sent and rows_q is None
        q_round = q if rows_q is None else rows_q
        csum, in_round, base, total, _ = plan
        num_pages = part * replicas
        pages = round_pages(plan, part)
        slots = dict(dcp=dcp, replicas=replicas, part=part)

        mine = valid & (_per_token(seq_id, in_round) > 0)
        tok_base = _per_token(seq_id, base)
        if words is None:
            sel_block = jnp.maximum(selected, 0)
            keys = jnp.where(
                mine[:, None] & (selected >= 0),
                msa_dcp.buffer_slot(tok_base[:, None], sel_block, **slots),
                -1,
            )
        else:
            merge_words, run = words
            j = jnp.reshape(rank, (-1,))[0] % replicas
            # The row split's rows' `mine` / `tok_base`, computed at their
            # tokens: `replica_rows` of the [T] slot bases costs the merge a
            # relayout of them in every layer (s32[512, 1, 8] -> [1, 4096],
            # 3.8 us at t8192).
            tok = msa_dcp.replica_tokens(num_tokens, j, replicas, run)
            row_seq, row_valid = msa.token_seq_ids(tok, max_num_seqs, cu)
            row_mine = row_valid & (_per_token(row_seq, in_round) > 0)
            keys = merge_words(
                slot_base=jnp.where(row_mine, _per_token(row_seq, base), -1),
                slots=slots,
            )
        local = jnp.where(mine, msa_dcp.buffer_slot(tok_base, own_block, **slots), -1)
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

        def call(q, keys, local, limit, sent=False):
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
                    q_sent=sent,
                    keys_split=words is not None,
                    out_split=out_split,
                )
            if sent or words is not None:
                raise ValueError(
                    "sent queries or run-split keys need a row split call"
                )
            return attend(q, kv, keys, local, limit, page_table)[0]

        if not merge:
            # One call over every row: the kernel chunks the rows and writes
            # its output in place; rows outside the round see no page and
            # come back zero (cheap empty tiles).
            return call(q_round, keys, local, limit, sent)
        if sent or words is not None:
            raise ValueError("windowed rounds take token-major queries and all keys")

        def window_body(i, acc):
            start = jnp.minimum(lo + i * window, num_tokens - window)

            def sl(x):
                return jax.lax.dynamic_slice_in_dim(x, start, window, 0)

            out = call(sl(q_round), sl(keys), sl(local), sl(limit))
            old = jax.lax.dynamic_slice_in_dim(acc, start, window, 1)
            out = jnp.where(sl(mine)[None, :, None], out, old)  # earlier rounds
            return jax.lax.dynamic_update_slice_in_dim(acc, out, start, 1)

        return jax.lax.fori_loop(0, -(-(hi - lo) // window), window_body, acc)

    def more_rounds_from(first, acc, selection, finish=None):
        # Further rounds sit under a cond: a while loop that reads the cache
        # makes XLA copy the whole cache ahead of it (0.45 ms per layer at
        # c64). `selection()` gives every token's selection, inside the cond.
        # Landed outputs (5-D) are relaid out head-major and back inside the
        # rounds' branch only.
        def more_rounds(state):
            first, acc = state
            shape = acc.shape
            if acc.ndim == 5:
                acc = split_head_major(acc)
            if not q_sent:
                q_rows = q
            elif q_send_exchange():
                q_rows = q_exchanged_token_major(q, replicas, axis, dcp)
            else:
                q_rows = q_send_token_major(q, replicas)
            selected = selection()

            def body(s):
                plan = plan_round(s[0])
                return plan[4], attend_round(
                    plan, s[1], merge=True, selected=selected, rows_q=q_rows
                )

            first, acc = jax.lax.while_loop(
                lambda s: s[0] < max_num_seqs, body, (first, acc)
            )
            if len(shape) == 5:
                acc = split_landed(acc, shape)
            return first, acc

        if finish is not None:
            return jax.lax.cond(
                first < max_num_seqs,
                lambda s: finish(more_rounds(s)[1]),
                lambda s: finish(s[1]),
                (first, acc),
            )
        _, acc = jax.lax.cond(
            first < max_num_seqs, more_rounds, lambda s: s, (first, acc)
        )
        return acc

    first = jnp.min(jnp.where(hp_req, seq_idx, max_num_seqs))
    rungs = [] if exchange_async() or indexer is not None else hp_round_ladder(
        block_size, dcp, replicas, part * replicas
    )
    if rungs:
        # dcp_hp_round_ladder: a step whose prefill requests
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
            return more_rounds_from(plan[4], acc, lambda: selected)

        acc = jax.lax.switch(branch, [rung(r) for r in rungs] + [full], selected)
        return acc if between is None else (acc, extra)

    plan = plan_round(first)
    future, extra = None, None
    # The indexer's `msa_dcp.CandidateKeys` (None for given candidates).
    cand_keys = None
    block_q = hp_prefill_kernel_kwargs()["block_q"]
    row_split_keys = (
        replicas > 1
        and hp_run_split_keys()
        and hp_row_split()
        and num_tokens % (replicas * block_q) == 0
        and topk % 2 == 0
        and width * dcp <= msa_dcp.CANDIDATE_WORD_MAX_BLOCKS
    )
    run = _row_split_run(block_q, num_tokens, replicas) if row_split_keys else None
    # The first round's keys exchange, sent by the indexer's picks themselves
    # where it takes them (`_run_split_keys`).
    keys_to = None
    if row_split_keys and indexer is not None:
        keys_to = msa_dcp.KeysTo(
            axis, jnp.reshape(rank, (-1,))[0], replicas, run, width * dcp,
            _EXCHANGE_COLLECTIVE_ID,
        )  # fmt: skip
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
            fn, args, group = indexer
            if group is not None:
                # XLA starts the call only its latency estimate ahead of its
                # first use, i.e. after the indexer, with the page copies
                # then sharing the links with the candidates' all-to-all.
                # Grouped with the indexer's large-class scoring and picks,
                # the copies start ahead of that work.
                future = xla_metadata.set_xla_metadata(
                    future, _scheduling_group_id=group
                )
            candidates, cand_keys = fn(
                *args, scheduling_group_id=group, keys_to=keys_to
            )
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
            candidates, cand_keys = indexer[0](
                *args, scheduling_group_id=None, keys_to=keys_to
            )
        else:
            future, q, candidates = jax.lax.optimization_barrier(
                (future, q, candidates)
            )
        if between is not None:
            extra = between(q, candidates)
    else:
        if indexer is not None:
            candidates, cand_keys = indexer[0](
                *indexer[1], scheduling_group_id=None, keys_to=keys_to
            )
        if between is not None:
            extra = between(q, candidates)
    words = own = None
    if row_split_keys:
        # The first round's row split attends runs of tokens per replica:
        # each replica merges the candidates of its own runs, so its keys
        # need no all-gather of the selections (only further rounds, which
        # attend every row, gather them).
        key_bits = 0
        if cand_keys is not None:
            key_bits = msa_dcp.candidate_key_bits(cand_keys.score_bits, width * dcp)
        if key_bits and msa_dcp.send_run_block(num_tokens, replicas, run) is not None:
            # Further rounds (rare) gather the selections of the words
            # exchange: the keys exchange holds no all-gatherable picks.
            words = (
                functools.partial(
                    _run_split_keys, candidates, cand_keys.exact, key_bits=key_bits,
                    replicas=replicas, topk=topk, axis=axis, interpret=interpret,
                    run=run, rank=rank,
                ),
                run,
            )  # fmt: skip
        else:
            own = _run_split_words(
                candidates, replicas=replicas, topk=topk, axis=axis,
                interpret=interpret, run=run,
            )  # fmt: skip
            if own is not None:
                merge = functools.partial(
                    msa_dcp.merge_candidate_words, own, topk, interpret
                )
                words = (merge, run)
    own_selection = functools.partial(
        _own_selection,
        candidates,
        dcp=dcp,
        replicas=replicas,
        topk=topk,
        axis=axis,
        interpret=interpret,
        max_blocks=width * dcp,
    )
    if words is None:
        selected = own_selection()
        selection = lambda: selected  # noqa: E731
    elif own is None:  # keys exchange
        selected, selection = None, own_selection
    else:
        selected = None
        selection = functools.partial(
            _run_split_selection, own, dcp=dcp, replicas=replicas, topk=topk,
            axis=axis, interpret=interpret, run=words[1],
        )  # fmt: skip
    acc = attend_round(
        plan,
        None,
        merge=False,
        selected=selected,
        future=future,
        deps=() if future is None or extra is None else (extra,),
        words=words,
        out_split=landed,
    )
    finish = None
    if epilogue is not None and epilogue[0](acc):
        finish = functools.partial(epilogue[1], x=extra)
    acc = more_rounds_from(plan[4], acc, selection, finish)
    return acc if between is None else (acc, extra)


def attend_and_merge(*args, row_amax: bool = False, **kwargs):
    """`_attend_and_merge`. `row_amax`: returns ``(out, amax)``, ``amax`` f32
    each row's max |out| (`sp_quant_rows.row_amax` of ``out [T, Hl * D]``;
    o_proj's e4m3 row scales start from it) shaped `sp_quant_rows.amax_shape`,
    from the unrotation kernel where it runs (`merge_decode_rows_landed`)."""
    out = _attend_and_merge(*args, row_amax=row_amax, **kwargs)
    if isinstance(out, tuple):  # (out, amax) from the unrotation kernel
        rows, amax = out
        if not row_amax or amax.shape != sp_quant_rows.amax_shape(rows.shape[0]):
            raise ValueError(f"row amax {amax.shape} of {rows.shape} rows")
        return out
    if not row_amax:
        return out
    amax = sp_quant_rows.row_amax(out.reshape(out.shape[0], -1))
    return out, amax.reshape(sp_quant_rows.amax_shape(out.shape[0]))


def _attend_and_merge(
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
    row_amax: bool,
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
    queries_prerotated: bool = False,
    q_sent: bool = False,
    rh_table: np.ndarray | None = None,
) -> jax.Array:
    """This rank's (``rank``, ``int32[1]``) attention output ``[T, Hl, D]``
    (unrotated) for its rotated query heads ``q [T, Hl, D]`` and its packed
    ``candidates [T, G * 2 * topk]`` (`msa_dcp.msa_write_and_candidates_dcp`);
    4-bit caches. `q_gathered`: ``q`` is the group's unrotated query heads
    ``[T, dcp * Hl, D]`` (`EARLY_Q_GATHER_SLOT`); only for steps that
    `uses_dcp_attention`. `q_dec`: on a head-parallel step, the group's
    unrotated query heads of the compacted decode rows ``[max_num_seqs *
    decode_rows, dcp * Hl, D]`` (`decode_row_plan`), gathered by the caller.
    Runs inside a ``shard_map`` over `axis` (the DCP group).

    `indexer` (``(fn, args, group)``, `attend_and_merge_indexed`):
    ``candidates`` is None and is ``fn(*args, scheduling_group_id=...)[0]``; on
    a head-parallel step it runs under the page exchange.

    `queries_prerotated`: the layer's queries come rotated on steps that
    `msa_fp4.queries_prerotated` (`q_gathered` heads included).

    `q_sent`: on a head-parallel row split step, ``q`` holds the rotated
    queries in the row split's send layout (`msa_fp4.rotate_queries_send`),
    or with `q_send_exchange` as the row split's exchange delivers them
    (`rotate_queries_exchange`).

    `rh_table` (`merge_rh_table`): DCP-attention steps merge by
    `msa_dcp_merge_rh` where `merge_rh_wire` takes them."""
    num_tokens = q.shape[0]
    q_rotated = msa_fp4.queries_prerotated(queries_prerotated, num_tokens)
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
    if q_sent and small:
        raise ValueError(f"queries in the send layout on a {num_tokens}-token DCP step")
    if indexer is not None and small:
        candidates, _ = indexer[0](*indexer[1], scheduling_group_id=None)
        candidates = msa_dcp.candidate_rows(candidates)
        indexer = None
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
            q_rotated=q_rotated,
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
            q_rotated=q_rotated,
            rh_table=rh_table,
            pallas_gather=msa_dcp_gather.routes("cand", num_tokens),
            pallas_q_gather=msa_dcp_gather.routes("q", num_tokens),
            cand_exchange=True,
            fused_merge=True,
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
                if q_dec is not None:
                    rows_q = q_dec[:n]
                elif q_sent and not q_send_exchange():
                    rows_q = q_send_rows(q, src_row[:n], kv_head_replicas)
                elif q_sent:
                    mine = q_exchanged_token_major(q, kv_head_replicas, axis, dcp)
                    rows_q = mine[src_row[:n]]
                else:
                    rows_q = q[src_row[:n]]
                out = _dcp_attend(
                    rows_q,
                    kv_cache,
                    scale_cache,
                    msa_dcp.candidate_rows(candidates)[src_row[:n]],
                    seq_lens,
                    block_tables,
                    cu_d,
                    rs_out_precision=rs_out_precision,
                    q_gathered=q_dec is not None,
                    q_rotated=q_rotated,
                    merge_a2a=hp_decode_merge_a2a(),
                    **common,
                )
                if n == rows:
                    return out
                return jnp.pad(out, ((0, rows - n),) + ((0, 0),) * (out.ndim - 1))

            return fn

        if model_plan.value("hp_skip_empty_decode_rows"):
            # r5 4ca039e547: a step without decode rows (every step of a
            # prefill-only server) still ran the smallest bucket, two
            # all-gathers, two all-to-alls, the merge kernel and copies
            # (~46 us per layer at 8K tokens). The merge drops every row when
            # there are none, so zeros give the same output bits.
            branches = [attend(n) for n in (*buckets, rows)]
            out = jax.eval_shape(branches[-1], q, candidates, q_dec)

            def no_rows(q, candidates, q_dec):
                return jnp.zeros(out.shape, out.dtype)

            index = sum((cu_d[-1] > b).astype(jnp.int32) for b in (0, *buckets))
            return jax.lax.switch(index, [no_rows, *branches], q, candidates, q_dec)
        if not buckets:
            return attend(rows)(q, candidates, q_dec)
        # dcp_hp_decode_buckets: the smallest bucket that
        # holds the step's decode rows (a lax.switch in the same program).
        index = sum((cu_d[-1] > b).astype(jnp.int32) for b in buckets)
        return jax.lax.switch(
            index, [attend(n) for n in (*buckets, rows)], q, candidates, q_dec
        )

    tokens = msa.token_positions(num_tokens, seq_lens, cu_q_lens)
    hp_args = (q, kv_cache, scale_cache, candidates, seq_lens, block_tables)
    hp_args += (cu_q_lens, hp_req, tokens)
    # k29_glue "unrot2d" with dcp_hp_landed: a row split's outputs are
    # unrotated where their all-to-all wrote them (no head-major relayout copy).
    landed = msa_fp4.k29_glue("unrot2d") and hp_landed()

    def epilogue(dcp_out=None):
        # The unrotation kernel at the end of the further rounds' cond, with
        # the decode rows head-major (the decode attention's output layout:
        # token-major rows cost a relayout copy of them every step). The
        # merge's counts are computed outside the cond, so they need not wait
        # for the all-to-all.
        if not landed:
            return None
        counts = msa_fp4.decode_merge_counts(cu_d[-1], src_row)

        def unrotate(out, x):
            d = dcp_out if x is None else x
            d = jnp.swapaxes(d.reshape(rows, -1, q.shape[-1]), 0, 1)
            return merge_decode_rows_landed(
                out, d, src_row, cu_d[-1], amax=row_amax, counts=counts
            )

        def applies(out):
            ok = msa_fp4.split_rows_ok(out.shape, out.dtype, rows)
            if not ok and out.ndim == 5:
                msa_fp4.split_rows_skip(out.shape)
            return ok

        return applies, unrotate

    if exchange_async() or indexer is not None:
        # The page exchange overlaps the decode rows' attention (and the
        # indexer).
        hp_out, dcp_out = _head_parallel_attend(
            *hp_args,
            kv_head_replicas=kv_head_replicas,
            between=decode_rows_attend,
            indexer=indexer,
            q_sent=q_sent,
            landed=landed,
            epilogue=epilogue(),
            **common,
        )
    else:
        dcp_out = decode_rows_attend(q, candidates)
        hp_out = _head_parallel_attend(
            *hp_args,
            kv_head_replicas=kv_head_replicas,
            q_sent=q_sent,
            landed=landed,
            epilogue=epilogue(dcp_out),
            **common,
        )
    if isinstance(hp_out, tuple) or hp_out.ndim == 2:  # the epilogue's rows
        rows_out, amax = hp_out if row_amax else (hp_out, None)
        out = rows_out.reshape(num_tokens, -1, q.shape[-1])
        return out if amax is None else (out, amax)
    num_decode = cu_d[-1]
    if hp_out.ndim == 5:  # landed outputs the unrotation kernel does not take
        hp_out = split_head_major(hp_out)
    hp_rows = msa_fp4.unrotate_head_major_rows(hp_out)
    if hp_rows is not None:
        # k29_glue "unrot2d": the decode rows go into
        # token-major rows [T, Hl * D] (o_proj's input layout); the same
        # bits as below.
        out = merge_decode_rows_flat(hp_rows, dcp_out.reshape(rows, -1), src_row, cu_d[-1])
        return out.reshape(hp_out.shape[1], hp_out.shape[0], hp_out.shape[2])
    hp_out = msa_fp4.unrotate_head_major(hp_out)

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


# Row bytes from which the unrotated rows go straight to HBM (where XLA puts
# them for the SP o exchange kernel anyway): 8-TC bench, served shapes, a2a
# end -> exchange kernel start 31.3 -> 30.0 us at 8K tokens (16 MiB), while
# at 4K XLA keeps them in VMEM and that is 0.6 us faster.
_ROWS_TO_HBM_BYTES = 16 << 20


def merge_decode_rows_landed(
    landed, dcp_out, src_row, num_decode, amax=False, counts=None
):
    """`merge_decode_rows_flat` of the unrotated rows of a row split's landed
    outputs, in the unrotation kernel (`msa_fp4.unrotate_split_rows`), or
    None where that kernel does not apply. ``dcp_out`` ``[R, Hl * D]``, or
    head-major ``[Hl, R, D]``. ``amax``: ``(rows, their row amax)``.
    ``counts``: `msa_fp4.decode_merge_counts`, given."""
    to_hbm = landed.size * landed.dtype.itemsize >= _ROWS_TO_HBM_BYTES
    decode = (dcp_out, num_decode, src_row)
    return msa_fp4.unrotate_split_rows(
        landed, decode, to_hbm=to_hbm, amax=amax, counts=counts
    )


def merge_decode_rows_flat(out, dcp_out, src_row, num_decode):
    """`attend_and_merge`'s decode-row merge on token-major rows ``out [T,
    W]`` (k29_glue "unrot2d"): when the decode rows are the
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
    scheduling_group_id: int | None = None,
    index_q_rotated: bool = False,
    **kwargs,
) -> jax.Array:
    """`attend_and_merge` that also runs the indexer
    (`msa_dcp.candidates_dcp` over ``index_q [T, G, D]``, unrotated unless
    `index_q_rotated` (k29_glue "iqrot") or pre-rotated decode queries, and
    the caches already written; OVERLAP_INDEXER_SLOT): the same candidates,
    so the same output bits, with the head-parallel page exchange in flight
    under the indexer. `scheduling_group_id`: an XLA scheduling group id
    unique in the program (one per layer) for the SparseCore exchange and
    the indexer work it overlaps (`_head_parallel_attend`). With
    dcp_hp_run_split_keys the indexer also returns its
    `msa_dcp.CandidateKeys` and takes the first round's keys exchange."""

    def fn(index_q, index_cache, scheduling_group_id, keys_to=None):
        # (candidates, their `msa_dcp.CandidateKeys` or None).
        rotated = index_q_rotated or msa_fp4.queries_prerotated(
            kwargs.get("queries_prerotated", False), index_q.shape[0]
        )
        common = dict(
            block_size=msa.page_size(kv_cache),
            topk=kwargs["topk"],
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            rank=msa_dcp.rank_array(rank)[0],
            dcp=kwargs["dcp"],
            scale_cache=scale_cache,
            interpret=kwargs.get("interpret", False),
            decode_rows=kwargs["decode_rows"],
        )
        args = (index_q, index_cache, seq_lens, block_tables, cu_q_lens, distribution)
        if hp_run_split_keys():
            return msa_dcp.candidates_dcp(
                *args,
                **common,
                scheduling_group_id=scheduling_group_id,
                queries_rotated=rotated,
                with_keys=True,
                keys_to=keys_to,
            )
        if keys_to is not None:
            raise ValueError("a keys exchange needs dcp_hp_run_split_keys")
        candidates = msa_dcp.candidates_dcp(
            *args,
            **common,
            index_q_rotated=rotated,
            scheduling_group_id=scheduling_group_id,
        )
        return candidates, None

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
        indexer=(fn, (index_q, index_cache), scheduling_group_id),
        **kwargs,
    )
