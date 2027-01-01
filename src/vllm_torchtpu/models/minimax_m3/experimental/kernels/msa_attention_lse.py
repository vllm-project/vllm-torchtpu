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
"""`msa_attention` that also returns each row's log-sum-exp.

Decode context parallelism (`msa_dcp`) attends each token over the share of
its selected pages one rank holds and merges the ranks' partial outputs by
their log-sum-exps. The kernel is `msa_attention._kernel_v2` with one more
output; the work list, page unpacking and masking are shared with it.
"""

import functools
import logging
import math
import re
import types
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import cost_hint, tight_vmem
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_attention, msa_fp4
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

logger = init_logger(__name__)

_LANES = 128

# Page counts a kernel step may run at besides the full group (`_kernel`).
# 24 serves 32-page groups (32, 48: 64-page ones): a step costs per score
# column, filled or not, and a 17-24-page remainder is common there
# (standalone 4-bit 8-token tiles at served-c48-like dispersion: 2.00 -> 1.83
# ms, j-492a1bb9).
_STEP_WIDTHS = (4, 8, 16, 24, 32, 48)
# With msa_prefill_width12=1, prefill-sized calls
# (`msa_dcp.msa_attend_dcp`) also run 9-12-page groups at a 12-page width
# instead of the full 16: a quarter fewer score columns for those groups.
PREFILL_STEP_WIDTHS = (
    (4, 8, 12)
    if model_plan.value("msa_prefill_width12") == "1"
    else _STEP_WIDTHS
)
# msa_prefill_widths=<w,w,...> (e.g. "2,4,6,8,12"; "/" also
# separates, for env lists that are themselves comma-separated) sets the
# prefill step widths outright (below 16, ascending); unset keeps the above.
if model_plan.value("msa_prefill_widths"):
    PREFILL_STEP_WIDTHS = tuple(
        sorted(
            int(w)
            for w in model_plan.value("msa_prefill_widths")
            .replace("/", ",")
            .split(",")
        )
    )
# With msa_prefill_page_cache=<slots> (0 = off), prefill-sized
# calls on 4-bit caches copy each distinct page of a call once into a VMEM
# cache of that many slots (~20 KB each) instead of once per tile holding it
# (`_page_cache`). A call with more distinct pages, or a tile union over
# `PAGE_CACHE_TILE_PAGES`, streams per group as before, in the same kernel.
PREFILL_PAGE_CACHE_SLOTS = int(
    model_plan.value("msa_prefill_page_cache") or 0
)
# Tile unions past this many pages make a call stream (only this many entries of
# each union are sorted). At DCP 2 a 16-token tile's union is ~20 pages and ~5%
# of tiles pass 32, so nearly every 2,048-token call has one:
# msa_prefill_page_cache_tile_pages=64 keeps those calls cached.
PAGE_CACHE_TILE_PAGES = int(
    model_plan.value("msa_prefill_page_cache_tile_pages") or 32
)
# With msa_prefill_page_cache_bf16=1 (and a page cache), the
# cached 4-bit pages are unpacked to bf16 once, after the cache fill, into a
# second VMEM cache (64 KB a slot), so a group reads bf16 rows instead of
# unpacking each page again for every tile that holds it (~17 tiles a page).
PREFILL_PAGE_CACHE_BF16 = (
    model_plan.value("msa_prefill_page_cache_bf16") == "1"
)
# With msa_prefill_row_split=<n> (1 = off), prefill-sized calls
# run each group's scores, softmax and p @ v in `n` independent parts of the
# tile's query heads, so one part's softmax can be scheduled beside the next
# part's QK matmul. Rows are independent: the results are bitwise the same.
# With msa_prefill_block_q=8 (default 16), prefill-sized calls
# tile 8 tokens instead of 16: half the rows a group, each over a smaller page
# union. Not bitwise: a row's scores then sit in other columns of the step, so
# sums over them may round in another order.
PREFILL_BLOCK_Q = int(model_plan.value("msa_prefill_block_q") or 0)
# msa_prefill_pages_per_step=<n> (default 16): pages a prefill
# group holds (a tile's union runs in ceil(union / n) groups). Not bitwise
# when it changes how a tile's pages split into groups.
PREFILL_PAGES_PER_STEP = int(
    model_plan.value("msa_prefill_pages_per_step") or 0
)
PREFILL_ROW_SPLIT = int(model_plan.value("msa_prefill_row_split") or 1)
if PREFILL_PAGE_CACHE_SLOTS:
    logger.info(
        "msa_prefill_page_cache=%d: 4-bit MSA prefill attention "
        "page cache of %d slots.",
        PREFILL_PAGE_CACHE_SLOTS,
        PREFILL_PAGE_CACHE_SLOTS,
    )
if PAGE_CACHE_TILE_PAGES != 32:
    logger.info(
        "msa_prefill_page_cache_tile_pages=%d: MSA prefill page cache "
        "sorts %d entries of each tile union.",
        PAGE_CACHE_TILE_PAGES,
        PAGE_CACHE_TILE_PAGES,
    )
if PREFILL_PAGE_CACHE_BF16:
    logger.info(
        "msa_prefill_page_cache_bf16=1: MSA prefill attention page "
        "cache unpacked to bf16 once per call."
    )
if PREFILL_BLOCK_Q:
    logger.info(
        "msa_prefill_block_q=%d: MSA prefill attention tiles of %d tokens.",
        PREFILL_BLOCK_Q,
        PREFILL_BLOCK_Q,
    )
if PREFILL_PAGES_PER_STEP:
    logger.info(
        "msa_prefill_pages_per_step=%d: MSA prefill attention groups of "
        "%d pages.",
        PREFILL_PAGES_PER_STEP,
        PREFILL_PAGES_PER_STEP,
    )
if PREFILL_ROW_SPLIT != 1:
    logger.info(
        "msa_prefill_row_split=%d: MSA prefill attention groups run "
        "in %d parts of the query heads.",
        PREFILL_ROW_SPLIT,
        PREFILL_ROW_SPLIT,
    )
if model_plan.value("msa_prefill_widths"):
    logger.info(
        "msa_prefill_widths: MSA prefill attention step widths %s.",
        PREFILL_STEP_WIDTHS,
    )
elif PREFILL_STEP_WIDTHS != _STEP_WIDTHS:
    logger.info(
        "msa_prefill_width12=1: MSA prefill attention step widths %s.",
        PREFILL_STEP_WIDTHS,
    )
# Tiles per grid step: a step runs the groups of this many tiles in a loop.
# One step per group paid a per-step cost worth ~2-3% of the call (pool48
# selections, 1-2 groups a tile; bench j-caec1354).
TILES_PER_STEP = 4
# `pair` decode calls (`_chunked_call`, msa_decode_pair4): up to 24 tiles a
# grid step (one KV head of a 192-token bucket), fewer grid steps (bench:
# -1.3..-2.7% at 32..512 tokens).
DECODE_TILES_PER_STEP = 24
# msa_decode_pair8 `pair` decode calls: up to 64 tiles a grid step (one KV
# head of a 512-token bucket), fewer grid steps (bench: -1.3..-2.7% at 32..512
# tokens for 24 a step against 4). Past 24 tiles a head (from 200 tokens),
# steps of 36 / 56-tile heads no longer split into 18 / 14 tiles (sets of 4
# and a tail of 2): kernel bench, DCP 8 one-call region, 48 a step against 24:
# 288 tokens -5.0%, 384 -1.9%, 448 -7.2%. 64 against 48 changes only heads of
# more than 48 tiles (448..512 tokens): one step a head, so a 448-token head
# runs 7 sets of 8 instead of two 28-tile steps of 3 sets and a tail of 4
# (-7.5%), and 480 / 512-token heads take eight tiles a body (-9.7 / -9.8%).
DECODE_TILES_PER_STEP_PAIR8 = 64
_TABLE_ROW = 128  # words per table row copy (the 1D table's tile)
# Groups whose pages are in flight ahead of the running one: 4-bit groups
# (a page and a scale page each) gain from 2 (bench j-caec1354: c64 shared
# 2206 -> 2026, forced 2150 -> 2075 us per call), 8/16-bit ones do not.
_FP4_PREFETCH = 2
# Page copies a group's start loop issues per iteration (`_kernel`).
_START_UNROLL = 4
_LOG2_E = math.log2(math.e)
_LN_2 = math.log(2.0)


def _fp4_rows(kv_ref) -> jax.Array:
    """Unscaled bf16 rows ``[S, 2D]`` of a 4-bit page, as `msa_attention._fp4_page`."""
    words = kv_ref.bitcast(jnp.uint32)[0, :, 0, :]
    return pltpu.bitcast(words, jnp.int4).astype(jnp.bfloat16)


def _fp4_scales(scale_ref, k_row, v_row):
    """K / V scales of a page as `msa_attention._fp4_page` reads them."""
    if isinstance(k_row, int):
        page = scale_ref[0]
        sk, sv = page[k_row : k_row + 1], page[v_row : v_row + 1]
    else:
        sk = scale_ref[0, pl.ds(k_row, 1), :]
        sv = scale_ref[0, pl.ds(v_row, 1), :]
    return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(jnp.isfinite(sv), sv, 0.0)


def _fp4_kv_words(kv_ref, mode: str):
    """K and V words ``[S / 8, D]`` u32 of a 4-bit page ``[1, S / 8, 4, 2D]``
    (`_fp4_ints`' rows, unbitcast), read through a 2D view of the page so
    no vector relayout assembles the rows (K16 "rl<mode>")."""
    words = kv_ref.bitcast(jnp.uint32)
    rows, width = words.shape[1], words.shape[3]
    half = width // 2
    if mode == "2":  # [S / 8, 2D] view
        w = words.reshape(rows, width)[...]
        return w[:, :half], w[:, half:]
    # "s": [S / 4, D] view, K rows even, V rows odd (sublane-strided loads)
    flat = words.reshape(rows * 2, half)
    return flat[pl.ds(0, rows, stride=2), :], flat[pl.ds(1, rows, stride=2), :]


def _fp4_ints(kv_ref) -> jax.Array:
    """Int4 rows ``[S, 2D]`` of a 4-bit page in slot order (unscaled)."""
    words = kv_ref.bitcast(jnp.uint32)[0, :, 0, :]
    return pltpu.bitcast(words, jnp.int4)


# `prefill_precision_levers` "pv8": V enters the MXU as its exact int4 values
# in fp8, and the probabilities carry the V scale times _PV8_UNIT (lifting
# p * scale out of fp8's subnormal range), capped so that p * scale * unit
# stays within fp8's range (V scales above _FP8_MAX / _PV8_UNIT = 7, |v| ~ 50,
# would saturate); the output divides the unit out.
_PV8_UNIT = 64.0
_FP8_MAX = 448.0
PREFILL_PRECISION_SLOT = "msa_prefill_precision"
_PRECISION_LEVERS = ("qk8", "pv8")
# msa_prefill_fp8_opt levers of 8-bit (fp8) pages on the
# transposed prefill path (`_kernel.attend_t`), default off, not bitwise:
# "exp16": p = exp2(s - m) in bf16 (p enters p @ v in bf16 anyway; l sums the
# rounded p in f32). Standalone fp8 calls on served DCP 2 selections, block_q
# 32 and 32-page groups: -2.6% (8,192 tokens), out rel-rms 3e-3 (j-662afb0e).
FP8_OPT_SLOT = "msa_prefill_fp8_opt"
# "bias": the per-score cmp + select page mask becomes a lane-row add (0 or
# -inf per token, from the page's hit / limit) on fully visible or unseen
# pages; only a page some token sees in part (its local page) or an empty
# slot keeps the select, under a scalar branch. Bitwise (finite pages).
# "lanemask": the page mask compared once per 128-lane vreg of rows (4 heads
# x 32 tokens at block_q 32) and reused by every head group (bitwise).
# "vt": each page's V rows transposed as they unpack, so p @ v runs as
# v^T [D, keys] @ p [keys, rows] with no transposed operand in the dot.
# "lmxu": the softmax row sums come out of the p @ v dot (8 rows of ones
# under v^T) instead of a VALU add per score vreg; l sums the bf16 p the dot
# multiplies.
# "mdot": no per-score running max or subtraction. The group's shift m comes
# from a small dot of the queries with the group's first page (its keys past
# the visible slots zeroed): m = max(m_prev, max of those raw scores +
# _MDOT_HEADROOM), rounded to bf16, and the main QK dot runs on a 256-wide
# contraction whose extra column is 1 for every key and -m for every row, so
# it yields s - m directly. Exact softmax for any m; f32 / bf16 keep p in
# range while the true row max stays within ~2^7 of m.
# "msub": the same first-page shift, subtracted per score on the VALU (128-wide
# contraction); only the per-score running max goes.
_FP8_LEVERS = ("exp16", "bias", "lanemask", "vt", "lmxu", "mdot", "msub")
_MDOT_HEADROOM = 16.0


def fp8_prefill_levers(spec: str | None = None) -> frozenset:
    """Levers of ``model_plan.value("msa_prefill_fp8_opt")`` (or `spec`); read
    when the program is traced."""
    if spec is None:

        spec = model_plan.value("msa_prefill_fp8_opt")
    levers = frozenset(x.strip() for x in spec.replace("/", ",").split(",") if x.strip())
    bad = levers - set(_FP8_LEVERS)
    if bad:
        raise ValueError(f"{FP8_OPT_SLOT}: unknown levers {sorted(bad)}")
    if levers:
        _proof(FP8_OPT_SLOT, f"fp8 MSA prefill attention levers {sorted(levers)}")
    return levers


def prefill_precision_levers(spec: str | None = None) -> frozenset:
    """Levers of ``model_plan.value("msa_prefill_precision")`` (or `spec`) for
    4-bit prefill calls with the page cache; read when the program is traced."""
    if spec is None:

        spec = model_plan.value("msa_prefill_precision")
    levers = frozenset(x.strip() for x in spec.replace("/", ",").split(",") if x.strip())
    bad = levers - set(_PRECISION_LEVERS)
    if bad:
        raise ValueError(f"{PREFILL_PRECISION_SLOT}: unknown levers {sorted(bad)}")
    if levers:
        _proof(PREFILL_PRECISION_SLOT, f"MSA prefill attention levers {sorted(levers)}")
    return levers


# Max-free softmax (msa_max_free=1, default off): q and k come
# out of per-head RMS norms (weight 1 + w; partial RoPE and the 4-bit Hadamard
# rotation keep norms), so |q . k| * sm_scale <= sqrt(D) * max|1 + w_q| *
# max|1 + w_k| (times the cache's key rounding), a bound the model computes
# from its loaded weights (`MiniMaxM3SparseAttention.score_bound`) and hands
# to `configure_max_free`. Under `_MAX_FREE_SCORE_BOUND` the kernels take
# p = exp2(s) against 0 instead of a running max: p never overflows (exp(75)
# leaves e^13 of f32 range for a tile's sum and p @ v), a seen row's largest p
# stays a normal float, and the max reduction, the rescale of l / acc and the
# m scratch traffic all go. Read when a program is traced (after load).
MAX_FREE_SLOT = "msa_max_free"
MXU_MASK_SLOT = "msa_mxu_mask"
_MAX_FREE_SCORE_BOUND = 75.0
MAX_FREE = False
# The score bound `MAX_FREE` holds under (None while off): |s| <= SCORE_BOUND.
SCORE_BOUND = None
# With max-free (and msa_mxu_mask=1), `_kernel.attend_t` takes
# each token's mask from the QK matmul: the keys carry a head_dim-wide column
# block that is -_MASK_BIAS where a token does not see the key, the queries a
# one-hot of their token there. Needs max-free: against a running max a row
# that sees nothing would exponentiate -_MASK_BIAS - _MASK_VALUE.
MXU_MASK = False
# Max-free softmax for kernels whose queries stay bf16 (`msa_prefill_pairs`):
# the bound without the "qk8" queries' rounding, so a model whose fp8-query
# tiles keep the running max can still run them max-free.
MAX_FREE_BF16_QUERIES = False
_MASK_BIAS = 1e30
# Key norm of the cached keys over the exact ones', per KV cache dtype
# (`key_rounding`): e4m3 rounds at most 1/16; int4 rows of a Hadamard-rotated
# vector carry ~12 % rounding, taken as 1.25 (a heuristic margin: the worst
# case, every other element half a step off, is 1.476).
KEY_ROUNDING = {"int4": 1.25, "fp8": 1.0625, "bf16": 1.0}
# fp8 queries ("qk8" of `prefill_precision_levers`) round q by at most 1/16.
_QK8_ROUNDING = 1.0625


def score_bound(
    q_norm_weight, k_norm_weight, head_dim: int, key_rounding: float = 1.0
) -> float:
    """``|q . k| * head_dim**-0.5`` bound (natural log units) for per-head
    Gemma RMS norms of weights `q_norm_weight` / `k_norm_weight` (applied as
    ``1 + w``): ``sqrt(D) * max|1 + w_q| * max|1 + w_k| * key_rounding``.
    Takes numpy arrays, torch tensors or jax arrays."""
    import numpy as np

    def gain(w):
        if hasattr(w, "detach"):  # torch
            w = w.detach().float().cpu().numpy()
        return float(np.max(np.abs(1.0 + np.asarray(w, np.float32))))

    return head_dim**0.5 * gain(q_norm_weight) * gain(k_norm_weight) * key_rounding


def configure_max_free(
    bound: float,
    enabled: bool | None = None,
    mxu_mask: bool | None = None,
    bf16_query_bound: float | None = None,
) -> bool:
    """Sets `MAX_FREE` (and `MXU_MASK`) for a loaded model whose largest score
    bound (natural log units, every layer, after its keys' cache rounding) is
    `bound`, and returns `MAX_FREE`. `enabled` / `mxu_mask` default to
    ``model_plan.value("msa_max_free")`` / ``..._MXU_MASK``; a bound past
    `_MAX_FREE_SCORE_BOUND` refuses (keeps the running max).
    `MAX_FREE_BF16_QUERIES` takes `bf16_query_bound` (the bound without any
    fp8 query rounding; default `bound`)."""
    global MAX_FREE, MXU_MASK, MAX_FREE_BF16_QUERIES, SCORE_BOUND
    if enabled is None or mxu_mask is None:

        if enabled is None:
            enabled = model_plan.value("msa_max_free")
        if mxu_mask is None:
            mxu_mask = model_plan.value("msa_mxu_mask")
    # msa_max_free_bound (default 75): the largest accepted
    # score bound. exp(75) leaves e^13 of f32 range; a 2048-key row sum (e^7.6)
    # times |v| <= ~50 (e^3.9) needs e^11.5, so bounds up to ~76.5 + margin are
    # still safe (MiniMax-M3.1 loads at 76.7).
    limit = float(model_plan.value("msa_max_free_bound"))
    MAX_FREE = bool(enabled) and bound <= limit
    SCORE_BOUND = float(bound) if MAX_FREE else None
    MXU_MASK = MAX_FREE and bool(mxu_mask)
    if bf16_query_bound is None:
        bf16_query_bound = bound
    MAX_FREE_BF16_QUERIES = bool(enabled) and bf16_query_bound <= _MAX_FREE_SCORE_BOUND
    if enabled:
        if MAX_FREE:
            msg = (
                f"{MAX_FREE_SLOT}=1: MSA score bound {bound:.1f} <= "
                f"{limit:.1f}, max-free softmax on (MXU mask {MXU_MASK})."
            )
        else:
            msg = (
                f"{MAX_FREE_SLOT}=1 refused: MSA score bound {bound:.1f} > "
                f"{limit:.1f}; keeping the running max."
            )
        if MAX_FREE_BF16_QUERIES != MAX_FREE:
            msg += (
                f" bf16-query kernels: bound {bf16_query_bound:.1f}, max-free "
                f"{'on' if MAX_FREE_BF16_QUERIES else 'refused'}."
            )
        logger.warning(msg)
        print(msg, flush=True)  # workers may log nowhere
    return MAX_FREE


K1_SLOT = "msa_prefill_k1"
# K1 levers ("+"-separated; "1" = `_K1_DEFAULT`):
#   split<N>: 4-bit max-free prefill groups wider than N pages run their
#     softmax in ceil(W / N) equal page chunks, the chunks' p @ v and row
#     sums added in order: shorter live ranges than one [rows, W * S] score
#     slab (fewer spills). Same values; bitwise on TPU7x (bench k1 b1/b2).
#   w56: head-parallel prefill calls whose dcp_hp_prefill_config
#     gives no widths run 64-page groups at widths 4/8/16/24/32/40/48/56/64
#     instead of 4/8/16/24/32/48/64 (`msa_dcp_heads.hp_prefill_kernel_kwargs`):
#     fewer empty score columns for 33-56-page unions. Bitwise (b2).
_K1_DEFAULT = "split32+w56"
K1_HP_WIDTHS = (4, 8, 16, 24, 32, 40, 48, 56)


def k1_levers(spec: str | None = None) -> frozenset:
    """msa_prefill_k1 (or `spec`; read when a program is
    traced): empty when unset or "0", else ``{"k1", <levers>}``."""
    if spec is None:
        spec = model_plan.value(K1_SLOT)
    spec = spec.strip()
    if spec in ("", "0"):
        return frozenset()
    if spec == "1":
        spec = _K1_DEFAULT
    levers = {x.strip() for x in spec.split("+") if x.strip()}
    for x in levers:
        if x != "w56" and not re.fullmatch(r"split\d+", x):
            raise ValueError(f"{K1_SLOT}={spec!r}: unknown lever {x!r}")
    _proof(K1_SLOT, f"MSA prefill attention K1 levers {sorted(levers)}")
    return frozenset({"k1"} | levers)


K16_SLOT = "msa_prefill_k16"
# K16 levers ("+"-separated; "1" = `_K16_DEFAULT`) of 4-bit max-free prefill
# calls (K1's path), default off (off = the K1 / incumbent code, bit for bit):
#   pw: a group runs its pages in a loop of `c<N>`-page chunks (default 2)
#     up to its page count, `u<N>` chunks per iteration (default 1), instead
#     of one unrolled body per step width: the softmax state (row-sum lane
#     partials and p @ v) is a loop carry of [rows, S + D] f32, not a
#     [rows, W * S] score slab (fewer spills), and no column past the group's
#     last chunk is computed (no width padding). Same per-score ops; sums in
#     page order, p @ v added per chunk (f32 rounding apart from K1).
#   rls: page words read through a [S / 4, D] u32 view of the page (K rows
#     even, V rows odd, sublane-strided loads) instead of the [S / 8, 1, 2D]
#     bitcast, whose rows a vector relayout assembled (~36 VALU ops a page in
#     the LLO). Same values (bit for bit); also in the width bodies. "rl2":
#     a [S / 8, 2D] view (does not remove the relayout; reference).
#   pv1: width bodies run p @ v one dot a page, added in a chain (the MXU
#     accumulates in its result buffer: 16 fewer pops and adds a page), in
#     `a<N>` independent chains (default 1). f32 rounding apart.
#   one: one width body serves single and carried groups (which branch at
#     its end on a run-time bool): half the code, same values.
#   w4: head-parallel prefill calls whose dcp_hp_prefill_config
#     gives no widths run widths 4, 8, ..., 60 (`K16_HP_WIDTHS`, with "one"
#     about K1's code size): less width padding.
#   pg: width bodies written page by page (reference; the LLO scheduler
#     reorders it the same).
#   nop: timing probe only (wrong outputs): groups do no attention work.
#   s<N>: K1 split size N instead of 32.
#   k<N>: head-parallel prefill calls with a page cache use N slots
#     (`msa_dcp_heads.hp_prefill_kernel_kwargs`): calls whose distinct pages
#     overflow 1024 slots stream every group's pages (bench mb4: +1.0-1.4 ms
#     per 4096-row call at 186K / 336K deep layers); 2048 slots (40 MB VMEM)
#     keep most of them cached, 2560 (~51 MB, VMEM limit 63 MB) more (mb6). Same values.
#   r<N>: prefetch N groups ahead (default `_FP4_PREFETCH`) when streaming.
#   nopd: as nop and no streaming copies either (probe).
#   t<N>: split width bodies run their last N pages as their own chunk.
#   pp (with pw): software-pipelined page loop (chunk i + 1's scores beside
#     chunk i's p @ v).
_K16_DEFAULT = "rls+one+k2560"
K16_HP_WIDTHS = tuple(range(4, 64, 4))


def k16_levers(spec: str | None = None) -> frozenset:
    """msa_prefill_k16 (or `spec`; read when a program is
    traced): empty when unset or "0", else ``{"k16", "k16:<lever>"...}``."""
    if spec is None:
        spec = model_plan.value(K16_SLOT)
    spec = spec.strip()
    if spec in ("", "0"):
        return frozenset()
    if spec == "1":
        spec = _K16_DEFAULT
    levers = {x.strip() for x in spec.split("+") if x.strip()}
    for x in levers:
        if x not in ("pw", "pp", "pg", "one", "w4", "rl2", "rls", "pv1", "nop", "nopd") and not re.fullmatch(
            r"[cuatsrk]\d+", x
        ):
            raise ValueError(f"{K16_SLOT}={spec!r}: unknown lever {x!r}")
    _proof(K16_SLOT, f"MSA prefill attention K16 levers {sorted(levers)}")
    return frozenset({"k16"} | {"k16:" + x for x in levers})


def _k16_int(precision: frozenset, key: str, default: int) -> int:
    return next(
        (int(x[5:]) for x in precision if x.startswith("k16:" + key) and x[5:].isdigit()),
        default,
    )


def max_free_levers() -> frozenset:
    """``{"maxfree"[, "mxumask"]}`` per the configured state (empty when off),
    for a kernel's `precision`; read when the program is traced."""
    if not MAX_FREE:
        return frozenset()
    _proof(MAX_FREE_SLOT, "MSA attention softmax with no running max")
    if MXU_MASK:
        _proof(MXU_MASK_SLOT, "MSA prefill attention mask from the QK matmul")
        return frozenset(("maxfree", "mxumask"))
    return frozenset(("maxfree",))


def _packed_sort_fits(n: int, cache_size: int, key_bound: int) -> bool:
    """Whether `_page_cache`'s packed sorts of `n` entries fit 31 bits."""
    pos_bits = max(1, (n - 1).bit_length())
    slot_bits = (cache_size + 1).bit_length()
    return (key_bound + 1) << pos_bits < 1 << 31 and pos_bits + slot_bits <= 31


def _page_cache(
    pages: jax.Array,
    num_tiles: int,
    cache_size: int,
    width: int = 0,
    mode: str = "",
    key_bound: int = 0,
) -> jax.Array:
    """A call's unions (`msa_attention._work_list`: `num_tiles` rows, ``-1``
    padded) -> ``[unions' cache slots | distinct keys (cache_size) | count |
    fits]``: each union entry's slot among the call's distinct page keys
    (``-1`` for padding; the key itself when they do not all fit), the first
    `cache_size` distinct keys ascending, their count, and whether they all
    fit. Only the first `width` (default `PAGE_CACHE_TILE_PAGES`) of each
    union are sorted (a call with a wider union streams). Sorts only, no
    gather or scatter.

    `mode` (msa_page_cache_sort) changes only how the sorts
    run: "unstable" drops their stability (equal keys get equal slots in any
    order); "packed" sorts one int32 per entry, the key (``< key_bound``,
    padding as ``key_bound``) above the entry position and the position above
    ``slot + 1`` (clamped at ``cache_size + 1``: past it the call streams and
    the slots are not used); "packed_search" finds the distinct keys by a
    binary search of the slot counts instead of a sort; "packed_batched"
    runs the packed distinct-key sort and the packed inverse-permutation sort
    (independent of each other) as one batched sort of two rows, so the call
    waits for two sort latencies instead of three. Callers check
    `_packed_sort_fits` for the packed modes. The table is the same bit for
    bit."""
    rows = pages.reshape(num_tiles, -1)
    width = min(width or PAGE_CACHE_TILE_PAGES, rows.shape[1])
    head = rows[:, :width].reshape(-1)
    packed_modes = ("packed", "packed_search", "packed_batched")
    if mode in packed_modes:
        n = head.shape[0]
        pos_bits = max(1, (n - 1).bit_length())
        slot_bits = (cache_size + 1).bit_length()
        no_page = key_bound
        key = jnp.where(head < 0, no_page, head)
        position = jnp.arange(n, dtype=jnp.int32)
        packed = jax.lax.sort((key << pos_bits) | position, is_stable=False)
        key = packed >> pos_bits
        position = packed & ((1 << pos_bits) - 1)
    else:
        no_page = msa_attention._NO_PAGE
        key = jnp.where(head < 0, no_page, head)
        position = jnp.arange(key.shape[0], dtype=jnp.int32)
        key, position = jax.lax.sort(
            (key, position), num_keys=1, is_stable=mode != "unstable"
        )
    new = jnp.concatenate([key[:1] != no_page, key[1:] != key[:-1]])
    new = new & (key != no_page)
    slot = jnp.cumsum(new, dtype=jnp.int32) - 1
    num_distinct = slot[-1] + 1
    by_position = None
    if mode == "packed_batched":
        # Both rows are non-negative int32 below 2^31 (`_packed_sort_fits`).
        both = jax.lax.sort(
            jnp.stack(
                [
                    jnp.where(new, key, no_page),
                    (position << slot_bits)
                    | jnp.minimum(slot + 1, cache_size + 1),
                ]
            ),
            dimension=1,
            is_stable=False,
        )
        distinct = both[0, :cache_size]
        distinct = jnp.pad(
            distinct,
            (0, cache_size - distinct.shape[0]),
            constant_values=no_page,
        )
        by_position = both[1]
    elif mode == "packed_search":
        # Slot counts ascend: the j-th distinct key is the first entry whose
        # slot reaches j.
        nth = jnp.arange(cache_size, dtype=jnp.int32)
        at = jnp.searchsorted(slot, nth, side="left", method="scan")
        distinct = jnp.where(
            nth < num_distinct, key[jnp.minimum(at, key.shape[0] - 1)], no_page
        )
    else:
        distinct = jax.lax.sort(
            jnp.where(new, key, no_page), is_stable=mode == ""
        )[:cache_size]
        distinct = jnp.pad(
            distinct,
            (0, cache_size - distinct.shape[0]),
            constant_values=no_page,
        )
    if mode in packed_modes:
        if by_position is None:
            by_position = jax.lax.sort(
                (position << slot_bits) | jnp.minimum(slot + 1, cache_size + 1),
                is_stable=False,
            )
        slot = (by_position & ((1 << slot_bits) - 1)) - 1
    else:
        _, slot = jax.lax.sort(
            (position, slot), num_keys=1, is_stable=mode != "unstable"
        )
    slot = jnp.where(head < 0, -1, slot).reshape(num_tiles, width)
    slot = jnp.pad(slot, ((0, 0), (0, rows.shape[1] - width)), constant_values=-1)
    fits = (num_distinct <= cache_size) & jnp.all(rows[:, width:] < 0)
    return jnp.concatenate(
        [
            jnp.where(fits, slot.reshape(-1), pages),
            jnp.where(distinct == no_page, 0, distinct),
            jnp.minimum(num_distinct, cache_size)[None],
            fits.astype(jnp.int32)[None],
        ]
    ).astype(jnp.int32)


def _page_cache_tables(
    unions: jax.Array,
    num_tiles: int,
    cache_size: int,
    key_bound: int,
    tile_pages: int = 0,
) -> jax.Array:
    """`_page_cache` of each call's unions ``[calls, union entries]``, the
    first `tile_pages` (default `PAGE_CACHE_TILE_PAGES`) of each tile union
    sorted, with the sort mode of msa_page_cache_sort and, with
    msa_page_cache_widths, the narrowest table width that holds
    every call's widest tile union (a `lax.switch` in the same program; a
    union never passes the width its branch sorts, so every branch's table
    is the full width's)."""

    full = min(tile_pages or PAGE_CACHE_TILE_PAGES, unions.shape[1] // num_tiles)
    mode = model_plan.value("msa_page_cache_sort").strip().lower()
    if mode not in ("", "unstable", "packed", "packed_search", "packed_batched"):
        raise ValueError(f"msa_page_cache_sort={mode!r}")
    spec = model_plan.value("msa_page_cache_widths").replace(",", "/")
    widths = sorted({int(w) for w in spec.split("/") if w.strip()})
    widths = [w for w in widths if 0 < w < full] + [full]
    if mode in ("packed", "packed_search", "packed_batched") and not _packed_sort_fits(
        num_tiles * full, cache_size, key_bound
    ):
        mode = "unstable"
    if mode:
        _proof(
            "msa_page_cache_sort",
            f"MSA prefill page cache table sorts {mode}",
        )
    if len(widths) > 1:
        _proof(
            "msa_page_cache_widths",
            f"MSA prefill page cache table widths {widths} by widest union",
        )

    def build(w):
        return jax.vmap(
            functools.partial(
                _page_cache,
                num_tiles=num_tiles,
                cache_size=cache_size,
                width=w,
                mode=mode,
                key_bound=key_bound,
            )
        )

    if len(widths) == 1:
        return build(full)(unions)
    rows = unions.reshape(unions.shape[0], num_tiles, -1)
    # Unions are -1 past their pages: a width holds every union when nothing
    # past it is a page.
    branch = sum(
        jnp.any(rows[:, :, w:] >= 0).astype(jnp.int32) for w in widths[:-1]
    )
    return jax.lax.switch(branch, [build(w) for w in widths], unions)


def _kernel(
    # Scalar prefetch
    work_page_ref,  # tile page key unions (`msa_attention._work_list`)
    work_meta_ref,  # [groups] union row << _ROW_SHIFT | last and first bits
    work_count_ref,  # [groups] pages in the group (its first slots)
    page_table_ref,  # page key -> physical page
    head_ref,  # [2] KV head of the cache rows, block of query heads
    tile_offset_ref,  # [1] the call's first tile (read by the index maps only)
    # In
    q_ref,  # [H, Bq, D]
    selected_ref,  # [Bq, K] page keys, -1 padded
    local_page_ref,  # [Bq, 1]
    local_limit_ref,  # [Bq, 1] visible slots of the local page
    kv_hbm_ref,  # [pages, S / p, p, G * 2D] the whole cache, in HBM
    *refs,  # [scale pages (4-bit)], [aliased out, lse], out, lse, m, l, acc,
    # page buffers, semaphores, [scale buffers, semaphores (4-bit)]
    sm_scale: float,
    aliased: bool = False,
    fp4_rows: (
        tuple[int | jax.Array, int | jax.Array] | tuple[str, int] | str | None
    ) = None,
    block_start_ref=None,
    tiles_per_step: int = 1,
    groups_per_tile: int = 1,
    transposed: bool = False,
    step_widths: tuple[int, ...] = _STEP_WIDTHS,
    cache_ref=None,
    pages_per_step: int = msa_attention.DEFAULT_PAGES_PER_STEP,
    bf16_cache: bool = False,
    row_split: int = 1,
    tiles_per_head: int = 0,
    precision: frozenset = frozenset(),
    pair: bool | int = False,  # True or N: up to N tiles a body (`_pair_loop`)
    table_rows=None,
    carry_full_width: bool = False,
    sorted_sets: bool = False,
    tile_done=None,
    page_ids=None,
    first_copies: str = "",
    packed_ids: bool = False,
    lean: bool = False,
    q_ready=None,
    lse_heads: bool = False,
    table_copy=None,
    heads_per_step: int = 1,
    head_order: bool = False,
    step0_rest=None,
):
    """`msa_attention._kernel_v2` that also writes ``lse = m + log(l)``
    (``-inf`` for a row that sees no slot; its output is 0). Scores, the
    running max ``m`` and ``l`` are in log2 units (scaled by ``sm_scale *
    log2(e)``): exp2 needs no multiply per score. 4-bit caches fold the scale
    into the K scales of the score columns; others into the queries, which
    then round to bf16 once more before the QK dot (an XLA multiply of the
    whole head-major query outside the kernel was not fused, ~40 us per layer
    in the c4 twin, j-18e7ec75).

    Each group copies a later group's pages into a free slot of the page
    ring itself, one loop iteration per page it holds: unrolled
    per-slot copies run predicated, so every step paid all slots' address
    arithmetic and checks (~800 scalar bundles of a ~2,200-bundle 4-page
    step in the LLO).

    A tile of one group (its first and last) runs a plain softmax that
    keeps nothing in the m / l / acc scratch, and a tile with no page only
    writes its zero output. With `carry_full_width`, the groups of a tile of
    several run at the full width only: half the step bodies, so less code to
    fetch into instruction memory on every call (decode).

    A 4-bit cache (`fp4_rows`: K / V scale-page rows, static or run-time
    scalars, or ``"head"`` for rows ``2k, 2k + 1`` of the cache-row KV head
    ``k``, or ``("head", row0)`` for rows ``row0 + 2k, row0 + 2k + 1``)
    copies each page's scale page beside it.

    `tile_done(tile)` (not with `pair`) runs after a tile's last group, once
    its output and lse rows are written.

    `first_copies` (streamed pages without a page cache, not with `pair`):
    "start" only starts the page copies of the call's first groups (those
    the first group starts before its own wait) and returns; "started": a
    call with "start" ran before this one, so the first group does not
    start them. A caller then overlaps their latency with its own work.

    `page_ids` ``(ids_ref, ok)`` (streamed pages, not with `pair`): when the
    scalar `ok` holds, a group's pages are ``ids_ref`` at its union slots
    (`_work_list_kernel`'s `page_ids`) and `table_rows` is not used.

    `lean` as `_pair_loop`'s. `packed_ids` (with `pair`): each union slot
    holds its key and page (`_pack_id`); `page_table_ref` is not read.

    Grid step ``b`` runs the groups ``block_start_ref[b] ..
    block_start_ref[b + 1] - 1`` of its `tiles_per_step` tiles in a loop
    (the last entry is the call's group count); the query, selection and
    output blocks hold those tiles.

    With `tiles_per_head`, the call's tiles run over every KV head
    (`_one_call_heads`): a group's cache-row KV head is its tile //
    `tiles_per_head`, not `head_ref[0]`; with `heads_per_step` > 1 a grid
    step's blocks hold that many heads' rows (`_attention_call`). With
    `head_order`, the call's KV head ``h`` is cache-row head ``head_ref[2 +
    h]``: the caller's heads come in that order.

    With `table_rows` ``(rows_ref, sems, window_ref)`` (streamed pages),
    `page_table_ref` is the table outside SMEM (a whole table in SMEM costs
    its scalar prefetch on every call: ~8.5 us for 512 KiB, the 4-bit decode
    call's fixed cost). A group copies the table words its pages need into
    SMEM ``rows_ref`` slot ``w % len(sems)`` a group before starting its page
    copies: one window of `pages_per_step` 128-word rows from its first
    page's row when its last page's falls in it (the union is sorted by key;
    ``window_ref`` notes which, and where it starts), else one row a page."""
    assert q_ready is None or pair, "q_ready: `_pair_loop` waits for the query block"
    assert step0_rest is None or pair, "step0_rest: `_pair_loop` waits for it"
    assert not lse_heads or not transposed, "lse_heads: rows on sublanes (`attend`)"
    fp4 = fp4_rows is not None
    assert heads_per_step == 1 or lse_heads, "several heads a step: lse_heads"
    # `bf16_cache`: the last scratch is the cache's pages unpacked to bf16,
    # [cache_size, S, 2D]; filled after the cache, read when it is in use.
    bfc_ref = refs[-1] if bf16_cache else None
    if bf16_cache:
        refs = refs[:-1]
    tail = refs[len(refs) - (9 if fp4 else 7) :]
    o_ref, lse_ref, m_ref, l_ref, acc_ref, buf_ref, sem_ref = tail[:7]
    scale_hbm_ref = refs[0] if fp4 else None
    scale_buf_ref, scale_sem_ref = tail[7:] if fp4 else (None, None)
    # `cache_ref` (4-bit prefill, `PREFILL_PAGE_CACHE_SLOTS`): ``[distinct page
    # keys (cache_size) | count | fits]``; the unions then hold cache slots.
    cached = cache_ref is not None
    ring = sem_ref.shape[0] - (1 if cached else 0)  # prefetched groups + running
    if cached:
        cache_size = cache_ref.shape[0] - 2
        num_cached = cache_ref[cache_size]
        use_cache = cache_ref[cache_size + 1] != 0
    num_groups = block_start_ref[pl.num_programs(0)]
    # `precision` levers (4-bit pages, `prefill_precision_levers`).
    qk8 = fp4 and "qk8" in precision
    pv8 = fp4 and "pv8" in precision
    exp16_t = not fp4 and "exp16" in precision
    bias_t = not fp4 and "bias" in precision
    lanemask_t = not fp4 and "lanemask" in precision
    lmxu_t = not fp4 and "lmxu" in precision
    vt_t = not fp4 and ("vt" in precision or lmxu_t)
    out_unit = 1.0 / _PV8_UNIT if pv8 else 1.0
    # Max-free softmax (`max_free_levers`): p = exp2(s) against 0, no m.
    # "pv8" calls keep the running max: their p enters an fp8 dot (max 448).
    max_free = "maxfree" in precision and not pv8
    # mdot / msub shift by the first page's max; max-free has no max to shift.
    mdot_t = not fp4 and "mdot" in precision and not max_free
    msub_t = not fp4 and "msub" in precision and not mdot_t and not max_free
    # A first-page shift may sit above a row's max: l can be below 1.
    mshift_t = mdot_t or msub_t
    mxu_mask_on = max_free and "mxumask" in precision
    # K1 levers (`k1_levers`) of 4-bit max-free calls.
    k1_split = next(
        (int(x[5:]) for x in precision if x.startswith("split")), 0
    ) if (fp4 and max_free and not pv8 and "k1" in precision) else 0
    # K16 levers (`k16_levers`), the same calls as K1's.
    k16_on = (
        fp4 and max_free and not pv8 and "k16:pw" in precision
        and row_split == 1 and not bf16_cache
    )
    k16_chunk = _k16_int(precision, "c", 2)
    k16_unroll = _k16_int(precision, "u", 1)
    k16_pp = "k16:pp" in precision
    if k16_pp:
        k16_unroll = 1
    k16_rl = (
        "2" if "k16:rl2" in precision else "s" if "k16:rls" in precision else ""
    ) if fp4 and "k16" in precision else ""
    k16_pv1 = fp4 and max_free and not pv8 and "k16:pv1" in precision
    k16_chains = _k16_int(precision, "a", 1)  # independent p @ v chains
    # "t<N>": the last N pages of a width body run as their own chunk.
    k16_tail = _k16_int(precision, "t", 0) if fp4 and max_free and not pv8 else 0
    k16_nopd = fp4 and "k16:nopd" in precision  # probe: nop without streaming DMA
    k16_nop = fp4 and ("k16:nop" in precision or k16_nopd)
    k16_pg = fp4 and max_free and not pv8 and "k16:pg" in precision
    k16_one = (
        fp4 and max_free and not pv8 and "k16:one" in precision and not bf16_cache
    )
    if k16_on and pages_per_step % (k16_chunk * k16_unroll):
        k16_on = False
    # K16 "s<N>": override K1's split size (s64 = no split for 64-page groups).
    if k1_split and _k16_int(precision, "s", 0):
        k1_split = _k16_int(precision, "s", 0)
    # The least softmax sum a tile divides by: a row that saw no slot has 0
    # (and a zero output). Against a true max a seen row's sum is >= 1;
    # against max-free's 0 it is only positive.
    denom_floor = float(jnp.finfo(jnp.float32).tiny) if max_free else 1.0

    # `table_rows`: a ring slot holds `pages_per_step` table rows, one per
    # page, or (`row_window`) the window of as many rows from the group's
    # first page's row, when its last page's falls in it.
    window = pages_per_step * _TABLE_ROW
    row_slots = table_rows[1].shape[0] if table_rows is not None else 0
    windows = page_table_ref.shape[0] >= window  # a table this small: rows only

    def row_copy(slot, at, n, start=None):
        """Copy of ``n`` table words from word `start` to word `at` of ring
        slot `slot`; with no `start`, one sized for a wait only."""
        rows_ref, sems, _ = table_rows
        dst = rows_ref.at[pl.ds(pl.multiple_of(slot * window + at, _TABLE_ROW), n)]
        src = (
            dst
            if start is None
            else page_table_ref.at[pl.ds(pl.multiple_of(start, _TABLE_ROW), n)]
        )
        return pltpu.make_async_copy(src, dst, sems.at[slot])

    def row_window(group):
        """(Whether the group's pages fit one window, its first word.) The
        union is sorted by key: its words rise unless it straddles the halves
        of a packed table."""
        base = msa_attention._slot(work_meta_ref[group], pages_per_step, 0)
        count = work_count_ref[group]
        first = work_page_ref[base]
        last = work_page_ref[base + jnp.maximum(count - 1, 0)]
        lo = page_table_lib.word_index(page_table_ref, first)
        hi = page_table_lib.word_index(page_table_ref, last)
        # Keys in both halves of a packed table: words not monotone in keys.
        one_half = lo - first == hi - last
        start = jnp.minimum(
            lo // _TABLE_ROW * _TABLE_ROW, page_table_ref.shape[0] - window
        )
        fits = (count > 0) & one_half & (hi - start < window) & windows
        return fits, start

    def copy_rows(group):
        slot = group % row_slots
        base = msa_attention._slot(work_meta_ref[group], pages_per_step, 0)
        fits, start = row_window(group)
        window_ref = table_rows[2]
        window_ref[2 * slot] = fits.astype(jnp.int32)
        window_ref[2 * slot + 1] = start
        if windows:
            pl.when(fits)(lambda: row_copy(slot, 0, window, start).start())

        @pl.when(jnp.logical_not(fits))
        def _rows():
            def one(g, carry):
                key = work_page_ref[base + g]
                word = page_table_lib.word_index(page_table_ref, key)
                row = word // _TABLE_ROW * _TABLE_ROW
                row_copy(slot, g * _TABLE_ROW, _TABLE_ROW, row).start()
                return carry

            jax.lax.fori_loop(0, work_count_ref[group], one, 0)

    def wait_rows(group, slot, fits):
        """Waits for `copy_rows` of `group`."""
        if windows:
            pl.when(fits)(row_copy(slot, 0, window).wait)

        @pl.when(jnp.logical_not(fits))
        def _rows():  # one wait per set bit of the row count
            count = work_count_ref[group]
            n = 1
            while n <= pages_per_step:
                pl.when((count & n) != 0)(row_copy(slot, 0, n * _TABLE_ROW).wait)
                n *= 2

    def row_page(slot, g, key, fits, start):
        word = page_table_lib.word_index(page_table_ref, key)
        at = slot * window + jnp.where(
            fits, word - start, g * _TABLE_ROW + word % _TABLE_ROW
        )
        return page_table_lib.from_word(page_table_ref, key, table_rows[0][at])

    def cache_head(h):
        """The cache-row KV head of the call's KV head `h`."""
        return head_ref[2 + h] if head_order else h

    def group_head(w):
        if not tiles_per_head:
            return head_ref[0]
        tile = msa_attention._meta_tile(work_meta_ref[w], groups_per_tile)
        return cache_head(tile // tiles_per_head)

    def group(
        w,
        mode="full",
        sink=None,
        q_ref=q_ref,
        o_ref=o_ref,
        lse_ref=lse_ref,
        selected_ref=selected_ref,
        local_page_ref=local_page_ref,
        local_limit_ref=local_limit_ref,
        init=True,
        step_first=None,
        head=None,
    ):
        """`init=False`: the caller's groups are each their tile's only one
        (no carried state to clear). `step_first` (the grid step's first
        tile) and `head` (the group's cache-row KV head), when the caller
        knows them, replace the divisions that find them from the meta word."""
        store_out = None

        def w_head():
            return group_head(w) if head is None else head

        if tiles_per_step > 1:
            tile = msa_attention._meta_tile(work_meta_ref[w], groups_per_tile)
            at = tile % tiles_per_step if step_first is None else tile - step_first
            if heads_per_step > 1:
                # The step's blocks hold `heads_per_step` KV heads' query
                # heads and selections: the tile's head and its row block.
                step_tiles = tiles_per_step // heads_per_step
                local_head, at = at // step_tiles, at % step_tiles
                hg = q_ref.shape[0] // heads_per_step
                heads = pl.ds(pl.multiple_of(local_head * hg, hg), hg)
                q_ref, o_ref = q_ref.at[heads], o_ref.at[heads]
                selected_ref = selected_ref.at[local_head]
                lse_ref = lse_ref.at[heads]
            else:
                step_tiles = tiles_per_step
            bq = q_ref.shape[1] // step_tiles
            start = at * bq
            rows = pl.ds(pl.multiple_of(start, bq), bq)
            q_ref = q_ref.at[:, rows, :]
            packed = _merged_store_rows(bq, o_ref.shape[0], o_ref.dtype)
            if packed > 1:

                def store_out(out, part=0, parts=1, o_rows=o_ref, start=start):
                    """`_store_unaligned_rows` of query-head part `part` of
                    `parts` (all heads by default)."""
                    n = o_rows.shape[0] // parts
                    ref = o_rows if parts == 1 else o_rows.at[pl.ds(part * n, n)]
                    _store_unaligned_rows(ref, start, bq, packed, out)

            o_ref = o_ref.at[:, rows, :]
            selected_ref = selected_ref.at[rows, :]
            local_page_ref = local_page_ref.at[rows, :]
            local_limit_ref = local_limit_ref.at[rows, :]
            if not lse_heads:
                lse_ref = lse_ref.at[:, pl.ds(at, 1)]
        else:
            at = 0
        meta = work_meta_ref[w]
        count = work_count_ref[w]
        num_heads, block_q, head_dim = q_ref.shape
        rows_per_page, packing, row_width = buf_ref.shape[-3:]
        page_size = rows_per_page * (msa_fp4.TOKENS_PER_WORD if fp4 else packing)
        half = w % ring
        first = (meta & msa_attention._FIRST_BIT) != 0
        last = (meta & msa_attention._LAST_BIT) != 0

        def stream_at(half, g):
            return (half * pages_per_step + g,) if cached else (half, g)

        # msa_whole_page_copy (r5 88791ae750): with one KV head in the cache
        # rows the slice at the head is all of them; copying whole rows drops
        # the strided source and its run-time address arithmetic.
        whole_rows = bool(model_plan.value("msa_whole_page_copy")) and (
            kv_hbm_ref.shape[-1] == row_width
        )

        def page_copies(at, sem_at, page, kv_head, n=1):
            """Copies of ``n`` pages from `page` on into buffer ``at``, each
            signalling semaphore ``sem_at``. Streaming without a page cache,
            every copy of a ring slot signals its one semaphore, so a wait sized
            to ``n`` pages waits for any ``n`` of them."""
            if whole_rows:  # one KV head: whole rows, the same bytes
                src = kv_hbm_ref.at[pl.ds(page, n)]
            else:
                src = kv_hbm_ref.at[
                    pl.ds(page, n), :, :, pl.ds(kv_head * row_width, row_width)
                ]
            copies = [pltpu.make_async_copy(src, buf_ref.at[at], sem_ref.at[sem_at])]
            if fp4:
                copies.append(
                    pltpu.make_async_copy(
                        scale_hbm_ref.at[pl.ds(page, n)],
                        scale_buf_ref.at[at],
                        scale_sem_ref.at[sem_at],
                    )
                )
            return copies

        def stream_cached():
            """Per-group streaming beside a page cache (flat buffers, one
            semaphore per slot)."""

            def start_group(group, half):
                base = msa_attention._slot(work_meta_ref[group], pages_per_step, 0)
                kv_head = group_head(group)

                def start(g, carry):
                    page = page_table_lib.load(
                        page_table_ref, work_page_ref[base + g]
                    )
                    for copy in page_copies(
                        stream_at(half, g), (half, g), page, kv_head
                    ):
                        copy.start()
                    return carry

                jax.lax.fori_loop(0, work_count_ref[group], start, 0)

            @pl.when(w == 0)
            def _first():
                for d in range(ring - 1):
                    pl.when(d < num_groups)(functools.partial(start_group, d, d))

            @pl.when(w + ring - 1 < num_groups)
            def _next():
                start_group(w + ring - 1, (w + ring - 1) % ring)

            def wait(g, carry):
                # The source only sizes the wait.
                for copy in page_copies(stream_at(half, g), (half, g), 0, 0):
                    copy.wait()
                return carry

            jax.lax.fori_loop(0, count, wait, 0)

        def stream(start_only=False):
            if cached:
                stream_cached()
                return

            def start_group(group, half, ids=False):
                """Starts `group`'s page copies; `ids`: its pages from the
                `page_ids` looked up beside the work list."""
                base = msa_attention._slot(work_meta_ref[group], pages_per_step, 0)
                kv_head = group_head(group)
                if table_rows is not None and not ids:
                    row_slot = group % row_slots
                    fits = table_rows[2][2 * row_slot] != 0
                    row_start = table_rows[2][2 * row_slot + 1]
                    wait_rows(group, row_slot, fits)

                def start(g, queue=0):
                    if ids:
                        page = page_ids[0][base + g]
                    elif table_rows is None:
                        key = work_page_ref[base + g]
                        page = page_table_lib.load(page_table_ref, key)
                    else:
                        key = work_page_ref[base + g]
                        page = row_page(row_slot, g, key, fits, row_start)
                    for copy in page_copies(
                        (half, pl.ds(g, 1), 0), (half, 0), page, kv_head
                    ):
                        copy.start(priority=queue)

                # Four page copies per iteration: their address chains (two
                # dependent SMEM loads each) overlap.
                group_count = work_count_ref[group]

                def start4(i, carry):
                    for j in range(_START_UNROLL):  # alternate the two DMA queues
                        start(_START_UNROLL * i + j, j % 2)
                    return carry

                jax.lax.fori_loop(0, group_count // _START_UNROLL, start4, 0)
                done = group_count - group_count % _START_UNROLL

                def start1(g, carry):
                    start(g)
                    return carry

                jax.lax.fori_loop(done, group_count, start1, 0)

            # With `page_ids` usable, no table rows are copied or read.
            rows_on = True if page_ids is None else jnp.logical_not(page_ids[1])

            def start_any(group, half):
                if page_ids is None:
                    start_group(group, half)
                    return
                pl.when(page_ids[1])(functools.partial(start_group, group, half, True))
                pl.when(rows_on)(functools.partial(start_group, group, half))

            def first_groups():
                if table_rows is not None:
                    for d in range(row_slots):
                        pl.when((d < num_groups) & rows_on)(
                            functools.partial(copy_rows, d)
                        )
                for d in range(ring - 1):
                    pl.when(d < num_groups)(functools.partial(start_any, d, d))

            if start_only:
                first_groups()
                return
            if first_copies != "started":
                pl.when(w == 0)(first_groups)

            @pl.when(w + ring - 1 < num_groups)
            def _next():
                start_any(w + ring - 1, (w + ring - 1) % ring)

            if table_rows is not None:
                # Into the slot of group w, whose page copies started at
                # w + 1 - ring; waited at w + 1 + row_slots - ring.
                @pl.when((w + row_slots < num_groups) & rows_on)
                def _rows():
                    copy_rows(w + row_slots)

            # One wait per set bit of `count` (the source only sizes the wait).
            n = 1
            while n <= pages_per_step:
                for copy in page_copies((half, pl.ds(0, n), 0), (half, 0), 0, 0, n):
                    pl.when((count & n) != 0)(copy.wait)
                n *= 2

        if not cached:
            if mode == "start":
                stream(start_only=True)
                return None
            if mode == "full" and not k16_nopd:  # `pair` kernels copy and wait outside
                stream()

            def group_page(g):
                """Key, page ref and scale page ref of the group's slot `g`."""
                page = work_page_ref[msa_attention._slot(meta, pages_per_step, g)]
                if packed_ids:
                    page = _packed_key(page)
                scale_ref = scale_buf_ref.at[half, g] if fp4 else None
                return page, buf_ref.at[half, g], scale_ref

        else:
            # Each distinct page of the call is copied once, at its first
            # group, into the cache instead of once per tile that holds it.
            if not k16_nopd:
                pl.when(jnp.logical_not(use_cache))(stream)
            cache_sem = (ring, 0)  # past the streaming semaphores

            @pl.when(use_cache & (w == 0))
            def _fill():
                def start(i, carry):
                    for copy in page_copies(
                        (i,),
                        cache_sem,
                        page_table_lib.load(page_table_ref, cache_ref[i]),
                        head_ref[0],
                    ):
                        copy.start()
                    return carry

                def wait_one(i, carry):
                    for copy in page_copies((i,), cache_sem, 0, 0):
                        copy.wait()
                    return carry

                jax.lax.fori_loop(0, num_cached, start, 0)
                jax.lax.fori_loop(0, num_cached, wait_one, 0)
                if bf16_cache:

                    def unpack(i, carry):
                        bfc_ref[i] = _fp4_rows(buf_ref.at[i])
                        return carry

                    jax.lax.fori_loop(0, num_cached, unpack, 0)

            def group_page(g):
                """Key, page ref and scale page ref of the group's slot `g`."""
                entry = work_page_ref[msa_attention._slot(meta, pages_per_step, g)]
                slot = jnp.maximum(entry, 0)
                key = jnp.where(entry >= 0, cache_ref[slot], -1)
                page = jnp.where(use_cache, key, entry)
                buffer = jnp.where(use_cache, slot, half * pages_per_step + g)
                scale_ref = scale_buf_ref.at[buffer] if fp4 else None
                return page, buf_ref.at[buffer], scale_ref

        def _init():
            if not max_free:
                m_ref[...] = jnp.full_like(m_ref, msa_attention._MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)

        if init:
            pl.when(first & jnp.logical_not(last))(_init)

        def put(out):  # [H * Bq, D] or [H, Bq, D]
            out = out.reshape(num_heads, block_q, head_dim)
            if sink is not None:  # `_pair_loop` stores two tiles' rows at once
                sink.append(out)
                return
            if store_out is None:
                o_ref[...] = out.astype(o_ref.dtype)
            else:
                store_out(out)

        def write(out, lse, part=0, parts=1):
            """Rows of query-head part `part` of `parts` (all heads by default)."""
            if parts == 1:
                put(out)
                if lse_heads:
                    _store_lse_heads(lse_ref, lse, at)
                else:
                    lse_ref[...] = lse.T.reshape(lse_ref.shape)  # lane-dense row
                return
            assert not lse_heads, "lse_heads: one query-head part"
            n = num_heads // parts
            out = out.reshape(n, block_q, head_dim)
            if store_out is None:
                o_ref[part * n : (part + 1) * n] = out.astype(o_ref.dtype)
            else:
                store_out(out, part, parts)
            lanes = n * block_q
            lse_ref[..., pl.ds(part * lanes, lanes)] = lse.T.reshape(
                lse_ref.shape[:-1] + (lanes,)
            )

        def finish(m, denom, acc, part=0, parts=1):
            """Output and lse from a tile's softmax state (log2 units, ``m``
            finite). A row that saw no slot has ``denom = 0`` and ``acc = 0``:
            its output is 0 and its lse ``m + log(0) = -inf`` with no select (a
            seen row has ``denom >= denom_floor``; ``m`` is 0 with max-free)."""
            write(
                acc * (out_unit / jnp.maximum(denom, denom_floor)),
                m * _LN_2 + jnp.log(denom),
                part,
                parts,
            )

        def attend_t(width, single):
            """`attend` for 8/16-bit caches on transposed scores ``s^T [keys,
            rows]``: the max and sum over keys are sublane reductions, the
            output accumulates as ``acc^T [D, rows]`` across the p @ v
            contraction, and ``m``, ``l`` are lane vectors over rows (fewer
            spills and pops: bench j-9081937a, c4 pool48 -5.4%). 4-bit pages
            keep `attend`, whose per-key scales are lane vectors there, and
            so do 8-token (decode) tiles: c4 b3 decode +0.4 ms per step
            transposed (twin j-fa6121d0 vs glue-only j-2abe5011)."""
            row_slots = (
                jax.lax.broadcasted_iota(jnp.int32, (page_size, 1), 0)
                if packing == 4
                else msa_attention._bitcast_slots(rows_per_page, packing)
            )  # [S, 1]
            sel_t = selected_ref[...].T  # [K, Bq]
            local_page = local_page_ref[...].T  # [1, Bq]
            local_limit = local_limit_ref[...].T
            keys, values, masks, limits, fixes = [], [], [], [], []
            # The MXU mask replaces the "bias" / "lanemask" / select masks.
            mxu_mask = mxu_mask_on and block_q <= head_dim
            bias_on = bias_t and not mxu_mask
            mdot_seen = None
            lane_reps = (
                128 // block_q
                if 128 % block_q == 0 and num_heads % (128 // block_q) == 0
                and num_heads > 128 // block_q
                else 0
            )
            for g in range(width):
                page, kv_ref, scale_ref = group_page(g)
                hit = jnp.max((sel_t == page).astype(jnp.int32), axis=0, keepdims=True)
                limit = jnp.where(local_page == page, local_limit, page_size)
                limit = jnp.where(page >= 0, limit * hit, 0)  # [1, Bq]
                seen = jnp.max(limit)
                if g == 0:
                    mdot_seen = seen
                if bias_on:
                    # A token sees all of the page or none of it, unless the
                    # page is its local one; an empty slot (page -1) holds
                    # stale bytes that may not be finite.
                    part = jnp.max(
                        ((limit > 0) & (limit < page_size)).astype(jnp.int32)
                    )
                    limits.append(limit)
                    fixes.append((part > 0) | (page < 0))
                if packing == 4 and mxu_mask:  # an additive mask needs finite keys
                    rows = kv_ref[0].reshape(page_size, -1).astype(jnp.bfloat16)
                    rows = jnp.where(row_slots < seen, rows, 0)
                    values.append(rows[:, head_dim:])
                elif packing == 4:
                    rows = kv_ref[0].reshape(page_size, -1).astype(jnp.bfloat16)
                    values.append(jnp.where(row_slots < seen, rows[:, head_dim:], 0))
                else:
                    rows = msa_attention._page_rows(kv_ref, seen)  # zeroed past seen
                    values.append(rows[:, head_dim:])
                if mxu_mask:
                    # [K | A]: A[key, t] = -_MASK_BIAS where token t does not
                    # see the key; lanes past Bq meet zero query columns.
                    padded = jnp.pad(limit, ((0, 0), (0, head_dim - block_q)))
                    bias = jnp.where(row_slots < padded, 0.0, -_MASK_BIAS)
                    keys.append(
                        jnp.concatenate([rows[:, :head_dim], bias.astype(rows.dtype)], 1)
                    )
                    continue
                keys.append(rows[:, :head_dim])
                if lanemask_t and lane_reps:
                    # One 128-lane mask: every 128-lane chunk of rows holds the
                    # same tokens (h * Bq + t, Bq dividing 128).
                    masks.append(row_slots < jnp.tile(limit, (1, lane_reps)))  # [S, 128]
                elif not bias_on:
                    # Rows are head-major (h * Bq + t): every head shares a token's mask.
                    masks.append(row_slots < jnp.tile(limit, (1, num_heads)))  # [S, rows]
            k = jnp.concatenate(keys, axis=0)
            if vt_t:
                v = jnp.concatenate([x.T for x in values], axis=1)  # [D, W * S]
                if lmxu_t:
                    v = jnp.concatenate([v, jnp.ones((8, v.shape[1]), v.dtype)], axis=0)
            else:
                v = jnp.concatenate(values, axis=0)
            q = q_ref[...].reshape(num_heads * block_q, head_dim)
            q = (q.astype(jnp.float32) * (sm_scale * _LOG2_E)).astype(q.dtype)
            if mxu_mask:  # [q | onehot(token)]: row h * Bq + t is token t
                shape = (num_heads * block_q, head_dim)
                row = jax.lax.broadcasted_iota(jnp.int32, shape, 0)
                col = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
                onehot = jnp.where(col == row % block_q, 1.0, 0.0).astype(q.dtype)
                q = jnp.concatenate([q, onehot], axis=1)
            if max_free:
                m_prev = 0.0
            else:
                m_prev = m_ref[...] if not single else msa_attention._MASK_VALUE
            if mshift_t and packing == 4:
                # Raw scores of the first page (finite: slots no token sees zeroed).
                k0 = jnp.where(row_slots < mdot_seen, keys[0], 0).astype(k.dtype)
                s0 = jax.lax.dot_general(
                    k0, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )  # [S, rows]
                m_new = jnp.maximum(
                    m_prev, jnp.max(s0, axis=0, keepdims=True) + _MDOT_HEADROOM
                )
                # The shift passes through the dot in bf16: keep that exact value.
                m_new = m_new.astype(jnp.bfloat16).astype(jnp.float32)
            if mdot_t and packing == 4:
                lane = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1)
                k_aug = jnp.broadcast_to((lane == 0).astype(k.dtype), (k.shape[0], 128))
                q_aug = jnp.where(lane == 0, -m_new.T, 0.0).astype(q.dtype)  # [rows, 128]
                s = jax.lax.dot_general(
                    jnp.concatenate([k, k_aug], axis=1),
                    jnp.concatenate([q, q_aug], axis=1),
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [W * S, rows], already s - m_new
            else:
                s = jax.lax.dot_general(
                    k, q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )  # [W * S, rows]
            if mxu_mask:
                pass
            elif bias_on:
                slabs = []
                for g in range(width):
                    limit = jnp.tile(limits[g], (1, num_heads))  # [1, rows]
                    s_g = s[g * page_size : (g + 1) * page_size] + jnp.where(
                        limit > 0, 0.0, -jnp.inf
                    )

                    def _select(x, limit=limit):
                        return jnp.where(row_slots < limit, x, -jnp.inf)

                    slabs.append(jax.lax.cond(fixes[g], _select, lambda x: x, s_g))
                s = jnp.concatenate(slabs, axis=0)
            elif lanemask_t and lane_reps:
                mask = jnp.concatenate(masks, axis=0)  # [W * S, 128]
                s = jnp.concatenate(
                    [
                        jnp.where(mask, s[:, c : c + 128], -jnp.inf)
                        for c in range(0, s.shape[1], 128)
                    ],
                    axis=1,
                )
            else:
                mask = jnp.concatenate(masks, axis=0)
                s = jnp.where(mask, s, -jnp.inf)
            if mshift_t and packing == 4:
                if msub_t:
                    s = s - m_new
                p = jnp.exp2(s.astype(jnp.bfloat16) if exp16_t else s)
                if not lmxu_t:
                    l_cur = jnp.sum(p.astype(jnp.float32), axis=0, keepdims=True)
                shifted = None
            elif max_free:
                m_prev = m_new = 0.0
                shifted = s
            else:
                m_new = jnp.maximum(m_prev, jnp.max(s, axis=0, keepdims=True))
                shifted = s - m_new
            if shifted is None:
                pass
            elif exp16_t:
                p = jnp.exp2(shifted.astype(jnp.bfloat16))
                if not lmxu_t:
                    l_cur = jnp.sum(p.astype(jnp.float32), axis=0, keepdims=True)
            else:
                p = jnp.exp2(shifted)
                if not lmxu_t:
                    l_cur = jnp.sum(p, axis=0, keepdims=True)
            pv = jax.lax.dot_general(
                v,
                p.astype(v.dtype),
                (((1 if vt_t else 0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [D, rows] ([D + 8, rows] with lmxu: row D is l)
            if lmxu_t:
                l_cur = pv[head_dim : head_dim + 1]
                pv = pv[:head_dim]
            if single:
                finish_t(m_new, l_cur, pv)
                return
            if max_free:
                l_new = l_ref[...] + l_cur
                acc_new = acc_ref[...] + pv
            else:
                alpha = jnp.exp2(m_prev - m_new)
                l_new = alpha * l_ref[...] + l_cur
                acc_new = alpha * acc_ref[...] + pv

            @pl.when(last)
            def _finalize():
                finish_t(m_new, l_new, acc_new)

            @pl.when(jnp.logical_not(last))
            def _carry():
                if not max_free:
                    m_ref[...] = m_new
                l_ref[...] = l_new
                acc_ref[...] = acc_new

        def finish_t(m, denom, acc_t):
            """`finish` for `attend_t`'s lane-vector state."""
            if mshift_t and packing == 4:
                inv = 1.0 / jnp.where(denom > 0, denom, 1.0)
            else:
                inv = 1.0 / jnp.maximum(denom, denom_floor)
            put((acc_t * inv).T)
            lse_ref[...] = (m * _LN_2 + jnp.log(denom)).reshape(lse_ref.shape)

        def k16_epilogue(single, l_cur, pv, part, rows_at):
            """A max-free tile's end of `attend` with `single` a run-time
            bool (`k16_levers` "one": one width body for single and carried
            groups); the same values as the static branches. A static
            ``single=True`` (`_pair_loop`, whose `sink` collects the output
            outside any branch) finishes in line."""
            if single is True:
                finish(0.0, l_cur, pv, part, row_split)
                return
            pl.when(single)(functools.partial(finish, 0.0, l_cur, pv, part, row_split))

            @pl.when(jnp.logical_not(single))
            def _multi():
                l_new = l_ref[rows_at] + l_cur
                acc_new = acc_ref[rows_at] + pv
                pl.when(last)(
                    functools.partial(finish, 0.0, l_new, acc_new, part, row_split)
                )

                @pl.when(jnp.logical_not(last))
                def _carry_k16():
                    l_ref[rows_at] = l_new
                    acc_ref[rows_at] = acc_new

        def attend(width, single, from_bf16=False):
            """One softmax update over the group's first `width` slots; a
            `single` group (the tile's only one) needs no carried state.
            `from_bf16`: 4-bit pages read from the unpacked bf16 cache.
            The tile's query heads run in `row_split` independent parts."""
            for _ in attend_steps(width, single, from_bf16):
                pass

        def attend_steps(width, single, from_bf16=False):
            """`attend` as a generator: max-free 4-bit groups (`k16_levers`
            "pv1") pause once their first QK dot is issued, so a caller can
            issue other tiles' dots before this tile's softmax and p @ v
            (`_pair_loop`); other groups run through."""
            # int4 and fp8 pages unpack in slot order; bf16 in the bitcast's order.
            row_slots = (
                jax.lax.broadcasted_iota(jnp.int32, (page_size, 1), 0)
                if fp4 or packing == 4
                else msa_attention._bitcast_slots(rows_per_page, packing)
            )  # [S, 1]
            slots = row_slots.T  # [1, S]
            selected = selected_ref[...]
            local_page = local_page_ref[...]
            local_limit = local_limit_ref[...]
            keys, values, masks, k_scales, v_scales = [], [], [], [], []
            limits = []
            # Streamed 4-bit groups take every page's token matches from one
            # MXU pass (below) instead of a cross-lane max per page, whose
            # serial XLU chain set the decode step's critical path.
            mxu_hits = fp4 and not cached
            pages = []
            for g in range(width):
                if from_bf16:
                    entry = work_page_ref[msa_attention._slot(meta, pages_per_step, g)]
                    slot = jnp.maximum(entry, 0)
                    page = jnp.where(entry >= 0, cache_ref[slot], -1)
                    kv_ref, scale_ref = None, scale_buf_ref.at[slot]
                else:
                    page, kv_ref, scale_ref = group_page(g)
                pages.append(page)
                if not mxu_hits:
                    # 0/1 and slot-count maxima in f32: an int32 cross-lane max
                    # lowers to two serial f32 passes (high and low 16 bits).
                    hit = jnp.max(
                        (selected == page).astype(jnp.float32), axis=1, keepdims=True
                    )
                    limit = jnp.where(local_page == page, local_limit, page_size)
                    limit = jnp.where((page >= 0) & (hit > 0), limit, 0)  # [Bq, 1]
                    seen = jnp.max(limit.astype(jnp.float32)).astype(jnp.int32)
                    masks.append(slots < limit)  # [Bq, S]
                    limits.append(limit)
                if fp4:
                    # Stale or unwritten slots hold finite int4 values and
                    # scales that `_fp4_page` reads as 0 when non-finite, so
                    # their p = 0 contributes nothing.
                    if fp4_rows == "head":
                        k_row = 2 * w_head()
                        v_row = k_row + 1
                    elif isinstance(fp4_rows, tuple) and isinstance(fp4_rows[0], str):
                        # ("head", row0): a shared scale page's rows from row0.
                        k_row = fp4_rows[1] + 2 * w_head()
                        v_row = k_row + 1
                    else:
                        k_row, v_row = fp4_rows
                    if from_bf16:
                        rows = bfc_ref[slot]
                        sk, sv = _fp4_scales(scale_ref, k_row, v_row)
                    elif k16_rl:  # same values, no relayout of the page rows
                        k_w, v_w = _fp4_kv_words(kv_ref, k16_rl)
                        rows = None
                        k_int = pltpu.bitcast(k_w, jnp.int4)
                        v_int = pltpu.bitcast(v_w, jnp.int4)
                        if not (qk8 or pv8):
                            k_int = k_int.astype(jnp.bfloat16)
                            v_int = v_int.astype(jnp.bfloat16)
                        sk, sv = _fp4_scales(scale_ref, k_row, v_row)
                    elif qk8 or pv8:
                        rows = _fp4_ints(kv_ref)  # int4 [S, 2D]
                        sk, sv = _fp4_scales(scale_ref, k_row, v_row)
                    else:
                        rows, sk, sv = msa_attention._fp4_page(
                            kv_ref, scale_ref, k_row, v_row
                        )
                    if rows is not None:
                        k_int, v_int = rows[:, :head_dim], rows[:, head_dim:]
                    # int4 values are exact in fp8; scales apply around the dots.
                    values.append(
                        v_int.astype(jnp.float8_e4m3fn if pv8 else jnp.bfloat16)
                    )
                    keys.append(
                        k_int.astype(jnp.float8_e4m3fn if qk8 else jnp.bfloat16)
                    )
                    k_scales.append(sk)
                    v_scales.append(sv)
                elif packing == 4:
                    # The packed [S / 4, 4, 2D] page read as [S, 2D] rows: slot
                    # r * 4 + j at row r * 4 + j, and a cheaper relayout than the
                    # 32-bit words' bitcast (16 vs 30 bundles a page, AOT).
                    rows = kv_ref[0].reshape(page_size, -1).astype(jnp.bfloat16)
                    values.append(jnp.where(row_slots < seen, rows[:, head_dim:], 0))
                else:
                    rows = msa_attention._page_rows(kv_ref, seen)
                    values.append(rows[:, head_dim:])
                if not fp4:
                    keys.append(rows[:, :head_dim])
            if mxu_hits:
                # Matches of each token's selection, per page and already
                # broadcast over its slots ([W * Bq, S]; 0/1 terms and counts
                # are exact in bf16 / f32).
                hits = jax.lax.dot_general(
                    jnp.concatenate(
                        [(selected == page).astype(jnp.bfloat16) for page in pages]
                    ),
                    jnp.ones((selected.shape[1], page_size), jnp.bfloat16),
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                for g, page in enumerate(pages):
                    hit = hits[g * block_q : (g + 1) * block_q]
                    limit = jnp.where(local_page == page, local_limit, page_size)
                    limit = jnp.where((page >= 0) & (hit > 0), limit, 0)
                    masks.append(slots < limit)  # [Bq, S]
                    limits.append(limit)
            k = jnp.concatenate(keys, axis=0)
            v = jnp.concatenate(values, axis=0)
            token_mask = jnp.concatenate(masks, axis=1)

            def row_mask(g0, g1, reps):
                """``token_mask``'s pages ``g0 .. g1 - 1`` for `reps` heads of
                rows (``h * Bq + t``). Tiles of fewer than 8 rows (K19 block_q
                4) repeat the int32 limits, not the [Bq, S] masks (an i1
                sublane concat does not lower); same values."""
                if block_q % 8 == 0:
                    cols = slice(g0 * page_size, g1 * page_size)
                    return jnp.concatenate([token_mask[:, cols]] * reps, axis=0)
                return jnp.concatenate(
                    [slots < jnp.tile(limits[g], (reps, 1)) for g in range(g0, g1)],
                    axis=1,
                )
            scale = sm_scale * _LOG2_E
            if fp4:
                k_scale = jnp.concatenate(k_scales, axis=1) * scale
                v_scale = jnp.concatenate(v_scales, axis=1)
                if pv8:
                    v_scale = jnp.minimum(v_scale * _PV8_UNIT, _FP8_MAX)
            part_heads = num_heads // row_split
            part_rows = part_heads * block_q

            for part in range(row_split):
                heads = slice(part * part_heads, (part + 1) * part_heads)
                rows_at = pl.ds(part * part_rows, part_rows)
                if (k1_split and width > k1_split) or k16_pv1 or k16_pg:
                    q = q_ref[heads].reshape(part_rows, head_dim)
                    if qk8:
                        q = q.astype(jnp.float8_e4m3fn)
                    pv = p_sum = None
                    tail = k16_tail if 0 < k16_tail < width else 0
                    head_w = width - tail
                    parts = -(-head_w // (k1_split or head_w))
                    chunk = -(-head_w // parts)
                    bounds = [
                        (g0, min(head_w, g0 + chunk)) for g0 in range(0, head_w, chunk)
                    ] + ([(head_w, width)] if tail else [])
                    for g0, g1 in bounds:
                        k_c = jnp.concatenate(keys[g0:g1], axis=0)
                        v_c = jnp.concatenate(values[g0:g1], axis=0)
                        cols = slice(g0 * page_size, g1 * page_size)
                        if k16_pg:
                            # Page by page: each page's scores, p and p * v
                            # scale are one [rows, S] block (short live
                            # ranges); p @ v over the chunk as before.
                            pv_ins = []
                            for j in range(g0, g1):
                                pc = slice(j * page_size, (j + 1) * page_size)
                                s_j = jax.lax.dot_general(
                                    q, keys[j], (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                s_j = s_j * k_scale[:, pc]
                                tm_j = row_mask(j, j + 1, part_heads)
                                p_j = jnp.exp2(jnp.where(tm_j, s_j, -jnp.inf))
                                p_sum = p_j if p_sum is None else p_sum + p_j
                                pv_ins.append((p_j * v_scale[:, pc]).astype(v_c.dtype))
                            pv_c = jax.lax.dot_general(
                                jnp.concatenate(pv_ins, axis=1),
                                v_c,
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            pv = pv_c if pv is None else pv + pv_c
                            continue
                        s_c = jax.lax.dot_general(
                            q, k_c, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        if k16_pv1 and part == 0 and g0 == 0:
                            yield
                        s_c = s_c * k_scale[:, cols]
                        tm = row_mask(g0, g1, part_heads)
                        p_c = jnp.exp2(jnp.where(tm, s_c, -jnp.inf))
                        for j in range(g1 - g0):
                            piece = p_c[:, j * page_size : (j + 1) * page_size]
                            p_sum = piece if p_sum is None else p_sum + piece
                        if k16_pv1:
                            # One dot a page, added in a chain: the MXU
                            # accumulates them in its result buffer (one
                            # pop per group, not one per page).
                            pv_in = (p_c * v_scale[:, cols]).astype(v_c.dtype)
                            if pv is None:
                                pv = [None] * k16_chains
                            for j in range(g1 - g0):
                                pv_j = jax.lax.dot_general(
                                    pv_in[:, j * page_size : (j + 1) * page_size],
                                    values[g0 + j],
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                i = (g0 + j) % k16_chains
                                pv[i] = pv_j if pv[i] is None else pv[i] + pv_j
                            if g1 == width:
                                chains = [x for x in pv if x is not None]
                                pv = chains[0]
                                for x in chains[1:]:
                                    pv = pv + x
                            continue
                        pv_c = jax.lax.dot_general(
                            (p_c * v_scale[:, cols]).astype(v_c.dtype),
                            v_c,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        pv = pv_c if pv is None else pv + pv_c
                    l_cur = jnp.sum(p_sum, axis=1, keepdims=True)
                    if k16_one:
                        k16_epilogue(single, l_cur, pv, part, rows_at)
                        continue
                    if single:
                        finish(0.0, l_cur, pv, part, row_split)
                        continue
                    l_new = l_ref[rows_at] + l_cur
                    acc_new = acc_ref[rows_at] + pv
                    pl.when(last)(
                        functools.partial(finish, 0.0, l_new, acc_new, part, row_split)
                    )

                    def _carry_k1(rows_at=rows_at, l_new=l_new, acc_new=acc_new):
                        l_ref[rows_at] = l_new
                        acc_ref[rows_at] = acc_new

                    pl.when(jnp.logical_not(last))(_carry_k1)
                    continue
                mask = row_mask(0, width, part_heads)
                q = q_ref[heads].reshape(part_rows, head_dim)
                if not fp4:
                    q = (q.astype(jnp.float32) * scale).astype(q.dtype)
                elif qk8:
                    q = q.astype(jnp.float8_e4m3fn)
                s = jax.lax.dot_general(
                    q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                if fp4:  # x = int4 * scale: K scales the score columns, V scales p
                    s = s * k_scale
                s = jnp.where(mask, s, -jnp.inf)

                # The running max starts at a finite floor (`_MASK_VALUE`), so a
                # row with no visible slot gets p = exp2(-inf) = 0, not exp2(nan).
                if max_free:
                    m_prev = m_new = 0.0
                    p = jnp.exp2(s)
                else:
                    m_prev = (
                        m_ref[rows_at] if not single else msa_attention._MASK_VALUE
                    )
                    m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                    p = jnp.exp2(s - m_new)
                l_cur = jnp.sum(p, axis=1, keepdims=True)
                p_v = p * v_scale if fp4 else p
                pv = jax.lax.dot_general(
                    p_v.astype(v.dtype),
                    v,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if k16_one:
                    k16_epilogue(single, l_cur, pv, part, rows_at)
                    continue
                if single:
                    finish(m_new, l_cur, pv, part, row_split)
                    continue
                if max_free:
                    l_new = l_ref[rows_at] + l_cur
                    acc_new = acc_ref[rows_at] + pv
                else:
                    alpha = jnp.exp2(m_prev - m_new)
                    l_new = alpha * l_ref[rows_at] + l_cur
                    acc_new = alpha * acc_ref[rows_at] + pv

                pl.when(last)(
                    functools.partial(
                        finish, m_new, l_new, acc_new, part, row_split
                    )
                )

                def _carry(rows_at=rows_at, m_new=m_new, l_new=l_new, acc_new=acc_new):
                    if not max_free:
                        m_ref[rows_at] = m_new
                    l_ref[rows_at] = l_new
                    acc_ref[rows_at] = acc_new

                pl.when(jnp.logical_not(last))(_carry)

        def attend_k16(single):
            """`attend` (4-bit, max-free) over the group's `count` pages in a
            loop of `k16_chunk`-page chunks (`k16_levers` "pw"). Slots past
            `count` up to the loop's last chunk have page -1 (limit 0): their
            p is 0 and their (finite int4) values meet a zero p."""
            if fp4_rows == "head":
                k_row = 2 * w_head()
                v_row = k_row + 1
            elif isinstance(fp4_rows, tuple) and isinstance(fp4_rows[0], str):
                k_row = fp4_rows[1] + 2 * w_head()
                v_row = k_row + 1
            else:
                k_row, v_row = fp4_rows
            c, u = k16_chunk, k16_unroll
            scale = sm_scale * _LOG2_E
            rows = num_heads * block_q
            slots = jax.lax.broadcasted_iota(jnp.int32, (1, page_size), 1)

            def page_kv(g, need_k=True):
                page, kv_ref, scale_ref = group_page(g)
                sk, sv = _fp4_scales(scale_ref, k_row, v_row)
                if k16_rl:
                    k_w, v_w = _fp4_kv_words(kv_ref, k16_rl)
                    k_int = pltpu.bitcast(k_w, jnp.int4)
                    v_int = pltpu.bitcast(v_w, jnp.int4)
                else:
                    page_rows = _fp4_ints(kv_ref)
                    k_int = page_rows[:, :head_dim]
                    v_int = page_rows[:, head_dim:]
                key = k_int.astype(jnp.float8_e4m3fn if qk8 else jnp.bfloat16)
                return page, key, v_int.astype(jnp.bfloat16), sk, sv

            def scores(g0, p_sum):
                """p * v_scale (bf16) of the chunk's slots and the row-sum
                partials with its p added."""
                selected = selected_ref[...]
                local_page = local_page_ref[...]
                local_limit = local_limit_ref[...]
                keys, masks, k_scales, v_scales = [], [], [], []
                for j in range(c):
                    page, key, _, sk, sv = page_kv(g0 + j)
                    is_selected = jnp.max(
                        (selected == page).astype(jnp.int32), axis=1, keepdims=True
                    )
                    limit = jnp.where(local_page == page, local_limit, page_size)
                    limit = jnp.where(page >= 0, limit * is_selected, 0)  # [Bq, 1]
                    keys.append(key)
                    k_scales.append(sk)
                    v_scales.append(sv)
                    masks.append(slots < limit)  # [Bq, S]
                k = keys[0] if c == 1 else jnp.concatenate(keys, axis=0)
                k_scale = jnp.concatenate(k_scales, axis=1) * scale
                v_scale = jnp.concatenate(v_scales, axis=1)
                token_mask = jnp.concatenate(masks, axis=1)
                q = q_ref[...].reshape(rows, head_dim)
                if qk8:
                    q = q.astype(jnp.float8_e4m3fn)
                s_c = jax.lax.dot_general(
                    q, k, (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                s_c = s_c * k_scale
                tm = jnp.concatenate([token_mask] * num_heads, axis=0)
                p_c = jnp.exp2(jnp.where(tm, s_c, -jnp.inf))
                for j in range(c):
                    p_sum = p_sum + p_c[:, j * page_size : (j + 1) * page_size]
                return (p_c * v_scale).astype(jnp.bfloat16), p_sum

            def p_at_v(g0, p_v, pv):
                values = [page_kv(g0 + j)[2] for j in range(c)]
                v = values[0] if c == 1 else jnp.concatenate(values, axis=0)
                return pv + jax.lax.dot_general(
                    p_v, v, (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            def chunk(g0, carry):
                p_sum, pv = carry
                p_v, p_sum = scores(g0, p_sum)
                return p_sum, p_at_v(g0, p_v, pv)

            def body(i, carry):
                for r in range(u):
                    carry = chunk((i * u + r) * c, carry)
                return carry

            p_sum0 = jnp.zeros((rows, page_size), jnp.float32)
            pv0 = jnp.zeros((rows, head_dim), jnp.float32)
            per_iter = c * u
            n_iter = (count + per_iter - 1) // per_iter
            if k16_pp:
                # Software-pipelined: iteration i scores chunk i + 1 while
                # chunk i's p @ v runs (independent chains in one body).
                assert u == 1
                p_v0, p_sum = scores(0, p_sum0)

                def body_pp(i, carry):
                    p_sum, pv, p_v = carry
                    p_v_next, p_sum = scores((i + 1) * c, p_sum)
                    return p_sum, p_at_v(i * c, p_v, pv), p_v_next

                p_sum, pv, p_v = jax.lax.fori_loop(
                    0, n_iter - 1, body_pp, (p_sum, pv0, p_v0)
                )
                pv = p_at_v((n_iter - 1) * c, p_v, pv)
            else:
                p_sum, pv = jax.lax.fori_loop(0, n_iter, body, (p_sum0, pv0))
            l_cur = jnp.sum(p_sum, axis=1, keepdims=True)
            if single:
                finish(0.0, l_cur, pv)
                return
            l_new = l_ref[...] + l_cur
            acc_new = acc_ref[...] + pv
            pl.when(last)(functools.partial(finish, 0.0, l_new, acc_new))

            @pl.when(jnp.logical_not(last))
            def _carry_k16():
                l_ref[...] = l_new
                acc_ref[...] = acc_new

        # Slots past the group's pages hold stale bytes: their limits are 0, so
        # their scores are masked and their value rows zeroed.
        # Run at the narrowest width holding the group's pages (`_STEP_WIDTHS`;
        # with `carry_full_width`, carried groups at the full width). A step
        # costs per score column, filled or not (~2.3 us at 16 pages, ~1.1 us
        # at 4, twin standalone j-952e8a64), plus ~0.7 us whatever its width
        # (j-aec3278d).
        def run_widths(count=count, first=first, last=last):
            single = first & last
            if k16_nop:  # timing probe: no attention work, zero outputs
                pl.when(count > 0)(empty)
                return
            if k16_on:
                pl.when((count > 0) & single)(functools.partial(attend_k16, True))
                pl.when((count > 0) & jnp.logical_not(single))(
                    functools.partial(attend_k16, False)
                )
                return
            widths = [n for n in step_widths if n < pages_per_step] + [pages_per_step]
            for i, width in enumerate(widths):
                fits = count > (widths[i - 1] if i else 0)
                if width < pages_per_step:
                    fits = fits & (count <= width)
                body = attend_t if transposed else attend
                if k16_one and not transposed:
                    pl.when(fits)(functools.partial(attend, width, single))
                    continue
                if bf16_cache:  # the cache in use reads bf16 pages, a streaming call unpacks
                    for from_bf16, when in ((True, use_cache), (False, jnp.logical_not(use_cache))):
                        pl.when(fits & single & when)(
                            functools.partial(attend, width, True, from_bf16)
                        )
                        pl.when(fits & jnp.logical_not(single) & when)(
                            functools.partial(attend, width, False, from_bf16)
                        )
                    continue
                pl.when(fits & single)(functools.partial(body, width, True))
                if carry_full_width:
                    if width == pages_per_step:
                        pl.when(jnp.logical_not(single))(
                            functools.partial(body, width, False)
                        )
                    continue
                pl.when(fits & jnp.logical_not(single))(
                    functools.partial(body, width, False)
                )

        def empty():  # a tile of padding tokens: its only group holds no page
            write(
                jnp.zeros((num_heads * block_q, head_dim), jnp.float32),
                jnp.full((num_heads * block_q, 1), -jnp.inf, jnp.float32),
            )

        if mode != "full":
            return types.SimpleNamespace(
                attend=attend, attend_steps=attend_steps, count=count,
                single=first & last,
                run_widths=run_widths, empty=empty,
            )
        run_widths()
        pl.when(count == 0)(empty)
        if tile_done is not None:
            pl.when(last)(
                functools.partial(
                    tile_done, msa_attention._meta_tile(meta, groups_per_tile)
                )
            )

    def loop(w, carry):
        group(w)
        return carry

    if first_copies not in ("", "start", "started"):
        raise ValueError(f"first_copies {first_copies!r}: not '', 'start', 'started'")
    if first_copies and (cached or pair or k16_nopd):
        raise ValueError("first_copies needs streamed pages without a page cache")
    if first_copies == "start":
        group(0, mode="start")
        return
    b = pl.program_id(0)
    # K19 "pr": cached 4-bit calls whose tiles hold one group each (block_q
    # 4) run them two at a time, both tiles' softmax in one body at the wider
    # one's width, so their dependency chains interleave (`_pair_loop`'s
    # decode pairs); each tile stores its own rows. f32 rounding apart.
    if (
        ("k19:pr" in precision or "k19:pq" in precision)
        and cached
        and k16_one
        and groups_per_tile == 1
        and tiles_per_step % (4 if "k19:pq" in precision else 2) == 0
        and not pair
        and not transposed
    ):
        n_par = 4 if "k19:pq" in precision else 2  # "pq": four at a time
        lo, hi = block_start_ref[b], block_start_ref[b + 1]
        widths = [n for n in step_widths if n < pages_per_step] + [pages_per_step]

        def two_at_a_time(i, carry):
            w = lo + n_par * i
            gs = [group(w + j, mode="setup") for j in range(n_par)]
            count = functools.reduce(jnp.maximum, [g.count for g in gs])
            for k, width in enumerate(widths):
                fits = count > (widths[k - 1] if k else 0)
                if width < pages_per_step:
                    fits = fits & (count <= width)

                def both(width=width):
                    for g in gs:
                        g.attend(width, True)

                pl.when(fits)(both)
            for g in gs:
                pl.when(g.count == 0)(g.empty)
            return carry

        @pl.when(hi - lo == tiles_per_step)
        def _pairs():
            jax.lax.fori_loop(0, tiles_per_step // n_par, two_at_a_time, 0)

        @pl.when(hi - lo != tiles_per_step)
        def _singles():
            jax.lax.fori_loop(lo, hi, loop, 0)

        return
    if not pair:
        jax.lax.fori_loop(block_start_ref[b], block_start_ref[b + 1], loop, 0)
        return
    _pair_loop(
        group, b, block_start_ref, num_groups, tiles_per_step, work_page_ref,
        work_meta_ref, work_count_ref, page_table_ref, kv_hbm_ref, buf_ref, sem_ref,
        scale_hbm_ref, scale_buf_ref, scale_sem_ref, pages_per_step, step_widths,
        group_head, o_ref, n_par=2 if pair is True else int(pair),
        cache_head=cache_head,
        sorted_sets=sorted_sets,
        packed_ids=packed_ids,
        steps_per_head=tiles_per_head // tiles_per_step if tiles_per_head else 0,
        lean=lean,
        q_ready=q_ready,
        step0_rest=step0_rest,
        rows=(
            None
            if table_rows is None
            else (copy_rows, wait_rows, row_page, table_rows[2], row_slots)
        ),
        table_copy=table_copy,
    )


def _pair_loop(
    group, b, block_start_ref, num_groups, tiles_per_step, work_page_ref,
    work_meta_ref, work_count_ref, page_table_ref, kv_hbm_ref, buf_ref, sem_ref,
    scale_hbm_ref, scale_buf_ref, scale_sem_ref, pages_per_step, step_widths,
    group_head, o_ref, n_par=2, rows=None, sorted_sets=False, packed_ids=False,
    steps_per_head=0, lean=False, q_ready=None, table_copy=None, cache_head=lambda h: h,
    step0_rest=None,
):
    """`_kernel`'s group loop with `pair` (decode, streamed pages): a grid
    step whose tiles hold one group each runs them `n_par` at a time (the
    last 2-6 together when `n_par` leaves them over), their softmax in one
    straight-line body at the widest tile's step width, so their dependency
    chains (MXU push / pop, reductions, exp) interleave
    instead of running back to back (one 8-token tile's body is latency
    bound, ~2.5 ops per bundle); the set's rows fill whole packed output
    tiles, so they store at once instead of each merging into a shared one.
    A step with a tile of several groups (`sorted_sets`: its one-group tiles
    first) runs its leading one-group tiles in such sets and the rest one by
    one (without `sorted_sets`, all one by one). Pages stream through a ring of
    ``2 * n_par`` group slots, group ``g`` in slot ``g % (2 * n_par)``: before
    the groups ``[w, w + n_par)`` run, groups ``w + n_par .. w + 2 * n_par -
    1`` start (`n_par` groups in flight ahead of the running ones).

    With `rows` ``(copy_rows, wait_rows, row_page, window_ref, row_slots)``
    (`_kernel`'s table-row ring; the table is not in SMEM), group ``g``'s
    table rows go to ring slot ``g % row_slots``: groups ``0 .. n_par - 1``'s
    at the call's start, group ``g + n_par``'s when group ``g``'s page copies
    start (after they read their own rows), so every group's rows are in
    flight for a group's start before they are waited on. The page copies are the
    same: the same pages into the same slots.

    With `packed_ids` the union slots carry their pages (`_pack_id`): no table
    lookup and no rows.

    `lean` (`_LEAN_MIN_TOKENS`): a paired step's groups all belong to grid
    step `b` (and the groups it starts to `b` or `b + 1`): their KV head and
    rows come from `b` (`steps_per_head` grid steps a KV head in one-call
    calls), not from divisions of their tiles; without `rows`, a set starts
    the next set's page copies in one straight-line body at that set's width
    (`start_set`), and waits for its own in each width body.

    `q_ready()` (`_attention_call` `q_manual`) waits for the grid step's
    query block, after the call's first page copies start.

    `step0_rest()` (`_DECODE_WORK_LIST_LATE_UNIONS`) waits for the later
    grid steps' unions: grid step 0 calls it before the first group of
    step 1 can start (before its last set), not before its first.

    With `table_copy` ``(table_ref, sems)`` (the table not scalar
    prefetched; msa_decode_opt ``tcopy``), `page_table_ref` is
    SMEM that the first grid step fills with the words of `table_ref` up to
    the call's largest key (each union is sorted by key: its last), in whole
    `_TABLE_ROW`s, one copy per set bit of their count: a call reads its
    requests' rows, at the table's front, not the whole table."""
    assert not (packed_ids and rows is not None)
    assert not (table_copy is not None and (packed_ids or rows is not None))
    if not lean:
        steps_per_head = 0
    ring = sem_ref.shape[0]
    assert ring == 2 * n_par, (ring, n_par)  # n_par running groups + n_par in flight
    row_width = buf_ref.shape[-1]
    fp4 = scale_hbm_ref is not None

    def copies(slot, sem_slot, page, kv_head, n=1, g=0):
        src = kv_hbm_ref.at[pl.ds(page, n), :, :, pl.ds(kv_head * row_width, row_width)]
        out = [
            pltpu.make_async_copy(
                src, buf_ref.at[slot, pl.ds(g, n), 0], sem_ref.at[sem_slot, 0]
            )
        ]
        if fp4:
            out.append(
                pltpu.make_async_copy(
                    scale_hbm_ref.at[pl.ds(page, n)],
                    scale_buf_ref.at[slot, pl.ds(g, n), 0],
                    scale_sem_ref.at[sem_slot, 0],
                )
            )
        return out

    table_rows = rows is not None
    if table_rows:
        copy_rows, wait_rows, row_page, window_ref, row_slots = rows
        assert row_slots >= 2 * n_par, row_slots  # slot g + n_par is free once g starts

    if table_copy is not None:
        table_ref, table_sems = table_copy

        @pl.when(b == 0)
        def _table_prefix():
            # The words up to the call's largest key: each union's last,
            # _START_UNROLL groups an iteration (their load chains overlap).
            def last_key(g, words):
                count = work_count_ref[g]
                base = msa_attention._slot(work_meta_ref[g], pages_per_step, 0)
                last = work_page_ref[base + jnp.maximum(count - 1, 0)]
                return jnp.where(count > 0, jnp.maximum(words, last + 1), words)

            def last_keys(i, words):
                for j in range(_START_UNROLL):
                    words = last_key(_START_UNROLL * i + j, words)
                return words

            full = num_groups // _START_UNROLL
            words = jax.lax.fori_loop(0, full, last_keys, 0)
            words = jax.lax.fori_loop(full * _START_UNROLL, num_groups, last_key, words)
            rows_n = (words + _TABLE_ROW - 1) // _TABLE_ROW
            # One copy per set bit of the row count, largest first.
            copies_ = []
            for k in reversed(range(table_sems.shape[0])):
                above = rows_n >> (k + 1) << (k + 1)  # rows of the larger copies
                at = pl.multiple_of(above * _TABLE_ROW, _TABLE_ROW)
                n = _TABLE_ROW << k
                copy = pltpu.make_async_copy(
                    table_ref.at[pl.ds(at, n)],
                    page_table_ref.at[pl.ds(at, n)],
                    table_sems.at[k],
                )
                copies_.append(((rows_n >> k & 1) != 0, copy))
            for on, copy in copies_:
                pl.when(on)(copy.start)
            for on, copy in copies_:
                pl.when(on)(copy.wait)

    def start_page(slot, base, kv_head, g, queue=0):
        """Slot `g` of the group whose union starts at `base`: its page's
        copies into ring slot `slot` (the page from the union word with
        `packed_ids`, else the table in SMEM)."""
        word = work_page_ref[base + g]
        if packed_ids:
            page = _packed_page(word)
        else:
            page = page_table_lib.load(page_table_ref, word)
        for copy in copies(slot, slot, page, kv_head, g=g):
            copy.start(priority=queue)

    def start_head_page(head_rows, slot, page, g, queue):
        """`start_page` of a known `page` from its KV head's rows."""
        pltpu.make_async_copy(
            head_rows.at[pl.ds(page, 1)],
            buf_ref.at[slot, pl.ds(g, 1), 0],
            sem_ref.at[slot, 0],
        ).start(priority=queue)
        if fp4:
            pltpu.make_async_copy(
                scale_hbm_ref.at[pl.ds(page, 1)],
                scale_buf_ref.at[slot, pl.ds(g, 1), 0],
                scale_sem_ref.at[slot, 0],
            ).start(priority=queue)

    def start(group_id, kv_head=None):
        slot = group_id % ring
        base = msa_attention._slot(work_meta_ref[group_id], pages_per_step, 0)
        if kv_head is None:
            kv_head = group_head(group_id)
        if rows is not None:
            row_slot = group_id % row_slots
            fits = window_ref[2 * row_slot] != 0
            row_start = window_ref[2 * row_slot + 1]
            wait_rows(group_id, row_slot, fits)

        def one(g, queue=0):
            if rows is None:
                start_page(slot, base, kv_head, g, queue)
                return
            page = row_page(row_slot, g, work_page_ref[base + g], fits, row_start)
            for copy in copies(slot, slot, page, kv_head, g=g):
                copy.start(priority=queue)

        count = work_count_ref[group_id]

        def start4(i, carry):
            for j in range(_START_UNROLL):
                one(_START_UNROLL * i + j, j % 2)
            return carry

        jax.lax.fori_loop(0, count // _START_UNROLL, start4, 0)

        def start1(g, carry):
            one(g)
            return carry

        jax.lax.fori_loop(count - count % _START_UNROLL, count, start1, 0)
        if rows is not None:
            # Slot (g + n_par) % row_slots last held group g - n_par's rows (started).
            pl.when(group_id + n_par < num_groups)(
                functools.partial(copy_rows, group_id + n_par)
            )

    def start_if(group_id, kv_head=None):
        pl.when(group_id < num_groups)(functools.partial(start, group_id, kv_head))

    def step_head(group_id=None):
        """The KV head of grid step `b`'s groups, or of `group_id` (of step
        `b` or `b + 1`); None outside one-call calls (`group_head` is then a
        load)."""
        if not steps_per_head:
            return None
        step = b if group_id is None else b + (group_id >= hi).astype(jnp.int32)
        return cache_head(step // steps_per_head)

    def wait(group_id, most=pages_per_step):
        """Waits for the group's page copies; `most` bounds its page count."""
        slot = group_id % ring
        count = work_count_ref[group_id]
        n = 1
        while n <= most:
            for copy in copies(slot, slot, 0, 0, n):
                pl.when((count & n) != 0)(copy.wait)
            n *= 2

    lo, hi = block_start_ref[b], block_start_ref[b + 1]

    def rest_ready():
        if step0_rest is not None:
            pl.when(b == 0)(step0_rest)

    sets, rest = divmod(tiles_per_step, n_par)
    if not sets:  # `_first` starts groups past step 0's
        rest_ready()

    @pl.when(lo == 0)
    def _first():
        if rows is not None:
            for d in range(n_par):
                pl.when(d < num_groups)(functools.partial(copy_rows, d))
        for d in range(n_par):
            start_if(d)

    if q_ready is not None:
        q_ready()

    def one_by_one(w, carry):
        start_if(w + n_par)
        wait(w)
        g = group(w, mode="setup")
        g.run_widths()
        pl.when(g.count == 0)(g.empty)
        return carry

    widths = [n for n in step_widths if n < pages_per_step] + [pages_per_step]

    def start_set(first_group, n):
        """Groups ``first_group .. first_group + n - 1``'s page copies in one
        straight-line body at the width of the set's largest group, each copy
        under its own ``g < count`` predicate: no loop per group, so the
        copies' scalar address chains overlap (`start`'s loops serialize
        them; bench: -1% of a 192-token call)."""
        gids = [first_group + j for j in range(n)]
        safe = [jnp.minimum(g, num_groups - 1) for g in gids]
        counts = [
            jnp.where(g < num_groups, work_count_ref[sg], 0)
            for g, sg in zip(gids, safe)
        ]
        most = functools.reduce(jnp.maximum, counts)

        def body(width):
            for gid, sg, count in zip(gids, safe, counts):
                slot = gid % ring
                base = msa_attention._slot(work_meta_ref[sg], pages_per_step, 0)
                kv_head = step_head(gid)
                if kv_head is None:
                    kv_head = group_head(sg)
                if packed_ids and _DECODE_LEAN_STARTS:
                    head_rows = kv_hbm_ref.at[
                        :, :, :, pl.ds(kv_head * row_width, row_width)
                    ]
                    for g in range(width):
                        # Read past the group's pages too (its union row holds
                        # them): only the copies are predicated.
                        page = _packed_page(work_page_ref[base + g])
                        pl.when(g < count)(
                            functools.partial(
                                start_head_page, head_rows, slot, page, g, g % 2
                            )
                        )
                    continue

                for g in range(width):
                    pl.when(g < count)(
                        functools.partial(start_page, slot, base, kv_head, g, g % 2)
                    )

        for k, width in enumerate(widths):
            fits = most > (widths[k - 1] if k else 0)
            if width < pages_per_step:
                fits = fits & (most <= width)
            pl.when(fits)(functools.partial(body, width))

    def run_set(w, n, i):
        """Groups ``w .. w + n - 1`` (``n <= n_par`` tiles, set `i` of `n_par`
        tiles from the step's first: its output rows) in one body. The rows
        start at ``n_par * i * block_q``, a multiple of ``gcd(n, n_par) *
        block_q`` for a closing set of ``n < n_par`` tiles too."""
        if lean and not table_rows:
            start_set(w + n_par, n)
        else:
            for j in range(n):
                start_if(w + n_par + j, step_head(w + n_par + j))
        if not lean:
            for j in range(n):
                wait(w + j)
        outs = tuple([] for _ in range(n))
        lean_kw = (
            dict(init=False, step_first=b * tiles_per_step, head=step_head())
            if lean
            else {}
        )
        gs = [
            group(w + j, mode="setup", sink=None if sorted_sets else outs[j], **lean_kw)
            for j in range(n)
        ]
        count = functools.reduce(jnp.maximum, [g.count for g in gs])

        def store():
            if sorted_sets:  # each tile stored its own rows
                return
            block_q = o_ref.shape[1] // tiles_per_step
            rows = pl.ds(
                pl.multiple_of(n_par * i * block_q, math.gcd(n, n_par) * block_q),
                n * block_q,
            )
            o_ref[:, rows, :] = jnp.concatenate(
                [out.pop() for out in outs], axis=1
            ).astype(o_ref.dtype)

        for k, width in enumerate(widths):
            fits = count > (widths[k - 1] if k else 0)
            if width < pages_per_step:
                fits = fits & (count <= width)

            def all_of(width=width):
                # `lean`: waits in each width body: no group of the set holds
                # more pages, so fewer count bits (more code, fewer waits).
                if lean:
                    for j in range(n):
                        wait(w + j, width)
                # Each tile's QK dot is issued `_DECODE_QK_AHEAD` tiles ahead
                # of its softmax and p @ v, so the MXUs have the next tiles'
                # scores to compute while the VPU runs a tile's softmax (lean
                # sets only: the 32-token calls' plain 4-tile sets measured
                # +1.6..3.7% a step with it in the decode microbenchmark).
                steps = [g.attend_steps(width, True) for g in gs]
                ahead = min(_DECODE_QK_AHEAD, n) if lean else 0
                for j in range(n + ahead):
                    if j < n:
                        next(steps[j], None)
                    if j >= ahead:
                        for _ in steps[j - ahead]:
                            pass
                store()

            pl.when(fits)(all_of)

        @pl.when(count == 0)
        def _empty():
            for g in gs:
                g.empty()
            store()

    def n_at_a_time(i, carry):
        if sets:
            # The sets before the last start only step 0's groups.
            pl.when(i == n_sets - 1)(rest_ready)
        run_set(lo + n_par * i, n_par, i)
        return carry

    if rest % 2 or not sets:  # odd: no sets of 2 tiles to close a step with
        if sets:
            rest_ready()
        jax.lax.fori_loop(lo, hi, one_by_one, 0)
        return
    paired = hi - lo == tiles_per_step
    n_sets = jnp.where(paired, sets, 0)
    if sorted_sets:
        # The work list puts a step's one-group tiles first
        # (`_sorted_step_starts`): in a step with a tile of several groups, the
        # leading ones run in sets as a paired step's, the rest one by one.
        def one_group(g, carry):
            n, lead = carry
            both = msa_attention._FIRST_BIT | msa_attention._LAST_BIT
            lead = lead & ((work_meta_ref[g] & both) == both)
            return n + lead.astype(jnp.int32), lead

        singles, _ = jax.lax.fori_loop(
            lo, jnp.where(paired, lo, hi), one_group, (jnp.int32(0), True)
        )
        n_sets = jnp.where(paired, sets, singles // n_par)
    jax.lax.fori_loop(0, n_sets, n_at_a_time, 0)
    pl.when(n_sets == 0)(rest_ready)

    @pl.when(paired)
    def _pairs():
        if rest:  # the step's last 2-6 tiles (`_attention_call` keeps `rest` even)
            run_set(lo + n_par * sets, rest, sets)

    @pl.when(jnp.logical_not(paired))
    def _singles():
        jax.lax.fori_loop(lo + n_sets * n_par, hi, one_by_one, 0)


def _store_lse_heads(lse_ref, lse, tile):
    """Tile `tile`'s lse ``[Hg * Bq, 1]`` (row ``h * Bq + t``) into its tokens'
    columns of the head-major block ``lse_ref [Hg, W]`` (``W`` the tiles' tokens,
    whole 128-lane blocks past 128)."""
    num_heads, width = lse_ref.shape
    block_q = lse.shape[0] // num_heads
    per_vreg = _LANES // block_q  # tiles a 128-lane column block holds
    rows = lse.reshape(num_heads, block_q)
    rows = jnp.concatenate(
        [rows, jnp.zeros((num_heads, _LANES - block_q), rows.dtype)], axis=1
    )
    first = (tile % per_vreg) * block_q
    rows = pltpu.roll(rows, first, 1)
    lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, _LANES), 1)
    mine = (lane >= first) & (lane < first + block_q)
    if width < _LANES:  # one partial column block
        cols = pl.ds(0, width)
        mine, rows = mine[:, :width], rows[:, :width]
    else:
        cols = pl.ds(pl.multiple_of(tile // per_vreg * _LANES, _LANES), _LANES)
    lse_ref[:, cols] = jnp.where(mine, rows, lse_ref[:, cols])


def _merged_store_rows(block_q: int, num_heads: int, dtype) -> int:
    """The packed output window (`_store_unaligned_rows`) a tile's output is
    merged into, or 1 for a plain store: a window is the output dtype's
    sublane tile (16 rows for bf16). Blocks of 16 heads lower their 8-row
    stores (decode tiles); 8 heads did not (c64 head-parallel, j-d318070b)."""
    rows = 8 * 4 // jnp.dtype(dtype).itemsize
    # Tiles of fewer than 8 rows (K19 head-parallel block_q 4 / 2) store at
    # run-time offsets that are not sublane aligned: merged too.
    # dcp_heads_fold_max_tokens: with the DCP heads merge
    # folded into o_proj, the 16-head 8-row decode stores stopped lowering
    # (E2003, offset not provably a multiple of 16; T 48 / 96, served boot
    # j-c0f4b6f9): merged as well. Same values; off, the same kernel.
    # msa_local_kv_heads (TP 1 pipeline stage, 16 query heads per KV head):
    # the prefill tiles' 16-head 8-row stores hit the same E2003 (PP8 boot
    # j-e09d8bc3, `minimax_m3_msa_sparse_attention_lse`): merged as well.
    # Decode DP attention (`dp_plan.active`, 16 query heads per KV head on
    # one rank): the same E2003 (seen on a TP 1 local-heads stage): merged
    # as well.
    from vllm_torchtpu.models.minimax_m3.experimental import dp_plan

    merge_all = (
        model_plan.value("dcp_heads_fold_max_tokens") != 0
        or bool(model_plan.value("msa_local_kv_heads"))
        or dp_plan.active()
    )
    return rows if block_q % rows and (num_heads % rows or block_q < 8 or merge_all) else 1


def _store_unaligned_rows(o_ref, start, rows, packed, out):
    """Writes ``out [H, rows, D]`` (f32) to rows ``start ..`` of ``o_ref``
    when `rows` is not a multiple of the output's packed sublane tile
    (`packed`): a store at a run-time offset inside a packed tile does not
    lower (Mosaic E2003), so the tile holding the rows is read, merged and
    written whole. Tiles of a grid step run in order, so the rest of the
    packed tile holds an earlier tile's rows or rows a later one writes."""
    base = pl.multiple_of(start // packed * packed, packed)
    window = o_ref.at[:, pl.ds(base, packed), :]
    copies = jnp.concatenate([out.astype(jnp.float32)] * (packed // rows), axis=1)
    row = jax.lax.broadcasted_iota(jnp.int32, copies.shape, 1) + base
    mine = (row >= start) & (row < start + rows)
    window[...] = jnp.where(mine, copies, window[...].astype(jnp.float32)).astype(
        o_ref.dtype
    )


# dcp_fused_comms: the barrier semaphore of the head merge in the decode
# attention call (shared with the other one-shot MSA DCP collectives,
# `msa_dcp_gather.COLLECTIVE_ID`: every use waits for data its peers send
# after their barrier).
MERGE_COLLECTIVE_ID = 0
# Rows of the head merge's DMA semaphores.
_MERGE_PART, _MERGE_LSE = 0, 1


def _merge_epilogue(
    rank_ref,
    o_ref,
    lse_ref,
    recv_o,
    recv_lse,
    part_all,
    lse_all,
    send_sem,
    recv_sem,
    local_sem,
    *,
    steps_per_head,
    axis,
    replicas,
    interpret,
):
    """The DCP head merge's exchange at the end of each grid step of a decode
    attention call over every KV head (`_one_call_heads`, dcp_fused_comms):
    the step's output and LSE blocks (``o_ref [Hg, rows, D]``, ``lse_ref [1,
    tiles, 1, Hg * Bq]``, KV head ``b // steps_per_head``) go into the call's
    VMEM copies of every block (``part_all [G, steps, Hg, rows, D]``,
    ``lse_all [G, steps, tiles, 1, Hg * Bq]``); the last step sends rank ``p
    = h * replicas + j`` its query heads ``[j * Hl, (j + 1) * Hl)`` of KV
    head ``h`` (the heads the all-to-all merge gives it) and that KV head's
    LSE rows into its ``recv_o [dcp, steps, Hl, rows, D]`` / ``recv_lse
    [dcp, steps, tiles, 1, Hg * Bq]`` slot ``[rank]``, and waits for every
    rank's. Every rank sends to every peer offset once (a permutation per
    offset, as the CPU interpreter's remote copies need). Behind one barrier
    (signalled at step 0, waited before the sends), so a peer's outputs and
    semaphores are live. Bytes move unchanged: the merge after the call
    reads the all-to-all's values."""
    dcp = recv_o.shape[0]
    hl = recv_o.shape[2]
    b = pl.program_id(0)
    last = pl.num_programs(0) - 1
    head, step = b // steps_per_head, b % steps_per_head
    me = rank_ref[0]

    def device(d):
        # The CPU interpreter's discharge of a remote DMA takes a bare index
        # on a 1-D mesh; TPU takes the named axis.
        return d if interpret else {axis: d}

    def wait(ref, sem):
        # A local descriptor of the copy's size (one form for TPU and the
        # CPU interpreter, whose discharge of a remote wait does not trace).
        pltpu.make_async_copy(ref, ref, sem).wait()

    if not interpret:  # the CPU interpreter runs the ranks in lockstep

        @pl.when(b == 0)
        def _signal():
            barrier = pltpu.get_barrier_semaphore()
            for k in range(1, dcp):
                pl.semaphore_signal(
                    barrier,
                    inc=1,
                    device_id=device(jax.lax.rem(me + k, dcp)),
                    device_id_type=pl.DeviceIdType.MESH,
                )

    copies = (
        pltpu.make_async_copy(o_ref, part_all.at[head, step], local_sem.at[0]),
        pltpu.make_async_copy(lse_ref.at[0], lse_all.at[head, step], local_sem.at[1]),
    )
    for c in copies:
        c.start()
    for c in copies:
        c.wait()

    def mine(p):
        """Rank `p`'s blocks: its query heads of its KV head, and the LSEs."""
        kv = p // replicas
        heads = pl.ds(pl.multiple_of((p % replicas) * hl, hl), hl)
        return part_all.at[kv, :, heads], lse_all.at[kv]

    @pl.when(b == last)
    def _exchange():
        if not interpret:
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), dcp - 1)
        for k in range(1, dcp):
            peer = jax.lax.rem(me + k, dcp)
            for kind, src, dst in zip(
                (_MERGE_PART, _MERGE_LSE), mine(peer), (recv_o.at[me], recv_lse.at[me])
            ):
                pltpu.make_async_remote_copy(
                    src,
                    dst,
                    send_sem.at[kind, k],
                    recv_sem.at[kind, k],
                    device_id=device(peer),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
        own = [
            pltpu.make_async_copy(src, dst, local_sem.at[i])
            for i, (src, dst) in enumerate(zip(mine(me), (recv_o.at[me], recv_lse.at[me])))
        ]
        for c in own:
            c.start()
        for c in own:
            c.wait()
        for k in range(1, dcp):
            wait(recv_o.at[0], recv_sem.at[_MERGE_PART, k])
            wait(recv_lse.at[0], recv_sem.at[_MERGE_LSE, k])
        for k in range(1, dcp):
            wait(recv_o.at[0], send_sem.at[_MERGE_PART, k])
            wait(recv_lse.at[0], send_sem.at[_MERGE_LSE, k])


def merge_inputs(recv_o, recv_lse, num_tokens, block_q, rank, replicas):
    """The all-to-all merge's inputs (`msa_dcp_heads._merge_partials_a2a`)
    from a merging call's received blocks (`_merge_epilogue`): ``parts
    [dcp, Hl, T, D]`` (rank ``r``'s partial of this rank's heads) and ``lse
    [dcp, T, Hl]`` f32; ``rank`` this rank's index (int32 scalar)."""
    dcp, steps, hl, rows, head_dim = recv_o.shape
    parts = recv_o.transpose(0, 2, 1, 3, 4).reshape(dcp, hl, steps * rows, head_dim)
    tiles = steps * recv_lse.shape[2]
    lse = recv_lse.reshape(dcp, tiles, -1, block_q)  # lane h * Bq + t
    lse = jax.lax.dynamic_slice_in_dim(lse, (rank % replicas) * hl, hl, axis=2)
    lse = lse.transpose(0, 1, 3, 2).reshape(dcp, tiles * block_q, hl)
    return parts[:, :, :num_tokens], lse[:, :num_tokens]


def one_call_decode(num_tokens: int, num_kv_heads: int, block_q: int) -> bool:
    """Whether `_chunked_call` runs a decode step of `num_tokens` rows over
    `num_kv_heads` KV heads as one call (`_one_call_heads`; no page cache,
    read when traced)."""
    padded = -(-num_tokens // block_q) * block_q
    return (
        0 < num_tokens <= _DECODE_MAX_TOKENS
        and padded <= msa_attention.MAX_TOKENS_PER_CALL
        and num_kv_heads > 1
        and _flag(ONE_CALL_SLOT)
    )


class DcpSend(NamedTuple):
    """A one-call decode call that also sends each finished head block of
    its partial (and LSE) to the block's owner in a DCP group of `dcp` ranks
    on mesh axis `axis` (`_attention_call` `dcp_send`). With `pairs`, ranks
    ``2c, 2c + 1`` (the two cores of a chip) first merge their partials of a
    head block bound for another chip (an exchange between the two), and
    each sends one merged block: the recursive-halving merge's chip-to-chip
    bytes instead of the raw blocks' twice as many."""

    dcp: int
    axis: str
    pairs: bool = False
    # TPU_TIGHT_VMEM picks the call's limit (`msa_dcp_send_merge.tight_vmem_applies`).
    tight_vmem: bool = True
    # `pairs`: merge a non-own step's blocks at the next step's end
    # (`_dcp_pair_step`; `msa_dcp_send_merge.pair_defer_applies`).
    defer: bool = False
    # `defer`: the first step (the diagonal chip's head, `order_table`) still
    # merges and sends at its own end, so its two-hop sends leave a step
    # earlier (`msa_dcp_send_merge.pair_send_first_applies`).
    send_first: bool = False
    # `defer`: the last non-own step starts its copies to the sibling before
    # it merges the step before it, and each non-own step's merged block has
    # a buffer of its own, so no merge waits for an earlier step's merged
    # sends (`_dcp_pair_step`; `msa_dcp_send_merge.pair_early_applies`).
    early: bool = False
    # `pairs`: head chunks of a step's exchange with the sibling core
    # (`msa_dcp_send_merge.pair_chunks`).
    chunks: int = 4


# The barrier semaphore of `dcp_send` calls (the DCP merges' and the TP
# all-reduces' too: every use waits only for copies its peers start after
# their own barrier).
DCP_SEND_COLLECTIVE_ID = 0
# The DMA queue of `dcp_send`'s head-block copies.
DCP_SEND_PRIORITY = 0
# Head chunks of a `DcpSend.pairs` step's exchange with the sibling core: a
# chunk is merged (and leaves for its owner) while the next ones land
# (`DcpSend.chunks`' default).
DCP_PAIR_CHUNKS = DcpSend._field_defaults["chunks"]


def _attention_call(
    q,
    kv_cache,
    selected,
    local_page,
    local_limit,
    page_table,
    head,
    tile_offset,
    out,
    work,
    *,
    q_per_head,
    sm_scale,
    block_q,
    pages_per_step,
    interpret,
    scale_cache=None,
    scale_rows=None,
    step_widths=_STEP_WIDTHS,
    cache_size=0,
    cache_bf16=False,
    row_split=1,
    tiles_per_head=0,
    precision=frozenset(),
    pair=False,
    carry_full_width=False,
    pair_rows=False,
    q_in_hbm=False,
    pair_sorted=False,
    pair_ids=False,
    merge_to=None,
    merge_rank=None,
    table_copy=False,
    pair8=False,
    dcp_send=None,
    work_in_call=None,
):
    """One kernel call over the tiles ``tile_offset + [0, tiles)`` of the
    head-major ``q [G * Hg, T, D]``, ``selected [G, T, K]``, ``local_page``
    and ``local_limit [T, 1]``, for query heads ``[b * Hg, (b + 1) * Hg)``
    attending cache-row KV head ``k``, ``head = (k, b)`` (``int32[2]``) with
    ``tile_offset`` (``int32[1]``): scalar-prefetch inputs, not statics, so
    one kernel serves every head and chunk, and no call slices its inputs.

    ``work = (packed, tiles, tiles_per_step[, offsets])``: the call's
    `msa_attention._work_list` as `_packed_work` (or `_packed_work_kernel`,
    whose segment `offsets` it also gives) packs it.

    With `tiles_per_head`, the call's tiles are every KV head's
    (`_one_call_heads`): grid step ``b``'s tiles are head ``b * tiles_per_step
    // tiles_per_head``'s, and `head` and `tile_offset` are unused.

    Writes those heads' and tokens' rows of ``(out [G * Hg, T, D], lse
    [G, T / Bq, (1,) Hg * Bq])`` (a tile's lse a lane-dense row, ``h * Bq +
    t``; no unit axis in paired one-call calls, `lse_unit`, which write it
    head-major, ``[G * Hg, T]`` padded to 128-lane blocks, `lse_heads`): into `out` in
    place when given (an earlier call's result), else into new arrays whose
    other rows are unset. A 4-bit `kv_cache` takes its `scale_cache` and
    `scale_rows` (`_kernel`'s `fp4_rows`).

    `pair_ids` (`pair` calls): the work list's union slots carry their pages
    (`_packed_work_kernel` `table_rows`); the table is not read.

    `table_copy` (msa_decode_opt ``tcopy``): a `pair` call that
    would scalar-prefetch the whole table (no `pair_rows`, no `pair_ids`)
    copies only its front into SMEM (`_pair_loop`).

    `merge_to` ``(axis, dcp, replicas, interpret)`` (`_one_call_heads` only,
    dcp_fused_comms): the call also sends every DCP rank its query heads'
    partials and LSEs (`_merge_epilogue`, ``merge_rank`` this rank's index
    ``int32[1]``) and returns the ones it received after the two outputs. Its
    lse keeps the ``[G, T / Bq, 1, Hg * Bq]`` layout (no `lse_unit` /
    `lse_heads` relayout) the merge's inputs read (`merge_inputs`).

    `work_in_call` ``(token_base, rows, table, length, sort_steps)``
    (`pair_ids` calls; ``work = (None, tiles, tiles_per_step, offsets)``):
    the call builds its `_packed_work_ids` work list of ``length`` words
    itself, at its first grid step, from the tiles' keys ``rows [tiles, Bq *
    K]``, the table ``[rows, row_words]`` and each token's first key
    ``token_base`` (scalar-prefetched in the work list's place), into VMEM
    and then SMEM, where the grid steps read it.

    `dcp_send` (`DcpSend`; one-call paired decode calls of one KV head a
    grid step; ``head = (0, rank, order[0], .., order[G - 1])``): the call's
    KV head ``h`` is cache-row head ``order[h]``, whose query heads it reads
    (the caller ordered the selections to match), and at the end of each
    grid step its query heads' head blocks of ``num_q_heads / dcp`` heads go
    to their owners (rank ``r`` owns query heads ``[r, r + 1) * num_q_heads /
    dcp``; with `DcpSend.pairs` merged on chip first) by remote DMA, which
    run under the next steps. Two more outputs take the peers' blocks,
    ``recv [dcp, Hl, T, D]`` and ``recv_lse [dcp, Hl, lse_cols]`` (slot = the
    sender; its own slot unwritten), complete when the call returns (its last
    step waits for them): `msa_dcp_send_merge.finish` merges them."""
    num_q_heads, num_tokens, head_dim = q.shape
    num_heads = q_per_head
    _, rows_per_page, packing, _ = kv_cache.shape
    # One KV head's [K | V] slice of each row.
    row_width = 2 * head_dim
    topk = selected.shape[2]
    packed, tiles, tiles_per_step = work[:3]
    wl_inputs, wl_scratch = (), []
    if work_in_call is not None:
        packed, wl_rows, wl_table, wl_length, wl_sort = work_in_call
        assert pair_ids and len(work) > 3 and out is None, "work_in_call: pair_ids"
        wl_inputs = (wl_rows, wl_table)
        # The work list's VMEM (the table, ~256 KiB served, and a window row
        # a tile) is held for the whole call, beside its page ring.
        wl_scratch = _work_ids_scratch(*wl_rows.shape, wl_table.shape) + [
            pltpu.VMEM((1, wl_length), jnp.int32),
            pltpu.SMEM((1, wl_length), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ]
    groups_per_tile = msa_attention._groups_per_tile(block_q, topk, pages_per_step)
    num_steps = tiles // tiles_per_step
    max_groups = tiles * groups_per_tile
    union_len = max_groups * pages_per_step
    offsets = (
        work[3]
        if len(work) > 3
        else (0, union_len, union_len + max_groups, union_len + 2 * max_groups)
    )
    # K19 "pk" (`_packed_plan`): a fifth offset places the cache table.
    cache_at = (
        offsets[4] if len(offsets) > 4 else union_len + 2 * max_groups + num_steps + 1
    )

    merge = merge_to is not None

    def kernel(packed_ref, *refs, **kwargs):
        if merge:
            # The head merge's refs out of `_kernel`'s view: its scratch after
            # every other, the rank after the inputs, the received partials
            # after `out` and `lse`. (The table, head and offset refs and the
            # five tensor inputs come first in both table layouts: 8 refs.)
            *refs, part_all, lse_all, m_send, m_recv, m_local = refs
            at = 8 + len(scale_inputs) + len(in_place)
            rank_ref, o_ref, lse_ref, recv_o, recv_lse = refs[at : at + 5]
            refs = (*refs[:at], o_ref, lse_ref, *refs[at + 5 :])
        if work_in_call is not None:  # `_work_ids_scratch` + VMEM / SMEM lists, sem
            refs, wl_scratch_refs, wl_vmem, wl_smem, wl_sem = (
                refs[:-8], refs[-8:-3], *refs[-3:]
            )
            at = num_inputs - 1  # the call's own operands end here
            wl_rows_ref, wl_table_hbm = refs[at], refs[at + 1]
            refs = (*refs[:at], *refs[at + 2:])
        send = None
        if dcp_send is not None:
            pair = None
            if dcp_send.pairs:  # `_dcp_pair_scratch`'s 7 buffers (9: `defer`)
                n_pair = 9 if dcp_send.defer else 7
                refs, pair = refs[:-n_pair], refs[-n_pair:]
            *refs, recv_sem, recv_lse_sem, send_sem = refs
            at = num_inputs - 1  # the outputs, after every operand but `packed`
            head_ref = refs[0 if table_any else 1]
            send = (head_ref, refs[at], refs[at + 1], *refs[at + 2 : at + 4],
                    recv_sem, recv_lse_sem)
            refs = (*refs[:at + 2], *refs[at + 4:])
            _dcp_send_begin(*send, dcp_send, interpret, send_sem, pair=pair, **send_kw)
        if q_manual:
            *refs, q_buf, q_sem = refs
        if table_rows:
            *refs, rows_ref, sems, window_ref = refs
            kwargs["table_rows"] = (rows_ref, sems, window_ref)
        if table_copy:
            *refs, smem_table, table_sems = refs
        if table_any:
            head_ref, offset_ref, *ins, table_ref = refs[:7]
            if table_copy:
                kwargs["table_copy"] = (table_ref, table_sems)
                table_ref = smem_table
            refs = (table_ref, head_ref, offset_ref, *ins, *refs[7:])
        if q_manual:  # refs: (table, head, offset, q, ...)
            b, q_hbm = pl.program_id(0), refs[3]

            def q_copy(step):
                if heads_per_step > 1:
                    first = 0
                    heads = pl.ds(step * step_heads, step_heads)
                else:
                    first = pl.multiple_of(step % steps_per_head * q_rows, q_rows)
                    head = step // steps_per_head
                    if dcp_send is not None:
                        head = refs[1][2 + head]
                    heads = pl.ds(head * num_heads, num_heads)
                src = q_hbm.at[heads, pl.ds(first, q_rows)]
                slot = step % 2
                return pltpu.make_async_copy(src, q_buf.at[slot], q_sem.at[slot])

            pl.when(b == 0)(lambda: q_copy(0).start())
            pl.when(b + 1 < pl.num_programs(0))(lambda: q_copy(b + 1).start())
            refs = (*refs[:3], q_buf.at[b % 2], *refs[4:])
            kwargs["q_ready"] = lambda: q_copy(b).wait()
        if work_in_call is not None:
            # `_DECODE_WORK_LIST_LATE_UNIONS`: the first grid step's unions
            # (copied under the group words) and the words after the unions
            # reach SMEM first; the later steps' unions land under the first
            # step's sets (`_pair_loop` `step0_rest`).
            first = tiles_per_step * groups_per_tile * pages_per_step
            late = (
                _DECODE_WORK_LIST_LATE_UNIONS and num_steps > 1 and offsets[0] == 0
                and first < offsets[1]
            )
            spans = [(0, first), (offsets[1], wl_length), (first, offsets[1])]
            wl_copies = [
                pltpu.make_async_copy(
                    wl_vmem.at[:, pl.ds(lo, hi - lo)],
                    wl_smem.at[:, pl.ds(lo, hi - lo)],
                    wl_sem.at[k // 2],
                )
                for k, (lo, hi) in enumerate(spans if late else [(0, wl_length)])
            ]

            # After the first query block's copy starts: it lands under this.
            @pl.when(pl.program_id(0) == 0)
            def _work_list():
                _work_ids_body(
                    packed_ref, wl_rows_ref, wl_table_hbm, wl_vmem, *wl_scratch_refs,
                    block_q=block_q, pages_per_step=pages_per_step,
                    tiles_per_step=tiles_per_step, offsets=offsets,
                    sort_steps=wl_sort, tokens=packed_ref.shape[0],
                    unions_done=wl_copies[0].start if late else None,
                )  # fmt: skip
                for copy in wl_copies[1:] if late else wl_copies:
                    copy.start()
                for copy in wl_copies[:2]:
                    copy.wait()

            if late:
                kwargs["step0_rest"] = wl_copies[2].wait
            packed_ref = wl_smem.at[0]
        _kernel(
            packed_ref.at[pl.ds(offsets[0], union_len)],
            packed_ref.at[pl.ds(offsets[1], max_groups)],
            packed_ref.at[pl.ds(offsets[2], max_groups)],
            *refs,
            block_start_ref=packed_ref.at[pl.ds(offsets[3], num_steps + 1)],
            cache_ref=(
                packed_ref.at[pl.ds(cache_at, cache_size + 2)] if cache_size else None
            ),
            pages_per_step=pages_per_step,
            **kwargs,
        )
        if merge:
            _merge_epilogue(
                rank_ref,
                o_ref,
                lse_ref,
                recv_o,
                recv_lse,
                part_all,
                lse_all,
                m_send,
                m_recv,
                m_local,
                steps_per_head=steps_per_head,
                axis=merge_to[0],
                replicas=merge_to[2],
                interpret=merge_to[3],
            )
        if send is not None:
            _dcp_send_blocks(
                *send, send_sem, dcp_send, interpret, num_steps=num_steps, pair=pair,
                **send_kw,
            )

    steps_per_head = tiles_per_head // tiles_per_step if tiles_per_head else 0
    # One-call calls whose grid step takes several KV heads' tiles
    # (`_one_call_heads` `heads_per_step`): a step's blocks hold those heads'
    # rows of every token.
    heads_per_step = (
        tiles_per_step // tiles_per_head
        if tiles_per_head and tiles_per_step > tiles_per_head
        else 1
    )
    assert heads_per_step == 1 or tiles_per_step % tiles_per_head == 0
    step_heads = num_heads * heads_per_step
    step_rows = tiles_per_step // heads_per_step * block_q
    send_kw = dict(
        heads_per_step=heads_per_step, q_per_head=num_heads,
        num_kv_heads=num_q_heads // num_heads,
    )

    def tile_block(b, *prefetch):  # (packed, [table], heads, offset)
        if heads_per_step > 1:
            return (0, 0)
        if steps_per_head:
            return (b % steps_per_head, 0)
        return (prefetch[-1][0] // tiles_per_step + b, 0)

    def head_major_block(w, *prefetch):
        if heads_per_step > 1:
            return (w, 0, 0)
        if steps_per_head:
            return (w // steps_per_head, *tile_block(w, *prefetch))
        return (prefetch[-2][1], *tile_block(w, *prefetch))

    def q_block(w, *prefetch):
        """`dcp_send`: the call's KV head ``w`` reads the query heads of its
        cache-row head (`head_order`)."""
        if dcp_send is None:
            return head_major_block(w, *prefetch)
        return (prefetch[-2][2 + w], *tile_block(w, *prefetch))

    def lse_block(w, *prefetch):  # `lse_unit` / `lse_heads` are set with `pair` below
        if lse_heads:
            return (head_major_block(w, *prefetch)[0], 0)
        return head_major_block(w, *prefetch) + (0,) * lse_unit

    aliased = out is not None
    in_place = (pl.BlockSpec(memory_space=pl.ANY),) * 2 if aliased else ()
    fp4 = scale_rows is not None
    transposed = not fp4 and block_q >= msa_attention.DEFAULT_BLOCK_Q
    scale_inputs = (scale_cache,) if fp4 else ()
    # K16 "r<N>": 4-bit calls prefetch N groups ahead (page cache calls that
    # stream use the cache's flat buffer, so no more VMEM up to its size).
    k16 = k16_levers() if fp4 else frozenset()
    ring = 1 + (_k16_int(k16, "r", _FP4_PREFETCH) if fp4 else 1)
    # `pair` (decode, streamed): tiles per body (sets of them a grid step,
    # the last 2-6 tiles of an even step one more set): the most, up to
    # `pair`, an even step holds (2 for odd steps; msa_decode_pair8), or
    # halved for odd steps or fewer tiles (pair4); that many running groups
    # + as many in flight.
    pair = (2 if pair is True else int(pair)) if (
        not cache_size and not transposed and row_split == 1
    ) else 0
    if pair8 and pair > 2:
        pair = 2 if tiles_per_step % 2 else max(2, min(pair, tiles_per_step) // 2 * 2)
    while pair > 2 and (tiles_per_step % 2 or tiles_per_step < pair):
        pair //= 2
    if pair:
        ring = 2 * pair
    # Streamed pages (no page cache; `pair` only with `pair_rows`): the table
    # stays out of SMEM, its rows copied a group ahead (two ahead measured the
    # same). A table copies in whole rows: a plain one is padded to them, a
    # packed one (its halves split at its length) must hold them.
    rows_short = page_table.shape[0] % _TABLE_ROW
    packed_short = rows_short and page_table_lib.is_packed(page_table)
    table_rows = (
        not pair_ids
        and not cache_size
        and (not pair or bool(pair_rows))
        and not packed_short
    )
    assert not pair_ids or pair, "pair_ids: a pair call's work list"
    # `table_copy` (msa_decode_opt ``tcopy``): a paired call
    # that would scalar-prefetch the whole table copies only its front
    # (`_pair_loop`).
    table_copy = bool(
        pair
        and table_copy
        and not table_rows
        and not pair_ids
        and not page_table_lib.is_packed(page_table)
        and page_table.shape[0] % _TABLE_ROW == 0
    )
    # The table stays in HBM (not scalar-prefetched) for row streaming, or
    # unread with `pair_ids`, or its front copied with `table_copy`.
    table_any = table_rows or pair_ids or table_copy
    row_slots = ring
    if table_rows and rows_short:
        page_table = jnp.pad(page_table, (0, _TABLE_ROW - rows_short))
    # Page buffers: a ring of groups, or (page cache) one flat array of
    # max(cache_size, ring groups) pages; the cache's semaphore row follows.
    if cache_size:
        buffers = (max(cache_size, ring * pages_per_step),)
        semaphores = (ring + 1, pages_per_step)
    else:
        # Streaming only: one semaphore per ring slot (`page_copies`).
        buffers = (ring, pages_per_step)
        semaphores = (ring, 1)
    scale_scratch = (
        (
            pltpu.VMEM(buffers + (1,) + scale_cache.shape[1:], jnp.float32),
            pltpu.SemaphoreType.DMA(semaphores),
        )
        if fp4
        else ()
    )
    bf16_cache = bool(cache_size and cache_bf16 and fp4)
    bf16_scratch = (
        (pltpu.VMEM((cache_size, rows_per_page * 8, row_width), jnp.bfloat16),)
        if bf16_cache
        else ()
    )
    if row_split < 1 or num_heads % row_split or (num_heads // row_split * block_q) % 128:
        row_split = 1
    # `pair` one-call calls with q in HBM copy each grid step's query block
    # themselves, the first after the call's first page copies start and the
    # next one a step ahead, instead of the pipeline's copy ahead of the body.
    q_rows = step_rows
    # A paired one-call decode call (a KV head's tiles one grid step) writes
    # its lse as [G, tiles, Hg * Bq]: the block spans the tile axis, so it
    # needs no unit sublane axis, whose squeeze XLA ran as a reduce after the
    # call (decode twin: 0.6-0.7 us a layer at 16 / 32 / 64 tokens).
    # msa_decode_pair8 only (off: the unit axis, as before).
    lse_unit = merge or not (
        pair8 and pair and (steps_per_head == 1 or heads_per_step > 1) and not aliased
    )
    # Such a call writes its lse head-major, [G * Hg, T], the layout the DCP
    # head merge reads: no relayout of the [G, tiles, Hg * Bq] rows after it
    # (served decode capture: four XLA copies, 0.57 us a layer at T=128).
    # (Its [Hg, W] block tiles the sublanes: Hg a multiple of 8.)
    lse_heads = (
        _DECODE_LSE_HEADS
        and not merge
        and not lse_unit
        and num_heads * block_q == _LANES
        and num_heads % 8 == 0
    )
    # Its columns: past one 128-lane block, whole ones (a tile's store is one).
    lse_cols = (
        num_tokens if num_tokens <= _LANES else pl.cdiv(num_tokens, _LANES) * _LANES
    )
    assert heads_per_step == 1 or lse_heads, "several heads a step: lse_heads"
    if dcp_send is not None:
        local = num_q_heads // dcp_send.dcp
        assert tiles_per_head and lse_heads and not aliased, "dcp_send: one-call decode"
        assert steps_per_head == 1 and heads_per_step == 1, "dcp_send: a KV head a step"
        assert num_q_heads % dcp_send.dcp == 0 and num_heads % local == 0, (
            num_q_heads, num_heads, dcp_send)
        assert not dcp_send.pairs or (
            num_heads == 2 * local and num_q_heads // num_heads * 2 == dcp_send.dcp
            and local % dcp_send.chunks == 0
        ), "dcp_send pairs: two head blocks a KV head, a KV head a chip, whole chunks"
    q_manual = bool(
        _DECODE_Q_MANUAL and pair8 and pair and q_in_hbm
        and (steps_per_head or heads_per_step > 1)
        and (steps_per_head == 1 or heads_per_step > 1 or q_rows % 32 == 0)
    )
    merge_scratch, merge_shapes, merge_vmem = (), [], 0
    if merge:
        dcp, replicas = merge_to[1], merge_to[2]
        num_kv = num_q_heads // num_heads
        if aliased or not steps_per_head or num_kv * replicas != dcp or num_heads % replicas:
            raise ValueError(
                f"head merge in the attention call needs one call over every KV "
                f"head: {num_kv} KV heads x {replicas} replicas, dcp {dcp}, "
                f"{num_heads} query heads a KV head, aliased={aliased}, "
                f"tiles_per_head={tiles_per_head}"
            )
        rows = tiles_per_step * block_q
        out_dtype = _out_dtype(q.dtype)
        part_shape = (num_kv, steps_per_head, num_heads, rows, head_dim)
        lse_shape = (num_kv, steps_per_head, tiles_per_step, 1, num_heads * block_q)
        merge_scratch = (
            pltpu.VMEM(part_shape, out_dtype),  # every KV head's partials
            pltpu.VMEM(lse_shape, jnp.float32),  # and LSEs
            pltpu.SemaphoreType.DMA((2, dcp)),  # sends, by peer offset
            pltpu.SemaphoreType.DMA((2, dcp)),  # receives, by peer offset
            pltpu.SemaphoreType.DMA((2,)),  # local copies
        )
        merge_shapes = [
            jax.ShapeDtypeStruct(
                (dcp, steps_per_head, num_heads // replicas, rows, head_dim), out_dtype
            ),
            jax.ShapeDtypeStruct((dcp,) + lse_shape[1:], jnp.float32),
        ]
        merge_vmem = math.prod(part_shape) * jnp.dtype(out_dtype).itemsize + (
            math.prod(lse_shape[:3]) * 8 * _round_up(num_heads * block_q, 128) * 4
        )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3 if table_any else 4,
        grid=(num_steps,),
        in_specs=[
            pl.BlockSpec(memory_space=pl.ANY)
            if q_manual
            else pl.BlockSpec((step_heads, step_rows, head_dim), q_block),
            pl.BlockSpec(
                (None if heads_per_step == 1 else heads_per_step, step_rows, topk),
                head_major_block,
            ),
            pl.BlockSpec((step_rows, 1), tile_block),
            pl.BlockSpec((step_rows, 1), tile_block),
            *((pl.BlockSpec(memory_space=pl.ANY),) if table_any else ()),
            pl.BlockSpec(memory_space=pl.ANY),
            *(pl.BlockSpec(memory_space=pl.ANY) for _ in scale_inputs),
            *(
                (pl.BlockSpec(wl_rows.shape, lambda *_: (0, 0)),
                 pl.BlockSpec(memory_space=pl.ANY))
                if wl_inputs
                else ()
            ),
            *in_place,
            *((pl.BlockSpec(memory_space=pltpu.SMEM),) if merge else ()),
        ],
        out_specs=[
            pl.BlockSpec((step_heads, step_rows, head_dim), head_major_block),
            pl.BlockSpec(
                (step_heads, lse_cols)
                if lse_heads
                else (1, tiles_per_step) + (1,) * lse_unit + (num_heads * block_q,),
                lse_block,
            ),
            *((pl.BlockSpec(memory_space=pl.ANY),) * 2 if merge else ()),
            # `dcp_send`: the received blocks stay in HBM until the merge
            # reads them (memory-space assignment must not move them).
            *(
                (pl.BlockSpec(memory_space=pltpu.HBM),) * 2
                if dcp_send is not None
                else ()
            ),
        ],
        scratch_shapes=[
            # m, l, acc: rows on sublanes for `attend`, lanes for `attend_t`.
            *(
                [
                    pltpu.VMEM((num_heads * block_q, 1), jnp.float32),
                    pltpu.VMEM((num_heads * block_q, 1), jnp.float32),
                    pltpu.VMEM((num_heads * block_q, head_dim), jnp.float32),
                ]
                if not transposed
                else [
                    pltpu.VMEM((1, num_heads * block_q), jnp.float32),
                    pltpu.VMEM((1, num_heads * block_q), jnp.float32),
                    pltpu.VMEM((head_dim, num_heads * block_q), jnp.float32),
                ]
            ),
            pltpu.VMEM(
                buffers + (1, rows_per_page, packing, row_width), kv_cache.dtype
            ),
            pltpu.SemaphoreType.DMA(semaphores),
            *scale_scratch,
            *bf16_scratch,
            *(
                (
                    pltpu.SMEM(
                        (row_slots * pages_per_step * _TABLE_ROW,), page_table.dtype
                    ),
                    pltpu.SemaphoreType.DMA((row_slots,)),
                    pltpu.SMEM((2 * row_slots,), jnp.int32),
                )
                if table_rows
                else ()
            ),
            *(
                (
                    pltpu.SMEM(page_table.shape, page_table.dtype),
                    # One per bit of the table's row count (`_pair_loop`).
                    pltpu.SemaphoreType.DMA(
                        ((page_table.shape[0] // _TABLE_ROW).bit_length(),)
                    ),
                )
                if table_copy
                else ()
            ),
            *(
                (
                    pltpu.VMEM((2, step_heads, q_rows, head_dim), q.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                )
                if q_manual
                else ()
            ),
            *merge_scratch,
            # `dcp_send`: the peers' o / lse arrivals; the sends of a grid
            # step (by its parity), o / lse.
            *(
                (pltpu.SemaphoreType.DMA(()),) * 2 + (pltpu.SemaphoreType.DMA((2, 2)),)
                if dcp_send is not None
                else ()
            ),
            *(
                _dcp_pair_scratch(dcp_send, num_q_heads, num_tokens, head_dim, lse_cols,
                                  heads_per_step)
                if dcp_send is not None and dcp_send.pairs
                else ()
            ),
            *wl_scratch,
        ],
    )
    num_inputs = 4 + 5 + len(scale_inputs)
    tight = dcp_send is None or dcp_send.tight_vmem
    # `dcp_send`'s remote copies lower only inside a shard_map: without a
    # probe mesh, TPU_TIGHT_VMEM's probes all fail and the call keeps 48 MiB.
    probe = (
        {"probe_mesh": (dcp_send.axis, dcp_send.dcp)}
        if dcp_send is not None and tight
        else {}
    )
    return (tight_vmem.pallas_call if tight else pl.pallas_call)(
        functools.partial(
            kernel,
            sm_scale=sm_scale,
            aliased=aliased,
            tiles_per_step=tiles_per_step,
            groups_per_tile=groups_per_tile,
            transposed=transposed,
            step_widths=step_widths,
            bf16_cache=bf16_cache,
            row_split=row_split,
            tiles_per_head=tiles_per_head,
            precision=(precision if fp4 else precision & frozenset(_FP8_LEVERS))
            | max_free_levers()
            | (k1_levers() | k16_levers() | k19_levers() if fp4 else frozenset()),
            pair=pair,
            carry_full_width=carry_full_width,
            sorted_sets=bool(pair) and pair_sorted,
            packed_ids=pair_ids,
            # `lean` sets: msa_decode_pair8 only.
            lean=bool(pair) and pair8 and decode_lean(num_tokens),
            lse_heads=lse_heads,
            heads_per_step=heads_per_step,
            head_order=dcp_send is not None,
            **({"fp4_rows": scale_rows} if fp4 else {}),
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(
                (num_q_heads, num_tokens, head_dim), _out_dtype(q.dtype)
            ),
            jax.ShapeDtypeStruct(
                (num_q_heads, lse_cols)
                if lse_heads
                else (num_q_heads // num_heads, num_tokens // block_q)
                + (1,) * lse_unit
                + (num_heads * block_q,),
                jnp.float32,
            ),
            *merge_shapes,
            *(_dcp_send_shapes(dcp_send, num_q_heads, num_tokens, head_dim, lse_cols)
              if dcp_send is not None else ()),
        ],
        input_output_aliases=({num_inputs: 0, num_inputs + 1: 1} if aliased else {}),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # The head merge's barrier (`_merge_epilogue`).
            **({"collective_id": MERGE_COLLECTIVE_ID} if merge else {}),
            **(
                {"collective_id": DCP_SEND_COLLECTIVE_ID}
                if dcp_send is not None
                else {}
            ),
            # The bf16 page cache (64 KB a slot) sits beside the 4-bit one.
            vmem_limit_bytes=min(64 * 1024 * 1024, merge_vmem + (
                min(
                    63 * 1024 * 1024,
                    msa_attention._VMEM_LIMIT_BYTES + cache_size * rows_per_page * 8 * row_width * 2,
                )
                if bf16_cache
                # A page cache past ~1.6K slots (20 KB a 4-bit slot) needs more
                # than the default limit; smaller ones keep it.
                else max(
                    msa_attention._VMEM_LIMIT_BYTES,
                    min(
                        63 * 1024 * 1024,
                        buffers[0] * (rows_per_page * packing * row_width + (
                            scale_cache.shape[1] * scale_cache.shape[2] * 4 if fp4 else 0
                        )) + 16 * 1024 * 1024,
                    ),
                )
            )),
            # Every copy's page comes from the page table, so the checks only
            # add scalar work to each step (as the ragged paged attention).
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        # Remote copies take the multi-device interpreter.
        interpret=(
            (pltpu.InterpretParams() if interpret else False)
            if dcp_send is not None
            else interpret
        ),
        # `dcp_send`: the call now carries the merge's transfers; it states the
        # merge's duration (`msa_dcp_merge_rh.cost_estimate`) so XLA schedules
        # weight prefetches (the o_proj weight) under it, as under the merge.
        cost_estimate=(
            _dcp_send_cost(num_q_heads, num_tokens, head_dim)
            if dcp_send is not None
            else cost_hint.estimate("attend", num_tokens)
        ),
        **probe,
        name="minimax_m3_msa_sparse_attention_lse",
    )(
        packed,
        *(() if table_any else (page_table,)),
        head,
        tile_offset,
        # `q_in_hbm`: the grid's q blocks stream from HBM under the compute,
        # with no whole-q copy into VMEM ahead of the call.
        pltpu.with_memory_space_constraint(q, pltpu.HBM) if q_in_hbm else q,
        selected,
        local_page,
        local_limit,
        *((page_table,) if table_any else ()),
        kv_cache,
        *scale_inputs,
        *wl_inputs,
        *(out if aliased else ()),
        *((jnp.asarray(merge_rank, jnp.int32).reshape(1),) if merge else ()),
    )


def _dcp_send_cost(num_q_heads, num_tokens, head_dim):
    """The merge's stated duration, as the merge states it
    (dcp_heads_merge_rh_cost_estimate)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_merge_rh

    if not model_plan.value("dcp_heads_merge_rh_cost_estimate"):
        return None
    return msa_dcp_merge_rh.cost_estimate(num_q_heads, num_tokens, head_dim)


def _dcp_send_shapes(spec, num_q_heads, num_tokens, head_dim, lse_cols):
    """`_attention_call` `dcp_send`'s extra outputs."""
    local = num_q_heads // spec.dcp
    return (
        jax.ShapeDtypeStruct((spec.dcp, local, num_tokens, head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((spec.dcp, local, lse_cols), jnp.float32),
    )


def _dcp_send_each(step, op, head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem,
                   recv_lse_sem, send_sem, spec, interpret, *, heads_per_step,
                   q_per_head, num_kv_heads):
    """``op(copy)`` on each of grid step `step`'s head-block sends to a peer,
    the o and the lse copy of each block (`_attention_call` `dcp_send`)."""
    me = head_ref[1]
    local = recv.shape[1]
    blocks = q_per_head // local
    parity = jax.lax.rem(step, 2)
    for i in range(heads_per_step):
        head = head_ref[2 + step * heads_per_step + i]
        for j in range(blocks):
            owner = head * blocks + j
            rows = pl.ds(i * q_per_head + j * local, local)

            @pl.when(owner != me)
            def _send(owner=owner, rows=rows):
                device = owner if interpret else {spec.axis: owner}
                pairs = ((o_ref, recv, recv_sem), (lse_ref, recv_lse, recv_lse_sem))
                for k, (src, dst, sem) in enumerate(pairs):
                    op(pltpu.make_async_remote_copy(
                        src.at[rows], dst.at[me], send_sem.at[parity, k], sem,
                        device_id=device, device_id_type=pl.DeviceIdType.MESH,
                    ))


def _dcp_pair_scratch(
    spec, num_q_heads, num_tokens, head_dim, lse_cols, heads_per_step
):
    """`DcpSend.pairs` scratch: the sibling's raw blocks, the merged blocks
    to send (by step parity, head of the step), the merge's weight rows and
    the copies' semaphores; with `DcpSend.defer`, this rank's kept blocks."""
    local = num_q_heads // spec.dcp
    block = (2, heads_per_step, local)
    keep = (
        pltpu.VMEM(block + (num_tokens, head_dim), jnp.bfloat16),
        pltpu.VMEM(block + (lse_cols,), jnp.float32),
    ) if spec.defer else ()
    merged = (_dcp_merged_slots(spec), heads_per_step, local)
    return (
        pltpu.VMEM(block + (num_tokens, head_dim), jnp.bfloat16),  # sibling's block
        pltpu.VMEM(block + (lse_cols,), jnp.float32),
        pltpu.VMEM(merged + (num_tokens, head_dim), jnp.bfloat16),  # merged, to send
        pltpu.VMEM(merged + (lse_cols,), jnp.float32),
        pltpu.VMEM((2 * local, pl.cdiv(num_tokens, _LANES) * _LANES), jnp.float32),
        pltpu.SemaphoreType.DMA((2, heads_per_step, 2)),  # sibling copy sent
        # Sibling copy received: its lse, then each head chunk of its o.
        pltpu.SemaphoreType.DMA((2, heads_per_step, 1 + spec.chunks)),
        *keep,
    )


def _dcp_merged_slots(spec):
    """Buffers of a `DcpSend.pairs` call's merged blocks: by step parity, or
    (`DcpSend.early`) one per non-own step (the call's 4 KV heads, one a
    step, the own last)."""
    return 3 if spec.defer and spec.early else 2


def _dcp_pair_weights(la, lb, out_lse, fac_ref, num_tokens):
    """The weights of the LSE merge of two partials of a head block
    (`msa_dcp_merge_rh`'s pairwise merge) from their LSE rows ``[Hl, >= T]``
    f32: writes the merged LSE rows and returns ``[T padded, 2 Hl]``, a weight
    column per (partial, head) (`_dcp_pair_heads`)."""
    local = out_lse.shape[0]
    t = num_tokens
    la, lb = la[...], lb[...]
    m = jnp.maximum(la, lb)
    m = jnp.where(m == -jnp.inf, 0.0, m)
    wa, wb = jnp.exp(la - m), jnp.exp(lb - m)
    total = wa + wb
    inv = jnp.where(total > 0, 1.0 / jnp.where(total > 0, total, 1.0), 0.0)
    fac_ref[:local, :t] = (wa * inv)[:, :t]
    fac_ref[local:, :t] = (wb * inv)[:, :t]
    out_lse[...] = m + jnp.log(total)
    return fac_ref[...].T


def _dcp_pair_heads(va, vb, out, fac, heads, num_tokens):
    """The pairwise merge of heads `heads` of two partials ``[Hl, T, D]``
    bf16 into ``out`` (normalized, bf16) with `_dcp_pair_weights`' columns
    `fac`."""
    local, t = out.shape[0], num_tokens
    for h in heads:
        # A zero weight meets a zero partial (a rank that attended nothing for
        # a token writes zeros), never NaN.
        o = (va[h].astype(jnp.float32) * fac[:t, h:h + 1]
             + vb[h].astype(jnp.float32) * fac[:t, local + h:local + h + 1])
        out[h] = o.astype(out.dtype)


def _dcp_pair_step(step, op, head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem,
                   recv_lse_sem, send_sem, spec, interpret, pair, *, heads_per_step,
                   q_per_head, num_kv_heads, mode, num_steps=None):
    """`DcpSend.pairs`: grid step `step`'s copies. ``mode="send"``: per head
    of the step, the own chip's head sends the sibling its raw block; another
    chip's head sends the sibling its raw block bound for the sibling's
    same-index owner, waits for the sibling's, merges the pair and sends the
    merged block to this rank's same-index owner on that chip.
    ``mode="retire"``: ``op`` on the step's sends to peers (to wait);
    ``"retire_raw"`` / ``"retire_merged"``: its raw / merged sends only.

    With `DcpSend.defer` (`pair` holds the keep buffers) each non-own step
    keeps its own block, and one followed by another non-own step merges it
    at the next step's end, when the sibling's block has landed under that
    step's body: the sibling's lateness and the block's transfer leave the
    step's tail. That merge runs before the step starts its own raw copies,
    so the sibling cannot overwrite the landed block (its next copy into it
    follows its merge of this rank's next block). A merged block's sends
    are then waited when its buffer is next written (the merge two steps
    later), not at the start of the second step after it.

    With `DcpSend.early` the last non-own step waits for the sibling's lse of
    the step before (which the sibling sends after merging the block this
    step's copies overwrite), starts its copies, and only then merges the
    step before, so the sibling's wait for them does not include that merge;
    each non-own step's merged block has its own buffer (`_dcp_merged_slots`),
    so the merges wait for no earlier sends and the drain retires them all."""
    sib_o, sib_l, mrg_o, mrg_l, fac_ref, sib_send, sib_recv, *keep = pair
    keep_o, keep_l = keep if keep else (None, None)
    me = head_ref[1]
    local = recv.shape[1]
    n_chunk = local // spec.chunks
    chunks = [pl.ds(c * n_chunk, n_chunk) for c in range(spec.chunks)]
    chip, core = jax.lax.div(me, 2), jax.lax.rem(me, 2)
    sib = me + 1 - 2 * core
    parity = jax.lax.rem(step, 2)

    def device(d):
        return d if interpret else {spec.axis: d}

    def remote(src, dst, ssem, rsem, d):
        return pltpu.make_async_remote_copy(
            src, dst, ssem, rsem, device_id=device(d),
            device_id_type=pl.DeviceIdType.MESH,
        )

    slots = _dcp_merged_slots(spec)

    def to_owner(i, head, at, at_parity=None):
        """The merged block of grid step `at` (of `at_parity`, if known) to
        this rank's same-index owner on the head's chip: its lse, then its o
        by head chunk."""
        owner = head * 2 + core
        if at_parity is None:
            at_parity = jax.lax.rem(at, 2)
        slot = at_parity if slots == 2 else jax.lax.rem(at, slots)
        sem = send_sem.at[at_parity]
        return [remote(mrg_l.at[slot, i], recv_lse.at[me], sem.at[1],
                       recv_lse_sem, owner)] + [
            remote(mrg_o.at[slot, i, heads], recv.at[me, heads], sem.at[0],
                   recv_sem, owner)
            for heads in chunks
        ]

    def sib_lse_wait(i, at):
        """The wait for the sibling's lse of grid step `at`'s head `i`."""
        rsem = sib_recv.at[jax.lax.rem(at, 2), i]
        lse = sib_l.at[jax.lax.rem(at, 2), i]
        pltpu.make_async_copy(lse, lse, rsem.at[0]).wait()

    def merge_send(i, at, mine_o, mine_l, lse_waited=False):
        """Grid step `at`'s pair merge of its head `i` (this rank's block
        `mine_o` / `mine_l`): the sibling's block for my owner, merged a head
        chunk at a time as its chunks land; each merged chunk leaves at
        once. `lse_waited`: the sibling's lse is in (`sib_lse_wait`)."""
        at_parity = jax.lax.rem(at, 2)
        slot = at_parity if slots == 2 else jax.lax.rem(at, slots)
        if keep:

            @pl.when(at >= slots)
            def _retire_merged():
                for c in to_owner(i, head_ref[2 + (at - slots) * heads_per_step + i],
                                  at - slots, at_parity if slots == 2 else None):
                    c.wait_send()

        rsem = sib_recv.at[at_parity, i]
        sib_lse, sib_out = sib_l.at[at_parity, i], sib_o.at[at_parity, i]
        lse_wait = pltpu.make_async_copy(sib_lse, sib_lse, rsem.at[0]).wait
        if lse_waited is False:
            lse_wait()
        else:
            pl.when(jnp.logical_not(lse_waited))(lse_wait)
        fac = _dcp_pair_weights(mine_l, sib_lse, mrg_l.at[slot, i], fac_ref,
                                o_ref.shape[1])
        sends = to_owner(i, head_ref[2 + at * heads_per_step + i], at, at_parity)
        sends[0].start()
        for c, heads in enumerate(chunks):
            part = sib_out.at[heads]
            pltpu.make_async_copy(part, part, rsem.at[1 + c]).wait()
            _dcp_pair_heads(mine_o, sib_out, mrg_o.at[slot, i], fac,
                            range(heads.start, heads.start + n_chunk),
                            o_ref.shape[1])
            sends[1 + c].start()

    for i in range(heads_per_step):
        head = head_ref[2 + step * heads_per_step + i]
        mine = pl.ds(pl.multiple_of(i * q_per_head + core * local, local), local)
        theirs = pl.ds(
            pl.multiple_of(i * q_per_head + (1 - core) * local, local), local
        )
        own = head == chip

        def raw_to_sib(dst, dst_l, ssem, rsem):
            return [remote(o_ref.at[theirs], dst, ssem.at[0], rsem[0], sib),
                    remote(lse_ref.at[theirs], dst_l, ssem.at[1], rsem[1], sib)]

        def chunks_to_sib(i=i, theirs=theirs):
            """The raw block bound for the sibling's same-index owner: its
            lse, then its o by head chunk, each landing on its own
            semaphore."""
            ssem, rsem = sib_send.at[parity, i], sib_recv.at[parity, i]
            out = [remote(lse_ref.at[theirs], sib_l.at[parity, i], ssem.at[1],
                          rsem.at[0], sib)]
            for c, heads in enumerate(chunks):
                at = pl.multiple_of(theirs.start + heads.start, n_chunk)
                out.append(remote(o_ref.at[pl.ds(at, n_chunk)],
                                  sib_o.at[parity, i, heads], ssem.at[0],
                                  rsem.at[1 + c], sib))
            return out

        if mode in ("retire", "retire_raw", "retire_merged"):
            if mode != "retire_merged":

                @pl.when(own)
                def _own_sent(raw_to_sib=raw_to_sib):
                    for c in raw_to_sib(recv.at[me], recv_lse.at[me],
                                        send_sem.at[parity], (recv_sem, recv_lse_sem)):
                        op(c)

            @pl.when(jnp.logical_not(own))
            def _merged_sent(i=i, head=head, chunks_to_sib=chunks_to_sib):
                sent = {
                    "retire": lambda: (
                        to_owner(i, head, step, parity) + chunks_to_sib()
                    ),
                    "retire_raw": chunks_to_sib,
                    "retire_merged": lambda: to_owner(i, head, step, parity),
                }[mode]()
                for c in sent:
                    op(c)

            continue

        if keep:
            # Steps whose merge waits a step: every step before the last two
            # (the last is the own head's, the one before it merges at once),
            # but the first with `DcpSend.send_first`.
            # Relies on one KV head a step and the own head last
            # (`_attention_call`'s assert, `msa_dcp_send_merge.order_table`).
            assert num_steps is not None, "defer: num_steps"

            # `DcpSend.early`: the last non-own step's copies start at k = 0,
            # before the kept merge of the step before.
            # (Four steps: with `send_first` a three-step call's step 1 would
            # wait for a sibling lse that step 0's own merge took.)
            early = spec.early and num_steps >= 4
            starts = jnp.where(step == num_steps - 2, 0, 1) if early else 1

            def merge_or_start(k, carry, i=i, own=own, mine=mine,
                               raw_to_sib=raw_to_sib, chunks_to_sib=chunks_to_sib,
                               early=early, starts=starts):
                """k = 0: the kept merge of step - 1 (when deferred); k = 1: this
                step's copies, then its merge unless deferred. One loop body,
                so the merge's code is in the call once."""

                @pl.when((k == starts) & own)
                def _own():
                    for c in raw_to_sib(recv.at[me], recv_lse.at[me],
                                        send_sem.at[parity], (recv_sem, recv_lse_sem)):
                        c.start()

                @pl.when((k == starts) & jnp.logical_not(own))
                def _start():
                    if early:
                        # The sibling sends this lse after its kept merge of
                        # the block these copies overwrite.
                        pl.when(starts == 0)(
                            functools.partial(sib_lse_wait, i, step - 1)
                        )
                    for c in chunks_to_sib():
                        c.start()
                    # Every non-own step keeps its block (the undeferred one
                    # too, so both merges read the keep buffer: one merge site).
                    for h in range(local):
                        keep_o[parity, i, h] = o_ref[mine.start + h]
                    keep_l[parity, i] = lse_ref[mine]

                at = step - 1 + k
                # `send_first`: step 0 merges at its own end, not at step 1's.
                first = 1 + spec.send_first
                now = step >= num_steps - 2
                if spec.send_first:
                    now = now | (step == 0)
                go = jnp.where(
                    k == 0,
                    (step >= first) & (step - 1 < num_steps - 2),
                    jnp.logical_not(own) & now,
                )

                @pl.when(go)
                def _merge():
                    slot = jax.lax.rem(at, 2)
                    waited = ((k == 0) & (starts == 0)) if early else False
                    merge_send(i, at, keep_o.at[slot, i], keep_l.at[slot, i],
                               lse_waited=waited)

                return carry

            jax.lax.fori_loop(0, 2, merge_or_start, 0)
            continue

        @pl.when(own)
        def _own(raw_to_sib=raw_to_sib):
            for c in raw_to_sib(recv.at[me], recv_lse.at[me], send_sem.at[parity],
                                (recv_sem, recv_lse_sem)):
                c.start()

        @pl.when(jnp.logical_not(own))
        def _pair(i=i, mine=mine, chunks_to_sib=chunks_to_sib):
            for c in chunks_to_sib():
                c.start()
            merge_send(i, step, o_ref.at[mine], lse_ref.at[mine])
            # The raw copies (their source is this step's output block) are
            # waited with the merged ones, before that block is written again.


def _dcp_send_begin(head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem, recv_lse_sem,
                    spec, interpret, send_sem, pair=None, **kw):
    """Before a `dcp_send` grid step's body: the call's barrier signals
    (step 0), and the wait for the sends of two steps back, whose source
    buffer this step writes."""
    defer = pair is not None and spec.defer
    b = pl.program_id(0)
    refs = (head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem, recv_lse_sem,
            send_sem, spec, interpret)

    @pl.when(b == 0)
    def _signal():
        me = head_ref[1]
        barrier = pltpu.get_barrier_semaphore()
        for k in range(1, spec.dcp):
            peer = jax.lax.rem(me + k, spec.dcp)
            pl.semaphore_signal(
                barrier, inc=1, device_id=peer if interpret else {spec.axis: peer},
                device_id_type=pl.DeviceIdType.MESH,
            )

    @pl.when(b >= 2)
    def _retire():
        # `DcpSend.defer`: the merged sends wait for their buffer's next merge.
        mode = "retire_raw" if defer else "retire"
        _dcp_sends(b - 2, lambda c: c.wait_send(), refs, pair, kw, mode=mode)


def _dcp_sends(step, op, refs, pair, kw, mode, num_steps=None):
    if pair is None:
        _dcp_send_each(step, op, *refs, **kw)
    else:
        _dcp_pair_step(step, op, *refs, pair, **kw, mode=mode, num_steps=num_steps)


def _dcp_send_blocks(head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem, recv_lse_sem,
                     send_sem, spec, interpret, *, num_steps, pair=None, **kw):
    """After a `dcp_send` grid step's body: its head blocks to their owners
    (once every peer has entered the call: their receive buffers are live);
    the last step waits for every send still running (its source buffers end
    with the call) and for the peers' blocks of this rank's heads."""
    b = pl.program_id(0)
    refs = (head_ref, o_ref, lse_ref, recv, recv_lse, recv_sem, recv_lse_sem,
            send_sem, spec, interpret)

    @pl.when(b == 0)
    def _barrier():
        pl.semaphore_wait(pltpu.get_barrier_semaphore(), spec.dcp - 1)

    _dcp_sends(b, lambda c: c.start(priority=DCP_SEND_PRIORITY), refs, pair, kw,
               mode="send", num_steps=num_steps)

    @pl.when(b == num_steps - 1)
    def _drain():
        for step in ([b - 1] if num_steps > 1 else []) + [b]:
            _dcp_sends(step, lambda c: c.wait_send(), refs, pair, kw, mode="retire")
        if pair is not None and spec.defer and num_steps > 2:
            # The merged sends of step b - 2 (deferred), and with `DcpSend.early`
            # of each step whose buffer no merge reused, wait here.
            for back in range(2, _dcp_merged_slots(spec) + 1):
                if num_steps - 1 - back >= 0:
                    _dcp_sends(b - back, lambda c: c.wait_send(), refs, pair, kw,
                               mode="retire_merged")
        # One block of each peer, or (pairs) of the sibling and of each other
        # chip's same-index core.
        arrivals = spec.dcp - 1 if pair is None else kw["num_kv_heads"]
        for _ in range(arrivals):
            pltpu.make_async_copy(recv.at[0], recv.at[0], recv_sem).wait()
            pltpu.make_async_copy(recv_lse.at[0], recv_lse.at[0], recv_lse_sem).wait()


def _tiles_per_step(
    num_tiles: int, rows: int = 1, align: int = 1, most: int = TILES_PER_STEP
) -> int:
    """The most tiles (up to `most`) a grid step can take evenly;
    with `align`, only counts whose `rows`-row tiles fill whole `align`-row
    output windows (`_store_unaligned_rows`), or one tile."""
    # Tiles of 2 rows (K19 block_q 2) need 8 a step for 16-row windows.
    most = max(most, align // rows) if rows < 4 else most
    return next(
        n
        for n in range(most, 0, -1)
        if num_tiles % n == 0 and (n == 1 or n * rows % align == 0)
    )


def _packed_work(selected, block_q, pages_per_step, tiles_per_step=None, align=1):
    """`msa_attention._work_list` of each call's ``selected [C, T, K]`` as
    one int32 row per call, ``[unions | meta words | counts | step
    starts]``, and the tiles each grid step takes: a call then takes one
    slice of its work list, not one per array (each an XLA op of ~1.3 us,
    x 4 calls x G per layer). Step ``b``'s first group is its
    ``tiles_per_step * b``-th tile's; the last entry is the group count."""
    pages, meta, ends, counts = jax.vmap(
        functools.partial(
            msa_attention._work_list, block_q=block_q, pages_per_step=pages_per_step
        )
    )(selected)
    num_tiles = selected.shape[1] // block_q
    if tiles_per_step is None:
        tiles_per_step = _tiles_per_step(num_tiles, block_q, align)
    groups_per_tile = msa_attention._groups_per_tile(
        block_q, selected.shape[2], pages_per_step
    )
    live = jnp.arange(meta.shape[1], dtype=jnp.int32)[None] < ends[:, None]
    tile = jnp.where(live, msa_attention._meta_tile(meta, groups_per_tile), num_tiles)
    bounds = jnp.arange(0, num_tiles + 1, tiles_per_step, dtype=jnp.int32)
    starts = jnp.sum(tile[:, None, :] < bounds[None, :, None], axis=2, dtype=jnp.int32)
    return jnp.concatenate([pages, meta, counts, starts], axis=1), tiles_per_step


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _work_offsets(num_tiles, block_q, topk, pages_per_step, tiles_per_step):
    """`_packed_work_kernel`'s row: the unions, meta words, counts and step
    starts each at a 128-aligned offset; returns the offsets and the length."""
    groups_per_tile = msa_attention._groups_per_tile(block_q, topk, pages_per_step)
    union_len = num_tiles * groups_per_tile * pages_per_step
    groups = _round_up(num_tiles * groups_per_tile, 128)
    meta = _round_up(union_len, 128)
    starts = meta + 2 * groups
    length = starts + _round_up(num_tiles // tiles_per_step + 1, 128)
    return (0, meta, meta + groups, starts), length


def _bitonic_sort_rows(x):
    """Each row of ``x [R, n]`` (``n`` a power of two) sorted ascending by a
    bitonic network on the lanes: log2(n) * (log2(n) + 1) / 2 compare-exchange
    stages, each two lane rolls and a min / max per vreg, for all rows at
    once (an XLA sort is two ~5 us ops per call at c64)."""
    n = x.shape[1]
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            lower = (lane & j) == 0
            partner = jnp.where(
                lower, pltpu.roll(x, n - j, axis=1), pltpu.roll(x, j, axis=1)
            )
            keep_min = lower == ((lane & k) == 0)
            x = jnp.where(
                keep_min, jnp.minimum(x, partner), jnp.maximum(x, partner)
            )
            j //= 2
        k *= 2
    return x


def _bitonic_sort_cols(x):
    """Each column of ``x [n, m]`` (``n`` a power of two >= 8) sorted
    ascending by a bitonic network on the sublanes: compare-exchanges at a
    distance of 8 rows or more pair whole sublane tiles (a min / max per
    vreg, no data movement), shorter ones rotate the sublanes of each tile.
    Few of its stages wait on the XLU, unlike `_bitonic_sort_rows`, whose
    every stage waits on two lane rotations (deviceless tpu7x compile of a
    [128, 128] int32 sort with both transposes: 503-cycle critical path vs
    4589 for `_bitonic_sort_rows`)."""
    n, m = x.shape
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            if j >= 8:
                y = x.reshape(n // (2 * j), 2, j, m)
                lo, hi = y[:, 0], y[:, 1]
                block = jax.lax.broadcasted_iota(jnp.int32, lo.shape, 0)
                asc = ((block * 2 * j) & k) == 0
                low, high = jnp.minimum(lo, hi), jnp.maximum(lo, hi)
                x = jnp.stack(
                    [jnp.where(asc, low, high), jnp.where(asc, high, low)], axis=1
                ).reshape(n, m)
            else:
                y = x.reshape(n // 8, 8, m)
                row = jax.lax.broadcasted_iota(jnp.int32, y.shape, 0) * 8
                row += jax.lax.broadcasted_iota(jnp.int32, y.shape, 1)
                lower = (row & j) == 0
                partner = jnp.where(
                    lower, pltpu.roll(y, 8 - j, axis=1), pltpu.roll(y, j, axis=1)
                )
                keep_min = lower == ((row & k) == 0)
                y = jnp.where(
                    keep_min, jnp.minimum(y, partner), jnp.maximum(y, partner)
                )
                x = y.reshape(n, m)
            j //= 2
        k *= 2
    return x


def _sorted_unions_t(x):
    """`msa_attention._sorted_unions` of each row of ``x [R, n]`` (keys,
    `_NO_PAGE` for none) with the keys on the sublanes: rows padded with
    `_NO_PAGE` to a power-of-two width and to 128-row multiples, transposed
    to columns, `_bitonic_sort_cols`, duplicates to `_NO_PAGE`, sorted
    again, back (a row's union has at most ``n`` keys)."""
    rows, n = x.shape
    no_page = msa_attention._NO_PAGE
    width = max(8, 1 << (n - 1).bit_length())
    if width > n:
        x = jnp.concatenate([x, jnp.full((rows, width - n), no_page, x.dtype)], 1)
    lanes = _round_up(rows, 128)
    if lanes > rows:
        x = jnp.concatenate([x, jnp.full((lanes - rows, width), no_page, x.dtype)], 0)
    x = _bitonic_sort_cols(jnp.transpose(x))  # [width, lanes]
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    dup = (row > 0) & (x == pltpu.roll(x, 1, axis=0))
    x = _bitonic_sort_cols(jnp.where(dup, no_page, x))
    return jnp.transpose(x)[:rows, :n]


def _dense_union_row(x):
    """`msa_attention._dense_unions` of one tile ``x [1, n]`` (`_NO_PAGE`
    for none) on the VPU: [n, n] compares of the keys on lanes against the
    same keys on sublanes (one transpose). Few tiles: its latency is a few
    dozen vreg ops, below the bitonic network's ~50 dependent stages."""
    n = x.shape[1]
    no_page = msa_attention._NO_PAGE
    i32 = jnp.int32
    sub = jax.lax.broadcasted_iota(i32, (n, n), 0)
    lane = jax.lax.broadcasted_iota(i32, (n, n), 1)
    xc = jnp.transpose(jnp.broadcast_to(x, (8, n)))[:, 0:1]  # [n, 1]
    eq = (xc == x).astype(i32)  # [i, j]
    seen_row = jnp.max(jnp.where(sub < lane, eq, 0), axis=0, keepdims=True)
    seen_col = jnp.max(jnp.where(sub > lane, eq, 0), axis=1, keepdims=True)
    first_row = jnp.where((x != no_page) & (seen_row == 0), 1, 0)
    first_col = (xc != no_page) & (seen_col == 0)
    # Distinct pages below x_i: x_i's slot in the ascending union.
    place_col = jnp.sum(jnp.where(x < xc, first_row, 0), axis=1, keepdims=True)
    return jnp.min(
        jnp.where(first_col & (place_col == lane), xc, no_page),
        axis=0,
        keepdims=True,
    )


def _dense_union_row_sub(x):
    """`_dense_union_row` with every reduction over sublanes (elementwise
    across the [n, n] matrix's vregs, then one in-vreg step) instead of two
    of them across lanes on the XLU: "seen earlier" is symmetric, so the
    column form is the row form transposed; each distinct key's slot is the
    count of smaller distinct keys, reduced over sublanes as a row and
    transposed. The same ascending distinct pages."""
    n = x.shape[1]
    no_page = msa_attention._NO_PAGE
    i32 = jnp.int32
    sub = jax.lax.broadcasted_iota(i32, (n, n), 0)
    lane = jax.lax.broadcasted_iota(i32, (n, n), 1)

    def col(row):  # [1, n] -> [n, 1]
        return jnp.transpose(jnp.broadcast_to(row, (8, n)))[:, 0:1]

    xc = col(x)  # [n, 1]
    eq = (xc == x).astype(i32)  # [i, j]
    seen_row = jnp.max(jnp.where(sub < lane, eq, 0), axis=0, keepdims=True)
    first_row = jnp.where((x != no_page) & (seen_row == 0), 1, 0)  # [1, n]
    first_col = col(first_row)  # [n, 1]
    # Distinct keys below x_j: x_j's slot in the ascending union.
    place_row = jnp.sum(
        jnp.where(xc < x, first_col, 0), axis=0, keepdims=True
    )  # [1, n]
    place_col = col(place_row)
    return jnp.min(
        jnp.where((first_col != 0) & (place_col == lane), xc, no_page),
        axis=0,
        keepdims=True,
    )


# With `union_sub` ("wu"), work lists of at most this many tiles build their
# unions by `_dense_union_row_sub` (as before the sublane sort); all others by
# `_sorted_unions_t`.
_DENSE_UNION_MAX_TILES = 6


def _bitonic_sort_cols_v2(x):
    """`_bitonic_sort_cols` with the low bits of the sort index on the vreg
    rows of ``x [n, m]``: row ``8 v + s`` ends with the ``v + (n / 8) s``-th
    smallest. Compare-exchanges at index distances below ``n / 8`` pair whole
    vregs (a min / max per vreg, the direction a constant per pair or per
    sublane), so only the 6 stages over the top 3 bits (of 28 at n = 128)
    rotate sublanes, against 18 for `_bitonic_sort_cols`."""
    n, m = x.shape
    rows = n // 8  # vregs per column
    sub = jax.lax.broadcasted_iota(jnp.int32, (1, 8, m), 1)
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            if j < rows:
                y = x.reshape(rows // (2 * j), 2, 8 * j, m)
                lo, hi = y[:, 0], y[:, 1]
                low, high = jnp.minimum(lo, hi), jnp.maximum(lo, hi)
                if k >= n:
                    pass
                elif k < rows:  # the direction is a vreg bit: constant per pair
                    asc = [(b * 2 * j) & k == 0 for b in range(rows // (2 * j))]
                    low, high = (
                        jnp.stack([u if a else v for u, v, a in zip(low, high, asc)]),
                        jnp.stack([v if a else u for u, v, a in zip(low, high, asc)]),
                    )
                else:  # a sublane bit
                    asc = jnp.tile(((sub * rows) & k) == 0, (1, j, 1))
                    low, high = jnp.where(asc, low, high), jnp.where(asc, high, low)
                x = jnp.stack([low, high], axis=1).reshape(n, m)
            else:
                d = j // rows  # sublanes apart
                y = x.reshape(rows, 8, m)
                lower = (sub & d) == 0
                partner = jnp.where(
                    lower, pltpu.roll(y, 8 - d, axis=1), pltpu.roll(y, d, axis=1)
                )
                keep_min = lower == (((sub * rows) & k) == 0)
                y = jnp.where(
                    keep_min, jnp.minimum(y, partner), jnp.maximum(y, partner)
                )
                x = y.reshape(n, m)
            j //= 2
        k *= 2
    return x


def _shift_compact(x, shift, distance, no_page):
    """One step of a compaction: keys whose ``shift`` holds bit `distance`
    move down by it; `distance(y)` brings y's key `distance` places up down
    to each place."""
    x_in, s_in = distance(x), distance(shift)
    arrive = (s_in & distance.step) != 0
    leave = (shift & distance.step) != 0
    return (
        jnp.where(arrive, x_in, jnp.where(leave, no_page, x)),
        jnp.where(arrive, s_in, jnp.where(leave, 0, shift)),
    )


def _unique_cols(x, no_page):
    """Each column of ``x [n, m]``, ascending in `_bitonic_sort_cols_v2`'s
    order (row ``8 v + s`` holds index ``v + (n / 8) s``): its distinct keys
    first, `no_page` after. Each kept key moves down by the keys dropped
    before it in log2(n) power-of-two steps (a step never lands two keys on
    one place and keeps their order). Moves of index distances below
    ``n / 8`` take whole vregs (rotating the sublanes of those that wrap),
    longer ones rotate sublanes: no lane rolls (on rows, the compaction's
    lane rolls set the critical path, 2795 vs 1762 cycles at 224 tiles)."""
    i32 = jnp.int32
    n, m = x.shape
    rows = n // 8
    y = x.reshape(rows, 8, m)
    vreg = jax.lax.broadcasted_iota(i32, y.shape, 0)
    index = vreg + rows * jax.lax.broadcasted_iota(i32, y.shape, 1)
    prev = jnp.concatenate([pltpu.roll(y[rows - 1 :], 1, axis=1), y[: rows - 1]], 0)
    keep = (y != no_page) & ((index == 0) | (y != prev))
    # Kept keys before each: a running sum over the vregs, then over the
    # sublanes of the last.
    kept = jnp.where(keep, 1, 0)
    d = 1
    while d < rows:
        kept = jnp.concatenate([kept[:d], kept[d:] + kept[:-d]], 0)
        d *= 2
    sub = jax.lax.broadcasted_iota(i32, (1, 8, m), 1)
    total = kept[rows - 1 :]  # [1, 8, m]
    d = 1
    while d < 8:
        total = total + jnp.where(sub >= d, pltpu.roll(total, d, axis=1), 0)
        d *= 2
    above = pltpu.roll(total, 1, axis=1)
    above = jnp.where(sub == 0, 0, above)
    kept_before = kept - jnp.where(keep, 1, 0) + above
    y = jnp.where(keep, y, no_page)
    shift = jnp.where(keep, index - kept_before, 0)

    def down(z, d):
        if d < rows:
            return jnp.concatenate([z[d:], pltpu.roll(z[:d], 7, axis=1)], 0)
        return pltpu.roll(z, 8 - d // rows, axis=1)

    step = 1
    while step < n:
        f = functools.partial(down, d=step)
        f.step = step
        y, shift = _shift_compact(y, shift, f, no_page)
        step *= 2
    return y.reshape(n, m)


def _sorted_unions_v2(x):
    """`_sorted_unions_t` by one `_bitonic_sort_cols_v2` and `_unique_cols`
    in place of the second sort, back on rows with the sort's lane order
    undone by a lane gather."""
    rows, n = x.shape
    no_page = msa_attention._NO_PAGE
    i32 = jnp.int32
    width = max(128, 1 << (n - 1).bit_length())
    if width > n:
        x = jnp.concatenate([x, jnp.full((rows, width - n), no_page, x.dtype)], 1)
    lanes = _round_up(rows, 128)
    if lanes > rows:
        x = jnp.concatenate([x, jnp.full((lanes - rows, width), no_page, x.dtype)], 0)
    x = _unique_cols(_bitonic_sort_cols_v2(jnp.transpose(x)), no_page)
    x = jnp.transpose(x)[:rows]  # [rows, width]
    lane = jax.lax.broadcasted_iota(i32, x.shape, 1)
    vregs = width // 8
    x = jnp.take_along_axis(
        x, (lane % vregs) * 8 + lane // vregs, axis=1, mode="promise_in_bounds"
    )
    return x[:, :n]


# `_work_list_kernel` v2: unions by one sort and a compaction
# (`_sorted_unions_v2`), group words a 128-group block at a time
# (`_group_words_by_owner`), page ids from head 0's windows and one gather
# pattern per 8 rows (`_packed_work_ids`). The same words, bit for bit, except
# that with ``sort_steps`` v2 also sorts steps holding a tile of several groups
# (`_sorted_step_starts`; v1 keeps their order, which `_pair_loop` runs
# correctly, only without sets); on with msa_work_list_v2 (off, or False here,
# keeps the v1 code).
_WORK_LIST_V2 = True


def _work_list_v2() -> bool:
    """msa_work_list_v2 (and `_WORK_LIST_V2`), read when traced."""
    return _WORK_LIST_V2 and bool(model_plan.value("msa_work_list_v2"))


# Unfused decode calls of at most this many tiles build their work list by
# `_packed_work_kernel`, more by XLA (bench j-2ab6fa8c / j-10aec1e9, when the
# kernel's unions were [n, n] compares up to 6 tiles and lane bitonic sorts
# past them: -2..-4 us at 1-6 8-token tiles, +3..+5 at 12-16).
_WORK_KERNEL_DECODE_MAX_TILES = 6


def _work_list_kernel(
    rows_ref, o_ref, *, block_q, pages_per_step, tiles_per_step, offsets, page_ids=None,
    sort_steps=False, packed_ids=None, union_sub: bool = False, unions_done=None,
):
    """`_packed_work` of one call in VMEM: ``rows_ref [tiles, Bq * K]`` each
    tile's page keys (``-1`` none) -> ``o_ref [1, L]`` at `offsets`.

    `page_ids` ``(windows_ref, tile_base, ids_at, ok_at)`` also looks up the
    physical page of every union slot: ``windows_ref [tiles_p, W]`` holds
    each tile's window of the page table from its key ``tile_base [tiles_p,
    1]``. The ids go to ``o_ref`` from `ids_at` in the unions' layout, and
    ``o_ref[ok_at]`` is 1 when every key of a tile falls in its window
    (else the ids are not usable).

    `packed_ids(x)` maps the tiles' keys ``x [tiles_p, Bq * K]`` to `_pack_id`
    words of key and page (-1 none) before the unions are built: the unions
    are then of those words, in the same (key) order.

    `unions_done()` runs once the unions are in ``o_ref``, before the group
    words are built.

    The unions are `msa_attention._sorted_unions` by `_sorted_unions_t`
    over every tile at once: the same ascending distinct pages. The group
    words follow `msa_attention._work_list` from the tiles' page counts by
    [tiles, groups] compares. One kernel replaces the work list's ~12 small
    XLA fusions (~4 us per layer in the c16 decode bench, each a fixed
    launch cost on a few vregs) and its two sorts."""
    num_tiles, n = rows_ref.shape
    no_page = msa_attention._NO_PAGE
    groups_per_tile = msa_attention._groups_per_tile(
        block_q, n // block_q, pages_per_step
    )
    union_len = groups_per_tile * pages_per_step
    i32 = jnp.int32
    tiles_p = _round_up(num_tiles, 8)
    o_ref[...] = jnp.full(o_ref.shape, -1, i32)
    v2 = _work_list_v2()
    if union_sub and num_tiles <= _DENSE_UNION_MAX_TILES:
        assert packed_ids is None, "union_sub: key unions only"
        row_sub = jax.lax.broadcasted_iota(i32, (tiles_p, n), 0)
        union = jnp.full((tiles_p, n), no_page, i32)
        for t in range(num_tiles):
            x = rows_ref[t : t + 1, :]
            dense = _dense_union_row_sub
            union = jnp.where(
                row_sub == t, dense(jnp.where(x < 0, no_page, x)), union
            )
    else:
        x = rows_ref[...]
        if tiles_p > num_tiles:
            x = jnp.concatenate([x, jnp.full((tiles_p - num_tiles, n), -1, i32)], axis=0)
        if packed_ids is not None:
            x = packed_ids(x)
        # v2 undoes its sort's lane order with one lane gather: within one vreg
        # of lanes (the decode tiles' 8 x 16 keys) only.
        v2_unions = v2 and n <= 128
        union = (_sorted_unions_v2 if v2_unions else _sorted_unions_t)(
            jnp.where(x < 0, no_page, x)
        )
    pages_col = jnp.sum((union != no_page).astype(i32), axis=1, keepdims=True)
    union = jnp.where(union == no_page, -1, union)
    for t in range(num_tiles):
        start = offsets[0] + t * union_len
        o_ref[:, start : start + n] = union[t : t + 1, :]
    if unions_done is not None:
        unions_done()
    if page_ids is not None:
        windows_ref, tile_base, ids_at, ok_at = page_ids
        _window_page_ids(
            windows_ref, union, tile_base, o_ref, ids_at, ok_at, num_tiles, union_len
        )

    tile_sub = jax.lax.broadcasted_iota(i32, (tiles_p, 1), 0)
    real = tile_sub < num_tiles
    groups_col = jnp.where(
        real, jnp.maximum(-(-pages_col // pages_per_step), 1), 0
    )  # [tiles_p, 1]
    total = jnp.sum(groups_col, axis=0, keepdims=True)  # [1, 1]
    # ends / starts of each tile's groups, as a column.
    tri = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 1)
    tri_sub = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 0)
    groups_row = jnp.sum(
        jnp.where(tri_sub == tri, groups_col, 0), axis=0, keepdims=True
    )  # [1, tiles_p]
    ends_col = jnp.sum(
        jnp.where(tri <= tri_sub, groups_row, 0), axis=1, keepdims=True
    )
    starts_col = ends_col - groups_col

    max_groups = num_tiles * groups_per_tile
    width = _round_up(max_groups, 128)
    if v2 and _owner_word_bits(num_tiles, n, max_groups) <= 31:
        _group_words_by_owner(
            o_ref, offsets, pages_col, starts_col, groups_col, total, tile_sub, real,
            num_tiles=num_tiles, n=n, groups_per_tile=groups_per_tile,
            pages_per_step=pages_per_step, tiles_per_step=tiles_per_step,
            sort_steps=sort_steps,
        )  # fmt: skip
        _write_step_starts(
            o_ref, offsets, groups_col, tile_sub, num_tiles, tiles_per_step
        )
        return
    w = jax.lax.broadcasted_iota(i32, (tiles_p, width), 1)
    in_start = (starts_col <= w) & real
    tile = jnp.sum(
        jnp.where(in_start & (tile_sub >= 1), 1, 0), axis=0, keepdims=True
    )
    start = jnp.max(jnp.where(in_start, starts_col, 0), axis=0, keepdims=True)
    end = jnp.min(
        jnp.where((ends_col > w) & real, ends_col, total), axis=0, keepdims=True
    )
    tile_pages = jnp.max(
        jnp.where(in_start & (ends_col > w), pages_col, 0), axis=0, keepdims=True
    )
    w = w[0:1]
    group = jnp.clip(w - start, 0, groups_per_tile - 1)
    count = jnp.clip(tile_pages - group * pages_per_step, 0, pages_per_step)
    meta = (
        ((tile * groups_per_tile + group) << msa_attention._ROW_SHIFT)
        | jnp.where(w == start, msa_attention._FIRST_BIT, 0)
        | jnp.where(w + 1 == end, msa_attention._LAST_BIT, 0)
    )
    if sort_steps:
        meta, count = _sorted_step_groups(
            meta, count, w, pages_col, groups_col, starts_col, tile_sub, real,
            groups_per_tile=groups_per_tile, pages_per_step=pages_per_step,
            tiles_per_step=tiles_per_step,
        )  # fmt: skip
    o_ref[:, offsets[1] : offsets[1] + width] = meta
    o_ref[:, offsets[2] : offsets[2] + width] = count
    _write_step_starts(o_ref, offsets, groups_col, tile_sub, num_tiles, tiles_per_step)


def _write_step_starts(o_ref, offsets, groups_col, tile_sub, num_tiles, tiles_per_step):
    """Step b's first group: the groups of the tiles before b * tiles_per_step."""
    steps = _round_up(num_tiles // tiles_per_step + 1, 128)  # `_work_offsets`
    bound = jax.lax.broadcasted_iota(jnp.int32, (groups_col.shape[0], steps), 1)
    o_ref[:, offsets[3] : offsets[3] + steps] = jnp.sum(
        jnp.where(tile_sub < bound * tiles_per_step, groups_col, 0), axis=0,
        keepdims=True,
    )


def _owner_word_bits(num_tiles, n, max_groups):
    """Bits of `_group_words_by_owner`'s tile words: tile, pages, start."""
    return sum(max(v, 1).bit_length() for v in (num_tiles - 1, n, max_groups - 1))


def _group_words_by_owner(
    o_ref, offsets, pages_col, starts_col, groups_col, total, tile_sub, real, *,
    num_tiles, n, groups_per_tile, pages_per_step, tiles_per_step, sort_steps,
):  # fmt: skip
    """`_work_list_kernel`'s meta and count words (and `_sorted_step_groups`'),
    a 128-group block at a time: every group's words follow from its tile's
    tile, page count and first group, packed into one word ordered by the
    first group, so a group's tile word is the largest among the tiles that
    start at or before it. A block's tiles start past ``G * t`` and at or
    before it, so only tiles ``[128 b / G, 128 b + 128)`` are compared: the
    [tiles, groups] arrays of `_work_list_kernel` held ~400 vregs at 224
    tiles. The same words, bit for bit (with ``sort_steps``, for steps whose
    tiles hold one group each; v1 leaves the other steps unsorted)."""
    i32 = jnp.int32
    tiles_p = pages_col.shape[0]
    if sort_steps:
        starts_col = _sorted_step_starts(
            pages_col, starts_col, groups_col, tile_sub, real,
            tiles_per_step=tiles_per_step,
        )  # fmt: skip
    tile_bits = max(num_tiles - 1, 1).bit_length()
    page_bits = max(n, 1).bit_length()
    word = tile_sub | (pages_col << tile_bits) | (starts_col << (tile_bits + page_bits))
    # Padding tiles (no groups) start at `total`: never a group's tile.
    first = jnp.where(real, starts_col, jnp.iinfo(i32).max)
    width = _round_up(num_tiles * groups_per_tile, 128)
    lane = jax.lax.broadcasted_iota(i32, (1, 128), 1)
    # A tile starts at or after its step's first tile, at most G * tile (+ its
    # step's other tiles when sorted): only tiles that can start in block b.
    reach = tiles_per_step if sort_steps else 0
    for b in range(width // 128):
        lo = max(128 * b // groups_per_tile - reach, 0) // 8 * 8
        hi = min(tiles_p, 128 * b + 128 + reach)
        w = lane + 128 * b
        own = jnp.max(
            jnp.where(first[lo:hi] <= w, word[lo:hi], 0), axis=0, keepdims=True
        )
        live = w < total
        # Past `total`, `_work_list_kernel`'s words take the last tile, no pages.
        tile = jnp.where(live, own & ((1 << tile_bits) - 1), num_tiles - 1)
        pages = jnp.where(live, (own >> tile_bits) & ((1 << page_bits) - 1), 0)
        start = own >> (tile_bits + page_bits)
        end = jnp.where(
            live, start + jnp.maximum(-(-pages // pages_per_step), 1), total
        )
        group = jnp.clip(w - start, 0, groups_per_tile - 1)
        count = jnp.clip(pages - group * pages_per_step, 0, pages_per_step)
        meta = (
            ((tile * groups_per_tile + group) << msa_attention._ROW_SHIFT)
            | jnp.where(w == start, msa_attention._FIRST_BIT, 0)
            | jnp.where(w + 1 == end, msa_attention._LAST_BIT, 0)
        )
        at = offsets[1] + 128 * b
        o_ref[:, at : at + 128] = meta
        at = offsets[2] + 128 * b
        o_ref[:, at : at + 128] = count


def _sorted_step_starts(
    pages_col, starts_col, groups_col, tile_sub, real, *, tiles_per_step,
):
    """`_group_words_by_owner`'s ``sort_steps``: each tile's first group when
    every grid step runs its one-group tiles first, in descending page count
    (ties in tile order), then its tiles of several groups in tile order, so
    `_pair_loop` runs sets of similar widths over the leading one-group tiles
    (also of steps that hold a wider tile). Tiles on sublanes."""
    i32 = jnp.int32
    tiles_p = pages_col.shape[0]
    lane = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 1)
    sub = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 0)
    pages_row = jnp.sum(jnp.where(sub == lane, pages_col, 0), axis=0, keepdims=True)
    single = (groups_col == 1) & real  # [tiles_p, 1]
    single_row = jnp.sum(
        jnp.where((sub == lane) & single, 1, 0), axis=0, keepdims=True
    )
    groups_row = jnp.sum(jnp.where(sub == lane, groups_col, 0), axis=0, keepdims=True)
    same = sub // tiles_per_step == lane // tiles_per_step  # [tile t, tile u]
    # The step's first group: its first tile's, which no sort moves.
    starts_row = jnp.sum(jnp.where(sub == lane, starts_col, 0), axis=0, keepdims=True)
    step_first = jnp.min(
        jnp.where(same, starts_row, jnp.iinfo(i32).max), axis=1, keepdims=True
    )
    before = (pages_row > pages_col) | ((pages_row == pages_col) & (lane < sub))
    rank = jnp.sum(
        jnp.where(same & before & (single_row > 0), 1, 0), axis=1, keepdims=True
    )
    singles = jnp.sum(jnp.where(same & (single_row > 0), 1, 0), axis=1, keepdims=True)
    wide_before = jnp.sum(
        jnp.where(same & (single_row == 0) & (lane < sub), groups_row, 0), axis=1,
        keepdims=True,
    )
    moved = jnp.where(single, step_first + rank, step_first + singles + wide_before)
    return jnp.where(real, moved, starts_col)


def _sorted_step_groups(
    meta, count, w, pages_col, groups_col, starts_col, tile_sub, real, *,
    groups_per_tile, pages_per_step, tiles_per_step,
):
    """`_work_list_kernel`'s ``sort_steps``: in each grid step whose tiles hold
    one group each, the groups (``meta``, ``count`` rows over group lanes `w`)
    in descending page count (ties in tile order), so `_pair_loop`'s sets of
    tiles have similar widths. Other steps keep their order. Tiles on
    sublanes (`pages_col`, `groups_col`, `starts_col` columns)."""
    i32 = jnp.int32
    tiles_p = pages_col.shape[0]
    lane = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 1)
    sub = jax.lax.broadcasted_iota(i32, (tiles_p, tiles_p), 0)
    pages_row = jnp.sum(jnp.where(sub == lane, pages_col, 0), axis=0, keepdims=True)
    step_col = tile_sub // tiles_per_step
    step_row = jnp.sum(jnp.where(sub == lane, step_col, 0), axis=0, keepdims=True)
    single = (groups_col == 1) | jnp.logical_not(real)  # [tiles_p, 1]
    single_row = jnp.sum(
        jnp.where((sub == lane) & single, 1, 0), axis=0, keepdims=True
    )
    same = step_row == step_col
    # A step sorts when every tile of it holds one group.
    whole = jnp.sum(jnp.where(same, 1 - single_row, 0), axis=1, keepdims=True) == 0
    before = (pages_row > pages_col) | ((pages_row == pages_col) & (lane < sub))
    rank = jnp.sum(jnp.where(same & before, 1, 0), axis=1, keepdims=True)
    moved = whole & real  # [tiles_p, 1]
    dest = starts_col - tile_sub % tiles_per_step + rank
    at = moved & (dest == w)  # [tiles_p, width]: tile t's group lands on lane w
    taken = jnp.max(jnp.where(at, 1, 0), axis=0, keepdims=True) > 0
    tile = jnp.sum(jnp.where(at, tile_sub, 0), axis=0, keepdims=True)
    pages = jnp.sum(jnp.where(at, pages_col, 0), axis=0, keepdims=True)
    one = (
        ((tile * groups_per_tile) << msa_attention._ROW_SHIFT)
        | msa_attention._FIRST_BIT
        | msa_attention._LAST_BIT
    )
    return (
        jnp.where(taken, one, meta),
        jnp.where(taken, jnp.minimum(pages, pages_per_step), count),
    )


def _window_page_ids(
    windows_ref, union, tile_base, o_ref, ids_at, ok_at, num_tiles, union_len
):
    """`_work_list_kernel`'s page ids: ``union [tiles_p, n]`` keys (-1 none)
    looked up in each tile's table window, a lane gather per 128-entry chunk
    of the window (tiles on sublanes, slots on lanes)."""
    i32 = jnp.int32
    n = union.shape[1]
    width = windows_ref.shape[1]
    at = union - tile_base  # [tiles_p, n]
    real = union >= 0
    inside = (at >= 0) & (at < width)
    ok = jnp.min(jnp.where(real & jnp.logical_not(inside), 0, 1))
    at = jnp.where(real & inside, at, 0)
    lane, chunk = at & 127, at >> 7
    ids = jnp.zeros_like(union)
    for c in range(width // 128):
        found = jnp.take_along_axis(
            windows_ref[:, c * 128 : (c + 1) * 128], lane, axis=1,
            mode="promise_in_bounds",
        )
        ids = jnp.where(chunk == c, found, ids)
    ids = jnp.where(real, ids, -1)
    for t in range(num_tiles):
        start = ids_at + t * union_len
        o_ref[:, start : start + n] = ids[t : t + 1, :]
    o_ref[:, ok_at : ok_at + 128] = jnp.full((1, 128), ok, i32)


# `_packed_work_kernel` serves calls of at most this many tiles: a 512-token
# decode step's one call at DCP 8, 4 KV heads x 64 8-token tiles. Its union
# stores are unrolled and its group words are [tiles, tiles x groups per
# tile] compares, so its code grows ~quadratically: 2948 bundles at 128
# tiles, 7175 at 256 (deviceless tpu7x compile, block_q 8, top-16, 16-page
# groups). XLA's work list (two sorts, ~10 small fusions) cost ~9.7 us per
# layer at 192 tiles (decode twin j-7254758b).
_WORK_KERNEL_MAX_TILES = 256


def _work_kernel_max_tiles() -> int:
    """msa_work_list_max_tiles (default 128; `_WORK_KERNEL_MAX_TILES` at 256:
    a 512-token DCP 8 decode step's work list in one kernel call)."""
    return int(model_plan.value("msa_work_list_max_tiles"))


# Off keeps the page table in the decode call (read when traced).
DECODE_PACKED_IDS_SLOT = "msa_decode_packed_ids"


def decode_packed_ids() -> bool:
    return bool(model_plan.value(DECODE_PACKED_IDS_SLOT))


# A decode work list with `table_rows` (`_packed_work_kernel`) holds each
# union slot as its page key above `_ID_BITS` bits of its physical page
# (`_pack_id`): ascending words are ascending keys, so the unions keep their
# order, and the attention call copies its pages with no page table in SMEM,
# whose scalar prefetch was the call's largest fixed cost (~4.4 us for the
# served 256 KiB table, kernel bench).
_ID_BITS = 15
_ID_MASK = (1 << _ID_BITS) - 1
# Table words a request's row may hold, and the most bytes of the table, and
# of the tiles' rows (`_packed_work_kernel` copies the table into VMEM, and a
# row per tile), each.
_IDS_MAX_ROW_WORDS = 4096
_IDS_MAX_TABLE_BYTES = 4 * 1024 * 1024


def _pack_id(key, page):
    return (key << _ID_BITS) | page


def _packed_key(word):
    """The page key of a `_pack_id` union word (-1 for an empty slot)."""
    return jnp.where(word >= 0, word >> _ID_BITS, -1)


def _packed_page(word):
    """The physical page of a non-empty `_pack_id` union word."""
    return word & _ID_MASK


def packed_ids_fit(
    page_table, num_pages: int, row_words: int, block_q: int, topk: int, num_tiles: int
) -> bool:
    """Whether a decode work list of `num_tiles` tiles can carry `page_table`'s
    page ids (an int32 table of whole `row_words`-word request rows) for a
    cache of `num_pages` pages beside their keys in one non-negative int32
    word (`_pack_id`), with a tile's ``block_q * topk`` keys one vreg row wide
    and the table and the tiles' rows within the kernel's VMEM budget."""
    return (
        not page_table_lib.is_packed(page_table)
        and page_table.shape[0] <= 1 << (31 - _ID_BITS)
        and num_pages <= 1 << _ID_BITS
        and row_words % 128 == 0
        and row_words <= _IDS_MAX_ROW_WORDS
        and page_table.shape[0] % row_words == 0
        and page_table.shape[0] * 4 <= _IDS_MAX_TABLE_BYTES
        and _round_up(num_tiles, 8) * row_words * 4 <= _IDS_MAX_TABLE_BYTES
        and block_q * topk == 128
    )


def _packed_work_kernel(
    selected, block_q, pages_per_step, tiles_per_step=None, interpret=False,
    sort_steps=False, table_rows=None,
):
    """`_packed_work` as one Pallas kernel (`_work_list_kernel`): ``selected
    [C, T, K]`` -> ``(packed [C, L], tiles_per_step, offsets)``.

    `table_rows` ``(page_table, token_base, row_words)`` (one call,
    `packed_ids_fit`): ``token_base [T']`` is the first key of each token's
    request row of `page_table` (``row_words`` keys), where tile ``t`` holds
    tokens ``(t % (T' / Bq)) * Bq ..`` (one call over several heads' tiles of
    the same tokens); the union slots are `_pack_id` words
    (`_packed_work_ids`)."""
    num_calls, num_tokens, topk = selected.shape
    num_tiles = num_tokens // block_q
    if tiles_per_step is None:
        tiles_per_step = _tiles_per_step(num_tiles)
    offsets, length = _work_offsets(
        num_tiles, block_q, topk, pages_per_step, tiles_per_step
    )
    rows = selected.reshape(num_calls, num_tiles, block_q * topk)
    if table_rows is not None:
        packed = _packed_work_ids(
            rows, table_rows, block_q=block_q, pages_per_step=pages_per_step,
            tiles_per_step=tiles_per_step, offsets=offsets, length=length,
            sort_steps=sort_steps, interpret=interpret,
        )
        return packed, tiles_per_step, offsets
    packed = pl.pallas_call(
        functools.partial(
            _work_list_kernel,
            block_q=block_q,
            pages_per_step=pages_per_step,
            tiles_per_step=tiles_per_step,
            offsets=offsets,
            sort_steps=sort_steps,
        ),
        grid=(num_calls,),
        in_specs=[
            pl.BlockSpec((None, num_tiles, block_q * topk), lambda c: (c, 0, 0))
        ],
        out_specs=pl.BlockSpec((None, 1, length), lambda c: (c, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_calls, 1, length), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="minimax_m3_msa_decode_work_list",
    )(rows)
    return packed.reshape(num_calls, length), tiles_per_step, offsets


def _work_ids_operands(page_table, token_base, row_words):
    """`_packed_work_ids`' operands from a call's `table_rows`: the first key
    of each token's request row clipped into the table, and the table as
    one request row a table row."""
    # Any key of a row of `page_table` (padding tokens point at the last row).
    token_base = jnp.clip(
        token_base.astype(jnp.int32), 0, page_table.shape[0] - row_words
    )
    # One request's row per table row (a function of the step's block table:
    # XLA computes it once per step for every layer).
    return token_base, page_table.reshape(-1, row_words)


def _work_ids_scratch(num_tiles, n, table_shape):
    """`_work_ids_body`'s scratch: the table, the tiles' windows, their first
    keys and their `_pack_id` words in VMEM, and a DMA semaphore."""
    tiles_p = _round_up(num_tiles, 8)
    return [
        pltpu.VMEM(table_shape, jnp.int32),
        pltpu.VMEM((tiles_p, table_shape[1]), jnp.int32),
        pltpu.VMEM((tiles_p, 128), jnp.int32),
        pltpu.VMEM((tiles_p, n), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)),
    ]


def _work_ids_body(
    base_s, rows_ref, table_hbm, o_ref, table_ref, windows_ref, base_ref, words_ref,
    sem, *, block_q, pages_per_step, tiles_per_step, offsets, sort_steps, tokens,
    unions_done=None,
):  # fmt: skip
    """`_packed_work_ids`' kernel: the work list of the tiles' keys
    ``rows_ref [tiles, Bq * K]`` into ``o_ref [1, L]``, its union slots the
    `_pack_id` words of their keys and pages, looked up in the table
    ``table_hbm [rows, row_words]`` (copied into `table_ref`) at each token's
    first key ``base_s [tokens]`` (SMEM) with `_work_ids_scratch`."""
    num_tiles, n = rows_ref.shape
    row_words = table_hbm.shape[1]
    tiles_per_head = tokens // block_q
    topk = n // block_q
    tiles_p = _round_up(num_tiles, 8)
    i32 = jnp.int32
    # Whole sublane tiles a head: every head's tiles read head 0's windows.
    shared = _work_list_v2() and tiles_per_head % 8 == 0
    # The whole table in one copy (one descriptor; ~0.3 us at 256 KiB),
    # under the scalar loop below; rows then move within VMEM.
    table_copy = pltpu.make_async_copy(table_hbm, table_ref, sem.at[0])
    table_copy.start()

    def fill(k):
        """Token k's row of every tile into `windows_ref`, its first key
        into `base_ref`: tile ``h * tiles_per_head + j`` is head ``h``'s
        tile of tokens ``j * Bq ..``, so the first head's rows are copied
        for the others."""

        def one(j, carry):
            b = base_s[j * block_q + k]
            windows_ref[pl.ds(j, 1), :] = table_ref[pl.ds(b // row_words, 1), :]
            base_ref[pl.ds(j, 1), :] = jnp.full((1, 128), b, i32)
            return carry

        jax.lax.fori_loop(0, tiles_per_head, one, 0, unroll=min(tiles_per_head, 8))
        if shared:
            return
        first = pl.ds(0, tiles_per_head)
        for h in range(1, num_tiles // tiles_per_head):
            rows = pl.ds(h * tiles_per_head, tiles_per_head)
            windows_ref[rows, :] = windows_ref[first, :]
            base_ref[rows, :] = base_ref[first, :]

    def lookup_rows(x, rows, lanes):
        at = x - base_ref[rows, :]
        hit = (x >= 0) & (at >= 0) & (at < row_words)
        if lanes is not None:
            hit = hit & lanes
        at = jnp.where(hit, at, 0)
        lane, chunk = at & 127, at >> 7
        pages = []
        for r in range(0, x.shape[0], 8):
            page = jnp.zeros_like(x[r : r + 8])
            for c in range(row_words // 128):
                found = jnp.take_along_axis(
                    windows_ref[pl.ds(rows.start + r, 8), c * 128 : (c + 1) * 128],
                    lane[r : r + 8], axis=1, mode="promise_in_bounds",
                )
                page = jnp.where(chunk[r : r + 8] == c, found, page)
            pages.append(page)
        page = jnp.concatenate(pages, 0)
        return jnp.where(hit, _pack_id(x, page), -1)

    def lookup(x, lanes=None):
        """`_pack_id` words of the keys of x in their tile's window (and
        `lanes`), else -1."""
        if not shared:
            return lookup_rows(x, pl.ds(0, tiles_p), lanes)

        def head(a, h):
            return a[h * tiles_per_head : (h + 1) * tiles_per_head]

        return jnp.concatenate(
            [
                lookup_rows(
                    head(x, h), pl.ds(0, tiles_per_head),
                    None if lanes is None else head(lanes, h),
                )
                for h in range(num_tiles // tiles_per_head)
            ],
            axis=0,
        )

    base_ref[...] = jnp.zeros(base_ref.shape, i32)  # padding tiles' rows

    def spans(j, need):
        # Tokens are in request order: a tile whose first and last
        # tokens share a row holds one request.
        return need | (base_s[j * block_q] != base_s[(j + 1) * block_q - 1])

    need = jax.lax.fori_loop(
        0, tiles_per_head, spans, jnp.bool_(False), unroll=min(tiles_per_head, 8)
    )
    table_copy.wait()

    def pack(x):
        fill(0)
        words_ref[...] = lookup(x)
        lane = jax.lax.broadcasted_iota(i32, x.shape, 1)

        @pl.when(need)
        def _tokens():
            def token_k(k, carry):
                fill(k)
                mine = (lane >= k * topk) & (lane < (k + 1) * topk)
                words = lookup(x, mine)
                words_ref[...] = jnp.where(words >= 0, words, words_ref[...])
                return carry

            jax.lax.fori_loop(1, block_q, token_k, 0)

        return words_ref[...]

    _work_list_kernel(
        rows_ref,
        o_ref,
        block_q=block_q,
        pages_per_step=pages_per_step,
        tiles_per_step=tiles_per_step,
        offsets=offsets,
        sort_steps=sort_steps,
        packed_ids=pack,
        unions_done=unions_done,
    )


def _packed_work_ids(
    rows, table_rows, *, block_q, pages_per_step, tiles_per_step, offsets, length,
    sort_steps, interpret,
):
    """`_packed_work_kernel` with `table_rows`. Each tile's keys (row ``t`` of
    ``rows [1, tiles, Bq * K]``, token-major: lanes ``[k * K, (k + 1) * K)``
    are its token ``k``'s) are looked up in their token's row of the table
    (the table copied into VMEM, a row per tile into its window): token 0's
    rows for every tile, and every token's only when some tile holds two
    requests (never in a served decode step, whose requests verify 8 tokens
    a tile)."""
    page_table, token_base, row_words = table_rows
    num_calls, num_tiles, n = rows.shape
    assert num_calls == 1 and n == 128, rows.shape
    token_base, table = _work_ids_operands(page_table, token_base, row_words)
    body = functools.partial(
        _work_ids_body, block_q=block_q, pages_per_step=pages_per_step,
        tiles_per_step=tiles_per_step, offsets=offsets, sort_steps=sort_steps,
        tokens=token_base.shape[0],
    )  # fmt: skip
    packed = pl.pallas_call(
        body,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((None, num_tiles, n), lambda c, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((None, 1, length), lambda c, *_: (0, 0, 0)),
            scratch_shapes=_work_ids_scratch(num_tiles, n, table.shape),
        ),
        out_shape=jax.ShapeDtypeStruct((1, 1, length), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="minimax_m3_msa_decode_work_list",
    )(token_base, rows, table)
    return packed.reshape(1, length)


K19_SLOT = "msa_prefill_k19"
# K19 levers ("+"-separated), default off, of the 4-bit head-parallel
# prefill calls with a page cache:
#   pk: (neutral in bench mb1) the call's work list and page cache table (`_packed_work` +
#     `_page_cache_tables`: ~345 us of XLA sorts a 4096-row call, bench K16
#     mb4 "pro") come from one Pallas kernel (`_plan_kernel`): bitonic sorts
#     on the VPU. The same table entries, so the same outputs bit for bit.
#   bq<N>: head-parallel calls run block_q N (4 or 2) instead of the
#     configured one (`msa_dcp_heads.hp_prefill_kernel_kwargs`): a tile's
#     page union over fewer tokens, so less masked score work per token
#     (union of 8 tokens ~3.5x a token's 16 pages). f32 rounding apart
#     (other unions / groups add the same terms in another order).
#   pr: with bq4 (one group a tile), cached calls run tiles two at a time in
#     one body at the wider tile's width (interleaved dependency chains);
#     pq: four at a time.
# "1": bench mb4 (j-8bb8c992): 4096-row call 1739 -> 1425 us (-18%), 8192-row
# 3068 -> 2445 (-20%), 1 bf16 ulp (rel L2 1.6e-5); "pk" is neutral there.
_K19_DEFAULT = "bq4+pq"


def k19_levers(spec: str | None = None) -> frozenset:
    """msa_prefill_k19 (or `spec`; read when a program is
    traced): empty when unset or "0", else ``{"k19", "k19:<lever>"...}``."""
    if spec is None:
        spec = model_plan.value(K19_SLOT)
    spec = spec.strip()
    if spec in ("", "0"):
        return frozenset()
    if spec == "1":
        spec = _K19_DEFAULT
    levers = {x.strip() for x in spec.split("+") if x.strip()}
    for x in levers:
        if x not in ("pk", "pr", "pq") and not re.fullmatch(r"bq[124]", x):
            raise ValueError(f"{K19_SLOT}={spec!r}: unknown lever {x!r}")
    _proof(K19_SLOT, f"MSA prefill attention K19 levers {sorted(levers)}")
    return frozenset({"k19"} | {"k19:" + x for x in levers})


K23_SLOT = "msa_prefill_k23"
# K23 levers ("+"-separated), default off, of the 4-bit head-parallel prefill
# calls with a page cache that run K19 "pq" (block_q 4: one group a tile, four
# tiles a body at the widest one's width):
#   srt<N>: grid steps of N tiles (a multiple of 4, default 16) whose groups
#     run in descending page-count order, so each body of four tiles holds
#     tiles of similar unions and pads fewer score columns (a body costs per
#     column of its widest tile). Tiles find their rows from their meta word,
#     so only the order of the step's meta and count words changes. f32
#     rounding apart (a tile's width, so its K1 split chunks, may change).
#     Bench mb5 (24 real v2dump instances, 4096-row HP call on K16=1 + K19 pq):
#     srt32 0.95, srt64 0.935 of the call, often bitwise, else <= 1 bf16 ulp.
#   w4: head-parallel calls run widths 4, 8, ..., 60 (`K16_HP_WIDTHS`) when
#     dcp_hp_prefill_config gives none (as K16 "w4"): bodies
#     pad to the next multiple of 4 pages instead of 8 (above 16). Reference
#     only: 16 bodies of four tiles overflow the instruction memory (bench
#     mb2: x1.4..x8 slower).
#   rot: prefill-sized query rotations as one Pallas pass in the consumer's
#     layout (`msa_fp4._pallas_hadamard`), not XLA's transposed dot + copy
#     (bitwise). rotu: also the head-parallel output's unrotation (slower).
_K23_DEFAULT = "srt64+rot"


def k23_levers(spec: str | None = None) -> frozenset:
    """msa_prefill_k23 (or `spec`; read when a program is
    traced): empty when unset or "0", else ``{"k23", "k23:<lever>"...}``."""
    if spec is None:
        spec = model_plan.value(K23_SLOT)
    spec = spec.strip()
    if spec in ("", "0"):
        return frozenset()
    if spec == "1":
        spec = _K23_DEFAULT
    levers = {x.strip() for x in spec.split("+") if x.strip()}
    for x in levers:
        if x not in ("w4", "rot", "rotu") and not re.fullmatch(r"srt\d*", x):
            raise ValueError(f"{K23_SLOT}={spec!r}: unknown lever {x!r}")
        if x.startswith("srt") and x != "srt" and (int(x[3:]) < 4 or int(x[3:]) % 4):
            raise ValueError(f"{K23_SLOT}={spec!r}: {x!r} needs a multiple of 4")
    _proof(K23_SLOT, f"MSA prefill attention K23 levers {sorted(levers)}")
    return frozenset({"k23"} | {"k23:" + x for x in levers})


def _k23_sort_window() -> int:
    """K23 "srt<N>": the tiles of a sorted grid step (0 when off)."""
    for x in k23_levers():
        if x.startswith("k23:srt"):
            return int(x[7:] or 16)
    return 0


def _sort_step_groups(packed, meta_at: int, count_at: int, num_groups: int,
                      tiles_per_step: int):
    """`_packed_work` rows (meta words at `meta_at`,
    counts at `count_at`) with each grid step's meta and count words in
    descending count order (ties keep their order). Only for calls whose
    tiles hold one group each, so a step's groups are its tiles'."""
    calls = packed.shape[0]
    meta = packed[:, meta_at : meta_at + num_groups]
    count = packed[:, count_at : count_at + num_groups]
    shape = (calls, num_groups // tiles_per_step, tiles_per_step)
    order = jnp.argsort(-count.reshape(shape), axis=-1, stable=True)
    meta = jnp.take_along_axis(meta.reshape(shape), order, -1).reshape(calls, -1)
    count = jnp.take_along_axis(count.reshape(shape), order, -1).reshape(calls, -1)
    packed = jax.lax.dynamic_update_slice_in_dim(packed, meta, meta_at, 1)
    return jax.lax.dynamic_update_slice_in_dim(packed, count, count_at, 1)


def _bitonic_sort_flat(x, payload=None):
    """``x [R, 128]`` sorted ascending in row-major order (``R * 128`` a power
    of two) by a bitonic network: lane rolls for partners under 128 apart,
    sublane / vreg rolls past that. With `payload` (same shape), it moves
    with its key (ties: neither element moves). Returns ``x`` or ``(x,
    payload)``."""
    rows, lanes = x.shape
    n = rows * lanes
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)

    def clear(m):  # (flat index & m) == 0
        if m >= n:
            return None
        if m < lanes:
            return (lane & m) == 0
        return (row & (m // lanes)) == 0

    def partner(v, j, lower):
        if j < lanes:
            return jnp.where(
                lower, pltpu.roll(v, lanes - j, axis=1), pltpu.roll(v, j, axis=1)
            )
        r = j // lanes
        return jnp.where(lower, pltpu.roll(v, rows - r, axis=0), pltpu.roll(v, r, axis=0))

    k = 2
    while k <= n:
        j = k // 2
        asc = clear(k)
        while j >= 1:
            lower = clear(j)
            keep_min = lower if asc is None else lower == asc
            px = partner(x, j, lower)
            if payload is None:
                x = jnp.where(keep_min, jnp.minimum(x, px), jnp.maximum(x, px))
            else:
                pp = partner(payload, j, lower)
                take = jnp.where(keep_min, px < x, px > x)
                x = jnp.where(take, px, x)
                payload = jnp.where(take, pp, payload)
            j //= 2
        k *= 2
    return x if payload is None else (x, payload)


def _prefix_sum_flat(x):
    """Inclusive prefix sums of ``x [R, 128]`` int32 in row-major order."""
    rows, lanes = x.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    d = 1
    while d < lanes:
        x = x + jnp.where(lane >= d, pltpu.roll(x, d, axis=1), 0)
        d *= 2
    tot = jnp.broadcast_to(x[:, lanes - 1 : lanes], x.shape)
    s = tot
    d = 1
    while d < rows:
        s = s + jnp.where(row >= d, pltpu.roll(s, d, axis=0), 0)
        d *= 2
    return x + s - tot


def _plan_layout(num_tiles, block_q, topk, pages_per_step, tiles_per_step, cache_size):
    """`_plan_kernel`'s row (all segments 128-aligned): ``(offsets
    (unions, meta, counts, step starts, cache table), length)``."""
    groups_per_tile = msa_attention._groups_per_tile(block_q, topk, pages_per_step)
    union_len = num_tiles * groups_per_tile * pages_per_step
    max_groups = num_tiles * groups_per_tile
    num_steps = num_tiles // tiles_per_step
    o1 = _round_up(union_len, 128)
    o2 = o1 + _round_up(max_groups, 128)
    o3 = o2 + _round_up(max_groups, 128)
    o4 = o3 + _round_up(num_steps + 1, 128)
    return (0, o1, o2, o3, o4), o4 + _round_up(cache_size + 2, 128)


def _plan_fits(num_tiles, block_q, topk, pages_per_step, cache_size, tile_pages):
    """Whether `_plan_kernel` serves a call: every union entry in the cache
    sorts (`tile_pages` past the union row), 128-lane union rows of whole
    tiles, a 128-multiple cache."""
    gpt = msa_attention._groups_per_tile(block_q, topk, pages_per_step)
    row = gpt * pages_per_step
    n = block_q * topk
    return (
        n <= 128
        and row in (64, 128)
        and n <= row
        and (num_tiles * row) % 128 == 0
        and (tile_pages or PAGE_CACHE_TILE_PAGES) >= row
        and cache_size % 128 == 0
        and 0 < cache_size
    )


def _plan_kernel(
    rows_ref, o_ref, scratch_ref, *, block_q, topk, pages_per_step,
    tiles_per_step, cache_size, key_bound, offsets
):
    """One call's packed work list and page cache table (`_packed_work`, then
    `_page_cache_tables` of its unions) in VMEM: ``rows_ref [tiles, 128]``
    each tile's page keys (``-1`` none / padding) -> ``o_ref [L / 128,
    128]`` (row-major the `_plan_layout` row).

    Unions: each row bitonic-sorted, duplicates to `_NO_PAGE`, sorted again
    (`_work_list_kernel`); group words by [tiles, 128-group] compares.
    Cache table (`_page_cache`): the unions' entries sorted by (key,
    position), distinct keys counted by a prefix sum, the distinct keys
    sorted to the front, entries' slots sorted back to position order. The
    same entries as the XLA sorts (unstable sorts there too: a slot depends
    only on its key)."""
    i32 = jnp.int32
    no_page = msa_attention._NO_PAGE
    num_tiles = rows_ref.shape[0]
    gpt = msa_attention._groups_per_tile(block_q, topk, pages_per_step)
    row_len = gpt * pages_per_step  # union entries a tile
    lanes = 128
    o_ref[...] = jnp.full(o_ref.shape, -1, i32)

    # Unions, one tile a row (pads past Bq * K lanes are -1).
    x = rows_ref[...]
    x = _bitonic_sort_rows(jnp.where(x < 0, no_page, x))
    lane = jax.lax.broadcasted_iota(i32, x.shape, 1)
    dup = (lane > 0) & (x == pltpu.roll(x, 1, axis=1))
    union = _bitonic_sort_rows(jnp.where(dup, no_page, x))
    pages_col = jnp.sum((union != no_page).astype(i32), axis=1, keepdims=True)
    union = jnp.where(union == no_page, -1, union)
    # The unions row-major as [U / 128, 128] (two 64-entry tiles a row).
    if row_len == lanes:
        flat = union
    else:
        scratch_ref[...] = union
        half = num_tiles // 2
        even = scratch_ref[pl.ds(0, half, stride=2), :]
        odd = scratch_ref[pl.ds(1, half, stride=2), :]
        lane_h = jax.lax.broadcasted_iota(i32, even.shape, 1)
        flat = jnp.where(lane_h < row_len, even, pltpu.roll(odd, row_len, axis=1))
    u_rows = flat.shape[0]

    # Page cache table over every union entry.
    pad_rows = max(8, 1 << (u_rows - 1).bit_length())
    n = pad_rows * lanes
    pos_bits = max(1, (n - 1).bit_length())
    slot_bits = (cache_size + 1).bit_length()
    packed_key = (key_bound + 1) << pos_bits < 1 << 31
    big = key_bound if packed_key else no_page
    key = jnp.where(flat < 0, big, flat)
    if pad_rows > u_rows:
        key = jnp.concatenate(
            [key, jnp.full((pad_rows - u_rows, lanes), big, i32)], axis=0
        )
    shape = (pad_rows, lanes)
    plane = jax.lax.broadcasted_iota(i32, shape, 1)
    prow = jax.lax.broadcasted_iota(i32, shape, 0)
    position = prow * lanes + plane
    if packed_key:
        v = _bitonic_sort_flat((key << pos_bits) | position)
        sk, sp = v >> pos_bits, v & ((1 << pos_bits) - 1)
    else:
        sk, sp = _bitonic_sort_flat(key, position)
    prev = pltpu.roll(sk, 1, axis=1)
    prev = jnp.where(plane == 0, pltpu.roll(prev, 1, axis=0), prev)
    new = (sk != big) & ((position == 0) | (sk != prev))
    slot = _prefix_sum_flat(new.astype(i32)) - 1
    num_distinct = jnp.max(slot, axis=(0, 1), keepdims=True) + 1  # [1, 1]
    fits = num_distinct <= cache_size
    distinct = _bitonic_sort_flat(jnp.where(new, sk, big))
    by_position = _bitonic_sort_flat(
        (sp << slot_bits) | jnp.minimum(slot + 1, cache_size + 1)
    )
    slot = (by_position & ((1 << slot_bits) - 1)) - 1
    slot = slot[:u_rows]
    table = jnp.where(fits, jnp.where(flat < 0, -1, slot), flat)
    r0 = offsets[0] // lanes
    o_ref[r0 : r0 + u_rows, :] = table
    c_rows = cache_size // lanes
    r4 = offsets[4] // lanes
    o_ref[r4 : r4 + c_rows, :] = jnp.where(
        distinct[:c_rows] == big, 0, distinct[:c_rows]
    )
    tail_lane = jax.lax.broadcasted_iota(i32, (1, lanes), 1)
    o_ref[r4 + c_rows : r4 + c_rows + 1, :] = jnp.where(
        tail_lane == 0,
        jnp.minimum(num_distinct, cache_size),
        jnp.where(tail_lane == 1, fits.astype(i32), -1),
    )

    # Group words (`msa_attention._work_list`), tiles on sublanes.
    tile_sub = jax.lax.broadcasted_iota(i32, (num_tiles, lanes), 0)
    groups_col = jnp.maximum(-(-pages_col // pages_per_step), 1)  # [tiles, 1]
    groups_b = jnp.broadcast_to(groups_col, (num_tiles, lanes))
    ends = groups_b
    d = 1
    while d < num_tiles:
        ends = ends + jnp.where(tile_sub >= d, pltpu.roll(ends, d, axis=0), 0)
        d *= 2
    starts = ends - groups_b
    total = jnp.max(ends, axis=0, keepdims=True)  # [1, 128]
    pages_b = jnp.broadcast_to(pages_col, (num_tiles, lanes))
    max_groups = num_tiles * gpt
    for blk in range(-(-max_groups // lanes)):
        w = blk * lanes + jax.lax.broadcasted_iota(i32, (num_tiles, lanes), 1)
        in_start = starts <= w
        tile = jnp.sum(
            jnp.where(in_start & (tile_sub >= 1), 1, 0), axis=0, keepdims=True
        )
        start = jnp.max(jnp.where(in_start, starts, 0), axis=0, keepdims=True)
        end = jnp.min(jnp.where(ends > w, ends, total), axis=0, keepdims=True)
        tile_pages = jnp.max(
            jnp.where(in_start & (ends > w), pages_b, 0), axis=0, keepdims=True
        )
        w = w[0:1]
        group = jnp.clip(w - start, 0, gpt - 1)
        count = jnp.clip(tile_pages - group * pages_per_step, 0, pages_per_step)
        meta = (
            ((tile * gpt + group) << msa_attention._ROW_SHIFT)
            | jnp.where(w == start, msa_attention._FIRST_BIT, 0)
            | jnp.where(w + 1 == end, msa_attention._LAST_BIT, 0)
        )
        r1 = offsets[1] // lanes + blk
        r2 = offsets[2] // lanes + blk
        o_ref[r1 : r1 + 1, :] = meta
        o_ref[r2 : r2 + 1, :] = count
    # Step b's first group: the groups of the tiles before b * tiles_per_step.
    num_steps = num_tiles // tiles_per_step
    for blk in range(-(-(num_steps + 1) // lanes)):
        bound = (
            blk * lanes + jax.lax.broadcasted_iota(i32, (num_tiles, lanes), 1)
        ) * tiles_per_step
        r3 = offsets[3] // lanes + blk
        o_ref[r3 : r3 + 1, :] = jnp.sum(
            jnp.where(tile_sub < bound, groups_b, 0), axis=0, keepdims=True
        )


def _packed_plan(
    selected, block_q, pages_per_step, tiles_per_step, cache_size, key_bound,
    interpret=False,
):
    """`_plan_kernel` of each call's ``selected [C, T, K]``: ``(packed [C, L],
    offsets)`` with `_attention_call`'s 5-entry offsets (cache table last)."""
    num_calls, num_tokens, topk = selected.shape
    num_tiles = num_tokens // block_q
    offsets, length = _plan_layout(
        num_tiles, block_q, topk, pages_per_step, tiles_per_step, cache_size
    )
    rows = selected.reshape(num_calls, num_tiles, block_q * topk)
    if block_q * topk < 128:
        rows = jnp.pad(
            rows, ((0, 0), (0, 0), (0, 128 - block_q * topk)), constant_values=-1
        )
    packed = pl.pallas_call(
        functools.partial(
            _plan_kernel,
            block_q=block_q,
            topk=topk,
            pages_per_step=pages_per_step,
            tiles_per_step=tiles_per_step,
            cache_size=cache_size,
            key_bound=key_bound,
            offsets=offsets,
        ),
        grid=(num_calls,),
        in_specs=[pl.BlockSpec((None, num_tiles, 128), lambda c: (c, 0, 0))],
        out_specs=pl.BlockSpec((None, length // 128, 128), lambda c: (c, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((num_calls, length // 128, 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((num_tiles, 128), jnp.int32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=msa_attention._VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_plan",
    )(rows)
    return packed.reshape(num_calls, length), offsets


def _flag(slot: str) -> bool:
    """A default-off text knob switch, read when the calling program is traced."""
    return model_plan.value(slot).strip().lower() in ("1", "true", "yes", "on")


_PROVEN: set[str] = set()


def _proof(flag: str, detail: str) -> None:
    """Once per process: name the default-off path a traced program took."""
    if flag not in _PROVEN:
        _PROVEN.add(flag)
        logging.getLogger(__name__).warning("%s=1: %s", flag, detail)
        print(f"{flag}=1: {detail}", flush=True)  # workers may log nowhere


DECODE_OPT_SLOT = "msa_decode_opt"


def decode_opt() -> dict:
    """`msa_decode_opt` (read when the program is traced) for
    decode batches of 8-token tiles of more than 128 tokens (`msa_dcp`),
    items separated by "," or "+" (inside comma-separated env lists):
    ``widths=<w/w/...>`` the step widths below the full group (default
    `msa_dcp.DECODE_STEP_WIDTHS`, also with ``pps``); ``pps=<n>`` pages per
    group; ``pair``: every decode call (`_chunked_call`, any batch) runs its
    one-group tiles `_DECODE_TILES_PER_BODY` at a time, up to
    `_DECODE_TILES_PER_BODY_PAIR8` with msa_decode_pair8 (`_pair_loop`);
    ``rows`` (with ``pair``): paired calls of fewer than
    `_PAIR_TABLE_MIN_TOKENS` tokens keep the page table out of SMEM and copy
    each group's table rows into an SMEM ring, as streamed unpaired calls do
    (`_pair_loop`), instead of scalar-prefetching the whole table (~8.5 us a
    call at 512 KiB); ``tcopy`` (with ``pair``): paired calls that would
    scalar-prefetch the whole table (no ``rows`` at their size and no packed
    page ids in their work list) copy only its words up to their largest page
    key into SMEM (`_pair_loop`): their requests' rows, at its front (DCP 8:
    the whole table is 256 KiB, ~4 us a call). Empty = off (the defaults)."""
    spec = model_plan.value(DECODE_OPT_SLOT).strip()
    opt = {}
    for item in filter(None, (x.strip() for x in spec.replace("+", ",").split(","))):
        key, _, val = item.partition("=")
        if key == "widths" and val:
            opt["step_widths"] = tuple(sorted(int(w) for w in val.split("/")))
        elif key == "pps" and val.isdigit() and int(val) >= 4:
            opt["pages_per_step"] = int(val)
        elif key == "pair" and not val:
            opt["pair"] = True
        elif key == "rows" and not val:
            opt["rows"] = True
        elif key == "tcopy" and not val:
            opt["tcopy"] = True
        else:
            raise ValueError(f"{DECODE_OPT_SLOT}: unknown item {item!r} in {spec!r}")
    if opt:
        _proof(DECODE_OPT_SLOT, f"MSA decode tiles run {opt}")
    return opt


def _decode_items() -> set:
    spec = model_plan.value(DECODE_OPT_SLOT)
    return {x.strip() for x in spec.replace("+", ",").split(",")}


def decode_pair() -> bool:
    """`msa_decode_opt` holds ``pair``."""
    return "pair" in _decode_items()


def decode_pair_rows() -> bool:
    """`msa_decode_opt` holds ``pair`` and ``rows``."""
    return {"pair", "rows"} <= _decode_items()


def decode_table_copy() -> bool:
    """`msa_decode_opt` holds ``pair`` and ``tcopy``."""
    return {"pair", "tcopy"} <= _decode_items()


# 4-bit prefill calls with a page cache pick their tiles per call from the
# width of their selections (`adaptive_prefill`).
ADAPTIVE_SLOT = "msa_prefill_adaptive"


def adaptive_prefill() -> tuple[int, dict] | None:
    """``model_plan.value("msa_prefill_adaptive")`` = "<threshold>:<block_q>:
    <tile_pages>[:<pages_per_step>[:<widths w.w.w>]]" -> (threshold, the wide
    configuration's kernel kwargs), or None (unset). The optional fields give
    the wide configuration its own pages per step and step widths ("." between
    widths; unset = the configured ones). Read when the calling program is
    traced, through `envs` (part of the compile-cache key). A spec of more
    than one tier (`adaptive_tiers`) gives its first tier."""
    tiers = adaptive_tiers()
    return tiers[0][:2] if tiers else None


def adaptive_tiers() -> list[tuple[int, dict, str]]:
    """``model_plan.value("msa_prefill_adaptive")`` as tiers, ";" between
    them: [(threshold, kernel kwargs, stat)], thresholds increasing within a
    stat. A call runs the last tier whose threshold its selections exceed,
    or the configured tiles if none. Each tier is "[<stat>]<threshold>:
    <block_q>:<tile_pages>[:<pages_per_step>[:<w.w...>]]"; the stat is the
    mean distinct pages per narrow query tile (no prefix, `selection_width`)
    or "x" for the widest sampled tile's distinct pages (`selection_width`
    max), so the calls with the widest tiles, which set the slowest KV head,
    can take their own configuration. Empty: []."""

    spec = model_plan.value("msa_prefill_adaptive").strip()
    if not spec:
        return []
    want = "[x]<threshold>:<block_q>:<tile_pages>[:<pages_per_step>[:<w.w...>]]"
    tiers = []
    for tier in spec.split(";"):
        fields = tier.strip().replace("/", ":").split(":")
        stat = "max" if fields[0].startswith("x") else "mean"
        fields[0] = fields[0].removeprefix("x")
        if not 3 <= len(fields) <= 5:
            raise ValueError(f"{ADAPTIVE_SLOT}={spec!r}: want {want} per tier")
        parts = [int(x) for x in fields[:4]]
        if min(parts) <= 0:
            raise ValueError(f"{ADAPTIVE_SLOT}={spec!r}: want {want} per tier")
        kw = dict(block_q=parts[1], page_cache_tile_pages=parts[2])
        if len(parts) > 3:
            kw["pages_per_step"] = parts[3]
        if len(fields) > 4:
            kw["step_widths"] = tuple(sorted(int(w) for w in fields[4].split(".")))
        if tiers and stat == tiers[-1][2] and parts[0] <= tiers[-1][0]:
            raise ValueError(f"{ADAPTIVE_SLOT}={spec!r}: thresholds must increase")
        tiers.append((parts[0], kw, stat))
    return tiers


def selection_width(
    selected: jax.Array, block_q: int, max_tiles: int = 64
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(distinct pages summed over the sampled tiles, sampled tiles holding
    any page, the most distinct pages of one sampled tile) of ``selected [T,
    G, K]`` (page keys, ``-1`` padded) in `block_q`-token tiles of each KV
    head; int32 scalars. Sampling as `wide_selection`."""
    num_tokens, num_heads, topk = selected.shape
    pad = -num_tokens % block_q
    keys = jnp.pad(selected, ((0, pad), (0, 0), (0, 0)), constant_values=-1)
    keys = keys.transpose(1, 0, 2).reshape(num_heads, -1, block_q * topk)
    keys = keys[:, :: max(1, keys.shape[1] // max_tiles)]
    width = keys.shape[-1]
    earlier = jnp.arange(width)[None, :] < jnp.arange(width)[:, None]
    seen = jnp.any((keys[..., :, None] == keys[..., None, :]) & earlier, axis=-1)
    per_tile = jnp.sum((keys >= 0) & ~seen, axis=-1, dtype=jnp.int32)
    tiles = jnp.sum(jnp.any(keys >= 0, axis=-1), dtype=jnp.int32)
    return jnp.sum(per_tile), tiles, jnp.max(per_tile)


def adaptive_tier(
    selected: jax.Array, block_q: int, tiers: list[tuple[int, dict, str]]
) -> jax.Array:
    """Index into [configured tiles, *tiers] of the configuration a call
    with page keys ``selected [T, G, K]`` runs (`adaptive_tiers`): int32."""
    distinct, tiles, widest = selection_width(selected, block_q)
    index = jnp.int32(0)
    for i, (threshold, _, stat) in enumerate(tiers):
        over = widest > threshold if stat == "max" else distinct > threshold * tiles
        index = jnp.where(over, jnp.int32(i + 1), index)
    return index


def wide_selection(
    selected: jax.Array, block_q: int, threshold: int, max_tiles: int = 64
) -> jax.Array:
    """Whether ``selected [T, G, K]`` (page keys, ``-1`` padded) holds more
    than `threshold` distinct pages per `block_q`-token tile of a KV head on
    average, over the tiles that hold any page: a bool scalar.

    The union width sets what a tile costs: a wide union pays for its rows
    over more pages (smaller tiles narrow it), a narrow one for the fixed
    cost per tile (larger tiles amortize it). Counted by comparing each key
    with the tile's earlier keys (no sort), on every n-th tile only (about
    `max_tiles` per head): every tile of an 8k call cost ~76 us a call on
    TPU v7x, while the sampled mean picks the same configuration on 99% of
    real c48 calls."""
    num_tokens, num_heads, topk = selected.shape
    pad = -num_tokens % block_q
    keys = jnp.pad(selected, ((0, pad), (0, 0), (0, 0)), constant_values=-1)
    keys = keys.transpose(1, 0, 2).reshape(num_heads, -1, block_q * topk)
    keys = keys[:, :: max(1, keys.shape[1] // max_tiles)]
    width = keys.shape[-1]
    earlier = jnp.arange(width)[None, :] < jnp.arange(width)[:, None]
    seen = jnp.any((keys[..., :, None] == keys[..., None, :]) & earlier, axis=-1)
    distinct = jnp.sum((keys >= 0) & ~seen, dtype=jnp.int32)
    tiles = jnp.sum(jnp.any(keys >= 0, axis=-1), dtype=jnp.int32)
    return distinct > threshold * tiles


def union_inflation(
    selected: jax.Array,
    block_q: int,
    threshold: float,
    max_tiles: int = 64,
    interpret: bool = False,
) -> jax.Array:
    """Whether the `block_q`-token tiles of ``selected [T, G, K]`` (page
    keys, ``-1`` padded) hold more than `threshold` times as many distinct
    pages as their tokens select on average: ``distinct pages per tile >
    threshold * selected pages per token``, a bool scalar. Tiles sampled as
    `wide_selection`. A tile kernel pays per page of a tile's union, a
    page-major one per selected (token, page) pair, so the ratio and not the
    union alone says which costs less. One kernel (`_union_kernel`), in place
    of 4.0 us of XLA ops (the sampled tiles' relayout, sort and sums) a call
    at 4096 tokens on TPU v7x."""
    num_tokens, num_heads, topk = selected.shape
    tiles = pl.cdiv(num_tokens, block_q)
    step = max(1, tiles // max_tiles)
    # Sampled tiles in whole sublane tiles; padded tiles select nothing.
    count = pl.cdiv(pl.cdiv(tiles, step), 8) * 8
    pad = max(tiles, (count - 1) * step + 1) * block_q - num_tokens
    keys = jnp.pad(selected, ((0, pad), (0, 0), (0, 0)), constant_values=-1)
    wide = pl.pallas_call(
        functools.partial(
            _union_kernel,
            block_q=block_q,
            step=step,
            count=count,
            rows=max(8, 1 << (block_q * topk - 1).bit_length()),
            topk=topk,
            threshold=threshold,
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        interpret=interpret,
        name="minimax_m3_msa_union_inflation",
    )(keys.reshape(keys.shape[0], num_heads * topk))
    return wide[0] != 0


def _union_kernel(
    keys_ref, wide_ref, *, block_q, step, count, rows, topk, threshold
):
    """`union_inflation` of ``keys_ref [T', G * K]``: for each KV head, column
    c of a [rows, count] array holds sampled tile c's keys (tile ``c *
    step``, a row per (token, slot), ``-1`` past them); each column is
    sorted (`_sort_columns`) and its distinct keys counted."""
    num_heads = keys_ref.shape[1] // topk
    distinct = jnp.zeros((1, 1, 1), jnp.float32)
    entries = jnp.zeros((1, 1, 1), jnp.float32)
    # Every head's slots in one load and transpose (heads on sublanes): Mosaic
    # refuses a load at a lane offset.
    loaded = [
        keys_ref[pl.ds(r, count, stride=step * block_q), :].T for r in range(block_q)
    ]
    for g in range(num_heads):
        parts = [x[g * topk : (g + 1) * topk] for x in loaded]
        if rows > block_q * topk:
            parts.append(jnp.full((rows - block_q * topk, count), -1, jnp.int32))
        x = _sort_columns(jnp.concatenate(parts, axis=0))
        # Each key against the one before it in sorted (flat) order: the
        # vreg before; for vreg 0, the last vreg's sublane before.
        nv = x.shape[0]
        before = pltpu.roll(x[nv - 1 :], 1, 1)
        if nv > 1:
            before = jnp.concatenate([before, x[: nv - 1]], 0)
        first = (jax.lax.broadcasted_iota(jnp.int32, x.shape, 0) == 0) & (
            jax.lax.broadcasted_iota(jnp.int32, x.shape, 1) == 0
        )
        valid = x >= 0
        new = valid & (first | (x != before))
        distinct += jnp.sum(new.astype(jnp.float32), keepdims=True)
        entries += jnp.sum(valid.astype(jnp.float32), keepdims=True)
    wide = distinct * block_q > threshold * entries
    wide_ref[0] = jnp.max(wide.astype(jnp.int32))


def _sort_columns(x: jax.Array) -> jax.Array:
    """Each column of ``x [R, C]`` (int32, R a power of two of at least 8)
    sorted ascending, as ``[R / 8, 8, C]`` in flat order ``i = v + s * R /
    8`` (vreg row v, sublane s): a bitonic sort whose distances below R / 8
    exchange whole vregs and only the larger ones sublanes. A run that
    sorts descending is held complemented (``~v``), so every exchange is
    ascending."""
    num_rows, cols = x.shape
    nv = num_rows // 8
    x = x.reshape(nv, 8, cols)
    v = jax.lax.broadcasted_iota(jnp.int32, (nv, 8, 1), 0)
    s = jax.lax.broadcasted_iota(jnp.int32, (nv, 8, 1), 1)
    index = v + s * nv

    def descending(k):
        if k == 1 or k >= num_rows:
            return jnp.zeros(index.shape, bool)
        return (index & k) != 0

    k = 2
    while k <= num_rows:
        x = jnp.where(descending(k // 2) != descending(k), ~x, x)
        j = k // 2
        while j >= 1:
            if j < nv:  # vregs v and v ^ j
                split = x.reshape(nv // (2 * j), 2, j, 8, cols)
                lo, hi = split[:, 0], split[:, 1]
                x = jnp.stack([jnp.minimum(lo, hi), jnp.maximum(lo, hi)], 1)
                x = x.reshape(nv, 8, cols)
            else:  # sublanes s and s ^ m of every vreg
                m = j // nv
                upper = (s & m) != 0
                partner = jnp.where(
                    upper, pltpu.roll(x, m, 1), pltpu.roll(x, 8 - m, 1)
                )
                x = jnp.where((x < partner) ^ upper, x, partner)
            j //= 2
        k *= 2
    return x


# Decode work list by `_packed_work_kernel` instead of XLA (8-token tiles).
WORK_LIST_KERNEL_SLOT = "msa_decode_work_list_kernel"
# Every KV head of a decode batch in one kernel call (`_one_call_heads`).
ONE_CALL_SLOT = "msa_decode_one_call"
# Decode batches: at most this many tokens per KV head (64 requests x 8), or
# msa_wide_decode_max_tokens (decode steps past 64 requests).
_DECODE_MAX_TOKENS = 512
# msa_decode_q_in_hbm (r5 f56084b4e4): decode calls of at least this many
# rows read q from HBM (`_attention_call` `q_in_hbm`).
_Q_IN_HBM_MIN_TOKENS = 128


def decode_max_tokens() -> int:
    """`_DECODE_MAX_TOKENS`, raised by msa_wide_decode_max_tokens."""
    return max(_DECODE_MAX_TOKENS, model_plan.value("msa_wide_decode_max_tokens"))


# msa_decode_pair4 (r5 820f69a890 / 748ba9a07e / 76b102bed2): `pair` decode
# calls of at most `_DECODE_MAX_TOKENS` tokens run their one-group tiles this
# many at a time (`_pair_loop`): four 8-token tiles' dependency chains
# interleave in one body (r5 bench: -2..-8% against two at a time, at 32..512
# tokens).
_DECODE_TILES_PER_BODY = 4
# msa_decode_pair8: `pair` decode calls run their one-group tiles up to this
# many at a time (`_pair_loop`): the tiles' dependency chains interleave in
# one body, whose serial chain a set pays once (kernel bench at DCP 8,
# against four a body: six at 48 tokens -5.5%, eight at 64..448
# -2.8..-8.9%; four against two -2..-8%; 480 / 512 tokens -9.7 / -9.8% once
# their heads run one grid step, `DECODE_TILES_PER_STEP_PAIR8`).
_DECODE_TILES_PER_BODY_PAIR8 = 8
# Tiles of a lean paired decode set (`_LEAN_MIN_TOKENS`) whose QK dots run
# ahead of the softmax and p @ v of the set's earlier tiles (`_pair_loop`; the
# 4-bit max-free "pv1" groups of decode calls, `attend_steps`); 0 = one tile
# at a time.
_DECODE_QK_AHEAD = 1
# With msa_decode_pair4 / msa_decode_pair8, `pair` + `rows` decode calls of
# at least this many tokens scalar-prefetch the whole table instead of
# streaming its rows: the prefetch's fixed cost (~4 us for a 256 KiB table)
# is below the rows' per-group cost from 128 tokens on (bench: -2.4..-9.2% at
# 128..512 tokens, +3..+16% at 16..64).
_PAIR_TABLE_MIN_TOKENS = 128
# msa_decode_pair8 `pair` decode calls of at least this many tokens run
# `_pair_loop`'s `lean` sets and the 6-page paired width (kernel bench at
# DCP 8: -6.4% a 192-token call, -6.0% at 384; on the 8-tile schedule -2.2%
# at 64, -4.4% at 96). With 48 tokens' sets filled to 8 tiles
# (`decode_heads_per_step`): -8.2% at 48 (4 KV heads, attention op). 32-token
# calls keep 4-tile sets, where the extra code was slower in the full-model
# microbenchmark.
_LEAN_MIN_TOKENS = 48
# Paired decode calls of the msa_decode_small_sets token
# intervals run sets of this many tiles (`decode_small_sets`).
DECODE_SMALL_SETS_SLOT = "msa_decode_small_sets"
DECODE_SMALL_SETS_LEAN_SLOT = "msa_decode_small_sets_lean"
_SMALL_SET_TILES = 4
# `pair` decode calls whose work list comes from `_packed_work_kernel` order
# each grid step's one-group tiles by page count (`_sorted_step_groups`), so a
# set of tiles runs at the width of similar tiles.
_DECODE_SORT_SETS = True
# `pair` decode calls with q in HBM (`_Q_IN_HBM_MIN_TOKENS`) copy their query
# blocks themselves (`_attention_call` `q_manual`; msa_decode_pair8).
_DECODE_Q_MANUAL = True
# Paired one-call decode calls write their lse head-major (`_attention_call`
# `lse_heads`; msa_decode_pair8).
_DECODE_LSE_HEADS = True
# Paired one-call decode calls whose work list carries its pages
# (`_one_call_heads` `table_rows`) build it inside the attention call, at
# its first grid step, into SMEM (`_attention_call` `work_in_call`), instead
# of in a kernel of its own whose output the call scalar-prefetches, at the
# token counts `decode_work_list_in_call` names.
_DECODE_WORK_LIST_IN_CALL = True
WORK_LIST_IN_CALL_SLOT = "msa_decode_work_list_in_call"


def decode_work_list_in_call(num_tokens: int) -> bool:
    """Whether a decode call of `num_tokens` tokens builds its work list in
    the attention call (msa_decode_work_list_in_call token
    intervals, read when traced). The call grows by the work list's code,
    which moves the decode program's instruction overlay loads: in the leg
    microbenchmark (two runs against three bases) -1.9 / -0.5 / -0.8 / -0.6 /
    -1.4% a step at 32 / 64 / 160 / 256 / 512 tokens, +1.6 / +2.6 / +1.1 /
    +2.5% at 96 / 128 / 192 / 224, none at 16."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_send_merge

    spans = msa_dcp_send_merge._intervals(
        WORK_LIST_IN_CALL_SLOT, model_plan.value(WORK_LIST_IN_CALL_SLOT)
    )
    hit = any(lo <= num_tokens <= hi for lo, hi in spans)
    return hit and _DECODE_WORK_LIST_IN_CALL


# Paired calls that build their work list in the call (`_attention_call`
# `work_in_call`) copy the later grid steps' unions from VMEM to SMEM under
# the first step's sets instead of before them (`_pair_loop` `step0_rest`;
# kernel bench at DCP 8, 448 / 416 / 320 / 256 / 160 tokens: -1.5 / -1.5 /
# -1.1 / -0.9 / -0.7 us a call, the same bits).
_DECODE_WORK_LIST_LATE_UNIONS = True
# `pair` + `pair_ids` calls' `start_set` (`lean`) reads every union word of a
# set's width unpredicated and slices each group's KV head rows once, so a
# page slot's copies pay ~12 scalar ops, not ~16 (2 scalar slots a bundle;
# kernel bench at DCP 8: -1.0..-2.3% a call at 64..448 tokens).
_DECODE_LEAN_STARTS = True
# msa_decode_pv1: 4-bit max-free decode calls run p @ v one dot a page, added
# in a chain the MXU accumulates in its result buffer (`k16_levers` "pv1"),
# instead of popping and adding each page's partial product: kernel bench,
# the paired one-call call at DCP 8 (4 KV heads), -5% at 48 tokens, -9..-11%
# at 96..192, -7..-9% at 288..448, flat at 16.
DECODE_PRECISION = frozenset({"k16:pv1"})
DECODE_PV1_SLOT = "msa_decode_pv1"
DECODE_QK8_SLOT = "msa_decode_qk8_min_tokens"


def decode_precision() -> frozenset:
    """`DECODE_PRECISION` with msa_decode_pv1, else none (read when traced)."""
    return DECODE_PRECISION if model_plan.value(DECODE_PV1_SLOT) else frozenset()


def decode_pair4() -> bool:
    """msa_decode_pair4: four tiles a body, up to `DECODE_TILES_PER_STEP` tiles
    a grid step, the whole table from `_PAIR_TABLE_MIN_TOKENS` tokens, and
    (with the work-list kernel) each step's tiles sorted by page count. The
    unpaired call's bits (msa_decode_pair_widths adds the narrower widths)."""
    return bool(model_plan.value("msa_decode_pair4"))


def decode_pair8() -> bool:
    """msa_decode_pair8 (takes precedence over msa_decode_pair4): up to
    `_DECODE_TILES_PER_BODY_PAIR8` tiles a body, up to
    `DECODE_TILES_PER_STEP_PAIR8` tiles a grid step, the whole table from
    `_PAIR_TABLE_MIN_TOKENS` tokens, each step's tiles sorted by page count
    (work-list kernel), `lean` sets from `_LEAN_MIN_TOKENS` tokens, manual q
    copies (`_DECODE_Q_MANUAL`) and head-major lse (`_DECODE_LSE_HEADS`) in
    paired one-call calls. Read when traced."""
    return bool(model_plan.value("msa_decode_pair8"))


def decode_qk8_min_tokens() -> int:
    """msa_decode_qk8_min_tokens (read when the program is traced): 4-bit
    decode calls of at least this many tokens take fp8 queries and keys into
    the QK dot ("qk8", as 4-bit prefill calls may: int4 keys are exact in
    fp8, queries round by at most `_QK8_ROUNDING`, which the max-free score
    bound carries, `decode_fp8_queries`); 0 = off. Kernel bench at DCP 8:
    -5..-10% at 128..512 tokens, but +4.4% at 64 (the fp8 cast of q and K
    costs about what the shorter QK chain saves when a set's bodies are
    short)."""
    return int(model_plan.value(DECODE_QK8_SLOT))


def decode_small_sets(num_tokens: int) -> bool:
    """Whether a paired decode call of `num_tokens` tokens runs the 32-token
    call's code (msa_decode_small_sets token intervals, read
    when the program is traced): `_SMALL_SET_TILES`-tile sets, no `lean`
    sets (unless `decode_small_sets_lean`) and the narrow paired widths
    (`msa_dcp.DECODE_PAIR_STEP_WIDTHS`).
    The outputs are the same bits; the kernel is about half the code (12191
    final bundles at 48 tokens against 25568, 12118 at 64 against 25516,
    deviceless compile), small enough to sit inside one top-level overlay of
    a program without out-of-line HLO calls (TPU_XLA_DEDUP_MIN_BUNDLES)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_send_merge

    spec = model_plan.value(DECODE_SMALL_SETS_SLOT)
    spans = msa_dcp_send_merge._intervals(DECODE_SMALL_SETS_SLOT, spec)
    return any(lo <= num_tokens <= hi for lo, hi in spans)


def decode_small_sets_lean(num_tokens: int) -> bool:
    """Whether a small-set decode call of `num_tokens` tokens keeps `lean`
    sets (msa_decode_small_sets_lean token intervals, read when
    the program is traced). Same bits; kernel bench (one DCP rank's call, 4
    KV heads) against the plain small sets: -1.2 / -2.2 / -2.8 us a call at
    64 / 96 / 128 tokens, for 13088 final bundles against 12204 at 96
    (deviceless compile)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_send_merge

    spec = model_plan.value(DECODE_SMALL_SETS_LEAN_SLOT)
    spans = msa_dcp_send_merge._intervals(DECODE_SMALL_SETS_LEAN_SLOT, spec)
    hit = decode_small_sets(num_tokens) and any(
        lo <= num_tokens <= hi for lo, hi in spans
    )
    if hit:
        _proof(
            DECODE_SMALL_SETS_LEAN_SLOT,
            f"MSA decode small sets keep lean sets at {num_tokens} tokens",
        )
    return hit


def decode_lean(num_tokens: int) -> bool:
    """Whether a paired decode call of `num_tokens` tokens runs `lean` sets
    (`_LEAN_MIN_TOKENS`, `decode_small_sets`, `decode_small_sets_lean`)."""
    return num_tokens >= _LEAN_MIN_TOKENS and (
        not decode_small_sets(num_tokens) or decode_small_sets_lean(num_tokens)
    )


def decode_wide_widths(num_tokens: int) -> bool:
    """Whether a paired decode call of `num_tokens` tokens takes the wide
    paired step widths (`msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE`): lean calls
    that do not run small sets."""
    return decode_lean(num_tokens) and not decode_small_sets(num_tokens)


def decode_tiles_per_body(num_tokens: int) -> int:
    """Tiles a set of a paired msa_decode_pair8 decode call of `num_tokens`
    tokens runs at most (`_pair_loop`)."""
    if decode_small_sets(num_tokens):
        _proof(
            DECODE_SMALL_SETS_SLOT,
            f"MSA decode tiles run up to {_SMALL_SET_TILES} at a time at "
            f"{num_tokens} tokens",
        )
        return _SMALL_SET_TILES
    return _DECODE_TILES_PER_BODY_PAIR8


# Sending msa_decode_pair8 decode calls (`msa_dcp_heads._dcp_attend`) of at
# least `_DECODE_WHOLE_SETS_MIN_TOKENS` rows take their rows padded to whole
# tile sets a KV head (`decode_whole_set_tokens`). Below it the served decode
# capture (j-95e7a94a, real weights) shows no short-set penalty: 224 rows ran
# 44.2 us a layer against 47.5 at 192. msa_decode_whole_sets_min_tokens lowers
# it: at 160 / 224 rows the short set's bodies put the call over the size XLA
# keeps as one shared function, and the inlined copies thrash instruction
# overlays (60-layer decode microbenchmark: -8% step at both with 160; the
# served capture shows that cost at 224, not at 160).
_DECODE_WHOLE_SETS = True
_DECODE_WHOLE_SETS_MIN_TOKENS = 256
WHOLE_SETS_MIN_SLOT = "msa_decode_whole_sets_min_tokens"


def decode_whole_sets_min_tokens() -> int:
    """`_DECODE_WHOLE_SETS_MIN_TOKENS`, or msa_decode_whole_sets_min_tokens
    (read when traced)."""
    return int(model_plan.value(WHOLE_SETS_MIN_SLOT) or _DECODE_WHOLE_SETS_MIN_TOKENS)


def decode_whole_set_tokens(num_tokens: int) -> int:
    """The rows a paired msa_decode_pair8 decode call of `num_tokens` tokens
    runs so that every KV head holds whole `decode_tiles_per_body` sets of
    8-token tiles: a head whose tiles end with a short set runs it as a body
    of its own (`_pair_loop` ``rest``), which grows the call's code by ~30%
    (51174 bundles at 480 tokens against 39316 at 512, tpu7x compile) and its
    time in the decode step past the next set count's (twin j-d3dff2a3,
    us a layer: 480 tokens 139.3 against 116.9 at 512, 416: 125.5 against
    105.4 at 448). The padded rows hold no token (they lie past
    ``cu_q_lens[-1]``, so they select no pages) and the real tiles' outputs
    are the same bits; their partials still cross the send merge (+7% rows
    at 480 tokens). Returns `num_tokens` unchanged when it already fills
    whole sets, is below `decode_whole_sets_min_tokens`, or when the padded
    count would exceed `_DECODE_MAX_TOKENS` or change the set size."""
    block_q = msa_attention.SMALL_BATCH_BLOCK_Q
    if not (_DECODE_WHOLE_SETS and decode_pair() and decode_pair8()) or (
        num_tokens % block_q
        or not decode_whole_sets_min_tokens() <= num_tokens <= _DECODE_MAX_TOKENS
    ):
        return num_tokens
    unit = decode_tiles_per_body(num_tokens) * block_q
    padded = -(-num_tokens // unit) * unit
    if padded > _DECODE_MAX_TOKENS or decode_tiles_per_body(padded) * block_q != unit:
        return num_tokens
    if padded != num_tokens and num_tokens < _DECODE_WHOLE_SETS_MIN_TOKENS:
        _proof(
            WHOLE_SETS_MIN_SLOT,
            f"MSA sending decode rows padded to whole tile sets: {num_tokens} -> "
            f"{padded}",
        )
    return padded


def decode_fp8_queries() -> bool:
    """Whether some 4-bit decode calls take fp8 queries (`decode_qk8_min_tokens`)."""
    return 0 < decode_qk8_min_tokens() <= _DECODE_MAX_TOKENS


def decode_qk8(num_tokens: int) -> bool:
    """Whether a 4-bit decode call of `num_tokens` tokens takes its queries
    into the QK dot in fp8 (`decode_qk8_min_tokens`). Such a call also takes
    its queries already cast to ``float8_e4m3fn`` (the same cast it applies
    itself) and still writes bf16 outputs."""
    qk8_min = decode_qk8_min_tokens()
    return 0 < qk8_min <= num_tokens <= _DECODE_MAX_TOKENS


def _out_dtype(q_dtype):
    """The output dtype of a call on `q_dtype` queries: fp8 queries
    (`decode_qk8`) attend into bf16 outputs."""
    return jnp.bfloat16 if q_dtype == jnp.float8_e4m3fn else q_dtype


def _chunked_call(
    q,
    kv_cache,
    selected,
    local_page,
    local_limit,
    page_table,
    first_head,
    *,
    sm_scale,
    block_q,
    pages_per_step,
    interpret,
    scale_cache=None,
    scale_rows=None,
    head_major=False,
    step_widths=_STEP_WIDTHS,
    page_cache_slots=0,
    page_cache_bf16=False,
    row_split=1,
    page_cache_tile_pages=0,
    q_head_major=False,
    prefill_precision=None,
    token_rows=None,
    _no_k27=False,
    merge_to=None,
    merge_rank=None,
    dcp_send=None,
):
    """`_attention_call` per KV head and chunk of at most
    `MAX_TOKENS_PER_CALL` tokens (the work list lives in SMEM).

    With `head_major`, ``(out [G * Hg, T, D], lse [G * Hg, T])`` come back
    head-major, as the kernel writes them, with no transpose.

    ``q [T, G * Hg, D]``: cache-row KV head ``first_head + h`` owns query
    heads ``[h * Hg, (h + 1) * Hg)``; ``selected [T, G, K]``. Every call
    reads the whole head-major query and writes its head's and chunk's rows
    of one output in place, so no call needs a slice, transpose or stacking
    of its own (~47 us per 2,048-token chunk under the former `lax.map` in
    the c4 prefill twin, j-3c651507, and ~43 us more per head at DCP 8).
    The calls after the first run as one `fori_loop`, so the kernel is
    emitted twice per call site (the first call creates the output) rather
    than once per head and chunk. With `q_head_major`, q comes ``[G * Hg, T,
    D]``, as the kernel reads it.

    `token_rows` ``(token_base [T], row_words)``: each token's first key of its
    request's `row_words`-key row of `page_table`; one-call `pair` decode calls
    whose table `packed_ids_fit` then take their pages from the work list
    (`_one_call_heads` `table_rows`).

    `merge_to` / `merge_rank` (dcp_fused_comms): a decode step that
    `one_call_decode`; returns the all-to-all merge's inputs
    (`_one_call_heads`).

    `dcp_send` ``(DcpSend, order, rank)``: the one-call decode call sends
    its head blocks to their owners (`_attention_call` `dcp_send`); the
    received buffers and their semaphores follow ``(out, lse)``."""
    if dcp_send is not None:
        _no_k27 = True
    if not _no_k27 and not merge_to:
        routed = _k27_route(
            q, kv_cache, selected, local_page, local_limit, page_table, first_head,
            sm_scale=sm_scale, block_q=block_q, pages_per_step=pages_per_step,
            interpret=interpret, scale_cache=scale_cache, scale_rows=scale_rows,
            head_major=head_major, step_widths=step_widths,
            page_cache_slots=page_cache_slots, page_cache_bf16=page_cache_bf16,
            row_split=row_split, page_cache_tile_pages=page_cache_tile_pages,
            q_head_major=q_head_major, prefill_precision=prefill_precision,
        )
        if routed is not None:
            return routed
    if not q_head_major:
        q = q.transpose(1, 0, 2)
    num_q_heads, num_tokens, _ = q.shape
    num_heads = selected.shape[1]
    if num_tokens == 0:
        q = q.astype(_out_dtype(q.dtype))
        if head_major:
            return q, jnp.zeros((num_q_heads, 0), jnp.float32)
        return q.transpose(1, 0, 2), jnp.zeros((0, num_q_heads), jnp.float32)
    call = functools.partial(
        _attention_call,
        q_per_head=num_q_heads // num_heads,
        sm_scale=sm_scale,
        block_q=block_q,
        pages_per_step=pages_per_step,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_rows=scale_rows,
        step_widths=step_widths,
        row_split=row_split,
    )
    cache_size = page_cache_slots if scale_cache is not None else 0
    if cache_size:
        call = functools.partial(
            call,
            cache_size=cache_size,
            cache_bf16=page_cache_bf16,
            precision=prefill_precision_levers(prefill_precision),
        )
    elif scale_cache is None and prefill_precision:
        # 8-bit pages: `prefill_precision` names msa_prefill_fp8_opt
        # levers (`msa_dcp.msa_attend_dcp`).
        call = functools.partial(
            call, precision=fp8_prefill_levers(prefill_precision)
        )
    limit = msa_attention.MAX_TOKENS_PER_CALL
    step = min(num_tokens, max(block_q, limit - limit % block_q))
    num_chunks = -(-num_tokens // step)
    pad = num_chunks * step - num_tokens
    q = jnp.pad(q, ((0, 0), (0, pad), (0, 0)))
    selected = jnp.pad(
        selected, ((0, pad), (0, 0), (0, 0)), constant_values=-1
    ).transpose(1, 0, 2)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)[:, None]
    local_limit = jnp.pad(local_limit, (0, pad))[:, None]

    num_tiles = step // block_q
    # Tiles of a grid step fill whole packed output windows (`_merged_store_rows`).
    align = _merged_store_rows(block_q, num_q_heads // num_heads, _out_dtype(q.dtype))
    decode = num_chunks == 1 and num_tokens <= decode_max_tokens() and not cache_size
    if q.dtype == jnp.float8_e4m3fn and not (
        decode and scale_cache is not None and decode_qk8(num_tokens)
    ):
        raise ValueError(
            f"fp8 queries need a 4-bit qk8 decode call (`decode_qk8`), got "
            f"{num_tokens} tokens, decode={decode}, 4-bit={scale_cache is not None}"
        )
    pair8 = (
        decode and decode_pair() and decode_pair8() and num_tokens <= _DECODE_MAX_TOKENS
    )
    pair4 = (
        decode
        and decode_pair()
        and decode_pair4()
        and num_tokens <= _DECODE_MAX_TOKENS
        and not pair8
    )
    most = (
        DECODE_TILES_PER_STEP_PAIR8
        if pair8
        else DECODE_TILES_PER_STEP
        if pair4
        else TILES_PER_STEP
    )
    tiles_per_step = _tiles_per_step(num_tiles, block_q, align, most)
    if decode:
        # A decode call's q has just crossed the DCP query all-gather: an XLA
        # copy of it into VMEM would wait on the gather and hold up the call
        # (measured faster at 128..512 rows; at 16 / 32 rows the copy is cheap
        # and the VMEM q faster).
        q_in_hbm = (
            model_plan.value("msa_decode_q_in_hbm")
            and num_tokens >= _Q_IN_HBM_MIN_TOKENS
        )
        call = functools.partial(call, carry_full_width=True, q_in_hbm=q_in_hbm)
        qk8 = frozenset({"qk8"} if decode_qk8(num_tokens) else ())
        if qk8:
            _proof(
                DECODE_QK8_SLOT,
                f"MSA decode QK dots in fp8 from {decode_qk8_min_tokens()} tokens",
            )
        extra = decode_precision() | qk8
        if extra:
            call = functools.partial(
                call, precision=call.keywords.get("precision", frozenset()) | extra
            )
    if decode and decode_pair():
        rows = decode_pair_rows() and not (
            (pair4 or pair8) and num_tokens >= _PAIR_TABLE_MIN_TOKENS
        )
        tcopy = not rows and decode_table_copy()
        if pair8:
            _proof(
                DECODE_OPT_SLOT,
                f"MSA decode tiles run up to {_DECODE_TILES_PER_BODY_PAIR8} at a time"
                + (
                    ", table rows streamed"
                    if rows
                    else ", unpacked tables' front copied"
                    if tcopy
                    else ""
                ),
            )
        else:
            _proof(
                DECODE_OPT_SLOT,
                "MSA decode tiles run "
                + (
                    f"{_DECODE_TILES_PER_BODY} at a time (pair4"
                    if pair4
                    else "two at a time (pair"
                )
                + (", table rows streamed)" if rows else ")"),
            )
        call = functools.partial(
            call,
            pair=(
                decode_tiles_per_body(num_tokens)
                if pair8
                else _DECODE_TILES_PER_BODY
                if pair4
                else True
            ),
            pair_rows=rows,
        )
        if pair8:
            call = functools.partial(call, pair8=True)
        if tcopy:
            call = functools.partial(call, table_copy=True)
    if decode and num_heads > 1 and _flag(ONE_CALL_SLOT):
        _proof(ONE_CALL_SLOT, f"{num_heads} KV heads in one MSA decode call")
        table_rows = None
        if (
            token_rows is not None
            and decode_pair()
            and packed_ids_fit(
                page_table, kv_cache.shape[0], token_rows[1], block_q,
                selected.shape[2], num_heads * num_tokens // block_q,
            )
        ):
            token_base, row_words = token_rows
            table_rows = (token_base[:num_tokens], row_words)
        return _one_call_heads(
            call, q, kv_cache, selected, local_page, local_limit, page_table,
            first_head, num_tokens=num_tokens, block_q=block_q,
            pages_per_step=pages_per_step, head_major=head_major,
            interpret=interpret, align=align, most=most,
            sort_steps=(pair4 or pair8) and _DECODE_SORT_SETS,
            table_rows=table_rows,
            merge_to=merge_to, merge_rank=merge_rank,
            dcp_send=dcp_send,
        )
    if merge_to:
        raise ValueError(
            f"head merge in the attention call: {num_tokens} tokens of "
            f"{num_heads} KV heads do not take one decode call (`one_call_decode`)"
        )
    if dcp_send is not None:
        raise ValueError("dcp_send needs a one-call paired decode call")
    keys = selected.reshape(num_heads * num_chunks, step, selected.shape[2])
    offsets = None
    use_plan = (
        cache_size
        and not decode
        and "k19:pk" in k19_levers()
        and num_tiles % 16 == 0
        and _plan_fits(
            num_tiles, block_q, selected.shape[2], pages_per_step, cache_size,
            page_cache_tile_pages,
        )
    )
    # K23 "srt<N>": cached K19 "pq" calls (one group a tile) take N tiles a
    # grid step, their groups in descending page-count order.
    sort_window = _k23_sort_window() if cache_size and not decode else 0
    groups_per_tile = msa_attention._groups_per_tile(
        block_q, selected.shape[2], pages_per_step
    )
    if not (
        sort_window
        and not use_plan  # K19 "pk" rows: not supported (CPU test mismatch)
        and groups_per_tile == 1
        and "k19:pq" in k19_levers()
        and num_tiles % sort_window == 0
        and (sort_window * block_q) % align == 0
    ):
        sort_window = 0
    if sort_window:
        _proof(K23_SLOT + ":srt", f"MSA prefill grid steps of {sort_window} tiles, count-sorted")
        tiles_per_step = sort_window
    if use_plan:
        # K19 "pk": work list and page cache table from one Pallas kernel.
        packed, offsets = _packed_plan(
            keys, block_q, pages_per_step, tiles_per_step, cache_size,
            page_table_lib.num_keys(page_table), interpret=interpret,
        )
    elif (
        decode
        and num_tiles <= _WORK_KERNEL_DECODE_MAX_TILES
        and _flag(WORK_LIST_KERNEL_SLOT)
    ):
        _proof(WORK_LIST_KERNEL_SLOT, "MSA decode work list by one Pallas kernel")
        packed, tps, offsets = _packed_work_kernel(
            keys, block_q, pages_per_step, tiles_per_step=tiles_per_step,
            interpret=interpret,
        )
        assert tps == tiles_per_step
    else:
        # Every call's work list in one batched pass ahead of the loop: built
        # per call inside it, each call paid its own two union sorts and glue
        # (~9 us per call, x G x 4 calls per layer).
        packed, _ = _packed_work(
            keys, block_q, pages_per_step, tiles_per_step=tiles_per_step
        )
        if sort_window:
            union_end = num_tiles * pages_per_step
            packed = _sort_step_groups(
                packed, union_end, union_end + num_tiles, num_tiles, tiles_per_step
            )
    if use_plan:
        pass
    elif cache_size:
        union_len = (step // block_q) * msa_attention._groups_per_tile(
            block_q, selected.shape[2], pages_per_step
        ) * pages_per_step
        table = _page_cache_tables(
            packed[:, :union_len],
            num_tiles=step // block_q,
            cache_size=cache_size,
            key_bound=page_table_lib.num_keys(page_table),
            tile_pages=page_cache_tile_pages,
        )
        packed = jnp.concatenate(
            [table[:, :union_len], packed[:, union_len:], table[:, union_len:]], axis=1
        )

    def head_chunk(i, out):
        h, c = i // num_chunks, i % num_chunks
        offset = jnp.full((1,), c * (step // block_q), jnp.int32)
        heads = jnp.stack([first_head + h, h]).astype(jnp.int32)
        return call(
            q,
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            heads,
            offset,
            out,
            (packed[i], num_tiles, tiles_per_step)
            + ((offsets,) if offsets is not None else ()),
        )

    out = head_chunk(0, None)
    if num_heads * num_chunks > 1:
        out = jax.lax.fori_loop(1, num_heads * num_chunks, head_chunk, out)
    return _finish(out, num_tokens, block_q, head_major)


def _k27_route(q, kv_cache, selected, local_page, local_limit, page_table,
               first_head, **kw):
    """msa_prefill_k27 (`msa_attention_k27`): the page-major
    kernel for 4-bit, max-free, qk8 prefill calls of one KV head with a page
    cache; None when off or not applicable (the caller's path runs). A call
    whose chunks overflow the cache runs the caller's path under a cond."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_k27 as k27,
    )

    lv = k27.levers()
    cache_size = kw["page_cache_slots"] if kw["scale_cache"] is not None else 0
    scale_rows = kw["scale_rows"]
    num_tokens = selected.shape[0]
    if lv is None:
        return None
    precision = prefill_precision_levers(kw["prefill_precision"])
    reasons = [
        name
        for name, bad in (
            ("no page cache", not cache_size),
            ("bf16 page cache", kw["page_cache_bf16"]),
            ("several KV heads", selected.shape[1] != 1),
            ("traced head", not isinstance(first_head, int)),
            ("scale rows", not (isinstance(scale_rows, tuple)
                                and all(isinstance(r, int) for r in scale_rows))),
            ("no max-free", "maxfree" not in max_free_levers()),
            ("no qk8", "qk8" not in precision),
            ("pv8", "pv8" in precision),
            ("<= decode tokens", num_tokens <= decode_max_tokens()),
        )
        if bad
    ]
    shape = (f"q {tuple(q.shape)} selected {tuple(selected.shape)} kv {tuple(kv_cache.shape)} "
             f"table {tuple(page_table.shape)} slots {cache_size}")
    if reasons:
        # Once per (reason, shape) and process, at trace time.
        _proof(f"{k27.SLOT}:skip {reasons} {shape}", "tile kernel kept")
        return None
    q_tok = q.transpose(1, 0, 2) if kw["q_head_major"] else q
    W = lv["w"]
    limit = msa_attention.MAX_TOKENS_PER_CALL
    step = limit - limit % W
    t_pad = _round_up(num_tokens, W)
    if t_pad > step:
        t_pad = _round_up(t_pad, step)
    elif lv["q"] == 3:
        # The Pallas plan sorts a power-of-two number of pairs (bitonic).
        t_pad = max(W, 1 << (t_pad - 1).bit_length())
    pad = t_pad - num_tokens
    sel = jnp.pad(selected[:, 0], ((0, pad), (0, 0)), constant_values=-1)
    lp = jnp.pad(local_page, (0, pad), constant_values=-1)
    ll = jnp.pad(local_limit, (0, pad))
    q_tok = jnp.pad(q_tok, ((0, pad), (0, 0), (0, 0)))
    head_major = kw["head_major"]

    k27_hm = bool(lv["h"])  # the kernel writes head-major blocks

    def fallback():
        out, lse = _chunked_call(
            q, kv_cache, selected, local_page, local_limit, page_table, first_head,
            _no_k27=True, **kw,
        )
        if head_major != k27_hm:
            out, lse = out.transpose(1, 0, 2), lse.T
        if k27_hm:
            return (
                jnp.pad(out, ((0, 0), (0, pad), (0, 0))),
                jnp.pad(lse, ((0, 0), (0, pad)), constant_values=-jnp.inf),
            )
        return (
            jnp.pad(out, ((0, pad), (0, 0), (0, 0))),
            jnp.pad(lse, ((0, pad), (0, 0)), constant_values=-jnp.inf),
        )

    res = k27.call(
        q_tok, kv_cache, kw["scale_cache"], sel, lp, ll, page_table,
        head=first_head, k_row=scale_rows[0], v_row=scale_rows[1],
        sm_scale=kw["sm_scale"], cache_size=cache_size, lv=lv, fallback=fallback,
        interpret=kw["interpret"],
    )
    if res is None:
        _proof(f"{k27.SLOT}:skip unsupported {shape}", "tile kernel kept (k27.supported)")
        return None
    _proof(f"{k27.SLOT} {shape}", f"MSA prefill page-major attention {lv}")
    if k27_hm:
        out, lse = res[0][:, :num_tokens], res[1][:, :num_tokens]
        if head_major:
            return out, lse
        return out.transpose(1, 0, 2), lse.T
    out, lse = res[0][:num_tokens], res[1][:num_tokens]
    if head_major:
        return out.transpose(1, 0, 2), lse.T
    return out, lse


def _finish(out, num_tokens, block_q, head_major):
    out, lse = out
    num_q_heads = out.shape[0]
    if lse.ndim == 2:  # already head-major (`_attention_call` `lse_heads`)
        if head_major:
            return out[:, :num_tokens], lse[:, :num_tokens]
        return out.transpose(1, 0, 2)[:num_tokens], lse.T[:num_tokens]
    # lse [head blocks, tiles, (1,) Hg * Bq] -> [T, G * Hg] (or head-major)
    num_blocks, num_tiles = lse.shape[:2]
    if head_major:
        lse = lse.reshape(num_blocks, num_tiles, -1, block_q).transpose(0, 2, 1, 3)
        lse = lse.reshape(num_q_heads, num_tiles * block_q)
        return out[:, :num_tokens], lse[:, :num_tokens]
    lse = lse.reshape(num_blocks, num_tiles, -1, block_q).transpose(1, 3, 0, 2)
    lse = lse.reshape(num_tiles * block_q, num_q_heads)
    return out.transpose(1, 0, 2)[:num_tokens], lse[:num_tokens]


def _sorted_heads_steps(call, q_per_head: int, block_q: int) -> bool:
    """Whether the sorted one-call decode `call` (an `_attention_call`
    partial) runs `_pair_loop` sets and writes its lse head-major (16-head
    blocks of 8-row tiles), as grid steps of several KV heads need."""
    kw = call.keywords
    fp4 = kw.get("scale_rows") is not None
    return (
        bool(kw.get("pair"))
        and kw.get("row_split", 1) == 1
        and (fp4 or block_q < msa_attention.DEFAULT_BLOCK_Q)  # not transposed
        and _DECODE_LSE_HEADS
        and q_per_head * block_q == _LANES
        and q_per_head % 8 == 0
    )


def decode_heads_per_step(
    tiles: int, num_heads: int, body: int = _DECODE_TILES_PER_BODY_PAIR8
) -> int:
    """KV heads per grid step of a sorted one-call decode call of `tiles`
    tiles a head (`_one_call_heads`), within `DECODE_TILES_PER_STEP_PAIR8`
    tiles. A step's tiles run in `body`-tile sets in page-count order; a step
    with a tile of two groups runs that tile's groups (and the one-group tiles
    left over from whole sets) one by one (`_pair_loop`).

    Heads of up to 4 tiles keep one head a step: two or four cost +3.7% /
    +2.3% at 32 tokens in the decode microbenchmark (four: +0.39% on this
    kernel, 4 runs a side, though the kernel alone ran 12% faster). Heads of
    5-8 tiles (one set or less) take the most heads: their sets get tiles of
    closer page counts (decode microbenchmark, 4 KV heads: -1.8% a step at
    48 tokens, -2.5% at 64). Larger heads take the most heads that fit whose
    tiles fill whole sets (a short set's body costs about a full one: its
    dependency chains no longer interleave), as a grid step costs ~0.4-0.75
    us of its own: four heads a step at 96 / 128 tokens, -0.74% / -0.41% a
    step in the decode microbenchmark (6 runs against 5).
    msa_decode_pair8 calls only."""
    if tiles <= body // 2:
        return 1
    fits = [
        n
        for n in range(1, num_heads + 1)
        if num_heads % n == 0 and n * tiles <= DECODE_TILES_PER_STEP_PAIR8
    ]
    if tiles <= body:
        return max(fits, default=1)
    return max((n for n in fits if n * tiles % body == 0), default=1)


def _one_call_heads(
    call,
    q,
    kv_cache,
    selected,
    local_page,
    local_limit,
    page_table,
    first_head,
    *,
    num_tokens,
    block_q,
    pages_per_step,
    head_major,
    interpret=False,
    align=1,
    most=TILES_PER_STEP,
    sort_steps=False,
    table_rows=None,
    merge_to=None,
    merge_rank=None,
    dcp_send=None,
):
    """`_chunked_call` of a decode batch (one chunk) as one kernel call over
    every KV head's tiles (head-major ``q [G * Hg, T, D]``, ``selected [G, T,
    K]``): the per-head calls of the `fori_loop` each paid a call's fixed
    cost (pipeline fill and drain, the first group's exposed page copies,
    the loop step). Tile ``h * tiles + j`` is head ``h``'s tile ``j``: no
    tile spans two heads, so its union, groups and softmax order are the
    per-head call's and the outputs are the same bits.

    `table_rows` ``(token_base [T], row_words)`` (`pair` calls whose table
    `packed_ids_fit`): the first key of each token's request row; the work
    list then carries the pages (`_packed_work_kernel`) and the call reads
    no table.

    `merge_to` (dcp_fused_comms): the call also exchanges the head merge's
    partials (`_merge_epilogue`); returns the all-to-all merge's inputs
    (`merge_inputs`) instead of the partials."""
    num_heads, step, topk = selected.shape
    tiles = step // block_q
    tiles_per_step = _tiles_per_step(tiles, block_q, align, most)
    keys = selected.reshape(1, num_heads * step, topk)
    offsets = None
    if num_heads * tiles <= _work_kernel_max_tiles() and _flag(WORK_LIST_KERNEL_SLOT):
        if (
            sort_steps
            and decode_pair8()
            and dcp_send is None  # sends a KV head's blocks at its step's end
            and merge_to is None  # merges a KV head's lse in the call (dcp_fused_comms)
            and tiles_per_step == tiles
            and _sorted_heads_steps(call, q.shape[0] // num_heads, block_q)
        ):
            tiles_per_step *= decode_heads_per_step(
                tiles, num_heads, body=call.keywords["pair"]
            )
        _proof(WORK_LIST_KERNEL_SLOT, "MSA decode work list by one Pallas kernel")
        ids = None
        if table_rows is not None:
            token_base, row_words = table_rows
            ids = (page_table, token_base, row_words)
        # Not in merging calls (dcp_fused_comms): their refs layout is the
        # scalar-prefetched work list's.
        if ids is not None and decode_work_list_in_call(num_tokens) and not merge_to:
            offsets, length = _work_offsets(
                num_heads * tiles, block_q, topk, pages_per_step, tiles_per_step
            )
            base, table = _work_ids_operands(page_table, token_base, row_words)
            rows = keys.reshape(num_heads * tiles, block_q * topk)
            call = functools.partial(
                call, work_in_call=(base, rows, table, length, sort_steps)
            )
            packed = (None,)
        else:
            packed, tps, offsets = _packed_work_kernel(
                keys, block_q, pages_per_step, tiles_per_step=tiles_per_step,
                interpret=interpret, sort_steps=sort_steps, table_rows=ids,
            )
            assert tps == tiles_per_step
        if sort_steps:
            call = functools.partial(call, pair_sorted=True)
        if ids is not None:
            call = functools.partial(call, pair_ids=True)
    else:
        packed, _ = _packed_work(
            keys, block_q, pages_per_step, tiles_per_step=tiles_per_step
        )
    heads = jnp.stack([jnp.asarray(first_head), jnp.asarray(0)]).astype(jnp.int32)
    if not isinstance(first_head, int) or first_head:
        raise NotImplementedError("one call serves cache-row KV heads 0..G-1")
    if dcp_send is not None:
        spec, order, rank = dcp_send
        call = functools.partial(call, dcp_send=spec)
        heads = jnp.concatenate(
            [jnp.zeros((1,), jnp.int32), jnp.asarray(rank, jnp.int32).reshape(1),
             jnp.asarray(order, jnp.int32).reshape(num_heads)]
        )
    out = call(
        q,
        kv_cache,
        selected,
        local_page,
        local_limit,
        page_table,
        heads,
        jnp.zeros((1,), jnp.int32),
        None,
        (packed[0], num_heads * tiles, tiles_per_step)
        + ((offsets,) if offsets is not None else ()),
        tiles_per_head=tiles,
        **({"merge_to": merge_to, "merge_rank": merge_rank} if merge_to else {}),
    )
    if merge_to:
        return merge_inputs(
            out[2], out[3], num_tokens, block_q, jnp.asarray(merge_rank).reshape(-1)[0],
            merge_to[2],
        )
    return _finish(out[:2], num_tokens, block_q, head_major) + tuple(out[2:])


def _pad_tokens(q, selected, local_page, local_limit, block_q, q_head_major=False):
    pad = -selected.shape[0] % block_q
    if pad:
        widths = [(0, 0)] * q.ndim
        widths[1 if q_head_major else 0] = (0, pad)
        q = jnp.pad(q, widths)
        selected = jnp.pad(
            selected, ((0, pad),) + ((0, 0),) * (selected.ndim - 1), constant_values=-1
        )
        local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
        local_limit = jnp.pad(local_limit, (0, pad))
    return q, selected, local_page, local_limit


def _check_rows(kv_cache, head_dim, head=None):
    num_heads = kv_cache.shape[3] // (2 * head_dim)
    if kv_cache.shape[3] % (2 * head_dim) or (
        head is not None and not 0 <= head < num_heads
    ):
        raise ValueError(
            f"Cache rows hold [K | V] of width {2 * head_dim} per KV head; got "
            f"{kv_cache.shape} for head {head}."
        )
    return num_heads


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "block_q",
        "pages_per_step",
        "head",
        "k_scale_row",
        "v_scale_row",
        "interpret",
        "head_major",
        "step_widths",
        "page_cache_slots",
        "page_cache_bf16",
        "row_split",
        "page_cache_tile_pages",
        "q_head_major",
        "prefill_precision",
    ),
)
def msa_sparse_attention_lse(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    block_q: int = msa_attention.DEFAULT_BLOCK_Q,
    pages_per_step: int = msa_attention.DEFAULT_PAGES_PER_STEP,
    head: int = 0,
    scale_cache: jax.Array | None = None,
    k_scale_row: int = 0,
    v_scale_row: int = 1,
    interpret: bool = False,
    head_major: bool = False,
    step_widths: tuple[int, ...] = _STEP_WIDTHS,
    page_cache_slots: int = 0,
    page_cache_bf16: bool = False,
    row_split: int = 1,
    page_cache_tile_pages: int = 0,
    q_head_major: bool = False,
    prefill_precision: str | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention.msa_sparse_attention` (kernel v2, page keys translated
    by `page_table`) returning ``(out [T, H, D], lse [T, H] f32)``.

    A token with no selected page (or a padding token) gets a zero output
    and ``lse = -inf``, so it carries no weight in a log-sum-exp merge.
    Cache rows may hold several KV heads, ``[K_0 | V_0 | K_1 | V_1 ...]``;
    `head` picks the one these queries attend (a 2D-wide block of each page).
    A 4-bit cache takes its `scale_cache` (`msa_attention.msa_sparse_attention`).
    With `head_major`, the results come back head-major: ``out [H, T, D]``,
    ``lse [H, T]``; with `q_head_major`, q comes head-major, ``[H, T, D]``.
    """
    num_tokens, head_dim = selected.shape[0], q.shape[2]
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    k_scale_row, v_scale_row = k_scale_row + row0, v_scale_row + row0
    msa_attention.check_cache(kv_cache, scale_cache)
    _check_rows(kv_cache, head_dim, head)
    q, selected, local_page, local_limit = _pad_tokens(
        q, selected, local_page, local_limit, block_q, q_head_major
    )
    out, lse = _chunked_call(
        q,
        kv_cache,
        selected[:, None],
        local_page,
        local_limit,
        page_table,
        head,
        sm_scale=sm_scale,
        block_q=block_q,
        pages_per_step=pages_per_step,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_rows=None if scale_cache is None else (k_scale_row, v_scale_row),
        head_major=head_major,
        step_widths=step_widths,
        page_cache_slots=page_cache_slots,
        page_cache_bf16=page_cache_bf16,
        row_split=row_split,
        page_cache_tile_pages=page_cache_tile_pages,
        q_head_major=q_head_major,
        prefill_precision=prefill_precision,
    )
    if head_major:
        return out[:, :num_tokens], lse[:, :num_tokens]
    return out[:num_tokens], lse[:num_tokens]


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "block_q",
        "pages_per_step",
        "interpret",
        "head_major",
        "step_widths",
        "page_cache_slots",
        "page_cache_bf16",
        "row_split",
        "page_cache_tile_pages",
        "q_head_major",
        "prefill_precision",
        "row_words",
        "merge_to",
        "dcp_send",
    ),
)
def msa_sparse_attention_lse_heads(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    block_q: int = msa_attention.DEFAULT_BLOCK_Q,
    pages_per_step: int = msa_attention.DEFAULT_PAGES_PER_STEP,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
    head_major: bool = False,
    step_widths: tuple[int, ...] = _STEP_WIDTHS,
    page_cache_slots: int = 0,
    page_cache_bf16: bool = False,
    row_split: int = 1,
    page_cache_tile_pages: int = 0,
    q_head_major: bool = False,
    prefill_precision: str | None = None,
    token_base: jax.Array | None = None,
    row_words: int = 0,
    merge_to: tuple | None = None,
    merge_rank: jax.Array | None = None,
    dcp_send: DcpSend | None = None,
    send_ids: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, ...]:
    """`msa_sparse_attention_lse` for every KV head of the cache rows at once.

    ``q [T, G * Hg, D]`` (KV head ``h`` owns query heads ``[h * Hg,
    (h + 1) * Hg)``), ``selected [T, G, K]``. The heads run in one loop over
    a single kernel whose KV head is an input, so the program carries one
    copy of the kernel instead of one per head. Returns ``(out
    [T, G * Hg, D], lse [T, G * Hg] f32)``.

    With a 4-bit cache, `scale_cache` ``[pages, R, S]`` holds head ``h``'s K / V
    scales in rows ``2h`` / ``2h + 1``. `head_major` and `q_head_major` as
    `msa_sparse_attention_lse`; `token_base` and `row_words` as
    `_chunked_call`'s `token_rows`.

    `merge_to` ``(axis, dcp, replicas, interpret)`` and ``merge_rank``
    (dcp_fused_comms, inside a ``shard_map`` over the DCP group; a decode
    step that `one_call_decode`): the call also sends each rank its heads'
    partials; returns the all-to-all merge's ``(parts [dcp, Hl, T, D], lse
    [dcp, T, Hl])`` (`merge_inputs`).
    `dcp_send` with ``send_ids = (order, rank)`` as `_chunked_call`'s
    `dcp_send` (its outputs follow ``(out, lse)``).
    """
    num_tokens, num_heads = selected.shape[:2]
    num_q_heads, head_dim = q.shape[0 if q_head_major else 1], q.shape[2]
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    if scale_cache is not None and scale_cache.shape[1] < row0 + 2 * num_heads:
        raise ValueError(
            f"scale pages {scale_cache.shape} miss K/V rows of {num_heads} heads."
        )
    if _check_rows(kv_cache, head_dim) < num_heads or num_q_heads % num_heads:
        raise ValueError(
            f"{num_heads} KV heads of {num_q_heads} query heads do not fit cache "
            f"rows {kv_cache.shape}."
        )
    q, selected, local_page, local_limit = _pad_tokens(
        q, selected, local_page, local_limit, block_q, q_head_major
    )
    token_rows = None
    if token_base is not None:
        token_rows = (jnp.pad(token_base, (0, selected.shape[0] - num_tokens)), row_words)
    out, lse, *sent = _chunked_call(
        q,
        kv_cache,
        selected,
        local_page,
        local_limit,
        page_table,
        0,
        sm_scale=sm_scale,
        block_q=block_q,
        pages_per_step=pages_per_step,
        interpret=interpret,
        scale_cache=scale_cache,
        scale_rows=(
            None if scale_cache is None else "head" if row0 == 0 else ("head", row0)
        ),
        head_major=head_major,
        step_widths=step_widths,
        page_cache_slots=page_cache_slots,
        page_cache_bf16=page_cache_bf16,
        row_split=row_split,
        page_cache_tile_pages=page_cache_tile_pages,
        q_head_major=q_head_major,
        prefill_precision=prefill_precision,
        token_rows=token_rows,
        **({"merge_to": merge_to, "merge_rank": merge_rank} if merge_to else {}),
        dcp_send=None if dcp_send is None else (dcp_send, *send_ids),
    )
    if merge_to:  # (parts, lse) of the real tokens
        return out[:, :, :num_tokens], lse[:, :num_tokens]
    if head_major:
        return out[:, :num_tokens], lse[:, :num_tokens], *sent
    return out[:num_tokens], lse[:num_tokens], *sent
