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
"""Decode MoE layer of one TP rank, all-reduce included, in one pallas_call.

For DeepSeek-V3-style MoE layers served with MoE tensor parallelism (every
rank holds all E experts with I = moe_intermediate_size / n columns each, and
its slice of the shared expert), at decode row counts (ROW_BUCKETS). From the
f32 router scores to the layer's bf16 [N, D] output, summed over the n ranks
inside the kernel, so no XLA all-reduce follows:

  1. all_reduce.prologue (barrier signal to every rank);
  2. the shared expert's weight DMAs start;
  3. routing: top-k of scores + bias (router_topk's clamp and lowest-column
     tie rule), weights = the picked unbiased scores over their sum clamped
     to 1e-20, rounded to bf16; rows >= n_valid get weight 0;
  4. the experts any row picked go VMEM -> SMEM and are compacted by a
     branch-free scan; the first _NUM_BUFFERS of them then start their weight
     DMAs, and the shared expert's weights are waited for;
  5. x quantized to FP8 twice, each copy by the rule its matmuls follow with
     this kernel off: per row with quantize_block for the shared expert (its
     linears run xla_quantized_matmul), per 512-column block with bf16
     scales for the routed experts (they run gmm_v2); this rank's slice of
     the shared expert (the usual TP path's bf16 roundings);
  6. the routed experts, streamed through a ring of _NUM_BUFFERS weight slots
     with each gate_up matmul issued one expert ahead; gate_up and its SiLU
     as gmm_v2 computes them: one partial product per 512-column block,
     scaled and summed in bf16;
  7. bf16(bf16(shared) + bf16(bf16(routed) * routed_scale)), the usual TP
     path's combine, all-reduced by all_reduce.epilogue in place of the store.

Rows >= n_valid come out exactly +0; n_valid also picks the all-reduce path,
which sets how many rows travel (all_reduce: zero, fold, trim, full).
ag_pairs (TPU_MOE_TP_DECODE_AG_PAIRS): the trim and full paths that exchange
at least this many rows all-gather by chip pairs (all_reduce._exchange_pairs);
the same output bits, and the kernel name gains -pairs_<rows>.
exchange_pieces (TPU_MOE_TP_DECODE_EXCHANGE_PIECES): the trim and full paths
that exchange at least this many rows exchange by lane-group piece, so the
reduce-scatter and the all-gather overlap (all_reduce._exchange_pieces); the
same output bits, and the kernel name gains -pieces_<rows>.

Fast schedule (fast=True, TPU_MOE_TP_DECODE_FAST): the same arithmetic and the
same output bits, scheduled for the hardware. Routing reduces one per-row
unique key per pick (biased score, ties to the lower column, packed in one f32)
instead of the max, the lowest attaining column and the pick's score (one
dependent cross-lane reduction per pick instead of three); only a row whose
picks reach below the key's window (2^22 f32 ordinals under the row maximum)
reruns the exact routing. The
compaction runs on the vector units (_compact_vector) and travels to the scalar
core with the hit table, and one loop after it starts the first ring items: the
incumbent's scalar compaction costs ~20 bundles per local expert, and its DMA
starts inside a pl.when compile to predicated straight-line code on every hit
expert that does not overlap the work after it. The ring loop runs in two parts
with unconditional waits and refills, and the last item is peeled, so no ring
DMA sits under a pl.when and no matmul reads a stale slot.

Expert range (EP x TP weights, e.g. TPU_MOE_EP_TP_SIZE): a rank may hold only
the experts [experts_start, experts_start + local) of the E the router scores,
each at an I-column TP slice. Routing still runs over all E columns; only the
local experts are compacted, and a ring item is one (expert, _I_CHUNK-column
chunk of I) pair: the gate and up chunks of w13 and the matching w2 rows, so
VMEM per slot is the TP16 slot whatever I is. The all-reduce still sums every
rank, so each rank's partial covers its experts x its columns.

Half output chunks (half_n_chunk, TPU_MOE_TP_DECODE_HALF_N_CHUNK): above 64
rows the second matmul runs on _N_CHUNK // 2 output columns at a time, so its
live f32 result is [rows, 256] instead of [rows, 512] (rows / 2 vector
registers at 512 columns: the whole 64-register file at 128 rows). Each output
column gets the same K-dot and the same f32 epilogue, so the output bits are
the same; the kernel name gains -hnc where it applies.

Gathered second matmul (gather_down, TPU_MOE_TP_DECODE_GATHER_DOWN): after
routing, the vector units list for every routing column the _GROUP-row groups
holding a row with a nonzero weight there (_store_group_table), and the list
travels to the scalar core while the shared expert runs. Each ring item then
runs its second matmul and the f32 accumulation into owner_ref on those groups
only: _GATHER groups per batch, gathered into one [_GATHER * _GROUP, ic] FP8
LHS (one FP8 sublane tile), padded with a dummy group of zero rows, in
_GATHER_N_CHUNK-column output chunks. The first batch is straight-line code;
an expert whose rows span more groups runs the rest in a loop. Every gathered
row gets the ops the full matmul gives it (its row scale and FP8 rounding, its
K-dot, the same f32 epilogue); every row left out has a zero coefficient and
would only add +-0 to an accumulator that starts at +0 and so is never -0.
Same output bits for finite weights and scales; the kernel name gains -gd
(half_n_chunk then changes only the name).

MXU-order ring step (mxu_order, TPU_MOE_TP_DECODE_MXU_ORDER): the MXU runs
matmuls in program order, so with gate_up(next) issued before finish(current)
the current expert's second matmul, and the owner_ref updates that need its
result, wait behind every gate_up block of the next expert: an MXU phase with
the vector units mostly idle, then a vector phase with the MXU idle. With
mxu_order a ring step first computes the current expert's coefficients, SiLU,
row scales and FP8 LHS, then for each _Q_BLOCK k issues the next expert's
gate_up block k followed by the second-matmul chunks over the same span of
columns and their owner_ref updates. The row scales are staged lane-broadcast
in VMEM and read per chunk, so they hold no vector registers across the step.
Every value gets the same ops in the same order (gate_up still sums its
blocks in k order, each owner_ref chunk gets the same (acc2 * s2) * ms add,
the experts come in the same order); only independent work moves, so the
output bits are the same. The kernel name gains -mo; gather_down keeps its own
second matmul and ignores mxu_order.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

FP8 = jnp.float8_e4m3fn
FP8_MAX = float(jnp.finfo(FP8).max)
ROW_BUCKETS = (16, 32, 64, 80, 96, 112, 128, 160, 192)
# router_topk's clamp floor, above the finfo.min that masks a pick.
ROUTER_NEG = -3.0e38
# _route_fast: routing keys are positive normal f32 bit patterns from here.
KEY_BASE = 0x00800000
# moe_routing: weights / clamp(sum, min=1e-20).
SUM_FLOOR = 1e-20
PAIR = 128
# VMEM limit = need x headroom (Mosaic temporaries), refused above a fraction
# of the capacity so neighbouring XLA ops keep room.
VMEM_HEADROOM = 1.25
VMEM_FRACTION = 0.75
# Output columns per second-matmul chunk; bounds the live f32 result.
_N_CHUNK = 512
# gmm_v2's activation quantization block: one scale per row per this many
# columns of x (its quant_block_size).
_Q_BLOCK = 512
# Weight ring depth. One slot holds the expert whose first matmul is in
# flight, so num_buffers - 2 transfers run ahead of compute.
_NUM_BUFFERS = 6
# Intermediate columns per ring item (one MXU-wide gate and up chunk).
_I_CHUNK = 128
# gather_down: rows per group (one f32 sublane tile) and groups per gathered
# second-matmul LHS (4 x 8 = 32 rows, one FP8 sublane tile).
_GROUP = 8
_GATHER = 4
# gather_down: output columns per gathered second-matmul chunk. The MXU work
# is that of _N_CHUNK columns (the same weight tiles, each LHS row pushed
# once per tile), and the live f32 result is [32, 256]. The interpret-mode
# checks also need it: XLA:CPU sums an FP8 [32, 128] x [128, 512] matmul
# over K in two halves of 64 that it adds at the end, but the full
# [>= 64, 128] x [128, 512] matmul and every [*, 128] x [128, 256] one in K
# order, so 512-column gathered chunks round differently there.
_GATHER_N_CHUNK = _N_CHUNK // 2


def exact_in_bf16(value: float) -> bool:
    """True if `value` is a bf16 number, so bf16 and f32 products agree."""
    rounded = np.asarray(value, dtype=jnp.bfloat16).astype(np.float32)
    return float(rounded) == float(value)


def row_buckets() -> tuple[int, ...]:
    """ROW_BUCKETS plus TPU_MOE_TP_DECODE_EXTRA_ROWS (multiples of 16). Each
    is still subject to can_use_moe_tp_decode's shape and VMEM checks."""
    from vllm_torchtpu import envs

    extra = {r for r in envs.TPU_MOE_TP_DECODE_EXTRA_ROWS if r > 0 and r % 16 == 0}
    return tuple(sorted(set(ROW_BUCKETS) | extra))


def _split_meta():
    """TPU_MOE_TP_DECODE_SPLIT_META: n_valid / rank / e0 as [1] operands."""
    from vllm_torchtpu import envs

    return bool(envs.TPU_MOE_TP_DECODE_SPLIT_META)


class _Meta:
    """meta_ref[i] over three [1] scalar refs (n_valid, rank, e0)."""

    def __init__(self, refs):
        self.refs = refs

    def __getitem__(self, i):
        return self.refs[i][0]


def _split_entry(n_valid_ref, rank_ref, e0_ref, *refs, **kwargs):
    return _kernel(_Meta((n_valid_ref, rank_ref, e0_ref)), *refs, **kwargs)


def _i_chunk(i):
    """Intermediate columns per ring item for a rank holding I = i."""
    return min(i, _I_CHUNK)


def _n_chunk(m, half_n_chunk):
    """Output columns per second-matmul chunk at m rows (half_n_chunk: half
    of _N_CHUNK above 64 rows)."""
    return _N_CHUNK // 2 if half_n_chunk and m > 64 else _N_CHUNK


def _group_slots(m):
    """gather_down group-table rows at m rows: the m / _GROUP groups,
    rounded up to whole _GATHER batches."""
    return pl.cdiv(m // _GROUP, _GATHER) * _GATHER


def _vmem_plan(
    m,
    h,
    i,
    num_experts,
    shared_inter,
    info,
    spec,
    gather_down=False,
    mxu_order=False,
    packed_fp4=False,
    s1_blocks=1,
):
    """(need_bytes, vmem_limit_bytes), or None if the limit would exceed
    _vmem_fraction() of the capacity. Whole-array blocks (grid=()), tiles padded.
    `i` is the ring item's column count (_i_chunk of the rank's I)."""
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    f32, bf16 = jnp.float32, jnp.bfloat16
    w_dtype = jnp.uint8 if packed_fp4 else FP8
    pack = 2 if packed_fp4 else 1
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + 2 * t((m, h), FP8)  # sxq (per row), xq (per block)
        + t((h // _Q_BLOCK, m, info.num_lanes), bf16)  # xs
        + 2 * t((m, h), f32)  # owner, shared
        + t((m, e_pad), f32)  # wtab
        + t((1, e_pad), jnp.int32)  # hits_v
    )
    if gather_down:
        fixed += (
            t((_GROUP, h), f32)  # owner's dummy group
            + t((m + _GROUP, i), f32)  # the gathered rows' source
            + t((_group_slots(m) + 1, e_pad), jnp.int32)  # group table
        )
    elif mxu_order:
        fixed += t((m, info.num_lanes), f32)  # the staged row scales
    slot = (
        t((h // pack, 2 * i), w_dtype)
        + t((i // pack, h), w_dtype)
        + s1_blocks * t((1, 2 * i), f32)
        + t((1, h), f32)
    )
    need = fixed + _NUM_BUFFERS * slot + all_reduce.vmem_bytes(spec, info)
    limit = int(need * VMEM_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * _vmem_fraction()):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def _vmem_fraction() -> float:
    """TPU_MOE_TP_DECODE_VMEM_FRACTION: the share of VMEM the plan's limit may
    take (default VMEM_FRACTION). Only admission moves with it; the limit of a
    plan it admits is need x VMEM_HEADROOM either way."""
    from vllm_torchtpu import envs

    return float(envs.TPU_MOE_TP_DECODE_VMEM_FRACTION)


def kernel_name(
    experts,
    m,
    h,
    i,
    shared_inter,
    n_ranks,
    num_experts=None,
    fast=False,
    pair_rows=0,
    piece_rows=0,
    half_n_chunk=False,
    gather_down=False,
    mxu_order=False,
    packed_fp4=False,
    rs_pair_rows=0,
    wire="bf16",
    ar_fast_pairs=False,
    ar_hop_xor=0,
    ar_fp_pieces=1,
    ar_flat_opt=False,
    ar_small_fold="",
) -> str:
    name = (
        f"moe_tp_decode-e_{experts}-m_{m}-h_{h}-i_{i}-fs_{shared_inter}"
        f"-nb_{_NUM_BUFFERS}-n_{n_ranks}"
    )
    if packed_fp4:
        name += "-fp4"
    if _split_meta():
        name += "-sm"
    if num_experts is not None and num_experts != experts:
        # Expert range: `experts` of the router's num_experts.
        name += f"-ne_{num_experts}"
    if fast:
        name += "-fast"
    if rs_pair_rows:
        tag = (
            f"-rspairs_{rs_pair_rows}"
            if wire == "bf16"
            else f"-rspairs_{rs_pair_rows}_{wire}"
        )
        if ar_fast_pairs:
            tag += "_fp"
            if ar_hop_xor:
                tag += f"h{ar_hop_xor}"
            if ar_fp_pieces > 1:
                tag += f"p{ar_fp_pieces}"
        name += tag
    elif ar_flat_opt:
        name += f"-fo{ar_hop_xor}" if ar_hop_xor else "-fo"
    if ar_small_fold:
        name += f"-sf_{ar_small_fold}"
    if pair_rows:
        name += f"-pairs_{pair_rows}"
    if piece_rows:
        name += f"-pieces_{piece_rows}"
    if _n_chunk(m, half_n_chunk) != _N_CHUNK:
        name += "-hnc"
    if gather_down:
        name += "-gd"
    elif mxu_order:
        name += "-mo"
    return name


def can_use_moe_tp_decode(
    x,
    scores,
    bias,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    *,
    topk: int,
    n_ranks: int,
    gather_down: bool = False,
    mxu_order: bool = False,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    rs_pairs: int = 0,
    ar_wire: str = "bf16",
    ar_fast_pairs: bool = False,
    ar_hop_xor: int = 0,
    ar_fp_pieces: int = 1,
    ar_flat_opt: bool = False,
    ar_small_fold: str = "",
) -> bool:
    """Trace-time admission; False means the caller keeps its own path.

    Hardware (a TPU with one TensorCore per device and an FP8 x FP8 MXU),
    shapes, dtypes, the all-reduce geometry and the VMEM plan. The routing
    semantics (sigmoid scores with a correction bias, renormalised ungrouped
    top-k, SiLU, no scale folded into the weights) are the caller's to check.
    """
    info = pltpu.get_tpu_info()
    if info.num_cores != 1 or not info.is_matmul_supported(FP8, FP8):
        return False
    if x.ndim != 2 or scores.ndim != 2 or bias.ndim != 1:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or shared_w13.ndim != 2 or shared_w2.ndim != 2:
        return False
    if s13.ndim != 4 or s2.ndim != 4:
        return False
    packed_fp4 = w13.dtype == jnp.uint8 and w2.dtype == jnp.uint8
    if not packed_fp4 and (w13.dtype != FP8 or w2.dtype != FP8):
        return False
    if shared_w13.dtype != FP8 or shared_w2.dtype != FP8:
        return False
    pack = 2 if packed_fp4 else 1
    m, h = x.shape
    experts, i_packed, out = w2.shape
    i = i_packed * pack
    num_experts, shared_inter = scores.shape[1], shared_w2.shape[0]
    if m not in row_buckets() or scores.shape != (m, num_experts):
        return False
    # This rank's experts are a linear block of the router's num_experts
    # (experts == num_experts under plain TP).
    if bias.shape != (num_experts,) or experts <= 0 or num_experts % experts:
        return False
    if not 0 < topk <= num_experts or i <= 0 or i % info.num_lanes:
        return False
    if h % _N_CHUNK or h % _Q_BLOCK or shared_inter <= 0 or shared_inter % PAIR:
        return False
    if out != h or w13.shape != (experts, h // pack, 2 * i):
        return False
    ic = _i_chunk(i)
    if packed_fp4 and (
        (_Q_BLOCK // pack) % info.get_sublane_tiling(jnp.uint8)
        or (ic // pack) % info.get_sublane_tiling(jnp.uint8)
    ):
        return False
    s1_blocks = s13.shape[1]
    valid_s1_blocks = (1, h // _Q_BLOCK) if packed_fp4 else (1,)
    if s1_blocks not in valid_s1_blocks or s13.shape != (experts, s1_blocks, 1, 2 * i):
        return False
    s2_blocks = s2.shape[1]
    if packed_fp4:
        if (
            s2_blocks <= 0
            or i % s2_blocks
            or (i // s2_blocks) % ic
            or s2.shape != (experts, s2_blocks, 1, h)
        ):
            return False
    elif s2.shape != (experts, 1, 1, h):
        return False
    shared = (shared_w13.shape, shared_s13.shape, shared_w2.shape, shared_s2.shape)
    fs = shared_inter
    if shared != ((h, 2 * fs), (2 * fs,), (fs, h), (h,)):
        return False
    if x.dtype != jnp.bfloat16 or scores.dtype != jnp.float32:
        return False
    if any(s.dtype != jnp.float32 for s in (bias, s13, s2, shared_s13, shared_s2)):
        return False
    if not all_reduce.supported(n_ranks, m, h, info):
        return False
    try:
        spec = all_reduce.make_spec(
            n_ranks,
            m,
            h,
            ag_pairs,
            exchange_pieces,
            rs_pairs,
            ar_wire,
            fast_pairs=ar_fast_pairs,
            hop_xor=ar_hop_xor,
            fp_pieces=ar_fp_pieces,
            flat_opt=ar_flat_opt,
            small_fold=ar_small_fold,
        )
    except ValueError:
        return False
    plan = _vmem_plan(
        m,
        h,
        ic,
        num_experts,
        shared_inter,
        info,
        spec,
        gather_down,
        mxu_order,
        packed_fp4,
        s1_blocks,
    )
    return plan is not None


def _route(scores, bias, n_valid, *, topk):
    """Routing weights [rows, E] f32: router_topk.select on scores + bias
    (clamp, max, lowest attaining column, finfo.min mask), the unbiased scores
    of the picks over their pick-order sum clamped to 1e-20 (NaN stays NaN),
    rounded through bf16; unpicked columns and rows >= n_valid are 0."""
    rows, n = scores.shape
    lane = lax.broadcasted_iota(jnp.int32, (rows, n), 1)
    masked = float(jnp.finfo(jnp.float32).min)
    x = scores + bias
    x = jnp.where(x > ROUTER_NEG, x, ROUTER_NEG)
    wsum = jnp.zeros((rows, 1), jnp.float32)
    for _ in range(topk):
        m = jnp.max(x, axis=1, keepdims=True)
        idx = jnp.min(jnp.where(x == m, lane, n - 1), axis=1, keepdims=True)
        pick = lane == idx
        # Exactly one nonzero term: the unbiased score of this pick.
        wsum = wsum + jnp.sum(jnp.where(pick, scores, 0.0), axis=1, keepdims=True)
        x = jnp.where(pick, masked, x)
    chosen = x == masked  # unpicked values are >= ROUTER_NEG > masked
    denom = jnp.where(wsum < SUM_FLOOR, SUM_FLOOR, wsum)
    w = (jnp.where(chosen, scores, 0.0) / denom).astype(jnp.bfloat16)
    valid = lax.broadcasted_iota(jnp.int32, (rows, n), 0) < n_valid
    return jnp.where(jnp.logical_and(chosen, valid), w.astype(jnp.float32), 0.0)


def _route_fast(scores, bias, n_valid, *, topk):
    """_route with one cross-lane reduction per pick instead of three, ties
    included. Each column gets a key that is unique in its row and orders
    columns as _route picks them -- larger biased score first, the lower
    column on equal scores -- so a pick is the one column equal to the row's
    largest key and the picks come in _route's order (same wsum additions).

    The key is a positive normal f32 whose bits are KEY_BASE + (rank << lb) +
    (n - 1 - column), lb = bits of a column index: `rank` is the biased score's
    distance in f32 ordinals below the row maximum, inverted, over a window of
    2^(30 - lb) - 2 ordinals; a column beyond the window gets rank 0. Returns
    (weights, flag); the weights equal _route's bit for bit unless some valid
    row's topk-th pick lies beyond the window (flag ([1, 1] f32) = 1, the
    caller must use _route): its picks would need ordinals the key drops. With
    E = 256 the window is 2^22 ordinals (e.g. 4.0 below a row maximum in
    [8, 16), 0.25 in [0.5, 1)). NaN scores clamp to ROUTER_NEG as in _route."""
    rows, n = scores.shape
    lb = max(1, (n - 1).bit_length())
    window = (1 << (30 - lb)) - 1  # ranks 1 .. window - 1 in the window, 0 beyond
    x = scores + bias
    x = jnp.where(x > ROUTER_NEG, x, ROUTER_NEG)
    x = jnp.where(x == 0.0, 0.0, x)  # -0.0 == +0.0 in _route: one ordinal
    xm = jnp.max(x, axis=1, keepdims=True)

    def ordinal(v):  # monotone f32 -> i32, equal floats <-> equal ordinals
        b = lax.bitcast_convert_type(v, jnp.int32)
        return jnp.where(b < 0, b ^ 0x7FFFFFFF, b)

    d = ordinal(xm) - ordinal(x)  # >= 0; wraps negative beyond 2^31
    inside = jnp.logical_and(d >= 0, d < window - 1)
    rank = jnp.where(inside, (window - 1) - d, 0)
    lane = lax.broadcasted_iota(jnp.int32, (rows, n), 1)
    key = lax.bitcast_convert_type(
        KEY_BASE + jnp.left_shift(rank, lb) + ((n - 1) - lane), jnp.float32
    )
    wsum = jnp.zeros((rows, 1), jnp.float32)
    km = None
    for _ in range(topk):
        km = jnp.max(key, axis=1, keepdims=True)
        pick = key == km
        # Exactly one nonzero term: the unbiased score of this pick (_route's).
        wsum = wsum + jnp.sum(jnp.where(pick, scores, 0.0), axis=1, keepdims=True)
        key = jnp.where(pick, 0.0, key)  # below every key (all >= 2^-126)
    chosen = key == 0.0
    denom = jnp.where(wsum < SUM_FLOOR, SUM_FLOOR, wsum)
    w = (jnp.where(chosen, scores, 0.0) / denom).astype(jnp.bfloat16)
    valid = lax.broadcasted_iota(jnp.int32, (rows, n), 0) < n_valid
    # The last pick's rank is 0 iff it (and so some pick) lay beyond the window.
    assert km is not None  # topk >= 1
    last_bits = lax.bitcast_convert_type(km, jnp.int32)
    beyond = last_bits < KEY_BASE + (1 << lb)
    valid_row = lax.broadcasted_iota(jnp.int32, (rows, 1), 0) < n_valid
    bad = jnp.where(jnp.logical_and(valid_row, beyond), 1.0, 0.0)
    flag = jnp.max(bad, axis=0, keepdims=True)
    return jnp.where(jnp.logical_and(chosen, valid), w.astype(jnp.float32), 0.0), flag


def _compact_vector(wtab, e0, local):
    """The compaction on the vector units: ([1, W] f32, [1, 1] f32) = the local
    ids (0 <= id < local) of the experts any row of wtab picked, ascending, in
    lanes [0, count), and count; W = local rounded up to the lane count.

    A one-hot matmul moves the window [e0, e0 + local) of the hit row to lanes
    [0, local) (e0 is runtime data); expert e is the j-th active one when j
    experts below it are hit and it is hit. All sums are of 0/1 values or of
    one id, so f32 holds them exactly."""
    f32 = jnp.float32
    e_pad = wtab.shape[1]
    lanes = 128
    w = pl.cdiv(local, lanes) * lanes
    hit = jnp.any(wtab != 0, axis=0, keepdims=True).astype(f32)
    rows = lax.broadcasted_iota(jnp.int32, (e_pad, w), 0)
    cols = lax.broadcasted_iota(jnp.int32, (e_pad, w), 1)
    window = jnp.where(jnp.logical_and(rows == cols + e0, cols < local), 1.0, 0.0)
    loc = jnp.dot(
        jnp.broadcast_to(hit, (8, e_pad)), window, preferred_element_type=f32
    )[0:1]
    sub = lax.broadcasted_iota(jnp.int32, (w, w), 0)
    lane = lax.broadcasted_iota(jnp.int32, (w, w), 1)
    loc_b = jnp.broadcast_to(loc, (w, w))
    below = jnp.sum(jnp.where(lane < sub, loc_b, 0.0), axis=1, keepdims=True)
    own = jnp.sum(jnp.where(lane == sub, loc_b, 0.0), axis=1, keepdims=True)
    nth = jnp.logical_and(below == lane.astype(f32), own > 0)
    ids = jnp.sum(jnp.where(nth, sub.astype(f32), 0.0), axis=0, keepdims=True)
    return ids, jnp.sum(loc, axis=1, keepdims=True)


def _store_group_table(wtab, grp_ref):
    """gather_down's routing summary, on the vector units, into grp_ref
    ([slots + 1, W] int32): for every routing column c, the _GROUP-row groups g
    (rows g * _GROUP .. g * _GROUP + _GROUP - 1) holding a row whose weight
    for c is nonzero, ascending, in rows [0, count); the dummy group
    m / _GROUP in rows [count, slots); count in row slots. A row's weight is
    nonzero exactly where finish() gives it a nonzero coefficient (coeff ==
    wtab[row, c]; NaN counts as nonzero in both). All values are small
    integers, exact in f32."""
    m, w = wtab.shape
    groups, slots = m // _GROUP, grp_ref.shape[0] - 1
    f32 = jnp.float32
    picked = jnp.where(wtab != 0, 1.0, 0.0)
    count = jnp.zeros((1, w), f32)
    ids = [jnp.full((1, w), float(groups), f32) for _ in range(slots)]
    for g in range(groups):
        hit = jnp.max(picked[g * _GROUP : (g + 1) * _GROUP], axis=0, keepdims=True)
        # The j-th listed group of a column is at g >= j.
        for j in range(min(g + 1, slots)):
            ids[j] = jnp.where(jnp.logical_and(hit > 0, count == j), float(g), ids[j])
        count = count + hit
    for j in range(slots):
        grp_ref[j : j + 1, :] = ids[j].astype(jnp.int32)
    grp_ref[slots : slots + 1, :] = count.astype(jnp.int32)


def _unused(fn):
    """Decorator that leaves fn untraced (the schedule not selected)."""
    return fn


def _quantize_blocks(x, q_ref, scale_ref):
    """x [m, h] bf16 to FP8 in q_ref as gmm_v2 quantizes its LHS: per row per
    _Q_BLOCK columns, scale = block amax / FP8 max and its inverse (0 for an
    all-zero block) in bf16, x * inverse in bf16, no clip (as
    moe_dense_expert._quantize). Block k's scales go to scale_ref[k] as an
    [m, lanes] plane, so each read is one contiguous tile."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK]
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0, 1 / scale)
        q_ref[:, k : k + _Q_BLOCK] = (block * inv).astype(FP8)
        scale_ref[k // _Q_BLOCK] = jnp.broadcast_to(scale, (m, lanes))


def _shared_expert(xq_ref, xs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, out_ref):
    """This rank's slice of the shared expert into out_ref (f32), as
    xla_quantized_matmul twice on x already quantized by quantize_block
    (xq_ref, row scales xs): f32 dot, x scale then weight scale; the usual TP
    path's bf16 roundings between the projections; the down projection stays
    f32."""
    shared_inter = sw2_ref.shape[0]
    gu = jnp.dot(xq_ref[...], sw13_ref[...], preferred_element_type=jnp.float32)
    gu = (gu * xs * ss13_ref[...]).astype(jnp.bfloat16).astype(jnp.float32)
    gate, up = gu[:, :shared_inter], gu[:, shared_inter:]
    act = jax.nn.silu(gate).astype(jnp.bfloat16).astype(jnp.float32) * up
    act_q, act_scale = quantize_block(
        act.astype(jnp.bfloat16), axis=1, target_dtype=FP8
    )
    y = jnp.dot(act_q, sw2_ref[...], preferred_element_type=jnp.float32)
    out_ref[...] = (y * act_scale * ss2_ref[...]).astype(out_ref.dtype)


def _combine(routed_sum, shared_sum, routed_scale):
    """The usual TP path's combine, roundings included:
    bf16(bf16(shared) + bf16(bf16(routed) * scale)), f32 arithmetic between the
    roundings (routed_scale is exact in bf16)."""
    routed = routed_sum.astype(jnp.bfloat16).astype(jnp.float32)
    scaled = (routed * routed_scale).astype(jnp.bfloat16).astype(jnp.float32)
    shared = shared_sum.astype(jnp.bfloat16).astype(jnp.float32)
    return (shared + scaled).astype(jnp.bfloat16)


def _kernel(
    meta_ref,
    x_ref,
    scores_ref,
    bias_ref,
    w1_hbm,
    w2_hbm,
    s1_hbm,
    s2_hbm,
    sw13_hbm,
    ss13_hbm,
    sw2_hbm,
    ss2_hbm,
    out_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    sw13_ref,
    ss13_ref,
    sw2_ref,
    ss2_ref,
    sxq_ref,
    xq_ref,
    xs_ref,
    owner_ref,
    shared_ref,
    wtab_ref,
    hits_v_ref,
    hits_s_ref,
    active_ids_ref,
    ring_sem,
    shared_sem,
    hit_sem,
    *ar_scr,
    local_experts,
    n_chunks,
    topk,
    routed_scale,
    ar_spec,
    fast=False,
    half_n_chunk=False,
    gather_down=False,
    mxu_order=False,
):
    # gather_down's scratch comes first in *ar_scr: the gathered rows'
    # source, the group table (VMEM, SMEM) and its DMA semaphore; then
    # mxu_order's staged row scales (not with gather_down, which ignores it).
    interleave = mxu_order and not gather_down
    n_gd, n_mo = (4 if gather_down else 0), (1 if interleave else 0)
    gd_scr, mo_scr, ar_scr = (
        ar_scr[:n_gd],
        ar_scr[n_gd : n_gd + n_mo],
        ar_scr[n_gd + n_mo :],
    )
    all_reduce.prologue(ar_spec)
    m, h = x_ref.shape
    packed_fp4 = w1_hbm.dtype == jnp.uint8
    pack = 2 if packed_fp4 else 1
    i = w2_hbm.shape[1] * pack  # this rank's I
    ic = w2_ref.shape[1] * pack  # columns per ring item; i == ic * n_chunks
    s1_blocks = s1_hbm.shape[1]
    s2_blocks = s2_hbm.shape[1]
    chunks_per_s2_block = (i // s2_blocks) // ic
    nc = n_chunks
    nb = _NUM_BUFFERS
    n_valid = meta_ref[0]
    rank = meta_ref[1]
    # First global expert this rank holds (0 under plain TP).
    e0 = meta_ref[2]
    from jax._src import config as _jax_config

    interp_cfg = getattr(_jax_config, "pallas_tpu_interpret_mode_context_manager", None)
    interpret = packed_fp4 and interp_cfg is not None and interp_cfg.value is not None
    w1_f4_ref = (
        w1_ref.bitcast(jnp.float4_e2m1fn) if packed_fp4 and not interpret else None
    )
    w2_f4_ref = (
        w2_ref.bitcast(jnp.float4_e2m1fn) if packed_fp4 and not interpret else None
    )

    # The shared slice does not depend on routing: load it first.
    shared_copies = (
        pltpu.make_async_copy(sw13_hbm, sw13_ref, shared_sem.at[0]),
        pltpu.make_async_copy(ss13_hbm, ss13_ref, shared_sem.at[1]),
        pltpu.make_async_copy(sw2_hbm, sw2_ref, shared_sem.at[2]),
        pltpu.make_async_copy(ss2_hbm, ss2_ref, shared_sem.at[3]),
    )
    for copy in shared_copies:
        copy.start()

    def store_hits():
        hit = jnp.any(wtab_ref[...] != 0, axis=0, keepdims=True)
        hits_v_ref[0:1, :] = jnp.where(hit, 1, 0).astype(jnp.int32)

    def copy_hits():
        hit_copy = pltpu.make_async_copy(hits_v_ref, hits_s_ref, hit_sem.at[0])
        hit_copy.start()
        hit_copy.wait()

    def store_active():
        # Rows 2 and 3 of the hit table: the active local experts, ascending,
        # and their count (the vector compaction replaces the scalar one).
        ids, n_active = _compact_vector(wtab_ref[...], e0, local_experts)
        hits_v_ref[2:3, 0 : ids.shape[1]] = ids.astype(jnp.int32)
        hits_v_ref[3:4, :] = jnp.broadcast_to(
            n_active, (1, hits_v_ref.shape[1])
        ).astype(jnp.int32)

    if fast:
        # Row 1 of the hit table carries _route_fast's flag to the scalar core.
        wtab, flag = _route_fast(scores_ref[...], bias_ref[...], n_valid, topk=topk)
        wtab_ref[...] = wtab
        store_active()
        hits_v_ref[1:2, :] = jnp.broadcast_to(flag, (1, hits_v_ref.shape[1])).astype(
            jnp.int32
        )
        copy_hits()

        @pl.when(hits_s_ref[1, 0] != 0)
        def _exact_routing():
            wtab_ref[...] = _route(scores_ref[...], bias_ref[...], n_valid, topk=topk)
            store_active()
            copy_hits()

    else:
        wtab_ref[...] = _route(scores_ref[...], bias_ref[...], n_valid, topk=topk)
        store_hits()
        copy_hits()

    if gather_down:
        # From the final routing table; on its way to SMEM while the shared
        # expert and the x quantization run.
        mid_ref, grp_v_ref, grp_s_ref, grp_sem = gd_scr
        slots = grp_v_ref.shape[0] - 1
        _store_group_table(wtab_ref[...], grp_v_ref)
        grp_copy = pltpu.make_async_copy(grp_v_ref, grp_s_ref, grp_sem.at[0])
        grp_copy.start()

    def active(j):
        """Local id of the j-th active expert."""
        return hits_s_ref[2, j] if fast else active_ids_ref[j]

    def transfers(step):
        if nc > 1:
            return chunk_transfers(step)
        # Active expert `step`'s weights and scales into ring slot step % nb.
        e, slot = active(step), step % nb
        s1_src = s1_hbm.at[e] if s1_blocks > 1 else s1_hbm.at[e, 0]
        return [
            pltpu.make_async_copy(w1_hbm.at[e], w1_ref.at[slot], ring_sem.at[slot, 0]),
            pltpu.make_async_copy(w2_hbm.at[e], w2_ref.at[slot], ring_sem.at[slot, 1]),
            pltpu.make_async_copy(s1_src, s1_ref.at[slot], ring_sem.at[slot, 2]),
            pltpu.make_async_copy(
                s2_hbm.at[e, 0], s2_ref.at[slot], ring_sem.at[slot, 3]
            ),
        ]

    def chunk_transfers(step):
        # Ring item `step` is chunk step % nc of active expert step // nc:
        # w13's gate and up column chunks side by side, the matching w2 rows,
        # their scales, and the expert's w2 scale.
        e = active(lax.div(step, nc))
        c_idx = lax.rem(step, nc)
        c0 = pl.multiple_of(c_idx * ic, ic)
        c0_w2 = pl.multiple_of(c_idx * (ic // pack), ic // pack)
        b2 = 0 if s2_blocks == 1 else lax.div(c_idx, chunks_per_s2_block)
        slot = step % nb
        sem = ring_sem.at[slot]
        lo, hi = pl.ds(0, ic), pl.ds(ic, ic)
        gate, up = pl.ds(c0, ic), pl.ds(i + c0, ic)
        gate_w2 = pl.ds(c0_w2, ic // pack)
        if s1_blocks > 1:
            s1_copies = [
                pltpu.make_async_copy(
                    s1_hbm.at[e, :, :, gate], s1_ref.at[slot, :, :, lo], sem.at[3]
                ),
                pltpu.make_async_copy(
                    s1_hbm.at[e, :, :, up], s1_ref.at[slot, :, :, hi], sem.at[4]
                ),
            ]
        else:
            s1_copies = [
                pltpu.make_async_copy(
                    s1_hbm.at[e, 0, :, gate], s1_ref.at[slot, :, lo], sem.at[3]
                ),
                pltpu.make_async_copy(
                    s1_hbm.at[e, 0, :, up], s1_ref.at[slot, :, hi], sem.at[4]
                ),
            ]
        return [
            pltpu.make_async_copy(
                w1_hbm.at[e, :, gate], w1_ref.at[slot, :, lo], sem.at[0]
            ),
            pltpu.make_async_copy(
                w1_hbm.at[e, :, up], w1_ref.at[slot, :, hi], sem.at[1]
            ),
            pltpu.make_async_copy(w2_hbm.at[e, gate_w2], w2_ref.at[slot], sem.at[2]),
            *s1_copies,
            pltpu.make_async_copy(s2_hbm.at[e, b2], s2_ref.at[slot], sem.at[5]),
        ]

    def compact(e, count):
        # Appends expert e to active_ids_ref if any row picked it. The store
        # is unconditional, so the loop body has no branch: count <= e, a
        # later hit overwrites the entry, and no read touches one >= count.
        # Local expert e is global column e0 + e.
        hit = hits_s_ref[0, e0 + e] != 0
        active_ids_ref[count] = e
        return count + hit.astype(jnp.int32)

    if fast:
        # The vector compaction's count, row 3 of the hit table.
        count = hits_s_ref[3, 0]
    else:
        count = lax.fori_loop(0, local_experts, compact, jnp.int32(0))
    # Ring items, nc per active expert.
    items = count * nc

    if fast:
        # One loop starts the first nb ring items, with no DMA under a
        # pl.when.

        def prime_fast(item, carry):
            for copy in transfers(item):
                copy.start()
            return carry

        lax.fori_loop(0, jnp.minimum(items, nb), prime_fast, 0)
    else:

        def prime(step):
            @pl.when(step < items)
            def start():
                for copy in transfers(step):
                    copy.start()

        # The first nb ring items start their weight copies.
        for s in range(nb):
            prime(jnp.int32(s))

    # The shared expert's copies started at entry. Waiting for them here,
    # before the zeroing and the x quantization, leaves no DMA wait between
    # those steps and the shared expert's matmuls.
    for copy in shared_copies:
        copy.wait()

    # Zeroing and x quantization follow the compaction, so the first weight
    # copies are already in flight while they run. x is quantized twice on
    # purpose, each copy as its matmuls quantize it with this kernel off: per
    # row for the shared expert (xla_quantized_matmul), per _Q_BLOCK columns
    # for the routed experts (gmm_v2).
    owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
    sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
    sxq_ref[...] = sxq
    _shared_expert(sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref)
    _quantize_blocks(x_ref[...], xq_ref, xs_ref)
    if gather_down:
        # The dummy group's rows: the padding of every gathered batch.
        mid_ref[pl.ds(m, _GROUP), :] = jnp.zeros((_GROUP, ic), jnp.float32)
        grp_copy.wait()

    expert_columns = lax.broadcasted_iota(jnp.int32, wtab_ref.shape, 1)
    lanes = xs_ref.shape[-1]
    n_chunk = _n_chunk(m, half_n_chunk)

    def w1_block(slot, k):
        if not packed_fp4:
            return w1_ref[slot, k : k + _Q_BLOCK, :]
        if interpret:
            u = w1_ref[slot, k // 2 : (k + _Q_BLOCK) // 2, :]
            f4 = lax.bitcast_convert_type(u, jnp.float4_e2m1fn)
            return jnp.swapaxes(f4, -1, -2).reshape(_Q_BLOCK, 2 * ic).astype(FP8)
        assert w1_f4_ref is not None
        return w1_f4_ref[slot, k : k + _Q_BLOCK, :].astype(FP8)

    def w2_chunk(slot, n, width):
        if not packed_fp4:
            return w2_ref[slot, :, n : n + width]
        if interpret:
            u = w2_ref[slot, :, n : n + width]
            f4 = lax.bitcast_convert_type(u, jnp.float4_e2m1fn)
            return jnp.swapaxes(f4, -1, -2).reshape(ic, width).astype(FP8)
        assert w2_f4_ref is not None
        return w2_f4_ref[slot, :, n : n + width].astype(FP8)

    def gate_up_block(slot, k, w_scale, acc):
        """gate_up's block k: acc plus the bf16 partial product of x's
        columns [k, k + _Q_BLOCK) and the same rows of w1, times the x
        block's scales and then the weight scales."""
        part = jnp.matmul(
            xq_ref[:, k : k + _Q_BLOCK],
            w1_block(slot, k),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        part *= jnp.concatenate([xs_ref[k // _Q_BLOCK]] * (2 * ic // lanes), axis=1)
        ws = (
            s1_ref[slot, k // _Q_BLOCK].astype(jnp.bfloat16)
            if s1_blocks > 1
            else w_scale
        )
        part *= ws
        acc += part
        return acc

    def gate_up(slot):
        # gmm_v2's quantized matmul: one partial product per _Q_BLOCK rows of
        # w1, rounded to bf16, times its x block's scales and then the weight
        # scales in bf16, summed in bf16 (moe_dense_expert's pattern).
        w_scale = None if s1_blocks > 1 else s1_ref[slot].astype(jnp.bfloat16)
        acc = jnp.zeros((m, 2 * ic), jnp.bfloat16)
        for k in range(0, h, _Q_BLOCK):
            acc = gate_up_block(slot, k, w_scale, acc)
        return acc

    def expert_mid(step, acc1):
        """Item step's local expert e and its second-matmul input (f32)."""
        e = active(lax.div(step, nc)) if nc > 1 else active(step)
        # Each row's routing weight for expert e (global column e0 + e of the
        # routing table, 0 for rows that did not pick it).
        coeff = jnp.sum(
            jnp.where(expert_columns == e0 + e, wtab_ref[...], 0.0),
            axis=1,
            keepdims=True,
        )
        # gmm_v2's fused SiLU, on the bf16 gate_up result.
        act = jax.nn.silu(acc1[:, :ic]) * acc1[:, ic:]
        # Mask, not multiply: a padded row with non-finite hidden would give
        # NaN * 0 = NaN. Rows this expert does not own contribute exactly 0.
        mid = jnp.where(coeff != 0, act.astype(jnp.float32) * coeff, 0.0)
        return e, mid

    def row_scale(mid):
        """The second matmul's per-row scales and FP8 LHS."""
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        return ms, mq

    def down_chunk(slot, n, mq, ms):
        """The second matmul's output columns [n, n + n_chunk), accumulated
        into owner_ref in f32 (ms: the row scales, [m, 1] or broadcast)."""
        acc2 = jnp.matmul(
            mq,
            w2_chunk(slot, n, n_chunk),
            preferred_element_type=jnp.float32,
        )
        owner_ref[:, n : n + n_chunk] += acc2 * s2_ref[slot, :, n : n + n_chunk] * ms

    def finish(step, slot, acc1):
        e, mid = expert_mid(step, acc1)
        if gather_down:
            down_gathered(slot, e, mid)
            return
        ms, mq = row_scale(mid)
        for n in range(0, h, n_chunk):
            down_chunk(slot, n, mq, ms)

    def finish_and_gate_up(step, slot, acc1, slot_next):
        """finish(step, slot, acc1) and gate_up(slot_next), their matmuls
        interleaved in program order (mxu_order): gate_up block k, then the
        second-matmul chunks over columns [k, k + _Q_BLOCK) of h. Every value
        gets the ops it gets from the two calls, in the same order; the row
        scales go to VMEM lane-broadcast and are read back for each chunk."""
        assert _Q_BLOCK % n_chunk == 0 and n_chunk % lanes == 0
        (ms_ref,) = mo_scr
        _, mid = expert_mid(step, acc1)
        ms, mq = row_scale(mid)
        ms_ref[...] = jnp.broadcast_to(ms, ms_ref.shape)
        w_scale = None if s1_blocks > 1 else s1_ref[slot_next].astype(jnp.bfloat16)
        acc = jnp.zeros((m, 2 * ic), jnp.bfloat16)
        for k in range(0, h, _Q_BLOCK):
            acc = gate_up_block(slot_next, k, w_scale, acc)
            for n in range(k, k + _Q_BLOCK, n_chunk):
                staged = jnp.concatenate([ms_ref[...]] * (n_chunk // lanes), axis=1)
                down_chunk(slot, n, mq, staged)
        return acc

    def down_gathered(slot, e, mid):
        """finish()'s second matmul and accumulation on the groups listed for
        local expert e (gather_down), _GATHER groups per batch. Each gathered
        row gets finish()'s ops in the same order (row scale, FP8 rounding,
        K-dot, (acc2 * s2) * ms, one f32 add into owner_ref); rows of listed
        groups that did not pick e add +-0 as they do in finish()."""
        mid_ref[pl.ds(0, m), :] = mid
        col = e0 + e
        count = grp_s_ref[slots, col]
        gn = _GATHER_N_CHUNK

        def batch(b):
            groups = [grp_s_ref[b * _GATHER + j, col] for j in range(_GATHER)]
            rows = [pl.ds(pl.multiple_of(g * _GROUP, _GROUP), _GROUP) for g in groups]
            mid_b = jnp.concatenate([mid_ref[r, :] for r in rows], axis=0)
            ms = jnp.max(jnp.abs(mid_b), axis=1, keepdims=True) / FP8_MAX
            mq = (mid_b * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
            for n in range(0, h, gn):
                acc2 = jnp.matmul(
                    mq,
                    w2_chunk(slot, n, gn),
                    preferred_element_type=jnp.float32,
                )
                for j, r in enumerate(rows):
                    part = slice(j * _GROUP, (j + 1) * _GROUP)
                    owner_ref[r, pl.ds(n, gn)] += (
                        acc2[part] * s2_ref[slot, :, n : n + gn] * ms[part]
                    )

        # An active expert has a routed row, so its first batch is never
        # empty: straight-line, beside the next item's gate_up.
        batch(0)

        def more(b, carry):
            batch(b)
            return carry

        lax.fori_loop(1, lax.div(count + _GATHER - 1, _GATHER), more, 0)

    def ring_step(step, acc1, refill):
        """Wait for item step + 1, issue its gate_up, finish item step, and
        (refill) start item step + nb into the slot item step leaves."""
        nxt = step + 1
        for copy in transfers(nxt):
            copy.wait()
        if interleave:
            acc1_next = finish_and_gate_up(step, step % nb, acc1, nxt % nb)
        else:
            acc1_next = gate_up(nxt % nb)
            finish(step, step % nb, acc1)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return acc1_next

    # Only one schedule is traced: the other function is defined, not called.
    @(pl.when(items > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        # Steps [0, items - nb) refill; the rest only drain; the last item is
        # finished outside the loops (no gate_up past it).
        n_refill = jnp.maximum(items - nb, 0)
        acc1 = lax.fori_loop(
            0, n_refill, lambda s, a: ring_step(s, a, True), gate_up(0)
        )
        acc1 = lax.fori_loop(
            n_refill, items - 1, lambda s, a: ring_step(s, a, False), acc1
        )
        finish(items - 1, (items - 1) % nb, acc1)

    @(_unused if fast else pl.when(items > 0))
    def run_experts():
        # The prime loop after the compaction started the first nb experts'
        # copies.
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def expert_body(step, acc1):
            nxt = step + 1

            @pl.when(nxt < items)
            def wait_next():
                for copy in transfers(nxt):
                    copy.wait()

            # Issued before this expert's elementwise chain so the MXU and VPU
            # overlap. On the last step it reads a stale slot; the result is
            # dropped.
            if interleave:
                acc1_next = finish_and_gate_up(step, step % nb, acc1, nxt % nb)
            else:
                acc1_next = gate_up(nxt % nb)
                finish(step, step % nb, acc1)

            # This expert's slot is free once its second matmul has read it.
            @pl.when(step + nb < items)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        lax.fori_loop(0, items, expert_body, gate_up(0))

    # Outside pl.when(count > 0): every rank must take part in the exchange
    # (its peers wait for its chunks), consume the barrier signals sent at
    # entry and write out_ref.
    all_reduce.epilogue(
        ar_spec,
        rank,
        n_valid,
        _combine(
            owner_ref[pl.ds(0, m), :] if gather_down else owner_ref[...],
            shared_ref[...],
            routed_scale,
        ),
        out_ref,
        ar_scr,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "routed_scale",
        "topk",
        "n_ranks",
        "fast",
        "hbm_operands",
        "ag_pairs",
        "exchange_pieces",
        "rs_pairs",
        "ar_wire",
        "ar_fast_pairs",
        "ar_hop_xor",
        "ar_fp_pieces",
        "ar_flat_opt",
        "ar_small_fold",
        "half_n_chunk",
        "gather_down",
        "mxu_order",
    ),
)
def moe_tp_decode(
    x,
    scores,
    bias,
    n_valid,
    rank,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    experts_start=0,
    *,
    routed_scale: float,
    topk: int,
    n_ranks: int,
    fast: bool = False,
    hbm_operands: bool = False,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    rs_pairs: int = 0,
    ar_wire: str = "bf16",
    ar_fast_pairs: bool = False,
    ar_hop_xor: int = 0,
    ar_fp_pieces: int = 1,
    ar_flat_opt: bool = False,
    ar_small_fold: str = "",
    half_n_chunk: bool = False,
    gather_down: bool = False,
    mxu_order: bool = False,
):
    """The layer's bf16 [N, D] output, summed over the n_ranks TP ranks.

    Args:
      x: [N, D] bf16 hidden states (the same on every rank).
      scores: [N, E] f32 router scores (sigmoid of the logits).
      bias: [E] f32 e_score_correction_bias.
      n_valid: int32 scalar, rows [0, n_valid) are real tokens; the same on
        every rank.
      rank: int32 scalar, this device's index in the 1-D mesh of n_ranks.
      w13, w2: [El, D, 2I] / [El, I, D] fp8, this rank's columns of routed
        experts [experts_start, experts_start + El) ([gate | up] for w13);
        El == E under plain TP.
      s13, s2: [El, 1, 1, 2I] / [El, 1, 1, D] f32 per-output-channel scales.
      shared_w13, shared_w2: [D, 2Fs] / [Fs, D] fp8, this rank's slice of the
        shared expert; shared_s13, shared_s2: [2Fs] / [D] f32 scales.
      experts_start: int32 scalar, the global id of this rank's first expert
        (runtime data, so every rank compiles the same program).
      routed_scale: routed_scaling_factor, exact in bf16.
      topk: experts per token.
      n_ranks: TP ranks.
      fast: the fast schedule (module docstring); the same output bits.
      hbm_operands: constrain the 8 weight operands to HBM
        (``pltpu.with_memory_space_constraint``). The in_specs only type the
        kernel refs; without the constraint XLA may stage a whole weight into
        VMEM with a copy-start/-done before the call (exposed in the MTP
        drafter's one-layer program), though the kernel DMAs the rows it uses
        itself. Same bytes read, same output bits.
      ag_pairs: the all-reduce's trim and full paths that exchange at least
        this many rows all-gather by chip pairs (0: none); needs mesh
        indices 2i and 2i + 1 on one chip (all_reduce.check_chip_pairs).
        Same output bits.
      exchange_pieces: the all-reduce's trim and full paths that exchange at
        least this many rows exchange by lane-group piece, overlapping the
        reduce-scatter and the all-gather (0: none). Same output bits.
      rs_pairs: the all-reduce's trim and full paths that exchange at least
        this many rows reduce-scatter by chip pairs in two stages (0: none);
        needs mesh indices 2i and 2i + 1 on one chip.
      ar_wire: wire encoding for stage-2 inter-chip reduce-scatter
        (``"bf16"``, ``"int16"``, or ``"int8"``); ignored when ``rs_pairs == 0``.
      half_n_chunk: above 64 rows, second-matmul output chunks of
        _N_CHUNK // 2 columns (TPU_MOE_TP_DECODE_HALF_N_CHUNK). Same output
        bits.
      gather_down: the second matmul and its accumulation on the 8-row groups
        that hold a row routed to the expert only
        (TPU_MOE_TP_DECODE_GATHER_DOWN). Same output bits for finite weights
        and scales.
      mxu_order: each ring step interleaves the next expert's gate_up blocks
        with the current expert's second-matmul chunks in program order
        (TPU_MOE_TP_DECODE_MXU_ORDER; module docstring). Same output bits;
        no effect with gather_down.

    Returns:
      bf16(sum over ranks of each rank's shared + routed_scale * routed),
      the same on every rank, rows >= n_valid exactly +0.

    Callers check can_use_moe_tp_decode first, call this under shard_map
    over the 1-D mesh (one call per rank), and run the all-reduce self-test
    once at start-up: a wrong rank hangs the kernel.
    """
    if not exact_in_bf16(routed_scale):
        raise ValueError(f"routed_scale {routed_scale!r} is not exact in bf16")
    m, h = x.shape
    packed_fp4 = w13.dtype == jnp.uint8
    pack = 2 if packed_fp4 else 1
    w_dtype = jnp.uint8 if packed_fp4 else FP8
    experts, i_packed, _ = w2.shape
    i = i_packed * pack
    s1_blocks = s13.shape[1]
    num_experts = scores.shape[1]
    shared_inter = shared_w2.shape[0]
    info = pltpu.get_tpu_info()
    ar_spec = all_reduce.make_spec(
        n_ranks,
        m,
        h,
        ag_pairs,
        exchange_pieces,
        rs_pairs,
        ar_wire,
        fast_pairs=ar_fast_pairs,
        hop_xor=ar_hop_xor,
        fp_pieces=ar_fp_pieces,
        flat_opt=ar_flat_opt,
        small_fold=ar_small_fold,
    )
    ic = _i_chunk(i)
    plan = _vmem_plan(
        m,
        h,
        ic,
        num_experts,
        shared_inter,
        info,
        ar_spec,
        gather_down,
        mxu_order,
        packed_fp4,
        s1_blocks,
    )
    if plan is None:
        raise ValueError("moe_tp_decode does not fit VMEM; check can_use_moe_tp_decode")
    _, limit = plan
    nb = _NUM_BUFFERS
    # Lane-dense routing table. Padded experts never win: their biased score
    # is -inf, clamped to ROUTER_NEG, and every real column has a lower index.
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    scores = scores.astype(jnp.float32)
    bias = bias.astype(jnp.float32)
    if e_pad != num_experts:
        scores = jnp.pad(scores, ((0, 0), (0, e_pad - num_experts)))
        bias = jnp.pad(bias, (0, e_pad - num_experts), constant_values=-jnp.inf)
    split = _split_meta()
    if split:
        # UPDATE (TPU_MOE_TP_DECODE_SPLIT_META): three [1] scalar operands, as
        # small_all_reduce_valid_rows passes n_valid and rank, instead of one
        # stacked int32[3] that XLA materializes with its own fusion per call.
        metas = tuple(
            jnp.asarray(v, jnp.int32).reshape(1) for v in (n_valid, rank, experts_start)
        )
    else:
        metas = (
            jnp.stack(
                [
                    jnp.asarray(n_valid, jnp.int32).reshape(()),
                    jnp.asarray(rank, jnp.int32).reshape(()),
                    jnp.asarray(experts_start, jnp.int32).reshape(()),
                ]
            ),
        )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    weights = (
        w13,
        w2,
        s13,
        s2,
        shared_w13,
        shared_s13.reshape(1, 2 * shared_inter),
        shared_w2,
        shared_s2.reshape(1, h),
    )
    if hbm_operands:
        weights = tuple(
            pltpu.with_memory_space_constraint(w, pltpu.HBM) for w in weights
        )
    s1_scr_shape = (nb, s1_blocks, 1, 2 * ic) if s1_blocks > 1 else (nb, 1, 2 * ic)
    return pl.pallas_call(
        functools.partial(
            _split_entry if split else _kernel,
            local_experts=experts,
            n_chunks=i // ic,
            topk=topk,
            routed_scale=float(routed_scale),
            ar_spec=ar_spec,
            fast=fast,
            half_n_chunk=half_n_chunk,
            gather_down=gather_down,
            mxu_order=mxu_order,
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(metas),
            in_specs=[vmem, vmem, vmem, *[hbm] * 8],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((nb, h // pack, 2 * ic), w_dtype),
                pltpu.VMEM((nb, ic // pack, h), w_dtype),
                pltpu.VMEM(s1_scr_shape, jnp.float32),
                pltpu.VMEM((nb, 1, h), jnp.float32),
                pltpu.VMEM((h, 2 * shared_inter), FP8),
                pltpu.VMEM((1, 2 * shared_inter), jnp.float32),
                pltpu.VMEM((shared_inter, h), FP8),
                pltpu.VMEM((1, h), jnp.float32),
                pltpu.VMEM((m, h), FP8),
                pltpu.VMEM((m, h), FP8),
                pltpu.VMEM((h // _Q_BLOCK, m, info.num_lanes), jnp.bfloat16),
                pltpu.VMEM((m + _GROUP if gather_down else m, h), jnp.float32),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.VMEM((m, e_pad), jnp.float32),
                pltpu.VMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((experts,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4 if i == ic else 6)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.DMA((1,)),
                *(
                    [
                        pltpu.VMEM((m + _GROUP, ic), jnp.float32),
                        pltpu.VMEM((_group_slots(m) + 1, e_pad), jnp.int32),
                        pltpu.SMEM((_group_slots(m) + 1, e_pad), jnp.int32),
                        pltpu.SemaphoreType.DMA((1,)),
                    ]
                    if gather_down
                    else []
                ),
                *(
                    [pltpu.VMEM((m, info.num_lanes), jnp.float32)]
                    if mxu_order and not gather_down
                    else []
                ),
                *all_reduce.scratch_shapes(ar_spec),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=limit, collective_id=all_reduce.COLLECTIVE_ID
        ),
        name=kernel_name(
            experts,
            m,
            h,
            i,
            shared_inter,
            n_ranks,
            num_experts,
            fast,
            ar_spec.pair_rows,
            ar_spec.piece_rows,
            half_n_chunk,
            gather_down,
            mxu_order,
            packed_fp4,
            ar_spec.rs_pair_rows,
            ar_spec.wire,
            ar_spec.fast_pairs,
            ar_spec.hop_xor,
            ar_spec.fp_pieces,
            ar_spec.flat_opt,
            ar_spec.small_fold,
        ),
    )(
        *metas,
        x,
        scores,
        bias.reshape(1, e_pad),
        *weights,
    )
