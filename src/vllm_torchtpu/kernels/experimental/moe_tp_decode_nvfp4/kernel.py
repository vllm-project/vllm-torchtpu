# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 W4A8 decode MoE layer of one TP or EPxTP rank in one pallas_call.

Follows the single-program structure of ``moe_tp_decode.kernel`` (reusing its
in-kernel ``all_reduce``, ``_route`` / ``_route_fast``, ``_compact_vector``,
online-FP8 ``_shared_expert`` and ``_combine``) while replacing the routed
expert weight ring with grouped whole-expert FP4 slots:

  1. Routed ``w13 [El, H, 2I]`` and ``w2 [El, I, H]`` (``float4_e2m1fn``) are
     viewed in HBM as ``uint32 [El, H // 8, 2I]`` and ``uint32 [El, I // 8, H]``
     (8 K-rows per 32-bit word) and streamed whole into a 4-slot VMEM ring.
  2. Each ring slot groups ``g = group_size(I, El)`` active local experts side
     by side along ``N`` (``g = 2`` at TP8 ``I = 256``, ``g = 1`` at EP2xTP4
     ``I = 512``, capping ``g * 2I <= 1024``), so each 512-row ``w13``
     K-block widens ``fp4 -> fp8`` in VMEM and executes one wide ``[M, 512] x
     [512, g * 2I]`` FP8 MXU dot, scaled in ``f32`` by the ``x`` and ``w13``
     block scales and summed in ``f32``. Tail lanes when ``active_count % g != 0``
     clamp their HBM source index to ``active[0]`` and mask their routing
     coefficient to ``0.0``.
  3. Each expert in the group runs ``silu(gate) * up`` in ``f32``, masks rows
     where ``coeff == 0`` (preventing non-finite padded rows from propagating
     NaNs), dynamically quantizes per row to ``FP8``, and accumulates its
     block-scaled ``w2`` down projection (``fp4 -> fp8`` widen per ``bk2``
     K-block) into ``owner_ref [M, H] f32``.

The all-reduce takes the chip-pair and piece settings of ``moe_tp_decode``
(``ag_pairs``, ``exchange_pieces``): the same output bits, and the kernel name
gains ``-pairs_<rows>`` / ``-pieces_<rows>``. ``rs_pairs`` reduce-scatters by
chip pairs as well (``all_reduce._exchange_rs_pairs``; one more bf16 rounding
of each chip's sum), and the kernel name gains ``-rspairs_<rows>``.
``ar_flat_opt`` sums the flat exchange in place
(``all_reduce._exchange_in_place``) and ``ar_hop_xor`` orders the copies by chip
distance; names gain ``-flo`` / ``-hop<xor>``. ``ar_small_fold`` adds the
all-reduce's in-place third and half fold paths (``-sfold``); ``ar_fp_pieces``
pipelines its chip-paired paths in column pieces (``-p<n>``; the compact
schedule stages its combine by piece for it).

Compact schedule (``compact``; one expert per ring slot): with top-8 of 256
experts a local expert holds about ``M / 32`` routed rows, so the dense
schedule spends most MXU work on rows whose coefficient is 0. After routing,
the kernel lists the rows routed to every local expert, ascending, in a
slot table (``_store_slot_table``, up to ``_COMPACT_ROWS`` per expert), which
travels to SMEM while the shared expert runs. Each ring item gathers its
expert's rows of ``x`` (the FP8 values kept as exact ``f32``), of their block
scales and of the routing table into a ``_COMPACT_ROWS``-row slab, runs the
dense chain on the slab and adds each result row into its ``owner_ref`` row.
The first ``_COMPACT_FIXED_ROWS`` slab rows move by straight-line code inside
the pipelined block (an absent row reads the zero dummy group past row ``M``
and adds into a dummy owner row), the rest by short loops. An expert routed
more rows than the slab holds runs the dense gate_up and finish over all rows
instead. Every routed row gets the dense schedule's ops in the same order and
each ``owner_ref`` element the same additions in the same expert order, so the
output bits are the same for finite routed weights and scales. The combine is
staged into the output one column block at a time for
``all_reduce.epilogue_staged``, so no ``[M, H]`` temporary is live; on a
chip-paired path one column chunk at a time, right before the all-reduce
first reads it, so the combine overlaps the copies. Kernel names gain
``-cp``.

Optimized schedule (``opt``; names gain ``-opt``), the same arithmetic in fewer
bundles: the routing table holds the local experts' columns only (moved by
selects instead of a window matmul when the first local expert is a multiple of
the table width); routing's fast path sums the picked scores in one reduction
after the picks (the renormalized weights can differ in the last bit from the
pick-order sum); the ring is primed right after routing; x is quantized once
for the routed experts (block scales lane-packed) and the shared expert, and
the shared expert's weights are waited for only after that; accumulators start
from their first term; and the dense schedule stages its combine for the
chip-paired all-reduce chunk by chunk, as the compact one does without pieces.
The compact schedule also gathers each slot's routing weight into the slot
table, packs x's FP8 values two to a uint32, and skips its slab tail loops when
the straight-line rows hold every routed row.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import (
    FP8,
    FP8_MAX,
    KEY_BASE,
    PAIR,
    ROUTER_NEG,
    SUM_FLOOR,
    _combine,
    _compact_vector,
    _Meta,
    _route,
    _route_fast,
    _shared_expert,
    _unused,
    exact_in_bf16,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

FP4 = jnp.float4_e2m1fn
ROW_BUCKETS = (16, 32, 48, 64, 80, 96)
# compact: rows per group (one f32 sublane tile), and the zero dummy group past
# row m.
_GROUP = 8
_PACK4 = 8
_Q_BLOCK = 512
_H_ALIGN = 512
_W2_N_CHUNK = 2048
_GROUP_COLS = 1024
_MAX_GROUP = 4
_NUM_BUFFERS = 4
VMEM_HEADROOM = 1.25
VMEM_FRACTION = 0.875
# compact: slab rows and slot-table rows per expert; an expert routed more rows
# takes the dense pass instead.
_COMPACT_ROWS = 16
# compact: slab rows gathered and scattered by straight-line code, about twice
# the mean rows routed to one expert at decode (m * topk / E = m / 32 for top-8
# of 256).
_COMPACT_FIXED_ROWS = 8
# compact: VMEM the plan reserves for Mosaic's internal temporaries (routing,
# quantization, shared expert, slot table, slab chains) besides a quarter of
# the bytes outside the ring.
_COMPACT_TEMP_MIN = 4 << 20


def group_size(i: int, local_experts: int) -> int:
    """Experts grouped per gate/up dot slot (2 at I=256, 1 at I>=512)."""
    return min(_MAX_GROUP, local_experts, max(1, _GROUP_COLS // (2 * i)))


def _compact_table_width(local_experts: int, lanes: int) -> int:
    """compact: slot-table lanes (one per local expert, lane-padded)."""
    return pl.cdiv(local_experts, lanes) * lanes


def _split_entry(n_valid_ref, rank_ref, e0_ref, *refs, **kwargs):
    return _kernel(_Meta((n_valid_ref, rank_ref, e0_ref)), *refs, **kwargs)


def _vmem_plan(
    m,
    h,
    i,
    b13,
    b2,
    group,
    num_experts,
    shared_inter,
    info,
    spec,
    compact: bool = False,
    local_experts: int = 0,
    opt: bool = False,
):
    """(need_bytes, vmem_limit_bytes), or None if limit exceeds budget."""
    if compact:
        return _vmem_plan_compact(
            m, h, i, b13, b2, num_experts, shared_inter, info, spec, local_experts, opt
        )
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    lanes = info.num_lanes
    e_pad = pl.cdiv(num_experts, lanes) * lanes
    wtab_w = _compact_table_width(local_experts, lanes) if opt else e_pad
    f32, bf16, u32 = jnp.float32, jnp.bfloat16, jnp.uint32
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + 2 * t((m, h), FP8)  # sxq (per row), xq (per 512-col block)
        + (t((m, lanes), f32) if opt else t((h // _Q_BLOCK, m, lanes), f32))  # xs
        + 2 * t((m, h), f32)  # owner, shared
        + t((m, wtab_w), f32)  # wtab
        + t((4, e_pad), jnp.int32)  # hits_v
    )
    slot = (
        t((h // _PACK4, group * 2 * i), u32)
        + t((group, i // _PACK4, h), u32)
        + t((b13, 1, group * 2 * i), f32)
        + t((group, b2, 1, h), f32)
    )
    staged = opt and spec.rs_pair_rows
    ar = (all_reduce.staged_vmem_bytes if staged else all_reduce.vmem_bytes)(spec, info)
    need = fixed + _NUM_BUFFERS * slot + ar
    limit = int(need * VMEM_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def _vmem_plan_compact(
    m, h, i, b13, b2, num_experts, shared_inter, info, spec, local_experts, opt
):
    """_vmem_plan of the compact schedule: x's FP8 values as f32, its block
    scales (lane k: block k) and the routing table, each with the zero dummy
    group; owner_ref with the dummy scatter rows; the slot table and the four
    slabs (opt: x's values 2 per uint32, local routing columns, the slot
    weights); the staged epilogue (all_reduce.staged_vmem_bytes). The limit adds
    the VMEM_HEADROOM share of the bytes outside the ring (at least
    _COMPACT_TEMP_MIN) for Mosaic's temporaries."""
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    lanes = info.num_lanes
    e_pad = pl.cdiv(num_experts, lanes) * lanes
    w_loc = _compact_table_width(local_experts, lanes)
    wtab_w = w_loc if opt else e_pad
    f32, bf16, u32 = jnp.float32, jnp.bfloat16, jnp.uint32
    rows = m + _GROUP
    r = _COMPACT_ROWS
    x_w, x_dtype = (h // 2, u32) if opt else (h, f32)
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + t((m, h), FP8)  # sxq
        + t((rows, x_w), x_dtype)  # xq: FP8 values as f32 (opt: 2 per u32)
        + t((rows, lanes), f32)  # xs: block k's scale in lane k
        + t((m + _COMPACT_FIXED_ROWS, h), f32)  # owner + dummy scatter rows
        + t((m, h), f32)  # shared
        + t((rows, wtab_w), f32)  # wtab
        + t((4, e_pad), jnp.int32)  # hits_v
        + t((r + 1, w_loc), jnp.int32)  # slot table
        + t((r, x_w), x_dtype)  # slab x
        + t((r, h), f32)  # slab y
        + t((r, lanes), f32)  # slab scales
        + t((r, w_loc if opt else e_pad), f32)  # slab routing rows / slot weights
        + all_reduce.staged_vmem_bytes(spec, info)
    )
    slot = (
        t((h // _PACK4, 2 * i), u32)
        + t((1, i // _PACK4, h), u32)
        + t((b13, 1, 2 * i), f32)
        + t((1, b2, 1, h), f32)
    )
    need = fixed + _NUM_BUFFERS * slot
    limit = need + max(_COMPACT_TEMP_MIN, int(fixed * (VMEM_HEADROOM - 1)))
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def kernel_name(
    experts: int,
    m: int,
    h: int,
    i: int,
    shared_inter: int,
    n_ranks: int,
    num_experts: int | None = None,
    fast: bool = False,
    split_meta: bool = True,
    w2_n_chunk: int = _W2_N_CHUNK,
    pair_rows: int = 0,
    piece_rows: int = 0,
    compact: bool = False,
    rs_pair_rows: int = 0,
    flat_opt: bool = False,
    hop_xor: int = 0,
    small_fold: bool = False,
    fp_pieces: int = 1,
    opt: bool = False,
) -> str:
    g = group_size(i, experts)
    name = (
        f"moe_tp_decode_nvfp4-e_{experts}-m_{m}-h_{h}-i_{i}-g_{g}"
        f"-fs_{shared_inter}-nb_{_NUM_BUFFERS}-n_{n_ranks}"
    )
    if w2_n_chunk != _W2_N_CHUNK:
        name += f"-nc_{w2_n_chunk}"
    if split_meta:
        name += "-sm"
    if num_experts is not None and num_experts != experts:
        name += f"-ne_{num_experts}"
    if pair_rows:
        name += f"-pairs_{pair_rows}"
    if piece_rows:
        name += f"-pieces_{piece_rows}"
    if rs_pair_rows:
        name += f"-rspairs_{rs_pair_rows}"
    if flat_opt:
        name += "-flo"
    if hop_xor:
        name += f"-hop{hop_xor}"
    if small_fold:
        name += "-sfold"
    if fp_pieces > 1:
        name += f"-p{fp_pieces}"
    if fast:
        name += "-fast"
    if compact:
        name += "-cp"
    if opt:
        name += "-opt"
    return name


def can_use_moe_tp_decode_nvfp4(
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
    w2_n_chunk: int = _W2_N_CHUNK,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    compact: bool = False,
    rs_pairs: int = 0,
    ar_flat_opt: bool = False,
    ar_hop_xor: int = 0,
    ar_small_fold: bool = False,
    ar_fp_pieces: int = 1,
    opt: bool = False,
) -> bool:
    """Trace-time admission for the NVFP4 W4A8 TP/EPxTP decode kernel
    (``compact``: its compact schedule, which needs one expert per ring
    slot)."""
    info = pltpu.get_tpu_info()
    if info.num_cores != 1 or not info.is_matmul_supported(FP8, FP8):
        return False
    if w2_n_chunk <= 0 or w2_n_chunk % info.num_lanes != 0:
        return False
    if x.ndim != 2 or scores.ndim != 2 or bias.ndim != 1:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or shared_w13.ndim != 2 or shared_w2.ndim != 2:
        return False
    if s13.ndim != 4 or s2.ndim != 4:
        return False
    m, h = x.shape
    experts, i, out = w2.shape
    num_experts, shared_inter = scores.shape[1], shared_w2.shape[0]
    if m not in ROW_BUCKETS or scores.shape != (m, num_experts):
        return False
    if compact and (group_size(i, experts) != 1 or h // _Q_BLOCK > info.num_lanes):
        return False
    if bias.shape != (num_experts,) or experts <= 0 or num_experts % experts:
        return False
    if not 0 < topk <= num_experts or i <= 0 or i % info.num_lanes:
        return False
    packed_row_tile = info.num_sublanes * _PACK4
    if h % _H_ALIGN or h % _Q_BLOCK or h % packed_row_tile or i % packed_row_tile:
        return False
    if shared_inter <= 0 or shared_inter % PAIR:
        return False
    if out != h or w13.shape != (experts, h, 2 * i):
        return False
    b13 = h // _Q_BLOCK
    if s13.shape != (experts, b13, 1, 2 * i):
        return False
    b2 = s2.shape[1]
    min_bk2 = max(info.num_lanes, packed_row_tile)
    if b2 <= 0 or i % b2 != 0:
        return False
    bk2 = i // b2
    if bk2 < min_bk2 or bk2 % info.num_lanes != 0 or bk2 % packed_row_tile != 0:
        return False
    if s2.shape != (experts, b2, 1, h):
        return False
    shared = (shared_w13.shape, shared_s13.shape, shared_w2.shape, shared_s2.shape)
    fs = shared_inter
    if shared != ((h, 2 * fs), (2 * fs,), (fs, h), (h,)):
        return False
    if x.dtype != jnp.bfloat16 or scores.dtype != jnp.float32:
        return False
    if w13.dtype != FP4 or w2.dtype != FP4:
        return False
    if shared_w13.dtype != FP8 or shared_w2.dtype != FP8:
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
            flat_opt=ar_flat_opt,
            hop_xor=ar_hop_xor,
            small_fold=ar_small_fold,
            fp_pieces=ar_fp_pieces,
        )
    except ValueError:
        return False
    g = group_size(i, experts)
    plan = _vmem_plan(
        m,
        h,
        i,
        b13,
        b2,
        g,
        num_experts,
        shared_inter,
        info,
        spec,
        compact=compact,
        local_experts=experts,
        opt=opt,
    )
    return plan is not None


def _store_local_wtab(wtab_full, e0, local, wtab_ref):
    """opt: store columns [e0, e0 + local) of ``wtab_full [m, e_pad]`` into
    ``wtab_ref [m, w]``, by selects when the block starts at a multiple of w
    (EP groups at TP8 / EP2xTP4), else by a window matmul."""
    rows, e_pad = wtab_full.shape
    w = wtab_ref.shape[1]
    if e_pad == w and local == w:
        wtab_ref[...] = wtab_full
        return
    f32 = jnp.float32

    def window_matmul():
        src = lax.broadcasted_iota(jnp.int32, (e_pad, w), 0)
        dst = lax.broadcasted_iota(jnp.int32, (e_pad, w), 1)
        window = jnp.where(jnp.logical_and(src == dst + e0, dst < local), 1.0, 0.0)
        return jnp.dot(wtab_full, window, preferred_element_type=f32)

    if e_pad % w or e_pad // w > 8:
        wtab_ref[...] = window_matmul()
        return
    out = jnp.zeros((rows, w), f32)
    for b in range(e_pad // w):
        out = jnp.where(e0 == b * w, wtab_full[:, b * w : (b + 1) * w], out)
    if local < w:
        dst = lax.broadcasted_iota(jnp.int32, (1, w), 1)
        out = jnp.where(dst < local, out, 0.0)
    wtab_ref[...] = out

    @pl.when(lax.rem(e0, w) != 0)
    def _unaligned():
        wtab_ref[...] = window_matmul()


def _compact_vector_local(wtab_loc):
    """``_compact_vector`` on a local routing table ``[m, w]`` (no window
    matmul): the active local experts' ids, ascending, and their count."""
    f32 = jnp.float32
    w = wtab_loc.shape[1]
    loc = jnp.any(wtab_loc != 0, axis=0, keepdims=True).astype(f32)
    sub = lax.broadcasted_iota(jnp.int32, (w, w), 0)
    lane = lax.broadcasted_iota(jnp.int32, (w, w), 1)
    loc_b = jnp.broadcast_to(loc, (w, w))
    below = jnp.sum(jnp.where(lane < sub, loc_b, 0.0), axis=1, keepdims=True)
    own = jnp.sum(jnp.where(lane == sub, loc_b, 0.0), axis=1, keepdims=True)
    nth = jnp.logical_and(below == lane.astype(f32), own > 0)
    ids = jnp.sum(jnp.where(nth, sub.astype(f32), 0.0), axis=0, keepdims=True)
    return ids, jnp.sum(loc, axis=1, keepdims=True)


def _route_fast_opt(scores, bias, n_valid, *, topk):
    """opt: ``_route_fast`` with the picked scores summed once after the
    picks (one cross-lane reduction instead of one per pick); the weights can
    differ from ``_route``'s in the last bit."""
    rows, n = scores.shape
    lb = max(1, (n - 1).bit_length())
    window = (1 << (30 - lb)) - 1
    x = scores + bias
    x = jnp.where(x > ROUTER_NEG, x, ROUTER_NEG)
    x = jnp.where(x == 0.0, 0.0, x)
    xm = jnp.max(x, axis=1, keepdims=True)

    def ordinal(v):
        b = lax.bitcast_convert_type(v, jnp.int32)
        return jnp.where(b < 0, b ^ 0x7FFFFFFF, b)

    d = ordinal(xm) - ordinal(x)
    inside = jnp.logical_and(d >= 0, d < window - 1)
    rank = jnp.where(inside, (window - 1) - d, 0)
    lane = lax.broadcasted_iota(jnp.int32, (rows, n), 1)
    key = lax.bitcast_convert_type(
        KEY_BASE + jnp.left_shift(rank, lb) + ((n - 1) - lane), jnp.float32
    )
    km = key
    for _ in range(topk):
        km = jnp.max(key, axis=1, keepdims=True)
        key = jnp.where(key == km, 0.0, key)
    chosen = key == 0.0
    picked = jnp.where(chosen, scores, 0.0)
    wsum = jnp.sum(picked, axis=1, keepdims=True)
    denom = jnp.where(wsum < SUM_FLOOR, SUM_FLOOR, wsum)
    w = (picked / denom).astype(jnp.bfloat16)
    valid = lax.broadcasted_iota(jnp.int32, (rows, n), 0) < n_valid
    beyond = lax.bitcast_convert_type(km, jnp.int32) < KEY_BASE + (1 << lb)
    valid_row = lax.broadcasted_iota(jnp.int32, (rows, 1), 0) < n_valid
    flag = jnp.max(
        jnp.where(jnp.logical_and(valid_row, beyond), 1.0, 0.0), axis=0, keepdims=True
    )
    return jnp.where(jnp.logical_and(chosen, valid), w.astype(jnp.float32), 0.0), flag


def _pack_xq_block_u32(q_fp8):
    """Pack a ``[rows, 512]`` FP8 block into ``[rows, 256]`` uint32: the two
    halves' exact f32 values, high 16 bits of each (lossless for FP8)."""
    half = _Q_BLOCK // 2
    q_f32 = q_fp8.astype(jnp.float32)
    hi = lax.bitcast_convert_type(q_f32[:, :half], jnp.uint32)
    lo = lax.bitcast_convert_type(q_f32[:, half:], jnp.uint32)
    return (hi & jnp.uint32(0xFFFF0000)) | (lo >> jnp.uint32(16))


def _unpack_xq_block_u32(u):
    """Inverse of ``_pack_xq_block_u32``: ``[rows, 512]`` FP8."""
    hi = lax.bitcast_convert_type(u & jnp.uint32(0xFFFF0000), jnp.float32).astype(FP8)
    lo = lax.bitcast_convert_type(u << jnp.uint32(16), jnp.float32).astype(FP8)
    return jnp.concatenate([hi, lo], axis=1)


def _quantize_x_routed_and_shared(x_ref, q_ref, scale_ref, sxq_ref, *, compact):
    """opt: quantize ``x_ref [m, h]`` for the routed experts (``q_ref``,
    block k's scale in lane k of ``scale_ref``; compact: the values 2 per
    uint32 and the zero dummy group) and for the shared expert (``sxq_ref``,
    returning its per-row scale ``[m, 1]``) in 512-column tiles, reusing the
    blocks' absolute maxima for the row's, so no ``[m, h]`` f32 value is
    live. The same values as ``_quantize_blocks_f32`` and ``quantize_block``."""
    m, h = x_ref.shape
    lanes = scale_ref.shape[-1]
    lane = lax.broadcasted_iota(jnp.int32, (m, lanes), 1)
    scales = jnp.zeros((m, lanes), jnp.float32)
    half = _Q_BLOCK // 2
    row_max = None
    for k in range(0, h, _Q_BLOCK):
        block = x_ref[:, k : k + _Q_BLOCK].astype(jnp.float32)
        bmax = jnp.max(jnp.abs(block), axis=1, keepdims=True)
        bmax_bf16 = bmax.astype(jnp.bfloat16)
        row_max = bmax_bf16 if row_max is None else jnp.maximum(row_max, bmax_bf16)
        scale = bmax / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q = (block * inv).astype(FP8)
        if compact:
            q_ref[pl.ds(0, m), pl.ds(k // 2, half)] = _pack_xq_block_u32(q)
        else:
            q_ref[:, k : k + _Q_BLOCK] = q
        scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
    if compact:
        extra = q_ref.shape[0] - m
        scale_ref[pl.ds(0, m), :] = scales
        q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h // 2), jnp.uint32)
        scale_ref[pl.ds(m, extra), :] = jnp.zeros((extra, lanes), jnp.float32)
    else:
        scale_ref[...] = scales
    fp8 = jnp.finfo(FP8)
    hi, lo = fp8.max.astype(jnp.float32), fp8.min.astype(jnp.float32)
    sxs = row_max / hi
    sxs = jnp.where(sxs == 0, 1.0, sxs)
    sub = 256 if h % 256 == 0 else 128
    for c in range(0, h, sub):
        sxq_ref[:, c : c + sub] = (x_ref[:, c : c + sub] / sxs).clip(lo, hi).astype(FP8)
    return sxs


def _quantize_blocks_f32(x, q_ref, scale_ref):
    """Quantize ``x [m, h]`` bf16 to FP8 per ``_Q_BLOCK`` columns with f32 scales."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[:, k : k + _Q_BLOCK] = (block * inv).astype(FP8)
        scale_ref[k // _Q_BLOCK] = jnp.broadcast_to(scale, (m, lanes))


def _quantize_blocks_compact_f32(x, q_ref, scale_ref):
    """``_quantize_blocks_f32`` for the compact schedule: the same FP8 values,
    stored as (exact) f32 in ``q_ref [m + 8, h]`` so that any row loads at a
    runtime index, and block k's f32 scale in lane k of ``scale_ref
    [m + 8, lanes]``; rows ``m ..`` (the dummy group) of both are zero."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    extra = q_ref.shape[0] - m
    lane = lax.broadcasted_iota(jnp.int32, (m, lanes), 1)
    scales = jnp.zeros((m, lanes), jnp.float32)
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[pl.ds(0, m), k : k + _Q_BLOCK] = (
            (block * inv).astype(FP8).astype(jnp.float32)
        )
        scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
    scale_ref[pl.ds(0, m), :] = scales
    q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h), jnp.float32)
    scale_ref[pl.ds(m, extra), :] = jnp.zeros((extra, lanes), jnp.float32)


def _store_slot_table(wtab, e0, local, tab_ref, wslot_ref=None):
    """compact: for every local expert e (lane e of ``tab_ref [R + 1, W]``
    int32), the rows of ``wtab`` with a nonzero weight in column e0 + e (NaN
    counts, as in the finish's coefficient test), ascending, in rows
    [0, min(n_e, R)); the dummy row m in the other rows; n_e in row R.
    opt (``wslot_ref [R, W]`` given): ``wtab`` holds the local columns only,
    and slot j's routing weight goes to ``wslot_ref`` (0 past n_e, and for
    an expert routed more than R rows)."""
    m, cols = wtab.shape
    w = tab_ref.shape[1]
    r = tab_ref.shape[0] - 1
    f32 = jnp.float32
    hit = jnp.where(wtab != 0, 1.0, 0.0)
    if wslot_ref is not None:
        loc = hit
    else:
        src = lax.broadcasted_iota(jnp.int32, (cols, w), 0)
        dst = lax.broadcasted_iota(jnp.int32, (cols, w), 1)
        window = jnp.where(jnp.logical_and(src == dst + e0, dst < local), 1.0, 0.0)
        loc = jnp.dot(hit, window, preferred_element_type=f32)  # [m, w] 0/1
    mp = pl.cdiv(m, 128) * 128
    loc_p = loc if mp == m else jnp.concatenate([loc, jnp.zeros((mp - m, w), f32)], 0)
    earlier = lax.broadcasted_iota(jnp.int32, (m, mp), 1) < lax.broadcasted_iota(
        jnp.int32, (m, mp), 0
    )
    rank = jnp.dot(jnp.where(earlier, 1.0, 0.0), loc_p, preferred_element_type=f32)
    n_e = jnp.sum(loc, axis=0, keepdims=True)  # [1, w]
    rows_f = lax.broadcasted_iota(jnp.int32, (m, w), 0).astype(f32)
    if wslot_ref is not None:
        # A row of rank j is row j or later: search from its 8-row group.
        rank_hit = jnp.where(loc != 0, rank, -1.0)
        fits = n_e <= r
        for j in range(r):
            r0 = j // _GROUP * _GROUP
            if r0 >= m:
                tab_ref[j : j + 1, :] = jnp.full((1, w), m, jnp.int32)
                wslot_ref[j : j + 1, :] = jnp.zeros((1, w), f32)
                continue
            sel = rank_hit[r0:] == float(j)
            rj = jnp.sum(jnp.where(sel, rows_f[r0:], 0.0), axis=0, keepdims=True)
            wj = jnp.sum(jnp.where(sel, wtab[r0:], 0.0), axis=0, keepdims=True)
            wslot_ref[j : j + 1, :] = jnp.where(jnp.logical_and(n_e > j, fits), wj, 0.0)
            tab_ref[j : j + 1, :] = jnp.where(n_e > j, rj, float(m)).astype(jnp.int32)
        tab_ref[r : r + 1, :] = n_e.astype(jnp.int32)
        return
    for j in range(r):
        sel = jnp.logical_and(loc != 0, rank == float(j))
        rj = jnp.sum(jnp.where(sel, rows_f, 0.0), axis=0, keepdims=True)
        tab_ref[j : j + 1, :] = jnp.where(n_e > j, rj, float(m)).astype(jnp.int32)
    tab_ref[r : r + 1, :] = n_e.astype(jnp.int32)


def _stage_partial(owner_ref, shared_ref, out_ref, n_valid, routed_scale):
    """out_ref = _combine(owner rows [0, m), shared, routed_scale) with the rows
    >= clamp(n_valid, 0, m) +0, one _Q_BLOCK column block at a time: the store
    all_reduce.epilogue makes first, for epilogue_staged."""
    m, h = out_ref.shape
    nv = jnp.minimum(jnp.maximum(n_valid, 0), m)
    row = lax.broadcasted_iota(jnp.int32, (m, _Q_BLOCK), 0)
    for c0 in range(0, h, _Q_BLOCK):
        cols = pl.ds(c0, _Q_BLOCK)
        part = _combine(
            owner_ref[pl.ds(0, m), cols], shared_ref[:, cols], routed_scale
        ).astype(jnp.float32)
        out_ref[:, cols] = jnp.where(row < nv, part, 0.0).astype(out_ref.dtype)


def _stage_cols(
    owner_ref, shared_ref, out_ref, col0, width, rows, nv, routed_scale, *, sub, opt
):
    """_stage_partial of columns [col0, col0 + width) and rows [0, rows), in
    blocks of ``sub`` columns (bounded vector registers); opt: without the
    row mask when every row is valid."""
    r = pl.ds(0, rows)

    def store(masked: bool):
        row = lax.broadcasted_iota(jnp.int32, (rows, sub), 0)
        for off in range(0, width, sub):
            cols = pl.ds(pl.multiple_of(col0 + off, sub), sub)
            part = _combine(owner_ref[r, cols], shared_ref[r, cols], routed_scale)
            if masked:
                part = jnp.where(row < nv, part.astype(jnp.float32), 0.0)
            out_ref[r, cols] = part.astype(out_ref.dtype)

    if not opt:
        store(True)
        return
    pl.when(nv >= rows)(functools.partial(store, False))
    pl.when(nv < rows)(functools.partial(store, True))


def _stage_partial_chunk(
    owner_ref, shared_ref, out_ref, col_idx, cw, rows, nv, routed_scale, opt=False
):
    """_stage_partial of column chunk col_idx (cw columns) and rows [0, rows),
    for all_reduce.epilogue_staged's stage_chunk."""
    _stage_cols(
        owner_ref,
        shared_ref,
        out_ref,
        col_idx * cw,
        cw,
        rows,
        nv,
        routed_scale,
        sub=256 if cw % 256 == 0 else 128,
        opt=opt,
    )


def _stage_partial_piece(
    owner_ref,
    shared_ref,
    out_ref,
    col_idx,
    cw,
    c_off,
    c_w,
    rows,
    nv,
    routed_scale,
    opt=False,
):
    """_stage_partial_chunk of columns [c_off, c_off + c_w) of column chunk
    col_idx, for all_reduce.epilogue_staged's stage_piece."""
    aligned = cw % 256 == 0 and c_off % 256 == 0 and c_w % 256 == 0
    _stage_cols(
        owner_ref,
        shared_ref,
        out_ref,
        col_idx * cw + c_off,
        c_w,
        rows,
        nv,
        routed_scale,
        sub=256 if aligned else 128,
        opt=opt,
    )


def _compact_experts(
    xq_ref,
    xs_ref,
    owner_ref,
    wtab_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    tab_s_ref,
    sx_ref,
    sxs_ref,
    sw_ref,
    sy_ref,
    *,
    m: int,
    h: int,
    bk2: int,
    e0,
    count,
    active_clamped,
    transfers,
    fast: bool,
    w2_n_chunk: int,
    opt: bool = False,
):
    """The routed experts of the compact schedule (one expert per ring slot),
    into owner_ref.

    The dense schedule's ring, DMAs and expert order. Ring item q gathers its
    expert's routed rows (tab_s_ref, the slot table) into the slabs sx_ref /
    sxs_ref / sw_ref and runs gate_up on them; one step later its finish
    writes the result rows to sy_ref, each added into its owner_ref row. A
    step issues item q's finish before item q + 1's gate_up, so the row
    additions overlap MXU work. Slab rows [0, _COMPACT_FIXED_ROWS) move by
    straight-line code inside the pipelined block (an absent row reads the
    zero dummy row m and adds into the dummy owner row m + j), the rest by
    loops around it. An expert routed more than R rows gets the dense
    schedule's gate_up and finish over all m rows after its slab finish, which
    has no rows; so every owner_ref element receives its additions in expert
    order. opt: wtab_ref holds the local columns only, sw_ref the slot weights
    (_store_slot_table), xq_ref / sx_ref x's values 2 per uint32.
    """
    nb = w1_ref.shape[0]
    two_i = s1_ref.shape[-1]
    i = two_i // 2
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)
    r_slab = sx_ref.shape[0]
    fixed_rows = _COMPACT_FIXED_ROWS
    f32 = jnp.float32
    slab_cols = lax.broadcasted_iota(jnp.int32, sw_ref.shape, 1)
    slab_rows = lax.broadcasted_iota(jnp.int32, (r_slab, 1), 0)
    dense_cols = lax.broadcasted_iota(jnp.int32, (m, wtab_ref.shape[1]), 1)
    half = _Q_BLOCK // 2
    wslot = sw_ref[...] if opt else None  # the slot weights, loop-invariant

    def col_of(e):
        return e if opt else e0 + e

    def x_block(ref, rows_):
        if opt:
            return lambda b: _unpack_xq_block_u32(ref[rows_, pl.ds(b * half, half)])
        return lambda b: ref[rows_, pl.ds(b * _Q_BLOCK, _Q_BLOCK)].astype(FP8)

    def item(q):
        """(local expert, slab rows, dense) of item q: an expert routed more
        than R rows gets an empty slab and the dense pass."""
        e = active_clamped(q)
        n = tab_s_ref[r_slab, e]
        live = q < count
        cnt = jnp.where(jnp.logical_and(live, n <= r_slab), n, 0)
        return e, cnt, jnp.logical_and(live, n > r_slab)

    def copy_row(j, r):
        sx_ref[pl.ds(j, 1), :] = xq_ref[pl.ds(r, 1), :]
        sxs_ref[pl.ds(j, 1), :] = xs_ref[pl.ds(r, 1), :]
        if not opt:
            sw_ref[pl.ds(j, 1), :] = wtab_ref[pl.ds(r, 1), :]

    def rest_loop(cnt, body):
        """body over slab rows [fixed_rows, cnt); opt: skipped by a branch."""
        if opt:

            @pl.when(cnt > fixed_rows)
            def _rest():
                lax.fori_loop(fixed_rows, cnt, body, 0)

        else:
            lax.fori_loop(fixed_rows, jnp.maximum(cnt, fixed_rows), body, 0)

    def gather(e, cnt):
        def body(j, carry):
            copy_row(j, tab_s_ref[j, e])
            return carry

        rest_loop(cnt, body)
        for j in range(fixed_rows):
            copy_row(j, jnp.where(j < cnt, tab_s_ref[j, e], m))

    def scatter_rest(e, cnt):
        def body(j, carry):
            r = tab_s_ref[j, e]
            owner_ref[pl.ds(r, 1), :] = (
                owner_ref[pl.ds(r, 1), :] + sy_ref[pl.ds(j, 1), :]
            )
            return carry

        rest_loop(cnt, body)

    def gate_up_rows(slot, rows, x_block, scale_block):
        """The dense gate_up chain on `rows` rows: x_block(b) its FP8 LHS of
        block b, scale_block(b) the rows' block-b scales [rows, 1]."""
        acc = None if opt else jnp.zeros((rows, two_i), f32)
        for b in range(h // _Q_BLOCK):
            wb = pltpu.bitcast(
                w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), :], FP4
            ).astype(FP8)
            part = jnp.matmul(x_block(b), wb, preferred_element_type=f32)
            xs_b = jnp.broadcast_to(scale_block(b), (rows, two_i))
            term = part * xs_b * s1_ref[slot, b, :, :]
            acc = term if acc is None else acc + term
        return acc

    def finish_rows(slot, rows, acc, coeff, store):
        """The dense finish chain on `rows` rows; store(n0, width, y) takes
        each output chunk y = acc2 * ms."""
        act = jax.nn.silu(acc[:, :i]) * acc[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            acc2 = None if opt else jnp.zeros((rows, width), f32)
            for c in range(i // bk2):
                wb2 = pltpu.bitcast(
                    w2_ref[
                        slot,
                        0,
                        pl.ds(c * rows2_u32, rows2_u32),
                        pl.ds(n0, width),
                    ],
                    FP4,
                ).astype(FP8)
                part2 = jnp.matmul(
                    mq[:, c * bk2 : (c + 1) * bk2],
                    wb2,
                    preferred_element_type=f32,
                )
                term2 = part2 * s2_ref[slot, 0, c, :, n0 : n0 + width]
                acc2 = term2 if acc2 is None else acc2 + term2
            store(n0, width, acc2 * ms)

    def issue(q, e, cnt):
        """Item q's gate_up on its gathered slab; returns the finish's carry
        (gate_up result, coefficients, expert, slab rows)."""
        acc = gate_up_rows(
            q % nb,
            r_slab,
            x_block(sx_ref, slice(None)),
            lambda b: sxs_ref[:, b : b + 1],
        )
        if opt:
            # Slot weights past n_e are 0; an expert on its dense pass has cnt 0.
            coeff = jnp.sum(
                jnp.where(slab_cols == e, wslot, 0.0), axis=1, keepdims=True
            )
            return acc, jnp.where(cnt > 0, coeff, 0.0), e, cnt
        coeff = jnp.sum(
            jnp.where(slab_cols == e0 + e, sw_ref[...], 0.0), axis=1, keepdims=True
        )
        return acc, jnp.where(slab_rows < cnt, coeff, 0.0), e, cnt

    def start(q):
        e, cnt, _ = item(q)
        gather(e, cnt)
        return issue(q, e, cnt)

    def finish_slab(q, carry):
        """Item q's finish on its slab; each output chunk's straight-line rows
        are added into owner_ref as soon as the chunk is done."""
        acc, coeff, e, cnt = carry
        rows = [jnp.where(j < cnt, tab_s_ref[j, e], m + j) for j in range(fixed_rows)]

        def store(n0, width, y):
            cols = pl.ds(n0, width)
            sy_ref[:, cols] = y
            for j, r in enumerate(rows):
                owner_ref[pl.ds(r, 1), cols] = (
                    owner_ref[pl.ds(r, 1), cols] + sy_ref[pl.ds(j, 1), cols]
                )

        finish_rows(q % nb, r_slab, acc, coeff, store)

    def dense_pass(slot, e):
        """The dense schedule's gate_up and finish of local expert e over all
        m rows (the same ops per row, so the same bits)."""
        acc = gate_up_rows(
            slot,
            m,
            x_block(xq_ref, pl.ds(0, m)),
            lambda b: xs_ref[pl.ds(0, m), b : b + 1],
        )
        coeff = jnp.sum(
            jnp.where(dense_cols == col_of(e), wtab_ref[pl.ds(0, m), :], 0.0),
            axis=1,
            keepdims=True,
        )

        def store(n0, width, y):
            owner_ref[pl.ds(0, m), pl.ds(n0, width)] += y

        finish_rows(slot, m, acc, coeff, store)

    def finish_tail(q, carry):
        """After the pipelined block: the slab rows past the straight-line
        ones, and the dense pass of an expert routed more than R rows."""
        _, _, e, cnt = carry
        scatter_rest(e, cnt)
        _, _, dense = item(q)

        if opt:
            pl.when(dense)(lambda: dense_pass(q % nb, e))
            return

        def once(_, c):
            dense_pass(q % nb, e)
            return c

        lax.fori_loop(0, dense.astype(jnp.int32), once, 0)

    def advance(step, carry):
        """Item step's finish, then item step + 1's gate_up."""
        e1, cnt1, _ = item(step + 1)
        gather(e1, cnt1)
        finish_slab(step, carry)
        nxt = issue(step + 1, e1, cnt1)
        finish_tail(step, carry)
        return nxt

    def ring_step(step, carry, refill: bool):
        for copy in transfers(step + 1):
            copy.wait()
        carry = advance(step, carry)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return carry

    def last(q, carry):
        finish_slab(q, carry)
        finish_tail(q, carry)

    @(pl.when(count > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        n_refill = jnp.maximum(count - nb, 0)
        carry = lax.fori_loop(
            0, n_refill, lambda s, c: ring_step(s, c, True), start(jnp.int32(0))
        )
        carry = lax.fori_loop(
            n_refill, count - 1, lambda s, c: ring_step(s, c, False), carry
        )
        last(count - 1, carry)

    @(_unused if fast else pl.when(count > 0))
    def run_experts():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def body(step, carry):
            for copy in transfers(step + 1):
                copy.wait()
            carry = advance(step, carry)

            @pl.when(step + nb < count)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return carry

        carry = lax.fori_loop(0, count - 1, body, start(jnp.int32(0)))
        last(count - 1, carry)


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
    local_experts: int,
    group: int,
    bk2: int,
    topk: int,
    routed_scale: float,
    ar_spec: all_reduce.AllReduceSpec,
    fast: bool = False,
    w2_n_chunk: int = _W2_N_CHUNK,
    compact: bool = False,
    opt: bool = False,
):
    # compact: the slot table (VMEM, SMEM), its DMA semaphore and the four
    # slabs come first in *ar_scr; xq_ref (FP8 values as f32), xs_ref
    # ([m + 8, lanes], block k's scale in lane k) and wtab_ref hold the zero
    # dummy group past row m, owner_ref _COMPACT_FIXED_ROWS dummy rows. opt:
    # wtab_ref holds the local experts' columns only, xs_ref (dense) is
    # [m, lanes] with block k's scale in lane k.
    if compact:
        cp_scr, ar_scr = ar_scr[:7], ar_scr[7:]
    all_reduce.prologue(ar_spec)
    w1_u32 = w1_hbm.bitcast(jnp.uint32)
    w2_u32 = w2_hbm.bitcast(jnp.uint32)

    m, h = x_ref.shape
    g = group
    nb = _NUM_BUFFERS
    two_i = s1_ref.shape[-1] // g
    i = two_i // 2
    n_valid = meta_ref[0]
    rank = meta_ref[1]
    e0 = meta_ref[2]
    # The routing table's m rows (compact appends the dummy group's).
    wtab_main = wtab_ref.at[pl.ds(0, m)] if compact else wtab_ref

    shared_copies = (
        pltpu.make_async_copy(sw13_hbm, sw13_ref, shared_sem.at[0]),
        pltpu.make_async_copy(ss13_hbm, ss13_ref, shared_sem.at[1]),
        pltpu.make_async_copy(sw2_hbm, sw2_ref, shared_sem.at[2]),
        pltpu.make_async_copy(ss2_hbm, ss2_ref, shared_sem.at[3]),
    )
    for copy in shared_copies:
        copy.start()

    def store_hits():
        hit = jnp.any(wtab_main[...] != 0, axis=0, keepdims=True)
        hits_v_ref[0:1, 0 : hit.shape[1]] = jnp.where(hit, 1, 0).astype(jnp.int32)

    def copy_hits():
        hit_copy = pltpu.make_async_copy(hits_v_ref, hits_s_ref, hit_sem.at[0])
        hit_copy.start()
        hit_copy.wait()

    def store_active():
        if opt:
            ids, n_active = _compact_vector_local(wtab_main[...])
        else:
            ids, n_active = _compact_vector(wtab_main[...], e0, local_experts)
        hits_v_ref[2:3, 0 : ids.shape[1]] = ids.astype(jnp.int32)
        hits_v_ref[3:4, :] = jnp.broadcast_to(
            n_active, (1, hits_v_ref.shape[1])
        ).astype(jnp.int32)

    def write_wtab(wtab_full):
        if opt:
            _store_local_wtab(wtab_full, e0, local_experts, wtab_main)
        else:
            wtab_main[...] = wtab_full

    if fast:
        route = _route_fast_opt if opt else _route_fast
        wtab, flag = route(scores_ref[...], bias_ref[...], n_valid, topk=topk)
        write_wtab(wtab)
        store_active()
        hits_v_ref[1:2, :] = jnp.broadcast_to(flag, (1, hits_v_ref.shape[1])).astype(
            jnp.int32
        )
        copy_hits()

        @pl.when(hits_s_ref[1, 0] != 0)
        def _exact_routing():
            write_wtab(_route(scores_ref[...], bias_ref[...], n_valid, topk=topk))
            store_active()
            copy_hits()

    else:
        write_wtab(_route(scores_ref[...], bias_ref[...], n_valid, topk=topk))
        store_hits()
        copy_hits()

    def count_active(e, cnt):
        if opt:
            hit = hits_s_ref[0, e] != 0
        else:
            e_pad = hits_s_ref.shape[1]
            col = jnp.minimum(e0 + e, e_pad - 1)
            hit = jnp.logical_and(e0 + e < e_pad, hits_s_ref[0, col] != 0)
        active_ids_ref[cnt] = e
        return cnt + hit.astype(jnp.int32)

    if fast:
        count = hits_s_ref[3, 0]
    else:
        active_ids_ref[0] = jnp.int32(0)
        count = lax.fori_loop(0, local_experts, count_active, jnp.int32(0))

    n_main = lax.div(count + (g - 1), g)

    def active_clamped(j):
        """Local expert id for compacted index j; tail indices >= count clamp
        to active[0] so group DMAs stay in bounds while finish_group zeroes coeff."""
        j_safe = jnp.where(j < count, j, jnp.int32(0))
        return hits_s_ref[2, j_safe] if fast else active_ids_ref[j_safe]

    def transfers(q):
        slot = q % nb
        copies = []
        for k in range(g):
            e = active_clamped(q * g + k)
            lanes_slice = pl.ds(k * two_i, two_i)
            copies.extend(
                (
                    pltpu.make_async_copy(
                        w1_u32.at[e],
                        w1_ref.at[slot, :, lanes_slice],
                        ring_sem.at[slot, 4 * k],
                    ),
                    pltpu.make_async_copy(
                        w2_u32.at[e],
                        w2_ref.at[slot, k],
                        ring_sem.at[slot, 4 * k + 1],
                    ),
                    pltpu.make_async_copy(
                        s1_hbm.at[e],
                        s1_ref.at[slot, :, :, lanes_slice],
                        ring_sem.at[slot, 4 * k + 2],
                    ),
                    pltpu.make_async_copy(
                        s2_hbm.at[e],
                        s2_ref.at[slot, k],
                        ring_sem.at[slot, 4 * k + 3],
                    ),
                )
            )
        return copies

    def prime_ring():
        if fast:

            def prime_fast(item, carry):
                for copy in transfers(item):
                    copy.start()
                return carry

            lax.fori_loop(0, jnp.minimum(n_main, nb), prime_fast, 0)
        else:

            def prime(step):
                @pl.when(step < n_main)
                def start():
                    for copy in transfers(step):
                        copy.start()

            for s in range(nb):
                prime(jnp.int32(s))

    if opt:
        # The ring's weights stream while the slot table and x are prepared.
        prime_ring()
    if compact:
        # From the final routing table; on its way to SMEM while the shared
        # expert and the x quantization run. The dummy group's routing rows
        # are zero, so an absent slab row gets coefficient 0.
        tab_v_ref, tab_s_ref, tab_sem, sx_ref, sxs_ref, sw_ref, sy_ref = cp_scr
        wtab_ref[pl.ds(m, _GROUP), :] = jnp.zeros(
            (_GROUP, wtab_ref.shape[1]), jnp.float32
        )
        _store_slot_table(
            wtab_main[...],
            e0,
            local_experts,
            tab_v_ref,
            wslot_ref=sw_ref if opt else None,
        )
        tab_copy = pltpu.make_async_copy(tab_v_ref, tab_s_ref, tab_sem.at[0])
        tab_copy.start()

    if opt:
        owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
        sxs = _quantize_x_routed_and_shared(
            x_ref, xq_ref, xs_ref, sxq_ref, compact=compact
        )
        for copy in shared_copies:
            copy.wait()
    else:
        prime_ring()
        for copy in shared_copies:
            copy.wait()
        owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
        sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
        sxq_ref[...] = sxq
    _shared_expert(sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref)
    if compact:
        if not opt:
            _quantize_blocks_compact_f32(x_ref[...], xq_ref, xs_ref)
        tab_copy.wait()
        _compact_experts(
            xq_ref,
            xs_ref,
            owner_ref,
            wtab_ref,
            w1_ref,
            w2_ref,
            s1_ref,
            s2_ref,
            tab_s_ref,
            sx_ref,
            sxs_ref,
            sw_ref,
            sy_ref,
            m=m,
            h=h,
            bk2=bk2,
            e0=e0,
            count=count,
            active_clamped=active_clamped,
            transfers=transfers,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
            opt=opt,
        )
        cw = h // ar_spec.n
        all_reduce.epilogue_staged(
            ar_spec,
            rank,
            n_valid,
            out_ref,
            ar_scr,
            stage_all=lambda: _stage_partial(
                owner_ref, shared_ref, out_ref, n_valid, routed_scale
            ),
            stage_chunk=lambda t, rows, nv: _stage_partial_chunk(
                owner_ref, shared_ref, out_ref, t, cw, rows, nv, routed_scale, opt
            ),
            stage_piece=lambda t, c_off, c_w, rows, nv: _stage_partial_piece(
                owner_ref,
                shared_ref,
                out_ref,
                t,
                cw,
                c_off,
                c_w,
                rows,
                nv,
                routed_scale,
                opt,
            ),
        )
        return
    if not opt:
        _quantize_blocks_f32(x_ref[...], xq_ref, xs_ref)

    expert_columns = lax.broadcasted_iota(jnp.int32, wtab_ref.shape, 1)
    lanes = xs_ref.shape[-1]
    cols = g * two_i
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)

    def gate_up(slot):
        acc = None if opt else jnp.zeros((m, cols), jnp.float32)
        for b in range(h // _Q_BLOCK):
            wb = pltpu.bitcast(
                w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), :], FP4
            ).astype(FP8)
            s1_b = s1_ref[slot, b, :, :]
            part = jnp.matmul(
                xq_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK],
                wb,
                preferred_element_type=jnp.float32,
            )
            if opt:
                xs_b = jnp.broadcast_to(xs_ref[:, b : b + 1], (m, cols))
            else:
                xs_b = jnp.concatenate([xs_ref[b]] * (cols // lanes), axis=1)
            term = part * xs_b * s1_b
            acc = term if acc is None else acc + term
        return acc

    # opt: a small routing table read once, outside the expert loop.
    wtab_val = wtab_ref[...] if opt and m <= 32 else None

    def finish_one(j, slot, k: int, ak):
        e = active_clamped(j)
        coeff = jnp.where(
            j < count,
            jnp.sum(
                jnp.where(
                    expert_columns == (e if opt else e0 + e),
                    wtab_ref[...] if wtab_val is None else wtab_val,
                    0.0,
                ),
                axis=1,
                keepdims=True,
            ),
            0.0,
        )
        act = jax.nn.silu(ak[:, :i]) * ak[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            n1 = n0 + width
            acc2 = None if opt else jnp.zeros((m, width), jnp.float32)
            for c in range(i // bk2):
                wb2 = pltpu.bitcast(
                    w2_ref[
                        slot,
                        k,
                        pl.ds(c * rows2_u32, rows2_u32),
                        pl.ds(n0, width),
                    ],
                    FP4,
                ).astype(FP8)
                part2 = jnp.matmul(
                    mq[:, c * bk2 : (c + 1) * bk2],
                    wb2,
                    preferred_element_type=jnp.float32,
                )
                term2 = part2 * s2_ref[slot, k, c, :, n0:n1]
                acc2 = term2 if acc2 is None else acc2 + term2
            owner_ref[:, n0:n1] += acc2 * ms

    def finish_group(q, slot, acc1):
        for k in range(g):
            finish_one(q * g + k, slot, k, acc1[:, k * two_i : (k + 1) * two_i])

    def ring_step(step, acc1, refill: bool):
        nxt = step + 1
        for copy in transfers(nxt):
            copy.wait()
        acc1_next = gate_up(nxt % nb)
        finish_group(step, step % nb, acc1)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return acc1_next

    @(pl.when(n_main > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        n_refill = jnp.maximum(n_main - nb, 0)
        acc1 = lax.fori_loop(
            0, n_refill, lambda s, a: ring_step(s, a, True), gate_up(0)
        )
        acc1 = lax.fori_loop(
            n_refill, n_main - 1, lambda s, a: ring_step(s, a, False), acc1
        )
        finish_group(n_main - 1, (n_main - 1) % nb, acc1)

    @(_unused if fast else pl.when(n_main > 0))
    def run_experts():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def group_body(step, acc1):
            nxt = step + 1
            for copy in transfers(nxt):
                copy.wait()
            acc1_next = gate_up(nxt % nb)
            finish_group(step, step % nb, acc1)

            @pl.when(step + nb < n_main)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        acc1 = lax.fori_loop(0, n_main - 1, group_body, gate_up(0))
        finish_group(n_main - 1, (n_main - 1) % nb, acc1)

    if opt and ar_spec.rs_pair_rows:
        cw = h // ar_spec.n
        all_reduce.epilogue_staged(
            ar_spec,
            rank,
            n_valid,
            out_ref,
            ar_scr,
            stage_all=lambda: _stage_partial(
                owner_ref, shared_ref, out_ref, n_valid, routed_scale
            ),
            stage_chunk=lambda t, rows, nv: _stage_partial_chunk(
                owner_ref, shared_ref, out_ref, t, cw, rows, nv, routed_scale, opt
            ),
        )
        return
    all_reduce.epilogue(
        ar_spec,
        rank,
        n_valid,
        _combine(owner_ref[...], shared_ref[...], routed_scale),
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
        "split_meta",
        "w2_n_chunk",
        "ag_pairs",
        "exchange_pieces",
        "compact",
        "rs_pairs",
        "ar_flat_opt",
        "ar_hop_xor",
        "ar_small_fold",
        "ar_fp_pieces",
        "opt",
    ),
)
def moe_tp_decode_nvfp4(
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
    split_meta: bool = True,
    w2_n_chunk: int = _W2_N_CHUNK,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    compact: bool = False,
    rs_pairs: int = 0,
    ar_flat_opt: bool = False,
    ar_hop_xor: int = 0,
    ar_small_fold: bool = False,
    ar_fp_pieces: int = 1,
    opt: bool = False,
):
    """The layer's bf16 [N, D] output, summed over the n_ranks TP/EPxTP mesh.

    Args:
      x: [N, D] bf16 hidden states (identical across ranks).
      scores: [N, E] f32 router scores (sigmoid of logits).
      bias: [E] f32 e_score_correction_bias.
      n_valid: int32 scalar, rows [0, n_valid) are real tokens (identical across
        ranks).
      rank: int32 scalar, this device's index in the 1-D mesh of n_ranks.
      w13, w2: [El, D, 2I] / [El, I, D] float4_e2m1fn K-major routed weights for
        global experts [experts_start, experts_start + El).
      s13, s2: [El, D // 512, 1, 2I] / [El, B2, 1, D] f32 output-side block
        scales.
      shared_w13, shared_w2: [D, 2Fs] / [Fs, D] fp8 shared-expert weights;
        shared_s13, shared_s2: [2Fs] / [D] f32 per-channel scales.
      experts_start: int32 scalar, first global expert id on this rank (0 under
        plain TP).
      routed_scale: routed_scaling_factor, exact in bf16.
      topk: experts selected per token.
      n_ranks: mesh size (TP ranks or EP * TP ranks).
      fast: hardware-scheduled fast path (packed-key routing, vector compaction,
        unpredicated ring priming/refill).
      hbm_operands: constrain the 8 weight/scale operands to HBM.
      split_meta: pass n_valid, rank, experts_start as three int32[1] scalar
        prefetch buffers rather than one stacked int32[3].
      w2_n_chunk: output-column tile width for the w2 down projection.
      ag_pairs: the all-reduce's trim and full paths that exchange at least
        this many rows all-gather by chip pairs (0: none); needs mesh
        indices 2i and 2i + 1 on one chip (all_reduce.check_chip_pairs).
      exchange_pieces: the all-reduce's trim and full paths that exchange at
        least this many rows exchange by lane-group piece (0: none).
      compact: the compact schedule (module docstring), the same output bits
        for finite routed weights and scales; needs one expert per ring slot.
      rs_pairs: the all-reduce's trim and full paths that exchange at least
        this many rows reduce-scatter and all-gather by chip pairs (0: none);
        needs mesh indices 2i and 2i + 1 on one chip.
      ar_flat_opt, ar_hop_xor, ar_small_fold, ar_fp_pieces:
        all_reduce.make_spec's flat_opt, hop_xor, small_fold and fp_pieces.
      opt: the optimized schedule (module docstring).

    Returns:
      bf16(sum over ranks of shared + routed_scale * routed), rows >= n_valid
      identically +0.0.
    """
    if not exact_in_bf16(routed_scale):
        raise ValueError(f"routed_scale {routed_scale!r} is not exact in bf16")
    m, h = x.shape
    experts, i, _ = w2.shape
    b13 = s13.shape[1]
    b2 = s2.shape[1]
    bk2 = i // b2
    num_experts = scores.shape[1]
    shared_inter = shared_w2.shape[0]
    info = pltpu.get_tpu_info()
    if w2_n_chunk <= 0 or w2_n_chunk % info.num_lanes != 0:
        raise ValueError(
            f"w2_n_chunk {w2_n_chunk} must be positive and a multiple of "
            f"{info.num_lanes}"
        )
    ar_spec = all_reduce.make_spec(
        n_ranks,
        m,
        h,
        ag_pairs,
        exchange_pieces,
        rs_pairs,
        flat_opt=ar_flat_opt,
        hop_xor=ar_hop_xor,
        small_fold=ar_small_fold,
        fp_pieces=ar_fp_pieces,
    )
    g = group_size(i, experts)
    if compact and (g != 1 or b13 > info.num_lanes):
        raise ValueError(
            f"compact needs one expert per ring slot and <= {info.num_lanes} "
            f"x blocks, got group {g} and {b13} blocks"
        )
    plan = _vmem_plan(
        m,
        h,
        i,
        b13,
        b2,
        g,
        num_experts,
        shared_inter,
        info,
        ar_spec,
        compact=compact,
        local_experts=experts,
        opt=opt,
    )
    if plan is None:
        raise ValueError(
            "moe_tp_decode_nvfp4 does not fit VMEM; check can_use_moe_tp_decode_nvfp4"
        )
    _, limit = plan
    nb = _NUM_BUFFERS
    lanes = info.num_lanes
    e_pad = pl.cdiv(num_experts, lanes) * lanes
    padded_active = max(1, pl.cdiv(experts, g) * g)
    # compact: x's routed copy as f32 with one dummy 8-row group past row m, as
    # in its block scales (lane-packed, block k in lane k) and the routing
    # table; owner_ref has _COMPACT_FIXED_ROWS dummy rows.
    rows = m + _GROUP if compact else m
    w_loc = _compact_table_width(experts, lanes)
    wtab_w = w_loc if opt else e_pad
    if compact:
        tab_shape = (_COMPACT_ROWS + 1, w_loc)
        # opt: x's FP8 values 2 per uint32; the slab holds slot weights.
        x_w, x_dtype = (h // 2, jnp.uint32) if opt else (h, jnp.float32)
        xq_scr = pltpu.VMEM((rows, x_w), x_dtype)
        xs_scr = pltpu.VMEM((rows, lanes), jnp.float32)
        owner_rows = m + _COMPACT_FIXED_ROWS
        compact_scratch = [
            pltpu.VMEM(tab_shape, jnp.int32),  # slot table
            pltpu.SMEM(tab_shape, jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.VMEM((_COMPACT_ROWS, x_w), x_dtype),  # slab: x
            pltpu.VMEM((_COMPACT_ROWS, lanes), jnp.float32),  # slab: scales
            pltpu.VMEM((_COMPACT_ROWS, wtab_w), jnp.float32),  # slab: routing
            pltpu.VMEM((_COMPACT_ROWS, h), jnp.float32),  # slab: results
        ]
    else:
        xq_scr = pltpu.VMEM((m, h), FP8)
        xs_scr = pltpu.VMEM(
            (m, lanes) if opt else (h // _Q_BLOCK, m, lanes), jnp.float32
        )
        owner_rows = m
        compact_scratch = []
    scores = scores.astype(jnp.float32)
    bias = bias.astype(jnp.float32)
    if e_pad != num_experts:
        scores = jnp.pad(scores, ((0, 0), (0, e_pad - num_experts)))
        bias = jnp.pad(bias, (0, e_pad - num_experts), constant_values=-jnp.inf)
    if split_meta:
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
    s13_4d = s13[:, :, None, :] if s13.ndim == 3 else s13
    s2_4d = s2[:, :, None, :] if s2.ndim == 3 else s2
    if s13_4d.shape != (experts, b13, 1, 2 * i) or s2_4d.shape != (
        experts,
        b2,
        1,
        h,
    ):
        raise ValueError(
            f"Expected 4D scale shapes {(experts, b13, 1, 2 * i)} and "
            f"{(experts, b2, 1, h)}, got {s13.shape} and {s2.shape}"
        )
    weights = (
        w13,
        w2,
        s13_4d,
        s2_4d,
        shared_w13,
        shared_s13.reshape(1, 2 * shared_inter),
        shared_w2,
        shared_s2.reshape(1, h),
    )
    if hbm_operands:
        weights = tuple(
            pltpu.with_memory_space_constraint(w, pltpu.HBM) for w in weights
        )
    return pl.pallas_call(
        functools.partial(
            _split_entry if split_meta else _kernel,
            local_experts=experts,
            group=g,
            bk2=bk2,
            topk=topk,
            routed_scale=float(routed_scale),
            ar_spec=ar_spec,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
            compact=compact,
            opt=opt,
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(metas),
            in_specs=[vmem, vmem, vmem, *[hbm] * 8],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((nb, h // _PACK4, g * 2 * i), jnp.uint32),
                pltpu.VMEM((nb, g, i // _PACK4, h), jnp.uint32),
                pltpu.VMEM((nb, b13, 1, g * 2 * i), jnp.float32),
                pltpu.VMEM((nb, g, b2, 1, h), jnp.float32),
                pltpu.VMEM((h, 2 * shared_inter), FP8),
                pltpu.VMEM((1, 2 * shared_inter), jnp.float32),
                pltpu.VMEM((shared_inter, h), FP8),
                pltpu.VMEM((1, h), jnp.float32),
                pltpu.VMEM((m, h), FP8),
                xq_scr,
                xs_scr,
                pltpu.VMEM((owner_rows, h), jnp.float32),
                pltpu.VMEM((m, h), jnp.float32),
                pltpu.VMEM((rows, wtab_w), jnp.float32),
                pltpu.VMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((padded_active,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4 * g)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.DMA((1,)),
                *compact_scratch,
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
            split_meta,
            w2_n_chunk,
            ar_spec.pair_rows,
            ar_spec.piece_rows,
            compact,
            ar_spec.rs_pair_rows,
            ar_spec.flat_opt,
            ar_spec.hop_xor,
            ar_spec.small_fold,
            ar_spec.fp_pieces,
            opt,
        ),
    )(
        *metas,
        x,
        scores,
        bias.reshape(1, e_pad),
        *weights,
    )
