# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 W4A8 decode MoE layer of one TP or EPxTP rank in one pallas_call.

Follows the single-program structure of ``moe_tp_decode.kernel`` (reusing its
in-kernel ``all_reduce``, ``_route`` / ``_route_fast``, ``_compact_vector``,
online-FP8 ``_shared_expert`` and ``_combine``) while replacing the routed
expert weight ring with grouped whole-expert FP4 slots:

  1. Routed ``w13 [El, H, 2I]`` and ``w2 [El, I, H]`` (``float4_e2m1fn``) are
     viewed in HBM as ``uint32 [El, H // 8, 2I]`` and ``uint32 [El, I // 8, H]``
     (8 K-rows per 32-bit word) and streamed whole into an ``nb``-slot VMEM
     ring (``nb = 4`` for ``TP8`` and ``EP2xTP4``, stepping down to ``3`` / ``2``
     when wider ``I`` requires it, e.g. ``EP4xTP2``).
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

Row-gathered schedule (``row_gather``, ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER``):
with top-8 of 256 experts a local expert holds ~``M / 32`` routed rows, so the
dense schedule spends most MXU and epilogue work on rows whose coefficient is
0. After routing, the vector units list for every routing column the 8-row
groups holding a row with a nonzero weight there (``_store_group_table``), and
the list travels to SMEM while the shared expert runs. The ring, its DMAs and
its expert order are unchanged; each expert of a slot then runs BOTH matmuls
on its listed groups only, ``_rg_batch_groups(M)`` groups (32 rows, one FP8
sublane tile) per batch: the batch's rows of ``x`` (FP8 values kept as exact
``f32``, so 8-row groups load at any multiple of 8), of its block scales and
of the routing table are gathered, the gate_up chain, SiLU, row scale, FP8
rounding and down chain run on the batch, and each row is added back into
``owner_ref``. The first batch of each expert is straight-line code (its
gate_up issued one ring item ahead, as in the dense schedule); an expert whose
rows span more groups runs the rest in a loop before the next expert. Every
gathered row gets the dense schedule's ops in the same order (an MXU dot row
depends on its own LHS row only), and each ``owner_ref`` element receives the
same additions in the same expert order; a row left out has a zero
coefficient and would only add ``+-0`` to an accumulator that starts at
``+0``, so the output bits are the same for finite routed weights and scales.
Kernel names gain ``-rg``.

Compact schedule (``compact``, ``TPU_MOE_TP_DECODE_NVFP4_COMPACT``; one expert
per ring slot): each 32-row gathered pass of the row-gathered schedule costs
about as much as streaming one expert's weights from HBM, because widening
FP4 to FP8 and pushing the expert's whole ``w13`` and ``w2`` through the MXU
dominates a pass whatever its row count, so an expert whose routed rows span
more than four 8-row groups (most of them at 128 rows and more, where the
row-gathered schedule runs a second and third pass) is computed at two to
three times its HBM time. The compact schedule gives every active expert ONE
pass over its routed rows themselves: after routing, the vector units list for
every local expert the rows routed to it, ascending (``_store_slot_table``,
up to ``_COMPACT_ROWS`` = 32 per expert), and the list travels to SMEM while
the shared expert runs. Each ring item gathers its expert's rows of ``x`` (the
FP8 values kept as exact ``f32``), of their block scales and of the routing
table into a 32-row slab, runs the gate_up chain, SiLU, row scale, FP8
rounding and down chain on the slab, and adds each result row into its
``owner_ref`` row. The first ``compact_fixed_rows(m)`` rows are gathered and
scattered by straight-line code inside the pipelined block (absent rows read
the zero dummy group and write distinct dummy owner rows), so the row copies
share the bundles of the MXU-bound weight pass; the rest run in short loops.
An expert routed more than 32 rows runs the dense schedule's gate_up and
finish over all rows instead (the slab pass discards it). Every routed row
gets the dense schedule's ops in the same order and each ``owner_ref``
element receives the same additions in the same expert order, so the output
bits are the same for finite routed weights and scales. The combine is
staged into the output one column block at a time and handed to
``all_reduce.epilogue_staged`` (same exchange and bits), so no ``[m, h]``
temporary is live and the deeper ring fits VMEM at 192 rows. Kernel names
gain ``-cp``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import (
    _GATHER,
    _GROUP,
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
    _store_group_table,
    _unused,
    exact_in_bf16,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

FP4 = jnp.float4_e2m1fn
ROW_BUCKETS = (16, 32, 48, 64, 80, 96)
EXTENDED_ROW_BUCKETS = (*ROW_BUCKETS, 112, 128)
DP_ROW_BUCKETS = (*EXTENDED_ROW_BUCKETS, 144, 160, 176, 192)
# DP row counts the compact schedule also admits (its staged epilogue and
# slabs leave VMEM for 3 ring slots through 240 rows).
DP_COMPACT_ROW_BUCKETS = (*DP_ROW_BUCKETS, 208, 224, 240, 256)
_PACK4 = 8
_Q_BLOCK = 512
_H_ALIGN = 512
_W2_N_CHUNK = 2048
_GROUP_COLS = 1024
_MAX_GROUP = 4
_NUM_BUFFERS = 4
_RING_BUFFER_CANDIDATES = (4, 3, 2)
VMEM_HEADROOM = 1.25
VMEM_FRACTION = 0.875


def group_size(i: int, local_experts: int) -> int:
    """Experts grouped per gate/up dot slot (2 at I=256, 1 at I>=512)."""
    return min(_MAX_GROUP, local_experts, max(1, _GROUP_COLS // (2 * i)))


def _rg_batch_groups(m: int) -> int:
    """row_gather: 8-row groups per gathered batch (4 = 32 rows, one FP8
    sublane tile; all of them below 32 rows)."""
    return min(_GATHER, m // _GROUP)


def _rg_slots(m: int) -> int:
    """row_gather: group-table rows at m rows, the m / 8 groups rounded up to
    whole batches (the dummy group m / 8 fills the rest)."""
    gb = _rg_batch_groups(m)
    return pl.cdiv(m // _GROUP, gb) * gb


# compact: slot-table capacity (default slab height; an expert routed more than
# _COMPACT_ROWS rows takes the dense pass instead).
_COMPACT_ROWS = 32
_COMPACT_SLAB_CHOICES = (8, 16, 32)
# compact: VMEM the plan reserves for Mosaic's internal temporaries (routing,
# quantization, shared expert, slot table, slab chains) besides 1/4 of the
# fixed bytes; the ring slots are DMA targets read by loads and get none.
_COMPACT_TEMP_MIN = 4 << 20


def compact_fixed_rows(m: int, compact_rows: int = _COMPACT_ROWS) -> int:
    """compact: slab rows gathered and scattered by straight-line code in the
    pipelined block (the rest by a loop): ~2x-2.5x the mean rows routed to one
    expert at decode routing (m * topk / E, e.g. m / 32 for top-8 of 256, keeping
    8 rows through 128 tokens where P(n_e <= 8) >= 97.9%)."""
    return min(compact_rows, 8 if m <= EXTENDED_ROW_BUCKETS[-1] else 16)


def _compact_table_width(local_experts: int, lanes: int) -> int:
    """compact: slot-table lanes (one per local expert, lane-padded)."""
    return pl.cdiv(local_experts, lanes) * lanes


def _split_entry(n_valid_ref, rank_ref, e0_ref, *refs, **kwargs):
    return _kernel(_Meta((n_valid_ref, rank_ref, e0_ref)), *refs, **kwargs)


def _carry_entry(*refs, entry, n_lead):
    """``entry`` with ``carry`` copied from HBM into its VMEM output under it.

    refs: the ``n_lead`` scalar-prefetch and input refs, carry (HBM), out,
    carry_out (VMEM), the scratch refs, the copy's DMA semaphore.
    """
    carry_hbm, out_ref, carry_vmem = refs[n_lead : n_lead + 3]
    sem = refs[-1]
    copy = pltpu.make_async_copy(carry_hbm, carry_vmem, sem.at[0])
    copy.start()
    entry(*refs[:n_lead], out_ref, *refs[n_lead + 3 : -1])
    copy.wait()


def _shared_scratch_dtype(m: int):
    """Above 128 rows, stage the shared-expert output in bf16 (which _combine
    immediately rounds to anyway)."""
    return jnp.bfloat16 if m > EXTENDED_ROW_BUCKETS[-1] else jnp.float32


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
    nb: int = _NUM_BUFFERS,
    row_gather: bool = False,
    compact: bool = False,
    local_experts: int = 0,
    compact_rows: int = _COMPACT_ROWS,
    compact_tab_rows: int = _COMPACT_ROWS,
    local_wtab: bool = False,
    vpu_opt: bool = False,
    dense_staged: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
):
    """(need_bytes, vmem_limit_bytes), or None if limit exceeds budget.

    row_gather: x's routed copy holds its FP8 values as f32 and, like its
    block scales, owner_ref and the routing table, one dummy 8-row group past
    the m rows; plus the group table (VMEM side).
    compact: _vmem_plan_compact.
    """
    if compact:
        return _vmem_plan_compact(
            m,
            h,
            i,
            b13,
            b2,
            num_experts,
            shared_inter,
            info,
            spec,
            nb,
            local_experts,
            compact_rows=compact_rows,
            compact_tab_rows=compact_tab_rows,
            local_wtab=local_wtab,
            wslot_opt=wslot_opt,
            fuse_shared_owner=fuse_shared_owner,
            compact_xq_u32=compact_xq_u32,
        )
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    lanes = info.num_lanes
    e_pad = pl.cdiv(num_experts, lanes) * lanes
    wtab_w = (
        _compact_table_width(local_experts, lanes)
        if (local_wtab and not row_gather and local_experts > 0)
        else e_pad
    )
    f32, bf16, u32 = jnp.float32, jnp.bfloat16, jnp.uint32
    rows = m + _GROUP if row_gather else m
    use_fuse = fuse_shared_owner and not row_gather
    shared_shape = (8, lanes) if use_fuse else (m, h)
    shared_dt = bf16 if use_fuse else _shared_scratch_dtype(m)
    xs_bytes = (
        t((rows, lanes), f32)
        if (vpu_opt and not row_gather)
        else t((h // _Q_BLOCK, rows, lanes), f32)
    )
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + t((rows, h), f32 if row_gather else FP8)  # xq (also sxq when dense)
        + xs_bytes  # xs
        + t((rows, h), f32)  # owner
        + t(shared_shape, shared_dt)  # shared
        + t((rows, wtab_w), f32)  # wtab
        + t((4, e_pad), jnp.int32)  # hits_v
    )
    if row_gather:
        fixed += (
            t((m, h), FP8)  # sxq (per row; row_gather xq is f32)
            + t((_rg_slots(m) + 1, e_pad), jnp.int32)  # group table
        )
    elif fused_x_quant:
        fixed += t((m, h), FP8)  # dedicated sxq so routed xq overlaps shared DMA
    slot = (
        t((h // _PACK4, group * 2 * i), u32)
        + t((group, i // _PACK4, h), u32)
        + t((b13, 1, group * 2 * i), f32)
        + t((group, b2, 1, h), f32)
    )
    use_staged = dense_staged and not row_gather and spec.fast_pairs
    ar_bytes = (
        all_reduce.staged_vmem_bytes(spec, info)
        if use_staged
        else all_reduce.vmem_bytes(spec, info)
    )
    need = fixed + nb * slot + ar_bytes
    if m > EXTENDED_ROW_BUCKETS[-1] and not use_staged:
        # all_reduce.vmem_bytes already budgets 2 * [m, h] f32 for epilogue
        # temporaries; avoid scaling that transient allowance a second time.
        ar_tmp = 2 * t((m, h), f32)
        limit = int((need - ar_tmp) * VMEM_HEADROOM) + ar_tmp
    else:
        limit = int(need * VMEM_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def _vmem_plan_compact(
    m,
    h,
    i,
    b13,
    b2,
    num_experts,
    shared_inter,
    info,
    spec,
    nb,
    local_experts,
    compact_rows: int = _COMPACT_ROWS,
    compact_tab_rows: int = _COMPACT_ROWS,
    local_wtab: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    compact_xq_u32: bool = False,
):
    """_vmem_plan of the compact schedule (one expert per slot): x's FP8
    values as f32 (or 2-per-u32 when compact_xq_u32), its block scales (lane k:
    block k), the routing table (each with the zero dummy group past row m),
    owner_ref (plus a dummy scatter row per straight-line slab row), sxq, the
    slot table and the four slabs. The epilogue is staged
    (all_reduce.staged_vmem_bytes). The limit adds the VMEM_HEADROOM share of
    the bytes outside the ring (at least _COMPACT_TEMP_MIN) for Mosaic's
    temporaries."""
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    lanes = info.num_lanes
    e_pad = pl.cdiv(num_experts, lanes) * lanes
    w_loc = _compact_table_width(local_experts, lanes)
    wtab_w = w_loc if local_wtab else e_pad
    f32, bf16, u32 = jnp.float32, jnp.bfloat16, jnp.uint32
    rows = m + _GROUP
    r = compact_rows
    fx = compact_fixed_rows(m, r)
    w_slab_shape = (compact_tab_rows, w_loc) if wslot_opt else (r, wtab_w)
    shared_shape = (8, lanes) if fuse_shared_owner else (m, h)
    shared_dt = bf16 if fuse_shared_owner else _shared_scratch_dtype(m)
    xq_bytes = t((rows, h // 2), u32) if compact_xq_u32 else t((rows, h), f32)
    sx_bytes = t((r, h // 2), u32) if compact_xq_u32 else t((r, h), f32)
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + xq_bytes  # xq: FP8 values as f32 or 2x-packed u32
        + t((rows, lanes), f32)  # xs: block k's scale in lane k
        + t((m + fx, h), f32)  # owner + dummy scatter rows
        + t(shared_shape, shared_dt)  # shared
        + t((rows, wtab_w), f32)  # wtab
        + t((4, e_pad), jnp.int32)  # hits_v
        + t((m, h), FP8)  # sxq
        + t((compact_tab_rows + 1, w_loc), jnp.int32)
        + sx_bytes  # slab x
        + t((r, h), f32)  # slab y
        + t((r, lanes), f32)  # slab scales
        + t(w_slab_shape, f32)  # slab routing rows / pre-gathered slot weights
        + all_reduce.staged_vmem_bytes(spec, info)
    )
    slot = (
        t((h // _PACK4, 2 * i), u32)
        + t((1, i // _PACK4, h), u32)
        + t((b13, 1, 2 * i), f32)
        + t((1, b2, 1, h), f32)
    )
    need = fixed + nb * slot
    limit = need + max(_COMPACT_TEMP_MIN, int(fixed * (VMEM_HEADROOM - 1)))
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def _select_vmem_plan(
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
    row_gather: bool = False,
    compact: bool = False,
    local_experts: int = 0,
    compact_rows: int = _COMPACT_ROWS,
    compact_tab_rows: int = _COMPACT_ROWS,
    local_wtab: bool = False,
    vpu_opt: bool = False,
    dense_staged: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
) -> tuple[int, int, int] | None:
    """Return ``(nb, need_bytes, vmem_limit_bytes)`` for the deepest ring in
    ``_RING_BUFFER_CANDIDATES`` that fits within the VMEM fraction, or ``None``."""
    for nb in _RING_BUFFER_CANDIDATES:
        plan = _vmem_plan(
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
            nb=nb,
            row_gather=row_gather,
            compact=compact,
            local_experts=local_experts,
            compact_rows=compact_rows,
            compact_tab_rows=compact_tab_rows,
            local_wtab=local_wtab,
            vpu_opt=vpu_opt,
            dense_staged=dense_staged,
            wslot_opt=wslot_opt,
            fuse_shared_owner=fuse_shared_owner,
            fused_x_quant=fused_x_quant,
            compact_xq_u32=compact_xq_u32,
        )
        if plan is not None:
            return nb, plan[0], plan[1]
    return None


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
    nb: int = _NUM_BUFFERS,
    pair_rows: int = 0,
    piece_rows: int = 0,
    rs_pair_rows: int = 0,
    wire: str = "bf16",
    ar_fast_pairs: bool = False,
    row_gather: bool = False,
    compact: bool = False,
    compact_rows: int = _COMPACT_ROWS,
    tag_extra: str = "",
) -> str:
    g = group_size(i, experts)
    name = (
        f"moe_tp_decode_nvfp4-e_{experts}-m_{m}-h_{h}-i_{i}-g_{g}"
        f"-fs_{shared_inter}-nb_{nb}-n_{n_ranks}"
    )
    if w2_n_chunk != _W2_N_CHUNK:
        name += f"-nc_{w2_n_chunk}"
    if split_meta:
        name += "-sm"
    if num_experts is not None and num_experts != experts:
        name += f"-ne_{num_experts}"
    if rs_pair_rows:
        tag = (
            f"-rspairs_{rs_pair_rows}"
            if wire == "bf16"
            else f"-rspairs_{rs_pair_rows}_{wire}"
        )
        if ar_fast_pairs:
            tag += "_fp"
        name += tag
    if pair_rows:
        name += f"-pairs_{pair_rows}"
    if piece_rows:
        name += f"-pieces_{piece_rows}"
    if fast:
        name += "-fast"
    if compact:
        name += "-cp" if compact_rows == _COMPACT_ROWS else f"-cp{compact_rows}"
    elif row_gather:
        name += "-rg"
    if tag_extra:
        name += tag_extra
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
    rs_pairs: int = 0,
    ar_wire: str = "bf16",
    ar_fast_pairs: bool = False,
    ar_fp_opt: bool = False,
    ar_hop_xor: int = 0,
    ar_fp_pieces: int = 1,
    ar_s1_pieces: bool = False,
    ar_flat_opt: bool = False,
    ar_small_fold: str = "",
    row_buckets: tuple[int, ...] = ROW_BUCKETS,
    row_gather: bool = False,
    compact: bool = False,
    compact_rows: int = _COMPACT_ROWS,
    compact_tab_rows: int = _COMPACT_ROWS,
    local_wtab: bool = False,
    vpu_opt: bool = False,
    dense_staged: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    hoist_wtab: bool = False,
    fast_tail: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
) -> bool:
    """Trace-time admission for the NVFP4 W4A8 TP/EPxTP decode kernel
    (``row_gather``: its row-gathered schedule; ``compact``: its compact
    schedule, which needs one expert per ring slot)."""
    info = pltpu.get_tpu_info()
    if info.num_cores != 1 or not info.is_matmul_supported(FP8, FP8):
        return False
    if w2_n_chunk <= 0 or w2_n_chunk % info.num_lanes != 0:
        return False
    if compact and compact_rows not in _COMPACT_SLAB_CHOICES:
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
    if m not in row_buckets or scores.shape != (m, num_experts):
        return False
    if (row_gather or compact) and m % _GROUP:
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
    del hoist_wtab, fast_tail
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
            fp_opt=ar_fp_opt,
            hop_xor=ar_hop_xor,
            fp_pieces=ar_fp_pieces,
            s1_pieces=ar_s1_pieces,
            flat_opt=ar_flat_opt,
            small_fold=ar_small_fold,
        )
    except ValueError:
        return False
    g = group_size(i, experts)
    use_local_wtab = local_wtab and not row_gather
    use_fuse_shared = fuse_shared_owner and not row_gather
    use_fused_x_quant = fused_x_quant and not row_gather
    use_compact_xq_u32 = compact_xq_u32 and compact
    tab_rows = (
        pl.cdiv(max(compact_tab_rows, compact_rows), compact_rows) * compact_rows
        if compact
        else compact_tab_rows
    )
    plan = _select_vmem_plan(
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
        row_gather=row_gather,
        compact=compact,
        local_experts=experts,
        compact_rows=compact_rows,
        compact_tab_rows=tab_rows,
        local_wtab=use_local_wtab,
        vpu_opt=vpu_opt,
        dense_staged=dense_staged,
        wslot_opt=wslot_opt,
        fuse_shared_owner=use_fuse_shared,
        fused_x_quant=use_fused_x_quant,
        compact_xq_u32=use_compact_xq_u32,
    )
    return plan is not None


def _store_local_wtab(wtab_full, e0, local, wtab_main_ref):
    """Store columns [e0, e0 + local) of `wtab_full [m, e_pad]` into
    `wtab_main_ref [m, w]` without an MXU window matmul when `e0 % w == 0`."""
    rows, e_pad = wtab_full.shape
    w = wtab_main_ref.shape[1]
    if e_pad == w and local == w:
        wtab_main_ref[...] = wtab_full
        return
    f32 = jnp.float32
    if e_pad % w == 0 and e_pad // w <= 8:
        out = jnp.zeros((rows, w), f32)
        for b in range(e_pad // w):
            out = jnp.where(e0 == b * w, wtab_full[:, b * w : (b + 1) * w], out)
        if local < w:
            dst = lax.broadcasted_iota(jnp.int32, (1, w), 1)
            out = jnp.where(dst < local, out, 0.0)
        wtab_main_ref[...] = out

        @pl.when(lax.rem(e0, w) != 0)
        def _unaligned():
            src = lax.broadcasted_iota(jnp.int32, (e_pad, w), 0)
            dst = lax.broadcasted_iota(jnp.int32, (e_pad, w), 1)
            window = jnp.where(
                jnp.logical_and(src == dst + e0, dst < local), 1.0, 0.0
            )
            wtab_main_ref[...] = jnp.dot(
                wtab_full, window, preferred_element_type=f32
            )
    else:
        src = lax.broadcasted_iota(jnp.int32, (e_pad, w), 0)
        dst = lax.broadcasted_iota(jnp.int32, (e_pad, w), 1)
        window = jnp.where(jnp.logical_and(src == dst + e0, dst < local), 1.0, 0.0)
        wtab_main_ref[...] = jnp.dot(wtab_full, window, preferred_element_type=f32)


def _compact_vector_local(wtab_loc):
    """`_compact_vector` on an already-sliced local routing table `[m, w]`
    (zero MXU window matmul)."""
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
    """`_route_fast` with a single post-loop `wsum` reduction (9 cross-lane
    reductions instead of 16; sums the top-k picked scores once in column order)."""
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
    km = None
    for _ in range(topk):
        km = jnp.max(key, axis=1, keepdims=True)
        key = jnp.where(key == km, 0.0, key)
    chosen = key == 0.0
    picked_scores = jnp.where(chosen, scores, 0.0)
    wsum = jnp.sum(picked_scores, axis=1, keepdims=True)
    denom = jnp.where(wsum < SUM_FLOOR, SUM_FLOOR, wsum)
    w = (picked_scores / denom).astype(jnp.bfloat16)
    valid = lax.broadcasted_iota(jnp.int32, (rows, n), 0) < n_valid
    assert km is not None
    last_bits = lax.bitcast_convert_type(km, jnp.int32)
    beyond = last_bits < KEY_BASE + (1 << lb)
    valid_row = lax.broadcasted_iota(jnp.int32, (rows, 1), 0) < n_valid
    bad = jnp.where(jnp.logical_and(valid_row, beyond), 1.0, 0.0)
    flag = jnp.max(bad, axis=0, keepdims=True)
    return jnp.where(jnp.logical_and(chosen, valid), w.astype(jnp.float32), 0.0), flag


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


def _quantize_blocks_dense_packed_f32(x, q_ref, scale_ref):
    """`_quantize_blocks_f32` storing block k's scale in lane k of `scale_ref [m, lanes]`."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    lane = lax.broadcasted_iota(jnp.int32, (m, lanes), 1)
    scales = jnp.zeros((m, lanes), jnp.float32)
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[:, k : k + _Q_BLOCK] = (block * inv).astype(FP8)
        scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
    scale_ref[...] = scales


def _quantize_blocks_rows_f32(x, q_ref, scale_ref):
    """``_quantize_blocks_f32`` for the row-gathered schedule: the same FP8
    values, stored as (exact) f32 in ``q_ref [m + 8, h]`` so that any 8-row
    group loads as whole f32 tiles; rows ``m ..`` (the dummy group) of
    ``q_ref`` and of ``scale_ref [h / 512, m + 8, lanes]`` are zero."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    extra = q_ref.shape[0] - m
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[pl.ds(0, m), k : k + _Q_BLOCK] = (
            (block * inv).astype(FP8).astype(jnp.float32)
        )
        scale_ref[k // _Q_BLOCK, pl.ds(0, m), :] = jnp.broadcast_to(scale, (m, lanes))
    q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h), jnp.float32)
    scale_ref[:, pl.ds(m, extra), :] = jnp.zeros(
        (scale_ref.shape[0], extra, lanes), jnp.float32
    )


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


def _pack_xq_block_u32(q_fp8):
    """Pack a `[rows, 512]` FP8 block losslessly into `[rows, 256]` uint32 via
    exact IEEE-754 f32 hi16/lo16 halves (compatible with any `rows % 8 == 0`)."""
    half = _Q_BLOCK // 2
    q_f32 = q_fp8.astype(jnp.float32)
    hi_u32 = lax.bitcast_convert_type(q_f32[:, :half], jnp.uint32)
    lo_u32 = lax.bitcast_convert_type(q_f32[:, half:], jnp.uint32)
    return (hi_u32 & jnp.uint32(0xFFFF0000)) | (lo_u32 >> jnp.uint32(16))


def _unpack_xq_block_u32(u):
    """Unpack a `[rows, 256]` uint32 block back to exact `[rows, 512]` FP8."""
    hi = lax.bitcast_convert_type(u & jnp.uint32(0xFFFF0000), jnp.float32).astype(FP8)
    lo = lax.bitcast_convert_type(u << jnp.uint32(16), jnp.float32).astype(FP8)
    return jnp.concatenate([hi, lo], axis=1)


def _quantize_blocks_compact_u32(x, q_ref, scale_ref):
    """`_quantize_blocks_compact_f32` storing pairs of 256-col FP8 halves in
    `q_ref [m + 8, h // 2]` uint32 (2x smaller VMEM & slab gather traffic)."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    extra = q_ref.shape[0] - m
    lane = lax.broadcasted_iota(jnp.int32, (m, lanes), 1)
    scales = jnp.zeros((m, lanes), jnp.float32)
    half = _Q_BLOCK // 2
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_fp8 = (block * inv).astype(FP8)
        q_ref[pl.ds(0, m), pl.ds(k // 2, half)] = _pack_xq_block_u32(q_fp8)
        scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
    scale_ref[pl.ds(0, m), :] = scales
    q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h // 2), jnp.uint32)
    scale_ref[pl.ds(m, extra), :] = jnp.zeros((extra, lanes), jnp.float32)


def _quantize_x_routed_and_shared(
    x_ref,
    q_ref,
    scale_ref,
    sxq_ref,
    *,
    compact: bool,
    compact_u32: bool,
    dense_packed: bool,
):
    """Quantize `x_ref [m, h]` for both routed (`q_ref`, `scale_ref`) and shared
    (`sxq_ref`, returning `sxs [m, 1] f32`) in 512/256-col VREG-resident tiles,
    reusing the 12 blockwise `abs_max` reductions for `sxs` and avoiding any
    full `[m, h] f32` temporary VMEM spill."""
    m, h = x_ref.shape
    lanes = scale_ref.shape[-1]
    use_lane_pack = compact or dense_packed
    lane = lax.broadcasted_iota(jnp.int32, (m, lanes), 1) if use_lane_pack else None
    scales = jnp.zeros((m, lanes), jnp.float32) if use_lane_pack else None
    half = _Q_BLOCK // 2
    row_abs_max = None
    for k in range(0, h, _Q_BLOCK):
        xb = x_ref[:, k : k + _Q_BLOCK]
        block = xb.astype(jnp.float32)
        bmax = jnp.max(jnp.abs(block), axis=1, keepdims=True)
        bmax_bf16 = bmax.astype(jnp.bfloat16)
        row_abs_max = (
            bmax_bf16 if row_abs_max is None else jnp.maximum(row_abs_max, bmax_bf16)
        )
        scale = bmax / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_fp8 = (block * inv).astype(FP8)
        if compact:
            if compact_u32:
                q_ref[pl.ds(0, m), pl.ds(k // 2, half)] = _pack_xq_block_u32(q_fp8)
            else:
                q_ref[pl.ds(0, m), k : k + _Q_BLOCK] = q_fp8.astype(jnp.float32)
            scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
        else:
            q_ref[:, k : k + _Q_BLOCK] = q_fp8
            if dense_packed:
                scales = jnp.where(lane == k // _Q_BLOCK, scale, scales)
            else:
                scale_ref[k // _Q_BLOCK] = jnp.broadcast_to(scale, (m, lanes))
    if compact:
        extra = q_ref.shape[0] - m
        scale_ref[pl.ds(0, m), :] = scales
        if compact_u32:
            q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h // 2), jnp.uint32)
        else:
            q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h), jnp.float32)
        scale_ref[pl.ds(m, extra), :] = jnp.zeros((extra, lanes), jnp.float32)
    elif dense_packed:
        scale_ref[...] = scales

    assert row_abs_max is not None
    fp8_info = jnp.finfo(FP8)
    dtype_max = fp8_info.max.astype(jnp.float32)
    dtype_min = fp8_info.min.astype(jnp.float32)
    sxs = row_abs_max / dtype_max
    sxs = jnp.where(sxs == 0, 1.0, sxs)
    sub = 256 if h % 256 == 0 else 128
    for c in range(0, h, sub):
        sxq_ref[:, c : c + sub] = (
            (x_ref[:, c : c + sub] / sxs).clip(dtype_min, dtype_max).astype(FP8)
        )
    return sxs


def _store_slot_table(
    wtab,
    e0,
    local,
    tab_ref,
    *,
    is_local: bool = False,
    tri_opt: bool = False,
    wslot_ref=None,
):
    """compact: for every local expert e (lane e of ``tab_ref [R + 1, W]``
    int32, R = tab_ref.shape[0] - 1), the rows of ``wtab`` with a nonzero
    weight in column e0 + e (NaN counts, as in the finish's coefficient
    test), ascending, in rows [0, min(n_e, R)); the dummy row m in the other
    rows; n_e in row R. When `wslot_ref [R, W] f32` is given, also stores the
    exact routing weight of each slot (0 for j >= n_e or n_e > R)."""
    m, cols = wtab.shape
    w = tab_ref.shape[1]
    r = tab_ref.shape[0] - 1
    f32 = jnp.float32
    hit = jnp.where(wtab != 0, 1.0, 0.0)
    if is_local:
        loc = hit
        w_loc = wtab
    else:
        src = lax.broadcasted_iota(jnp.int32, (cols, w), 0)
        dst = lax.broadcasted_iota(jnp.int32, (cols, w), 1)
        window = jnp.where(jnp.logical_and(src == dst + e0, dst < local), 1.0, 0.0)
        loc = jnp.dot(hit, window, preferred_element_type=f32)  # [m, w] 0/1
        w_loc = None
        if wslot_ref is not None:
            if cols % w == 0 and cols // w <= 8:
                w_loc = jnp.zeros((m, w), f32)
                for b in range(cols // w):
                    w_loc = jnp.where(
                        e0 == b * w, wtab[:, b * w : (b + 1) * w], w_loc
                    )
                if local < w:
                    dst1 = lax.broadcasted_iota(jnp.int32, (1, w), 1)
                    w_loc = jnp.where(dst1 < local, w_loc, 0.0)
            else:
                w_loc = jnp.dot(wtab, window, preferred_element_type=f32)
    mp = pl.cdiv(m, 128) * 128
    loc_p = loc if mp == m else jnp.concatenate([loc, jnp.zeros((mp - m, w), f32)], 0)
    earlier = lax.broadcasted_iota(jnp.int32, (m, mp), 1) < lax.broadcasted_iota(
        jnp.int32, (m, mp), 0
    )
    rank = jnp.dot(jnp.where(earlier, 1.0, 0.0), loc_p, preferred_element_type=f32)
    n_e = jnp.sum(loc, axis=0, keepdims=True)  # [1, w]
    rows_f = lax.broadcasted_iota(jnp.int32, (m, w), 0).astype(f32)
    rank_masked = jnp.where(loc != 0, rank, -1.0)
    in_tab_col = n_e <= r
    for j in range(r):
        if tri_opt or wslot_ref is not None:
            r0 = (j // _GROUP) * _GROUP
            if r0 >= m:
                tab_ref[j : j + 1, :] = jnp.full((1, w), m, jnp.int32)
                if wslot_ref is not None:
                    wslot_ref[j : j + 1, :] = jnp.zeros((1, w), f32)
                continue
            sel = rank_masked[r0:] == float(j)
            rj = jnp.sum(jnp.where(sel, rows_f[r0:], 0.0), axis=0, keepdims=True)
            if wslot_ref is not None:
                wj = jnp.sum(jnp.where(sel, w_loc[r0:], 0.0), axis=0, keepdims=True)
                wslot_ref[j : j + 1, :] = jnp.where(
                    jnp.logical_and(n_e > j, in_tab_col), wj, 0.0
                )
        else:
            sel = jnp.logical_and(loc != 0, rank == float(j))
            rj = jnp.sum(jnp.where(sel, rows_f, 0.0), axis=0, keepdims=True)
        tab_ref[j : j + 1, :] = jnp.where(n_e > j, rj, float(m)).astype(jnp.int32)
    tab_ref[r : r + 1, :] = n_e.astype(jnp.int32)


def _shared_expert_exec(
    sxq_val,
    sxs,
    sw13_ref,
    ss13_ref,
    sw2_ref,
    ss2_ref,
    out_ref,
):
    """`_shared_expert` accepting an FP8 array `sxq_val` and storing directly
    into `out_ref` (initializing `owner_ref` in f32 when `fuse_shared_owner`)."""
    shared_inter = sw2_ref.shape[0]
    gu = jnp.dot(sxq_val, sw13_ref[...], preferred_element_type=jnp.float32)
    gu = (gu * sxs * ss13_ref[...]).astype(jnp.bfloat16).astype(jnp.float32)
    gate, up = gu[:, :shared_inter], gu[:, shared_inter:]
    act = jax.nn.silu(gate).astype(jnp.bfloat16).astype(jnp.float32) * up
    act_q, act_scale = quantize_block(
        act.astype(jnp.bfloat16), axis=1, target_dtype=FP8
    )
    y = jnp.dot(act_q, sw2_ref[...], preferred_element_type=jnp.float32)
    out_ref[...] = (y * act_scale * ss2_ref[...]).astype(out_ref.dtype)


def _stage_partial(
    owner_ref,
    shared_ref,
    out_ref,
    n_valid,
    routed_scale,
    *,
    fuse_shared: bool = False,
):
    """out_ref = _combine(owner rows [0, m), shared, routed_scale) with the rows
    >= clamp(n_valid, 0, m) +0, one _Q_BLOCK column block at a time: the store
    all_reduce.epilogue makes first (_masked), for epilogue_staged."""
    m, h = out_ref.shape
    nv = jnp.minimum(jnp.maximum(n_valid, 0), m)
    row = lax.broadcasted_iota(jnp.int32, (m, _Q_BLOCK), 0)
    r_own = slice(None) if m == owner_ref.shape[0] else pl.ds(0, m)
    r_sh = (
        None
        if fuse_shared
        else (slice(None) if m == shared_ref.shape[0] else pl.ds(0, m))
    )
    for c0 in range(0, h, _Q_BLOCK):
        cols = pl.ds(c0, _Q_BLOCK)
        if fuse_shared:
            part = owner_ref[r_own, cols]
        else:
            part = _combine(
                owner_ref[r_own, cols],
                shared_ref[r_sh, cols],
                routed_scale,
            ).astype(jnp.float32)
        out_ref[:, cols] = jnp.where(row < nv, part, 0.0).astype(out_ref.dtype)


def _stage_partial_chunk(
    owner_ref,
    shared_ref,
    out_ref,
    col_idx,
    cw,
    rows,
    nv,
    routed_scale,
    *,
    vpu_opt: bool = False,
    fuse_shared: bool = False,
):
    """Stage one `cw`-column chunk (`col_idx`) of `_stage_partial` for rows
    `[0, rows)` in sub-blocks <= 256 cols to keep VREG pressure bounded while
    overlapping combine with fast-pairs Stage-1 mate and Stage-2 RS DMAs."""
    sub = 256 if cw % 256 == 0 else 128
    r_own = slice(None) if rows == owner_ref.shape[0] else pl.ds(0, rows)
    r_sh = (
        None
        if fuse_shared
        else (slice(None) if rows == shared_ref.shape[0] else pl.ds(0, rows))
    )
    r_out = slice(None) if rows == out_ref.shape[0] else pl.ds(0, rows)
    if vpu_opt or fuse_shared:

        @pl.when(nv >= rows)
        def _full():
            for off in range(0, cw, sub):
                cols = pl.ds(pl.multiple_of(col_idx * cw + off, sub), sub)
                if fuse_shared:
                    out_ref[r_out, cols] = owner_ref[r_own, cols].astype(out_ref.dtype)
                else:
                    out_ref[r_out, cols] = _combine(
                        owner_ref[r_own, cols],
                        shared_ref[r_sh, cols],
                        routed_scale,
                    ).astype(out_ref.dtype)

        @pl.when(nv < rows)
        def _masked_rows():
            row = lax.broadcasted_iota(jnp.int32, (rows, sub), 0)
            for off in range(0, cw, sub):
                cols = pl.ds(pl.multiple_of(col_idx * cw + off, sub), sub)
                if fuse_shared:
                    part = owner_ref[r_own, cols]
                else:
                    part = _combine(
                        owner_ref[r_own, cols],
                        shared_ref[r_sh, cols],
                        routed_scale,
                    ).astype(jnp.float32)
                out_ref[r_out, cols] = jnp.where(row < nv, part, 0.0).astype(
                    out_ref.dtype
                )

        return
    row = lax.broadcasted_iota(jnp.int32, (rows, sub), 0)
    for off in range(0, cw, sub):
        cols = pl.ds(pl.multiple_of(col_idx * cw + off, sub), sub)
        part = _combine(
            owner_ref[r_own, cols],
            shared_ref[r_sh, cols],
            routed_scale,
        )
        out_ref[r_out, cols] = jnp.where(row < nv, part.astype(jnp.float32), 0.0).astype(
            out_ref.dtype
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
    *,
    vpu_opt: bool = False,
    fuse_shared: bool = False,
):
    """Stage columns `[col_idx * cw + c_off, col_idx * cw + c_off + c_w)` of
    `_stage_partial` for rows `[0, rows)` in sub-blocks <= 256 cols."""
    sub = 256 if (cw % 256 == 0 and c_off % 256 == 0 and c_w % 256 == 0) else 128
    r_own = slice(None) if rows == owner_ref.shape[0] else pl.ds(0, rows)
    r_sh = (
        None
        if fuse_shared
        else (slice(None) if rows == shared_ref.shape[0] else pl.ds(0, rows))
    )
    r_out = slice(None) if rows == out_ref.shape[0] else pl.ds(0, rows)

    def _col_slice(off: int):
        base = col_idx * cw + off
        aligned = base if isinstance(base, int) else pl.multiple_of(base, sub)
        return pl.ds(aligned, sub)

    if vpu_opt or fuse_shared:

        @pl.when(nv >= rows)
        def _full():
            for off in range(c_off, c_off + c_w, sub):
                cols = _col_slice(off)
                if fuse_shared:
                    out_ref[r_out, cols] = owner_ref[r_own, cols].astype(out_ref.dtype)
                else:
                    out_ref[r_out, cols] = _combine(
                        owner_ref[r_own, cols],
                        shared_ref[r_sh, cols],
                        routed_scale,
                    ).astype(out_ref.dtype)

        @pl.when(nv < rows)
        def _masked_rows():
            row = lax.broadcasted_iota(jnp.int32, (rows, sub), 0)
            for off in range(c_off, c_off + c_w, sub):
                cols = _col_slice(off)
                if fuse_shared:
                    part = owner_ref[r_own, cols]
                else:
                    part = _combine(
                        owner_ref[r_own, cols],
                        shared_ref[r_sh, cols],
                        routed_scale,
                    ).astype(jnp.float32)
                out_ref[r_out, cols] = jnp.where(row < nv, part, 0.0).astype(
                    out_ref.dtype
                )

        return
    row = lax.broadcasted_iota(jnp.int32, (rows, sub), 0)
    for off in range(c_off, c_off + c_w, sub):
        cols = _col_slice(off)
        part = _combine(
            owner_ref[r_own, cols],
            shared_ref[r_sh, cols],
            routed_scale,
        )
        out_ref[r_out, cols] = jnp.where(row < nv, part.astype(jnp.float32), 0.0).astype(
            out_ref.dtype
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
    nb: int,
    bk2: int,
    e0,
    count,
    active_clamped,
    transfers,
    fast: bool,
    w2_n_chunk: int,
    fixed_rows: int,
    local_wtab: bool = False,
    vpu_opt: bool = False,
    wslot_opt: bool = False,
    routed_mul: float = 1.0,
    hoist_wtab: bool = False,
    fast_tail: bool = False,
    compact_xq_u32: bool = False,
):
    """The routed experts of the compact schedule (one expert per ring slot),
    into owner_ref.

    The dense schedule's ring, DMAs and expert order. Ring item q gathers its
    expert's routed rows (tab_s_ref, the slot table) into the slabs sx_ref /
    sxs_ref / sw_ref and runs gate_up on them; one step later its finish
    writes the result rows to sy_ref, each added into its owner_ref row. A
    step issues item q's finish before item q + 1's gate_up, so the row
    additions overlap MXU work. Slab rows [0, fixed_rows) move by
    straight-line code inside the pipelined block (an absent row reads the
    zero dummy row m and adds into the dummy owner row m + j), the rest by
    loops around it. An expert routed more than R rows gets the dense
    schedule's gate_up and finish over all m rows after its slab finish, which
    has no rows; so every owner_ref element receives its additions in expert
    order.
    """
    two_i = s1_ref.shape[-1]
    i = two_i // 2
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)
    r_slab = sx_ref.shape[0]
    n_row = tab_s_ref.shape[0] - 1  # the slot table's count row
    f32 = jnp.float32
    slab_cols = lax.broadcasted_iota(jnp.int32, (r_slab, sw_ref.shape[1]), 1)
    slab_rows = lax.broadcasted_iota(jnp.int32, (r_slab, 1), 0)
    dense_cols = lax.broadcasted_iota(jnp.int32, (m, wtab_ref.shape[1]), 1)

    def col_of(e):
        return e if local_wtab else e0 + e

    def item(q):
        """(local expert, first-slab rows, n_e, in_tab, dense) of item q."""
        e = active_clamped(q)
        n = tab_s_ref[n_row, e]
        live = q < count
        in_tab = jnp.logical_and(live, n <= n_row)
        cnt1 = jnp.where(in_tab, jnp.minimum(n, r_slab), 0)
        return e, cnt1, n, in_tab, jnp.logical_and(live, n > n_row)

    def copy_row(j, r):
        sx_ref[pl.ds(j, 1), :] = xq_ref[pl.ds(r, 1), :]
        sxs_ref[pl.ds(j, 1), :] = xs_ref[pl.ds(r, 1), :]
        if not wslot_opt:
            sw_ref[pl.ds(j, 1), :] = wtab_ref[pl.ds(r, 1), :]

    wslot_val = sw_ref[pl.ds(0, r_slab), :] if (hoist_wtab and wslot_opt) else None

    def slab_coeff(e, cnt, off=None):
        if wslot_opt:
            if wslot_val is not None and off is None:
                w_sl = wslot_val
            elif off is None:
                w_sl = sw_ref[pl.ds(0, r_slab), :]
            else:
                off_al = off if isinstance(off, int) else pl.multiple_of(off, r_slab)
                w_sl = sw_ref[pl.ds(off_al, r_slab), :]
            c = jnp.sum(jnp.where(slab_cols == e, w_sl, 0.0), axis=1, keepdims=True)
            return jnp.where(cnt > 0, c, 0.0)
        c = jnp.sum(
            jnp.where(slab_cols == col_of(e), sw_ref[...], 0.0),
            axis=1,
            keepdims=True,
        )
        return jnp.where(slab_rows < cnt, c, 0.0)

    def gather_rest(e, cnt):
        if fixed_rows >= r_slab:
            return

        def body(j, carry):
            copy_row(j, tab_s_ref[j, e])
            return carry

        if fast_tail:

            @pl.when(cnt > fixed_rows)
            def _do_gather_rest():
                lax.fori_loop(fixed_rows, cnt, body, 0)

        else:
            lax.fori_loop(fixed_rows, jnp.maximum(cnt, fixed_rows), body, 0)

    def gather_fixed(e, cnt):
        for j in range(fixed_rows):
            copy_row(j, jnp.where(j < cnt, tab_s_ref[j, e], m))

    def scatter_rest(e, cnt):
        if fixed_rows >= r_slab:
            return

        def body(j, carry):
            r = tab_s_ref[j, e]
            owner_ref[pl.ds(r, 1), :] = (
                owner_ref[pl.ds(r, 1), :] + sy_ref[pl.ds(j, 1), :]
            )
            return carry

        if fast_tail:

            @pl.when(cnt > fixed_rows)
            def _do_scatter_rest():
                lax.fori_loop(fixed_rows, cnt, body, 0)

        else:
            lax.fori_loop(fixed_rows, jnp.maximum(cnt, fixed_rows), body, 0)

    def gate_up_block(slot, rows, b, x_block, scale_block):
        wb = pltpu.bitcast(
            w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), :], FP4
        ).astype(FP8)
        s1_b = s1_ref[slot, b, :, :]
        part = jnp.matmul(x_block(b), wb, preferred_element_type=f32)
        xs_b = jnp.broadcast_to(scale_block(b), (rows, two_i))
        return part * xs_b * s1_b

    def gate_up_rows(slot, rows, x_block, scale_block):
        """The dense gate_up chain on `rows` rows: x_block(b) its FP8 LHS of
        block b, scale_block(b) the rows' block-b scales [rows, 1]."""
        if vpu_opt:
            acc = gate_up_block(slot, rows, 0, x_block, scale_block)
            for b in range(1, h // _Q_BLOCK):
                acc = acc + gate_up_block(slot, rows, b, x_block, scale_block)
            return acc
        acc = jnp.zeros((rows, two_i), f32)
        for b in range(h // _Q_BLOCK):
            acc = acc + gate_up_block(slot, rows, b, x_block, scale_block)
        return acc

    def finish_prep(acc, coeff):
        act = jax.nn.silu(acc[:, :i]) * acc[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        if routed_mul != 1.0:
            ms = ms * routed_mul
        return ms, mq

    def finish_chunk(slot, rows, mq, ms, n0, width, store):
        if vpu_opt:
            acc2 = None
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
            return
        acc2 = jnp.zeros((rows, width), f32)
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
            acc2 = acc2 + part2 * s2_ref[slot, 0, c, :, n0 : n0 + width]
        store(n0, width, acc2 * ms)

    def finish_rows(slot, rows, acc, coeff, store):
        """The dense finish chain on `rows` rows; store(n0, width, y) takes
        each output chunk y = acc2 * ms."""
        ms, mq = finish_prep(acc, coeff)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            finish_chunk(slot, rows, mq, ms, n0, width, store)

    def gather(e, cnt):
        gather_rest(e, cnt)
        gather_fixed(e, cnt)

    half_q = _Q_BLOCK // 2

    def issue_slot(slot, e, cnt, off=None):
        """Gate_up on the gathered slab for `slot`; returns the finish carry."""
        acc = gate_up_rows(
            slot,
            r_slab,
            (
                (
                    lambda b: _unpack_xq_block_u32(
                        sx_ref[:, pl.ds(b * half_q, half_q)]
                    )
                )
                if compact_xq_u32
                else (lambda b: sx_ref[:, pl.ds(b * _Q_BLOCK, _Q_BLOCK)].astype(FP8))
            ),
            lambda b: sxs_ref[:, b : b + 1],
        )
        return acc, slab_coeff(e, cnt, off=off), e, cnt

    def issue(q, e, cnt):
        """Item q's gate_up on its gathered slab; returns the finish's carry
        (gate_up result, coefficients, expert, slab rows)."""
        return issue_slot(q % nb, e, cnt)

    def start(q):
        e, cnt, _, _, _ = item(q)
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

    def extra_slab_pass(slot, e, off, cnt_p):
        """Additional slab pass for an expert with r_slab < n_e <= n_row
        starting at slot-table offset `off` with `cnt_p` rows."""
        for j in range(r_slab):
            copy_row(j, jnp.where(j < cnt_p, tab_s_ref[off + j, e], m))
        acc_p, coeff_p, _, _ = issue_slot(slot, e, cnt_p, off=off)

        def store_p(n0, width, y):
            sy_ref[:, pl.ds(n0, width)] = y

        finish_rows(slot, r_slab, acc_p, coeff_p, store_p)

        def scatter_p(j, carry):
            r = tab_s_ref[off + j, e]
            owner_ref[pl.ds(r, 1), :] = (
                owner_ref[pl.ds(r, 1), :] + sy_ref[pl.ds(j, 1), :]
            )
            return carry

        lax.fori_loop(0, cnt_p, scatter_p, 0)

    def dense_pass(slot, e):
        """The dense schedule's gate_up and finish of local expert e over all
        m rows (the same ops per row, so the same bits)."""
        acc = gate_up_rows(
            slot,
            m,
            (
                (
                    lambda b: _unpack_xq_block_u32(
                        xq_ref[pl.ds(0, m), pl.ds(b * half_q, half_q)]
                    )
                )
                if compact_xq_u32
                else (
                    lambda b: xq_ref[
                        pl.ds(0, m), pl.ds(b * _Q_BLOCK, _Q_BLOCK)
                    ].astype(FP8)
                )
            ),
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
        """After the pipelined block: the slab rows past fixed_rows, optional
        extra slab passes when r_slab < n_row, and the dense pass of an expert
        routed more than n_row rows."""
        _, _, e, cnt = carry
        scatter_rest(e, cnt)
        _, _, n, in_tab, dense = item(q)
        if fast_tail:
            if r_slab < n_row:
                if n_row == 2 * r_slab:

                    @pl.when(jnp.logical_and(in_tab, n > r_slab))
                    def _do_second_slab():
                        extra_slab_pass(q % nb, e, r_slab, n - r_slab)

                else:

                    @pl.when(jnp.logical_and(in_tab, n > r_slab))
                    def _do_extra_slabs():
                        n_passes = lax.div(n + (r_slab - 1), r_slab)

                        def extra_body_ft(p, c):
                            off = p * r_slab
                            cnt_p = jnp.minimum(n - off, r_slab)
                            extra_slab_pass(q % nb, e, off, cnt_p)
                            return c

                        lax.fori_loop(1, n_passes, extra_body_ft, 0)

            @pl.when(dense)
            def _do_dense():
                dense_pass(q % nb, e)

            return
        if r_slab < n_row:
            n_passes = jnp.where(in_tab, lax.div(n + (r_slab - 1), r_slab), 0)

            def extra_body(p, c):
                off = p * r_slab
                cnt_p = jnp.minimum(n - off, r_slab)
                extra_slab_pass(q % nb, e, off, cnt_p)
                return c

            lax.fori_loop(1, jnp.maximum(n_passes, 1), extra_body, 0)

        def once(_, c):
            dense_pass(q % nb, e)
            return c

        lax.fori_loop(0, dense.astype(jnp.int32), once, 0)

    def advance(step, carry):
        """Item step's finish, then item step + 1's gate_up."""
        e1, cnt1, _, _, _ = item(step + 1)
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


def _row_gathered_experts(
    xq_ref,
    xs_ref,
    owner_ref,
    wtab_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    grp_s_ref,
    *,
    m: int,
    h: int,
    g: int,
    nb: int,
    bk2: int,
    e0,
    count,
    n_main,
    active_clamped,
    transfers,
    fast: bool,
    w2_n_chunk: int,
):
    """The routed experts of the row-gathered schedule, into owner_ref.

    The dense schedule's ring, DMAs and expert order; each lane (expert) of a
    ring item runs gate_up and the down projection on the 8-row groups that
    grp_s_ref lists for its routing column, _rg_batch_groups(m) groups per
    batch. The first batch's gate_up is issued one ring item ahead (beside
    the same lane's finish of the item before), as the dense gate_up is; an
    expert's other batches run whole, in a loop, before the next lane, so
    every owner_ref element receives its additions in expert order.
    """
    two_i = s1_ref.shape[-1] // g
    i = two_i // 2
    lanes = xs_ref.shape[-1]
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)
    dummy = m // _GROUP  # the dummy group: zero x, scales and routing rows
    gb = _rg_batch_groups(m)
    rows_b = gb * _GROUP
    slots = grp_s_ref.shape[0] - 1
    batch_cols = lax.broadcasted_iota(jnp.int32, (rows_b, wtab_ref.shape[1]), 1)

    def expert(j):
        """(live, routing column) of compacted expert j (a tail lane j >= count
        is not live: it runs on the dummy group with coefficient 0)."""
        return j < count, e0 + active_clamped(j)

    def batch_rows(live, col, b):
        """The 8-row slices of batch b of routing column col."""
        rows = []
        for t in range(gb):
            gid = jnp.where(live, grp_s_ref[b * gb + t, col], dummy)
            rows.append(pl.ds(pl.multiple_of(gid * _GROUP, _GROUP), _GROUP))
        return rows

    def gather(ref, rows, cols):
        return jnp.concatenate([ref[r, cols] for r in rows], axis=0)

    def gate_up(slot, k, rows):
        """The dense gate_up of lane k of slot, on the gathered rows."""
        lanes_k = pl.ds(k * two_i, two_i)
        acc = jnp.zeros((rows_b, two_i), jnp.float32)
        for b in range(h // _Q_BLOCK):
            wb = pltpu.bitcast(
                w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), lanes_k], FP4
            ).astype(FP8)
            s1_b = s1_ref[slot, b, :, lanes_k]
            xq_b = gather(xq_ref, rows, pl.ds(b * _Q_BLOCK, _Q_BLOCK)).astype(FP8)
            part = jnp.matmul(xq_b, wb, preferred_element_type=jnp.float32)
            xs_g = jnp.concatenate([xs_ref[b, r, :] for r in rows], axis=0)
            xs_b = jnp.concatenate([xs_g] * (two_i // lanes), axis=1)
            acc = acc + part * xs_b * s1_b
        return acc

    def finish(slot, k, rows, acc, live, col):
        """The dense finish of lane k of slot on the gathered rows (gate_up
        result acc), each row added into its owner_ref row."""
        coeff = jnp.where(
            live,
            jnp.sum(
                jnp.where(batch_cols == col, gather(wtab_ref, rows, slice(None)), 0.0),
                axis=1,
                keepdims=True,
            ),
            0.0,
        )
        act = jax.nn.silu(acc[:, :i]) * acc[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            n1 = n0 + width
            acc2 = jnp.zeros((rows_b, width), jnp.float32)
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
                acc2 = acc2 + part2 * s2_ref[slot, k, c, :, n0:n1]
            y = acc2 * ms
            for t, r in enumerate(rows):
                owner_ref[r, pl.ds(n0, width)] += y[t * _GROUP : (t + 1) * _GROUP]

    def first_gate_up(q, k):
        """Lane k of ring item q: gate_up on its first batch."""
        live, col = expert(q * g + k)
        return gate_up(q % nb, k, batch_rows(live, col, 0))

    def finish_lane(q, k, acc):
        """Lane k of ring item q: finish its first batch (gate_up result acc),
        then run its other batches whole."""
        slot = q % nb
        live, col = expert(q * g + k)
        finish(slot, k, batch_rows(live, col, 0), acc, live, col)
        n_batches = jnp.where(live, lax.div(grp_s_ref[slots, col] + (gb - 1), gb), 1)

        def more(b, carry):
            rows = batch_rows(live, col, b)
            finish(slot, k, rows, gate_up(slot, k, rows), live, col)
            return carry

        lax.fori_loop(1, n_batches, more, 0)

    def advance(step, accs):
        """Item step + 1's first-batch gate_ups, each issued before the same
        lane of item step finishes."""
        nxt = []
        for k in range(g):
            nxt.append(first_gate_up(step + 1, k))
            finish_lane(step, k, accs[k])
        return tuple(nxt)

    def first():
        return tuple(first_gate_up(jnp.int32(0), k) for k in range(g))

    def last(q, accs):
        for k in range(g):
            finish_lane(q, k, accs[k])

    def ring_step(step, accs, refill: bool):
        for copy in transfers(step + 1):
            copy.wait()
        accs = advance(step, accs)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return accs

    @(pl.when(n_main > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        n_refill = jnp.maximum(n_main - nb, 0)
        accs = lax.fori_loop(0, n_refill, lambda s, a: ring_step(s, a, True), first())
        accs = lax.fori_loop(
            n_refill, n_main - 1, lambda s, a: ring_step(s, a, False), accs
        )
        last(n_main - 1, accs)

    @(_unused if fast else pl.when(n_main > 0))
    def run_experts():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def group_body(step, accs):
            for copy in transfers(step + 1):
                copy.wait()
            accs = advance(step, accs)

            @pl.when(step + nb < n_main)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return accs

        accs = lax.fori_loop(0, n_main - 1, group_body, first())
        last(n_main - 1, accs)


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
    row_gather: bool = False,
    compact: bool = False,
    local_wtab: bool = False,
    early_prime: bool = False,
    fast_route_prime: bool = False,
    vpu_opt: bool = False,
    dense_staged: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    hoist_wtab: bool = False,
    fast_tail: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
):
    # row_gather: sxq (VMEM), the group table (VMEM, SMEM), and its DMA
    # semaphore come first in *ar_scr; xq_ref holds x's FP8 values as f32, and
    # xq_ref, xs_ref, owner_ref and wtab_ref hold one dummy 8-row group past
    # row m. Dense (not row_gather) reuses xq_ref for sxq before quantizing xq
    # unless fused_x_quant allocates a dedicated sxq buffer.
    # compact: sxq, the slot table (VMEM, SMEM), its DMA semaphore and the
    # four slabs come first in *ar_scr; xq_ref (FP8 values as f32 or u32), xs_ref
    # ([m + 8, lanes], block k's scale in lane k) and wtab_ref hold the zero
    # dummy group past row m, owner_ref compact_fixed_rows(m) dummy rows.
    use_fused_x_quant = fused_x_quant and not row_gather
    use_compact_xq_u32 = compact_xq_u32 and compact
    if compact:
        rg_scr, cp_scr, fxq_scr, ar_scr = (), ar_scr[:8], (), ar_scr[8:]
    elif row_gather:
        rg_scr, cp_scr, fxq_scr, ar_scr = ar_scr[:4], (), (), ar_scr[4:]
    elif use_fused_x_quant:
        rg_scr, cp_scr, fxq_scr, ar_scr = (), (), ar_scr[:1], ar_scr[1:]
    else:
        rg_scr, cp_scr, fxq_scr = (), (), ()
    use_local_wtab = local_wtab and not row_gather
    all_reduce.prologue(ar_spec)
    w1_u32 = w1_hbm.bitcast(jnp.uint32)
    w2_u32 = w2_hbm.bitcast(jnp.uint32)

    m, h = x_ref.shape
    g = group
    nb = w1_ref.shape[0]
    two_i = s1_ref.shape[-1] // g
    i = two_i // 2
    n_valid = meta_ref[0]
    rank = meta_ref[1]
    e0 = meta_ref[2]
    # The routing table's m rows (row_gather and compact append the dummy
    # group's).
    wtab_main = wtab_ref.at[pl.ds(0, m)] if row_gather or compact else wtab_ref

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
        if use_local_wtab:
            ids, n_active = _compact_vector_local(wtab_main[...])
        else:
            ids, n_active = _compact_vector(wtab_main[...], e0, local_experts)
        hits_v_ref[2:3, 0 : ids.shape[1]] = ids.astype(jnp.int32)
        hits_v_ref[3:4, :] = jnp.broadcast_to(
            n_active, (1, hits_v_ref.shape[1])
        ).astype(jnp.int32)

    def write_wtab(wtab_full):
        if use_local_wtab:
            _store_local_wtab(wtab_full, e0, local_experts, wtab_main)
        else:
            wtab_main[...] = wtab_full

    if fast:
        route_fn = _route_fast_opt if fast_route_prime else _route_fast
        wtab, flag = route_fn(scores_ref[...], bias_ref[...], n_valid, topk=topk)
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
        if use_local_wtab:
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

    def start_prime():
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

    use_fuse_shared = fuse_shared_owner and not row_gather
    use_early_prime = early_prime

    if use_early_prime:
        start_prime()

    if compact:
        # From the final routing table; on its way to SMEM while the shared
        # expert and the x quantization run. The dummy group's routing rows
        # are zero, so an absent slab row gets coefficient 0.
        sxq_ref, tab_v_ref, tab_s_ref, tab_sem, sx_ref, sxs_ref, sw_ref, sy_ref = cp_scr
        wtab_ref[pl.ds(m, _GROUP), :] = jnp.zeros(
            (_GROUP, wtab_ref.shape[1]), jnp.float32
        )
        _store_slot_table(
            wtab_main[...],
            e0,
            local_experts,
            tab_v_ref,
            is_local=use_local_wtab,
            tri_opt=use_local_wtab,
            wslot_ref=(sw_ref if wslot_opt else None),
        )
        tab_copy = pltpu.make_async_copy(tab_v_ref, tab_s_ref, tab_sem.at[0])
        tab_copy.start()
    elif row_gather:
        # From the final routing table; on its way to SMEM while the shared
        # expert and the x quantization run. The dummy group's routing rows
        # are zero, so its rows get coefficient 0 like any unrouted row.
        sxq_ref, grp_v_ref, grp_s_ref, grp_sem = rg_scr
        wtab_ref[pl.ds(m, _GROUP), :] = jnp.zeros(
            (_GROUP, wtab_ref.shape[1]), jnp.float32
        )
        _store_group_table(wtab_main[...], grp_v_ref)
        grp_copy = pltpu.make_async_copy(grp_v_ref, grp_s_ref, grp_sem.at[0])
        grp_copy.start()
    else:
        sxq_ref = fxq_scr[0] if use_fused_x_quant else xq_ref

    def quant_compact_routed():
        if use_compact_xq_u32:
            _quantize_blocks_compact_u32(x_ref[...], xq_ref, xs_ref)
        else:
            _quantize_blocks_compact_f32(x_ref[...], xq_ref, xs_ref)

    if not use_early_prime:
        start_prime()
        for copy in shared_copies:
            copy.wait()

    if use_fused_x_quant:
        if use_fuse_shared:
            if compact and owner_ref.shape[0] > m:
                owner_ref[pl.ds(m, owner_ref.shape[0] - m), :] = jnp.zeros(
                    (owner_ref.shape[0] - m, h), jnp.float32
                )
        elif compact:
            owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
        else:
            owner_ref[...] = jnp.zeros((m, h), jnp.float32)
        sxs = _quantize_x_routed_and_shared(
            x_ref,
            xq_ref,
            xs_ref,
            sxq_ref,
            compact=compact,
            compact_u32=use_compact_xq_u32,
            dense_packed=vpu_opt,
        )
        if use_early_prime:
            for copy in shared_copies:
                copy.wait()
        if use_fuse_shared:
            _shared_expert_exec(
                sxq_ref[...],
                sxs,
                sw13_ref,
                ss13_ref,
                sw2_ref,
                ss2_ref,
                owner_ref.at[pl.ds(0, m), :] if compact else owner_ref,
            )
        else:
            _shared_expert(
                sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref
            )
    elif use_fuse_shared:
        if compact and owner_ref.shape[0] > m:
            owner_ref[pl.ds(m, owner_ref.shape[0] - m), :] = jnp.zeros(
                (owner_ref.shape[0] - m, h), jnp.float32
            )
        sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
        sxq_ref[...] = sxq
        if use_early_prime:
            if compact:
                quant_compact_routed()
            for copy in shared_copies:
                copy.wait()
        _shared_expert_exec(
            sxq_ref[...],
            sxs,
            sw13_ref,
            ss13_ref,
            sw2_ref,
            ss2_ref,
            owner_ref.at[pl.ds(0, m), :] if compact else owner_ref,
        )
    else:
        if row_gather or compact:
            owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
        else:
            owner_ref[...] = jnp.zeros((m, h), jnp.float32)
        sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
        sxq_ref[...] = sxq
        if use_early_prime:
            if compact:
                quant_compact_routed()
            for copy in shared_copies:
                copy.wait()
        _shared_expert(
            sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref
        )
    if compact:
        if not use_early_prime and not use_fused_x_quant:
            quant_compact_routed()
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
            nb=nb,
            bk2=bk2,
            e0=e0,
            count=count,
            active_clamped=active_clamped,
            transfers=transfers,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
            fixed_rows=compact_fixed_rows(m, sx_ref.shape[0]),
            local_wtab=use_local_wtab,
            vpu_opt=vpu_opt,
            wslot_opt=wslot_opt,
            routed_mul=(routed_scale if use_fuse_shared else 1.0),
            hoist_wtab=hoist_wtab,
            fast_tail=fast_tail,
            compact_xq_u32=use_compact_xq_u32,
        )
        if ar_spec.fast_pairs:
            cw = h // ar_spec.n
            all_reduce.epilogue_staged(
                ar_spec,
                rank,
                n_valid,
                out_ref,
                ar_scr,
                stage_all=lambda: _stage_partial(
                    owner_ref,
                    shared_ref,
                    out_ref,
                    n_valid,
                    routed_scale,
                    fuse_shared=use_fuse_shared,
                ),
                stage_chunk=lambda col_idx, r, nv: _stage_partial_chunk(
                    owner_ref,
                    shared_ref,
                    out_ref,
                    col_idx,
                    cw,
                    r,
                    nv,
                    routed_scale,
                    vpu_opt=vpu_opt,
                    fuse_shared=use_fuse_shared,
                ),
                stage_piece=(
                    (
                        lambda col_idx, c_off, c_w, r, nv: _stage_partial_piece(
                            owner_ref,
                            shared_ref,
                            out_ref,
                            col_idx,
                            cw,
                            c_off,
                            c_w,
                            r,
                            nv,
                            routed_scale,
                            vpu_opt=vpu_opt,
                            fuse_shared=use_fuse_shared,
                        )
                    )
                    if ar_spec.s1_pieces
                    else None
                ),
            )
        else:
            _stage_partial(
                owner_ref,
                shared_ref,
                out_ref,
                n_valid,
                routed_scale,
                fuse_shared=use_fuse_shared,
            )
            all_reduce.epilogue_staged(ar_spec, rank, n_valid, out_ref, ar_scr)
        return
    if row_gather:
        _quantize_blocks_rows_f32(x_ref[...], xq_ref, xs_ref)
        grp_copy.wait()
        _row_gathered_experts(
            xq_ref,
            xs_ref,
            owner_ref,
            wtab_ref,
            w1_ref,
            w2_ref,
            s1_ref,
            s2_ref,
            grp_s_ref,
            m=m,
            h=h,
            g=g,
            nb=nb,
            bk2=bk2,
            e0=e0,
            count=count,
            n_main=n_main,
            active_clamped=active_clamped,
            transfers=transfers,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
        )
        all_reduce.epilogue(
            ar_spec,
            rank,
            n_valid,
            _combine(owner_ref[pl.ds(0, m), :], shared_ref[...], routed_scale),
            out_ref,
            ar_scr,
        )
        return
    if not use_fused_x_quant:
        if vpu_opt:
            _quantize_blocks_dense_packed_f32(x_ref[...], xq_ref, xs_ref)
        else:
            _quantize_blocks_f32(x_ref[...], xq_ref, xs_ref)

    expert_columns = lax.broadcasted_iota(jnp.int32, wtab_ref.shape, 1)
    lanes = xs_ref.shape[-1]
    cols = g * two_i
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)

    def gate_up(slot):
        if vpu_opt:
            acc = None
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
                xs_b = jnp.broadcast_to(xs_ref[:, b : b + 1], (m, cols))
                term = part * xs_b * s1_b
                acc = term if acc is None else acc + term
            return acc
        acc = jnp.zeros((m, cols), jnp.float32)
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
            xs_b = jnp.concatenate([xs_ref[b]] * (cols // lanes), axis=1)
            acc = acc + part * xs_b * s1_b
        return acc

    wtab_val = wtab_ref[...] if (hoist_wtab and use_local_wtab and m <= 32) else None

    def finish_one(j, slot, k: int, ak):
        e = active_clamped(j)
        target_col = e if use_local_wtab else e0 + e
        w_src = wtab_val if wtab_val is not None else wtab_ref[...]
        coeff = jnp.where(
            j < count,
            jnp.sum(
                jnp.where(expert_columns == target_col, w_src, 0.0),
                axis=1,
                keepdims=True,
            ),
            0.0,
        )
        act = jax.nn.silu(ak[:, :i]) * ak[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        if use_fuse_shared and routed_scale != 1.0:
            ms = ms * routed_scale
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            n1 = n0 + width
            if vpu_opt:
                acc2 = None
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
            else:
                acc2 = jnp.zeros((m, width), jnp.float32)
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
                    acc2 = acc2 + part2 * s2_ref[slot, k, c, :, n0:n1]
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

    if dense_staged and ar_spec.fast_pairs:
        cw = h // ar_spec.n
        all_reduce.epilogue_staged(
            ar_spec,
            rank,
            n_valid,
            out_ref,
            ar_scr,
            stage_all=lambda: _stage_partial(
                owner_ref,
                shared_ref,
                out_ref,
                n_valid,
                routed_scale,
                fuse_shared=use_fuse_shared,
            ),
            stage_chunk=lambda col_idx, r, nv: _stage_partial_chunk(
                owner_ref,
                shared_ref,
                out_ref,
                col_idx,
                cw,
                r,
                nv,
                routed_scale,
                vpu_opt=vpu_opt,
                fuse_shared=use_fuse_shared,
            ),
            stage_piece=(
                (
                    lambda col_idx, c_off, c_w, r, nv: _stage_partial_piece(
                        owner_ref,
                        shared_ref,
                        out_ref,
                        col_idx,
                        cw,
                        c_off,
                        c_w,
                        r,
                        nv,
                        routed_scale,
                        vpu_opt=vpu_opt,
                        fuse_shared=use_fuse_shared,
                    )
                )
                if ar_spec.s1_pieces
                else None
            ),
        )
        return
    all_reduce.epilogue(
        ar_spec,
        rank,
        n_valid,
        owner_ref[...]
        if use_fuse_shared
        else _combine(owner_ref[...], shared_ref[...], routed_scale),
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
        "rs_pairs",
        "ar_wire",
        "ar_fast_pairs",
        "ar_fp_opt",
        "ar_hop_xor",
        "ar_fp_pieces",
        "ar_s1_pieces",
        "ar_flat_opt",
        "ar_small_fold",
        "row_gather",
        "compact",
        "compact_rows",
        "compact_tab_rows",
        "local_wtab",
        "early_prime",
        "fast_route_prime",
        "vpu_opt",
        "dense_staged",
        "wslot_opt",
        "fuse_shared_owner",
        "hoist_wtab",
        "fast_tail",
        "fused_x_quant",
        "compact_xq_u32",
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
    rs_pairs: int = 0,
    ar_wire: str = "bf16",
    ar_fast_pairs: bool = False,
    ar_fp_opt: bool = False,
    ar_hop_xor: int = 0,
    ar_fp_pieces: int = 1,
    ar_s1_pieces: bool = False,
    ar_flat_opt: bool = False,
    ar_small_fold: str = "",
    row_gather: bool = False,
    compact: bool = False,
    compact_rows: int = _COMPACT_ROWS,
    compact_tab_rows: int = _COMPACT_ROWS,
    local_wtab: bool = False,
    early_prime: bool = False,
    fast_route_prime: bool = False,
    vpu_opt: bool = False,
    dense_staged: bool = False,
    wslot_opt: bool = False,
    fuse_shared_owner: bool = False,
    hoist_wtab: bool = False,
    fast_tail: bool = False,
    fused_x_quant: bool = False,
    compact_xq_u32: bool = False,
    carry=None,
):
    """The layer's bf16 [N, D] output, summed over the n_ranks TP/EPxTP mesh.

    carry: an array the kernel copies from HBM into VMEM while it runs (the
    next layer's VMEM weight operand, which XLA would otherwise prefetch only
    after this call). Returns ``(out, carry in VMEM)`` when given; where the
    copy does not fit VMEM beside this call's plan, ``(out, carry)`` as given.

    row_gather: the row-gathered schedule (module docstring;
    TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER), the same output bits for finite
    routed weights and scales.
    compact: the compact schedule (module docstring;
    TPU_MOE_TP_DECODE_NVFP4_COMPACT; one expert per ring slot, takes
    precedence over row_gather), the same output bits for finite routed
    weights and scales.
    compact_rows: slab height (8, 16 or 32; default 32) for the compact schedule.
    rs_pairs / ar_wire: 2-stage chip-paired reduce-scatter row threshold and
    inter-chip Stage-2 wire format ("bf16", "int16", or "int8").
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
    row_gather = row_gather and not compact
    if compact and compact_rows not in _COMPACT_SLAB_CHOICES:
        raise ValueError(
            f"compact_rows must be one of {_COMPACT_SLAB_CHOICES}, got {compact_rows}"
        )
    if (row_gather or compact) and m % _GROUP:
        raise ValueError(
            f"row_gather / compact need a multiple of {_GROUP} rows, got {m}"
        )
    ar_spec = all_reduce.make_spec(
        n_ranks,
        m,
        h,
        ag_pairs,
        exchange_pieces,
        rs_pairs,
        ar_wire,
        fast_pairs=ar_fast_pairs,
        fp_opt=ar_fp_opt,
        hop_xor=ar_hop_xor,
        fp_pieces=ar_fp_pieces,
        s1_pieces=ar_s1_pieces,
        flat_opt=ar_flat_opt,
        small_fold=ar_small_fold,
    )
    g = group_size(i, experts)
    if compact and (g != 1 or b13 > info.num_lanes):
        raise ValueError(
            f"compact needs one expert per ring slot and <= {info.num_lanes} "
            f"x blocks, got group {g} and {b13} blocks"
        )
    use_local_wtab = local_wtab and not row_gather
    use_fuse_shared = fuse_shared_owner and not row_gather
    use_fused_x_quant = fused_x_quant and not row_gather
    use_compact_xq_u32 = compact_xq_u32 and compact
    tab_rows = (
        pl.cdiv(max(compact_tab_rows, compact_rows), compact_rows) * compact_rows
        if compact
        else compact_tab_rows
    )
    plan = _select_vmem_plan(
        m,
        h,
        i,
        b13,
        b2,
        g,
        num_experts,
        shared_inter,
        info,
        spec=ar_spec,
        row_gather=row_gather,
        compact=compact,
        local_experts=experts,
        compact_rows=compact_rows,
        compact_tab_rows=tab_rows,
        local_wtab=use_local_wtab,
        vpu_opt=vpu_opt,
        dense_staged=dense_staged,
        wslot_opt=wslot_opt,
        fuse_shared_owner=use_fuse_shared,
        fused_x_quant=use_fused_x_quant,
        compact_xq_u32=use_compact_xq_u32,
    )
    if plan is None:
        raise ValueError(
            "moe_tp_decode_nvfp4 does not fit VMEM; check can_use_moe_tp_decode_nvfp4"
        )
    nb, _, limit = plan
    passthrough = None
    if carry is not None and limit + all_reduce.tiled_bytes(
        carry.shape, carry.dtype, info
    ) > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        passthrough, carry = carry, None
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    padded_active = max(1, pl.cdiv(experts, g) * g)
    lanes = info.num_lanes
    w_loc = _compact_table_width(experts, lanes)
    wtab_w = w_loc if use_local_wtab else e_pad
    # row_gather / compact: x's routed copy as f32 (or 2x-packed u32), and one
    # dummy 8-row group past row m in it, its block scales and the routing table
    # (row_gather: also in owner_ref; compact: owner_ref has compact_fixed_rows(m)
    # dummy rows, and the block scales are lane-packed, block k in lane k).
    rows = m + _GROUP if row_gather or compact else m
    if compact:
        owner_rows = m + compact_fixed_rows(m, compact_rows)
        xq_scr = (
            pltpu.VMEM((rows, h // 2), jnp.uint32)
            if use_compact_xq_u32
            else pltpu.VMEM((rows, h), jnp.float32)
        )
        xs_scr = pltpu.VMEM((rows, lanes), jnp.float32)
    else:
        owner_rows = rows
        xq_scr = pltpu.VMEM((rows, h), jnp.float32 if row_gather else FP8)
        xs_scr = (
            pltpu.VMEM((rows, lanes), jnp.float32)
            if (vpu_opt and not row_gather)
            else pltpu.VMEM((h // _Q_BLOCK, rows, lanes), jnp.float32)
        )
    if compact:
        tab_shape = (tab_rows + 1, w_loc)
        w_slab_shape = (tab_rows, w_loc) if wslot_opt else (compact_rows, wtab_w)
        sx_scr = (
            pltpu.VMEM((compact_rows, h // 2), jnp.uint32)
            if use_compact_xq_u32
            else pltpu.VMEM((compact_rows, h), jnp.float32)
        )
        sched_scratch = [
            pltpu.VMEM((m, h), FP8),  # sxq
            pltpu.VMEM(tab_shape, jnp.int32),  # slot table
            pltpu.SMEM(tab_shape, jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
            sx_scr,  # slab: x
            pltpu.VMEM((compact_rows, lanes), jnp.float32),  # slab: scales
            pltpu.VMEM(w_slab_shape, jnp.float32),  # slab: routing / slot weights
            pltpu.VMEM((compact_rows, h), jnp.float32),  # slab: results
        ]
    elif row_gather:
        sched_scratch = [
            pltpu.VMEM((m, h), FP8),
            pltpu.VMEM((_rg_slots(m) + 1, e_pad), jnp.int32),
            pltpu.SMEM((_rg_slots(m) + 1, e_pad), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ]
    elif use_fused_x_quant:
        sched_scratch = [
            pltpu.VMEM((m, h), FP8),  # dedicated sxq
        ]
    else:
        sched_scratch = []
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
    tags = []
    if ar_fp_opt:
        tags.append("fpo")
    if ar_hop_xor:
        tags.append(f"hx{ar_hop_xor}")
    if ar_fp_pieces > 1:
        tags.append(f"fpp{ar_spec.fp_pieces}")
    if ar_spec.s1_pieces:
        tags.append("s1p")
    if ar_flat_opt:
        tags.append("flo")
    if ar_small_fold:
        tags.append(f"sf_{ar_small_fold}")
    if tab_rows != _COMPACT_ROWS:
        tags.append(f"ct{tab_rows}")
    if use_local_wtab:
        tags.append("lw")
    if early_prime:
        tags.append("ep")
    if fast_route_prime:
        tags.append("frp")
    if vpu_opt:
        tags.append("vo")
    if dense_staged:
        tags.append("ds")
    if wslot_opt:
        tags.append("ws")
    if use_fuse_shared:
        tags.append("fso")
    if hoist_wtab:
        tags.append("hwt")
    if fast_tail and compact:
        tags.append("ft")
    if use_fused_x_quant:
        tags.append("fxq")
    if use_compact_xq_u32:
        tags.append("xqu")
    if carry is not None:
        tags.append("cy")
    tag_extra = ("-" + "_".join(tags)) if tags else ""
    shared_scr_shape = (8, lanes) if use_fuse_shared else (m, h)
    shared_scr_dt = jnp.bfloat16 if use_fuse_shared else _shared_scratch_dtype(m)
    entry = functools.partial(
        _split_entry if split_meta else _kernel,
        local_experts=experts,
        group=g,
        bk2=bk2,
        topk=topk,
        routed_scale=float(routed_scale),
        ar_spec=ar_spec,
        fast=fast,
        w2_n_chunk=w2_n_chunk,
        row_gather=row_gather,
        compact=compact,
        local_wtab=use_local_wtab,
        early_prime=early_prime,
        fast_route_prime=fast_route_prime,
        vpu_opt=vpu_opt,
        dense_staged=dense_staged,
        wslot_opt=wslot_opt,
        fuse_shared_owner=use_fuse_shared,
        hoist_wtab=hoist_wtab,
        fast_tail=fast_tail,
        fused_x_quant=use_fused_x_quant,
        compact_xq_u32=use_compact_xq_u32,
    )
    out_shape = jax.ShapeDtypeStruct((m, h), x.dtype)
    in_specs = [vmem, vmem, vmem, *[hbm] * 8]
    out_specs, carry_scratch, carry_args = vmem, [], ()
    if carry is not None:
        entry = functools.partial(
            _carry_entry, entry=entry, n_lead=len(metas) + len(in_specs)
        )
        out_shape = (out_shape, jax.ShapeDtypeStruct(carry.shape, carry.dtype))
        in_specs = [*in_specs, hbm]
        out_specs = [vmem, vmem]
        carry_scratch = [pltpu.SemaphoreType.DMA((1,))]
        carry_args = (pltpu.with_memory_space_constraint(carry, pltpu.HBM),)
    out = pl.pallas_call(
        entry,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(metas),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[
                pltpu.VMEM((nb, h // _PACK4, g * 2 * i), jnp.uint32),
                pltpu.VMEM((nb, g, i // _PACK4, h), jnp.uint32),
                pltpu.VMEM((nb, b13, 1, g * 2 * i), jnp.float32),
                pltpu.VMEM((nb, g, b2, 1, h), jnp.float32),
                pltpu.VMEM((h, 2 * shared_inter), FP8),
                pltpu.VMEM((1, 2 * shared_inter), jnp.float32),
                pltpu.VMEM((shared_inter, h), FP8),
                pltpu.VMEM((1, h), jnp.float32),
                xq_scr,
                xs_scr,
                pltpu.VMEM((owner_rows, h), jnp.float32),
                pltpu.VMEM(shared_scr_shape, shared_scr_dt),
                pltpu.VMEM((rows, wtab_w), jnp.float32),
                pltpu.VMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((padded_active,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4 * g)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.DMA((1,)),
                *sched_scratch,
                *all_reduce.scratch_shapes(ar_spec),
                *carry_scratch,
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
            nb=nb,
            pair_rows=ar_spec.pair_rows,
            piece_rows=ar_spec.piece_rows,
            rs_pair_rows=ar_spec.rs_pair_rows,
            wire=ar_spec.wire,
            ar_fast_pairs=ar_spec.fast_pairs,
            row_gather=row_gather,
            compact=compact,
            compact_rows=compact_rows,
            tag_extra=tag_extra,
        ),
    )(
        *metas,
        x,
        scores,
        bias.reshape(1, e_pad),
        *weights,
        *carry_args,
    )
    return out if passthrough is None else (out, passthrough)
