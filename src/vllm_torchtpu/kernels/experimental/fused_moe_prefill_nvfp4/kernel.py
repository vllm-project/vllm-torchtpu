# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 fused MoE prefill kernel (W4A16 primary and W4A8 secondary arm).

Ports the Stage-A fused MoE prefill pipeline of
``fused_moe_prefill_kernel_v2`` to K-major ``float4_e2m1fn`` routed weights with
block ``float32`` scales and TP-sharded per-channel ``float8_e4m3fn`` shared
expert weights, matching the exact weight buffers of ``moe_tp_decode_nvfp4``:

  1. Routed ``w1 [E_local, H, 2*I]`` and ``w2 [E_local, I, H]``
     (``float4_e2m1fn``) are bitcast in HBM to ``uint32 [E_local, H // 8, 2*I]``
     and ``uint32 [E_local, I // 8, H]`` (8 K-rows per 32-bit word) and streamed
     whole through an ``nb``-slot VMEM ring (``nb = 4`` in ``STAGE_A_NVFP4``).
  2. ``act_mode = "w4a16"`` (default): BF16 activations are gathered per row into
     VMEM, each ``qb1`` / ``bk2`` K-block of ``float4_e2m1fn`` weights is widened
     in VMEM to ``bfloat16`` for ``BF16 x BF16 -> F32`` MXU dots with ``F32``
     block-scale accumulation, and the shared-expert visit quantizes tile rows
     online to ``FP8`` via ``quantize_block`` (matching ``_tp_chain``'s
     ``xla_quantized_matmul`` numerics).
  3. ``act_mode = "w4a8"``: token rows are quantized once per call via
     ``_quantize_rows(x, FP8)`` (one scale per row), gathered as ``FP8``, and
     contracted against ``FP4 -> FP8`` widened K-blocks on the ``FP8`` MXU.
  4. Both arms step ``w2`` in ``w2_n_chunk = 2048`` N-chunks so a full
     ``[tile_rows, H] float32`` accumulator never materializes in VMEM, packing
     256-column BF16 pairs directly into ``out_vmem`` via ``pack_elementwise``.
  5. Supports both ``EP2 x TP4`` (``expert_start = ep_rank * E_local``, filtering
     non-local routes while counting the TP8-sharded ``shared_experts`` once) and
     ``TP8`` (``expert_start = None``) over one 8-rank chunked
     ``reduce-scatter + all-gather`` combine.
  6. One core (``i_chunk``, default ``None`` = items 1-5 unchanged): for a stage
     that holds whole experts (TP1, ``I = 2048``), each routed tile loops over
     ``I / i_chunk`` chunks. A ring slot holds one chunk (gate columns
     ``[c*Ic, (c+1)*Ic)``, up columns ``[I + c*Ic, ...)``, ``w2`` rows
     ``[c*Ic, (c+1)*Ic)`` and their scales), the weight prefetch runs ``nb - 1``
     chunk steps ahead, and an ``F32 [tile_rows, H]`` VMEM accumulator sums the
     chunks' down projections before the BF16 pair pack. Chunk ``c`` at
     ``i_chunk = I / 4`` is exactly TP4 rank ``c``'s slice, with the same per-row
     intermediate requant (W4A8). The shared expert stays outside the kernel
     (``shared_* = None``); invalid routes read, in turn, the zero rows the
     kernel writes.
     ``axis_name=None`` sums each token's rows locally, with no cross-core
     reduction and no mesh.
"""

import functools
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as prefill_v2,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel import (  # noqa: E501
    _GATHER_UNROLL,
    _LANES,
    _LOOKAHEAD,
    _TILE_RUNGS,
    _VISIT_SLACK,
    _WEIGHT_DMA_PRIORITY,
    _byte_transpose4,
    _cdiv,
    _expert_counts,
    _visit_tables,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill.fused_moe_prefill_kernel_v2 import (  # noqa: E501
    _quantize_rows,
    _routing_plan,
    tile_rows_for,
)
from vllm_torchtpu.kernels.experimental.fused_moe_prefill_nvfp4 import (
    slab_rows as counting,
)
from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host
from vllm_torchtpu.kernels.fused_moe.v2.kernel import (
    DN,
    _intermediate_rows,
    _tile_row_scales,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

ActMode = Literal["w4a16", "w4a8"]

FP4 = jnp.float4_e2m1fn
FP8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16
F32 = jnp.float32

_PACK4 = 8
_H_ALIGN = 512
_PAIR_COLS = 2 * _LANES
_DEFAULT_W2_N_CHUNK = 2048
# Gate/up columns the one-core build sums over the K-blocks at a time: one
# MXU-wide block, so one block's F32 accumulator is live, not all 2 * i_chunk.
_GATE_UP_N_BLOCK = 256
_STATIC_MAX_TILE_ROWS = 256
_VMEM_ADMISSION_FRACTION = 0.875
_REF_BITCAST_JAX_VERSION = "0.9.1"

# Default Stage-A settings: 4-slot expert ring, 256-row tiles from T >= 4096,
# and 4 rungs (`tall_rung_rows=None`: [32, 64, 96, 128] at 128-row tiles and
# [64, 128, 192, 256] at 256-row tiles, where 8 rungs were measured much slower
# for W4A16 and no faster for W4A8).
STAGE_A_NVFP4: dict[str, Any] = dict(
    nb=4,
    tile_min=4096,
    flat=True,
    tall_rung_rows=None,
    w2_n_chunk=_DEFAULT_W2_N_CHUNK,
    act_mode="w4a16",
)

# One-core (TP1, whole experts) settings: Stage-A tiling at W4A8 over 512-column
# I-chunks (TP4's per-rank slice), shared expert outside the kernel, local combine.
# Chunk steps are skewed (see ``build_expert_kernel_nvfp4``): a 5-slot ring
# prefetches three chunk steps ahead, so step 0 can also wait for step 1's chunk
# with the slack a 4-slot ring gives one chunk (measured: 4 slots lose at T4096).
# 256-row tiles compute on three rungs, not four: in the served program the
# kernel's code size costs time of its own, and the fourth rung's bodies cost
# more than the dead rows they save.
ONE_CORE_NVFP4: dict[str, Any] = dict(
    STAGE_A_NVFP4,
    act_mode="w4a8",
    nb=5,
    i_chunk=512,
    skew=True,
    tall_rungs=(96, 160, 256),
)
# Rows of zeros the one-core build writes at slab row ``routes`` (the smallest
# tile); invalid routes point there, since NaN * 0 == NaN. They take the rows in
# turn: the combine's row DMAs of a padded step's routes serialize on one row.
_ZERO_ROWS = 128


def _routing_plan_ids(topk_ids, route_valid, experts: int):
    """Expert-major slab order for ``act_mode="w4a16"`` (no per-row scale array).

    Matches ``fused_moe_prefill_kernel_v2._routing_plan``'s two-sort permutation
    and visit-table layout while omitting the activation-scale payload.
    """
    tokens, topk = topk_ids.shape
    routes = tokens * topk
    route_expert = jnp.where(
        route_valid.reshape(-1), topk_ids.reshape(-1).astype(jnp.int32), experts
    )
    iota = jnp.arange(routes, dtype=jnp.int32)
    if routes < 1 << 20 and experts < 1 << 11:
        key = (route_expert.astype(jnp.uint32) << 20) | iota.astype(jnp.uint32)
        order = (lax.sort(key, is_stable=False) & ((1 << 20) - 1)).astype(jnp.int32)
    else:
        _, order = lax.sort((route_expert, iota), num_keys=1, is_stable=True)
    if routes <= 1 << 16:
        key = (order.astype(jnp.uint32) << 16) | iota.astype(jnp.uint32)
        slab_row = (lax.sort(key, is_stable=False) & 0xFFFF).astype(jnp.int32)
    else:
        _, slab_row = lax.sort((order, iota), num_keys=1, is_stable=False)
    return (
        order // topk,
        slab_row.reshape(tokens, topk),
        *_visit_tables(_expert_counts(route_expert, experts)),
    )


def _one_core_plan(
    topk_ids,
    route_valid,
    experts: int,
    x_scale,
    token_rows: int,
    scale_rows: int,
    weights=None,
):
    """``_routing_plan``'s tables for the one-core build, as the expert kernel
    takes them: each invalid route's slab row already points at its zero row,
    and the slab rows' tokens and scales come padded to ``token_rows`` and
    ``scale_rows`` x 128. One unstable sort of the packed keys gives the slab
    order; ``counting.routing_tables`` counts the slab rows and per-expert
    routes and the visit tables, and reads the tokens and scales off the
    sorted keys (no second sort, no counting fusion, no scale payload in the
    sort, no separate visit-table call). With ``weights`` the slab rows come
    in ``counting.in_tile_order`` and each route's coefficient follows the
    visit count, in the same order."""
    route_expert = jnp.where(route_valid, topk_ids.astype(jnp.int32), experts)
    sorted_key = lax.sort(counting.sort_keys(route_expert), is_stable=False)
    tables = counting.routing_tables(
        route_expert,
        sorted_key,
        x_scale,
        experts=experts,
        zero_rows=_ZERO_ROWS,
        token_rows=token_rows,
        scale_rows=scale_rows,
        visit_slack=_VISIT_SLACK,
        weights=weights,
    )
    slab_row, row_token, row_scale, *visits = tables[:6]
    return (row_token, slab_row, row_scale, *visits, tables[6][0], *tables[7:])


def _scale_blocks(scale, experts: int, n_cols: int) -> int | None:
    """Extract K-block count ``B`` from ``[E, B, 1, N]`` or ``[E, B, N]`` scales."""
    if scale.ndim == 4:
        e, b, one, cols = scale.shape
        return b if (e == experts and one == 1 and cols == n_cols) else None
    if scale.ndim == 3:
        e, b, cols = scale.shape
        return b if (e == experts and cols == n_cols) else None
    return None


def _valid_shared_scale(scale, n_cols: int) -> bool:
    return (
        scale.ndim in (1, 2, 3)
        and scale.shape[-1] == n_cols
        and math.prod(scale.shape) == n_cols
    )


def _scratch_vmem_bytes(
    *,
    tile_rows: int,
    h: int,
    i: int,
    i_s: int,
    b13: int,
    b2: int,
    act_mode: ActMode,
    nb: int,
    info,
    i_chunk: int | None = None,
    skew: bool = False,
) -> int:
    """Exact static Pallas VMEM scratch bytes declared in ``grid_spec``.

    With ``i_chunk`` (the one-core build) the ring slots hold one I-chunk, the
    shared expert is not resident, and an ``F32 [tile_rows, h]`` accumulator is
    added; ``skew`` adds two chunks' requantized intermediate rows.
    """
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    n_act = _LOOKAHEAD + 1
    lane_blocks = h // _LANES
    scale_window = tile_rows // _LANES + 1
    has_act_scale = act_mode == "w4a8"
    act_dtype = FP8 if has_act_scale else BF16

    common = (
        t((n_act, tile_rows, lane_blocks, _LANES), act_dtype)
        + (t((n_act, scale_window, _LANES), F32) if has_act_scale else 0)
        + t((2, tile_rows, lane_blocks, _LANES), BF16)
    )
    if i_chunk is not None:
        b2_chunk = b2 * i_chunk // i
        return (
            common
            + t((nb, h // _PACK4, 2 * i_chunk), jnp.uint32)
            + t((nb, i_chunk // _PACK4, h), jnp.uint32)
            + t((nb, b13, 1, 2 * i_chunk), F32)
            + t((nb, b2_chunk, 1, h), F32)
            + t((tile_rows, h), F32)
            + t((tile_rows, h), act_dtype)
            + (t((tile_rows, 1), F32) if has_act_scale else 0)
            + (
                t((2, tile_rows, i_chunk), act_dtype)
                + (t((2, tile_rows, 1), F32) if has_act_scale else 0)
                if skew
                else 0
            )
        )
    return (
        common
        + t((nb, h // _PACK4, 2 * i), jnp.uint32)
        + t((nb, i // _PACK4, h), jnp.uint32)
        + t((nb, b13, 1, 2 * i), F32)
        + t((nb, b2, 1, h), F32)
        + t((h, 2 * i_s), FP8)
        + t((i_s, h), FP8)
        + t((1, 2 * i_s), F32)
        + t((1, h), F32)
    )


def _vmem_plan(
    *,
    tile_rows: int,
    h: int,
    i: int,
    i_s: int,
    b13: int,
    b2: int,
    act_mode: ActMode,
    nb: int,
    w2_n_chunk: int,
    info,
    i_chunk: int | None = None,
    skew: bool = False,
) -> int | None:
    """Estimated VMEM bytes (scratch + peak body live values), or ``None``.

    With ``i_chunk`` the gate/up and down live values are one chunk wide and
    there is no shared-expert visit.
    """
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    has_act_scale = act_mode == "w4a8"
    act_dtype = FP8 if has_act_scale else BF16
    scratch_bytes = _scratch_vmem_bytes(
        tile_rows=tile_rows,
        h=h,
        i=i,
        i_s=i_s,
        b13=b13,
        b2=b2,
        act_mode=act_mode,
        nb=nb,
        info=info,
        i_chunk=i_chunk,
        skew=skew,
    )

    qb1 = h // b13
    bk2 = i // b2
    n_chunk = min(h, w2_n_chunk)
    i_live = i if i_chunk is None else i_chunk
    gate_up_live = (
        t((tile_rows, h), act_dtype)
        + t((qb1, 2 * i_live), act_dtype)
        + 2 * t((tile_rows, 2 * i_live), F32)
    )
    down_live = (
        t((tile_rows, i_live), act_dtype)
        + t((bk2, n_chunk), act_dtype)
        + 2 * t((tile_rows, n_chunk), F32)
    )
    if skew:
        # The step's own gate/up rows wait across the parked chunk's down.
        down_live += t((tile_rows, i_live), act_dtype) + (
            t((tile_rows, 1), F32) if has_act_scale else 0
        )
    shared_live = (
        t((tile_rows, h), BF16)
        + t((tile_rows, h), FP8)
        + 2 * t((tile_rows, max(2 * i_s, n_chunk)), F32)
        if i_chunk is None
        else 0
    )
    need = scratch_bytes + max(gate_up_live, down_live, shared_live)
    if need > int(info.vmem_capacity_bytes * _VMEM_ADMISSION_FRACTION):
        return None
    return need


def fused_moe_prefill_nvfp4_unsupported_reason(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    topk_weights,
    topk_ids,
    *,
    shared_gate_weight=None,
    act_mode: ActMode = "w4a16",
    nb: int = 4,
    w2_n_chunk: int = _DEFAULT_W2_N_CHUNK,
    i_chunk: int | None = None,
    skew: bool = False,
) -> str | None:
    """Return a human-readable refusal reason, or ``None`` if admitted.

    ``i_chunk`` selects the one-core build: the shared expert must be absent
    (all ``shared_*`` and ``shared_gate_weight`` ``None``) and ``I`` must split
    into whole chunks of whole ``w2`` scale blocks.
    """
    info = pltpu.get_tpu_info()
    if info.num_cores != 1 or not info.is_matmul_supported(FP8, FP8):
        return "needs a single-core TPU with native FP8 x FP8 matmul (TPU v7x+)"
    if act_mode not in ("w4a16", "w4a8"):
        return f"unsupported act_mode={act_mode!r}"
    if nb < 2:
        return f"nb={nb} < 2"
    if w2_n_chunk <= 0 or w2_n_chunk % _PAIR_COLS != 0:
        return f"w2_n_chunk={w2_n_chunk} is not a positive multiple of {_PAIR_COLS}"
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        return f"invalid operand ranks (x={x.ndim}D, w1={w1.ndim}D, w2={w2.ndim}D)"
    if i_chunk is not None:
        if any(
            a is not None
            for a in (
                shared_w1,
                shared_w2,
                shared_w1_scale,
                shared_w2_scale,
                shared_gate_weight,
            )
        ):
            return "i_chunk runs without the shared expert (pass shared_* = None)"
    elif (
        shared_w1 is None
        or shared_w2 is None
        or shared_w1_scale is None
        or shared_w2_scale is None
        or shared_w1.ndim != 2
        or shared_w2.ndim != 2
    ):
        return "missing or non-2D shared expert weights / scales"
    if topk_weights.ndim != 2 or topk_ids.ndim != 2:
        return "topk_weights and topk_ids must be 2D"

    tokens, h = x.shape
    experts, k1, two_i = w1.shape
    e2, i, out_h = w2.shape
    i_s = 0 if i_chunk is not None else shared_w2.shape[0]
    topk = topk_ids.shape[1]
    if tokens <= 0 or topk <= 0 or experts <= 0:
        return (
            f"non-positive dimension (tokens={tokens}, topk={topk}, experts={experts})"
        )
    if e2 != experts or k1 != h or out_h != h or two_i != 2 * i:
        return (
            f"mismatched routed weight shapes w1={tuple(w1.shape)}, "
            f"w2={tuple(w2.shape)} for hidden={h}"
        )
    if topk_ids.shape != (tokens, topk) or topk_weights.shape != (tokens, topk):
        return "mismatched topk_ids / topk_weights shapes"

    packed_row_tile = info.num_sublanes * _PACK4
    if h <= 0 or h % _H_ALIGN != 0 or h % _PAIR_COLS != 0 or h % packed_row_tile != 0:
        return (
            f"hidden size {h} is not aligned to "
            f"{_H_ALIGN} / {_PAIR_COLS} / {packed_row_tile}"
        )
    if i <= 0 or i % _LANES != 0 or i % packed_row_tile != 0:
        return f"routed intermediate {i} is not aligned to {_LANES} / {packed_row_tile}"
    if i_chunk is not None:
        if (
            i_chunk <= 0
            or i % i_chunk != 0
            or i_chunk % _LANES != 0
            or i_chunk % packed_row_tile != 0
        ):
            return (
                f"i_chunk={i_chunk} does not split i={i} into "
                f"{_LANES} / {packed_row_tile}-aligned chunks"
            )
    elif i_s <= 0 or i_s % _LANES != 0:
        return f"shared intermediate {i_s} is not a positive multiple of {_LANES}"
    elif shared_w1.shape != (h, 2 * i_s) or shared_w2.shape != (i_s, h):
        return (
            f"incompatible shared expert shapes sw1={tuple(shared_w1.shape)}, "
            f"sw2={tuple(shared_w2.shape)}"
        )
    elif not _valid_shared_scale(shared_w1_scale, 2 * i_s):
        return f"incompatible shared_w1_scale shape {tuple(shared_w1_scale.shape)}"
    elif not _valid_shared_scale(shared_w2_scale, h):
        return f"incompatible shared_w2_scale shape {tuple(shared_w2_scale.shape)}"
    if shared_gate_weight is not None and (
        shared_gate_weight.ndim not in (1, 2)
        or math.prod(shared_gate_weight.shape) != h
        or shared_gate_weight.dtype not in (BF16, F32)
    ):
        return "incompatible shared_gate_weight shape or dtype"

    b13 = _scale_blocks(w1_scale, experts, 2 * i)
    b2 = _scale_blocks(w2_scale, experts, h)
    min_block = max(_LANES, packed_row_tile)
    if b13 is None or b13 <= 0 or h % b13 != 0:
        return (
            f"incompatible w1_scale shape {tuple(w1_scale.shape)} "
            f"for h={h}, 2*i={2 * i}"
        )
    qb1 = h // b13
    if qb1 < min_block or qb1 % _LANES != 0 or qb1 % packed_row_tile != 0:
        return f"w1 quantization block {qb1} < {min_block} or unaligned"
    if b2 is None or b2 <= 0 or i % b2 != 0:
        return f"incompatible w2_scale shape {tuple(w2_scale.shape)} for i={i}, h={h}"
    bk2 = i // b2
    if bk2 < min_block or bk2 % _LANES != 0 or bk2 % packed_row_tile != 0:
        return f"w2 quantization block {bk2} < {min_block} or unaligned"
    if i_chunk is not None and i_chunk % bk2 != 0:
        return f"i_chunk={i_chunk} does not hold whole w2 scale blocks of {bk2}"
    if skew and (i_chunk is None or i // i_chunk < 2 or nb < 3):
        return f"skew needs i_chunk with >= 2 chunks and nb >= 3 (nb={nb})"

    if x.dtype != BF16:
        return f"activation dtype {x.dtype} != bfloat16"
    if w1.dtype != FP4 or w2.dtype != FP4:
        return f"routed weight dtypes {(w1.dtype, w2.dtype)} != float4_e2m1fn"
    if w1_scale.dtype != F32 or w2_scale.dtype != F32:
        return f"routed scale dtypes {(w1_scale.dtype, w2_scale.dtype)} != float32"
    if i_chunk is None and (shared_w1.dtype != FP8 or shared_w2.dtype != FP8):
        return (
            f"shared weight dtypes {(shared_w1.dtype, shared_w2.dtype)} "
            "!= float8_e4m3fn"
        )
    if i_chunk is None and (
        shared_w1_scale.dtype != F32 or shared_w2_scale.dtype != F32
    ):
        return (
            f"shared scale dtypes {(shared_w1_scale.dtype, shared_w2_scale.dtype)} "
            "!= float32"
        )
    if topk_ids.dtype != jnp.int32 or topk_weights.dtype not in (BF16, F32):
        return (
            f"routing dtypes topk_ids={topk_ids.dtype}, "
            f"topk_weights={topk_weights.dtype} unsupported"
        )

    plan = _vmem_plan(
        tile_rows=_STATIC_MAX_TILE_ROWS,
        h=h,
        i=i,
        i_s=i_s,
        b13=b13,
        b2=b2,
        act_mode=act_mode,
        nb=nb,
        w2_n_chunk=w2_n_chunk,
        info=info,
        i_chunk=i_chunk,
        skew=skew,
    )
    if plan is None:
        budget_mib = info.vmem_capacity_bytes * _VMEM_ADMISSION_FRACTION / (1 << 20)
        return (
            f"exceeds VMEM admission budget ({budget_mib:.1f} MiB) at "
            f"tile_rows={_STATIC_MAX_TILE_ROWS}, i={i}, nb={nb}"
            + ("" if i_chunk is None else f", i_chunk={i_chunk}")
        )
    return None


def can_use_fused_moe_prefill_nvfp4(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    topk_weights,
    topk_ids,
    *,
    shared_gate_weight=None,
    act_mode: ActMode = "w4a16",
    nb: int = 4,
    w2_n_chunk: int = _DEFAULT_W2_N_CHUNK,
    i_chunk: int | None = None,
    skew: bool = False,
) -> bool:
    """Static trace-time admission check (independent of token count ``T``)."""
    return (
        fused_moe_prefill_nvfp4_unsupported_reason(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            topk_weights,
            topk_ids,
            shared_gate_weight=shared_gate_weight,
            act_mode=act_mode,
            nb=nb,
            w2_n_chunk=w2_n_chunk,
            i_chunk=i_chunk,
            skew=skew,
        )
        is None
    )


@functools.cache
def build_expert_kernel_nvfp4(
    *,
    experts: int,
    h: int,
    i: int,
    i_s: int,
    b13: int,
    b2: int,
    tokens: int,
    routes: int,
    tile_rows: int,
    act_mode: ActMode = "w4a16",
    nb: int = 4,
    rung_rows: int | None = None,
    w2_n_chunk: int = _DEFAULT_W2_N_CHUNK,
    i_chunk: int | None = None,
    skew: bool = False,
    rungs: tuple[int, ...] | None = None,
):
    """Build the per-rank NVFP4 routed + online-FP8 shared expert Pallas call.

    With ``i_chunk`` (the one-core build) there is no shared-expert visit or
    operand, each routed tile runs ``i // i_chunk`` chunk steps through the
    weight ring, and the kernel writes ``_ZERO_ROWS`` zero rows at slab row
    ``routes``.

    ``skew`` (one-core build) runs chunk ``c``'s gate/up and chunk ``c - 1``'s
    down projection in the same chunk step, with chunk ``c - 1``'s requantized
    rows parked in VMEM, plus one last step for the last chunk's down
    projection. A step's MXU weight pushes then share their basic block with
    the other chunk's vector work (SiLU, requant, accumulate) instead of
    leaving it serialized after them. The arithmetic is unchanged.

    Skewed, a tile always gathers at least ``rungs[0]`` activation rows (rows
    past its live rows are dead rows, as for any rung), and each step with a
    down projection issues an equal share of those copies for the tile
    ``_LOOKAHEAD`` ahead inside its basic block, where the scalar issue work
    shares bundles with the step's matmuls; only the rows beyond them are
    issued by the scalar loop before the tile. A tile dispatches on its rung
    once, and its step 0 waits for chunks 0 and 1, so steps 0 and 1 share one
    region between DMA waits.

    ``rungs`` (exclusive with ``rung_rows``) are the row heights a tile is
    computed at, rising in multiples of 32 rows to ``tile_rows``. Rows are
    independent, so the rung only decides how many dead rows a tile computes.
    """
    if act_mode not in ("w4a16", "w4a8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected w4a16 or w4a8")
    if w2_n_chunk <= 0 or w2_n_chunk % _PAIR_COLS != 0:
        raise ValueError(f"w2_n_chunk={w2_n_chunk} must be a positive multiple of 256")
    chunked = i_chunk is not None
    if chunked and tile_rows < _ZERO_ROWS:
        raise ValueError(
            f"tile_rows={tile_rows} cannot hold the {_ZERO_ROWS} zero rows "
            "the one-core build writes from its first output tile"
        )
    if chunked and (
        i_chunk <= 0
        or i % i_chunk != 0
        or i_chunk % _LANES != 0
        or i_chunk % (i // b2) != 0
    ):
        raise ValueError(
            f"i_chunk={i_chunk} must split i={i} into {_LANES}-aligned chunks of "
            f"whole w2 scale blocks ({i // b2})"
        )

    has_act_scale = act_mode == "w4a8"
    act_dtype = FP8 if has_act_scale else BF16
    n_act = _LOOKAHEAD + 1
    window = tile_rows + _LANES
    scale_window = tile_rows // _LANES + 1
    explicit_rungs = rungs
    if rungs is None:
        n_rungs = _TILE_RUNGS if rung_rows is None else tile_rows // rung_rows
        rungs = tuple(tile_rows * (r + 1) // n_rungs for r in range(n_rungs))
    elif rung_rows is not None:
        raise ValueError("pass rung_rows or rungs, not both")
    else:
        rungs = tuple(rungs)
        # 32 rows: one FP8 LHS vreg (8 sublanes x 4 packed rows) per MXU matmul.
        if (
            not rungs
            or any(r <= 0 or r % 32 for r in rungs)
            or list(rungs) != sorted(set(rungs))
            or rungs[-1] != tile_rows
        ):
            raise ValueError(
                f"rungs={rungs} must rise in multiples of 32 rows to "
                f"tile_rows={tile_rows}"
            )
    lane_blocks = h // _LANES
    lhs_from_words = (
        has_act_scale
        and lane_blocks % 4 == 0
        and all(r % (4 * 8) == 0 for r in rungs)
        and math.gcd(lane_blocks, 32) <= 16
    )
    out_by_pairs = lane_blocks % 2 == 0 and all(r % 8 == 0 for r in rungs)

    qb1 = h // b13
    bk2 = i // b2
    rows1_u32 = qb1 // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)
    # Ring geometry: one whole expert per slot, or one I-chunk per slot.
    ic = i_chunk if chunked else i
    assert ic is not None
    n_steps = i // ic
    b2_ring = b2 // n_steps
    if skew and (not chunked or n_steps < 2 or nb < 3):
        raise ValueError(f"skew needs i_chunk with >= 2 chunks and nb >= 3 (nb={nb})")
    # Chunk steps the weight prefetch runs ahead. Skewed, step k still reads
    # chunk k - 1's w2 slot, so the prefetch fills the slot of step k - 2.
    ahead = nb - 2 if skew else nb - 1
    # Rows of every tile's gather that the skewed down steps issue (see above).
    step_rows = rungs[0] if skew else 0
    if step_rows % _GATHER_UNROLL:
        raise ValueError(
            f"skew needs rungs[0]={step_rows} in whole {_GATHER_UNROLL}-row blocks"
        )
    # Each of the n_steps down steps issues step_part of them; the last, peeled
    # one also issues the remainder.
    step_part = step_rows // n_steps if skew else 0

    # A visit whose last tile holds at most split_rem rows is split into two
    # visits that share its last two tiles' rows evenly: two tiles at a lower
    # rung then compute fewer rows than a full tile plus the remainder at its
    # rung (rows are independent, so the slab is unchanged). split_rem is the
    # largest remainder up to which every remainder computes fewer rows.
    def _rung(n):
        return next(r for r in rungs if n <= r)

    split_rem = 0
    while chunked and tile_rows & (tile_rows - 1) == 0 and split_rem < tile_rows:
        pair = tile_rows + split_rem + 1
        if 2 * _rung(_cdiv(pair, 2)) >= tile_rows + _rung(split_rem + 1):
            break
        split_rem += 1
    # Each split visit holds more than one tile of routes.
    split_visits = routes // (tile_rows + 1) if split_rem else 0

    shared = experts
    slab_rows = routes + tile_rows if chunked else routes + tokens + tile_rows
    scale_rows = (_cdiv(slab_rows, _LANES) + 1) if has_act_scale else 0
    token_rows = _cdiv(routes, _LANES) * _LANES + window

    def split_visit_tables(tables, out):
        # Copies the visit tables into `out` with each visit whose last tile
        # holds at most split_rem rows split in two: the first keeps its full
        # tiles but the last and half the last two tiles' rows, the second the
        # rest. Returns the visit count. Every entry is walked (an unused one
        # has 0 rows and adds no visit), so the loop unrolls.
        def visit(v, j):
            expert, start, n = (tab[v] for tab in tables)
            # The last tile holds rem = 1 + (n - 1) % tile_rows rows (a power of
            # two: bit operations, no signed division).
            rem = 1 + ((n - 1) & (tile_rows - 1))
            split = jnp.logical_and(n > tile_rows, rem <= split_rem)
            first = jnp.where(split, n - lax.shift_right_logical(tile_rows + rem, 1), n)
            ends = ((expert, expert), (start, start + first), (first, n - first))
            for tab, (a, b) in zip(out, ends):
                tab[j] = a
                tab[j + 1] = b
            return j + (n > 0).astype(jnp.int32) + split.astype(jnp.int32)

        entries = tables[0].shape[0]
        assert out[0].shape[0] >= entries + split_visits + 2, (entries, out[0].shape)
        return lax.fori_loop(0, entries, visit, jnp.int32(0), unroll=8)

    def kernel(*refs):
        refs = list(refs)
        visit_expert, visit_start, visit_rows, num_visits = refs[:4]
        k0 = 4
        if has_act_scale:
            x_hbm, row_scale_hbm, row_token_hbm = refs[k0 : k0 + 3]
            k0 += 3
        else:
            x_hbm, row_token_hbm = refs[k0 : k0 + 2]
            row_scale_hbm = None
            k0 += 2
        w1_hbm, w2_hbm, w1_scale_hbm, w2_scale_hbm = refs[k0 : k0 + 4]
        k0 += 4
        if not chunked:
            (
                shared_w1_hbm,
                shared_w2_hbm,
                shared_w1_scale_hbm,
                shared_w2_scale_hbm,
            ) = refs[k0 : k0 + 4]
            k0 += 4
        slab_hbm = refs[k0]
        k0 += 1
        act_vmem = refs[k0]
        k0 += 1
        act_scale_vmem = None
        if has_act_scale:
            act_scale_vmem = refs[k0]
            k0 += 1
        (
            out_vmem,
            w1_ring,
            w2_ring,
            w1_scale_ring,
            w2_scale_ring,
            token_window,
            act_sems,
            window_sems,
            out_sems,
            ring_sems,
        ) = refs[k0 : k0 + 10]
        k0 += 10
        if chunked:
            acc_vmem, lhs_vmem = refs[k0 : k0 + 2]
            k0 += 2
            row_scale_vmem = None
            if has_act_scale:
                row_scale_vmem = refs[k0]
                k0 += 1
            mid_vmem = mid_scale_vmem = None
            if skew:
                mid_vmem = refs[k0]
                k0 += 1
                if has_act_scale:
                    mid_scale_vmem = refs[k0]
                    k0 += 1
        else:
            (
                shared_w1_vmem,
                shared_w2_vmem,
                shared_w1_scale_vmem,
                shared_w2_scale_vmem,
                shared_sem,
            ) = refs[k0 : k0 + 5]
            k0 += 5
        if split_rem:
            split_tables = refs[k0 : k0 + 3]
            k0 += 3
        assert k0 == len(refs), (k0, len(refs))

        if not hasattr(w1_hbm, "bitcast"):
            raise NotImplementedError(
                f"fused_moe_prefill_nvfp4 views 4-bit weight refs as packed uint32 "
                f"words via {type(w1_hbm).__name__}.bitcast, missing in jax "
                f"{jax.__version__} (built against jax {_REF_BITCAST_JAX_VERSION})."
            )
        w1_u32 = w1_hbm.bitcast(jnp.uint32)
        w2_u32 = w2_hbm.bitcast(jnp.uint32)

        n_visit = num_visits[0]
        if split_rem:
            n_visit = split_visit_tables(
                (visit_expert, visit_start, visit_rows), split_tables
            )
            visit_expert, visit_start, visit_rows = split_tables

        def is_shared(v):
            return visit_expert[v] == shared

        def ring_copies(expert, slot):
            srcs = (
                w1_u32.at[expert],
                w2_u32.at[expert],
                w1_scale_hbm.at[expert],
                w2_scale_hbm.at[expert],
            )
            dsts = (
                w1_ring.at[slot],
                w2_ring.at[slot],
                w1_scale_ring.at[slot],
                w2_scale_ring.at[slot],
            )
            return [
                pltpu.make_async_copy(s, d, ring_sems.at[slot])
                for s, d in zip(srcs, dsts)
            ]

        # The shared refs are bound only when not chunked; pyrefly cannot follow that.
        shared_copies = (
            []
            if chunked
            else [
                pltpu.make_async_copy(s, d, shared_sem)  # pyrefly: ignore[unbound-name]
                for s, d in zip(
                    (
                        shared_w1_hbm.at[0],  # pyrefly: ignore[unbound-name]
                        shared_w2_hbm.at[0],  # pyrefly: ignore[unbound-name]
                        shared_w1_scale_hbm.at[0],  # pyrefly: ignore[unbound-name]
                        shared_w2_scale_hbm.at[0],  # pyrefly: ignore[unbound-name]
                    ),
                    (
                        shared_w1_vmem,  # pyrefly: ignore[unbound-name]
                        shared_w2_vmem,  # pyrefly: ignore[unbound-name]
                        shared_w1_scale_vmem,  # pyrefly: ignore[unbound-name]
                        shared_w2_scale_vmem,  # pyrefly: ignore[unbound-name]
                    ),
                )
            ]
        )

        def start_weights(v):
            @pl.when(jnp.logical_not(is_shared(v)))
            def _():
                for c in ring_copies(visit_expert[v], lax.rem(v, nb)):
                    c.start(priority=_WEIGHT_DMA_PRIORITY)

        def wait_weights(v):
            @pl.when(jnp.logical_not(is_shared(v)))
            def _():
                for c in ring_copies(0, lax.rem(v, nb)):
                    c.wait()

            @pl.when(is_shared(v))
            def _():
                for c in shared_copies:
                    c.wait()

        def chunk_copies(expert, c, slot):
            # One I-chunk of one expert into ring slot `slot`: gate columns
            # [c*ic, (c+1)*ic) and up columns [i + c*ic, ...) into the slot's two
            # halves, w2 rows [c*ic, (c+1)*ic) (8 per uint32 word) and the
            # matching w1 scale columns / w2 scale blocks.
            if isinstance(c, int):
                gate_col, up_col, w2_row = c * ic, i + c * ic, c * (ic // _PACK4)
            else:
                gate_col = pl.multiple_of(c * ic, ic)
                up_col = pl.multiple_of(c * ic + i, ic)
                w2_row = pl.multiple_of(c * (ic // _PACK4), ic // _PACK4)
            srcs = (
                w1_u32.at[expert, :, pl.ds(gate_col, ic)],
                w1_u32.at[expert, :, pl.ds(up_col, ic)],
                w2_u32.at[expert, pl.ds(w2_row, ic // _PACK4)],
                w1_scale_hbm.at[expert, :, :, pl.ds(gate_col, ic)],
                w1_scale_hbm.at[expert, :, :, pl.ds(up_col, ic)],
                w2_scale_hbm.at[expert, pl.ds(c * b2_ring, b2_ring)],
            )
            dsts = (
                w1_ring.at[slot, :, pl.ds(0, ic)],
                w1_ring.at[slot, :, pl.ds(ic, ic)],
                w2_ring.at[slot],
                w1_scale_ring.at[slot, :, :, pl.ds(0, ic)],
                w1_scale_ring.at[slot, :, :, pl.ds(ic, ic)],
                w2_scale_ring.at[slot],
            )
            return [
                pltpu.make_async_copy(s, d, ring_sems.at[slot])
                for s, d in zip(srcs, dsts)
            ]

        def start_chunk(v, c, slot):
            for cp_ in chunk_copies(visit_expert[v], c, slot):
                cp_.start(priority=_WEIGHT_DMA_PRIORITY)

        def wait_chunk(slot):
            for cp_ in chunk_copies(0, 0, slot):
                cp_.wait()

        def next_tile(v, t):
            more = (t + 1) * tile_rows < visit_rows[v]
            return jnp.where(more, v, v + 1), jnp.where(more, t + 1, 0)

        def next_chunk(v, t, c):
            # The chunk step after (visit v, tile t, chunk c): every tile of a
            # visit streams all of its expert's chunks again.
            vn, tn = next_tile(v, t)
            last = c == n_steps - 1
            return (
                jnp.where(last, vn, v),
                jnp.where(last, tn, t),
                jnp.where(last, 0, c + 1),
            )

        def tile_start(v, t):
            return visit_start[v] + t * tile_rows

        def tile_live(v, t):
            return jnp.minimum(visit_rows[v] - t * tile_rows, tile_rows)

        def window_copy(start, slot):
            aligned = pl.multiple_of(start - lax.rem(start, _LANES), _LANES)
            lo = slot * window
            if not isinstance(lo, int):
                lo = pl.multiple_of(lo, _LANES)
            return pltpu.make_async_copy(
                row_token_hbm.at[pl.ds(aligned, window)],
                token_window.at[pl.ds(lo, window)],
                window_sems.at[slot],
            )

        def start_window(v, t, slot):
            @pl.when(jnp.logical_and(v < n_visit, jnp.logical_not(is_shared(v))))
            def _():
                window_copy(tile_start(v, t), slot).start()

        def wait_window(v, t, slot):
            @pl.when(jnp.logical_not(is_shared(v)))
            def _():
                window_copy(tile_start(v, t), slot).wait()

        def scale_copy(start, slot):
            assert row_scale_hbm is not None and act_scale_vmem is not None
            return pltpu.make_async_copy(
                row_scale_hbm.at[pl.ds(start // _LANES, scale_window)],
                act_scale_vmem.at[slot],
                act_sems.at[slot],
            )

        def row_copy(token, slot, r):
            return pltpu.make_async_copy(
                x_hbm.at[token], act_vmem.at[slot, r], act_sems.at[slot]
            )

        def tile_rows_gathered(v, t):
            n = _cdiv(tile_live(v, t), _GATHER_UNROLL) * _GATHER_UNROLL
            return jnp.maximum(n, step_rows) if step_rows else n

        def issue_tile(v, t, slot, wslot, defer_head=False):
            # defer_head: the skewed down steps issue the first step_rows rows
            # and the last one the scale copy (after them, so each wait takes
            # its own copies).
            start = tile_start(v, t)
            r_lo = step_rows if defer_head else 0

            def gather_routed():
                def block(b, ptr):
                    r0 = b * _GATHER_UNROLL
                    for u in range(_GATHER_UNROLL):
                        row_copy(token_window[ptr + u], slot, r0 + u).start()
                    return ptr + _GATHER_UNROLL

                ptr0 = wslot * window + lax.rem(start, _LANES) + r_lo
                lax.fori_loop(
                    r_lo // _GATHER_UNROLL,
                    tile_rows_gathered(v, t) // _GATHER_UNROLL,
                    block,
                    ptr0,
                )

            @pl.when(is_shared(v))
            def _():
                n = tile_live(v, t)
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(t * tile_rows, n)],
                    act_vmem.at[slot, pl.ds(0, n)],
                    act_sems.at[slot],
                ).start()

            @pl.when(jnp.logical_not(is_shared(v)))
            def _():
                gather_routed()

            if has_act_scale and not defer_head:
                scale_copy(start, slot).start()

        def wait_rows(slot, n, start):
            pltpu.make_async_copy(
                act_vmem.at[slot, pl.ds(0, n)],
                act_vmem.at[slot, pl.ds(0, n)],
                act_sems.at[slot],
            ).wait()
            if has_act_scale:
                scale_copy(start, slot).wait()

        def wait_tile(v, t, slot):
            n = jnp.where(is_shared(v), tile_live(v, t), tile_rows_gathered(v, t))
            wait_rows(slot, n, tile_start(v, t))

        def out_copy(start, parity, n):
            return pltpu.make_async_copy(
                out_vmem.at[parity, pl.ds(0, n)],
                slab_hbm.at[pl.ds(start, n)],
                out_sems.at[parity],
            )

        def out_wait(parity, n):
            pltpu.make_async_copy(
                out_vmem.at[parity, pl.ds(0, n)],
                out_vmem.at[parity, pl.ds(0, n)],
                out_sems.at[parity],
            ).wait()

        # ---- prologue ----
        if chunked:
            # The zero rows invalid routes read; tile 0 (parity 0) waits for this
            # copy before it writes out_vmem[0] (n_out0 starts at _ZERO_ROWS).
            out_vmem[0, pl.ds(0, _ZERO_ROWS)] = jnp.zeros(
                (_ZERO_ROWS, lane_blocks, _LANES), BF16
            )
            out_copy(routes, 0, _ZERO_ROWS).start()
            # The first `ahead` chunk steps; the cursor (vp, tp, cp) then names
            # the next chunk step to prefetch.
            vp = tp = cp = jnp.int32(0)
            for k in range(ahead):

                @pl.when(vp < n_visit)
                def _(k=k, vp=vp, cp=cp):
                    start_chunk(vp, cp, k)

                more = vp < n_visit
                vq, tq, cq = next_chunk(vp, tp, cp)
                vp = jnp.where(more, vq, vp)
                tp = jnp.where(more, tq, tp)
                cp = jnp.where(more, cq, cp)
        else:
            vp = tp = cp = None  # no chunk cursor without i_chunk
            for c in shared_copies:
                c.start(priority=_WEIGHT_DMA_PRIORITY)
            for k in range(nb - 1):

                @pl.when(k < n_visit)
                def _(k=k):
                    start_weights(jnp.int32(k))

        z = jnp.int32(0)
        start_window(z, z, 0)
        vi, ti = z, z
        for k in range(_LOOKAHEAD):

            @pl.when(vi < n_visit)
            def _(k=k, vi=vi, ti=ti):
                wait_window(vi, ti, k % 2)
                issue_tile(vi, ti, k % n_act, k % 2)
                vw, tw = next_tile(vi, ti)
                start_window(vw, tw, (k + 1) % 2)

            vi, ti = next_tile(vi, ti)

        def tile_body(carry):
            v, t, g, n_out0, n_out1, vi, ti, *cursor = carry
            p = lax.rem(g, 2)
            aslot = lax.rem(g, n_act)

            if not chunked:

                @pl.when(t == 0)
                def _():
                    wait_weights(v)

                    @pl.when(v + nb - 1 < n_visit)
                    def _():
                        start_weights(v + nb - 1)

            wait_tile(v, t, aslot)

            vn, tn = next_tile(v, t)
            gi = g + _LOOKAHEAD
            islot = lax.rem(gi, n_act)

            @pl.when(vi < n_visit)
            def _():
                wait_window(vi, ti, lax.rem(gi, 2))
                issue_tile(vi, ti, islot, lax.rem(gi, 2), defer_head=skew)
                vw, tw = next_tile(vi, ti)
                start_window(vw, tw, lax.rem(gi + 1, 2))

            # Tile gi's first slab row and its first token in its window slot.
            # Past the last tile, the down steps gather rows anyway (the slot
            # still holds tile gi - 2's tokens); the epilogue waits for them.
            start_i = jnp.where(vi < n_visit, tile_start(vi, ti), 0)
            ptr_i = lax.rem(gi, 2) * window + lax.rem(start_i, _LANES)

            vi_n, ti_n = next_tile(vi, ti)
            vi_n = jnp.where(vi < n_visit, vi_n, vi)
            ti_n = jnp.where(vi < n_visit, ti_n, ti)

            slot = None if chunked else lax.rem(v, nb)
            start = tile_start(v, t)
            live = tile_live(v, t)
            n_prev = jnp.where(p == 0, n_out0, n_out1)

            @pl.when(n_prev > 0)
            def _():
                out_wait(p, n_prev)

            def build_lhs(rows):
                if lhs_from_words:
                    wpr = lane_blocks // 4
                    a32 = (
                        act_vmem.at[aslot]
                        .bitcast(jnp.uint32)
                        .reshape(tile_rows * wpr, _LANES)
                    )
                    blocks = []
                    for k in range(wpr):
                        quads = [
                            a32[pl.ds(t_ * wpr + k, rows // 4, stride=4 * wpr)]
                            for t_ in range(4)
                        ]
                        blocks += [
                            pltpu.bitcast(b, act_dtype) for b in _byte_transpose4(quads)
                        ]
                    return jnp.concatenate(blocks, axis=1)
                act = act_vmem[aslot, pl.ds(0, rows)].astype(BF16)
                return act.reshape(rows, h).astype(act_dtype)

            def store_out_chunk(out_chunk, par, out32, half, rows, n0, width):
                if out_by_pairs:
                    assert out32 is not None
                    q_base = n0 // _PAIR_COLS
                    for q_local in range(width // _PAIR_COLS):
                        pair = [
                            out_chunk[
                                :,
                                (2 * q_local + j) * _LANES : (2 * q_local + j + 1)
                                * _LANES,
                            ]
                            for j in range(2)
                        ]
                        out32[pl.ds(q_base + q_local, rows, stride=half)] = (
                            pltpu.pack_elementwise(pair, packed_dtype=BF16)
                        )
                else:
                    lb0 = n0 // _LANES
                    lb_w = width // _LANES
                    out_vmem[par, pl.ds(0, rows), pl.ds(lb0, lb_w), :] = (
                        out_chunk.reshape(rows, lb_w, _LANES).astype(BF16)
                    )

            def routed_mid(rows, wslot, inter, act=None, act_scale=None):
                # Gate/up over ring slot `wslot` ([h, 2 * inter] FP4, block
                # scales), through SiLU x up and, in W4A8, the per-row FP8
                # requant of these `inter` columns. `act` / `act_scale`: the
                # tile's LHS and row scales as built, for the step that builds
                # them.
                if chunked:
                    if act is None:
                        act = lhs_vmem[pl.ds(0, rows)]
                    if act_scale is None and has_act_scale:
                        act_scale = row_scale_vmem[pl.ds(0, rows)]
                else:
                    act = build_lhs(rows)
                    if has_act_scale:
                        assert act_scale_vmem is not None
                        act_scale = _tile_row_scales(act_scale_vmem[aslot], start, rows)
                    else:
                        act_scale = None
                # Each column block is summed over every K-block before the next.
                n_blk = _GATE_UP_N_BLOCK if chunked else 2 * inter
                assert (2 * inter) % n_blk == 0, (inter, n_blk)
                blocks = []
                for n0 in range(0, 2 * inter, n_blk):
                    acc_n = None
                    for b in range(b13):
                        wb1 = pltpu.bitcast(
                            w1_ring[
                                wslot,
                                pl.ds(b * rows1_u32, rows1_u32),
                                pl.ds(n0, n_blk),
                            ],
                            FP4,
                        ).astype(act_dtype)
                        part = lax.dot_general(
                            # pyrefly: ignore[bad-argument-type]
                            act[:, b * qb1 : (b + 1) * qb1],
                            wb1,
                            DN,
                            preferred_element_type=F32,
                        )
                        scaled = part * w1_scale_ring[wslot, b, :, n0 : n0 + n_blk]
                        acc_n = scaled if acc_n is None else acc_n + scaled
                    blocks.append(acc_n)
                acc1 = blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, 1)
                return _intermediate_rows(
                    acc1,
                    act_scale,
                    inter,
                    w1s=None,
                    act_fn="silu",
                    w1b=None,
                    requantize=has_act_scale,
                )

            def routed_down(mid, mid_scale, wslot, n_b2, n0, width):
                # Down projection of `mid` into output columns [n0, n0 + width)
                # over ring slot `wslot`'s n_b2 K-blocks of w2.
                acc2 = None
                for c in range(n_b2):
                    wb2 = pltpu.bitcast(
                        w2_ring[
                            wslot,
                            pl.ds(c * rows2_u32, rows2_u32),
                            pl.ds(n0, width),
                        ],
                        FP4,
                    ).astype(act_dtype)
                    part2 = lax.dot_general(
                        mid[:, c * bk2 : (c + 1) * bk2],
                        wb2,
                        DN,
                        preferred_element_type=F32,
                    )
                    s_part = part2 * w2_scale_ring[wslot, c, :, n0 : n0 + width]
                    acc2 = s_part if acc2 is None else acc2 + s_part
                assert acc2 is not None
                return acc2 * mid_scale if mid_scale is not None else acc2

            def compute_routed(rows):
                mid, mid_scale = routed_mid(rows, slot, i)
                half = lane_blocks // 2
                for par in range(2):

                    @pl.when(p == par)
                    def _(par=par):
                        out32 = (
                            out_vmem.at[par]
                            .bitcast(jnp.uint32)
                            .reshape(tile_rows * half, _LANES)
                            if out_by_pairs
                            else None
                        )
                        for n0 in range(0, h, n_chunk):
                            width = min(n_chunk, h - n0)
                            out_chunk = routed_down(mid, mid_scale, slot, b2, n0, width)
                            store_out_chunk(
                                out_chunk, par, out32, half, rows, n0, width
                            )

            def compute_chunk(rows, wslot, first, last):
                mid, mid_scale = routed_mid(rows, wslot, ic)
                chunk_down(rows, wslot, mid, mid_scale, first, last)

            def chunk_down(rows, wslot, mid, mid_scale, first, last):
                # One I-chunk of a routed tile (``first`` / ``last`` static): its
                # down projection starts the F32 accumulator, is added into it,
                # or, for the tile's last chunk, completes the sum and packs it
                # to BF16 straight into out_vmem[p]. Static, so each product
                # streams into its consumer instead of being held whole across
                # a branch.
                half = lane_blocks // 2
                out32 = None
                if last and out_by_pairs:
                    # out_vmem[p] as packed BF16 pair rows (p is traced here).
                    par_rows = tile_rows * half
                    out32 = (
                        out_vmem.bitcast(jnp.uint32)
                        .reshape(2 * par_rows, _LANES)
                        .at[pl.ds(pl.multiple_of(p * par_rows, par_rows), par_rows)]
                    )
                for n0 in range(0, h, n_chunk):
                    width = min(n_chunk, h - n0)
                    out_chunk = routed_down(mid, mid_scale, wslot, b2_ring, n0, width)
                    tile_cols = (pl.ds(0, rows), pl.ds(n0, width))
                    if not first:
                        out_chunk = acc_vmem[tile_cols] + out_chunk
                    if last:
                        store_out_chunk(out_chunk, p, out32, half, rows, n0, width)
                    else:
                        acc_vmem[tile_cols] = out_chunk

            def compute_shared(rows):
                # Shared-expert quantization and rounding contract:
                # Match the TP-chain FP8 shared-expert path operation-for-operation.
                # In w4a16, quantize each BF16 activation row dynamically to FP8
                # via quantize_block(..., axis=1), accumulate the FP8xFP8 matmul in
                # F32, multiply by the row and channel scales, round to BF16 before
                # SiLU*up, and dynamically requantize the BF16 intermediate per row
                # for the down projection. In w4a8, reuse the pre-quantized FP8
                # input activations and scales directly.
                if has_act_scale:
                    assert act_scale_vmem is not None
                    act_fp8 = build_lhs(rows)
                    act_scale = _tile_row_scales(act_scale_vmem[aslot], start, rows)
                    gu = lax.dot_general(
                        # pyrefly: ignore[bad-argument-type]
                        act_fp8,
                        shared_w1_vmem[...],
                        DN,
                        preferred_element_type=F32,
                    )
                    mid_q, mid_scale = _intermediate_rows(
                        gu,
                        act_scale,
                        i_s,
                        w1s=shared_w1_scale_vmem[...],
                        act_fn="silu",
                        w1b=None,
                        requantize=True,
                    )
                    assert mid_scale is not None
                else:
                    act_bf16 = build_lhs(rows)
                    sxq, sxs = quantize_block(act_bf16, axis=1, target_dtype=FP8)
                    sxs = sxs.astype(F32)
                    gu = lax.dot_general(
                        sxq,
                        shared_w1_vmem[...],
                        DN,
                        preferred_element_type=F32,
                    )
                    gu_bf16 = (gu * sxs * shared_w1_scale_vmem[...]).astype(BF16)
                    mid_bf16 = (
                        jax.nn.silu(gu_bf16[:, :i_s].astype(F32)).astype(BF16)
                        * gu_bf16[:, i_s:]
                    )
                    mid_q, mid_scale = quantize_block(
                        mid_bf16, axis=1, target_dtype=FP8
                    )
                    mid_scale = mid_scale.astype(F32)

                half = lane_blocks // 2
                for par in range(2):

                    @pl.when(p == par)
                    def _(par=par):
                        out32 = (
                            out_vmem.at[par]
                            .bitcast(jnp.uint32)
                            .reshape(tile_rows * half, _LANES)
                            if out_by_pairs
                            else None
                        )
                        for n0 in range(0, h, n_chunk):
                            width = min(n_chunk, h - n0)
                            acc2 = lax.dot_general(
                                mid_q,
                                shared_w2_vmem[:, pl.ds(n0, width)],
                                DN,
                                preferred_element_type=F32,
                            )
                            out_chunk = (
                                acc2
                                * mid_scale
                                * shared_w2_scale_vmem[:, n0 : n0 + width]
                            )
                            store_out_chunk(
                                out_chunk, par, out32, half, rows, n0, width
                            )

            def compute_visit(rows):
                @pl.when(is_shared(v))
                def _():
                    compute_shared(rows)

                @pl.when(jnp.logical_not(is_shared(v)))
                def _():
                    compute_routed(rows)

            def chunk_step(c, cur, first, last):
                # Chunk step k = g * n_steps + c: wait for its ring slot, prefetch
                # the step nb - 1 ahead (the cursor) into the slot step k - 1 used,
                # then compute chunk c at the tile's rung.
                vp, tp, cp = cur
                k = g * n_steps + c
                wslot = lax.rem(k, nb)
                wait_chunk(wslot)

                @pl.when(vp < n_visit)
                def _():
                    start_chunk(vp, cp, lax.rem(k + ahead, nb))

                more = vp < n_visit
                vq, tq, cq = next_chunk(vp, tp, cp)
                for r, rows in enumerate(rungs):
                    below = rungs[r - 1] if r else 0

                    @pl.when(jnp.logical_and(live > below, live <= rows))
                    def _(rows=rows):
                        compute_chunk(rows, wslot, first, last)

                return (
                    jnp.where(more, vq, vp),
                    jnp.where(more, tq, tp),
                    jnp.where(more, cq, cp),
                )

            def skew_cursor(cur):
                # The prefetch cursor one gate step on.
                vp, tp, cp = cur
                more = vp < n_visit
                vq, tq, cq = next_chunk(vp, tp, cp)
                return (
                    jnp.where(more, vq, vp),
                    jnp.where(more, tq, tp),
                    jnp.where(more, cq, cp),
                )

            def skew_step(c, cur, rows, gate, down, down_first, down_last):
                # Skewed chunk step c (static ``gate`` / ``down``) at ``rows``:
                # wait for chunk c's ring slot and prefetch the step ``ahead``
                # on, then run chunk c's gate/up and chunk c - 1's down
                # projection from the rows it parked in mid_vmem[(c - 1) % 2].
                k = g * n_steps + c
                # Step 0 also waits for step 1's chunk and issues step 1's
                # prefetch, so steps 0 and 1 share one region between waits.
                waits = (0,)
                if isinstance(c, int) and c < 2:
                    waits = (0, 1) if c == 0 else ()
                for j in waits if gate else ():
                    vp, tp, cp = cur
                    wait_chunk(lax.rem(k + j, nb))

                    @pl.when(vp < n_visit)
                    def _(vp=vp, cp=cp, j=j):
                        start_chunk(vp, cp, lax.rem(k + j + ahead, nb))

                    cur = skew_cursor(cur)
                park, parked = lax.rem(c, 2), lax.rem(c + 1, 2)
                if down:
                    # Each down step issues its share of the step rows.
                    r0 = (c - 1) * step_part
                    n_rows = step_rows - r0 if down_last else step_part
                    for u in range(n_rows):
                        row_copy(token_window[ptr_i + r0 + u], islot, r0 + u).start()
                if has_act_scale and not gate:
                    # After the rows, so each wait takes its own copies.
                    scale_copy(start_i, islot).start()
                if gate and isinstance(c, int) and c == 0:
                    # The tile's LHS and row scales are built here, in
                    # step 0's basic block, so their build overlaps
                    # chunk 0's matmuls; the later steps read them back.
                    act = build_lhs(rows)
                    lhs_vmem[pl.ds(0, rows)] = act
                    row_scale = None
                    if has_act_scale:
                        row_scale = _tile_row_scales(act_scale_vmem[aslot], start, rows)
                        row_scale_vmem[pl.ds(0, rows)] = row_scale
                    mid, mid_scale = routed_mid(
                        rows, lax.rem(k, nb), ic, act, row_scale
                    )
                elif gate:
                    mid, mid_scale = routed_mid(rows, lax.rem(k, nb), ic)
                if down:
                    chunk_down(
                        rows,
                        lax.rem(k + nb - 1, nb),
                        mid_vmem[parked, pl.ds(0, rows)],
                        (
                            mid_scale_vmem[parked, pl.ds(0, rows)]
                            if has_act_scale
                            else None
                        ),
                        down_first,
                        down_last,
                    )
                if gate:
                    mid_vmem[park, pl.ds(0, rows)] = mid
                    if has_act_scale:
                        mid_scale_vmem[park, pl.ds(0, rows)] = mid_scale

                return cur

            if chunked:
                for r, rows in enumerate(() if skew else rungs):
                    below = rungs[r - 1] if r else 0

                    @pl.when(jnp.logical_and(live > below, live <= rows))
                    def _(rows=rows):
                        lhs_vmem[pl.ds(0, rows)] = build_lhs(rows)
                        if has_act_scale:
                            row_scale_vmem[pl.ds(0, rows)] = _tile_row_scales(
                                act_scale_vmem[aslot], start, rows
                            )

                if skew:
                    # One rung dispatch per tile, so a tile's peeled steps share
                    # a basic block. Steps 0, 1 and the last are peeled (static
                    # first / last down projection); the ones between run as a
                    # loop.
                    def skew_tile(rows):
                        cur = skew_step(
                            0, tuple(cursor), rows, True, False, False, False
                        )
                        cur = skew_step(1, cur, rows, True, True, True, False)
                        if n_steps > 2:
                            cur = lax.fori_loop(
                                2,
                                n_steps,
                                lambda c, cur: skew_step(
                                    c, cur, rows, True, True, False, False
                                ),
                                cur,
                            )
                        skew_step(n_steps, cur, rows, False, True, False, True)

                    for r, rows in enumerate(rungs):
                        below = rungs[r - 1] if r else 0
                        pl.when(jnp.logical_and(live > below, live <= rows))(
                            functools.partial(skew_tile, rows)
                        )
                    cursor = tuple(cursor)
                    for _ in range(n_steps):
                        cursor = skew_cursor(cursor)
                else:
                    # The first and last chunk steps are peeled (static first /
                    # last); the ones between run as a loop.
                    cursor = chunk_step(0, tuple(cursor), True, n_steps == 1)
                    if n_steps > 2:
                        cursor = lax.fori_loop(
                            1,
                            n_steps - 1,
                            lambda c, cur: chunk_step(c, cur, False, False),
                            cursor,
                        )
                    if n_steps > 1:
                        cursor = chunk_step(n_steps - 1, cursor, False, True)

            else:
                for r, rows in enumerate(rungs):
                    below = rungs[r - 1] if r else 0

                    @pl.when(jnp.logical_and(live > below, live <= rows))
                    def _(rows=rows):
                        compute_visit(rows)

            out_copy(start, p, live).start()
            n_out0 = jnp.where(p == 0, live, n_out0)
            n_out1 = jnp.where(p == 1, live, n_out1)
            return (vn, tn, g + 1, n_out0, n_out1, vi_n, ti_n, *cursor)

        if chunked:
            carry0 = (z, z, z, jnp.int32(_ZERO_ROWS), z, vi, ti, vp, tp, cp)
        else:
            carry0 = (z, z, z, z, z, vi, ti)
        _, _, g_end, n_out0, n_out1, *_ = lax.while_loop(
            lambda carry: carry[0] < n_visit, tile_body, carry0
        )

        if step_rows:
            # The last _LOOKAHEAD tiles' down steps gathered for tiles past the end.
            for j in range(_LOOKAHEAD):
                gx = g_end - _LOOKAHEAD + j

                @pl.when(gx >= 0)
                def _(gx=gx):
                    wait_rows(lax.rem(gx + _LOOKAHEAD, n_act), step_rows, 0)

        for par, n in ((0, n_out0), (1, n_out1)):

            @pl.when(n > 0)
            def _(par=par, n=n):
                out_wait(par, n)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    n_in = (11 if has_act_scale else 10) - (4 if chunked else 0)
    scratch: list[Any] = [
        pltpu.VMEM((n_act, tile_rows, lane_blocks, _LANES), act_dtype)
    ]
    if has_act_scale:
        scratch.append(pltpu.VMEM((n_act, scale_window, _LANES), F32))
    scratch += [
        pltpu.VMEM((2, tile_rows, lane_blocks, _LANES), BF16),
        pltpu.VMEM((nb, h // _PACK4, 2 * ic), jnp.uint32),
        pltpu.VMEM((nb, ic // _PACK4, h), jnp.uint32),
        pltpu.VMEM((nb, b13, 1, 2 * ic), F32),
        pltpu.VMEM((nb, b2_ring, 1, h), F32),
        pltpu.SMEM((2 * window,), jnp.int32),
        pltpu.SemaphoreType.DMA((n_act,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((nb,)),
    ]
    if chunked:
        scratch.append(pltpu.VMEM((tile_rows, h), F32))
        scratch.append(pltpu.VMEM((tile_rows, h), act_dtype))
        if has_act_scale:
            scratch.append(pltpu.VMEM((tile_rows, 1), F32))
        if skew:
            scratch.append(pltpu.VMEM((2, tile_rows, ic), act_dtype))
            if has_act_scale:
                scratch.append(pltpu.VMEM((2, tile_rows, 1), F32))
    else:
        scratch += [
            pltpu.VMEM((h, 2 * i_s), FP8),
            pltpu.VMEM((i_s, h), FP8),
            pltpu.VMEM((1, 2 * i_s), F32),
            pltpu.VMEM((1, h), F32),
            pltpu.SemaphoreType.DMA(()),
        ]
    if split_rem:
        # The split visit tables (each entry also writes the one after it).
        visit_slots = experts + _VISIT_SLACK + split_visits + 2
        scratch += [pltpu.SMEM((visit_slots,), jnp.int32)] * 3
    tag = (
        f"{act_mode}-nb{nb}-nc{n_chunk}"
        + ("" if rung_rows is None else f"-r{rung_rows}")
        + ("" if explicit_rungs is None else "-rg" + "_".join(map(str, rungs)))
        + ("" if i_chunk is None else f"-ic{i_chunk}")
        + ("-skew" if skew else "")
    )
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[hbm] * n_in,
            out_specs=hbm,
            scratch_shapes=tuple(scratch),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((slab_rows, lane_blocks, _LANES), BF16),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=v2_host.vmem_limit(), disable_bounds_checks=True
        ),
        name=(
            f"fused_moe_prefill_nvfp4-t_{tokens}-e_{experts}-i_{i}-is_{i_s}"
            f"-m_{tile_rows}-{tag}"
        ),
    )
    return call, scale_rows, token_rows


def _combine_local(slab, slab_row, coeff, *, flat, whole=False):
    """Each token's sum of its slab rows times their coefficients, on this core
    only: ``prefill_v2.combine``'s local step (its flat combine kernel, or the
    XLA gather-sum where that kernel does not take the chunk's token count) over
    the same token chunks (their tables fit SMEM), with no cross-core
    reduction. ``whole`` (the one-core build) sums all tokens in one flat
    combine call where that kernel takes the token count, so there is no
    concatenate of chunk outputs for XLA to fuse into the consumer."""
    tokens, slots = slab_row.shape
    h = slab.shape[1] * _LANES
    chunk = tokens // prefill_v2.token_chunks(tokens)
    if whole and flat and prefill_v2.combine_step_tokens(tokens):
        chunk = tokens
    outs = []
    for c0 in range(0, tokens, chunk):
        rows = slice(c0, c0 + chunk)
        if prefill_v2.combine_step_tokens(chunk):
            y = prefill_v2.build_combine(
                t_local=chunk,
                topk=slots,
                hidden=h,
                lane_blocks=h // _LANES,
                wire_dtype=BF16,
                out_dtype=BF16,
                flat=flat,
            )(slab, coeff[rows], slab_row[rows])
        else:
            gathered = slab.reshape(-1, h)[slab_row[rows]].astype(F32)
            y = jnp.sum(gathered * coeff[rows][..., None], axis=1).astype(BF16)
        outs.append(y)
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs, 0)


def fused_moe_prefill_nvfp4(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    shared_w1,
    shared_w1_scale,
    shared_w2,
    shared_w2_scale,
    shared_gate_weight,
    topk_weights,
    topk_ids,
    *,
    axis_name,
    expert_start=None,
    routed_scale: float = 1.0,
    act_mode: ActMode = "w4a16",
    nb: int = 4,
    tile_min: int = 4096,
    flat: bool = True,
    tall_rung_rows: int | None = None,
    tall_rungs: tuple[int, ...] | None = None,
    w2_n_chunk: int = _DEFAULT_W2_N_CHUNK,
    x_q=None,
    x_scale=None,
    scatter: bool = False,
    core_major: bool = False,
    rank=None,
    rs_table=None,
    cs_table=None,
    i_chunk: int | None = None,
    skew: bool = False,
    return_slab: bool = False,
    tile_order: bool = False,
):
    """Per-rank NVFP4 fused MoE prefill op (routed + shared + combine + AR/RS).

    Call inside ``jax.shard_map(..., mesh=mesh)`` over ``axis_name``. Under
    ``EP2 x TP4``, pass ``expert_start = ep_rank * E_local``: non-local routes
    are filtered out on each rank, every rank computes its ``1 / N_ranks`` TP
    slice of ``shared_experts`` once, ``routed_scale`` scales only routed
    experts, and one ``reduce-scatter + all-gather`` sums everything across
    ``axis_name`` (or drops the trailing ``all-gather`` when ``scatter=True``
    for ``TPU_PREFILL_SEQ_PARALLEL``).

    ``axis_name=None`` sums each token's rows on this core only (no mesh, no
    collective). ``i_chunk`` selects the one-core build for whole experts (see
    the module docstring, item 6): pass ``shared_* = None`` (the shared expert
    stays with the caller) and the routed experts' full ``[E, H, 2I]`` /
    ``[E, I, H]`` weights; the result is the routed sum only, or with
    ``return_slab`` what that sum is made of: ``(slab, slab_row, coeff)``, the
    expert rows and each route's row and weight, for a caller that combines;
    ``tile_order`` returns those two in ``counting.in_tile_order``.
    """
    one_core = i_chunk is not None
    if return_slab and not one_core:
        raise ValueError("return_slab is the one-core build's (i_chunk) local sum")
    if tile_order and not return_slab:
        raise ValueError("tile_order is an order of return_slab's tables")
    if axis_name is None and (
        scatter
        or core_major
        or rank is not None
        or rs_table is not None
        or cs_table is not None
    ):
        raise ValueError(
            "scatter / core_major / rank / rs_table / cs_table reduce across "
            "cores; axis_name=None sums on this core only"
        )
    if core_major and not scatter:
        raise ValueError(
            "core-major rows are only reduce-scattered back to their cores"
        )
    if rs_table is not None and (not core_major or rank is None):
        raise ValueError("the rotated reduce-scatter needs core-major rows and a rank")
    if act_mode not in ("w4a16", "w4a8"):
        raise ValueError(f"Unsupported act_mode={act_mode!r}; expected w4a16 or w4a8")
    if (x_q is None) != (x_scale is None):
        raise ValueError("x_q and x_scale must be provided together")
    if x_q is not None and act_mode != "w4a8":
        raise ValueError("x_q and x_scale are only supported for act_mode='w4a8'")
    if x_q is None:
        if x is None:
            raise ValueError("x is required when x_q is not provided")
        if x.dtype != BF16:
            raise ValueError(f"Expected bfloat16 activations, got {x.dtype}")
        tokens, h = x.shape
    else:
        assert x_scale is not None
        if x_q.dtype != FP8 or x_q.ndim != 3 or x_q.shape[2] != _LANES:
            raise ValueError(
                f"Expected x_q [T, H // {_LANES}, {_LANES}] float8_e4m3fn, "
                f"got {x_q.shape} {x_q.dtype}"
            )
        tokens, h = x_q.shape[0], x_q.shape[1] * x_q.shape[2]
        if x_scale.shape != (tokens,) or x_scale.dtype != F32:
            raise ValueError(
                f"Expected x_scale ({tokens},) float32, "
                f"got {x_scale.shape} {x_scale.dtype}"
            )
        if shared_gate_weight is not None and x is None:
            raise ValueError("x is required when shared_gate_weight is provided")
        if x is not None and x.dtype != BF16:
            raise ValueError(f"Expected bfloat16 activations, got {x.dtype}")
    if w1.dtype != FP4 or w2.dtype != FP4:
        raise ValueError(
            f"Expected float4_e2m1fn routed weights, got {w1.dtype}, {w2.dtype}"
        )
    if one_core:
        if any(
            a is not None
            for a in (
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_gate_weight,
            )
        ):
            raise ValueError(
                "i_chunk runs without the shared expert: pass shared_* = None"
            )
    elif shared_w1 is None or shared_w2 is None:
        raise ValueError("shared_w1 and shared_w2 are required")
    if not one_core and (shared_w1.dtype != FP8 or shared_w2.dtype != FP8):
        raise ValueError(
            "Expected float8_e4m3fn shared weights, got "
            f"{shared_w1.dtype}, {shared_w2.dtype}"
        )

    experts, _, two_i = w1.shape
    i = two_i // 2
    i_s = 0 if one_core else shared_w2.shape[0]
    routes = tokens * topk_ids.shape[1]
    b13 = _scale_blocks(w1_scale, experts, two_i)
    b2 = _scale_blocks(w2_scale, experts, h)
    if b13 is None or b2 is None:
        raise ValueError(
            f"Incompatible routed scale shapes w1_scale={w1_scale.shape}, "
            f"w2_scale={w2_scale.shape} for experts={experts}, h={h}, i={i}"
        )

    tile_rows = tile_rows_for(tokens, tile_min)
    rung_rows = tall_rung_rows if tile_rows > 128 else None
    # An explicit tall_rung_rows overrides the build's tall_rungs.
    rungs = tall_rungs if tile_rows > 128 and tall_rung_rows is None else None
    call, scale_rows, token_rows = build_expert_kernel_nvfp4(
        experts=experts,
        h=h,
        i=i,
        i_s=i_s,
        b13=b13,
        b2=b2,
        tokens=tokens,
        routes=routes,
        tile_rows=tile_rows,
        act_mode=act_mode,
        nb=nb,
        rung_rows=rung_rows,
        w2_n_chunk=w2_n_chunk,
        **({} if i_chunk is None else {"i_chunk": i_chunk}),
        skew=skew,
        rungs=rungs,
    )

    x_clean = None
    if act_mode == "w4a16" or shared_gate_weight is not None:
        assert x is not None
        row_finite = jnp.all(jnp.isfinite(x), axis=-1, keepdims=True)
        x_clean = jnp.where(row_finite, x, jnp.zeros_like(x))

    route_valid = topk_weights != 0
    if expert_start is not None:
        topk_ids = topk_ids - expert_start
        local = (topk_ids >= 0) & (topk_ids < experts)
        route_valid = route_valid & local
        topk_ids = jnp.where(local, topk_ids, 0)

    # The one-core W4A8 plan counts the slab rows (zero rows included) instead
    # of sorting the slab order back, and pads its own token and scale rows.
    counted_rows = (
        one_core
        and act_mode == "w4a8"
        and counting.unsupported_reason(tokens, topk_ids.shape[1], experts) is None
    )
    # And writes the tile order itself where its tiles take the top-k.
    counted_tiles = (
        tile_order and counted_rows and counting.writes_tiles(topk_ids.shape[1])
    )
    if act_mode == "w4a8":
        if x_q is None:
            assert x is not None
            x_q, x_scale = _quantize_rows(x, FP8)
        assert x_scale is not None
        if counted_rows:
            (
                row_token,
                slab_row,
                row_scale,
                visit_expert,
                visit_start,
                visit_rows,
                routed_visits,
                *tile_coeff,
            ) = _one_core_plan(
                topk_ids,
                route_valid,
                experts,
                x_scale,
                token_rows,
                scale_rows,
                # The counting kernel writes the tile order and its coefficients
                # itself.
                weights=topk_weights if counted_tiles else None,
            )
        else:
            (
                row_token,
                slab_row,
                sorted_scale,
                visit_expert,
                visit_start,
                visit_rows,
                routed_visits,
                *_,
            ) = _routing_plan(topk_ids, route_valid, experts, x_scale)
            if one_core:
                # No shared visit, so no shared rows' scales after the routed ones.
                row_scale = sorted_scale
            else:
                # pyrefly: ignore[bad-argument-type]
                row_scale = jnp.concatenate([sorted_scale, x_scale])
            row_scale = jnp.pad(
                row_scale, (0, scale_rows * _LANES - row_scale.shape[0])
            )
        x_in = x_q
    else:
        assert x_clean is not None
        (
            row_token,
            slab_row,
            visit_expert,
            visit_start,
            visit_rows,
            routed_visits,
        ) = _routing_plan_ids(topk_ids, route_valid, experts)
        row_scale = None
        x_in = x_clean.reshape(tokens, h // _LANES, _LANES)

    if one_core:
        n_vis = routed_visits.reshape(1)
    else:
        # The shared expert's visit (all tokens, slab rows [routes, routes + T))
        # follows the routed visits.
        visit_expert = visit_expert.at[routed_visits].set(experts)
        visit_start = visit_start.at[routed_visits].set(routes)
        visit_rows = visit_rows.at[routed_visits].set(tokens)
        n_vis = (routed_visits + 1).reshape(1)
    if not counted_rows:
        row_token = jnp.pad(row_token, (0, token_rows - routes))

    args: list[Any] = [
        visit_expert,
        visit_start,
        visit_rows,
        n_vis,
        x_in,
    ]
    if row_scale is not None:
        args.append(row_scale.reshape(-1, _LANES))
    args.append(row_token)

    w1_s4d = w1_scale[:, :, None, :] if w1_scale.ndim == 3 else w1_scale
    w2_s4d = w2_scale[:, :, None, :] if w2_scale.ndim == 3 else w2_scale
    if w1_s4d.dtype != F32:
        w1_s4d = w1_s4d.astype(F32)
    if w2_s4d.dtype != F32:
        w2_s4d = w2_s4d.astype(F32)
    weight_args: list[Any] = [w1, w2, w1_s4d, w2_s4d]
    if not one_core:
        weight_args += [
            shared_w1.reshape(1, h, 2 * i_s),
            shared_w2.reshape(1, i_s, h),
            shared_w1_scale.reshape(1, 1, 2 * i_s).astype(F32),
            shared_w2_scale.reshape(1, 1, h).astype(F32),
        ]
    slab = call(*args, *weight_args)

    if counted_tiles:
        (coeff,) = tile_coeff
    else:
        coeff = jnp.where(route_valid, topk_weights.astype(F32), 0.0)
    if routed_scale != 1.0:
        coeff = coeff * routed_scale

    if one_core:
        # No shared slot. Invalid routes read the zero rows the kernel wrote at
        # slab row `routes` (their own slab rows are never written), in turn.
        if not counted_rows:
            zero_row = routes + jnp.arange(routes, dtype=jnp.int32) % _ZERO_ROWS
            slab_row = jnp.where(
                route_valid, slab_row, zero_row.reshape(slab_row.shape)
            )
        live = None
    else:
        if shared_gate_weight is None:
            gate = jnp.ones((tokens, 1), F32)
        else:
            assert x_clean is not None
            gate = jax.nn.sigmoid(
                jnp.dot(
                    x_clean,
                    shared_gate_weight.reshape(h, 1).astype(x_clean.dtype),
                    preferred_element_type=F32,
                )
            )
        shared_row = routes + jnp.arange(tokens, dtype=jnp.int32)[:, None]
        slab_row = jnp.where(route_valid, slab_row, shared_row)
        slab_row = jnp.concatenate([slab_row, shared_row], 1)
        coeff = jnp.concatenate([coeff, gate], 1)
        live = (
            jnp.concatenate([route_valid, jnp.ones((tokens, 1), dtype=jnp.bool_)], 1)
            if envs.TPU_MOE_PREFILL_COMBINE_SCATTER_SPARSE and expert_start is not None
            else None
        )
    if tile_order and not counted_tiles:
        slab_row, coeff = (
            counting.in_tile_order(slab_row),
            counting.in_tile_order(coeff),
        )
    if return_slab:
        return slab, slab_row, coeff
    if axis_name is None:
        return _combine_local(slab, slab_row, coeff, flat=flat, whole=one_core)
    if core_major:
        ranks = lax.axis_size(axis_name)
        slab_row = prefill_v2.in_token_order(slab_row, ranks)
        coeff = prefill_v2.in_token_order(coeff, ranks)
        if live is not None:
            live = prefill_v2.in_token_order(live, ranks)
    return prefill_v2.combine(
        slab,
        slab_row,
        coeff,
        axis_name,
        flat=flat,
        scatter=scatter,
        rank=rank,
        rs_table=rs_table,
        cs_table=cs_table,
        live=live,
    )


def fused_moe_prefill_nvfp4_stage_a(*args, **kwargs):
    """``fused_moe_prefill_nvfp4`` with ``STAGE_A_NVFP4`` defaults."""
    merged = {**STAGE_A_NVFP4, **kwargs}
    return fused_moe_prefill_nvfp4(*args, **merged)


def fused_moe_prefill_nvfp4_one_core(
    x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, **kwargs
):
    """The routed experts of one MoE layer on one core (TP1, whole experts):
    ``fused_moe_prefill_nvfp4`` with ``ONE_CORE_NVFP4`` defaults, no shared
    expert and a local combine. No mesh or ``shard_map`` is needed."""
    merged = {**ONE_CORE_NVFP4, **kwargs}
    return fused_moe_prefill_nvfp4(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        axis_name=None,
        **merged,
    )


def fused_moe_prefill_nvfp4_one_core_unsupported_reason(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    *,
    act_mode: ActMode = ONE_CORE_NVFP4["act_mode"],
    nb: int = ONE_CORE_NVFP4["nb"],
    w2_n_chunk: int = ONE_CORE_NVFP4["w2_n_chunk"],
    i_chunk: int = ONE_CORE_NVFP4["i_chunk"],
    skew: bool = ONE_CORE_NVFP4["skew"],
) -> str | None:
    """``fused_moe_prefill_nvfp4_unsupported_reason`` for the one-core build."""
    return fused_moe_prefill_nvfp4_unsupported_reason(
        x,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        None,
        None,
        topk_weights,
        topk_ids,
        act_mode=act_mode,
        nb=nb,
        w2_n_chunk=w2_n_chunk,
        i_chunk=i_chunk,
        skew=skew,
    )
