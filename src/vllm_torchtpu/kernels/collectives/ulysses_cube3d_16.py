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
"""Hardened, DMA-coalesced 4D-hypercube Ulysses All-to-All for 16-core TPU7x.

Opt-in behind ``ERGO_ULYSSES_CUBE3D_A2A_16=1`` (default off), with optional
per-128-head clip-free E8M0 FP8 wire behind ``ERGO_ULYSSES_CUBE3D_FP8_WIRE=1``
(default off). Replaces XLA ``jax.lax.all_to_all`` plus separate permute /
intra-chip ``ppermute`` / un-permute HBM passes for both:
  1. **Ulysses WO** (``[16*ts, W] -> [ts, 16*W]``, fused ``order`` chunk permute
     and optional mesh-order or TP-rank-order column output).
  2. **Ulysses QKV 2-rep** (``[ts, 16*(q_w + kv_w)] -> [16*ts, q_w + 2*kv_w]``,
     fused intra-chip ``K <-> V`` partner exchange keyed strictly on TP-rank
     parity ``order[me] % 2 == 0`` plus fused logical-token ``inv_order``
     un-permute).

Silicon-safety & efficiency design:
  - ``collective_id=None`` (0 ``tpu.sem_barrier``, Mosaic automatic global entry
    barrier matching silicon-proven ``hierrs_tc_16`` / ``hierag_tc_16``).
  - Explicit 1:1 per-stage ``REGULAR((3,))`` ``slot_free`` flow-control
    semaphores (``0`` residual count on exit).
  - Contiguous hypercube slice coalescing along all 4 axes:
      ``bit0`` (D2D) = ``8 x (1, br, W)``,
      ``bit1`` (ICI-X) = ``4 x (2, br, W)``,
      ``bit2`` (ICI-Y) = ``2 x (4, br, W)``,
      ``bit3`` (ICI-Z) = ``1 x (8, br, W)``,
      ``kv_exch`` (D2D) = ``1 x (16, br, kv_w)``
    cutting remote data DMAs ``32 -> 15`` (WO) and ``48 -> 16`` (QKV), with
    shape-matched waits (0 synthetic aggregate waits).
  - Opt-in ``ERGO_ULYSSES_CUBE3D_FP8_WIRE=1`` (8-stage pipeline): per-128-head
    clip-free E8M0 FP8 wire (``1.946x`` ICI byte cut, ``-2..-3.3 MiB`` VMEM,
    contiguous ``b_st`` QKV staging cutting HBM stores ``48 -> 16``).
"""

from __future__ import annotations

import functools
import math
import os

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    _lookup_int,
    normalize_mesh_to_phys_chip,
)

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_LANES = 128
_SLOTS = 3
_MAX_HEADS_PER_SLICE = 8
_MAX_VMEM_BYTES = 24 * 1024 * 1024


def ulysses_cube3d_fp8_wire_mode() -> str:
    """``ERGO_ULYSSES_CUBE3D_FP8_WIRE`` (default off): ``off | wo | all``.

    - ``off`` / ``0``: 0-ULP BF16 Cube3D (default).
    - ``wo``: clip-free per-128-head E8M0 FP8 wire on Ulysses WO only (QKV stays
      0-ULP BF16 Cube3D — accuracy-gate insurance for Ergo Q/K RoPE outliers).
    - ``all`` / ``1``: clip-free per-128-head E8M0 FP8 wire on both WO and QKV.
    Input embeddings (``ErgoSPHiddenEmbedA2A``) always stay 0-ULP BF16.
    """
    raw = os.environ.get("ERGO_ULYSSES_CUBE3D_FP8_WIRE", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw == "wo":
        return "wo"
    if raw in ("1", "true", "yes", "all"):
        return "all"
    raise ValueError(
        f"Invalid ERGO_ULYSSES_CUBE3D_FP8_WIRE={raw!r}; expected one of 0/off, wo, 1/all"
    )


def ulysses_cube3d_fp8_wire_enabled(*, is_qkv: bool = False) -> bool:
    """Whether Cube3D FP8 wire is enabled for WO (``is_qkv=False``) or QKV."""
    mode = ulysses_cube3d_fp8_wire_mode()
    return mode == "all" if is_qkv else mode in ("wo", "all")


def ulysses_cube3d_unrolled_enabled() -> bool:
    """Opt-in (default OFF) ``ERGO_ULYSSES_CUBE3D_UNROLLED=1``.

    Eliminates all 15..19 inner ``lax.fori_loop`` (``scf.for``) barriers inside
    ``_pipe_step`` (collapsing ``scf.for: 16..20 -> 1``), hoists rank-invariant
    ``own_is_k`` out of the 16-slice QKV store loop with coalesced 640-col
    ``Q+K`` DMAs on even ranks, upgrades BF16 QKV to ``br=64`` (``19.50 MiB <
    24 MiB``, ``2x`` fewer blocks & ``2x`` larger ICI messages), and replaces
    FP8 ``_dequant_block``'s 64x cross-lane max-reduction scale extracts with a
    single-op XLU static-lane broadcast (0-ULP bit-exact).
    """
    return os.environ.get("ERGO_ULYSSES_CUBE3D_UNROLLED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def ulysses_wo_fp8_out_enabled() -> bool:
    """Opt-in (default OFF) ``ERGO_ULYSSES_WO_FP8_OUT=1``.

    Fuses per-row E8M0 FP8 requantization into ``ulysses_cube3d_wo_fp8`` so the
    kernel emits ``(u8[ts, 16*W], f32[ts, 1])`` directly for ``wo_rep``
    (``apply_prequantized_fp8_linear``):
    - Eliminates 64x standalone XLA ``abs_reduce_fusion`` + ``copy-done`` +
      ``clamp_convert_fusion`` (``-2.11 ms`` @ 25.6K PF).
    - Halves HBM output store traffic (``26.2 MB -> 13.1 MB`` x 64L = ``839 MB``)
      and shrinks ``b_st`` VMEM by ``-0.94 MiB``.
    - Uses per-rank 512-col E8M0 wire scales + exact ``E_max = max_k(e_k)``
      power-of-2 rescaling (0 ``divf``, 0 ``clip``, 0 8192-col scan, 3.8x fewer
      ``vred`` / 3.9x fewer ``vld``, skips intermediate BF16 rounding).
    """
    return os.environ.get("ERGO_ULYSSES_WO_FP8_OUT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def ulysses_wo_raw_5d_enabled() -> bool:
    """Opt-in (default OFF) ``ERGO_ULYSSES_WO_RAW_5D=1``.

    Eliminates the 64x ``reshape_reshape_transpose_reshape`` HBM copy between
    ``batched_rpa`` (native ``bf16[1, T, q_packed, 2, 128] T(2,128)(2,1)``) and
    ``ulysses_cube3d_wo_fp8_out`` (``-2.73 ms`` @ 25.6K PF, ``-3.61 ms`` @ 33.8K):
    - ``batched_rpa(..., return_raw_output=True)`` drops leading size-1 axis 0
      via 0-byte XLA bitcast -> ``bf16[T, q_packed, 2, 128] T(2,128)(2,1)``.
    - ``ulysses_cube3d_wo_fp8_out_raw4d`` DMAs directly into matching-tiling
      VMEM ``b_ld``, then reads via ``reshape((br*q_heads, 128)).bitcast(u32)``
      (``T(1,128)`` -> ``canReinterpretToUntiledMemref=True`` native ``T(8,128)``
      ``vload`` -> 0-cycle ``tpu.bitcast`` to native ``T(16,128) bf16`` ->
      2-op ``canReshapePackedWithNativeTiling`` to ``(r_step, width)``).
    - Keeps ``x_bf16`` live in 8 VREGs across amax + quant passes (``-50%``
      Stage-1 VMEM loads, ``0`` VREG spills, ``0-BIT DIFF`` vs 2D FP8-out).
    """
    return os.environ.get("ERGO_ULYSSES_WO_RAW_5D", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _validate_qkv_2rep_order(order_t: tuple[int, ...]) -> bool:
    """Return True iff adjacent mesh pairs ``(2j, 2j+1)`` share a KV head."""
    if len(order_t) != _NUM_DEVICES:
        return False
    if sorted(order_t) != list(range(_NUM_DEVICES)):
        return False
    return all(
        order_t[2 * j] // 2 == order_t[2 * j + 1] // 2
        for j in range(_NUM_DEVICES // 2)
    )


def pick_ulysses_cube3d_block_rows(
    ts: int,
    width: int,
    *,
    is_qkv: bool = False,
    kv_w: int = 0,
    fp8_wire: bool = False,
    unrolled: bool = False,
) -> int | None:
    """Pick a TPU7x-aligned row block size ``br`` dividing ``ts``.

    Targets ``br=64`` for WO (BF16: ``15.00 MiB``, FP8: ``11.74 MiB`` at ``w=512``)
    and ``br=32`` for BF16 QKV (``9.75 MiB``) or ``br=64`` for FP8 QKV
    (``15.48 MiB`` at ``w=640, kv_w=128``), dynamically shrinking to
    ``gcd(ts, max_br)`` for non-64-aligned ``ts`` and capping small ``ts <= 128``
    to keep ``n_blocks >= 4`` for pipeline fill.
    """
    row_align = 32 if fp8_wire else 8
    min_ts = 128 if fp8_wire else 8
    if ts < min_ts or ts % row_align != 0 or width < _LANES or width % _LANES != 0:
        return None
    if is_qkv and (kv_w < _LANES or kv_w % _LANES != 0):
        return None
    if fp8_wire and (width // _LANES) > _MAX_HEADS_PER_SLICE:
        return None

    if fp8_wire:
        out_w = (width + kv_w) if is_qkv else width
        bytes_per_row = (
            2 * _NUM_DEVICES * width * 2  # b_ld (2 slots bf16)
            + 5 * _SLOTS * _NUM_DEVICES * width  # b_q, b_s0..b_s3 (3 slots fp8)
            + (_SLOTS * _NUM_DEVICES * kv_w if is_qkv else 0)  # kv_partner_buf (fp8)
            + 2 * _NUM_DEVICES * out_w * 2  # b_st (2 slots bf16)
            + 10 * _SLOTS * _LANES  # sc_q, sc_s0..3, sc_rx0..3, sc_kv_rx (u8)
        )
        target_br = 64
    else:
        bytes_per_row = (
            5 * _SLOTS * _NUM_DEVICES * width
            + (_SLOTS * _NUM_DEVICES * kv_w if is_qkv else 0)
        ) * 2
        target_br = 64 if (unrolled or not is_qkv) else 32

    vmem_cap_br = (_MAX_VMEM_BYTES // bytes_per_row // row_align) * row_align
    max_br = min(target_br, vmem_cap_br)
    if max_br < row_align:
        return None

    # Keep small buckets (e.g. T=1024 -> ts=64, T=2048 -> ts=128) at >=4 blocks
    # so all 4 hypercube axes stay overlapped.
    if ts <= 128 and ts >= 4 * row_align and (ts // 4) % row_align == 0:
        max_br = min(max_br, ts // 4)

    g = math.gcd(ts, max_br)
    if g >= row_align and g % row_align == 0:
        return g
    for cand in range(max_br, row_align - 1, -row_align):
        if ts % cand == 0:
            return cand
    return None


def supports_ulysses_cube3d_wo_16(
    rows: int,
    width: int,
    dtype: jnp.dtype,
    num_devices: int,
    *,
    fp8_wire: bool = False,
) -> bool:
    if num_devices != _NUM_DEVICES or jnp.dtype(dtype) != jnp.bfloat16:
        return False
    if rows < _NUM_DEVICES * 8 or rows % _NUM_DEVICES != 0:
        return False
    return (
        pick_ulysses_cube3d_block_rows(
            rows // _NUM_DEVICES, width, is_qkv=False, fp8_wire=fp8_wire
        )
        is not None
    )


def supports_ulysses_cube3d_qkv_16(
    ts: int,
    q_w: int,
    kv_w: int,
    dtype: jnp.dtype,
    num_devices: int,
    *,
    fp8_wire: bool = False,
) -> bool:
    if num_devices != _NUM_DEVICES or jnp.dtype(dtype) != jnp.bfloat16:
        return False
    if q_w < _LANES or q_w % _LANES != 0 or kv_w < _LANES or kv_w % _LANES != 0:
        return False
    return (
        pick_ulysses_cube3d_block_rows(
            ts, q_w + kv_w, is_qkv=True, kv_w=kv_w, fp8_wire=fp8_wire
        )
        is not None
    )


def _phys_neighbors_16(
    me: jax.Array,
    m2p: tuple[int, ...] | None,
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Return ``(subcore, partner, pchip, (nbr_x, nbr_y, nbr_z))`` in logical mesh IDs."""
    subcore = me & jnp.int32(1)
    partner = me ^ jnp.int32(1)
    mchip = me >> jnp.int32(1)
    if m2p is None:
        pchip = mchip
        nbrs = (
            ((pchip ^ jnp.int32(1)) << jnp.int32(1)) | subcore,
            ((pchip ^ jnp.int32(2)) << jnp.int32(1)) | subcore,
            ((pchip ^ jnp.int32(4)) << jnp.int32(1)) | subcore,
        )
    else:
        inv = [0] * _NUM_CHIPS
        for mc, pc in enumerate(m2p):
            inv[pc] = mc
        inv_t = tuple(inv)
        pchip = _lookup_int(m2p, mchip)
        nbrs = (
            (_lookup_int(inv_t, pchip ^ jnp.int32(1)) << jnp.int32(1)) | subcore,
            (_lookup_int(inv_t, pchip ^ jnp.int32(2)) << jnp.int32(1)) | subcore,
            (_lookup_int(inv_t, pchip ^ jnp.int32(4)) << jnp.int32(1)) | subcore,
        )
    return subcore, partner, pchip, nbrs


def _build_paddr_tables(
    order_t: tuple[int, ...],
    m2p: tuple[int, ...] | None,
) -> tuple[list[int], list[int]]:
    m2p_tbl = tuple(range(_NUM_CHIPS)) if m2p is None else m2p
    paddr_to_rank = [0] * _NUM_DEVICES
    paddr_to_mesh = [0] * _NUM_DEVICES
    for m_idx in range(_NUM_DEVICES):
        pa = (m2p_tbl[m_idx // 2] << 1) | (m_idx & 1)
        paddr_to_rank[pa] = int(order_t[m_idx])
        paddr_to_mesh[pa] = m_idx
    return paddr_to_rank, paddr_to_mesh


def _exch_k0(j: jax.Array, bit_idx: int) -> jax.Array:
    if bit_idx == 0:
        return j << jnp.int32(1)
    lo_mask = jnp.int32((1 << bit_idx) - 1)
    return ((j >> jnp.int32(bit_idx)) << jnp.int32(bit_idx + 1)) | (j & lo_mask)


def _exch_k0_int(j: int, bit_idx: int) -> int:
    if bit_idx == 0:
        return j << 1
    lo_mask = (1 << bit_idx) - 1
    return ((j >> bit_idx) << (bit_idx + 1)) | (j & lo_mask)


def _start_coalesced_exch_dma(
    buf_in,
    buf_out,
    sl,
    bit_idx: int,
    paddr,
    peer,
    s_sem,
    r_sem,
    logical,
    *,
    unrolled: bool = False,
):
    """Issue contiguous coalesced remote DMAs along hypercube axis ``bit_idx``.

    ``bit0`` = ``8 x (1, br, W)``, ``bit1`` = ``4 x (2, br, W)``,
    ``bit2`` = ``2 x (4, br, W)``, ``bit3`` = ``1 x (8, br, W)``.
    """
    blk_len = 1 << bit_idx
    n_grp = _NUM_DEVICES // (2 * blk_len)
    stride = 2 * blk_len
    my_bit = (paddr >> jnp.int32(bit_idx)) & jnp.int32(1)
    send_off = (jnp.int32(1) - my_bit) * jnp.int32(blk_len)
    dst_off = my_bit * jnp.int32(blk_len)

    def _snd(g, _):
        base = g * jnp.int32(stride)
        src_sl = pl.ds(base + send_off, blk_len)
        dst_sl = pl.ds(base + dst_off, blk_len)
        pltpu.make_async_remote_copy(
            buf_in.at[sl, src_sl],
            buf_out.at[sl, dst_sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).start()
        return _

    if unrolled:
        for g in range(n_grp):
            base = jnp.int32(g * stride)
            src_sl = pl.ds(base + send_off, blk_len)
            dst_sl = pl.ds(base + dst_off, blk_len)
            pltpu.make_async_remote_copy(
                buf_in.at[sl, src_sl],
                buf_out.at[sl, dst_sl],
                s_sem.at[sl],
                r_sem.at[sl],
                device_id=peer,
                device_id_type=logical,
            ).start()
    elif n_grp == 1:
        _snd(jnp.int32(0), None)
    else:
        lax.fori_loop(0, n_grp, _snd, None)


def _wait_coalesced_exch_dma(
    buf_in,
    buf_out,
    sl,
    bit_idx: int,
    paddr,
    peer,
    s_sem,
    r_sem,
    logical,
    *,
    unrolled: bool = False,
):
    """Shape-matched waits for coalesced DMAs issued by ``_start_coalesced_exch_dma``."""
    blk_len = 1 << bit_idx
    n_grp = _NUM_DEVICES // (2 * blk_len)
    stride = 2 * blk_len
    my_bit = (paddr >> jnp.int32(bit_idx)) & jnp.int32(1)
    send_off = (jnp.int32(1) - my_bit) * jnp.int32(blk_len)
    dst_off = my_bit * jnp.int32(blk_len)

    def _wr(g, _):
        base = g * jnp.int32(stride)
        recv_sl = pl.ds(base + send_off, blk_len)
        pltpu.make_async_copy(
            buf_out.at[sl, recv_sl], buf_out.at[sl, recv_sl], r_sem.at[sl]
        ).wait()
        return _

    def _ws(g, _):
        base = g * jnp.int32(stride)
        src_sl = pl.ds(base + send_off, blk_len)
        dst_sl = pl.ds(base + dst_off, blk_len)
        pltpu.make_async_remote_copy(
            buf_in.at[sl, src_sl],
            buf_out.at[sl, dst_sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).wait_send()
        return _

    if unrolled:
        for g in range(n_grp):
            base = jnp.int32(g * stride)
            recv_sl = pl.ds(base + send_off, blk_len)
            pltpu.make_async_copy(
                buf_out.at[sl, recv_sl], buf_out.at[sl, recv_sl], r_sem.at[sl]
            ).wait()
        for g in range(n_grp):
            base = jnp.int32(g * stride)
            src_sl = pl.ds(base + send_off, blk_len)
            dst_sl = pl.ds(base + dst_off, blk_len)
            pltpu.make_async_remote_copy(
                buf_in.at[sl, src_sl],
                buf_out.at[sl, dst_sl],
                s_sem.at[sl],
                r_sem.at[sl],
                device_id=peer,
                device_id_type=logical,
            ).wait_send()
    elif n_grp == 1:
        _wr(jnp.int32(0), None)
        _ws(jnp.int32(0), None)
    else:
        lax.fori_loop(0, n_grp, _wr, None)
        lax.fori_loop(0, n_grp, _ws, None)


def _keep_exch_vpu(
    buf_in,
    buf_out,
    sl,
    bit_idx: int,
    paddr,
    br: int,
    r_step: int,
    *,
    unrolled: bool = False,
):
    """Local VPU keep-copy for the 8 slices with ``k_bit == my_bit`` (<=4V)."""
    my_bit = (paddr >> jnp.int32(bit_idx)) & jnp.int32(1)
    keep_bit = my_bit << jnp.int32(bit_idx)

    if unrolled:
        for j in range(_NUM_DEVICES // 2):
            k_keep = jnp.int32(_exch_k0_int(j, bit_idx)) | keep_bit
            for r0 in range(0, br, r_step):
                r_sl = pl.ds(r0, r_step)
                buf_out[sl, k_keep, r_sl, :] = buf_in[sl, k_keep, r_sl, :]
        return

    def _kp(j, _):
        k_keep = _exch_k0(j, bit_idx) | keep_bit
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            buf_out[sl, k_keep, r_sl, :] = buf_in[sl, k_keep, r_sl, :]
        return _

    lax.fori_loop(0, _NUM_DEVICES // 2, _kp, None)


def _ulysses_cube3d_pipelined_kernel(
    x_hbm,
    o_hbm,
    b_ld,
    b_s0,
    b_s1,
    b_s2,
    b_s3,
    kv_partner_buf,
    ld_sem,
    s0_send,
    s0_recv,
    s1_send,
    s1_recv,
    s2_send,
    s2_recv,
    s3_send,
    s3_recv,
    kv_send,
    kv_recv,
    st_sem,
    s0_free,
    s1_free,
    s2_free,
    s3_free,
    kv_free,
    *,
    axis_name: str,
    ts: int,
    br: int,
    order_t: tuple[int, ...],
    m2p: tuple[int, ...] | None,
    is_qkv: bool,
    q_w: int,
    kv_w: int,
    weight_in_mesh_order: bool,
    unrolled: bool = False,
):
    """0-ULP 6-stage pipelined, coalesced 4D-hypercube BF16 Ulysses A2A."""
    n_blocks = ts // br
    width = (q_w + kv_w) if is_qkv else int(x_hbm.shape[1])
    me = lax.axis_index(axis_name)
    subcore, partner, pchip, nbrs = _phys_neighbors_16(me, m2p)
    paddr = (pchip << jnp.int32(1)) | subcore
    logical = pl.DeviceIdType.LOGICAL
    paddr_to_rank, paddr_to_mesh = _build_paddr_tables(order_t, m2p)
    own_is_k = (_lookup_int(order_t, me) & jnp.int32(1)) == jnp.int32(0)
    r_step = 32 if (br % 32 == 0) else (16 if (br % 16 == 0) else 8)

    def _start_load(blk, sl):
        for k in range(_NUM_DEVICES):
            if is_qkv:
                src_col = (
                    paddr_to_mesh[k] if weight_in_mesh_order else paddr_to_rank[k]
                )
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(blk * br, br), pl.ds(src_col * width, width)],
                    b_ld.at[sl, k],
                    ld_sem.at[sl],
                ).start()
            else:
                src_rank = paddr_to_rank[k]
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src_rank * ts + blk * br, br), :],
                    b_ld.at[sl, k],
                    ld_sem.at[sl],
                ).start()

    def _wait_load(sl):
        if unrolled:
            for k in range(_NUM_DEVICES):
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                    b_ld.at[sl, k],
                    ld_sem.at[sl],
                ).wait()
            return

        def _wl(k, _):
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                b_ld.at[sl, k],
                ld_sem.at[sl],
            ).wait()
            return _

        lax.fori_loop(0, _NUM_DEVICES, _wl, None)

    def _start_store_wo(blk, sl):
        for pa in range(_NUM_DEVICES):
            dst_col = (
                paddr_to_mesh[pa] if weight_in_mesh_order else paddr_to_rank[pa]
            )
            pltpu.make_async_copy(
                b_s3.at[sl, pa],
                o_hbm.at[pl.ds(blk * br, br), pl.ds(dst_col * width, width)],
                st_sem.at[sl],
            ).start()

    def _wait_store_wo(sl):
        if unrolled:
            for pa in range(_NUM_DEVICES):
                pltpu.make_async_copy(
                    b_s3.at[sl, pa],
                    o_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                    st_sem.at[sl],
                ).wait()
            return

        def _wst(pa, _):
            pltpu.make_async_copy(
                b_s3.at[sl, pa],
                o_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                st_sem.at[sl],
            ).wait()
            return _

        lax.fori_loop(0, _NUM_DEVICES, _wst, None)

    def _start_kv_exch(sl):
        # Single coalesced (16, br, kv_w) intra-chip D2D DMA (16x larger burst).
        pltpu.make_async_remote_copy(
            b_s3.at[sl, :, :, pl.ds(q_w, kv_w)],
            kv_partner_buf.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).start()

    def _wait_kv_exch(sl):
        pltpu.make_async_copy(
            kv_partner_buf.at[sl], kv_partner_buf.at[sl], kv_recv.at[sl]
        ).wait()
        pltpu.make_async_remote_copy(
            b_s3.at[sl, :, :, pl.ds(q_w, kv_w)],
            kv_partner_buf.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).wait_send()

    def _start_store_qkv(blk, sl):
        if unrolled:
            @pl.when(own_is_k)
            def _st_all_k():
                for pa in range(_NUM_DEVICES):
                    dst_r = paddr_to_rank[pa] * ts + blk * br
                    pltpu.make_async_copy(
                        b_s3.at[sl, pa],
                        o_hbm.at[pl.ds(dst_r, br), pl.ds(0, q_w + kv_w)],
                        st_sem.at[sl],
                    ).start()
                    pltpu.make_async_copy(
                        kv_partner_buf.at[sl, pa],
                        o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w + kv_w, kv_w)],
                        st_sem.at[sl],
                    ).start()

            @pl.when(~own_is_k)
            def _st_all_v():
                for pa in range(_NUM_DEVICES):
                    dst_r = paddr_to_rank[pa] * ts + blk * br
                    pltpu.make_async_copy(
                        b_s3.at[sl, pa, :, pl.ds(0, q_w)],
                        o_hbm.at[pl.ds(dst_r, br), pl.ds(0, q_w)],
                        st_sem.at[sl],
                    ).start()
                    pltpu.make_async_copy(
                        kv_partner_buf.at[sl, pa],
                        o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w, kv_w)],
                        st_sem.at[sl],
                    ).start()
                    pltpu.make_async_copy(
                        b_s3.at[sl, pa, :, pl.ds(q_w, kv_w)],
                        o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w + kv_w, kv_w)],
                        st_sem.at[sl],
                    ).start()

            return

        for pa in range(_NUM_DEVICES):
            dst_rank = paddr_to_rank[pa]
            dst_r = dst_rank * ts + blk * br
            pltpu.make_async_copy(
                b_s3.at[sl, pa, :, pl.ds(0, q_w)],
                o_hbm.at[pl.ds(dst_r, br), pl.ds(0, q_w)],
                st_sem.at[sl],
            ).start()

            @pl.when(own_is_k)
            def _st_k(pa=pa, dst_r=dst_r):
                pltpu.make_async_copy(
                    b_s3.at[sl, pa, :, pl.ds(q_w, kv_w)],
                    o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w, kv_w)],
                    st_sem.at[sl],
                ).start()
                pltpu.make_async_copy(
                    kv_partner_buf.at[sl, pa],
                    o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w + kv_w, kv_w)],
                    st_sem.at[sl],
                ).start()

            @pl.when(~own_is_k)
            def _st_v(pa=pa, dst_r=dst_r):
                pltpu.make_async_copy(
                    kv_partner_buf.at[sl, pa],
                    o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w, kv_w)],
                    st_sem.at[sl],
                ).start()
                pltpu.make_async_copy(
                    b_s3.at[sl, pa, :, pl.ds(q_w, kv_w)],
                    o_hbm.at[pl.ds(dst_r, br), pl.ds(q_w + kv_w, kv_w)],
                    st_sem.at[sl],
                ).start()

    def _wait_store_qkv(sl):
        if unrolled:
            @pl.when(own_is_k)
            def _wt_all_k():
                for pa in range(_NUM_DEVICES):
                    pltpu.make_async_copy(
                        b_s3.at[sl, pa],
                        o_hbm.at[pl.ds(0, br), pl.ds(0, q_w + kv_w)],
                        st_sem.at[sl],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_partner_buf.at[sl, pa],
                        o_hbm.at[pl.ds(0, br), pl.ds(0, kv_w)],
                        st_sem.at[sl],
                    ).wait()

            @pl.when(~own_is_k)
            def _wt_all_v():
                for pa in range(_NUM_DEVICES):
                    pltpu.make_async_copy(
                        b_s3.at[sl, pa, :, pl.ds(0, q_w)],
                        o_hbm.at[pl.ds(0, br), pl.ds(0, q_w)],
                        st_sem.at[sl],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_partner_buf.at[sl, pa],
                        o_hbm.at[pl.ds(0, br), pl.ds(0, kv_w)],
                        st_sem.at[sl],
                    ).wait()
                    pltpu.make_async_copy(
                        kv_partner_buf.at[sl, pa],
                        o_hbm.at[pl.ds(0, br), pl.ds(0, kv_w)],
                        st_sem.at[sl],
                    ).wait()

            return

        def _wsq(pa, _):
            pltpu.make_async_copy(
                b_s3.at[sl, pa, :, pl.ds(0, q_w)],
                o_hbm.at[pl.ds(0, br), pl.ds(0, q_w)],
                st_sem.at[sl],
            ).wait()
            pltpu.make_async_copy(
                kv_partner_buf.at[sl, pa],
                o_hbm.at[pl.ds(0, br), pl.ds(0, kv_w)],
                st_sem.at[sl],
            ).wait()
            pltpu.make_async_copy(
                kv_partner_buf.at[sl, pa],
                o_hbm.at[pl.ds(0, br), pl.ds(0, kv_w)],
                st_sem.at[sl],
            ).wait()
            return _

        lax.fori_loop(0, _NUM_DEVICES, _wsq, None)

    def _pipe_step(r, _):
        @pl.when(r < n_blocks)
        def _st_ld():
            _start_load(r, r % _SLOTS)

        @pl.when((r >= 1) & (r - 1 < n_blocks))
        def _st_s0():
            blk0 = r - 1
            sl0 = blk0 % _SLOTS

            @pl.when(blk0 >= _SLOTS)
            def _w_f0():
                pl.semaphore_wait(s0_free.at[sl0], 1)

            _start_coalesced_exch_dma(
                b_ld, b_s0, sl0, 0, paddr, partner, s0_send, s0_recv, logical, unrolled=unrolled
            )

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _st_s1():
            blk1 = r - 2
            sl1 = blk1 % _SLOTS

            @pl.when(blk1 >= _SLOTS)
            def _w_f1():
                pl.semaphore_wait(s1_free.at[sl1], 1)

            _start_coalesced_exch_dma(
                b_s0, b_s1, sl1, 1, paddr, nbrs[0], s1_send, s1_recv, logical, unrolled=unrolled
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _st_s2():
            blk2 = r - 3
            sl2 = blk2 % _SLOTS

            @pl.when(blk2 >= _SLOTS)
            def _w_f2():
                pl.semaphore_wait(s2_free.at[sl2], 1)

            _start_coalesced_exch_dma(
                b_s1, b_s2, sl2, 2, paddr, nbrs[1], s2_send, s2_recv, logical, unrolled=unrolled
            )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _st_s3():
            blk3 = r - 4
            sl3 = blk3 % _SLOTS

            @pl.when(blk3 >= _SLOTS)
            def _w_f3():
                pl.semaphore_wait(s3_free.at[sl3], 1)

            _start_coalesced_exch_dma(
                b_s2, b_s3, sl3, 3, paddr, nbrs[2], s3_send, s3_recv, logical, unrolled=unrolled
            )

        @pl.when(r >= 5)
        def _st_s5():
            blk5 = r - 5
            sl5 = blk5 % _SLOTS
            if is_qkv:

                @pl.when(blk5 >= _SLOTS)
                def _w_fkv():
                    pl.semaphore_wait(kv_free.at[sl5], 1)

                _start_kv_exch(sl5)
            else:
                _start_store_wo(blk5, sl5)

        @pl.when((r >= 1) & (r - 1 < n_blocks))
        def _kp_s0():
            _keep_exch_vpu(b_ld, b_s0, (r - 1) % _SLOTS, 0, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _kp_s1():
            _keep_exch_vpu(b_s0, b_s1, (r - 2) % _SLOTS, 1, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _kp_s2():
            _keep_exch_vpu(b_s1, b_s2, (r - 3) % _SLOTS, 2, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _kp_s3():
            _keep_exch_vpu(b_s2, b_s3, (r - 4) % _SLOTS, 3, paddr, br, r_step, unrolled=unrolled)

        if is_qkv:

            @pl.when(r >= 5)
            def _qkv_launch_st():
                sl5 = (r - 5) % _SLOTS
                _wait_kv_exch(sl5)
                _start_store_qkv(r - 5, sl5)

        @pl.when(r < n_blocks)
        def _wt_ld():
            _wait_load(r % _SLOTS)

        @pl.when((r >= 1) & (r - 1 < n_blocks))
        def _wt_s0():
            _wait_coalesced_exch_dma(
                b_ld, b_s0, (r - 1) % _SLOTS, 0, paddr, partner, s0_send, s0_recv, logical, unrolled=unrolled
            )

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _wt_s1():
            blk1 = r - 2
            sl1 = blk1 % _SLOTS
            _wait_coalesced_exch_dma(
                b_s0, b_s1, sl1, 1, paddr, nbrs[0], s1_send, s1_recv, logical, unrolled=unrolled
            )

            @pl.when(blk1 + _SLOTS < n_blocks)
            def _sig_f0():
                pl.semaphore_signal(
                    s0_free.at[sl1], 1, device_id=partner, device_id_type=logical
                )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _wt_s2():
            blk2 = r - 3
            sl2 = blk2 % _SLOTS
            _wait_coalesced_exch_dma(
                b_s1, b_s2, sl2, 2, paddr, nbrs[1], s2_send, s2_recv, logical, unrolled=unrolled
            )

            @pl.when(blk2 + _SLOTS < n_blocks)
            def _sig_f1():
                pl.semaphore_signal(
                    s1_free.at[sl2], 1, device_id=nbrs[0], device_id_type=logical
                )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _wt_s3():
            blk3 = r - 4
            sl3 = blk3 % _SLOTS
            _wait_coalesced_exch_dma(
                b_s2, b_s3, sl3, 3, paddr, nbrs[2], s3_send, s3_recv, logical, unrolled=unrolled
            )

            @pl.when(blk3 + _SLOTS < n_blocks)
            def _sig_f2():
                pl.semaphore_signal(
                    s2_free.at[sl3], 1, device_id=nbrs[1], device_id_type=logical
                )

        @pl.when(r >= 5)
        def _wt_s5():
            blk5 = r - 5
            sl5 = blk5 % _SLOTS
            if is_qkv:
                _wait_store_qkv(sl5)
            else:
                _wait_store_wo(sl5)

            @pl.when(blk5 + _SLOTS < n_blocks)
            def _sig_f3():
                pl.semaphore_signal(
                    s3_free.at[sl5], 1, device_id=nbrs[2], device_id_type=logical
                )
                if is_qkv:
                    pl.semaphore_signal(
                        kv_free.at[sl5], 1, device_id=partner, device_id_type=logical
                    )

    lax.fori_loop(0, n_blocks + 5, _pipe_step, None)


def _ulysses_cube3d_fp8_pipelined_kernel(
    x_hbm,
    o_hbm,
    b_ld,
    b_q,
    b_s0,
    b_s1,
    b_s2,
    b_s3,
    kv_partner_buf,
    b_st,
    sc_q,
    sc_s0,
    sc_s1,
    sc_s2,
    sc_s3,
    sc_rx0,
    sc_rx1,
    sc_rx2,
    sc_rx3,
    sc_kv_rx,
    ld_sem,
    s0_send,
    s0_recv,
    s1_send,
    s1_recv,
    s2_send,
    s2_recv,
    s3_send,
    s3_recv,
    kv_send,
    kv_recv,
    st_sem,
    s0_free,
    s1_free,
    s2_free,
    s3_free,
    kv_free,
    *,
    axis_name: str,
    ts: int,
    br: int,
    order_t: tuple[int, ...],
    m2p: tuple[int, ...] | None,
    is_qkv: bool,
    q_w: int,
    kv_w: int,
    weight_in_mesh_order: bool,
    unrolled: bool = False,
):
    """8-stage pipelined, coalesced clip-free E8M0 FP8-wire 4D-hypercube A2A.

    Stages (``r = 0 .. n_blocks + 6``):
      0 (r):     HBM load ``x_hbm -> b_ld[r & 1]`` (bf16)
      1 (r - 1): VPU clip-free per-128-head E8M0 quant -> ``b_q[(r-1)%3]`` (fp8)
                 + ``sc_q[(r-1)%3]`` (u8 ``[br, 128]``, lane ``8*k + h``)
      2..5 (r-2..r-5): 4D hypercube coalesced FP8 data + 1-DMA scale exchange
      6 (r - 6): (QKV: 1-DMA ``kv_exch`` + 1-DMA ``sc_kv_exch``) + VPU dequant
                 -> contiguous ``b_st[(r-6)&1]`` (bf16)
      7 (r - 7): 16 contiguous HBM stores ``b_st[(r-7)&1] -> o_hbm``
    """
    n_blocks = ts // br
    width = (q_w + kv_w) if is_qkv else int(x_hbm.shape[1])
    out_w = (q_w + 2 * kv_w) if is_qkv else width
    n_heads = width // _LANES
    q_heads = q_w // _LANES if is_qkv else 0
    kv_heads = kv_w // _LANES if is_qkv else 0
    me = lax.axis_index(axis_name)
    subcore, partner, pchip, nbrs = _phys_neighbors_16(me, m2p)
    paddr = (pchip << jnp.int32(1)) | subcore
    logical = pl.DeviceIdType.LOGICAL
    paddr_to_rank, paddr_to_mesh = _build_paddr_tables(order_t, m2p)
    own_is_k = (_lookup_int(order_t, me) & jnp.int32(1)) == jnp.int32(0)
    r_step = 32 if (br % 32 == 0) else (16 if (br % 16 == 0) else 8)
    lane_iota = lax.broadcasted_iota(jnp.int32, (r_step, _LANES), 1)
    lane_k = lane_iota >> jnp.int32(3)

    def _start_load(blk, ld_sl):
        for k in range(_NUM_DEVICES):
            if is_qkv:
                src_col = (
                    paddr_to_mesh[k] if weight_in_mesh_order else paddr_to_rank[k]
                )
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(blk * br, br), pl.ds(src_col * width, width)],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).start()
            else:
                src_rank = paddr_to_rank[k]
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src_rank * ts + blk * br, br), :],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).start()

    def _wait_load(ld_sl):
        if unrolled:
            for k in range(_NUM_DEVICES):
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).wait()
            return

        def _wl(k, _):
            pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                b_ld.at[ld_sl, k],
                ld_sem.at[ld_sl],
            ).wait()
            return _

        lax.fori_loop(0, _NUM_DEVICES, _wl, None)

    def _quantize_block(ld_sl, q_sl):
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            init_sc = jnp.full((r_step, _LANES), 127, dtype=jnp.int32)

            if unrolled:
                sc_tile = init_sc
                for k in range(_NUM_DEVICES):
                    k8 = k * 8
                    for h in range(n_heads):
                        c_sl = pl.ds(h * _LANES, _LANES)
                        xf = b_ld[ld_sl, k, r_sl, c_sl].astype(jnp.float32)
                        ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                        amax = jnp.max(ax, axis=-1, keepdims=True)
                        amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                        exp_ceil = (
                            (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                        ).astype(jnp.int32) - jnp.int32(8)
                        e_sc = jnp.where(
                            amax > 0.0, jnp.clip(exp_ceil, 1, 253), jnp.int32(127)
                        )
                        inv_sc = lax.bitcast_convert_type(
                            ((jnp.int32(254) - e_sc).astype(jnp.uint32))
                            << jnp.uint32(23),
                            jnp.float32,
                        )
                        q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                            jnp.float8_e4m3fn
                        )
                        b_q[q_sl, k, r_sl, c_sl] = q_fp8
                        sc_tile = jnp.where(
                            lane_iota == jnp.int32(k8 + h), e_sc, sc_tile
                        )
                sc_q[q_sl, r_sl, :] = sc_tile.astype(jnp.uint8)
                continue

            def _qk(k, sc_acc):
                k8 = k << jnp.int32(3)
                for h in range(n_heads):
                    c_sl = pl.ds(h * _LANES, _LANES)
                    xf = b_ld[ld_sl, k, r_sl, c_sl].astype(jnp.float32)
                    ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                    amax = jnp.max(ax, axis=-1, keepdims=True)
                    amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                    exp_ceil = (
                        (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                    ).astype(jnp.int32) - jnp.int32(8)
                    e_sc = jnp.where(
                        amax > 0.0, jnp.clip(exp_ceil, 1, 253), jnp.int32(127)
                    )
                    inv_sc = lax.bitcast_convert_type(
                        ((jnp.int32(254) - e_sc).astype(jnp.uint32)) << jnp.uint32(23),
                        jnp.float32,
                    )
                    q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                        jnp.float8_e4m3fn
                    )
                    b_q[q_sl, k, r_sl, c_sl] = q_fp8
                    sc_acc = jnp.where(lane_iota == (k8 + jnp.int32(h)), e_sc, sc_acc)
                return sc_acc

            sc_tile = lax.fori_loop(0, _NUM_DEVICES, _qk, init_sc)
            sc_q[q_sl, r_sl, :] = sc_tile.astype(jnp.uint8)

    def _start_exch_fp8(
        buf_in, buf_out, sc_in, sc_rx, sl, bit_idx: int, peer, s_sem, r_sem
    ):
        _start_coalesced_exch_dma(
            buf_in, buf_out, sl, bit_idx, paddr, peer, s_sem, r_sem, logical, unrolled=unrolled
        )
        pltpu.make_async_remote_copy(
            sc_in.at[sl],
            sc_rx.at[sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).start()

    def _wait_and_merge_fp8(
        buf_in, buf_out, sc_in, sc_rx, sc_out, sl, bit_idx: int, peer, s_sem, r_sem
    ):
        _wait_coalesced_exch_dma(
            buf_in, buf_out, sl, bit_idx, paddr, peer, s_sem, r_sem, logical, unrolled=unrolled
        )
        pltpu.make_async_copy(sc_rx.at[sl], sc_rx.at[sl], r_sem.at[sl]).wait()
        pltpu.make_async_remote_copy(
            sc_in.at[sl],
            sc_rx.at[sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).wait_send()

        shift = 8 * (1 << bit_idx)
        my_bit = (paddr >> jnp.int32(bit_idx)) & jnp.int32(1)
        keep_mask = ((lane_k >> jnp.int32(bit_idx)) & jnp.int32(1)) == my_bit
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            in_i32 = sc_in[sl, r_sl, :].astype(jnp.int32)
            rx_i32 = sc_rx[sl, r_sl, :].astype(jnp.int32)
            rem_r = pltpu.roll(rx_i32, shift, axis=1)
            rem_l = pltpu.roll(rx_i32, _LANES - shift, axis=1)
            rem_aligned = jnp.where(my_bit == 0, rem_r, rem_l)
            sc_out[sl, r_sl, :] = jnp.where(keep_mask, in_i32, rem_aligned).astype(
                jnp.uint8
            )

    def _start_kv_exch_fp8(sl):
        pltpu.make_async_remote_copy(
            b_s3.at[sl, :, :, pl.ds(q_w, kv_w)],
            kv_partner_buf.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).start()
        pltpu.make_async_remote_copy(
            sc_s3.at[sl],
            sc_kv_rx.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).start()

    def _wait_kv_exch_fp8(sl):
        pltpu.make_async_copy(
            kv_partner_buf.at[sl], kv_partner_buf.at[sl], kv_recv.at[sl]
        ).wait()
        pltpu.make_async_copy(
            sc_kv_rx.at[sl], sc_kv_rx.at[sl], kv_recv.at[sl]
        ).wait()
        pltpu.make_async_remote_copy(
            b_s3.at[sl, :, :, pl.ds(q_w, kv_w)],
            kv_partner_buf.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).wait_send()
        pltpu.make_async_remote_copy(
            sc_s3.at[sl],
            sc_kv_rx.at[sl],
            kv_send.at[sl],
            kv_recv.at[sl],
            device_id=partner,
            device_id_type=logical,
        ).wait_send()

    def _extract_scale_f32(sc_i32, lane_id):
        # Mosaic TPU max reduction requires signed int32 (not uint32); E8M0
        # exponents lie in [0, 255] so signed int32 order is exact.
        e_col = jnp.max(
            jnp.where(lane_iota == lane_id, sc_i32, jnp.int32(0)),
            axis=-1,
            keepdims=True,
        )
        return lax.bitcast_convert_type(
            e_col.astype(jnp.uint32) << jnp.uint32(23), jnp.float32
        )

    def _dequant_block(sl, st_sl):
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            sc_own_i32 = sc_s3[sl, r_sl, :].astype(jnp.int32)
            sc_ptn_i32 = sc_kv_rx[sl, r_sl, :].astype(jnp.int32) if is_qkv else None

            if unrolled:
                # Compute all 128 E8M0 f32 scales ONCE per r_step, then use
                # static-lane extract+broadcast (1 XLU xir.DynamicGatherOp per
                # head vs cmp+select+7-stage cross-lane max-reduce+shli; 0-ULP).
                sc_own_f32 = lax.bitcast_convert_type(
                    sc_own_i32.astype(jnp.uint32) << jnp.uint32(23), jnp.float32
                )
                sc_ptn_f32 = (
                    lax.bitcast_convert_type(
                        sc_ptn_i32.astype(jnp.uint32) << jnp.uint32(23), jnp.float32
                    )
                    if is_qkv
                    else None
                )
                for pa in range(_NUM_DEVICES):
                    pa8 = pa * 8
                    if not is_qkv:
                        for h in range(n_heads):
                            c_sl = pl.ds(h * _LANES, _LANES)
                            lid = pa8 + h
                            sc_f32 = jnp.broadcast_to(
                                sc_own_f32[:, lid : lid + 1], (r_step, _LANES)
                            )
                            b_st[st_sl, pa, r_sl, c_sl] = (
                                b_s3[sl, pa, r_sl, c_sl].astype(jnp.float32) * sc_f32
                            ).astype(jnp.bfloat16)
                    else:
                        for h in range(q_heads):
                            c_sl = pl.ds(h * _LANES, _LANES)
                            lid = pa8 + h
                            sc_f32 = jnp.broadcast_to(
                                sc_own_f32[:, lid : lid + 1], (r_step, _LANES)
                            )
                            b_st[st_sl, pa, r_sl, c_sl] = (
                                b_s3[sl, pa, r_sl, c_sl].astype(jnp.float32) * sc_f32
                            ).astype(jnp.bfloat16)
                        for h in range(kv_heads):
                            lid = pa8 + q_heads + h
                            own_c_sl = pl.ds(q_w + h * _LANES, _LANES)
                            ptn_c_sl = pl.ds(h * _LANES, _LANES)
                            k_dst_sl = pl.ds(q_w + h * _LANES, _LANES)
                            v_dst_sl = pl.ds(q_w + kv_w + h * _LANES, _LANES)
                            sc_own = jnp.broadcast_to(
                                sc_own_f32[:, lid : lid + 1], (r_step, _LANES)
                            )
                            sc_ptn = jnp.broadcast_to(
                                sc_ptn_f32[:, lid : lid + 1], (r_step, _LANES)
                            )
                            own_bf16 = (
                                b_s3[sl, pa, r_sl, own_c_sl].astype(jnp.float32)
                                * sc_own
                            ).astype(jnp.bfloat16)
                            ptn_bf16 = (
                                kv_partner_buf[sl, pa, r_sl, ptn_c_sl].astype(
                                    jnp.float32
                                )
                                * sc_ptn
                            ).astype(jnp.bfloat16)
                            b_st[st_sl, pa, r_sl, k_dst_sl] = jnp.where(
                                own_is_k, own_bf16, ptn_bf16
                            )
                            b_st[st_sl, pa, r_sl, v_dst_sl] = jnp.where(
                                own_is_k, ptn_bf16, own_bf16
                            )
                continue

            def _dq(pa, _):
                pa8 = pa << jnp.int32(3)
                if not is_qkv:
                    for h in range(n_heads):
                        c_sl = pl.ds(h * _LANES, _LANES)
                        sc_f32 = _extract_scale_f32(sc_own_i32, pa8 + jnp.int32(h))
                        b_st[st_sl, pa, r_sl, c_sl] = (
                            b_s3[sl, pa, r_sl, c_sl].astype(jnp.float32) * sc_f32
                        ).astype(jnp.bfloat16)
                else:
                    for h in range(q_heads):
                        c_sl = pl.ds(h * _LANES, _LANES)
                        sc_f32 = _extract_scale_f32(sc_own_i32, pa8 + jnp.int32(h))
                        b_st[st_sl, pa, r_sl, c_sl] = (
                            b_s3[sl, pa, r_sl, c_sl].astype(jnp.float32) * sc_f32
                        ).astype(jnp.bfloat16)
                    for h in range(kv_heads):
                        h_idx = q_heads + h
                        own_c_sl = pl.ds(q_w + h * _LANES, _LANES)
                        ptn_c_sl = pl.ds(h * _LANES, _LANES)
                        k_dst_sl = pl.ds(q_w + h * _LANES, _LANES)
                        v_dst_sl = pl.ds(q_w + kv_w + h * _LANES, _LANES)
                        sc_own = _extract_scale_f32(sc_own_i32, pa8 + jnp.int32(h_idx))
                        sc_ptn = _extract_scale_f32(sc_ptn_i32, pa8 + jnp.int32(h_idx))
                        own_bf16 = (
                            b_s3[sl, pa, r_sl, own_c_sl].astype(jnp.float32) * sc_own
                        ).astype(jnp.bfloat16)
                        ptn_bf16 = (
                            kv_partner_buf[sl, pa, r_sl, ptn_c_sl].astype(jnp.float32)
                            * sc_ptn
                        ).astype(jnp.bfloat16)
                        b_st[st_sl, pa, r_sl, k_dst_sl] = jnp.where(
                            own_is_k, own_bf16, ptn_bf16
                        )
                        b_st[st_sl, pa, r_sl, v_dst_sl] = jnp.where(
                            own_is_k, ptn_bf16, own_bf16
                        )
                return _

            lax.fori_loop(0, _NUM_DEVICES, _dq, None)

    def _start_store_contig(blk, st_sl):
        for pa in range(_NUM_DEVICES):
            if is_qkv:
                dst_rank = paddr_to_rank[pa]
                pltpu.make_async_copy(
                    b_st.at[st_sl, pa],
                    o_hbm.at[pl.ds(dst_rank * ts + blk * br, br), :],
                    st_sem.at[st_sl],
                ).start()
            else:
                dst_col = (
                    paddr_to_mesh[pa] if weight_in_mesh_order else paddr_to_rank[pa]
                )
                pltpu.make_async_copy(
                    b_st.at[st_sl, pa],
                    o_hbm.at[pl.ds(blk * br, br), pl.ds(dst_col * out_w, out_w)],
                    st_sem.at[st_sl],
                ).start()

    def _wait_store_contig(st_sl):
        if unrolled:
            for pa in range(_NUM_DEVICES):
                pltpu.make_async_copy(
                    b_st.at[st_sl, pa],
                    o_hbm.at[pl.ds(0, br), pl.ds(0, out_w)],
                    st_sem.at[st_sl],
                ).wait()
            return

        def _wst(pa, _):
            pltpu.make_async_copy(
                b_st.at[st_sl, pa],
                o_hbm.at[pl.ds(0, br), pl.ds(0, out_w)],
                st_sem.at[st_sl],
            ).wait()
            return _

        lax.fori_loop(0, _NUM_DEVICES, _wst, None)

    def _pipe_step(r, _):
        # Phase A: kick off all DMAs concurrently (ld || s0..s3 || kv_exch || st).
        @pl.when(r < n_blocks)
        def _st_ld():
            _start_load(r, r & 1)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _st_s0():
            blk0 = r - 2
            sl0 = blk0 % _SLOTS

            @pl.when(blk0 >= _SLOTS)
            def _w_f0():
                pl.semaphore_wait(s0_free.at[sl0], 1)

            _start_exch_fp8(
                b_q, b_s0, sc_q, sc_rx0, sl0, 0, partner, s0_send, s0_recv
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _st_s1():
            blk1 = r - 3
            sl1 = blk1 % _SLOTS

            @pl.when(blk1 >= _SLOTS)
            def _w_f1():
                pl.semaphore_wait(s1_free.at[sl1], 1)

            _start_exch_fp8(
                b_s0, b_s1, sc_s0, sc_rx1, sl1, 1, nbrs[0], s1_send, s1_recv
            )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _st_s2():
            blk2 = r - 4
            sl2 = blk2 % _SLOTS

            @pl.when(blk2 >= _SLOTS)
            def _w_f2():
                pl.semaphore_wait(s2_free.at[sl2], 1)

            _start_exch_fp8(
                b_s1, b_s2, sc_s1, sc_rx2, sl2, 2, nbrs[1], s2_send, s2_recv
            )

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _st_s3():
            blk3 = r - 5
            sl3 = blk3 % _SLOTS

            @pl.when(blk3 >= _SLOTS)
            def _w_f3():
                pl.semaphore_wait(s3_free.at[sl3], 1)

            _start_exch_fp8(
                b_s2, b_s3, sc_s2, sc_rx3, sl3, 3, nbrs[2], s3_send, s3_recv
            )

        if is_qkv:

            @pl.when((r >= 6) & (r - 6 < n_blocks))
            def _st_kv():
                blk6 = r - 6
                sl6 = blk6 % _SLOTS

                @pl.when(blk6 >= _SLOTS)
                def _w_fkv():
                    pl.semaphore_wait(kv_free.at[sl6], 1)

                _start_kv_exch_fp8(sl6)

        @pl.when(r >= 7)
        def _st_out():
            blk7 = r - 7
            _start_store_contig(blk7, blk7 & 1)

        # Phase B: hide VPU quant + keep-copies + dequant behind in-flight DMAs.
        @pl.when((r >= 1) & (r - 1 < n_blocks))
        def _vpu_quant():
            blk_q = r - 1
            _quantize_block(blk_q & 1, blk_q % _SLOTS)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _kp_s0():
            _keep_exch_vpu(b_q, b_s0, (r - 2) % _SLOTS, 0, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _kp_s1():
            _keep_exch_vpu(b_s0, b_s1, (r - 3) % _SLOTS, 1, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _kp_s2():
            _keep_exch_vpu(b_s1, b_s2, (r - 4) % _SLOTS, 2, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _kp_s3():
            _keep_exch_vpu(b_s2, b_s3, (r - 5) % _SLOTS, 3, paddr, br, r_step, unrolled=unrolled)

        @pl.when((r >= 6) & (r - 6 < n_blocks))
        def _vpu_dequant():
            blk6 = r - 6
            sl6 = blk6 % _SLOTS
            if is_qkv:
                _wait_kv_exch_fp8(sl6)
            _dequant_block(sl6, blk6 & 1)

        # Phase C: wait all DMAs, merge E8M0 scale tiles, and emit slot_free signals.
        @pl.when(r < n_blocks)
        def _wt_ld():
            _wait_load(r & 1)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _wt_s0():
            _wait_and_merge_fp8(
                b_q, b_s0, sc_q, sc_rx0, sc_s0, (r - 2) % _SLOTS, 0, partner, s0_send, s0_recv
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _wt_s1():
            blk1 = r - 3
            sl1 = blk1 % _SLOTS
            _wait_and_merge_fp8(
                b_s0, b_s1, sc_s0, sc_rx1, sc_s1, sl1, 1, nbrs[0], s1_send, s1_recv
            )

            @pl.when(blk1 + _SLOTS < n_blocks)
            def _sig_f0():
                pl.semaphore_signal(
                    s0_free.at[sl1], 1, device_id=partner, device_id_type=logical
                )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _wt_s2():
            blk2 = r - 4
            sl2 = blk2 % _SLOTS
            _wait_and_merge_fp8(
                b_s1, b_s2, sc_s1, sc_rx2, sc_s2, sl2, 2, nbrs[1], s2_send, s2_recv
            )

            @pl.when(blk2 + _SLOTS < n_blocks)
            def _sig_f1():
                pl.semaphore_signal(
                    s1_free.at[sl2], 1, device_id=nbrs[0], device_id_type=logical
                )

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _wt_s3():
            blk3 = r - 5
            sl3 = blk3 % _SLOTS
            _wait_and_merge_fp8(
                b_s2, b_s3, sc_s2, sc_rx3, sc_s3, sl3, 3, nbrs[2], s3_send, s3_recv
            )

            @pl.when(blk3 + _SLOTS < n_blocks)
            def _sig_f2():
                pl.semaphore_signal(
                    s2_free.at[sl3], 1, device_id=nbrs[1], device_id_type=logical
                )

        @pl.when((r >= 6) & (r - 6 < n_blocks))
        def _sig_after_dequant():
            blk6 = r - 6
            sl6 = blk6 % _SLOTS

            @pl.when(blk6 + _SLOTS < n_blocks)
            def _sig_f3():
                pl.semaphore_signal(
                    s3_free.at[sl6], 1, device_id=nbrs[2], device_id_type=logical
                )
                if is_qkv:
                    pl.semaphore_signal(
                        kv_free.at[sl6], 1, device_id=partner, device_id_type=logical
                    )

        @pl.when(r >= 7)
        def _wt_out():
            _wait_store_contig((r - 7) & 1)

    lax.fori_loop(0, n_blocks + 7, _pipe_step, None)


def ulysses_cube3d_heads_to_tokens_16(
    x: jax.Array,
    *,
    order: tuple[int, ...],
    axis_name: str,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    weight_in_mesh_order: bool = False,
    fp8_wire: bool = False,
    block_rows: int | None = None,
    unrolled: bool | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """16-core 4D-hypercube Ulysses WO head->token A2A ``[16*ts, W] -> [ts, 16*W]``."""
    order_t = tuple(int(r) for r in order)
    if len(order_t) != _NUM_DEVICES or sorted(order_t) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {order_t}")
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"Expected bfloat16 input, got {x.dtype}")
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows % _NUM_DEVICES != 0:
        raise ValueError(f"rows={rows} must be divisible by {_NUM_DEVICES}")
    ts = rows // _NUM_DEVICES
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    use_unrolled = (
        ulysses_cube3d_unrolled_enabled() if unrolled is None else bool(unrolled)
    )
    br = (
        pick_ulysses_cube3d_block_rows(
            ts, width, is_qkv=False, fp8_wire=bool(fp8_wire), unrolled=use_unrolled
        )
        if block_rows is None
        else int(block_rows)
    )
    br_align = 32 if (fp8_wire and not interpret) else 8
    if (
        br is None
        or br < br_align
        or br % br_align != 0
        or ts % br != 0
        or width % _LANES != 0
    ):
        raise ValueError(
            f"Unsupported Ulysses Cube3D WO shape ({rows}, {width}) with br={br}"
        )
    if fp8_wire and (width // _LANES) > _MAX_HEADS_PER_SLICE:
        raise ValueError(
            f"FP8 wire supports at most {_MAX_HEADS_PER_SLICE} heads/slice, got {width // _LANES}"
        )

    if fp8_wire:
        return pl.pallas_call(
            functools.partial(
                _ulysses_cube3d_fp8_pipelined_kernel,
                axis_name=axis_name,
                ts=ts,
                br=br,
                order_t=order_t,
                m2p=m2p,
                is_qkv=False,
                q_w=0,
                kv_w=0,
                weight_in_mesh_order=bool(weight_in_mesh_order),
                unrolled=use_unrolled,
            ),
            out_shape=jax.ShapeDtypeStruct((ts, _NUM_DEVICES * width), x.dtype),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, _NUM_DEVICES, br, width), x.dtype),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, 1, 32, _LANES), jnp.float8_e4m3fn),
                pltpu.VMEM((2, _NUM_DEVICES, br, width), x.dtype),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, 32, _LANES), jnp.uint8),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            ],
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
            interpret=interpret,
            name=(
                f"ulysses_cube3d_wo_fp8{'_u' if use_unrolled else ''}"
                f"_t{rows}_w{width}_br{br}"
            ),
        )(x)

    return pl.pallas_call(
        functools.partial(
            _ulysses_cube3d_pipelined_kernel,
            axis_name=axis_name,
            ts=ts,
            br=br,
            order_t=order_t,
            m2p=m2p,
            is_qkv=False,
            q_w=0,
            kv_w=0,
            weight_in_mesh_order=bool(weight_in_mesh_order),
            unrolled=use_unrolled,
        ),
        out_shape=jax.ShapeDtypeStruct((ts, _NUM_DEVICES * width), x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, 1, 8, _LANES), x.dtype),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        ],
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=(
            f"ulysses_cube3d_wo{'_u' if use_unrolled else ''}"
            f"_t{rows}_w{width}_br{br}"
        ),
    )(x)


def _ulysses_cube3d_wo_fp8_out_kernel(
    x_hbm,
    o_u8_hbm,
    o_scale_hbm,
    b_ld,
    b_q,
    b_s0,
    b_s1,
    b_s2,
    b_s3,
    b_st_u8,
    sc_st,
    sc_q,
    sc_s0,
    sc_s1,
    sc_s2,
    sc_s3,
    sc_rx0,
    sc_rx1,
    sc_rx2,
    sc_rx3,
    ld_sem,
    s0_send,
    s0_recv,
    s1_send,
    s1_recv,
    s2_send,
    s2_recv,
    s3_send,
    s3_recv,
    st_sem,
    sc_st_sem,
    s0_free,
    s1_free,
    s2_free,
    s3_free,
    *,
    axis_name: str,
    ts: int,
    br: int,
    order_t: tuple[int, ...],
    m2p: tuple[int, ...] | None,
    weight_in_mesh_order: bool,
    raw_4d: bool = False,
    _use_u32_view: bool = True,
):
    """8-stage pipelined 4D-hypercube Ulysses WO with fused FP8 output.

    Emits ``(o_u8_hbm: uint8[ts, 16*W], o_scale_hbm: f32[ts, 128])`` directly for
    ``apply_prequantized_fp8_linear(wo_rep, o_u8, o_scale[:, 0:1])``:
      - Stage 1 (quant): per-rank ``(r_step, W)`` clip-free E8M0 quant (1 scale
        per rank in lane ``8*k``, ``4x`` fewer ``vred`` & ``vld`` than per-head).
      - Stages 2..5: 4D hypercube coalesced FP8 data + 1-DMA scale exchange.
      - Stage 6 (fused E8M0 requant): ``E_max = max_k(e_k)`` across the 16
        received rank exponents (1 ``vred`` / 32 rows, ZERO 8192-col scan!),
        ``ratio_k = 2^(e_k - E_max) <= 1.0`` (0 ``divf``, 0 ``clip``, exact
        power-of-2 shift, 0 extra rounding loss on dominant rank(s)!) -> ``uint8``
        ``b_st_u8`` (``0.5x`` VMEM) + ``sc_st`` (``f32``).
      - Stage 7 (store): 16 half-size ``uint8`` contiguous HBM stores + 1 tiny
        ``sc_st`` scale DMA (``0.5x`` HBM write bandwidth vs BF16!).
    """
    n_blocks = ts // br
    if raw_4d:
        q_packed = int(x_hbm.shape[1])
        q_packing = int(x_hbm.shape[2])
        q_heads = q_packed * q_packing
        width = q_heads * _LANES
    else:
        q_heads = 0
        width = int(x_hbm.shape[1])
    # Pick largest zero-spill col_tile in {256, 128} that divides width evenly:
    # 512-col quantization holds xf (16V) + abs(xf) (16V) + ax (16V) + loop
    # masks live simultaneously (hw=60.62V / strict=76.62V > 64 TPU7x VREGs),
    # and min(512, width) would overrun non-512-multiple widths like 640.
    # col_tile=256 (or 128 when width % 256 != 0) keeps maxV <= 8.0V, exact
    # divisibility for every width % 128 == 0, and zero VREG spills!
    col_tile = 256 if (width % 256 == 0) else 128
    me = lax.axis_index(axis_name)
    subcore, partner, pchip, nbrs = _phys_neighbors_16(me, m2p)
    paddr = (pchip << jnp.int32(1)) | subcore
    logical = pl.DeviceIdType.LOGICAL
    paddr_to_rank, paddr_to_mesh = _build_paddr_tables(order_t, m2p)
    r_step = 32 if (br % 32 == 0) else (16 if (br % 16 == 0) else 8)
    lane_iota = lax.broadcasted_iota(jnp.int32, (r_step, _LANES), 1)
    lane_k = lane_iota >> jnp.int32(3)
    lane_h0_mask = (lane_iota & jnp.int32(7)) == jnp.int32(0)

    def _start_load(blk, ld_sl):
        for k in range(_NUM_DEVICES):
            src_rank = paddr_to_rank[k]
            if raw_4d:
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src_rank * ts + blk * br, br), :, :, :],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).start()
            else:
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(src_rank * ts + blk * br, br), :],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).start()

    def _wait_load(ld_sl):
        for k in range(_NUM_DEVICES):
            if raw_4d:
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(0, br), :, :, :],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).wait()
            else:
                pltpu.make_async_copy(
                    x_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                    b_ld.at[ld_sl, k],
                    ld_sem.at[ld_sl],
                ).wait()

    def _quantize_block(ld_sl, q_sl):
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            sc_tile = jnp.zeros((r_step, _LANES), dtype=jnp.int32)
            for k in range(_NUM_DEVICES):
                if raw_4d:
                    if _use_u32_view:
                        # Zero-cost view: (br, q_packed, 2, 128) T(2,128)(2,1) ->
                        # (br*q_heads, 128) T(2,128)(2,1) -> (br*q_heads//2, 128) u32
                        # T(1,128) (canReinterpretToUntiledMemref=True) -> native
                        # T(8,128) vload -> 0-cycle vbitcast -> native T(16,128)
                        # bf16 -> 2-op canReshapePackedWithNativeTiling (r_step, W).
                        b_u32 = (
                            b_ld.at[ld_sl, k]
                            .reshape((br * q_heads, _LANES))
                            .bitcast(jnp.uint32)
                        )
                        v_u32 = b_u32[
                            pl.ds(r0 * (q_heads // 2), r_step * (q_heads // 2)), :
                        ]
                        x_bf16 = pltpu.bitcast(v_u32, jnp.bfloat16).reshape(
                            (r_step, width)
                        )
                    else:
                        # Reference-only path for JAX CPU InterpretParams(detect_races=True)
                        # whose to_range() does not yet implement Reshape/BitcastTransform.
                        x_bf16 = b_ld[ld_sl, k, r_sl, :, :, :].reshape((r_step, width))
                    if width == col_tile:
                        xf = x_bf16.astype(jnp.float32)
                        ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                        amax = jnp.max(ax, axis=-1, keepdims=True)
                        amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                        exp_ceil = (
                            (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                        ).astype(jnp.int32) - jnp.int32(8)
                        e_nz = jnp.clip(exp_ceil, 1, 253)
                        has_nz = amax > 0.0
                        e_store = jnp.where(has_nz, e_nz, jnp.int32(0))
                        e_inv = jnp.where(has_nz, e_nz, jnp.int32(127))
                        inv_sc = lax.bitcast_convert_type(
                            ((jnp.int32(254) - e_inv).astype(jnp.uint32))
                            << jnp.uint32(23),
                            jnp.float32,
                        )
                        q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                            jnp.float8_e4m3fn
                        )
                        b_q[q_sl, k, r_sl, :] = q_fp8
                    else:
                        amax = jnp.zeros((r_step, 1), dtype=jnp.float32)
                        for c0 in range(0, width, col_tile):
                            xf = x_bf16[:, c0 : c0 + col_tile].astype(jnp.float32)
                            ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                            amax = jnp.maximum(
                                amax, jnp.max(ax, axis=-1, keepdims=True)
                            )
                        amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                        exp_ceil = (
                            (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                        ).astype(jnp.int32) - jnp.int32(8)
                        e_nz = jnp.clip(exp_ceil, 1, 253)
                        has_nz = amax > 0.0
                        e_store = jnp.where(has_nz, e_nz, jnp.int32(0))
                        e_inv = jnp.where(has_nz, e_nz, jnp.int32(127))
                        inv_sc = lax.bitcast_convert_type(
                            ((jnp.int32(254) - e_inv).astype(jnp.uint32))
                            << jnp.uint32(23),
                            jnp.float32,
                        )
                        for c0 in range(0, width, col_tile):
                            c_sl = pl.ds(c0, col_tile)
                            xf = x_bf16[:, c0 : c0 + col_tile].astype(jnp.float32)
                            q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                                jnp.float8_e4m3fn
                            )
                            b_q[q_sl, k, r_sl, c_sl] = q_fp8
                elif width == col_tile:
                    xf = b_ld[ld_sl, k, r_sl, :].astype(jnp.float32)
                    ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                    amax = jnp.max(ax, axis=-1, keepdims=True)
                    amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                    exp_ceil = (
                        (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                    ).astype(jnp.int32) - jnp.int32(8)
                    e_nz = jnp.clip(exp_ceil, 1, 253)
                    has_nz = amax > 0.0
                    e_store = jnp.where(has_nz, e_nz, jnp.int32(0))
                    e_inv = jnp.where(has_nz, e_nz, jnp.int32(127))
                    inv_sc = lax.bitcast_convert_type(
                        ((jnp.int32(254) - e_inv).astype(jnp.uint32))
                        << jnp.uint32(23),
                        jnp.float32,
                    )
                    q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                        jnp.float8_e4m3fn
                    )
                    b_q[q_sl, k, r_sl, :] = q_fp8
                else:
                    amax = jnp.zeros((r_step, 1), dtype=jnp.float32)
                    for c0 in range(0, width, col_tile):
                        c_sl = pl.ds(c0, col_tile)
                        xf = b_ld[ld_sl, k, r_sl, c_sl].astype(jnp.float32)
                        ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                        amax = jnp.maximum(amax, jnp.max(ax, axis=-1, keepdims=True))
                    amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                    exp_ceil = (
                        (amax_u32 + jnp.uint32(0x1FFFFF)) >> jnp.uint32(23)
                    ).astype(jnp.int32) - jnp.int32(8)
                    e_nz = jnp.clip(exp_ceil, 1, 253)
                    has_nz = amax > 0.0
                    e_store = jnp.where(has_nz, e_nz, jnp.int32(0))
                    e_inv = jnp.where(has_nz, e_nz, jnp.int32(127))
                    inv_sc = lax.bitcast_convert_type(
                        ((jnp.int32(254) - e_inv).astype(jnp.uint32))
                        << jnp.uint32(23),
                        jnp.float32,
                    )
                    for c0 in range(0, width, col_tile):
                        c_sl = pl.ds(c0, col_tile)
                        xf = b_ld[ld_sl, k, r_sl, c_sl].astype(jnp.float32)
                        q_fp8 = jnp.clip(xf * inv_sc, -448.0, 448.0).astype(
                            jnp.float8_e4m3fn
                        )
                        b_q[q_sl, k, r_sl, c_sl] = q_fp8
                sc_tile = jnp.where(lane_iota == jnp.int32(k * 8), e_store, sc_tile)
            sc_q[q_sl, r_sl, :] = sc_tile.astype(jnp.uint8)

    def _start_exch_fp8(
        buf_in, buf_out, sc_in, sc_rx, sl, bit_idx: int, peer, s_sem, r_sem
    ):
        _start_coalesced_exch_dma(
            buf_in, buf_out, sl, bit_idx, paddr, peer, s_sem, r_sem, logical, unrolled=True
        )
        pltpu.make_async_remote_copy(
            sc_in.at[sl],
            sc_rx.at[sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).start()

    def _wait_and_merge_fp8(
        buf_in, buf_out, sc_in, sc_rx, sc_out, sl, bit_idx: int, peer, s_sem, r_sem
    ):
        _wait_coalesced_exch_dma(
            buf_in, buf_out, sl, bit_idx, paddr, peer, s_sem, r_sem, logical, unrolled=True
        )
        pltpu.make_async_copy(sc_rx.at[sl], sc_rx.at[sl], r_sem.at[sl]).wait()
        pltpu.make_async_remote_copy(
            sc_in.at[sl],
            sc_rx.at[sl],
            s_sem.at[sl],
            r_sem.at[sl],
            device_id=peer,
            device_id_type=logical,
        ).wait_send()

        shift = 8 * (1 << bit_idx)
        my_bit = (paddr >> jnp.int32(bit_idx)) & jnp.int32(1)
        keep_mask = ((lane_k >> jnp.int32(bit_idx)) & jnp.int32(1)) == my_bit
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            in_i32 = sc_in[sl, r_sl, :].astype(jnp.int32)
            rx_i32 = sc_rx[sl, r_sl, :].astype(jnp.int32)
            rem_r = pltpu.roll(rx_i32, shift, axis=1)
            rem_l = pltpu.roll(rx_i32, _LANES - shift, axis=1)
            rem_aligned = jnp.where(my_bit == 0, rem_r, rem_l)
            sc_out[sl, r_sl, :] = jnp.where(keep_mask, in_i32, rem_aligned).astype(
                jnp.uint8
            )

    def _requant_block(sl, st_sl):
        for r0 in range(0, br, r_step):
            r_sl = pl.ds(r0, r_step)
            sc_own_i32 = sc_s3[sl, r_sl, :].astype(jnp.int32)
            sc_valid = jnp.where(lane_h0_mask, sc_own_i32, jnp.int32(0))
            e_max = jnp.max(sc_valid, axis=-1, keepdims=True)
            e_out_u32 = jnp.where(
                e_max > jnp.int32(0), e_max, jnp.int32(127)
            ).astype(jnp.uint32)
            out_scale = lax.bitcast_convert_type(
                e_out_u32 << jnp.uint32(23), jnp.float32
            )
            sc_st[st_sl, r_sl, :] = jnp.broadcast_to(out_scale, (r_step, _LANES))

            # Exact power-of-2 rescaling: ratio_k = 2^(e_k - E_max) <= 1.0.
            # Dominant rank(s) have ratio == 1.0 (0 extra mantissa rounding).
            e_shift = sc_valid - e_max + jnp.int32(127)
            ratio_all = jnp.where(
                (sc_valid > jnp.int32(0)) & (e_shift > jnp.int32(0)),
                lax.bitcast_convert_type(
                    jnp.maximum(e_shift, jnp.int32(1)).astype(jnp.uint32)
                    << jnp.uint32(23),
                    jnp.float32,
                ),
                jnp.float32(0.0),
            )
            for pa in range(_NUM_DEVICES):
                lid = pa * 8
                ratio_f32 = jnp.broadcast_to(
                    ratio_all[:, lid : lid + 1], (r_step, col_tile)
                )
                if width == col_tile:
                    q_out = (
                        b_s3[sl, pa, r_sl, :].astype(jnp.float32) * ratio_f32
                    ).astype(jnp.float8_e4m3fn)
                    b_st_u8[st_sl, pa, r_sl, :] = lax.bitcast_convert_type(
                        q_out, jnp.uint8
                    )
                else:
                    for c0 in range(0, width, col_tile):
                        c_sl = pl.ds(c0, col_tile)
                        q_out = (
                            b_s3[sl, pa, r_sl, c_sl].astype(jnp.float32) * ratio_f32
                        ).astype(jnp.float8_e4m3fn)
                        b_st_u8[st_sl, pa, r_sl, c_sl] = lax.bitcast_convert_type(
                            q_out, jnp.uint8
                        )

    def _start_store_contig(blk, st_sl):
        for pa in range(_NUM_DEVICES):
            dst_col = paddr_to_mesh[pa] if weight_in_mesh_order else paddr_to_rank[pa]
            pltpu.make_async_copy(
                b_st_u8.at[st_sl, pa],
                o_u8_hbm.at[pl.ds(blk * br, br), pl.ds(dst_col * width, width)],
                st_sem.at[st_sl],
            ).start()
        pltpu.make_async_copy(
            sc_st.at[st_sl],
            o_scale_hbm.at[pl.ds(blk * br, br), :],
            sc_st_sem.at[st_sl],
        ).start()

    def _wait_store_contig(st_sl):
        for pa in range(_NUM_DEVICES):
            pltpu.make_async_copy(
                b_st_u8.at[st_sl, pa],
                o_u8_hbm.at[pl.ds(0, br), pl.ds(0, width)],
                st_sem.at[st_sl],
            ).wait()
        pltpu.make_async_copy(
            sc_st.at[st_sl],
            o_scale_hbm.at[pl.ds(0, br), :],
            sc_st_sem.at[st_sl],
        ).wait()

    def _pipe_step(r, _):
        @pl.when(r < n_blocks)
        def _st_ld():
            _start_load(r, r & 1)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _st_s0():
            blk0 = r - 2
            sl0 = blk0 % _SLOTS

            @pl.when(blk0 >= _SLOTS)
            def _w_f0():
                pl.semaphore_wait(s0_free.at[sl0], 1)

            _start_exch_fp8(
                b_q, b_s0, sc_q, sc_rx0, sl0, 0, partner, s0_send, s0_recv
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _st_s1():
            blk1 = r - 3
            sl1 = blk1 % _SLOTS

            @pl.when(blk1 >= _SLOTS)
            def _w_f1():
                pl.semaphore_wait(s1_free.at[sl1], 1)

            _start_exch_fp8(
                b_s0, b_s1, sc_s0, sc_rx1, sl1, 1, nbrs[0], s1_send, s1_recv
            )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _st_s2():
            blk2 = r - 4
            sl2 = blk2 % _SLOTS

            @pl.when(blk2 >= _SLOTS)
            def _w_f2():
                pl.semaphore_wait(s2_free.at[sl2], 1)

            _start_exch_fp8(
                b_s1, b_s2, sc_s1, sc_rx2, sl2, 2, nbrs[1], s2_send, s2_recv
            )

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _st_s3():
            blk3 = r - 5
            sl3 = blk3 % _SLOTS

            @pl.when(blk3 >= _SLOTS)
            def _w_f3():
                pl.semaphore_wait(s3_free.at[sl3], 1)

            _start_exch_fp8(
                b_s2, b_s3, sc_s2, sc_rx3, sl3, 3, nbrs[2], s3_send, s3_recv
            )

        @pl.when(r >= 7)
        def _st_out():
            blk7 = r - 7
            _start_store_contig(blk7, blk7 & 1)

        @pl.when((r >= 1) & (r - 1 < n_blocks))
        def _vpu_quant():
            blk_q = r - 1
            _quantize_block(blk_q & 1, blk_q % _SLOTS)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _kp_s0():
            _keep_exch_vpu(
                b_q, b_s0, (r - 2) % _SLOTS, 0, paddr, br, r_step, unrolled=True
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _kp_s1():
            _keep_exch_vpu(
                b_s0, b_s1, (r - 3) % _SLOTS, 1, paddr, br, r_step, unrolled=True
            )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _kp_s2():
            _keep_exch_vpu(
                b_s1, b_s2, (r - 4) % _SLOTS, 2, paddr, br, r_step, unrolled=True
            )

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _kp_s3():
            _keep_exch_vpu(
                b_s2, b_s3, (r - 5) % _SLOTS, 3, paddr, br, r_step, unrolled=True
            )

        @pl.when((r >= 6) & (r - 6 < n_blocks))
        def _vpu_requant():
            blk6 = r - 6
            _requant_block(blk6 % _SLOTS, blk6 & 1)

        @pl.when(r < n_blocks)
        def _wt_ld():
            _wait_load(r & 1)

        @pl.when((r >= 2) & (r - 2 < n_blocks))
        def _wt_s0():
            _wait_and_merge_fp8(
                b_q, b_s0, sc_q, sc_rx0, sc_s0, (r - 2) % _SLOTS, 0, partner, s0_send, s0_recv
            )

        @pl.when((r >= 3) & (r - 3 < n_blocks))
        def _wt_s1():
            blk1 = r - 3
            sl1 = blk1 % _SLOTS
            _wait_and_merge_fp8(
                b_s0, b_s1, sc_s0, sc_rx1, sc_s1, sl1, 1, nbrs[0], s1_send, s1_recv
            )

            @pl.when(blk1 + _SLOTS < n_blocks)
            def _sig_f0():
                pl.semaphore_signal(
                    s0_free.at[sl1], 1, device_id=partner, device_id_type=logical
                )

        @pl.when((r >= 4) & (r - 4 < n_blocks))
        def _wt_s2():
            blk2 = r - 4
            sl2 = blk2 % _SLOTS
            _wait_and_merge_fp8(
                b_s1, b_s2, sc_s1, sc_rx2, sc_s2, sl2, 2, nbrs[1], s2_send, s2_recv
            )

            @pl.when(blk2 + _SLOTS < n_blocks)
            def _sig_f1():
                pl.semaphore_signal(
                    s1_free.at[sl2], 1, device_id=nbrs[0], device_id_type=logical
                )

        @pl.when((r >= 5) & (r - 5 < n_blocks))
        def _wt_s3():
            blk3 = r - 5
            sl3 = blk3 % _SLOTS
            _wait_and_merge_fp8(
                b_s2, b_s3, sc_s2, sc_rx3, sc_s3, sl3, 3, nbrs[2], s3_send, s3_recv
            )

            @pl.when(blk3 + _SLOTS < n_blocks)
            def _sig_f2():
                pl.semaphore_signal(
                    s2_free.at[sl3], 1, device_id=nbrs[1], device_id_type=logical
                )

        @pl.when((r >= 6) & (r - 6 < n_blocks))
        def _sig_after_requant():
            blk6 = r - 6
            sl6 = blk6 % _SLOTS

            @pl.when(blk6 + _SLOTS < n_blocks)
            def _sig_f3():
                pl.semaphore_signal(
                    s3_free.at[sl6], 1, device_id=nbrs[2], device_id_type=logical
                )

        @pl.when(r >= 7)
        def _wt_out():
            _wait_store_contig((r - 7) & 1)

    lax.fori_loop(0, n_blocks + 7, _pipe_step, None)


def ulysses_cube3d_heads_to_tokens_16_fp8_out(
    x: jax.Array,
    *,
    order: tuple[int, ...],
    axis_name: str,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    weight_in_mesh_order: bool = False,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
    _use_u32_view: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """16-core 4D-hypercube Ulysses WO emitting pre-quantized FP8.

    Returns ``(o_u8: uint8[ts, 16*W], o_scale: float32[ts, 1])`` matching
    ``apply_prequantized_fp8_linear(wo_rep, o_u8, o_scale)`` directly.
    """
    order_t = tuple(int(r) for r in order)
    if len(order_t) != _NUM_DEVICES or sorted(order_t) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {order_t}")
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"Expected bfloat16 input, got {x.dtype}")
    rows, width = int(x.shape[0]), int(x.shape[1])
    if rows % _NUM_DEVICES != 0:
        raise ValueError(f"rows={rows} must be divisible by {_NUM_DEVICES}")
    ts = rows // _NUM_DEVICES
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    br = (
        pick_ulysses_cube3d_block_rows(
            ts, width, is_qkv=False, fp8_wire=True, unrolled=True
        )
        if block_rows is None
        else int(block_rows)
    )
    br_align = 32 if not interpret else 8
    if (
        br is None
        or br < br_align
        or br % br_align != 0
        or ts % br != 0
        or width % _LANES != 0
    ):
        raise ValueError(
            f"Unsupported shape ({rows}, {width}) with br={br} for "
            "ulysses_cube3d_heads_to_tokens_16_fp8_out"
        )

    o_u8, o_scale_128 = pl.pallas_call(
        functools.partial(
            _ulysses_cube3d_wo_fp8_out_kernel,
            axis_name=axis_name,
            ts=ts,
            br=br,
            order_t=order_t,
            m2p=m2p,
            weight_in_mesh_order=bool(weight_in_mesh_order),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((ts, _NUM_DEVICES * width), jnp.uint8),
            jax.ShapeDtypeStruct((ts, _LANES), jnp.float32),
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=[
            pltpu.VMEM((2, _NUM_DEVICES, br, width), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((2, _NUM_DEVICES, br, width), jnp.uint8),
            pltpu.VMEM((2, br, _LANES), jnp.float32),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        ],
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"ulysses_cube3d_wo_fp8_out_t{rows}_w{width}_br{br}",
    )(x)
    return o_u8, o_scale_128[:, 0:1]


def ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d(
    x_4d: jax.Array,
    *,
    order: tuple[int, ...],
    axis_name: str,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    weight_in_mesh_order: bool = False,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
    _use_u32_view: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """16-core Ulysses WO FP8-out consuming raw 4D batched_rpa output.

    Consumes ``x_4d: bf16[T, q_packed, 2, 128]`` (0-byte XLA bitcast of
    ``batched_rpa(..., return_raw_output=True)`` ``[1, T, q_packed, 2, 128]``
    with native ``T(2, 128)(2, 1)`` tiling), eliminating the 64x standalone
    ``reshape_reshape_transpose_reshape`` HBM copy. Returns ``0-BIT DIFF``
    ``(o_u8: uint8[ts, 16*W], o_scale: float32[ts, 1])`` vs the 2D entrypoint.
    """
    order_t = tuple(int(r) for r in order)
    if len(order_t) != _NUM_DEVICES or sorted(order_t) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {order_t}")
    if x_4d.dtype != jnp.bfloat16:
        raise ValueError(f"Expected bfloat16 input, got {x_4d.dtype}")
    if x_4d.ndim != 4 or int(x_4d.shape[2]) != 2 or int(x_4d.shape[3]) != _LANES:
        raise ValueError(
            f"Expected 4D [rows, q_packed, 2, 128] bf16 input, got {x_4d.shape}"
        )
    rows = int(x_4d.shape[0])
    q_packed = int(x_4d.shape[1])
    width = q_packed * 2 * _LANES
    if rows % _NUM_DEVICES != 0:
        raise ValueError(f"rows={rows} must be divisible by {_NUM_DEVICES}")
    ts = rows // _NUM_DEVICES
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    br = (
        pick_ulysses_cube3d_block_rows(
            ts, width, is_qkv=False, fp8_wire=True, unrolled=True
        )
        if block_rows is None
        else int(block_rows)
    )
    br_align = 32 if not interpret else 8
    if (
        br is None
        or br < br_align
        or br % br_align != 0
        or ts % br != 0
        or width % 256 != 0
    ):
        raise ValueError(
            f"Unsupported raw4d shape {x_4d.shape} (width={width}) with br={br} "
            "for ulysses_cube3d_heads_to_tokens_16_fp8_out_raw4d"
        )

    o_u8, o_scale_128 = pl.pallas_call(
        functools.partial(
            _ulysses_cube3d_wo_fp8_out_kernel,
            axis_name=axis_name,
            ts=ts,
            br=br,
            order_t=order_t,
            m2p=m2p,
            weight_in_mesh_order=bool(weight_in_mesh_order),
            raw_4d=True,
            _use_u32_view=_use_u32_view,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((ts, _NUM_DEVICES * width), jnp.uint8),
            jax.ShapeDtypeStruct((ts, _LANES), jnp.float32),
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=[
            pltpu.VMEM((2, _NUM_DEVICES, br, q_packed, 2, _LANES), x_4d.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, width), jnp.float8_e4m3fn),
            pltpu.VMEM((2, _NUM_DEVICES, br, width), jnp.uint8),
            pltpu.VMEM((2, br, _LANES), jnp.float32),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        ],
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"ulysses_cube3d_wo_fp8_out_raw4d_t{rows}_w{width}_br{br}",
    )(x_4d)
    return o_u8, o_scale_128[:, 0:1]


def ulysses_cube3d_tokens_to_qkv_2rep_16(
    x: jax.Array,
    *,
    order: tuple[int, ...],
    axis_name: str,
    q_per_rank: int,
    kv_per_rank: int,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    weight_in_mesh_order: bool = True,
    fp8_wire: bool = False,
    block_rows: int | None = None,
    unrolled: bool | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """16-core 4D-hypercube Ulysses QKV 2-rep A2A ``[ts, 16*(q+kv)] -> [16*ts, q+2*kv]``."""
    order_t = tuple(int(r) for r in order)
    if not _validate_qkv_2rep_order(order_t):
        raise ValueError(
            f"order={order_t} does not pair same-KV-head TP ranks on adjacent mesh positions"
        )
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"Expected bfloat16 input, got {x.dtype}")
    ts, total_w = int(x.shape[0]), int(x.shape[1])
    q_w, kv_w = int(q_per_rank), int(kv_per_rank)
    block_w = q_w + kv_w
    if total_w != _NUM_DEVICES * block_w:
        raise ValueError(
            f"Expected input width {_NUM_DEVICES * block_w}, got {total_w}"
        )
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    use_unrolled = (
        ulysses_cube3d_unrolled_enabled() if unrolled is None else bool(unrolled)
    )
    br = (
        pick_ulysses_cube3d_block_rows(
            ts,
            block_w,
            is_qkv=True,
            kv_w=kv_w,
            fp8_wire=bool(fp8_wire),
            unrolled=use_unrolled,
        )
        if block_rows is None
        else int(block_rows)
    )
    br_align = 32 if (fp8_wire and not interpret) else 8
    if (
        br is None
        or br < br_align
        or br % br_align != 0
        or ts % br != 0
        or q_w % _LANES != 0
        or kv_w % _LANES != 0
    ):
        raise ValueError(
            f"Unsupported Ulysses Cube3D QKV shape ({ts}, {total_w}) with "
            f"q={q_w}, kv={kv_w}, br={br}"
        )
    if fp8_wire and (block_w // _LANES) > _MAX_HEADS_PER_SLICE:
        raise ValueError(
            f"FP8 wire supports at most {_MAX_HEADS_PER_SLICE} heads/slice, got {block_w // _LANES}"
        )

    if fp8_wire:
        return pl.pallas_call(
            functools.partial(
                _ulysses_cube3d_fp8_pipelined_kernel,
                axis_name=axis_name,
                ts=ts,
                br=br,
                order_t=order_t,
                m2p=m2p,
                is_qkv=True,
                q_w=q_w,
                kv_w=kv_w,
                weight_in_mesh_order=bool(weight_in_mesh_order),
                unrolled=use_unrolled,
            ),
            out_shape=jax.ShapeDtypeStruct(
                (_NUM_DEVICES * ts, q_w + 2 * kv_w), x.dtype
            ),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, _NUM_DEVICES, br, block_w), x.dtype),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), jnp.float8_e4m3fn),
                pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, kv_w), jnp.float8_e4m3fn),
                pltpu.VMEM((2, _NUM_DEVICES, br, q_w + 2 * kv_w), x.dtype),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.VMEM((_SLOTS, br, _LANES), jnp.uint8),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((_SLOTS,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
                pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            ],
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
            interpret=interpret,
            name=(
                f"ulysses_cube3d_qkv_fp8{'_u' if use_unrolled else ''}"
                f"_t{_NUM_DEVICES * ts}_q{q_w}_kv{kv_w}_br{br}"
            ),
        )(x)

    return pl.pallas_call(
        functools.partial(
            _ulysses_cube3d_pipelined_kernel,
            axis_name=axis_name,
            ts=ts,
            br=br,
            order_t=order_t,
            m2p=m2p,
            is_qkv=True,
            q_w=q_w,
            kv_w=kv_w,
            weight_in_mesh_order=bool(weight_in_mesh_order),
            unrolled=use_unrolled,
        ),
        out_shape=jax.ShapeDtypeStruct(
            (_NUM_DEVICES * ts, q_w + 2 * kv_w), x.dtype
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, block_w), x.dtype),
            pltpu.VMEM((_SLOTS, _NUM_DEVICES, br, kv_w), x.dtype),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
            pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        ],
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=(
            f"ulysses_cube3d_qkv{'_u' if use_unrolled else ''}"
            f"_t{_NUM_DEVICES * ts}_q{q_w}_kv{kv_w}_br{br}"
        ),
    )(x)
