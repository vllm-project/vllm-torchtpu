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
"""0-ULP bit-exact 8-in-16 Half-Cube (2x2x1 intra-host) streaming All-Gather.

Designed for R=2 replica-local prefill MoE (`ERGO_R2_HALFCUBE_PREFILL_EP8=1`)
on a 16-core TPU7x 2x2x2 topology (`order` partitioned by physical Z-plane
into half-cubes `{0..7}` and `{8..15}`).

Properties:
- Input per device: `local_x` of shape `(chunk_rows, hidden)` in HBM
  (`uint8`, `float8_e4m3fn`, `bfloat16`, or `int32` colpacked).
- Output per device: `(8 * chunk_rows, hidden)` in HBM, where row block `k`
  (`0..7`) holds the shard from the mesh device in the same physical half-cube
  whose EP rank satisfies `rank % 8 == k`.
- 4-slot overlapped 2D-plane (X, Y) + direct intra-chip partner HBM D2D write:
  ZERO Z-axis RDMA, ZERO partner VMEM receive buffer (`8.00 MiB` VMEM at
  `block_rows=64`, `8192 B/row`), `collective_id=12`, `vmem_limit_bytes=32MiB`.
- Supports arbitrary chip-paired `mesh_to_phys_chip` permutations while keeping
  every remote DMA strictly 1-hop over intra-plane physical X/Y ICI.
"""

from __future__ import annotations

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    _lookup_int,
    normalize_mesh_to_phys_chip,
)

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_HALF_CHIPS = 4
_HALF_CORES = 8
_AG_SLOTS = 4
_LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
# TPU7x native 1-byte (uint8 / FP8) HBM layout is row-packed T(32, 128)(4, 1).
# Under `memory_space=pltpu.HBM`, sub-32-row uint8 slices (e.g. block_rows=16
# at T=1024 -> ts=64) silently corrupt uint8 HBM DMAs and leak 0x7F FP8 NaNs on
# live 16-core TPU7x silicon, whereas block_rows % 32 == 0 (br=32, 64) achieves
# 0-bit-error parity across fused-dequant and raw uint8 AG. Always enforce
# 32-row alignment for 1-byte HBM operands.
_U8_ROW_ALIGN = 32
_VMEM_LIMIT_BYTES = 32 << 20
_VMEM_BUDGET_BYTES = 24 << 20
_COLLECTIVE_ID_AG_8IN16 = 12


def build_halfcube_plane_tables(
    order: tuple[int, ...] | None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], tuple[int, ...]],
]:
    """Validate physical Z-plane partitioning into `{0..7}` and `{8..15}`.

    Returns:
      `(m2p, p2m, phys_to_mesh_dev, phys_to_half_slot, (hc0_mesh_by_slot, hc1_mesh_by_slot))`
      where:
      - `m2p[mesh_chip] = phys_chip` (`0..7`)
      - `p2m[phys_chip] = mesh_chip` (`0..7`)
      - `phys_to_mesh_dev[pchip * 2 + bit] = mesh_device_id` (`0..15`)
      - `phys_to_half_slot[pchip * 2 + bit] = order[mesh_dev] % 8` (`0..7`)
      - `hc0_mesh_by_slot[k]` = mesh device id for EP rank `k` (`0..7`)
      - `hc1_mesh_by_slot[k]` = mesh device id for EP rank `8 + k` (`0..7`)
    """
    eff_order = (
        tuple(range(_NUM_DEVICES))
        if order is None
        else tuple(int(r) for r in order)
    )
    if len(eff_order) != _NUM_DEVICES or sorted(eff_order) != list(
        range(_NUM_DEVICES)
    ):
        raise ValueError(
            f"order must be a permutation of 0..15; got {eff_order}"
        )

    norm_m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    m2p = tuple(range(_NUM_CHIPS)) if norm_m2p is None else norm_m2p
    p2m = [0] * _NUM_CHIPS
    for mc, pc in enumerate(m2p):
        p2m[pc] = mc
    p2m_t = tuple(p2m)

    z0_ranks = {
        eff_order[p2m[pc] * 2 + b] for pc in range(4) for b in range(2)
    }
    z1_ranks = {
        eff_order[p2m[pc] * 2 + b] for pc in range(4, 8) for b in range(2)
    }
    if {frozenset(z0_ranks), frozenset(z1_ranks)} != {
        frozenset(range(8)),
        frozenset(range(8, 16)),
    }:
        raise ValueError(
            "Physical Z-planes (pchip 0..3 vs 4..7) do not partition EP ranks "
            f"into {{0..7}} and {{8..15}}: z0={sorted(z0_ranks)}, "
            f"z1={sorted(z1_ranks)}"
        )

    phys_to_mesh_dev = tuple(
        p2m[pid // 2] * 2 + (pid & 1) for pid in range(_NUM_DEVICES)
    )
    phys_to_half_slot = tuple(
        int(eff_order[phys_to_mesh_dev[pid]]) % _HALF_CORES
        for pid in range(_NUM_DEVICES)
    )

    rank_to_mesh = [0] * _NUM_DEVICES
    for m, r in enumerate(eff_order):
        rank_to_mesh[r] = m
    hc0_mesh_by_slot = tuple(rank_to_mesh[k] for k in range(8))
    hc1_mesh_by_slot = tuple(rank_to_mesh[8 + k] for k in range(8))

    return (
        m2p,
        p2m_t,
        phys_to_mesh_dev,
        phys_to_half_slot,
        (hc0_mesh_by_slot, hc1_mesh_by_slot),
    )


def validate_halfcube_planes(
    order: tuple[int, ...] | None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
) -> bool:
    """Return True iff physical Z-planes cleanly partition EP ranks into 0..7 & 8..15."""
    try:
        build_halfcube_plane_tables(order, mesh_to_phys_chip)
        return True
    except ValueError:
        return False


def scratch_bytes_ag_8in16(
    hidden: int, itemsize: int, block_rows: int
) -> int:
    """Total VMEM scratch bytes for `all_gather_stream_8in16_local`."""
    return _AG_SLOTS * _HALF_CHIPS * block_rows * hidden * itemsize


def pick_block_rows_ag_8in16(
    chunk_rows: int, hidden: int, itemsize: int
) -> int | None:
    """Pick the best `block_rows` for 8-in-16 2D-plane streaming All-Gather.

    1-byte (`uint8` / FP8) operands require `block_rows >= 32` (`% 32 == 0`)
    to match TPU7x `T(32, 128)(4, 1)` HBM tiling under `memory_space=pltpu.HBM`.
    """
    row_align = _U8_ROW_ALIGN if itemsize == 1 else _SUBLANE_ALIGN
    if (
        chunk_rows < row_align
        or chunk_rows % row_align != 0
        or hidden % _LANE_ALIGN != 0
        or hidden < 2 * _LANE_ALIGN
    ):
        return None
    candidates = (64, 32) if itemsize == 1 else (64, 32, 16, 8)
    min_blocks_ladder = (_AG_SLOTS, 2, 1) if itemsize == 1 else (_AG_SLOTS, 1)
    # Prefer >=4 blocks to keep the 4-slot pipeline full (then >=2, then >=1).
    for min_blocks in min_blocks_ladder:
        for br in candidates:
            if (
                chunk_rows % br == 0
                and chunk_rows // br >= min_blocks
                and scratch_bytes_ag_8in16(hidden, itemsize, br)
                <= _VMEM_BUDGET_BYTES
            ):
                return br
    return None


def supports_ag_8in16(chunk_rows: int, hidden: int, itemsize: int) -> bool:
    """True iff `(chunk_rows, hidden, itemsize)` is supported by 8-in-16 AG."""
    return pick_block_rows_ag_8in16(chunk_rows, hidden, itemsize) is not None


def _hier_ag_8_in_16_kernel(
    x_ref,          # [ts, H] HBM
    o_ref,          # [8*ts, H] HBM
    buf,            # [SLOTS=4, 4, br, H] VMEM
    load_sem,       # DMA(SLOTS,)
    g0_send_sem,
    g0_recv_sem,    # DMA(SLOTS, 2)
    g1_send_sem,
    g1_recv_sem,    # DMA(SLOTS, 2, 2)
    store_own_sem,  # DMA(SLOTS, 4)
    p1_send_sem,    # DMA(SLOTS, 4)
    p1_recv_sem,    # DMA(SLOTS, 4)
    slot_free,      # REGULAR(SLOTS,)
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int],
    col_widths: tuple[int, int],
    m2p: tuple[int, ...],
    phys_to_mesh_dev: tuple[int, ...],
    phys_to_half_slot: tuple[int, ...],
):
    """4-slot overlapped 2D-plane (X, Y) + direct partner HBM D2D 8-in-16 AG."""
    me = lax.axis_index(axis_name)
    bit = me & 1
    partner = me ^ 1
    pchip = _lookup_int(m2p, me >> 1)  # 0..7 physical chip
    z_base = pchip & 4                 # 0 (Z=0) or 4 (Z=1)
    lc = pchip & 3                     # 0..3 local chip in 2x2x1 plane
    nbrs = (
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 1)) << 1) | bit),
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 2)) << 1) | bit),
    )
    logical = pl.DeviceIdType.LOGICAL

    def out_rows_for(c_local: int, b, blk):
        pid = ((z_base + c_local) << 1) + b
        dst_blk = _lookup_int(phys_to_half_slot, pid)
        return pl.ds(dst_blk * chunk_rows + blk * block_rows, block_rows)

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def load(blk, sl):
        return pltpu.make_async_copy(
            x_ref.at[pl.ds(blk * block_rows, block_rows), :],
            buf.at[sl, lc],
            load_sem.at[sl],
        )

    def g0_send(sl, h: int):
        return pltpu.make_async_remote_copy(
            src_ref=strip(buf.at[sl, lc], h),
            dst_ref=strip(buf.at[sl, lc], h),
            send_sem=g0_send_sem.at[sl, h],
            recv_sem=g0_recv_sem.at[sl, h],
            device_id=nbrs[h],
            device_id_type=logical,
        )

    def g1_send(sl, h: int):
        other = 1 - h
        c0 = lc
        c1 = lc ^ (1 << h)
        cp0 = pltpu.make_async_remote_copy(
            src_ref=strip(buf.at[sl, c0], h),
            dst_ref=strip(buf.at[sl, c0], h),
            send_sem=g1_send_sem.at[sl, h, 0],
            recv_sem=g1_recv_sem.at[sl, h, 0],
            device_id=nbrs[other],
            device_id_type=logical,
        )
        cp1 = pltpu.make_async_remote_copy(
            src_ref=strip(buf.at[sl, c1], h),
            dst_ref=strip(buf.at[sl, c1], h),
            send_sem=g1_send_sem.at[sl, h, 1],
            recv_sem=g1_recv_sem.at[sl, h, 1],
            device_id=nbrs[other],
            device_id_type=logical,
        )
        return cp0, cp1

    def store_own(blk, sl, c: int):
        return pltpu.make_async_copy(
            buf.at[sl, c],
            o_ref.at[out_rows_for(c, bit, blk), :],
            store_own_sem.at[sl, c],
        )

    def store_partner_hbm(blk, sl, c: int):
        return pltpu.make_async_remote_copy(
            src_ref=buf.at[sl, c],
            dst_ref=o_ref.at[out_rows_for(c, bit, blk), :],
            send_sem=p1_send_sem.at[sl, c],
            recv_sem=p1_recv_sem.at[sl, c],
            device_id=partner,
            device_id_type=logical,
        )

    def wait_recv(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait()

    # Plane-local custom entry barrier (partner + X/Y neighbors ONLY -> 0 Z-RDMA).
    bsem = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(bsem, 1, device_id=partner, device_id_type=logical)
    pl.semaphore_signal(bsem, 1, device_id=nbrs[0], device_id_type=logical)
    pl.semaphore_signal(bsem, 1, device_id=nbrs[1], device_id_type=logical)
    pl.semaphore_wait(bsem, 3)

    def _step(step, _):
        @pl.when((step >= _AG_SLOTS) & (step - _AG_SLOTS < num_blocks))
        def _retire():
            b4 = step - _AG_SLOTS
            sl4 = b4 % _AG_SLOTS
            for c in range(_HALF_CHIPS):
                store_own(b4, sl4, c).wait()
                store_partner_hbm(b4, sl4, c).wait_send()
                wait_recv(buf.at[sl4, c], p1_recv_sem.at[sl4, c])
            for h in range(2):
                g0_send(sl4, h).wait_send()
                cp0, cp1 = g1_send(sl4, h)
                cp0.wait_send()
                cp1.wait_send()
            for h in range(2):
                pl.semaphore_signal(
                    slot_free.at[sl4],
                    1,
                    device_id=nbrs[h],
                    device_id_type=logical,
                )
            pl.semaphore_wait(slot_free.at[sl4], 2)

        @pl.when(step < num_blocks)
        def _s0():
            load(step, step % _AG_SLOTS).start()

        @pl.when((step >= 1) & (step - 1 < num_blocks))
        def _s1():
            b1 = step - 1
            sl1 = b1 % _AG_SLOTS
            load(b1, sl1).wait()
            for h in range(2):
                g0_send(sl1, h).start()

        @pl.when((step >= 2) & (step - 2 < num_blocks))
        def _s2():
            b2 = step - 2
            sl2 = b2 % _AG_SLOTS
            for h in range(2):
                wait_recv(
                    strip(buf.at[sl2, lc ^ (1 << h)], h),
                    g0_recv_sem.at[sl2, h],
                )
            for h in range(2):
                cp0, cp1 = g1_send(sl2, h)
                cp0.start()
                cp1.start()

        @pl.when((step >= 3) & (step - 3 < num_blocks))
        def _s3():
            b3 = step - 3
            sl3 = b3 % _AG_SLOTS
            for h in range(2):
                other = 1 - h
                c0 = lc ^ (1 << other)
                c1 = lc ^ 3
                wait_recv(
                    strip(buf.at[sl3, c0], h),
                    g1_recv_sem.at[sl3, h, 0],
                )
                wait_recv(
                    strip(buf.at[sl3, c1], h),
                    g1_recv_sem.at[sl3, h, 1],
                )
            for c in range(_HALF_CHIPS):
                store_own(b3, sl3, c).start()
                store_partner_hbm(b3, sl3, c).start()
        return None

    lax.fori_loop(0, num_blocks + _AG_SLOTS, _step, None)


def all_gather_stream_8in16_local(
    local_x: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """8-in-16 intra-host 2D-plane streaming All-Gather.

    Args:
      local_x: Per-device shard `[chunk_rows, hidden]` in HBM.
      axis_name: Mesh axis name (size 16).
      order: Permutation `order[mesh_dev] = ep_rank` (default `0..15`).
      mesh_to_phys_chip: Optional physical chip mapping (length 8).
      block_rows: Optional explicit tile rows (must divide `chunk_rows`).
      interpret: Optional Pallas interpret params (for CPU tests).

    Returns:
      `[8 * chunk_rows, hidden]` in HBM with chunks ordered by `ep_rank % 8`.
    """
    ts, hidden = int(local_x.shape[0]), int(local_x.shape[1])
    itemsize = int(local_x.dtype.itemsize)
    if block_rows is None:
        block_rows = pick_block_rows_ag_8in16(ts, hidden, itemsize)
        if block_rows is None:
            raise ValueError(
                f"Unsupported 8-in-16 AG shape=({ts}, {hidden}), "
                f"dtype={local_x.dtype}"
            )
    if itemsize == 1 and (
        block_rows < _U8_ROW_ALIGN or block_rows % _U8_ROW_ALIGN != 0
    ):
        raise ValueError(
            f"8-in-16 uint8 AG requires block_rows>=32 and block_rows%32==0 "
            f"(TPU7x T(32,128) HBM alignment); got ts={ts}, "
            f"block_rows={block_rows}, dtype={local_x.dtype}"
        )
    if ts % block_rows != 0 or hidden % _LANE_ALIGN != 0 or hidden < 2 * _LANE_ALIGN:
        raise ValueError(
            f"8-in-16 AG requires ts%block_rows==0 and hidden%(128)==0 >=256; "
            f"got ts={ts}, block_rows={block_rows}, hidden={hidden}"
        )
    num_blocks = ts // block_rows
    m2p, _, phys_to_mesh_dev, phys_to_half_slot, _ = (
        build_halfcube_plane_tables(order, mesh_to_phys_chip)
    )
    w0 = (hidden // 2 // _LANE_ALIGN) * _LANE_ALIGN
    w1 = hidden - w0
    scratch = [
        pltpu.VMEM((_AG_SLOTS, _HALF_CHIPS, block_rows, hidden), local_x.dtype),
        pltpu.SemaphoreType.DMA((_AG_SLOTS,)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, 2, 2)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, 2, 2)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.DMA((_AG_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.REGULAR((_AG_SLOTS,)),
    ]
    return pl.pallas_call(
        functools.partial(
            _hier_ag_8_in_16_kernel,
            axis_name=axis_name,
            chunk_rows=ts,
            block_rows=block_rows,
            num_blocks=num_blocks,
            col_starts=(0, w0),
            col_widths=(w0, w1),
            m2p=m2p,
            phys_to_mesh_dev=phys_to_mesh_dev,
            phys_to_half_slot=phys_to_half_slot,
        ),
        out_shape=jax.ShapeDtypeStruct(
            (_HALF_CORES * ts, hidden), local_x.dtype
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=scratch,
        grid=(1,),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID_AG_8IN16,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        name=f"hier_ag_8in16_{local_x.dtype.name}_r{block_rows}",
        interpret=interpret,
    )(local_x)


def colpack_u8_to_i32(x_u8: jax.Array) -> jax.Array:
    """Pack `u8[ts, H]` -> little-endian `i32[ts, H//4]`."""
    ts, hidden = int(x_u8.shape[0]), int(x_u8.shape[1])
    if x_u8.dtype != jnp.uint8 or hidden % 4 != 0:
        raise ValueError(
            f"Expected uint8 [ts, H] with H%4==0; got {x_u8.shape} {x_u8.dtype}"
        )
    return lax.bitcast_convert_type(x_u8.reshape(ts, hidden // 4, 4), jnp.int32)


def all_gather_stream_8in16_u8_colpacked_local(
    local_u8: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Zero-copy colpacked `u8[ts, H] -> int32[8*ts, H//4]` 8-in-16 All-Gather.

    Bitcasts 4 consecutive `uint8` columns into 1 `int32` lane so 1-byte FP8
    activations stream at full 32-bit DMA efficiency, matching
    `ErgoSPHierAllGather.make_u8_colpacked_local_fn` (which unpacks on consumer).
    """
    x_i32 = colpack_u8_to_i32(local_u8)
    return all_gather_stream_8in16_local(
        x_i32,
        axis_name=axis_name,
        order=order,
        mesh_to_phys_chip=mesh_to_phys_chip,
        block_rows=block_rows,
        interpret=interpret,
    )


_DQ_SLOTS = 3
_DQ_SUB_TILE = 16
_V3_DQ_U8_SLOTS = 4
_V3_DQ_P1_SLOTS = 2
_V3_DQ_OUT_PP = 2


def scratch_bytes_ag_dequant_8in16(hidden: int, block_rows: int) -> int:
    """Total VMEM scratch bytes for `all_gather_stream_8in16_dequant_local` (V3)."""
    buf_h = _V3_DQ_U8_SLOTS * _HALF_CHIPS * block_rows * hidden * 1
    buf_p_h = _V3_DQ_P1_SLOTS * _HALF_CHIPS * block_rows * hidden * 1
    buf_u8_out = _V3_DQ_OUT_PP * block_rows * hidden * 1
    buf_bf16_out = _V3_DQ_OUT_PP * block_rows * hidden * 2
    s_bufs = 2 * _HALF_CHIPS * block_rows * _LANE_ALIGN * 4
    return buf_h + buf_p_h + buf_u8_out + buf_bf16_out + s_bufs


def pick_block_rows_ag_dequant_8in16(
    chunk_rows: int,
    hidden: int,
) -> int | None:
    """Pick the largest stride-safe `block_rows >= 32` (`% 32 == 0`) for 8-in-16 fused-dequant AG.

    Enforces TPU7x native `uint8` `T(32, 128)(4, 1)` 32-row HBM tile alignment
    so `T=1024` (`chunk_rows=64`) selects `block_rows=32` (`num_blocks=2`,
    0-bit-error) instead of sub-tile `block_rows=16`.
    """
    if (
        chunk_rows < _U8_ROW_ALIGN
        or chunk_rows % _U8_ROW_ALIGN != 0
        or hidden % _LANE_ALIGN != 0
        or hidden < 2 * _LANE_ALIGN
    ):
        return None
    for min_blocks in (_DQ_SLOTS, 2, 1):
        for br in (64, 32):
            if (
                chunk_rows % br == 0
                and min_blocks <= chunk_rows // br <= _LANE_ALIGN
                and scratch_bytes_ag_dequant_8in16(hidden, br)
                <= _VMEM_BUDGET_BYTES
            ):
                return br
    return None


def supports_ag_dequant_8in16(
    chunk_rows: int,
    hidden: int,
    *,
    block_rows: int | None = None,
) -> bool:
    """Whether `(chunk_rows, hidden)` fits fused-dequant 8-in-16 2D-plane AG."""
    if (
        chunk_rows < _U8_ROW_ALIGN
        or chunk_rows % _U8_ROW_ALIGN != 0
        or hidden % _LANE_ALIGN != 0
        or hidden < 2 * _LANE_ALIGN
    ):
        return False
    if block_rows is None:
        return pick_block_rows_ag_dequant_8in16(chunk_rows, hidden) is not None
    if block_rows < _U8_ROW_ALIGN or block_rows % _U8_ROW_ALIGN != 0:
        return False
    if chunk_rows % block_rows != 0 or chunk_rows // block_rows > _LANE_ALIGN:
        return False
    return scratch_bytes_ag_dequant_8in16(hidden, block_rows) <= _VMEM_BUDGET_BYTES


def _rot_chip_2d(h: int, c: int) -> int:
    """Compile-time rotated 2x2 plane chip index for axis ``h`` (0..3).

    - ``h = 0`` (hop 0 along X/b0, hop 1 along Y/b1): ``b1*2 + b0 = c``
      so chips sharing ``b1`` form a contiguous 2-chip slice for ``g1``.
    - ``h = 1`` (hop 0 along Y/b1, hop 1 along X/b0): ``b0*2 + b1``
      so chips sharing ``b0`` form a contiguous 2-chip slice for ``g1``.
    """
    b0 = c & 1
    b1 = (c >> 1) & 1
    return (b1 << 1) | b0 if h == 0 else (b0 << 1) | b1


def _col_chunks_v3(width: int, *, max_w: int = 256) -> tuple[tuple[int, int], ...]:
    """Greedy zero-spill 128-aligned chunking (max 256 for sub_tile=32, 512 for sub_tile=16)."""
    chunks: list[tuple[int, int]] = []
    c0 = 0
    while c0 < width:
        rem = width - c0
        if max_w >= 512 and rem >= 512:
            w = 512
        elif max_w >= 256 and rem >= 256:
            w = 256
        else:
            w = 128
        chunks.append((c0, w))
        c0 += w
    return tuple(chunks)


def _hier_ag_8_in_16_dequant_v3_kernel(
    x_ref,             # [ts, H] uint8 HBM
    s_in_ref,          # [br, 128] f32 VMEM
    o_u8_ref,          # [8*ts, H] uint8 HBM
    o_bf16_ref,        # [8*ts, H] bf16 HBM
    buf_h0,            # [4, 4, br, w0] uint8 VMEM
    buf_h1,            # [4, 4, br, w1] uint8 VMEM
    buf_p_h0,          # [2, 4, br, w0] uint8 VMEM
    buf_p_h1,          # [2, 4, br, w1] uint8 VMEM
    buf_u8_out,        # [2, br, H] uint8 VMEM
    buf_bf16_out,      # [2, br, H] bf16 VMEM
    s_buf_own,         # [4, br, 128] f32 VMEM
    s_buf_partner,     # [4, br, 128] f32 VMEM
    load_sem,          # DMA(4, 2)
    g0_send_sem,       # DMA(4, 2)
    g0_recv_sem,       # DMA(4, 2)
    g1_send_sem,       # DMA(4, 2)
    g1_recv_sem,       # DMA(4, 2)
    sg0_send_sem,      # DMA
    sg0_recv_sem,      # DMA
    sg1_send_sem,      # DMA
    sg1_recv_sem,      # DMA
    sp1_send_sem,      # DMA
    sp1_recv_sem,      # DMA
    p1_u8_send_sem,    # DMA(2, 2)
    p1_u8_recv_sem,    # DMA(2, 2)
    store_u8_sem,      # DMA(2,)
    store_bf16_sem,    # DMA(2,)
    buf_slot_free,     # REGULAR(4,)
    p1_slot_free,      # REGULAR(2,)
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int],
    col_widths: tuple[int, int],
    m2p: tuple[int, ...],
    phys_to_mesh_dev: tuple[int, ...],
    phys_to_half_slot: tuple[int, ...],
):
    """Partner-BF16-free coalesced-ICI V3 8-in-16 2D-plane fused-dequant AG.

    1. Deletes V1/V2's 104.86 MB intra-chip ``p1_send_bf16`` remote HBM writes:
       only ``u8`` (52.43 MB) + one-shot ``s_buf`` (128 KiB) cross the
       intra-chip partner link (3.0x less partner traffic: 350 -> 116 us).
    2. 2D per-axis rotated-chip buffers ``buf_h[0..1]`` + ``buf_p_h[0..1]``
       coalesce ``g1`` (4->2), ``sg1`` (2->1), and ``p1_u8`` (4->2) into
       single multi-chip contiguous DMAs while keeping ZERO Z-axis RDMA.
    3. Local VMEM dequant of both own 4 chips and partner 4 chips via a 2-chip
       ping-pong ``(buf_u8_out, buf_bf16_out)`` cuts VMEM from 20.97 -> 15.25 MiB
       at ``br=64, H=8192`` with 100% contiguous local HBM writes, zero inner
       ``scf.for``, ``maxV <= 16.0V, gt32 = 0``, and 0-ULP parity.
    """
    assert num_blocks <= _LANE_ALIGN, f"num_blocks={num_blocks} > {_LANE_ALIGN}"
    sub_tile = 32 if (block_rows % 32 == 0) else _DQ_SUB_TILE
    r = pl.program_id(0)
    me = lax.axis_index(axis_name)
    bit = me & 1
    partner_bit = 1 - bit
    partner = me ^ 1
    pchip = _lookup_int(m2p, me >> 1)  # 0..7 physical chip
    z_base = pchip & 4                 # 0 (Z=0) or 4 (Z=1)
    lc = pchip & 3                     # 0..3 local chip in 2x2x1 plane
    b0 = lc & 1
    b1 = (lc >> 1) & 1
    nbrs = (
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 1)) << 1) | bit),
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 2)) << 1) | bit),
    )
    logical = pl.DeviceIdType.LOGICAL

    buf_h = (buf_h0, buf_h1)
    buf_p_h = (buf_p_h0, buf_p_h1)
    max_col_w = 256 if sub_tile >= 32 else 512
    col_chunks_per_h = (
        _col_chunks_v3(col_widths[0], max_w=max_col_w),
        _col_chunks_v3(col_widths[1], max_w=max_col_w),
    )

    # Dynamic rotated-chip indices for own chip on each 2D axis h in (0, 1).
    own_rot = (b1 * 2 + b0, b0 * 2 + b1)
    g0_recv_rot = (own_rot[0] ^ 1, own_rot[1] ^ 1)
    g1_send_base = (b1 * 2, b0 * 2)
    g1_recv_base = ((1 - b1) * 2, (1 - b0) * 2)

    def out_rows_for(c_local: int, b, blk):
        pid = ((z_base + c_local) << 1) + b
        dst_blk = _lookup_int(phys_to_half_slot, pid)
        return pl.ds(dst_blk * chunk_rows + blk * block_rows, block_rows)

    def load_h(blk, u8_sl, h: int):
        return pltpu.make_async_copy(
            x_ref.at[
                pl.ds(blk * block_rows, block_rows),
                pl.ds(col_starts[h], col_widths[h]),
            ],
            buf_h[h].at[u8_sl, own_rot[h]],
            load_sem.at[u8_sl, h],
        )

    def g0_send(u8_sl, h: int):
        s = buf_h[h].at[u8_sl, own_rot[h]]
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=g0_send_sem.at[u8_sl, h],
            recv_sem=g0_recv_sem.at[u8_sl, h],
            device_id=nbrs[h],
            device_id_type=logical,
        )

    def g1_send(u8_sl, h: int):
        s = buf_h[h].at[u8_sl, pl.ds(g1_send_base[h], 2)]
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=g1_send_sem.at[u8_sl, h],
            recv_sem=g1_recv_sem.at[u8_sl, h],
            device_id=nbrs[1 - h],
            device_id_type=logical,
        )

    def p1_send_u8(u8_sl, p1_sl, h: int):
        return pltpu.make_async_remote_copy(
            src_ref=buf_h[h].at[u8_sl],
            dst_ref=buf_p_h[h].at[p1_sl],
            send_sem=p1_u8_send_sem.at[p1_sl, h],
            recv_sem=p1_u8_recv_sem.at[p1_sl, h],
            device_id=partner,
            device_id_type=logical,
        )

    def sg0_send():
        s = s_buf_own.at[lc]
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=sg0_send_sem,
            recv_sem=sg0_recv_sem,
            device_id=nbrs[0],
            device_id_type=logical,
        )

    def sg1_send():
        s = s_buf_own.at[pl.ds(b1 * 2, 2)]
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=sg1_send_sem,
            recv_sem=sg1_recv_sem,
            device_id=nbrs[1],
            device_id_type=logical,
        )

    def sp1_send():
        return pltpu.make_async_remote_copy(
            src_ref=s_buf_own,
            dst_ref=s_buf_partner,
            send_sem=sp1_send_sem,
            recv_sem=sp1_recv_sem,
            device_id=partner,
            device_id_type=logical,
        )

    def store_u8(pp: int, c: int, which_bit, blk):
        return pltpu.make_async_copy(
            buf_u8_out.at[pp],
            o_u8_ref.at[out_rows_for(c, which_bit, blk), :],
            store_u8_sem.at[pp],
        )

    def store_bf16(pp: int, c: int, which_bit, blk):
        return pltpu.make_async_copy(
            buf_bf16_out.at[pp],
            o_bf16_ref.at[out_rows_for(c, which_bit, blk), :],
            store_bf16_sem.at[pp],
        )

    def wait_recv(ref, sem):
        pltpu.make_async_copy(ref, ref, sem).wait()

    def dequant_and_store_4_chips(
        blk,
        which_bit,
        src_h_slots,
        s_buf_ref,
        *,
        prev_blk,
        prev_bit,
        has_prev_cond,
    ):
        iota = lax.broadcasted_iota(jnp.int32, (sub_tile, _LANE_ALIGN), 1)
        mask = iota == jnp.int32(blk)
        for c in range(_HALF_CHIPS):
            pp = c % _V3_DQ_OUT_PP
            if c >= _V3_DQ_OUT_PP:
                store_u8(pp, c - _V3_DQ_OUT_PP, which_bit, blk).wait()
                store_bf16(pp, c - _V3_DQ_OUT_PP, which_bit, blk).wait()
            elif has_prev_cond is True:
                store_u8(
                    pp, _HALF_CHIPS - _V3_DQ_OUT_PP + c, prev_bit, prev_blk
                ).wait()
                store_bf16(
                    pp, _HALF_CHIPS - _V3_DQ_OUT_PP + c, prev_bit, prev_blk
                ).wait()
            elif has_prev_cond is not False:
                @pl.when(has_prev_cond)
                def _wait_prev(
                    _pp=pp, _pc=_HALF_CHIPS - _V3_DQ_OUT_PP + c
                ):
                    store_u8(_pp, _pc, prev_bit, prev_blk).wait()
                    store_bf16(_pp, _pc, prev_bit, prev_blk).wait()

            s_chip = s_buf_ref.at[c]
            for i in range(block_rows // sub_tile):
                sr = pl.ds(i * sub_tile, sub_tile)
                scale_row = jnp.sum(
                    jnp.where(mask, s_chip[sr, :], jnp.float32(0.0)),
                    axis=-1,
                    keepdims=True,
                )
                for h in range(2):
                    rc = _rot_chip_2d(h, c)
                    src_strip = src_h_slots[h].at[rc]
                    c_base = col_starts[h]
                    for c0, w in col_chunks_per_h[h]:
                        u8_v = src_strip[sr, pl.ds(c0, w)]
                        dst_sc = pl.ds(c_base + c0, w)
                        buf_u8_out[pp, sr, dst_sc] = u8_v
                        q_fp8 = lax.bitcast_convert_type(
                            u8_v, jnp.float8_e4m3fn
                        )
                        buf_bf16_out[pp, sr, dst_sc] = (
                            q_fp8.astype(jnp.float32) * scale_row
                        ).astype(jnp.bfloat16)

            store_u8(pp, c, which_bit, blk).start()
            store_bf16(pp, c, which_bit, blk).start()

    def issue_sg0():
        s_buf_own[lc, :, :] = s_in_ref[:, :]
        sg0_send().start()

    def finish_sg0_issue_sg1():
        wait_recv(s_buf_own.at[lc ^ 1], sg0_recv_sem)
        sg1_send().start()

    def finish_sg1_issue_sp1():
        wait_recv(s_buf_own.at[pl.ds((1 - b1) * 2, 2)], sg1_recv_sem)
        sp1_send().start()

    def drain_sg_sends():
        sg0_send().wait_send()
        sg1_send().wait_send()
        sp1_send().wait_send()

    # Prologue at r == 0: plane-local barrier (0 Z-RDMA) + scale hop 0 + load(0).
    @pl.when(r == 0)
    def _entry_and_sg0():
        bsem = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(bsem, 1, device_id=partner, device_id_type=logical)
        pl.semaphore_signal(bsem, 1, device_id=nbrs[0], device_id_type=logical)
        pl.semaphore_signal(bsem, 1, device_id=nbrs[1], device_id_type=logical)
        pl.semaphore_wait(bsem, 3)
        issue_sg0()
        for h in range(2):
            load_h(0, 0, h).start()

    # Stage 0a: drain outgoing ICI + partner u8 sends of b3 = r - 3 and release
    # buf_h[b3 % 4] BEFORE launching Stage 1..3 HBM/ICI ops.
    @pl.when(r >= 3)
    def _drain_outgoing():
        b3 = r - 3
        u8_sl = b3 % _V3_DQ_U8_SLOTS
        p1_sl = b3 % _V3_DQ_P1_SLOTS
        for h in range(2):
            g0_send(u8_sl, h).wait_send()
            g1_send(u8_sl, h).wait_send()
            p1_send_u8(u8_sl, p1_sl, h).wait_send()

        @pl.when(b3 + _V3_DQ_U8_SLOTS < num_blocks)
        def _sig_buf():
            for h in range(2):
                pl.semaphore_signal(
                    buf_slot_free.at[u8_sl],
                    1,
                    device_id=nbrs[h],
                    device_id_type=logical,
                )

    # Stage 1: async HBM prefetch for blk = r + 1 into freshly freed u8 slot.
    @pl.when(r + 1 < num_blocks)
    def _prefetch_load():
        b_next = r + 1
        u8_sl = b_next % _V3_DQ_U8_SLOTS
        for h in range(2):
            load_h(b_next, u8_sl, h).start()

    # Stage 2: wait HBM load(r) + remote slot credit, launch ICI hop 0.
    @pl.when(r < num_blocks)
    def _g0():
        u8_sl = r % _V3_DQ_U8_SLOTS
        for h in range(2):
            load_h(r, u8_sl, h).wait()

        @pl.when(r >= _V3_DQ_U8_SLOTS)
        def _wait_buf():
            pl.semaphore_wait(buf_slot_free.at[u8_sl], 2)

        for h in range(2):
            g0_send(u8_sl, h).start()

    @pl.when(r == 1)
    def _sg1():
        finish_sg0_issue_sg1()

    # Stage 3: wait ICI hop 0 -> coalesced 2-chip hop 1 for blk = r - 1.
    @pl.when((r >= 1) & (r - 1 < num_blocks))
    def _g1():
        u8_sl = (r - 1) % _V3_DQ_U8_SLOTS
        for h in range(2):
            wait_recv(
                buf_h[h].at[u8_sl, g0_recv_rot[h]],
                g0_recv_sem.at[u8_sl, h],
            )
        for h in range(2):
            g1_send(u8_sl, h).start()

    @pl.when(r == 2)
    def _sg_sp1():
        finish_sg1_issue_sp1()

    # Stage 4a: wait partner u8 recv for b3 = r - 3, dequant + local-HBM store
    # partner's 4 chips, and release partner slot credit (overlapped with ICI!).
    @pl.when(r >= 3)
    def _partner_dequant():
        b3 = r - 3
        p1_sl = b3 % _V3_DQ_P1_SLOTS

        @pl.when(r == 3)
        def _wait_sp1():
            wait_recv(s_buf_partner, sp1_recv_sem)

        for h in range(2):
            wait_recv(buf_p_h[h].at[p1_sl], p1_u8_recv_sem.at[p1_sl, h])

        dequant_and_store_4_chips(
            b3,
            partner_bit,
            (buf_p_h0.at[p1_sl], buf_p_h1.at[p1_sl]),
            s_buf_partner,
            prev_blk=b3,
            prev_bit=bit,
            has_prev_cond=True,
        )

        @pl.when(b3 + _V3_DQ_P1_SLOTS < num_blocks)
        def _sig_p1():
            pl.semaphore_signal(
                p1_slot_free.at[p1_sl],
                1,
                device_id=partner,
                device_id_type=logical,
            )

    # Stage 4b: wait ICI hop 1 for b2 = r - 2, launch coalesced 4-chip partner
    # u8 send, and dequant + local-HBM store own 4 chips (overlapped with p1_u8!).
    @pl.when((r >= 2) & (r - 2 < num_blocks))
    def _own_dequant():
        b2 = r - 2
        u8_sl = b2 % _V3_DQ_U8_SLOTS
        p1_sl = b2 % _V3_DQ_P1_SLOTS
        for h in range(2):
            wait_recv(
                buf_h[h].at[u8_sl, pl.ds(g1_recv_base[h], 2)],
                g1_recv_sem.at[u8_sl, h],
            )

        @pl.when(b2 >= _V3_DQ_P1_SLOTS)
        def _wait_p1():
            pl.semaphore_wait(p1_slot_free.at[p1_sl], 1)

        for h in range(2):
            p1_send_u8(u8_sl, p1_sl, h).start()

        dequant_and_store_4_chips(
            b2,
            bit,
            (buf_h0.at[u8_sl], buf_h1.at[u8_sl]),
            s_buf_own,
            prev_blk=b2 - 1,
            prev_bit=partner_bit,
            has_prev_cond=(r >= 3),
        )

    # Final epilogue at r == num_blocks + 2: drain last 2 ping-pong stores & scales.
    @pl.when(r == num_blocks + 2)
    def _epilogue():
        b_last = num_blocks - 1
        for k in range(_V3_DQ_OUT_PP):
            c_last = _HALF_CHIPS - _V3_DQ_OUT_PP + k
            store_u8(k, c_last, partner_bit, b_last).wait()
            store_bf16(k, c_last, partner_bit, b_last).wait()
        drain_sg_sends()


def all_gather_stream_8in16_dequant_local(
    local_x_u8: jax.Array,
    local_scale_f32: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """0-ULP bit-exact dual-output (u8, bf16) 8-in-16 2D-plane streaming AG (V3).

    Fuses FP8->BF16 dequantization directly inside the zero-Z-RDMA intra-host
    `2x2x1` All-Gather pipeline, producing both `(o_u8, o_bf16)` of shape
    `(8 * chunk_rows, hidden)` ordered by `ep_rank % 8` with zero extra HBM
    reads of `o_u8` and 0-ULP equivalence to
    `dequantize_fp8_activations(all_gather_8in16(local_x_u8), all_gather_8in16(scale))`.
    """
    ts, hidden = int(local_x_u8.shape[0]), int(local_x_u8.shape[1])
    if local_x_u8.dtype != jnp.uint8:
        raise ValueError(
            f"all_gather_stream_8in16_dequant_local expects uint8, got {local_x_u8.dtype}"
        )
    if block_rows is None:
        block_rows = pick_block_rows_ag_dequant_8in16(ts, hidden)
        if block_rows is None:
            raise ValueError(
                f"Unsupported 8-in-16 fused-dequant AG shape=({ts}, {hidden})"
            )
    elif not supports_ag_dequant_8in16(ts, hidden, block_rows=block_rows):
        raise ValueError(
            f"Unsupported 8-in-16 fused-dequant AG shape=({ts}, {hidden}) "
            f"with block_rows={block_rows}"
        )
    num_blocks = ts // block_rows
    m2p, _, phys_to_mesh_dev, phys_to_half_slot, _ = (
        build_halfcube_plane_tables(order, mesh_to_phys_chip)
    )
    w0 = (hidden // 2 // _LANE_ALIGN) * _LANE_ALIGN
    w1 = hidden - w0
    s_1d = local_scale_f32.astype(jnp.float32).reshape(ts)
    s_mat = s_1d.reshape(num_blocks, block_rows).T
    s_in = jnp.pad(s_mat, ((0, 0), (0, _LANE_ALIGN - num_blocks)))

    interp = (
        pltpu.InterpretParams(detect_races=True)
        if interpret is True
        else (interpret if interpret else None)
    )

    scratch = [
        pltpu.VMEM(
            (_V3_DQ_U8_SLOTS, _HALF_CHIPS, block_rows, w0), jnp.uint8
        ),
        pltpu.VMEM(
            (_V3_DQ_U8_SLOTS, _HALF_CHIPS, block_rows, w1), jnp.uint8
        ),
        pltpu.VMEM(
            (_V3_DQ_P1_SLOTS, _HALF_CHIPS, block_rows, w0), jnp.uint8
        ),
        pltpu.VMEM(
            (_V3_DQ_P1_SLOTS, _HALF_CHIPS, block_rows, w1), jnp.uint8
        ),
        pltpu.VMEM((_V3_DQ_OUT_PP, block_rows, hidden), jnp.uint8),
        pltpu.VMEM((_V3_DQ_OUT_PP, block_rows, hidden), jnp.bfloat16),
        pltpu.VMEM((_HALF_CHIPS, block_rows, _LANE_ALIGN), jnp.float32),
        pltpu.VMEM((_HALF_CHIPS, block_rows, _LANE_ALIGN), jnp.float32),
        pltpu.SemaphoreType.DMA((_V3_DQ_U8_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_U8_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_U8_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_U8_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_U8_SLOTS, 2)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA((_V3_DQ_P1_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_P1_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_V3_DQ_OUT_PP,)),
        pltpu.SemaphoreType.DMA((_V3_DQ_OUT_PP,)),
        pltpu.SemaphoreType.REGULAR((_V3_DQ_U8_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_V3_DQ_P1_SLOTS,)),
    ]
    return pl.pallas_call(
        functools.partial(
            _hier_ag_8_in_16_dequant_v3_kernel,
            axis_name=axis_name,
            chunk_rows=ts,
            block_rows=block_rows,
            num_blocks=num_blocks,
            col_starts=(0, w0),
            col_widths=(w0, w1),
            m2p=m2p,
            phys_to_mesh_dev=phys_to_mesh_dev,
            phys_to_half_slot=phys_to_half_slot,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((_HALF_CORES * ts, hidden), jnp.uint8),
            jax.ShapeDtypeStruct((_HALF_CORES * ts, hidden), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=scratch,
            grid=(num_blocks + 3,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            collective_id=_COLLECTIVE_ID_AG_8IN16,
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        name=f"hier_ag_8in16_v3_u8_dequant_r{block_rows}",
        interpret=interp,
    )(local_x_u8, s_in)


def all_gather_halfcube_meta_local(
    local_meta: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
) -> jax.Array:
    """Sub-group `lax.all_gather` over each 8-rank physical half-cube (0 Z-ICI).

    Output block `k` (`0..7`) holds the shard from the mesh device in the same
    half-cube with `order[m] % 8 == k`, matching `all_gather_stream_8in16_local`.
    Uses explicit sorted `axis_index_groups` + post-gather permutation if the
    XLA backend emits replica-group outputs in ascending mesh order, ensuring
    exact slot order regardless of `order` or `mesh_to_phys_chip`.
    """
    _, _, _, _, (hc0_by_slot, hc1_by_slot) = build_halfcube_plane_tables(
        order, mesh_to_phys_chip
    )
    # Sort each group in ascending mesh id (XLA all-gather with replica_groups
    # preserves group order, and sorting + static gather guarantees exact
    # rank%8 order on BOTH TPU XLA and CPU XLA).
    hc0_sorted = sorted(hc0_by_slot)
    hc1_sorted = sorted(hc1_by_slot)
    gathered = lax.all_gather(
        local_meta,
        axis_name,
        axis=0,
        axis_index_groups=[hc0_sorted, hc1_sorted],
        tiled=False,
    )
    # `gathered` has shape (8, ts, ...). Map sorted position -> rank%8 slot.
    perm0 = jnp.asarray([hc0_sorted.index(m) for m in hc0_by_slot], dtype=jnp.int32)
    perm1 = jnp.asarray([hc1_sorted.index(m) for m in hc1_by_slot], dtype=jnp.int32)
    hc0_set = set(hc0_sorted)
    me = lax.axis_index(axis_name)
    in_hc0 = jnp.bool_(False)
    for m in hc0_set:
        in_hc0 = in_hc0 | (me == m)
    perm = jnp.where(in_hc0, perm0, perm1)
    ordered = jnp.take(gathered, perm, axis=0)
    return ordered.reshape((-1,) + tuple(local_meta.shape[1:]))
