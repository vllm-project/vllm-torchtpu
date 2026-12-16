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
"""8-in-16 Half-Cube (2x2x1 intra-host) 2D-plane streaming Reduce-Scatter V2.

Dual of `kernel_ag_stream_8in16.py` for R=2 replica-local prefill MoE
(`ERGO_R2_HALFCUBE_PREFILL_EP8=1`):
- Input per device: `local_x` of shape `(8 * chunk_rows, hidden)` in HBM
  (`bfloat16`), where row block `k` (`0..7`) holds the partial contribution for
  the mesh device in the same physical half-cube whose `ep_rank % 8 == k`.
- Output per device: `(chunk_rows, hidden)` in HBM (`bfloat16`), equal to the
  sum over all 8 devices in the same physical Z-plane of their block
  `order[me] % 8`.
- Supports BOTH clip-free per-row E8M0 dynamic FP8 wire (`fp8_wire_mode=True`)
  and 0-ULP BF16 exact wire (`fp8_wire_mode=False`), with ZERO Z-axis RDMA,
  100% E2003-safe vector strides (`r_add=16`, `r_q=32`, `maxV <= 16.0V`,
  `bf16_r8=0`), `collective_id=13`, and `vmem_limit_bytes=32MiB`.
"""

from __future__ import annotations

import functools
import os

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_8in16 import (
    build_halfcube_plane_tables,
)
from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import _lookup_int

_HALF_CHIPS = 4
_HALF_CORES = 8
_RS_V3_SLOTS = 3
_LANE_ALIGN = 128
_MIN_BLOCK_ROWS = 16
_VMEM_LIMIT_BYTES = 32 << 20
_V3_VMEM_BUDGET_BYTES = 36 << 20
_V3_VMEM_LIMIT_HI_BYTES = 40 << 20
_COLLECTIVE_ID_RS_8IN16 = 13


def hierrs_8in16_v3_unrolled_tiled_enabled() -> bool:
    """Opt-in (default OFF): zero-spill column-tiled Python-unrolled
    inner compute for ``RS_8in16_V3`` (``ERGO_HIERRS_8IN16_V3_UNROLLED_TILED=1``)."""
    return os.environ.get(
        "ERGO_HIERRS_8IN16_V3_UNROLLED_TILED", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def hierrs_8in16_v3_enabled() -> bool:
    """Whether ``ERGO_HIERRS_8IN16_V3=1`` is enabled (default OFF).

    Opt-in 3-stage software-pipelined Half-Cube 8-in-16 streaming Reduce-Scatter
    V3: overlaps ``blk+1`` Stage 0 (HBM+D2D), ``blk`` Stage 1
    (X/Y ICI), ``blk-1`` Stage 2 (Y/X ICI), and ``blk-2`` async HBM store across
    ``_RS_V3_SLOTS=3`` ring slots, uses zero-reduction ``(e_u32 << 23)`` E8M0
    dequantization, and halves live VREG pressure to ``maxV=8.0V, hwLive<=20.0V``.
    """
    return os.environ.get("ERGO_HIERRS_8IN16_V3", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def scratch_bytes_rs_8in16_v3(
    hidden: int, block_rows: int, *, fp8_wire_mode: bool = True
) -> int:
    """Exact VMEM scratch bytes for `reduce_scatter_stream_8in16_v3_local`."""
    base = 2 * _RS_V3_SLOTS * _HALF_CHIPS * block_rows * hidden * 2
    if fp8_wire_mode:
        wire = (
            _RS_V3_SLOTS
            * (2 * 2 + 2 * 1)
            * block_rows
            * (hidden + 2 * _LANE_ALIGN)
        )
    else:
        wire = _RS_V3_SLOTS * (2 + 1) * block_rows * hidden * 2
    return base + wire


def pick_block_rows_rs_8in16_v3(
    rows: int,
    hidden: int,
    *,
    fp8_wire_mode: bool = True,
    vmem_budget_bytes: int = _V3_VMEM_BUDGET_BYTES,
) -> int | None:
    """Pick the largest E2003-safe `block_rows >= 16` fitting within V3 budget."""
    if (
        rows % _HALF_CORES != 0
        or hidden % _LANE_ALIGN != 0
        or hidden < 2 * _LANE_ALIGN
    ):
        return None
    ts = rows // _HALF_CORES
    if ts < _MIN_BLOCK_ROWS:
        return None
    candidates = (128, 64, 32, 16) if hidden <= 4096 else (64, 32, 16)
    for br in candidates:
        if (
            ts % br == 0
            and scratch_bytes_rs_8in16_v3(
                hidden, br, fp8_wire_mode=fp8_wire_mode
            )
            <= vmem_budget_bytes
        ):
            return br
    return None


def _hier_rs_8_in_16_v3_kernel(
    x_ref,          # [8*ts, H] bf16 HBM
    o_ref,          # [ts, H] bf16 HBM
    sums,           # [SLOTS=3, 4, br, H] bf16 VMEM
    p1_recv_buf,    # [SLOTS=3, 4, br, H] bf16 VMEM
    *rest,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int],
    col_widths: tuple[int, int],
    m2p: tuple[int, ...],
    phys_to_mesh_dev: tuple[int, ...],
    phys_to_half_slot: tuple[int, ...],
    fp8_wire_mode: bool,
):
    if fp8_wire_mode:
        (
            s0_send_0,
            s0_send_1,
            s0_recv_0,
            s0_recv_1,
            s1_send_0,
            s1_send_1,
            s1_recv_0,
            s1_recv_1,
            load_sem,
            p1_send_sem,
            p1_recv_sem,
            s0_send_sem,
            s0_recv_sem,
            s1_send_sem,
            s1_recv_sem,
            store_sem,
            p1_slot_free,
            s0_slot_free,
            s1_slot_free,
        ) = rest
        s0_send_b = (s0_send_0, s0_send_1)
        s1_send_b = (s1_send_0, s1_send_1)
    else:
        (
            s0_recv_0,
            s0_recv_1,
            s1_recv_0,
            s1_recv_1,
            load_sem,
            p1_send_sem,
            p1_recv_sem,
            s0_send_sem,
            s0_recv_sem,
            s1_send_sem,
            s1_recv_sem,
            store_sem,
            p1_slot_free,
            s0_slot_free,
            s1_slot_free,
        ) = rest
        s0_send_b = None
        s1_send_b = None
    s0_recv_b = (s0_recv_0, s0_recv_1)
    s1_recv_b = (s1_recv_0, s1_recv_1)

    hidden = col_widths[0] + col_widths[1]
    me = lax.axis_index(axis_name)
    bit = me & 1
    partner_bit = 1 - bit
    partner = me ^ 1
    pchip = _lookup_int(m2p, me >> 1)
    z_base = pchip & 4
    lc = pchip & 3
    dim_bits = (lc & 1, (lc >> 1) & 1)
    nbrs = (
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 1)) << 1) | bit),
        _lookup_int(phys_to_mesh_dev, ((z_base | (lc ^ 2)) << 1) | bit),
    )
    logical = pl.DeviceIdType.LOGICAL

    def s0_send_chips(h: int):
        d0, d1 = h, 1 - h
        inv_b0 = (1 - dim_bits[d0]) * (1 << d0)
        return (inv_b0, inv_b0 + (1 << d1))

    def s0_keep_chips(h: int):
        d0, d1 = h, 1 - h
        own_b0 = dim_bits[d0] * (1 << d0)
        return (own_b0, own_b0 + (1 << d1))

    def s1_send_chip(h: int):
        d0, d1 = h, 1 - h
        return dim_bits[d0] * (1 << d0) + (1 - dim_bits[d1]) * (1 << d1)

    def in_rows(c_local: int, b, blk):
        pid = ((z_base + c_local) << 1) + b
        src_blk = _lookup_int(phys_to_half_slot, pid)
        return pl.ds(src_blk * chunk_rows + blk * block_rows, block_rows)

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    # Zero-spill column-tiled Python-unrolled VREG compute (maxV <= 16V, gt32=0).
    r_add = 16
    n_r_add = block_rows // r_add

    def add_into(dst, src, w: int = hidden):
        ct_u = min(1024, w)  # (16, 1024) bf16 = 8.0V (zero spill!)
        for ri in range(n_r_add):
            rs = pl.ds(ri * r_add, r_add)
            for c0 in range(0, w, ct_u):
                cs = pl.ds(c0, min(ct_u, w - c0))
                dst[rs, cs] = dst[rs, cs] + src[rs, cs]

    r_q = 32 if (block_rows % 32 == 0) else 16
    assert block_rows % r_q == 0
    n_r_q = block_rows // r_q

    def quantize_e8m0(dst, src, w: int):
        assert w % _LANE_ALIGN == 0, f"w={w} must be divisible by {_LANE_ALIGN}"
        ct_q = min(512, w)  # (32, 512) f32 = 16.0V (zero spill, bf8=0!)
        for ri in range(n_r_q):
            rs = pl.ds(ri * r_q, r_q)
            amax_128 = jnp.zeros((r_q, _LANE_ALIGN), dtype=jnp.float32)
            for c0 in range(0, w, ct_q):
                cw = min(ct_q, w - c0)
                xf_c = src[rs, pl.ds(c0, cw)].astype(jnp.float32)
                xf_abs = jnp.where(jnp.isfinite(xf_c), jnp.abs(xf_c), 0.0)
                for sub in range(0, cw, _LANE_ALIGN):
                    amax_128 = jnp.maximum(
                        amax_128, xf_abs[:, pl.ds(sub, _LANE_ALIGN)]
                    )
            amax = jnp.max(amax_128, axis=-1, keepdims=True)
            amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
            exp_amax = (
                (amax_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)
            ).astype(jnp.int32)
            e_scale = jnp.where(
                amax > 0.0, jnp.clip(exp_amax - 7, 1, 253), 127
            )
            inv_sc = lax.bitcast_convert_type(
                ((254 - e_scale).astype(jnp.uint32)) << jnp.uint32(23),
                jnp.float32,
            )
            dst[rs, pl.ds(w, _LANE_ALIGN)] = jnp.broadcast_to(
                e_scale, (r_q, _LANE_ALIGN)
            ).astype(jnp.uint8)
            for c0 in range(0, w, ct_q):
                cw = min(ct_q, w - c0)
                cs = pl.ds(c0, cw)
                dst[rs, cs] = lax.bitcast_convert_type(
                    fp8_wire.quantize(
                        src[rs, cs].astype(jnp.float32), inv_sc
                    ),
                    jnp.uint8,
                )

    def add_dequant_e8m0(dst, src, w: int):
        """Zero-reduction column-tiled unrolled E8M0 dequant (0-ULP identical)."""
        assert w % _LANE_ALIGN == 0, f"w={w} must be divisible by {_LANE_ALIGN}"
        ct_dq = min(512, w)  # (32, 512) f32 = 16.0V (zero spill, bf8=0!)
        for ri in range(n_r_q):
            rs = pl.ds(ri * r_q, r_q)
            e_u32 = src[rs, pl.ds(w, _LANE_ALIGN)].astype(jnp.uint32)
            sc_128 = lax.bitcast_convert_type(
                e_u32 << jnp.uint32(23), jnp.float32
            )
            for c0 in range(0, w, ct_dq):
                cw = min(ct_dq, w - c0)
                cs = pl.ds(c0, cw)
                n_rep = cw // _LANE_ALIGN
                sc_c = (
                    jnp.concatenate([sc_128] * n_rep, axis=1)
                    if n_rep > 1
                    else sc_128
                )
                q_fp8 = lax.bitcast_convert_type(
                    src[rs, cs], fp8_wire.FP8
                )
                dst[rs, cs] = dst[rs, cs] + (
                    q_fp8.astype(jnp.float32) * sc_c
                ).astype(dst.dtype)

    add_received = add_dequant_e8m0 if fp8_wire_mode else add_into

    def load(blk, sl, c: int):
        return pltpu.make_async_copy(
            x_ref.at[in_rows(c, bit, blk), :],
            sums.at[sl, c],
            load_sem.at[sl, c],
        )

    def p1_send(blk, sl, c: int):
        return pltpu.make_async_remote_copy(
            x_ref.at[in_rows(c, partner_bit, blk), :],
            p1_recv_buf.at[sl, c],
            p1_send_sem.at[sl, c],
            p1_recv_sem.at[sl, c],
            partner,
            logical,
        )

    def s0_send(sl, h: int, j: int):
        src_s0 = (
            s0_send_b[h].at[sl, j]
            if fp8_wire_mode
            else strip(sums.at[sl, s0_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_s0,
            s0_recv_b[h].at[sl, j],
            s0_send_sem.at[sl, h, j],
            s0_recv_sem.at[sl, h, j],
            nbrs[h],
            logical,
        )

    def s1_send(sl, h: int):
        other = 1 - h
        src_s1 = (
            s1_send_b[h].at[sl]
            if fp8_wire_mode
            else strip(sums.at[sl, s1_send_chip(h)], h)
        )
        return pltpu.make_async_remote_copy(
            src_s1,
            s1_recv_b[h].at[sl],
            s1_send_sem.at[sl, h],
            s1_recv_sem.at[sl, h],
            nbrs[other],
            logical,
        )

    def store(blk, sl):
        return pltpu.make_async_copy(
            sums.at[sl, lc],
            o_ref.at[pl.ds(blk * block_rows, block_rows), :],
            store_sem.at[sl],
        )

    def wait_recv(buf, sem):
        pltpu.make_async_copy(buf, buf, sem).wait()

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    # Plane-local custom entry barrier (partner + X/Y neighbors ONLY -> 0 Z-RDMA).
    bsem = pltpu.get_barrier_semaphore()
    signal_peers(bsem, [partner, nbrs[0], nbrs[1]])
    pl.semaphore_wait(bsem, 3)

    def issue_p1(blk, sl):
        @pl.when(blk >= _RS_V3_SLOTS)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)
            store(blk - _RS_V3_SLOTS, sl).wait()

        for c in range(_HALF_CHIPS):
            p1_send(blk, sl, c).start()
            load(blk, sl, c).start()

    def finish_p1_issue_s0(blk, sl):
        for c in range(_HALF_CHIPS):
            load(blk, sl, c).wait()
            wait_recv(p1_recv_buf.at[sl, c], p1_recv_sem.at[sl, c])
            add_into(sums.at[sl, c], p1_recv_buf.at[sl, c])

        @pl.when(blk + _RS_V3_SLOTS < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])

        if fp8_wire_mode:
            for j in range(2):
                for h in range(2):
                    quantize_e8m0(
                        s0_send_b[h].at[sl, j],
                        strip(sums.at[sl, s0_send_chips(h)[j]], h),
                        col_widths[h],
                    )

        @pl.when(blk >= _RS_V3_SLOTS)
        def _():
            pl.semaphore_wait(s0_slot_free.at[sl], 2)

        # Interleave across h=0,1 so BOTH X and Y ICI links launch immediately on j=0.
        for j in range(2):
            for h in range(2):
                s0_send(sl, h, j).start()

    def finish_s0_issue_s1(blk, sl):
        for j in range(2):
            for h in range(2):
                wait_recv(s0_recv_b[h].at[sl, j], s0_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, s0_keep_chips(h)[j]], h),
                    s0_recv_b[h].at[sl, j],
                    col_widths[h],
                )

        @pl.when(blk + _RS_V3_SLOTS < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], [nbrs[0], nbrs[1]])

        if fp8_wire_mode:
            for h in range(2):
                quantize_e8m0(
                    s1_send_b[h].at[sl],
                    strip(sums.at[sl, s1_send_chip(h)], h),
                    col_widths[h],
                )

        @pl.when(blk >= _RS_V3_SLOTS)
        def _():
            pl.semaphore_wait(s1_slot_free.at[sl], 2)

        for h in range(2):
            s1_send(sl, h).start()

    def finish_s1_store(blk, sl):
        for h in range(2):
            wait_recv(s1_recv_b[h].at[sl], s1_recv_sem.at[sl, h])
            add_received(
                strip(sums.at[sl, lc], h),
                s1_recv_b[h].at[sl],
                col_widths[h],
            )

        @pl.when(blk + _RS_V3_SLOTS < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], [nbrs[0], nbrs[1]])

        store(blk, sl).start()
        for c in range(_HALF_CHIPS):
            p1_send(blk, sl, c).wait_send()
        for h in range(2):
            for j in range(2):
                s0_send(sl, h, j).wait_send()
            s1_send(sl, h).wait_send()

    # Main 3-stage software-pipelined loop (r = 0 .. num_blocks - 1).
    def _pipe_body(r, _):
        slot = r % _RS_V3_SLOTS
        next_slot = (r + 1) % _RS_V3_SLOTS
        prev_slot = (r + 2) % _RS_V3_SLOTS

        @pl.when(r == 0)
        def _():
            issue_p1(0, 0)

        # Block r - 2 shares next_slot == (r + 1) % 3 with block r + 1 -> retire first.
        @pl.when(r >= 2)
        def _():
            finish_s1_store(r - 2, next_slot)

        @pl.when(r + 1 < num_blocks)
        def _():
            issue_p1(r + 1, next_slot)

        finish_p1_issue_s0(r, slot)

        @pl.when(r >= 1)
        def _():
            finish_s0_issue_s1(r - 1, prev_slot)

        return None

    lax.fori_loop(0, num_blocks, _pipe_body, None)

    # Drain pipeline epilogue.
    last = num_blocks - 1
    finish_s0_issue_s1(last, last % _RS_V3_SLOTS)
    if num_blocks >= 2:
        finish_s1_store(last - 1, (last - 1) % _RS_V3_SLOTS)
    finish_s1_store(last, last % _RS_V3_SLOTS)

    # Drain final min(3, num_blocks) async HBM stores.
    drain_start = max(0, num_blocks - _RS_V3_SLOTS)
    for b_end in range(drain_start, num_blocks):
        store(b_end, b_end % _RS_V3_SLOTS).wait()


def reduce_scatter_stream_8in16_v3_local(
    local_x: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    fp8_wire_mode: bool = True,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """3-stage software-pipelined 8-in-16 Half-Cube streaming Reduce-Scatter V3."""
    rows, hidden = int(local_x.shape[0]), int(local_x.shape[1])
    if (
        rows % _HALF_CORES != 0
        or hidden % _LANE_ALIGN != 0
        or hidden < 2 * _LANE_ALIGN
    ):
        raise ValueError(
            f"8-in-16 RS V3 requires rows%8==0 and hidden%128==0 >=256; "
            f"got shape={local_x.shape}"
        )
    ts = rows // _HALF_CORES
    if block_rows is None:
        block_rows = pick_block_rows_rs_8in16_v3(
            rows, hidden, fp8_wire_mode=fp8_wire_mode
        )
        if block_rows is None:
            raise ValueError(
                f"Unsupported 8-in-16 RS V3 shape=({rows}, {hidden}), "
                f"fp8_wire_mode={fp8_wire_mode}"
            )
    if (
        block_rows < _MIN_BLOCK_ROWS
        or block_rows % _MIN_BLOCK_ROWS != 0
        or ts % block_rows != 0
    ):
        raise ValueError(
            f"8-in-16 RS V3 requires block_rows>=16, block_rows%16==0, and "
            f"ts%block_rows==0; got ts={ts}, block_rows={block_rows}"
        )
    num_blocks = ts // block_rows
    m2p, _, phys_to_mesh_dev, phys_to_half_slot, _ = (
        build_halfcube_plane_tables(order, mesh_to_phys_chip)
    )
    w0 = (hidden // 2 // _LANE_ALIGN) * _LANE_ALIGN
    w1 = hidden - w0
    vmem_bytes = scratch_bytes_rs_8in16_v3(
        hidden, block_rows, fp8_wire_mode=fp8_wire_mode
    )
    vmem_limit = (
        _V3_VMEM_LIMIT_HI_BYTES
        if vmem_bytes > (28 << 20)
        else _VMEM_LIMIT_BYTES
    )

    scratch: list = [
        pltpu.VMEM(
            (_RS_V3_SLOTS, _HALF_CHIPS, block_rows, hidden), local_x.dtype
        ),
        pltpu.VMEM(
            (_RS_V3_SLOTS, _HALF_CHIPS, block_rows, hidden), local_x.dtype
        ),
    ]
    if fp8_wire_mode:
        w0_s, w1_s = w0 + _LANE_ALIGN, w1 + _LANE_ALIGN
        scratch.extend([
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w0_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w1_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w0_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w1_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w0_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w1_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w0_s), jnp.uint8),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w1_s), jnp.uint8),
        ])
    else:
        scratch.extend([
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w0), local_x.dtype),
            pltpu.VMEM((_RS_V3_SLOTS, 2, block_rows, w1), local_x.dtype),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w0), local_x.dtype),
            pltpu.VMEM((_RS_V3_SLOTS, block_rows, w1), local_x.dtype),
        ])
    scratch.extend([
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, _HALF_CHIPS)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, 2, 2)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, 2, 2)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS, 2)),
        pltpu.SemaphoreType.DMA((_RS_V3_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_RS_V3_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_RS_V3_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_RS_V3_SLOTS,)),
    ])
    tag = "fp8dyn" if fp8_wire_mode else "bf16"
    return pl.pallas_call(
        functools.partial(
            _hier_rs_8_in_16_v3_kernel,
            axis_name=axis_name,
            chunk_rows=ts,
            block_rows=block_rows,
            num_blocks=num_blocks,
            col_starts=(0, w0),
            col_widths=(w0, w1),
            m2p=m2p,
            phys_to_mesh_dev=phys_to_mesh_dev,
            phys_to_half_slot=phys_to_half_slot,
            fp8_wire_mode=fp8_wire_mode,
        ),
        out_shape=jax.ShapeDtypeStruct((ts, hidden), local_x.dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=scratch,
        grid=(1,),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID_RS_8IN16,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"hier_rs_8in16_v3ut_{tag}_r{block_rows}",
        interpret=interpret,
    )(local_x)


