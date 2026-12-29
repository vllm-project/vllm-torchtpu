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
"""ICI remote-DMA collectives (`AllReduceRing`: flat, RS+AG, hierarchical)."""

from __future__ import annotations

import contextlib
from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..errors import MegakernelConfigError
from ..ops import BF16, F32, round_bf16
from .params import (
    AR2D_TILE_ROWS,
    HIER_AR2D,
    HIER_EXACT_WIDTH,
    CommParams,
    ar2d_row_dims,
)


class AllReduceRing:
    """In-kernel ICI remote-DMA all-reduce and group exchange primitives."""

    def __init__(
        self,
        cp: CommParams,
        scr: dict[str, Any],
        me: Any,
        *,
        skip: frozenset[str] = frozenset(),
        sc: Any = None,
    ):
        self.cp = cp
        self.scr = scr
        self.me = me
        self.skip = skip
        self.sc = sc if sc is not None else (lambda *_: contextlib.nullcontext())
        self.comm = cp.R > 1 and "comm" not in skip
        self._used_slots: set[int] = set()

    def _ar_copies_hier6(self, slot, rnd_i: int):
        """Remote copies for 3-level torus RS+AG (`HIER == 6`) round `rnd_i`."""
        cp, scr, me = self.cp, self.scr, self.me
        nh = cp.R // 8
        qw, zw = cp.AR_C // 8, cp.CW
        z_rsag = nh > 2
        c_idx = lax.rem(me, 2)
        chip = lax.rem(me // 2, 4)
        hi = me // 8
        xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
        if rnd_i == 0:
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["send"].at[slot, 1 - c_idx],
                    dst_ref=scr["recv"].at[slot, c_idx],
                    send_sem=scr["ar_ssem"].at[0, slot, 0],
                    recv_sem=scr["ar_rsem"].at[0, slot, 0],
                    device_id=(me ^ 1,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            ]
        if rnd_i == 1:
            out = []
            for i, off in enumerate((2, 4, 6)):
                peer = me ^ off
                p_chip = lax.rem(peer // 2, 4)
                lo = pl.multiple_of(p_chip * qw, qw)
                out.append(
                    pltpu.make_async_remote_copy(
                        src_ref=scr["ag_send"].at[slot, :, pl.ds(lo, qw)],
                        dst_ref=scr["ag_recv"].at[slot, chip],
                        send_sem=scr["ar_ssem"].at[1, slot, i],
                        recv_sem=scr["ar_rsem"].at[1, slot, i],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                )
            return out
        if nh > 1 and rnd_i == 2:
            if not z_rsag:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr["z_send"].at[slot],
                        dst_ref=scr["z_recv"].at[slot, hi],
                        send_sem=scr["ar_ssem"].at[2, slot, 0],
                        recv_sem=scr["ar_rsem"].at[2, slot, 0],
                        device_id=(me ^ 8,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                ]
            out = []
            for hx in range(1, nh):
                p_hi = hi ^ hx
                lo = pl.multiple_of(p_hi * zw, zw)
                out.append(
                    pltpu.make_async_remote_copy(
                        src_ref=scr["z_send"].at[slot, :, pl.ds(lo, zw)],
                        dst_ref=scr["z_recv"].at[slot, hi],
                        send_sem=scr["ar_ssem"].at[2, slot, hx - 1],
                        recv_sem=scr["ar_rsem"].at[2, slot, hx - 1],
                        device_id=(me ^ (hx * 8),),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                )
            return out
        if z_rsag and rnd_i == 3:
            lo = pl.multiple_of(hi * zw, zw)
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["z_out"].at[slot, :, pl.ds(lo, zw)],
                    dst_ref=scr["z_out"].at[slot, :, pl.ds(lo, zw)],
                    send_sem=scr["ar_ssem"].at[3, slot, hx - 1],
                    recv_sem=scr["ar_rsem"].at[3, slot, hx - 1],
                    device_id=(me ^ (hx * 8),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for hx in range(1, nh)
            ]
        if rnd_i == xy_ag_rnd:
            lo = pl.multiple_of(chip * qw, qw)
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["s2_send"].at[slot, :, pl.ds(lo, qw)],
                    dst_ref=scr["s2_send"].at[slot, :, pl.ds(lo, qw)],
                    send_sem=scr["ar_ssem"].at[xy_ag_rnd, slot, i],
                    recv_sem=scr["ar_rsem"].at[xy_ag_rnd, slot, i],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for i, off in enumerate((2, 4, 6))
            ]
        last_rnd = xy_ag_rnd + 1
        return [
            pltpu.make_async_remote_copy(
                src_ref=scr["s2_send"].at[slot],
                dst_ref=scr["s2_recv"].at[slot, c_idx],
                send_sem=scr["ar_ssem"].at[last_rnd, slot, 0],
                recv_sem=scr["ar_rsem"].at[last_rnd, slot, 0],
                device_id=(me ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        ]

    def ar_copies(self, slot, rnd_i: int):
        """Remote copy descriptors for round `rnd_i` on double-buffer `slot`."""
        cp, scr, me = self.cp, self.scr, self.me
        HIER, RSAG, R = cp.HIER, cp.RSAG, cp.R
        if HIER == 6:
            return self._ar_copies_hier6(slot, rnd_i)
        if HIER == 3:
            off = 1 << rnd_i
            bit = lax.rem(me >> rnd_i, 2)
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["send"].at[rnd_i, slot],
                    dst_ref=scr["recv"].at[rnd_i, slot, bit],
                    send_sem=scr["ar_ssem"].at[rnd_i, slot, 0],
                    recv_sem=scr["ar_rsem"].at[rnd_i, slot, 0],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            ]
        if HIER in (1, 2):
            c_idx = lax.rem(me, 2)
            if rnd_i == 0:
                src = (
                    scr["send"].at[slot, 1 - c_idx]
                    if HIER == 2
                    else scr["send"].at[slot]
                )
                peers = [(0, 1)]
                dst = scr["recv"].at[slot, c_idx]
            elif rnd_i == 1:
                src = scr["ag_send"].at[slot]
                peers = list(enumerate((2, 4, 6)))
                dst = scr["ag_recv"].at[slot, me // 2]
            else:
                src = scr["s2_send"].at[slot]
                peers = [(0, 1)]
                dst = scr["s2_recv"].at[slot, c_idx]
            return [
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst,
                    send_sem=scr["ar_ssem"].at[rnd_i, slot, i],
                    recv_sem=scr["ar_rsem"].at[rnd_i, slot, i],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for i, off in peers
            ]
        if RSAG and rnd_i == 0:
            src, dst = (
                (lambda off: scr["send"].at[slot, me ^ off]),
                scr["recv"].at[slot, me],
            )
        elif RSAG:
            src, dst = (
                (lambda off: scr["ag_send"].at[slot]),
                scr["ag_recv"].at[slot, me],
            )
        else:
            src, dst = (lambda off: scr["send"].at[slot]), scr["recv"].at[slot, me]
        return [
            pltpu.make_async_remote_copy(
                src_ref=src(off),
                dst_ref=dst,
                send_sem=scr["ar_ssem"].at[rnd_i, slot, off - 1],
                recv_sem=scr["ar_rsem"].at[rnd_i, slot, off - 1],
                device_id=(me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(1, R)
        ]

    def ar_round(self, slot, rnd_i: int):
        """Start remote copies for round `rnd_i` on `slot` and wait on `wait_recv()`."""
        descs = self.ar_copies(slot, rnd_i)
        for d in descs:
            d.start()
        for d in descs:
            d.wait_recv()

    def _allreduce_ar2d(self, slot, val):
        """2D-torus AR2D all-reduce (`HIER_AR2D`, R=8, AR_C%512==0).

        Uses 1-hop 2D torus links (`me^2` / `me^4`, zero diagonal `me^6`) with
        half the inter-chip ICI traffic of `HIER=2` when `AR_R % 64 == 0`.
        When `ar2d_any16` is enabled (`AR_R >= 32, AR_R % 16 == 0`), odd halves
        and quarters are zero-padded to whole bf16 tiles (`AR2D_TILE_ROWS=16`).
        """
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        AR_R, AR_C = cp.AR_R, cp.AR_C
        half, part = AR_C // 2, AR_C // 4
        rh, ar_r_p, rq, rh_p = ar2d_row_dims(AR_R)
        pad_r = ar_r_p > AR_R
        pad_q = rh_p > rh
        s = 0 if cp.AR2D_SINGLE_SLOT else slot
        c = lax.rem(me, 2)
        yb = lax.rem(me // 2, 2)
        xb = me // 4
        send, recv = scr["send"], scr["recv"]
        ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
        s2_send, s2_recv = scr["s2_send"], scr["s2_recv"]
        ar2d_bf = scr["ar2d_bf"]

        def copy(src, dst, stream_i: int, peer):
            return pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=dst,
                send_sem=scr["ar_ssem"].at[stream_i, s, 0],
                recv_sem=scr["ar_rsem"].at[stream_i, s, 0],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def rows(bit, n: int):
            return pl.ds(pl.multiple_of(bit * n, AR2D_TILE_ROWS), n)

        with sc("ar_pack"):
            mate_half = jnp.where(c == 0, val[:, half:], val[:, :half]).astype(BF16)
            if pad_r:
                send[s, 0, :AR_R] = mate_half
            else:
                send[s, 0] = mate_half
            own_half = jnp.where(c == 0, val[:, :half], val[:, half:])
        with sc("ar_comm"):
            s1_src = send.at[s, 0, pl.ds(0, AR_R)] if pad_r else send.at[s, 0]
            d_s1 = copy(s1_src, recv.at[s], 0, me ^ 1)
            d_s1.start()
            d_s1.wait_recv()
        with sc("ar_sum"):
            v_a = own_half + recv[s].astype(F32)
            v_a_p = jnp.pad(v_a, ((0, ar_r_p - AR_R), (0, 0))) if pad_r else v_a
            send[s, 1] = v_a_p.astype(BF16)
        with sc("ar_comm"):
            s2_d0 = s2_send.at[s, 0, pl.ds(0, rh)] if pad_q else s2_send.at[s, 0]
            s2_d1 = s2_send.at[s, 1, pl.ds(0, rh)] if pad_q else s2_send.at[s, 1]
            d_r1 = [
                copy(
                    send.at[s, 1, rows(1 - xb, rh), pl.ds(0, part)],
                    s2_d0,
                    1,
                    me ^ 4,
                ),
                copy(
                    send.at[s, 1, rows(1 - yb, rh), pl.ds(part, part)],
                    s2_d1,
                    2,
                    me ^ 2,
                ),
            ]
            for d in d_r1:
                d.start()
            for d in d_r1:
                d.wait_recv()
        with sc("ar_sum"):
            r1_0 = s2_send[s, 0, :rh] if pad_q else s2_send[s, 0]
            r1_1 = s2_send[s, 1, :rh] if pad_q else s2_send[s, 1]
            v_b0 = jnp.where(
                xb == 0, v_a_p[:rh, :part], v_a_p[rh:, :part]
            ) + r1_0.astype(F32)
            v_b1 = jnp.where(
                yb == 0, v_a_p[:rh, part:], v_a_p[rh:, part:]
            ) + r1_1.astype(F32)
            v_b0_p = jnp.pad(v_b0, ((0, rh_p - rh), (0, 0))) if pad_q else v_b0
            v_b1_p = jnp.pad(v_b1, ((0, rh_p - rh), (0, 0))) if pad_q else v_b1
            s2_send[s, 2] = v_b0_p.astype(BF16)
            s2_send[s, 3] = v_b1_p.astype(BF16)
        with sc("ar_comm"):
            d_r2 = [
                copy(
                    s2_send.at[s, 2, rows(1 - yb, rq)],
                    s2_recv.at[s, 0],
                    3,
                    me ^ 2,
                ),
                copy(
                    s2_send.at[s, 3, rows(1 - xb, rq)],
                    s2_recv.at[s, 1],
                    4,
                    me ^ 4,
                ),
            ]
            for d in d_r2:
                d.start()
            for d in d_r2:
                d.wait_recv()
        with sc("ar_sum"):
            c0 = (
                jnp.where(yb == 0, v_b0_p[:rq], v_b0_p[rq:]) + s2_recv[s, 0].astype(F32)
            ).astype(BF16)
            c1 = (
                jnp.where(xb == 0, v_b1_p[:rq], v_b1_p[rq:]) + s2_recv[s, 1].astype(F32)
            ).astype(BF16)
            ar2d_bf[s, 0, rows(yb, rq)] = c0
            ar2d_bf[s, 1, rows(xb, rq)] = c1
        with sc("ar_comm"):
            d_r3 = [
                copy(
                    ar2d_bf.at[s, 0, rows(yb, rq)],
                    ar2d_bf.at[s, 0, rows(yb, rq)],
                    5,
                    me ^ 2,
                ),
                copy(
                    ar2d_bf.at[s, 1, rows(xb, rq)],
                    ar2d_bf.at[s, 1, rows(xb, rq)],
                    6,
                    me ^ 4,
                ),
            ]
            for d in d_r3:
                d.start()
            for d in d_r3:
                d.wait_recv()
            r4_s0 = ar2d_bf.at[s, 0, pl.ds(0, rh)] if pad_q else ar2d_bf.at[s, 0]
            r4_s1 = ar2d_bf.at[s, 1, pl.ds(0, rh)] if pad_q else ar2d_bf.at[s, 1]
            d_r4 = [
                copy(
                    r4_s0,
                    ag_send.at[s, rows(xb, rh), pl.ds(0, part)],
                    7,
                    me ^ 4,
                ),
                copy(
                    r4_s1,
                    ag_send.at[s, rows(yb, rh), pl.ds(part, part)],
                    8,
                    me ^ 2,
                ),
            ]
            for d in d_r4:
                d.start()
            ag_send[s, rows(xb, rh), pl.ds(0, part)] = (
                ar2d_bf[s, 0, :rh] if pad_q else ar2d_bf[s, 0]
            )
            ag_send[s, rows(yb, rh), pl.ds(part, part)] = (
                ar2d_bf[s, 1, :rh] if pad_q else ar2d_bf[s, 1]
            )
            for d in d_r4:
                d.wait_recv()
            s3_src = ag_send.at[s, pl.ds(0, AR_R)] if pad_r else ag_send.at[s]
            d_s3 = copy(s3_src, ag_recv.at[s, c], 9, me ^ 1)
            d_s3.start()
            ag_recv[s, c] = ag_send[s, :AR_R] if pad_r else ag_send[s]
            d_s3.wait_recv()
            for d in (d_s1, *d_r1, *d_r2, *d_r3, *d_r4, d_s3):
                d.wait_send()
        with sc("ar_sum"):
            return jnp.concatenate([ag_recv[s, 0], ag_recv[s, 1]], axis=-1).astype(F32)

    def _allreduce_exact_width(self, slot, val):
        """Exact-width uneven 2-round RS+AG (`HIER_EXACT_WIDTH`, zero padding).

        Splits `AR_C // 128` lane tiles across `R` ranks (`[384x4, 256x4]` for
        H=2560, R=8), sums in rank order `0..R-1`, and all-gathers exact widths
        in 2 rounds (vs 3 for `HIER=2`).
        """
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        R, AR_C = cp.R, cp.AR_C
        base, extra = divmod(AR_C // 128, R)
        widths = [128 * (base + (r < extra)) for r in range(R)]
        starts = [128 * (r * base + min(r, extra)) for r in range(R)]
        send, recv = scr["send"], scr["recv"]
        ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]

        with sc("ar_pack"):
            send[slot] = val.astype(BF16)
        with sc("ar_comm"):
            scatter = [
                pltpu.make_async_remote_copy(
                    src_ref=send.at[slot, :, pl.ds(starts[d], widths[d])],
                    dst_ref=recv.at[slot, me, :, pl.ds(0, widths[d])],
                    send_sem=scr["ar_ssem"].at[0, slot, d],
                    recv_sem=scr["ar_rsem"].at[0, slot, 0],
                    device_id=(jnp.int32(d),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for d in range(R)
            ]
            for d in scatter:
                d.start()
            for owner in range(R):
                width = widths[owner]
                start = starts[owner]

                @pl.when(me == owner)
                def _(*, owner=owner, width=width, start=start):
                    received = recv.at[slot, :, :, pl.ds(0, width)]
                    pltpu.make_async_copy(
                        received, received, scr["ar_rsem"].at[0, slot, 0]
                    ).wait()
                    acc = recv[slot, 0, :, :width].astype(F32)
                    for s in range(1, R):
                        acc = acc + recv[slot, s, :, :width].astype(F32)
                    ag_send[slot, :, :width] = acc.astype(BF16)
                    gather = [
                        pltpu.make_async_remote_copy(
                            src_ref=ag_send.at[slot, :, pl.ds(0, width)],
                            dst_ref=ag_recv.at[slot, :, pl.ds(start, width)],
                            send_sem=scr["ar_ssem"].at[1, slot, d],
                            recv_sem=scr["ar_rsem"].at[1, slot, 0],
                            device_id=(jnp.int32(d),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                        for d in range(R)
                    ]
                    for g in gather:
                        g.start()
                    pltpu.make_async_copy(
                        ag_recv.at[slot],
                        ag_recv.at[slot],
                        scr["ar_rsem"].at[1, slot, 0],
                    ).wait()
                    for g in gather:
                        g.wait_send()

            for d in scatter:
                d.wait_send()
        with sc("ar_sum"):
            return ag_recv[slot].astype(F32)

    def allreduce(self, slot, x, first):
        """Reduce-sum `x [MB, H]` f32 partial across all `R` ranks on `slot`."""
        self._used_slots.update((slot,) if isinstance(slot, int) else (0, 1))
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        WAR, MR, B, HPC, PR, PC = cp.WAR, cp.MR, cp.B, cp.HPC, cp.PR, cp.PC
        HIER, RSAG, R, CW, HC2 = cp.HIER, cp.RSAG, cp.R, cp.CW, cp.HC2
        send, recv = scr["send"], scr["recv"]
        if HIER in (HIER_EXACT_WIDTH, HIER_AR2D):
            with sc("ar_pack"):
                if WAR:
                    val = x[:MR]
                else:
                    chunks = [x[0:B, j * PC : (j + 1) * PC] for j in range(HPC)]
                    if B * HPC < PR:
                        chunks.append(jnp.zeros((PR - B * HPC, PC), F32))
                    val = jnp.concatenate(chunks, axis=0)
            if not self.comm:
                return round_bf16(val)
            return (
                self._allreduce_ar2d(slot, val)
                if HIER == HIER_AR2D
                else self._allreduce_exact_width(slot, val)
            )
        with sc("ar_pack"):
            if WAR:
                val = x[:MR]
            else:
                chunks = [x[0:B, j * PC : (j + 1) * PC] for j in range(HPC)]
                if B * HPC < PR:
                    chunks.append(jnp.zeros((PR - B * HPC, PC), F32))
                val = jnp.concatenate(chunks, axis=0)
            if self.comm:

                @pl.when(jnp.logical_not(first))
                def _():
                    for rnd_i in cp.AR_ROUNDS:
                        for d in self.ar_copies(slot, rnd_i):
                            d.wait_send()

            c_idx = lax.rem(me, 2)
            if HIER == 3:
                send[0, slot] = val.astype(BF16)
                recv[0, slot, c_idx] = send[0, slot]
            elif HIER in (2, 6):
                send[slot, 0] = val[:, :HC2].astype(BF16)
                send[slot, 1] = val[:, HC2:].astype(BF16)
                recv[slot, c_idx] = send[slot, c_idx]
            elif HIER == 1:
                send[slot] = val.astype(BF16)
                recv[slot, c_idx] = send[slot]
            elif RSAG:
                for j in range(R):
                    send[slot, j] = val[:, j * CW : (j + 1) * CW].astype(BF16)
                recv[slot, me] = send[slot, me]
            else:
                send[slot] = val.astype(BF16)
                recv[slot, me] = send[slot]
        if not self.comm:
            return round_bf16(val)
        with sc("ar_comm"):
            self.ar_round(slot, 0)
        if HIER == 6:
            return self._allreduce_hier6(slot, c_idx)
        if HIER == 3:
            for rnd_i in range(1, cp.N_HIER3):
                with sc("ar_sum"):
                    bi = lax.rem(me >> rnd_i, 2)
                    send[rnd_i, slot] = (
                        recv[rnd_i - 1, slot, 0].astype(F32)
                        + recv[rnd_i - 1, slot, 1].astype(F32)
                    ).astype(BF16)
                    recv[rnd_i, slot, bi] = send[rnd_i, slot]
                with sc("ar_comm"):
                    self.ar_round(slot, rnd_i)
            with sc("ar_sum"):
                last = cp.N_HIER3 - 1
                return recv[last, slot, 0].astype(F32) + recv[last, slot, 1].astype(F32)
        if HIER in (1, 2):
            ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
            with sc("ar_sum"):
                ag_send[slot] = (
                    recv[slot, 0].astype(F32) + recv[slot, 1].astype(F32)
                ).astype(BF16)
                ag_recv[slot, me // 2] = ag_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 1)
            if HIER == 1:
                with sc("ar_sum"):
                    return jnp.sum(ag_recv[slot].astype(F32), axis=0)
            s2_send, s2_recv = scr["s2_send"], scr["s2_recv"]
            with sc("ar_sum"):
                s2_send[slot] = jnp.sum(ag_recv[slot].astype(F32), axis=0).astype(BF16)
                s2_recv[slot, c_idx] = s2_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 2)
            with sc("ar_sum"):
                return jnp.concatenate(
                    [s2_recv[slot, 0], s2_recv[slot, 1]], axis=-1
                ).astype(F32)
        if not RSAG:
            with sc("ar_sum"):
                return jnp.sum(recv[slot].astype(F32), axis=0)
        ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
        with sc("ar_sum"):
            ag_send[slot] = jnp.sum(recv[slot].astype(F32), axis=0).astype(BF16)
            ag_recv[slot, me] = ag_send[slot]
        with sc("ar_comm"):
            self.ar_round(slot, 1)
        with sc("ar_sum"):
            return jnp.concatenate(
                [ag_recv[slot, j] for j in range(R)], axis=-1
            ).astype(F32)

    def _allreduce_hier6(self, slot, c_idx):
        """Execute 3-level torus RS+AG (`2` intra-chip x `4` XY x `NH` Z hosts)."""
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        nh = cp.R // 8
        qw, zw = cp.AR_C // 8, cp.CW
        chip = lax.rem(me // 2, 4)
        c_lo = pl.multiple_of(chip * qw, qw)
        xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
        recv = scr["recv"]
        ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
        s2_send, s2_recv = scr["s2_send"], scr["s2_recv"]
        with sc("ar_sum"):
            ag_send[slot] = (
                recv[slot, 0].astype(F32) + recv[slot, 1].astype(F32)
            ).astype(BF16)
            ag_recv[slot, chip] = ag_send[slot, :, pl.ds(c_lo, qw)]
        with sc("ar_comm"):
            self.ar_round(slot, 1)
        if nh == 1:
            with sc("ar_sum"):
                s2_send[slot, :, pl.ds(c_lo, qw)] = jnp.sum(
                    ag_recv[slot].astype(F32), axis=0
                ).astype(BF16)
        elif nh == 2:
            hi = me // 8
            z_send, z_recv = scr["z_send"], scr["z_recv"]
            with sc("ar_sum"):
                z_send[slot] = jnp.sum(ag_recv[slot].astype(F32), axis=0).astype(BF16)
                z_recv[slot, hi] = z_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 2)
            with sc("ar_sum"):
                s2_send[slot, :, pl.ds(c_lo, qw)] = jnp.sum(
                    z_recv[slot].astype(F32), axis=0
                ).astype(BF16)
        else:
            hi = me // 8
            z_lo = pl.multiple_of(hi * zw, zw)
            z_send, z_recv, z_out = scr["z_send"], scr["z_recv"], scr["z_out"]
            with sc("ar_sum"):
                z_send[slot] = jnp.sum(ag_recv[slot].astype(F32), axis=0).astype(BF16)
                z_recv[slot, hi] = z_send[slot, :, pl.ds(z_lo, zw)]
            with sc("ar_comm"):
                self.ar_round(slot, 2)
            with sc("ar_sum"):
                z_out[slot, :, pl.ds(z_lo, zw)] = jnp.sum(
                    z_recv[slot].astype(F32), axis=0
                ).astype(BF16)
            with sc("ar_comm"):
                self.ar_round(slot, 3)
            with sc("ar_sum"):
                s2_send[slot, :, pl.ds(c_lo, qw)] = z_out[slot]
        with sc("ar_comm"):
            self.ar_round(slot, xy_ag_rnd)
        with sc("ar_sum"):
            s2_recv[slot, c_idx] = s2_send[slot]
        with sc("ar_comm"):
            self.ar_round(slot, xy_ag_rnd + 1)
        with sc("ar_sum"):
            return jnp.concatenate(
                [s2_recv[slot, 0], s2_recv[slot, 1]], axis=-1
            ).astype(F32)

    def ar0s_start(self, slot, part_ref, first, k: int):
        """Start HIER == 2 (WAR) round 0 on ``slot`` from ``part_ref`` whose twin
        column half is final; ``k`` (static) is this core's ``me % 2``."""
        self._used_slots.update((slot,) if isinstance(slot, int) else (0, 1))
        cp, scr, sc = self.cp, self.scr, self.sc
        assert cp.HIER == 2 and cp.WAR and self.comm, (cp.HIER, cp.WAR, self.comm)
        MR, HC2 = cp.MR, cp.HC2
        send = scr["send"]
        with sc("ar_pack"):

            @pl.when(jnp.logical_not(first))
            def _():
                for rnd_i in cp.AR_ROUNDS:
                    for d in self.ar_copies(slot, rnd_i):
                        d.wait_send()

            j = 1 - k
            send[slot, j] = part_ref[0:MR, j * HC2 : (j + 1) * HC2].astype(BF16)
        with sc("ar_comm"):
            for d in self.ar_copies(slot, 0):
                d.start()

    def ar0s_finish(self, slot, x):
        """Finish HIER == 2 (WAR) all-reduce after ``ar0s_start``: copy own half,
        wait round 0 recv, then run rounds 1 and 2."""
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        MR, HC2 = cp.MR, cp.HC2
        send, recv = scr["send"], scr["recv"]
        with sc("ar_pack"):
            val = x[:MR]
            c_idx = lax.rem(me, 2)
            for k in (0, 1):

                @pl.when(c_idx == k)
                def _(k=k):
                    send[slot, k] = val[:, k * HC2 : (k + 1) * HC2].astype(BF16)

            recv[slot, c_idx] = send[slot, c_idx]
        with sc("ar_comm"):
            for d in self.ar_copies(slot, 0):
                d.wait_recv()
        ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
        with sc("ar_sum"):
            ag_send[slot] = (
                recv[slot, 0].astype(F32) + recv[slot, 1].astype(F32)
            ).astype(BF16)
            ag_recv[slot, me // 2] = ag_send[slot]
        with sc("ar_comm"):
            self.ar_round(slot, 1)
        s2_send, s2_recv = scr["s2_send"], scr["s2_recv"]
        with sc("ar_sum"):
            s2_send[slot] = jnp.sum(ag_recv[slot].astype(F32), axis=0).astype(BF16)
            s2_recv[slot, c_idx] = s2_send[slot]
        with sc("ar_comm"):
            self.ar_round(slot, 2)
        with sc("ar_sum"):
            return jnp.concatenate(
                [s2_recv[slot, 0], s2_recv[slot, 1]], axis=-1
            ).astype(F32)

    def unfold(self, tot):
        """Unfold a folded all-reduce output `[PR, PC]` to `[B, H]` (no-op if `WAR`)."""
        cp = self.cp
        if cp.WAR:
            return tot
        return jnp.concatenate(
            [tot[j * cp.B : (j + 1) * cp.B] for j in range(cp.HPC)], axis=-1
        )

    def add_residual(self, tot):
        """Unfold `tot` if folded and add to `scr['res']` with BF16 rounding."""
        cp, scr, sc = self.cp, self.scr, self.sc
        res = scr["res"]
        with sc("ar_res"):
            if not cp.WAR:
                tot = jnp.concatenate(
                    [tot[j * cp.B : (j + 1) * cp.B] for j in range(cp.HPC)], axis=-1
                )
            res[0 : cp.B, :] = round_bf16(res[0 : cp.B, :] + tot[0 : cp.B])

    def group_copies(self, src, dst, ssem, rsem, G: int):
        """Remote copies `src(off) -> dst` on group peer `me ^ off` (`1..G-1`)."""
        me = self.me
        return [
            pltpu.make_async_remote_copy(
                src_ref=src(off),
                dst_ref=dst,
                send_sem=ssem.at[off - 1],
                recv_sem=rsem.at[off - 1],
                device_id=(me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(1, G)
        ]

    @staticmethod
    def exchange(descs):
        """Start `descs` and wait on both `wait_recv()` and `wait_send()`."""
        for d in descs:
            d.start()
        for d in descs:
            d.wait_recv()
        for d in descs:
            d.wait_send()

    def drain_slot(self, slot: int) -> None:
        """Wait for `slot`'s sends now, so the next all-reduce on it may start
        with `first=True` and `drain_sends` doesn't wait for them again."""
        if self.comm:
            for rnd_i in self.cp.AR_ROUNDS:
                for d in self.ar_copies(slot, rnd_i):
                    d.wait_send()
        self._used_slots.discard(slot)

    def drain_sends(self):
        """Wait for the last layer's all-reduce sends before kernel exit."""
        if not self.comm:
            return
        hier = self.cp.HIER
        if hier in (HIER_AR2D, HIER_EXACT_WIDTH):
            # These modes wait for every send before returning from allreduce.
            return
        if hier not in (0, 1, 2, 3, 6):
            raise MegakernelConfigError(
                f"unsupported all-reduce mode: hier={hier}, R={self.cp.R}"
            )
        for slot in sorted(self._used_slots):
            for rnd_i in self.cp.AR_ROUNDS:
                for d in self.ar_copies(slot, rnd_i):
                    d.wait_send()
