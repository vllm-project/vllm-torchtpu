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

from ..ops import BF16, F32, round_bf16
from .params import CommParams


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

    def _ar_copies_hier4(self, slot, rnd_i: int):
        """Remote copies for 3-level torus RS+AG (`HIER == 4`) round `rnd_i`."""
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
        if HIER == 4:
            return self._ar_copies_hier4(slot, rnd_i)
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

    def allreduce(self, slot, x, first):
        """Reduce-sum `x [MB, H]` f32 partial across all `R` ranks on `slot`."""
        self._used_slots.update((slot,) if isinstance(slot, int) else (0, 1))
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        WAR, MR, B, HPC, PR, PC = cp.WAR, cp.MR, cp.B, cp.HPC, cp.PR, cp.PC
        HIER, RSAG, R, CW, HC2 = cp.HIER, cp.RSAG, cp.R, cp.CW, cp.HC2
        send, recv = scr["send"], scr["recv"]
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
            elif HIER in (2, 4):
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
        if HIER == 4:
            return self._allreduce_hier4(slot, c_idx)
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

    def _allreduce_hier4(self, slot, c_idx):
        """Execute 3-level torus RS+AG (`2` intra-chip x `4` XY x `NH` Z hosts)."""
        cp, scr, me, sc = self.cp, self.scr, self.me, self.sc
        nh = cp.R // 8
        qw, zw = cp.AR_C // 8, cp.CW
        chip = lax.rem(me // 2, 4)
        c_lo = pl.multiple_of(chip * qw, qw)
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
            with sc("ar_comm"):
                self.ar_round(slot, 2)
            with sc("ar_sum"):
                s2_recv[slot, c_idx] = s2_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 3)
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
            with sc("ar_comm"):
                self.ar_round(slot, 3)
            with sc("ar_sum"):
                s2_recv[slot, c_idx] = s2_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 4)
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
                self.ar_round(slot, 4)
            with sc("ar_sum"):
                s2_recv[slot, c_idx] = s2_send[slot]
            with sc("ar_comm"):
                self.ar_round(slot, 5)
        with sc("ar_sum"):
            return jnp.concatenate(
                [s2_recv[slot, 0], s2_recv[slot, 1]], axis=-1
            ).astype(F32)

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

    def drain_sends(self):
        """Wait for the last layer's all-reduce sends before kernel exit."""
        if self.comm:
            for slot in sorted(self._used_slots):
                for rnd_i in self.cp.AR_ROUNDS:
                    for d in self.ar_copies(slot, rnd_i):
                        d.wait_send()
