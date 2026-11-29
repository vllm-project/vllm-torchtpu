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
"""Vendored copy of the in-kernel AllReduceRing (megakernel/core/collectives/ring.py
and the CommParams/scratch helpers of params.py) from
origin/brianseung/mk-advisor-minimax-m31-flash@4903c81895, for the
persistent all-reduce chain microbench (mk_ar_chain). Only the imports changed;
comm_params (needs ExecSpec) is replaced by wide_params.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16, F32 = jnp.bfloat16, jnp.float32


def round_bf16(x: jax.Array) -> jax.Array:
    return x.astype(BF16).astype(F32)

@dataclass(frozen=True)
class CommParams:
    """Core all-reduce and inter-rank collective parameters.

    Supported `HIER` modes (`comm_params`):
    - `HIER == 0`: flat ring (`RSAG=False`, 1 round) or 2-round reduce-scatter +
      all-gather (`RSAG=True`), accepted for any power-of-two `R >= 1`.
    - `HIER == 1`: 2-stage 8-rank pair-reduce + 4-way all-gather (`R == 8`).
    - `HIER == 2`: 3-stage 8-rank half-column pair-reduce + 4-way all-gather +
      pair all-gather (`R == 8`, requires `HC2 % 128 == 0`).
    - `HIER == 3`: `N_HIER3 = log2(R)`-round recursive halving/doubling butterfly,
      accepted for any power-of-two `R >= 2`.
    """

    R: int  # Number of tensor-parallel ranks in the mesh.
    B: int  # Active token rows per rank before folding.
    MR: int  # Per-rank padded token rows (`round_up(M, 8*mb8)`).
    H: int  # Full hidden dimension (columns).
    PR: int  # Folded payload rows (`round_up(B * HPC, 16)`) when `WAR=False`.
    PC: int  # Folded payload column chunk width (`H // HPC`) when `WAR=False`.
    HPC: int  # Number of column chunks (`H // PC`) folded into rows when `WAR=False`.
    HIER: int  # Collective topology mode (`0`, `1`, `2`, or `3`).
    RSAG: bool  # True when `HIER == 0` uses 2-round reduce-scatter + all-gather.
    WAR: bool  # True when payload stays wide `[MR, H]` instead of folded `[PR, PC]`.
    AR_R: int  # All-reduce buffer row count (`MR` if `WAR` else `PR`, in rows).
    AR_C: int  # All-reduce buffer column width (`H` if `WAR` else `PC`, in columns).
    CW: int  # Per-rank column slice width (`AR_C // R`, in columns) for `RSAG`.
    HC2: int  # Half-column width (`AR_C // 2`, in columns) for `HIER == 2`.
    AR_ROUNDS: tuple[
        int, ...
    ]  # Active round indices (`(0,)` .. `tuple(range(N_HIER3))`).
    AR_PEERS: int  # Remote peer DMA descriptors per round per slot.
    N_HIER3: int  # Number of butterfly rounds (`max(1, log2(R))`) for `HIER == 3`.


def wide_params(R: int, rows: int, H: int, hier: int = 0, rsag: bool = False) -> CommParams:
    """CommParams of the wide [rows, H] payload (WAR) for the given mode."""
    rsag = rsag and hier == 0
    rounds = (
        tuple(range(R.bit_length() - 1))
        if hier == 3
        else ((0, 1, 2) if hier == 2 else ((0, 1) if (rsag or hier == 1) else (0,)))
    )
    return CommParams(
        R=R, B=rows, MR=rows, H=H, PR=rows, PC=H, HPC=1, HIER=hier, RSAG=rsag, WAR=True,
        AR_R=rows, AR_C=H, CW=H // R, HC2=H // 2, AR_ROUNDS=rounds,
        AR_PEERS=1 if hier == 3 else (3 if hier in (1, 2) else R - 1),
        N_HIER3=max(1, R.bit_length() - 1),
    )


def ring_scratch(cp: CommParams) -> dict[str, Any]:
    """Send/recv buffers and DMA semaphores every all-reduce mode allocates."""
    R, HIER, RSAG, AR_R, AR_C = cp.R, cp.HIER, cp.RSAG, cp.AR_R, cp.AR_C
    CW, HC2, N_HIER3 = cp.CW, cp.HC2, cp.N_HIER3
    return {
        "send": pltpu.VMEM(
            (N_HIER3, 2, AR_R, AR_C)
            if HIER == 3
            else (2, 2, AR_R, HC2)
            if HIER == 2
            else (2, R, AR_R, CW)
            if RSAG
            else (2, AR_R, AR_C),
            BF16,
        ),
        "recv": pltpu.VMEM(
            (N_HIER3, 2, 2, AR_R, AR_C)
            if HIER == 3
            else (2, 2, AR_R, HC2)
            if HIER == 2
            else (2, 2, AR_R, AR_C)
            if HIER == 1
            else (2, R, AR_R, CW)
            if RSAG
            else (2, R, AR_R, AR_C),
            BF16,
        ),
        "ar_ssem": pltpu.SemaphoreType.DMA((len(cp.AR_ROUNDS), 2, cp.AR_PEERS)),
        "ar_rsem": pltpu.SemaphoreType.DMA((len(cp.AR_ROUNDS), 2, cp.AR_PEERS)),
    }


def stage_scratch(cp: CommParams) -> dict[str, Any]:
    """Extra all-gather and second-stage buffers of the RS+AG and hier=1/2 modes."""
    R, AR_R, AR_C, CW, HC2 = cp.R, cp.AR_R, cp.AR_C, cp.CW, cp.HC2
    if cp.RSAG:
        return {
            "ag_send": pltpu.VMEM((2, AR_R, CW), BF16),
            "ag_recv": pltpu.VMEM((2, R, AR_R, CW), BF16),
        }
    if cp.HIER == 1:
        return {
            "ag_send": pltpu.VMEM((2, AR_R, AR_C), BF16),
            "ag_recv": pltpu.VMEM((2, 4, AR_R, AR_C), BF16),
        }
    if cp.HIER == 2:
        return {
            "ag_send": pltpu.VMEM((2, AR_R, HC2), BF16),
            "ag_recv": pltpu.VMEM((2, 4, AR_R, HC2), BF16),
            "s2_send": pltpu.VMEM((2, AR_R, HC2), BF16),
            "s2_recv": pltpu.VMEM((2, 2, AR_R, HC2), BF16),
        }
    return {}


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

    def ar_copies(self, slot, rnd_i: int):
        """Remote copy descriptors for round `rnd_i` on double-buffer `slot`."""
        cp, scr, me = self.cp, self.scr, self.me
        HIER, RSAG, R = cp.HIER, cp.RSAG, cp.R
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
            elif HIER == 2:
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
