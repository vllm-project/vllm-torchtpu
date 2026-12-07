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
"""3-level torus-factored RS+AG (`hier=6`) helpers for `AllReduceRing`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..ops import BF16, F32
from .params import CommParams


def ar_copies_hier6(
    cp: CommParams,
    scr: dict[str, Any],
    me: Any,
    slot: Any,
    rnd_i: int,
) -> list[Any]:
    """Remote copies for 3-level torus RS+AG (`HIER == 6`) round `rnd_i`."""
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


def allreduce_hier6(
    cp: CommParams,
    scr: dict[str, Any],
    me: Any,
    sc: Callable[..., Any],
    ar_round: Callable[[Any, int], None],
    slot: Any,
    c_idx: Any,
) -> Any:
    """Execute 3-level torus RS+AG (`2` intra-chip x `4` XY x `NH` Z hosts)."""
    nh = cp.R // 8
    qw, zw = cp.AR_C // 8, cp.CW
    chip = lax.rem(me // 2, 4)
    c_lo = pl.multiple_of(chip * qw, qw)
    xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
    recv = scr["recv"]
    ag_send, ag_recv = scr["ag_send"], scr["ag_recv"]
    s2_send, s2_recv = scr["s2_send"], scr["s2_recv"]
    with sc("ar_sum"):
        ag_send[slot] = (recv[slot, 0].astype(F32) + recv[slot, 1].astype(F32)).astype(
            BF16
        )
        ag_recv[slot, chip] = ag_send[slot, :, pl.ds(c_lo, qw)]
    with sc("ar_comm"):
        ar_round(slot, 1)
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
            ar_round(slot, 2)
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
            ar_round(slot, 2)
        with sc("ar_sum"):
            z_out[slot, :, pl.ds(z_lo, zw)] = jnp.sum(
                z_recv[slot].astype(F32), axis=0
            ).astype(BF16)
        with sc("ar_comm"):
            ar_round(slot, 3)
        with sc("ar_sum"):
            s2_send[slot, :, pl.ds(c_lo, qw)] = z_out[slot]
    with sc("ar_comm"):
        ar_round(slot, xy_ag_rnd)
    with sc("ar_sum"):
        s2_recv[slot, c_idx] = s2_send[slot]
    with sc("ar_comm"):
        ar_round(slot, xy_ag_rnd + 1)
    with sc("ar_sum"):
        return jnp.concatenate([s2_recv[slot, 0], s2_recv[slot, 1]], axis=-1).astype(
            F32
        )
