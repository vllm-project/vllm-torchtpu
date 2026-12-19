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
"""All-reduce of a sublayer-width `[MB, h]` partial for hyper-connection blocks.

The core ring reduces `[MB, g.H]`, the full residual width. A hyper-connection
sublayer produces an `h = g.H / NHC` wide partial, so its blocks share one
`AllReduceRing` instance built over `h` with its own `hc_`-prefixed buffers.
The payload is always unfolded (`[MR, h]`).
"""

from __future__ import annotations

from typing import Any

from jax.experimental.pallas import tpu as pltpu

from ...collectives import (
    HIER_AR2D,
    HIER_EXACT_WIDTH,
    AllReduceRing,
    ar2d_row_dims,
    ar2d_rows_ok,
)
from ...dma.vmem import CommParams
from ...exec_spec import ExecSpec
from ...ops import BF16
from ...spec import ScratchReq

_RING_ATTR = "_hc_ring"
_DRAINED_ATTR = "_hc_ring_drained"
_BUF_NAMES = (
    "send",
    "recv",
    "ar_ssem",
    "ar_rsem",
    "ag_send",
    "ag_recv",
    "s2_send",
    "s2_recv",
    "ar2d_bf",
)


def hc_fold(ex: ExecSpec, h: int) -> int:
    """Column chunks the `[B, h]` payload folds into when `B < MR` (`MR = B x fold`
    rows of `h / fold` lanes): only the valid rows travel; 1 = unfolded `[MR, h]`."""
    B, MR = ex.B, ex.MR
    if B >= MR or MR % B or h % (MR // B) or (h // (MR // B)) % 128:
        return 1
    return MR // B


def hc_comm_params(ex: ExecSpec, h: int) -> CommParams:
    """`CommParams` of the `[MR, h]` all-reduce over `ex.R` ranks, folded to
    `[MR, h / f]` when the bucket has fewer valid rows than payload rows (`hc_fold`)."""
    R = ex.R
    tiles = ex.resolved_tiles
    fold = hc_fold(ex, h)
    pc = h // fold
    hier = tiles.hier if R > 1 else 0
    if hier == HIER_AR2D and not (
        R == 8 and pc % 512 == 0 and ar2d_rows_ok(ex.MR, bool(tiles.ar2d_any16))
    ):
        hier = (
            HIER_EXACT_WIDTH
            if (R >= 2 and pc % 128 == 0 and pc // 128 >= R)
            else (2 if (R == 8 and (pc // 2) % 128 == 0) else 0)
        )
    if hier == HIER_EXACT_WIDTH and not (R >= 2 and pc % 128 == 0 and pc // 128 >= R):
        hier = 2 if (R == 8 and (pc // 2) % 128 == 0) else 0
    if hier in (1, 2) and R != 8:
        hier = 0
    if hier == 2 and (pc // 2) % 128 != 0:
        hier = 1
    n_hier3 = max(1, R.bit_length() - 1)
    rounds = (
        tuple(range(10))
        if hier == HIER_AR2D
        else (0, 1)
        if hier == HIER_EXACT_WIDTH
        else tuple(range(n_hier3))
        if hier == 3
        else ((0, 1, 2) if hier == 2 else ((0, 1) if hier == 1 else (0,)))
    )
    peers = (
        1
        if hier in (3, HIER_AR2D)
        else R
        if hier == HIER_EXACT_WIDTH
        else (3 if hier in (1, 2) else max(R - 1, 1))
    )
    if hier == HIER_EXACT_WIDTH:
        base, extra = divmod(pc // 128, R)
        cw = 128 * (base + int(extra > 0))
    else:
        cw = pc // R
    return CommParams(
        R=R,
        B=ex.B,
        MR=ex.MR,
        H=h,
        PR=ex.MR,
        PC=pc,
        HPC=fold,
        HIER=hier,
        RSAG=False,
        WAR=fold == 1,
        AR_R=ex.MR,
        AR_C=pc,
        CW=cw,
        HC2=pc // 2,
        AR_ROUNDS=rounds,
        AR_PEERS=peers,
        N_HIER3=n_hier3,
        AR2D_SINGLE_SLOT=(hier == HIER_AR2D and bool(tiles.ar2d_single_slot)),
    )


def hc_comm_scratch(ex: ExecSpec, h: int) -> list[ScratchReq]:
    """Persistent `hc_*` buffers of the shared sublayer all-reduce ring."""
    cp = hc_comm_params(ex, h)
    R, AR_R, AR_C, HC2, CW = cp.R, cp.AR_R, cp.AR_C, cp.HC2, cp.CW
    n_rounds, peers = len(cp.AR_ROUNDS), cp.AR_PEERS
    if cp.HIER == 3:
        send = (cp.N_HIER3, 2, AR_R, AR_C)
        recv = (cp.N_HIER3, 2, 2, AR_R, AR_C)
    elif cp.HIER == HIER_AR2D:
        nslots = 1 if cp.AR2D_SINGLE_SLOT else 2
        _, ar_r_p, _, _ = ar2d_row_dims(AR_R)
        send, recv = (nslots, 2, ar_r_p, HC2), (nslots, AR_R, HC2)
    elif cp.HIER == HIER_EXACT_WIDTH:
        send, recv = (2, AR_R, AR_C), (2, R, AR_R, CW)
    elif cp.HIER == 2:
        send, recv = (2, 2, AR_R, HC2), (2, 2, AR_R, HC2)
    elif cp.HIER == 1:
        send, recv = (2, AR_R, AR_C), (2, 2, AR_R, AR_C)
    else:
        send, recv = (2, AR_R, AR_C), (2, R, AR_R, AR_C)
    sem_slots = 1 if (cp.HIER == HIER_AR2D and cp.AR2D_SINGLE_SLOT) else 2
    reqs = [
        ScratchReq("hc_send", pltpu.VMEM(send, BF16)),
        ScratchReq("hc_recv", pltpu.VMEM(recv, BF16)),
        ScratchReq(
            "hc_ar_ssem", pltpu.SemaphoreType.DMA((n_rounds, sem_slots, peers))
        ),
        ScratchReq(
            "hc_ar_rsem", pltpu.SemaphoreType.DMA((n_rounds, sem_slots, peers))
        ),
    ]
    if cp.HIER == HIER_EXACT_WIDTH:
        reqs += [
            ScratchReq("hc_ag_send", pltpu.VMEM((2, AR_R, CW), BF16)),
            ScratchReq("hc_ag_recv", pltpu.VMEM((2, AR_R, AR_C), BF16)),
        ]
    elif cp.HIER == HIER_AR2D:
        nslots = 1 if cp.AR2D_SINGLE_SLOT else 2
        part = AR_C // 4
        _, ar_r_p, rq, rh_p = ar2d_row_dims(AR_R)
        reqs += [
            ScratchReq("hc_ag_send", pltpu.VMEM((nslots, ar_r_p, HC2), BF16)),
            ScratchReq("hc_ag_recv", pltpu.VMEM((nslots, 2, AR_R, HC2), BF16)),
            ScratchReq("hc_s2_send", pltpu.VMEM((nslots, 4, rh_p, part), BF16)),
            ScratchReq("hc_s2_recv", pltpu.VMEM((nslots, 2, rq, part), BF16)),
            ScratchReq("hc_ar2d_bf", pltpu.VMEM((nslots, 2, rh_p, part), BF16)),
        ]
    elif cp.HIER == 1:
        reqs += [
            ScratchReq("hc_ag_send", pltpu.VMEM((2, AR_R, AR_C), BF16)),
            ScratchReq("hc_ag_recv", pltpu.VMEM((2, 4, AR_R, AR_C), BF16)),
        ]
    elif cp.HIER == 2:
        reqs += [
            ScratchReq("hc_ag_send", pltpu.VMEM((2, AR_R, HC2), BF16)),
            ScratchReq("hc_ag_recv", pltpu.VMEM((2, 4, AR_R, HC2), BF16)),
            ScratchReq("hc_s2_send", pltpu.VMEM((2, AR_R, HC2), BF16)),
            ScratchReq("hc_s2_recv", pltpu.VMEM((2, 2, AR_R, HC2), BF16)),
        ]
    return reqs


def hc_ring(ctx: Any, h: int) -> AllReduceRing:
    """The kernel-wide sublayer ring, created on first use and cached on `ctx`."""
    ring = getattr(ctx, _RING_ATTR, None)
    if ring is None:
        scr = {n: ctx.scr["hc_" + n] for n in _BUF_NAMES if "hc_" + n in ctx.scr}
        ring = AllReduceRing(
            hc_comm_params(ctx.ex, h), scr, ctx.me, skip=ctx.skip, sc=ctx.sc
        )
        setattr(ctx, _RING_ATTR, ring)
    return ring


def hc_drain(ctx: Any) -> None:
    """Wait for the ring's outstanding sends once per kernel."""
    ring = getattr(ctx, _RING_ATTR, None)
    if ring is None or getattr(ctx, _DRAINED_ATTR, False):
        return
    ring.drain_sends()
    setattr(ctx, _DRAINED_ATTR, True)
