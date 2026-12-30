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
"""`CommParams` and the all-reduce scratch shapes derived from tiles and rank count."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jax.experimental.pallas import tpu as pltpu

from ..errors import MegakernelConfigError
from ..exec_spec import ExecSpec, Tiles
from ..ops import BF16, col_chunk, round_up

# Collective mode numbers for 2D-torus and exact-width all-reduce.
HIER_AR2D: int = 4
HIER_EXACT_WIDTH: int = 5
AR2D_TILE_ROWS: int = 16  # bf16 packed tile height required by Mosaic TPU v7x DMA


def ar2d_row_dims(ar_r: int) -> tuple[int, int, int, int]:
    """Return `(rh, ar_r_p, rq, rh_p)` row-split sizes aligned to `AR2D_TILE_ROWS`."""
    rh = round_up((ar_r + 1) // 2, AR2D_TILE_ROWS)
    rq = round_up((rh + 1) // 2, AR2D_TILE_ROWS)
    return rh, 2 * rh, rq, 2 * rq


def ar2d_rows_ok(ar_r: int, ar2d_any16: bool) -> bool:
    """True when `ar_r` satisfies HIER_AR2D row alignment (`%64` or `>=32, %16`)."""
    return (ar_r >= 32 and ar_r % 16 == 0) if ar2d_any16 else (ar_r % 64 == 0)


@dataclass(frozen=True)
class CommParams:
    """Core all-reduce and inter-rank collective parameters.

    Supported `HIER` modes (`comm_params`):
    - `HIER == 0`: flat ring (`RSAG=False`, 1 round) or 2-round reduce-scatter +
      all-gather (`RSAG=True`), accepted for any power-of-two `R >= 1`.
    - `HIER == 1`: 2-stage 8-rank pair-reduce + 4-way all-gather (`R == 8`).
    - `HIER == 2`: 3-stage 8-rank half-column pair-reduce + 4-way all-gather +
      pair all-gather (`R == 8`, requires `HC2 % 128 == 0`).
    - `HIER == 3`: `N_HIER3 = log2(R)`-round full-payload recursive-doubling
      butterfly, accepted for any power-of-two `R >= 2`.
    - `HIER == 4` (`HIER_AR2D`): 2D-torus AR2D all-reduce (`R == 8`,
      `AR_C % 512 == 0`, `AR_R % 64 == 0` or `AR_R >= 32, AR_R % 16 == 0` with
      `ar2d_any16`).
    - `HIER == 5` (`HIER_EXACT_WIDTH`): uneven 2-round RS+AG splitting
      `AR_C // 128` tiles across any power-of-two `R >= 2` ranks with zero
      column padding.
    - `HIER == 6`: 3-level TPU7x torus-factored RS+AG (`2` intra-chip x `4`
      XY-plane x `NH = R // 8` Z-axis hosts), accepted for `R in (8, 16, 32)`
      (`4` rounds at `R == 8`, `5` at `R == 16`, `6` at `R == 32`; requires
      `AR_C` to be a positive multiple of `8 * 128` for `R <= 16` and `32 * 128`
      for `R == 32`).
    """

    R: int  # Number of tensor-parallel ranks in the mesh.
    B: int  # Active token rows per rank before folding.
    MR: int  # Per-rank padded token rows (`round_up(M, 8*mb8)`).
    H: int  # Full hidden dimension (columns).
    PR: int  # Folded payload rows (`round_up(B * HPC, 16)`) when `WAR=False`.
    PC: int  # Folded payload column chunk width (`H // HPC`) when `WAR=False`.
    HPC: int  # Number of column chunks (`H // PC`) folded into rows when `WAR=False`.
    HIER: int  # Collective topology mode (`0`, `1`, `2`, `3`, `4`, `5`, or `6`).
    RSAG: bool  # True when `HIER == 0` uses 2-round reduce-scatter + all-gather.
    WAR: bool  # True when payload stays wide `[MR, H]` instead of folded `[PR, PC]`.
    AR_R: int  # All-reduce buffer row count (`MR` if `WAR` else `PR`, in rows).
    AR_C: int  # All-reduce buffer column width (`H` if `WAR` else `PC`, in columns).
    CW: int  # Per-rank column slice width (`AR_C // R`, or ceil width for `HIER == 5`).
    HC2: int  # Half-column width (`AR_C // 2`, in columns) for `HIER in (2, 4, 6)`.
    AR_ROUNDS: tuple[int, ...]  # Active round indices (`(0,)` .. `tuple(range(10))`).
    AR_PEERS: int  # Remote peer DMA descriptors per round per slot.
    N_HIER3: int  # Butterfly depth (`max(1, log2(R))`) for `HIER == 3`.
    AR2D_SINGLE_SLOT: bool = False  # 1-slot buffers/sems for synchronous HIER=4 AR2D.


def comm_params(
    ex: ExecSpec,
    tiles: Tiles,
    H: int,
    PR: int | None = None,
    PC: int | None = None,
) -> CommParams:
    """Derive the all-reduce mode, payload layout, rounds, and peers for `ex`."""
    R, B, MR = ex.R, ex.B, ex.MR
    if PC is None:
        PC = col_chunk(H)
    if H % PC != 0:
        raise MegakernelConfigError(
            f"all-reduce width H={H} must be divisible by column chunk PC={PC}"
        )
    HPC = H // PC
    if PR is None:
        PR = round_up(B * HPC, 16)
    elif PR < B * HPC:
        raise MegakernelConfigError(
            f"all-reduce folded rows PR={PR} must be >= B * HPC = {B * HPC} "
            f"(B={B}, HPC={HPC})"
        )
    HIER = tiles.hier if R > 1 else 0
    RSAG = tiles.rsag and R > 1 and HIER == 0
    hier6_div = 8 if R <= 16 else R
    hier6_align = hier6_div * 128
    ar2d_any16 = bool(tiles.ar2d_any16)
    ar2d_wide_ok = H % 512 == 0 and ar2d_rows_ok(MR, ar2d_any16)
    ar2d_fold_ok = PC % 512 == 0 and ar2d_rows_ok(PR, ar2d_any16)
    if tiles.war < 0:
        if HIER == HIER_AR2D and ar2d_wide_ok != ar2d_fold_ok:
            WAR = ar2d_wide_ok
        else:
            WAR = (
                ex.WIDE
                or MR * H <= PR * PC
                or (RSAG and (PC // R) % 128 != 0)
                or (HIER == HIER_AR2D and not ar2d_fold_ok)
                or (HIER == HIER_EXACT_WIDTH and (PC % 128 != 0 or PC // 128 < R))
                or (HIER == 6 and (PC <= 0 or PC % hier6_align != 0))
            )
    else:
        WAR = bool(tiles.war)
    AR_R = MR if WAR else PR
    AR_C = H if WAR else PC
    HC2 = AR_C // 2
    N_HIER3 = max(1, R.bit_length() - 1)
    pow2_r = R >= 1 and (R & (R - 1)) == 0
    valid_mode = HIER in (0, 1, 2, 3, HIER_EXACT_WIDTH, HIER_AR2D, 6) and (
        (HIER == 0 and pow2_r)
        or (HIER in (1, 2, HIER_AR2D) and R == 8)
        or (HIER == 3 and R >= 2 and pow2_r)
        or (HIER == HIER_EXACT_WIDTH and R >= 2 and pow2_r)
        or (HIER == 6 and R in (8, 16, 32))
    )
    if not valid_mode:
        raise MegakernelConfigError(f"unsupported all-reduce mode: hier={HIER}, R={R}")
    if HIER == HIER_EXACT_WIDTH:
        if AR_C % 128 != 0 or AR_C // 128 < R:
            raise MegakernelConfigError(
                f"hier={HIER_EXACT_WIDTH} requires AR_C={AR_C} divisible by 128 "
                f"and AR_C // 128 >= R={R}"
            )
        base, extra = divmod(AR_C // 128, R)
        CW = 128 * (base + int(extra > 0))
    else:
        CW = AR_C // R
    if RSAG and CW % 128 != 0:
        raise MegakernelConfigError(
            f"all-reduce slice width CW={CW} (AR_C={AR_C}, R={R}) "
            "must be a multiple of 128"
        )
    if HIER == 6 and (AR_C <= 0 or AR_C % hier6_align != 0):
        raise MegakernelConfigError(
            f"hier=6 requires AR_C={AR_C} (R={R}) to be a positive multiple of "
            f"{hier6_align}"
        )
    if HIER == 2 and HC2 % 128 != 0:
        raise MegakernelConfigError(f"hier=2 requires HC2={HC2} divisible by 128")
    nh = R // 8
    n_hier6_rounds = 4 if nh == 1 else (5 if nh == 2 else 6)
    if HIER == HIER_AR2D and (AR_C % 512 != 0 or not ar2d_rows_ok(AR_R, ar2d_any16)):
        raise MegakernelConfigError(
            f"hier={HIER_AR2D} requires R=8, AR_C={AR_C} % 512 == 0, and "
            f"AR_R={AR_R} aligned (ar2d_any16={ar2d_any16})"
        )
    AR_ROUNDS = (
        tuple(range(10))
        if HIER == HIER_AR2D
        else (0, 1)
        if HIER == HIER_EXACT_WIDTH
        else tuple(range(n_hier6_rounds))
        if HIER == 6
        else tuple(range(N_HIER3))
        if HIER == 3
        else ((0, 1, 2) if HIER == 2 else ((0, 1) if (RSAG or HIER == 1) else (0,)))
    )
    AR_PEERS = (
        1
        if HIER in (3, HIER_AR2D)
        else R
        if HIER == HIER_EXACT_WIDTH
        else (3 if HIER in (1, 2, 6) else max(R - 1, 1))
    )
    return CommParams(
        R=R,
        B=B,
        MR=MR,
        H=H,
        PR=PR,
        PC=PC,
        HPC=HPC,
        HIER=HIER,
        RSAG=RSAG,
        WAR=WAR,
        AR_R=AR_R,
        AR_C=AR_C,
        CW=CW,
        HC2=HC2,
        AR_ROUNDS=AR_ROUNDS,
        AR_PEERS=AR_PEERS,
        N_HIER3=N_HIER3,
        AR2D_SINGLE_SLOT=(HIER == HIER_AR2D and bool(tiles.ar2d_single_slot)),
    )


def ring_scratch(cp: CommParams) -> dict[str, Any]:
    """Send/recv buffers and DMA semaphores every all-reduce mode allocates."""
    R, HIER, RSAG, AR_R, AR_C = cp.R, cp.HIER, cp.RSAG, cp.AR_R, cp.AR_C
    CW, HC2, N_HIER3 = cp.CW, cp.HC2, cp.N_HIER3
    _, ar2d_arp, _, _ = ar2d_row_dims(AR_R) if HIER == HIER_AR2D else (0, AR_R, 0, 0)
    ar2d_slots = 1 if (HIER == HIER_AR2D and cp.AR2D_SINGLE_SLOT) else 2
    return {
        "send": pltpu.VMEM(
            (N_HIER3, 2, AR_R, AR_C)
            if HIER == 3
            else (ar2d_slots, 2, ar2d_arp, HC2)
            if HIER == HIER_AR2D
            else (2, 2, AR_R, HC2)
            if HIER in (2, 6)
            else (2, AR_R, AR_C)
            if HIER == HIER_EXACT_WIDTH
            else (2, R, AR_R, CW)
            if RSAG
            else (2, AR_R, AR_C),
            BF16,
        ),
        "recv": pltpu.VMEM(
            (N_HIER3, 2, 2, AR_R, AR_C)
            if HIER == 3
            else (ar2d_slots, AR_R, HC2)
            if HIER == HIER_AR2D
            else (2, R, AR_R, CW)
            if HIER == HIER_EXACT_WIDTH
            else (2, 2, AR_R, HC2)
            if HIER in (2, 6)
            else (2, 2, AR_R, AR_C)
            if HIER == 1
            else (2, R, AR_R, CW)
            if RSAG
            else (2, R, AR_R, AR_C),
            BF16,
        ),
        "ar_ssem": pltpu.SemaphoreType.DMA(
            (len(cp.AR_ROUNDS), ar2d_slots, cp.AR_PEERS)
        ),
        "ar_rsem": pltpu.SemaphoreType.DMA(
            (len(cp.AR_ROUNDS), ar2d_slots, cp.AR_PEERS)
        ),
    }


def stage_scratch(cp: CommParams) -> dict[str, Any]:
    """Extra all-gather and second-stage buffers of the RS+AG and hier modes."""
    R, AR_R, AR_C, CW, HC2 = cp.R, cp.AR_R, cp.AR_C, cp.CW, cp.HC2
    if cp.HIER == 6:
        qw = AR_C // 8
        nh = R // 8
        out: dict[str, Any] = {
            "ag_send": pltpu.VMEM((2, AR_R, HC2), BF16),
            "ag_recv": pltpu.VMEM((2, 4, AR_R, qw), BF16),
            "s2_send": pltpu.VMEM((2, AR_R, HC2), BF16),
            "s2_recv": pltpu.VMEM((2, 2, AR_R, HC2), BF16),
        }
        if nh > 1:
            out["z_send"] = pltpu.VMEM((2, AR_R, qw), BF16)
            out["z_recv"] = pltpu.VMEM((2, nh, AR_R, CW if nh > 2 else qw), BF16)
        if nh > 2:
            out["z_out"] = pltpu.VMEM((2, AR_R, qw), BF16)
        return out
    if cp.RSAG:
        return {
            "ag_send": pltpu.VMEM((2, AR_R, CW), BF16),
            "ag_recv": pltpu.VMEM((2, R, AR_R, CW), BF16),
        }
    if cp.HIER == HIER_EXACT_WIDTH:
        return {
            "ag_send": pltpu.VMEM((2, AR_R, CW), BF16),
            "ag_recv": pltpu.VMEM((2, AR_R, AR_C), BF16),
        }
    if cp.HIER == HIER_AR2D:
        nslots = 1 if cp.AR2D_SINGLE_SLOT else 2
        part = AR_C // 4
        _, ar_r_p, rq, rh_p = ar2d_row_dims(AR_R)
        return {
            "ag_send": pltpu.VMEM((nslots, ar_r_p, HC2), BF16),
            "ag_recv": pltpu.VMEM((nslots, 2, AR_R, HC2), BF16),
            "s2_send": pltpu.VMEM((nslots, 4, rh_p, part), BF16),
            "s2_recv": pltpu.VMEM((nslots, 2, rq, part), BF16),
            "ar2d_bf": pltpu.VMEM((nslots, 2, rh_p, part), BF16),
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
