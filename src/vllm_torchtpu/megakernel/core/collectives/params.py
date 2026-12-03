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
    - `HIER == 6`: 3-level TPU7x torus-factored RS+AG (`2` intra-chip x `4`
      XY-plane x `NH = R // 8` Z-axis hosts), accepted for `R in (8, 16, 32)`
      (`4` rounds at `R == 8`, `5` at `R == 16`, `6` at `R == 32`; requires
      `AR_C` to be a positive multiple of `8 * 128` for `R <= 16` and `32 * 128`
      for `R == 32`). Modes `4` and `5` are reserved for E7 collectives.
    """

    R: int  # Number of tensor-parallel ranks in the mesh.
    B: int  # Active token rows per rank before folding.
    MR: int  # Per-rank padded token rows (`round_up(M, 8*mb8)`).
    H: int  # Full hidden dimension (columns).
    PR: int  # Folded payload rows (`round_up(B * HPC, 16)`) when `WAR=False`.
    PC: int  # Folded payload column chunk width (`H // HPC`) when `WAR=False`.
    HPC: int  # Number of column chunks (`H // PC`) folded into rows when `WAR=False`.
    HIER: int  # Collective topology mode (`0`, `1`, `2`, `3`, or `6`).
    RSAG: bool  # True when `HIER == 0` uses 2-round reduce-scatter + all-gather.
    WAR: bool  # True when payload stays wide `[MR, H]` instead of folded `[PR, PC]`.
    AR_R: int  # All-reduce buffer row count (`MR` if `WAR` else `PR`, in rows).
    AR_C: int  # All-reduce buffer column width (`H` if `WAR` else `PC`, in columns).
    CW: int  # Per-rank column slice width (`AR_C // R`) for `RSAG` / `HIER == 6`.
    HC2: int  # Half-column width (`AR_C // 2`, in columns) for `HIER in (2, 6)`.
    AR_ROUNDS: tuple[
        int, ...
    ]  # Active round indices (`(0,)` .. `tuple(range(N_HIER3))`).
    AR_PEERS: int  # Remote peer DMA descriptors per round per slot.
    N_HIER3: int  # Butterfly depth (`max(1, log2(R))`) for `HIER == 3`.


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
    WAR = (
        (
            ex.WIDE
            or MR * H <= PR * PC
            or (RSAG and (PC // R) % 128 != 0)
            or (HIER == 6 and (PC <= 0 or PC % hier6_align != 0))
        )
        if tiles.war < 0
        else bool(tiles.war)
    )
    AR_R = MR if WAR else PR
    AR_C = H if WAR else PC
    CW = AR_C // R
    HC2 = AR_C // 2
    N_HIER3 = max(1, R.bit_length() - 1)
    pow2_r = R >= 1 and (R & (R - 1)) == 0
    valid_mode = HIER in (0, 1, 2, 3, 6) and (
        (HIER == 0 and pow2_r)
        or (HIER in (1, 2) and R == 8)
        or (HIER == 3 and R >= 2 and pow2_r)
        or (HIER == 6 and R in (8, 16, 32))
    )
    if not valid_mode:
        raise MegakernelConfigError(f"unsupported all-reduce mode: hier={HIER}, R={R}")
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
    AR_ROUNDS = (
        tuple(range(n_hier6_rounds))
        if HIER == 6
        else tuple(range(N_HIER3))
        if HIER == 3
        else ((0, 1, 2) if HIER == 2 else ((0, 1) if (RSAG or HIER == 1) else (0,)))
    )
    AR_PEERS = 1 if HIER == 3 else (3 if HIER in (1, 2, 6) else max(R - 1, 1))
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
            if HIER in (2, 6)
            else (2, R, AR_R, CW)
            if RSAG
            else (2, AR_R, AR_C),
            BF16,
        ),
        "recv": pltpu.VMEM(
            (N_HIER3, 2, 2, AR_R, AR_C)
            if HIER == 3
            else (2, 2, AR_R, HC2)
            if HIER in (2, 6)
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
    """Extra all-gather and second-stage buffers of RS+AG and hier=1/2/6 modes."""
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
