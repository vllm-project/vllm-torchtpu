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
"""`MoEModule` build-time parameters and tunables."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar

from ...errors import MegakernelConfigError
from ...exec_spec import ExecSpec, NumericsClass, register_debug, register_tunables
from ...ops import col_chunk, round_up

logger = logging.getLogger(__name__)

# Row-bucketed experts (`row_bucket`): rows of the small block (one bf16 sublane tile).
RB_SMALL = 16
# Sentinel first-pick position of an expert no row picked (`dedup_vec`); exact in f32.
DEDUP_BIG = 1 << 20


@dataclass(frozen=True)
class MoEParams:
    """Module-owned build-time parameters for `MoEModule`."""

    H: int
    E: int
    TOPK: int
    IR: int
    ISR: int
    ER: int
    EW: int
    EXTRA: int
    CH: int
    T13: int
    T2: int
    TE: int
    NBE: int
    NSS: int
    PIPE: bool
    PIPE_EP: bool
    LAZY_MOE: bool
    N_MOE: int
    ECOPY: bool
    moe_tp: bool
    stack_e: bool
    topk_packed: bool
    topk_lanes: bool
    # Resolved vectorized routing flag (`MoETunables.route_vec` gated by static
    # preconditions in `derive_moe_params`).
    route_vec: bool
    r2_direct_store: bool
    unroll: bool
    # Paired expert-ring releases + unrolled refill loop (unrolled / PIPE_EP
    # expert paths) for buckets up to `MoETunables.moe_group_rows` rows.
    group_rel: bool
    ecopy_opt: int
    eps: float
    zero_centered_norm: bool
    sh13_scaled: bool = True
    sh2_scaled: bool = True
    # Resolved `MoETunables.dedup_vec` (EP `dedup_local` path, ER <= 128).
    dedup_vec: bool = False
    skip_pad: bool = False
    exact_width: bool = False
    local_wn: bool = False
    # Routed-row bucketing on the PIPE_EP expert path (`MoETunables.row_bucket`,
    # resolved): each expert's matmuls run on its gathered routed rows, in one
    # `rb_small`-row block or in `rb_chunk`-row chunks.
    RB: bool = False
    rb_small: int = RB_SMALL
    rb_chunk: int = 16
    RB_HOIST: bool = False
    fp4_experts: bool = False
    kern_route_vec: bool = False


@dataclass(frozen=True)
class MoETunables:
    """`MoEModule` knobs (`Tiles.modules["moe"]`); `NUMERICS` classes each field."""

    pipe: bool = True  # Software-pipeline single-tile experts
    topk: bool = True  # One-reduction top-k picks on packed (value, lane) keys
    ecopy_opt: int = 0  # Redundant expert dedup optimization (0 or 1)
    # Unrolled / PIPE_EP experts: paired ring releases + unrolled refills up to
    # this many rows
    moe_group_rows: int = 40
    # Opt-in performance flags (off by default; named profiles turn them on).
    pipe_ep: bool = False  # Software-pipeline EP experts with T13 == 2 * T2
    r2_direct_store: bool = False  # Direct VMEM store on r2 tile 0
    # Vectorized MXU expert route packing (a distinct routing/Po2C policy that
    # supersedes `ecopy_opt` whenever its static gate in `derive_moe_params`
    # holds; resolved into `MoEParams.route_vec`)
    route_vec: bool = False
    topk_lanes: bool = False  # Batcher odd-even top-k on lanes for E >= 128
    moe_unroll: bool = False  # Unrolled expert tile loops + grouped expert refills
    # Vectorized first-appearance dedup of routed experts (EP `dedup_local`, ER <= 128).
    dedup_vec: bool = False
    # Skip padded suffix rows (`row >= moe_valid_rows[0]`) in router weights,
    # gate, and dedup. Assumes contiguous suffix padding (`[0, n_valid)` valid,
    # `[n_valid, B)` pad); use `ExecSpec.live_rows` for mid-batch pad rows.
    skip_pad: bool = False
    # Slice active `MR` rows in `PIPE_EP` when `MR < MB`.
    exact_width: bool = False
    # Rank-local 128-lane `wn` scratch and wcol scan on EP.
    local_wn: bool = False
    # PIPE_EP experts: gather each expert's routed rows into a 16-row block
    # (or 16/32-row chunks), run e13/e2 on those rows only, and scatter-add
    # weighted rows into `part`.
    row_bucket: bool = False
    # Hoist row-bucket gather row / small one-hot gather matrix outside the K-tile loop.
    rb_hoist: bool = False
    # Declare routed expert weights e13/e2 as float4_e2m1fn.
    fp4_experts: bool = False
    # Order-preserving vector pass on `hitv` for EP hit-list construction.
    kern_route_vec: bool = False

    # `exact`: moving the field keeps hidden states and caches bit-identical
    # (scheduling only); `approx`: changes or may change the arithmetic.
    NUMERICS: ClassVar[dict[str, NumericsClass]] = {
        "pipe": "approx",  # single-tile expert pipelining
        "topk": "approx",  # packed-key top-k
        "ecopy_opt": "approx",  # redundant-expert dispatch policy
        "moe_group_rows": "exact",  # paired expert-ring releases (scheduling)
        "pipe_ep": "approx",  # EP expert software pipeline
        "r2_direct_store": "approx",  # `=` instead of zero-fill + `+=` (signed zero)
        "route_vec": "approx",  # vectorized routing policy
        "topk_lanes": "approx",  # Batcher odd-even lane top-k
        "moe_unroll": "approx",  # unrolled expert tiles (not exact on TPU, bisect)
        "dedup_vec": "exact",  # same hit list and order as the scalar dedup
        "skip_pad": "approx",  # masks padded rows >= n_valid (exact on real rows)
        "exact_width": "approx",  # slices active MR rows when MR < MB
        "local_wn": "approx",  # rank-local 128-lane wn scratch/reduction on EP
        "row_bucket": "approx",  # routed-row blocks (bitwise up to signed zeros)
        "rb_hoist": "exact",  # hoist gather_mat/rbpreT load outside K-tile loop
        "fp4_experts": "approx",  # float4_e2m1fn routed expert weights
        "kern_route_vec": "exact",  # same hit list and order as scalar dedup_local
    }


@dataclass(frozen=True)
class MoEDebug:
    """`MoEModule` debug flags (`DebugOptions.modules["moe"]`), not tuning knobs.

    Each flag gates an optional kernel input: `forced_routing`
    routes from an external `rbias` HBM input `[L, M, E]` per rank instead of
    the router's probabilities (the expert weights still come from the
    router); `row_mask` builds the routed-expert list only from the rows whose
    `moe_rows` SMEM entry (`[B]` int32) is non-zero (every row still adds its
    weighted output of the experts in that list).
    """

    forced_routing: bool = False
    row_mask: bool = False


register_tunables("moe", MoETunables)
register_debug("moe", MoEDebug)

# `scr["seen"]` is `[8, 128]` int32 SMEM (zeroed from 8 VMEM rows of `hitv`).
MAX_SEEN_EXPERTS = 8 * 128
# Sentinel > every pick index (`B * TOPK < KERN_ROUTE_BIG`) for `kern_route_vec`.
KERN_ROUTE_BIG = 1 << 12

_TUNABLE_FALLBACK_LOGGED: set[tuple[Any, ...]] = set()


def _resolve_gated_tunable(
    name: str,
    requested: bool,
    checks: tuple[tuple[str, bool], ...],
    log_ctx: dict[str, Any],
) -> bool:
    """Resolve an opt-in tunable against static gates, logging once if disabled."""
    failed = [label for label, ok in checks if not ok]
    if requested and failed:
        log_key = (name, tuple(log_ctx.items()))
        if log_key not in _TUNABLE_FALLBACK_LOGGED:
            _TUNABLE_FALLBACK_LOGGED.add(log_key)
            details = ", ".join(f"{k}={v}" for k, v in log_ctx.items())
            logger.info(
                "MoETunables.%s=True disabled (failed: %s) for %s",
                name,
                ", ".join(failed),
                details,
            )
    return bool(requested and not failed)


def validate_moe_geometry(
    *,
    E: int,
    R: int,
    TOPK: int,
    IS: int,
    I: int,  # noqa: E741
    moe_tp: bool,
    e_slots: int,
) -> tuple[int, int, int, int]:
    """Validate MoE rank/expert/intermediate geometry and return `(er, isr, ir, ew)`."""
    if R <= 0:
        raise MegakernelConfigError(f"MoE R={R} must be >= 1")
    if E <= 0 or E % R != 0:
        raise MegakernelConfigError(f"MoE E={E} must be a positive multiple of R={R}")
    if TOPK <= 0 or min(E, 128) < TOPK:
        raise MegakernelConfigError(
            f"MoE TOPK={TOPK} must satisfy 1 <= TOPK <= min(E={E}, 128)"
        )
    if IS <= 0 or IS % R != 0:
        raise MegakernelConfigError(f"MoE IS={IS} must be a positive multiple of R={R}")
    if I <= 0 or (moe_tp and I % R != 0):
        raise MegakernelConfigError(
            f"MoE I={I} must be > 0"
            + (f" and divisible by R={R} when moe_tp=True" if moe_tp else "")
        )
    er = E // R
    isr = IS // R
    ir = I // R if moe_tp else I
    if e_slots < 0:
        raise MegakernelConfigError(f"e_slots={e_slots} must be >= 0")
    if moe_tp and e_slots not in (0, E):
        raise MegakernelConfigError(
            "moe_tp=True does not support redundant expert slots "
            f"(got e_slots={e_slots} for E={E})"
        )
    if not moe_tp and 0 < e_slots < er:
        raise MegakernelConfigError(
            f"e_slots={e_slots} must be 0 or >= ER={er} when moe_tp=False"
        )
    ew = e_slots if e_slots > 0 else (E if moe_tp else er)
    return er, isr, ir, ew


def derive_moe_params(
    g: Any,
    ex: ExecSpec,
    plan: Any,
    tt: MoETunables,
    dbg: MoEDebug,
    *,
    moe_tp: bool,
    e_slots: int,
    module_name: str = "moe",
    sh13_scaled: bool = True,
    sh2_scaled: bool = True,
) -> MoEParams:
    """Resolve `MoEParams` from model geometry, `ExecSpec`, and `StreamPlan`."""
    tiles = ex.resolve_tiles(g)
    moe_layers = plan.module_layer_counts.get(module_name, g.L)
    if moe_layers != g.L:
        raise MegakernelConfigError(
            f"MoEModule requires execution on every layer (got {moe_layers} "
            f"of L={g.L} layers)"
        )
    if tt.topk and not (g.E > 0 and (g.E - 1).bit_length() <= 9):
        raise MegakernelConfigError(
            "topk_packed requires 1 <= E <= 512 ((E - 1).bit_length() <= 9 "
            f"for 9-bit float32 mantissa packing), got E={g.E}"
        )
    if tt.ecopy_opt not in (0, 1):
        raise MegakernelConfigError(
            f"MoETunables.ecopy_opt must be 0 or 1, got {tt.ecopy_opt!r}"
        )
    er, isr, ir, ew = validate_moe_geometry(
        E=g.E,
        R=ex.R,
        TOPK=g.TOPK,
        IS=g.IS,
        I=g.I,
        moe_tp=moe_tp,
        e_slots=e_slots,
    )
    extra = ew - er
    if g.E % 128 != 0:
        raise MegakernelConfigError(f"Dimension E={g.E} must be a multiple of 128")
    if g.E > MAX_SEEN_EXPERTS:
        raise MegakernelConfigError(
            f"MoE E={g.E} exceeds seen-table capacity {MAX_SEEN_EXPERTS}"
        )
    if g.H <= 0 or g.H % 128 != 0:
        raise MegakernelConfigError(f"Dimension H={g.H} must be a multiple of 128")
    if isr % 128 != 0:
        raise MegakernelConfigError(
            f"Dimension ISR={isr} (IS={g.IS}, R={ex.R}) must be a multiple of 128"
        )
    if ir % 128 != 0:
        raise MegakernelConfigError(
            f"Dimension IR={ir} (I={g.I}, R={ex.R}, moe_tp={moe_tp}) "
            "must be a multiple of 128"
        )
    ch = col_chunk(g.H)
    assert g.H % ch == 0, (g.H, ch)
    t13, t2 = plan.nt["e13"], plan.nt["e2"]
    te = t13 + t2
    nbe = tiles.nbe
    nss = 3 + (nbe - 1) // te
    pipe = tt.pipe and t13 == 1 and t2 == 1
    pipe_ep = tt.pipe_ep and not pipe and t13 == 2 * t2 and nbe >= te and nbe % te == 0
    n_moe = plan.nt["router"] + plan.nt["sh13"] + plan.nt["sh2"]
    lazy_moe = tiles.lazy and n_moe <= tiles.nbd
    ecopy = not moe_tp and e_slots > er
    if dbg.row_mask and ecopy:
        raise MegakernelConfigError(
            "MoEDebug.row_mask requires identity expert placement "
            f"(got ecopy=True with moe_tp=False, e_slots={e_slots} > ER={er})"
        )
    live_rows = bool(getattr(ex, "live_rows", 0))
    if live_rows and ecopy:
        raise MegakernelConfigError(
            "ExecSpec.live_rows requires identity expert placement "
            f"(got e_slots={e_slots} > ER={er})"
        )
    if live_rows and dbg.row_mask:
        raise MegakernelConfigError(
            "ExecSpec.live_rows and MoEDebug.row_mask are exclusive row masks"
        )
    nb_picks = round_up(ex.B * g.TOPK, 128)
    route_vec = _resolve_gated_tunable(
        "route_vec",
        tt.route_vec,
        (
            ("ecopy", ecopy),  # redundant-expert placement table active
            ("E % 128 == 0", g.E % 128 == 0),  # 128-lane expert bitmask tiling
            ("(E >> 5) <= 256", (g.E >> 5) <= 256),  # bitmask rows fit 256-lane scratch
            ("E // 128 + 1 <= MR", g.E // 128 + 1 <= ex.MR),  # MROW + 1 <= MR scratch
            ("R * extra + R + 1 <= 128", ex.R * extra + ex.R + 1 <= 128),  # <=128 lanes
            ("nb_picks >= ER", nb_picks >= er),  # elist/wlist covers ER local slots
        ),
        {
            "E": g.E,
            "R": ex.R,
            "B": ex.B,
            "MR": ex.MR,
            "ecopy": ecopy,
            "extra": extra,
            "nb_picks": nb_picks,
            "er": er,
        },
    )
    dedup_vec = _resolve_gated_tunable(
        "dedup_vec",
        tt.dedup_vec,
        (
            ("not ecopy", not ecopy),  # `dedup_local` path (no redundant copies)
            ("not moe_tp", not moe_tp),  # EP: ER local experts fit the 128 lanes
            ("not row_mask", not dbg.row_mask),
            ("not live_rows", not live_rows),  # vector dedup takes no row mask
            ("0 < ER <= 128", 0 < er <= 128),
            ("TOPK <= 128", g.TOPK <= 128),
            ("B * TOPK < DEDUP_BIG", ex.B * g.TOPK < DEDUP_BIG),
        ),
        {
            "E": g.E,
            "R": ex.R,
            "B": ex.B,
            "TOPK": g.TOPK,
            "er": er,
            "ecopy": ecopy,
            "moe_tp": moe_tp,
            "row_mask": dbg.row_mask,
            "live_rows": live_rows,
        },
    )
    if tt.kern_route_vec and (
        ecopy
        or route_vec
        or dedup_vec
        or moe_tp
        or er > 128
        or ex.B * g.TOPK >= KERN_ROUTE_BIG
    ):
        raise MegakernelConfigError(
            "MoETunables.kern_route_vec=True requires EP routing without "
            "ECOPY / route_vec / dedup_vec, ER <= 128, and B * TOPK < "
            f"{KERN_ROUTE_BIG} (ECOPY={ecopy}, route_vec={route_vec}, "
            f"dedup_vec={dedup_vec}, moe_tp={moe_tp}, ER={er}, "
            f"B={ex.B}, TOPK={g.TOPK})"
        )
    rb = _resolve_gated_tunable(
        "row_bucket",
        tt.row_bucket,
        (
            ("pipe_ep", pipe_ep),
            ("MB > RB_SMALL", ex.MB > RB_SMALL),  # one RB_SMALL block is dense path
            ("MB % 16 == 0", ex.MB % 16 == 0),  # 16/32-row chunks must tile MB
            ("MR <= 128", ex.MR <= 128),  # per-expert row codes fit one lane row
            ("E % 128 == 0", g.E % 128 == 0),  # 128-lane rows of row counts
        ),
        {
            "E": g.E,
            "MB": ex.MB,
            "MR": ex.MR,
            "pipe_ep": pipe_ep,
        },
    )
    local_wn = _resolve_gated_tunable(
        "local_wn",
        tt.local_wn,
        (
            ("not moe_tp", not moe_tp),
            ("not ecopy", not ecopy),
            ("E > 128", g.E > 128),
            ("E % 128 == 0", g.E % 128 == 0),
            ("ER <= 128", er <= 128),
            ("128 % ER == 0", 128 % er == 0),
        ),
        {
            "E": g.E,
            "R": ex.R,
            "er": er,
            "moe_tp": moe_tp,
            "ecopy": ecopy,
        },
    )
    return MoEParams(
        H=g.H,
        E=g.E,
        TOPK=g.TOPK,
        IR=ir,
        ISR=isr,
        ER=er,
        EW=ew,
        EXTRA=extra,
        CH=ch,
        T13=t13,
        T2=t2,
        TE=te,
        NBE=nbe,
        NSS=nss,
        PIPE=pipe,
        PIPE_EP=pipe_ep,
        LAZY_MOE=lazy_moe,
        N_MOE=n_moe,
        ECOPY=ecopy,
        moe_tp=moe_tp,
        stack_e=ex.stack_e,
        topk_packed=tt.topk,
        topk_lanes=tt.topk_lanes,
        route_vec=route_vec,
        r2_direct_store=tt.r2_direct_store,
        unroll=bool(tt.moe_unroll or pipe_ep),
        group_rel=tt.moe_group_rows >= ex.B,
        ecopy_opt=tt.ecopy_opt,
        eps=g.eps,
        zero_centered_norm=bool(getattr(g, "zero_centered_norm", True)),
        sh13_scaled=bool(sh13_scaled),
        sh2_scaled=bool(sh2_scaled),
        dedup_vec=dedup_vec,
        skip_pad=bool(tt.skip_pad),
        exact_width=bool(tt.exact_width),
        local_wn=local_wn,
        RB=rb,
        rb_small=RB_SMALL,
        # Chunks tile MB exactly, so a chunk never runs past the [MB, .] buffers.
        rb_chunk=32 if ex.MB % 32 == 0 else 16,
        RB_HOIST=bool(rb and tt.rb_hoist),
        fp4_experts=bool(tt.fp4_experts),
        kern_route_vec=bool(tt.kern_route_vec),
    )
