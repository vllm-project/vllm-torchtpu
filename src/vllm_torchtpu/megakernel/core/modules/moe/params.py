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
RB_MAX_MR = 128  # per-expert row codes fit one 128-lane VREG row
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
    # Routed experts are FP4 uint32 carriers with block-128 scales (`es13` / `es2`).
    fp4: bool = False
    # Issue `e2` MXU matmul before waiting on next expert's `e13` DMA in `PIPE_EP`.
    ep_early_e2: bool = False
    # Small-batch (B <= 8) 0-ULP active-expert sparse DMA/routing overlap + VREG acc.
    small_batch_sparse: bool = False
    # Copy slots (`EW - ER`) in their own operands (`e13x` / `e2x` / `esx`), so the
    # rank's own experts stay views of the model's expert weights
    # (`MoEModule(split_copies=True)`, with `ECOPY`).
    SPLIT: bool = False
    # Resolved `MoETunables.copy_rounds`: redundant copies placed by vector rounds.
    copy_rounds: bool = False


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
    # Skip padded rows (`row >= moe_valid_rows[0]`) in router weights, gate, dedup.
    skip_pad: bool = False
    # Slice active `MR` rows in `PIPE_EP` when `MR < MB`.
    exact_width: bool = False
    # Rank-local 128-lane `wn` scratch and wcol scan on EP.
    local_wn: bool = False
    # PIPE_EP experts: gather each expert's routed rows into a 16-row block
    # (or 16/32-row chunks), run e13/e2 on those rows only, and scatter-add
    # weighted rows into `part` (`VLLM_TPU_MK_ROW_BUCKET`).
    row_bucket: bool = False
    # Hoist row-bucket gather row / small one-hot gather matrix outside the K-tile loop.
    rb_hoist: bool = False
    # Overlap `e2` MXU matmul with next expert's `e13` DMA wait in `PIPE_EP`.
    ep_early_e2: bool = False
    # Small-batch (B <= 8) 0-ULP active-expert sparse DMA/routing overlap + VREG acc.
    small_batch_sparse: bool = False
    # Redundant copies (`ECOPY`) placed in vector code: one count of the hit experts
    # per (owner, copy-rank shift), R - 1 rounds of pairwise load balancing, and the
    # picks marked with their slot for the scalar hit-list walk (no Po2C scalar
    # passes; supersedes `route_vec` and `ecopy_opt`).
    copy_rounds: bool = False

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
        "ep_early_e2": "exact",  # issue e2 matmul before e13 DMA wait (0-ULP)
        "small_batch_sparse": "exact",  # scheduling + 0-ULP VREG accumulators
        "copy_rounds": "approx",  # vector copy placement (another policy)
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

_ROUTE_VEC_FALLBACK_LOGGED: set[tuple[Any, ...]] = set()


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
    fp4: bool = False,
    split_copies: bool = False,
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
    route_vec_checks = (
        ("ecopy", ecopy),  # redundant-expert placement table active
        ("E % 128 == 0", g.E % 128 == 0),  # 128-lane expert bitmask tiling
        ("(E >> 5) <= 256", (g.E >> 5) <= 256),  # bitmask rows fit 256-lane scratch
        ("E // 128 + 1 <= MR", g.E // 128 + 1 <= ex.MR),  # MROW + 1 <= MR scratch
        ("R * extra + R + 1 <= 128", ex.R * extra + ex.R + 1 <= 128),  # <= 128 lanes
        ("nb_picks >= ER", nb_picks >= er),  # elist/wlist covers ER local slots
    )
    failed_rvec = [name for name, ok in route_vec_checks if not ok]
    route_vec = bool(tt.route_vec and not failed_rvec)
    if tt.route_vec and failed_rvec:
        log_key = (g.E, ex.R, ex.B, ex.MR, ecopy, extra, nb_picks, er)
        if log_key not in _ROUTE_VEC_FALLBACK_LOGGED:
            _ROUTE_VEC_FALLBACK_LOGGED.add(log_key)
            logger.info(
                "MoETunables.route_vec=True disabled (failed: %s) for E=%d, R=%d, "
                "B=%d, MR=%d, ecopy=%s, extra=%d, nb_picks=%d, er=%d",
                ", ".join(failed_rvec),
                *log_key,
            )
    copy_rounds = bool(
        tt.copy_rounds
        and ecopy
        and ex.R > 1
        and 8 % ex.R == 0  # one owner per sublane of an [8, 128] array
        and ew <= 128  # a pick's slot packs into 7 bits (`topk.SLOT_BIT`)
        and g.E <= 512  # and its expert id into 9
    )
    route_vec = route_vec and not copy_rounds
    dedup_vec = bool(
        tt.dedup_vec
        and not ecopy  # `dedup_local` path (no redundant-expert placement)
        and not moe_tp  # EP: ER local experts fit the 128 lanes
        and not dbg.row_mask
        and (not live_rows or tt.small_batch_sparse)
        and 0 < er <= 128
        and g.TOPK <= 128
        and ex.B * g.TOPK < DEDUP_BIG
    )
    rb = bool(
        tt.row_bucket
        and pipe_ep
        and ex.MB > RB_SMALL  # one RB_SMALL-row block is the dense path
        and ex.MB % 16 == 0  # chunks (16 or 32 rows) must tile MB without OOB
        and ex.MR <= RB_MAX_MR  # per-expert row codes fit one lane row
        and g.E % 128 == 0  # 128-lane rows of the per-expert row counts
        and not fp4  # rowbucket.py takes fp8 / bf16 tiles and per-channel `es` only
    )
    local_wn = bool(
        tt.local_wn
        and not moe_tp
        and not ecopy
        and g.E > 128
        and g.E % 128 == 0
        and er <= 128
        and 128 % er == 0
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
        fp4=bool(fp4),
        ep_early_e2=bool(tt.ep_early_e2 and pipe_ep),
        small_batch_sparse=bool(
            tt.small_batch_sparse and not fp4 and not ecopy and not moe_tp
        ),
        SPLIT=bool(ecopy and split_copies),
        copy_rounds=copy_rounds,
    )
