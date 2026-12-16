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
"""One Qwen3.8 whole-step call (model layers 3..46) as a single SPMD JAX function.

`build_wholestep_call` returns `(fn, in_specs, out_specs, donate_argnums)` at one row
count `B`. `fn(hidden, *weights, pool, *gdn_meta, *qsa_tables, positions, starts,
context, trig)`: pads rows to the kernel's `M`, derives the GDN read / write blocks and
the QSA layers' extras with the stock addressing (`qwen38_wholestep_inputs`), runs the
kernel, then — in the same function, on the donated pool — scatters the GDN checkpoints
and writes every QSA layer's step tokens (`qwen38_wholestep_cache`). Returns
`(residual, pool)` (plus `qsa_union_stats` when `wholestats` is enabled).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.ops import BF16 as REC
from vllm_torchtpu.megakernel.core.ops import F32
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel._core_compat import (
    HIER_AR2D,
    HIER_EXACT_WIDTH,
    moe_skip_pad,
    replace_tiles,
    with_moe_tunables,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38 import (
    moe_weight_dtypes,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models.qwen38_step import (
    make_flat_segment_step,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full import (
    KV_NEW,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_c import (  # noqa: E501
    CK_NEW,
    IR_NEW,
    KR_NEW,
    RING_NEW,
    UNION_STATS,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.spec import (
    wholestep_spec,
)
from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import main_kv_dcp

from .qwen38_live_rows import live_rows_for_bucket, live_rows_inputs
from .qwen38_qsa_write_all import kernel_values_from_outputs, qsa_write_kval_enabled
from .qwen38_scatter import scatter_gdn_ckpts_fast
from .qwen38_segment_call import (
    GDN_META,
    GDN_SHARED,
    T_VERIFY,
    _safe_valid_rows,
    bucket_tune,
    gdn_blocks,
    gdn_blocks_shared,
    gdn_blocks_stacked,
    ring_depths,
    segment_tiles,
)
from .qwen38_wholestep_cache import QSALayerCache, wholestep_qsa_writes
from .qwen38_wholestep_inputs import idx_manager_table, qsa_step_inputs

QSA_TABLES = 3  # per QSA layer: ring ids, main table, compressed table
LONG_CONTEXT = dict(hbm_tables=True, per_request_scores=True, bounded_chunks=True)
SHARD_INDEX: bool = False
UNION_ATTN: bool = False
UNION_STATS_EVERY: int = 0
LOOP_REQUESTS: bool = False
UNION_PHYS: bool = False
KEY_MP: int = 0
KEY_SLOTS: int = 2
KEY_SLOTS_AUTO = -1
KEY_LANES: int = 0

D08S1_ENVS = (
    ("union_bounded", "VLLM_TPU_MK_UNION_BOUNDED"),
    ("union_lean", "VLLM_TPU_MK_UNION_LEAN"),
    ("slot_batch", "VLLM_TPU_MK_SLOT_BATCH"),
)
IDX_SCORE_ENVS = (
    ("chunk_pages", "VLLM_TPU_MK_SCORE_CHUNK"),
    ("ck_lanes", "VLLM_TPU_MK_SCORE_LANES"),
    ("manager_pages", "VLLM_TPU_MK_SCORE_MP"),
)
GDN_META_SHARED = GDN_SHARED

_D08S1_LOGGED = False
_IDX_LOGGED: set[str] = set()
_GDNINK_RF_LOGGED: set[int] = set()
_QX_LOGGED = False
_SELLOOP_LOGGED = False
_SCAN_LOGGED = False
_UAISSUE_LOGGED = False
_UAUNPACK_LOGGED = False
_KVW_LOGGED = False


def union_stats_on() -> bool:
    return UNION_ATTN and UNION_STATS_EVERY > 0


def compressed_dcp() -> bool:
    """VLLM_TPU_QSA_COMPRESSED_DCP under main-KV DCP: compressed keys split like main
    KV."""
    return main_kv_dcp() > 1 and bool(envs.VLLM_TPU_QSA_COMPRESSED_DCP)


def _idx_log(key: str, msg: str, *args: Any) -> None:
    if key in _IDX_LOGGED:
        return
    _IDX_LOGGED.add(key)
    logging.getLogger("vllm." + __name__).info(msg, *args)


def _d08s1_options() -> dict[str, Any]:
    """D08 S1 union-lean options (`UNION_BOUNDED`, `UNION_LEAN`, `SLOT_BATCH`), with
    the UAISSUE / UAUNPACK options the lean class serves."""
    global _D08S1_LOGGED
    on = {k: bool(getattr(envs, e)) for k, e in D08S1_ENVS}
    issue = {**_uaissue_options(), **_uaunpack_options()}
    if not any(on.values()):
        return issue
    if not _D08S1_LOGGED:
        _D08S1_LOGGED = True
        logging.getLogger("vllm." + __name__).info(
            "q38 D08S1 whole step: %s",
            " ".join(f"{e}={int(on[k])}" for k, e in D08S1_ENVS),
        )
    return {**on, **issue}


def uaissue_level() -> int:
    """`VLLM_TPU_MK_UNION_ISSUE` (0 off, 1 stage a, 2 stages a + b); refused without
    union attention (`wholeunion=1`) or with `wholephys`."""
    lvl = int(envs.VLLM_TPU_MK_UNION_ISSUE)
    if lvl and (not UNION_ATTN or UNION_PHYS):
        raise ValueError(
            f"VLLM_TPU_MK_UNION_ISSUE={lvl} needs wholeunion=1 and wholephys off "
            f"(wholeunion={int(UNION_ATTN)}, wholephys={int(UNION_PHYS)})"
        )
    return lvl


def uaunpack_on() -> bool:
    """`VLLM_TPU_MK_UNION_UNPACK`; refused without union attention."""
    if not envs.VLLM_TPU_MK_UNION_UNPACK:
        return False
    if not UNION_ATTN:
        raise ValueError(
            "VLLM_TPU_MK_UNION_UNPACK=1 needs wholeunion=1 (it rewrites the union "
            "tile body's ring read)"
        )
    return True


def _uaissue_options() -> dict[str, Any]:
    global _UAISSUE_LOGGED
    lvl = uaissue_level()
    if not lvl:
        return {}
    if not _UAISSUE_LOGGED:
        _UAISSUE_LOGGED = True
        logging.getLogger("vllm." + __name__).info(
            "q38 UAISSUE whole step: VLLM_TPU_MK_UNION_ISSUE=%d (%s)",
            lvl,
            "stage a: slab-bounded physical ids"
            if lvl == 1
            else "stages a+b: slab-bounded physical ids + F0a issue",
        )
    return {"union_issue": lvl}


def _uaunpack_options() -> dict[str, Any]:
    global _UAUNPACK_LOGGED
    if not uaunpack_on():
        return {}
    if not _UAUNPACK_LOGGED:
        _UAUNPACK_LOGGED = True
        logging.getLogger("vllm." + __name__).info(
            "q38 UAUNPACK whole step: VLLM_TPU_MK_UNION_UNPACK=1 (union tile body: "
            "full-vreg strided ring loads, pair 0)"
        )
    return {"union_unpack": True}


def _uaunpack_slots(slots: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The QSA layers' (main slot, compressed slot) list; with UAUNPACK every main-KV
    head-pair offset must be 0 (an unpaired pool), refused here before tracing."""
    if uaunpack_on():
        bad = [(i, m) for i, (m, _) in enumerate(slots) if max(int(m), 0) != 0]
        if bad:
            raise ValueError(
                f"VLLM_TPU_MK_UNION_UNPACK=1 reads head pair 0 only, but QSA layers "
                f"{bad[:8]} (index, main slot) have a non-zero main-KV offset (paired "
                "main KV, QWEN4_EXP_PACK_MAIN_KV=1?); unset VLLM_TPU_MK_UNION_UNPACK"
            )
    return slots


def score_options() -> dict[str, int]:
    """Key scorer chunk / lane / manager-page overrides."""
    out = {
        k: int(getattr(envs, e))
        for k, e in IDX_SCORE_ENVS
        if int(getattr(envs, e) or 0)
    }
    if KEY_MP and "manager_pages" not in out:
        out["manager_pages"] = KEY_MP
    if KEY_LANES and "ck_lanes" not in out:
        out["ck_lanes"] = KEY_LANES
    return out


def _qx_options() -> dict[str, Any]:
    """`{"qx_early": True}` when `VLLM_TPU_MK_DCP_QX_EARLY=1` under main-KV DCP > 1."""
    global _QX_LOGGED
    if str(envs.VLLM_TPU_MK_DCP_QX_EARLY) != "1":
        return {}
    dcp, cdcp = main_kv_dcp(), compressed_dcp()
    on = dcp > 1 and not cdcp
    if not _QX_LOGGED:
        _QX_LOGGED = True
        if on:
            logging.getLogger("vllm." + __name__).info(
                "q38 L1-QX whole step: DCP q exchange starts after _project (DCP %d)",
                dcp,
            )
        else:
            logging.getLogger("vllm." + __name__).info(
                "q38 L1-QX whole step: VLLM_TPU_MK_DCP_QX_EARLY=1 inactive "
                "(DCP %d, compressed_dcp %s)",
                dcp,
                cdcp,
            )
    return {"qx_early": True} if on else {}


def _idx_options() -> dict[str, Any]:
    """In-kernel indexer options (`SCORE_*`, `SELECT_RADIX`, `UNION_QSPLIT`,
    `TABLE_SLIM`,
    `DCP_QX_EARLY`)."""
    out: dict[str, Any] = dict(score_options())
    if str(envs.VLLM_TPU_MK_SELECT_RADIX) == "2":
        out["radix_bits"] = 2
    if int(envs.VLLM_TPU_MK_UNION_QSPLIT or 0):
        out["union_qsplit"] = int(envs.VLLM_TPU_MK_UNION_QSPLIT)
    if str(envs.VLLM_TPU_MK_TABLE_SLIM) == "2":
        out["table_prefetch"] = True
    if envs.VLLM_TPU_MK_QSA_SELECT_OPT:
        out["select_opt"] = True
    if envs.VLLM_TPU_MK_QSA_SMALL_BATCH:
        out["small_batch"] = True
    if out or str(envs.VLLM_TPU_MK_TABLE_SLIM) != "0":
        _idx_log(
            "opts",
            "q38 L1-IDX whole step: %s TABLE_SLIM=%s",
            " ".join(f"{k}={v}" for k, v in sorted(out.items())),
            envs.VLLM_TPU_MK_TABLE_SLIM,
        )
    return dict(out, **_qx_options(), **_scan_options(out))


def scan_bound_mode(idx: dict[str, Any]) -> int:
    """`VLLM_TPU_MK_SCAN_BOUND` (`1` = HXSCAN chunk-bounded radix-2 thresholds;
    `2` = HXSCAN + `lax.cond` tie-pass skip when no row truncates a tie) for the
    indexer options `idx`; refused without the radix-2 thresholds or with
    `VLLM_TPU_MK_INDEXER_FAST_THR` (another threshold search)."""
    raw = str(envs.VLLM_TPU_MK_SCAN_BOUND)
    if raw not in ("1", "2"):
        return 0
    mode = int(raw)
    if idx.get("radix_bits") != 2:
        raise ValueError(
            f"q38 HXSCAN VLLM_TPU_MK_SCAN_BOUND={mode} needs "
            "VLLM_TPU_MK_SELECT_RADIX=2 (the radix-2 thresholds)"
        )
    if envs.VLLM_TPU_MK_INDEXER_FAST_THR:
        raise ValueError(
            f"q38 HXSCAN VLLM_TPU_MK_SCAN_BOUND={mode} replaces the threshold search; "
            "unset VLLM_TPU_MK_INDEXER_FAST_THR"
        )
    return mode


def scan_bound_on(idx: dict[str, Any]) -> bool:
    """`VLLM_TPU_MK_SCAN_BOUND` in `{"1", "2"}` (HXSCAN) for indexer options `idx`."""
    return bool(scan_bound_mode(idx))


def _scan_options(idx: dict[str, Any]) -> dict[str, Any]:
    """`{"scan_bound": 1 | 2}` when `scan_bound_on(idx)`, with one engagement line."""
    global _SCAN_LOGGED
    mode = scan_bound_mode(idx)
    if not mode:
        return {}
    if not _SCAN_LOGGED:
        _SCAN_LOGGED = True
        logging.getLogger("vllm." + __name__).info(
            "q38 HXSCAN whole step: VLLM_TPU_MK_SCAN_BOUND=%d (chunk-bounded radix-2 "
            "thresholds, 16 classes, rolled passes%s)",
            mode,
            ", tie_skip" if mode >= 2 else "",
        )
    return {"scan_bound": mode}


def _selloop_options() -> dict[str, Any]:
    """`{"select_owned": mode}` when `VLLM_TPU_MK_SELECT_OWNED` is 1 or 2."""
    global _SELLOOP_LOGGED
    mode = int(envs.VLLM_TPU_MK_SELECT_OWNED or 0)
    if not mode:
        return {}
    if not _SELLOOP_LOGGED:
        _SELLOOP_LOGGED = True
        logging.getLogger("vllm." + __name__).info(
            "q38 L1-SELLOOP whole step: VLLM_TPU_MK_SELECT_OWNED=%d", mode
        )
    return {"select_owned": mode}


def _idx_twin_options(B: int | None = None) -> dict[str, Any]:
    """`{"twin_split": 1}` when `VLLM_TPU_MK_IDX_TWIN=1` (`qsa_full_twin`)."""
    if str(envs.VLLM_TPU_MK_IDX_TWIN) != "1":
        return {}
    opts: dict[str, Any] = {"twin_split": 1}
    bs4_fast_small = bool(
        getattr(envs, "VLLM_TPU_MK_WHOLESTEP_BS4_FAST", False)
        and B is not None
        and int(B) <= 16
    )
    if getattr(envs, "VLLM_TPU_MK_QSA_TWIN_CHUNKS", False) or bs4_fast_small:
        opts["twin_chunk_score"] = True
    if bs4_fast_small:
        opts["oct_score"] = True
    return opts


def indexed_options(B: int | None = None) -> dict[str, Any]:
    """Served indexer options for the whole-step QSA block."""
    return dict(
        LONG_CONTEXT,
        shard_index=SHARD_INDEX,
        union_attn=UNION_ATTN,
        union_stats=union_stats_on(),
        loop_requests=LOOP_REQUESTS,
        union_phys=UNION_ATTN and UNION_PHYS,
        dcp=main_kv_dcp(),
        compressed_dcp=compressed_dcp(),
        **(
            {"skip_rowcompact": True}
            if UNION_ATTN and envs.VLLM_TPU_MK_UNION_SKIP_ROWCOMPACT
            else {}
        ),
        **({"fast_thr": True} if envs.VLLM_TPU_MK_INDEXER_FAST_THR else {}),
        **_d08s1_options(),
        **_idx_options(),
        **_selloop_options(),
        **_idx_twin_options(B),
    )


def expert_slots(g: Any, R: int) -> int:
    """Routed-expert slots per rank of the whole-step MoE: the rank's own `E / R`
    plus VLLM_TPU_MK_EXPERT_COPIES copies of other ranks' experts (0: no copies, the
    spec is unchanged). `default_eplb_cores` puts copy slot `k` on its owner's expert
    `(layer + k) % (E / R)`: distinct only below `E / R` copies."""
    copies = int(envs.VLLM_TPU_MK_EXPERT_COPIES)
    if not copies:
        return 0
    er = g.E // R
    if not 0 < copies < er:
        raise ValueError(
            f"VLLM_TPU_MK_EXPERT_COPIES={copies}: needs 0 < N < E / R = {er}"
        )
    _idx_log("ecopies", "q38 whole step: %d expert copies per layer and rank", copies)
    return er + copies


def main_call_options() -> dict[str, Any]:
    """The main whole-step call's QSA knobs ported from
    dongruizi/qwen3.8-flash-next-r10-setup: VLLM_TPU_MK_WHOLE_SKIP_IDLE (request loops
    stop after the last live request; needs `wholeloop=1` and `wholeunion=1`),
    VLLM_TPU_MK_QSEL_ASYNC (selection DMAs issued together, waited once),
    VLLM_TPU_MK_QSA_XMERGE (one selection + union exchange per QSA layer),
    VLLM_TPU_MK_QSA_XREQ_PREFETCH bit 1 (the request loop's loads issued before it;
    needs `wholeloop=1`), VLLM_TPU_MK_QSA_THR_FAST (exact threshold-search
    shortcuts). Empty when all are off, so the spec is unchanged.

    Unlike the source branch, bit 0 (the union tile stream across requests) is not
    ported: setting it is refused, and bit 1 does not add it from
    VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS rows on as the source's main call did."""
    out: dict[str, Any] = {}
    if envs.VLLM_TPU_MK_WHOLE_SKIP_IDLE and LOOP_REQUESTS and UNION_ATTN:
        out["skip_idle"] = True
    if envs.VLLM_TPU_MK_QSEL_ASYNC:
        out["async_dma"] = True
    if envs.VLLM_TPU_MK_QSA_XMERGE and SHARD_INDEX and UNION_ATTN:
        out["xmerge"] = True
    x = int(envs.VLLM_TPU_MK_QSA_XREQ_PREFETCH)
    if x & 1:
        raise ValueError(
            f"VLLM_TPU_MK_QSA_XREQ_PREFETCH={x}: bit 0 (the union tile stream across "
            "requests) is not ported to this branch; use 2 (request-loop loads only)"
        )
    if x & 2 and LOOP_REQUESTS:
        out["xreq_prefetch"] = 2
    thr_fast = str(envs.VLLM_TPU_MK_QSA_THR_FAST or "")
    if thr_fast not in ("", "0"):
        out["thr_fast"] = thr_fast
    # VLLM_TPU_MK_QSA_UNION_SPLIT: union tiles split over the ranks sharing a KV head
    # (union attention over an unsplit main KV only; a no-op under main-KV DCP).
    split = int(envs.VLLM_TPU_MK_QSA_UNION_SPLIT)
    if split > 1 and UNION_ATTN and main_kv_dcp() == 1:
        if split not in (2, 4):
            raise ValueError(f"VLLM_TPU_MK_QSA_UNION_SPLIT={split}: 0, 2 or 4")
        out["union_split"] = split
    return out


def _non_stock_route_keys() -> tuple[str, ...]:
    """Indexed options that route the stage-C QSA layer away from MM's / D14's block
    (`QSAFullStepBlock` / `QSAFullStepGroupBlock`, `wholestep_spec`): the D08 S1 lean,
    probe, UAISSUE / UAUNPACK, L1-IDX, L1-SELLOOP, HXIDX twin and L1-L47F classes."""
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep import (
        qsa_full_idx,
        qsa_full_l47f,
        qsa_full_lean,
        qsa_full_twin,
    )

    return (
        qsa_full_lean.LEAN_KEYS
        + (qsa_full_lean.PROBE_KEY, qsa_full_lean.ISSUE_KEY, qsa_full_lean.UNPACK_KEY)
        + qsa_full_idx.IDX_KEYS
        + qsa_full_twin.TWIN_KEYS
        + ("select_owned", qsa_full_l47f.SINK_KEY)
    )


def _with_main_call_options(indexed: dict[str, Any]) -> dict[str, Any]:
    """`indexed` plus `main_call_options()`. The ported knobs are implemented on MM's /
    D14's stage-C block only, so they are refused with an option that selects another
    block class (whose overrides would engage them partially)."""
    main = main_call_options()
    if not main:
        return indexed
    other = sorted(k for k in _non_stock_route_keys() if k in indexed)
    if other:
        raise ValueError(
            f"whole-step QSA options {sorted(main)} (VLLM_TPU_MK_WHOLE_SKIP_IDLE / "
            "QSEL_ASYNC / QSA_XMERGE / QSA_XREQ_PREFETCH / QSA_THR_FAST / "
            "QSA_UNION_SPLIT) are "
            "implemented on the stock "
            f"stage-C block only, but the indexed options {other} select another block "
            "class; unset one of them"
        )
    _idx_log("r10-main", "q38 whole step (r10 knobs): %s", sorted(main.items()))
    return {**indexed, **main}


def _idx_pps(max_groups: int, layout: Any) -> int:
    """Main page-table columns of the whole step (`VLLM_TPU_MK_TABLE_SLIM` 1/2)."""
    pps = max_groups * 4 // 128
    if str(envs.VLLM_TPU_MK_TABLE_SLIM) == "0":
        return pps
    bt, d = int(layout.pool_shape[1]), max(main_kv_dcp(), 1)
    assert bt % 128 == 0 and (max_groups * 4) % (bt * d) == 0, (
        "TSLIM: block tokens / DCP must divide the cap",
        bt,
        d,
    )
    slim = max_groups * 4 // (bt * d)
    assert 1 <= slim <= pps, (slim, pps)
    _idx_log(
        f"pps{slim}",
        "q38 L1-IDX TSLIM: main table %d -> %d columns (block %d tokens, DCP %d)",
        pps,
        slim,
        bt,
        d,
    )
    return slim


def _idx_step_inputs(fn: Any) -> Any:
    """Wrap `qsa_step_inputs` with TSLIM assertions and manager-page key table."""
    mp = int(envs.VLLM_TPU_MK_SCORE_MP or 0) or KEY_MP
    slim = str(envs.VLLM_TPU_MK_TABLE_SLIM) != "0"
    if not (mp or slim):
        return fn

    def wrapped(pool: Any, tables: Any, slots: Any, *args: Any, **kw: Any) -> Any:
        # Let idx_manager_table apply MP uniformly below so both KEY_MP and SCORE_MP
        # validate block alignment cleanly.
        kw = dict(kw, manager_pages=0)
        d = fn(pool, tables, slots, *args, **kw)
        if slim:
            cols, cap = int(kw["pages_per_seq"]), int(kw["max_groups"]) * 4
            assert cols * int(pool.shape[1]) * max(main_kv_dcp(), 1) >= cap, (
                "TSLIM columns",
                cols,
                pool.shape,
            )
            assert d["qsa_mtab"].shape[-1] == cols, d["qsa_mtab"].shape
        if mp:
            d["qsa_cktab"] = idx_manager_table(
                d["qsa_cktab"], pool, slots, int(kw["max_groups"]), mp
            )
        return d

    return wrapped


def parse_ring_s1(spec: str) -> dict[int, str]:
    """Parse `B=nbe:nbd[+B=nbe:nbd...]` (or comma-separated) into `{B: 'nbe:nbd'}`."""
    out: dict[int, str] = {}
    for item in spec.replace("+", ",").split(","):
        b, _, r = item.strip().partition("=")
        nbe, _, nbd = r.partition(":")
        if not (
            b.isdigit()
            and nbe.isdigit()
            and nbd.isdigit()
            and int(b) > 0
            and int(nbe) > 0
            and int(nbd) > 0
        ):
            raise ValueError(
                f"VLLM_TPU_MK_RING_S1: bad entry {item!r} in {spec!r} (want B=nbe:nbd)"
            )
        if int(b) in out:
            raise ValueError(
                f"VLLM_TPU_MK_RING_S1: bucket {b} listed twice in {spec!r}"
            )
        out[int(b)] = f"{int(nbe)}:{int(nbd)}"
    return out


def _ring_s1(B: int) -> str:
    """Per-bucket `nbe:nbd` from `VLLM_TPU_MK_RING_S1` under main-KV DCP > 2 + D08
    S1."""
    spec = str(envs.VLLM_TPU_MK_RING_S1 or "").strip()
    b96_fast = bool(
        int(B) == 96 and getattr(envs, "VLLM_TPU_MK_WHOLESTEP_B96_FAST", False)
    )
    if not spec and not b96_fast:
        return ""
    table = parse_ring_s1(spec) if spec else {}
    if main_kv_dcp() <= 2 or not all(bool(getattr(envs, e)) for _, e in D08S1_ENVS):
        if spec:
            _idx_log(
                "ring-off",
                "q38 L1-IDX RING-S1 %r inactive (needs main-KV DCP > 2 and %s)",
                spec,
                "+".join(e for _, e in D08S1_ENVS),
            )
        return ""
    r = table.get(int(B), "")
    if not r and b96_fast:
        r = "3:3"
    if r:
        _idx_log(f"ring{B}", "q38 L1-IDX RING-S1: b%d rings %s", int(B), r)
    return r


def _gdnink_rel_fetch(B: int = 0) -> bool:
    """`VLLM_TPU_MK_GDN_INK` bit 2 set -> `Tiles.rel_fetch=True`."""
    v = str(envs.VLLM_TPU_MK_GDN_INK or "0").strip()
    on = v.isdigit() and bool(int(v) & 2)
    if on and B not in _GDNINK_RF_LOGGED:
        _GDNINK_RF_LOGGED.add(B)
        logging.getLogger("vllm." + __name__).info(
            "q38 L1-GDNINK GDN-REL-FETCH on: whole step at %d rows built with "
            "Tiles.rel_fetch=True",
            B,
        )
    return on


def _group_dcp_rings(t: Tiles, B: int) -> Tiles:
    """At main-KV DCP 4 and 48 < B <= 64 cap default `nbe` to 4 for VMEM headroom."""
    if main_kv_dcp() > 2 and 48 < B <= 64:
        return dataclasses.replace(t, nbe=min(t.nbe, 4))
    return t


def _wholestep_tiles(B: int, max_groups: int = 0) -> Tiles:
    if B > 64:
        t = segment_tiles(B, rings=(6, 3))
        return t.with_modules({"gdn": {"gdn_bufs": 2}}) if REC == F32 else t
    if B >= 48:
        t = segment_tiles(B, rings=(6, 4))
        return t.with_modules({"gdn": {"gdn_bufs": 2}}) if REC == F32 else t
    if REC == F32 and B > 16:
        return segment_tiles(B).with_modules({"gdn": {"gdn_bufs": 2}})
    if B <= 16 and (max_groups > 32768 or REC == F32):
        nbe, nbd = ring_depths(B)
        drop = int(max_groups > 32768) + int(REC == F32)
        t = segment_tiles(B, rings=(nbe - drop, nbd))
    else:
        t = segment_tiles(B)
    # Under QWEN4_EXP_MOE_FP4=1, e13/e2 scales add just over 73 KiB to B<=16
    # scoped VMEM (62.52M vs 62.45M limit). Trimming one dense slot (2 MiB,
    # exact in TILE_NUMERICS) restores VMEM headroom with no numerics impact.
    if B <= 16 and "fp4" in (moe_weight_dtypes() or {}).values():
        t = dataclasses.replace(t, nbd=max(4, t.nbd - 1))
    return t


def wholestep_tiles(B: int, max_groups: int = 0) -> Tiles:
    """Resolve whole-step `Tiles` with active DCP, E7, RING_S1, and GDN_INK wiring."""
    t = _group_dcp_rings(_wholestep_tiles(B, max_groups), B)
    if main_kv_dcp() > 1 and B <= 32:
        t = dataclasses.replace(t, nbe=t.nbe - 1)
    if envs.VLLM_TPU_MK_GDN_HM:
        t = t.with_modules({"gdn": {"gdn_head_major": True}})
    small_hiers = (2,) if HIER_EXACT_WIDTH is None else (2, HIER_EXACT_WIDTH)
    oneshot_max_b = int(
        getattr(envs, "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B", 0) or 0
    )
    if oneshot_max_b > 0 and oneshot_max_b >= B and t.hier in (1, *small_hiers):
        t = dataclasses.replace(t, hier=0, rsag=False)
    elif envs.VLLM_TPU_MK_AR_HIER_SMALL and B <= 8 and t.hier in small_hiers:
        t = dataclasses.replace(t, hier=1)
    hier = envs.VLLM_TPU_MK_HIER
    if hier:
        hier_val = int(hier)
        pure_fp8 = "fp4" not in (moe_weight_dtypes() or {}).values()
        if bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_B96_FAST", False)
            or getattr(envs, "VLLM_TPU_B128_HC_DECODE_SAFE", False)
        ):
            keep_hier = hier_val == 1 and int(B) >= 48 and pure_fp8
        else:
            cuts_raw = str(envs.VLLM_TPU_MK_VMEM_CUTS or "")
            has_vmem64 = (
                "vmem64" in {x.strip() for x in cuts_raw.split(",") if x.strip()}
                and int(envs.VLLM_TPU_MK_VMEM_CUT_ROWS) <= int(B)
            )
            eff_vmem_mib = 64 if has_vmem64 else int(getattr(t, "vmem_mib", 62))
            keep_hier = (
                hier_val == 1
                and int(B) >= 48
                and eff_vmem_mib < 64
                and pure_fp8
            )
        if not keep_hier:
            t = dataclasses.replace(t, hier=hier_val)
    ar2d_hier = HIER_AR2D if HIER_AR2D is not None else 4
    if (
        envs.VLLM_TPU_MK_WHOLE_DCP_TRIM_NBE
        and main_kv_dcp() > 1
        and B >= 128
        and not (t.hier == ar2d_hier and getattr(t, "ar2d_single_slot", False))
    ):
        t = dataclasses.replace(t, nbe=max(2, t.nbe - 1))
    if envs.VLLM_TPU_MK_ROW_BUCKET:
        t = with_moe_tunables(t, row_bucket=True)
    if envs.VLLM_TPU_MK_HC_MOE_FUSED:
        t = with_moe_tunables(t, rb_hoist=True)
    if envs.VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC and B >= 8:
        t = with_moe_tunables(t, dedup_vec=True)
    sparse_max_b = (
        32
        if bool(
            getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", False)
            or getattr(envs, "VLLM_TPU_MK_ROW52_MOE", False)
        )
        else 16
    )
    bandf_sparse = bool(
        getattr(envs, "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE", False)
        and int(B) <= sparse_max_b
        and "fp4" not in (moe_weight_dtypes() or {}).values()
    )
    if bandf_sparse:
        sparse_kw: dict[str, Any] = {
            "local_wn": True,
            "small_batch_sparse": True,
        }
        if not bool(getattr(envs, "VLLM_TPU_MK_KERN_ROUTE_VEC", False)):
            sparse_kw["dedup_vec"] = True
        t = with_moe_tunables(t, **sparse_kw)
    # VLLM_TPU_MK_EXPERT_COPIES: the copies are placed in vector code
    # (`MoETunables.copy_rounds`), not by scalar Po2C passes over the hit experts.
    if envs.VLLM_TPU_MK_EXPERT_COPIES:
        t = with_moe_tunables(t, copy_rounds=True)
    # VLLM_TPU_MK_BUCKET_TUNE: per-bucket core / module knobs (`BUCKET_TUNE`).
    t = bucket_tune(t, B)
    t = _vmem_cuts(t, B)
    rings = envs.VLLM_TPU_MK_RINGS or _ring_s1(B)
    if rings:
        nbe, nbd = (int(x) for x in rings.split(":"))
        t = dataclasses.replace(t, nbe=nbe, nbd=nbd)
    elif (
        bandf_sparse
        and B <= 8
        and getattr(envs, "VLLM_TPU_MK_SMALL_BATCH_MB8", False)
        and REC != F32
    ):
        # MB=8 trims >= 4 MiB VMEM at B<=8 (~52.0-53.7 MiB even at 262K ctx / DCP=4),
        # so preserve 4-expert (nbe=12) + 9-dense ring depth without collapsing to 6.
        t = dataclasses.replace(t, nbe=12, nbd=9)
    elif (
        getattr(envs, "VLLM_TPU_MK_QSA_SMALL_BATCH", False)
        and B <= 16
        and t.nbe % 3 != 0
    ):
        t = dataclasses.replace(t, nbe=max(3, (t.nbe // 3) * 3))
    # B=36..48 sits below VLLM_TPU_MK_VMEM_CUT_ROWS (default 64, vmem_mib=62)
    # while HIER_EXACT_WIDTH + MOE_EP_OVERLAP / QSA_SELECT_OPT / XLAYER_PREFETCH
    # plus MXFP4 scales push B=48 nbe=9 past the 62.48M scoped VMEM limit
    # (63.31M) and B=36 nbd=10 above 61 MiB. Capping nbe, nbd to 6 (6 % 3 == 0)
    # keeps PIPE_EP / MOE_EP_OVERLAP active with >=3.5 MiB VMEM margin.
    if (
        36 <= B < 64
        and getattr(t, "vmem_mib", 62) < 64
        and (t.nbe > 6 or t.nbd > 6)
        and (
            getattr(envs, "VLLM_TPU_MK_MOE_EP_OVERLAP", False)
            or getattr(envs, "VLLM_TPU_MK_QSA_SELECT_OPT", False)
            or getattr(envs, "VLLM_TPU_MK_XLAYER_PREFETCH", False)
        )
    ):
        t = dataclasses.replace(t, nbe=min(t.nbe, 6), nbd=min(t.nbd, 6))
    # Pure Native FP8 (ebank = 2 MiB vs FP4 1 MiB) VMEM cap under 62 MiB scoped limit:
    # DCP<=1 B=32 -> 6:6 (preserves DCP=4 32=9:8 & PIPE_EP 6%3==0), DCP<=1 B=24 -> 6:8,
    # and B>=64 -> nbe<=6 (prevents 64=9:4 60.133 MiB static VMEM OOM).
    if (
        int(B) == 96
        and not rings
        and bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_B96_FAST", False))
        and "fp4" not in (moe_weight_dtypes() or {}).values()
        and "ring" not in {
            x.strip()
            for x in str(envs.VLLM_TPU_MK_VMEM_CUTS or "").split(",")
            if x.strip()
        }
        and (t.nbe > 3 or t.nbd > 3)
    ):
        t = dataclasses.replace(t, nbe=min(t.nbe, 3), nbd=min(t.nbd, 3))
    if (
        "fp4" not in (moe_weight_dtypes() or {}).values()
        and getattr(t, "vmem_mib", 62) < 64
    ):
        dcp = main_kv_dcp()
        if dcp <= 1 and 32 <= B < 36 and (t.nbe > 6 or t.nbd > 6):
            t = dataclasses.replace(t, nbe=min(t.nbe, 6), nbd=min(t.nbd, 6))
        elif ((dcp <= 1 and 24 <= B < 32) or B >= 64) and t.nbe > 6:
            t = dataclasses.replace(t, nbe=min(t.nbe, 6))
    if (envs.VLLM_TPU_MK_REL_FETCH_LARGE and B >= 48) or _gdnink_rel_fetch(B):
        t = replace_tiles(t, rel_fetch=True)
    if getattr(envs, "VLLM_TPU_MK_XLAYER_PREFETCH", False):
        t = replace_tiles(t, xlayer_prefetch=True)
    return t


_SUPPORTED_VMEM_CUTS = frozenset({"alias", "vmem64", "ring"})

# (expert, dense) ring slots per bucket under opt-in `ring` VMEM cut.
VMEM_CUT_RINGS: dict[int, tuple[int, int]] = {
    24: (12, 8),
    32: (12, 7),
    48: (12, 4),
    64: (12, 4),
    80: (12, 3),
    96: (9, 3),
    128: (6, 3),
}

# Opt-in extra ring depths unlocked when `hier == HIER_AR2D`, `ar2d_single_slot`,
# and `main_kv_dcp() <= 1`.
VMEM_CUT_RINGS_AR2D_SS: dict[int, tuple[int, int]] = {
    64: (12, 5),
    80: (12, 4),
    96: (12, 3),
    128: (9, 3),
}


def _vmem_cuts(t: Tiles, B: int) -> Tiles:
    """Apply opt-in `VLLM_TPU_MK_SCRATCH_ALIAS` and `VLLM_TPU_MK_VMEM_CUTS`.

    `VLLM_TPU_MK_VMEM_CUTS` runs for `B >= VLLM_TPU_MK_VMEM_CUT_ROWS` and
    supports `alias` (`Tiles.scratch_alias`), `vmem64` (scoped limit 62 -> 64 MiB),
    and `ring` (`VMEM_CUT_RINGS` / `VMEM_CUT_RINGS_AR2D_SS`). Unsupported tokens
    raise `ValueError`. `VLLM_TPU_MK_RINGS` / `VLLM_TPU_MK_RING_S1` override after.
    """
    upd: dict[str, Any] = {}
    if envs.VLLM_TPU_MK_SCRATCH_ALIAS:
        upd["scratch_alias"] = True
    raw = str(envs.VLLM_TPU_MK_VMEM_CUTS or "")
    cuts = {x.strip() for x in raw.split(",") if x.strip()}
    unknown = sorted(cuts - _SUPPORTED_VMEM_CUTS)
    if unknown:
        raise ValueError(
            f"VLLM_TPU_MK_VMEM_CUTS={raw!r} contains unsupported tokens {unknown}; "
            f"supported: {sorted(_SUPPORTED_VMEM_CUTS)}"
        )
    if cuts and int(envs.VLLM_TPU_MK_VMEM_CUT_ROWS) <= B:
        if "alias" in cuts:
            upd["scratch_alias"] = True
        if "vmem64" in cuts:
            upd["vmem_mib"] = 64
        if "ring" in cuts and not (main_kv_dcp() > 1 and B <= 32):
            ar2d_hier = HIER_AR2D if HIER_AR2D is not None else 4
            if (
                t.hier == ar2d_hier
                and getattr(t, "ar2d_single_slot", False)
                and main_kv_dcp() <= 1
                and B in VMEM_CUT_RINGS_AR2D_SS
            ):
                upd["nbe"], upd["nbd"] = VMEM_CUT_RINGS_AR2D_SS[B]
            elif B in VMEM_CUT_RINGS:
                upd["nbe"], upd["nbd"] = VMEM_CUT_RINGS[B]
    return replace_tiles(t, **upd) if upd else t


def gdn_meta_shared(B: int | None = None) -> bool:
    """`VLLM_TPU_MK_GDN_META_DEDUP` (and `VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS`)."""
    on = bool(envs.VLLM_TPU_MK_GDN_META_DEDUP)
    if not on or B is None:
        return on
    if _hxg_gm_on():
        return True
    return int(B) >= int(envs.VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS)


def _hxg_gm_on() -> bool:
    from vllm_torchtpu.models.qwen4_exp.experimental import hixglue

    return hixglue.on("VLLM_TPU_HXG_GDN_META")


def gm_bind_line(rank: int, tag: str, gdn_shared: bool, buckets: Any) -> str:
    """GM's per-rank bind line; refuses GM without `VLLM_TPU_MK_GDN_META_DEDUP=1`."""
    from vllm_torchtpu.models.qwen4_exp.experimental import hixglue

    if not gdn_shared:
        raise ValueError(
            "VLLM_TPU_HXG_GDN_META=1 needs VLLM_TPU_MK_GDN_META_DEDUP=1 "
            "(the shared-GDN-metadata program it extends)"
        )
    bucket_str = ",".join(str(int(b)) for b in buckets)
    return hixglue.bind_line(
        "VLLM_TPU_HXG_GDN_META",
        rank,
        f"whole step ({tag}): shared GDN metadata program at every bucket "
        f"({bucket_str})",
    )


def expand_gdn_meta(args: Any, k: int, n_gdn: int) -> list[Any]:
    """Expand shared GDN metadata run `(off, qsl, seq, *sts, *cks)` to per-layer run."""
    off, qsl, seq = args[k : k + GDN_META_SHARED]
    sts = args[k + GDN_META_SHARED : k + GDN_META_SHARED + n_gdn]
    cks = args[k + GDN_META_SHARED + n_gdn : k + GDN_META_SHARED + 2 * n_gdn]
    assert len(sts) == len(cks) == n_gdn, (len(sts), len(cks), n_gdn)
    per = [x for st, ck in zip(sts, cks, strict=True) for x in (st, off, ck, qsl, seq)]
    return [*args[:k], *per, *args[k + GDN_META_SHARED + 2 * n_gdn :]]


def _l47f_options(L: int, att_every: int) -> dict[str, Any]:
    from .qwen38_l47fold import l47f_options

    return l47f_options(L, att_every)


def _l47f_sink_out(L: int, att_every: int) -> bool:
    on = bool(_l47f_options(L, att_every))
    assert not (on and union_stats_on()), (
        "q38 L1-L47F: the sink export and wholestats share the call's third output"
    )
    return on


def _l47f_outs(L: int, att_every: int) -> tuple[str, ...]:
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.wholestep.qsa_full_l47f import (  # noqa: E501
        SINK_IDS,
    )

    return (SINK_IDS,) if _l47f_sink_out(L, att_every) else ()


def _kvw_kval() -> bool:
    return qsa_write_kval_enabled()


def _kvw_extra_outs() -> tuple[str, ...]:
    global _KVW_LOGGED
    kval, wall = _kvw_kval(), bool(envs.VLLM_TPU_MK_QSA_WRITE_ALL)
    if wall and not _KVW_LOGGED:
        _KVW_LOGGED = True
        if kval:
            logging.getLogger("vllm." + __name__).info(
                "q38 WFOLD whole step: QSA cache writes take kernel values "
                "(VLLM_TPU_MK_QSA_WRITE_ALL=1 VLLM_TPU_MK_QSA_WRITE_KVAL=1)"
            )
        else:
            logging.getLogger("vllm." + __name__).info(
                "q38 KVW-ALL whole step: QSA cache writes as one all-layer Pallas call "
                "(VLLM_TPU_MK_QSA_WRITE_ALL=1)"
            )
    return (CK_NEW, RING_NEW) if kval else ()


def _kvw_outs(outs: Any) -> tuple[Any, ...]:
    return tuple(outs[len(outs) - 2 :]) if _kvw_kval() else ()


def _kvw_specs(tp: Any) -> tuple[Any, ...]:
    return (tp, tp) if _kvw_kval() else ()


def _kvw_kw(kv: Any, kouts: tuple[Any, ...], tokens: int) -> dict[str, Any]:
    if not kouts:
        return {}
    return {"kernel_values": kernel_values_from_outputs(kv, *kouts, tokens)}


def _slice_dedup_tables(
    tables_flat: Any,
    n_qsa: int,
    main_idx: tuple[int, ...],
    comp_idx: tuple[int, ...],
    lo: int,
    hi: int,
) -> tuple[
    tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]],
    tuple[tuple[int, ...], tuple[int, ...]],
]:
    """Slice `[rings(n_qsa), u_mains(Um), u_comps(Uc)]` to QSA layer span `[lo, hi)`."""
    n_um = max(main_idx) + 1
    rings_all = tables_flat[:n_qsa]
    mains_all = tables_flat[n_qsa : n_qsa + n_um]
    comps_all = tables_flat[n_qsa + n_um :]
    if lo == 0 and hi == n_qsa:
        return (
            (tuple(rings_all), tuple(mains_all), tuple(comps_all)),
            (main_idx, comp_idx),
        )
    u_mains: list[Any] = []
    m_remap: dict[int, int] = {}
    sub_m_idx: list[int] = []
    for idx in main_idx[lo:hi]:
        loc = m_remap.get(idx)
        if loc is None:
            loc = len(u_mains)
            m_remap[idx] = loc
            u_mains.append(mains_all[idx])
        sub_m_idx.append(loc)
    u_comps: list[Any] = []
    c_remap: dict[int, int] = {}
    sub_c_idx: list[int] = []
    for idx in comp_idx[lo:hi]:
        loc = c_remap.get(idx)
        if loc is None:
            loc = len(u_comps)
            c_remap[idx] = loc
            u_comps.append(comps_all[idx])
        sub_c_idx.append(loc)
    return (
        (tuple(rings_all[lo:hi]), tuple(u_mains), tuple(u_comps)),
        (tuple(sub_m_idx), tuple(sub_c_idx)),
    )


def build_wholestep_call(
    mesh: Any,
    g: Any,
    B: int,
    layout: Any,
    qsa_layers: list[QSALayerCache],
    *,
    L: int = 44,
    budget: int,
    max_groups: int,
    norm_eps: float,
    rotary_dim: int,
    write: bool = True,
    interpret: bool = False,
    tiles: Tiles | None = None,
    tail: bool = False,
    stacked_meta: bool = False,
    n_defer_head: int = 0,
    packed_norms: bool = False,
    qsa_table_map: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    row54_stack_rows: tuple[int, ...] | None = None,
) -> tuple[Any, tuple, tuple, tuple]:
    """Build `(fn, in_specs, out_specs, donate_argnums)` for whole-step bucket `B`."""
    n_defer = int(n_defer_head)
    n_d = 3 * n_defer
    R = mesh.size
    T = T_VERIFY
    ex = ExecSpec(
        R=R,
        B=B,
        T=T,
        ctx=128,
        tiles=wholestep_tiles(B, max_groups) if tiles is None else tiles,
        interpret=interpret,
        live_rows=live_rows_for_bucket(B),
    )
    skip_pad = moe_skip_pad(ex)
    n_att = -(-L // g.att_every)
    n_gdn = L - n_att
    n_qsa = n_att + int(tail)
    assert len(qsa_layers) == n_qsa, (len(qsa_layers), n_qsa)
    pps = _idx_pps(max_groups, layout)

    def spec_for(layers: int, n_layers: int) -> Any:
        return wholestep_spec(
            g,
            R,
            L=layers,
            first="qsa",
            pool_gdn=True,
            qsa=dict(budget=budget),
            step=True,
            indexed=_with_main_call_options(
                dict(
                    max_groups=max_groups,
                    pages_per_seq=pps,
                    carrier="fp8",
                    n_layers=n_layers,
                    **indexed_options(B),
                    **(_l47f_options(layers, g.att_every) if layers == L else {}),
                )
            ),
            hc_fp8=envs.VLLM_TPU_MK_HC_FP8,
            hc_moe_fused=envs.VLLM_TPU_MK_HC_MOE_FUSED,
            hc_mixer_fused=bool(getattr(envs, "VLLM_TPU_MK_HC_MIXER_FUSED", False)),
            gdn_prefetch=envs.VLLM_TPU_MK_GDN_STATE_PREFETCH,
            # the main kernel only (a one-layer tail kernel keeps E / R slots)
            **({"expert_slots": expert_slots(g, R)} if layers > 1 else {}),
        )

    spec = spec_for(L, n_att)
    stats = union_stats_on() or _l47f_sink_out(L, g.att_every)
    kvw_extra = () if tail else _kvw_extra_outs()
    fn, k_specs, _, n_w = make_flat_segment_step(
        mesh,
        spec,
        ex,
        extra_outs=(KV_NEW, KR_NEW, IR_NEW)
        + ((UNION_STATS,) if union_stats_on() else ())
        + _l47f_outs(L, g.att_every)
        + kvw_extra,
    )
    M, MB, NS = ex.M, ex.MB, B // T
    tp, rep = P("tp"), P()
    from vllm_torchtpu.megakernel.core import kernel

    def weight_targets(sp: Any) -> list[tuple[int, ...] | None]:
        _, info = kernel.make_step(mesh, sp, ex)
        out: list[tuple[int, ...] | None] = []
        for name in info["plan"].w_names:
            sh = info["wshape"][name]
            if kernel.is_tupled_weight(sh):
                out += [None] * len(sh)
            else:
                out.append((R * sh[0][0],) + tuple(sh[0][1:]))
        return out

    targets = weight_targets(spec)
    x_specs = k_specs[2 : 2 + len(fn.extra_names)]
    hbm = {x for x, s in zip(fn.extra_names, x_specs) if s == tp}
    if tail:
        fn_t, k_specs_t, _, n_w_t = make_flat_segment_step(
            mesh, spec_for(1, 1), ex, extra_outs=(KV_NEW, KR_NEW, IR_NEW)
        )
        targets_t = weight_targets(spec_for(1, 1))
        x_specs_t = k_specs_t[2 : 2 + len(fn_t.extra_names)]
        hbm |= {x for x, s in zip(fn_t.extra_names, x_specs_t) if s == tp}
    else:
        n_w_t, targets_t = 0, []

    pad = jax.shard_map(
        lambda h: jnp.pad(h, ((0, M - B), (0, 0))),
        mesh=mesh,
        in_specs=tp,
        out_specs=tp,
        check_vma=False,
    )
    unpad = jax.shard_map(
        lambda r: r[:B], mesh=mesh, in_specs=tp, out_specs=tp, check_vma=False
    )
    pos0 = jnp.zeros((B,), jnp.int32)
    n_meta = 6 if stacked_meta else GDN_META * n_gdn
    n_meta_shared = GDN_SHARED + 2 * n_gdn
    n_meta_row54 = GDN_SHARED + 2
    if row54_stack_rows is not None:
        assert len(row54_stack_rows) == n_gdn, (len(row54_stack_rows), n_gdn)
    if qsa_table_map is not None:
        main_idx, comp_idx = qsa_table_map
        assert len(main_idx) == n_qsa and len(comp_idx) == n_qsa, (
            len(main_idx),
            len(comp_idx),
            n_qsa,
        )
        n_um = max(main_idx) + 1
        n_uc = max(comp_idx) + 1
        n_tab = n_qsa + n_um + n_uc
    else:
        main_idx = comp_idx = ()
        n_um = n_uc = 0
        n_tab = QSA_TABLES * n_qsa
    n_norm_args = 2 if packed_norms else 2 * n_qsa
    slots = _uaunpack_slots(
        [(lay.main_slot, lay.compressed_slot) for lay in qsa_layers]
    )
    scales = (qsa_layers[0].k_scale, qsa_layers[0].v_scale)
    assert all((lay.k_scale, lay.v_scale) == scales for lay in qsa_layers), (
        "one KV scale pair"
    )

    names = (
        "qsa_pool",
        "qsa_ck",
        "qsa_cktab",
        "qsa_nvis",
        "qsa_tail",
        "qsa_mtab",
        "qsa_off",
        "qsa_scales",
        "qsa_rope",
        "qsa_ctx",
        "qsa_ring",
        "qsa_rope_ck",
    )
    out_specs_in = tuple(tp if n in hbm else rep for n in names)
    step_inputs_fn = _idx_step_inputs(qsa_step_inputs)

    def per_rank_inputs(
        pool: Any,
        tables_flat: Any,
        positions: Any,
        starts: Any,
        context: Any,
        trig: Any,
        lo: int = 0,
        hi: int = n_att,
    ) -> tuple[Any, ...]:
        extra_in_kw: dict[str, Any] = {}
        if qsa_table_map is not None:
            tables, sub_map = _slice_dedup_tables(
                tables_flat, n_qsa, main_idx, comp_idx, lo, hi
            )
            extra_in_kw["table_map"] = sub_map
        else:
            tables = [
                tuple(tables_flat[i : i + QSA_TABLES])
                for i in range(0, n_tab, QSA_TABLES)
            ][lo:hi]
        d = step_inputs_fn(
            pool,
            tables,
            slots[lo:hi],
            trig,
            positions,
            starts,
            context,
            M=MB,
            T=T,
            pages_per_seq=pps,
            max_groups=max_groups,
            k_scale=scales[0],
            v_scale=scales[1],
            layer_major_tables=LONG_CONTEXT["hbm_tables"],
            **extra_in_kw,
        )
        return tuple(d[n] for n in names) + d["ring_raw"]

    inputs = jax.shard_map(
        per_rank_inputs,
        mesh=mesh,
        in_specs=(tp, rep, rep, rep, rep, rep),
        out_specs=out_specs_in + (tp, tp),
        check_vma=False,
    )
    inputs_t = jax.shard_map(
        lambda *a: per_rank_inputs(*a, lo=n_att, hi=n_qsa),
        mesh=mesh,
        in_specs=(tp, rep, rep, rep, rep, rep),
        out_specs=out_specs_in + (tp, tp),
        check_vma=False,
    )

    dcp_size = main_kv_dcp()
    n_dcp = 1 if dcp_size > 1 else 0

    def per_rank_writes(
        pool: Any,
        conv_ck: Any,
        rec_ck: Any,
        wb: Any,
        kv: Any,
        kr: Any,
        ir: Any,
        tables_flat: Any,
        positions: Any,
        starts: Any,
        context: Any,
        trig: Any,
        norms_flat: Any,
        ring: Any,
        tags: Any,
        *rest: Any,
    ) -> Any:
        if tail:
            kv_t, kr_t, ir_t, ring_t, tags_t, *rem = rest
            kv, kr, ir = (
                jnp.concatenate([a, b[:1]])
                for a, b in ((kv, kv_t), (kr, kr_t), (ir, ir_t))
            )
            ring = jnp.concatenate([ring, ring_t])
            tags = jnp.concatenate([tags, tags_t])
        else:
            rem = list(rest)
        if n_d:
            d_args, rem = rem[:n_d], rem[n_d:]
            d_cs = [
                c.reshape(c.shape[0], NS, 8, c.shape[-1]) for c in d_args[0::3]
            ]
            d_wbs = [
                w_b.astype(jnp.int32).reshape(w_b.shape[0], NS, T)
                for w_b in d_args[2::3]
            ]
            conv_ck = jnp.concatenate([*d_cs, conv_ck], axis=0)
            rec_ck = jnp.concatenate([*d_args[1::3], rec_ck], axis=0)
            wb = jnp.concatenate([*d_wbs, wb.astype(jnp.int32)], axis=0)
        rank = rem[:n_dcp]
        kouts = tuple(rem[n_dcp:])
        pool = scatter_gdn_ckpts_fast(
            pool, conv_ck, rec_ck, wb, layout=layout, interpret=interpret
        )
        if not write:
            return pool
        Bq = len(positions)
        rows = [
            (kr[o, :Bq], kv[o, :Bq, kv.shape[-1] // 2 :], ir[o, :Bq])
            for o in range(n_qsa)
        ]
        if packed_norms:
            pk_norms, pik_norms = norms_flat[0], norms_flat[1]
            norms = [(pk_norms[o], pik_norms[o]) for o in range(n_qsa)]
        else:
            norms = [tuple(norms_flat[2 * o : 2 * o + 2]) for o in range(n_qsa)]
        extra_wr_kw: dict[str, Any] = {}
        if qsa_table_map is not None:
            tables: Any = (
                tuple(tables_flat[:n_qsa]),
                tuple(tables_flat[n_qsa : n_qsa + n_um]),
                tuple(tables_flat[n_qsa + n_um :]),
            )
            extra_wr_kw["table_map"] = qsa_table_map
        else:
            tables = [
                tuple(tables_flat[i : i + QSA_TABLES])
                for i in range(0, n_tab, QSA_TABLES)
            ]
        dcp = (rank[0].reshape(1), dcp_size) if dcp_size > 1 else None
        return wholestep_qsa_writes(
            pool,
            rows,
            norms,
            tables,
            qsa_layers,
            positions,
            trig,
            starts,
            context,
            compress_ratio=4,
            norm_eps=norm_eps,
            rotary_dim=rotary_dim,
            max_query_len=T,
            num_requests=MB // T,
            dcp=dcp,
            compressed_dcp=dcp if compressed_dcp() else None,
            ring_tags=(ring, tags),
            **extra_wr_kw,
            **({} if tail else _kvw_kw(kv, kouts, Bq)),
        )

    writes = jax.shard_map(
        per_rank_writes,
        mesh=mesh,
        in_specs=(tp, tp, tp, rep, tp, tp, tp, rep, rep, rep, rep, rep, rep, tp, tp)
        + ((tp, tp, tp, tp, tp) if tail else ())
        + ((tp, tp, rep) * n_defer)
        + ((tp,) if dcp_size > 1 else ())
        + (() if tail else _kvw_specs(tp)),
        out_specs=tp,
        check_vma=False,
    )

    def _run_kernel(
        hidden: Any,
        w: list[Any],
        w_t: list[Any],
        pool: Any,
        rb: Any,
        wb: Any,
        hi: Any,
        qsl: Any,
        tables: Any,
        positions: Any,
        starts: Any,
        context: Any,
        trig: Any,
        norms: Any,
        rank: Any,
        defer: tuple[Any, ...] = (),
    ) -> tuple[Any, ...]:
        x = pad(hidden)
        *xin, ring, tags = inputs(pool, tables, positions, starts, context, trig)
        xs = dict(zip(names, xin, strict=True))
        xs.update(gdn_pool=pool, gdn_rb=rb, gdn_hi=hi.astype(jnp.int32))
        live = live_rows_inputs(ex, qsl, NS, T)
        xs.update(live)
        if skip_pad:
            xs["moe_valid_rows"] = _safe_valid_rows(starts, B)
        outs = fn(pos0, x, *(xs[k] for k in fn.extra_names), *w)
        res, conv_ck, rec_ck, kv, kr, ir = outs[:6]
        extra: tuple[Any, ...] = ()
        if tail:
            *xin_t, ring_t, tags_t = inputs_t(
                pool, tables, positions, starts, context, trig
            )
            xt = dict(zip(names, xin_t, strict=True))
            xt.update(live)
            if skip_pad:
                xt["moe_valid_rows"] = _safe_valid_rows(starts, B)
            outs_t = fn_t(pos0, res, *(xt[k] for k in fn_t.extra_names), *w_t)
            res, extra = outs_t[0], tuple(outs_t[1:4]) + (ring_t, tags_t)
        kouts = () if tail else _kvw_outs(outs)
        pool = writes(
            pool,
            conv_ck,
            rec_ck,
            wb,
            kv,
            kr,
            ir,
            tables,
            positions,
            starts,
            context,
            trig,
            norms,
            ring,
            tags,
            *extra,
            *defer,
            *rank,
            *kouts,
        )
        return (unpad(res), pool, outs[6]) if stats else (unpad(res), pool)

    def call(*args: Any) -> tuple[Any, ...]:
        hidden = args[0]
        w = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 : 1 + n_w], targets, strict=True)
        ]
        w_t = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 + n_w : 1 + n_w + n_w_t], targets_t, strict=True)
        ]
        i = 1 + n_w + n_w_t
        pool = args[i]
        meta = args[i + 1 : i + 1 + n_meta]
        i += 1 + n_meta
        if stacked_meta:
            st_stack, ck_stack, rows, ro, qsl, seq = meta
            st, ck = st_stack[rows], ck_stack[rows]
            meta = [x for o in range(n_gdn) for x in (st[o], ro, ck[o], qsl, seq)]
        defer = args[i : i + n_d]
        i += n_d
        tables = args[i : i + n_tab]
        i += n_tab
        positions, starts, context, trig = args[i : i + 4]
        norms = args[i + 4 : i + 4 + n_norm_args]
        rank = args[i + 4 + n_norm_args :]
        rb, wb, hi = gdn_blocks(meta, NS, write)
        return _run_kernel(
            hidden,
            w,
            w_t,
            pool,
            rb,
            wb,
            hi,
            meta[3],
            tables,
            positions,
            starts,
            context,
            trig,
            norms,
            rank,
            defer=defer,
        )

    def call_shared(*args: Any) -> tuple[Any, ...]:
        hidden = args[0]
        w = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 : 1 + n_w], targets, strict=True)
        ]
        w_t = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 + n_w : 1 + n_w + n_w_t], targets_t, strict=True)
        ]
        i = 1 + n_w + n_w_t
        pool = args[i]
        off, qsl, seq = args[i + 1 : i + 1 + GDN_SHARED]
        sts = args[i + 1 + GDN_SHARED : i + 1 + GDN_SHARED + n_gdn]
        cks = args[i + 1 + GDN_SHARED + n_gdn : i + 1 + n_meta_shared]
        i += 1 + n_meta_shared
        defer = args[i : i + n_d]
        i += n_d
        tables = args[i : i + n_tab]
        i += n_tab
        positions, starts, context, trig = args[i : i + 4]
        norms = args[i + 4 : i + 4 + n_norm_args]
        rank = args[i + 4 + n_norm_args :]
        rb, wb, hi = gdn_blocks_shared(off, qsl, seq, sts, cks, NS, write)
        return _run_kernel(
            hidden,
            w,
            w_t,
            pool,
            rb,
            wb,
            hi,
            qsl,
            tables,
            positions,
            starts,
            context,
            trig,
            norms,
            rank,
            defer=defer,
        )

    def call_row54(*args: Any) -> tuple[Any, ...]:
        assert row54_stack_rows is not None
        hidden = args[0]
        w = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 : 1 + n_w], targets, strict=True)
        ]
        w_t = [
            x if t is None or tuple(x.shape) == t else x.reshape(t)
            for x, t in zip(args[1 + n_w : 1 + n_w + n_w_t], targets_t, strict=True)
        ]
        i = 1 + n_w + n_w_t
        pool = args[i]
        off, qsl, seq, st_stack, ck_stack = args[i + 1 : i + 1 + n_meta_row54]
        i += 1 + n_meta_row54
        defer = args[i : i + n_d]
        i += n_d
        tables = args[i : i + n_tab]
        i += n_tab
        positions, starts, context, trig = args[i : i + 4]
        norms = args[i + 4 : i + 4 + n_norm_args]
        rank = args[i + 4 + n_norm_args :]
        rb, wb, hi = gdn_blocks_stacked(
            off, qsl, seq, st_stack, ck_stack, row54_stack_rows, NS, write
        )
        return _run_kernel(
            hidden,
            w,
            w_t,
            pool,
            rb,
            wb,
            hi,
            qsl,
            tables,
            positions,
            starts,
            context,
            trig,
            norms,
            rank,
            defer=defer,
        )

    in_specs = (
        (tp,)
        + (tp,) * (n_w + n_w_t)
        + (tp,)
        + (rep,) * n_meta
        + ((tp, tp, rep) * n_defer)
        + (rep,) * n_tab
        + (rep,) * 4
        + (rep,) * n_norm_args
        + ((tp,) if dcp_size > 1 else ())
    )
    out_specs = (tp, tp, tp) if stats else (tp, tp)
    donate = (1 + n_w + n_w_t,)
    if not stacked_meta and row54_stack_rows is not None:
        k = 2 + n_w + n_w_t
        row54_specs = in_specs[:k] + (rep,) * n_meta_row54 + in_specs[k + n_meta :]
        return call_row54, row54_specs, out_specs, donate
    if not stacked_meta and gdn_meta_shared(B):
        k = 2 + n_w + n_w_t
        shared_specs = in_specs[:k] + (rep,) * n_meta_shared + in_specs[k + n_meta :]
        return call_shared, shared_specs, out_specs, donate
    return call, in_specs, out_specs, donate
