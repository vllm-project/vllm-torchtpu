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
context,
trig)`: pads rows to the kernel's `M`, derives the GDN read / write blocks (as the
segment
call) and the QSA layers' extras with the stock addressing (`qwen38_wholestep_inputs`),
runs
the kernel, then — in the same function, on the donated pool — scatters the GDN
checkpoints
and writes every QSA layer's step tokens through the stock writer sequence
(`qwen38_wholestep_cache`). Returns `(residual, pool)`.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.megakernel.exec_spec import DebugOptions, ExecSpec, Tiles
from vllm_torchtpu.megakernel.models.qwen38_step import make_flat_segment_step
from vllm_torchtpu.megakernel.ops import F32, REC
from vllm_torchtpu.megakernel.wholestep.qsa_full import KV_NEW
from vllm_torchtpu.megakernel.wholestep.qsa_full_c import IR_NEW, KR_NEW, UNION_STATS
from vllm_torchtpu.megakernel.wholestep.spec import wholestep_spec
from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import main_kv_dcp

from .qwen38_scatter import scatter_gdn_ckpts_fast
from .qwen38_segment_call import (
    T_VERIFY,
    gdn_blocks,
    gdn_meta_count,
    given_blocks,
    ring_depths,
    segment_tiles,
)
from .qwen38_wholestep_cache import QSALayerCache, wholestep_qsa_writes
from .qwen38_wholestep_inputs import (
    GROUP,
    carrier_pages_per_block,
    qsa_step_inputs,
    ring_page_ids,
)

QSA_TABLES = 3  # per QSA layer: ring ids, main table, compressed table
# Served indexer options: page tables in HBM with per-layer SMEM windows, one request's
# scores
# at a time, and only the key chunks a request's rows can see (exact vs the stock
# selection,
# tests/megakernel/test_wholestep.py long mode). Without the last, every request streams
# max_groups keys per QSA layer: 22.4 ms at 64 rows for max_groups 8192 (j-dcafcac7).
LONG_CONTEXT = dict(hbm_tables=True, per_request_scores=True, bounded_chunks=True)
# `VLLM_TPU_MEGAKERNEL=...,wholeshard=1`: each rank scores and selects its own run of
# requests and
# the ranks exchange the selections in-kernel (`QSAFullIndexedBlock.shard_index`;
# exact).
SHARD_INDEX: bool = False
# `...,wholeunion=1`: each request's verify rows attend one union of their selections,
# streamed
# once (`QSAFullIndexedBlock.union_attn`; same tokens per row, f32 order of the softmax
# tiles).
UNION_ATTN: bool = False
# `...,wholestats=N` (with `wholeunion=1`): the call also returns per QSA layer and
# request the
# union size vs the rows' selections (`qsa_union_stats`); the runner logs them every N
# calls.
UNION_STATS_EVERY: int = 0
# `...,wholeloop=1`: a QSA layer's per-request work in a fori_loop (compile size flat in
# B).
LOOP_REQUESTS: bool = False
# `...,wholephys=1` (with `wholeunion=1`): union ids -> physical micro-page ids in one
# vector pass
# per request, so each attention copy issues from one SMEM load (same addresses; RPAd's
# recipe).
UNION_PHYS: bool = False
# `...,wholekeymp=N` (N divides the kernel pages of a pool block column: 2 or 4 served): the
# indexer's key stream copies N consecutive kernel pages per DMA (`manager_pages`) instead of
# one 16 KiB page per DMA. 0 = per page. Same keys, same scores.
KEY_MP: int = 0
# `...,wholekeyslots=N` (N > 2): the key stream's ring has N slots, so N - 1 chunks of 32
# kernel pages are in flight while one is scored (`QSAFullIndexedBlock.key_slots`). Same keys,
# same scores. `wholekeyslots=auto` (KEY_SLOTS_AUTO): the most slots that fit scoped VMEM in
# the row bucket (`key_slots_for`).
KEY_SLOTS: int = 2
KEY_SLOTS_AUTO = -1
# `...,wholekeylanes=128`: the key stream copies only lanes [0, 128) of each 256-lane FP8
# carrier row, the lanes the scores read (`QSAFullIndexedBlock.ck_lanes`): half the bytes and
# half the VMEM per key-ring slot. 0 = all 256 lanes. Same keys, same scores.
KEY_LANES: int = 0


def key_slots_for(B: int | None, mp: int = 0) -> int:
    """Key-ring slots of the `B`-row whole-step kernel. `auto`: 4 up to 48 rows (and at 64 rows
    when `mp >= 4` with `KEY_LANES == 128` frees the compressed-key table VMEM), 3 above.
    Each slot is 512 KiB of VMEM; measured with tpu_bench_wholestep_call (200K context, served
    MK env): 4 slots fit at b8-b32 (b16 with ~20 KiB to spare; 5 slots: 62.49M of 62.01M) and
    at b48 under main-KV DCP-2, and are 0.39 MiB over at b64 under DCP-2 without `mp=4`
    (62.39M of 62.06M), where `mp=4` frees ~9.6 MiB so 4 slots fit with >15 MiB headroom.
    Without a bucket (the operand-packing spec, which has no scratch): 2."""
    if KEY_SLOTS != KEY_SLOTS_AUTO:
        return KEY_SLOTS
    if B is None:
        return 2
    if mp >= 4 and KEY_LANES == 128 and 24 <= B <= 64:
        return 6
    return 4 if (B <= 48 or (B < 128 and mp >= 4 and KEY_LANES == 128)) else 3


def union_stats_on() -> bool:
    return UNION_ATTN and UNION_STATS_EVERY > 0


def compressed_dcp() -> bool:
    """VLLM_TPU_QSA_COMPRESSED_DCP under main-KV DCP: compressed keys split like the main KV."""
    return main_kv_dcp() > 1 and bool(envs.VLLM_TPU_QSA_COMPRESSED_DCP)


def indexed_options(B: int | None = None) -> dict:
    """The served indexer options (`LONG_CONTEXT`, the request-sharded selection, union attention,
    the main-KV DCP size, compressed-key DCP) of the `B`-row kernel (key-ring slots)."""
    return dict(
        LONG_CONTEXT,
        shard_index=SHARD_INDEX,
        union_attn=UNION_ATTN,
        union_stats=union_stats_on(),
        loop_requests=LOOP_REQUESTS,
        union_phys=UNION_ATTN and UNION_PHYS,
        dcp=main_kv_dcp(),
        compressed_dcp=compressed_dcp(),
        async_dma=envs.VLLM_TPU_MK_QSEL_ASYNC,
        xreq_prefetch=xreq_prefetch_for(B),
        select_nvis=envs.VLLM_TPU_MK_QSA_SELECT_NVIS or 2,
        manager_pages=KEY_MP,
        key_slots=key_slots_for(B),
        ck_lanes=KEY_LANES,
    )


def main_call_options(B: int | None = None) -> dict:
    """Main whole-step call and MK draft step (which passes its own `skip_idle`):
    VLLM_TPU_MK_QSA_XMERGE (one exchange per QSA layer), VLLM_TPU_MK_WHOLE_SKIP_IDLE
    (request loops stop after the last live request) and VLLM_TPU_MK_QSA_UNION_SPLIT
    (union tiles split over the ranks sharing a KV head), VLLM_TPU_MK_QSA_EARLY_LOADS
    and VLLM_TPU_MK_QSA_PAIR_SCORE (`QSAFullStepBlock`). Empty when all are off, so
    the spec is unchanged."""
    out: dict = {}
    if envs.VLLM_TPU_MK_QSA_XMERGE:
        out["xmerge"] = True
    if envs.VLLM_TPU_MK_WHOLE_SKIP_IDLE and LOOP_REQUESTS:
        out["skip_idle"] = True
    dcp = main_kv_dcp()
    usplit = envs.VLLM_TPU_MK_QSA_UNION_SPLIT
    if (
        usplit > dcp
        and usplit % dcp == 0
        and UNION_ATTN
        and (dcp <= 1 or B is None or B >= UNION_SPLIT_DCP_MIN_ROWS)
    ):
        out["union_split"] = usplit
    if envs.VLLM_TPU_MK_QSA_EARLY_LOADS:
        out["early_loads"] = True
    if envs.VLLM_TPU_MK_QSA_PAIR_SCORE:
        out["pair_score"] = True
    return out


# Under main-KV DCP-2, 4-rank union_split=4 cuts sparse main KV HBM reads in half
# and pays off strongly at B >= 32 (b64: -321.5 us, b32: -172.5 us),
# whereas at B <= 16 the 3-peer ICI exchange and sync jitter outweigh the smaller KV
# savings (b16: +18.7 us, b8: +23.1 us / aa=3.00%).
UNION_SPLIT_DCP_MIN_ROWS = 32


# Under main-KV DCP-2 the union tile stream across requests stops paying above 48 rows
# (tpu_bench_wholestep_call, c32 env, scoped kernel op vs without it: b24 -41, b32 -51,
# b48 -90, b64 +183 us; j-7d315b5f).
XREQ_STREAM_DCP_MAX_ROWS = 48


def expert_slots(g: Any, R: int) -> int:
    """Routed-expert slots per rank: the rank's own `E / R` plus
    VLLM_TPU_MK_EXPERT_COPIES copies of other ranks' experts (0: no copies)."""
    copies = envs.VLLM_TPU_MK_EXPERT_COPIES
    # default_eplb_cores: copy slot k holds its owner's expert (layer + k) % (E / R),
    # distinct only below E / R copies.
    er = g.E // R
    assert 0 <= copies < er, f"VLLM_TPU_MK_EXPERT_COPIES={copies}, E / R = {er}"
    return g.E // R + copies if copies else 0


def xreq_prefetch_for(B: int | None) -> int:
    """Prefetch next-request union metadata & loop rows (`bit 1`) and union tile stream (`bit 0`)."""
    x = envs.VLLM_TPU_MK_QSA_XREQ_PREFETCH | 2
    rows = envs.VLLM_TPU_MK_QSA_XREQ_STREAM_ROWS
    if B is None or not (rows and rows <= B):
        return x
    if main_kv_dcp() > 1 and B > XREQ_STREAM_DCP_MAX_ROWS:
        return x
    return x | 1


# VLLM_TPU_MK_BUCKET_TUNE: knob overrides per row bucket (core `Tiles` fields or
# `<block>.<field>` tunables), measured with tpu_bench_wholestep_call (~/q38f/d1/BUCKETS.md).
# rel_fetch (trace-time-decoded dense refills; exact): j-01f264b1, bitwise at b4/b8/b16,
# 3.84 -> 3.67 / 4.11 -> 3.95 / 5.33 -> 5.14 ms per call. No VMEM headroom for deeper rings
# even at b4 (nbd 14 / nbe 16: 66 MiB of 62).
# moe.topk_lanes (Batcher top-k on lanes instead of ten cross-lane max reductions; the
# keys are distinct, so the same picks): tpu_bench_wholestep_call j-05dba402, output hashes
# identical, -16/-19/-18/-18/-15/-14 us at b4/b8/b16/b24/b32/b48, b64 within noise.
BUCKET_TUNE: dict[int, dict[str, Any]] = {
    4: {"rel_fetch": True, "moe.topk_lanes": True},
    8: {"rel_fetch": True, "moe.topk_lanes": True},
    16: {"rel_fetch": True, "moe.topk_lanes": True},
    # exos j-fd684c46 (bitwise): b24 6.46 -> 6.27, b32 7.32 -> 7.19 ms. lazy=false and the
    # nbe/nbd trades (14/8, 10/12, 8/8) are within noise or worse on top of rel_fetch.
    24: {"rel_fetch": True, "moe.topk_lanes": True},
    32: {"rel_fetch": True, "moe.topk_lanes": True},
    48: {"rel_fetch": True, "moe.topk_lanes": True},
    64: {"rel_fetch": True, "moe.topk_lanes": True},
    96: {"rel_fetch": True, "moe.topk_lanes": True},
    128: {"rel_fetch": True, "moe.topk_lanes": True},
}
# VLLM_TPU_MK_BUCKET_TUNE_WIDE=1: preserved for compatibility; rel_fetch is now on by
# default at b48/b64 (L45 partial-cycle hang fixed; output hash identical).
if os.environ.get("VLLM_TPU_MK_BUCKET_TUNE_WIDE", "0") == "1":
    for _b in (48, 64):
        BUCKET_TUNE.setdefault(_b, {})["rel_fetch"] = True


def _tile_value(v: Any) -> Any:
    if not isinstance(v, str):
        return v
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return int(v)


def _apply_tile_overrides(t: Tiles, over: dict[str, Any]) -> Tiles:
    core = {k: _tile_value(v) for k, v in over.items() if "." not in k}
    blocks: dict[str, dict[str, Any]] = {}
    for k, v in over.items():
        if "." in k:
            blk, field = k.split(".", 1)
            blocks.setdefault(blk, {})[field] = _tile_value(v)
    if core:
        t = dataclasses.replace(t, **core)
    return t.with_blocks(blocks) if blocks else t


def head_segment_tiles(B: int) -> Tiles:
    """The head segment calls' tiles (layers before the first QSA layer): `segment_tiles` with
    the exact knobs `wholestep_tiles` applies to the whole-step call
    (VLLM_TPU_MK_AR_HIER_SMALL, BUCKET_TUNE's rel_fetch and moe.topk_lanes,
    VLLM_TPU_MK_GDN_CKPT_OVERLAP; tests/megakernel/test_qwen38_segment.py checks the
    head segment bitwise)."""
    t = segment_tiles(B)
    if envs.VLLM_TPU_MK_AR_HIER_SMALL and B <= 8 and t.hier == 2:
        t = dataclasses.replace(t, hier=1)
    if envs.VLLM_TPU_MK_BUCKET_TUNE:
        t = _apply_tile_overrides(t, BUCKET_TUNE.get(B, {}))
    if envs.VLLM_TPU_MK_GDN_CKPT_OVERLAP:
        t = t.with_blocks({"gdn": {"ckpt_overlap": True}})
    return t


def wholestep_tiles(B: int, max_groups: int = 0, flat_rows: int = 0) -> Tiles:
    """`_wholestep_tiles`; `flat_rows`: one-round all-reduce (`hier=0`) up to that many
    rows (the target call passes VLLM_TPU_MK_AR_FLAT_ROWS, the MTP draft kernels 0).
    With main-KV DCP-2 up to 32 rows the expert ring drops one more 2 MiB
    slot: the pair exchange buffers and the doubled-head union attention put b32 (f32 state)
    over scoped VMEM (tpu_bench_wholestep_call j-677db355: CompileTimeScopedVmemOom), and the
    owned-only per-rank unions (`qu_id` / `qu_cd` / `qgu_*` x2) b16 too (served j-af65b422:
    62.49M at qwen38_mk_whole_b16)."""
    t = _wholestep_tiles(B, max_groups)
    if main_kv_dcp() > 1 and B <= 32:
        # Above 32 rows the GDN chunk gather (no NS-sized pg_rec) leaves room for the full
        # expert ring: at b48 the trimmed 5 slots cost 0.3-0.4 ms per call vs 6 (j-74ef730a).
        t = dataclasses.replace(t, nbe=t.nbe - 1)
    # Head-major GDN state update on the chunked (WIDE, > 16 rows) path: per-head states stay
    # in vregs (same-pod A/B j-ed2d3a52: b32 8.42 -> 8.24 ms, b64 14.28 -> 13.99 ms; gdn_rec was
    # 1.7x its VPU floor). Reassociates the f32 sums (`GDNTunables` "approx").
    # VLLM_TPU_MK_GDN_HM=0 restores the whole-state update.
    if os.environ.get("VLLM_TPU_MK_GDN_HM", "1") not in ("", "0"):
        t = t.with_blocks({"gdn": {"gdn_head_major": True}})
    # VLLM_TPU_MK_GDN_CKPT_OVERLAP: GDN checkpoint writes in the AR's wait (exact).
    if envs.VLLM_TPU_MK_GDN_CKPT_OVERLAP:
        t = t.with_blocks({"gdn": {"ckpt_overlap": True}})
    # VLLM_TPU_MK_AR_HIER_SMALL: hier=1 up to 8 rows (exact; envs.py).
    if envs.VLLM_TPU_MK_AR_HIER_SMALL and B <= 8 and t.hier == 2:
        t = dataclasses.replace(t, hier=1)
    if flat_rows >= B:  # hier=0 fits scoped VMEM up to 8 rows (envs.py)
        t = dataclasses.replace(t, hier=0)
    # VLLM_TPU_MK_HIER=N (bench sweeps): override the all-reduce hierarchy.
    hier = os.environ.get("VLLM_TPU_MK_HIER", "")
    if hier:
        t = dataclasses.replace(t, hier=int(hier))
    # VLLM_TPU_MK_EXPERT_COPIES: the copies are placed in vector code
    # (`MoETunables.copy_rounds`), not by scalar passes over the hit experts.
    if envs.VLLM_TPU_MK_EXPERT_COPIES:
        t = t.with_blocks({"moe": {"copy_rounds": True}})
    # VLLM_TPU_MK_ROW_BUCKET: each expert's e13 / e2 on its gathered routed rows (PIPE_EP;
    # bitwise vs the dense loop). Restored off by default since dense PIPE_EP is faster for B<=64.
    if envs.VLLM_TPU_MK_ROW_BUCKET:
        t = t.with_blocks({"moe": {"row_bucket": True}})
    # VLLM_TPU_MK_BUCKET_TUNE: per-bucket core / block knobs (BUCKET_TUNE, by row bucket).
    if envs.VLLM_TPU_MK_BUCKET_TUNE:
        t = _apply_tile_overrides(t, BUCKET_TUNE.get(B, {}))
    t = _vmem_cuts(t, B)
    # VLLM_TPU_MK_TILES="nbd=14,rel_fetch=1,gdn.gdn_bufs=3" (bench sweeps): any core field or
    # `<block>.<field>` tunable.
    over = os.environ.get("VLLM_TPU_MK_TILES", "")
    if over:
        t = _apply_tile_overrides(
            t, dict(kv.split("=", 1) for kv in over.split(",") if kv)
        )
    # VLLM_TPU_MK_RINGS=nbe:nbd (bench sweeps): override the ring depths.
    rings = os.environ.get("VLLM_TPU_MK_RINGS", "")
    if rings:
        nbe, nbd = (int(x) for x in rings.split(":"))
        t = dataclasses.replace(t, nbe=nbe, nbd=nbd)
    return t


DEFAULT_DCP_VMEM_CUTS = "io,chunk,acc,lean,vmem64,ring"
DEFAULT_DCP_NOCHUNK_RING_CUTS = "acc,lean,vmem64,ring"
DEFAULT_DCP_WIDE_NOCHUNK_CUTS = "io,acc,lean,vmem64,ring"
DEFAULT_DCP_VMEM_CUT_MIN_ROWS = 4
DEFAULT_DCP_VMEM_CUT_MAX_ROWS = 128
DEFAULT_LARGE_BUCKET_VMEM_CUT_MIN_ROWS = 96


def _vmem_cuts(t: Tiles, B: int) -> Tiles:
    """Apply VMEM cuts when configured or by default on DCP-2 4..128-row buckets
    (and unconditionally on 96/128-row buckets so both DCP-1/DCP-2 whole-step and
    T=4 MK draft calls fit inside 63.94 MiB Scoped VMEM without altering B<=64)."""
    raw_cuts = os.environ.get("VLLM_TPU_MK_VMEM_CUTS", "")
    if raw_cuts.lower() in ("none", "0", "off"):
        return t
    if not raw_cuts:
        if DEFAULT_LARGE_BUCKET_VMEM_CUT_MIN_ROWS <= B <= DEFAULT_DCP_VMEM_CUT_MAX_ROWS:
            spec = DEFAULT_DCP_VMEM_CUTS
            cuts = {x for x in spec.split(",") if x}
            cut_rows = DEFAULT_DCP_VMEM_CUT_MIN_ROWS
        elif (
            main_kv_dcp() > 1
            and DEFAULT_DCP_VMEM_CUT_MIN_ROWS <= B <= 64
        ):
            if B <= 8 or (25 <= B <= 32):
                spec = DEFAULT_DCP_NOCHUNK_RING_CUTS
            elif B > 32:
                spec = DEFAULT_DCP_WIDE_NOCHUNK_CUTS
            else:
                spec = DEFAULT_DCP_VMEM_CUTS
            cuts = {x for x in spec.split(",") if x}
            cut_rows = DEFAULT_DCP_VMEM_CUT_MIN_ROWS
        else:
            return t
    else:
        cuts = {x for x in raw_cuts.split(",") if x}
        cut_rows = int(os.environ.get("VLLM_TPU_MK_VMEM_CUT_ROWS", "33") or 33)
    if not cuts or cut_rows > B:
        return t
    upd: dict[str, Any] = {}
    if "io" in cuts:
        upd["hbm_io"] = True
    if "chunk" in cuts:
        upd["io_chunk"] = 16
    if "acc" in cuts:
        upd["acc_fit"] = True
    if "lean" in cuts:
        upd["lean_scratch"] = True
    if "vmem64" in cuts:
        upd["vmem_mib"] = 64
    if "ring" in cuts:
        if B <= 16:
            # Keep nbe=12 (TE=3) to restore pipe_ep on b8 & b16 under dcp=2.
            upd["nbe"], upd["nbd"] = 12, t.nbd
        elif B <= 32 and main_kv_dcp() > 1:
            # Keep nbe=9 (TE=3); 9:8 fits without hbm_io/io_chunk under dcp=2.
            upd["nbe"], upd["nbd"] = 9, 8
        elif B <= 64 and main_kv_dcp() > 1 and not raw_cuts:
            # Deeper 9-slot expert ring (3 PIPE_EP experts vs 2) within 64 MiB.
            upd["nbe"], upd["nbd"] = 9, t.nbd
        elif B in VMEM_CUT_RINGS and not (main_kv_dcp() > 1 and B <= 32):
            upd["nbe"], upd["nbd"] = VMEM_CUT_RINGS[B]
    return dataclasses.replace(t, **upd)


# (expert, dense) ring slots per bucket with the VMEM cuts on (`ring` in
# VLLM_TPU_MK_VMEM_CUTS, with io,chunk,acc,lean,vmem64; AOT tpu7x compile at L=5,
# ~/q38f/d1/VMEM_C.md): the 12-slot expert ring back above 16 rows (stock 6). Device
# margin (of 63.94M): b32 2.2 MiB at (12, 7) (0.16 at (12, 8)), b48 > 2, b64 0.6,
# b96 ~0.6 at 9 slots (10: +1.4 over). b24 / b32 only with VLLM_TPU_MK_VMEM_CUT_ROWS <= 24.
VMEM_CUT_RINGS: dict[int, tuple[int, int]] = {
    24: (12, 8),
    32: (12, 7),
    48: (12, 4),
    64: (12, 4),
    96: (6, 3),
    128: (4, 3),
}


def _wholestep_tiles(B: int, max_groups: int = 0) -> Tiles:
    """Segment tiles, with the 64-row ring depths from 48 rows up: at 48 rows the segment's
    (6, 10) rings leave the whole-step kernel 0.65 MiB over the 62 MiB VMEM limit (w01
    j-508c1d10: CompileTimeScopedVmemOom 62.63M at qwen38_mk_whole_b48). Past 32768 groups
    (262K contexts) the 16-row kernel's selection temporaries double and miss by 0.13 MiB
    (j-38d236d7: 62.23M at 65536 groups), so up to 16 rows the expert ring drops one 2 MiB slot.
    An f32 GDN state (`VLLM_TPU_MK_GDN_REC_F32=1`) on the WIDE rows (17..47) misses by 0.43 MiB
    (j-f4f467fc: 64.37M at qwen38_mk_whole_b32; 2.16 MiB in tpu_bench_wholestep_call j-5ae41ffb,
    where one expert slot fell 8 KiB short): the chunked GDN state ring (f32 chunk 3 MiB) drops
    from 3 to 2 buffers there; scheduling only. Up to 16 rows (whole-state path, f32 `recb`) it
    misses by 0.30 MiB (j-4aeaf924: 62.30M at qwen38_mk_whole_b16): one more expert slot.
    Above 32 rows the GDN chunks read their states from the pool per `recb` slot (chunk
    gather, `qwen38_gdn_pool`; no NS-sized `pg_rec`); above 64 rows the dense ring drops to
    3 slots. Scratch (f32 state): b48 42.1 / b64 47.9 / b96 53.7 MiB (CPU plan)."""
    if B >= 128:
        return segment_tiles(B, rings=(6, 3)).with_blocks({"gdn": {"gdn_bufs": 2}})
    if B > 64:
        t = segment_tiles(B, rings=(6, 3))
        return t.with_blocks({"gdn": {"gdn_bufs": 2}}) if REC == F32 else t
    if B >= 48:
        t = segment_tiles(B, rings=(6, 4))
        return t.with_blocks({"gdn": {"gdn_bufs": 2}}) if REC == F32 else t
    if REC == F32 and B > 16:
        return segment_tiles(B).with_blocks({"gdn": {"gdn_bufs": 2}})
    if B <= 16 and (max_groups > 32768 or REC == F32):
        nbe, nbd = ring_depths(B)
        drop = int(max_groups > 32768) + int(REC == F32)
        return segment_tiles(B, rings=(nbe - drop, nbd))
    return segment_tiles(B)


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
    stack_rows: tuple[int, ...] | None = None,
    pre_rows: tuple[int, int] | None = None,
    ckpt_write: bool | None = None,
    row_io: bool = False,
) -> tuple[Any, tuple, tuple, tuple]:
    """`tail` (VLLM_TPU_MK_WHOLE_L47): the last QSA layer (model layer 47) runs as a
    second, one-layer kernel (`wholestep_spec(L=1)`) right after the `L`-layer one, in
    this function; `qsa_layers`, the tables and the norms then carry it last, and its
    step tokens go through the same cache writer as the other QSA layers. Weights:
    the `L`-layer kernel's, then the tail kernel's. `stack_rows`: the GDN metadata
    as the staged walk's stacks (see `gdn_blocks`); `pre_rows`: as `gdn_prep`'s
    block ids, this call's GDN layers in rows `row0 ..` of its `rows`
    (`build_segment_call`).
    `ckpt_write` (default VLLM_TPU_MK_GDN_CKPT_WRITE): the kernel writes the
    GDN checkpoints into the pool itself where it can (`Qwen38PoolGDN.writes_ckpts`),
    and there is no scatter. `row_io`: `hidden` and the residual at `B` rows
    (`build_segment_call`)."""
    R = mesh.size
    T = T_VERIFY
    if ckpt_write is None:
        ckpt_write = envs.VLLM_TPU_MK_GDN_CKPT_WRITE
    # VLLM_TPU_MK_SCOPES=N: per-phase named scopes in the kernel (profiling only).
    scopes = int(os.environ.get("VLLM_TPU_MK_SCOPES", "0") or 0)
    # VLLM_TPU_MK_DEBUG_SKIP=experts,comm,...: phase ablation (benchmarks only; wrong outputs).
    skip = frozenset(
        x for x in os.environ.get("VLLM_TPU_MK_DEBUG_SKIP", "").split(",") if x
    )
    if tiles is None:
        tiles = wholestep_tiles(B, max_groups, envs.VLLM_TPU_MK_AR_FLAT_ROWS)
    if row_io:
        tiles = dataclasses.replace(tiles, row_io=True)
    ex = ExecSpec(
        R=R,
        B=B,
        T=T,
        ctx=128,
        tiles=tiles,
        interpret=interpret,
        debug=DebugOptions(scopes=scopes, skip=skip),
    )
    # QSA layers in the L-layer kernel (first="qsa": a partial last cycle is its QSA
    # layer, VLLM_TPU_MK_WHOLE_L45).
    n_att = -(-L // g.att_every)
    n_gdn = L - n_att
    n_qsa = n_att + int(tail)  # QSA layers written by this call
    assert len(qsa_layers) == n_qsa, (len(qsa_layers), n_qsa)
    # Main page-table columns up to the context cap (`max_groups` groups of GROUP
    # tokens): one per pool block, as wide as the runner's tables (512 at 512-token
    # blocks; a wider table is padding the kernel never reads, `_fit` / crop).
    block = layout.pool_shape[1]
    assert max_groups * GROUP % block == 0, (max_groups, block)
    pps = max_groups * GROUP // block
    lp = block // 128
    physical = carrier_pages_per_block(
        jax.ShapeDtypeStruct(layout.pool_shape, jnp.dtype(layout.pool_dtype))
    )
    mp = KEY_MP
    if (
        not mp
        and lp >= 4
        and lp % 4 == 0
        and physical % 4 == 0
        and max_groups % 1024 == 0
        and (max_groups // 32) % 4 == 0
    ):
        mp = 4

    def spec_for(layers: int, n_layers: int):
        return wholestep_spec(
            g,
            R,
            L=layers,
            first="qsa",
            pool_gdn=True,
            qsa=dict(budget=budget),
            step=True,
            indexed=dict(
                max_groups=max_groups,
                pages_per_seq=pps,
                carrier="fp8",
                n_layers=n_layers,
                **{
                    **indexed_options(B),
                    "manager_pages": mp,
                    "key_slots": key_slots_for(B, mp),
                    "xreq_prefetch": xreq_prefetch_for(B),
                },
                **main_call_options(B),
            ),
            hc_fp8=envs.VLLM_TPU_MK_HC_FP8,
            dense_fp8=envs.VLLM_TPU_MK_DENSE_FP8,
            gdn_prefetch=envs.VLLM_TPU_MK_GDN_STATE_PREFETCH,
            gdn_ckpt_write=ckpt_write,
            # the main kernel only (a one-layer tail kernel keeps E / R slots)
            expert_slots=expert_slots(g, R) if layers > 1 else 0,
            gdn_ids_rows=pre_rows if layers > 1 else None,
        )

    spec = spec_for(L, n_att)
    stats = union_stats_on()
    fn, k_specs, _, n_w = make_flat_segment_step(
        mesh,
        spec,
        ex,
        extra_outs=(KV_NEW, KR_NEW, IR_NEW) + ((UNION_STATS,) if stats else ()),
    )
    M, NS = ex.M, B // T
    tp, rep = P("tp"), P()
    # Planned global weight shapes: the packer hands tiled operands over 3-D ([L*nt, tk,
    # N],
    # the same bytes) and they are reshaped to [L, nt, tk, N] here, under jit, for free.
    # Every 4-D operand is re-laid out by an execute_as_strided program per call at the
    # torch_tpu boundary (q32/q40: all copied operands are 4-D, no 3-D one is).
    from vllm_torchtpu.megakernel import kernel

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
    if tail:  # model layer 47: QSA + MoE, no GDN layer
        fn_t, k_specs_t, _, n_w_t = make_flat_segment_step(
            mesh, spec_for(1, 1), ex, extra_outs=(KV_NEW, KR_NEW, IR_NEW)
        )
        targets_t = weight_targets(spec_for(1, 1))
        x_specs_t = k_specs_t[2 : 2 + len(fn_t.extra_names)]
        hbm |= {x for x, s in zip(fn_t.extra_names, x_specs_t) if s == tp}
    else:
        n_w_t, targets_t = 0, []

    pad = jax.shard_map(
        lambda h: jnp.pad(h, ((0, ex.IO_ROWS - B), (0, 0))),
        mesh=mesh,
        in_specs=tp,
        out_specs=tp,
        check_vma=False,
    )
    unpad = jax.shard_map(
        lambda r: r[:B], mesh=mesh, in_specs=tp, out_specs=tp, check_vma=False
    )
    pos0 = jnp.zeros((B,), jnp.int32)
    n_meta = gdn_meta_count(n_gdn, stack_rows, pre_rows)
    assert pre_rows is None or pre_rows[0] + n_gdn <= pre_rows[1], (pre_rows, n_gdn)
    n_tab = QSA_TABLES * n_qsa
    slots = [(lay.main_slot, lay.compressed_slot) for lay in qsa_layers]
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
    )
    out_specs_in = tuple(tp if n in hbm else rep for n in names)

    def all_ring_ids(tables_flat, context):
        # Every layer's, in each caller alike, so XLA computes them once.
        n = len(context)
        return ring_page_ids(tables_flat[0:n_tab:QSA_TABLES], n, min(n, M // T))

    dcp_size = main_kv_dcp()

    def per_rank_inputs(
        pool, tables_flat, positions, starts, context, trig, *rank, lo=0, hi=n_att
    ):
        tables = [
            tuple(tables_flat[i : i + QSA_TABLES]) for i in range(0, n_tab, QSA_TABLES)
        ][lo:hi]
        dcp = (rank[0].reshape(1), dcp_size) if (dcp_size > 1 and rank) else None
        d = qsa_step_inputs(
            pool,
            tables,
            slots[lo:hi],
            trig,
            positions,
            starts,
            context,
            M=M,
            T=T,
            pages_per_seq=pps,
            max_groups=max_groups,
            k_scale=scales[0],
            v_scale=scales[1],
            layer_major_tables=LONG_CONTEXT["hbm_tables"],
            manager_pages=mp,
            ring_ids=all_ring_ids(tables_flat, context)[lo:hi],
            writer_pages=write,
            dcp=dcp,
        )
        return (
            tuple(d[n] for n in names)
            + (d["ring_tags"], d["rope_rows"])
            + ((d["writer_pages"],) if write else ())
        )

    # Kernel extras, then the ring tags and rope rows the cache writer reuses. Its ring
    # rows are the kernel's own `qsa_ring` operand (an HBM input the kernel only reads):
    # the raw rows differ only where the context is empty, which every ring update
    # masks, and keeping them across the kernel cost two copies.
    assert "qsa_ring" in hbm, "the writer reuses the per-rank qsa_ring operand"
    # ... and, when the call writes, the writer's page lookups (`writer_page_lookups`).
    writer_specs = (tp, tp) + ((tp,) if write else ())
    in_specs_in = (tp, rep, rep, rep, rep, rep) + ((tp,) if dcp_size > 1 else ())
    inputs = jax.shard_map(
        per_rank_inputs,
        mesh=mesh,
        in_specs=in_specs_in,
        out_specs=out_specs_in + writer_specs,
        check_vma=False,
    )
    inputs_t = jax.shard_map(
        lambda *a: per_rank_inputs(*a, lo=n_att, hi=n_qsa),
        mesh=mesh,
        in_specs=in_specs_in,
        out_specs=out_specs_in + writer_specs,
        check_vma=False,
    )

    # The GDN checkpoints the scatter writes: (conv, rec, write blocks), or none
    # when the kernel wrote them.
    ckpt_specs = (tp, tp, rep) if fn.ckpts else ()

    def per_rank_writes(
        pool,
        ckpts,
        kv,
        kr,
        ir,
        tables_flat,
        positions,
        starts,
        context,
        trig,
        norms_flat,
        ring,
        tags,
        rope_rows,
        *rest,
    ):
        pages, rest = (rest[0], rest[1:]) if write else (None, rest)
        if tail:  # the tail kernel's rows: layer n_att of this call's QSA layers
            kv_t, kr_t, ir_t, ring_t, tags_t, *rank = rest
            kv, kr, ir = (
                jnp.concatenate([a, b[:1]])
                for a, b in ((kv, kv_t), (kr, kr_t), (ir, ir_t))
            )
            ring = jnp.concatenate([ring, ring_t])
            tags = jnp.concatenate([tags, tags_t])
        else:
            rank = rest
        if ckpts:
            pool = scatter_gdn_ckpts_fast(
                pool, *ckpts, layout=layout, interpret=interpret
            )
        if not write:
            return pool
        Bq = len(positions)
        rows = [
            (kr[o, :Bq], kv[o, :Bq, kv.shape[-1] // 2 :], ir[o, :Bq])
            for o in range(n_qsa)
        ]
        norms = [tuple(norms_flat[2 * o : 2 * o + 2]) for o in range(n_qsa)]
        tables = [
            tuple(tables_flat[i : i + QSA_TABLES]) for i in range(0, n_tab, QSA_TABLES)
        ]
        # Main-KV DCP: this rank's pair rank, the QSA layers' `dcp_rank` buffer (int32 [1] per
        # rank; `axis_index` lowers to a partition id, which the served SPMD compile refuses).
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
            num_requests=M // T,
            dcp=dcp,
            compressed_dcp=dcp if compressed_dcp() else None,
            ring_tags=(ring, tags),
            ring_ids=all_ring_ids(tables_flat, context),
            trig_rows=rope_rows,
            uniform_rows=T,
            step_pages=pages,
        )

    writes = jax.shard_map(
        per_rank_writes,
        mesh=mesh,
        in_specs=(tp, ckpt_specs, tp, tp, tp, rep, rep, rep, rep, rep, rep, tp, tp, tp)
        + ((tp,) if write else ())
        + ((tp, tp, tp, tp, tp) if tail else ())
        + ((tp,) if dcp_size > 1 else ()),
        out_specs=tp,
        check_vma=False,
    )

    def call(*args):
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
        tables = args[i : i + n_tab]
        i += n_tab
        positions, starts, context, trig = args[i : i + 4]
        norms = args[
            i + 4 : i + 4 + 2 * n_qsa
        ]  # per QSA layer: k_norm, index k_norm (cache writer)
        rank = args[
            i + 4 + 2 * n_qsa :
        ]  # main-KV DCP: the pair rank, int32 [1] per rank
        x = hidden if ex.IO_ROWS == B else pad(hidden)
        if pre_rows is not None:
            assert meta[0].shape[0] == pre_rows[1], (meta[0].shape, pre_rows)
            rb, wb, hi = given_blocks(meta, write)
        else:
            rb, wb, hi = gdn_blocks(meta, NS, write, stack_rows=stack_rows)
        xin = inputs(pool, tables, positions, starts, context, trig, *rank)
        (tags, rope_rows, *pages), xin = xin[len(names) :], xin[: len(names)]
        xs = dict(zip(names, xin, strict=True))
        ring = xs["qsa_ring"]
        # The kernel's flat block-id tables.
        xs.update(gdn_pool=pool, gdn_rb=rb.reshape(-1), gdn_wb=wb.reshape(-1))
        xs["gdn_hi"] = hi.astype(jnp.int32).reshape(-1)
        if pre_rows is not None:  # the scatter writes this call's rows only
            wb = wb[pre_rows[0] : pre_rows[0] + n_gdn]
        outs = fn(pos0, x, *(xs[k] for k in fn.extra_names), *w)
        n_ck = 2 if fn.ckpts else 0
        res, kv, kr, ir = outs[0], *outs[1 + n_ck : 4 + n_ck]
        ckpts = (*outs[1 : 1 + n_ck], wb) if fn.ckpts else ()
        if fn.written:  # interpret mode: the pool the kernel wrote the checkpoints into
            pool = outs[-1]
        extra: tuple = ()
        if tail:  # the pool is read-only in both kernels; every write follows them
            xin_t = inputs_t(pool, tables, positions, starts, context, trig, *rank)
            (tags_t, _, *pages_t), xin_t = xin_t[len(names) :], xin_t[: len(names)]
            pages = [jnp.concatenate([a, b], axis=1) for a, b in zip(pages, pages_t)]
            xt = dict(zip(names, xin_t, strict=True))
            ring_t = xt["qsa_ring"]
            outs_t = fn_t(pos0, res, *(xt[k] for k in fn_t.extra_names), *w_t)
            res, extra = outs_t[0], tuple(outs_t[1:4]) + (ring_t, tags_t)
        pool = writes(
            pool,
            ckpts,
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
            rope_rows,
            *pages,
            *extra,
            *rank,
        )
        res_out = res if ex.IO_ROWS == B else unpad(res)
        return (res_out, pool, outs[4 + n_ck]) if stats else (res_out, pool)

    in_specs = (
        (tp,)
        + (tp,) * (n_w + n_w_t)
        + (tp,)
        + (rep,) * n_meta
        + (rep,) * n_tab
        + (rep,) * 4
        + (rep,) * (2 * n_qsa)
        + ((tp,) if dcp_size > 1 else ())
    )
    return call, in_specs, (tp, tp, tp) if stats else (tp, tp), (1 + n_w + n_w_t,)
