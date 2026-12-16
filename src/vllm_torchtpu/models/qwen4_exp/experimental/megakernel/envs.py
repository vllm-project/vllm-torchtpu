# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
"""Environment knobs the Qwen3.8 megakernel reads.

The served reference tree read these through the shared
``vllm_torchtpu/envs.py``. They moved here with the megakernel, unchanged: same
names, same parsers (copied from the reference ``envs.py``), same defaults.
Reads are lazy (``envs.NAME``).
``enable_envs_cache`` / ``freeze_reads`` mirror the shared module's, for the
same call sites (after service init / after warmup).
"""

import functools
import os
import sys
from collections.abc import Callable
from typing import Any

_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")


def env_bool(env_name: str, default: bool = False) -> Callable[[], bool]:
    """
    Accepts numeric strings ("0", "1"), boolean strings ("true", "false"),
    and the yes/no and on/off spellings, in any case. Anything else raises:
    a misspelled flag is a launch-script bug, and silently falling back to
    the default hides it until someone wonders why the knob did nothing.
    """

    def _get_bool_env() -> bool:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default

        value_lower = value.strip().lower()
        if value_lower in _TRUE_STRINGS:
            return True
        if value_lower in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"Invalid boolean value '{value}' for {env_name}. "
            f"Valid options: {_TRUE_STRINGS + _FALSE_STRINGS} "
            f"(any case)."
        )

    return _get_bool_env


def env_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob with a default. An unparseable value raises rather than
    falling back, for the same reason as ``env_bool``."""

    def _get_int_env() -> int:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be an integer."
            ) from exc

    return _get_int_env


def env_nonnegative_int(env_name: str, default: int) -> Callable[[], int]:
    """Integer knob that must not be negative.

    Pool sizes and slot counts use this. A negative value is rejected rather
    than clamped: it reaches ``ThreadPoolExecutor(max_workers=...)`` and
    similar, where silently substituting the default hides the typo and the
    process runs with a pool size nobody asked for.
    """
    parse_int = env_int(env_name, default)

    def _get_nonnegative_int_env() -> int:
        value = parse_int()
        if value < 0:
            raise ValueError(f"Invalid value '{value}' for {env_name}: must be >= 0.")
        return value

    return _get_nonnegative_int_env


def env_float(env_name: str, default: float) -> Callable[[], float]:
    """Float knob with a default. An unparseable value raises."""

    def _get_float_env() -> float:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}: must be a number."
            ) from exc

    return _get_float_env


def env_str(env_name: str, default: str) -> Callable[[], str]:
    """String knob with a default, surrounding whitespace stripped."""

    def _get_str_env() -> str:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None:
            return default
        return value.strip()

    return _get_str_env


def env_with_choices(
    env_name: str, default: str, choices: list[str]
) -> Callable[[], str]:
    """String knob constrained to a closed set of allowed choices."""

    def _get_choice_env() -> str:
        value = os.getenv(env_name)  # experimental-env-read: MK knob
        if value is None or value.strip() == "":
            return default
        value = value.strip()
        if value not in choices:
            raise ValueError(
                f"Invalid value '{value}' for {env_name}. Valid options: {choices}."
            )
        return value

    return _get_choice_env


environment_variables: dict[str, Callable[[], Any]] = {
    # Qwen4-exp pooled QSA: write compressed keys with the run-based writer
    # (kernels/qwen4_exp/compressed_write.py): one DMA per run of consecutive
    # pair rows, all in flight, instead of per-tile / per-row serial writes.
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": env_bool(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", default=True
    ),
    # With VLLM_TPU_QSA_COMPRESSED_RUN_WRITE: steps with fewer key rows keep the
    # tiled writer (the run writer is slower on decode-sized steps).
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE_MIN_TOKENS", 512
    ),
    # With VLLM_TPU_QSA_MAIN_KV_DCP: the MTP draft layers' main KV split the
    # same way (otherwise the draft keeps whole pages).
    "VLLM_TPU_QSA_MTP_KV_DCP": env_bool("VLLM_TPU_QSA_MTP_KV_DCP"),
    # With VLLM_TPU_QSA_MAIN_KV_DCP and VLLM_TPU_QSA_MTP_KV_DCP: compressed keys
    # split the same way; each rank scores its owned groups and the pair merges
    # the local top-k lists into the exact global selection.
    "VLLM_TPU_QSA_COMPRESSED_DCP": env_bool("VLLM_TPU_QSA_COMPRESSED_DCP"),
    # Whole-step megakernel decode: write all QSA layers' step tokens with
    # layer-stacked ops (one main K/V scatter, one compressed-key writer call)
    # instead of one writer sequence per layer. Steps that are not a multiple of
    # 128 tokens only; same pool bytes.
    "VLLM_TPU_MK_STACKED_QSA_WRITES": env_bool("VLLM_TPU_MK_STACKED_QSA_WRITES"),
    # With the stacked writes: the compressed keys of all layers go out in one
    # kernel step with concurrent DMAs (`write_compressed_pairs_unique`) instead
    # of one ordered grid step per row. Same pool bytes.
    "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE": env_bool(
        "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE"
    ),
    # Whole-step megakernel: the target model's HC mix weights (layers 3..46, HC of
    # the mixer and the MoE) stream as FP8 E4M3 with per-output-column scales. The
    # draft (MTP) and the layers outside the whole-step kernel keep BF16 HC.
    "VLLM_TPU_MK_HC_FP8": env_bool("VLLM_TPU_MK_HC_FP8"),
    # Megakernel failures (setup, self-check, a failed call, MTP tail / MK draft setup)
    # raise by default; =1 restores the old stock fallback (draft kernels detached).
    "VLLM_TPU_MK_ALLOW_FALLBACK": env_bool("VLLM_TPU_MK_ALLOW_FALLBACK"),
    # Whole-step GDN checkpoint scatter: 16 staging slots / 12 loads in flight from 64
    # checkpoints (the default deep ring starts at 144). Same pool bytes.
    "VLLM_TPU_MK_SCATTER_DEEP": env_bool("VLLM_TPU_MK_SCATTER_DEEP"),
    # Whole-step megakernel with VLLM_TPU_STAGED_WALK_STACKED: the GDN layers' metadata
    # go
    # to the call as the walk's two stacks + a row index + the shared read offsets /
    # query_start_loc / seq_lens (6 operands instead of 5 per GDN layer). Same values.
    "VLLM_TPU_MK_STACKED_MAMBA_OPERANDS": env_bool(
        "VLLM_TPU_MK_STACKED_MAMBA_OPERANDS"
    ),
    # Whole-step megakernel: MTP draft step 0 (draft layer, final mixer, lm_head,
    # greedy pick, carry) as one kernel call (megakernel_runtime.qwen38_draft). Draft
    # weights at checkpoint precision (FP8 routed experts, BF16 elsewhere; no HC FP8).
    # Needs the whole-step MK and the fused loop.
    "VLLM_TPU_MK_DRAFT": env_bool("VLLM_TPU_MK_DRAFT"),
    # With VLLM_TPU_MK_DRAFT: the fused loop's steps 1..K-1 through the MK draft call
    # too (else only draft step 0). Off: at T=1 the call is slower than stock
    # (16 request slots per kernel tile).
    "VLLM_TPU_MK_DRAFT_LOOP": env_bool("VLLM_TPU_MK_DRAFT_LOOP"),
    # With VLLM_TPU_MK_DRAFT and VLLM_TPU_FUSED_DRAFT_LOOP (not MK_DRAFT_LOOP): MK
    # draft step 0 and the stock loop steps 1..K-1 in one compiled program
    # (mtp_fused_loop._MkDraftStep0Loop), one host launch per decode step for the
    # draft instead of two; the loop runs at the request capacity. Same tokens.
    # Needs MOE_FUSED_EP_SORTED_GATHER: one program's Pallas kernels must share a
    # device order, and only that flag puts the draft MoE's EP mesh in the MK
    # draft kernel's (rank) order; without it the program fails to compile.
    "VLLM_TPU_MK_DRAFT_FUSED_LOOP": env_bool("VLLM_TPU_MK_DRAFT_FUSED_LOOP"),
    # With VLLM_TPU_QSA_DRAFT_SHARED_SELECTION: draft loop main-KV-only writes.
    "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY": env_bool("VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"),
    # Whole-step megakernel: the sublayer all-reduce of buckets up to 8 rows runs hier=1
    # (2 rounds, full-width pair sum) instead of hier=2 (3 rounds).
    "VLLM_TPU_MK_AR_HIER_SMALL": env_bool("VLLM_TPU_MK_AR_HIER_SMALL"),
    # Whole-step megakernel: each GDN layer's pool state copies start before its HC mix
    # (`Qwen38PoolGDN.state_prefetch`). Exact: scheduling only.
    "VLLM_TPU_MK_GDN_STATE_PREFETCH": env_bool(
        "VLLM_TPU_MK_GDN_STATE_PREFETCH", default=True
    ),
    # Active target-curve QSA whole-step lean/idx/write-all knobs (conc 4..64).
    "VLLM_TPU_MK_UNION_BOUNDED": env_bool("VLLM_TPU_MK_UNION_BOUNDED"),
    "VLLM_TPU_MK_UNION_LEAN": env_bool("VLLM_TPU_MK_UNION_LEAN"),
    # Whole-step union attention (lean class): UNION_ISSUE 1 = physical micro-page
    # ids from a per-layer table slab, 2 = + the cheap tile issue (`union_issue.py`);
    # UNION_UNPACK = strided ring reads of head pair 0 (`union_unpack.py`). Exact.
    "VLLM_TPU_MK_UNION_ISSUE": env_with_choices(
        "VLLM_TPU_MK_UNION_ISSUE", "0", ["0", "1", "2"]
    ),
    "VLLM_TPU_MK_UNION_UNPACK": env_bool("VLLM_TPU_MK_UNION_UNPACK"),
    # Whole-step QSA with union_attn=True: skip dead per-row compact_row,
    # qi_id/qi_ids scratch, and shrink sharded selection exchange width 5x.
    "VLLM_TPU_MK_UNION_SKIP_ROWCOMPACT": env_bool("VLLM_TPU_MK_UNION_SKIP_ROWCOMPACT"),
    "VLLM_TPU_MK_SLOT_BATCH": env_bool("VLLM_TPU_MK_SLOT_BATCH"),
    "VLLM_TPU_MK_SCORE_CHUNK": env_with_choices(
        "VLLM_TPU_MK_SCORE_CHUNK", "0", ["0", "32", "64", "128"]
    ),
    "VLLM_TPU_MK_SCORE_LANES": env_with_choices(
        "VLLM_TPU_MK_SCORE_LANES", "0", ["0", "128", "256"]
    ),
    "VLLM_TPU_MK_SCORE_MP": env_with_choices(
        "VLLM_TPU_MK_SCORE_MP", "0", ["0", "2", "4"]
    ),
    "VLLM_TPU_MK_SELECT_RADIX": env_with_choices(
        "VLLM_TPU_MK_SELECT_RADIX", "1", ["1", "2"]
    ),
    # Radix-2 selection thresholds over the visible chunk classes only (HXSCAN,
    # `qsa_full_idx.thresholds_radix2_bounded`; needs SELECT_RADIX=2). Exact.
    "VLLM_TPU_MK_SCAN_BOUND": env_with_choices(
        "VLLM_TPU_MK_SCAN_BOUND", "0", ["0", "1", "2"]
    ),
    "VLLM_TPU_MK_UNION_QSPLIT": env_with_choices(
        "VLLM_TPU_MK_UNION_QSPLIT", "0", ["0", "1", "2"]
    ),
    "VLLM_TPU_MK_TABLE_SLIM": env_with_choices(
        "VLLM_TPU_MK_TABLE_SLIM", "0", ["0", "1", "2"]
    ),
    "VLLM_TPU_MK_SELECT_OWNED": env_with_choices(
        "VLLM_TPU_MK_SELECT_OWNED", "0", ["0", "1", "2"]
    ),
    # Whole-step selection split over a twin core pair at <= R / 2 request slots
    # (`wholestep/qsa_full_twin.py`; needs SELECT_OWNED, QSPLIT=1, DCP 4). Bitwise.
    "VLLM_TPU_MK_IDX_TWIN": env_with_choices("VLLM_TPU_MK_IDX_TWIN", "0", ["0", "1"]),
    "VLLM_TPU_MK_DCP_QX_EARLY": env_with_choices(
        "VLLM_TPU_MK_DCP_QX_EARLY", "0", ["0", "1"]
    ),
    "VLLM_TPU_MK_INDEXER_FAST_THR": env_bool("VLLM_TPU_MK_INDEXER_FAST_THR"),
    "VLLM_TPU_MK_QSA_WRITE_ALL": env_bool("VLLM_TPU_MK_QSA_WRITE_ALL"),
    "VLLM_TPU_MK_QSA_WRITE_KVAL": env_bool("VLLM_TPU_MK_QSA_WRITE_KVAL"),
    # Active target-curve GDN/HC/MoE/ring/draft knobs (conc 4..64).
    "VLLM_TPU_MK_GDN_INK": env_str("VLLM_TPU_MK_GDN_INK", "0"),
    "VLLM_TPU_MK_GDN_META_DEDUP": env_bool("VLLM_TPU_MK_GDN_META_DEDUP"),
    "VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS": env_nonnegative_int(
        "VLLM_TPU_MK_GDN_META_DEDUP_MIN_ROWS", 0
    ),
    "VLLM_TPU_MK_GDN_VEC_REC": env_bool("VLLM_TPU_MK_GDN_VEC_REC"),
    # HIX-KERN (K3 route_vec, K8 rec_skip; default off, hashed).
    "VLLM_TPU_MK_KERN_ROUTE_VEC": env_bool("VLLM_TPU_MK_KERN_ROUTE_VEC"),
    "VLLM_TPU_MK_KERN_REC_SKIP": env_bool("VLLM_TPU_MK_KERN_REC_SKIP"),
    # X-K-LIVE: the whole-step call passes a live-row mask (SMEM int32 [B], from
    # the query start locations); pad requests skip their GDN pool-state gather
    # DMAs and pad rows add no routed experts (`core/live_rows.py`).
    "VLLM_TPU_MK_LIVE_ROWS": env_bool("VLLM_TPU_MK_LIVE_ROWS"),
    # X-K-LIVE mode 2 (GDN pad requests also skip the recurrence); refused at
    # bind for buckets above 16 rows (not ported), mode 1 at 16 rows and below.
    "VLLM_TPU_MK_LIVE_GDN_COMPUTE": env_bool("VLLM_TPU_MK_LIVE_GDN_COMPUTE"),
    # HIX-GLUE (SL sink_layout, GM gdn_meta, PF0 ple_one; default "0", hashed).
    "VLLM_TPU_HXG_SINK_LAYOUT": env_with_choices(
        "VLLM_TPU_HXG_SINK_LAYOUT", "0", ["0", "1"]
    ),
    "VLLM_TPU_HXG_GDN_META": env_with_choices("VLLM_TPU_HXG_GDN_META", "0", ["0", "1"]),
    "VLLM_TPU_HXG_PLE_ONE": env_with_choices("VLLM_TPU_HXG_PLE_ONE", "0", ["0", "1"]),
    # HXSMALL (GLUE_TRIM, LEAN_DRAFT, VERIFY_FUSE, AR0ST, RUNNER_HOIST; default "0",
    # hashed). See `hxsmall.py`.
    "VLLM_TPU_HXS_GLUE_TRIM": env_with_choices(
        "VLLM_TPU_HXS_GLUE_TRIM", "0", ["0", "1"]
    ),
    "VLLM_TPU_HXS_LEAN_DRAFT": env_with_choices(
        "VLLM_TPU_HXS_LEAN_DRAFT", "0", ["0", "1"]
    ),
    "VLLM_TPU_HXS_VERIFY_FUSE": env_with_choices(
        "VLLM_TPU_HXS_VERIFY_FUSE", "0", ["0", "1"]
    ),
    "VLLM_TPU_HXS_AR0ST": env_with_choices("VLLM_TPU_HXS_AR0ST", "0", ["0", "1"]),
    "VLLM_TPU_HXS_RUNNER_HOIST": env_with_choices(
        "VLLM_TPU_HXS_RUNNER_HOIST", "0", ["0", "1"]
    ),
    "VLLM_TPU_MK_HC_MOE_FUSED": env_bool("VLLM_TPU_MK_HC_MOE_FUSED"),
    "VLLM_TPU_MK_MOE_E7": env_bool("VLLM_TPU_MK_MOE_E7"),
    "VLLM_TPU_MK_MOE_AR2D": env_bool("VLLM_TPU_MK_MOE_AR2D"),
    "VLLM_TPU_MK_MOE_AR2D_MIN_TOKENS": env_nonnegative_int(
        "VLLM_TPU_MK_MOE_AR2D_MIN_TOKENS", 64
    ),
    "VLLM_TPU_MK_MOE_AR2D_ANY16": env_bool("VLLM_TPU_MK_MOE_AR2D_ANY16"),
    # Synchronous HIER=4 AR2D: use 1 scratch/semaphore slot instead of 2.
    "VLLM_TPU_MK_AR2D_SINGLE_SLOT": env_bool("VLLM_TPU_MK_AR2D_SINGLE_SLOT"),
    "VLLM_TPU_MK_MOE_EXACT_WIDTH": env_bool("VLLM_TPU_MK_MOE_EXACT_WIDTH"),
    "VLLM_TPU_MK_MOE_SKIP_PAD": env_bool("VLLM_TPU_MK_MOE_SKIP_PAD"),
    "VLLM_TPU_MK_MOE_DIRECT_STORE": env_bool("VLLM_TPU_MK_MOE_DIRECT_STORE"),
    "VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC": env_bool("VLLM_TPU_MK_MOE_ROUTE_DEDUP_VEC"),
    "VLLM_TPU_MK_MOE_TOPK_LANES": env_bool("VLLM_TPU_MK_MOE_TOPK_LANES"),
    "VLLM_TPU_MK_MOE_LOCAL_WN": env_bool("VLLM_TPU_MK_MOE_LOCAL_WN"),
    # Whole-step megakernel MoE routed-row bucketing (PIPE_EP, >16 rows): each
    # expert runs its matmuls on gathered routed rows via aligned [8, 128]
    # `rbpreT` tile loads.
    "VLLM_TPU_MK_ROW_BUCKET": env_bool("VLLM_TPU_MK_ROW_BUCKET"),
    "VLLM_TPU_MK_GDN_HM": env_bool("VLLM_TPU_MK_GDN_HM", default=True),
    "VLLM_TPU_MK_HIER": env_str("VLLM_TPU_MK_HIER", ""),
    "VLLM_TPU_MK_RINGS": env_str("VLLM_TPU_MK_RINGS", ""),
    "VLLM_TPU_MK_RING_S1": env_str("VLLM_TPU_MK_RING_S1", ""),
    # Share disjoint SwitchSlot (GDN vs QSA) exact-tiled local VMEM scratch
    # onto a single uint8 slab via pool_alias.view (zero extra DMA waits).
    "VLLM_TPU_MK_SCRATCH_ALIAS": env_bool("VLLM_TPU_MK_SCRATCH_ALIAS"),
    # Largest whole-step bucket (rows): default 96, at most 128; 0 = default.
    "VLLM_TPU_MK_WHOLE_MAX_ROWS": env_nonnegative_int("VLLM_TPU_MK_WHOLE_MAX_ROWS", 96),
    # Main-KV DCP > 1 whole-step buckets of 128+ rows: drop one expert ring
    # slot (nbe - 1) unless single-slot HIER=4 AR2D is active.
    "VLLM_TPU_MK_WHOLE_DCP_TRIM_NBE": env_bool("VLLM_TPU_MK_WHOLE_DCP_TRIM_NBE"),
    # Enable exact Tiles.rel_fetch=True on whole-step buckets B >= 48.
    "VLLM_TPU_MK_REL_FETCH_LARGE": env_bool("VLLM_TPU_MK_REL_FETCH_LARGE"),
    # Whole-step megakernel VMEM cut tokens (comma-separated, applied for
    # B >= VLLM_TPU_MK_VMEM_CUT_ROWS): supports `alias`, `vmem64`, `ring`.
    "VLLM_TPU_MK_VMEM_CUTS": env_str("VLLM_TPU_MK_VMEM_CUTS", ""),
    "VLLM_TPU_MK_VMEM_CUT_ROWS": env_nonnegative_int("VLLM_TPU_MK_VMEM_CUT_ROWS", 0),
    "VLLM_TPU_MK_XLAYER_PREFETCH": env_bool("VLLM_TPU_MK_XLAYER_PREFETCH"),
    "VLLM_TPU_MK_DRAFT_ATTN": env_bool("VLLM_TPU_MK_DRAFT_ATTN"),
    "VLLM_TPU_MK_DRAFT_CLEAN_OPERANDS": env_bool("VLLM_TPU_MK_DRAFT_CLEAN_OPERANDS"),
    "VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE": env_bool("VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE"),
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION": env_bool(
        "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"
    ),
    "VLLM_TPU_QSA_MAIN_KV_DCP": env_nonnegative_int("VLLM_TPU_QSA_MAIN_KV_DCP", 0),
    # Whole-step megakernel: also run the last QSA layer (model layer 47) in the
    # whole-step
    # call, as a one-layer kernel after layers 3..46, its step tokens written with
    # theirs;
    # the stock L47 attention core and last segment kernel are skipped.
    "VLLM_TPU_MK_WHOLE_L47": env_bool("VLLM_TPU_MK_WHOLE_L47"),
    # Whole-step megakernel: layers 3..47 in ONE kernel (L = 45, a partial last cycle of
    # its QSA layer) instead of VLLM_TPU_MK_WHOLE_L47's second one-layer kernel; implies
    # the L47 plumbing (cache writes, stock L47 skipped).
    "VLLM_TPU_MK_WHOLE_L45": env_bool("VLLM_TPU_MK_WHOLE_L45"),
    # Whole-step layer-47 fold (L1-L47F): runs model layers 3..47 in one kernel (L = 45)
    # and exports layer 47's per-row selected groups into the MTP draft shared-selection
    # sink so real acceptance-length speculative decode stays exact. Default OFF.
    "VLLM_TPU_MK_L47_FOLD": env_bool("VLLM_TPU_MK_L47_FOLD"),
    "VLLM_TPU_MK_L47_SINK_OFF": env_bool("VLLM_TPU_MK_L47_SINK_OFF", default=False),
    # Qwen4-exp pooled QSA decode/verify steps: write main KV, compressed
    # indexer keys and the raw ring/tags of a layer with one Pallas kernel
    # whose row DMAs are all in flight together, and read the ring with every
    # request's DMA outstanding. Prefill-sized steps keep the tiled writers.
    "VLLM_TPU_QSA_FUSED_KV_WRITE": env_bool(
        "VLLM_TPU_QSA_FUSED_KV_WRITE", default=False
    ),
    # Qwen3.8 megakernel with PLE CPU offload: the segment / whole-step programs take
    # the
    # PLE layer's rows from the host lookup instead of refusing to run (the kernels
    # never
    # read the PLE table; only apply_ple before the PLE layer's head group does).
    "VLLM_TPU_MK_HOST_PLE": env_bool("VLLM_TPU_MK_HOST_PLE"),
    # Qwen4Exp PLE decode trim, same bytes: on steps of <= 8 tokens the head
    # groups' n-gram rows ride the token-embedding all-reduce as integer-valued
    # BF16 lanes (one collective instead of two).
    "VLLM_TPU_MK_PLE_TRIM": env_bool("VLLM_TPU_MK_PLE_TRIM"),
    # Qwen3.8 whole-step megakernel: build the QSA layers' page tables and read their
    # rings
    # for all layers at once (one ring-read call) instead of per layer; same values.
    "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS": env_bool("VLLM_TPU_MK_WHOLE_BATCHED_INPUTS"),
    # Run an MTP draft's loop steps 1..K-1 as one compiled program
    # (spec_decode/mtp_fused_loop.py). Off by default: one program per step.
    # TODO: support the two cases that still take the per-step loop:
    #   - GLM-5.2 / Gemma-4 MTP: IndexShare's per-chunk top-k restore, and a
    #     KV-sharing draft's fixed positions and seq_lens.
    #   - EP-DP lockstep: run_dp_dummy_draft only replays the per-step
    #     collective trace.
    "VLLM_TPU_FUSED_DRAFT_LOOP": env_bool("VLLM_TPU_FUSED_DRAFT_LOOP"),
    # Steady-decode forward plumbing per padded bucket: the token-padding mask
    # becomes one owned device buffer per (valid, padded) rows key, swapped in
    # instead of rebuilt and copied synchronously each step, and the whole-step
    # megakernel call's contexts are resolved once (token_padding.py,
    # qwen38_driver.py). Same values, same graph inputs.
    "VLLM_TPU_PREFLAT_FWD_ARGS": env_bool("VLLM_TPU_PREFLAT_FWD_ARGS"),
    # Qwen3.8 megakernel try_forward host bookkeeping per step: the real-traffic
    # gate is read only when a shadow check can use it, the whole-step context
    # check runs once per step instead of twice, and the step-mix total is a
    # running count. Same decisions, counters, logs and outputs
    # (qwen38_driver.py).
    "VLLM_TPU_MK_TRYFWD_LEAN": env_bool("VLLM_TPU_MK_TRYFWD_LEAN"),
    # With VLLM_TPU_STAGED_WALK_CLASS_GATHER: the staged walk returns each
    # block-geometry class's mamba state / checkpoint ids as one [G, n] /
    # [G, n, W] stack (2 outputs per class instead of 2 per mamba group);
    # each group's metadata reads its row in-graph
    # (StackedMambaAttentionMetadata). Same values.
    "VLLM_TPU_STAGED_WALK_STACKED": env_bool("VLLM_TPU_STAGED_WALK_STACKED"),
    # With VLLM_TPU_DRAFT_SHARD_ARGMAX: the draft's greedy token multiplies an
    # FP8 copy of its vocab shard of the lm_head (per-row scales, built once
    # after load) with the hidden state quantized to FP8 per token, instead of
    # the BF16 weight and hidden, halving the bytes each draft step streams.
    # Changes draft tokens near ties only, so acceptance, never the verified
    # output.
    # The MTP greedy tail kernel (VLLM_TPU_MEGAKERNEL=...,mtpgreedy=1) and the MK draft
    # step (VLLM_TPU_MK_DRAFT) follow this flag for their in-kernel heads: FP8 weights
    # with per-column scales, BF16 activations.
    "VLLM_TPU_DRAFT_LM_HEAD_FP8": env_bool("VLLM_TPU_DRAFT_LM_HEAD_FP8", default=False),
    # MTP draft step 0 on a draft declaring `supports_draft_rows` (Qwen4Exp):
    # write the draft layer's caches for every token of the target's step but
    # run attention, MoE and hyper-connections only at each request's last
    # token, the rows that produce a draft. Off by default until validated on
    # TPU. Not used with IndexShare, context parallelism or EP-DP lockstep.
    "VLLM_TPU_MTP_DRAFT_ROWS": env_bool("VLLM_TPU_MTP_DRAFT_ROWS"),
    # Enable and configure the fused Pallas megakernel ("1"/"true" for defaults,
    # "ep"/"tp" for mode, or "mode=tp,buckets=8:16:32,verify_buckets=4:8:16,ab=1").
    "VLLM_TPU_MEGAKERNEL": env_str("VLLM_TPU_MEGAKERNEL", ""),
    # Qwen3.8 megakernel: boundary-friendly kernel operands (flat smalls, fresh
    # tensors, small packed operands round-tripped through the host). torch_tpu
    # re-materializes a buffer with an in-place slice write or a dtype view on
    # every call (~22 as_strided/step, ~1 ms); exact, so on by default.
    "VLLM_TPU_MK_OWN_OPERANDS": env_bool("VLLM_TPU_MK_OWN_OPERANDS", True),
    "VLLM_TPU_MK_OPERAND_DUMP": env_bool("VLLM_TPU_MK_OPERAND_DUMP", False),
    "VLLM_TPU_MK_STEP_MIX_INTERVAL_S": env_float(
        "VLLM_TPU_MK_STEP_MIX_INTERVAL_S", 10.0
    ),
    "VLLM_TPU_MTP_DRAFT_FAST_QSA": env_bool(
        "VLLM_TPU_MTP_DRAFT_FAST_QSA", default=False
    ),
    "VLLM_TPU_MK_QSA_SELECT_OPT": env_bool("VLLM_TPU_MK_QSA_SELECT_OPT"),
    "VLLM_TPU_MK_QSA_SMALL_BATCH": env_bool("VLLM_TPU_MK_QSA_SMALL_BATCH"),
    "VLLM_TPU_MK_SMALL_BATCH_MB8": env_bool("VLLM_TPU_MK_SMALL_BATCH_MB8"),
    "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE": env_bool(
        "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE"
    ),
    "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B": env_nonnegative_int(
        "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B", 0
    ),
    "VLLM_TPU_MK_GDN_VEC_SMALL": env_bool("VLLM_TPU_MK_GDN_VEC_SMALL"),
    "VLLM_TPU_MK_MOE_EP_OVERLAP": env_bool("VLLM_TPU_MK_MOE_EP_OVERLAP"),
    "VLLM_TPU_MK_QSA_TWIN_CHUNKS": env_bool(
        "VLLM_TPU_MK_QSA_TWIN_CHUNKS", default=False
    ),
    "VLLM_TPU_MK_HC_MIXER_FUSED": env_bool("VLLM_TPU_MK_HC_MIXER_FUSED", default=False),
    "VLLM_TPU_MK_SCATTER_DUAL_CORE": env_bool(
        "VLLM_TPU_MK_SCATTER_DUAL_CORE", default=False
    ),
    "VLLM_TPU_MK_SCATTER_BF16_TRIM": env_bool(
        "VLLM_TPU_MK_SCATTER_BF16_TRIM", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_BS4_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST", default=False
    ),
    "VLLM_TPU_MK_ROW52_MOE": env_bool("VLLM_TPU_MK_ROW52_MOE", default=False),
    "VLLM_TPU_MK_ROW52_WRITE_ALL": env_bool(
        "VLLM_TPU_MK_ROW52_WRITE_ALL", default=False
    ),
    "VLLM_TPU_MK_ROW52_UNION_ATTN": env_bool(
        "VLLM_TPU_MK_ROW52_UNION_ATTN", default=False
    ),
    "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER": env_bool(
        "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", default=False
    ),
    "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST", default=False
    ),
    "VLLM_TPU_MK_ROW53_BATCHED8": env_bool("VLLM_TPU_MK_ROW53_BATCHED8", default=False),
    "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST", default=False
    ),
    "VLLM_TPU_C128_ROW53_FAST": env_bool("VLLM_TPU_C128_ROW53_FAST", default=False),
    "VLLM_TPU_MK_WHOLESTEP_B96_FAST": env_bool(
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST", default=False
    ),
    "VLLM_TPU_B128_HC_DECODE_SAFE": env_bool(
        "VLLM_TPU_B128_HC_DECODE_SAFE", default=False
    ),
    # Knobs ported from dongruizi/qwen3.8-flash-next-r10-setup (all default off and
    # left out of the compile key while off; same names as there).
    # Whole-step megakernel: per-row-bucket tile / tunable overrides (`BUCKET_TUNE` in
    # qwen38_segment_call: `rel_fetch` and MoE `topk_lanes`). Exact (scheduling, and a
    # top-k over distinct keys that picks the same experts).
    "VLLM_TPU_MK_BUCKET_TUNE": env_bool("VLLM_TPU_MK_BUCKET_TUNE"),
    # With VLLM_TPU_MK_BUCKET_TUNE: `rel_fetch` at b48 / b64 too. Exact.
    "VLLM_TPU_MK_BUCKET_TUNE_WIDE": env_bool("VLLM_TPU_MK_BUCKET_TUNE_WIDE"),
    # Whole-step megakernel (main call and MK draft, with `wholeloop=1` and
    # `wholeunion=1`): the QSA request loops stop after the last live request
    # (`skip_idle`), so the idle request slots of a bucket's tile do no work. Live
    # rows are byte-identical.
    "VLLM_TPU_MK_WHOLE_SKIP_IDLE": env_bool("VLLM_TPU_MK_WHOLE_SKIP_IDLE"),
    # Whole-step QSA selection (main call): the per-row id copies into SMEM and the new
    # group's loads / stores are issued together and waited once instead of in
    # start-wait pairs (distinct destinations; same bytes).
    "VLLM_TPU_MK_QSEL_ASYNC": env_bool("VLLM_TPU_MK_QSEL_ASYNC"),
    # Whole-step megakernel QSA (main call; sharded selection + union attention, not
    # compressed-key DCP): the selection exchange and the union exchange of each QSA
    # layer go out as one all-gather (`xmerge`). Exact: same int32 payloads.
    "VLLM_TPU_MK_QSA_XMERGE": env_bool("VLLM_TPU_MK_QSA_XMERGE"),
    # Whole-step QSA cross-request prefetch (main call; exact, only the DMA schedule
    # changes). Bit mask; 2: the request loop's per-request loads (raw ring row, RoPE
    # row, recent tile's pool rows) are issued before it (`wholeloop=1`). Bit 0 (the
    # union tile stream across requests) is not ported and is refused.
    "VLLM_TPU_MK_QSA_XREQ_PREFETCH": env_nonnegative_int(
        "VLLM_TPU_MK_QSA_XREQ_PREFETCH", 0
    ),
    # Whole-step QSA selection (main call; exact): threshold-search shortcuts, letters
    # t (skip the id passes unless a tie is truncated), e (stop the value passes once
    # the count is exactly the budget), h / c / r (static score-row tiers for the
    # thresholds / row compaction / both), 2 (tiers S/2, S only). "1" = "ter2".
    "VLLM_TPU_MK_QSA_THR_FAST": env_str("VLLM_TPU_MK_QSA_THR_FAST", ""),
    # Whole-step megakernel MoE: each rank also holds copies of N experts of the other
    # ranks per layer (owner (r + 1 + k % (R - 1)) % R, `default_eplb_cores`), and every
    # layer moves hit experts that have a copy from loaded to less loaded ranks (R - 1
    # rounds of pairwise balancing, `MoETunables.copy_rounds`), so the busiest rank
    # streams fewer expert weights. N x 4.9 MB per layer and rank, gathered at attach
    # (after the KV pool). Not bit-identical: a moved expert's output joins another
    # rank's BF16-rounded partial (tolerance-level change). 0: no copies; < E / R.
    "VLLM_TPU_MK_EXPERT_COPIES": env_nonnegative_int("VLLM_TPU_MK_EXPERT_COPIES", 0),
    # Whole-step QSA union attention (main call) without main-KV DCP: 2 or 4 ranks
    # sharing a KV head split each request's union tiles and combine their partials
    # by LSE (`union_split`; the main-KV DCP combine's math). 0 = off. Not bit-exact:
    # f32 rounding of the combine.
    "VLLM_TPU_MK_QSA_UNION_SPLIT": env_nonnegative_int(
        "VLLM_TPU_MK_QSA_UNION_SPLIT", 0
    ),
    "CDK_OUTPUT_DIR": env_str("CDK_OUTPUT_DIR", "/tmp/cdk_output"),
}


def __getattr__(name: str) -> Any:
    """Gets environment variables lazily."""
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def enable_envs_cache() -> None:
    """Cache every variable from now on (reference ``envs.enable_envs_cache``)."""
    global __getattr__
    __getattr__ = functools.cache(__getattr__)
    for key in environment_variables:
        __getattr__(key)


def freeze_reads() -> None:
    """Keep each variable as a module attribute on its first read from now on
    (reference ``envs.freeze_reads``)."""
    global __getattr__
    if getattr(__getattr__, "_tpu_frozen", False):
        return
    module = sys.modules[__name__]

    def _getattr_and_keep(name: str) -> Any:
        if name in environment_variables:
            value = environment_variables[name]()
            setattr(module, name, value)
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    _getattr_and_keep._tpu_frozen = True  # type: ignore[attr-defined]
    __getattr__ = _getattr_and_keep


def __dir__() -> list[str]:
    return list(environment_variables.keys())


# Reference `tpu_compiler._TPU_COMPILE_ENV_IGNORED` entries among these knobs:
# diagnostics only, they never change a compiled program.
_COMPILE_KEY_IGNORED = frozenset(
    {"CDK_OUTPUT_DIR", "VLLM_TPU_MK_OPERAND_DUMP", "VLLM_TPU_MK_STEP_MIX_INTERVAL_S"}
)
_COMPILE_KEY_OMIT_WHEN_FALSE = frozenset(
    {
        "VLLM_TPU_B128_HC_DECODE_SAFE",
        "VLLM_TPU_C128_ROW53_FAST",
        "VLLM_TPU_MK_BUCKET_TUNE",
        "VLLM_TPU_MK_BUCKET_TUNE_WIDE",
        "VLLM_TPU_MK_GDN_VEC_SMALL",
        "VLLM_TPU_MK_HC_MIXER_FUSED",
        "VLLM_TPU_MK_L47_SINK_OFF",
        "VLLM_TPU_MK_MOE_EP_OVERLAP",
        "VLLM_TPU_MK_QSA_SELECT_OPT",
        "VLLM_TPU_MK_QSA_SMALL_BATCH",
        "VLLM_TPU_MK_QSA_TWIN_CHUNKS",
        "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER",
        "VLLM_TPU_MK_ROW52_MOE",
        "VLLM_TPU_MK_ROW52_UNION_ATTN",
        "VLLM_TPU_MK_ROW52_WRITE_ALL",
        "VLLM_TPU_MK_ROW53_BATCHED8",
        "VLLM_TPU_MK_SCATTER_BF16_TRIM",
        "VLLM_TPU_MK_SCATTER_DUAL_CORE",
        "VLLM_TPU_MK_SMALL_AR_ONESHOT_MAX_B",
        "VLLM_TPU_MK_SMALL_BATCH_MB8",
        "VLLM_TPU_MK_SMALL_BATCH_SPARSE_MOE",
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST",
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST",
        "VLLM_TPU_MK_WHOLE_SKIP_IDLE",
        "VLLM_TPU_MK_QSEL_ASYNC",
        "VLLM_TPU_MK_QSA_XMERGE",
        "VLLM_TPU_MK_QSA_XREQ_PREFETCH",
        "VLLM_TPU_MK_QSA_THR_FAST",
        "VLLM_TPU_MK_EXPERT_COPIES",
        "VLLM_TPU_MK_QSA_UNION_SPLIT",
        "VLLM_TPU_MTP_DRAFT_FAST_QSA",
    }
)


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """These knobs' compile-cache key factors.

    The reference hashed every shared-registry variable (which held these
    knobs) except the ignored ones; same map, for
    `register_compile_cache_key(env_factors=)`.
    """
    factors = {}
    for name, getter in environment_variables.items():
        if name in _COMPILE_KEY_IGNORED:
            continue
        try:
            val = getter()
            # (a string knob is off at "" or "0", e.g. VLLM_TPU_MK_QSA_THR_FAST)
            if name in _COMPILE_KEY_OMIT_WHEN_FALSE and (not val or val == "0"):
                continue
            if name == "VLLM_TPU_MEGAKERNEL" and isinstance(val, str):
                val = val.replace(";", ",")
            factors[name] = val
        except Exception:  # the reference skipped (and logged) an unparseable value
            continue
    return {"mk_env": factors}
