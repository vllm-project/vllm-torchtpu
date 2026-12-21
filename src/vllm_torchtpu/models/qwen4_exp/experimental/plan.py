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
# pyrefly: ignore-errors
"""Resolve the experimental Qwen3.8-Flash model plan for one vLLM config.

The only switch is the optional
``--additional-config '{"model_plan": {"profile": "<name>"}}'`` (default
`profiles.DEFAULT_PROFILE`). Each slot takes the first variant of the
profile's list whose ``eligible(vllm_config)`` holds; the features are
`variants.DEFAULTS` with the picked variants' values on top.

The config hook and the runner bind the plan of their config (`bind`). Model
code reads a feature with `value`; kernel, op and megakernel modules never
import the plan: `bind` pushes their features into each module's
``configure`` (`KERNEL_OPTIONS`). Unbound (unit tests), `variants.DEFAULTS`
applies. Nothing here reads the environment.
"""

import contextlib
import importlib
import importlib.util
import sys
from collections.abc import Iterator
from typing import Any

from vllm_torchtpu.additional_config_sections import QWEN4_EXP_KEY

from .profiles import DEFAULT_PROFILE, PROFILES
from .variants import DEFAULTS, VARIANTS

PLAN_KEY = "model_plan"
_PLAN_FIELDS = frozenset({"profile"})


def config_overrides(vllm_config: Any) -> dict[str, Any]:
    """Plan features the served config sets through ``--additional-config``:
    ``qwen4_exp.engram_config.cpu_offload`` -> PLE_CPU_OFFLOAD (default off)."""
    additional = vllm_config.additional_config
    qwen = additional.get(QWEN4_EXP_KEY, {}) if isinstance(additional, dict) else {}
    engram = qwen.get("engram_config", {}) if isinstance(qwen, dict) else {}
    return {"PLE_CPU_OFFLOAD": bool(engram.get("cpu_offload", False))}


_UNBOUND_FEATURES: dict[str, Any] = {**DEFAULTS, "PLE_CPU_OFFLOAD": False}
_bound: dict[str, str] | None = None
_features: dict[str, Any] = dict(_UNBOUND_FEATURES)


def profile_name(vllm_config: Any) -> str:
    """The profile ``additional_config["model_plan"]`` names, else the default."""
    additional = vllm_config.additional_config
    plan = additional.get(PLAN_KEY) if isinstance(additional, dict) else None
    if plan is None:
        return DEFAULT_PROFILE
    if not isinstance(plan, dict) or not set(plan) <= _PLAN_FIELDS:
        raise ValueError(
            f'additional_config.{PLAN_KEY} must look like {{"profile": "<name>"}}, '
            f"got {plan!r}"
        )
    name = plan.get("profile", DEFAULT_PROFILE)
    if name not in PROFILES:
        raise ValueError(
            f"Unknown Qwen3.8-Flash profile {name!r}; known: {sorted(PROFILES)}"
        )
    return name


def resolve_plan(vllm_config: Any) -> dict[str, str]:
    """{slot: variant name}: per slot, the profile's first eligible variant."""
    name = profile_name(vllm_config)
    plan = {}
    for slot, choices in PROFILES[name].items():
        pick = next(
            (c for c in choices if VARIANTS[slot][c].eligible(vllm_config)), None
        )
        if pick is None:
            raise ValueError(
                f"Qwen3.8-Flash profile {name!r}: no eligible {slot} variant among "
                f"{list(choices)} for this config."
            )
        plan[slot] = pick
    return plan


def features(
    plan: dict[str, str] | None = None, vllm_config: Any = None
) -> dict[str, Any]:
    """Feature name -> value: `variants.DEFAULTS` with the plan's variants on
    top (default: the bound features), then the config's own reads
    (`config_overrides`) when a config is given."""
    if plan is None and vllm_config is None:
        return dict(_features)
    out = dict(_UNBOUND_FEATURES)
    for slot, name in (plan or {}).items():
        out.update(VARIANTS[slot][name].features)
    if vllm_config is not None:
        out.update(config_overrides(vllm_config))
    return out


# Kernel and op modules never import the plan: `bind` pushes their features
# into each module's ``configure`` ({option key: feature}).
def _same(*names: str) -> dict[str, str]:
    return {name: name for name in names}


KERNEL_OPTIONS: dict[str, dict[str, str]] = {
    ".kernels.adaptive_fused_moe.layer": _same(
        "MOE_ADAPTIVE_COMBINE_LANDED",
        "MOE_ADAPTIVE_PREFILL_RUNGS",
        "MOE_ADAPTIVE_SKIP_UNROUTED",
    ),
    ".kernels.adaptive_fused_moe.vllm_adapter": _same(
        "MOE_ADAPTIVE_2D_CHANNEL_SCALES",
    ),
    ".kernels.block_sparse_gqa_prefill": _same(
        "VLLM_TPU_QSA_PREFILL_BITSET_OWNED",
        "VLLM_TPU_QSA_PREFILL_LEAN",
        "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED",
        "VLLM_TPU_QSA_PREFILL_ALIGN_DMA",
        "VLLM_TPU_QSA_PREFILL_ALIGN_GATHER",
        "VLLM_TPU_QSA_PREFILL_BITSET_RANGED",
        "VLLM_TPU_QSA_PREFILL_LANE_SUM",
        "VLLM_TPU_QSA_PREFILL_LAZY_SOFTMAX",
        "VLLM_TPU_QSA_PREFILL_LEAN_WRAPPER",
        "VLLM_TPU_QSA_PREFILL_PAGE_COPIES",
        "VLLM_TPU_QSA_PREFILL_PREFIX_PAGES",
        "VLLM_TPU_QSA_PREFILL_VPU",
    ),
    ".kernels.gdn_v3.wrapper": _same(
        "TPU_GDN_CHUNK_PAIR",
        "TPU_ENABLE_GDN_DYNAMIC_TILING",
        "TPU_GDN_KERNEL_ZERO_OUT",
        "TPU_GDN_RAW_BA",
        "TPU_GDN_RAW_QKV",
        "VLLM_TPU_GDN_V3_SINGLE_LAUNCH",
    ),
    ".kernels.ple": _same(
        "VLLM_TPU_PLE_CONV_HISTORY_FAST",
    ),
    ".kernels.pooled_qsa": _same(
        "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT",
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE",
        "VLLM_TPU_QSA_INDEXER_MIXED_ONLY",
        "VLLM_TPU_QSA_FUSED_DCP_BLOCKS",
        "VLLM_TPU_QSA_INDEXER_HOIST_META",
        "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES",
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_DMA",
        "VLLM_TPU_QSA_DECODE_POOL_PAGE_TABLE",
        "VLLM_TPU_QSA_INDEXER_SC_BOUNDED_COPY",
        "VLLM_TPU_QSA_PREFILL_SC_BOUNDED_COPY",
        "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK",
        "VLLM_TPU_QSA_RING_SELECT",
        "VLLM_TPU_QSA_DECODE_KV_BLOCK",
        "VLLM_TPU_QSA_DECODE_QUERY_BLOCK",
        "VLLM_TPU_QSA_MAIN_RUN_WRITE",
        "VLLM_TPU_QSA_MAIN_RUN_WRITE_TILE",
        "VLLM_TPU_QSA_PREFILL_INDEXER_BKV",
        "VLLM_TPU_QSA_PREFILL_INDEXER_SMALL_CHUNK",
        "VLLM_TPU_QSA_RING_DMA_BATCH",
        "VLLM_TPU_QSA_VISIBLE_BYPASS",
    ),
    ".kernels.qsa": _same(
        "VLLM_TPU_QSA_INDEXER_UPDATE_SHIFT",
    ),
    ".kernels.qsa_rpa": _same(
        "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE",
        "VLLM_TPU_QSA_DECODE_RPA_BKV",
        "VLLM_TPU_QSA_DECODE_RPA_LANES",
        "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES",
        "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK",
        "VLLM_TPU_QSA_DCP_SPLIT_LSE",
        "VLLM_TPU_QSA_PREFIX_SLICE",
        "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE",
        "VLLM_TPU_QSA_DECODE_LEAN_FETCH",
        "VLLM_TPU_QSA_DECODE_SLOT_READ",
        "VLLM_TPU_QSA_DECODE_FAST_FETCH",
        "VLLM_TPU_QSA_DECODE_RPA_SKIP_EMPTY",
        "VLLM_TPU_QSA_PREFILL_LEAN",
        "VLLM_TPU_QSA_PREFILL_UNION_CAP",
        "VLLM_TPU_QSA_PREFILL_UNION_DCP",
        "VLLM_TPU_QSA_PREFILL_UNION_KV_TILE",
        "VLLM_TPU_QSA_PREFILL_UNION_MIN_CONTEXT",
        "VLLM_TPU_QSA_PREFILL_UNION_WALK",
        "VLLM_TPU_RPA_SCHEDULE_HBM",
    ),
    ".kernels.sorted_search": _same(
        "VLLM_TPU_SORTED_SEARCH_MASK",
    ),
    ".kernels.tuned_block_sizes": _same(
        "VLLM_TPU_QSA_RING_DMA_BATCH",
    ),
    ".kernels.vllm_adapter": _same(
        "TPU_QWEN4_HC_PREFILL_NORM",
    ),
    ".megakernel.options": _same(
        "VLLM_KV_CACHE_LAYOUT",
        "VLLM_TPU_DRAFT_LM_HEAD_FP8",
        "VLLM_TPU_FUSED_DRAFT_LOOP",
        "VLLM_TPU_MEGAKERNEL",
        "VLLM_TPU_MK_AR_HIER_SMALL",
        "VLLM_TPU_MK_BUCKET_TUNE",
        "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE",
        "VLLM_TPU_MK_DRAFT",
        "VLLM_TPU_MK_DRAFT_LOOP",
        "VLLM_TPU_MK_EXPERT_COPIES",
        "VLLM_TPU_MK_HC_FP8",
        "VLLM_TPU_MK_QSA_UNION_SPLIT",
        "VLLM_TPU_MK_QSA_XMERGE",
        "VLLM_TPU_MK_QSA_XREQ_PREFETCH",
        "VLLM_TPU_MK_QSEL_ASYNC",
        "VLLM_TPU_MK_SCATTER_DEEP",
        "VLLM_TPU_MK_STACKED_QSA_WRITES",
        "VLLM_TPU_MK_TRYFWD_LEAN",
        "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS",
        "VLLM_TPU_MK_WHOLE_L45",
        "VLLM_TPU_MK_WHOLE_L47",
        "VLLM_TPU_MK_WHOLE_SKIP_IDLE",
        "VLLM_TPU_MTP_DRAFT_ROWS",
        "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY",
        "VLLM_TPU_PREFLAT_FWD_ARGS",
        "VLLM_TPU_QSA_COMPRESSED_DCP",
        "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE",
        "VLLM_TPU_QSA_MTP_KV_DCP",
    ),
    ".ops.gdn_attention_op": {
        "GDN_HOIST_METADATA": "VLLM_TPU_GDN_HOIST_METADATA",
        "GDN_CONV_WEIGHT_KMAJOR": "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR",
        "VLLM_TPU_GDN_STEP_KERNEL_METADATA": "VLLM_TPU_GDN_STEP_KERNEL_METADATA",
        "VLLM_TPU_MAMBA_TAIL_FOLD": "VLLM_TPU_MAMBA_TAIL_FOLD",
    },
    ".ops.ple_op": _same(
        "VLLM_TPU_PLE_FUSED_GATE",
    ),
    ".ops.qsa_op": {
        "QSA_DCP_HEAD_EXCHANGE": "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE",
        "QSA_DCP_GATE_IN_COMBINE": "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE",
        "QSA_DCP_Q_GATHER": "VLLM_TPU_QSA_DCP_Q_GATHER",
        "QSA_DCP_QGATE_PAIR_MAJOR": "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR",
        "QSA_DCP_SHARD_MERGE": "VLLM_TPU_QSA_DCP_SHARD_MERGE",
        "VLLM_TPU_QSA_DCP_PACK_LISTS": "VLLM_TPU_QSA_DCP_PACK_LISTS",
    },
}


def configure_kernels(*, import_all: bool = True) -> None:
    """Hand each kernel / op module its features; with ``import_all`` off,
    only the modules already imported (the rest start from the defaults)."""
    for module, keys in KERNEL_OPTIONS.items():
        name = importlib.util.resolve_name(module, __package__)
        if not import_all and name not in sys.modules:
            continue
        importlib.import_module(name).configure(
            **{key: _features[feature] for key, feature in keys.items()}
        )


def bind(vllm_config: Any) -> dict[str, str]:
    """Resolve and keep this process's plan, configure the kernels; returns it."""
    global _bound, _features
    _bound = resolve_plan(vllm_config)
    _features = features(_bound, vllm_config)
    configure_kernels()
    return dict(_bound)


def unbind() -> None:
    """Back to `variants.DEFAULTS` (tests)."""
    global _bound, _features
    _bound = None
    _features = dict(_UNBOUND_FEATURES)
    configure_kernels(import_all=False)


@contextlib.contextmanager
def override(**values: Any) -> Iterator[None]:
    """Serve these feature values on top of the current ones inside the block
    (tests, tools); unknown names raise."""
    global _features
    unknown = set(values) - set(_features)
    if unknown:
        raise KeyError(f"no Qwen3.8-Flash plan features {sorted(unknown)}")
    saved = _features
    _features = {**saved, **values}
    configure_kernels()
    try:
        yield
    finally:
        _features = saved
        configure_kernels(import_all=False)


def bound_plan() -> dict[str, str] | None:
    """The bound plan ({slot: variant}), else None."""
    return dict(_bound) if _bound is not None else None


def value(name: str) -> Any:
    """One feature of the bound plan (see `variants`)."""
    try:
        return _features[name]
    except KeyError:
        raise KeyError(f"no Qwen3.8-Flash plan feature {name!r}") from None


# Shared default-off features (`vllm_torchtpu.model_features`) this model
# turns on: shared name -> plan feature.
SHARED_FEATURES: dict[str, str] = {
    "segment_tokenize": "VLLM_TPU_SEGMENT_TOKENIZE",
    "reasoning_count_skip_tools": "VLLM_TPU_REASONING_COUNT_SKIP_TOOLS",
    "kv_coord_tail_scan": "VLLM_TPU_KV_COORD_TAIL_SCAN",
    "kv_coord_group_replay": "VLLM_TPU_KV_COORD_GROUP_REPLAY",
    "paw_skip_full": "VLLM_TPU_PAW_SKIP_FULL",
    "qsa_dcp_fine_prefix": "VLLM_TPU_QSA_DCP_FINE_PREFIX",
    "qsa_dcp_fine_prefix_seq_tail": "VLLM_TPU_QSA_DCP_FINE_PREFIX_SEQ_TAIL",
    "split_direct_call": "VLLM_TPU_SPLIT_DIRECT_CALL",
    "kv_budget_pin_tolerance": "VLLM_TPU_KV_BUDGET_PIN_TOLERANCE",
    "envs_freeze": "VLLM_TPU_ENVS_FREEZE",
    "gil_switch_interval_us": "VLLM_TPU_GIL_SWITCH_INTERVAL_US",
    # Runner (TPUModelRunner behind SharedFeatures fields).
    "sampling_params_reuse": "VLLM_TPU_SAMPLING_PARAMS_REUSE",
    "sampling_params_memo": "VLLM_TPU_SAMPLING_PARAMS_MEMO",
    "sampling_copies_whole": "VLLM_TPU_SAMPLING_COPIES_WHOLE",
    "spec_tail_compiled": "VLLM_TPU_SPEC_TAIL_COMPILED",
    "subst_fresh_ids": "VLLM_TPU_SUBST_FRESH_IDS",
    "subst_extract_fused": "VLLM_TPU_SUBST_EXTRACT_FUSED",
    "seed_copies_late": "VLLM_TPU_SEED_COPIES_LATE",
    "extract_after_forward": "VLLM_TPU_EXTRACT_AFTER_FORWARD",
    "host_token_lists": "VLLM_TPU_HOST_TOKEN_LISTS",
    "pinned_token_copy": "VLLM_TPU_PINNED_TOKEN_COPY",
    "steady_decode_metadata": "VLLM_TPU_STEADY_DECODE_METADATA",
    "zero_padded_seq_lens": "VLLM_TPU_ZERO_PADDED_SEQ_LENS",
    "warm_spec_logits_lengths": "VLLM_TPU_WARM_SPEC_LOGITS_LENGTHS",
    "direct_dispatch": "VLLM_TPU_DIRECT_DISPATCH",
}

# Shared runner features every Qwen4Exp profile serves (the reference runner
# had them unconditionally).
ALWAYS_SHARED_FEATURES: dict[str, Any] = {
    # The post-verify read offsets in one program.
    "fused_read_offset_update": True,
    # Speculative seed-copy sources in one program.
    "spec_seed_rows_compiled": True,
    # The draft launches before waiting on the previous token copy.
    "draft_before_prev_copy_wait": True,
    # Stage timings only with a KV connector to report them.
    "stage_timing_needs_sink": True,
}


def shared_features(vllm_config: Any) -> dict[str, Any]:
    """The shared features this config's profile serves
    (`vllm_torchtpu.model_features`); needs no bind, so any process can ask."""
    feats = features(resolve_plan(vllm_config), vllm_config)
    out = {shared: feats[name] for shared, name in SHARED_FEATURES.items()}
    out.update(ALWAYS_SHARED_FEATURES)
    return out


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """The bound plan and its feature values, for the compile-cache key.

    The features change graphs, and an edit of a variant's values in
    `variants` is not one of the hashed source paths. A feature that only
    turns on a graph-neutral shared feature (`SHARED_FEATURES`,
    `model_features.graph_neutral_fields`) stays out, as it does in the
    shared `model_features` factor. `vllm_config` is the argument
    `register_compile_cache_key` passes its `env_factors`; the plan is
    already bound to it.
    """
    from vllm_torchtpu import model_features

    neutral = {
        SHARED_FEATURES[shared]
        for shared in model_features.graph_neutral_fields()
        if shared in SHARED_FEATURES
    }
    features = {name: v for name, v in _features.items() if name not in neutral}
    return {"model_plan": bound_plan(), "model_plan_features": features}
