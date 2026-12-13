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
"""Resolve the experimental Qwen3.8-Flash model plan for one vLLM config.

The only switch is the optional
``--additional-config '{"model_plan": {"profile": "<name>"}}'`` (default
`profiles.DEFAULT_PROFILE`). Each slot takes the first variant of the
profile's list whose ``eligible(vllm_config)`` holds.

The config hook and the model bind the plan of their config (`bind`); code
that has no config at hand (kernels, ops) reads a feature with `value`.
Unbound (unit tests), `UNBOUND_PLAN` applies.
"""

import importlib
import os
from typing import Any

from .profiles import DEFAULT_PROFILE, PROFILES
from .variants import PLAIN, SERVED, VARIANTS

PLAN_KEY = "model_plan"
_PLAN_FIELDS = frozenset({"profile"})
_bound: dict[str, str] | None = None
_bound_config_overrides: dict[str, Any] = {}
_bound_static: dict[str, Any] | None = None
_bound_static_owner: dict[str, str] | None = None
_frozen: bool = False
_frozen_ref_values: dict[str, Any] = {}

# Served reference semantics (served behavior identical to the served
# reference config at every concurrency): each feature below takes its
# environment variable (same name, same parse as the reference envs.py) when
# it is set, else the reference default, whatever the profile picks. The
# served recipe sets them per concurrency (c1-c8 / c16 / c32 / c48), which no
# config value tells apart.
_BOOL = "bool"
_UINT = "nonnegative_int"
_OPT_INT = "optional_int"
REFERENCE_ENV: dict[str, tuple[str, Any]] = {
    # decode_batch slot.
    "QWEN4_EXP_PREFILL_SP_SHARED_LOCAL": (_BOOL, False),
    "TPU_GDN_CHUNK_PAIR": (_BOOL, False),
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": (_BOOL, False),
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": (_BOOL, False),
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": (_UINT, 0),
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": (_BOOL, False),
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": (_BOOL, True),
    "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": (_BOOL, False),
    "VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK": (_UINT, 1024),
    "VLLM_TPU_QSA_DCP_Q_GATHER": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_RPA_BKV": (_UINT, 256),
    "VLLM_TPU_QSA_DECODE_RPA_LANES": (_UINT, 8),
    "VLLM_TPU_QSA_DECODE_RPA_MAX_QUERIES": (_UINT, 0),
    "VLLM_TPU_QSA_INDEXER_MIXED_ONLY": (_BOOL, False),
    "VLLM_TPU_QSA_MAIN_KV_DCP": (_UINT, 0),
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": (_BOOL, False),
    # c48_stack slot: served at c48 only, by env, like the slot above.
    "VLLM_TPU_GDN_HOIST_METADATA": (_BOOL, False),
    "VLLM_TPU_HC_PREFILL_INJECT": (_BOOL, False),
    "VLLM_TPU_HC_PREFILL_UP_T": (_BOOL, False),
    "VLLM_TPU_PLE_HOST_FAST_LOOKUP": (_BOOL, False),
    "VLLM_TPU_PLE_HOST_OVERLAP": (_BOOL, False),
    "VLLM_TPU_QSA_COMPRESSED_DCP": (_BOOL, False),
    "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE": (_BOOL, False),
    "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR": (_BOOL, False),
    "VLLM_TPU_QSA_DCP_SHARD_MERGE": (_BOOL, False),
    "VLLM_TPU_QSA_DCP_SPLIT_LSE": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_TOKEN_SHARD": (_BOOL, False),
    "VLLM_TPU_QSA_FUSED_DCP_BLOCKS": (_BOOL, False),
    "VLLM_TPU_QSA_INDEXER_HOIST_META": (_BOOL, False),
    "VLLM_TPU_QSA_INDEXER_TILE_ALIGNED_SCORES": (_BOOL, False),
    "VLLM_TPU_QSA_MTP_KV_DCP": (_BOOL, False),
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": (_BOOL, False),
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": (_BOOL, False),
    # pool_budget slot: None (unset) is the reference's own default.
    "QWEN4_EXP_MAX_POOL_BYTES": (_OPT_INT, None),
    # Always on in the layer-1 code, served only at some concurrencies:
    # the QSA decode fetch set (c16+).
    "VLLM_TPU_QSA_DECODE_FAST_FETCH": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_LEAN_FETCH": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE": (_BOOL, False),
    "VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK": (_UINT, 256),
    "VLLM_TPU_QSA_DECODE_SLOT_READ": (_BOOL, False),
    "VLLM_TPU_QSA_RING_SELECT": (_BOOL, False),
    "VLLM_TPU_QSA_RING_DMA_BATCH": (_UINT, 0),
    # Opt-in only: draft layers must run their own QSA indexer by default.
    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION": (_BOOL, False),
}
_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")

# Opt-in 0-ULP prefill feature bundle activated by VLLM_TPU_PREFILL_2048_FAST=1
# even on low-mns prefill engines (e.g. PP=8 TP=1 mns=14); explicit per-feature
# env vars still take precedence, and DCP / PLE_CPU_OFFLOAD remain untouched.
PREFILL_2048_FAST_DEFAULTS: dict[str, Any] = {
    "TPU_GDN_CHUNK_PAIR": True,
    "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR": True,
    "VLLM_TPU_GDN_HOIST_METADATA": True,
    "VLLM_TPU_HC_PREFILL_COMBINE_MIX": True,
    "VLLM_TPU_HC_PREFILL_WIDE_TILE": 256,
    "VLLM_TPU_HC_PREFILL_INJECT": True,
    "VLLM_TPU_HC_PREFILL_UP_T": True,
    "VLLM_TPU_QSA_COMPRESSED_PAIR_SHIFT": True,
    "VLLM_TPU_QSA_COMPRESSED_RUN_WRITE": True,
    "VLLM_TPU_QSA_INDEXER_HOIST_META": True,
    "VLLM_TPU_QSA_PREFILL_BITSET_OWNED": True,
    "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED": True,
    "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": True,
}


def _parse_reference_env(name: str, kind: str, default: Any) -> Any:
    """The reference envs.env_bool / env_nonnegative_int / env_optional_int."""
    raw = os.environ.get(name)  # experimental-env-read: served reference flags
    if kind == _OPT_INT:
        return default if raw is None or raw == "" else int(raw)
    if raw is None or raw.strip() == "":
        return default
    if kind == _BOOL:
        lowered = raw.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"Invalid boolean value '{raw}' for {name}. "
            f"Valid options: {_TRUE_STRINGS + _FALSE_STRINGS} (any case)."
        )
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"Invalid integer value '{raw}' for {name}") from None
    if value < 0:
        raise ValueError(f"Invalid value '{value}' for {name}: must be >= 0.")
    return value


def reference_overrides() -> dict[str, Any]:
    """The `REFERENCE_ENV` features from the environment, plus the bound
    config's reference keys (`config_overrides`)."""
    fast_prefill = bool(
        _parse_reference_env("VLLM_TPU_PREFILL_2048_FAST", _BOOL, False)
    )
    out = {
        name: _parse_reference_env(
            name,
            kind,
            PREFILL_2048_FAST_DEFAULTS.get(name, default) if fast_prefill else default,
        )
        for name, (kind, default) in REFERENCE_ENV.items()
    }
    out.update(_bound_config_overrides)
    return out


def _per_rank_gdn_v_heads(vllm_config: Any) -> int:
    """Per-TP-rank GDN value heads (48 on PP=8 TP=1, 24 on TP=2, 6 on TP=8)."""
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_text_config", None) or getattr(
        model_cfg, "hf_config", None
    )
    n_v_total = int(getattr(hf_cfg, "linear_num_value_heads", 0) or 0)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
    return n_v_total // max(1, tp)


def config_overrides(vllm_config: Any) -> dict[str, Any]:
    """The reference's ``--additional-config`` reads of plan features:
    ``qwen4_exp.engram_config.cpu_offload`` -> PLE_CPU_OFFLOAD (default off),
    plus ``TPU_GDN_CHUNK_PAIR=False`` auto-guard on ``PP=8`` (``TP=1``,
    ``num_v_heads >= 48``) under ``VLLM_TPU_PREFILL_2048_FAST=1`` when
    ``TPU_GDN_CHUNK_PAIR`` is not explicitly set in the environment."""
    additional = vllm_config.additional_config
    qwen = additional.get("qwen4_exp", {}) if isinstance(additional, dict) else {}
    engram = qwen.get("engram_config", {}) if isinstance(qwen, dict) else {}
    out: dict[str, Any] = {"PLE_CPU_OFFLOAD": bool(engram.get("cpu_offload", False))}
    if _parse_reference_env("VLLM_TPU_PREFILL_2048_FAST", _BOOL, False):
        raw_pair = os.environ.get(  # experimental-env-read: served reference flags
            "TPU_GDN_CHUNK_PAIR"
        )
        if _per_rank_gdn_v_heads(vllm_config) >= 48 and not (raw_pair or "").strip():
            out["TPU_GDN_CHUNK_PAIR"] = False
    return out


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


# Kernel and op modules never import the plan: `bind` pushes their slot
# features into each module's ``configure`` ({option key: feature}).
def _same(*features: str) -> dict[str, str]:
    return {feature: feature for feature in features}


KERNEL_OPTIONS: dict[str, dict[str, str]] = {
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
    ),
    ".kernels.tuned_block_sizes": _same(
        "VLLM_TPU_QSA_RING_DMA_BATCH",
    ),
    ".kernels.block_sparse_gqa_prefill": _same(
        "VLLM_TPU_QSA_PREFILL_BITSET_OWNED",
        "VLLM_TPU_QSA_PREFILL_LEAN",
        "VLLM_TPU_QSA_PREFILL_LIVE_MASK_PADDED",
    ),
    ".kernels.gdn_v3.wrapper": _same(
        "TPU_GDN_CHUNK_PAIR",
    ),
    ".ops.qsa_op": {
        "QSA_DCP_HEAD_EXCHANGE": "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE",
        "QSA_DCP_GATE_IN_COMBINE": "VLLM_TPU_QSA_DCP_GATE_IN_COMBINE",
        "QSA_DCP_Q_GATHER": "VLLM_TPU_QSA_DCP_Q_GATHER",
        "QSA_DCP_QGATE_PAIR_MAJOR": "VLLM_TPU_QSA_DCP_QGATE_PAIR_MAJOR",
        "QSA_DCP_SHARD_MERGE": "VLLM_TPU_QSA_DCP_SHARD_MERGE",
    },
    ".ops.gdn_attention_op": {
        "GDN_HOIST_METADATA": "VLLM_TPU_GDN_HOIST_METADATA",
        "GDN_CONV_WEIGHT_KMAJOR": "VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR",
    },
}


def configure_kernels(plan: dict[str, str] | None = None) -> None:
    """Hand each kernel / op module its slot features."""
    feats = features(plan)
    for module, keys in KERNEL_OPTIONS.items():
        importlib.import_module(module, __package__).configure(
            **{key: feats[feature] for key, feature in keys.items()}
        )


def bind(vllm_config: Any) -> dict[str, str]:
    """Resolve and keep this process's plan, configure the kernels; returns it."""
    global _bound, _bound_config_overrides, _bound_static, _bound_static_owner
    _bound = resolve_plan(vllm_config)
    _bound_config_overrides = config_overrides(vllm_config)
    _bound_static = _build_static_features(_bound, plain=False)
    _bound_static_owner = _bound
    _frozen_ref_values.clear()
    configure_kernels(_bound)
    return dict(_bound)


def unbind() -> None:
    global _bound, _bound_config_overrides, _bound_static, _bound_static_owner
    _bound = None
    _bound_config_overrides = {}
    _bound_static = None
    _bound_static_owner = None
    _frozen_ref_values.clear()


def freeze_reads() -> None:
    """VLLM_TPU_ENVS_FREEZE hook: cache `REFERENCE_ENV` parses in `value()`."""
    global _frozen
    if _frozen:
        return
    _frozen_ref_values.clear()
    _frozen = True


# Without a bound config (unit tests, tools) every slot takes its plain
# variant: the behavior the code has with no setup-specific feature on.
UNBOUND_PLAN: dict[str, str] = {
    "decode_batch": "small",
    "c48_stack": "off",
    "pool_budget": "auto",
}


def _build_static_features(plan: dict[str, str], *, plain: bool) -> dict[str, Any]:
    out: dict[str, Any] = dict(PLAIN if plain else SERVED)
    for slot, name in plan.items():
        out.update(VARIANTS[slot][name].features)
    return out


_PLAIN_STATIC: dict[str, Any] = _build_static_features(UNBOUND_PLAN, plain=True)


def _static_features() -> dict[str, Any]:
    global _bound_static, _bound_static_owner
    bound = _bound
    if bound is None:
        return _PLAIN_STATIC
    if _bound_static is None or _bound_static_owner is not bound:
        _bound_static = _build_static_features(bound, plain=False)
        _bound_static_owner = bound
    return _bound_static


def bound_plan() -> dict[str, str]:
    """The bound plan, else `UNBOUND_PLAN`."""
    if _bound is not None:
        return dict(_bound)
    return dict(UNBOUND_PLAN)


def features(
    plan: dict[str, str] | None = None, *, plain: bool | None = None
) -> dict[str, Any]:
    """Feature name -> value for a plan (default: the bound plan).

    The always-served features (`variants.SERVED`) apply to a bound or given
    plan; unbound (``plain``) code sees `variants.PLAIN` instead. The
    `REFERENCE_ENV` features follow the reference's environment semantics.
    """
    if plain is None:
        plain = plan is None and _bound is None
    out: dict[str, Any] = dict(PLAIN if plain else SERVED)
    for slot, name in (plan or bound_plan()).items():
        out.update(VARIANTS[slot][name].features)
    out.update(reference_overrides())
    return out


def value(name: str) -> Any:
    """One feature of the bound plan (see `variants`)."""
    if name in _bound_config_overrides:
        return _bound_config_overrides[name]
    ref = REFERENCE_ENV.get(name)
    if ref is not None:
        if _frozen:
            if name not in _frozen_ref_values:
                _frozen_ref_values[name] = _parse_reference_env(name, *ref)
            return _frozen_ref_values[name]
        return _parse_reference_env(name, *ref)
    static = _static_features()
    if name in static:
        return static[name]
    raise KeyError(f"no Qwen3.8-Flash plan feature {name!r}")


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """The bound plan and its feature values, for the compile-cache key.

    Both change graphs: the features tell the always-served set from the
    plain one, and catch an edit of a variant's values in `variants`, which
    is not one of the hashed source paths. `vllm_config` is the argument
    `register_compile_cache_key` passes its `env_factors`; the plan is
    already bound to it.
    """
    factors: dict[str, Any] = {
        "model_plan": bound_plan(),
        "model_plan_features": features(),
    }
    from . import envs

    if envs.QWEN4_EXP_PACK_MAIN_KV is not None:
        factors["QWEN4_EXP_PACK_MAIN_KV"] = bool(envs.QWEN4_EXP_PACK_MAIN_KV)
    if envs.QWEN4_EXP_PACK_COMPRESSED_K is not None:
        factors["QWEN4_EXP_PACK_COMPRESSED_K"] = bool(envs.QWEN4_EXP_PACK_COMPRESSED_K)
    for pd_key in (
        "VLLM_TPU_PD_GATHER_BULK",
        "VLLM_TPU_PD_STAGING_FOLD",
        "QWEN4_EXP_PD_REPACK_SHAPE",
    ):
        val = getattr(envs, pd_key, None)
        if val:
            factors[pd_key] = val
    for flag in (
        "VLLM_TPU_ROUTER_TOPK_FAST",
        "TPU_MOE_NONEP_FP4_W4A8",
        "VLLM_TPU_QSA_LOAD_FP8",
        "VLLM_TPU_PREFILL_GDN_SHARED_LOAD_FP8",
        "VLLM_TPU_FP8_LINEAR_FAST_QUANT",
        "VLLM_TPU_FP8_LINEAR_PREFILL_HIGH_PREC",
        "VLLM_TPU_LMH_FP8_DRAFT",
        "VLLM_TPU_LMH_FUSED_TOP_TOKENS",
        "VLLM_TPU_MTP_LOAD_FP8",
        "VLLM_TPU_MTP_PURE_W8A8_DECODE",
        "VLLM_TPU_MTP_FUSED_INPUT_FP8",
        "VLLM_TPU_QSA_SC_GATHER_VMEM_FIT",
        "VLLM_TPU_QSA_PREFILL_INDEXER_BF16_REDUCE",
        "VLLM_TPU_QSA_PREFILL_INDEXER_DMA_OPTS",
        "VLLM_TPU_QSA_PREFILL_INDEXER_SHORT_BQ",
        "VLLM_TPU_QSA_TOKEN_SHARD_IQ_SLICE",
        "TPU_STREAMIDX_SC2_OVERLAP",
        "VLLM_TPU_HC_DECODE_PREFER_FUSED",
        "VLLM_TPU_QSA_MAIN_SORTFREE_COMPACT",
        "VLLM_TPU_QSA_UNION_LOCAL_TAKE",
        "VLLM_TPU_QSA_PREFILL_UNION_WALK_PIPE",
        "VLLM_TPU_QSA_PREFILL_UNION_DOT16",
        "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_NONE",
        "VLLM_TPU_PLE_OWNED_GATHER_PCT",
        "VLLM_TPU_PLE_WINDOW_WRITE",
        "FUSED_MOE_DECODE_KERNEL_ROUTED_PIPELINE",
        "FUSED_MOE_DECODE_WEIGHT_RING_BUFFERS",
        "FUSED_MOE_DECODE_FAST_BLOCK_TABLE",
        "FUSED_MOE_DECODE_ROUTED_TILE_ROWS",
        "FUSED_MOE_DECODE_FP8_PACKED_GATHER",
        "FUSED_MOE_DECODE_FP8_PACKED_SCALES",
        "VLLM_TPU_MK_HC_MIXER_FUSED",
        "FUSED_MOE_DECODE_COMPACT_PREQUANT",
        "VLLM_TPU_QSA_DCP_FUSED_GLOBAL_SORT",
        "VLLM_TPU_QSA_DCP_MERGE_TC_THRESHOLD",
        "VLLM_TPU_PREFILL_2048_FAST",
        "VLLM_TPU_GDN_PAIR_VMEM_SAFE",
        "VLLM_TPU_GDN_PREFILL_VHEAD_TILE",
        "VLLM_TPU_GDN_META_NO_REPEAT",
        "VLLM_TPU_HC_RESPECT_CONFIG_TILE",
        "TPU_MOE_NONEP_SORTED_COUNTS",
        "TPU_MOE_NONEP_COMPACT_PREFILL",
        "TPU_MOE_NONEP_FAST_FP8_PACK",
        "VLLM_TPU_QSA_PREFILL_PAGE_ALIGN_QB",
        "VLLM_TPU_QSA_INDEXER_KEY_LANES",
        "VLLM_TPU_QSA_INDEXER_TAIL_SKIP",
        "VLLM_TPU_QSA_PREFILL_INDEXER_AUTO_KEY_LANES",
        "VLLM_TPU_QSA_PREFILL_INDEXER_STRIDED_128",
        "FUSED_MOE_DECODE_COMPACT_SMALL_ROWS",
        "VLLM_TPU_PLE_WINDOW_RING",
        "VLLM_TPU_HC_CMP_BLOCK_DMA",
        "FUSED_MOE_DECODE_RING10_FIT",
        "VLLM_TPU_QSA_UNION_BURST_ZERO",
        "VLLM_TPU_GDN_LOG_TILE8_G1",
        "VLLM_TPU_DECODE_TP_AR_VMEM",
        "VLLM_TPU_PLE_SPEC_RING_FOLD",
        "VLLM_TPU_MTP_DRAFT_FAST_QSA",
        "VLLM_TPU_QSA_UNION_FAST_ISSUE",
        "VLLM_TPU_HC_CMP_SINGLE_PASS_VREG",
        "VLLM_TPU_GDN_G1_FAST_VMEM",
        "VLLM_TPU_GDN_SKIP_EMPTY_PER_SEQ",
        "VLLM_TPU_QSA_DCP_FAST_VMEM",
        "VLLM_TPU_QSA_DRAFT_FUSED_DIRECT",
        "VLLM_TPU_MTP_DRAFT_NO_PREPICK",
        "VLLM_TPU_QSA_FAST_DCP_STEP",
        "VLLM_TPU_PLE_FAST_DMA_PREFETCH",
        "VLLM_TPU_MK_SCATTER_BF16_TRIM",
        "VLLM_TPU_MK_WHOLESTEP_BS4_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52_FAST",
        "VLLM_TPU_MK_WHOLESTEP_ROW52B_FAST",
        "VLLM_TPU_MK_ROW52_MOE",
        "VLLM_TPU_MK_ROW52_WRITE_ALL",
        "VLLM_TPU_MK_ROW52_UNION_ATTN",
        "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER",
        "VLLM_TPU_MK_WHOLESTEP_ROW53_FAST",
        "VLLM_TPU_MK_ROW53_BATCHED8",
        "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST",
        "VLLM_TPU_MTP_FAST_STEP",
        "VLLM_TPU_C128_FAST_COLLECTIVES",
        "VLLM_TPU_C128_ROW53_FAST",
        "VLLM_TPU_MK_WHOLESTEP_B96_FAST",
        "VLLM_TPU_B128_HC_DECODE_SAFE",
        "VLLM_TPU_MK_L47_SINK_OFF",
    ):
        val = getattr(envs, flag, False)
        if val:
            factors[flag] = val
    return factors
