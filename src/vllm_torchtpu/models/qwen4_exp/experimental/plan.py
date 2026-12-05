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
}
_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off")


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
    out = {
        name: _parse_reference_env(name, kind, default)
        for name, (kind, default) in REFERENCE_ENV.items()
    }
    out.update(_bound_config_overrides)
    return out


def config_overrides(vllm_config: Any) -> dict[str, Any]:
    """The reference's ``--additional-config`` reads of plan features:
    ``qwen4_exp.engram_config.cpu_offload`` -> PLE_CPU_OFFLOAD (default off)."""
    additional = vllm_config.additional_config
    qwen = additional.get("qwen4_exp", {}) if isinstance(additional, dict) else {}
    engram = qwen.get("engram_config", {}) if isinstance(qwen, dict) else {}
    return {"PLE_CPU_OFFLOAD": bool(engram.get("cpu_offload", False))}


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
    global _bound, _bound_config_overrides
    _bound = resolve_plan(vllm_config)
    _bound_config_overrides = config_overrides(vllm_config)
    configure_kernels(_bound)
    return dict(_bound)


def unbind() -> None:
    global _bound, _bound_config_overrides
    _bound = None
    _bound_config_overrides = {}


# Without a bound config (unit tests, tools) every slot takes its plain
# variant: the behavior the code has with no setup-specific feature on.
UNBOUND_PLAN: dict[str, str] = {
    "decode_batch": "small",
    "c48_stack": "off",
    "pool_budget": "auto",
}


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


# VLLM_TPU_PLAN_FEATURES_CACHE (q38 RBPAR, default off): `value` serves the
# bound plan's features from a cache instead of rebuilding them (one
# os.environ parse per REFERENCE_ENV name) on every call. The cache is keyed
# on the bound plan and config-override objects (`bind` / `unbind` replace
# them) and on the raw REFERENCE_ENV values, so a re-bind or any change of a
# REFERENCE_ENV variable rebuilds it. `features` itself is unchanged.
_FEATURES_CACHE_ON = [
    os.environ.get("VLLM_TPU_PLAN_FEATURES_CACHE", "").strip().lower()  # experimental-env-read: q38 plan cache switch
    in _TRUE_STRINGS
]
_ENV_DATA = getattr(os.environ, "_data", None)  # experimental-env-read: cache key
_ENCODE_KEY = getattr(os.environ, "encodekey", None)  # experimental-env-read: cache key
_REFERENCE_ENV_KEYS = (
    tuple(_ENCODE_KEY(name) for name in REFERENCE_ENV)
    if isinstance(_ENV_DATA, dict) and _ENCODE_KEY is not None
    else None
)
# [bound plan, config overrides, env fingerprint, features]
_features_cache: list[Any] = [None, None, None, None]


def _reference_env_fingerprint() -> tuple[Any, ...]:
    """The raw REFERENCE_ENV values (os.environ's backing dict when present:
    the same values `_parse_reference_env` reads, without the decode)."""
    if _REFERENCE_ENV_KEYS is not None:
        return tuple(map(_ENV_DATA.get, _REFERENCE_ENV_KEYS))
    return tuple(
        os.environ.get(name)  # experimental-env-read: cache key
        for name in REFERENCE_ENV
    )


def _cached_features() -> dict[str, Any]:
    """`features()`, rebuilt only when its inputs changed (see above)."""
    cache = _features_cache
    fingerprint = _reference_env_fingerprint()
    if (
        cache[3] is None
        or cache[0] is not _bound
        or cache[1] is not _bound_config_overrides
        or cache[2] != fingerprint
    ):
        feats = features()
        cache[0], cache[1], cache[2], cache[3] = (
            _bound,
            _bound_config_overrides,
            fingerprint,
            feats,
        )
    return cache[3]


def value(name: str) -> Any:
    """One feature of the bound plan (see `variants`)."""
    feats = _cached_features() if _FEATURES_CACHE_ON[0] else features()
    if name not in feats:
        raise KeyError(f"no Qwen3.8-Flash plan feature {name!r}")
    return feats[name]


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """The bound plan and its feature values, for the compile-cache key.

    Both change graphs: the features tell the always-served set from the
    plain one, and catch an edit of a variant's values in `variants`, which
    is not one of the hashed source paths. `vllm_config` is the argument
    `register_compile_cache_key` passes its `env_factors`; the plan is
    already bound to it.
    """
    return {"model_plan": bound_plan(), "model_plan_features": features()}
