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
"""Resolve the experimental DeepSeek-V4.1 model plan for one vLLM config.

The only switch is the optional
``--additional-config '{"model_plan": {"profile": "<name>"}}'`` (default
`profiles.DEFAULT_PROFILE`). Each slot takes the first variant of the
profile's list whose ``eligible(vllm_config)`` holds; the features are
`variants.DEFAULTS` with the picked variants' values on top.

The runner binds the plan of its config (`bind`, from the model directory's
runner setup). Model code reads a feature with `value`; kernel and op modules
never import the plan: `bind` pushes their features into each module's
``configure`` (`KERNEL_OPTIONS`). Unbound (unit tests), `variants.DEFAULTS`
applies. This module imports only the standard library at load time, so the
model directory's import-free `shared_features` can use it.
"""

import contextlib
import importlib
import importlib.util
import sys
from collections.abc import Iterator
from typing import Any

from .profiles import DEFAULT_PROFILE, PROFILES
from .variants import DEFAULTS, VARIANTS

PLAN_KEY = "model_plan"
_PLAN_FIELDS = frozenset({"profile"})

_bound: dict[str, str] | None = None
_features: dict[str, Any] = dict(DEFAULTS)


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
            f"Unknown DeepSeek-V4.1 profile {name!r}; known: {sorted(PROFILES)}"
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
                f"DeepSeek-V4.1 profile {name!r}: no eligible {slot} variant among "
                f"{list(choices)} for this config."
            )
        plan[slot] = pick
    return plan


def features(plan: dict[str, str] | None = None) -> dict[str, Any]:
    """Feature name -> value: `variants.DEFAULTS` with the plan's variants on
    top (default: the bound features)."""
    if plan is None:
        return dict(_features)
    out = dict(DEFAULTS)
    for slot, name in plan.items():
        out.update(VARIANTS[slot][name].features)
    return out


# Kernel and op modules never import the plan: `bind` pushes their features
# into each module's ``configure`` ({option key: feature}).
def _same(*names: str) -> dict[str, str]:
    return {name: name for name in names}


KERNEL_OPTIONS: dict[str, dict[str, str]] = {
    ".kernels.fused_moe_v2.layer": _same("MOE_FUSED_EP_V2_PLAN_KERNEL"),
    ".kernels.index_selection.fp8.dense_logits": _same(
        "TPU_DEEPSEEK_V41_INDEXER_ISSUE_DEPTH"
    ),
    ".ops.deepseek_v41_mhc_op": _same(
        "TPU_DEEPSEEK_V41_MHC_EARLY_PREP",
        "TPU_DEEPSEEK_V41_MHC_RESIDENT_GATES",
        "TPU_DEEPSEEK_V41_MHC_SHIFTED_T16",
    ),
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
    _features = features(_bound)
    configure_kernels()
    return dict(_bound)


def unbind() -> None:
    """Back to `variants.DEFAULTS` (tests)."""
    global _bound, _features
    _bound = None
    _features = dict(DEFAULTS)
    configure_kernels(import_all=False)


@contextlib.contextmanager
def override(**values: Any) -> Iterator[None]:
    """Serve these feature values on top of the current ones inside the block
    (tests); unknown names raise."""
    global _features
    unknown = set(values) - set(_features)
    if unknown:
        raise KeyError(f"no DeepSeek-V4.1 plan features {sorted(unknown)}")
    saved = _features
    _features = {**saved, **values}
    configure_kernels(import_all=False)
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
        raise KeyError(f"no DeepSeek-V4.1 plan feature {name!r}") from None


# Shared default-off features (`vllm_torchtpu.model_features`) this model
# turns on from its plan: shared name -> plan feature.
SHARED_FEATURES: dict[str, str] = {
    "segment_tokenize": "VLLM_TPU_SEGMENT_TOKENIZE",
    "segment_tokenize_cache_tokens": "VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS",
    "segment_tokenize_prefix_prompts": "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS",
    "detok_prime_suffix": "VLLM_TPU_DETOK_PRIME_SUFFIX",
    "dp_prompt_backlog": "VLLM_TPU_DP_PROMPT_BACKLOG",
    "dp_prompt_backlog_margin": "VLLM_TPU_DP_PROMPT_BACKLOG_MARGIN",
    "dp_prefix_affinity": "VLLM_TPU_DP_PREFIX_AFFINITY",
    "dp_prefix_affinity_chunk_tokens": "VLLM_TPU_DP_PREFIX_AFFINITY_CHUNK_TOKENS",
    "dp_prefix_affinity_load_margin": "VLLM_TPU_DP_PREFIX_AFFINITY_LOAD_MARGIN",
    "dp_prefix_affinity_table_size": "VLLM_TPU_DP_PREFIX_AFFINITY_TABLE_SIZE",
    "gc_policy": "TPU_GC_POLICY",
    "gc_collect_every": "TPU_GC_COLLECT_EVERY",
    "onehot_table_lookup": "TPU_ONEHOT_TABLE_LOOKUP",
    "incremental_block_table_upload": "TPU_INCREMENTAL_BLOCK_TABLE_UPLOAD",
    "fused_spec_next_inputs": "TPU_FUSED_SPEC_NEXT_INPUTS",
    "inline_deduplicated_calls": "TPU_INLINE_DEDUPLICATED_CALLS",
    "rope_paired_rows": "TPU_ROPE_PAIRED_ROWS",
}

# Shared features every DeepSeek-V4.1 profile serves (the source branch had
# them unconditionally, or keyed on this model).
ALWAYS_SHARED_FEATURES: dict[str, Any] = {
    "host_dp_token_counts": True,
    "skip_prefill_draft_proposals": True,
    "skip_empty_output_copies": True,
    "single_request_prefill_fast_path": True,
    "uncapped_num_reqs": True,
    "kv_cache_layout_blhnc": True,
    "upstream_kv_block_size": 256,
    "kv_pages_largest_first": True,
    "packed_state_group_anchor": True,
    "draft_own_model_config": True,
    "draft_request_row_buckets": True,
    "dspark_aux_from_layer_inputs": True,
    "ep_mesh_rank_order": True,
    "quant_config_class": (
        "vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization."
        "deepseek_v41:VllmDeepseekV41Fp8Config"
    ),
}


def shared_features(vllm_config: Any) -> dict[str, Any]:
    """The shared features this config's profile serves
    (`vllm_torchtpu.model_features`); needs no bind, so any process can ask."""
    feats = features(resolve_plan(vllm_config))
    out = {shared: feats[name] for shared, name in SHARED_FEATURES.items()}
    out.update(ALWAYS_SHARED_FEATURES)
    return out


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """The bound plan and its feature values, for the compile-cache key.

    The features change graphs, and an edit of a variant's values is not one
    of the hashed source paths. A feature that only turns on a graph-neutral
    shared feature (`SHARED_FEATURES`, `model_features.graph_neutral_fields`)
    stays out, as it does in the shared `model_features` factor.
    `vllm_config` is the argument `register_compile_cache_key` passes its
    ``env_factors``; the plan is already bound to it.
    """
    from vllm_torchtpu import model_features

    neutral = {
        SHARED_FEATURES[shared]
        for shared in model_features.graph_neutral_fields()
        if shared in SHARED_FEATURES
    }
    features = {name: v for name, v in _features.items() if name not in neutral}
    return {"model_plan": bound_plan(), "model_plan_features": features}
