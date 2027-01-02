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
"""Resolve the declarative GLM-Loop execution plan for a ``VllmConfig``.

Selects a profile from ``--additional-config '{"model_plan": {"profile": ...}}'``
or auto-detects from ``vllm_config`` topology (PP4 -> ``prefill-pp4-dp4``,
PP1 DCP/MTP -> ``decode-dcp2-dp16-mtp5``, else ``baseline``). Nothing here
reads process environment variables.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
from collections.abc import Iterator
from typing import Any

from .profiles import DEFAULT_PROFILE, PROFILES
from .variants import DEFAULTS, VARIANTS

PLAN_KEY = "model_plan"
_PLAN_FIELDS = frozenset({"profile"})


@dataclasses.dataclass(frozen=True)
class GlmLoopPlan:
    """Resolved, immutable GLM-Loop execution plan for one serving config."""

    profile: str
    slots: dict[str, str]
    backbone_target: str
    share_gather_kv: bool
    use_slot_gkv: bool
    compact_swa128: bool
    fused_decode_dual_bank: bool
    dcp_window_split: bool
    decode_gkv_max_tokens: int
    moe_exchange: str
    moe_exchange_target: str
    paired_moe_fold_shared_experts: bool

    @property
    def moe_exchange_module(self) -> str:
        return self.moe_exchange_target.partition(":")[0]

    def backbone_cls(self) -> type[Any]:
        module_name, _, attr = self.backbone_target.partition(":")
        return getattr(importlib.import_module(module_name), attr)


_bound_plan: dict[str, str] | None = None
_bound_profile: str | None = None
_features: dict[str, Any] = dict(DEFAULTS)


def _auto_profile_name(vllm_config: Any) -> str:
    parallel = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel, "pipeline_parallel_size", 1))
    if pp_size == 4:
        return "prefill-pp4-dp4"
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1))
    spec = getattr(vllm_config, "speculative_config", None)
    if pp_size == 1 and (dcp_size > 1 or spec is not None):
        return "decode-dcp2-dp16-mtp5"
    return DEFAULT_PROFILE


def profile_name(vllm_config: Any) -> str:
    """The profile ``additional_config["model_plan"]`` names, else auto-selected."""
    additional = getattr(vllm_config, "additional_config", None)
    raw = additional.get(PLAN_KEY) if isinstance(additional, dict) else None
    if raw is None:
        return _auto_profile_name(vllm_config)
    if not isinstance(raw, dict) or not set(raw) <= _PLAN_FIELDS:
        raise ValueError(
            f'additional_config.{PLAN_KEY} must look like {{"profile": "<name>"}}, '
            f"got {raw!r}"
        )
    name = raw.get("profile")
    if name is None:
        return _auto_profile_name(vllm_config)
    if name not in PROFILES:
        raise ValueError(
            f"Unknown GLM-Loop profile {name!r}; known: {sorted(PROFILES)}"
        )
    return name


def resolve_plan(vllm_config: Any) -> dict[str, str]:
    """Return ``{slot: variant_name}``: per slot, the first eligible variant."""
    name = profile_name(vllm_config)
    resolved: dict[str, str] = {}
    for slot, choices in PROFILES[name].items():
        pick = next(
            (c for c in choices if VARIANTS[slot][c].eligible(vllm_config)), None
        )
        if pick is None:
            raise ValueError(
                f"GLM-Loop profile {name!r}: no eligible {slot} variant among "
                f"{list(choices)} for this config."
            )
        resolved[slot] = pick
    return resolved


def features(plan: dict[str, str] | None = None) -> dict[str, Any]:
    """Return ``{feature: value}`` for ``plan`` (or the bound plan)."""
    if plan is None:
        return dict(_features)
    out = dict(DEFAULTS)
    for slot, name in plan.items():
        out.update(VARIANTS[slot][name].features)
    return out


def resolve_glm_loop_plan(vllm_config: Any) -> GlmLoopPlan:
    """Resolve a typed ``GlmLoopPlan`` from ``vllm_config``."""
    name = profile_name(vllm_config)
    slots = resolve_plan(vllm_config)
    feats = features(slots)
    return GlmLoopPlan(
        profile=name,
        slots=slots,
        backbone_target=str(feats["backbone_target"]),
        share_gather_kv=bool(feats["share_gather_kv"]),
        use_slot_gkv=bool(feats["use_slot_gkv"]),
        compact_swa128=bool(feats["compact_swa128"]),
        fused_decode_dual_bank=bool(feats["fused_decode_dual_bank"]),
        dcp_window_split=bool(feats["dcp_window_split"]),
        decode_gkv_max_tokens=int(feats["decode_gkv_max_tokens"]),
        moe_exchange=str(feats["moe_exchange"]),
        moe_exchange_target=str(feats["moe_exchange_target"]),
        paired_moe_fold_shared_experts=bool(feats["paired_moe_fold_shared_experts"]),
    )


def resolve_backbone_cls(vllm_config: Any) -> type[Any]:
    """Select and import the decoder backbone class for ``vllm_config``."""
    return resolve_glm_loop_plan(vllm_config).backbone_cls()


def validate_config_plan(vllm_config: Any) -> GlmLoopPlan:
    """Validate ``model_plan`` eagerly during config verification."""
    return resolve_glm_loop_plan(vllm_config)


def bind(vllm_config: Any) -> GlmLoopPlan:
    """Resolve and retain this process's plan for runner and compile-key reads."""
    global _bound_plan, _bound_profile, _features
    resolved = resolve_glm_loop_plan(vllm_config)
    _bound_profile = resolved.profile
    _bound_plan = dict(resolved.slots)
    _features = features(_bound_plan)
    return resolved


def unbind() -> None:
    """Reset the process plan back to unbound defaults (tests)."""
    global _bound_plan, _bound_profile, _features
    _bound_plan = None
    _bound_profile = None
    _features = dict(DEFAULTS)


@contextlib.contextmanager
def override(**values: Any) -> Iterator[None]:
    """Temporarily override plan features (tests/tools); unknown keys raise."""
    global _features
    unknown = set(values) - set(_features)
    if unknown:
        raise KeyError(f"no GLM-Loop plan features {sorted(unknown)}")
    saved = _features
    _features = {**saved, **values}
    try:
        yield
    finally:
        _features = saved


def bound_plan() -> dict[str, str] | None:
    """Return the bound ``{slot: variant}`` mapping, or None if unbound."""
    return dict(_bound_plan) if _bound_plan is not None else None


def value(name: str) -> Any:
    """Return one feature value from the bound plan (or defaults)."""
    try:
        return _features[name]
    except KeyError:
        raise KeyError(f"no GLM-Loop plan feature {name!r}") from None


def compile_key_factors(vllm_config: Any = None) -> dict[str, Any]:
    """Compile-cache key factors for GLM-Loop's active model plan."""
    if _bound_plan is not None:
        return {
            "glm_loop_profile": _bound_profile,
            "glm_loop_plan": dict(_bound_plan),
            "glm_loop_plan_features": dict(_features),
        }
    if vllm_config is not None:
        resolved = resolve_glm_loop_plan(vllm_config)
        return {
            "glm_loop_profile": resolved.profile,
            "glm_loop_plan": dict(resolved.slots),
            "glm_loop_plan_features": features(resolved.slots),
        }
    return {
        "glm_loop_profile": None,
        "glm_loop_plan": None,
        "glm_loop_plan_features": dict(_features),
    }
