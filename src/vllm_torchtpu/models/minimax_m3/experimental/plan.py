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
"""Resolve MiniMax M3's model plan: {slot: variant name} for one vLLM config.

The only switch is the optional
``--additional-config '{"model_plan": {"profile": "<name>"}}'`` (default
`profiles.DEFAULT_PROFILE`). Each slot takes the first variant of the
profile's list whose ``eligible(vllm_config)`` holds. The model and its
hooks ask the plan (`resolve_plan`, `selected`) instead of reading
environment variables or other ``additional_config`` keys.

Knobs (`variants.KNOBS`, the former TPU_MINIMAX_M3_* variables) are read
where they were read before, through `value(slot)`: the process's active
plan, set by `activate(vllm_config)` (the config hook and the model and
draft constructors call it; a module imported while vLLM loads the model
activates it from the current vLLM config). Before activation `value` gives
the default profile's value, and `activate` refuses a plan that changes a
knob already read. `pin_value` overrides a knob for tests and benchmarks.
"""

import os
from typing import Any

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3 import _ARCHITECTURES
from vllm_torchtpu.models.minimax_m3.experimental.profiles import (
    DEFAULT_PROFILE,
    PROFILES,
)
from vllm_torchtpu.models.minimax_m3.experimental.variants import KNOBS, VARIANTS

logger = init_logger(__name__)

PLAN_KEY = "model_plan"
_PLAN_FIELDS = frozenset({"profile"})


def profile_name(vllm_config: Any) -> str:
    """The profile ``additional_config["model_plan"]`` names, else the default."""
    additional = getattr(vllm_config, "additional_config", None)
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
            f"Unknown MiniMax M3 profile {name!r}; known: {sorted(PROFILES)}"
        )
    return name


def _pick(vllm_config: Any, name: str, slot: str) -> str:
    """Profile `name`'s first eligible variant for `slot`."""
    choices = PROFILES[name][slot]
    pick = next((c for c in choices if VARIANTS[slot][c].eligible(vllm_config)), None)
    if pick is None:
        raise ValueError(
            f"MiniMax M3 profile {name!r}: no eligible {slot} variant among "
            f"{list(choices)} for this config."
        )
    return pick


def resolve_plan(vllm_config: Any) -> dict[str, str]:
    """{slot: variant name}: per slot, the profile's first eligible variant."""
    name = profile_name(vllm_config)
    return {slot: _pick(vllm_config, name, slot) for slot in PROFILES[name]}


def selected(vllm_config: Any, slot: str) -> Any:
    """The implementation (import or value) the plan picks for `slot`."""
    return VARIANTS[slot][_pick(vllm_config, profile_name(vllm_config), slot)].load()


# Prefix of the environment variables the knobs replaced (ignored now).
LEGACY_ENV_PREFIX = "TPU_MINIMAX_M3_"

# The target architectures and the DSpark draft's (a draft config is current
# while vLLM loads the draft).
_SERVED_ARCHITECTURES = (*_ARCHITECTURES, "DSparkMiniMaxDraftModel")
_active: dict[str, Any] | None = None  # knob slot -> value of the active plan
_active_profile: str | None = None
_pins: dict[str, Any] = {}  # knob slot -> value (`pin_value`)
_read_early: set[str] = set()  # knobs read (as defaults) before activation
_warned_env = False


def knob_values(vllm_config: Any) -> dict[str, Any]:
    """{knob slot: value} of the plan for `vllm_config`."""
    name = profile_name(vllm_config)
    return {
        slot: VARIANTS[slot][_pick(vllm_config, name, slot)].load() for slot in KNOBS
    }


def _default_values() -> dict[str, Any]:
    return {slot: knob.parse(None) for slot, knob in KNOBS.items()}


def activate(vllm_config: Any) -> dict[str, Any]:
    """Make `vllm_config`'s plan the process's active plan; returns its knob
    values. Raises if the process already read a knob (or activated a plan)
    with another value: code that read it would keep the old value."""
    global _active, _active_profile
    _warn_legacy_env()
    values = knob_values(vllm_config)
    name = profile_name(vllm_config)
    before = _active if _active is not None else _default_values()
    read = set(KNOBS) if _active is not None else _read_early
    changed = sorted(slot for slot in read if values[slot] != before[slot])
    if changed:
        raise RuntimeError(
            f"MiniMax M3 profile {name!r} changes knobs this process already "
            f"read with other values: {changed}; activate the plan before "
            "loading the model."
        )
    if _active is None:
        logger.info(
            "MiniMax M3 model plan: profile %s; knobs off the defaults: %s",
            name,
            {s: v for s, v in values.items() if v != KNOBS[s].default},
        )
    _active, _active_profile = values, name
    _read_early.clear()
    return values


def active_profile() -> str | None:
    """The active plan's profile name, or None before activation."""
    return _active_profile


def _activate_from_current_config() -> bool:
    """Activate from vLLM's current config (set while it loads the model) when
    that config serves MiniMax M3."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    model_config = getattr(config, "model_config", None)
    architectures = getattr(model_config, "architectures", None) or ()
    if not any(arch in _SERVED_ARCHITECTURES for arch in architectures):
        return False
    activate(config)
    return True


def value(slot: str) -> Any:
    """Knob `slot`'s value: a pin, else the active plan's, else the default
    profile's (recorded, so a later `activate` cannot change it)."""
    if slot in _pins:
        return _pins[slot]
    if _active is None and not _activate_from_current_config():
        _read_early.add(slot)
        return KNOBS[slot].default
    assert _active is not None
    return _active[slot]


def pin_value(slot: str, value: Any, monkeypatch: Any = None) -> None:
    """Pin knob `slot` to `value` (tests, benchmarks; not for serving). A str
    parses like a recipe spelling, None is the default. With a pytest
    `monkeypatch`, the pin ends with the test."""
    knob = KNOBS[slot]
    pinned = knob.parse(value) if value is None or isinstance(value, str) else value
    if monkeypatch is not None:
        monkeypatch.setitem(_pins, slot, pinned)
    else:
        _pins[slot] = pinned


def reset_for_test() -> None:
    """Drop the active plan, the pins and the early reads."""
    global _active, _active_profile
    _active, _active_profile = None, None
    _pins.clear()
    _read_early.clear()


def _warn_legacy_env() -> None:
    """Once per process: name the TPU_MINIMAX_M3_* variables still set."""
    global _warned_env
    if _warned_env:
        return
    _warned_env = True
    legacy = sorted(
        k
        for k in os.environ  # experimental-env-read: warn about removed variables
        if k.startswith(LEGACY_ENV_PREFIX)
    )
    if legacy:
        logger.warning(
            "Ignoring %s: MiniMax M3 no longer reads %s* environment variables. "
            "Select a model plan profile with --additional-config "
            '\'{"model_plan": {"profile": "<name>"}}\' (known: %s).',
            ", ".join(legacy),
            LEGACY_ENV_PREFIX,
            ", ".join(sorted(PROFILES)),
        )
