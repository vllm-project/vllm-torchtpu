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
"""Qwen3.5 model-scoped settings, read from ``--additional-config``.

The settings live in one section of vLLM's ``additional_config``::

    vllm serve Qwen/Qwen3.5-397B-A17B-FP8 ... \\
        --additional-config '{"qwen3_5": {"<setting>": <value>}}'

Each setting is one field of :class:`Qwen35Settings`. A setting is added by
the change that implements it, together with a test that its consumer honours
it, so every accepted key changes something. ``parse`` derives the accepted
keys and their types from the dataclass and rejects anything else, so a typo
fails at engine start instead of being ignored.

The settings apply to Qwen3.5 targets only (``ARCHITECTURES``). The Qwen3.5
config hook (``hooks.py``) parses them at engine start, so only Qwen3.5
engines check the section; other models do not read it. ``get`` returns the
defaults for any other model, and raises if such a model's config carries a
``qwen3_5`` section. ``additional_config`` is part of vLLM's config hash, so a
setting that changes a compiled program also changes the compile-cache key.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

SECTION = "qwen3_5"

# The architectures the Qwen3.5 settings and config hook apply to: the one the
# released Qwen3.5-397B-A17B checkpoints declare.
ARCHITECTURES = frozenset({"Qwen3_5MoeForConditionalGeneration"})

# Field metadata key of a setting whose consumer runs only where the Qwen3.5
# model patch does: Qwen3.5-397B-A17B's checkpoint shape on TPU7x
# (hooks._is_calibrated). ``get`` refuses such a setting set
# away from its default on any other engine, where nothing would honour it.
MEASURED_ONLY = "measured_only"


@dataclasses.dataclass(frozen=True)
class Qwen35Settings:
    """The Qwen3.5 settings of one engine. Fields are added by the change that
    implements them; keep them sorted by name."""

    fused_gdn_norm_quant: bool | None = None
    """Compute every GDN layer's gated RMS norm and its out_proj's per-token
    FP8 quantization in one Pallas kernel, and have out_proj's FP8 linear
    contract its rows (``ops/gated_norm_quant_op.py``), instead of
    ``RMSNormGated`` followed by the FP8 linear quantizing the normed rows.
    Unset, it is on exactly on the validation entries' legs and off
    elsewhere (``hooks.fused_gdn_norm_quant``); an engine with LoRA keeps it
    off, since the adapter vLLM wraps around ``out_proj`` needs the
    unquantized rows. ``true`` turns it on for any
    Qwen3.5 engine: it is refused at engine start when the engine serves
    LoRA, and loading raises when a GDN layer cannot take the kernel, naming
    the layer and the reason (a model without GDN layers is left alone).
    ``false`` turns it off."""

    fused_qk_norm_rope: bool | None = None
    """Run the gated q split, the per-head q/k RMS norms and the partial NeoX
    rope of every attention layer (``Qwen3NextAttention``, the MTP draft's
    included) as one Pallas kernel (``ops/fused_qk_norm_rope.py``) instead of
    vLLM's eager split, norms and rope. Unset, it is on exactly on the
    validation entries' legs and off elsewhere (``hooks.fused_qk_norm_rope``).
    ``true`` turns it on for any Qwen3.5 engine; a layer the kernel cannot
    compute keeps the eager path and says why. ``false`` turns it off."""

    quantize_target_lm_head: bool = dataclasses.field(
        default=False, metadata={MEASURED_ONLY: True}
    )
    """Quantize the target model's LM head to W8A8 FP8 in place after loading
    (models/vllm/qwen3_next_patch.py). The MTP draft keeps a BF16 copy of the
    checkpoint head. Off by default: it is a quality/speed trade-off (the
    target's logits are computed in FP8), measured in the trade-offs-on
    validation arms. Runs with the Qwen3.5 model patch, so only for
    Qwen3.5-397B-A17B's checkpoint shape on TPU7x (MEASURED_ONLY)."""


def _field_types() -> dict[str, Any]:
    hints = typing.get_type_hints(Qwen35Settings)
    return {f.name: hints[f.name] for f in dataclasses.fields(Qwen35Settings)}


def _is_choice(value: Any, literal: Any) -> bool:
    """Whether ``value`` is one of the values of the ``Literal`` ``literal``."""
    # `True == 1` and `1 == True`, so compare the type as well.
    return any(type(value) is type(c) and value == c for c in get_args(literal))


def _type_name(alt: Any) -> str:
    if get_origin(alt) is Literal:
        return f"one of {list(get_args(alt))}"
    return getattr(alt, "__name__", repr(alt))


def _check_value(key: str, value: Any, expected: Any) -> None:
    origin = get_origin(expected)
    if origin is Literal:
        if not _is_choice(value, expected):
            raise ValueError(
                f"additional_config[{SECTION!r}][{key!r}] must be one of "
                f"{list(get_args(expected))}, got {value!r}"
            )
        return
    if origin in (typing.Union, types.UnionType):
        alternatives = get_args(expected)
    else:
        alternatives = (expected,)
    for alt in alternatives:
        # A `Literal[...] | None` field: the Literal is one of the alternatives.
        if get_origin(alt) is Literal and _is_choice(value, alt):
            return
        if alt is type(None) and value is None:
            return
        if alt is bool and type(value) is bool:
            return
        # A bool is an int in Python; an int or float field must not take one.
        if alt is int and type(value) is int:
            return
        if alt is float and type(value) in (int, float):
            return
        if alt is str and isinstance(value, str):
            return
    names = " | ".join(_type_name(a) for a in alternatives)
    raise ValueError(
        f"additional_config[{SECTION!r}][{key!r}] must be {names}, got "
        f"{type(value).__name__} {value!r}"
    )


def parse(raw: Any) -> Qwen35Settings:
    """The settings in one ``additional_config["qwen3_5"]`` value.

    ``None`` or an empty mapping gives the defaults. Unknown keys and values of
    the wrong type raise ``ValueError``.
    """
    if raw is None:
        return Qwen35Settings()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"additional_config[{SECTION!r}] must be a JSON object, got "
            f"{type(raw).__name__} {raw!r}"
        )
    types_by_key = _field_types()
    unknown = sorted(str(k) for k in raw if k not in types_by_key)
    if unknown:
        known = ", ".join(sorted(types_by_key)) or "none yet"
        raise ValueError(
            f"Unknown Qwen3.5 setting(s) {unknown} in additional_config"
            f"[{SECTION!r}]; known settings: {known}"
        )
    for key, value in raw.items():
        _check_value(key, value, types_by_key[key])
    return Qwen35Settings(**dict(raw))


def is_qwen3_5(model_config: ModelConfig | None) -> bool:
    """Whether the engine's target model is a Qwen3.5 architecture.

    Reads the architecture vLLM resolved from the checkpoint's declared list,
    the one its config hooks dispatch on, so this agrees with whether the
    Qwen3.5 hook ran. A list that names a Qwen3.5 architecture after one
    vLLM resolves first is not Qwen3.5 here."""
    if model_config is None:
        return False
    return model_config.architecture in ARCHITECTURES


def _section(vllm_config: VllmConfig) -> Any:
    additional = vllm_config.additional_config
    if isinstance(additional, Mapping):
        return additional.get(SECTION)
    return None


def _check_measured_only(vllm_config: VllmConfig, result: Qwen35Settings) -> None:
    """Raise on a MEASURED_ONLY setting set away from its default on an engine
    the Qwen3.5 model patch does not run on: its consumer never runs there, so
    the setting would be accepted and change nothing."""
    names = [
        f.name
        for f in dataclasses.fields(result)
        if f.metadata.get(MEASURED_ONLY) and getattr(result, f.name) != f.default
    ]
    if not names:
        return
    # Lazy: hooks imports this module.
    from vllm_torchtpu.models.qwen3_5 import hooks

    if hooks._is_calibrated(vllm_config.model_config):
        return
    raise NotImplementedError(
        f"additional_config[{SECTION!r}] {names} run only with the Qwen3.5 "
        "model patch, which serves Qwen3.5-397B-A17B's checkpoint shape on "
        "TPU7x (this engine's checkpoint or TPU chip differs, or the chip "
        "cannot be read: is TPU_ACCELERATOR_TYPE set?). Remove them here."
    )


def get(vllm_config: VllmConfig) -> Qwen35Settings:
    """The Qwen3.5 settings of this engine.

    For a Qwen3.5 target, the parsed ``additional_config["qwen3_5"]``. For any
    other model, the defaults, and ``ValueError`` if its config carries a
    ``qwen3_5`` section, which no setting would honour.
    """
    raw = _section(vllm_config)
    if is_qwen3_5(vllm_config.model_config):
        result = parse(raw)
        _check_measured_only(vllm_config, result)
        return result
    if raw is not None:
        arch = (
            vllm_config.model_config.architecture
            if vllm_config.model_config is not None
            else None
        )
        raise ValueError(
            f"additional_config[{SECTION!r}] is set, but the model "
            f"architecture {arch!r} is not Qwen3.5 ({sorted(ARCHITECTURES)})"
        )
    return Qwen35Settings()
