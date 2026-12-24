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
keys and their types from the dataclass and rejects anything else
(``additional_config_schema.parse_section``), so a typo fails at engine start
instead of being ignored.

The settings apply to Qwen3.5 targets only (``ARCHITECTURES``). The Qwen3.5
config hook (``hooks.py``) parses them at engine start, so only Qwen3.5
engines check the section; other models do not read it. ``get`` returns the
defaults for any other model, and raises if such a model's config carries a
``qwen3_5`` section. ``additional_config`` is part of vLLM's config hash, so a
setting that changes a compiled program also changes the compile-cache key.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.platforms.additional_config_schema import parse_section

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

SECTION = "qwen3_5"

# The architectures the Qwen3.5 settings and config hook apply to: the one the
# released Qwen3.5-397B-A17B checkpoints declare.
ARCHITECTURES = frozenset({"Qwen3_5MoeForConditionalGeneration"})


@dataclasses.dataclass(frozen=True)
class Qwen35Settings:
    """The Qwen3.5 settings of one engine. Fields are added by the change that
    implements them; keep them sorted by name."""


def parse(raw: Any) -> Qwen35Settings:
    """The settings in one ``additional_config["qwen3_5"]`` value.

    ``None`` or an empty mapping gives the defaults. Unknown keys and values of
    the wrong type raise ``ValueError``.
    """
    return parse_section(raw, Qwen35Settings, section=SECTION, kind="Qwen3.5")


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


def get(vllm_config: VllmConfig) -> Qwen35Settings:
    """The Qwen3.5 settings of this engine.

    For a Qwen3.5 target, the parsed ``additional_config["qwen3_5"]``. For any
    other model, the defaults, and ``ValueError`` if its config carries a
    ``qwen3_5`` section, which no setting would honour.
    """
    raw = _section(vllm_config)
    if is_qwen3_5(vllm_config.model_config):
        return parse(raw)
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
