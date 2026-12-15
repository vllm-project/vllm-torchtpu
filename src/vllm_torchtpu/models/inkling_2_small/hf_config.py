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
"""HF config classes for Inkling2 checkpoints (``model_type: inkling2``, text
``inkling2_text``): the Inkling-2-Mini config classes without a loop.

transformers in the pinned image knows neither model type;
``register_inkling2_hf_config`` lets vLLM parse the checkpoint's
``config.json``.
"""

from __future__ import annotations

from typing import Any, ClassVar

from transformers.configuration_utils import PreTrainedConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY

from vllm_torchtpu.models.inkling2_mini.hf_config import (
    Inkling2LoopMMConfig,
    Inkling2LoopTextConfig,
)

INKLING2_ARCHITECTURE = "Inkling2ForConditionalGeneration"


class Inkling2TextConfig(Inkling2LoopTextConfig):
    """The text decoder's config: every layer is visited once."""

    model_type = "inkling2_text"

    def __init__(self, *, loop_config: dict[str, Any] | None = None, **kwargs: Any):
        if loop_config is not None:
            raise ValueError(
                "model_type inkling2 checkpoints have no loop_config; looped "
                "checkpoints are model_type inkling2_loop"
            )
        super().__init__(**kwargs)


class Inkling2MMConfig(Inkling2LoopMMConfig):
    """The checkpoint's top-level config; the TPU model reads only
    ``text_config``."""

    model_type = "inkling2"
    checkpoint_architecture = INKLING2_ARCHITECTURE
    sub_configs: ClassVar[dict[str, type[PreTrainedConfig]]] = {
        "text_config": Inkling2TextConfig,
    }

    # PreTrainedConfig gives each subclass a generated __init__; keep the
    # parent's, which builds the text config and checks the architecture.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


def register_inkling2_hf_config() -> None:
    """Let vLLM parse ``model_type: inkling2``; a model type vLLM or
    transformers already registers keeps its own config."""
    for config_class in (Inkling2MMConfig, Inkling2TextConfig):
        _CONFIG_REGISTRY.setdefault(config_class.model_type, config_class)
