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
"""HF configs for Tencent Hy4-Flash (text only).

The checkpoint's `config.json` is multimodal (`model_type: hy_v4_flash`, a
`text_config` and a `vision_config`); the pinned vLLM has no class for it.
`HYV4FlashConfig` keeps the top level and its `text_config`, and drops the
vision tower, which this TPU port does not serve.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoConfig, PretrainedConfig

SPARSE_ATTENTION = "deepseek_sparse_attention"
SLIDING_ATTENTION = "sliding_attention"
_SPARSE_ALIASES = frozenset(
    {"sparse", "sparse_attention", "indexed_attention", SPARSE_ATTENTION}
)


class HYV4FlashTextConfig(PretrainedConfig):
    """The text backbone's fields, as `text_config` stores them.

    `model_type` is `hy_v4` so vLLM treats the backbone as an MLA model (its
    KV head size is `kv_lora_rank + qk_rope_head_dim`). The per-layer-type
    RoPE parameters move to `layer_rope_parameters`; `rope_parameters` keeps
    one flat entry for code that expects a single RoPE.
    """

    model_type = "hy_v4"

    def __init__(self, swiglu_limit: float | None = None, **kwargs: Any) -> None:
        self.swiglu_limit = swiglu_limit
        rope = kwargs.pop("rope_parameters", None) or {}
        kwargs.pop("quantization_config", None)
        # The checkpoint's text_config says `hy_v4_flash`; keep the class's.
        kwargs.pop("model_type", None)
        layer_types = [
            SPARSE_ATTENTION if kind in _SPARSE_ALIASES else kind
            for kind in kwargs.pop("layer_types", None) or []
        ]
        super().__init__(**kwargs)
        self.layer_types = layer_types
        nested = {k: v for k, v in rope.items() if isinstance(v, dict)}
        if not nested:
            nested = {kind: rope for kind in set(layer_types)}
        self.layer_rope_parameters = {
            (SPARSE_ATTENTION if kind in _SPARSE_ALIASES else kind): dict(value)
            for kind, value in nested.items()
        }
        first = next(iter(self.layer_rope_parameters.values()), {})
        self.rope_parameters = {
            "rope_type": first.get("rope_type", "default"),
            "rope_theta": float(first.get("rope_theta", 10000.0)),
        }

    def rope_theta_for_layer(self, layer_idx: int) -> float:
        parameters = self.layer_rope_parameters.get(self.layer_types[layer_idx], {})
        if parameters.get("rope_type", "default") != "default":
            raise ValueError("Hy4-Flash on TPU supports only default RoPE")
        return float(parameters.get("rope_theta", 10000.0))

    def is_window_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == SLIDING_ATTENTION


class HYV4FlashConfig(PretrainedConfig):
    """Top-level Hy4-Flash config: architectures plus the text backbone."""

    model_type = "hy_v4_flash"

    def __init__(self, text_config: dict | None = None, **kwargs: Any) -> None:
        kwargs.pop("vision_config", None)
        text = dict(text_config or {})
        quantization = text.pop("quantization_config", None) or kwargs.pop(
            "quantization_config", None
        )
        # PretrainedConfig validation reads get_text_config() in __init__.
        self.text_config = HYV4FlashTextConfig(**text)
        super().__init__(**kwargs)
        if quantization is not None:
            self.quantization_config = quantization
        if not self.architectures:
            self.architectures = ["HYV4FlashForCausalLM"]

    def get_text_config(self, *args: Any, **kwargs: Any) -> PretrainedConfig:
        del args, kwargs
        return self.__dict__.get("text_config", self)

    def update(self, config_dict: dict[str, Any]) -> None:
        """Apply overrides (such as `--hf-overrides`) to the text backbone
        for the keys it has, and to the top level for the rest and for
        `architectures`, which every config has but only the top level's
        names the model."""
        text = self.__dict__.get("text_config")
        rest = {}
        for key, value in config_dict.items():
            if key != "architectures" and text is not None and hasattr(text, key):
                setattr(text, key, value)
            else:
                rest[key] = value
        super().update(rest)

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output["text_config"] = self.text_config.to_dict()
        return output


def register_hy_v4_flash_config() -> None:
    """Make transformers, and so vLLM, read `model_type: hy_v4_flash` with
    `HYV4FlashConfig`. Applied at plugin load (`patch_registry`), before any
    model config is parsed."""
    AutoConfig.register(HYV4FlashConfig.model_type, HYV4FlashConfig, exist_ok=True)
