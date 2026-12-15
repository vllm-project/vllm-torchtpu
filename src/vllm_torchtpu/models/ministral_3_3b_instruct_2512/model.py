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
"""Ministral 3 on vLLM's Mistral model, with the HF-format config completed.

vLLM's `Mistral3ForConditionalGeneration` serves the checkpoint as is: a
Pixtral vision tower and a `MistralForCausalLM` text stack built from the
library's linear, RoPE and attention layers. Nothing here replaces a layer.

One field needs wiring. Ministral 3 scales the queries with position
(Llama 4 attention scaling): `q *= 1 + beta * log(1 + floor(pos / orig))`.
`MistralAttention` reads that from `config.llama_4_scaling`, the key of the
Mistral-format `params.json`; the HF-format `config.json` carries it as
`rope_parameters.llama_4_scaling_beta` with
`rope_parameters.original_max_position_embeddings`. Without the translation
the scale is silently 1 at every position, which is exact only below
`orig` (16384) tokens.
"""

from __future__ import annotations

from typing import Any


def llama_4_scaling(rope_parameters: dict[str, Any] | None) -> dict[str, Any] | None:
    """`MistralAttention`'s `llama_4_scaling` from HF `rope_parameters`.

    None when the RoPE parameters carry no Llama 4 scaling.
    """
    if not rope_parameters or rope_parameters.get("llama_4_scaling_beta") is None:
        return None
    return {
        "original_max_position_embeddings": rope_parameters[
            "original_max_position_embeddings"
        ],
        "beta": rope_parameters["llama_4_scaling_beta"],
    }


def wire_llama_4_scaling(text_config: Any) -> None:
    """Sets `text_config.llama_4_scaling` from its `rope_parameters`.

    A config that already has `llama_4_scaling` (the Mistral format) or
    whose RoPE parameters carry none is left as it is.
    """
    if getattr(text_config, "llama_4_scaling", None) is not None:
        return
    scaling = llama_4_scaling(getattr(text_config, "rope_parameters", None))
    if scaling is not None:
        text_config.llama_4_scaling = scaling
