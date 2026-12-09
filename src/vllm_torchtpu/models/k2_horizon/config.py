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
"""Config checks for the TPU K2-Horizon model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig


class TPUK2HorizonConfig(VerifyAndUpdateConfig):
    """Rejects the K2-Horizon features `model.py` does not implement yet.

    The checkpoint's own config class (`--trust-remote-code`) describes every
    K2-Horizon size; the dense 7B and 32B use none of these features.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        check_supported(vllm_config.model_config.hf_config)


def sparse_layers(hf_config: PretrainedConfig) -> list[int]:
    """The layers the checkpoint builds as MoE; MoVA attention exists only on these."""
    if getattr(hf_config, "num_experts", 0) <= 0:
        return []
    dense = set(getattr(hf_config, "mlp_only_layers", None) or [])
    step = getattr(hf_config, "decoder_sparse_step", 1)
    return [
        i
        for i in range(hf_config.num_hidden_layers)
        if i not in dense and (i + 1) % step == 0
    ]


def check_supported(hf_config: PretrainedConfig) -> None:
    # TODO: the larger K2-Horizon checkpoints need each of these; add the
    # feature to model.py and drop its check here.
    unsupported = {
        "MoE layers (num_experts > 0 outside mlp_only_layers)": bool(
            sparse_layers(hf_config)
        ),
        "query_key_norm": bool(getattr(hf_config, "query_key_norm", False)),
        "attention_gate_func": getattr(hf_config, "attention_gate_func", None)
        is not None,
        "partial RoPE (rope_head_dim != head_dim)": getattr(
            hf_config, "rope_head_dim", None
        )
        not in (None, hf_config.head_dim),
        "use_sliding_window": bool(getattr(hf_config, "use_sliding_window", False)),
    }
    found = [name for name, used in unsupported.items() if used]
    if found:
        raise NotImplementedError(
            f"K2-Horizon on TPU does not support {', '.join(found)} yet; only "
            "the dense checkpoints (IFM/K2-Horizon-7B, IFM/K2-Horizon-32B) are "
            "implemented."
        )
    groups = getattr(hf_config, "layernorm_num_groups", 1)
    if hf_config.hidden_size % groups:
        raise ValueError(
            f"layernorm_num_groups ({groups}) must divide hidden_size "
            f"({hf_config.hidden_size}); the checkpoint's config is inconsistent."
        )
