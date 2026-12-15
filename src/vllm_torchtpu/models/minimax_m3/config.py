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
"""MiniMax M3 text-config fields and the TPU config hook.

The checkpoint's config.json keeps a ``sparse_attention_config`` dict,
``moe_layer_freq``, ``rope_theta`` and ``hidden_act="swigluoai"``; transformers'
``MiniMaxM3VLTextConfig`` flattens the sparse settings (``index_*``,
``layer_types``), turns ``moe_layer_freq`` into ``mlp_layer_types`` and moves
the RoPE settings into ``rope_parameters`` / ``rotary_dim``. `MiniMaxM3Fields`
reads either form.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# The checkpoint's sparse layer type in transformers' layer_types.
_SPARSE_LAYER_TYPE = "minimax_m3_sparse"
# config.json omits swiglu_beta; the SwiGLU-OAI up bias is 1.
_DEFAULT_SWIGLU_BETA = 1.0


@dataclass(frozen=True)
class MiniMaxM3Fields:
    """The text-config values the TPU model reads, under either schema."""

    sparse_layers: tuple[bool, ...]
    moe_layers: tuple[bool, ...]
    index_heads: int
    index_head_dim: int
    block_size: int
    topk_blocks: int
    local_blocks: int
    rope_theta: float
    partial_rotary_factor: float
    swiglu_limit: float
    swiglu_alpha: float
    swiglu_beta: float
    shared_intermediate_size: int

    @classmethod
    def from_config(cls, config: Any) -> MiniMaxM3Fields:
        num_layers = config.num_hidden_layers
        sparse_cfg = getattr(config, "sparse_attention_config", None)
        if sparse_cfg is not None:
            _check_sparse_config(sparse_cfg)
            sparse_layers = tuple(bool(f) for f in sparse_cfg["sparse_attention_freq"])
            index = (
                sparse_cfg["sparse_num_index_heads"],
                sparse_cfg["sparse_index_dim"],
                sparse_cfg["sparse_block_size"],
                sparse_cfg["sparse_topk_blocks"],
                sparse_cfg.get("sparse_local_block", 0),
            )
        else:
            sparse_layers = tuple(t == _SPARSE_LAYER_TYPE for t in config.layer_types)
            index = (
                config.index_n_heads,
                config.index_head_dim,
                config.index_block_size,
                config.index_topk_blocks,
                config.index_local_blocks,
            )
        moe_freq = getattr(config, "moe_layer_freq", None)
        if moe_freq is not None:
            moe_layers = tuple(bool(f) for f in moe_freq)
        else:
            moe_layers = tuple(t == "sparse" for t in config.mlp_layer_types)
        if len(sparse_layers) != num_layers or len(moe_layers) != num_layers:
            raise ValueError("MiniMax M3 layer flags do not cover every layer")
        rope = getattr(config, "rope_parameters", None) or {}
        theta = getattr(config, "rope_theta", None) or rope["rope_theta"]
        factor = getattr(config, "partial_rotary_factor", None)
        if factor is None:
            factor = config.rotary_dim / config.head_dim
        shared = getattr(config, "shared_intermediate_size", None)
        if shared is None:
            shared = config.intermediate_size
        return cls(
            sparse_layers=sparse_layers,
            moe_layers=moe_layers,
            index_heads=index[0],
            index_head_dim=index[1],
            block_size=index[2],
            topk_blocks=index[3],
            local_blocks=index[4],
            rope_theta=float(theta),
            partial_rotary_factor=float(factor),
            swiglu_limit=float(config.swiglu_limit),
            swiglu_alpha=float(config.swiglu_alpha),
            swiglu_beta=float(getattr(config, "swiglu_beta", _DEFAULT_SWIGLU_BETA)),
            shared_intermediate_size=int(shared)
            * int(getattr(config, "n_shared_experts", 1) or 1),
        )


def _check_sparse_config(sparse_cfg: dict[str, Any]) -> None:
    """Refuse sparse settings `kernels/msa.py` does not implement."""
    score_type = sparse_cfg.get("sparse_score_type", "max")
    if score_type != "max":
        raise NotImplementedError(
            f"MiniMax M3 MSA scores blocks by max, not {score_type}"
        )
    if sparse_cfg.get("sparse_init_block", 0):
        raise NotImplementedError("MiniMax M3 MSA with forced initial blocks")
    disabled = sparse_cfg.get("sparse_disable_index_value")
    if disabled is not None and any(
        not d and f for d, f in zip(disabled, sparse_cfg["sparse_attention_freq"])
    ):
        raise NotImplementedError("MiniMax M3 MSA with an index value branch")


class TPUMiniMaxM3Config(VerifyAndUpdateConfig):
    """Refuses what the TPU MiniMax M3 model does not support yet."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config
        MiniMaxM3Fields.from_config(model_config.hf_text_config)
        parallel_config = vllm_config.parallel_config
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "MiniMax M3 on TPU requires pipeline_parallel_size=1."
            )
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "MiniMax M3 on TPU does not support context parallelism yet."
            )
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "MiniMax M3 on TPU does not support speculative decoding yet."
            )
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16"):
            # The index keys share the KV cache dtype; MSA reads them unscaled.
            raise NotImplementedError(
                f"MiniMax M3 on TPU supports a bf16 KV cache only, got {cache_dtype}."
            )
