# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
#
# Adapted from vLLM v0.34.0 vllm/models/beam/nvidia/dflash2.py
"""DFlash2 draft decoder layer for Beam targets on TPU.

Follows the module structure and parameter names of upstream
vllm/models/beam/nvidia/dflash2.py (vLLM v0.34.0) so checkpoints load unchanged.
Imports ``DFlash2BeamMLP`` from upstream directly, shares ``grouped_conv`` and
``DFlashGroupedConv`` from ``spec_decode.dflash2_layers``, and uses Beam's
``ops.beam_qk_norm_rope`` and ``ops.beam_rms_norm`` for the upstream kernels'
FP32 math and rounding.
"""

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.beam.nvidia.dflash2 import DFlash2BeamMLP

from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.spec_decode.dflash2_layers import DFlashGroupedConv, grouped_conv


def conv_residual_norm(
    hidden: torch.Tensor,
    coefficients: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finish grouped convolution, update residual, and apply RMSNorm.

    Reproduces ``_conv_residual_norm_kernel`` in
    ``vllm/models/beam/nvidia/dflash2_conv_ops.py``, returning a fresh
    ``new_residual`` instead of mutating ``residual`` in-place for XLA
    fullgraph compilation. Bit-exact vs the unfused kernel; CUDA's kernel uses
    ``tl.fma`` for taps >= 1, so rare cancellation diffs can occur.

    Returns:
        ``(normalized, new_residual)`` in ``hidden.dtype``.
    """
    assert residual.dtype == hidden.dtype, (residual.dtype, hidden.dtype)
    assert residual.shape == hidden.shape, (residual.shape, hidden.shape)
    assert weight.shape == (hidden.shape[-1],), (weight.shape, hidden.shape)
    convolved = grouped_conv(hidden, coefficients, base, block_size, group_size)
    new_residual = (convolved.float() + residual.float()).to(residual.dtype)
    return ops.beam_rms_norm(new_residual, weight, eps), new_residual


class DFlash2BeamAttention(nn.Module):
    """Non-causal sliding-window attention of the query block.

    Draft layers stay unquantized BF16 under a quantized target, as upstream's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PretrainedConfig,
        layer_idx: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        # Shards whole KV heads; upstream's KV-head replication for TP above
        # the KV head count is not ported. Q heads are a multiple of KV heads,
        # so dividing KV heads implies Q heads divide too.
        if total_num_kv_heads % tp_size != 0 or total_num_heads % tp_size != 0:
            valid_tp_sizes = [
                n
                for n in range(1, total_num_kv_heads + 1)
                if total_num_kv_heads % n == 0 and total_num_heads % n == 0
            ]
            raise NotImplementedError(
                "DFlash2 Beam drafter on TPU requires tensor_parallel_size to divide "
                f"num_key_value_heads ({total_num_kv_heads}) and num_attention_heads "
                f"({total_num_heads}): use tensor_parallel_size in {valid_tp_sizes}, "
                f"got {tp_size}."
            )
        if config.layer_types[layer_idx] != "sliding_attention" or config.is_causal:
            raise ValueError(
                f"DFlash2 drafter layer {layer_idx} must be non-causal "
                f"sliding_attention, got layer_type={config.layer_types[layer_idx]!r}, "
                f"is_causal={config.is_causal}."
            )
        # Qwen3Config drops sliding_window unless use_sliding_window is set,
        # which would silently turn every draft layer into full attention.
        if config.sliding_window is None:
            raise ValueError(
                "The Beam DFlash2 drafter's layers are sliding-window, but its "
                "config resolves sliding_window to None; set "
                '"use_sliding_window": true in the drafter\'s config.json.'
            )
        rope_type = (config.rope_parameters or {}).get("rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(
                "DFlash2 Beam drafter on TPU supports only default RoPE, got "
                f"rope_type={rope_type!r}; sizing the cache to max_model_len is "
                "exact only for unscaled RoPE."
            )
        self.causal = False
        self.num_heads = total_num_heads // tp_size
        self.num_kv_heads = total_num_kv_heads // tp_size
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.rms_norm_eps = config.rms_norm_eps

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        self.o_proj = RowParallelLinear(
            total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "o_proj"),
        )
        # Weight holders only, as in the target: ops applies them.
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=min(
                config.max_position_embeddings,
                vllm_config.model_config.max_model_len,
            ),
            is_neox_style=True,
            rope_parameters=config.rope_parameters,
            dtype=params_dtype,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            per_layer_sliding_window=config.sliding_window,
            prefix=maybe_prefix(prefix, "attn"),
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = ops.beam_qk_norm_rope(
            q,
            k,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            eps=self.rms_norm_eps,
            positions=positions,
            rotary_emb=self.rotary_emb,
        )
        out, _ = self.o_proj(self.attn(q, k, v))
        return out


class DFlash2BeamDecoderLayer(nn.Module):
    """Takes the normalized input and returns the next layer's normalized input
    and the residual stream; each sublayer is wrapped in grouped convolutions.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PretrainedConfig,
        layer_idx: int,
        prefix: str,
    ) -> None:
        super().__init__()
        draft_config = config.dflash_config
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        assert spec_config.num_speculative_tokens is not None
        params_dtype = vllm_config.model_config.dtype
        assert isinstance(params_dtype, torch.dtype), params_dtype

        self.rms_norm_eps = config.rms_norm_eps
        self.self_attn = DFlash2BeamAttention(
            vllm_config,
            config,
            layer_idx,
            params_dtype,
            maybe_prefix(prefix, "self_attn"),
        )
        self.mlp = DFlash2BeamMLP(
            config.hidden_size, config.intermediate_size, maybe_prefix(prefix, "mlp")
        )
        # Weight holders only (`ops` reads their weights): `forward` takes
        # `next_norm_weight` so each layer fuses the next layer's `input_layernorm`.
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        def make_conv(name: str) -> DFlashGroupedConv:
            return DFlashGroupedConv(
                config.hidden_size,
                int(draft_config["conv_kernel_size"]),
                int(draft_config["conv_group_size"]),
                # Query tokens per request: the anchor plus the mask tokens.
                1 + spec_config.num_speculative_tokens,
                params_dtype,
                prefix=maybe_prefix(prefix, name),
            )

        self.attention_conv = make_conv("attention_conv")
        self.mlp_conv = make_conv("mlp_conv")

    def _finish(
        self,
        conv: DFlashGroupedConv,
        x: torch.Tensor,
        coefficients: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return conv_residual_norm(
            x,
            coefficients,
            conv.base_kernel[1],
            residual,
            norm_weight,
            self.rms_norm_eps,
            conv.block_size,
            conv.group_size,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        next_norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states, residual = self._finish(
            self.attention_conv,
            self.self_attn(positions, x),
            coefficients,
            residual,
            self.post_attention_layernorm.weight,
        )
        x, coefficients = self.mlp_conv.prepare(hidden_states)
        return self._finish(
            self.mlp_conv, self.mlp(x), coefficients, residual, next_norm_weight
        )
