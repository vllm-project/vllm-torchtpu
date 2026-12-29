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
"""Bailing KDA using the shared fused conv1d/GDN TPU implementation."""

from typing import cast

import torch
from transformers import PretrainedConfig
from vllm.config import CacheConfig, ModelConfig, get_current_vllm_config
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention

from vllm_torchtpu.layers.adapter.custom_ops.kda_attention_op import (
    build_kda_ops,
    fold_kda_conv_weights,
    get_kda_metadata,
    kda_state_shape,
    run_kda_attention,
)


@BailingMoeV3KimiDeltaAttention.register_oot
class TpuBailingKimiDeltaAttention(BailingMoeV3KimiDeltaAttention):
    """Preserve upstream projections and loading; replace the attention core."""

    tpu_conv_weight_fused: torch.Tensor

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        layer_id: int = 0,
        prefix: str = "attention",
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        num_speculative_tokens: int = 0,
    ) -> None:
        super().__init__(
            config,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            model_config=model_config,
            cache_config=cache_config,
            num_speculative_tokens=num_speculative_tokens,
        )
        self.kv_cache = ()
        self.register_buffer(
            "tpu_conv_weight_fused",
            torch.empty(0, dtype=torch.float32),
            persistent=False,
        )
        self._tpu_kda_op, self._tpu_pooled_kda_op = build_kda_ops(
            self.prefix,
            lower_bound=self.lower_bound if self.safe_gate else None,
            eps=config.rms_norm_eps,
            vllm_config=get_current_vllm_config(),
            num_spec_tokens=self.num_speculative_tokens,
        )

    # The TPU kernel uses a rank-three conv slot; upstream annotates its CUDA layout.
    # pyrefly: ignore[bad-override]
    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return kda_state_shape(
            num_heads=self.local_num_heads,
            head_k_dim=self.head_dim,
            head_v_dim=self.head_dim,
            conv_kernel_size=self.conv_size,
        )

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        # The fused kernel reads conv taps in fp32 even for bf16 activations.
        return torch.float32, super().get_state_dtype()[1]

    def process_weights_after_loading(self) -> None:
        self.tpu_conv_weight_fused = fold_kda_conv_weights(
            (
                cast(torch.Tensor, self.q_conv1d.weight),
                cast(torch.Tensor, self.k_conv1d.weight),
                cast(torch.Tensor, self.v_conv1d.weight),
            ),
            (self.conv_size, 3, self.local_num_heads, self.head_dim),
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, output: torch.Tensor
    ) -> None:
        del positions
        if self.separate_b_proj:
            assert self.qkv_proj is not None and self.b_proj is not None
            mixed_qkv = self.qkv_proj(hidden_states)[0]
            beta = self.b_proj(hidden_states)[0]
        else:
            assert self.qkvb_proj is not None
            mixed_qkv, beta = self.qkvb_proj(hidden_states)[0].split(
                [3 * self.projection_size_per_partition, self.local_num_heads],
                dim=-1,
            )
        raw_gate = self.f_proj(hidden_states)[0]
        output_gate = self.g_proj(hidden_states)[0]
        core = run_kda_attention(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            self.kv_cache,
            get_kda_metadata(self.prefix),
            dispatched_op=self._tpu_kda_op,
            pooled_op=self._tpu_pooled_kda_op,
            conv_weight=self.tpu_conv_weight_fused,
            a_log=self.A_log.reshape(-1),
            dt_bias=self.dt_bias,
            norm_weight=self.o_norm.weight,
        )
        output[:] = self.o_proj(core)[0]
