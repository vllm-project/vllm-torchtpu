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
"""Kimi Delta Attention (KDA) on the fused conv1d + GDN v3 Pallas kernel."""

from __future__ import annotations

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_torchtpu.layers.adapter.custom_ops.kda_attention_op import (
    build_kda_ops,
    fold_kda_conv_weights,
    get_kda_metadata,
    kda_state_shape,
    run_kda_attention,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata


def kda_state_dtype(vllm_config: VllmConfig) -> tuple[torch.dtype, torch.dtype]:
    """Storage dtypes for one KDA layer's conv and recurrent state.

    The conv cache is fp32 regardless of ``mamba_cache_dtype``: v3's conv1d
    needs fp32 compact layout, so anything narrower makes ``fused_conv1d_gdn``
    widen the whole slot pool once per layer per step. Past about a thousand
    slots that costs more than the fused kernel saves.
    ``VllmGatedDeltaNetAttention.get_state_dtype`` declares fp32 for the same
    reason.

    Raises:
        NotImplementedError: ``mamba_ssm_cache_dtype`` is neither ``auto``
            nor ``float32``; the KDA kernels keep the recurrent state in
            fp32 only.
    """
    ssm_cache_dtype = vllm_config.cache_config.mamba_ssm_cache_dtype
    if ssm_cache_dtype not in ("auto", "float32"):
        raise NotImplementedError(
            f"KDA keeps its recurrent state in float32; got "
            f"mamba_ssm_cache_dtype={ssm_cache_dtype!r}. Use 'auto' or 'float32'."
        )
    _, recurrent_dtype = MambaStateDtypeCalculator.kda_state_dtype(
        vllm_config.model_config.dtype,
        vllm_config.cache_config.mamba_cache_dtype,
        ssm_cache_dtype,
    )
    return torch.float32, recurrent_dtype


def load_a_log(parameter: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Load either the old ``[1, 1, H, 1]`` or current ``[H]`` layout."""

    if loaded_weight.ndim == 4:
        loaded_weight = loaded_weight.flatten()
    rank = get_tensor_model_parallel_rank()
    shard_size = parameter.shape[0]
    loaded_weight = loaded_weight.narrow(0, rank * shard_size, shard_size)
    default_weight_loader(parameter, loaded_weight)


class CausalDepthwiseConv1d(nn.Module):
    """Checkpoint-compatible depthwise-convolution weight container."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if channels % tp_size:
            raise ValueError("Convolution channels must be divisible by TP size")
        self.channels = channels // tp_size
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(self.channels, 1, kernel_size))
        set_weight_attrs(self.weight, {"weight_loader": self.weight_loader})

    def weight_loader(
        self,
        parameter: nn.Parameter,
        loaded_weight: torch.Tensor,
    ) -> None:
        if loaded_weight.ndim == 2:
            loaded_weight = loaded_weight.unsqueeze(1)
        rank = get_tensor_model_parallel_rank()
        loaded_weight = loaded_weight.chunk(
            get_tensor_model_parallel_world_size(), dim=0
        )[rank]
        parameter.data.copy_(loaded_weight)


class KdaAttention(nn.Module, MambaBase):
    """KDA registered with vLLM and executed by TPU Pallas custom ops.

    Checkpoint q/k/v/b projections load into ``fused_qkvb_proj`` (shards 0-3)
    and the low-rank decay and output-gate down-projections into
    ``fused_fa_ga_proj`` (shards 0-1). With ``use_full_rank_gate`` the decay
    down-projection is ``f_a_proj`` and the output gate is one full-rank
    ``g_proj`` instead.

    Args:
        num_heads: KDA heads across all TP ranks.
        head_k_dim: Query and key head size; also the decay gate's width.
        head_v_dim: Value head size; also the output gate's width.
        gate_rank: Width of the low-rank decay and output-gate projections.
        norm_eps: Epsilon of the gated output RMSNorm.
        gate_bias: Whether the output-gate projection has a bias.
        use_full_rank_gate: Project the output gate straight from the hidden
            state (``g_proj``) instead of through ``gate_rank``.
        gate_lower_bound: Floor of the per-token log-decay, or ``None`` for
            the unbounded gate.
        beta_scale: Beta is ``beta_scale * sigmoid(b)``.
    """

    supports_dcp = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        *,
        hidden_size: int,
        num_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        gate_rank: int,
        norm_eps: float,
        gate_bias: bool = False,
        use_full_rank_gate: bool = False,
        gate_lower_bound: float | None = None,
        beta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.vllm_config = vllm_config
        self.tp_size = get_tensor_model_parallel_world_size()
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.total_heads = num_heads
        if self.total_heads % self.tp_size:
            raise ValueError("KDA num_heads must be divisible by TP size")
        self.num_heads = self.total_heads // self.tp_size
        key_size = self.total_heads * head_k_dim
        value_size = self.total_heads * head_v_dim
        self.local_key_size = self.num_heads * head_k_dim
        self.local_value_size = self.num_heads * head_v_dim
        self.conv_size = conv_kernel_size
        self.num_spec_tokens = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config is not None
            else 0
        )
        self.gate_rank = gate_rank
        self.gate_lower_bound = gate_lower_bound
        self.use_full_rank_gate = use_full_rank_gate
        quant_config = vllm_config.quant_config

        self.fused_qkvb_proj = MergedColumnParallelLinear(
            hidden_size,
            [key_size, key_size, value_size, self.total_heads],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkvb_proj",
        )
        if use_full_rank_gate:
            self.fused_fa_ga_proj = None
            self.f_a_proj = ReplicatedLinear(
                hidden_size,
                gate_rank,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.f_a_proj",
            )
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                value_size,
                bias=gate_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
        else:
            self.fused_fa_ga_proj = MergedColumnParallelLinear(
                hidden_size,
                [gate_rank, gate_rank],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_fa_ga_proj",
                disable_tp=True,
            )
            self.f_a_proj = None
            self.g_proj = None
        self.q_conv1d = CausalDepthwiseConv1d(key_size, conv_kernel_size)
        self.k_conv1d = CausalDepthwiseConv1d(key_size, conv_kernel_size)
        self.v_conv1d = CausalDepthwiseConv1d(value_size, conv_kernel_size)
        # Both convolution consumers take one fused weight whose channels are
        # q | k | v; `process_weights_after_loading` folds the checkpoint's
        # three tensors into it at load time. Non-persistent: it is derived
        # from q/k/v_conv1d.weight, not a checkpoint entry of its own, and
        # must not appear in a state dict.
        self.register_buffer(
            "conv_weight_fused",
            torch.empty(self._conv_weight_shape()),
            persistent=False,
        )
        self.f_b_proj = ColumnParallelLinear(
            gate_rank,
            key_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        if use_full_rank_gate:
            self.g_b_proj = None
        else:
            self.g_b_proj = ColumnParallelLinear(
                gate_rank,
                value_size,
                bias=gate_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.g_b_proj",
            )

        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_key_size, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": load_a_log})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        self.o_norm = RMSNorm(head_v_dim, norm_eps)
        self.o_proj = RowParallelLinear(
            value_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            reduce_results=False,
        )
        self.kv_cache = None
        self.dispatched_kda_op, self.pooled_kda_op = build_kda_ops(
            prefix,
            lower_bound=gate_lower_bound,
            eps=norm_eps,
            vllm_config=vllm_config,
            num_spec_tokens=self.num_spec_tokens,
            beta_scale=beta_scale,
        )

        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        context[prefix] = self

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.LINEAR

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        return kda_state_dtype(self.vllm_config)

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return kda_state_shape(
            num_heads=self.num_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_kernel_size=self.conv_size,
        )

    def _conv_weight_shape(self) -> tuple[int, ...]:
        # Equal head sizes keep the [kernel_size, 3, heads, head_dim] layout
        # whose head axis the AOT exporter shards (export/weight_mapper.py).
        if self.head_k_dim == self.head_v_dim:
            return (self.conv_size, 3, self.num_heads, self.head_k_dim)
        return (self.conv_size, self.local_key_size * 2 + self.local_value_size)

    def _metadata(self) -> AttentionMetadata | None:
        return get_kda_metadata(self.prefix)

    def process_weights_after_loading(self) -> None:
        self.conv_weight_fused = fold_kda_conv_weights(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight),
            self._conv_weight_shape(),
        )

    def _project_inputs(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the op's ``(mixed_qkv, raw_gate, beta, output_gate)``."""
        projected, _ = self.fused_qkvb_proj(hidden_states)
        query, key, value, beta = projected.split(
            [self.local_key_size, self.local_key_size, self.local_value_size]
            + [self.num_heads],
            dim=-1,
        )
        mixed_qkv = torch.cat((query, key, value), dim=-1)
        if self.use_full_rank_gate:
            assert self.f_a_proj is not None
            f_a, _ = self.f_a_proj(hidden_states)
            assert self.g_proj is not None
            output_gate, _ = self.g_proj(hidden_states)
            raw_gate, _ = self.f_b_proj(f_a)
        else:
            assert self.fused_fa_ga_proj is not None
            gate_inputs, _ = self.fused_fa_ga_proj(hidden_states)
            f_a, gate_input = gate_inputs.split(
                [self.gate_rank, self.gate_rank], dim=-1
            )
            raw_gate, _ = self.f_b_proj(f_a)
            assert self.g_b_proj is not None
            output_gate, _ = self.g_b_proj(gate_input)
        return mixed_qkv, raw_gate, beta, output_gate

    def _core_attention(
        self,
        mixed_qkv: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
    ) -> torch.Tensor:
        return run_kda_attention(
            mixed_qkv,
            raw_gate,
            beta,
            output_gate,
            self.kv_cache,
            self._metadata(),
            dispatched_op=self.dispatched_kda_op,
            pooled_op=self.pooled_kda_op,
            conv_weight=self.conv_weight_fused,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            norm_weight=self.o_norm.weight,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del positions
        output = self._core_attention(*self._project_inputs(hidden_states))
        output, _ = self.o_proj(output)
        return get_tp_group().all_reduce(output)
