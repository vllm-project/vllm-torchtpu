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
"""TPU-accelerated gated-residual hyper-connection layer for Qwen4Exp."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.models.qwen4_exp.common.hyperconnection import GatedResidual

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.adapter.gated_residual import (
    GatedResidualOps,
    load_gated_residual_ops,
)

if TYPE_CHECKING:
    from torch import nn
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig

_STREAM_RANK = 2
_MIN_HIDDEN_MULTIPLE = 128
_MIN_LOW_RANK_MULTIPLE = 16

__all__ = ["TpuGatedResidual", "finalize_gated_residuals"]


def _is_tpu_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "tpu"


def _has_positive_tokens(tensor: torch.Tensor) -> bool:
    tokens = tensor.shape[0]
    return not (isinstance(tokens, int) and tokens < 1)


class TpuGatedResidual(GatedResidual):
    """``GatedResidual`` backed by tokamax Pallas kernels on TPU.

    Preserves the exact checkpoint parameter names and ``state_dict`` of
    upstream ``GatedResidual``. Falls back to the upstream PyTorch path on CPU,
    when the experimental tokamax op is unavailable, or when shapes/dtypes fall
    outside the Pallas kernel contract.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        layer_idx: int | None = None,
        role: str | None = None,
        *,
        use_mix: bool = True,
        use_combine: bool = True,
    ) -> None:
        super().__init__(
            config,
            layer_idx=layer_idx,
            role=role,
            use_mix=use_mix,
            use_combine=use_combine,
        )
        self._use_mix: bool = use_mix
        self._use_combine: bool = use_combine
        self._ops: GatedResidualOps | None = load_gated_residual_ops()
        self._w_norm: torch.Tensor | None
        self._w_up_t: torch.Tensor | None
        self.register_buffer("_w_norm", None, persistent=False)
        self.register_buffer("_w_up_t", None, persistent=False)

    def _config_supported(self) -> bool:
        return (
            self.config.hc_per_branch_norm
            and self.hidden_size % _MIN_HIDDEN_MULTIPLE == 0
            and self.config.hc_lowrank % _MIN_LOW_RANK_MULTIPLE == 0
        )

    def _can_use_mix(self, hyper_input: torch.Tensor) -> bool:
        return (
            self._ops is not None
            and self._config_supported()
            and _is_tpu_tensor(hyper_input)
            and hyper_input.ndim == _STREAM_RANK
            and hyper_input.dtype == torch.bfloat16
            and _has_positive_tokens(hyper_input)
        )

    def _can_use_combine(
        self,
        block_output: torch.Tensor,
        hyper_input: torch.Tensor,
        inject_weight: torch.Tensor,
    ) -> bool:
        return (
            self._ops is not None
            and self.hidden_size % _MIN_HIDDEN_MULTIPLE == 0
            and _is_tpu_tensor(block_output)
            and block_output.ndim == _STREAM_RANK
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and inject_weight.dtype == torch.float32
            and inject_weight.shape[-1] == self.hc_count
            and _has_positive_tokens(block_output)
        )

    def process_weights_after_loading(self) -> None:
        """Precomputes f32 norm scale and transposed up-projection weights."""
        if not (self._use_mix and self._ops is not None and self._config_supported()):
            return
        with torch.no_grad():
            # Reshape before adding so the `+ 1.0` op allocates a standalone 2D
            # buffer; reshaping after leaves a 1D `f32[hyper_hidden_size]` base
            # buffer and triggers an eager `tt_jit_execute_as_strided` per step.
            w_norm = (
                self.hc_norm.weight.float().reshape(1, self.hyper_hidden_size) + 1.0
            )
            w_up_t = (
                self.input_mix_weight_up.weight.transpose(0, 1)
                .contiguous()
                .to(torch.bfloat16)
            )
            self.register_buffer("_w_norm", w_norm, persistent=False)
            self.register_buffer("_w_up_t", w_up_t, persistent=False)

    def _prepared_mix_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_norm = (
            self._w_norm
            if self._w_norm is not None
            else (self.hc_norm.weight.float() + 1.0).reshape(1, self.hyper_hidden_size)
        )
        w_down = self.input_mix_weight_down.weight.to(torch.bfloat16).contiguous()
        w_up_t = (
            self._w_up_t
            if self._w_up_t is not None
            else self.input_mix_weight_up.weight.transpose(0, 1)
            .contiguous()
            .to(torch.bfloat16)
        )
        return w_norm, w_down, w_up_t

    def mix(
        self, hyper_input: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Runs fused Pallas mix on TPU, returning ``(block_in, residuals)``."""
        if not self._use_mix:
            raise RuntimeError("mix was disabled for this hyper-connection")
        if not self._can_use_mix(hyper_input):
            return super().mix(hyper_input)
        assert self._ops is not None
        assert hyper_input.shape[-1] == self.hyper_hidden_size
        x = hyper_input.contiguous()
        w_norm, w_down, w_up_t = self._prepared_mix_weights()
        eps = float(self.hc_norm.variance_epsilon)
        if self._use_combine:
            w_inject = self.block_inject_weight.weight.to(torch.bfloat16).contiguous()
            block_in, inj = self._ops.mix(
                x, w_norm, w_down, w_up_t, w_inject, self.hc_count, eps
            )
            return block_in, (hyper_input, inj)
        block_in = self._ops.mix_no_inject(
            x, w_norm, w_down, w_up_t, self.hc_count, eps
        )
        return block_in, (hyper_input, hyper_input)

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Runs Pallas combine when ``residuals`` carries fused injection weights."""
        if not self._use_combine:
            raise RuntimeError("combine was disabled for this hyper-connection")
        hyper_input, aux = residuals
        if not self._can_use_combine(block_output, hyper_input, aux):
            return super().combine(block_output, residuals)
        assert self._ops is not None
        return self._ops.combine(
            block_output.contiguous(), hyper_input.contiguous(), aux.contiguous()
        )


def finalize_gated_residuals(root: nn.Module) -> None:
    """Prepares weights on every ``TpuGatedResidual`` under ``root``."""
    count = 0
    for module in root.modules():
        if isinstance(module, TpuGatedResidual):
            module.process_weights_after_loading()
            count += 1
    if count > 0 and load_gated_residual_ops() is not None:
        init_logger(__name__).info_once(
            "Prepared tokamax gated_residual weights for %d HC modules.", count
        )
