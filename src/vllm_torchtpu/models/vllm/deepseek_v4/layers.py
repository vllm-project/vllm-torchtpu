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
"""DeepSeek-V4 feed-forward and Manifold-Harmonized Coupling helpers."""

from __future__ import annotations

import jax
import torch
import torch.nn as nn
from torch_tpu._internal import pallas
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig


# Pure PyTorch head projection for MHC manifold collapse;
# upstream vLLM only provides Triton/TileLang GPU kernels for hc_head.
def mhc_collapse_head(
    hidden_states: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Collapse multi-stream residual manifold into a single vector before LM head."""
    residual_flat = hidden_states.flatten(-2).float()
    residual_norm = residual_flat * torch.rsqrt(
        residual_flat.square().mean(dim=-1, keepdim=True) + rms_norm_eps
    )
    pre_mix = torch.nn.functional.linear(residual_norm, hc_fn)
    pre_mix = torch.sigmoid(pre_mix * hc_scale + hc_base) + hc_eps
    return torch.sum(pre_mix.unsqueeze(-1) * hidden_states.float(), dim=-2).to(
        hidden_states.dtype
    )


def _isolate_jax(x: jax.Array) -> jax.Array:
    return jax.lax.optimization_barrier(x)


# Registered at import, not lazily: it is called inside the traced forward,
# where Dynamo cannot follow the op's construction.
_isolate = pallas.jax_op("pallas::deepseek_v4_isolate", _isolate_jax)
_isolate.register_fake(lambda x: torch.empty_like(x))


class DeepseekV4MLP(nn.Module):
    """DeepSeek-V4 feed-forward layer for dense/shared expert projections."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        swiglu_limit: float | None = None,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
            # forward() may take the one-op form; dynamo cannot build its op.
            from vllm_torchtpu.layers.adapter.linear_common import (
                get_fp8_swiglu_mlp_op,
            )

            get_fp8_swiglu_mlp_op(float(swiglu_limit))
        else:
            self.act_fn = SiluAndMul()
        # A shared expert (the MoE builds it with reduce_results=False) feeds
        # only the add of the routed output. Left fusible, XLA folds that add
        # into the down projection, which then waits for the routed experts;
        # isolated, the projection is free to run while the MoE layer waits
        # on its routing all-gather.
        self.isolate_output = not reduce_results
        # The one-kernel form split with the chip-mate (``pair_chip_mate``).
        self._pairs_op = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pairs_op is not None:
            w13, s13, w2, s2, _ = self.fused_operands()
            out = self._pairs_op(
                x.reshape(-1, x.shape[-1]), w13, s13, w2, s2, self._pair_rank
            )
            x = out.reshape(*x.shape[:-1], w2.shape[1])
        elif self._fused_form_mismatch() is None:
            # One op computes all three modules (bitwise); it runs as a single
            # kernel at the token counts the kernel is tuned for.
            from vllm_torchtpu.layers.adapter.linear_common import fp8_swiglu_mlp

            # Outside the tuned token counts the op runs the unfused ops,
            # whose down projection the routed add could fold into again.
            x = fp8_swiglu_mlp(x, *self.fused_operands())
        else:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
            x, _ = self.down_proj(x)
        if self.isolate_output and x.device.type == "tpu":
            x = _isolate(x)
        return x

    def _fused_form_mismatch(self) -> str | None:
        """Why the one-kernel form of this MLP would not compute what the three
        modules do, or None when it would."""
        from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

        act = self.act_fn
        for layer in (self.gate_up_proj, self.down_proj):
            scale = getattr(layer, "weight_scale", None)
            if not (
                getattr(layer, WEIGHT_FLIPPED_ATTR, False)
                and layer.weight.dtype == torch.float8_e4m3fn
                and scale is not None
                and scale.dtype == torch.float32
                and scale.shape == (layer.weight.shape[1],)
                and getattr(layer, "bias", None) is None
                and getattr(layer, "tp_size", 1) == 1
            ):
                return (
                    "the fused shared expert needs unsharded, bias-free, "
                    "per-channel FP8 projections in (k, n) layout"
                )
        if not (
            isinstance(act, SiluAndMulWithClamp)
            and act.alpha == 1.0
            and act.beta == 0.0
        ):
            return (
                "the fused shared expert needs SiluAndMulWithClamp with alpha 1 "
                "and beta 0"
            )
        return None

    def pair_chip_mate(
        self, mesh, chip_pairs: tuple[tuple[int, int], ...], rank: int
    ) -> None:
        """Split decode-sized steps of the one-kernel form with the chip-mate
        (``linear_common.fp8_swiglu_mlp_pairs_op``): ``rank`` is this rank's
        index in the 1-D ``mesh``, whose ranks must all run this layer at the
        same token count. Call once the weights are processed."""
        from vllm_torchtpu.layers.adapter.linear_common import fp8_swiglu_mlp_pairs_op

        w13, *_, limit = self.fused_operands()
        self._pairs_op = fp8_swiglu_mlp_pairs_op(float(limit), mesh, chip_pairs)
        self.register_buffer(
            "_pair_rank",
            torch.tensor([[rank]], dtype=torch.int32, device=w13.device),
            persistent=False,
        )

    def fused_operands(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """(w13, s13, w2, s2, swiglu limit) for the one-kernel form of this MLP
        (`kernels/quantized_matmul/shared_expert.py`); raises where that form
        would not compute what the three modules do."""
        mismatch = self._fused_form_mismatch()
        if mismatch is not None:
            raise NotImplementedError(mismatch)
        act = self.act_fn
        return (
            self.gate_up_proj.weight,
            self.gate_up_proj.weight_scale,
            self.down_proj.weight,
            self.down_proj.weight_scale,
            act.swiglu_limit,
        )
