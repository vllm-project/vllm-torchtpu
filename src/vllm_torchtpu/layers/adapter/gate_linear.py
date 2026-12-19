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
"""fp32-accurate MoE gates on TPU.

Upstream ``GateLinear`` has no TPU tier for an fp32 router weight and falls
back to ``F.linear``, which TorchTPU runs as one bf16 pass, so the router
effectively uses ``bf16(W)`` and flips some top-k picks. ``TpuGateLinear``
adds upstream's ROCm bf16x3 design: the weight is split once after loading
into three bf16 terms that sum back to it exactly.

A bf16 router weight with fp32 logits falls back the same way, to a bf16
``F.linear`` whose bf16 output is then cast to fp32. With
``--additional-config '{"tpu_moe_router_fp32_accum": true}'``,
``TpuGateLinear`` runs it with fp32 operands instead, which accumulates in
fp32 as upstream's cuBLAS tier does on CUDA.
"""

from typing import cast

import torch
from torch.nn import Parameter
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_rocm import (
    split_bf16x3,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

# The non-persistent buffer upstream GateLinear registers for the split; AOT
# export lays it out as a weight.
BF16X3_WEIGHT_BUFFER = "_bf16x3_weight"


def _bf16x3_router_logits(x: torch.Tensor, weight_split: torch.Tensor) -> torch.Tensor:
    """fp32 ``x @ W.T`` from bf16 ``x`` and ``W``'s ``[3, E, H]`` split.

    bf16 x bf16 products are exact in fp32, so the one-pass matmul loses
    nothing, and the fp32 sum over terms restores fp32 precision. One stacked
    matmul needs no precision context, which would break a fullgraph trace.
    The terms are summed as column slices: XLA rewrites ``unflatten().sum()``
    into a windowed convolution whose expert-minor output layout slows the
    grouped top-k sort after the gate.
    """
    assert x.dtype == weight_split.dtype == torch.bfloat16
    # fp32 operands make F.linear return fp32; TorchTPU still runs one bf16 pass.
    stacked_logits = torch.nn.functional.linear(
        x.float(), weight_split.flatten(0, 1).float()
    )
    hi, mid, lo = stacked_logits.split(weight_split.shape[1], dim=-1)
    return hi + mid + lo


def _fp32_accumulated_router_logits(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """fp32 ``x @ W.T`` from bf16 ``x`` and ``W``.

    bf16 x bf16 products are exact in fp32, so fp32 operands change only the
    accumulation: one bf16 pass with fp32 output, as the bf16x3 tier's.
    """
    assert x.dtype == weight.dtype == torch.bfloat16
    return torch.nn.functional.linear(x.float(), weight.float())


class _TpuGateLinearMethod(UnquantizedLinearMethod):
    """Builds the split after loading, as upstream's ``_GateLinearMethod``."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        gate = cast("TpuGateLinear", layer)
        # Decided here, once out_dtype is final; a reload decides again.
        gate.allow_tpu_bf16x3_router_gemm = False
        gate._bf16x3_weight = None
        # Split before the base hook, which may drop layer.weight on CPU.
        if gate.out_dtype == torch.float32:
            weight = cast(torch.Tensor, gate.weight).detach()
            # On the host: TPU flushes subnormals, so a device split of small
            # weights would not sum back to them exactly.
            host_weight = weight.cpu()
            # A weight that bf16 holds exactly (a bf16 checkpoint in an fp32
            # gate) is already exact in upstream's one pass; its split would
            # add only zero terms.
            if not torch.equal(host_weight, host_weight.bfloat16().float()):
                try:
                    split = split_bf16x3(host_weight)
                except ValueError as exc:
                    logger.warning_once(
                        "Disabling the TPU BF16x3 router GEMM for %s, which "
                        "routes with bf16(W) instead: %s",
                        gate.prefix,
                        exc,
                    )
                else:
                    gate._bf16x3_weight = split.to(weight.device)
                    gate.allow_tpu_bf16x3_router_gemm = True
                    if weight.device.type == "tpu":
                        # Materialize the upload now, so HBM readings taken
                        # before the first forward (KV cache sizing) count it.
                        synchronize_tensors([gate._bf16x3_weight])
        super().process_weights_after_loading(layer)


@GateLinear.register_oot
class TpuGateLinear(GateLinear):
    """``GateLinear`` with fp32-accurate tiers for fp32 router logits.

    An fp32 weight stays fp32 ``[E, H]``; its split is a non-persistent
    ``[3, E, H]`` bf16 buffer. A bf16 weight needs no split.
    """

    allow_tpu_bf16x3_router_gemm: bool
    _bf16x3_weight: torch.Tensor | None
    _tpu_fp32_accumulated_router_gemm_capable: bool
    _warn_fp32_accum_non_plain_method: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.allow_tpu_bf16x3_router_gemm = False
        # Exactly the plain method: a TPU or quantized one may change the
        # weight's layout or dtype. Unlike upstream's tiers, VLLM_BATCH_INVARIANT
        # turns neither TPU tier off: neither picks a kernel by token count.
        plain_method = type(self.quant_method) is UnquantizedLinearMethod
        # out_dtype may still be None here (set_out_dtype), so forward checks it
        # and non-plain-method warnings defer until out_dtype is float32.
        self._tpu_fp32_accumulated_router_gemm_capable = False
        self._warn_fp32_accum_non_plain_method = False
        parity = get_moe_reference_parity(get_current_vllm_config_or_none())
        if (
            parity.router_fp32_accum
            and self.bias is None
            and self.weight.dtype == torch.bfloat16
        ):
            # Full-environment pyrefly types upstream's `bias` as never None
            # (LinearBase registers a None bias), so it narrows this branch to
            # Never.
            if plain_method:
                # pyrefly: ignore[bad-assignment]
                self._tpu_fp32_accumulated_router_gemm_capable = True
            else:
                # pyrefly: ignore[bad-assignment]
                self._warn_fp32_accum_non_plain_method = True
                self._maybe_warn_fp32_accum_non_plain_method()
        if self.bias is not None or self.weight.dtype != torch.float32:
            return
        if plain_method:
            # Safe: UnquantizedLinearMethod holds no per-layer state.
            # pyrefly: ignore[bad-assignment]
            self.quant_method = _TpuGateLinearMethod()
        elif self.out_dtype in (None, torch.float32):
            logger.warning_once(
                "TPU BF16x3 router GEMM is off for fp32 router gates using %s; "
                "they keep upstream GateLinear's precision.",
                type(self.quant_method).__name__,
            )

    def _maybe_warn_fp32_accum_non_plain_method(self) -> None:
        if self._warn_fp32_accum_non_plain_method and self.out_dtype == torch.float32:
            logger.warning_once(
                "TPU fp32-accumulated router GEMM is off for bf16 router "
                "gates using %s; they keep upstream GateLinear's precision.",
                type(self.quant_method).__name__,
            )

    def set_out_dtype(self, out_dtype: torch.dtype) -> None:
        super().set_out_dtype(out_dtype)
        self._maybe_warn_fp32_accum_non_plain_method()

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        # Python-static checks only, so this traces with fullgraph=True. fp32
        # activations keep upstream's path, and its one-pass precision.
        if self.allow_tpu_bf16x3_router_gemm and x.dtype == torch.bfloat16:
            weight_split = cast(torch.Tensor, self._bf16x3_weight)
            return self._return(_bf16x3_router_logits(x, weight_split))
        if (
            self._tpu_fp32_accumulated_router_gemm_capable
            and self.out_dtype == torch.float32
            and x.dtype == torch.bfloat16
        ):
            weight = cast(torch.Tensor, self.weight)
            return self._return(_fp32_accumulated_router_logits(x, weight))
        return super().forward(x)
