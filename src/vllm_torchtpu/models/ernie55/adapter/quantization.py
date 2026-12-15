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
"""ERNIE 5.5's TPU quant config: DeepSeek-V4's checkpoint format (block-FP8
linears, MXFP4 routed experts) served at the checkpoint's own blocks.

The model was trained quantization-aware at those blocks (MXFP4 experts,
128x128 FP8 linears): requantizing the experts to coarser blocks costs ~3x the
checkpoint's own error, and the linears per channel exceed it in max-abs
(float64 parity). The config hook selects `ERNIE55_FP8` for ERNIE 5.5's
checkpoints; the model's patch callback calls `register` and `install` in
every process that builds or loads the model.
"""

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.tpu import pallas
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.fused_moe import get_fused_moe_activation
from vllm_torchtpu.layers.adapter.quantization import fp8, register_tpu_quant_config
from vllm_torchtpu.layers.adapter.quantization.deepseek_v4_fp8 import (
    VllmDeepseekV4Fp8Config,
)
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
    VllmDeepseekV4Mxfp4MoEMethod,
)
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.ernie55.kernels.fp4_kmajor import (
    quantize_to_native_fp4_kmajor_with_scale,
)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)

# The checkpoint's `fp8` + `expert_dtype` format under its own TPU method name:
# the built-in DeepSeek-V4 name keeps requantizing for DeepSeek-V4.
ERNIE55_FP8 = "ernie55_fp8"

# Captured at import, before `install` rebinds the module attribute.
_shared_process_fp8_linear_weights = fp8._process_fp8_linear_weights
_quantize_native_fp4_kmajor_scaled_ops: dict[tuple[int, bool], Callable] = {}


class Ernie55Fp8Config(VllmDeepseekV4Fp8Config):
    """`VllmDeepseekV4Fp8Config` keeping the checkpoint's blocks and scales:
    MXFP4 experts on `Ernie55Mxfp4MoEMethod`, block-FP8 linears on the
    blockwise matmul (`_process_fp8_linear_weights`)."""

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return ERNIE55_FP8  # pyrefly: ignore[bad-return]

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        # Never claims a checkpoint (vLLM probes custom methods first);
        # ERNIE 5.5's config hook selects it explicitly.
        return None

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> vllm_linear.LinearMethodBase | QuantizeMethodBase | None:
        # The parent's MXFP4 branch, at the checkpoint's blocks.
        if (
            isinstance(layer, RoutedExperts)
            and self.expert_dtype == "fp4"
            and self.moe_quant_algo != "NVFP4"
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )
        ):
            return Ernie55Mxfp4MoEMethod(self.get_moe_config(layer))
        return super().get_quant_method(layer, prefix)


def _checkpoint_block_fp8_linear_weights(
    layer: "TpuLinear", weight_block_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The checkpoint's block-FP8 weight as is, with its tile scales spread to
    one per (output channel, K block): the blockwise matmul's exact form.

    None when K does not split into whole blocks (e.g. a TP shard narrower
    than one block); the caller then requantizes.
    """
    weight = layer.weight.data
    if weight.dtype != torch.float8_e4m3fn:
        return None
    block_n, block_k = weight_block_size
    out_dim, in_dim = weight.shape
    if in_dim % block_k:
        return None
    # A merged layer's shards start on whole tiles, so row r reads tile r // n.
    scale = layer.weight_scale_inv.data.to(torch.float32)
    scale = scale.repeat_interleave(block_n, dim=0)[:out_dim]
    assert scale.shape == (out_dim, in_dim // block_k), (
        f"{layer.prefix}: block scales {tuple(layer.weight_scale_inv.shape)} do "
        f"not tile the [{out_dim}, {in_dim}] weight in {weight_block_size} blocks"
    )
    return weight.contiguous(), fp8._format_linear_scale_for_runtime(
        scale, blockwise_kernel=True
    )


def _process_fp8_linear_weights(
    layer: "TpuLinear",
    *,
    block_quant: bool,
    weight_block_size: tuple[int, int] | None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, str, int | None]:
    """The shared conversion; an `Ernie55Fp8Config` block-FP8 weight keeps its
    own values and block scales instead (`_checkpoint_block_fp8_linear_weights`)
    and runs on the blockwise matmul."""
    quant_config = getattr(getattr(layer, "quant_method", None), "quant_config", None)
    if isinstance(quant_config, Ernie55Fp8Config) and block_quant:
        assert weight_block_size is not None
        kept = _checkpoint_block_fp8_linear_weights(layer, weight_block_size)
        if kept is not None:
            return *kept, "float8_e4m3fn", weight_block_size[1]
    return _shared_process_fp8_linear_weights(
        layer,
        block_quant=block_quant,
        weight_block_size=weight_block_size,
        **kwargs,
    )


def _quantize_native_fp4_kmajor_scaled(
    w: torch.Tensor, scale: torch.Tensor, block: int, pack: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """`fused_moe.quantize_native_fp4_kmajor` at fixed per-block scales; one op
    per (block, pack), as there."""
    key = (block, pack)
    op = _quantize_native_fp4_kmajor_scaled_ops.get(key)
    if op is None:
        op = pallas.jax_op(
            f"pallas::nvfp4_quantize_native_kmajor_b{block}"
            f"{'' if pack else '_unpacked'}_scaled",
            functools.partial(
                quantize_to_native_fp4_kmajor_with_scale, block=block, pack=pack
            ),
        )
        _quantize_native_fp4_kmajor_scaled_ops[key] = op
    return op(w, scale)


class Ernie55Mxfp4MoEMethod(VllmDeepseekV4Mxfp4MoEMethod):
    """DeepSeek-V4's MXFP4 experts at the checkpoint's own MXFP4 blocks and
    e8m0 scales (exact, gmm_v2's sub-MXU block path) instead of
    ``REQUANTIZED_BLOCK_SIZE`` blocks.

    The shared ``_dequantize_and_pad`` pads K to ``REQUANTIZED_BLOCK_SIZE``
    multiples (ERNIE 5.5's 2048 needs none); `_checkpoint_kmajor_scales`
    checks they are whole checkpoint blocks.
    """

    # Set by `_dequantize_and_pad` for the `_requantize_native_fp4` that
    # follows it: the latter gets no layer, and the source scales are released
    # right after it.
    _checkpoint_blocks: (
        tuple[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] | None
    ) = None

    def _resolve_tpu_activation(self, layer) -> str:
        # Encodes situ's beta parameters, which gmm_v2 applies; then the
        # parent's clamp for silu.
        activation_str = get_fused_moe_activation(layer.activation, layer.moe_config)
        if activation_str.lower() in ("silu", "silu_and_mul", "swiglu"):
            return "silu_and_mul_with_clamp"
        return activation_str

    def _prebuild_w4a8(
        self,
        layer: RoutedExperts,
        activation: str,
        w13_weight_padded: torch.Tensor,
        w2_weight_padded: torch.Tensor,
        orig_intermediate_size: int,
    ) -> Any | None:
        if (
            envs.USE_MOE_FUSED_EP_KERNEL
            and envs.MOE_FUSED_EP_ENABLE_W4A8
            and layer.moe_config.moe_parallel_config.use_ep
        ):
            logger.info_once(
                "MXFP4 fused EP not engaged: the experts keep the checkpoint's "
                "blocks, and the kernel runs REQUANTIZED_BLOCK_SIZE blocks."
            )
        return None

    def _block_sizes(self, layer: "TpuRoutedExperts") -> tuple[int, int]:
        """The checkpoint's (w13, w2) quantization blocks along K."""
        w13_weight = cast(torch.Tensor, layer.w13_weight)
        w2_weight = cast(torch.Tensor, layer.w2_weight)
        intermediate = w2_weight.shape[2] * 2  # two fp4 per byte
        w13_scale = cast(torch.Tensor, layer.w13_weight_scale)
        w2_scale = cast(torch.Tensor, layer.w2_weight_scale)
        hidden = w13_weight.shape[2] * 2
        if hidden % w13_scale.shape[2] or intermediate % w2_scale.shape[2]:
            raise NotImplementedError(
                f"MXFP4 experts with K = ({hidden}, {intermediate}) not split "
                f"into whole scale blocks ({w13_scale.shape[2]}, "
                f"{w2_scale.shape[2]} per row) cannot keep the checkpoint's "
                "blocks."
            )
        return hidden // w13_scale.shape[2], intermediate // w2_scale.shape[2]

    def _checkpoint_kmajor_scales(
        self, layer: "TpuRoutedExperts", hidden_padded: int, intermediate_padded: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The checkpoint's e8m0 scales as f32 in the K-major, padded layout of
        `_dequantize_and_pad`'s weights: w13 ``[E, H/b, 1, 2I]`` (w1 | w3),
        w2 ``[E, I/b, 1, H]``. Padded blocks get scale 1 (their weights are 0).
        """
        w13_block, w2_block = self._block_sizes(layer)
        if hidden_padded % w13_block or intermediate_padded % w2_block:
            raise NotImplementedError(
                f"MXFP4 expert padding ({hidden_padded}, {intermediate_padded}) "
                f"is not a whole number of the checkpoint's ({w13_block}, "
                f"{w2_block}) blocks."
            )

        def kmajor(scale_u8: torch.Tensor, k_blocks: int, n: int) -> torch.Tensor:
            # [E, N, K/b] e8m0 -> [E, K/b, 1, N] f32, padded with ones.
            scale = e8m0_to_fp32_bits(scale_u8.to("cpu"))
            pad = (0, k_blocks - scale.shape[2], 0, n - scale.shape[1])
            scale = torch.nn.functional.pad(scale, pad, value=1.0)
            return scale.transpose(1, 2).unsqueeze(2).contiguous()

        w13_scale = cast(torch.Tensor, layer.w13_weight_scale).data
        w1_scale, w3_scale = w13_scale.chunk(2, dim=1)
        w13_kmajor = torch.cat(
            [
                kmajor(w1_scale, hidden_padded // w13_block, intermediate_padded),
                kmajor(w3_scale, hidden_padded // w13_block, intermediate_padded),
            ],
            dim=3,
        )
        w2_kmajor = kmajor(
            cast(torch.Tensor, layer.w2_weight_scale).data,
            intermediate_padded // w2_block,
            hidden_padded,
        )
        return w13_kmajor, w2_kmajor

    def _dequantize_and_pad(
        self,
        layer: "TpuRoutedExperts",
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int
    ]:
        padded = super()._dequantize_and_pad(layer)
        w2_weight_padded = padded[1]  # [E, I_padded, H_padded]
        self._checkpoint_blocks = (
            self._block_sizes(layer),
            self._checkpoint_kmajor_scales(
                layer, w2_weight_padded.shape[2], w2_weight_padded.shape[1]
            ),
        )
        return padded

    def _requantize_native_fp4(
        self,
        w13_weight_padded: torch.Tensor,
        w2_weight_padded: torch.Tensor,
        orig_intermediate_size: int,
        device: torch.device,
        pack: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The parent's native FP4 K-major layout, at the checkpoint's blocks
        and scales (`_checkpoint_kmajor_scales`), so it round-trips exactly."""
        assert self._checkpoint_blocks is not None
        block_sizes, (w13_scale, w2_scale) = self._checkpoint_blocks
        self._checkpoint_blocks = None
        w13_weight_processed, w13_weight_scale = _quantize_native_fp4_kmajor_scaled(
            w13_weight_padded.to(device), w13_scale.to(device), block_sizes[0], pack
        )
        w2_weight_processed, w2_weight_scale = _quantize_native_fp4_kmajor_scaled(
            w2_weight_padded.to(device), w2_scale.to(device), block_sizes[1], pack
        )
        logger.info_once(
            "MXFP4 MoE weights stored as native FP4 for the GMM kernel at "
            "blocks (w13, w2) = %s (the checkpoint's own scales).",
            block_sizes,
        )
        return (
            w13_weight_processed,
            w2_weight_processed,
            w13_weight_scale,
            w2_weight_scale,
        )


def register() -> None:
    """Make `ERNIE55_FP8` buildable in this process; idempotent."""
    register_tpu_quant_config(ERNIE55_FP8, Ernie55Fp8Config)


def install() -> None:
    """Serve the shared FP8 linear method's weight conversion (it calls
    ``fp8._process_fp8_linear_weights``) through `_process_fp8_linear_weights`;
    idempotent. Layers of other quant configs take the shared path."""
    fp8._process_fp8_linear_weights = _process_fp8_linear_weights
