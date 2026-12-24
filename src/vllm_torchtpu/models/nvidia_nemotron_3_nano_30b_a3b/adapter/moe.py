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
"""NemotronH's non-gated relu2 experts on the unquantized TPU GMM MoE path.

vLLM builds NemotronH's routed experts with `relu2_no_mul`, whose w13 is the up
projection alone. `patch.py` installs the patches below when that architecture
loads; each one leaves gated MoE, the only kind main runs, on its own path.
"""

import dataclasses
import functools
from typing import TYPE_CHECKING, cast

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.kernels.megablox import gmm_v2
from vllm_torchtpu.kernels.megablox.gmm_v2 import NON_GATED_ACTS
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import prebuild_fused_moe_kernel
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import decode_experts
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)

# Wrappers installed below; finding one in place makes a repeat call a no-op.
_WRAPPERS: set[object] = set()
_ROW_BUCKET_WRAPPERS: set[object] = set()


def patch_fused_moe_non_gated_activation() -> None:
    """Admit the non-gated MoE activations the TPU GMM path runs.

    vLLM's FusedMoEConfig refuses `is_act_and_mul=False` off CUDA, ROCm and
    XPU; the TPU unquantized method runs the activations in gmm_v2's
    `NON_GATED_ACTS`. The quantized TPU MoE methods lay w13 out as gate
    and up halves, so a quantized model stays refused. Apart
    from that check, `__post_init__` reads the gated flag only to arm ROCm
    AITER, which never applies on TPU, so it runs against the gated twin of
    the activation and the activation is put back afterwards.
    """
    from vllm.model_executor.layers.fused_moe.activation import (
        _WITHOUT_MUL,
        MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    if getattr(FusedMoEConfig, "_tpu_non_gated_patch", False):
        return
    gated_twin: dict[MoEActivation, MoEActivation] = {
        no_mul: gated for gated, no_mul in _WITHOUT_MUL.items()
    }
    original = FusedMoEConfig.__post_init__

    def __post_init__(self) -> None:
        activation = self.activation
        if activation.is_gated:
            original(self)
            return
        from vllm.config import get_current_vllm_config_or_none

        if activation.value not in NON_GATED_ACTS:
            raise NotImplementedError(
                f"MoE activation {activation.value!r} is not supported on TPU; "
                f"non-gated activations: {sorted(NON_GATED_ACTS)}"
            )
        vllm_config = get_current_vllm_config_or_none()
        quantization = (
            None
            if vllm_config is None or vllm_config.model_config is None
            else vllm_config.model_config.quantization
        )
        if quantization is not None:
            raise NotImplementedError(
                f"Non-gated MoE activation {activation.value!r} runs only on the "
                f"unquantized TPU MoE path, not with quantization {quantization!r}"
            )
        self.activation = gated_twin[activation]
        try:
            original(self)
        finally:
            self.activation = activation

    FusedMoEConfig.__post_init__ = __post_init__
    FusedMoEConfig._tpu_non_gated_patch = True


def patch_gmm_combine_width() -> None:
    """Allocate moe_gmm's down projection at the EP combine's row width.

    The SparseCore combine (`kernels/ragged_gather_reduce_v2.py`) gathers rows
    padded to whole column partitions of few gather chunks (2688 -> 2816). A down
    projection output allocated that wide needs no pad copy of the whole routed
    buffer; its extra columns are never written, every consumer in `moe_gmm`
    keeps columns apart, and `fused_moe_func` slices the result to hidden. Only
    while that combine is installed (`patch_ragged_gather_reduce_v2`), on a chip
    whose SparseCore it runs on; the up projection (the call with the
    activation) is unchanged. Decode batches that run `moe_gmm` (the served
    decode buckets run the TP decode experts instead) never reach that
    combine and keep the width too: their one-hot combine measured faster at
    a padded width (2816 or 3072) than at 2688. Without
    EP, `moe_gmm` combines with no pad to save, so it reads the wider rows.
    """
    from vllm_torchtpu.layers.core import fused_moe_gmm
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
        ragged_gather_reduce_v2 as rgr_v2,
    )

    original = fused_moe_gmm.gmm_wrapper
    if original in _WRAPPERS:
        return

    @functools.wraps(original)
    def gmm_wrapper(lhs, rhs, *args, fuse_act: str | None = None, **kwargs):
        combine = fused_moe_gmm.ragged_gather_reduce
        if fuse_act is None and combine is rgr_v2.ragged_gather_reduce_v2:
            kwargs["padded_out_size_n"] = rgr_v2.unpadded_input_width(
                rhs.shape[-1], lhs.shape[0], lhs.dtype
            )
        return original(lhs, rhs, *args, fuse_act=fuse_act, **kwargs)

    _WRAPPERS.add(gmm_wrapper)
    fused_moe_gmm.gmm_wrapper = gmm_wrapper


def routed_gmm_tiling(*args, **kwargs) -> gmm_v2.TileSizes:
    """gmm_v2's tiling with one more row bucket between the top two.

    An EP rank's experts get ~384 routed rows each in an 8192-token step
    (8192 x top-6 / 128 experts), just past the 3 x 128-row bucket, so most m
    tiles of the mixed step paid for 512 rows. A fifth matmul variant at 448 rows
    takes those groups; a sixth made every call ~13 us slower (code size).
    """
    tiles = gmm_v2.calculate_tiling(*args, **kwargs)
    base = tiles.bucket_base
    # 3.5 x base must stay a whole number of bf16 sublane tiles (16 rows).
    if tiles.tile_m != 4 * base or base % 32:
        return tiles
    return dataclasses.replace(
        tiles, bucket_rows=(base, 2 * base, 3 * base, 3 * base + base // 2, 4 * base)
    )


def patch_gmm_row_buckets() -> None:
    """Tile the routed-expert GEMMs with `routed_gmm_tiling`."""
    from vllm_torchtpu.layers.core import fused_moe_gmm

    original = fused_moe_gmm.gmm_wrapper
    # The combine-width wrapper may sit on top: look down the whole chain.
    fn = original
    while fn is not None:
        if fn in _ROW_BUCKET_WRAPPERS:
            return
        fn = getattr(fn, "__wrapped__", None)

    @functools.wraps(original)
    def gmm_wrapper(*args, **kwargs):
        kwargs.setdefault("tile_info", routed_gmm_tiling)
        return original(*args, **kwargs)

    _ROW_BUCKET_WRAPPERS.add(gmm_wrapper)
    _WRAPPERS.add(gmm_wrapper)
    fused_moe_gmm.gmm_wrapper = gmm_wrapper


def patch_ragged_gather_reduce_v2() -> None:
    """Run the EP combine on this directory's ragged_gather_reduce_v2 copy.

    Only when the process selected v2 (the default); v1 and v3 stay as chosen.
    """
    from vllm_torchtpu.layers.core import fused_moe_gmm
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.kernels import (
        ragged_gather_reduce_v2 as rgr_v2,
    )

    if fused_moe_gmm.ragged_gather_reduce is fused_moe_gmm.ragged_gather_reduce_v2:
        fused_moe_gmm.ragged_gather_reduce = rgr_v2.ragged_gather_reduce_v2


def patch_unquantized_non_gated_w13() -> None:
    """Pad a non-gated w13 as one half in the unquantized MoE method."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
    )

    original = VllmUnquantizedFusedMoEMethod.process_weights_after_loading
    if original in _WRAPPERS:
        return

    @functools.wraps(original)
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.moe.is_act_and_mul:
            original(self, layer)
            return
        _process_weights_after_loading(self, layer)

    _WRAPPERS.add(process_weights_after_loading)
    VllmUnquantizedFusedMoEMethod.process_weights_after_loading = (
        process_weights_after_loading
    )


def patch_decode_tp_experts_forward() -> None:
    """Serve a layer that holds a decode copy (`decode_experts.attach`) with
    `decode_experts.fused_moe`; other layers keep the stock forward."""
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
    )

    original = VllmUnquantizedFusedMoEMethod._forward_monolithic_tpu
    if original in _WRAPPERS:
        return

    @functools.wraps(original)
    def _forward_monolithic_tpu(self, layer, x, router_logits, input_ids=None):
        if getattr(layer, decode_experts.OP_ATTR, None) is None:
            return original(self, layer, x, router_logits, input_ids)
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )
        return decode_experts.fused_moe(layer, x, topk_weights, topk_ids)

    _WRAPPERS.add(_forward_monolithic_tpu)
    VllmUnquantizedFusedMoEMethod._forward_monolithic_tpu = _forward_monolithic_tpu


# Copied from VllmUnquantizedFusedMoEMethod.process_weights_after_loading
# (layers/adapter/quantization/unquantized.py at 498a0df735); changes: a
# non-gated w13 is padded as one half, and the layer gets its decode copy.
def _process_weights_after_loading(self, layer: torch.nn.Module) -> None:
    assert isinstance(layer, RoutedExperts)
    layer = cast("TpuRoutedExperts", layer)
    if (
        getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        and getattr(layer.w13_weight, WEIGHT_FLIPPED_ATTR, False)
        and getattr(layer.w2_weight, WEIGHT_FLIPPED_ATTR, False)
    ):
        return  # already flipped; reload paths replace Parameter objects

    # Pre-compute activation string: layer.activation is a MoEActivation
    # enum in v0.17.1 but the Pallas kernel expects a plain string.
    # Resolve here, outside torch.compile.
    activation_str = self._set_tpu_activation(layer)

    w13_weight = layer.w13_weight.data
    w2_weight = layer.w2_weight.data

    w13_interleave = activation_str == "swigluoai"
    if w13_interleave:
        w1_weight = w13_weight[:, ::2, :]
        w3_weight = w13_weight[:, 1::2, :]
        w13_weight = torch.cat([w1_weight, w3_weight], dim=1)

    w13_weight = w13_weight.transpose(1, 2).contiguous()
    w2_weight = w2_weight.transpose(1, 2).contiguous()

    # Pad each w13 half (gate, up) to a multiple of 128 so the fused GMM
    # kernel's sub-view of the up half lands on a tile boundary. A
    # non-gated w13 is the up projection alone: pad it as one half.
    num_halves = 2 if self.moe.is_act_and_mul else 1
    half = w13_weight.shape[-1] // num_halves
    aligned_half = (half + 127) // 128 * 128
    if aligned_half != half:
        pad = w13_weight.new_zeros((*w13_weight.shape[:-1], aligned_half - half))
        halves = w13_weight.split(half, dim=-1)
        w13_weight = torch.cat(
            [part for h in halves for part in (h, pad)], dim=-1
        ).contiguous()
        pad2 = w2_weight.new_zeros(
            (w2_weight.shape[0], aligned_half - half, w2_weight.shape[2])
        )
        w2_weight = torch.cat([w2_weight, pad2], dim=1).contiguous()

    layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
    setattr(layer.w13_weight, WEIGHT_FLIPPED_ATTR, True)
    setattr(layer.w2_weight, WEIGHT_FLIPPED_ATTR, True)
    setattr(layer, WEIGHT_FLIPPED_ATTR, True)

    if self.moe.has_bias:
        assert layer.w13_bias is not None and layer.w2_bias is not None
        w13_bias = layer.w13_bias.data
        w2_bias = layer.w2_bias.data

        if w13_interleave:
            w1_bias = w13_bias[:, ::2]
            w3_bias = w13_bias[:, 1::2]
            w13_bias = torch.cat([w1_bias, w3_bias], dim=1)

        if aligned_half != half:
            bpad = w13_bias.new_zeros((*w13_bias.shape[:-1], aligned_half - half))
            w13_bias = torch.cat(
                [part for h in w13_bias.split(half, dim=-1) for part in (h, bpad)],
                dim=-1,
            ).contiguous()

        layer.w13_bias = torch.nn.Parameter(
            w13_bias.unsqueeze(1).to(torch.float32),
            requires_grad=False,
        )
        layer.w2_bias = torch.nn.Parameter(
            w2_bias.unsqueeze(1).to(torch.float32),
            requires_grad=False,
        )

    if layer.w13_weight.device.type == "tpu":
        to_sync = [layer.w13_weight, layer.w2_weight]
        if self.moe.has_bias:
            assert layer.w13_bias is not None and layer.w2_bias is not None
            to_sync.append(layer.w13_bias)
            to_sync.append(layer.w2_bias)
        synchronize_tensors(to_sync)

    logger.info_once(
        "Unquantized weights transposed for GMM kernel: "
        f"w13={list(layer.w13_weight.shape)}, "
        f"w2={list(layer.w2_weight.shape)}"
    )
    if layer.moe_config.moe_parallel_config.use_ep:
        moe_routing.validate_linear_ep_placement(layer)
    moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
    decode_experts.attach(
        layer,
        half,
        activation=activation_str,
        skip_padded_tokens=self._skip_padded_tokens,
        topk_weights_float32=self._tpu_topk_weights_float32,
    )
    prebuild_fused_moe_kernel(
        topk_weights_float32=self._tpu_topk_weights_float32,
        topk=layer.moe_config.experts_per_token,
        activation=activation_str,
        use_ep=layer.moe_config.moe_parallel_config.use_ep,
        skip_padded_tokens=self._skip_padded_tokens,
        # Skipping filters by the valid-row count, passed as row_info.
        has_row_info=self._skip_padded_tokens,
    )
