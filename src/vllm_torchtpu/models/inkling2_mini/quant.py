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
"""The ``inkling2`` checkpoint format of Inkling2 loop checkpoints on TPU
(``hf_quant_config.json``), registered as ``inkling2_loop``.

Only the routed experts are quantized; every other layer is bf16 (or fp32).
Each layer's experts are NVFP4 or MXFP8, as the format's ``parameter_groups``
declare. Both are stored stacked per layer (``[experts, ...]``) with the w13
rows interleaved (row ``2j`` is gate row ``j``, row ``2j + 1`` up row ``j``):

- NVFP4: ``w13_weight`` u8 ``[E, 2I, H/2]`` (two e2m1 codes per byte, even
  element in the low nibble), ``w13_weight_scale`` e4m3 ``[E, 2I, H/16]``,
  ``w13_weight_amax`` f32 ``[E]`` and ``w13_weight_outer_scale_denominator``
  f32 ``[1]``; value = e2m1 * scale * amax[e] / denominator. Same for ``w2``.
- MXFP8: ``w13_weight`` e4m3 ``[E, 2I, H]`` and ``w13_weight_scale`` ue8m0
  ``[E, 2I, H/32]`` (one power of two per row per 32 values, although the file
  declares a [32, 32] block). Same for ``w2``.

The loaders keep this rank's experts (and intermediate shard), de-interleave
w13 into [gate; up] and hand the tensors to the TPU NVFP4 / FP8 GMM methods.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    fused_moe_gmm_from_scores,
    get_fused_moe_from_scores_op,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8MoEMethodTPU,
    moe_owns_collectives,
)
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    resolve_onehot_permute_threshold,
    ring_onehot_routing_applies,
)
from vllm_torchtpu.layers.core.quantization import e8m0_to_fp32_bits
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.inkling2_mini.config import (
    CHECKPOINT_QUANT_FORMAT,
    INKLING2_LOOP_QUANT_METHOD,
)
from vllm_torchtpu.models.inkling2_mini.hf_config import INKLING2_LOOP_ARCHITECTURE
from vllm_torchtpu.models.inkling2_mini.ops.all_reduce import (
    MAX_ROWS as DECODE_MAX_ROWS,
)
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)

_COMPUTE_DTYPES = ("float32", "bfloat16", "mxfp8", "nvfp4")
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
# Fraction of each EP group's experts that the next group also holds, and
# whether its partner group holds its last one too.
_REPLICATED_FRACTION = contextvars.ContextVar("replicated_fraction", default=0.0)
_PARTNER_REPLICA = contextvars.ContextVar("partner_replica", default=False)


@contextlib.contextmanager
def ring_replicated_experts(fraction: float, partner: bool = False) -> Iterator[None]:
    """Make the MXFP8 expert methods built inside this context manager hold,
    under expert parallelism, a copy of the last ``fraction`` of the previous
    EP group's experts after their own, and place each step's routes over
    both (``kernels/moe_ring_placement.py``). With ``partner``, on an even
    number of groups from 4 (with 2 the next group already holds it), a group
    then also holds a copy of the last expert of the group half the ring away,
    which prefill steps place routes on too."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"replicated fraction {fraction} outside [0, 1]")
    tokens = _REPLICATED_FRACTION.set(fraction), _PARTNER_REPLICA.set(partner)
    try:
        yield
    finally:
        _REPLICATED_FRACTION.reset(tokens[0])
        _PARTNER_REPLICA.reset(tokens[1])


def _ring_replicas(moe_config) -> tuple[int, int, int] | None:
    """``(num_groups, replicas, partner)`` for this layer under the current
    context."""
    fraction = _REPLICATED_FRACTION.get()
    groups = moe_config.ep_size
    if not fraction or not moe_config.moe_parallel_config.use_ep or groups < 2:
        return None
    if moe_config.num_experts != groups * moe_config.num_local_experts:
        raise NotImplementedError(
            "Ring-replicated experts need the experts to split evenly over the "
            f"{groups} EP groups, got {moe_config.num_experts}."
        )
    replicas = int(moe_config.num_local_experts * fraction)
    if not replicas:
        return None
    partner = int(_PARTNER_REPLICA.get() and groups >= 4 and groups % 2 == 0)
    return groups, replicas, partner


def mxfp8_layer_ids(quant_config: dict[str, Any]) -> frozenset[int]:
    """Decoder layers whose experts the format declares MXFP8; the rest of the
    quantized experts are NVFP4."""
    layer_ids = set()
    for group in quant_config["model"]["parameter_groups"]:
        compute = group["compute_dtype"]
        if compute not in _COMPUTE_DTYPES:
            raise ValueError(f"Unsupported Inkling2 compute dtype: {compute!r}")
        if compute == "mxfp8":
            for name in group["tensors"]:
                match = _LAYER_INDEX.search(name)
                if match is None or ".mlp.experts." not in name:
                    raise ValueError(f"Unexpected MXFP8 Inkling2 tensor: {name}")
                layer_ids.add(int(match.group(1)))
    return frozenset(layer_ids)


class TPUInkling2LoopQuantConfig(VllmUnquantizedConfig):
    """bf16 linears (the unquantized TPU methods) with NVFP4 or MXFP8 experts.

    ``from_config`` gets the contents of ``hf_quant_config.json``:
    ``TPUInkling2LoopConfig`` puts them in place of the ModelOpt stub that the
    checkpoint's ``config.json`` declares.
    """

    # The registered name, and the architecture whose checkpoints resolve to it.
    quant_method = INKLING2_LOOP_QUANT_METHOD
    architecture = INKLING2_LOOP_ARCHITECTURE

    def __init__(self, mxfp8_layers: frozenset[int]) -> None:
        super().__init__()
        self.mxfp8_layers = mxfp8_layers

    @classmethod
    # pyrefly: ignore[bad-override]
    def get_name(cls) -> str:
        return cls.quant_method

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> TPUInkling2LoopQuantConfig:
        if (
            config.get("quant_method") != CHECKPOINT_QUANT_FORMAT
            or "model" not in config
        ):
            raise ValueError(
                f"The {cls.quant_method} quant config needs the checkpoint's "
                "hf_quant_config.json (quant_method 'inkling2'), got "
                f"{ {k: v for k, v in config.items() if k != 'model'} }; "
                "the model's config hook loads it when vLLM builds the config."
            )
        return cls(mxfp8_layer_ids(config))

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config=None
    ) -> str | None:
        # The checkpoint's config.json declares a stub (ModelOpt NVFP4, or fp8
        # for MXFP8 checkpoints); its per-tensor precisions are in
        # hf_quant_config.json.
        architectures = getattr(hf_config, "architectures", None) or []
        if cls.architecture in architectures:
            return cls.quant_method
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, RoutedExperts):
            return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
        match = _LAYER_INDEX.search(prefix)
        if match is None:
            raise ValueError(f"Inkling2 experts outside a decoder layer: {prefix}")
        moe_config = self.get_moe_config(layer)
        if int(match.group(1)) in self.mxfp8_layers:
            return Inkling2Mxfp8MoEMethod(moe_config)
        return Inkling2Nvfp4MoEMethod(moe_config)


class _StackedExpertLoader:
    """Loads one rank's part of a stacked ``[E, ...]`` checkpoint tensor.

    Keeps the rank's experts (expert parallelism, linear placement) and its
    intermediate shard (MoE tensor parallelism); ``elems_per_col`` is how many
    intermediate elements one stored column holds along the contracting
    dimension of w2 (2 for packed fp4, a block for a scale).
    """

    def __init__(
        self, layer: RoutedExperts, replicas: int = 0, partner: int = 0
    ) -> None:
        moe = layer.moe_config
        parallel = moe.moe_parallel_config
        self.num_experts = moe.num_local_experts
        self.expert_start = moe_routing.get_experts_start(layer) or 0
        self.intermediate = moe.intermediate_size_per_partition
        self.tp_rank = parallel.tp_rank
        self.tp_size = parallel.tp_size
        # The previous group's last `replicas` experts (ring order) follow,
        # then the partner group's last expert.
        self.replicas, self.partner = replicas, partner
        total = layer.global_num_experts
        previous = (self.expert_start - self.num_experts) % total
        self.replica_start = previous + self.num_experts - replicas
        partner_start = (self.expert_start + total // 2) % total
        self.partner_last = partner_start + self.num_experts - 1

    def _experts(self, loaded: torch.Tensor) -> torch.Tensor:
        own = loaded.narrow(0, self.expert_start, self.num_experts)
        if not self.replicas:
            return own
        parts = [own, loaded.narrow(0, self.replica_start, self.replicas)]
        if self.partner:
            parts.append(loaded.narrow(0, self.partner_last, 1))
        return torch.cat(parts)

    def w13(self, param: torch.nn.Parameter, loaded: torch.Tensor) -> None:
        """Interleaved rows -> this rank's [gate; up] rows."""
        experts = self._experts(loaded)
        gate, up = experts[:, 0::2], experts[:, 1::2]
        start = self.tp_rank * self.intermediate
        param.data.copy_(
            torch.cat(
                [
                    gate.narrow(1, start, self.intermediate),
                    up.narrow(1, start, self.intermediate),
                ],
                dim=1,
            )
        )

    def w2(
        self, elems_per_col: int
    ) -> Callable[[torch.nn.Parameter, torch.Tensor], None]:
        cols = self.intermediate // elems_per_col

        def load(param: torch.nn.Parameter, loaded: torch.Tensor) -> None:
            experts = self._experts(loaded)
            param.data.copy_(experts.narrow(2, self.tp_rank * cols, cols))

        return load

    def per_expert(self, param: torch.nn.Parameter, loaded: torch.Tensor) -> None:
        param.data.copy_(self._experts(loaded))

    @staticmethod
    def whole(param: torch.nn.Parameter, loaded: torch.Tensor) -> None:
        param.data.copy_(loaded.reshape(param.shape))


def _register(
    layer: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    loader: Callable[[torch.nn.Parameter, torch.Tensor], None],
) -> None:
    param = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    layer.register_parameter(name, param)
    set_weight_attrs(param, {"weight_loader": loader})


def _check_shard(intermediate: int, block: int) -> None:
    # The GMM kernel lays each gate/up half on 128 lanes; padding a shard is
    # not implemented.
    if intermediate % 128 or intermediate % block:
        raise NotImplementedError(
            f"Inkling2 experts need an intermediate shard divisible by 128, got "
            f"{intermediate}; serve with --enable-expert-parallel."
        )


class Inkling2Nvfp4MoEMethod(VllmNvfp4MoEMethod):
    """The TPU NVFP4 GMM method on the inkling2 NVFP4 expert tensors.

    The per-expert global scale ``amax / denominator`` multiplies the e4m3
    block scale, as ModelOpt's ``weight_scale_2`` does in the parent.
    """

    # The fused EP W4A8 kernel has not been validated with the situ activation.
    allow_fused_ep = False

    def __init__(self, moe_config) -> None:
        # The parent's __init__ reads the block size off a ModelOpt config.
        FusedMoEMethodBase.__init__(self, moe_config)
        if _ring_replicas(moe_config) is not None:
            raise NotImplementedError("Ring-replicated NVFP4 experts")
        self.group_size = NVFP4_BLOCK
        self.use_global_sf = False

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        _check_shard(intermediate_size_per_partition, NVFP4_BLOCK)
        layer.params_dtype = params_dtype
        loader = _StackedExpertLoader(layer)
        e, h, i = num_experts, hidden_size, intermediate_size_per_partition
        for name, shape, dtype, load in (
            ("w13_weight", (e, 2 * i, h // 2), torch.uint8, loader.w13),
            (
                "w13_weight_scale",
                (e, 2 * i, h // NVFP4_BLOCK),
                torch.float8_e4m3fn,
                loader.w13,
            ),
            ("w2_weight", (e, h, i // 2), torch.uint8, loader.w2(2)),
            (
                "w2_weight_scale",
                (e, h, i // NVFP4_BLOCK),
                torch.float8_e4m3fn,
                loader.w2(NVFP4_BLOCK),
            ),
        ):
            _register(layer, name, shape, dtype, load)
        for proj in ("w13", "w2"):
            _register(
                layer, f"{proj}_weight_amax", (e,), torch.float32, loader.per_expert
            )
            _register(
                layer,
                f"{proj}_weight_outer_scale_denominator",
                (1,),
                torch.float32,
                loader.whole,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer = cast("TpuRoutedExperts", layer)
        # The parent's [E, 2] (gate, up) and [E] global scales.
        for proj in ("w13", "w2"):
            amax = getattr(layer, f"{proj}_weight_amax").data
            denominator = getattr(layer, f"{proj}_weight_outer_scale_denominator").data
            scale_2 = amax.float() / denominator.float()
            if proj == "w13":
                scale_2 = scale_2[:, None].expand(-1, 2).contiguous()
            delattr(layer, f"{proj}_weight_amax")
            delattr(layer, f"{proj}_weight_outer_scale_denominator")
            setattr(
                layer,
                f"{proj}_weight_scale_2",
                torch.nn.Parameter(scale_2, requires_grad=False),
            )
        super().process_weights_after_loading(layer)


class Inkling2Mxfp8MoEMethod(VllmFp8MoEMethodTPU):
    """MXFP8 experts on the TPU FP8 GMM path, W8A16.

    Each output channel's e4m3 values are rescaled to its largest ue8m0 block
    scale, which becomes the kernel's one fp32 scale per channel ``[E, 1, 1,
    N]`` (``mxfp8_to_kernel_layout``). The MXU then contracts the bf16 rows
    with the stored fp8 weights instead of a bf16 copy dequantized per call,
    and the scale multiplies the FP32 result.
    """

    quantize_activations = False

    def __init__(self, moe_config) -> None:
        # The parent's __init__ reads an Fp8Config.
        FusedMoEMethodBase.__init__(self, moe_config)
        self.weight_block_size = None
        self.block_quant = False
        self.weight_scale_name = "weight_scale"
        self.moe_block_shape = None
        self.weight_scale_refine = None
        # pyrefly: ignore[bad-assignment]
        self.fp8_backend = None
        self._dummy_load = False
        self.ring_replicas = _ring_replicas(moe_config)

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config,
    ) -> tuple[int, int]:
        return hidden_size, intermediate_size_per_partition

    @property
    def uses_meta_device(self) -> bool:  # pyrefly: ignore[bad-override]
        return False

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        _check_shard(intermediate_size_per_partition, MXFP8_BLOCK)
        _, replicas, partner = self.ring_replicas or (0, 0, 0)
        loader = _StackedExpertLoader(layer, replicas, partner)
        e = num_experts + replicas + partner
        h, i = hidden_size, intermediate_size_per_partition
        for name, shape, dtype, load in (
            ("w13_weight", (e, 2 * i, h), torch.float8_e4m3fn, loader.w13),
            ("w13_weight_scale", (e, 2 * i, h // MXFP8_BLOCK), torch.uint8, loader.w13),
            ("w2_weight", (e, h, i), torch.float8_e4m3fn, loader.w2(1)),
            (
                "w2_weight_scale",
                (e, h, i // MXFP8_BLOCK),
                torch.uint8,
                loader.w2(MXFP8_BLOCK),
            ),
        ):
            _register(layer, name, shape, dtype, load)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not self.moe.has_bias, "Inkling2 experts have no bias."
        self._use_adaptive_fused_moe = False
        activation_str = self._set_tpu_activation(layer)

        w13, w13_scale = mxfp8_to_kernel_layout(
            layer.w13_weight.data, layer.w13_weight_scale.data
        )
        w2, w2_scale = mxfp8_to_kernel_layout(
            layer.w2_weight.data, layer.w2_weight_scale.data
        )
        del layer.w13_weight_scale, layer.w2_weight_scale
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale_inv = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(w2_scale, requires_grad=False)
        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale_inv,
                    layer.w2_weight_scale_inv,
                ]
            )
        logger.info_once(
            "Inkling2 MXFP8 MoE weights prepared (fp8, one scale per channel "
            "from block-%d scales): w13=%s, w2=%s",
            MXFP8_BLOCK,
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        if moe_owns_collectives():
            raise NotImplementedError(
                "Ring-replicated and W8A16 experts run on fused_moe_gmm, not on "
                "the pipelined collective path."
            )
        # One tensor for every layer: the decode ring routing kernel takes its
        # group from it in SMEM, a synchronous load per distinct buffer.
        moe_routing.register_experts_start_buffer(
            layer, device=layer.w13_weight.device, shared=True
        )
        # The packed-rows variant serves sequence-parallel steps
        # (``Inkling2MoE.forward_token_shard``).
        for rows_packed in {False, self.takes_packed_rows(layer)}:
            prebuild_fused_moe_kernel(
                topk_weights_float32=self._tpu_topk_weights_float32,
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                use_ep=layer.moe_config.moe_parallel_config.use_ep,
                quantize_activations=self.quantize_activations,
                ring_replicas=self.ring_replicas,
                rows_packed=rows_packed,
            )
        if self.ring_replicas is not None:
            # The decode calls that leave padded rows out (``row_info``).
            prebuild_fused_moe_kernel(
                topk_weights_float32=self._tpu_topk_weights_float32,
                topk=layer.moe_config.experts_per_token,
                activation=activation_str,
                use_ep=layer.moe_config.moe_parallel_config.use_ep,
                quantize_activations=self.quantize_activations,
                skip_padded_tokens=True,
                has_row_info=True,
                ring_replicas=self.ring_replicas,
            )
            for combined in (True, False):
                get_fused_moe_from_scores_op(
                    topk=layer.moe_config.experts_per_token,
                    scale=layer.routed_scaling_factor,
                    activation=activation_str,
                    ring_replicas=self.ring_replicas,
                    combined=combined,
                    quantize_activations=self.quantize_activations,
                )
        self._onehot_permute_threshold = resolve_onehot_permute_threshold()

    def apply_router_logits(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        row_info: torch.Tensor,
        combined: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``apply_routed`` of ``route``'s routes of ``router_logits``, with
        ``row_info`` the count of valid leading rows. A decode bucket of
        ring-replicated experts selects those routes inside its routing
        kernel instead: one call fewer per layer, the same routes and
        weights. Not ``combined``, a bucket the routing kernel routes returns
        the combine's operands instead (``fused_moe_gmm_from_scores``); the
        others, the combined output still."""
        scores = None
        if self.routes_in_kernel(layer, x):
            scores = moe_routing.select_gather_scores(layer, router_logits)
        if scores is None:
            topk_weights, topk_ids = self.route(layer, x, router_logits)
            return self.apply_routed(
                layer, x, topk_weights, topk_ids, row_info=row_info
            )
        assert self.ring_replicas is not None
        layer = cast("TpuRoutedExperts", layer)
        # Parameters in the order route + apply_routed read them (score bias,
        # w13, w2, their scales, experts_start, then the count): the larger
        # buckets' trace takes that path and is handed these executables, so
        # both must lift the same graph inputs in the same order.
        return fused_moe_gmm_from_scores(
            x,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
            *scores,
            layer._experts_start,
            row_info,
            topk=layer.moe_config.experts_per_token,
            scale=layer.routed_scaling_factor,
            activation=self._checked_activation(),
            ring_replicas=self.ring_replicas,
            combined=combined,
            quantize_activations=self.quantize_activations,
        )

    def routes_in_kernel(self, layer: RoutedExperts, x: torch.Tensor) -> bool:
        """Whether ``apply_router_logits`` of ``x`` routes inside the ring
        routing kernel: where ``route`` would take the routes from
        ``rowmax_select_gather`` and ``apply_routed`` (given a row count)
        would run the ring one-hot path. Decided from shapes and config."""
        return not (
            self.ring_replicas is None
            or not self.takes_routes()
            or x.device.type != "tpu"
            or self._tpu_topk_weights_float32
            or envs.TPU_MOE_SKIP_PADDED_TOKENS
            or layer.capture_fn is not None
            or not shape_variants.can_branch_on_token_count()
            # The decode traces' bound, first: a branch at a token count the
            # model already branches on adds no trace to the warmup.
            or x.shape[0] > DECODE_MAX_ROWS
            or not ring_onehot_routing_applies(
                x.shape[0],
                layer.moe_config.experts_per_token,
                use_sparse_core=envs.USE_MOE_SPARSE_CORE,
                onehot_moe_permute_threshold=self._onehot_permute_threshold,
                skip_padded_tokens=True,
                has_row_info=True,
            )
        )


# Experts rescaled per step of mxfp8_to_kernel_layout's loop: bounds its fp32
# copies of the values (2304 x 4608 x 4 B = 42 MB per Inkling-2-Small w13
# expert on a TP16 rank).
_RESCALE_EXPERTS = 8
# Fraction of rounded values above which the rescale warns: 20x what
# Inkling-2-Small's checkpoint rounds (4.5e-5).
_RESCALE_ROUNDED_WARN = 1e-3


def mxfp8_to_kernel_layout(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[E, N, K]`` e4m3 + ``[E, N, K/32]`` ue8m0 -> the GMM kernel's K-major
    ``[E, K, N]`` e4m3 and one fp32 scale per output channel ``[E, 1, 1, N]``.

    A channel's scale is its largest block scale; the values of a block 2**j
    below it are multiplied by 2**-j and rounded to e4m3, which is exact
    unless they land among the e4m3 subnormals (values below 2**-6 times the
    channel scale). On Inkling-2-Small's checkpoint a channel's block scales
    span one or two binades, and 4.5e-5 of the values round, by at most
    2**-10 of the channel scale.
    """
    assert weight.shape[-1] == scale.shape[-1] * MXFP8_BLOCK, (
        weight.shape,
        scale.shape,
    )
    top = scale.amax(dim=-1, keepdim=True)  # [E, N, 1]
    # 2**-(top - scale) as fp32 bits; shifts past the fp32 normals (only
    # random dummy weights have them) flush the values to zero.
    shift = (top - scale).to(torch.int32)
    factor = e8m0_to_fp32_bits((127 - shift).clamp(min=1).to(torch.uint8))
    factor = torch.where(shift < 127, factor, 0.0)
    chunks = []
    rounded = torch.zeros((), dtype=torch.int64, device=weight.device)
    for e in range(0, weight.shape[0], _RESCALE_EXPERTS):
        w = weight[e : e + _RESCALE_EXPERTS]
        blocks = w.to(torch.float32).unflatten(-1, (-1, MXFP8_BLOCK))
        rescaled = (blocks * factor[e : e + _RESCALE_EXPERTS].unsqueeze(-1)).flatten(-2)
        chunks.append(rescaled.to(torch.float8_e4m3fn))
        rounded += (chunks[-1].to(torch.float32) != rescaled).sum()
    fraction = rounded.item() / weight.numel()
    if fraction > _RESCALE_ROUNDED_WARN:
        logger.warning_once(
            "Per-channel rescale of MXFP8 experts rounded %.2e of the values "
            "(the e4m3 subnormals); this checkpoint's block scales spread "
            "wider than Inkling-2-Small's.",
            fraction,
        )
    kernel_weight = fresh_buffer(torch.cat(chunks).transpose(1, 2).contiguous())
    kernel_scale = e8m0_to_fp32_bits(top).transpose(1, 2).contiguous()
    return kernel_weight, fresh_buffer(kernel_scale.unsqueeze(2))
