"""V4.1 model bindings for the shared DeepSeek V4 TPU quantization path."""

import contextlib
from typing import TYPE_CHECKING

import torch
from vllm.distributed.parallel_state import get_ep_group
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.deepseek_v4.nvidia import model as v4_upstream
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE

from vllm_torchtpu import expert_placement
from vllm_torchtpu.layers.adapter.quantization.deepseek_v4_fp8 import (
    VllmDeepseekV4Fp8Config,
)
from vllm_torchtpu.layers.adapter.upstream_bindings import device_hooks
from vllm_torchtpu.models.vllm.deepseek_v4.layers import DeepseekV4MLP

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

    from .mxfp4 import VllmDeepseekV4Mxfp4MoEMethod


@register_quantization_config("tpu-deepseek_v41_fp8")
class VllmDeepseekV41Fp8Config(VllmDeepseekV4Fp8Config):
    """Use V4 weight preparation, activation quantization and MoE dispatch."""

    def create_mxfp4_moe_method(
        self, moe_config: "FusedMoEConfig"
    ) -> "VllmDeepseekV4Mxfp4MoEMethod":
        from vllm.config import get_current_vllm_config

        from vllm_torchtpu.models.vllm.deepseek_v41.config import (
            DeepseekV41Config,
            MoEBackend,
        )

        from .mxfp4 import VllmDeepseekV4Mxfp4MoEMethod

        policy = DeepseekV41Config.from_vllm_config(get_current_vllm_config())
        return VllmDeepseekV4Mxfp4MoEMethod(
            moe_config, fused_ep=policy.moe == MoEBackend.FUSED_EP_W4A8
        )

    @classmethod
    def get_name(cls):
        return "deepseek_v41_fp8"


class DeepseekV41MoE(DeepseekV4MoE):
    def __init__(self, vllm_config, *args, **kwargs):
        if vllm_config.parallel_config.enable_eplb:
            raise NotImplementedError(
                "V4.1 TPU MoE does not support EPLB (vLLM's dynamic rebalancing); "
                "a static expert layout with replica slots is selected with "
                "additional_config.deepseek_v41.expert_layout instead"
            )
        if vllm_config.kernel_config.moe_backend in v4_upstream.MEGA_MOE_BACKENDS:
            raise NotImplementedError("V4.1 TPU requires the native V4 MoE backend")
        factory = v4_upstream.FusedMoEFactory

        def v4_factory(**options):
            # Match the native TPU V4 model's scaling and shared-expert combine.
            options["apply_routed_scale_to_output"] = True
            return factory(**options)

        from vllm_torchtpu.models.vllm.deepseek_v41.config import (
            DeepseekV41Config,
            MoEBackend,
        )

        # The fused EP op is the only routing path of a fused_ep_w4a8 layer
        # (create_mxfp4_moe_method refuses the layer otherwise), and it takes
        # the router's ids as slot ids: a permutation layout can then be
        # applied by permuting the router rows, with no slot table.
        router_ordered = (
            isinstance(getattr(vllm_config, "additional_config", None), dict)
            and DeepseekV41Config.from_vllm_config(vllm_config).moe
            == MoEBackend.FUSED_EP_W4A8
        )
        with (
            device_hooks(
                v4_upstream,
                DeepseekV4MLP=DeepseekV4MLP,
                FusedMoEFactory=v4_factory,
            ),
            expert_placement.router_ordered_layouts()
            if router_ordered
            else contextlib.nullcontext(),
        ):
            super().__init__(vllm_config, *args, **kwargs)
        order = expert_placement.router_order(self.experts.routed_experts)
        if order is not None:
            # From here on the router's ids are slot ids; whatever reports
            # routed experts maps them back through `order`.
            permute_router_at_load(self.gate, order)
        # Only upstream's router gets bias_vl; mirror it onto the experts for
        # `VllmDeepseekV4Mxfp4MoEMethod`, which builds the per-token score
        # bias for both MoE backends, as DeepseekV4MoE does with its hash
        # table. The DSpark loader maps draft layers' bias_vl to their gate
        # bias, so theirs is never loaded. A language-only server sees no
        # images, so it keeps the one-row score bias.
        if self.gate.bias_vl is None:
            return
        model_config = vllm_config.model_config
        mm_config = model_config.multimodal_config
        if (
            not (mm_config is not None and mm_config.language_model_only)
            and extract_layer_index(self.prefix)
            < model_config.hf_config.num_hidden_layers
        ):
            experts = self.experts.routed_experts
            lo = self.image_sentinel_lo
            object.__setattr__(experts, "bias_vl", self.gate.bias_vl)
            object.__setattr__(experts, "image_sentinel_lo", lo)
            # Upstream's router matches the five sentinel ids from lo.
            object.__setattr__(experts, "image_sentinel_hi", lo + 5)

    def forward(self, hidden_states, input_ids=None, mega_gate_metadata=None):
        if (
            self.use_sequence_parallel
            and input_ids is not None
            and self.gate.tid2eid is not None
            and self.experts.do_naive_dispatch_combine
        ):
            # Hash routing indexes its table by token id, so the ids must line
            # up row-for-row with the hidden states the experts see. Under SP
            # the runner gathers those over the EP group (TpuDeviceCommunicator)
            # but passes input_ids through as this rank's shard.
            input_ids = get_ep_group().all_gather(input_ids, dim=0)
        return super().forward(hidden_states, input_ids, mega_gate_metadata)


def permute_router_at_load(gate, order) -> None:
    """Load `gate`'s router rows in slot order: row s of the weight and of
    the score biases is expert order[s]'s, and a hash table's expert ids
    become the slots holding them (expert_placement.router_order).

    The router's scores are then the unplaced router's, permuted, so top-k
    picks the same experts (up to exact score ties), with the same weights
    and in the same order, and the fused EP op reads each id as a slot."""
    if sorted(order) != list(range(len(order))):
        raise ValueError("a router order must hold every expert exactly once")
    index = torch.tensor(order, dtype=torch.long)
    slot_of = torch.empty_like(index)
    slot_of[index] = torch.arange(len(order))

    def wrap(param, transform) -> None:
        loader = getattr(param, "weight_loader", default_weight_loader)

        def permuted_loader(param, loaded_weight, *args, **kwargs):
            return loader(param, transform(loaded_weight), *args, **kwargs)

        param.weight_loader = permuted_loader

    for name in ("weight", "e_score_correction_bias", "bias_vl"):
        param = getattr(gate, name, None)
        if param is not None:
            wrap(param, lambda w: w.index_select(0, index.to(w.device)))
    tid2eid = getattr(gate, "tid2eid", None)
    if tid2eid is not None:
        wrap(tid2eid, lambda ids: slot_of.to(ids.device)[ids.long()].to(ids.dtype))
