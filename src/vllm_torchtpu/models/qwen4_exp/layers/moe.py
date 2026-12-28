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
"""The sparse MoE block of Qwen4Exp that subclasses Qwen3Next MoE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import torch
import vllm.envs as vllm_envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)

from vllm_torchtpu.additional_config_flags import (
    MOE_REMOTE_SCATTER_KEY,
    additional_config_bool,
)
from vllm_torchtpu.models.qwen4_exp.adapter.moe import build_moe
from vllm_torchtpu.models.qwen4_exp.adapter.router import softmax_topk
from vllm_torchtpu.models.qwen4_exp.distributed.mesh import build_mesh
from vllm_torchtpu.models.qwen4_exp.distributed.sequence_parallel import (
    tp_rank_buffer,
)
from vllm_torchtpu.models.qwen4_exp.ops.token_padding import zero_padded_rows

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig


@runtime_checkable
class RoutingMoEQuantMethod(Protocol):
    """Quant method that can pack weights for Tokamax routing_moe."""

    def enable_routing_moe_weight_carrier(self) -> None: ...

    @property
    def routing_moe_scale_ndim(self) -> int | None: ...

    @property
    def routing_moe_weight_quant_dtype(self) -> str | None: ...

    @property
    def routing_moe_acc_dtype(self) -> str | None: ...


def _resolve_scale_ndim(quant_method: object) -> int | None:
    """Returns the runtime scale rank for supported MoE quant methods."""
    if isinstance(quant_method, UnquantizedFusedMoEMethod):
        return None
    if isinstance(quant_method, Fp8MoEMethod):
        return 4
    if isinstance(quant_method, RoutingMoEQuantMethod):
        return quant_method.routing_moe_scale_ndim
    raise NotImplementedError(
        f"qwen4_exp.moe: unsupported quantization method {type(quant_method).__name__}"
    )


def _resolve_parallel_spec(
    moe_config: FusedMoEConfig,
    *,
    global_num_experts: int,
) -> tuple[str, str | None, str | None, int, torch.Tensor | None]:
    """Resolves mesh axis, sharding axes, expected world size, and EP rank."""
    if moe_config.use_ep:
        if global_num_experts % moe_config.ep_size != 0:
            raise NotImplementedError(
                f"qwen4_exp.moe: {global_num_experts} experts do not divide evenly "
                f"across {moe_config.ep_size} EP ranks"
            )
        ep_shard_idx = torch.tensor([moe_config.ep_rank], dtype=torch.int32)
        return "ep", "ep", None, moe_config.ep_size, ep_shard_idx
    if moe_config.tp_size > 1:
        return "tp", None, "tp", moe_config.tp_size, None
    return "ep", None, None, 1, None


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3-Next's MoE block with a forward pass of its own."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        *,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__(vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self._sequence_parallel = sequence_parallel
        if sequence_parallel:
            # Shared expert weights are replicated over TP dimension when
            # SP is enabled and only token dimension is sharded. Therefore,
            # reduce_results is set to False because there is nothing to reduce.
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                reduce_results=False,
                # Upstream Qwen2MoeMLP annotates expert_gate as nn.Linear even
                # though Qwen3Next passes ReplicatedLinear.
                expert_gate=cast("torch.nn.Linear", self.shared_expert_gate),
                disable_tp=True,
                prefix=f"{prefix}.shared_expert",
            )
            # The runner still holds the TP-sharded shared expert that the
            # replicated one replaces, and has no public way to release it.
            self.experts._shared_experts = None  # noqa: SLF001

        unsupported = self._unsupported(config.hidden_size)
        if unsupported:
            raise NotImplementedError(f"qwen4_exp.moe: {unsupported}")

        experts = self.experts.routed_experts
        self._scale_ndim: int | None = _resolve_scale_ndim(experts.quant_method)
        axis_name, ep_axis, tp_axis, expected_size, ep_shard_idx = (
            _resolve_parallel_spec(
                self.experts.moe_config,
                global_num_experts=experts.global_num_experts,
            )
        )
        self.ep_shard_idx: torch.Tensor | None
        self.register_buffer("ep_shard_idx", ep_shard_idx, persistent=False)
        # Under sequence parallelism the rows are this TP rank's token shard.
        self.tp_rank: torch.Tensor | None
        self.register_buffer(
            "tp_rank", tp_rank_buffer() if sequence_parallel else None, persistent=False
        )

        mesh = build_mesh(axis_name)
        if mesh.size != expected_size:
            raise NotImplementedError(
                f"qwen4_exp.moe: a {axis_name.upper()} group of {expected_size} "
                f"ranks in a job of {mesh.size} ranks"
            )
        remote_scatter = additional_config_bool(vllm_config, MOE_REMOTE_SCATTER_KEY)
        if remote_scatter and (ep_axis is None or not sequence_parallel):
            raise NotImplementedError(
                f"qwen4_exp.moe: additional_config[{MOE_REMOTE_SCATTER_KEY!r}] "
                "requires pure EP with sequence parallelism (--tensor-parallel-size "
                "> 1 with --enable-expert-parallel and --enable-hc-sp); got "
                f"ep_axis={ep_axis!r}, tp_axis={tp_axis!r}, "
                f"sequence_parallel={sequence_parallel}"
            )
        # Want to avoid build pattern but because the kernel relies on mesh and
        # mesh is built during model loading time, the kernel cannot be
        # registered at module level like other local only kernels.
        quant_method = experts.quant_method
        weight_quant_dtype: str | None = None
        acc_dtype: str | None = None
        if isinstance(quant_method, RoutingMoEQuantMethod):
            quant_method.enable_routing_moe_weight_carrier()
            weight_quant_dtype = quant_method.routing_moe_weight_quant_dtype
            acc_dtype = quant_method.routing_moe_acc_dtype
        self._moe, self._moe_output_complete = build_moe(
            mesh=mesh,
            ep_axis=ep_axis,
            tp_axis=tp_axis,
            activation=config.hidden_act,
            sequence_parallel=sequence_parallel,
            scale_ndim=self._scale_ndim,
            remote_scatter=remote_scatter,
            weight_quant_dtype=weight_quant_dtype,
            acc_dtype=acc_dtype,
        )

    def _unsupported(self, hidden_size: int) -> str:
        """Names what this MoE block does not handle, or '' if supported."""
        runner = self.experts
        experts = runner.routed_experts
        config = runner.moe_config
        for name, present in (
            ("upstream's sequence parallel", self.is_sequence_parallel),
            ("a misaligned shared expert", self.replicate_shared_expert),
            ("no shared expert of its own", self.shared_expert is None),
            ("a routed input transform", runner.routed_input_transform is not None),
            ("a routed output transform", runner.routed_output_transform is not None),
            ("hidden states that need padding", config.hidden_dim != hidden_size),
            ("a zero-expert router", isinstance(runner.router, ZeroExpertRouter)),
            ("a dispatch of tokens between ranks", runner.do_naive_dispatch_combine),
            ("data parallelism", config.dp_size > 1),
            ("prefill context parallel", config.pcp_size > 1),
            ("expert bias", config.has_bias),
            ("an output that the model reduces itself", config.skip_final_all_reduce),
            (
                "a scoring function other than softmax",
                experts.scoring_func != "softmax",
            ),
            ("a score correction bias", experts.e_score_correction_bias is not None),
            ("a routed scaling factor", experts.routed_scaling_factor != 1.0),
            ("a custom routing function", experts.custom_routing_function is not None),
            (
                "an expert placement other than linear",
                config.use_ep and experts.expert_placement_strategy != "linear",
            ),
            (
                "routing simulation",
                bool(vllm_envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY),
            ),
        ):
            if present:
                return name
        return ""

    @property
    def experts_capture_fn(self) -> Callable[[torch.Tensor], None] | None:
        # VllmMoERunner attaches capture_fn dynamically to RoutedExperts, so
        # nn.Module.__getattr__ types it as Tensor | Module.
        return cast(
            "Callable[[torch.Tensor], None] | None",
            self.experts.routed_experts.capture_fn,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        # Upstream Qwen3NextSparseMoeBlock.forward takes this positionally.
        already_sequence_parallel: bool = False,  # noqa: FBT001, FBT002
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Runs the routed and shared experts on `hidden_states`."""
        if already_sequence_parallel:
            raise NotImplementedError(
                "qwen4_exp.moe: upstream already_sequence_parallel is not "
                "supported. Pass sequence_parallel=True at init instead."
            )
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])  # [tokens, hidden]
        experts = self.experts.routed_experts

        # Keep routing local to stay independent of vllm_torchtpu.envs.
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = softmax_topk(
            router_logits,
            k=experts.moe_config.experts_per_token,
            renormalize=experts.renormalize,
        )
        if num_valid_tokens is not None:
            topk_weights = zero_padded_rows(
                topk_weights, num_valid_tokens, shard_index=self.tp_rank
            )
        if (capture_fn := self.experts_capture_fn) is not None:
            capture_fn(topk_ids)

        if self._scale_ndim is None:
            w1_scale = None
            w2_scale = None
        else:
            w1_scale = experts.w13_weight_scale_inv
            w2_scale = experts.w2_weight_scale_inv

        out = self._moe(
            hidden_states=x,
            topk_weights=topk_weights.to(x.dtype),
            topk_ids=topk_ids,
            w1=experts.w13_weight,
            w2=experts.w2_weight,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            ep_shard_idx=self.ep_shard_idx,
        )

        shared_expert = self.shared_expert
        assert shared_expert is not None
        shared = shared_expert(x)
        if not self._moe_output_complete:
            # Both routed and shared outputs are TP partial sums, so add them
            # first and reduce them together in one all-reduce.
            return tensor_model_parallel_all_reduce(out + shared).view(orig_shape)
        if not self._sequence_parallel and self.tp_size > 1:
            # Routed output is already reduced while shared_expert is TP-sharded.
            shared = tensor_model_parallel_all_reduce(shared)
        return (out + shared).view(orig_shape)
