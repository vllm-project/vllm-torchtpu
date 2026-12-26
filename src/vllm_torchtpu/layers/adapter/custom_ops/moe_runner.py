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
"""Out-of-tree (OOT) MoE runner: the TPU side of vLLM's MoE forward path."""

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.runner import moe_runner as _moe_runner
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe.vllm_adapter import (
    adaptive_fused_moe_supported,
)
from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.adapter.fused_moe_decode import (
    RUNNER_ARMED_ATTR,
    RUNNER_MAX_TOKENS_ATTR,
    anchor_rank_buffer_for_trace,
    anchor_tensors_for_trace,
    fused_moe_decode_runner_forward,
)
from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported
from vllm_torchtpu.layers.adapter.routing_moe import routing_moe_supported
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Taken once at import, outside any trace: the MoE forward is traced by
# torch.compile, and reading the upstream property from inside the trace does
# not reliably produce upstream's answer (see VllmMoERunner.
# _fused_output_is_reduced).
_upstream_fused_output_is_reduced = MoERunner._fused_output_is_reduced.fget
assert _upstream_fused_output_is_reduced is not None

# Canary for VllmMoERunner.forward's positional/keyword indexing: args[3] is
# shared_experts_input and the static fast path drops input_ids (stock FP8
# ignores it and _admit declines hash-routed layers).
_EXPECTED_MOE_RUNNER_FORWARD_PARAMS = (
    "self",
    "hidden_states",
    "router_logits",
    "input_ids",
    "shared_experts_input",
)


def check_upstream_forward_signature(forward_fn: Callable | None = None) -> None:
    """Verify upstream MoERunner.forward still matches the signature armed
    fused_moe_decode dispatch relies on (called at arm time, not at import)."""
    fn = MoERunner.forward if forward_fn is None else forward_fn
    params = tuple(inspect.signature(fn).parameters)
    if params != _EXPECTED_MOE_RUNNER_FORWARD_PARAMS:
        raise RuntimeError(
            f"MoERunner.forward signature changed: expected "
            f"{_EXPECTED_MOE_RUNNER_FORWARD_PARAMS}, got {params}"
        )


def _k_major(linear) -> bool:
    """Whether TPU's linear method stored the weight [n_in, n_out]."""
    from vllm_torchtpu.layers.adapter.linear_common import (
        KEEP_VLLM_LAYOUT_ATTR,
        WEIGHT_FLIPPED_ATTR,
    )

    return getattr(linear, WEIGHT_FLIPPED_ATTR, False) and not getattr(
        linear, KEEP_VLLM_LAYOUT_ATTR, False
    )


@MoERunner.register_oot
class VllmMoERunner(MoERunner):
    """vLLM builds every MoE layer's runner as ``MoERunner(...)`` unless a
    model passes its own ``runner_cls``, so registering here reaches each
    layer without patching the upstream class.

    A ``runner_cls`` subclass is not replaced (the swap is keyed by class
    name) and gets none of the behavior below. No model this plugin serves
    passes one.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._take_over_moe_quant_config_init()
        if isinstance(self.router, RoutingSimulatorRouter):
            # With VLLM_MOE_ROUTING_SIMULATION_STRATEGY set, the simulator
            # replaces the logits before a monolithic kernel (or raises for
            # strategies without monolithic support). The TPU MoE methods
            # simulate routing themselves from the real logits (moe_routing).
            self.router.prepare_monolithic_logits = lambda router_logits: router_logits
        # Before the weights load, and whatever the quant method and kernel:
        # a placed layer loads its experts in slot order.
        expert_placement.apply(self)
        self.capture_fn = None

    @property
    def capture_fn(self) -> Callable[[torch.Tensor], None] | None:
        # pyrefly: ignore[bad-return]
        return self.routed_experts.capture_fn

    @capture_fn.setter
    def capture_fn(self, fn: Callable[[torch.Tensor], None] | None) -> None:
        # pyrefly: ignore[bad-argument-type]
        self.routed_experts.capture_fn = fn

    def _take_over_moe_quant_config_init(self) -> None:
        routed_experts = self.routed_experts
        upstream_init = routed_experts._ensure_moe_quant_config_init

        def ensure_moe_quant_config_init():
            # _forward_impl calls this on every forward until the quant
            # method's moe_quant_config is set, and it calls the quant
            # method's get_fused_moe_quant_config. The TPU MoE methods
            # subclass upstream methods but skip their __init__, so the
            # inherited hook can read state that was never set. A monolithic
            # TPU method runs its own kernel and consumes no
            # FusedMoEQuantConfig, so there is nothing to build.
            if routed_experts.quant_method.is_monolithic:
                return
            upstream_init()

        routed_experts._ensure_moe_quant_config_init = ensure_moe_quant_config_init

    def _select_forward(self) -> Callable:
        # Upstream takes the direct path only when is_tpu(), which is False
        # under this OOT plugin. The torch.ops.vllm.moe_forward custom op it
        # would use instead captures weight tensors as closures and trips
        # torch_tpu's MLIR builder.
        return (
            _moe_runner._moe_forward
            if self.shared_experts is None
            else _moe_runner._moe_forward_shared
        )

    @property
    def _fused_output_is_reduced(self) -> bool:
        # `fused_moe_ep` returns this rank's tokens combined over ALL experts:
        # the kernel pushes each result row back to the chip that owns the
        # token. Upstream decides from quant_method.moe_kernel, which the TPU
        # methods never set, so without this it all-reduces the combined
        # output whenever tp_size > 1 or ep_size > 1.
        #
        # Today that changes no answer: prebuild_fused_moe_ep refuses
        # tp_size > 1, so the kernel only arms with a TP group of world size
        # one, where every all-reduce this flag gates is `return input_`.
        # This keeps that true if the refusal is lifted, when the upstream
        # answer would silently multiply every routed output by tp_size.
        #
        # Reporting True is right rather than dropping the all-reduce: the
        # SHARED expert is genuinely TP-partial
        # (`Qwen3NextMLP(..., reduce_results=False)`), and this same flag
        # routes it to _maybe_reduce_shared_expert_output.
        #
        # skip_final_all_reduce asserts the fused output is NOT pre-reduced,
        # and in that mode the model reduces externally anyway.
        #
        # Not super()._fused_output_is_reduced: under torch.compile dynamo
        # reads that as truthy, and the routed output then skips its TP
        # all-reduce.
        # A layer armed by moe_tp_decode reduces shared + routed in its op.
        if moe_tp_decode_supported(self._quant_method) and not getattr(
            self.moe_config, "skip_final_all_reduce", False
        ):
            return True
        if not (envs.USE_MOE_FUSED_EP_KERNEL or envs.TPU_USE_ROUTING_MOE) or getattr(
            self.moe_config, "skip_final_all_reduce", False
        ):
            return _upstream_fused_output_is_reduced(self)
        # Asked of this layer's quant method, because arming is per layer: a
        # model whose layers do not all qualify must not have one armed layer
        # answer for the rest. routing_moe, too, returns this rank's tokens
        # combined over all experts.
        owner = self._quant_method
        return (
            fused_moe_ep_supported(owner)
            or adaptive_fused_moe_supported(owner)
            or routing_moe_supported(owner)
            or _upstream_fused_output_is_reduced(self)
        )

    @property
    def picks_experts_in_route(self) -> bool:
        """Whether `route()` picks this layer's experts, so routed-experts
        capture sees them. A layer armed with the fused EP, adaptive or
        TP-decode kernel picks them inside the kernel instead. Arming is per
        layer, so this is asked of each layer."""
        quant_method = self._quant_method
        return not (
            fused_moe_ep_supported(quant_method)
            or adaptive_fused_moe_supported(quant_method)
            or moe_tp_decode_supported(quant_method)
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self._shared_expert_armed and self._runs_shared_expert_in_op(args, kwargs):
            return self._forward_shared_expert_in_op(*args, **kwargs)
        if not getattr(self, RUNNER_ARMED_ATTR, False):
            return super().forward(*args, **kwargs)
        hidden_states = args[0] if args else kwargs["hidden_states"]
        router_logits = args[1] if len(args) > 1 else kwargs["router_logits"]
        shared_experts_input = (
            args[3] if len(args) > 3 else kwargs.get("shared_experts_input")
        )
        if shared_experts_input is not None:
            return super().forward(*args, **kwargs)
        max_tokens = getattr(self, RUNNER_MAX_TOKENS_ATTR)
        # Only a warmup (the backbone's, an MTP draft's) traces each side of
        # the token-count branch; modules compiled outside warmup (e.g.
        # IndexShare MTP drafts) skip the guard.
        # `in_warmup()` is a Python-value branch invisible to ShapeEnv whose
        # guard vLLM drops (see `shape_variants` module docstring). That is
        # safe because every Dynamo trace executes entirely inside or entirely
        # outside `shape_variants.warmup()`; if the backbone were ever
        # re-traced outside warmup it falls back to kernel + in-op GMM
        # (correct, not wrong).
        can_branch = not torch.compiler.is_compiling() or shape_variants.in_warmup()
        if not can_branch or hidden_states.shape[0] <= max_tokens:
            return fused_moe_decode_runner_forward(self, hidden_states, router_logits)
        out = super().forward(*args, **kwargs)
        return anchor_rank_buffer_for_trace(out)

    # Set by `arm_shared_experts` on runners whose routing MoE op runs the
    # shared expert in replicated-token buckets.
    _shared_expert_armed = False

    def _shared_expert_fits_op(self) -> str | None:
        """Why the routed shared op (routing_moe.SharedExpert) can't run this
        layer's shared expert, or None: a replicated Qwen2MoeMLP with an FP8
        gmm_v2-blocked gate_up, SiLU, an unquantized bf16 down and an optional
        sigmoid gate, and nothing the runner applies around the experts."""
        from vllm.model_executor.layers.activation import SiluAndMul

        from vllm_torchtpu.kernels import shared_expert_stream
        from vllm_torchtpu.layers.adapter import routing_moe

        layer = self.routed_experts
        if getattr(layer, routing_moe.ROUTING_MOE_ROUTED_SHARED_OP_ATTR, None) is None:
            return "no routed shared op"
        if self._shared_experts is None:
            return "no shared expert on the runner"
        if getattr(self, RUNNER_ARMED_ATTR, False):
            return "the layer is armed for fused_moe_decode"
        # The routed op takes the router gate's logits, which must be bf16.
        if self.gate is None or self.gate.weight.dtype != torch.bfloat16:
            return "no bf16 router gate on the runner"
        mlp = self._shared_experts._layer
        if type(mlp).__name__ != "Qwen2MoeMLP" or not isinstance(
            getattr(mlp, "act_fn", None), SiluAndMul
        ):
            return f"shared expert {type(mlp).__name__}"
        gate_up, down = mlp.gate_up_proj, mlp.down_proj
        scale = getattr(gate_up, "weight_scale", None)
        hidden = self.moe_config.hidden_dim
        if (
            gate_up.weight.dtype != torch.float8_e4m3fn
            or scale is None
            or tuple(scale.shape)
            != (
                1,
                hidden // shared_expert_stream.QUANT_BLOCK,
                1,
                gate_up.weight.shape[1],
            )
            or down.weight.dtype != torch.bfloat16
            or getattr(down, "weight_scale", None) is not None
        ):
            return (
                "shared expert weights are not FP8 [1, 512]-blocked gate_up + bf16 down"
            )
        if not all(
            _k_major(lin) and getattr(lin, "bias", None) is None
            for lin in (gate_up, down)
        ):
            return "shared expert linears are not K-major without bias"
        intermediate = down.weight.shape[0]
        if (
            getattr(gate_up, "tp_size", 1) != 1
            or getattr(down, "tp_size", 1) != 1
            or tuple(gate_up.weight.shape) != (hidden, 2 * intermediate)
            or tuple(down.weight.shape) != (intermediate, hidden)
        ):
            return "shared expert is not replicated"
        try:
            shared_expert_stream.Spec(64, hidden, intermediate)
        except ValueError as e:
            return str(e)
        if (
            getattr(down, "reduce_results", False)
            or self.do_naive_dispatch_combine
            or self.moe_config.pcp_size > 1
            or self.routed_scaling_factor != 1.0
            or getattr(self, "_fse_fuse_gate", False)
            or self.routed_input_transform is not None
            or self.routed_output_transform is not None
        ):
            return "the runner applies more around the experts"
        return None

    def _runs_shared_expert_in_op(self, args, kwargs) -> bool:
        """Whether this call, a replicated-token bucket, runs the shared
        expert in the routing MoE op (routing_moe.shared_expert_in_op)."""
        from vllm_torchtpu.layers.adapter import routing_moe

        hidden_states = args[0] if args else kwargs["hidden_states"]
        shared_experts_input = (
            args[3] if len(args) > 3 else kwargs.get("shared_experts_input")
        )
        return (
            routing_moe.replicated_tokens_active()
            and shared_experts_input is None
            and routing_moe.shared_expert_in_op(self.routed_experts, hidden_states)
        )

    def _forward_shared_expert_in_op(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MoERunner.forward for a replicated-token bucket whose routing MoE
        op also runs the shared expert. Parameters and step state are read in
        the order upstream's forward reads them (router gate, the
        sequence-parallel context's token counts, shared gate_up, shared down,
        shared gate, routed experts), so this trace lifts the same
        placeholders as the other buckets' traces and shape_variants can hand
        buckets between them."""
        from vllm_torchtpu.layers.adapter import routing_moe

        del shared_experts_input  # None: _runs_shared_expert_in_op
        layer = self.routed_experts
        layer._ensure_moe_quant_config_init()
        router_logits, _ = self.gate(hidden_states)
        mlp = self._shared_experts._layer
        gate_up, down = mlp.gate_up_proj, mlp.down_proj
        with self._sequence_parallel_context():
            hidden_states, router_logits, _ = self._maybe_dispatch(
                hidden_states, router_logits
            )
            hidden_states = anchor_tensors_for_trace(
                hidden_states, gate_up.weight, gate_up.weight_scale, down.weight
            )
            expert_gate = getattr(mlp, "expert_gate", None)
            if expert_gate is None:
                gate = hidden_states.new_ones(hidden_states.shape[0], 1)
            else:
                gate = torch.sigmoid(expert_gate(hidden_states)[0])
            out = routing_moe.routing_moe_from_logits(
                layer,
                hidden_states,
                self.router.prepare_monolithic_logits(router_logits),
                routing_moe.SharedExpert(
                    gate=gate,
                    w13=gate_up.weight,
                    w13_scale=gate_up.weight_scale,
                    w2=down.weight,
                ),
            )
        return self._maybe_add_zero_expert_output(out)

    # Set by `arm_post_attention_tail`: the most replicated tokens whose
    # bucket runs the layer's post-attention tail with its all-reduce
    # (`forward_post_attention_tail`, 0: none) and the norm's epsilon.
    _tail_max_tokens = 0
    _tail_eps = 0.0
    # The most tokens whose bucket also runs the next layer's input norm in
    # the MoE output gather, and that norm's epsilon (`arm_post_attention_tail`).
    _tail_next_max_tokens = 0
    _tail_next_eps = 0.0

    def _tail_refusal(self) -> str | None:
        """Why kernels/post_attention_tail can't run this layer's tail, or
        None: its shared expert runs in the routing MoE op, its router is a
        bias-free bf16 linear stored K-major ([hidden, experts]) and its shared
        expert gate a bias-free bf16 linear to one output, stored either way
        ([hidden, 1] K-major, or vLLM's [1, hidden])."""
        if not self._shared_expert_armed:
            return "the shared expert is not in the routing MoE op"
        expert_gate = getattr(self._shared_experts._layer, "expert_gate", None)
        if expert_gate is None:
            return "the shared expert has no gate"
        hidden = self.moe_config.hidden_dim
        experts = self.routed_experts.global_num_experts

        for linear in (self.gate, expert_gate):
            if (
                linear.weight.dtype != torch.bfloat16
                or getattr(linear, "bias", None) is not None
            ):
                return "the router or the shared expert gate is not bf16 without bias"
        if not _k_major(self.gate) or tuple(self.gate.weight.shape) != (
            hidden,
            experts,
        ):
            return f"the router is not stored K-major [{hidden}, {experts}]"
        gate_shape = (hidden, 1) if _k_major(expert_gate) else (1, hidden)
        if tuple(expert_gate.weight.shape) != gate_shape:
            return f"the shared expert gate is not [{hidden}, 1] or [1, {hidden}]"
        return None

    def arm_post_attention_tail(
        self, eps: float, next_eps: float | None = None
    ) -> str | None:
        """Run this layer's post-attention tail (RMS norm of epsilon `eps`)
        in its attention all-reduce in the replicated-token buckets that
        fit; why not, or None. With `next_eps`, the next layer's input norm
        (a Gemma RMS norm of that epsilon) may also run in the MoE output
        gather, in the buckets that fit it. After the weights load and the
        staged all-reduce is armed: it builds and self-tests the op."""
        from vllm_torchtpu.distributed import staged_all_reduce
        from vllm_torchtpu.layers.adapter import routing_moe

        reason = self._tail_refusal()
        if reason is None:
            max_tokens = min(
                getattr(
                    self.routed_experts, routing_moe.ROUTING_MOE_SHARED_MAX_TOKENS_ATTR
                ),
                staged_all_reduce.tail_max_tokens(
                    self.moe_config.hidden_dim, self.gate.weight.shape[1]
                ),
            )
            if not max_tokens:
                reason = "no replicated-token bucket fits the tail"
        if reason is not None:
            return reason
        staged_all_reduce.arm_tail(
            eps,
            min(64, max_tokens),
            self.gate.weight,
            self._shared_experts._layer.expert_gate.weight,
        )
        object.__setattr__(self, "_tail_max_tokens", max_tokens)
        object.__setattr__(self, "_tail_eps", float(eps))
        next_max = 0
        if next_eps is not None:
            next_max = min(
                max_tokens,
                routing_moe.shared_expert_norm_max_tokens(
                    self.routed_experts,
                    self.moe_config.hidden_dim,
                    self._shared_experts._layer.down_proj.weight.shape[0],
                ),
            )
        if next_max:
            routing_moe.arm_shared_expert_norm(self.routed_experts, float(next_eps))
            object.__setattr__(self, "_tail_next_max_tokens", next_max)
            object.__setattr__(self, "_tail_next_eps", float(next_eps))
        return None

    def post_attention_tail_in_op(self, hidden_states: torch.Tensor) -> bool:
        """Whether this replicated-token bucket runs the layer's tail in its
        attention all-reduce (`forward_post_attention_tail`): bf16 rows (the
        staged all-reduce's), up to the armed bound. Plain integer
        arithmetic: asked under torch.compile."""
        from vllm_torchtpu.layers.adapter import routing_moe

        return bool(
            self._tail_max_tokens
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] <= self._tail_max_tokens
            and routing_moe.shared_expert_in_op(self.routed_experts, hidden_states)
        )

    def post_attention_tail_takes_next_norm(self, hidden_states: torch.Tensor) -> bool:
        """Whether this bucket's tail (`post_attention_tail_in_op`) also runs
        the next layer's input norm (`forward_post_attention_tail`'s
        next_norm_weight). Plain integer arithmetic: asked under
        torch.compile."""
        return bool(
            self._tail_next_max_tokens
            and hidden_states.shape[0] <= self._tail_next_max_tokens
            and self.post_attention_tail_in_op(hidden_states)
        )

    def forward_post_attention_tail(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        next_norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A replicated-token decode layer from its attention all-reduce on,
        for a bucket `post_attention_tail_in_op` admits: the all-reduce of
        the mixer's partial rows with the residual add, the Gemma RMS norm
        (norm_weight + 1), the router and the shared expert's gate as its
        epilogue (staged_all_reduce_tail), then the routing MoE op with the
        shared expert beside its gather. Returns (MoE output, the new
        residual); with the next layer's input norm weight (a bucket
        `post_attention_tail_takes_next_norm` admits), that layer's input:
        (the norm of residual + MoE output, that residual). Parameters and
        step state are first
        read in the order the other buckets' traces read them (the norm's
        weight, the residual, the router gate, the sequence-parallel
        context's token counts, shared gate_up, shared down, shared gate,
        routed experts), so this trace lifts the same placeholders and
        shape_variants can hand buckets between them."""
        from vllm.distributed import get_tp_group

        from vllm_torchtpu.distributed.staged_all_reduce import staged_all_reduce_tail
        from vllm_torchtpu.layers.adapter import routing_moe

        layer = self.routed_experts
        layer._ensure_moe_quant_config_init()
        mlp = self._shared_experts._layer
        gate_up, down, expert_gate = mlp.gate_up_proj, mlp.down_proj, mlp.expert_gate
        partial = anchor_tensors_for_trace(partial, norm_weight, residual)
        partial = anchor_tensors_for_trace(partial, self.gate.weight)
        with self._sequence_parallel_context():
            partial = anchor_tensors_for_trace(
                partial, gate_up.weight, gate_up.weight_scale, down.weight
            )
            partial = anchor_tensors_for_trace(partial, expert_gate.weight)
            residual, normed, logits, gate = staged_all_reduce_tail(
                get_tp_group().ranks,
                partial,
                residual,
                norm_weight,
                self._tail_eps,
                self.gate.weight,
                expert_gate.weight,
                # The routing op's mask: its first read stays after the
                # shared gate's and before the routed experts'.
                routing_moe.padding_mask(partial.shape[0], partial.device, suffix=True),
            )
            shared = routing_moe.SharedExpert(
                gate=gate,
                w13=gate_up.weight,
                w13_scale=gate_up.weight_scale,
                w2=down.weight,
            )
            logits = self.router.prepare_monolithic_logits(logits)
            if next_norm_weight is not None:
                # The router routes in the op: no zero expert to add.
                residual, normed = routing_moe.routing_moe_from_logits(
                    layer,
                    normed,
                    logits,
                    dataclasses.replace(
                        shared,
                        residual=residual,
                        norm_weight=next_norm_weight,
                        norm_eps=self._tail_next_eps,
                    ),
                )
                return normed, residual
            out = routing_moe.routing_moe_from_logits(layer, normed, logits, shared)
        return self._maybe_add_zero_expert_output(out), residual

    def _fused_ep_owns_pcp_collectives(self) -> bool:
        # The fused EP kernel is armed per layer after checking that layer's
        # weights, routing and device resources, so an armed layer suppresses
        # the outer PCP pair while a refused layer in the same model keeps the
        # explicit collectives. The process-wide choice is made in
        # _patch_moe_explicit_pcp_collectives.
        if self.moe_config.pcp_size <= 1:
            return False
        owner = self._quant_method
        return fused_moe_ep_supported(owner) or adaptive_fused_moe_supported(owner)

    def _maybe_dispatch(self, hidden_states, router_logits):
        if self._fused_ep_owns_pcp_collectives():
            # An armed fused method also reports supports_internal_mk, so
            # upstream's generic DP/EP dispatch is a no-op. The only work
            # being bypassed here is its explicit PCP all-gather pair. Without
            # that gather nothing is quantized up front, so there is no
            # hidden_states scale.
            return hidden_states, router_logits, None
        return super()._maybe_dispatch(hidden_states, router_logits)

    def _maybe_combine(self, shared_output, hidden_states):
        if self._fused_ep_owns_pcp_collectives():
            # The fused program has already pushed and summed routed rows
            # back onto their token-owning PCP rank. Preserve upstream's
            # return shape for a separately-computed shared expert.
            if self.shared_experts is not None:
                return shared_output, hidden_states
            return hidden_states
        return super()._maybe_combine(shared_output, hidden_states)


def arm_shared_experts(model: torch.nn.Module) -> int:
    """After the weights load: give each MoE layer's routing MoE op the
    layer's shared expert where it can run it (`_shared_expert_fits_op`), and
    keep the others on the runner. Returns the layers armed."""
    from vllm_torchtpu.layers.adapter import routing_moe

    runners = [m for m in model.modules() if isinstance(m, VllmMoERunner)]
    armed, why = 0, set()
    for runner in runners:
        layer = runner.routed_experts
        reason = runner._shared_expert_fits_op()
        if reason is None and not routing_moe.arm_shared_expert(
            layer,
            runner.moe_config.hidden_dim,
            runner._shared_experts._layer.down_proj.weight.shape[0],
        ):
            reason = "no replicated-token bucket fits the expert beside the gather"
        if reason is None:
            object.__setattr__(runner, "_shared_expert_armed", True)
            armed += 1
            continue
        why.add(reason)
        routing_moe.drop_shared_expert_op(layer)
    if runners:
        logger.info(
            "Replicated-token routing MoE runs the shared expert of %d of %d MoE "
            "layers beside its staged gather%s.",
            armed,
            len(runners),
            f" (others: {'; '.join(sorted(why))})" if why else "",
        )
    return armed


def _decoder_stacks(model: torch.nn.Module):
    """(decoder layers in order, the final norm or None) of each layer stack
    in the model: a module holding `layers` whose members have an
    `input_layernorm`."""
    for m in model.modules():
        layers = getattr(m, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList):
            continue
        stack = [
            layer
            for layer in layers
            if isinstance(getattr(layer, "input_layernorm", None), torch.nn.Module)
        ]
        if stack:
            yield stack, getattr(m, "norm", None)


def arm_post_attention_tails(model: torch.nn.Module) -> int:
    """After the staged all-reduce is armed: let each decoder layer whose MoE
    runner runs the shared expert in the routing op, and whose
    post-attention norm is a Gemma RMS norm, run its post-attention tail in
    the attention all-reduce (`VllmMoERunner.arm_post_attention_tail`), and
    the next layer's input norm (or the stack's final norm) in the MoE output
    gather when that is a Gemma RMS norm too and the layer scales nothing in
    between. The decoder layer's and model's forwards take them
    (models/vllm/qwen3_next_patch.py). Returns the layers armed."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    armed = total = 0
    why = set()
    for stack, final_norm in _decoder_stacks(model):
        nexts = [layer.input_layernorm for layer in stack[1:]] + [final_norm]
        for layer, nxt in zip(stack, nexts, strict=True):
            runner = getattr(getattr(layer, "mlp", None), "experts", None)
            norm = getattr(layer, "post_attention_layernorm", None)
            if not isinstance(runner, VllmMoERunner) or norm is None:
                continue
            total += 1
            if type(norm) is not GemmaRMSNorm:
                why.add(f"post-attention norm {type(norm).__name__}")
                continue
            next_eps = (
                nxt.variance_epsilon
                if type(nxt) is GemmaRMSNorm
                and not getattr(layer, "layer_scale", False)
                else None
            )
            reason = runner.arm_post_attention_tail(norm.variance_epsilon, next_eps)
            if reason is None:
                armed += 1
            else:
                why.add(reason)
    if total:
        logger.info(
            "Replicated-token decode layers run the post-attention tail in their "
            "all-reduce in %d of %d layers%s.",
            armed,
            total,
            f" (others: {'; '.join(sorted(why))})" if why else "",
        )
    return armed
