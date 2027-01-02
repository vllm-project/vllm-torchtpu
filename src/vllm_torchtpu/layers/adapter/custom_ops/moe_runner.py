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
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing_counts
from vllm_torchtpu.layers.adapter.fused_moe_decode import (
    RUNNER_ARMED_ATTR,
    RUNNER_MAX_TOKENS_ATTR,
    anchor_rank_buffer_for_trace,
    fused_moe_decode_runner_forward,
)
from vllm_torchtpu.layers.adapter.fused_moe_ep import (
    fused_moe_ep,
    fused_moe_ep_shared_supported,
    fused_moe_ep_supported,
    score_bias_operand,
)
from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported
from vllm_torchtpu.layers.adapter.routing_moe import routing_moe_supported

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


def _moe_exchange_is_monolithic(owner: Any) -> bool:
    """Whether ``owner`` is armed with a monolithic ``moe_exchange_module``."""
    exchange = getattr(owner, "_moe_exchange_module", None)
    fn = getattr(exchange, "is_monolithic_exchange", None)
    return bool(callable(fn) and fn(owner))


def _moe_exchange_shared_supported(owner: Any) -> bool:
    """Whether ``owner``'s monolithic ``moe_exchange_module`` fuses shared partials."""
    exchange = getattr(owner, "_moe_exchange_module", None)
    fn = getattr(exchange, "supports_shared_partial", None)
    return bool(callable(fn) and fn(owner))


# The switches of the fused kernels that pick a MoE layer's experts inside the
# kernel instead of in `route()` (`VllmMoERunner.picks_experts_in_route`).
FUSED_ROUTING_KERNEL_SWITCHES = (
    "USE_MOE_FUSED_EP_KERNEL, MOE_FUSED_EP_KERNEL_IMPL and USE_MOE_TP_DECODE_KERNEL"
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
        moe_routing_counts.declare(self.routed_experts)
        # Expose the runner's routed output scale on `routed_experts` so
        # `prebuild_fused_moe_ep` can bake it into the shared-expert fused op
        # (matching stock `MoERunner._maybe_apply_routed_scale_to_output`).
        object.__setattr__(
            self.routed_experts,
            "_tpu_runner_routed_scaling_factor",
            float(getattr(self, "routed_scaling_factor", 1.0)),
        )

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
        # A layer armed by moe_tp_decode or a monolithic moe_exchange_module
        # reduces shared + routed in its op.
        owner = self._quant_method
        if (
            moe_tp_decode_supported(owner) or _moe_exchange_is_monolithic(owner)
        ) and not getattr(self.moe_config, "skip_final_all_reduce", False):
            return True
        if not (envs.USE_MOE_FUSED_EP_KERNEL or envs.TPU_USE_ROUTING_MOE) or getattr(
            self.moe_config, "skip_final_all_reduce", False
        ):
            return _upstream_fused_output_is_reduced(self)
        # Asked of this layer's quant method, because arming is per layer: a
        # model whose layers do not all qualify must not have one armed layer
        # answer for the rest. routing_moe, too, returns this rank's tokens
        # combined over all experts.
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
            or _moe_exchange_is_monolithic(quant_method)
        )

    def _can_fuse_shared_with_ep(self, hidden_states: torch.Tensor) -> bool:
        """Whether the unreduced TP shared-expert partial can be reduced and
        combined inside the armed fused-EP MoE op (eliminating a separate TP
        all-reduce and post-add)."""
        qm = getattr(self, "_quant_method", None)
        if qm is None or not (
            fused_moe_ep_shared_supported(qm) or _moe_exchange_shared_supported(qm)
        ):
            return False
        if getattr(qm, "_use_adaptive_fused_moe", False):
            return False
        shared = self._shared_experts
        if shared is None:
            return False
        mlp = getattr(shared, "_layer", shared)
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is None or getattr(down_proj, "reduce_results", True):
            return False
        if self._fse_fuse_gate:
            return False
        if (
            self.shared_expert_gate is not None
            or getattr(mlp, "expert_gate", None) is not None
        ):
            return False
        runner_scale = float(self.routed_scaling_factor)
        baked_scale = float(
            getattr(self.routed_experts, "_tpu_runner_routed_scaling_factor", 1.0)
        )
        if runner_scale != baked_scale:
            return False
        if runner_scale != 1.0 and hidden_states.dtype == torch.float16:
            # FP16: stock MoERunner divides shared output instead of scaling routed.
            return False
        cfg = self.moe_config
        # Under EP, `cfg.tp_size` is 1 even when TP > 1 (EP replaces MoE TP
        # while `shared_experts` stays TP-sharded).
        # `fused_moe_ep_shared_supported` already proves
        # `token_replica_groups` has width > 1 (TP > 1).
        if (
            cfg.is_sequence_parallel
            or cfg.pcp_size > 1
            or cfg.use_deferred_moe_finalize
            or cfg.skip_final_all_reduce
            or not self._fused_output_is_reduced
            or getattr(qm, "has_unpadded_output", False)
            or self.routed_input_transform is not None
            or self.routed_output_transform is not None
        ):
            return False
        layer = self.routed_experts
        if getattr(layer, "hash_indices_table", None) is not None:
            return False
        if getattr(layer, "capture_fn", None) is not None:
            return False
        if not hasattr(layer, "w13_weight_scale_inv"):
            return False
        if hidden_states.shape[-1] != layer.w13_weight.shape[1]:
            return False
        expected_hidden = cfg.hidden_dim_unpadded
        return (
            expected_hidden in (None, 0) or hidden_states.shape[-1] == expected_hidden
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not getattr(self, RUNNER_ARMED_ATTR, False):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            shared_experts_input = (
                args[3] if len(args) > 3 else kwargs.get("shared_experts_input")
            )
            if self._can_fuse_shared_with_ep(hidden_states):
                router_logits = args[1] if len(args) > 1 else kwargs["router_logits"]
                layer = self.routed_experts
                layer._ensure_moe_quant_config_init()
                shared = self._shared_experts
                assert shared is not None
                shared_mlp = getattr(shared, "_layer", shared)
                shared_in = (
                    hidden_states
                    if shared_experts_input is None
                    else shared_experts_input
                )
                shared_partial = shared_mlp(shared_in)
                if self.gate is not None:
                    router_logits, _ = self.gate(hidden_states)
                router_logits = self.router.prepare_monolithic_logits(router_logits)
                if _moe_exchange_shared_supported(self._quant_method):
                    out = self._quant_method._moe_exchange_module.forward_monolithic(
                        self._quant_method,
                        layer,
                        hidden_states,
                        router_logits,
                        is_sequence_parallel=False,
                        shared_partial=shared_partial,
                    )
                else:
                    out = fused_moe_ep(
                        self._quant_method,
                        hidden_states,
                        layer.w13_weight,
                        layer.w2_weight,
                        layer.w13_weight_scale_inv,
                        layer.w2_weight_scale_inv,
                        router_logits,
                        score_bias_operand(layer),
                        is_sequence_parallel=False,
                        shared_partial=shared_partial,
                    )
                return self._maybe_add_zero_expert_output(out)
            return super().forward(*args, **kwargs)
        hidden_states = args[0] if args else kwargs["hidden_states"]
        router_logits = args[1] if len(args) > 1 else kwargs["router_logits"]
        shared_experts_input = (
            args[3] if len(args) > 3 else kwargs.get("shared_experts_input")
        )
        if shared_experts_input is not None:
            return super().forward(*args, **kwargs)
        max_tokens = getattr(self, RUNNER_MAX_TOKENS_ATTR)
        # Only backbone warmup traces each side of the token-count branch;
        # modules compiled outside warmup (e.g. MTP drafters) skip the guard.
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

    def _fused_ep_owns_pcp_collectives(self) -> bool:
        # The fused EP kernel is armed per layer after checking that layer's
        # weights, routing and device resources, so an armed layer suppresses
        # the outer PCP pair while a refused layer in the same model keeps the
        # explicit collectives. The process-wide choice is made in
        # _patch_moe_explicit_pcp_collectives.
        if self.moe_config.pcp_size <= 1:
            return False
        owner = self._quant_method
        return (
            fused_moe_ep_supported(owner)
            or adaptive_fused_moe_supported(owner)
            or _moe_exchange_is_monolithic(owner)
        )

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
