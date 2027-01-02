# Copyright 2025 Google LLC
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
"""TPU device communicator for EP across data-parallel engines.

Dispatch gathers tokens across DP ranks that share the same TP rank. Combine
sums those matching-TP partials across DP and returns this DP rank's token
slice. vLLM's existing ``reduce_results`` TP all-reduce remains responsible for
the final TP-side reduction. Callers must pass equal token counts on each DP
rank.

Sequence-parallel MoE layers gather and scatter over the EP group instead; a
step below ``sequence_parallel.min_rows`` keeps its rows replicated over TP and
takes the replicated branches below.
"""

from collections.abc import Sequence
from typing import Protocol

import torch
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.distributed.device_communicators.base_device_communicator import (
    All2AllManagerBase,
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group

from vllm_torchtpu.additional_config_flags import (
    MOE_PACKED_DISPATCH_KEY,
    additional_config_bool,
)
from vllm_torchtpu.distributed.hier_reduce_scatter import (
    agreed_refusal_reason,
    moe_combine_reduce_scatter,
)
from vllm_torchtpu.distributed.pcp import get_pcp_world_size
from vllm_torchtpu.layers.adapter import sequence_parallel, small_all_reduce_op
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def moe_collective_group(is_sequence_parallel: bool):
    """The group MoE dispatch and combine run over, or None on a single rank.

    A sequence-parallel layer shards each DP rank's tokens across TP, so its
    all-gather and reduce-scatter run over the EP group (DP * TP). Every other
    layer holds a DP rank's whole step and uses the DP group.
    """
    group = get_ep_group() if is_sequence_parallel else get_dp_group()
    return group if group is not None and group.world_size > 1 else None


class ModelAllReduce(Protocol):
    """A model's own all-reduce for the tensors of one process group.

    Off by default: a model's hooks give one
    (`ModelHooks.get_model_all_reduce`). Every other all-reduce, and every
    model whose hooks give none, keeps vLLM's all-reduce.
    """

    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        """Called once per `load_model` on every rank, after the model loads
        and outside the traced forward pass (it may run collectives).

        Returns the ranks of the one group whose all-reduces `all_reduce`
        serves, or None to decline. If any rank declines, no rank installs
        the implementation.
        """
        ...

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        """`x` all-reduced over the group of `ranks`, or None for vLLM's
        all-reduce. Only called for the group `setup` returned.

        Runs while Dynamo traces the compiled forward pass. vLLM traces it
        once and drops the Dynamo guards (`compilation/shape_variants.py`),
        so the choice between a result and None stays in the compiled graph:
        base it only on what is fixed for the traced program (shape, dtype,
        group), never on tensor values or on state that changes later. It
        also receives the all-reduces of a TP-sharded draft model and of the
        runner itself (`tpu_runner.py`) on that group.
        """
        ...


class _Installed:
    def __init__(self, impl: ModelAllReduce, ranks: Sequence[int]) -> None:
        self.impl = impl
        self.ranks = tuple(int(r) for r in ranks)


_model_all_reduce: _Installed | None = None


def install_model_all_reduce(
    model: torch.nn.Module,
    vllm_config: VllmConfig,
    device: torch.device,
    impl: ModelAllReduce | None,
) -> bool:
    """Install `impl`, the `ModelAllReduce` the loaded model's hooks give
    (`ModelHooks.get_model_all_reduce`), unless it is None; returns whether
    one is in use. Every rank gives the same one; the ranks then agree, so
    every rank installs or none does."""
    global _model_all_reduce
    _model_all_reduce = None
    if impl is None:
        return False
    ranks = impl.setup(model, vllm_config, device)
    reason = agreed_refusal_reason(None if ranks is not None else "setup() declined")
    if reason is not None:
        logger.warning_once(
            "The model's own all-reduce is not installed; vLLM's all-reduce "
            "is used: %s.",
            reason,
        )
        return False
    assert ranks is not None
    _model_all_reduce = _Installed(impl, ranks)
    return True


def installed_model_all_reduce() -> str | None:
    """The class (module and qualified name) of the installed
    `ModelAllReduce`, or None while vLLM's all-reduce serves every group. The
    TPU compile cache key includes it: the compiled programs call it in place
    of vLLM's all-reduce."""
    installed = _model_all_reduce
    if installed is None:
        return None
    cls = type(installed.impl)
    return f"{cls.__module__}.{cls.__qualname__}"


def _packed_dispatch_reason(
    hidden_states: torch.Tensor, router_logits: torch.Tensor
) -> str | None:
    """Why the MoE dispatch cannot gather both inputs in one all-gather."""
    if hidden_states.dim() != 2 or router_logits.dim() != 2:
        return (
            f"hidden states have {hidden_states.dim()} dims and router logits "
            f"{router_logits.dim()}, not 2 each"
        )
    if hidden_states.dtype != router_logits.dtype:
        return (
            f"hidden states are {hidden_states.dtype} and router logits "
            f"{router_logits.dtype}"
        )
    return None


@torch.compiler.assume_constant_result
def _log_unpacked_dispatch(reason: str) -> None:
    """Trace-time log; takes no symbolic values."""
    logger.info_once(
        "%s: the MoE dispatch keeps two all-gathers: %s.",
        MOE_PACKED_DISPATCH_KEY,
        reason,
    )


class TpuNullAll2AllManager(All2AllManagerBase):
    """Probe-only stub; TPU EP dispatch/combine never goes through it."""


def _packs_router_gather(
    hidden_states: torch.Tensor, router_logits: torch.Tensor
) -> bool:
    """Whether a replicated DP dispatch (DP > 1) gathers hidden rows and router
    logits as one packed all-gather: same dtype, 2D, same rows. Lossless, and
    one latency-bound collective instead of two at decode sizes."""
    return (
        hidden_states.dtype == router_logits.dtype
        and hidden_states.dim() == 2
        and router_logits.dim() == 2
        and hidden_states.shape[0] == router_logits.shape[0]
    )


class TpuDeviceCommunicator(DeviceCommunicatorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Ray DP actors share the config, not necessarily the driver's environment.
        self._packed_dispatch = additional_config_bool(
            get_current_vllm_config_or_none(), MOE_PACKED_DISPATCH_KEY
        )
        # TPU performs EP dispatch/combine directly (see dispatch/combine
        # below), not through an all2all manager. The stub only satisfies
        # vLLM's DP>1 + MoE fault-tolerance probe
        # (support_fault_tolerance=False); it is never used for compute.
        if self.use_all2all:
            self.all2all_manager = TpuNullAll2AllManager(self.cpu_group)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # Every TP all-reduce (row-parallel output projections, GDN out-proj,
        # vocab embedding, MoE reduce_results) comes through here. A model's
        # own all-reduce for this group comes first; otherwise the
        # small-collective bridge, which falls back to vLLM's all-reduce.
        installed = _model_all_reduce
        out = None
        if installed is not None and tuple(self.ranks) == installed.ranks:
            out = installed.impl.all_reduce(self.ranks, input_)
        if out is not None:
            return out
        return small_all_reduce_op.all_reduce_or(input_, self.ranks, super().all_reduce)

    def destroy(self) -> None:
        # The installed implementation holds the old engine's setup() state.
        global _model_all_reduce
        _model_all_reduce = None
        super().destroy()

    def _replicated_dp_group(self):
        """The DP group a replicated sequence-parallel step gathers over, or
        None with a single DP engine.

        Refuses prefill context parallelism: each PCP rank holds its own
        tokens, and neither the DP gather nor the combine below covers the
        PCP ranks. The platform refuses sequence-parallel MoE with PCP > 1 at
        startup too; this keeps the replicated form from relying on that.
        """
        if get_pcp_world_size() > 1:
            raise NotImplementedError(
                "A replicated sequence-parallel MoE step does not support "
                "prefill context parallelism (pcp > 1)."
            )
        group = get_dp_group()
        return group if group.world_size > 1 else None

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors=None,
    ):
        if extra_tensors is not None:
            raise NotImplementedError(
                "extra_tensors is not supported by TpuDeviceCommunicator"
            )
        if sequence_parallel.rows_are_replicated(is_sequence_parallel):
            dp_group = self._replicated_dp_group()
            if dp_group is None:
                return hidden_states, router_logits
            if _packs_router_gather(hidden_states, router_logits):
                # One DP all-gather instead of two (each is latency-bound at
                # decode sizes): pack the logits after the hidden columns and
                # split the gathered rows. The values are unchanged.
                width = hidden_states.shape[-1]
                packed = dp_group.all_gather(
                    torch.cat([hidden_states, router_logits], dim=-1), dim=0
                )
                return packed[:, :width], packed[:, width:]
            hidden_states = dp_group.all_gather(hidden_states, dim=0)
            router_logits = dp_group.all_gather(router_logits, dim=0)
            return hidden_states, router_logits
        group = moe_collective_group(is_sequence_parallel)
        if group is None:
            return hidden_states, router_logits
        if self._packed_dispatch:
            reason = _packed_dispatch_reason(hidden_states, router_logits)
            if reason is None:
                # Both gathers as one: per token, the hidden state and its
                # router logits sit side by side in one row, so each rank's
                # rows arrive in the same order as the two separate gathers
                # deliver them.
                width = hidden_states.shape[-1]
                packed = group.all_gather(
                    torch.cat([hidden_states, router_logits], dim=-1), dim=0
                )
                return packed[:, :width].contiguous(), packed[:, width:].contiguous()
            _log_unpacked_dispatch(reason)
        hidden_states = group.all_gather(hidden_states, dim=0)
        router_logits = group.all_gather(router_logits, dim=0)
        return hidden_states, router_logits

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors=None,
    ):
        if extra_tensors is not None:
            raise NotImplementedError(
                "extra_tensors is not supported by TpuDeviceCommunicator"
            )
        if sequence_parallel.rows_are_replicated(is_sequence_parallel):
            dp_group = self._replicated_dp_group()
            if dp_group is None:
                return hidden_states, topk_weights, topk_ids
            hidden_states = dp_group.all_gather(hidden_states, dim=0)
            topk_weights = dp_group.all_gather(topk_weights, dim=0)
            topk_ids = dp_group.all_gather(topk_ids, dim=0)
            return hidden_states, topk_weights, topk_ids
        group = moe_collective_group(is_sequence_parallel)
        if group is None:
            return hidden_states, topk_weights, topk_ids
        hidden_states = group.all_gather(hidden_states, dim=0)
        topk_weights = group.all_gather(topk_weights, dim=0)
        topk_ids = group.all_gather(topk_ids, dim=0)
        return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        group = moe_collective_group(is_sequence_parallel)
        if group is None:
            return hidden_states
        if sequence_parallel.rows_are_replicated(is_sequence_parallel):
            dp_group = self._replicated_dp_group()
            if dp_group is None:
                # Every rank holds every row: sum the expert partials in place.
                return group.all_reduce(hidden_states)
            # This DP engine's rows, summed over the DP ranks of this TP rank,
            # then over TP: the EP-wide sum of the expert partials. (The
            # small reduce-scatter takes only a DP group that is the whole
            # mesh, which needs TP = 1; sequence parallelism needs TP > 1.)
            out = dp_group.reduce_scatter(hidden_states, dim=0)
            return get_tp_group().all_reduce(out)
        if is_sequence_parallel:
            return moe_combine_reduce_scatter(group, hidden_states)
        # DP-only combine: the Pallas reduce-scatter when armed for the DP mesh.
        return small_all_reduce_op.dp_combine_or(
            hidden_states, lambda x: moe_combine_reduce_scatter(group, x)
        )
