# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""TPU device communicator for EP across data-parallel engines.

Dispatch gathers tokens across DP ranks that share the same TP rank. Combine
sums those matching-TP partials across DP and returns this DP rank's token
slice. vLLM's existing ``reduce_results`` TP all-reduce remains responsible for
the final TP-side reduction. Callers must pass equal token counts on each DP
rank.
"""

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from vllm.distributed.device_communicators.base_device_communicator import (
    All2AllManagerBase,
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import get_dp_group, get_ep_group

from vllm_torchtpu import envs


class TpuNullAll2AllManager(All2AllManagerBase):
    """Probe-only stub; TPU EP dispatch/combine never goes through it."""


class TpuDeviceCommunicator(DeviceCommunicatorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TPU performs EP dispatch/combine directly (see dispatch/combine
        # below), not through an all2all manager. The stub only satisfies
        # vLLM's DP>1 + MoE fault-tolerance probe
        # (support_fault_tolerance=False); it is never used for compute.
        if self.use_all2all:
            self.all2all_manager = TpuNullAll2AllManager(self.cpu_group)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        """VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS: a TP all-reduce of a BF16 tensor with at
        most that many rows runs one-shot, an all-gather of every rank's tensor and
        a local f32 sum in rank order, which is latency-bound decode's faster
        collective (half the time of psum at 16-64 rows of 2560). The f32 sum
        rounds differently from psum (not bit-identical). With
        VLLM_TPU_TP_ONESHOT_AR_PALLAS the gather is one remote-DMA round (same
        values) when the gathered tensor fits its VMEM budget."""
        max_rows = envs.VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS
        if (
            max_rows
            and self.world_size > 1
            and self.unique_name.split(":")[0] == "tp"
            and input_.dtype == torch.bfloat16
            and input_.dim() >= 2
            # Decided without a guard: a symbolic row count that is not provably
            # small takes psum, so the traced graph never branches on it.
            and statically_known_true(input_.shape[0] <= max_rows)
        ):
            gathered = None
            if envs.VLLM_TPU_TP_ONESHOT_AR_PALLAS:
                from vllm_torchtpu.layers.adapter.custom_ops import (
                    tp_oneshot_all_gather_op as oneshot,
                )

                if oneshot.fits(input_):
                    gathered = oneshot.tp_oneshot_all_gather(input_)
            if gathered is None:
                gathered = self.all_gather(input_.unsqueeze(0), dim=0)
            return gathered.float().sum(0).to(input_.dtype)
        return super().all_reduce(input_)

    def _moe_group(self, is_sequence_parallel: bool):
        group = get_ep_group() if is_sequence_parallel else get_dp_group()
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
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states, router_logits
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
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states, topk_weights, topk_ids
        hidden_states = group.all_gather(hidden_states, dim=0)
        topk_weights = group.all_gather(topk_weights, dim=0)
        topk_ids = group.all_gather(topk_ids, dim=0)
        return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        group = self._moe_group(is_sequence_parallel)
        if group is None:
            return hidden_states
        return group.reduce_scatter(hidden_states, dim=0)
