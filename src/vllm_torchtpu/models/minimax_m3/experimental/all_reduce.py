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
"""The MiniMax M3 TP all-reduce: the served reference's Pallas / QAR
all-reduce (collectives.pallas_all_reduce, TPU_TP_PALLAS_ALL_REDUCE_*),
supplied to the shared communicator through `SupportsModelAllReduce` (the
reference patched TpuDeviceCommunicator.all_reduce instead). Armed at the
same point of load_model as in the reference."""

from collections.abc import Sequence

import torch
from vllm.config import VllmConfig
from vllm.distributed import parallel_state

from vllm_torchtpu.models.minimax_m3.experimental import envs
from vllm_torchtpu.models.minimax_m3.experimental.collectives import (
    pallas_all_reduce,
)


class MiniMaxPallasAllReduce:
    def setup(
        self, model: torch.nn.Module, vllm_config: VllmConfig, device: torch.device
    ) -> Sequence[int] | None:
        hidden = vllm_config.model_config.get_hidden_size()
        if not pallas_all_reduce.arm(hidden, device):
            return None
        return tuple(parallel_state.get_tp_group().ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        return pallas_all_reduce.all_reduce(ranks, x)


def model_all_reduce() -> MiniMaxPallasAllReduce | None:
    """The model's all-reduce when TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0."""
    if envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0:
        return MiniMaxPallasAllReduce()
    return None
