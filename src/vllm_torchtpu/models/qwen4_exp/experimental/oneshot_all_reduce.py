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
# pyrefly: ignore-errors
"""One-shot TP all-reduce for small BF16 tensors (VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS).

The served reference's TpuDeviceCommunicator.all_reduce, as this model's
`ModelAllReduce` (distributed/tpu_communicator.py): a TP all-reduce of a BF16
tensor with at most that many rows runs one-shot, an all-gather of every
rank's tensor and a local f32 sum in rank order, which is latency-bound
decode's faster collective. The f32 sum rounds differently from psum (not
bit-identical). Every all-reduce on the TP group reaches it (target model,
TP-sharded draft and runner), as in the reference.
"""

from collections.abc import Sequence

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from . import plan


class OneShotTPAllReduce:
    def __init__(self, max_rows: int) -> None:
        self.max_rows = max_rows
        self._communicator = None

    def setup(self, model, vllm_config, device) -> Sequence[int] | None:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if group.world_size <= 1:
            return None
        self._communicator = group.device_communicator
        return tuple(group.ranks)

    def all_reduce(self, ranks: Sequence[int], x: torch.Tensor) -> torch.Tensor | None:
        if (
            x.dtype == torch.bfloat16
            and x.dim() >= 2
            # Decided without a guard: a symbolic row count that is not provably
            # small takes psum, so the traced graph never branches on it.
            and statically_known_true(x.shape[0] <= self.max_rows)
        ):
            assert self._communicator is not None
            gathered = self._communicator.all_gather(x.unsqueeze(0), dim=0)
            return gathered.float().sum(0).to(x.dtype)
        return None


def model_all_reduce() -> OneShotTPAllReduce | None:
    """The model's all-reduce under VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS, else None."""
    max_rows = plan.value("VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS")
    return OneShotTPAllReduce(max_rows) if max_rows else None
