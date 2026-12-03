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
"""InputBatch sampling-buffer refreshes at one shape per buffer
(`SharedFeatures.sampling_copies_whole`).

`InputBatch._make_sampling_metadata` refreshes its device sampling buffers
(temperature, top_p, top_k, penalties) with `copy_slice`, which writes
``device[:num_reqs].copy_(cpu[:num_reqs])``: a write into a view whose length
is the live request count. TorchTPU runs it as an eager
``copy_ + as_strided_inverse`` program per length, so a served run compiled one
per new request count, each mid-serving. `copy_slice_whole` copies the whole
1-D buffer (one shape) and returns the same ``[:length]`` view: every value a
reader indexes is the one `copy_slice` writes; only slots past ``length``,
which no reader indexes, change.
"""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch


def copy_slice_whole(
    from_tensor: torch.Tensor, to_tensor: torch.Tensor, length: int
) -> torch.Tensor:
    """`copy_slice` that copies a whole 1-D device buffer from its same-shape,
    same-dtype staging tensor; any other pair (a CPU target included) takes
    the shared slice copy."""
    if (
        to_tensor.device.type == "cpu"
        or to_tensor.dim() != 1
        or from_tensor.shape != to_tensor.shape
        or from_tensor.dtype != to_tensor.dtype
    ):
        return to_tensor[:length].copy_(from_tensor[:length], non_blocking=True)
    to_tensor.copy_(from_tensor, non_blocking=True)
    return to_tensor[:length]


def warm_pairs(
    input_batch: "InputBatch",
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """InputBatch's (device, pinned CPU) 1-D sampling buffer pairs that
    `_make_sampling_metadata` refreshes with copy_slice (copy_slice_whole
    with `SharedFeatures.sampling_copies_whole`)."""
    ib = input_batch
    return [
        (ib.temperature, ib.temperature_cpu_tensor),
        (ib.top_p, ib.top_p_cpu_tensor),
        (ib.top_k, ib.top_k_cpu_tensor),
        (ib.frequency_penalties, ib.frequency_penalties_cpu_tensor),
        (ib.presence_penalties, ib.presence_penalties_cpu_tensor),
        (ib.repetition_penalties, ib.repetition_penalties_cpu_tensor),
    ]
