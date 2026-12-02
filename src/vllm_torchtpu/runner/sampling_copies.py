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

import torch

# InputBatch's (device, pinned CPU) 1-D sampling buffer pairs that
# `_make_sampling_metadata` refreshes with copy_slice.
SAMPLING_COPY_PAIRS = (
    ("temperature", "temperature_cpu_tensor"),
    ("top_p", "top_p_cpu_tensor"),
    ("top_k", "top_k_cpu_tensor"),
    ("frequency_penalties", "frequency_penalties_cpu_tensor"),
    ("presence_penalties", "presence_penalties_cpu_tensor"),
    ("repetition_penalties", "repetition_penalties_cpu_tensor"),
)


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


def install() -> bool:
    """Point the in-tree InputBatch's `copy_slice` at `copy_slice_whole`
    (process-global, idempotent). Returns False if the InputBatch no longer
    imports copy_slice."""
    from vllm_torchtpu.runner.vllm_v1.worker import gpu_input_batch

    if not hasattr(gpu_input_batch, "copy_slice"):
        return False
    gpu_input_batch.copy_slice = copy_slice_whole
    return True


def warm_pairs(input_batch: object) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """`input_batch`'s (device, CPU) sampling buffer pairs that exist."""
    pairs = [
        (getattr(input_batch, dev, None), getattr(input_batch, cpu, None))
        for dev, cpu in SAMPLING_COPY_PAIRS
    ]
    return [
        (d, c)
        for d, c in pairs
        if isinstance(d, torch.Tensor) and isinstance(c, torch.Tensor)
    ]
