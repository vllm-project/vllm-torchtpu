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
"""Host variants of the two tensor types Model Runner V2 keeps state in.

V2's ``StagedWriteTensor`` and ``UvaBackedTensor`` put per-request state on the
device: writes are staged on the host and applied by a Triton kernel, or the
device reads pinned host memory directly (UVA). TPU has neither Triton nor UVA,
and the TPU runner builds its model inputs on the host. The variants here keep
the values in plain host memory behind the same attributes and methods, so
V2 code written against the upstream types runs on them unchanged.
"""

from collections.abc import Collection, Sequence

import numpy as np
import torch
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor


class HostBackedTensor(UvaBackedTensor):
    """Host variant of V2's ``UvaBackedTensor``.

    ``np`` is the array callers write. ``gpu`` is the name V2 code reads the
    values from; here it is the same host memory, so no copy is needed.
    """

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype) -> None:
        # No super().__init__(): it allocates the UVA buffer pool.
        self.dtype = dtype
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np: np.ndarray = self.cpu.numpy()
        self.gpu = self.cpu

    def copy_to_uva(self, n: int | None = None) -> torch.Tensor:
        return self.gpu if n is None else self.gpu[:n]


class HostStagedWriteTensor(StagedWriteTensor):
    """Host variant of V2's ``StagedWriteTensor``.

    V2 stages writes because its tensor is on the device. This tensor is on
    the host, so a write lands at once and ``apply_write`` has nothing to do.
    ``gpu`` is the name V2 code reads the values from; ``np`` is the same
    memory as a NumPy array.
    """

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype) -> None:
        # No super().__init__(): it allocates the device tensor and the
        # buffers of staged writes.
        self.num_rows = size if isinstance(size, int) else size[0]
        self.dtype = dtype
        self.device = torch.device("cpu")
        self.gpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.np: np.ndarray = self.gpu.numpy()

    def stage_write(
        self, index: int, start: int, x: Collection[int] | Collection[float]
    ) -> None:
        """Write ``x`` to row ``index`` from column ``start``."""
        n = len(x)
        if n:
            self.np[index, start : start + n] = x

    def stage_write_elem(self, index: int, x: int) -> None:
        """Write ``x`` to element ``index`` of a 1-D tensor."""
        self.np[index] = x

    def apply_write(self) -> None:
        return None

    def clear_staged_writes(self) -> None:
        return None
