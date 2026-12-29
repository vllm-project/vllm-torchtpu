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
"""Records the aten ops that a block of code dispatches, for tests that pin
which ops a code path runs.

Both users of RecordAtenOps override `record`: _RecordOpShapes in
tests/spec_decode/test_eagle3.py records each op with the shapes and dtypes
of its tensors, and _DeviceOps in tests/runner/test_vllm_v1_gpu_input_batch.py
records only the ops that touch a tensor on one device. To record op names
only, use RecordOps from tests/dispatch_test_utils.py.
"""

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class RecordAtenOps(TorchDispatchMode):
    """Records the aten ops dispatched while active, in order, in `ops`.

    By default an op is recorded by name (`str(func.overloadpacket)`, such as
    `"aten.add"`). A subclass overrides `record` to record something else or to
    skip ops.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ops: list[Any] = []

    def record(self, func, tensors: list[torch.Tensor]) -> Any:
        """Returns what `ops` gets for `func`, whose tensor inputs and outputs
        are `tensors`, or None to skip the op."""
        return str(func.overloadpacket)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tensors = [
            t
            for t in torch.utils._pytree.tree_leaves((args, kwargs, out))
            if isinstance(t, torch.Tensor)
        ]
        entry = self.record(func, tensors)
        if entry is not None:
            self.ops.append(entry)
        return out
