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
"""TPU physical tensor layout transfer helpers."""

from __future__ import annotations

import torch


def to_row_major(
    tensor: torch.Tensor, *, device: torch.device | None = None
) -> torch.Tensor:
    """Materializes a 2D tensor on ``device`` with row-major ``{1, 0}`` layout.

    ``LayoutContext`` hooks host->device transfers only, so a device tensor
    makes one round trip through CPU while a CPU tensor uploads directly.
    """
    target = tensor.device if device is None else device
    if target.type != "tpu":
        return tensor.to(target)
    from torch_tpu._internal.compile import tpu_torch_compile as ttc
    from torch_tpu._internal.device_utils.annotations import LayoutContext, TpuLayout

    _, tiles, elem_bits = ttc.get_default_layout(tensor.dtype, tensor.shape)
    row_major = TpuLayout(
        minor_to_major=[1, 0], tiles=tiles, element_size_in_bits=elem_bits
    )
    host = tensor if tensor.device.type == "cpu" else tensor.cpu()
    with LayoutContext(row_major):
        return host.to(target)
