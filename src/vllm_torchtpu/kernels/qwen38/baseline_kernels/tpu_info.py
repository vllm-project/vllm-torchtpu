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
"""Host-safe TPU device record for the copied kernels (q38jax addition)."""

from __future__ import annotations

from jax._src.pallas.mosaic import tpu_info as _tpu_info_mod
from jax.experimental.pallas import tpu as pltpu


def tpu_info():
    """The device record, or TPU7x's when compiling on a CPU host against a TPU
    target."""
    if _tpu_info_mod.is_tpu_device():
        return pltpu.get_tpu_info()
    return _tpu_info_mod.get_tpu_info_for_chip(_tpu_info_mod.ChipVersion.TPU_7X, 1)
