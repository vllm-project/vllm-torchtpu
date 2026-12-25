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
"""Skips for tests of what the TPU chip they run on does not support."""

import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import tpu_info

# No kernel that holds fp4 (float4_e2m1fn) values compiles on these chips.
# Listed by chip because JAX has no query for it: TpuInfo.is_matmul_supported
# names no fp4 pair on any chip, including the ones fp4 kernels run on.
_CHIPS_WITHOUT_NATIVE_FP4 = frozenset({pltpu.ChipVersion.TPU_V6E})


def skip_without_native_fp4() -> None:
    """Skips the calling test on a chip that has no native fp4.

    Resolves the chip without opening the TPU, so a test whose engine runs in
    other processes can call it. A chip it cannot tell runs the test.
    """
    chip = tpu_info.get_chip_version()
    if chip in _CHIPS_WITHOUT_NATIVE_FP4:
        pytest.skip(f"TPU {chip} has no native fp4 (float4_e2m1fn)")
