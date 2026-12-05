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
"""The chip check of the kernels' admission predicates."""

import jax
from jax.experimental.pallas import tpu as pltpu


def is_tpu7x() -> bool:
    """Whether this process runs on TPU v7, where the kernels were measured.

    Reads only static facts, so it is safe while tracing.
    """
    return (
        jax.default_backend() == "tpu"
        and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
    )
