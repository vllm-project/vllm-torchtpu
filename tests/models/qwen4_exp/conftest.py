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
"""Hand XLA:CPU memory back to the OS after every qwen4_exp test module.

A CPU CI shard runs many of these modules in one pytest process. The
interpret-mode kernels leave their compiled executables in the JAX caches, and
several modules start an 8-device worker subprocess (the megakernel modules,
the fused-MoE interpret check) whose peak adds to whatever the parent still
holds. The per-test guards in `kernels/` and `megakernel/` only reclaim past a
high-water mark, so the parent could enter such a module with gigabytes of
stale executables. Dropping them at every module boundary keeps the parent
near its import footprint when the next module starts.
"""

from collections.abc import Iterator

import pytest
from tests.models.qwen4_exp.experimental.megakernel.cpu_memory import (
    _reclaim_cpu_jax_memory,
)


@pytest.fixture(autouse=True, scope="module")
def _reclaim_cpu_memory_per_module() -> Iterator[None]:
    yield
    _reclaim_cpu_jax_memory()
