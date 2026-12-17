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
"""Every test starts and ends with the model plan unbound (its defaults): a
config hook or runner under test binds a profile process-wide.

After every module the JAX caches are cleared and the heap trimmed. A CPU CI
shard runs many of these modules in one pytest process; the interpret-mode
kernels leave their compiled executables in JAX's process-wide caches, and
several modules start an 8-device worker subprocess whose peak adds to what
the parent still holds. The per-test guards in `kernels/` and `megakernel/`
only reclaim past a high-water mark, so without this the parent enters such a
module holding gigabytes of executables no later module uses."""

from collections.abc import Iterator

import pytest

from tests.models.qwen4_exp.experimental.megakernel.cpu_memory import (
    _reclaim_cpu_jax_memory,
    _tune_cpu_malloc,
)


def pytest_configure() -> None:
    _tune_cpu_malloc()


@pytest.fixture(autouse=True)
def _unbound_model_plan():
    from vllm_torchtpu.models.qwen4_exp.experimental import plan

    plan.unbind()
    yield
    plan.unbind()


@pytest.fixture(autouse=True, scope="module")
def _reclaim_cpu_memory_per_module() -> Iterator[None]:
    yield
    _reclaim_cpu_jax_memory()
