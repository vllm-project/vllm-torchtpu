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
"""Bound XLA:CPU memory growth across the kernels' interpret-mode tests.

The PR CPU step runs a whole shard in one pytest process. Every interpret-mode
case leaves its compiled executables in the JAX caches, so the shard's RSS
climbs test by test; past the threshold the caches are dropped and freed
memory is handed back to the OS.
"""

import pytest

from tests.cpu_memory import (
    _CPU_JAX_GROUP_RSS_LIMIT_MIB,
    _current_rss_mib,
    _reclaim_cpu_jax_memory,
)


@pytest.fixture(autouse=True)
def _bound_cpu_jax_memory():
    yield
    if _current_rss_mib() >= _CPU_JAX_GROUP_RSS_LIMIT_MIB:
        _reclaim_cpu_jax_memory()
