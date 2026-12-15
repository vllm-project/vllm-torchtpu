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

import ctypes
import gc
import os

import pytest

_RSS_LIMIT_MIB = 2400


def _rss_mib() -> float:
    with open("/proc/self/statm", encoding="ascii") as statm:
        pages = int(statm.read().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)


@pytest.fixture(autouse=True)
def _bound_cpu_jax_memory():
    yield
    if _rss_mib() < _RSS_LIMIT_MIB:
        return
    import jax

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
