# Copyright 2025 Google LLC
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
"""CPU JAX memory helpers for the tests (from agentx tests/conftest.py)."""

import os
import sys

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_RSS_LIMIT_ENV = "VLLM_TPU_CPU_TEST_GROUP_RSS_MIB"
_CPU_JAX_GROUP_RSS_LIMIT_MIB = int(os.environ.get(_RSS_LIMIT_ENV, "2400"))
_MALLOC_TRIM_FN = None
_MALLOC_TRIM_RESOLVED = False


def _glibc_malloc_trim() -> None:
    global _MALLOC_TRIM_FN, _MALLOC_TRIM_RESOLVED
    if not _MALLOC_TRIM_RESOLVED:
        _MALLOC_TRIM_RESOLVED = True
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _MALLOC_TRIM_FN = fn
        except OSError:
            _MALLOC_TRIM_FN = None
    if _MALLOC_TRIM_FN is not None:
        _MALLOC_TRIM_FN(0)


def _current_rss_mib() -> float:
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            parts = statm.read().split()
        return int(parts[1]) * _PAGE_SIZE / (1024 * 1024)
    except (OSError, IndexError, ValueError):
        return 0.0


def _jax_runs_only_on_cpu() -> bool:
    """True iff JAX's backends are initialized and XLA:CPU is the only one;
    never initializes them."""
    if "jax" not in sys.modules:
        return False
    from jax._src import xla_bridge

    if not xla_bridge.backends_are_initialized():
        return False
    return set(xla_bridge.backends()) == {"cpu"}


def _reclaim_cpu_jax_memory() -> None:
    import gc

    cpu_only = _jax_runs_only_on_cpu()
    if cpu_only:
        sys.modules["jax"].clear_caches()
    gc.collect()
    if cpu_only:
        _glibc_malloc_trim()
