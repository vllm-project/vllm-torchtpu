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
"""CPU JAX memory helpers for the megakernel tests (from agentx tests/conftest.py)."""

import os
import sys


def has_tpu_vfio_devices(vfio_dir: str = "/dev/vfio") -> bool:
    """True iff numeric TPU IOMMU groups exist and CPU mode is not forced
    (agentx tests/distributed/tpu_test_utils.py)."""
    env = os.environ
    if env.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        return False
    if env.get("SHAPE", "").strip().lower() == "cpu":
        return False
    try:
        entries = os.listdir(vfio_dir)
    except OSError:
        return False
    return any(entry.isdigit() for entry in entries)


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


def _reclaim_cpu_jax_memory() -> None:
    import gc

    is_cpu = not has_tpu_vfio_devices()
    if is_cpu and "jax" in sys.modules:
        from jax._src import xla_bridge

        if xla_bridge.backends_are_initialized():
            sys.modules["jax"].clear_caches()
    gc.collect()
    if is_cpu:
        _glibc_malloc_trim()
