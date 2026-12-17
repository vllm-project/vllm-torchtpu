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

import contextlib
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
# Applied in isolated CPU subprocess env (before glibc initializes arenas) and
# via `mallopt` in `_tune_cpu_malloc`, matching `tests/megakernel/conftest.py`.
_CPU_MALLOC_ENV: dict[str, str] = {
    "MALLOC_ARENA_MAX": "4",
    "MALLOC_MMAP_THRESHOLD_": str(256 * 1024),
    "MALLOC_TRIM_THRESHOLD_": str(256 * 1024),
}
# glibc `mallopt` parameter for each `_CPU_MALLOC_ENV` variable.
_MALLOPT_PARAM = {
    "MALLOC_ARENA_MAX": -8,  # M_ARENA_MAX
    "MALLOC_MMAP_THRESHOLD_": -3,  # M_MMAP_THRESHOLD
    "MALLOC_TRIM_THRESHOLD_": -1,  # M_TRIM_THRESHOLD
}
_MALLOC_TRIM_FN = None
_MALLOC_TRIM_RESOLVED = False
_MALLOC_TUNED = False


def _tune_cpu_malloc() -> None:
    """Cap glibc malloc arena bloat and dynamic mmap-threshold growth on Linux.

    XLA:CPU compiles Pallas-interpret kernels on worker threads; without this,
    glibc spawns per-thread arenas and raises ``M_MMAP_THRESHOLD`` up to 32 MiB,
    trapping >1 GiB of freed compilation buffers across serial CPU tests.
    glibc already applied a variable that is in ``os.environ`` at startup, so its
    ``mallopt`` call is skipped to keep the caller's value.
    """
    global _MALLOC_TUNED
    if _MALLOC_TUNED or sys.platform != "linux" or has_tpu_vfio_devices():
        return
    _MALLOC_TUNED = True
    with contextlib.suppress(OSError, AttributeError):
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        for name, value in _CPU_MALLOC_ENV.items():
            if name not in os.environ:
                libc.mallopt(_MALLOPT_PARAM[name], int(value))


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
