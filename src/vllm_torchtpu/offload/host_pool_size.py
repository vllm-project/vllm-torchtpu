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
"""Host memory figures for sizing and checking the Raiden host KV pool.

Every worker pins its share of the pool when it registers with the offload
controller, which happens after warm-up, when worker heaps are at their peak.
A pool that does not fit gets the container OOM-killed with no trace. This
module reads how much host memory is left at that moment, with fallbacks for
hosts that hide parts of the cgroup interface:

- limit: cgroup v2 ``memory.max``, else cgroup v1 ``memory.limit_in_bytes``,
  else ``MemTotal`` from ``/proc/meminfo``. A cgroup limit above ``MemTotal``
  (or "max") counts as no limit. ``host_memory_limit_bytes`` lowers it.
- in use (in the scope of the limit): for a cgroup limit (or
  ``host_memory_limit_bytes``), the container's non-reclaimable bytes (v2
  ``memory.stat`` anon + shmem, v1 total_rss + total_shmem), else its
  ``memory.current`` / ``memory.usage_in_bytes`` (for an active cgroup limit;
  which also counts the page cache, so it errs low on what is left), else the
  anon + shmem RSS of the processes in this cgroup. For the ``MemTotal``
  limit (or ``host_memory_limit_bytes`` when container usage is unreadable),
  ``MemTotal - MemAvailable``, else the same process sum.
- available = limit - in use, never above the host's ``MemAvailable``: other
  tenants of the host count even when the container limit would allow more.

The pool may then take ``available - headroom``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any

GIB = 1 << 30

AUTO = "auto"
HEADROOM_KEY = "host_pool_headroom_gib"
DEFAULT_HEADROOM_GIB = 20.0
MAX_BYTES_KEY = "host_pool_max_bytes"
LIMIT_BYTES_KEY = "host_memory_limit_bytes"
FIT_CHECK_KEY = "host_pool_fit_check"
FIT_CHECK_MODES = ("off", "warn", "error")

_CGROUP_DIR = "/sys/fs/cgroup"
_PROC_DIR = "/proc"
# cgroup v1 reports "no limit" as a huge page-aligned number.
_V1_UNLIMITED = 1 << 60


@dataclass(frozen=True)
class HostMemory:
    """Host memory left for the pool, with where each figure came from."""

    limit: int
    limit_source: str
    in_use: int
    in_use_source: str
    # The host's MemAvailable, None when /proc/meminfo lacks it.
    host_available: int | None

    @property
    def available(self) -> int:
        left = self.limit - self.in_use
        if self.host_available is not None:
            left = min(left, self.host_available)
        return max(left, 0)

    def describe(self) -> str:
        host = (
            f"{self.host_available / GIB:.1f} GiB"
            if self.host_available is not None
            else "unknown"
        )
        return (
            f"available {self.available / GIB:.1f} GiB = min(limit "
            f"{self.limit / GIB:.1f} GiB ({self.limit_source}) - in use "
            f"{self.in_use / GIB:.1f} GiB ({self.in_use_source}), host "
            f"MemAvailable {host})"
        )


def _read_text(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _read_stat(path: str) -> dict[str, int]:
    text = _read_text(path)
    stats: dict[str, int] = {}
    if text is None:
        return stats
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        try:
            stats[key] = int(value)
        except ValueError:
            continue
    return stats


def read_meminfo(proc_dir: str = _PROC_DIR) -> dict[str, int]:
    """/proc/meminfo in bytes."""
    text = _read_text(os.path.join(proc_dir, "meminfo"))
    info: dict[str, int] = {}
    if text is None:
        return info
    for line in text.splitlines():
        match = re.match(r"(\w+):\s+(\d+)(?:\s+kB)?", line)
        if match:
            value = int(match.group(2))
            info[match.group(1)] = value * 1024 if "kB" in line else value
    return info


def _cgroup_v2(cgroup_dir: str) -> tuple[int | None, int | None, str]:
    """(limit, in use, in-use source) of a cgroup v2 directory."""
    raw = _read_text(os.path.join(cgroup_dir, "memory.max"))
    if raw is None or raw.strip() == "max":
        return None, None, ""
    try:
        limit = int(raw.strip())
    except ValueError:
        return None, None, ""
    stats = _read_stat(os.path.join(cgroup_dir, "memory.stat"))
    if "anon" in stats and "shmem" in stats:
        return limit, stats["anon"] + stats["shmem"], "cgroup memory.stat anon+shmem"
    current = _read_int(os.path.join(cgroup_dir, "memory.current"))
    if current is not None:
        return limit, current, "cgroup memory.current"
    return limit, None, ""


def _cgroup_v1(cgroup_dir: str) -> tuple[int | None, int | None, str]:
    """(limit, in use, in-use source) of a cgroup v1 memory controller,
    mounted at ``<dir>/memory`` or at ``<dir>`` itself."""
    for base in (os.path.join(cgroup_dir, "memory"), cgroup_dir):
        limit = _read_int(os.path.join(base, "memory.limit_in_bytes"))
        if limit is None:
            continue
        if limit >= _V1_UNLIMITED:
            return None, None, ""
        stats = _read_stat(os.path.join(base, "memory.stat"))
        for rss, shmem in (("total_rss", "total_shmem"), ("rss", "shmem")):
            if rss in stats and shmem in stats:
                return limit, stats[rss] + stats[shmem], f"cgroup v1 {rss}+{shmem}"
        usage = _read_int(os.path.join(base, "memory.usage_in_bytes"))
        if usage is not None:
            return limit, usage, "cgroup v1 memory.usage_in_bytes"
        return limit, None, ""
    return None, None, ""


def cgroup_process_rss(proc_dir: str = _PROC_DIR) -> int | None:
    """Anon + shmem RSS summed over the processes in this process's cgroup
    (this container), or None when /proc cannot tell."""
    own = _read_text(os.path.join(proc_dir, "self", "cgroup"))
    if own is None:
        return None
    try:
        pids = [p for p in os.listdir(proc_dir) if p.isdigit()]
    except OSError:
        return None
    total = 0
    found = False
    for pid in pids:
        if _read_text(os.path.join(proc_dir, pid, "cgroup")) != own:
            continue
        status = _read_text(os.path.join(proc_dir, pid, "status"))
        if status is None:
            continue
        for line in status.splitlines():
            key, _, value = line.partition(":")
            if key in ("RssAnon", "RssShmem"):
                parts = value.split()
                if parts:
                    total += int(parts[0]) * 1024
                    found = True
    return total if found else None


def _cgroup_in_use(cgroup_dir: str, proc_dir: str) -> tuple[int | None, str]:
    """Container non-reclaimable bytes (anon + shmem), independent of limits."""
    stats = _read_stat(os.path.join(cgroup_dir, "memory.stat"))
    if "anon" in stats and "shmem" in stats:
        total = stats["anon"] + stats["shmem"]
        if total > 0:
            return total, "cgroup memory.stat anon+shmem"
        rss_fallback = cgroup_process_rss(proc_dir)
        if rss_fallback is not None and rss_fallback > 0:
            return rss_fallback, "cgroup processes RssAnon+RssShmem"
        return total, "cgroup memory.stat anon+shmem"
    for base in (os.path.join(cgroup_dir, "memory"), cgroup_dir):
        v1_stats = _read_stat(os.path.join(base, "memory.stat"))
        for rss, shmem in (("total_rss", "total_shmem"), ("rss", "shmem")):
            if rss in v1_stats and shmem in v1_stats:
                total = v1_stats[rss] + v1_stats[shmem]
                if total > 0:
                    return total, f"cgroup v1 {rss}+{shmem}"
                rss_fallback = cgroup_process_rss(proc_dir)
                if rss_fallback is not None and rss_fallback > 0:
                    return rss_fallback, "cgroup processes RssAnon+RssShmem"
                return total, f"cgroup v1 {rss}+{shmem}"
    rss_sum = cgroup_process_rss(proc_dir)
    if rss_sum is not None:
        return rss_sum, "cgroup processes RssAnon+RssShmem"
    return None, ""


def read_host_memory(
    cgroup_dir: str = _CGROUP_DIR,
    proc_dir: str = _PROC_DIR,
    limit_override: int | None = None,
) -> HostMemory | None:
    """What is left for the pool now; None when nothing is readable."""
    meminfo = read_meminfo(proc_dir)
    mem_total = meminfo.get("MemTotal")
    mem_available = meminfo.get("MemAvailable")

    limit, in_use, in_use_source = _cgroup_v2(cgroup_dir)
    limit_source = "cgroup memory.max"
    if limit is None:
        limit, in_use, in_use_source = _cgroup_v1(cgroup_dir)
        limit_source = "cgroup v1 memory.limit_in_bytes"
    if limit is not None and mem_total is not None and limit >= mem_total:
        limit = None
    if limit is not None:
        if in_use is None:
            in_use = cgroup_process_rss(proc_dir)
            in_use_source = "cgroup processes RssAnon+RssShmem"
    elif mem_total is not None:
        limit, limit_source = mem_total, "MemTotal"
        if mem_available is not None:
            in_use = mem_total - mem_available
            in_use_source = "MemTotal-MemAvailable"
        else:
            in_use = cgroup_process_rss(proc_dir)
            in_use_source = "cgroup processes RssAnon+RssShmem"
    if (
        limit_override is not None
        and limit_override > 0
        and (limit is None or limit_override < limit)
    ):
        limit, limit_source = limit_override, LIMIT_BYTES_KEY
        if in_use is None or in_use_source == "MemTotal-MemAvailable":
            cg_in_use, cg_source = _cgroup_in_use(cgroup_dir, proc_dir)
            if cg_in_use is not None:
                in_use, in_use_source = cg_in_use, cg_source
    if limit is None or in_use is None:
        return None
    return HostMemory(limit, limit_source, in_use, in_use_source, mem_available)


@dataclass(frozen=True)
class PoolSizeConfig:
    """The host-pool keys of kv_connector_extra_config."""

    auto: bool
    fixed_bytes: int | None
    headroom_bytes: int
    max_bytes: int | None
    limit_bytes: int | None
    # None keeps the legacy cgroup-v2 check (check_host_pool_fits_cgroup).
    fit_check: str | None


def _positive_int(extra: dict[str, Any], key: str) -> int | None:
    value = extra.get(key)
    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"kv_connector_extra_config.{key} must be an integer, got {value!r}"
        ) from None
    if number <= 0:
        raise ValueError(
            f"kv_connector_extra_config.{key} must be positive, got {value!r}"
        )
    return number


def parse_pool_size_config(extra: dict[str, Any]) -> PoolSizeConfig:
    raw = extra.get("cpu_bytes_to_use")
    if not raw:
        raise ValueError(
            "cpu_bytes_to_use must be specified in "
            "kv_connector_extra_config (--kv-offloading-size)"
        )
    auto = isinstance(raw, str) and raw.strip().lower() == AUTO
    if auto:
        fixed = None
    else:
        try:
            fixed = int(raw)
        except (TypeError, ValueError):
            raise ValueError(
                'kv_connector_extra_config.cpu_bytes_to_use must be an integer '
                f'or "{AUTO}", got {raw!r}'
            ) from None
    headroom = extra.get(HEADROOM_KEY, DEFAULT_HEADROOM_GIB)
    try:
        headroom_gib = float(headroom)
    except (TypeError, ValueError):
        raise ValueError(
            f"kv_connector_extra_config.{HEADROOM_KEY} must be a number, "
            f"got {headroom!r}"
        ) from None
    if headroom_gib < 0:
        raise ValueError(f"kv_connector_extra_config.{HEADROOM_KEY} must be >= 0")
    fit = extra.get(FIT_CHECK_KEY)
    if fit is not None:
        fit = str(fit).strip().lower()
        if fit not in FIT_CHECK_MODES:
            raise ValueError(
                f"kv_connector_extra_config.{FIT_CHECK_KEY} must be one of "
                f"{FIT_CHECK_MODES}, got {extra.get(FIT_CHECK_KEY)!r}"
            )
    return PoolSizeConfig(
        auto=auto,
        fixed_bytes=fixed,
        headroom_bytes=int(headroom_gib * GIB),
        max_bytes=_positive_int(extra, MAX_BYTES_KEY),
        limit_bytes=_positive_int(extra, LIMIT_BYTES_KEY),
        fit_check=fit,
    )


@dataclass(frozen=True)
class AutoPoolSize:
    pool_bytes: int  # what this engine may pin, before rounding to blocks
    budget_bytes: int  # available - headroom, for the whole host
    capped: bool


def auto_pool_bytes(
    memory: HostMemory,
    *,
    headroom_bytes: int,
    max_bytes: int | None,
    engines_on_host: int = 1,
) -> AutoPoolSize:
    """Pool bytes for one engine: (available - headroom) / engines on this
    host, at most `max_bytes`.

    The engine's workers then split it evenly: each pins capacity x its own
    bytes per block, which together are the pool. Dividing by the engines on
    the host (local DP replicas) errs low when another engine already pinned
    its pool (counted in use and divided again), never high.
    """
    budget = max(memory.available - headroom_bytes, 0)
    pool = budget // max(engines_on_host, 1)
    capped = max_bytes is not None and pool > max_bytes
    if capped:
        assert max_bytes is not None
        pool = max_bytes
    return AutoPoolSize(pool, budget, capped)


def check_pool_fits(
    pool_bytes: int,
    memory: HostMemory | None,
    *,
    headroom_bytes: int,
    mode: str,
) -> str | None:
    """None when the pool fits (or cannot be checked), else the reason.

    Raises ValueError in mode "error"; the caller logs the reason in "warn".
    """
    if mode == "off" or memory is None:
        return None
    budget = memory.available - headroom_bytes
    if pool_bytes <= budget:
        return None
    reason = (
        f"TPURaidenOffloadingConnector: the host pool does not fit: pinning "
        f"{pool_bytes / GIB:.1f} GiB exceeds {max(budget, 0) / GIB:.1f} GiB "
        f"({memory.describe()}, minus {headroom_bytes / GIB:.1f} GiB "
        f"{HEADROOM_KEY}); lower cpu_bytes_to_use (--kv-offloading-size) or "
        f'set it to "{AUTO}"'
    )
    if mode == "error":
        raise ValueError(reason)
    return reason


# -- scheduler -> worker hand-off of the auto size -----------------------------

# Set at import, early in every process: a pool file older than this was left
# by an earlier server and is ignored.
PROCESS_T0 = time.time()


def pool_file_path(job_name: str, port: int) -> str:
    """Where the scheduler publishes the auto size for this engine's workers
    (same host: the engine is single-host when the size is auto)."""
    base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", job_name)
    return os.path.join(base, f"raiden_pool_{safe}_{port}.json")


def write_pool_file(path: str, payload: dict[str, Any]) -> None:
    payload = {**payload, "written_at": time.time(), "pid": os.getpid()}
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def read_pool_file(
    path: str, *, not_before: float, world_size: int
) -> dict[str, Any] | None:
    """The scheduler's payload, or None while it is missing or stale."""
    text = _read_text(path)
    if text is None:
        return None
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if float(payload.get("written_at", 0.0)) < not_before:
        return None
    if int(payload.get("world_size", -1)) != world_size:
        raise ValueError(
            f"TPURaidenOffloadingConnector: pool file {path} is for world size "
            f"{payload.get('world_size')}, this engine has {world_size}"
        )
    return payload
