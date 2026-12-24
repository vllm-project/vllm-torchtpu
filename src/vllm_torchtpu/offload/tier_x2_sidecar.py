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
"""TIER-X2 sidecars: Raiden's global registry (prefill pod) and host store nodes
(decode pod).

Inert unless ``Q38X2_REGISTRY_PORT``, ``Q38X2_NODES``, or
``Q38X2_NODES_BY_DECODE`` is set in the pod's environment.

- ``Q38X2_REGISTRY_PORT=<port>`` (prefill): run ``global_registry_server`` from
  the installed ``tpu_sync`` wheel.
- ``Q38X2_NODES=<shard>:<bytes>[;<shard>:<bytes>...]`` (decode): run one
  ``kv_cache_host_store_node_main`` per shard lending ``<bytes>`` of host DRAM
  to pool group ``<Q38X2_NODE_GROUP_PREFIX>-<shard>``.
- ``Q38X2_NODES_BY_DECODE=<i>=<spec>|<j>=<spec>`` (multi-decode): assign each
  decode pod its own shards (one store node per shard across all decode pods),
  resolving the pod index from ``Q38X2_DECODE_INDEX``, ``JOBSET_JOB_INDEX``,
  ``PD_DECODE_INDEX``, or the pod hostname ``...-decode-<i>-<pod>[-<suffix>]``.
- ``Q38X2_TPU_SYNC_VERSION``: wait until ``tpu_sync_torch`` matches this version
  before launching sidecars.
- ``Q38X2_NODE_EVICT_SWEEP=1`` (plus ``Q38X2_NODE_EVICT_LOW``,
  ``Q38X2_NODE_EVICT_HIGH``, ``Q38X2_NODE_EVICT_PERIOD_S``,
  ``Q38X2_NODE_STATS_S``, ``Q38X2_NODE_LOG_THRESHOLD``): optional node LRU
  eviction sweep and diagnostics flags.

Standard library only (re-executed standalone with ``python -I`` as a detached
watcher process).
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from typing import Any

REGISTRY_PORT = "Q38X2_REGISTRY_PORT"
NODES = "Q38X2_NODES"
NODE_REGISTRY = "Q38X2_NODE_REGISTRY"
NODE_IP = "Q38X2_NODE_IP"
NODE_GROUP_PREFIX = "Q38X2_NODE_GROUP_PREFIX"
NODE_PORT_BASE = "Q38X2_NODE_PORT_BASE"
TPU_SYNC_VERSION = "Q38X2_TPU_SYNC_VERSION"
NODE_EVICT_SWEEP = "Q38X2_NODE_EVICT_SWEEP"
NODE_EVICT_LOW = "Q38X2_NODE_EVICT_LOW"
NODE_EVICT_HIGH = "Q38X2_NODE_EVICT_HIGH"
NODE_EVICT_PERIOD_S = "Q38X2_NODE_EVICT_PERIOD_S"
NODE_STATS_S = "Q38X2_NODE_STATS_S"
NODE_LOG_THRESHOLD = "Q38X2_NODE_LOG_THRESHOLD"
LOCK_DIR = "Q38X2_LOCK_DIR"
BIN_DIR = "Q38X2_BIN_DIR"
TPU_SYNC_DIR = "Q38X2_TPU_SYNC_DIR"
NODES_BY_DECODE = "Q38X2_NODES_BY_DECODE"
DECODE_INDEX = "Q38X2_DECODE_INDEX"
INDEX_SOURCES = (DECODE_INDEX, "JOBSET_JOB_INDEX", "PD_DECODE_INDEX")

REGISTRY_BIN = ("kv_cache", "global_registry", "global_registry_server")
NODE_BIN = ("store_node", "kv_cache_host_store_node_main")
MEM_EVERY_S = 60.0


def _expand(name: str, value: str, env: Mapping[str, str]) -> str:
    """Expand ``$VAR`` / ``${VAR}`` from ``env``; raise when unset."""

    def sub(m: re.Match[str]) -> str:
        var = m.group(1) or m.group(2)
        if var not in env:
            raise ValueError(
                f"{name}={value!r} names an unset environment variable ({var})"
            )
        return env[var]

    return re.sub(r"\$\{(\w+)\}|\$(\w+)", sub, value)


def parse_nodes(spec: str) -> list[tuple[str, int]]:
    """Parse ``<shard>:<bytes>;...`` -> ``[(shard, bytes)]`` in order."""
    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for item in spec.split(";"):
        shard, sep, size = item.strip().partition(":")
        if not sep or not shard or not size.isdigit() or int(size) <= 0:
            raise ValueError(f"{NODES} entry {item!r} is not <shard>:<bytes>")
        if shard in seen:
            raise ValueError(f"{NODES} names shard {shard!r} twice")
        seen.add(shard)
        out.append((shard, int(size)))
    return out


def parse_nodes_by_decode(spec: str) -> dict[int, str]:
    """Parse ``<i>=<spec>|...`` -> ``{i: spec}``; enforce disjoint shards."""
    rows: dict[int, str] = {}
    seen: set[str] = set()
    for row in spec.split("|"):
        idx, sep, nodes = row.strip().partition("=")
        if not sep or not idx.isdigit():
            raise ValueError(
                f"{NODES_BY_DECODE} row {row!r} is not "
                "<decode index>=<shard>:<bytes>;..."
            )
        i = int(idx)
        if i in rows:
            raise ValueError(f"{NODES_BY_DECODE} names decode {i} twice")
        shards = {s for s, _ in parse_nodes(nodes)}
        overlap = shards & seen
        if overlap:
            raise ValueError(
                f"{NODES_BY_DECODE} gives shard(s) {sorted(overlap)} to two decodes "
                "(one node per shard)"
            )
        seen |= shards
        rows[i] = nodes.strip()
    return rows


def decode_index(env: Mapping[str, str]) -> tuple[int | None, str]:
    """Return ``(decode_index, source)`` or ``(None, reason)`` if unknown."""
    for name in INDEX_SOURCES:
        v = env.get(name, "")
        if v != "":
            if not v.isdigit():
                raise ValueError(f"{name}={v!r} is not a non-negative integer")
            return int(v), name
    host = socket.gethostname()
    m = re.search(r"-decode-(\d+)-\d+(?:-[a-z0-9]+)?$", host)
    if m:
        return int(m.group(1)), f"hostname {host}"
    return (
        None,
        (
            f"none of {', '.join(INDEX_SOURCES)} set and hostname {host!r} "
            "names no decode index"
        ),
    )


def resolve_nodes(env: Mapping[str, str]) -> Mapping[str, str]:
    """Resolve ``Q38X2_NODES_BY_DECODE`` into this pod's ``Q38X2_NODES``."""
    if not env.get(NODES_BY_DECODE):
        return env
    if env.get(NODES):
        raise ValueError(f"set {NODES} or {NODES_BY_DECODE}, not both")
    rows = parse_nodes_by_decode(env[NODES_BY_DECODE])
    i, source = decode_index(env)
    if i is None:
        raise ValueError(
            f"{NODES_BY_DECODE} is set but this pod's decode index is "
            f"unknown ({source})"
        )
    out = dict(env)
    del out[NODES_BY_DECODE]
    if i in rows:
        out[NODES] = rows[i]
    return out


def node_lru_flags(env: Mapping[str, str]) -> list[str]:
    """Optional host store node LRU evict-sweep and stats CLI flags."""
    flags: list[str] = []
    if env.get(NODE_EVICT_SWEEP, "") == "1":
        low = float(env.get(NODE_EVICT_LOW, "0.05"))
        high = float(env.get(NODE_EVICT_HIGH, "0.10"))
        period = float(env.get(NODE_EVICT_PERIOD_S, "1"))
        if not (0.0 <= low <= high <= 1.0) or period <= 0.0:
            raise ValueError(
                f"{NODE_EVICT_SWEEP}: need 0 <= {NODE_EVICT_LOW} <= "
                f"{NODE_EVICT_HIGH} <= 1 and {NODE_EVICT_PERIOD_S} > 0 "
                f"(got {low}, {high}, {period})"
            )
        flags += [
            "--enable_evict_sweep",
            f"--evict_low_watermark={low:g}",
            f"--evict_high_watermark={high:g}",
            f"--evict_sweep_period_s={period:g}",
        ]
    if env.get(NODE_STATS_S):
        stats = float(env[NODE_STATS_S])
        if stats <= 0.0:
            raise ValueError(f"{NODE_STATS_S} must be > 0 (got {stats})")
        flags.append(f"--stats_period_s={stats:g}")
    if env.get(NODE_LOG_THRESHOLD):
        level = int(env[NODE_LOG_THRESHOLD])
        if not 0 <= level <= 3:
            raise ValueError(f"{NODE_LOG_THRESHOLD} must be 0..3 (got {level})")
        flags.append(f"--log_stderr_threshold={level}")
    return flags


def node_commands(
    env: Mapping[str, str], node_bin: str
) -> list[tuple[str, int, list[str]]]:
    """Return ``[(shard, controller_port, argv)]`` for the decode pod's nodes."""
    registry = _expand(NODE_REGISTRY, env.get(NODE_REGISTRY, ""), env)
    ip = _expand(NODE_IP, env.get(NODE_IP, ""), env)
    if not registry or not ip:
        raise ValueError(f"{NODES} needs {NODE_REGISTRY} and {NODE_IP}")
    prefix = env.get(NODE_GROUP_PREFIX, "q38x2")
    base = int(env.get(NODE_PORT_BASE, "31700"))
    lru = node_lru_flags(env)
    out: list[tuple[str, int, list[str]]] = []
    for i, (shard, size) in enumerate(parse_nodes(env[NODES])):
        port = base + i
        out.append(
            (
                shard,
                port,
                [
                    node_bin,
                    f"--job_name=q38x2-node-{shard}",
                    f"--global_registry_address={registry}",
                    f"--kv_pool_group={prefix}-{shard}",
                    f"--store_server_ip={ip}",
                    f"--raiden_controller_port={port}",
                    "--evict_tier=1",
                    f"--dram_budget_bytes={size}",
                    "--parallelism=4",
                    *lru,
                ],
            )
        )
    return out


def _tpu_sync_dir(env: Mapping[str, str] | None = None) -> str:
    import importlib.util

    env_map: Mapping[str, str] = os.environ if env is None else env
    if env_map.get(TPU_SYNC_DIR):
        return env_map[TPU_SYNC_DIR]
    spec = importlib.util.find_spec("tpu_sync")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("tpu_sync is not installed")
    for root in spec.submodule_search_locations:
        if os.path.exists(os.path.join(root, *NODE_BIN)) or os.path.exists(
            os.path.join(root, *REGISTRY_BIN)
        ):
            return root
    raise RuntimeError(
        f"no tpu_sync location holds the TIER-X2 binaries: "
        f"{list(spec.submodule_search_locations)}"
    )


def _tpu_sync_version() -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version("tpu_sync_torch")
    except importlib.metadata.PackageNotFoundError:
        return None


_LOGGED_EXISTING_LOCKS: set[str] = set()


def start_sidecar() -> None:
    """Patch-registry callback for engine_core: start sidecar once if configured."""
    maybe_start()


def maybe_start(env: Mapping[str, str] | None = None) -> bool:
    """Start the pod's sidecar watcher once if requested; raises ValueError on bad
    config."""
    env_map: Mapping[str, str] = os.environ if env is None else env
    if not (
        env_map.get(REGISTRY_PORT) or env_map.get(NODES) or env_map.get(NODES_BY_DECODE)
    ):
        return False
    if env_map.get(NODES_BY_DECODE):
        resolved = resolve_nodes(env_map)
        i, source = decode_index(env_map)
        _say(
            f"Q38X2_SIDECAR decode index {i} from {source}: "
            f"shards {resolved.get(NODES) or 'none'}",
            resolved,
        )
        env_map = resolved
        if not (env_map.get(REGISTRY_PORT) or env_map.get(NODES)):
            _say(
                "Q38X2_SIDECAR no shards for this decode pod (Q38X2_NODES_BY_DECODE)",
                env_map,
            )
            return False
    if env_map.get(REGISTRY_PORT):
        try:
            port = int(env_map[REGISTRY_PORT])
        except ValueError as e:
            raise ValueError(
                f"{REGISTRY_PORT}={env_map[REGISTRY_PORT]!r}: must be a positive port"
            ) from e
        if port <= 0:
            raise ValueError(f"{REGISTRY_PORT}={port}: must be a positive port")
    try:
        return _start(env_map)
    except ValueError:
        raise
    except Exception as e:
        _say(f"Q38X2_SIDECAR not started: {type(e).__name__}: {e}", env_map)
        return False


def _start(env: Mapping[str, str]) -> bool:
    want = env.get(TPU_SYNC_VERSION, "")
    if want:
        have = _tpu_sync_version()
        if have != want:
            _say(
                f"Q38X2_SIDECAR waiting: tpu_sync_torch is {have}, not {want}",
                env,
            )
            return False
    root = _tpu_sync_dir(env)
    if env.get(NODES):
        node_commands(env, os.path.join(root, *NODE_BIN))
    lock = os.path.join(env.get(LOCK_DIR, "/tmp"), "q38x2_sidecar.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        if lock not in _LOGGED_EXISTING_LOCKS:
            _LOGGED_EXISTING_LOCKS.add(lock)
            try:
                with open(lock) as f:
                    holder = f.read().strip() or "unknown"
            except OSError:
                holder = "unknown"
            _say(
                f"Q38X2_SIDECAR skipping start: lock {lock} already held "
                f"by pid {holder}",
                env,
            )
        return False
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
        os.close(fd)
        fd = -1
        out_dir = os.path.join(env.get("CDK_OUTPUT_DIR") or "/tmp", "q38x2")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "sidecar_procs.log")
        with open(out_path, "ab") as out:
            proc = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "--watch", root],
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
                close_fds=True,
            )
    except Exception:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(lock)
        raise
    _say(
        f"Q38X2_SIDECAR watcher pid {proc.pid} started by pid {os.getpid()} "
        f"(tpu_sync {root}; process output {out_path})",
        env,
    )
    return True


def _say(line: str, env: Mapping[str, str] | None = None) -> None:
    env_map: Mapping[str, str] = os.environ if env is None else env
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    text = f"{line} {stamp}"
    sys.stderr.write(text + "\n")
    sys.stderr.flush()
    out = env_map.get("CDK_OUTPUT_DIR")
    if out:
        try:
            os.makedirs(os.path.join(out, "q38x2"), exist_ok=True)
            with open(os.path.join(out, "q38x2", "sidecar.log"), "a") as f:
                f.write(text + "\n")
        except OSError:
            pass


def _install(src: str, name: str, env: Mapping[str, str] | None = None) -> str:
    """Copy a binary with mode 0755 so extracted wheels keep execute permission."""
    env_map: Mapping[str, str] = os.environ if env is None else env
    d = env_map.get(BIN_DIR, "/tmp/q38x2_bin")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, name)
    if not os.path.exists(dst):
        shutil.copyfile(src, dst + ".part")
        os.chmod(dst + ".part", 0o755)
        os.replace(dst + ".part", dst)
    return dst


def _answers(host: str | tuple[str, ...], port: int) -> bool:
    for h in (host,) if isinstance(host, str) else host:
        try:
            with socket.create_connection((h, port), timeout=1.0):
                return True
        except OSError:
            continue
    return False


def _rss_gib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def _fmt_gib(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def _mem_line(nodes: list[tuple[str, subprocess.Popen[Any], dict[str, Any]]]) -> str:
    def meminfo(key: str) -> float | None:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith(key + ":"):
                        return int(line.split()[1]) / 2**20
        except OSError:
            pass
        return None

    def cgroup(name: str) -> float | None:
        for path in (f"/sys/fs/cgroup/{name}", f"/sys/fs/cgroup/memory/{name}"):
            try:
                with open(path) as f:
                    raw = f.read().strip()
                return None if raw == "max" else int(raw) / 2**30
            except (OSError, ValueError):
                continue
        return None

    rss = sum(_rss_gib(p.pid) for _, p, _ in nodes if p.poll() is None)
    current = cgroup("memory.current")
    if current is None:
        current = cgroup("memory.usage_in_bytes")
    limit = cgroup("memory.max")
    if limit is None:
        limit = cgroup("memory.limit_in_bytes")
    return (
        f"Q38X2_MEM nodes_rss_gib={rss:.1f} "
        f"host_memavailable_gib={_fmt_gib(meminfo('MemAvailable'))} "
        f"host_memtotal_gib={_fmt_gib(meminfo('MemTotal'))} "
        f"cgroup_current_gib={_fmt_gib(current)} "
        f"cgroup_max_gib={_fmt_gib(limit)}"
    )


def watch(
    root: str,
    env: Mapping[str, str] | None = None,
    poll_s: float = 1.0,
    stop_after_s: float | None = None,
) -> None:
    """Start registry and/or store nodes and monitor until all exit."""
    env_map: Mapping[str, str] = os.environ if env is None else env
    t0 = time.monotonic()
    procs: list[tuple[str, subprocess.Popen[Any], dict[str, Any]]] = []
    if env_map.get(REGISTRY_PORT):
        port = int(env_map[REGISTRY_PORT])
        reg = _install(
            os.path.join(root, *REGISTRY_BIN), "global_registry_server", env_map
        )
        p = subprocess.Popen(
            [reg, f"--port={port}"], stdin=subprocess.DEVNULL, env=dict(env_map)
        )
        procs.append(
            (
                "registry",
                p,
                {
                    "host": ("127.0.0.1", "::1"),
                    "port": port,
                    "up": False,
                    "t": time.monotonic(),
                },
            )
        )
        _say(f"Q38X2_REGISTRY_START pid={p.pid} port={port}", env_map)
    if env_map.get(NODES):
        node = _install(
            os.path.join(root, *NODE_BIN), "kv_cache_host_store_node_main", env_map
        )
        ip = _expand(NODE_IP, env_map.get(NODE_IP, ""), env_map)
        out_dir = (
            os.path.join(env_map["CDK_OUTPUT_DIR"], "q38x2")
            if env_map.get("CDK_OUTPUT_DIR")
            else None
        )
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        for shard, port, argv in node_commands(env_map, node):
            if out_dir:
                with open(os.path.join(out_dir, f"node_{shard}.log"), "ab") as sink:
                    p = subprocess.Popen(
                        argv,
                        stdin=subprocess.DEVNULL,
                        stdout=sink,
                        stderr=subprocess.STDOUT,
                        env=dict(env_map),
                    )
            else:
                p = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    env=dict(env_map),
                )
            procs.append(
                (
                    shard,
                    p,
                    {"host": ip, "port": port, "up": False, "t": time.monotonic()},
                )
            )
            _say(
                f"Q38X2_NODE_START shard={shard} pid={p.pid} " + " ".join(argv[1:]),
                env_map,
            )
    nodes = [x for x in procs if x[0] != "registry"]
    next_mem = time.monotonic()
    while True:
        live = 0
        for name, p, st in procs:
            if st.get("done"):
                continue
            rc = p.poll()
            if rc is not None:
                st["done"] = True
                kind = "REGISTRY" if name == "registry" else "NODE"
                shard_part = "" if name == "registry" else f"shard={name} "
                _say(
                    f"Q38X2_{kind}_EXIT {shard_part}pid={p.pid} rc={rc} "
                    f"after_s={time.monotonic() - st['t']:.1f} was_up={st['up']}",
                    env_map,
                )
                continue
            live += 1
            if not st["up"] and _answers(st["host"], st["port"]):
                st["up"] = True
                if name == "registry":
                    _say(
                        f"Q38X2_REGISTRY_UP pid={p.pid} port={st['port']} "
                        f"after_s={time.monotonic() - st['t']:.1f}",
                        env_map,
                    )
                else:
                    _say(
                        f"Q38X2_NODE_UP shard={name} pid={p.pid} "
                        f"controller={st['host']}:{st['port']} "
                        f"boot_s={time.monotonic() - st['t']:.1f} "
                        f"rss_gib={_rss_gib(p.pid):.1f}",
                        env_map,
                    )
                    if all(s["up"] or s.get("done") for _, _, s in nodes):
                        up_n = sum(1 for _, _, s in nodes if s["up"])
                        _say(
                            f"Q38X2_NODES_ALL_UP up={up_n} of {len(nodes)} "
                            f"after_s={time.monotonic() - t0:.1f}",
                            env_map,
                        )
        if nodes and time.monotonic() >= next_mem:
            _say(_mem_line(nodes), env_map)
            next_mem = time.monotonic() + MEM_EVERY_S
        if live == 0 or (
            stop_after_s is not None and time.monotonic() - t0 > stop_after_s
        ):
            return
        time.sleep(poll_s)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--watch":
        watch(sys.argv[2])
    else:
        sys.stderr.write("usage: tier_x2_sidecar.py --watch <tpu_sync dir>\n")
        sys.exit(2)
