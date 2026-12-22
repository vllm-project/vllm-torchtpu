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
"""Compile each bucket once per replica, not once per host.

TPU_PRECOMPILE_PEER_REPLAY deals a subgraph's buckets among the ranks of one
host, which share the cache dir. With several hosts, every host compiles every
bucket. Under TPU_PRECOMPILE_REPLICA_SHARE the buckets are dealt over all the
hosts of the world group, and each artifact is sent to the other hosts over a
gloo group: one rank per host, the ranks with the same slot on their host.
The receiving rank writes it under `<cache_hash>/rank_<owner>_<dp>/` on its own
host, where it would be if the owner ran there, so peer replay finds it.

A bucket whose artifact does not arrive gets a `.failed` marker in that dir,
so the ranks waiting for it compile it themselves (see
TpuCompilerAdaptor._replay_from_peer).
"""

import contextlib
import dataclasses
import datetime
import json
import os
import socket
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Floor of the gloo timeout of the artifact groups. A receiver waits in the
# broadcast while the owner compiles its bucket.
_GROUP_TIMEOUT_FLOOR_S = 1800.0
_OK, _MISSING = 1, 0


@dataclasses.dataclass(frozen=True)
class HostLayout:
    """Where each rank of the world group runs."""

    host: int
    slot: int
    num_hosts: int
    ranks_per_host: int
    # columns[s][h]: the world rank in slot `s` on host `h`.
    columns: tuple[tuple[int, ...], ...]


@dataclasses.dataclass(frozen=True)
class ReplicaLayout:
    hosts: HostLayout
    # The gloo group of this rank's column, ordered by host.
    column_group: Any


def host_layout(hostnames: list[str], rank: int) -> HostLayout | None:
    """The layout of a world whose rank `r` runs on `hostnames[r]`, or None.

    Hosts are ordered by their lowest rank, a host's ranks by rank. None
    for one host, or hosts with different rank counts.
    """
    hosts: dict[str, list[int]] = {}
    for r, name in enumerate(hostnames):
        hosts.setdefault(name, []).append(r)
    ranks = list(hosts.values())
    if len(ranks) <= 1 or len({len(r) for r in ranks}) != 1:
        return None
    host = next(h for h, rs in enumerate(ranks) if rank in rs)
    columns = tuple(tuple(rs[s] for rs in ranks) for s in range(len(ranks[0])))
    return HostLayout(
        host=host,
        slot=ranks[host].index(rank),
        num_hosts=len(ranks),
        ranks_per_host=len(ranks[0]),
        columns=columns,
    )


def deal(
    num_buckets: int, num_hosts: int, ranks_per_host: int, max_per_host: int = 0
) -> list[tuple[int, int]]:
    """`(host, slot)` of the owner of each bucket, biggest bucket first.

    Turn `t` gives one bucket to each host, snaking so a host whose bucket is
    big gets a small one next, and uses slot `t` of every host. Each host thus
    compiles about `num_buckets / num_hosts` buckets at once, each on its own
    rank. A positive `max_per_host` caps that: slot `t % max_per_host`, so a
    rank compiles its buckets one after another.
    """
    width = min(ranks_per_host, max_per_host) if max_per_host > 0 else ranks_per_host
    owners = []
    for i in range(num_buckets):
        turn, position = divmod(i, num_hosts)
        host = position if turn % 2 == 0 else num_hosts - 1 - position
        owners.append((host, turn % width))
    return owners


_layout: ReplicaLayout | None = None
_layout_built = False


def replica_layout() -> ReplicaLayout | None:
    """This rank's layout, or None to deal per host. Collective on first call.

    Every rank of the world group must call it at the same point: it gathers
    the host names and creates one gloo group per slot.
    """
    global _layout, _layout_built
    if _layout_built:
        return _layout
    _layout_built = True
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_pp_group, get_world_group

    if not (dist.is_available() and dist.is_initialized()):
        return None
    try:
        world = get_world_group()
        pp_size = get_pp_group().world_size
    except Exception:
        return None
    # Pipeline stages compile different graphs, and new_group needs every
    # rank of the default group.
    if pp_size != 1 or list(world.ranks) != list(range(dist.get_world_size())):
        return None
    hostnames: list[Any] = [None] * world.world_size
    dist.all_gather_object(hostnames, socket.gethostname(), group=world.cpu_group)
    hosts = host_layout(hostnames, world.rank_in_group)
    if hosts is None:
        return None
    timeout = datetime.timedelta(
        seconds=max(_GROUP_TIMEOUT_FLOOR_S, 2 * envs.TPU_PRECOMPILE_PEER_WAIT_S)
    )
    group = None
    for slot, column in enumerate(hosts.columns):
        g = dist.new_group(list(column), timeout=timeout, backend="gloo")
        if slot == hosts.slot:
            group = g
    _layout = ReplicaLayout(hosts=hosts, column_group=group)
    logger.info(
        "Replica-wide precompile: %d hosts x %d ranks, this rank is slot %d of "
        "host %d.",
        hosts.num_hosts,
        hosts.ranks_per_host,
        hosts.slot,
        hosts.host,
    )
    return _layout


def artifact_path(backend: Any, compile_range: Any) -> str | None:
    """Where vLLM's compile cache keeps this rank's artifact of the bucket."""
    compiler = getattr(
        getattr(getattr(backend, "vllm_backend", None), "compiler_manager", None),
        "compiler",
        None,
    )
    cache_dir = getattr(compiler, "cache_dir", None)
    if not cache_dir:
        return None
    key = (
        f"artifact_compile_range_{compile_range.start}_{compile_range.end}"
        f"_subgraph_{backend.piecewise_compile_index}"
    )
    return os.path.join(os.path.normpath(cache_dir), key)


def _split(path: str) -> tuple[str, str, str, str]:
    """`(cache_hash_dir, rank_dir, prefix, key)` of an artifact path."""
    rank_path, key = os.path.split(path)
    rank_path, prefix = os.path.split(rank_path)
    hash_dir, rank_dir = os.path.split(rank_path)
    return hash_dir, rank_dir, prefix, key


def _read_fp(path: str) -> str | None:
    with contextlib.suppress(OSError), open(path + ".fp") as f:
        return f.read().strip()
    return None


def _write(path: str, data: bytes | np.ndarray) -> None:
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(memoryview(data))
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)


def mirror(own_path: str, header: dict[str, Any], data: np.ndarray | None) -> str:
    """Write a peer's artifact (or, with no `data`, a `.failed` marker) under
    the owner's rank dir next to this rank's. Returns the path written."""
    hash_dir, own_rank_dir, prefix, key = _split(own_path)
    rank_dir = header.get("rank_dir") or own_rank_dir
    fp = header.get("fp")
    if header.get("hash") != os.path.basename(hash_dir) or rank_dir == own_rank_dir:
        # Another cache hash compiled another program; still unblock waiters.
        data, rank_dir = None, f"{own_rank_dir}_replica"
    dest_dir = os.path.join(hash_dir, rank_dir, prefix)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, key)
    if data is None:
        _write(dest + ".failed", (fp or "").encode())
        return dest + ".failed"
    if fp is not None:
        _write(dest + ".fp", fp.encode())
    _write(dest, data)
    return dest


@dataclasses.dataclass
class _Bucket:
    backend: Any
    entry: Any
    path: str
    src: int  # world rank of the owner
    ready: threading.Event = dataclasses.field(default_factory=threading.Event)


class _Exchange(threading.Thread):
    """Broadcasts this column's buckets from their owners, in a fixed order
    every rank of the column agrees on, while the main thread replays."""

    def __init__(self, group: Any, rank: int, buckets: list[_Bucket]):
        super().__init__(name="tpu-replica-share", daemon=True)
        self.group, self.rank, self.buckets = group, rank, buckets
        self.error: BaseException | None = None

    def _payload(self, b: _Bucket) -> tuple[bytes, np.ndarray | None]:
        hash_dir, rank_dir, _, _ = _split(b.path)
        header = {
            "hash": os.path.basename(hash_dir),
            "rank_dir": rank_dir,
            "fp": _read_fp(b.path),
        }
        data = None
        with contextlib.suppress(OSError):
            data = np.fromfile(b.path, dtype=np.uint8)
        return json.dumps(header).encode(), data

    def _one(self, b: _Bucket) -> None:
        import torch.distributed as dist

        meta = torch.zeros(3, dtype=torch.int64)
        header = data = None
        if b.src == self.rank:
            b.ready.wait()
            header, data = self._payload(b)
            meta[:] = torch.tensor(
                [_OK if data is not None else _MISSING, len(header), _size(data)]
            )
        dist.broadcast(meta, src=b.src, group=self.group)
        status, header_len, data_len = (int(x) for x in meta)
        start = time.monotonic()
        if b.src == self.rank:
            buf = np.frombuffer(header, dtype=np.uint8).copy()
            if data is not None:
                buf = np.concatenate([buf, data])
        else:
            buf = np.empty(header_len + data_len, dtype=np.uint8)
        dist.broadcast(torch.from_numpy(buf), src=b.src, group=self.group)
        if b.src == self.rank:
            return
        info = json.loads(buf[:header_len].tobytes())
        dest = mirror(b.path, info, buf[header_len:] if status == _OK else None)
        logger.info(
            "Replica-wide precompile: received %s (%.1f MB) from rank %d in %.1f s",
            dest,
            data_len / 2**20,
            b.src,
            time.monotonic() - start,
        )

    def run(self) -> None:
        remaining = list(self.buckets)
        try:
            while remaining:
                self._one(remaining[0])
                remaining.pop(0)
        except BaseException as e:
            self.error = e
            logger.warning(
                "Replica-wide precompile: exchange failed, compiling the rest "
                "of this column's buckets on each host: %s",
                e,
            )
            for b in remaining:
                if b.src != self.rank:
                    with contextlib.suppress(OSError):
                        mirror(b.path, {}, None)


def _size(data: np.ndarray | None) -> int:
    return 0 if data is None else int(data.size)


def compile_ranges(
    pairs: list[tuple[Any, Any]],
    compile_entry: Callable[[Any, Any], None],
    layout: ReplicaLayout | None = None,
    run_id: str | None = None,
) -> bool:
    """Compile `pairs` with one owner per bucket in the replica. False when
    the layout or a cache dir is unknown: the caller deals per host."""
    from vllm_torchtpu.compilation.tpu_compiler import wait_for_peer_artifact

    entries = [(b, e) for b, e in pairs if not e.compiled]
    paths = [artifact_path(b, e.compile_range) for b, e in entries]
    if not entries or any(p is None for p in paths):
        return False
    layout = layout or replica_layout()
    if layout is None:
        return False
    hosts = layout.hosts
    order = sorted(range(len(entries)), key=lambda i: -entries[i][1].compile_range.end)
    owners = deal(
        len(order),
        hosts.num_hosts,
        hosts.ranks_per_host,
        envs.TPU_PRECOMPILE_MAX_COMPILES_PER_HOST,
    )
    me = hosts.columns[hosts.slot][hosts.host]
    buckets, mine, others = [], [], []
    for i, (host, slot) in zip(order, owners):
        backend, entry = entries[i]
        path = paths[i]
        assert path is not None
        b = _Bucket(backend, entry, path, src=hosts.columns[slot][host])
        size = entry.compile_range.end
        if slot == hosts.slot:
            buckets.append((size, b))
        (mine if b.src == me else others).append((size, b))
    # Smallest first: those finish compiling first.
    column = [b for _, b in sorted(buckets, key=lambda sb: sb[0])]
    exchange = _Exchange(layout.column_group, me, column)
    exchange.start()
    try:
        for n, (_, b) in enumerate(mine):
            try:
                compile_entry(b.backend, b.entry)
            except BaseException:
                # This rank stops here: unblock the ranks waiting for the
                # buckets it will not compile, on this host and the others.
                for _, left in mine[n:]:
                    if not os.path.exists(left.path + ".failed"):
                        with contextlib.suppress(OSError):
                            _write(left.path + ".failed", b"")
                raise
            finally:
                b.ready.set()
        with wait_for_peer_artifact(envs.TPU_PRECOMPILE_PEER_WAIT_S, run_id=run_id):
            for _, b in sorted(others, key=lambda sb: sb[0]):
                compile_entry(b.backend, b.entry)
    finally:
        for _, b in mine:
            b.ready.set()
        exchange.join()
    return True
