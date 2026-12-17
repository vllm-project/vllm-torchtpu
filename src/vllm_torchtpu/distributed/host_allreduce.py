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
"""Element-wise max of a short int64 vector across the ranks of a CPU group.

The EP-DP lockstep runs one all-reduce of a handful of integers per engine step
(`TPUModelRunner._dp_coordinated_step`). Over vLLM's gloo CPU group that is a
ring of loopback TCP exchanges on the serving thread of every rank. When all
ranks share a host, each rank instead writes its vector into its own row of a
shared memory block and reads every other row. When the group spans hosts,
each host reduces that way, its lowest rank exchanges the host's result with
the other hosts' lowest ranks over the group, and publishes the group-wide
result in the host's block (`MultiHostMaxAllReduce`).

Rows are double-buffered by step parity: a rank can only start step g + 2 once
every rank has written step g + 1, which each did after reading step g. A rank
publishes its step after its values and readers load the step first; that
order holds without fences only under x86's store and load ordering, so other
CPUs keep the gloo path (`memory_order_ok`).
"""

from __future__ import annotations

import mmap
import os
import platform
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

_SPIN_S = 1e-3
_SLEEP_S = 50e-6


def memory_order_ok() -> bool:
    """Whether this CPU's store and load ordering is what the protocol needs."""
    return platform.machine() in ("x86_64", "AMD64")


def node_ranks(group: dist.ProcessGroup) -> list[list[int]]:
    """The group's ranks partitioned by host (ranks that share memory), each
    host's ranks ascending, hosts ordered by their lowest rank; [] when a
    rank could not test shared memory (the caller keeps gloo). Collective."""
    from vllm.distributed.parallel_state import in_the_same_node_as

    world = dist.get_world_size(group)
    nodes: list[list[int]] = []
    unassigned = list(range(world))
    while unassigned:
        same = in_the_same_node_as(group, source_rank=unassigned[0])
        if not same[unassigned[0]]:  # its shared memory segment failed
            return []
        node = [r for r in unassigned if same[r]]
        nodes.append(node)
        unassigned = [r for r in unassigned if not same[r]]
    return nodes


def _map_block(group: dist.ProcessGroup, creator: int, nbytes: int) -> mmap.mmap:
    """Map a zero-filled /dev/shm block of `nbytes` that group rank `creator`
    (on this rank's host) creates; ranks naming the same creator share it.
    Collective."""
    rank = dist.get_rank(group)
    created: list[str | None] = [None, None]  # [path, error]
    if rank == creator:
        try:
            fd, created[0] = tempfile.mkstemp(prefix="vllm_tpu_dp_max_", dir="/dev/shm")
            os.ftruncate(fd, nbytes)
            os.close(fd)
        except OSError as e:
            created[1] = repr(e)
    # Every creator's failure reaches every rank at once.
    gathered: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, created, group=group)
    errors = [(r, e) for r, (_, e) in enumerate(gathered) if e is not None]
    if errors:
        raise RuntimeError(
            f"DP rank {errors[0][0]} could not create a block in /dev/shm: "
            f"{errors[0][1]}"
        )
    path = gathered[creator][0]
    assert path is not None
    with open(path, "r+b") as f:
        block = mmap.mmap(f.fileno(), nbytes)
    dist.barrier(group=group)
    if rank == creator:
        os.unlink(path)  # the mappings keep the block alive
    return block


def _wait_for(ready, start: float, timeout_s: float, what: str) -> None:
    """Poll `ready()`: yielding the CPU (and the GIL) for the usual skew between
    ranks' steps, then sleeping between polls so a long stall elsewhere does not
    hold a core. `start` is the time.monotonic() the wait began."""
    deadline = start + timeout_s
    while not ready():
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError(f"{what} within {timeout_s:.0f} s")
        if now - start < _SPIN_S:
            os.sched_yield()
        else:
            time.sleep(_SLEEP_S)


class HostMaxAllReduce:
    """`all_reduce(MAX)` of a fixed-length int64 vector over a one-host group."""

    def __init__(self, group: dist.ProcessGroup, length: int, timeout_s: float):
        self._rank = dist.get_rank(group)
        self._world = dist.get_world_size(group)
        self._length = length
        self._timeout_s = timeout_s
        # [parity, rank, step + values]; zero-filled, so step 0 is "not written".
        shape = (2, self._world, 1 + length)
        nbytes = int(np.prod(shape)) * 8
        self._mmap = _map_block(group, 0, nbytes)
        self._rows = np.ndarray(shape, dtype=np.int64, buffer=self._mmap)
        self._step = 0

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """The element-wise max of `values` over the group, as a new tensor."""
        assert values.dtype == torch.int64 and values.shape == (self._length,)
        self._step += 1
        step = self._step
        rows = self._rows[step % 2]
        mine = rows[self._rank]
        mine[1:] = values.numpy()
        mine[0] = step  # publish after the values
        # Early ranks wait here for the slowest one.
        start = time.monotonic()
        for r in range(self._world):
            _wait_for(
                lambda r=r: rows[r, 0] == step,
                start,
                self._timeout_s,
                f"DP rank {r} did not publish step {step}",
            )
        return torch.from_numpy(rows[:, 1:].max(axis=0))


class MultiHostMaxAllReduce:
    """`all_reduce(MAX)` of a fixed-length int64 vector over a group that spans
    hosts. Ranks on one host reduce through a shared memory block as
    `HostMaxAllReduce` does; the host's lowest rank (its leader) exchanges the
    host's maximum with every other leader over `group`, then publishes the
    group-wide maximum in the block's result row, which the host's other ranks
    read. Only the leaders send anything over the network, once per step.

    Rows and the result are double-buffered by step parity. A rank writes step
    g + 2 into its row only after reading result g + 1, which its leader
    published after reading every row of step g + 1, so its row of step g was
    read; the leader publishes result g + 2 only after every rank wrote step
    g + 2, i.e. after each read result g + 1 and so result g.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        length: int,
        timeout_s: float,
        nodes: list[list[int]],
    ):
        rank = dist.get_rank(group)
        self._length = length
        self._timeout_s = timeout_s
        node = next(n for n in nodes if rank in n)
        self._local = node.index(rank)
        self._local_world = len(node)
        self._leader = self._local == 0
        self._peers = [
            dist.get_global_rank(group, n[0]) for n in nodes if n[0] != node[0]
        ]
        self._group = group
        # [parity, local rank + result row, step + values]
        shape = (2, self._local_world + 1, 1 + length)
        nbytes = int(np.prod(shape)) * 8
        self._mmap = _map_block(group, node[0], nbytes)
        self._rows = np.ndarray(shape, dtype=np.int64, buffer=self._mmap)
        self._step = 0

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        """The element-wise max of `values` over the group, as a new tensor."""
        assert values.dtype == torch.int64 and values.shape == (self._length,)
        self._step += 1
        step = self._step
        block = self._rows[step % 2]
        rows, result = block[: self._local_world], block[self._local_world]
        mine = rows[self._local]
        mine[1:] = values.numpy()
        mine[0] = step  # publish after the values
        start = time.monotonic()
        if not self._leader:
            _wait_for(
                lambda: result[0] == step,
                start,
                self._timeout_s,
                f"the host's DP leader did not publish step {step}",
            )
            return torch.from_numpy(result[1:].copy())
        for r in range(self._local_world):
            _wait_for(
                lambda r=r: rows[r, 0] == step,
                start,
                self._timeout_s,
                f"local DP rank {r} did not publish step {step}",
            )
        host_max = torch.from_numpy(rows[:, 1:].max(axis=0))
        sends = [
            dist.isend(host_max, dst=peer, group=self._group) for peer in self._peers
        ]
        out = host_max.clone()
        theirs = torch.empty_like(out)
        for peer in self._peers:
            dist.recv(theirs, src=peer, group=self._group)
            torch.maximum(out, theirs, out=out)
        for work in sends:
            work.wait()
        result[1:] = out.numpy()
        result[0] = step  # publish after the values
        return out
