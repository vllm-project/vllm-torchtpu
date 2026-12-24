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
"""Host-side fan-out: one thread count rule and one pool per process.

`threads` sizes every fan-out within the CPUs this process may use: its
scheduling affinity capped by its cgroup CPU quota (a pod limited to 16 CPUs
on a 224-CPU host gets 16, where the affinity alone says 224).

`run_all` runs byte work that releases the GIL on one pool of plain Python
threads, not torch's OpenMP pool, whose threads would spin after every parallel
region in the engine and worker loops (the reason vLLM keeps those processes at
one torch thread). Its tasks start no OpenMP team either: a thread takes the
process's torch thread count at its first torch call, which in EngineCore is
the count before vLLM lowers it to 1, so tasks copy with NumPy and run no
torch op that splits its work (`at::parallel_for`).
"""

from __future__ import annotations

import concurrent.futures
import functools
import os
from collections.abc import Callable, Iterable

from vllm.utils import torch_utils

# The copies are memory-bandwidth bound: one process gains little past 8
# threads, and 8 TP workers copying at once at 8 each stay on the plateau.
POOL_THREADS = 8


def threads(cap: int) -> int:
    """`cap` threads, within the CPUs this process may use."""
    return min(cap, torch_utils.available_cpu_count())


@functools.cache
def _pool() -> concurrent.futures.ThreadPoolExecutor:
    return concurrent.futures.ThreadPoolExecutor(threads(POOL_THREADS), "host_parallel")


# A forked child (EngineCore, TP workers) has none of its parent's pool threads.
os.register_at_fork(after_in_child=_pool.cache_clear)


def run_all(tasks: Iterable[Callable[[], object]]) -> None:
    """Run `tasks` on the pool. Returns, or raises the first error (a task's,
    or one from iterating `tasks`), only once every submitted task has
    finished, so none still writes into the caller's buffers."""
    futures = []
    try:
        for task in tasks:
            futures.append(_pool().submit(task))
    finally:
        concurrent.futures.wait(futures)
    for future in futures:
        future.result()
