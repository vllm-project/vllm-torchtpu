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
"""TPU_PRECOMPILE_REPLICA_SHARE: one compile per bucket per replica.

The multi-process tests run a world of gloo ranks on CPU, split into "hosts"
that each have their own cache root, as hosts have their own /dev/shm.
"""

import datetime
import multiprocessing
import os
import time
from collections import Counter
from types import SimpleNamespace

import pytest
from vllm.config.utils import Range

from vllm_torchtpu.compilation import replica_share, tpu_compiler

SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]


def test_host_layout_groups_ranks_by_host():
    names = ["a", "b", "a", "b", "c", "c"]
    layout = replica_share.host_layout(names, rank=3)
    assert layout is not None
    assert (layout.num_hosts, layout.ranks_per_host) == (3, 2)
    assert (layout.host, layout.slot) == (1, 1)
    assert layout.columns == ((0, 1, 4), (2, 3, 5))


@pytest.mark.parametrize("names", [["a"] * 4, ["a", "a", "b"]])
def test_host_layout_needs_equal_hosts(names):
    assert replica_share.host_layout(names, rank=0) is None


def test_deal_gives_each_bucket_one_owner_spread_over_hosts():
    owners = replica_share.deal(len(SIZES), num_hosts=4, ranks_per_host=8)
    # Biggest first, snaking: the four biggest go one per host.
    assert owners[:4] == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert owners[4:8] == [(3, 1), (2, 1), (1, 1), (0, 1)]
    per_host = Counter(h for h, _ in owners)
    assert max(per_host.values()) == 3
    # A host's buckets compile on different ranks, at once.
    assert len(set(owners)) == len(SIZES)


def test_deal_caps_the_compiles_per_host():
    owners = replica_share.deal(12, num_hosts=2, ranks_per_host=8, max_per_host=2)
    assert {s for _, s in owners} == {0, 1}
    assert Counter(owners)[(0, 0)] == 3


def test_mirror_lands_where_peer_replay_looks(tmp_path):
    own = tmp_path / "h" / "rank_9_0" / "pre" / "artifact_compile_range_8_8_subgraph_0"
    own.parent.mkdir(parents=True)
    import numpy as np

    header = {"hash": "h", "rank_dir": "rank_1_0", "fp": "f00"}
    dest = replica_share.mirror(str(own), header, np.frombuffer(b"xyz", np.uint8))
    assert dest == str(tmp_path / "h" / "rank_1_0" / "pre" / own.name)
    adaptor = tpu_compiler.TpuCompilerAdaptor()
    adaptor.cache_dir = str(own.parent)
    assert adaptor._peer_paths(own.name) == [dest]
    assert adaptor._peer_fingerprint_matches(dest, "f00")
    # A missing artifact leaves a marker with the fingerprint, so waiters
    # compile at once instead of waiting out TPU_PRECOMPILE_PEER_WAIT_S.
    os.remove(dest)
    replica_share.mirror(str(own), header, None)
    assert adaptor._peer_failed(own.name, "f00") is not None


def _run_rank(rank, world, ranks_per_host, root, init, fail_size, queue):
    import faulthandler
    import sys

    import torch.distributed as dist

    faulthandler.dump_traceback_later(90, exit=True, file=sys.stderr)
    os.environ["TPU_PRECOMPILE_PEER_WAIT_S"] = "60"
    dist.init_process_group(
        "gloo",
        init_method=init,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    host_names = [f"host{r // ranks_per_host}" for r in range(world)]
    hosts = replica_share.host_layout(host_names, rank)
    group = None
    for slot, column in enumerate(hosts.columns):
        g = dist.new_group(list(column), backend="gloo")
        if slot == hosts.slot:
            group = g
    layout = replica_share.ReplicaLayout(hosts=hosts, column_group=group)
    cache_dir = os.path.join(
        root, host_names[rank], "torch_compile_cache", "abc", f"rank_{rank}_0", "pre"
    )
    os.makedirs(cache_dir, exist_ok=True)
    adaptor = tpu_compiler.TpuCompilerAdaptor()
    adaptor.cache_dir = cache_dir
    backend = SimpleNamespace(
        piecewise_compile_index=0,
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(compiler=adaptor)
        ),
        range_entries={
            Range(s, s): SimpleNamespace(compile_range=Range(s, s), compiled=False)
            for s in SIZES
        },
    )
    got, compiled = {}, []

    def compile_entry(backend, entry):
        # Stands in for TpuCompilerAdaptor.compile: replay a peer's artifact
        # (waiting only inside wait_for_peer_artifact), else compile.
        size = entry.compile_range.end
        key = f"artifact_compile_range_{size}_{size}_subgraph_0"
        deadline = time.monotonic() + getattr(tpu_compiler._peer_wait, "timeout_s", 0.0)
        while True:
            paths = adaptor._peer_paths(key)
            if paths:
                with open(paths[0], "rb") as f:
                    got[size] = f.read()
                return
            # Any marker: the real compiler then compiles (or elects one
            # rank of the host to) instead of waiting.
            if adaptor._peer_failed(key, None) or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        compiled.append(size)
        if size == fail_size and rank == 0:
            raise RuntimeError("compile failed")
        got[size] = f"exe{size}".encode()
        path = os.path.join(cache_dir, key)
        with open(path + ".fp", "w") as f:
            f.write("fp")
        # Write-then-rename, as TpuCompilerAdaptor._save_handle does, so a
        # peer polling for the file never reads it half written.
        with open(path + ".tmp", "wb") as f:
            f.write(got[size])
        os.replace(path + ".tmp", path)

    error = None
    try:
        replica_share.compile_ranges(
            [(backend, e) for e in backend.range_entries.values()],
            compile_entry,
            layout=layout,
        )
    except RuntimeError as e:
        error = str(e)
    dist.barrier()
    dist.destroy_process_group()
    queue.put((rank, got, compiled, error))


def _run_world(tmp_path, world, ranks_per_host, fail_size=None):
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    init = f"file://{tmp_path}/store"
    procs = [
        ctx.Process(
            target=_run_rank,
            args=(r, world, ranks_per_host, str(tmp_path), init, fail_size, queue),
        )
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = [queue.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    return {r: (got, compiled, error) for r, got, compiled, error in results}


def test_each_bucket_compiles_once_per_replica(tmp_path):
    results = _run_world(tmp_path, world=6, ranks_per_host=2)
    compiled = Counter(s for _, c, _ in results.values() for s in c)
    assert compiled == Counter(SIZES)
    # Three hosts, two ranks each: at most two compiles per host.
    for host in range(3):
        assert len(results[2 * host][1]) + len(results[2 * host + 1][1]) <= 4
    for got, _, error in results.values():
        assert error is None
        assert got == {s: f"exe{s}".encode() for s in SIZES}


def test_a_failed_owner_lets_the_other_ranks_compile_its_buckets(tmp_path):
    start = time.monotonic()
    # Rank 0 owns the biggest bucket and raises on it, so it compiles none of
    # its other buckets either.
    results = _run_world(tmp_path, world=4, ranks_per_host=2, fail_size=2048)
    # No one waits out TPU_PRECOMPILE_PEER_WAIT_S (60 s here).
    assert time.monotonic() - start < 50
    assert results[0][2] == "compile failed"
    for rank in (1, 2, 3):
        got, _, error = results[rank]
        assert error is None
        assert got == {s: f"exe{s}".encode() for s in SIZES}
