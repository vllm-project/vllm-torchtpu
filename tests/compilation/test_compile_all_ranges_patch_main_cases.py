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
"""Main's test cases for `test_compile_all_ranges_patch.py` that the submitted version
of that file does not carry.

Kept beside it unchanged (both sides kept); the helpers and imports are main's.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
from vllm.compilation import piecewise_backend
from vllm.config.utils import Range
from vllm.distributed import parallel_state

from vllm_torchtpu import _patch_vllm_compile_all_ranges
from vllm_torchtpu.compilation import shape_variants, tpu_compiler

_GRAPH = fx.symbolic_trace(torch.nn.Identity())


SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


@pytest.fixture
def compile_all_ranges(monkeypatch):
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    # host_slot() takes TPU_LOCAL_RANK_OFFSET off LOCAL_RANK; keep a value from
    # the environment from changing which rank owns which range.
    monkeypatch.delenv("TPU_LOCAL_RANK_OFFSET", raising=False)
    monkeypatch.setattr(
        piecewise_backend, "create_concrete_args", lambda graph, size: [size]
    )
    # Restored on teardown, so the patch does not leak into other tests.
    monkeypatch.setattr(
        piecewise_backend.PiecewiseBackend,
        "compile_all_ranges",
        piecewise_backend.PiecewiseBackend.compile_all_ranges,
    )
    monkeypatch.setattr(
        shape_variants, "_deferred_compiler", shape_variants._deferred_compiler
    )
    _patch_vllm_compile_all_ranges()
    return piecewise_backend.PiecewiseBackend.compile_all_ranges


def _host(monkeypatch, ranks_per_host):
    """A world of two hosts with `ranks_per_host` ranks each, or an unknown
    one for None."""
    if ranks_per_host is None:

        def get_world_group():
            raise AssertionError("world group is not initialized")

    else:

        def get_world_group():
            return SimpleNamespace(world_size=2 * ranks_per_host)

    monkeypatch.setattr(parallel_state, "get_world_group", get_world_group)
    monkeypatch.setattr(parallel_state, "get_node_count", lambda: 2)


def _compile(
    compile_all_ranges,
    monkeypatch,
    local_rank,
    ranks_per_host=8,
    disable_cache=False,
    error=None,
    cached=False,
):
    """(range end, peer wait in seconds) per compile, in order. A given
    `error` is raised by the first compile. With `cached`, every range is in
    vLLM's compile cache: vLLM's own CompilerManager.compile runs and returns
    what its `load` finds, so nothing is compiled."""
    _host(monkeypatch, ranks_per_host)
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    calls = []

    def compile(graph, args, *rest, compile_range, **kwargs):
        calls.append(
            (compile_range.end, getattr(tpu_compiler._peer_wait, "timeout_s", 0.0))
        )
        if error is not None:
            raise error
        return lambda *a: a

    if cached:
        from vllm.compilation.backends import CompilerManager

        def load(graph, example_inputs, graph_index, compile_range):
            calls.append((compile_range.end, 0.0))
            return lambda *a: a

        manager = SimpleNamespace(load=load, _log_prefix=lambda: "")
        compile = functools.partial(CompilerManager.compile, manager)

    # In vLLM's order: smallest range first.
    backend = SimpleNamespace(
        graph=_GRAPH,
        vllm_config=None,
        range_entries={
            Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
            for s in SIZES
        },
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(
                compile=compile, disable_cache=disable_cache
            ),
            inductor_config={},
            is_encoder=False,
        ),
        compilation_config=None,
        piecewise_compile_index=0,
        total_piecewise_compiles=1,
        _log_compile_start=lambda compile_range: None,
    )
    compile_all_ranges(backend)
    return calls


def _owned(calls):
    return [end for end, wait in calls if wait == 0.0]


def _host_owners(compile_all_ranges, monkeypatch, local_ranks, **kwargs):
    """Every range a rank compiled without waiting, for each rank present."""
    return {
        r: _owned(_compile(compile_all_ranges, monkeypatch, r, **kwargs))
        for r in local_ranks
    }


def _assert_one_owner_each(owners):
    """The ranks present own every range exactly once between them, so no
    rank waits on a slot no process holds."""
    owned = [end for ends in owners.values() for end in ends]
    assert sorted(owned) == SIZES


def _assert_opted_out(compile_all_ranges, monkeypatch, local_ranks, **kwargs):
    for r in local_ranks:
        calls = _compile(compile_all_ranges, monkeypatch, r, **kwargs)
        assert all(wait == 0.0 for _, wait in calls)
        assert sorted(end for end, _ in calls) == SIZES


def _compile_deferred(
    monkeypatch,
    local_rank,
    groups=([16, 32, 64], [128, 256, 512], [1024, 2048, 4096]),
    ranks_per_host=8,
    disable_cache=False,
    num_subgraphs=1,
    routed=None,
    graphs=None,
):
    """Run compile_deferred over several traces' accepted buckets.

    ``routed[i]`` is ``(module, buckets)`` for trace ``i``: the stand-in of the
    compiled module whose routed call traced it (``_tpu_serves``, set by
    defer()) and the buckets that module serves. The bucket filter removes the
    other buckets before defer() runs, so the trace holds entries only for its
    module's buckets. ``graphs[i]`` is trace ``i``'s graph (default `_GRAPH`).
    """
    _host(monkeypatch, ranks_per_host)
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    calls = []

    def compile(graph, args, *rest, compile_range, graph_index=0, **kwargs):
        calls.append(
            (
                compile_range.end,
                getattr(tpu_compiler._peer_wait, "timeout_s", 0.0),
                graph_index,
            )
        )
        return lambda *a: a

    backends = []
    for trace_idx, group in enumerate(groups):
        for subgraph_idx in range(num_subgraphs):
            sizes = SIZES if routed is None else routed[trace_idx][1]
            entries = {}
            for s in sizes:
                entry = piecewise_backend.RangeEntry(compile_range=Range(s, s))
                entry._tpu_deferred = "compile" if s in group else "hand_over"
                entries[Range(s, s)] = entry
            backends.append(
                SimpleNamespace(
                    graph=_GRAPH if graphs is None else graphs[trace_idx],
                    vllm_config=None,
                    range_entries=entries,
                    _tpu_trace=trace_idx,
                    _tpu_serves=None if routed is None else routed[trace_idx][0],
                    vllm_backend=SimpleNamespace(
                        compiler_manager=SimpleNamespace(
                            compile=compile, disable_cache=disable_cache
                        ),
                        inductor_config={},
                        is_encoder=False,
                    ),
                    compilation_config=None,
                    piecewise_compile_index=subgraph_idx,
                    total_piecewise_compiles=num_subgraphs,
                    _log_compile_start=lambda compile_range: None,
                )
            )
    assert shape_variants._deferred_compiler is not None
    shape_variants._deferred_compiler(backends)
    return [(end, wait) for end, wait, _ in calls], calls, backends


def test_rank_dependent_cache_hit_rank_joins_the_agreement(
    compile_all_ranges, monkeypatch
):
    """A rank whose ranges are all in vLLM's compile cache runs
    compile_all_ranges like a rank that compiles them (vLLM's
    CompilerManager.compile loads each range there), so it enters
    agree_all_ranks exactly once too: a cache warm on some ranks only cannot
    leave a compiling peer waiting in the all-reduce."""
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "graph_is_rank_dependent", lambda g: True)
    agreed = []
    monkeypatch.setattr(
        tpu_compiler, "agree_all_ranks", lambda ok: agreed.append(ok) or ok
    )
    for rank in range(8):
        calls = _compile(compile_all_ranges, monkeypatch, rank, cached=rank % 2 == 0)
        assert sorted(end for end, _ in calls) == SIZES
        assert all(wait == 0.0 for _, wait in calls)
    assert agreed == [True] * 8


def test_rank_dependent_failure_here_votes_false_and_reraises(
    compile_all_ranges, monkeypatch
):
    """This rank's own compile fails: it tells the other ranks once (so they
    fail too instead of waiting) and raises its own error, not the generic
    one."""
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "graph_is_rank_dependent", lambda g: True)
    agreed = []
    monkeypatch.setattr(
        tpu_compiler, "agree_all_ranks", lambda ok: agreed.append(ok) or ok
    )
    error = RuntimeError("single-rank VMEM OOM")
    with pytest.raises(RuntimeError) as raised:
        _compile(compile_all_ranges, monkeypatch, 0, error=error)
    assert raised.value is error
    assert agreed == [False]


@pytest.mark.parametrize("pp_size", [1, 2])
def test_agree_all_ranks_uses_the_tp_group_under_pipeline_parallel(
    monkeypatch, pp_size
):
    """Only the last pipeline stage compiles the drafter, so a world
    collective there would wait for ranks that never join it; the ranks of a
    TP group compile the same graphs, so they agree among themselves."""
    import torch.distributed as dist

    reduced = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        dist, "all_reduce", lambda flag, op, group: reduced.append(group)
    )
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(world_size=pp_size)
    )
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=8, cpu_group="world"),
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=4, cpu_group="tp"),
    )

    assert tpu_compiler.agree_all_ranks(True) is True
    assert reduced == (["tp"] if pp_size > 1 else ["world"])


@pytest.mark.parametrize("peer_vote", [0, 1])
def test_agree_all_ranks_returns_the_min_over_the_ranks(monkeypatch, peer_vote):
    """One peer's False fails every rank: a MIN all-reduce whose result (not
    this rank's own vote) is returned."""
    import torch.distributed as dist

    ops = []

    def all_reduce(flag, op, group):
        ops.append(op)
        flag.fill_(min(int(flag.item()), peer_vote))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(world_size=8, cpu_group="world"),
    )

    assert tpu_compiler.agree_all_ranks(True) is bool(peer_vote)
    assert tpu_compiler.agree_all_ranks(False) is False
    assert ops == [dist.ReduceOp.MIN, dist.ReduceOp.MIN]
