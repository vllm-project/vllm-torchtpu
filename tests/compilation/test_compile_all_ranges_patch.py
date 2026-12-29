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
"""How TPU_PARALLEL_PRECOMPILE splits a subgraph's ranges among a host's ranks.

Each range has one owner on the host, which compiles it; the other ranks
compile their own ranges first, then wait for and replay the owners' artifacts.
The biggest range takes far longer than the others, so startup is bounded by
when it starts: local rank 0 must start on it, not reach it after the smallest.
"""

import functools
import itertools
import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
from vllm.compilation import piecewise_backend
from vllm.config.utils import Range
from vllm.distributed import parallel_state

from vllm_torchtpu import _patch_vllm_compile_all_ranges
from vllm_torchtpu.compilation import peer_replay, shape_variants, tpu_compiler

# A real (rank-independent) graph for the test backends: peer replay checks
# each backend's graph for rank-dependent ops.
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
    vllm_config=None,
    run_ids=None,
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
        if run_ids is not None:
            run_ids.append(getattr(tpu_compiler._peer_wait, "run_id", None))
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
        vllm_config=vllm_config,
        range_entries={
            Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
            for s in SIZES
        },
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(
                cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                cache={},
                is_cache_updated=False,
                compile=compile,
                disable_cache=disable_cache,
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


def test_local_rank_0_starts_on_the_biggest_range(compile_all_ranges, monkeypatch):
    assert _compile(compile_all_ranges, monkeypatch, 0)[0][0] == 4096


def test_each_range_has_one_owner_per_host(compile_all_ranges, monkeypatch):
    owned = [_owned(_compile(compile_all_ranges, monkeypatch, r)) for r in range(8)]
    # Dealt in a snake: the rank with the smallest first range gets the 9th.
    assert owned == [[4096], [2048], [1024], [512], [256], [128], [64], [32, 16]]


def test_other_ranges_wait_for_their_owner(compile_all_ranges, monkeypatch):
    monkeypatch.delenv("TPU_PRECOMPILE_PEER_WAIT_S", raising=False)
    calls = _compile(compile_all_ranges, monkeypatch, 0)
    assert calls == [(4096, 0.0)] + [
        (end, 600.0) for end in [32, 64, 128, 256, 512, 1024, 2048, 16]
    ]


def test_static_peer_wait_forwards_run_id(compile_all_ranges, monkeypatch):
    monkeypatch.delenv("TPU_PRECOMPILE_PEER_WAIT_S", raising=False)
    run_ids: list[str | None] = []
    calls = _compile(
        compile_all_ranges,
        monkeypatch,
        0,
        vllm_config=SimpleNamespace(additional_config={"_peer_replay_run_id": "abc"}),
        run_ids=run_ids,
    )
    assert len(run_ids) == len(calls) > 1
    owned_ids = [rid for (_, wait), rid in zip(calls, run_ids) if wait == 0.0]
    waited_ids = [rid for (_, wait), rid in zip(calls, run_ids) if wait > 0.0]
    assert owned_ids == [None]
    assert waited_ids and set(waited_ids) == {"abc"}


@pytest.mark.parametrize("value, wait", [("1800", 1800.0), ("0", 0.0)])
def test_peer_wait_is_read_from_the_env(compile_all_ranges, monkeypatch, value, wait):
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_WAIT_S", value)
    calls = _compile(compile_all_ranges, monkeypatch, 0)
    assert {w for _, w in calls[1:]} == {wait}


def test_every_rank_compiles_every_range(compile_all_ranges, monkeypatch):
    for rank in range(8):
        calls = _compile(compile_all_ranges, monkeypatch, rank)
        assert sorted(end for end, _ in calls) == SIZES


def test_a_smaller_host_splits_the_ranges_among_its_ranks(
    compile_all_ranges, monkeypatch
):
    owned = [
        _owned(_compile(compile_all_ranges, monkeypatch, r, ranks_per_host=4))
        for r in range(4)
    ]
    assert owned == [[4096, 32, 16], [2048, 64], [1024, 128], [512, 256]]


def test_no_wait_when_the_host_size_is_unknown(compile_all_ranges, monkeypatch):
    calls = _compile(compile_all_ranges, monkeypatch, 1, ranks_per_host=None)
    assert all(wait == 0.0 for _, wait in calls)
    assert sorted(end for end, _ in calls) == SIZES


def test_biggest_first_off_deals_in_vllm_order(compile_all_ranges, monkeypatch):
    monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "0")
    owned = [_owned(_compile(compile_all_ranges, monkeypatch, r)) for r in range(8)]
    # vLLM's order, smallest first: local rank 0 starts on the smallest range.
    assert owned == [[16], [32], [64], [128], [256], [512], [1024], [2048, 4096]]
    for rank in range(8):
        calls = _compile(compile_all_ranges, monkeypatch, rank)
        assert sorted(end for end, _ in calls) == SIZES


@pytest.mark.parametrize(
    "biggest_first, firsts",
    [
        ("1", [4096, 2048, 1024, 512, 256, 128, 64, 32]),
        ("0", SIZES[:8]),
        (None, SIZES[:8]),
    ],
)
@pytest.mark.parametrize("peer_replay", ["0", None])
def test_peer_replay_off_compiles_every_range_without_waiting(
    compile_all_ranges, monkeypatch, peer_replay, biggest_first, firsts
):
    """TPU_PRECOMPILE_PEER_REPLAY off, explicitly or by default (None): no
    owners and no waits; each local rank starts on a different range and
    compiles every range itself."""
    for name, value in [
        ("TPU_PRECOMPILE_PEER_REPLAY", peer_replay),
        ("TPU_PRECOMPILE_BIGGEST_FIRST", biggest_first),
    ]:
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    runs = [_compile(compile_all_ranges, monkeypatch, r) for r in range(8)]
    assert [calls[0][0] for calls in runs] == firsts
    for calls in runs:
        assert all(wait == 0.0 for _, wait in calls)
        assert sorted(end for end, _ in calls) == SIZES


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


def test_dense_dp_engines_compile_alone(compile_all_ranges, monkeypatch):
    """Dense DP replicas keep a world group per engine (one rank at TP=1) and
    all bind LOCAL_RANK=0: with one rank per host they must not wait on slots
    1..7 that no process of theirs holds."""
    _assert_opted_out(compile_all_ranges, monkeypatch, [0] * 8, ranks_per_host=1)


def test_local_rank_offset_is_taken_off(compile_all_ranges, monkeypatch):
    """TPU_LOCAL_RANK_OFFSET=4 with 4 ranks on the host: the binding sets
    LOCAL_RANK 4..7, which are slots 0..3. Without taking the offset off they
    owned no range and replayed nothing."""
    monkeypatch.setenv("TPU_LOCAL_RANK_OFFSET", "4")
    owners = _host_owners(
        compile_all_ranges, monkeypatch, range(4, 8), ranks_per_host=4
    )
    # The same split as ranks 0..3 of a 4-rank host without an offset.
    assert list(owners.values()) == [
        [4096, 32, 16],
        [2048, 64],
        [1024, 128],
        [512, 256],
    ]


def test_a_slot_outside_the_host_opts_out(compile_all_ranges, monkeypatch):
    """A rank whose slot falls outside the host count waits on no one."""
    _assert_opted_out(compile_all_ranges, monkeypatch, [9], ranks_per_host=8)


def test_peer_replay_is_ignored_with_the_compile_cache_disabled(
    compile_all_ranges, monkeypatch
):
    """Peers hand ranges over through vLLM's compile cache, so with the cache
    disabled TPU_PRECOMPILE_PEER_REPLAY=1 is an invalid combination: it warns
    and falls back to every rank compiling every range, without waiting."""
    import vllm_torchtpu

    warnings = []

    class _Logger:
        def warning_once(self, msg, *args, **kwargs):
            warnings.append(msg)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(vllm_torchtpu, "logger", _Logger())
    runs = [
        _compile(compile_all_ranges, monkeypatch, r, disable_cache=True)
        for r in range(8)
    ]
    for calls in runs:
        assert all(wait == 0.0 for _, wait in calls)
        assert sorted(end for end, _ in calls) == SIZES
    assert warnings and "VLLM_DISABLE_COMPILE_CACHE" in warnings[0]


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
                            cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                            cache={},
                            is_cache_updated=False,
                            compile=compile,
                            disable_cache=disable_cache,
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


def test_deferred_splits_buckets_across_traces_with_host_slot(
    compile_all_ranges, monkeypatch
):
    """compile_deferred deals owners across all traces' buckets at once, taking
    TPU_LOCAL_RANK_OFFSET off LOCAL_RANK, and hands refused buckets only to the
    live trace."""
    monkeypatch.setenv("TPU_LOCAL_RANK_OFFSET", "4")
    owned = []
    for r in range(4, 8):
        calls, _, backends = _compile_deferred(monkeypatch, r, ranks_per_host=4)
        # 9 accepted buckets + 6 live-trace hand-overs (earlier traces get stubs).
        assert len(calls) == 9 + 6
        owned.append(_owned(calls[:9]))
        with pytest.raises(shape_variants.ShapeSpecializationError):
            backends[0].range_entries[Range(4096, 4096)].runnable()
    assert owned == [[4096, 32, 16], [2048, 64], [1024, 128], [512, 256]]


def test_deferred_keeps_each_routed_modules_last_trace_live(
    compile_all_ranges, monkeypatch
):
    """With buckets routed to two compiled modules, a partial retrace keeps the
    other module's older trace live: trace 0 (module A) and trace 2 (module B,
    which replaced its trace 1) both get their refused buckets handed over."""
    module_a, module_b = object(), object()
    small = [s for s in SIZES if s < 1024]
    large = [s for s in SIZES if s >= 1024]

    calls, _, backends = _compile_deferred(
        monkeypatch,
        1,
        groups=(small[:-1], [1024], [2048, 4096]),
        ranks_per_host=None,
        routed=[(module_a, small), (module_b, large), (module_b, large)],
    )
    # 8 accepted buckets + one hand-over for each of the two live traces.
    assert len(calls) == 8 + 1 + 1
    assert all(
        list(b.range_entries) == [Range(s, s) for s in buckets]
        for b, buckets in zip(backends, (small, large, large))
    )
    backends[0].range_entries[Range(small[-1], small[-1])].runnable()
    backends[2].range_entries[Range(1024, 1024)].runnable()
    with pytest.raises(shape_variants.ShapeSpecializationError):
        backends[1].range_entries[Range(4096, 4096)].runnable()


def test_deferred_splits_subgraphs_across_ranks_and_counts_distinct_traces(
    compile_all_ranges, monkeypatch
):
    """With splitting_ops (multiple PiecewiseBackends per trace), every
    subgraph's accepted buckets are dealt across the host's ranks, and the
    summary log counts distinct traces rather than backends."""
    import vllm_torchtpu

    logged = []

    class _Logger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(vllm_torchtpu, "logger", _Logger())
    owned_pairs = []
    for r in range(8):
        logged.clear()
        _, full_calls, backends = _compile_deferred(
            monkeypatch, r, ranks_per_host=8, num_subgraphs=2
        )
        # 18 accepted (subgraph, bucket) compiles + 12 live-trace hand-overs.
        assert len(full_calls) == 18 + 12
        owned_pairs.extend(
            (sub, end) for end, wait, sub in full_calls[:18] if wait == 0.0
        )
        assert any(
            "Deferred precompile: 3 traces, 18 buckets to compile, 36 to hand over"
            in line
            for line in logged
        )
        for sub in (0, 1):
            with pytest.raises(shape_variants.ShapeSpecializationError):
                backends[sub].range_entries[Range(4096, 4096)].runnable()
    assert sorted(owned_pairs) == sorted((sub, s) for sub in (0, 1) for s in SIZES)


def test_deferred_falls_back_when_cache_disabled_or_host_unknown(
    compile_all_ranges, monkeypatch
):
    calls, _, _ = _compile_deferred(monkeypatch, 1, ranks_per_host=None)
    assert all(wait == 0.0 for _, wait in calls[:9])
    assert sorted(end for end, _ in calls[:9]) == SIZES

    calls_nocache, _, _ = _compile_deferred(monkeypatch, 1, disable_cache=True)
    assert all(wait == 0.0 for _, wait in calls_nocache[:9])
    assert sorted(end for end, _ in calls_nocache[:9]) == SIZES


def test_peer_replay_claims_list_schedules_and_respects_claim_wait(
    compile_all_ranges, monkeypatch, tmp_path
):
    """peer_replay_scheduler='claims' claims unclaimed ranges via O_EXCL files
    (recording rank_<r>_<dp> dir names and subgraph index) and replays
    peer-claimed ranges with bounded wait."""
    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_WAIT_S", "42")
    monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", lambda graph: "fp" * 16)

    def _read_owner(path: str) -> str:
        with open(path) as f:
            return f.read().strip()

    monkeypatch.setattr(peer_replay, "_read_claim_owner", _read_owner)
    cache_dir = str(tmp_path / "hash1" / "rank_0_1" / "backbone")
    vllm_config = SimpleNamespace(
        additional_config={
            "peer_replay_scheduler": "claims",
            PEER_REPLAY_RUN_ID_KEY: "test_run",
        }
    )

    def _run_claim_rank(pre_claim: dict[int, str] | None = None):
        _host(monkeypatch, 8)
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setattr(peer_replay, "_claim_call_counter", itertools.count(1))
        calls = []

        def compile(graph, args, *rest, compile_range, **kwargs):
            calls.append(
                (
                    compile_range.end,
                    getattr(tpu_compiler._peer_wait, "timeout_s", 0.0),
                    getattr(tpu_compiler._peer_wait, "allowed_dirs", None),
                )
            )
            return lambda *a: a

        backend = SimpleNamespace(
            graph=_GRAPH,
            vllm_config=vllm_config,
            range_entries={
                Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
                for s in [16, 64, 256]
            },
            vllm_backend=SimpleNamespace(
                compiler_manager=SimpleNamespace(
                    cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                    cache={},
                    is_cache_updated=False,
                    compile=compile,
                    disable_cache=False,
                    compiler=SimpleNamespace(cache_dir=cache_dir),
                ),
                inductor_config={},
                is_encoder=False,
            ),
            compilation_config=None,
            piecewise_compile_index=0,
            total_piecewise_compiles=1,
            _log_compile_start=lambda compile_range: None,
        )
        if pre_claim:
            cdir = (
                tmp_path
                / "hash1"
                / "peer_claims"
                / "test_run"
                / "backbone"
                / ("fp" * 12)
                / "1"
            )
            cdir.mkdir(parents=True, exist_ok=True)
            for size, owner in pre_claim.items():
                (cdir / f"{size}_{size}_sg0").write_text(owner)
        compile_all_ranges(backend)
        return calls

    calls = _run_claim_rank(pre_claim={256: "rank_0_0", 16: ""})
    # 64 is unclaimed -> rank_0_1 claims and compiles it (wait=0, allowed_dirs=None).
    # 16 has an empty claim file -> wait=0.0, allowed_dirs=None (immediate fallback).
    # 256 was claimed by rank_0_0 -> waits up to 42s with allowed_dirs={"rank_0_0"}.
    assert calls == [
        (64, 0.0, None),
        (16, 0.0, None),
        (256, 42.0, {"rank_0_0"}),
    ]


def test_peer_replay_claims_falls_back_to_rotated_without_fingerprint(
    compile_all_ranges, monkeypatch, tmp_path
):
    """When a graph cannot be fingerprinted, claims falls back to the rotated
    order (wait=0) instead of the static deal."""
    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", lambda graph: None)
    _host(monkeypatch, 8)
    monkeypatch.setenv("LOCAL_RANK", "1")
    calls = []
    cache_dir = str(tmp_path / "hash1" / "rank_0_0" / "backbone")
    vllm_config = SimpleNamespace(
        additional_config={
            "peer_replay_scheduler": "claims",
            PEER_REPLAY_RUN_ID_KEY: "test_run",
        }
    )
    backend = SimpleNamespace(
        graph=_GRAPH,
        vllm_config=vllm_config,
        range_entries={
            Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
            for s in SIZES
        },
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(
                cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                cache={},
                is_cache_updated=False,
                compile=lambda g, a, *r, compile_range, **kw: (
                    calls.append(
                        (
                            compile_range.end,
                            getattr(tpu_compiler._peer_wait, "timeout_s", 0.0),
                        )
                    )
                    or (lambda *x: x)
                ),
                disable_cache=False,
                compiler=SimpleNamespace(cache_dir=cache_dir),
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
    assert all(wait == 0.0 for _, wait in calls)
    assert sorted(end for end, _ in calls) == SIZES


def test_peer_replay_claims_falls_back_on_oserror(
    compile_all_ranges, monkeypatch, tmp_path
):
    """Read-only / unwritable claim directories fall back to rotated order."""
    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", lambda graph: "fp" * 16)
    monkeypatch.setattr(
        os,
        "makedirs",
        lambda *a, **kw: (_ for _ in ()).throw(PermissionError("read-only")),
    )
    _host(monkeypatch, 8)
    monkeypatch.setenv("LOCAL_RANK", "0")
    calls = []
    cache_dir = str(tmp_path / "hash1" / "rank_0_0" / "backbone")
    vllm_config = SimpleNamespace(
        additional_config={
            "peer_replay_scheduler": "claims",
            PEER_REPLAY_RUN_ID_KEY: "test_run",
        }
    )
    backend = SimpleNamespace(
        graph=_GRAPH,
        vllm_config=vllm_config,
        range_entries={
            Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
            for s in SIZES
        },
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(
                cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                cache={},
                is_cache_updated=False,
                compile=lambda g, a, *r, compile_range, **kw: (
                    calls.append(
                        (
                            compile_range.end,
                            getattr(tpu_compiler._peer_wait, "timeout_s", 0.0),
                        )
                    )
                    or (lambda *x: x)
                ),
                disable_cache=False,
                compiler=SimpleNamespace(cache_dir=cache_dir),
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
    assert all(wait == 0.0 for _, wait in calls)
    assert sorted(end for end, _ in calls) == SIZES


def test_peer_replay_claims_real_compilers_two_ranks_and_deferred_subgraphs(
    compile_all_ranges, monkeypatch, tmp_path
):
    """End-to-end test with real TpuCompilerAdaptor instances:
    1) Two ranks sharing one frontend run token compile each range once, and a
       waiter waits for the claim owner even when another rank already saved
       an artifact for the same key.
    2) compile_deferred with two subgraphs sharing a range and fingerprint
       claims and compiles both without colliding on one claim file.
    """
    import threading

    import torch

    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    _host(monkeypatch, 2)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "1")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_WAIT_S", "5")
    monkeypatch.setattr(tpu_compiler, "_PEER_POLL_S", 0.01)

    replayed_calls = []
    owner_entered = threading.Event()
    gate = threading.Event()
    compiled_by_rank: list[tuple[str, int]] = []

    def _make_adaptor(rank_dir: str):
        adaptor = tpu_compiler.TpuCompilerAdaptor()
        adaptor.initialize_cache(
            cache_dir=str(tmp_path / "hash1" / rank_dir / "backbone")
        )
        return adaptor

    def _make_backend(adaptor, graph, sg_idx: int, ranges: list[int]):
        def cm_compile(g, args, *rest, compile_range, key=None, **kwargs):
            k = key or f"range_{compile_range.start}_{compile_range.end}_sg{sg_idx}"
            fn, _ = adaptor.compile(g, args, {}, compile_range, key=k)
            return fn

        return SimpleNamespace(
            graph=graph,
            _tpu_trace=0,
            vllm_config=SimpleNamespace(
                additional_config={
                    "peer_replay_scheduler": "claims",
                    PEER_REPLAY_RUN_ID_KEY: "dp_e2e_run",
                }
            ),
            range_entries={
                Range(s, s): piecewise_backend.RangeEntry(compile_range=Range(s, s))
                for s in ranges
            },
            vllm_backend=SimpleNamespace(
                compiler_manager=SimpleNamespace(
                    cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                    cache={},
                    is_cache_updated=False,
                    compile=cm_compile,
                    disable_cache=False,
                    compiler=adaptor,
                ),
                inductor_config={},
                is_encoder=False,
            ),
            compilation_config=None,
            piecewise_compile_index=sg_idx,
            total_piecewise_compiles=2,
            _log_compile_start=lambda compile_range: None,
        )

    def tracked_backend(graph, inputs):
        # Identify caller via thread name or call order.
        name = threading.current_thread().name
        if name == "owner-r0":
            owner_entered.set()
            gate.wait(timeout=2.0)
        size = (
            int(inputs[0].shape[0]) if hasattr(inputs[0], "shape") else int(inputs[0])
        )
        compiled_by_rank.append((name, size))

        class Entry:
            def __call__(self, *a):
                return f"compiled-{name}"

            def serialize(self):
                return f"entry-{name}"

        return Entry()

    monkeypatch.setattr(tpu_compiler, "_tpu_backend", tracked_backend)
    monkeypatch.setattr(
        tpu_compiler,
        "_deserialize_entry",
        lambda entry: replayed_calls.append(entry) or (lambda *a: entry),
    )

    graph0 = torch.fx.symbolic_trace(lambda x: x + 1)
    graph1 = torch.fx.symbolic_trace(lambda x: x + 1)
    other_graph = torch.fx.symbolic_trace(lambda x: x * 9)

    # Pre-populate rank_2_0 with an artifact for the same key from another graph:
    # waiter rank_0_1 must still wait for claim owner rank_0_0, not fail on rank_2_0.
    r2 = _make_adaptor("rank_2_0")
    r2.compile(
        other_graph, [torch.zeros(64, 4)], {}, Range(64, 64), key="range_64_64_sg0"
    )

    r0 = _make_adaptor("rank_0_0")
    r1 = _make_adaptor("rank_0_1")
    b0 = _make_backend(r0, graph0, 0, [64])
    b1 = _make_backend(r1, graph0, 0, [64])

    # Pre-seed args on range_entries so compile_entry can pass example_inputs.
    b0.range_entries[Range(64, 64)].args = [torch.zeros(64, 4)]
    b1.range_entries[Range(64, 64)].args = [torch.zeros(64, 4)]

    def _compile_entry(b, e):
        re_fn = b.vllm_backend.compiler_manager.compile(
            b.graph, e.args, compile_range=e.compile_range
        )
        e.runnable = re_fn
        e.compiled = True

    def run_r0():
        monkeypatch.setattr(peer_replay, "_claim_call_counter", itertools.count(1))
        peer_replay.compile_claimed(
            [(b0, b0.range_entries[Range(64, 64)])], _compile_entry
        )

    def run_r1():
        monkeypatch.setattr(peer_replay, "_claim_call_counter", itertools.count(1))
        peer_replay.compile_claimed(
            [(b1, b1.range_entries[Range(64, 64)])], _compile_entry
        )

    t0 = threading.Thread(target=run_r0, name="owner-r0")
    t1 = threading.Thread(target=run_r1, name="waiter-r1")
    t0.start()
    assert owner_entered.wait(timeout=2.0)
    t1.start()
    # Wait deterministically until waiter-r1 enters _replay_from_peer.
    waiter_polled = threading.Event()
    orig_peer_paths = tpu_compiler.TpuCompilerAdaptor._peer_paths

    def spy_peer_paths(self, key, allowed_dirs=None):
        if threading.current_thread().name == "waiter-r1":
            waiter_polled.set()
        return orig_peer_paths(self, key, allowed_dirs=allowed_dirs)

    monkeypatch.setattr(tpu_compiler.TpuCompilerAdaptor, "_peer_paths", spy_peer_paths)
    assert waiter_polled.wait(timeout=2.0)
    gate.set()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)

    # Range 64 was compiled only once (by owner-r0) and replayed by waiter-r1.
    assert [c for c in compiled_by_rank if c[0] != "MainThread"] == [("owner-r0", 64)]
    assert "entry-owner-r0" in replayed_calls
    fp0 = tpu_compiler._graph_fingerprint(graph0)
    assert fp0 is not None
    claims_run_dir = (
        tmp_path / "hash1" / "peer_claims" / "dp_e2e_run" / "backbone" / fp0[:24]
    )
    claim_files_part1 = {
        p.name: p.read_text() for p in claims_run_dir.rglob("64_64_sg0")
    }
    assert claim_files_part1 == {"64_64_sg0": "rank_0_0"}

    # Part 2: compile_deferred with two subgraphs sharing a range and fingerprint.
    compiled_by_rank.clear()
    monkeypatch.setattr(peer_replay, "_claim_call_counter", itertools.count(1))
    b_sg0 = _make_backend(r0, graph0, 0, [32])
    b_sg1 = _make_backend(r0, graph1, 1, [32])
    e0 = b_sg0.range_entries[Range(32, 32)]
    e1 = b_sg1.range_entries[Range(32, 32)]
    e0.args = [torch.zeros(32, 4)]
    e1.args = [torch.zeros(32, 4)]
    e0._tpu_deferred = "compile"
    e1._tpu_deferred = "compile"
    assert shape_variants._deferred_compiler is not None
    shape_variants._deferred_compiler([b_sg0, b_sg1])
    assert len(compiled_by_rank) == 2
    assert e0.compiled
    assert e1.compiled
    sg0_files = list(claims_run_dir.rglob("32_32_sg0"))
    sg1_files = list(claims_run_dir.rglob("32_32_sg1"))
    assert len(sg0_files) == 1
    assert len(sg1_files) == 1
    assert sg0_files[0].read_text() == "rank_0_0"
    assert sg1_files[0].read_text() == "rank_0_0"


def test_peer_replay_prunes_each_cache_root_once_per_process(
    compile_all_ranges, monkeypatch, tmp_path
):
    """Stale claim directories are pruned once per cache root (not only on call 1)."""
    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    _host(monkeypatch, 2)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(tpu_compiler, "_graph_fingerprint", lambda graph: "fp" * 16)
    monkeypatch.setattr(peer_replay, "_claim_call_counter", itertools.count(1))
    monkeypatch.setattr(peer_replay, "_pruned_claims_roots", set())

    stale_cutoff = time.time() - peer_replay._STALE_CLAIM_AGE_S - 60.0
    for root in ("profile_cache", "torch_compile_cache"):
        stale = tmp_path / root / "hash1" / "peer_claims" / "old_run"
        stale.mkdir(parents=True)
        os.utime(stale, (stale_cutoff, stale_cutoff))

    vllm_config = SimpleNamespace(
        additional_config={
            "peer_replay_scheduler": "claims",
            PEER_REPLAY_RUN_ID_KEY: "fresh_run",
        }
    )

    for root in ("profile_cache", "torch_compile_cache"):
        backend = SimpleNamespace(
            graph=_GRAPH,
            vllm_config=vllm_config,
            range_entries={
                Range(16, 16): piecewise_backend.RangeEntry(compile_range=Range(16, 16))
            },
            vllm_backend=SimpleNamespace(
                compiler_manager=SimpleNamespace(
                    cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                    cache={},
                    is_cache_updated=False,
                    compile=lambda *a, **k: (lambda *x: x),
                    disable_cache=False,
                    compiler=SimpleNamespace(
                        cache_dir=str(
                            tmp_path / root / "hash1" / "rank_0_0" / "backbone"
                        )
                    ),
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

    assert not (
        tmp_path / "profile_cache" / "hash1" / "peer_claims" / "old_run"
    ).exists()
    assert not (
        tmp_path / "torch_compile_cache" / "hash1" / "peer_claims" / "old_run"
    ).exists()


def test_claims_profile_cache_compiles_without_peer_claims(
    compile_all_ranges, tmp_path, monkeypatch
):
    """Profile-run buckets under profile_cache must compile in every engine."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import peer_replay
    from vllm_torchtpu.runner.utils import PEER_REPLAY_RUN_ID_KEY

    monkeypatch.setattr(envs, "TPU_PARALLEL_PRECOMPILE", True)
    monkeypatch.setattr(envs, "TPU_PRECOMPILE_PEER_REPLAY", True)
    monkeypatch.setenv("LOCAL_RANK", "0")

    claimed_calls = []
    monkeypatch.setattr(
        peer_replay,
        "compile_claimed",
        lambda *args, **kwargs: claimed_calls.append(args) or True,
    )

    compiled_ranges = []
    profile_dir = tmp_path / "profile_cache" / "hash1"
    vllm_config = SimpleNamespace(
        additional_config={
            "peer_replay_scheduler": "claims",
            PEER_REPLAY_RUN_ID_KEY: "run1",
        },
        compilation_config=SimpleNamespace(cache_dir=str(profile_dir)),
    )
    backend = SimpleNamespace(
        graph=_GRAPH,
        vllm_config=vllm_config,
        range_entries={
            Range(16, 16): piecewise_backend.RangeEntry(compile_range=Range(16, 16))
        },
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(
                cache_file_path="/tmp/fake_cm/vllm_compile_cache.py",
                cache={},
                is_cache_updated=False,
                compile=lambda *a, **k: (compiled_ranges.append(a) or (lambda *x: x)),
                disable_cache=False,
                compiler=SimpleNamespace(
                    cache_dir=str(profile_dir / "rank_0_0" / "backbone")
                ),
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

    assert claimed_calls == []
    assert len(compiled_ranges) == 1


# --- rank-dependent graphs: their artifacts are rank-salted, no peer replays them ---


def test_rank_dependent_graph_compiles_every_range_without_waiting(
    compile_all_ranges, monkeypatch
):
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "graph_is_rank_dependent", lambda g: True)
    agreed = []
    monkeypatch.setattr(
        tpu_compiler, "agree_all_ranks", lambda ok: agreed.append(ok) or ok
    )
    for rank in range(8):
        calls = _compile(compile_all_ranges, monkeypatch, rank)
        assert all(wait == 0.0 for _, wait in calls)
        assert sorted(end for end, _ in calls) == SIZES
    assert agreed == [True] * 8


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


def test_rank_dependent_failure_on_another_rank_fails_here(
    compile_all_ranges, monkeypatch
):
    from vllm_torchtpu.compilation import graph_fingerprint

    monkeypatch.setattr(graph_fingerprint, "graph_is_rank_dependent", lambda g: True)
    monkeypatch.setattr(tpu_compiler, "agree_all_ranks", lambda ok: False)
    with pytest.raises(RuntimeError, match="another rank"):
        _compile(compile_all_ranges, monkeypatch, 0)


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


def test_deferred_splits_only_the_rank_dependent_traces_off(
    compile_all_ranges, monkeypatch
):
    """compile_deferred brings several traces' buckets in one call: a
    rank-dependent trace's buckets are compiled on every rank, and the other
    traces' buckets keep one owner per host."""
    from vllm_torchtpu.compilation import graph_fingerprint

    rank_graph = fx.symbolic_trace(torch.nn.Identity())
    monkeypatch.setattr(
        graph_fingerprint, "graph_is_rank_dependent", lambda g: g is rank_graph
    )
    agreed = []
    monkeypatch.setattr(
        tpu_compiler, "agree_all_ranks", lambda ok: agreed.append(ok) or ok
    )
    dependent = [16, 32, 64]
    owned = []
    for rank in range(8):
        calls, _, _ = _compile_deferred(
            monkeypatch, rank, graphs=(rank_graph, _GRAPH, _GRAPH)
        )
        accepted = calls[:9]
        assert sorted(end for end, wait in accepted if end in dependent) == dependent
        assert all(wait == 0.0 for end, wait in accepted if end in dependent)
        owned += [end for end in _owned(accepted) if end not in dependent]
    assert agreed == [True] * 8
    assert sorted(owned) == [s for s in SIZES if s not in dependent]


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


def test_deferred_saves_each_unique_compiler_manager_once(
    compile_all_ranges, monkeypatch
):
    """compile_deferred() persists vllm_compile_cache.py after deferred compiles:
    once per unique compiler_manager, merged across managers that share
    ``cache_file_path`` when at least one updated, and skipping clean groups."""
    _host(monkeypatch, ranks_per_host=None)
    monkeypatch.setenv("LOCAL_RANK", "0")

    def _make_backend(cm, trace_idx, sub_idx, size):
        entry = piecewise_backend.RangeEntry(compile_range=Range(size, size))
        entry._tpu_deferred = "compile"
        return SimpleNamespace(
            graph=_GRAPH,
            vllm_config=None,
            range_entries={Range(size, size): entry},
            _tpu_trace=trace_idx,
            _tpu_serves=None,
            vllm_backend=SimpleNamespace(
                compiler_manager=cm,
                inductor_config={},
                is_encoder=False,
            ),
            compilation_config=None,
            piecewise_compile_index=sub_idx,
            total_piecewise_compiles=2,
            _log_compile_start=lambda compile_range: None,
        )

    def _make_cm(name, cache_file_path, *, preloaded=None, updates_cache=True):
        cm = SimpleNamespace(
            cache_file_path=cache_file_path,
            cache=dict(preloaded or {}),
            is_cache_updated=False,
            disable_cache=False,
        )

        def _compile(graph, args, *rest, compile_range, **kwargs):
            if updates_cache:
                cm.cache[(compile_range, 0, "tpu")] = name
                cm.is_cache_updated = True
            return lambda *x: x

        cm.compile = _compile
        return cm

    # Case 1: Distinct updated cache_file_path groups each save only their own
    # keys once, while an untouched clean group does not save.
    saves_a = []
    cm_a = _make_cm("shared_a", "/tmp/path_a/vllm_compile_cache.py")
    cm_a.save_to_file = lambda: saves_a.append(dict(cm_a.cache))

    saves_b = []
    cm_b = _make_cm("shared_b", "/tmp/path_b/vllm_compile_cache.py")
    cm_b.save_to_file = lambda: saves_b.append(dict(cm_b.cache))

    saves_clean = []
    cm_clean = _make_cm(
        "clean", "/tmp/path_clean/vllm_compile_cache.py", updates_cache=False
    )
    cm_clean.save_to_file = lambda: saves_clean.append(dict(cm_clean.cache))

    assert shape_variants._deferred_compiler is not None
    backends_case1 = [
        _make_backend(cm_a, 0, 0, 16),
        _make_backend(cm_a, 0, 1, 32),
        _make_backend(cm_b, 1, 0, 48),
        _make_backend(cm_clean, 2, 0, 64),
    ]
    pre_case1 = shape_variants.snapshot_compiler_managers(backends_case1)
    for b in backends_case1:
        for e in b.range_entries.values():
            b.vllm_backend.compiler_manager.compile(
                b.graph, [], {}, e.compile_range, compile_range=e.compile_range
            )
    shape_variants.persist_compiler_managers(
        backends_case1, pre_compile_caches=pre_case1
    )
    assert saves_a == [
        {
            (Range(16, 16), 0, "tpu"): "shared_a",
            (Range(32, 32), 0, "tpu"): "shared_a",
        }
    ]
    assert saves_b == [{(Range(48, 48), 0, "tpu"): "shared_b"}]
    assert saves_clean == []

    # Case 2: Multiple managers sharing cache_file_path, including:
    # (a) an un-updated later manager holding a stale colliding entry + kept key
    # (b) two updated managers that both preloaded stale entries from disk
    # -> newly compiled keys win over stale preloads and kept entries survive.
    saved_payloads = []
    shared_key = (Range(16, 16), 0, "tpu")
    second_key = (Range(32, 32), 0, "tpu")
    kept_key = (Range(64, 64), 0, "tpu")
    preloaded = {
        shared_key: "stale",
        second_key: "stale",
        kept_key: "kept",
    }
    cm0 = _make_cm("trace0", "/tmp/shared/vllm_compile_cache.py", preloaded=preloaded)
    cm1 = _make_cm("trace1", "/tmp/shared/vllm_compile_cache.py", preloaded=preloaded)
    cm_stale_tail = _make_cm(
        "tail",
        "/tmp/shared/vllm_compile_cache.py",
        preloaded=preloaded,
        updates_cache=False,
    )
    for tag, cm in (("trace0", cm0), ("trace1", cm1), ("tail", cm_stale_tail)):
        cm.save_to_file = lambda t=tag, m=cm: saved_payloads.append((t, dict(m.cache)))

    backends_case2 = [
        _make_backend(cm0, 0, 0, 16),
        _make_backend(cm1, 1, 0, 32),
        _make_backend(cm_stale_tail, 2, 0, 64),
    ]
    pre_case2 = shape_variants.snapshot_compiler_managers(backends_case2)
    for b in backends_case2:
        for e in b.range_entries.values():
            b.vllm_backend.compiler_manager.compile(
                b.graph, [], {}, e.compile_range, compile_range=e.compile_range
            )
    shape_variants.persist_compiler_managers(
        backends_case2, pre_compile_caches=pre_case2
    )
    assert len(saved_payloads) == 1
    assert saved_payloads[0][0] == "trace1"
    assert saved_payloads[0][1] == {
        shared_key: "trace0",
        second_key: "trace1",
        kept_key: "kept",
    }
