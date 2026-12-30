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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch._inductor.config as inductor_config
import vllm.config
from vllm.compilation import piecewise_backend
from vllm.config.utils import Range
from vllm.distributed import parallel_state

from vllm_torchtpu import _patch_vllm_compile_all_ranges
from vllm_torchtpu.compilation import (
    parallel_precompile,
    shape_variants,
    tpu_compiler,
)

SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


@pytest.fixture
def compile_all_ranges(monkeypatch):
    monkeypatch.setattr(
        vllm.config,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"])
            ),
            parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                data_parallel_size=8,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
            ),
        ),
    )
    monkeypatch.delenv("TPU_PARALLEL_PRECOMPILE", raising=False)
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    monkeypatch.setenv("VLLM_USE_MEGA_AOT_ARTIFACT", "0")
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
        getattr(
            piecewise_backend.PiecewiseBackend.compile_all_ranges,
            "__wrapped__",
            piecewise_backend.PiecewiseBackend.compile_all_ranges,
        ),
    )
    monkeypatch.setattr(
        shape_variants, "_deferred_compiler", shape_variants._deferred_compiler
    )
    _patch_vllm_compile_all_ranges()
    with inductor_config.patch(force_disable_caches=False):
        yield piecewise_backend.PiecewiseBackend.compile_all_ranges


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
    cached=(),
):
    """(range end, peer wait in seconds) per compile, in order."""
    _host(monkeypatch, ranks_per_host)
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    calls = []

    def compile(graph, args, *rest, compile_range, **kwargs):
        calls.append(
            (compile_range.end, getattr(tpu_compiler._peer_wait, "timeout_s", 0.0))
        )
        return lambda *a: a

    # In vLLM's order: smallest range first.
    backend = SimpleNamespace(
        graph=object(),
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
    for size in cached:
        backend.range_entries[Range(size, size)].compiled = True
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


def test_cached_bucket_does_not_shift_other_owners(compile_all_ranges, monkeypatch):
    for rank in (0, 1):
        full = _compile(compile_all_ranges, monkeypatch, rank, ranks_per_host=2)
        partial = _compile(
            compile_all_ranges, monkeypatch, rank, ranks_per_host=2, cached=[4096]
        )
        assert partial == [(size, wait) for size, wait in full if size != 4096]


@pytest.mark.parametrize(
    "model,tp,pp",
    [
        ("OtherModel", 1, 1),
        ("DeepseekV41ForCausalLM", 2, 1),
        ("DeepseekV41ForCausalLM", 1, 4),
    ],
)
def test_unvalidated_model_or_topology_uses_upstream(
    compile_all_ranges, monkeypatch, model, tp, pp
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[model])),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=8,
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
        ),
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    assert _compile(compile_all_ranges, monkeypatch, 1) == [
        (size, 0.0) for size in SIZES
    ]


def test_other_ranges_wait_for_their_owner(compile_all_ranges, monkeypatch):
    calls = _compile(compile_all_ranges, monkeypatch, 0)
    assert calls == [(4096, 0.0)] + [
        (end, parallel_precompile.PEER_WAIT_S)
        for end in [32, 64, 128, 256, 512, 1024, 2048, 16]
    ]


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


@pytest.mark.parametrize(
    "flag,value",
    [
        ("TPU_PARALLEL_PRECOMPILE", "0"),
        ("VLLM_DISABLE_COMPILE_CACHE", "1"),
        ("VLLM_USE_MEGA_AOT_ARTIFACT", "1"),
    ],
)
def test_incompatible_mode_compiles_locally(
    compile_all_ranges, monkeypatch, flag, value
):
    monkeypatch.setenv(flag, value)
    _assert_opted_out(compile_all_ranges, monkeypatch, range(8))


def test_disabled_inductor_cache_compiles_locally(compile_all_ranges, monkeypatch):
    with inductor_config.patch(force_disable_caches=True):
        _assert_opted_out(compile_all_ranges, monkeypatch, range(8))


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
    runs = [
        _compile(compile_all_ranges, monkeypatch, r, disable_cache=True)
        for r in range(8)
    ]
    for calls in runs:
        assert all(wait == 0.0 for _, wait in calls)
        assert sorted(end for end, _ in calls) == SIZES


def _compile_deferred(
    monkeypatch,
    local_rank,
    groups=([16, 32, 64], [128, 256, 512], [1024, 2048, 4096]),
    ranks_per_host=8,
    disable_cache=False,
    num_subgraphs=1,
):
    """Run compile_deferred over several traces' accepted buckets."""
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
    for _ in groups:
        manager = Mock(
            compile=compile,
            disable_cache=disable_cache,
            cache_file_path="vllm_compile_cache.py",
            cache={},
            is_cache_updated=False,
        )
        for subgraph_idx in range(num_subgraphs):
            entries = {}
            for s in SIZES:
                entry = piecewise_backend.RangeEntry(compile_range=Range(s, s))
                entries[Range(s, s)] = entry
            backends.append(
                SimpleNamespace(
                    graph=object(),
                    range_entries=entries,
                    vllm_backend=SimpleNamespace(
                        compiler_manager=manager,
                        inductor_config={},
                        is_encoder=False,
                    ),
                    compilation_config=None,
                    piecewise_compile_index=subgraph_idx,
                    total_piecewise_compiles=num_subgraphs,
                    _log_compile_start=lambda compile_range: None,
                )
            )
    traces = [
        shape_variants.DeferredTrace(
            backend,
            i // num_subgraphs,
            [
                (
                    entry,
                    "compile"
                    if entry.compile_range.end in groups[i // num_subgraphs]
                    else "hand_over",
                )
                for entry in backend.range_entries.values()
            ],
        )
        for i, backend in enumerate(backends)
    ]
    assert shape_variants._deferred_compiler is not None
    shape_variants._deferred_compiler(traces)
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


def test_deferred_splits_subgraphs_across_ranks_and_counts_distinct_traces(
    compile_all_ranges, monkeypatch
):
    """With splitting_ops (multiple PiecewiseBackends per trace), every
    subgraph's accepted buckets are dealt across the host's ranks, and the
    summary log counts distinct traces rather than backends."""
    from vllm_torchtpu.compilation import parallel_precompile

    logged = []

    class _Logger:
        def info(self, msg, *args):
            logged.append(msg % args if args else msg)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(parallel_precompile, "logger", _Logger())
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
