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
"""Metadata/input shared features (default off == main): steady_decode_metadata
(runner/steady_decode_metadata.py), zero_padded_seq_lens,
block_table_upload_reuse and the stage timing variants."""

import random
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from runner_input_test_utils import _make_runner, _scheduler_output

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import stage_timing
from vllm_torchtpu.runner import steady_decode_metadata as steady_md
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _features(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        model_features, "_current", model_features.SharedFeatures(**kwargs)
    )


def _decode_runner(num_reqs: int, computed: list[int]):
    runner = _make_runner(
        num_computed_tokens=computed,
        prompt_tokens=[c + 64 for c in computed],
        scheduled_tokens=[1] * num_reqs,
        token_paddings=[8, 16, 32, 64],
        pcp_size=1,
    )
    runner._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()
    for name in ("_steady_decode_lookup", "_steady_walk_margin"):
        setattr(runner, name, types.MethodType(getattr(TPUModelRunner, name), runner))
    return runner


def _quiet(scheduled):
    so = _scheduler_output(scheduled)
    so.scheduled_new_reqs = []
    so.finished_req_ids = set()
    so.scheduled_cached_reqs = SimpleNamespace(resumed_req_ids=set())
    return so


def _step(runner, num_reqs):
    out = TPUModelRunner._prepare_inputs(runner, _quiet([1] * num_reqs), 0, num_reqs)
    md = out[0]["layer.0"]
    ctx = runner._attn_metadata_builder_ctx
    return {
        "input_ids": runner.input_ids_cpu.clone(),
        "positions": runner.positions_cpu.clone(),
        "qsl_np": runner.query_start_loc_np.copy(),
        "seq_lens_np": runner.seq_lens_np.copy(),
        "query_start_loc": md.query_start_loc.clone(),
        "seq_lens": md.seq_lens.clone(),
        "logits_indices": out[1].clone(),
        "steady_hit": ctx.steady_hit,
        "steady_walk_bounds": ctx.steady_walk_bounds,
    }


def test_steady_decode_metadata_matches_full_rebuild(monkeypatch):
    """Repeated pure-decode steps: the feature-on runner reuses its batch-shape
    products and produces the same inputs as the feature-off runner."""
    computed = [5, 9, 13]
    off = _decode_runner(3, computed)
    on = _decode_runner(3, computed)
    hits = []
    for step in range(6):
        _features(monkeypatch)
        full = _step(off, 3)
        _features(monkeypatch, steady_decode_metadata=True)
        inc = _step(on, 3)
        for key in ("input_ids", "positions", "qsl_np", "seq_lens_np"):
            assert np.array_equal(np.asarray(full[key]), np.asarray(inc[key])), key
        for key in ("query_start_loc", "seq_lens", "logits_indices"):
            assert torch.equal(full[key], inc[key]), (step, key)
        assert full["steady_hit"] is False and full["steady_walk_bounds"] is None
        assert inc["steady_walk_bounds"] is not None
        hits.append(inc["steady_hit"])
        for runner in (off, on):
            runner.input_batch.num_computed_tokens_cpu += 1
    assert hits == [False] + [True] * 5
    assert on._steady_decode_cache.hits == 5
    assert off._steady_decode_cache.hits == off._steady_decode_cache.misses == 0


def test_steady_decode_lookup_rejects_noisy_steps(monkeypatch):
    _features(monkeypatch, steady_decode_metadata=True)
    runner = _decode_runner(2, [3, 4])
    so = _quiet([1, 1])
    so.finished_req_ids = {"gone"}
    args = (so, 0, 2, np.array([1, 1], dtype=np.int32), True, 0, 2)
    entry, key, _ = runner._steady_decode_lookup(*args)
    assert entry is None and key is None
    runner.uses_mrope = True
    entry, key, _ = runner._steady_decode_lookup(_quiet([1, 1]), *args[1:])
    assert key is None


@pytest.mark.parametrize("enabled", [False, True])
def test_zero_padded_seq_lens(monkeypatch, enabled):
    _features(monkeypatch, zero_padded_seq_lens=enabled)
    runner = _decode_runner(2, [3, 4])
    runner.seq_lens_np[:] = 99
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 0, 2)
    assert runner.seq_lens_np[:2].tolist() == [4, 5]
    tail = runner.seq_lens_np[2:8].tolist()
    assert tail == ([0] * 6 if enabled else [99] * 6)


def _block_table_runner():
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _staged_block_tables_reuse={},
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
    )
    runner._stage_block_tables = types.MethodType(
        TPUModelRunner._stage_block_tables, runner
    )
    return runner


def test_block_table_upload_reuse():
    runner = _block_table_runner()
    stage = runner._stage_block_tables
    host = torch.tensor([1, 2, 3], dtype=torch.int32)
    first = stage((0, 1), host)
    # Same bytes in a registered staging buffer: the previous upload comes
    # back and the buffer is freed for reuse.
    again_host = host.clone()
    runner._registered_h2d_sources.add(id(again_host))
    assert stage((0, 1), again_host) is first
    assert runner._free_h2d_sources[(3, torch.int32)] == [again_host]
    # Another walk or changed bytes upload.
    assert stage((2,), host.clone()) is not first
    changed = stage((0, 1), torch.tensor([1, 2, 4], dtype=torch.int32))
    assert changed is not first and changed.tolist() == [1, 2, 4]


def test_make_stage_timing_variants(monkeypatch):
    assert type(stage_timing.make_stage_timing(0)) is stage_timing.RunnerStageTiming
    assert isinstance(
        stage_timing.make_stage_timing(0, needs_sink=True),
        stage_timing.SinkStageTiming,
    )
    host_only = stage_timing.make_stage_timing(0, host_only=True)
    assert isinstance(host_only, stage_timing.HostOnlyStageTiming)
    with host_only.stage("s"):
        pass
    cpu, device = host_only.take_samples()
    assert [s[1] for s in cpu] == ["s"] and device == []


@pytest.mark.parametrize("host_only", [False, True])
def test_sink_stage_timing_records_only_with_a_connector(monkeypatch, host_only):
    events = MagicMock()
    monkeypatch.setattr(stage_timing, "TpuEvent", events)
    sink = {"on": False}
    monkeypatch.setattr(stage_timing, "has_kv_transfer_group", lambda: sink["on"])
    timing = stage_timing.make_stage_timing(0, needs_sink=True, host_only=host_only)
    with timing.stage("a"), timing.host_stage("b"):
        pass
    assert timing.take_samples() == ([], [])
    sink["on"] = True
    with timing.stage("a"):
        pass
    cpu, _ = timing.take_samples()
    assert [s[1] for s in cpu] == ["a"]
    assert events.called is (not host_only)


def test_key_rejects_non_steady_chunks():
    ids = ("a", "b")
    four = np.array([4, 4], dtype=np.int32)
    drafts = np.array([3, 3], dtype=np.int32)
    kw = dict(
        start_index=0,
        batch_num_reqs=2,
        use_max_model_len=True,
        target_num_reqs=8,
        padded_num_reqs=8,
        rpa_num_decode_reqs=0,
        num_windowed_reqs=2,
    )
    base = steady_md.steady_decode_key(ids, four, drafts, **kw)
    assert base is not None
    assert base == steady_md.steady_decode_key(ids, four.copy(), drafts.copy(), **kw)
    # Prefill piece: more tokens than drafts + 1.
    assert (
        steady_md.steady_decode_key(ids, np.array([4, 9], np.int32), drafts, **kw)
        is None
    )
    # Second chunk / partial chunk.
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "start_index": 1})
        is None
    )
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "batch_num_reqs": 3})
        is None
    )
    # Reorder, different counts and different buckets change the key.
    assert steady_md.steady_decode_key(("b", "a"), four, drafts, **kw) != base
    fewer = np.array([2, 2], dtype=np.int32)
    assert steady_md.steady_decode_key(ids, fewer + 1, fewer, **kw) != base
    assert (
        steady_md.steady_decode_key(ids, four, drafts, **{**kw, "padded_num_reqs": 16})
        != base
    )
    # Plain decode without speculative decoding.
    ones = np.ones(2, dtype=np.int32)
    assert steady_md.steady_decode_key(ids, ones, None, **kw) is not None
    assert steady_md.steady_decode_key(ids, ones + 1, None, **kw) is None


def test_scheduler_output_is_quiet():
    quiet = SimpleNamespace(
        scheduled_new_reqs=[],
        finished_req_ids=set(),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    assert steady_md.scheduler_output_is_quiet(quiet)
    for field, value in (
        ("scheduled_new_reqs", [object()]),
        ("finished_req_ids", {"x"}),
        ("preempted_req_ids", {"x"}),
        ("scheduled_cached_reqs", SimpleNamespace(resumed_req_ids={"x"})),
        (
            "scheduled_cached_reqs",
            SimpleNamespace(resumed_from_preemption=[False, True]),
        ),
    ):
        noisy = SimpleNamespace(**{**vars(quiet), field: value})
        assert not steady_md.scheduler_output_is_quiet(noisy), field


def test_mamba_offsets_stable_matches_brute_force():
    """The endpoint check equals checking every device seq_lens value the two
    bounds allow."""
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randrange(1, 4)
        margin = rng.randrange(0, 5)
        geom = tuple(
            (0, rng.choice([4, 8, 64]), rng.choice([4, 16, 64]), None)
            for _ in range(rng.randrange(1, 3))
        )
        tail = bytes(rng.randrange(2))
        prev_hi = np.array([rng.randrange(0, 200) for _ in range(n)], dtype=np.int64)
        hi = prev_hi + np.array([rng.randrange(0, 6) for _ in range(n)])
        prev = (prev_hi - margin, prev_hi, tail)
        cur = (hi - margin, hi, tail if rng.random() < 0.95 else b"z")
        expect = cur[2] == tail
        for i in range(n):
            values = range(
                int(min(prev[0][i], cur[0][i])), int(max(prev_hi[i], hi[i])) + 1
            )
            for _, t, bs, _ in geom:
                seen = {(v > 0, min(max((v - 1) // bs, 0), t - 1)) for v in values}
                expect = expect and len(seen) == 1 and min(values) > 0
        assert steady_md.mamba_offsets_stable(prev, cur, geom) == expect


def test_walk_seq_bounds():
    seq = np.array([10, 20, 0, 0, 7], dtype=np.int32)
    lo, hi, tail = steady_md.walk_seq_bounds(seq, 2, 4, margin=4)
    assert lo.tolist() == [6, 16] and hi.tolist() == [10, 20]
    assert tail == np.array([0, 0], dtype=np.int32).tobytes()
