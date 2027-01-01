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
"""Metadata/input shared feature (default off == main): steady_decode_metadata
(runner/steady_decode_metadata.py)."""

import dataclasses
import random
import types
from types import SimpleNamespace

import numpy as np
import torch
from model_features_test_utils import turn_on
from runner_input_test_utils import _make_runner, _scheduler_output
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import steady_decode_metadata as steady_md
from vllm_torchtpu.runner.speculative_decoding_manager import SpeculativeDecodingManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncPreResults


def _features(monkeypatch, **kwargs) -> None:
    turn_on(monkeypatch, **kwargs)


def _decode_runner(num_reqs: int, computed: list[int]):
    runner = _make_runner(
        num_computed_tokens=computed,
        prompt_tokens=[c + 64 for c in computed],
        scheduled_tokens=[1] * num_reqs,
        token_paddings=[8, 16, 32, 64],
        pcp_size=1,
    )
    runner._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()
    runner._steady_walk_margin = types.MethodType(
        TPUModelRunner._steady_walk_margin, runner
    )
    return runner


def _quiet(scheduled):
    so = _scheduler_output(scheduled)
    so.scheduled_new_reqs = []
    so.finished_req_ids = set()
    so.preempted_req_ids = None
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
    entry, key, _ = steady_md.lookup(runner, *args)
    assert entry is None and key is None
    for attr, value in (
        ("uses_mrope", True),
        ("lora_config", object()),
        ("_pcp_enabled", True),
    ):
        gated = _decode_runner(2, [3, 4])
        setattr(gated, attr, value)
        entry, key, _ = steady_md.lookup(gated, _quiet([1, 1]), *args[1:])
        assert entry is None and key is None, attr


def test_steady_decode_miss_clears_entry_and_rebuilds_qsl(monkeypatch):
    """An intervening noisy step must clear the cached entry so a later step
    with the same steady key misses and rebuilds query_start_loc_np."""
    _features(monkeypatch, steady_decode_metadata=True)
    runner = _decode_runner(3, [5, 9, 13])
    first = _step(runner, 3)
    assert first["steady_hit"] is False
    assert runner._steady_decode_cache.entry is not None
    expected_qsl = first["qsl_np"].copy()

    # Intervening noisy step clears the cache entry and overwrites qsl_np.
    noisy = _quiet([1, 1, 1])
    noisy.finished_req_ids = {"gone"}
    TPUModelRunner._prepare_inputs(runner, noisy, 0, 3)
    assert runner._steady_decode_cache.entry is None
    runner.query_start_loc_np[:] = -99

    # Same steady key returns: must miss and rebuild query_start_loc_np.
    after = _step(runner, 3)
    assert after["steady_hit"] is False
    assert np.array_equal(after["qsl_np"], expected_qsl)


def _spec_runner(num_reqs: int, computed: list[int]):
    """`_decode_runner` with async scheduling and one draft per request."""
    runner = _make_runner(
        num_computed_tokens=computed,
        prompt_tokens=[c + 64 for c in computed],
        scheduled_tokens=[2] * num_reqs,
        token_paddings=[8, 16, 32, 64],
        pcp_size=1,
        mtp_enabled=True,
    )
    runner.scheduler_config.async_scheduling = True
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=1)
    runner.spec_decode_manager = SpeculativeDecodingManager(runner)
    runner._steady_decode_cache = steady_md.SteadyDecodeMetadataCache()
    runner._steady_walk_margin = types.MethodType(
        TPUModelRunner._steady_walk_margin, runner
    )
    return runner


def _spec_step(runner, num_reqs, index_of, rejected):
    so = _quiet([2] * num_reqs)
    so.scheduled_spec_decode_tokens = {f"req{i}": [3] for i in range(num_reqs)}
    runner._pre_async_results = AsyncPreResults(
        req_ids=list(index_of),
        next_tokens_tpu=torch.zeros((num_reqs, 2), dtype=torch.int32),
        request_seq_lens=[],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy=dict(index_of),
        spec_decode_num_rejected_tokens=torch.tensor(rejected, dtype=torch.int32),
    )
    out = TPUModelRunner._prepare_inputs(runner, so, 0, num_reqs)
    md = out[0]["layer.0"]
    return {
        "positions": runner.position_ids.clone(),
        "query_start_loc": md.query_start_loc.clone(),
        "seq_lens": md.seq_lens.clone(),
        "logits_indices": out[1].clone(),
        "steady_hit": runner._attn_metadata_builder_ctx.steady_hit,
    }


def test_steady_decode_metadata_async_spec_matches_full_rebuild(monkeypatch):
    """Async speculative steps (two tokens per request) whose previous-result
    positions (`req_id_to_index_copy`) change between steps: the feature-on
    runner hits its cache and still gives the same seq_lens, positions and
    query_start_loc as the full rebuild. Uploads copy, as on a device (on the
    CPU `host.to(device)` returns the host itself), so a stale reused upload
    would show."""
    real_to = torch.Tensor.to

    def copying_to(self, *args, **kwargs):
        out = real_to(self, *args, **kwargs)
        return out.clone() if out is self else out

    monkeypatch.setattr(torch.Tensor, "to", copying_to)
    computed = [5, 9, 13]
    off = _spec_runner(3, computed)
    on = _spec_runner(3, computed)
    steps = [
        ({"req0": 0, "req1": 1, "req2": 2}, [0, 1, 0], None),
        ({"req0": 0, "req1": 1, "req2": 2}, [1, 0, 0], None),
        ({"req0": 0, "req1": 1, "req2": 2}, [0, 1, 0], 16),
        ({"req0": 2, "req1": 0, "req2": 1}, [1, 1, 0], 16),
        ({"req0": 2, "req1": 0, "req2": 1}, [0, 0, 1], None),
        ({"req0": 1, "req1": 2, "req2": 0}, [0, 1, 1], None),
    ]
    hits = []
    for step, (index_of, rejected, dp_bucket) in enumerate(steps):
        for runner in (off, on):
            runner._dp_target_bucket = dp_bucket
        _features(monkeypatch)
        full = _spec_step(off, 3, index_of, rejected)
        _features(monkeypatch, steady_decode_metadata=True)
        inc = _spec_step(on, 3, index_of, rejected)
        for key in ("positions", "query_start_loc", "seq_lens", "logits_indices"):
            assert torch.equal(full[key], inc[key]), (step, key)
        hits.append(inc["steady_hit"])
        for runner in (off, on):
            runner.input_batch.num_computed_tokens_cpu += 2
    assert hits == [False] + [True] * 5
    assert on._steady_decode_cache.hits == 5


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
    # Empty batch.
    empty = np.array([], dtype=np.int32)
    assert (
        steady_md.steady_decode_key((), empty, empty, **{**kw, "batch_num_reqs": 0})
        is None
    )
    # Reorder, different counts and different buckets/shape params change the key.
    assert steady_md.steady_decode_key(("b", "a"), four, drafts, **kw) != base
    fewer = np.array([2, 2], dtype=np.int32)
    assert steady_md.steady_decode_key(ids, fewer + 1, fewer, **kw) != base
    for field, value in (
        ("use_max_model_len", False),
        ("target_num_reqs", 16),
        ("padded_num_reqs", 16),
        ("rpa_num_decode_reqs", 1),
        ("num_windowed_reqs", 1),
    ):
        assert (
            steady_md.steady_decode_key(ids, four, drafts, **{**kw, field: value})
            != base
        ), field
    # Plain decode without speculative decoding.
    ones = np.ones(2, dtype=np.int32)
    assert steady_md.steady_decode_key(ids, ones, None, **kw) is not None
    assert steady_md.steady_decode_key(ids, ones + 1, None, **kw) is None


def test_scheduler_output_is_quiet():
    quiet = SchedulerOutput.make_empty()
    assert steady_md.scheduler_output_is_quiet(quiet)
    # A resumed request comes back in scheduled_new_reqs.
    for field, value in (
        ("scheduled_new_reqs", [object()]),
        ("finished_req_ids", {"x"}),
        ("preempted_req_ids", {"x"}),
    ):
        noisy = dataclasses.replace(quiet, **{field: value})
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


def test_steady_decode_metadata_is_graph_neutral(monkeypatch):
    _features(monkeypatch, steady_decode_metadata=True)
    assert model_features.compile_key_features() == {}
