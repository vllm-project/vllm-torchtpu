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

import dataclasses
import random
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from runner_input_test_utils import _make_runner, _scheduler_output
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_torchtpu.layers.core import attention_metadata
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder,
    AttentionMetadataBuilderContext,
)
from vllm_torchtpu.runner import stage_timing, tpu_runner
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
    runner.uses_mrope = True
    entry, key, _ = steady_md.lookup(runner, _quiet([1, 1]), *args[1:])
    assert key is None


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
        ({"req0": 0, "req1": 1, "req2": 2}, [0, 1, 0]),
        ({"req0": 0, "req1": 1, "req2": 2}, [1, 0, 0]),
        ({"req0": 2, "req1": 0, "req2": 1}, [1, 1, 0]),
        ({"req0": 2, "req1": 0, "req2": 1}, [0, 0, 1]),
        ({"req0": 1, "req1": 2, "req2": 0}, [0, 1, 1]),
    ]
    hits = []
    for step, (index_of, rejected) in enumerate(steps):
        _features(monkeypatch)
        full = _spec_step(off, 3, index_of, rejected)
        _features(monkeypatch, steady_decode_metadata=True)
        inc = _spec_step(on, 3, index_of, rejected)
        for key in ("positions", "query_start_loc", "seq_lens", "logits_indices"):
            assert torch.equal(full[key], inc[key]), (step, key)
        hits.append(inc["steady_hit"])
        for runner in (off, on):
            runner.input_batch.num_computed_tokens_cpu += 2
    assert hits == [False] + [True] * 4
    assert on._steady_decode_cache.hits == 4


@pytest.mark.parametrize("enabled", [False, True])
def test_zero_padded_seq_lens(monkeypatch, enabled):
    """The zeroing lands before the seq_lens upload: the device seq_lens the
    attention metadata gets (uploads copy, as on a device) carry it too."""
    real_to = torch.Tensor.to

    def copying_to(self, *args, **kwargs):
        out = real_to(self, *args, **kwargs)
        return out.clone() if out is self else out

    monkeypatch.setattr(torch.Tensor, "to", copying_to)
    _features(monkeypatch, zero_padded_seq_lens=enabled)
    runner = _decode_runner(2, [3, 4])
    runner.seq_lens_np[:] = 99
    target = runner.num_reqs_max_model_len
    assert 2 < target < len(runner.seq_lens_np)
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1]), 0, 2)
    assert runner.seq_lens_np[:2].tolist() == [4, 5]
    padded = runner.seq_lens_np[2:target].tolist()
    assert padded == ([0] if enabled else [99]) * (target - 2)
    uploaded = runner._attn_metadata_builder_ctx.seq_lens
    assert uploaded[:2].tolist() == [4, 5]
    assert uploaded[2:target].tolist() == ([0] if enabled else [99]) * (target - 2)
    # Past the uploaded slots nothing is written.
    assert (runner.seq_lens_np[target:] == 99).all()


def _block_table_runner():
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _h2d_reuse={},
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
    )
    for name in (
        "_stage_block_tables",
        "_upload_unless_unchanged",
        "_free_unread_h2d_source",
    ):
        setattr(runner, name, types.MethodType(getattr(TPUModelRunner, name), runner))
    return runner


def test_block_table_upload_reuse():
    runner = _block_table_runner()
    stage = runner._stage_block_tables
    host = torch.tensor([1, 2, 3], dtype=torch.int32)
    first = stage((0, 1), host)
    # One `_upload_unless_unchanged` slot per walk; stage_h2d_upload keeps the source.
    assert runner._h2d_reuse[("block_tables", 0, 1)][2] is None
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


def _builder_runner(monkeypatch, uploads):
    """The runner stand-in of tests/layers/core/test_attention_metadata.py
    (TestAttentionMetadataBuilderPlumbing), with uploads that copy (on the
    CPU `host.to(device)` returns the host itself) and count."""
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.block_size = 16
    runner.max_num_reqs = 4
    runner.most_model_len = None
    runner.position_ids = torch.full((8,), 42, dtype=torch.int32)
    runner._unfenced_h2d_sources = []
    runner._free_h2d_sources = {}
    runner._registered_h2d_sources = set()
    runner._unified_kv_layout = False
    runner.pcp_manager = None
    runner.model_adapter = None
    runner._h2d_reuse = {}
    table = MagicMock()
    table.max_num_blocks_per_req = 4
    table.get_cpu_tensor.return_value = torch.arange(16, dtype=torch.int32).reshape(
        4, 4
    )
    runner.input_batch.block_table = [table]
    builder = AttentionMetadataBuilder(
        kv_cache_spec=FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=16384,
        ),
        layer_names=["attn.0"],
        vllm_config=MagicMock(),
        device=runner.device,
        runner=runner,
        kv_cache_group_id=0,
    )
    runner.attn_groups = [
        [SimpleNamespace(metadata_builders=[builder], layer_names=["attn.0"])]
    ]
    for name in (
        "_stage_block_tables",
        "_upload_unless_unchanged",
        "_free_unread_h2d_source",
    ):
        setattr(runner, name, types.MethodType(getattr(TPUModelRunner, name), runner))

    def upload(_runner, host):
        uploads.append(host.clone())
        return host.clone()

    monkeypatch.setattr(attention_metadata, "stage_h2d_upload", upload)
    monkeypatch.setattr(tpu_runner, "stage_h2d_upload", upload)
    return runner


def _new_walk(runner):
    runner._attn_metadata_builder_ctx = AttentionMetadataBuilderContext(
        num_reqs=4,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.ones((4,), dtype=torch.int32),
        query_start_loc=torch.arange(5, dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 4], dtype=torch.int32),
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("method", ["_build_attention_metadata", "for_layers"])
def test_block_table_upload_reuse_through_builders(monkeypatch, enabled, method):
    """Both builder walks pass `_stage_block_tables` to
    `stage_block_table_uploads` only with the feature: a repeated walk with
    the same tables then uploads nothing, and every walk builds the same
    block tables in both modes."""
    _features(monkeypatch, block_table_upload_reuse=enabled)
    uploads: list[torch.Tensor] = []
    runner = _builder_runner(monkeypatch, uploads)

    def walk():
        _new_walk(runner)
        if method == "for_layers":
            md = TPUModelRunner.build_attention_metadata_for_layers(
                runner, {"attn.0"}, 4
            )
        else:
            md, _ = TPUModelRunner._build_attention_metadata(
                runner, num_reqs=4, num_reqs_padded=4
            )
        return md["attn.0"].block_tables.clone()

    first = walk()
    again = walk()
    assert torch.equal(first, again)
    assert len(uploads) == (1 if enabled else 2)
    # Changed tables upload again in both modes.
    table = runner.input_batch.block_table[0].get_cpu_tensor.return_value
    table[0, 0] = 77
    changed = walk()
    assert len(uploads) == (2 if enabled else 3)
    assert not torch.equal(changed, first)
    assert int(changed.reshape(-1)[0]) == 77


@pytest.mark.parametrize(
    "needs_sink, host_only, expected",
    [
        (False, False, stage_timing.RunnerStageTiming),
        (True, False, stage_timing.SinkStageTiming),
        (False, True, stage_timing.HostOnlyStageTiming),
        (True, True, stage_timing._SinkHostOnlyStageTiming),
    ],
)
def test_make_stage_timing_follows_the_shared_features(
    monkeypatch, needs_sink, host_only, expected
):
    turn_on(
        monkeypatch,
        stage_timing_needs_sink=needs_sink,
        stage_timing_host_only=host_only,
    )
    assert type(stage_timing.make_stage_timing(0)) is expected


def test_host_only_stage_timing_records_host_samples(monkeypatch):
    turn_on(monkeypatch, stage_timing_host_only=True)
    host_only = stage_timing.make_stage_timing(0)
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
    turn_on(monkeypatch, stage_timing_needs_sink=True, stage_timing_host_only=host_only)
    timing = stage_timing.make_stage_timing(0)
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
