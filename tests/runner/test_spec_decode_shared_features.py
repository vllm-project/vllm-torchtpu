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
"""Async spec-decode shared features (default off == main): spec_tail_compiled,
subst_fresh_ids, subst_extract_fused, seed_copies_late, host_token_lists and
pinned_token_copy."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu import model_features
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner import tpu_runner_async_output as async_output
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    extract_draft_token_ids,
)
from vllm_torchtpu.spec_decode.utils import DraftColumns

K = 2


# Rows `_park_async_spec_source` parks the rejected counts at (above the
# 4-row sampler bucket, as with several chunks per step).
PARK_ROWS = 6


def _features(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        model_features, "_current", model_features.SharedFeatures(**kwargs)
    )


def _bind(runner, *names):
    for name in names:
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _assemble(monkeypatch, enabled: bool, bucketed: bool = False):
    _features(monkeypatch, spec_tail_compiled=enabled)
    runner = SimpleNamespace(
        drafter=SimpleNamespace(bucketed_drafts=bucketed),
        max_num_reqs=4,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _adaptive_verification=None,
        _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
        _async_spec_source_rows=lambda: PARK_ROWS,
    )
    _bind(runner, "_assemble_async_spec_substitution", "_scheduled_draft_counts")
    # Request 0 accepted both drafts, request 1 rejected its second; the
    # sampler output carries two padded rows.
    next_tokens = torch.tensor(
        [
            [5, 6, 7],
            [8, 9, INVALID_TOKEN_ID],
            [INVALID_TOKEN_ID] * 3,
            [INVALID_TOKEN_ID] * 3,
        ]
    )
    # Bucketed drafters keep the sampler's padded rows; others exact rows.
    drafts = torch.tensor([[11, 12], [13, 14], [0, 0], [0, 0]])
    if not bucketed:
        drafts = drafts[:2]
    md = SimpleNamespace(
        draft_lengths=torch.tensor([2, 2, 0, 0], dtype=torch.int32),
        draft_lengths_cpu=np.array([2, 2, 0, 0], dtype=np.int32),
    )
    state = SimpleNamespace(num_reqs_list=[2], spec_decode_metadata_list=[md])
    return runner._assemble_async_spec_substitution(drafts, [next_tokens], state)


@pytest.mark.parametrize("bucketed", [False, True])
def test_spec_tail_matches_per_chunk_assembly(monkeypatch, bucketed):
    chunks, indices, rejected, drafts = _assemble(monkeypatch, False, bucketed)
    t_chunks, t_indices, t_rejected, t_drafts = _assemble(monkeypatch, True, bucketed)
    assert len(chunks) == len(t_chunks) == 1
    src, t_src = chunks[0], t_chunks[0]
    # The compiled tail pads the source to the bound sample_tokens pads to;
    # the tail is never indexed.
    assert t_src.shape[0] == 4 * (1 + K)
    n = min(src.shape[0], t_src.shape[0])
    assert torch.equal(t_src[:n], src[:n])
    assert t_src[:6].tolist() == [7, 11, 12, 9, 13, 14]
    assert indices == t_indices == {0: 0, 1: 1}
    assert torch.equal(rejected[:2], t_rejected[:2])
    assert t_rejected[:2].tolist() == [0, 1]
    # The tail emits the rejected count at the parked length (zero rows past
    # the sampler's rows), so `_park_async_spec_source` pads nothing.
    assert t_rejected.shape[0] == PARK_ROWS
    assert t_rejected[4:].tolist() == [0] * (PARK_ROWS - 4)
    assert drafts == t_drafts == {0: 2, 1: 2}


def test_spec_tail_takes_draft_columns(monkeypatch):
    """Drafts given as the drafter's unstacked columns (DraftColumns) give the
    same tail as the stacked drafts; columns of an unwarmed length are
    stacked first."""
    _features(monkeypatch, spec_tail_compiled=True)
    _, _, rejected, _ = _assemble(monkeypatch, True)
    stacked = _assemble(monkeypatch, True)[0][0]
    # Four rows of capacity, two live requests.
    columns = DraftColumns(
        (torch.tensor([11, 13, 0, 0]), torch.tensor([12, 14, 0, 0])), num_reqs=2
    )
    assert torch.equal(columns.stacked(), torch.tensor([[11, 12], [13, 14]]))
    for column_rows in (frozenset({4}), frozenset()):
        runner = SimpleNamespace(
            drafter=SimpleNamespace(bucketed_drafts=False),
            max_num_reqs=4,
            speculative_config=SimpleNamespace(num_speculative_tokens=K),
            _adaptive_verification=None,
            _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
            _spec_tail_column_rows=column_rows,
            _async_spec_source_rows=lambda: PARK_ROWS,
        )
        _bind(runner, "_assemble_async_spec_substitution", "_scheduled_draft_counts")
        md = SimpleNamespace(
            draft_lengths=torch.tensor([2, 2], dtype=torch.int32),
            draft_lengths_cpu=np.array([2, 2], dtype=np.int32),
        )
        state = SimpleNamespace(num_reqs_list=[2], spec_decode_metadata_list=[md])
        next_tokens = torch.tensor([[5, 6, 7], [8, 9, INVALID_TOKEN_ID]])
        (src,), _, t_rejected, _ = runner._assemble_async_spec_substitution(
            columns, [next_tokens], state
        )
        assert torch.equal(src, stacked)
        assert torch.equal(t_rejected, rejected)


def _takes_columns_runner(**overrides):
    runner = SimpleNamespace(
        _spec_tail_column_rows=frozenset({4}),
        drafter=SimpleNamespace(returns_draft_columns=True),
        _adaptive_verification=None,
        _fence_spec_kv_under_token_copy=False,
        speculative_config=SimpleNamespace(draft_tensor_parallel_size=None),
    )
    runner.__dict__.update(overrides)
    return _bind(runner, "_spec_tail_takes_columns")


def test_spec_tail_takes_columns_only_when_nothing_else_reads_them(monkeypatch):
    state = SimpleNamespace(logits_list=[0], spec_decode_metadata_list=[object()])
    plain = SimpleNamespace(has_structured_output_requests=False)
    _features(monkeypatch, spec_tail_compiled=True)
    assert _takes_columns_runner()._spec_tail_takes_columns(state, plain)
    for overrides in (
        {"_spec_tail_column_rows": frozenset()},
        {"drafter": SimpleNamespace()},
        {"_fence_spec_kv_under_token_copy": True},
        {"speculative_config": SimpleNamespace(draft_tensor_parallel_size=1)},
    ):
        runner = _takes_columns_runner(**overrides)
        assert not runner._spec_tail_takes_columns(state, plain)
    grammar = SimpleNamespace(has_structured_output_requests=True)
    assert not _takes_columns_runner()._spec_tail_takes_columns(state, grammar)
    _features(monkeypatch)
    assert not _takes_columns_runner()._spec_tail_takes_columns(state, plain)


def test_subst_programs_match_eager_substitution():
    source = torch.arange(20, dtype=torch.int64)
    ids = tpu_runner._subst_prefix_impl(source, 6, torch.int32)
    assert ids.dtype == torch.int32
    assert ids.tolist() == list(range(6))
    assert ids.data_ptr() != source.data_ptr()
    logits_indices = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    target = torch.tensor([0, 1, 3, 4, 0, 0], dtype=torch.int32)
    fused_ids, drafts = tpu_runner._subst_prefix_extract_impl(
        source, 6, torch.int32, logits_indices, target
    )
    assert torch.equal(fused_ids, ids)
    assert torch.equal(drafts, extract_draft_token_ids(ids, logits_indices, target))


def _subst_runner(next_tokens_tpu):
    runner = SimpleNamespace(
        _fast_token_substitution=True,
        _is_async_drafter=True,
        _pre_async_results=SimpleNamespace(next_tokens_tpu=next_tokens_tpu),
        _subst_extract_out=None,
        device=torch.device("cpu"),
    )
    return _bind(runner, "_apply_async_token_substitution", "_substitute_fresh_ids")


class _TpuSource:
    """A parked source that reports a TPU device (the fast path only runs
    on TPU); the compiled programs are replaced with their eager bodies."""

    device = SimpleNamespace(type="tpu")

    def __init__(self, values: torch.Tensor):
        self.values = values

    def numel(self) -> int:
        return self.values.numel()


@pytest.mark.parametrize("extract", [False, True])
def test_subst_fresh_ids_path(monkeypatch, extract):
    _features(monkeypatch, subst_fresh_ids=True, subst_extract_fused=extract)
    monkeypatch.setattr(
        tpu_runner,
        "_subst_prefix_compiled",
        lambda src, n, dtype: tpu_runner._subst_prefix_impl(src.values, n, dtype),
    )
    monkeypatch.setattr(
        tpu_runner,
        "_subst_prefix_extract_compiled",
        lambda src, n, dtype, li, ti: tpu_runner._subst_prefix_extract_impl(
            src.values, n, dtype, li, ti
        ),
    )
    runner = _subst_runner(_TpuSource(torch.arange(12)))
    n = 4
    idx = np.arange(n, dtype=np.int32)
    li = torch.arange(n, dtype=torch.int32)
    ti = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    out = runner._apply_async_token_substitution(
        torch.zeros(n, dtype=torch.int32),
        idx,
        idx,
        extract_indices=(li, ti) if extract else None,
    )
    assert out.tolist() == [0, 1, 2, 3]
    if extract:
        assert torch.equal(
            runner._subst_extract_out, extract_draft_token_ids(out, li, ti)
        )
    else:
        assert runner._subst_extract_out is None


def test_subst_fresh_ids_default_off_never_runs(monkeypatch):
    _features(monkeypatch)
    runner = _subst_runner(_TpuSource(torch.arange(12)))

    def fail(*args):
        raise AssertionError("fresh-ids path ran with the feature off")

    runner._substitute_fresh_ids = fail
    input_ids = torch.zeros(4, dtype=torch.int32)
    empty = np.zeros(0, dtype=np.int32)
    assert runner._apply_async_token_substitution(input_ids, empty, empty) is (
        input_ids
    )


def test_subst_fresh_ids_falls_back_off_tpu(monkeypatch):
    """A CPU source (or any non-1:1 step) returns None: the shared
    substitution runs."""
    _features(monkeypatch, subst_fresh_ids=True)
    runner = _subst_runner(torch.arange(12))
    idx = np.arange(4, dtype=np.int32)
    assert runner._substitute_fresh_ids(torch.zeros(4), idx, idx) is None
    runner = _subst_runner(_TpuSource(torch.arange(12)))
    shifted = idx + 1
    assert runner._substitute_fresh_ids(torch.zeros(4), idx, shifted) is None


def test_seed_copies_late_order():
    calls = []
    runner = SimpleNamespace(
        _collect_mamba_state_seed_copies=lambda so, s, n: calls.append(
            ("collect", s, n)
        ),
        _flush_mamba_state_seed_copies=lambda: calls.append("flush"),
        _reset_read_offsets_for_new_requests=lambda s, n: calls.append(("reset", s, n)),
        _record_input_staging_fence=lambda: calls.append("fence"),
    )
    TPUModelRunner._stage_seed_copies_late(runner, object(), 2, 3)
    assert calls == [("collect", 2, 3), "flush", ("reset", 2, 3), "fence"]


def test_valid_token_lists_match_torch_split():
    tokens = torch.tensor([[1, 2, -1], [3, -1, -1], [4, 5, 6]])
    mask = tokens != INVALID_TOKEN_ID
    expected = [seq.tolist() for seq in tokens[mask].split(mask.sum(dim=1).tolist())]
    assert async_output.valid_token_lists(tokens) == expected


def _copy_state(tokens: torch.Tensor, pinned: bool = False) -> AsyncTPUCopyState:
    return AsyncTPUCopyState(
        chunks_cpu=[tokens],
        chunk_real_lens=[tokens.shape[0]],
        copy_ready_event=SimpleNamespace(synchronize=lambda: None),
        pinned=pinned,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_host_token_lists_output(monkeypatch, enabled):
    _features(monkeypatch, host_token_lists=enabled)
    tokens = torch.tensor([[1, 2, -1], [3, -1, -1], [4, 5, 6]])
    out = AsyncTPUModelRunnerOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["a", "b", "c"]),
        copy_state=_copy_state(tokens),
        discard_sampled_tokens_req_indices=[1],
    ).get_output()
    assert out.sampled_token_ids == [[1, 2], [], [4, 5, 6]]


@pytest.mark.parametrize("pinned", [False, True])
def test_pinned_tokens_are_copied_out_of_the_ring(pinned):
    ring = torch.tensor([[7], [8]])
    tokens = _copy_state(ring, pinned=pinned).sampled_token_ids_cpu
    assert tokens.tolist() == [[7], [8]]
    assert (tokens.data_ptr() == ring.data_ptr()) is not pinned


def test_pinned_buffer_ring(monkeypatch):
    monkeypatch.setattr(async_output, "_pinned", {})
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype, pin_memory: torch.zeros(shape, dtype=dtype),
    )
    like = torch.zeros(4, dtype=torch.int32)
    seen = [async_output._pinned_buffer(like) for _ in range(10)]
    assert len({id(b) for b in seen}) == async_output._PINNED_RING
    assert seen[8] is seen[0] and seen[9] is seen[1]


@pytest.mark.parametrize("num_chunks", [1, 9])
def test_pinned_ring_only_for_one_chunk_steps(monkeypatch, num_chunks):
    """A step's chunks never share the ring: with several chunks (more than
    the ring holds) each takes its own fresh host tensor."""
    _features(monkeypatch, pinned_token_copy=True)
    monkeypatch.setattr(async_output, "_pinned", {})
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype, pin_memory: torch.zeros(shape, dtype=dtype),
    )
    event = SimpleNamespace(record=lambda: None)
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=lambda: event), raising=False
    )
    chunks = [torch.full((2, 1), i) for i in range(num_chunks)]
    state = AsyncTPUCopyState.from_device_chunks(chunks, [2] * num_chunks)
    assert state.pinned is (num_chunks == 1)
    assert state.sampled_token_ids_cpu[:, 0].tolist() == [
        i for i in range(num_chunks) for _ in range(2)
    ]
