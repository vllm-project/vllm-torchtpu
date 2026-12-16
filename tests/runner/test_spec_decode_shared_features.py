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
subst_fresh_ids, subst_extract_fused, seed_copies_late, extract_after_forward,
host_token_lists and pinned_token_copy."""

import contextlib
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on
from runner_input_test_utils import _make_runner, _scheduler_output
from runner_output_test_utils import step_runner
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu.runner import spec_step_glue, tpu_runner
from vllm_torchtpu.runner import tpu_runner_async_output as async_output
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
    extract_draft_token_ids,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.spec_decode.utils import DraftColumns
from vllm_torchtpu.utils import synchronize_tensors

K = 2


# Rows `_park_async_spec_source` parks the rejected counts at (above the
# 4-row sampler bucket, as with several chunks per step).
PARK_ROWS = 6


class _ExactDrafter(Eagle3Proposer):
    """An exact-count drafter (`[num_reqs, K]` drafts), without its model."""

    def __init__(self) -> None:
        pass


class _BucketedDrafter(DFlashProposer):
    """A bucketed drafter (`DFlashProposer.bucketed_drafts`), without its
    model; its row buckets are `_bucketed_draft_rows`."""

    def __init__(self) -> None:
        pass

    def draft_row_buckets(self, num_reqs: int) -> list[int]:
        return _bucketed_draft_rows(num_reqs)


def _features(monkeypatch, **kwargs) -> None:
    turn_on(monkeypatch, **kwargs)


def _bind(runner, *names):
    for name in names:
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _assemble(monkeypatch, enabled: bool, bucketed: bool = False):
    _features(monkeypatch, spec_tail_compiled=enabled)
    runner = SimpleNamespace(
        drafter=_BucketedDrafter() if bucketed else _ExactDrafter(),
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
    calls = []

    def spy(name):
        real = getattr(spec_step_glue, name)

        def wrapped(*args):
            calls.append(name)
            return real(*args)

        return wrapped

    monkeypatch.setattr(spec_step_glue, "spec_tail", spy("spec_tail"))
    monkeypatch.setattr(spec_step_glue, "spec_tail_columns", spy("spec_tail_columns"))
    for column_rows in (frozenset({4}), frozenset()):
        calls.clear()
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
        # The warmed column length takes the column tail (which stacks the
        # columns and runs spec_tail inside); any other length is stacked
        # first and takes the stacked tail alone.
        assert calls == (
            ["spec_tail_columns", "spec_tail"] if column_rows else ["spec_tail"]
        )


class _ColumnsDrafter(Eagle3Proposer):
    returns_draft_columns = True


def _takes_columns_runner(**overrides):
    runner = SimpleNamespace(
        _spec_tail_column_rows=frozenset({4}),
        drafter=object.__new__(_ColumnsDrafter),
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
        {"drafter": SimpleNamespace(returns_draft_columns=True)},
        {"drafter": object.__new__(Eagle3Proposer)},
        {"drafter": None},
        {"_fence_spec_kv_under_token_copy": True},
        {"speculative_config": SimpleNamespace(draft_tensor_parallel_size=1)},
    ):
        runner = _takes_columns_runner(**overrides)
        assert not runner._spec_tail_takes_columns(state, plain)
    grammar = SimpleNamespace(has_structured_output_requests=True)
    assert not _takes_columns_runner()._spec_tail_takes_columns(state, grammar)
    _features(monkeypatch)
    assert not _takes_columns_runner()._spec_tail_takes_columns(state, plain)


@pytest.mark.parametrize("src_dtype", [torch.int32, torch.int64])
def test_subst_programs_match_eager_substitution(src_dtype):
    """int32 sources (exact-count drafters) keep the dtype, so only `clone`
    keeps the output off the parked source."""
    source = torch.arange(20, dtype=src_dtype)
    ids = spec_step_glue.subst_prefix_impl(source, 6, torch.int32)
    assert ids.dtype == torch.int32
    assert ids.tolist() == list(range(6))
    assert ids.data_ptr() != source.data_ptr()
    logits_indices = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    target = torch.tensor([0, 1, 3, 4, 0, 0], dtype=torch.int32)
    fused_ids, drafts = spec_step_glue.subst_prefix_extract_impl(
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
    )
    return _bind(runner, "_apply_async_token_substitution")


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
        spec_step_glue,
        "subst_prefix_compiled",
        lambda src, n, dtype: spec_step_glue.subst_prefix_impl(src.values, n, dtype),
    )
    monkeypatch.setattr(
        spec_step_glue,
        "subst_prefix_extract_compiled",
        lambda src, n, dtype, li, ti: spec_step_glue.subst_prefix_extract_impl(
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
    # The input ids' dtype, not the int64 source's: the warmed target dtype.
    assert out.dtype == torch.int32


def test_subst_fresh_ids_default_off_never_runs(monkeypatch):
    _features(monkeypatch)
    runner = _subst_runner(_TpuSource(torch.arange(12)))

    def fail(*args):
        raise AssertionError("fresh-ids path ran with the feature off")

    monkeypatch.setattr(spec_step_glue, "substitute_fresh_ids", fail)
    input_ids = torch.zeros(4, dtype=torch.int32)
    empty = np.zeros(0, dtype=np.int32)
    assert runner._apply_async_token_substitution(input_ids, empty, empty) is (
        input_ids
    )


def _no_fast_substitution(runner):
    runner._fast_token_substitution = False


def _no_async_drafter(runner):
    runner._is_async_drafter = False


def _no_parked_results(runner):
    runner._pre_async_results = None


def _no_parked_source(runner):
    runner._pre_async_results.next_tokens_tpu = None


def _cpu_source(runner):
    runner._pre_async_results.next_tokens_tpu = torch.arange(12)


def _short_source(runner):
    runner._pre_async_results.next_tokens_tpu = _TpuSource(torch.arange(3))


@pytest.mark.parametrize(
    "unmet",
    [
        _no_fast_substitution,
        _no_async_drafter,
        _no_parked_results,
        _no_parked_source,
        _cpu_source,
        _short_source,
    ],
)
def test_subst_fresh_ids_falls_back(monkeypatch, unmet):
    """Each unmet condition returns None, so the shared substitution runs;
    with every condition met the compiled slice runs."""
    _features(monkeypatch, subst_fresh_ids=True)
    monkeypatch.setattr(
        spec_step_glue,
        "subst_prefix_compiled",
        lambda src, n, dtype: spec_step_glue.subst_prefix_impl(src.values, n, dtype),
    )
    idx = np.arange(4, dtype=np.int32)
    runner = _subst_runner(_TpuSource(torch.arange(12)))
    assert (
        spec_step_glue.substitute_fresh_ids(runner, torch.zeros(4), idx, idx)
        is not None
    )
    unmet(runner)
    assert spec_step_glue.substitute_fresh_ids(runner, torch.zeros(4), idx, idx) is None


def test_subst_fresh_ids_falls_back_on_a_shifted_step(monkeypatch):
    """A non-1:1 step returns None: the shared substitution runs."""
    _features(monkeypatch, subst_fresh_ids=True)
    runner = _subst_runner(_TpuSource(torch.arange(12)))
    idx = np.arange(4, dtype=np.int32)
    shifted = idx + 1
    assert (
        spec_step_glue.substitute_fresh_ids(runner, torch.zeros(4), idx, shifted)
        is None
    )


def test_precompile_subst_fresh_ids_warms_the_parked_length(monkeypatch):
    """A step split into chunks parks more than max_num_reqs rows
    (`_async_spec_source_rows`); the warm-up uses that parked length, both
    source dtypes and every token bucket up to it."""
    _features(monkeypatch, subst_fresh_ids=True)
    warmed = []
    monkeypatch.setattr(
        spec_step_glue,
        "subst_prefix_compiled",
        lambda src, n, dtype: warmed.append((src.numel(), src.dtype, n, dtype))
        or src[:n],
    )
    runner = SimpleNamespace(
        _fast_token_substitution=True,
        _is_async_drafter=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        max_num_reqs=4,
        _async_spec_source_rows=lambda: 6,
        num_tokens_paddings=[8, 16, 64],
        device=torch.device("cpu"),
        _precompile_timed=lambda name: nullcontext(),
    )
    spec_step_glue.precompile_subst_fresh_ids(runner)
    span = 6 * (1 + K)
    assert warmed == [
        (span, src_dtype, n, torch.int32)
        for n in (8, 16)
        for src_dtype in (torch.int32, torch.int64)
    ]


@pytest.mark.parametrize("enabled", [False, True])
def test_placeholder_warmup_calls_subst_fresh_ids_warmup_only_when_on(
    monkeypatch, enabled
):
    """`TPUModelRunner._precompile_substitute_placeholder_token` is the
    caller of `precompile_subst_fresh_ids`: with the field on it calls the
    warm-up once, with it off it does not."""
    _features(monkeypatch, subst_fresh_ids=enabled)
    calls = []
    monkeypatch.setattr(spec_step_glue, "precompile_subst_fresh_ids", calls.append)
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        num_reqs_paddings=[],
        num_tokens_paddings=[],
        _is_async_drafter=False,
        _precompile_timed=lambda name: nullcontext(),
    )
    TPUModelRunner._precompile_substitute_placeholder_token(runner)
    assert calls == ([runner] if enabled else [])


def test_identity_substitution_rule():
    """The one 1:1 test both substitution paths use."""
    ident = np.arange(4, dtype=np.int32)
    assert spec_step_glue.is_identity_substitution(4, ident, ident)
    assert not spec_step_glue.is_identity_substitution(5, ident, ident)
    assert not spec_step_glue.is_identity_substitution(4, ident, ident[::-1].copy())
    assert not spec_step_glue.is_identity_substitution(
        4, np.array([0, 1, 3, 2], dtype=np.int32), ident
    )


@pytest.mark.parametrize("fast, drafter", [(False, True), (True, False)])
def test_precompile_subst_fresh_ids_needs_fast_substitution_and_drafter(
    monkeypatch, fast, drafter
):
    """Without fast token substitution (whose eager slice the program
    replaces) or without an async drafter nothing is warmed; the first case
    warns that the field has no effect."""
    _features(monkeypatch, subst_fresh_ids=True)
    warnings = []
    monkeypatch.setattr(spec_step_glue.logger, "warning_once", warnings.append)
    runner = SimpleNamespace(_fast_token_substitution=fast, _is_async_drafter=drafter)
    # Would raise AttributeError (no speculative_config) past the gates.
    spec_step_glue.precompile_subst_fresh_ids(runner)
    assert len(warnings) == (0 if fast else 1)


def test_precompile_subst_extract_fused_warms_two_index_tensors(monkeypatch):
    """The fused warm-up passes two different index tensors, as a served step
    does (`final_logits_indices`, `target_logits_indices`). One tensor passed
    as both would make Dynamo guard on the two being the same object, and no
    served step would reuse the warmed program."""
    _features(monkeypatch, subst_fresh_ids=True, subst_extract_fused=True)
    calls = []

    def record(src, num_tokens, dtype, logits_indices, target_logits_indices):
        calls.append((num_tokens, logits_indices, target_logits_indices))
        return spec_step_glue.subst_prefix_extract_impl(
            src, num_tokens, dtype, logits_indices, target_logits_indices
        )

    monkeypatch.setattr(
        spec_step_glue, "subst_prefix_compiled", spec_step_glue.subst_prefix_impl
    )
    monkeypatch.setattr(spec_step_glue, "subst_prefix_extract_compiled", record)
    monkeypatch.setattr(spec_step_glue, "synchronize_tensors", lambda tensors: None)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _is_async_drafter=True,
        _fast_token_substitution=True,
        max_num_reqs=4,
        _async_spec_source_rows=lambda: 4,
        # A 1-token bucket (allowed by the platform) never fuses: a verify
        # step has at least two logits rows.
        num_tokens_paddings=[1, 4, 8, 16],
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    spec_step_glue.precompile_subst_fresh_ids(runner)
    # Paddings from 2 up to the span 4 * (1 + K) = 12, each for int32 and
    # int64 sources.
    assert [c[0] for c in calls] == [4, 4, 8, 8]
    for _, logits_indices, target_logits_indices in calls:
        assert logits_indices is not target_logits_indices
        assert logits_indices.dtype == target_logits_indices.dtype == torch.int32


@pytest.mark.parametrize(
    "fused, async_sched, has_md, num_substituted, expect",
    [
        (True, True, True, 4, True),
        (False, True, True, 4, False),
        (True, False, True, 4, False),
        (True, True, False, 4, False),
        (True, True, True, 0, False),
    ],
)
def test_fused_extract_indices_gate(
    monkeypatch, fused, async_sched, has_md, num_substituted, expect
):
    """execute_model's subst_extract_fused gate: only an async verify chunk
    with substituted ids passes its logits indices; every call clears the
    previous chunk's fused drafts."""
    _features(monkeypatch, subst_fresh_ids=True, subst_extract_fused=fused)
    md = SimpleNamespace(
        final_logits_indices=torch.tensor([1, 3]),
        target_logits_indices=torch.tensor([0, 2]),
    )
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_sched),
        _subst_extract_out=torch.tensor([7]),
    )
    got = spec_step_glue.fused_extract_indices(
        runner, md if has_md else None, num_substituted
    )
    assert runner._subst_extract_out is None
    if expect:
        assert got is not None
        assert got[0] is md.final_logits_indices
        assert got[1] is md.target_logits_indices
    else:
        assert got is None


@pytest.mark.parametrize("gathered", [False, True])
def test_take_fused_drafts(gathered):
    """The fused drafts become the verified drafts once; with none gathered
    execute_model runs the shared gather."""
    drafts = torch.tensor([5, 6])
    runner = SimpleNamespace(_subst_extract_out=drafts if gathered else None)
    md = SimpleNamespace(draft_token_ids=None)
    assert spec_step_glue.take_fused_drafts(runner, md) is gathered
    assert md.draft_token_ids is (drafts if gathered else None)
    assert runner._subst_extract_out is None


@pytest.mark.parametrize("drafter, prefill_only", [(False, False), (True, True)])
def test_precompile_spec_tail_skips_workers_that_do_not_verify(drafter, prefill_only):
    """A pipeline stage before the last keeps speculative_config but never
    drafts (`_is_async_drafter` False), and a prefill-only MTP worker drafts
    but never takes a decode or verify step: neither compiles a tail
    program."""
    runner = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=drafter,
        _mtp_prefill_only=prefill_only,
    )
    # Would raise AttributeError (no max_num_reqs) past the gate.
    spec_step_glue.precompile_spec_tail(runner)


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
    spec_step_glue.stage_seed_copies_late(runner, object(), 2, 3)
    assert calls == [("collect", 2, 3), "flush", ("reset", 2, 3), "fence"]


@pytest.mark.parametrize("seed_late", [False, True])
def test_prepare_inputs_collects_seed_copies_unless_late(monkeypatch, seed_late):
    """The real `_prepare_inputs` collects the chunk's seed copies only with
    seed_copies_late off; with it on, `stage_seed_copies_late` collects."""
    _features(monkeypatch, seed_copies_late=seed_late)
    scheduled = [3]
    runner = _make_runner(
        num_computed_tokens=[0],
        prompt_tokens=scheduled,
        scheduled_tokens=scheduled,
        token_paddings=[16],
        pcp_size=1,
    )
    collected = []
    runner._collect_mamba_state_seed_copies = lambda _so, s, n: collected.append((s, n))
    TPUModelRunner._prepare_inputs(runner, _scheduler_output(scheduled), 0, 0)
    assert collected == ([] if seed_late else [(0, 1)])


class _StopAfterForward(Exception):
    pass


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("extract_after", [False, True])
@pytest.mark.parametrize("seed_late", [False, True])
def test_execute_model_seed_copies_late_and_extract_after_forward(
    monkeypatch, seed_late, extract_after, multimodal
):
    """The real `execute_model` up to the forward of an async spec-decode
    chunk: each seed-copy step and the fence run once, before the forward;
    with seed_copies_late after `_get_model_inputs`, and with
    extract_after_forward the verified drafts are gathered only after the
    forward is launched, from the substituted ids (also when a multimodal
    `_get_model_inputs` returns no ids)."""
    _features(
        monkeypatch, seed_copies_late=seed_late, extract_after_forward=extract_after
    )
    calls = []
    # Two requests, one draft each: logits rows [target, draft] per request.
    md = SimpleNamespace(
        final_logits_indices=torch.tensor([0, 1, 2, 3]),
        target_logits_indices=torch.tensor([0, 2]),
        draft_token_ids=None,
    )
    bucket = 4
    substituted = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    real_extract = async_output.extract_draft_token_ids
    extracted = []

    def fake_extract(input_ids, final_idx, target_idx):
        calls.append("extract")
        extracted.append(real_extract(input_ids, final_idx, target_idx))
        return extracted[-1]

    monkeypatch.setattr(async_output, "extract_draft_token_ids", fake_extract)

    def model_inputs(ids, _mm):
        calls.append("inputs")
        # A multimodal model forwards embeddings and no ids.
        return (None, torch.zeros(bucket, 8)) if multimodal else (ids, None)

    def prepare_inputs(_so, start_index, _num_decode, _num_windowed):
        indices = torch.tensor([0, 1], dtype=torch.int32)
        return (None, torch.tensor([1, 3]), 2, 2, 2, indices, indices, md,
                None, None)  # fmt: skip

    def forward_model(**_kwargs):
        calls.append(("forward", md.draft_token_ids is None))
        return torch.zeros(bucket, 8), None

    def stop(*_args):
        raise _StopAfterForward

    def record(name):
        return lambda *_args: calls.append(name)

    runner = step_runner(
        [[("r0", 2), ("r1", 2)]],
        bucket,
        forward_model,
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _prepare_inputs=prepare_inputs,
        _collect_mamba_state_seed_copies=record("collect"),
        _flush_mamba_state_seed_copies=record("flush"),
        _reset_read_offsets_for_new_requests=record("reset"),
        _record_input_staging_fence=record("fence"),
        _get_model_inputs=model_inputs,
        # The substituted ids are a new tensor, not `runner.input_ids`.
        _apply_async_token_substitution=lambda ids, *_args: substituted,
        # Stops the step right after the forward and its deferred gather.
        _routed_experts=SimpleNamespace(begin_step=lambda _md: None, take_forward=stop),
        _unmap_disjoint_async_results=lambda: None,
    )
    for name in ("set_forward_context", "set_vllm_model_wrapper_context"):
        monkeypatch.setattr(
            tpu_runner, name, lambda *_a, **_kw: contextlib.nullcontext()
        )
    with pytest.raises(_StopAfterForward):
        runner.execute_model(
            SimpleNamespace(
                total_num_scheduled_tokens=4,
                scheduled_encoder_inputs={},
                num_scheduled_tokens={"r0": 2, "r1": 2},
                finished_req_ids=set(),
                has_structured_output_requests=False,
                aux_output_connector_metadata=None,
            )
        )

    forward = ("forward", extract_after)
    expected = {
        # (seed_copies_late, extract_after_forward): the step's calls in order.
        (False, False): ["flush", "reset", "extract", "fence", "inputs", forward],
        (False, True): ["flush", "reset", "fence", "inputs", forward, "extract"],
        # `_prepare_inputs` (stand-in) skips the collect; the late stage
        # issues collect, flush, reset and fence after the inputs.
        (True, False): [
            "extract", "inputs", "collect", "flush", "reset", "fence", forward
        ],
        (True, True): [
            "inputs", "collect", "flush", "reset", "fence", forward, "extract"
        ],
    }[(seed_late, extract_after)]  # fmt: skip
    assert calls == expected
    # The draft rows (target rows + 1) of the substituted ids.
    assert md.draft_token_ids is extracted[0]
    assert md.draft_token_ids.tolist() == [11, 13]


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


def _spy_token_lists(monkeypatch) -> list:
    """Counts `valid_token_lists` calls from the runner and the async output."""
    calls = []
    real = async_output.valid_token_lists

    def spy(tokens):
        calls.append(1)
        return real(tokens)

    monkeypatch.setattr(async_output, "valid_token_lists", spy)
    monkeypatch.setattr(tpu_runner, "valid_token_lists", spy)
    return calls


@pytest.mark.parametrize("enabled", [False, True])
def test_host_token_lists_output(monkeypatch, enabled):
    _features(monkeypatch, host_token_lists=enabled)
    calls = _spy_token_lists(monkeypatch)
    tokens = torch.tensor([[1, 2, -1], [3, -1, -1], [4, 5, 6]])
    out = AsyncTPUModelRunnerOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["a", "b", "c"]),
        copy_state=_copy_state(tokens),
        discard_sampled_tokens_req_indices=[1],
    ).get_output()
    assert out.sampled_token_ids == [[1, 2], [], [4, 5, 6]]
    assert len(calls) == int(enabled)


@pytest.mark.parametrize("enabled", [False, True])
def test_host_token_lists_in_modify_prev_results(monkeypatch, enabled):
    """`_modify_prev_results` builds the previous step's per-request token
    lists the same way with host_token_lists on or off."""
    _features(monkeypatch, host_token_lists=enabled)
    calls = _spy_token_lists(monkeypatch)
    # Step results: request a accepted one draft, b none, c two; b's tokens
    # are discarded (e.g. a chunked prefill), so b keeps its placeholder.
    tokens = torch.tensor([[1, 2, -1], [3, -1, -1], [4, 5, 6]])
    req_ids = ["a", "b", "c"]
    num_draft = {0: 2, 1: 2, 2: 2}
    requests = {r: SimpleNamespace(output_token_ids=[9, -1, -1, -1]) for r in req_ids}
    runner = SimpleNamespace(
        _pre_async_results=AsyncPreResults(
            req_ids=req_ids,
            next_tokens_tpu=tokens,
            request_seq_lens=[(i, requests[r], 0, r) for i, r in enumerate(req_ids)],
            discard_sampled_tokens_req_indices=[1],
            req_id_to_index_copy={r: i for i, r in enumerate(req_ids)},
            copy_state=_copy_state(tokens),
            num_draft_per_req=num_draft,
        ),
        requests=requests,
        input_batch=SimpleNamespace(
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            token_ids_cpu=np.zeros((3, 8), dtype=np.int32),
            num_tokens_no_spec=np.array([4, 4, 4]),
        ),
    )
    _bind(runner, "_modify_prev_results")
    runner._modify_prev_results()
    assert [requests[r].output_token_ids for r in req_ids] == [
        [9, 1, 2],
        [9, -1, -1, -1],
        [9, 4, 5, 6],
    ]
    assert runner.input_batch.num_tokens_no_spec.tolist() == [3, 4, 4]
    assert runner.input_batch.token_ids_cpu[0, 1:3].tolist() == [1, 2]
    assert runner.input_batch.token_ids_cpu[2, 1:4].tolist() == [4, 5, 6]
    assert len(calls) == int(enabled)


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
    # Another bucket (shape) and another dtype each get a ring of their own.
    others = [torch.zeros(8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64)]
    for other in others:
        buf = async_output._pinned_buffer(other)
        assert buf.shape == other.shape and buf.dtype == other.dtype
        assert all(buf is not b for b in seen)
    assert len(async_output._pinned) == 3
    assert async_output._pinned_buffer(like) is seen[2]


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


def test_pinned_ring_reuse_keeps_waited_tokens(monkeypatch):
    """With async scheduling, step N+1's copy into the ring is issued before
    step N's tokens are read (`_modify_prev_results` / `get_output`). The test
    keeps that overlap: each step is read only after the next one is issued
    (on CPU a copy lands when issued), so a one-buffer ring would overwrite
    the tokens before they are read."""
    _features(monkeypatch, pinned_token_copy=True)
    monkeypatch.setattr(async_output, "_pinned", {})
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype, pin_memory: torch.zeros(shape, dtype=dtype),
    )
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(Event=lambda: event), raising=False
    )
    steps = 2 * async_output._PINNED_RING + 1
    pending = []
    waited = []

    def read_oldest():
        state = pending.pop(0)
        state.wait()
        waited.append(state.sampled_token_ids_cpu)

    for step in range(steps):
        state = AsyncTPUCopyState.from_device_chunks([torch.full((2, 1), step)], [2])
        assert state.pinned
        pending.append(state)
        if len(pending) == 2:  # step N+1 issued: read step N
            read_oldest()
    while pending:
        read_oldest()
    assert len(async_output._pinned) == 1
    assert [t[:, 0].tolist() for t in waited] == [[s, s] for s in range(steps)]


@pytest.mark.tpu_test
def test_pinned_token_copy_from_tpu_chunks(monkeypatch):
    """On a TPU host, with pinned_token_copy on, `from_device_chunks` copies
    a TPU chunk into the ring's real `torch.empty(..., pin_memory=True)`
    buffer (not replaced here), and each waited step keeps its tokens after
    the ring wraps around."""
    _features(monkeypatch, pinned_token_copy=True)
    monkeypatch.setattr(async_output, "_pinned", {})
    device = torch.device("tpu")
    steps = async_output._PINNED_RING + 2
    waited = []
    for step in range(steps):
        chunk = torch.full((4, K + 1), step, dtype=torch.int32, device=device)
        state = AsyncTPUCopyState.from_device_chunks([chunk], [3])
        assert state.pinned
        # The non-blocking copy into the ring lands only once waited for.
        state.wait()
        waited.append(state.sampled_token_ids_cpu)
    assert len(async_output._pinned) == 1
    assert [t.tolist() for t in waited] == [
        [[step] * (K + 1)] * 3 for step in range(steps)
    ]


def _dynamo_graphs() -> int:
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def _num_compilations() -> int:
    """XLA programs compiled so far: also counts the `as_strided` program
    torch_tpu runs for a view that enters a compiled function, which Dynamo's
    graph count misses."""
    return torch.tpu._get_cache_stats().num_compilations


def _warmup_runner(max_num_reqs: int = 4):
    """What `precompile_spec_tail`, `precompile_subst_fresh_ids` and the
    served calls read, on TPU, with the runner's real `_precompile_timed`
    (no_grad, as serving runs)."""
    runner = SimpleNamespace(
        device=torch.device("tpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=True,
        _mtp_prefill_only=False,
        _fast_token_substitution=True,
        # Exact-count drafts (Eagle3 / MTP): `[num_reqs, K]` int32.
        drafter=_ExactDrafter(),
        max_num_reqs=max_num_reqs,
        num_tokens_paddings=[4, 8, 16],
        check_recompilation=False,
        enforce_eager=False,
        _adaptive_verification=None,
        _pre_async_results=None,
        _subst_extract_out=None,
        _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
        _async_spec_source_rows=lambda: max_num_reqs,
    )
    return _bind(
        runner,
        "_precompile_timed",
        "_update_num_xla_graphs",
        "_park_async_spec_source",
    )


def _bucketed_draft_rows(num_reqs: int) -> list[int]:
    """A bucketed drafter's row buckets (`DFlashProposer.draft_row_buckets`),
    here not the sampler's padded rows."""
    return [2 if num_reqs <= 2 else 8]


@pytest.mark.tpu_test
@pytest.mark.parametrize("bucketed", [False, True])
def test_spec_tail_warmup_covers_a_served_step(monkeypatch, bucketed):
    """After `precompile_spec_tail`, a served one-chunk verify step (three
    live requests, the sampler's padded rows) traces no new graph, compiles
    no new XLA program, and returns what the eager tail does: an exact-count
    drafter's `[num_reqs, K]` int32 drafts, or a bucketed drafter's int64
    argmax drafts at its own row bucket."""
    _features(monkeypatch, spec_tail_compiled=True)
    runner = _warmup_runner()
    if bucketed:
        runner.drafter = _BucketedDrafter()
    spec_step_glue.precompile_spec_tail(runner)
    graphs = _dynamo_graphs()

    num_reqs = 3
    rows = tpu_runner._get_padded_num_reqs_with_upper_limit(num_reqs, 4)
    next_tokens = torch.full((rows, K + 1), INVALID_TOKEN_ID, dtype=torch.int32)
    next_tokens[:num_reqs, 0] = torch.tensor([5, 6, 7], dtype=torch.int32)
    next_tokens[0, 1:] = torch.tensor([8, 9], dtype=torch.int32)
    if bucketed:
        (draft_rows,) = _bucketed_draft_rows(num_reqs)
        drafts = torch.arange(draft_rows * K, dtype=torch.int64).reshape(draft_rows, K)
        served_drafts = [drafts.to(runner.device)]
    else:
        drafts = torch.arange(num_reqs * K, dtype=torch.int32).reshape(num_reqs, K)
        served_drafts = drafts.to(runner.device)
    draft_lengths = torch.full((rows,), K, dtype=torch.int32)
    draft_lengths[num_reqs:] = 0
    md = SimpleNamespace(
        draft_lengths=draft_lengths.to(runner.device),
        draft_lengths_cpu=draft_lengths.numpy(),
    )
    state = SimpleNamespace(num_reqs_list=[num_reqs], spec_decode_metadata_list=[md])
    served_next_tokens = next_tokens.to(runner.device)
    synchronize_tensors(
        [served_next_tokens, md.draft_lengths]
        + (served_drafts if bucketed else [served_drafts])
    )
    compiles = _num_compilations()
    with torch.no_grad():
        out = spec_step_glue.assemble_spec_tail(
            runner, served_drafts, [served_next_tokens], state
        )
    assert out is not None
    synchronize_tensors([out[0][0], out[2]])
    assert _num_compilations() == compiles
    src, num_rejected = out[0][0].cpu(), out[2].cpu()
    assert _dynamo_graphs() == graphs
    ref_src, ref_rejected = spec_step_glue.spec_tail(
        next_tokens,
        drafts,
        draft_lengths,
        rows if bucketed else num_reqs,
        None if bucketed else num_reqs,
        4 * (1 + K),
    )
    assert torch.equal(src, ref_src)
    assert torch.equal(num_rejected[:num_reqs], ref_rejected[:num_reqs])


@pytest.mark.tpu_test
@pytest.mark.parametrize("src_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("fused", [False, True])
def test_subst_fresh_ids_warmup_covers_a_served_step(monkeypatch, fused, src_dtype):
    """After `precompile_subst_fresh_ids`, a served 1:1 steady-decode
    substitution from the source `_park_async_spec_source` parks (int32 from
    exact-count drafters, int64 from bucketed ones) traces no new graph and
    compiles no new XLA program. With `subst_extract_fused` the served step
    passes two different index tensors (`final_logits_indices`,
    `target_logits_indices`) and gets the verified drafts from the same
    program."""
    _features(monkeypatch, subst_fresh_ids=True, subst_extract_fused=fused)
    runner = _warmup_runner()
    spec_step_glue.precompile_subst_fresh_ids(runner)
    graphs = _dynamo_graphs()

    n = 8
    # Three live requests: the park pads the source to the 4-row bound.
    sampled = torch.arange(3 * (1 + K), dtype=src_dtype).to(runner.device)
    parked, _ = runner._park_async_spec_source(
        sampled, torch.zeros(3, dtype=torch.int32).to(runner.device)
    )
    runner._pre_async_results = SimpleNamespace(next_tokens_tpu=parked)
    input_ids = torch.zeros(n, dtype=torch.int32).to(runner.device)
    served = [parked, input_ids]
    extract_indices = None
    if fused:
        logits_indices = torch.arange(n, dtype=torch.int32).flip(0)
        target_logits_indices = torch.arange(n, dtype=torch.int32) % (n - 1)
        extract_indices = (
            logits_indices.to(runner.device),
            target_logits_indices.to(runner.device),
        )
        served += list(extract_indices)
    synchronize_tensors(served)
    compiles = _num_compilations()
    ident = np.arange(n, dtype=np.int32)
    with torch.no_grad():
        ids = spec_step_glue.substitute_fresh_ids(
            runner, input_ids, ident, ident, extract_indices
        )
    assert ids is not None
    outputs = [ids]
    if fused:
        assert runner._subst_extract_out is not None
        outputs.append(runner._subst_extract_out)
    synchronize_tensors(outputs)
    assert _num_compilations() == compiles
    source = torch.arange(n)
    assert ids.cpu().tolist() == source.tolist()
    if fused:
        expected = source[logits_indices[target_logits_indices + 1].long()]
        assert runner._subst_extract_out.cpu().tolist() == expected.tolist()
    assert _dynamo_graphs() == graphs
