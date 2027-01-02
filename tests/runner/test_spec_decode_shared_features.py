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
"""Async spec-decode shared feature spec_tail_compiled (default off == main)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.runner import spec_step_glue, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer
from vllm_torchtpu.utils import synchronize_tensors

K = 2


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


def _assemble(
    monkeypatch,
    enabled: bool,
    bucketed: bool = False,
    *,
    source_rows: int = 4,
):
    _features(monkeypatch, spec_tail_compiled=enabled)
    runner = SimpleNamespace(
        drafter=_BucketedDrafter() if bucketed else _ExactDrafter(),
        max_num_reqs=4,
        _async_spec_source_rows=lambda: source_rows,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _adaptive_verification=None,
        _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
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
    assert drafts == t_drafts == {0: 2, 1: 2}


def test_spec_tail_pads_to_async_spec_source_rows(monkeypatch):
    """When chunk padding makes _async_spec_source_rows() exceed max_num_reqs,
    the compiled tail pads to _async_spec_source_rows() * (1 + K)."""
    t_chunks, _, _, _ = _assemble(monkeypatch, True, source_rows=6)
    assert t_chunks[0].shape[0] == 6 * (1 + K)


@pytest.mark.parametrize("case", ["two_chunks", "adaptive_verification"])
def test_spec_tail_falls_back_to_per_chunk_assembly(monkeypatch, case):
    """Multi-chunk steps and adaptive-verification steps must fall back from
    assemble_spec_tail to per-chunk assembly and match spec_tail_compiled=False."""

    def run(enabled: bool):
        _features(monkeypatch, spec_tail_compiled=enabled)
        adaptive = (
            SimpleNamespace(step_trimmed={"r0": 1})
            if case == "adaptive_verification"
            else None
        )
        runner = SimpleNamespace(
            drafter=_ExactDrafter(),
            max_num_reqs=4,
            _async_spec_source_rows=lambda: 4,
            speculative_config=SimpleNamespace(num_speculative_tokens=K),
            _adaptive_verification=adaptive,
            input_batch=SimpleNamespace(req_ids=["r0", "r1", "r2"]),
            device=torch.device("cpu"),
            _free_h2d_sources={},
            _registered_h2d_sources=set(),
            _unfenced_h2d_sources=[],
            _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
        )
        _bind(runner, "_assemble_async_spec_substitution", "_scheduled_draft_counts")
        nt0 = torch.tensor(
            [
                [5, 6, 7],
                [8, 9, INVALID_TOKEN_ID],
                [INVALID_TOKEN_ID] * 3,
                [INVALID_TOKEN_ID] * 3,
            ]
        )
        md0 = SimpleNamespace(
            draft_lengths=torch.tensor([1, 2, 0, 0], dtype=torch.int32),
            draft_lengths_cpu=np.array([1, 2], dtype=np.int32),
        )
        if case == "two_chunks":
            nt1 = torch.tensor([[10], [INVALID_TOKEN_ID]], dtype=torch.int32)
            drafts = torch.tensor([[11, 12], [13, 14], [15, 16]])
            state = SimpleNamespace(
                num_reqs_list=[2, 1], spec_decode_metadata_list=[md0, None]
            )
            next_tokens = [nt0, nt1]
        else:
            drafts = torch.tensor([[11, 12], [13, 14]])
            state = SimpleNamespace(num_reqs_list=[2], spec_decode_metadata_list=[md0])
            next_tokens = [nt0]
        assert (
            spec_step_glue.assemble_spec_tail(runner, drafts, next_tokens, state)
            is None
        )
        return runner._assemble_async_spec_substitution(drafts, next_tokens, state)

    off = run(False)
    on = run(True)
    assert len(on[0]) == len(off[0])
    for a, b in zip(on[0], off[0]):
        assert torch.equal(a, b)
    assert on[1] == off[1]
    assert torch.equal(on[2], off[2])
    assert on[3] == off[3]


@pytest.mark.parametrize(
    "drafter, prefill_only, adaptive_verification",
    [(False, False, None), (True, True, None), (True, False, object())],
)
def test_precompile_spec_tail_skips_workers_that_do_not_verify(
    drafter, prefill_only, adaptive_verification
):
    """A pipeline stage before the last keeps speculative_config but never
    drafts (`_is_async_drafter` False), a prefill-only MTP worker drafts but
    never takes a decode or verify step, and an adaptive-verification worker
    always falls back to per-chunk assembly: none compiles a tail program."""
    runner = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=drafter,
        _mtp_prefill_only=prefill_only,
        _adaptive_verification=adaptive_verification,
    )
    # Would raise AttributeError (no max_num_reqs) past the gate.
    spec_step_glue.precompile_spec_tail(runner)


@pytest.mark.parametrize("enabled", [False, True])
def test_capture_model_precompiles_spec_tail(monkeypatch, enabled):
    """capture_model calls spec_step_glue.precompile_spec_tail iff
    spec_tail_compiled is enabled."""
    _features(monkeypatch, spec_tail_compiled=enabled)
    monkeypatch.setattr(
        tpu_runner, "maybe_create_mm_encoder_manager", lambda *_args: None
    )
    called = []
    monkeypatch.setattr(
        spec_step_glue, "precompile_spec_tail", lambda r: called.append(r)
    )
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner._mtp_prefill_only = False
    runner._is_async_drafter = False
    runner._megakernel = None
    runner.model_adapter = None
    TPUModelRunner.capture_model(runner)
    assert called == ([runner] if enabled else [])


def test_precompile_spec_tail_bounds_exact_drafter_by_chunk_capacity(monkeypatch):
    """One chunk holds at most max(_chunk_request_capacities()) requests, so
    exact-count warmup stops there instead of compiling up to max_num_reqs."""
    warmed_num_reqs = []
    monkeypatch.setattr(
        spec_step_glue,
        "spec_tail_compiled",
        lambda _nt, drafts, _dl, _rows, num_reqs, _bound: (
            warmed_num_reqs.append((num_reqs, drafts.shape[0])),
            None,
        ),
    )
    monkeypatch.setattr(spec_step_glue, "synchronize_tensors", lambda _x: None)
    orig_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor, "to", lambda self, *_a, **_kw: orig_to(self, "cpu")
    )
    runner = SimpleNamespace(
        device=SimpleNamespace(type="tpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=True,
        _mtp_prefill_only=False,
        _adaptive_verification=None,
        drafter=_ExactDrafter(),
        max_num_reqs=8,
        _chunk_request_capacities=lambda: [2, 3],
        _async_spec_source_rows=lambda: 8,
        check_recompilation=False,
        enforce_eager=False,
    )
    _bind(runner, "_precompile_timed", "_update_num_xla_graphs")
    spec_step_glue.precompile_spec_tail(runner)
    assert warmed_num_reqs == [(1, 1), (2, 2), (3, 3)]


def _dynamo_graphs() -> int:
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def _num_compilations() -> int:
    """XLA programs compiled so far: also counts the `as_strided` program
    torch_tpu runs for a view that enters a compiled function, which Dynamo's
    graph count misses."""
    return torch.tpu._get_cache_stats().num_compilations


def _warmup_runner(max_num_reqs: int = 4):
    """What `precompile_spec_tail` and the served calls read, on TPU, with
    the runner's real `_precompile_timed` (no_grad, as serving runs)."""
    runner = SimpleNamespace(
        device=torch.device("tpu"),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        _is_async_drafter=True,
        _mtp_prefill_only=False,
        # Exact-count drafts (Eagle3 / MTP): `[num_reqs, K]` int32.
        drafter=_ExactDrafter(),
        max_num_reqs=max_num_reqs,
        _chunk_request_capacities=lambda: [max_num_reqs],
        _async_spec_source_rows=lambda: max_num_reqs,
        num_tokens_paddings=[4, 8, 16],
        check_recompilation=False,
        enforce_eager=False,
        _adaptive_verification=None,
        _drafts_per_chunk=TPUModelRunner._drafts_per_chunk,
    )
    return _bind(runner, "_precompile_timed", "_update_num_xla_graphs")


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
