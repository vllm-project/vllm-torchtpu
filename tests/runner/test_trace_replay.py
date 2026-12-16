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
"""Trace replay on the TPU runner: the requests it tracks, the forced token
of each chunk row, and the runner sampling a traced chunk."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import trace_replay
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.trace_replay import NO_FORCED_TOKEN

NEG_INF = float("-inf")


@pytest.fixture(autouse=True)
def _eager_kernels():
    """Run the ``@torch.compile(backend="tpu")`` helpers eagerly on CPU."""
    with torch.compiler.set_stance("force_eager"):
        yield


def test_chunk_forced_ids_by_output_position():
    traces = {"a": np.array([5, 6, 7], np.int32), "b": np.array([9], np.int32)}
    forced = trace_replay.chunk_forced_ids(
        ["a", "b", None, "c", "b"], [1, 0, 0, 0, 1], traces, width=8
    )
    assert forced is not None
    np.testing.assert_array_equal(forced[:5], [6, 9, -1, -1, -1])
    assert (forced[5:] == NO_FORCED_TOKEN).all() and forced.dtype == np.int32


def test_chunk_forced_ids_none_without_forced_rows():
    traces = {"a": np.array([5], np.int32)}
    assert trace_replay.chunk_forced_ids(["a"], [-1], traces, width=4) is None
    assert trace_replay.chunk_forced_ids(["a"], [1], traces, width=4) is None
    with pytest.raises(ValueError, match="width"):
        trace_replay.chunk_forced_ids(["a"] * 5, [0] * 5, traces, width=4)


def _scheduler_output(new=(), finished=()):
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=r, sampling_params=SimpleNamespace(trace_decode_token_ids=t)
            )
            for r, t in new
        ],
        finished_req_ids=set(finished),
    )


def test_tracker_positions_from_token_counts():
    uploads = []
    tracker = trace_replay.TraceReplayTracker(
        max_num_reqs=4,
        device=torch.device("cpu"),
        upload=lambda key, host: uploads.append(key) or host,
    )
    tracker.update_states(_scheduler_output(new=[("a", [11, 12, 13]), ("b", None)]))
    assert tracker.active_in(["a", "b"]) and not tracker.active_in(["b"])
    requests = {
        # Prompt 10, 11 computed + 1 scheduled: this step samples output 2.
        "a": SimpleNamespace(num_computed_tokens=11, num_prompt_tokens=10),
        "b": SimpleNamespace(num_computed_tokens=4, num_prompt_tokens=4),
    }
    chunk = tracker.plain_chunk(
        ["b", "a"], 0, 2, requests, {"a": 1, "b": 1}, discard_req_ids=set()
    )
    assert chunk is not None and uploads == ["trace_replay_forced_ids_0"]
    np.testing.assert_array_equal(chunk.forced_ids.numpy(), [-1, 13, -1, -1])
    # A partial prefill samples nothing.
    assert (
        tracker.plain_chunk(["a"], 0, 1, requests, {"a": 1}, discard_req_ids={"a"})
        is None
    )
    tracker.update_states(_scheduler_output(finished=["a"]))
    assert not tracker


def test_tracker_drops_the_trace_of_an_id_resent_without_one():
    tracker = trace_replay.TraceReplayTracker(
        max_num_reqs=4, device=torch.device("cpu"), upload=lambda _key, host: host
    )
    tracker.update_states(_scheduler_output(new=[("a", [11])]))
    # Finished and resubmitted in one step: the new trace replaces the old.
    tracker.update_states(_scheduler_output(new=[("a", [12, 13])], finished=["a"]))
    requests = {"a": SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=3)}
    chunk = tracker.plain_chunk(["a"], 0, 1, requests, {"a": 3}, discard_req_ids=set())
    assert chunk is not None and chunk.forced_ids[0].item() == 12
    tracker.update_states(_scheduler_output(new=[("a", None)]))
    assert not tracker


def test_force_trace_rows_forces_a_masked_trace_token():
    logits = torch.tensor([[1.0, 5.0, NEG_INF], [2.0, 9.0, 3.0], [4.0, 1.0, 0.0]])
    # Row 0's trace token is already masked; row 1 has no trace. The forced IDs
    # are slot-width, longer than the chunk.
    forced = torch.tensor([2, -1, 1, 0, 0], dtype=torch.int32)
    out = trace_replay.TraceReplayPlainChunk(forced).apply(logits)
    assert out.tolist() == [
        [NEG_INF, NEG_INF, 0.0],
        [2.0, 9.0, 3.0],
        [NEG_INF, 0.0, NEG_INF],
    ]
    tokens = torch.tensor([[1], [1], [0]])
    overridden = trace_replay.TraceReplayPlainChunk(forced).override_top_tokens(tokens)
    assert overridden.tolist() == [[2], [1], [1]] and overridden.dtype == tokens.dtype


@pytest.mark.parametrize("top_tokens", [False, True])
def test_precompile_warms_every_padded_batch_size(monkeypatch, top_tokens: bool):
    tracker = trace_replay.TraceReplayTracker(
        max_num_reqs=8, device=torch.device("cpu"), upload=lambda _key, host: host
    )
    logits_rows: list[int] = []
    token_rows: list[int] = []
    override = trace_replay.override_top_tokens

    def record_override(token_ids, forced_ids):
        token_rows.append(token_ids.shape[0])
        return override(token_ids, forced_ids)

    monkeypatch.setattr(trace_replay, "override_top_tokens", record_override)
    tracker.precompile(
        num_reqs_paddings=[1, 4, 8],
        dummy_logits_fn=lambda n: logits_rows.append(n) or torch.zeros(n, 16),
        precompile_top_tokens=top_tokens,
    )
    assert logits_rows == [1, 4, 8]
    assert token_rows == ([1, 4, 8] if top_tokens else [])


class _MaskToken:
    """A processor ahead of the trace that masks ``token`` in every row, as
    the thinking budget does when it forces another token."""

    def __init__(self, token: int):
        self.token = token
        self.sampled: list[list[int]] = []

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        out = logits.clone()
        out[:, self.token] = NEG_INF
        return out

    def override_top_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return token_ids

    def on_sampled(self, token_ids: torch.Tensor) -> None:
        self.sampled.append(token_ids.view(-1).tolist())


def _sampling_runner(all_greedy: bool) -> SimpleNamespace:
    """Two requests in batch rows 2 and 3 (one chunk of a larger batch), each
    with a 10-token prompt and one output: "traced" replays [40, 41, 42] and
    samples output 1 this step; "free" has no trace."""
    tracker = trace_replay.TraceReplayTracker(
        max_num_reqs=8, device=torch.device("cpu"), upload=lambda _key, host: host
    )
    tracker.update_states(
        _scheduler_output(new=[("traced", [40, 41, 42]), ("free", None)])
    )
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            req_ids=["x0", "x1", "traced", "free", None, None, None, None],
            all_greedy=all_greedy,
            no_top_k=False,
            no_top_p=True,
        ),
        requests={
            r: SimpleNamespace(num_computed_tokens=10, num_prompt_tokens=10)
            for r in ("traced", "free")
        },
        _trace_replay=tracker,
        _stage_timing=MagicMock(),
        _greedy_sample=lambda x: torch.argmax(x, dim=-1, keepdim=True),
        _sampler_topk_candidates=lambda *_args: 0,
        _build_padded_sampling_params=lambda _start, _end, logits: (
            torch.full((logits.shape[0], 1), 0.7),
            torch.full((logits.shape[0], 1), 2, dtype=torch.int32),
            torch.ones((logits.shape[0], 1)),
        ),
    )
    for fn in (
        TPUModelRunner._sample_chunk_logits,
        TPUModelRunner._sample_plain_chunk,
        TPUModelRunner._plain_chunk_processors,
        TPUModelRunner._apply_temperature,
        TPUModelRunner._sampler_applies_topk_topp,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(runner)
    return runner


@pytest.mark.parametrize("mode", ["greedy", "sampled", "top_tokens"])
def test_runner_samples_the_trace_token_and_keeps_raw_logprob_logits(mode: str):
    runner = _sampling_runner(all_greedy=mode != "sampled")
    top_tokens = mode == "top_tokens"
    # Both rows prefer token 7 by far; the trace token 41 is unlikely, and the
    # processor ahead of the trace masks it.
    raw = torch.full((4, 64), -20.0)
    raw[:, 7] = 20.0
    raw[:, 41] = -30.0
    earlier = _MaskToken(41)
    tb_step = SimpleNamespace(plain_chunk=lambda *_args: earlier)
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"traced": 1, "free": 1})
    processors = runner._plain_chunk_processors(tb_step, 2, 4, scheduler_output, set())
    # The trace runs after the thinking budget.
    assert processors[0] is earlier
    assert isinstance(processors[1], trace_replay.TraceReplayPlainChunk)

    selected, logprob_logits = runner._sample_plain_chunk(
        raw.argmax(dim=-1, keepdim=True) if top_tokens else raw.clone(),
        cur_start_idx=2,
        cur_end_idx=4,
        top_tokens=top_tokens,
        all_greedy=runner.input_batch.all_greedy,
        sampling_generator=torch.Generator().manual_seed(0),
        grammar_output=None,
        scheduler_output=scheduler_output,
        is_spec_step=False,
        min_toks={},
        processors=processors,
    )

    # The traced row returns output 1 of its trace, the other row its argmax.
    assert selected.view(-1)[:2].tolist() == [41, 7]
    assert earlier.sampled == [selected.view(-1).tolist()]
    if not top_tokens:
        # Logprobs see neither the trace mask nor the processor before it.
        assert torch.equal(logprob_logits, raw)


def test_runner_forces_no_row_of_a_partial_prefill():
    runner = _sampling_runner(all_greedy=True)
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"traced": 1, "free": 1})
    assert (
        runner._plain_chunk_processors(None, 2, 4, scheduler_output, {"traced"}) == ()
    )
