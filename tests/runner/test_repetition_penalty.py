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
"""``repetition_penalty`` on the TPU sampler: request tracking, packed bitmask
scaling math, decode integration, and TPU compilation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import plain_step_runner, run_sample_tokens
from vllm import SamplingParams
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.adapter.sample import repetition_penalty as penalty_op
from vllm_torchtpu.runner import greedy_top_tokens, min_tokens
from vllm_torchtpu.runner import repetition_penalty as rep_pen
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncPreResults
from vllm_torchtpu.runner.vllm_v1.sample.logits_processor import LogitsProcessors
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
    CachedRequestState,
    InputBatch,
)

NEG_INF = float("-inf")


def _unpack_bits(bitmask: np.ndarray, vocab_size: int) -> list[int]:
    shifts = np.arange(32, dtype=np.uint32)
    bits = ((bitmask.view(np.uint32)[:, None] >> shifts[None, :]) & 1) != 0
    return np.where(bits.reshape(-1)[:vocab_size])[0].tolist()


def _pack_bool_mask(seen_bool: np.ndarray) -> np.ndarray:
    num_rows, vocab_size = seen_bool.shape
    num_words = cdiv(vocab_size, 32)
    out = np.zeros((num_rows, num_words), dtype=np.int32)
    for r in range(num_rows):
        for tok in np.where(seen_bool[r])[0]:
            out[r, int(tok) >> 5] |= rep_pen._BIT_MASKS[int(tok) & 31]
    return out


@pytest.fixture
def eager():
    with torch.compiler.set_stance("force_eager"):
        yield


def _batch(rows: dict[str, tuple[float, list[int]]], order: list[str]):
    """An ``InputBatch`` stand-in: ``order`` gives the batch rows and ``rows``
    maps a request id to its ``(repetition_penalty, output_token_ids)``."""
    return SimpleNamespace(
        req_ids=list(order),
        req_id_to_index={r: i for i, r in enumerate(order)},
        repetition_penalties_reqs={r for r in order if rows[r][0] != 1.0},
        repetition_penalties_cpu=np.array([rows[r][0] for r in order], np.float32),
        req_output_token_ids=[rows[r][1] for r in order],
    )


def _tracker(vocab_size: int, max_num_reqs: int = 8):
    return rep_pen.RepetitionPenaltyTracker(
        vocab_size, max_num_reqs, speculative_decoding=False
    )


def _staging_runner(device="cpu"):
    """The runner state that `stage_h2d_upload` uses."""
    return SimpleNamespace(
        device=torch.device(device),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )


class TestSeenTokenBitmask:
    def test_incremental_update_rollback_and_out_of_range_ids(self):
        seen = rep_pen.SeenTokenBitmask(vocab_size=64)
        # Includes -1 (MM placeholder), 31 (sign bit of word 0), and 151645 (OOB).
        prompt = [-1, 2, 5, 31, 151645]
        output: list[int] = []

        # Prefill: only in-range prompt ids [2, 5, 31] marked.
        m0 = seen.update(prompt, output)
        assert _unpack_bits(m0, 64) == [2, 5, 31]

        # Incremental decode update (+ out-of-range ignored + bit 63 sign bit).
        output += [6, 63, 999]
        m1 = seen.update(prompt, output)
        assert _unpack_bits(m1, 64) == [2, 5, 6, 31, 63]

        # Additional output tokens update in place without reallocating.
        output += [1] * 10
        m2 = seen.update(prompt, output)
        assert m2 is m1
        assert _unpack_bits(m2, 64) == [1, 2, 5, 6, 31, 63]

        # Shrunk output (rollback) zeroes and rebuilds in place from prompt + output.
        del output[1:]
        m3 = seen.update(prompt, output)
        assert m3 is m1
        assert _unpack_bits(m3, 64) == [2, 5, 6, 31]

    def test_new_prompt_or_output_list_rebuilds(self):
        """A streaming-input continuation, or a finished id sent again, gives
        the request new lists; the old bits must not leak into the new ones."""
        seen = rep_pen.SeenTokenBitmask(vocab_size=16)
        output = [7]
        assert _unpack_bits(seen.update([2], output), 16) == [2, 7]
        # Same output list, new prompt (streaming continuation keeps the list).
        output.clear()
        assert _unpack_bits(seen.update([2, 9], output), 16) == [2, 9]
        # New output list object with the same length.
        assert _unpack_bits(seen.update([2, 9], []), 16) == [2, 9]
        assert _unpack_bits(seen.update(None, [4]), 16) == [4]

    def test_numpy_prompt_ids(self):
        seen = rep_pen.SeenTokenBitmask(vocab_size=32)
        prompt = np.array([1, 3, 31], dtype=np.int32)
        assert _unpack_bits(seen.update(prompt, []), 32) == [1, 3, 31]


class TestTracker:
    def test_reads_rows_penalties_and_outputs_from_the_batch(self):
        tracker = _tracker(vocab_size=64)
        requests = {
            "a": SimpleNamespace(prompt_token_ids=[1]),
            "b": SimpleNamespace(prompt_token_ids=[2]),
        }
        rows = {"a": (1.1, [3]), "b": (1.0, [4])}
        # Row 0 ("b") has no penalty; row 1 ("a") does.
        inputs = tracker.build_plain_inputs(
            _batch(rows, ["b", "a"]), requests, 0, 2, num_rows=4
        )
        assert inputs is not None
        bitmask, penalties = inputs
        assert _unpack_bits(bitmask[1], 64) == [1, 3]
        assert _unpack_bits(bitmask[0], 64) == []
        assert penalties[:, 0].tolist() == pytest.approx([1.0, 1.1, 1.0, 1.0])

        # The next step moves "a" to row 0: row 1 is cleared in the reused buffer.
        inputs2 = tracker.build_plain_inputs(
            _batch(rows, ["a", "b"]), requests, 0, 2, num_rows=4
        )
        assert inputs2 is not None
        bitmask2, penalties2 = inputs2
        assert np.shares_memory(bitmask2, bitmask)
        assert np.shares_memory(penalties2, penalties)
        assert _unpack_bits(bitmask2[0], 64) == [1, 3]
        assert _unpack_bits(bitmask2[1], 64) == []
        assert penalties2[:, 0].tolist() == pytest.approx([1.1, 1.0, 1.0, 1.0])

        # A chunk without a penalized row stages nothing.
        assert (
            tracker.build_plain_inputs(
                _batch(rows, ["a", "b"]), requests, 1, 2, num_rows=4
            )
            is None
        )

    @pytest.mark.usefixtures("eager")
    def test_chunks_scale_only_their_own_rows(self):
        """A penalized request at batch index 3 is row 1 of chunk [2, 4) and
        is not in chunk [0, 2)."""
        tracker = _tracker(vocab_size=8)
        order = ["r0", "r1", "r2", "r3"]
        rows = {r: (1.0, []) for r in order}
        rows["r3"] = (2.0, [5])
        batch = _batch(rows, order)
        requests = {r: SimpleNamespace(prompt_token_ids=[1]) for r in order}
        logits = torch.full((2, 8), 4.0)

        runner = _staging_runner()
        first = tracker.apply(runner, logits, batch, requests, 0, 2)
        second = tracker.apply(runner, logits, batch, requests, 2, 4)
        assert torch.equal(first, logits)
        assert torch.equal(second[0], logits[0])
        assert second[1].tolist() == [4.0, 2.0, 4.0, 4.0, 4.0, 2.0, 4.0, 4.0]

    def test_prune_drops_requests_that_left_the_penalized_set(self):
        tracker = _tracker(vocab_size=8)
        requests = {r: SimpleNamespace(prompt_token_ids=[1]) for r in "ab"}
        rows = {"a": (1.1, []), "b": (1.2, [])}
        tracker.build_plain_inputs(_batch(rows, ["a", "b"]), requests, 0, 2, num_rows=2)
        assert sorted(tracker._seen) == ["a", "b"]
        assert tracker.begin_step(_batch(rows, ["b"]))
        assert sorted(tracker._seen) == ["b"]

    def test_step_without_a_penalized_request_drops_all_bitmasks(self):
        """The last penalized request finished: nothing is kept for it."""
        tracker = _tracker(vocab_size=8)
        requests = {"a": SimpleNamespace(prompt_token_ids=[1])}
        batch = _batch({"a": (1.1, [])}, ["a"])
        tracker.build_plain_inputs(batch, requests, 0, 1, num_rows=1)
        assert sorted(tracker._seen) == ["a"]
        assert not tracker.begin_step(_batch({"b": (1.0, [])}, ["b"]))
        assert tracker._seen == {}

    def test_has_placeholder_in_prev_async_step_counts_penalized_requests_only(self):
        tracker = _tracker(vocab_size=8)
        batch = _batch({"a": (1.5, []), "b": (1.0, [])}, ["a", "b"])
        assert tracker.has_placeholder_in_prev_async_step(batch, {"a": 0})
        assert not tracker.has_placeholder_in_prev_async_step(batch, {"b": 1})
        assert not tracker.has_placeholder_in_prev_async_step(batch, {})

    def test_tables_reach_device_without_blocking(self, h2d_copies):
        """The bitmask and penalty tables of a serving step and of the
        precompile warmup reach the device without blocking, so the host does
        not wait for the device's queued work."""
        tracker = _tracker(vocab_size=64, max_num_reqs=4)
        batch = _batch({"a": (1.5, [3])}, ["a"])
        requests = {"a": SimpleNamespace(prompt_token_ids=[1])}
        runner = _staging_runner()
        copies = h2d_copies("vllm_torchtpu/runner/repetition_penalty.py")
        tracker.apply(runner, torch.zeros(4, 64), batch, requests, 0, 1)
        tracker.warmup(runner, torch.zeros(2, 64))
        assert copies.blocking == []
        assert copies.non_blocking == []
        assert copies.staged == [(4, 2), (4, 1), (2, 2), (2, 1)]

    def test_staged_tables_survive_the_next_step_rewriting_the_buffers(self):
        """An upload may still read its host table when the next step refills
        the tracker's reusable buffers, so each step stages tables that only
        the upload owns."""
        tracker = _tracker(vocab_size=64, max_num_reqs=2)
        requests = {r: SimpleNamespace(prompt_token_ids=[1]) for r in "ab"}
        runner = _staging_runner()
        logits = torch.zeros(2, 64)
        tracker.apply(runner, logits, _batch({"a": (1.5, [3])}, ["a"]), requests, 0, 1)
        staged = [host for host, _ in runner._unfenced_h2d_sources]
        first = [host.clone() for host in staged]
        assert not any(
            np.shares_memory(host.numpy(), buf)
            for host in staged
            for buf in (tracker._bitmask_buf, tracker._penalties_buf)
        )
        tracker.begin_step(_batch({"b": (2.0, [40])}, ["b"]))
        tracker.apply(runner, logits, _batch({"b": (2.0, [40])}, ["b"]), requests, 0, 1)
        assert all(torch.equal(host, ref) for host, ref in zip(staged, first))


@pytest.mark.usefixtures("eager")
class TestScalingMath:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("vocab_size", [64, 70])
    def test_matches_upstream_vllm_reference(self, dtype, vocab_size):
        from vllm._custom_ops import apply_repetition_penalties

        gen = torch.Generator().manual_seed(42)
        num_rows = 6
        logits = torch.randn((num_rows, vocab_size), generator=gen).to(dtype)
        logits[0, 0] = 0.0
        logits[1, 5] = NEG_INF

        prompt_mask = torch.zeros((num_rows, vocab_size), dtype=torch.bool)
        output_mask = torch.zeros((num_rows, vocab_size), dtype=torch.bool)
        prompt_mask[0, [0, 3, 12, 31]] = True
        output_mask[0, [7, 12]] = True
        prompt_mask[1, [5, 9]] = True
        output_mask[3, [1, 2, 63]] = True
        # Row 2 has penalty == 1.0 (untracked), row 4 has penalty < 1.0.
        penalties_1d = torch.tensor(
            [1.05, 1.5, 1.0, 2.0, 0.8, 1.0], dtype=torch.float32
        )
        output_mask[4, [10, 20]] = True

        ref = logits.clone()
        apply_repetition_penalties(ref, prompt_mask, output_mask, penalties_1d)

        seen_bitmask_np = _pack_bool_mask((prompt_mask | output_mask).numpy())
        pen_np = penalties_1d.view(-1, 1).numpy()
        got = rep_pen.apply_penalties_table(
            _staging_runner(), logits, seen_bitmask_np, pen_np
        )

        # Both sides scale in float32 and round once, so they match bit for bit.
        assert got.dtype == dtype
        assert torch.isneginf(got[1, 5])
        assert torch.equal(got, ref)

    @pytest.mark.parametrize("logits_width", [70, 96])
    def test_logits_wider_than_the_bitmask_keep_their_extra_columns(self, logits_width):
        """Logits padded past ``vocab_size`` 64, as ``apply_grammar_bitmask``
        accepts: the bitmask has 64 bits, and the columns after it are not
        seen."""
        vocab_size = 64
        logits = torch.full((2, logits_width), 2.0)
        seen = np.zeros((2, vocab_size), dtype=np.bool_)
        seen[0, [3, 63]] = True
        penalties = np.array([[2.0], [1.0]], dtype=np.float32)

        got = rep_pen.apply_penalties_table(
            _staging_runner(), logits, _pack_bool_mask(seen), penalties
        )

        expected = logits.clone()
        expected[0, [3, 63]] = 1.0
        assert torch.equal(got, expected)


def _penalized_runner(logits: torch.Tensor, penalty: float = 1.5):
    """`plain_step_runner` state where request `r0` has prompt `[4]` and
    `repetition_penalty` `penalty`."""
    runner = plain_step_runner(logits)
    runner.requests["r0"].prompt_token_ids = [4]
    runner.input_batch.repetition_penalties_reqs.add("r0")
    runner.input_batch.repetition_penalties_cpu[0] = penalty
    return runner


def _async_penalized_runner(logits: torch.Tensor):
    """`_penalized_runner` with async scheduling, the runner's own
    `_modify_prev_results`, and sampled tokens of shape `[num_reqs, 1]`, which
    is the shape that `TPUModelRunner.sample_from_logits` returns and
    `_modify_prev_results` reads."""
    runner = _penalized_runner(logits)
    runner.scheduler_config.async_scheduling = True
    runner._greedy_sample = lambda x: torch.argmax(x, dim=-1, keepdim=True)
    runner._modify_prev_results = TPUModelRunner._modify_prev_results.__get__(runner)
    return runner


def _run_next_async_step(runner, state, logits: torch.Tensor):
    """`run_sample_tokens` for the step after the one that `runner` ran with
    `state`. Each request has computed its scheduled token. A request that got
    a placeholder has one more token."""
    for request in runner.requests.values():
        request.num_computed_tokens += 1
        request.num_tokens = max(request.num_tokens, request.num_computed_tokens + 1)
    state.logits_list = [logits]
    runner.execute_model_state = state
    return run_sample_tokens(runner)


@pytest.mark.usefixtures("eager")
class TestRunnerIntegration:
    def test_plain_step_penalizes_seen_tokens_and_preserves_raw_logprobs(self):
        # Token 4 (in prompt) has logit 3.0; token 2 (unseen) has logit 2.5.
        # With penalty 1.5, token 4 drops to 2.0, so greedy picks token 2,
        # while raw logprobs still read 3.0 on token 4.
        logits = torch.zeros(1, 8)
        logits[0, 4], logits[0, 2] = 3.0, 2.5
        runner = _penalized_runner(logits)
        runner.input_batch.max_num_logprobs = 0
        seen_logprob_logits: list[torch.Tensor] = []

        def gather_logprobs(x, tokens):
            seen_logprob_logits.append(x.clone())
            return LogprobsTensors(
                tokens.view(-1, 1), torch.zeros(1, 1), torch.zeros(1, dtype=torch.int64)
            )

        runner.gather_sampled_token_logprobs = gather_logprobs
        out = run_sample_tokens(runner)
        assert out.sampled_token_ids == [[2]]
        assert seen_logprob_logits[0][0, 4].item() == pytest.approx(3.0)

    def test_random_sampling_uses_the_penalized_logits(self):
        """Temperature 1 through the runner's own sampler. Without the penalty
        token 4 (in the prompt) holds all but e^-20 of the mass; penalty 30
        takes it from 30.0 to 1.0, so token 2 (10.0) holds all but e^-9."""
        logits = torch.full((1, 8), NEG_INF)
        logits[0, 4], logits[0, 2] = 30.0, 10.0
        runner = _penalized_runner(logits, penalty=30.0)
        runner.input_batch.all_greedy = False
        runner._build_padded_sampling_params = lambda *_args: (
            torch.ones((1, 1)),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.ones((1, 1)),
        )
        runner._sampler_topk_candidates = lambda *_args: 0
        runner._sampler_applies_topk_topp = (
            TPUModelRunner._sampler_applies_topk_topp.__get__(runner)
        )
        runner._get_sampling_generator = lambda: torch.Generator().manual_seed(0)
        runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
        runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(
            runner
        )
        assert run_sample_tokens(runner).sampled_token_ids == [[2]]

    def test_multi_chunk_step_penalizes_the_request_in_the_second_chunk(self):
        """Two logits chunks of 2 rows; the penalized request is batch index 3,
        row 1 of the second chunk. The others pick token 4 unchanged."""
        order = ["r0", "r1", "r2", "r3"]
        chunk = torch.zeros(2, 8)
        chunk[:, 4], chunk[:, 2] = 3.0, 2.5
        runner = plain_step_runner(chunk)
        st = runner.execute_model_state
        st.logits_list = [chunk.clone(), chunk.clone()]
        st.num_reqs_list = [2, 2]
        st.spec_decode_metadata_list = [None, None]
        st.scheduler_output.num_scheduled_tokens = dict.fromkeys(order, 1)
        runner.requests = {
            r: SimpleNamespace(
                prompt_token_ids=[4],
                num_computed_tokens=0,
                num_tokens=1,
                output_token_ids=[],
            )
            for r in order
        }
        batch = runner.input_batch
        batch.num_reqs, batch.req_ids = 4, list(order)
        batch.req_id_to_index = {r: i for i, r in enumerate(order)}
        batch.num_tokens_no_spec = [1] * 4
        batch.token_ids_cpu = np.zeros((4, 8), dtype=np.int32)
        batch.req_output_token_ids = [
            runner.requests[r].output_token_ids for r in order
        ]
        batch.repetition_penalties_cpu = np.array([1.0, 1.0, 1.0, 1.5], np.float32)
        batch.repetition_penalties_reqs = {"r3"}
        assert run_sample_tokens(runner).sampled_token_ids == [[4], [4], [4], [2]]

    def test_min_tokens_and_repetition_penalty_in_one_step(self):
        """Stop token 3 is masked below min_tokens, and the penalty takes token
        4 (in the prompt) from 3.0 to 2.0, so token 2 (2.5) wins."""
        logits = torch.zeros(1, 8)
        logits[0, 3], logits[0, 4], logits[0, 2] = 4.0, 3.0, 2.5
        runner = _penalized_runner(logits)
        runner._min_tokens.add("r0", SamplingParams(min_tokens=4, stop_token_ids=[3]))
        assert run_sample_tokens(runner).sampled_token_ids == [[2]]

    def test_request_without_prompt_ids_is_penalized_on_its_outputs(self):
        """A prompt-embeds request has no prompt_token_ids; only its output
        ids count as seen."""
        logits = torch.zeros(1, 8)
        logits[0, 5], logits[0, 4], logits[0, 2] = 3.0, 2.8, 2.5
        runner = _penalized_runner(logits)
        runner.requests["r0"].prompt_token_ids = None
        runner.requests["r0"].output_token_ids.append(5)
        # Token 5 (an output) drops to 2.0; token 4 is not seen and wins.
        assert run_sample_tokens(runner).sampled_token_ids == [[4]]

    def test_batch_reorder_and_top_tokens_gate(self):
        batch = InputBatch(
            max_num_reqs=4,
            max_model_len=64,
            max_num_batched_tokens=16,
            device=torch.device("cpu"),
            vocab_size=16,
            block_sizes=[16],
            max_num_blocks_per_req=[4],
            logitsprocs=LogitsProcessors(),
            logitsprocs_need_output_token_ids=True,
        )
        a = CachedRequestState(
            req_id="a",
            prompt_token_ids=[3],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0, repetition_penalty=2.0),
            generator=None,
            block_ids=([0],),
            num_computed_tokens=1,
            output_token_ids=[5],
        )
        b = CachedRequestState(
            req_id="b",
            prompt_token_ids=[3],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0),
            generator=None,
            block_ids=([1],),
            num_computed_tokens=1,
            output_token_ids=[5],
        )
        batch.add_request(a)
        batch.add_request(b)
        batch.refresh_metadata()
        batch.swap_states(0, 1)  # "a" moves to row 1

        runner = object.__new__(TPUModelRunner)
        runner.input_batch = batch
        runner.requests = {"a": a, "b": b}
        runner._pre_async_results = None
        runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        runner.speculative_config = None
        runner._greedy_head_owner = object()
        runner._min_tokens = min_tokens.MinTokensTracker()
        runner._repetition_penalty = rep_pen.RepetitionPenaltyTracker(
            vocab_size=16,
            max_num_reqs=4,
            speculative_decoding=False,
        )
        runner.device = torch.device("cpu")
        runner._unfenced_h2d_sources = []
        runner._registered_h2d_sources = set()

        assert batch.repetition_penalties_reqs == {"a"}
        assert not runner._greedy_top_tokens_this_step()
        assert runner._repetition_penalty.begin_step(batch)
        logits = torch.full((4, 16), 2.0)
        out = runner._repetition_penalty.apply(
            runner, logits, batch, runner.requests, 0, 2
        )
        # Row 0 ("b") untouched; row 1 ("a") scaled at tokens 3 and 5.
        assert torch.equal(out[0], logits[0])
        assert out[1, 3].item() == pytest.approx(1.0)
        assert out[1, 5].item() == pytest.approx(1.0)
        assert out[1, 0].item() == pytest.approx(2.0)

    def test_async_step_reads_the_previous_token_not_its_placeholder(self):
        """Async scheduling, two steps of `r0`. Step 1 samples token 5 and
        leaves the placeholder (0) in the output. When step 2 samples, the
        runner puts token 5 in first, so token 5 (3.0) is seen and drops to
        2.0, and token 0 (2.8) is not seen and wins. Reading the placeholder
        would scale token 0 and pick 5."""
        logits = torch.zeros(1, 8)
        logits[0, 5], logits[0, 0], logits[0, 2] = 3.0, 2.8, 2.5
        runner = _async_penalized_runner(logits)
        state = runner.execute_model_state
        request = runner.requests["r0"]
        run_sample_tokens(runner)
        assert request.output_token_ids == [0]
        previous = runner._pre_async_results
        assert previous.req_id_to_index_copy == {"r0": 0}

        modify_prev_results = runner._modify_prev_results
        rollbacks: list[AsyncPreResults] = []

        def counting_modify_prev_results():
            if runner._pre_async_results is not None:
                rollbacks.append(runner._pre_async_results)
            modify_prev_results()

        runner._modify_prev_results = counting_modify_prev_results
        out = _run_next_async_step(runner, state, logits.clone()).get_output()
        assert out.sampled_token_ids == [[0]]
        # The token of step 1, then the placeholder of step 2.
        assert request.output_token_ids == [5, 0]
        # The step's later _modify_prev_results call does not roll back again.
        assert rollbacks == [previous]

    def test_async_step_samples_before_the_wait_when_no_penalized_token_is_in_flight(
        self,
    ):
        """Async scheduling, two steps of `r0` (penalty) and `r1` (no
        penalty). Step 1 samples `r1` and discards the token of `r0`, whose
        prefill is not complete. Thus `r1` gets a placeholder and `r0` gets
        none. Step 2 applies the penalty to `r0` before it waits for the copy
        of step 1."""
        logits = torch.zeros(2, 8)
        logits[0, 4], logits[0, 2] = 3.0, 2.5
        logits[1, 5] = 3.0
        runner = _async_penalized_runner(logits)
        state = runner.execute_model_state
        r0 = runner.requests["r0"]
        r0.num_tokens = 2  # Step 1 does not schedule the second prompt token.
        r1 = SimpleNamespace(
            req_id="r1", num_computed_tokens=0, num_tokens=1, output_token_ids=[]
        )
        runner.requests["r1"] = r1
        state.num_reqs_list = [2]
        state.scheduler_output.num_scheduled_tokens["r1"] = 1
        batch = runner.input_batch
        batch.num_reqs, batch.req_ids = 2, ["r0", "r1"]
        batch.req_id_to_index = {"r0": 0, "r1": 1}
        batch.num_tokens_no_spec = [1, 1]
        batch.token_ids_cpu = np.zeros((2, 8), dtype=np.int32)
        batch.repetition_penalties_cpu = np.array([1.5, 1.0], dtype=np.float32)
        batch.req_output_token_ids = [r0.output_token_ids, r1.output_token_ids]

        run_sample_tokens(runner)
        previous = runner._pre_async_results
        assert previous.req_ids == ["r0", "r1"]
        assert list(previous.req_id_to_index_copy) == ["r1"]
        assert (r0.output_token_ids, r1.output_token_ids) == ([], [0])

        events: list[str] = []
        previous.copy_state.copy_ready_event.synchronize.side_effect = lambda: (
            events.append("wait")
        )
        apply_penalty = runner._repetition_penalty.apply

        def recording_apply(*args, **kwargs):
            events.append("penalty")
            return apply_penalty(*args, **kwargs)

        runner._repetition_penalty.apply = recording_apply
        out = _run_next_async_step(runner, state, logits.clone()).get_output()
        assert out.sampled_token_ids == [[2], [5]]
        assert events == ["penalty", "wait"]
        assert (r0.output_token_ids, r1.output_token_ids) == ([0], [5, 0])

    def test_speculative_decoding_skips_penalty_with_warning(self):
        """Speculative decoding logs warning_once, applies nothing and keeps
        the greedy top-tokens fast path open."""
        runner = _penalized_runner(torch.zeros(1, 8))
        runner._repetition_penalty = rep_pen.RepetitionPenaltyTracker(
            8, 8, speculative_decoding=True
        )
        with patch.object(rep_pen, "logger") as log:
            assert not runner._repetition_penalty.begin_step(runner.input_batch)
        log.warning_once.assert_called_once()
        assert "speculative_config" in log.warning_once.call_args.args[0]
        runner.input_batch.all_greedy = True
        runner._greedy_head_owner = object()
        with patch.object(greedy_top_tokens, "step_eligible", return_value=True):
            assert TPUModelRunner._greedy_top_tokens_this_step(runner)

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            (
                None,
                [(8, 12, torch.bfloat16, (8, 1)), (16, 12, torch.bfloat16, (16, 1))],
            ),
            (object(), []),
        ],
    )
    def test_precompile_covers_supported_buckets_only(self, spec, expected):
        runner = object.__new__(TPUModelRunner)
        runner.num_reqs_paddings = [8, 16]
        runner._repetition_penalty = rep_pen.RepetitionPenaltyTracker(
            vocab_size=12,
            max_num_reqs=16,
            speculative_decoding=spec is not None,
        )
        runner.device = torch.device("cpu")
        runner._unfenced_h2d_sources = []
        runner._registered_h2d_sources = set()
        runner._dummy_logits = lambda n: torch.zeros(n, 12, dtype=torch.bfloat16)
        runner._precompile_timed = MagicMock()
        apply_calls: list[tuple[int, int, torch.dtype, tuple[int, int]]] = []
        orig_apply = penalty_op.apply_repetition_penalty

        def spy_apply(logits, seen_bitmask, penalties):
            assert seen_bitmask.dtype == torch.int32
            apply_calls.append(
                (
                    logits.shape[0],
                    logits.shape[1],
                    logits.dtype,
                    tuple(seen_bitmask.shape),
                )
            )
            return orig_apply(logits, seen_bitmask, penalties)

        with patch.object(
            penalty_op, "apply_repetition_penalty", side_effect=spy_apply
        ):
            runner._precompile_repetition_penalty()

        assert apply_calls == expected


@pytest.mark.usefixtures("eager")
def test_precompile_covers_the_calls_serving_makes():
    """At every request bucket, the kernel call of a step with a penalized
    row has the shapes and dtypes of a precompiled call (logits, bitmask and
    penalties). Both sides take their logits from `_dummy_logits` and stage
    the tracker's buffers through `apply_penalties_table`."""
    buckets = [8, 16]
    runner = object.__new__(TPUModelRunner)
    runner.num_reqs_paddings = buckets
    runner._repetition_penalty = _tracker(vocab_size=40, max_num_reqs=16)
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    runner._dummy_logits = lambda n: torch.zeros(n, 40, dtype=torch.bfloat16)
    runner._precompile_timed = MagicMock()
    calls = set()
    orig_apply = penalty_op.apply_repetition_penalty

    def spy_apply(logits, seen_bitmask, penalties):
        calls.add(
            (
                tuple(logits.shape),
                logits.dtype,
                tuple(seen_bitmask.shape),
                seen_bitmask.dtype,
                tuple(penalties.shape),
                penalties.dtype,
            )
        )
        return orig_apply(logits, seen_bitmask, penalties)

    with patch.object(penalty_op, "apply_repetition_penalty", side_effect=spy_apply):
        runner._precompile_repetition_penalty()
        precompiled, calls = calls, set()
        rows = {"r0": (1.3, [7])}
        for num_rows in buckets:
            runner._repetition_penalty.apply(
                runner,
                runner._dummy_logits(num_rows),
                _batch(rows, ["r0"]),
                {"r0": SimpleNamespace(prompt_token_ids=[33])},
                0,
                1,
            )
    assert len(calls) == len(buckets)
    assert calls <= precompiled


@pytest.mark.tpu_test
@pytest.mark.parametrize("vocab_size", [512, 500])
def test_compiled_repetition_penalty_on_tpu(vocab_size):
    import torch_tpu  # noqa: F401

    device = torch.device("tpu")
    gen = torch.Generator().manual_seed(7)
    logits_cpu = torch.randn((8, vocab_size), generator=gen, dtype=torch.bfloat16)
    logits_cpu[0, 10] = NEG_INF

    seen_bool = np.zeros((8, vocab_size), dtype=np.bool_)
    seen_bool[0, [3, 10, 31, 42]] = True
    seen_bool[2, [100, vocab_size - 1]] = True
    seen_bitmask_np = _pack_bool_mask(seen_bool)
    penalties_np = np.ones((8, 1), dtype=np.float32)
    penalties_np[0, 0] = 1.05
    penalties_np[2, 0] = 1.5

    with torch.compiler.set_stance("force_eager"):
        ref = rep_pen.apply_penalties_table(
            _staging_runner(), logits_cpu, seen_bitmask_np, penalties_np
        )

    got = rep_pen.apply_penalties_table(
        _staging_runner(device), logits_cpu.to(device), seen_bitmask_np, penalties_np
    ).cpu()

    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref)
