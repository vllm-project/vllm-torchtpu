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
"""What sample_tokens does around its launches: the KV connector calls
around the drafter, and settling deferred async results."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer


def _recording_connector(events: list[str]) -> MagicMock:
    """A connector that logs save, poll and clear, and refuses any of them
    once this step's metadata has been cleared."""
    connector = MagicMock()
    connector.metadata_bound = True

    def logged(name, result=None):
        def call(*_args):
            assert connector.metadata_bound, f"{name} after the metadata clear"
            events.append(name)
            return result

        return call

    def clear():
        logged("clear")()
        connector.metadata_bound = False

    connector.wait_for_save.side_effect = logged("save")
    connector.get_finished.side_effect = logged("poll", ({"sent"}, {"loaded"}))
    connector.clear_connector_metadata.side_effect = clear
    connector.get_block_ids_with_load_errors.return_value = set()
    connector.build_connector_worker_meta.return_value = None
    connector.get_kv_connector_stats.return_value = None
    return connector


def _fake_runner(method, is_async, verify, propose):
    """The runner state sample_tokens reads for one request sampling token 7
    (drafting token 8 when async)."""
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    async_source = ([torch.tensor([7, 8])], {0: 0}, None, {"r0": 1})
    runner = SimpleNamespace(
        _min_tokens_batch_state=lambda: {},
        execute_model_state=SimpleNamespace(
            scheduler_output=scheduler_output,
            draft_chunks=[],
            logits_list=[torch.zeros(1, 16)],
            num_reqs_list=[1],
            spec_decode_metadata_list=[object() if verify else None],
            mamba_state_indices_list=None,
            pooler_output_list=[],
        ),
        input_batch=SimpleNamespace(
            max_num_logprobs=None,
            num_reqs=1,
            req_ids=["r0"],
            req_id_to_index={"r0": 0},
            all_greedy=True,
            num_tokens_no_spec=[1],
            token_ids_cpu=np.zeros((1, 8), dtype=np.int32),
        ),
        requests={
            "r0": SimpleNamespace(
                num_computed_tokens=0, num_tokens=1, output_token_ids=[]
            )
        },
        speculative_config=(
            None
            if method is None
            else SimpleNamespace(method=method, num_speculative_tokens=1)
        ),
        scheduler_config=SimpleNamespace(async_scheduling=is_async),
        _is_async_drafter=method == "mtp",
        is_pooling_model=False,
        drafter=SimpleNamespace(),
        spec_decode_manager=SimpleNamespace(propose_draft_token_ids=propose),
        _get_sampling_generator=lambda: None,
        _greedy_sample=lambda _logits: torch.tensor([7]),
        _sample_spec_verify_chunk=lambda *_args: torch.tensor([[7, -1]]),
        _update_mamba_slot_read_offsets=lambda *_args: None,
        _update_num_xla_graphs=lambda *_args: None,
        _disjoint_async_results=None,
        _modify_prev_results=lambda: None,
        _sync_replicated_drafts_across_tp=lambda drafts: drafts,
        _assemble_async_spec_substitution=lambda *_args: async_source,
        _assemble_async_prefill_bootstrap=lambda *_args: async_source,
        _update_placeholder=lambda *_args: {"r0": 0},
        _stage_timing=MagicMock(),
    )
    runner._stage_timing.take_samples.return_value = ([], [])
    runner._async_drafter = runner.drafter
    for name in ("maybe_wait_for_kv_save", "get_finished_kv_transfers"):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


def _host_copy(chunks, lengths, spec_logprobs=None):
    return AsyncTPUCopyState(
        chunks_cpu=chunks,
        chunk_real_lens=lengths,
        copy_ready_event=MagicMock(),
        spec_logprobs=spec_logprobs,
    )


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "partial_prefill,proposals_needed,context_needed",
    [
        (False, True, True),
        (True, False, True),
        (True, True, True),
        (True, False, False),
    ],
)
def test_dflash_partial_prefill_saves_context_without_async_draft_bootstrap(
    is_async, partial_prefill, proposals_needed, context_needed
):
    events = []
    propose = MagicMock(
        side_effect=lambda **kwargs: events.append("draft")
        or ([torch.tensor([[8]])] if is_async else None)
    )
    runner = _fake_runner("mtp", is_async, False, propose)
    drafter = DFlashProposer.__new__(DFlashProposer)
    drafter.prepare_prefill_handoff = MagicMock(
        side_effect=lambda: events.append("context")
    )
    runner.drafter = runner._async_drafter = drafter
    runner._draft_proposals_needed = proposals_needed
    runner._draft_context_needed = context_needed
    runner.input_batch.generators = {}
    runner._assemble_async_prefill_bootstrap = MagicMock(
        return_value=([torch.tensor([7, 8])], {0: 0}, None, {"r0": 1})
    )
    if partial_prefill:
        runner.requests["r0"].num_tokens = 10
    connector = _recording_connector(events)
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy),
    ):
        output = TPUModelRunner._sample_tokens(runner, None)
    if is_async:
        output = output.get_output()
    assert output.sampled_token_ids == ([[]] if partial_prefill else [[7]])
    draft = ["draft"] if proposals_needed else ["context"] if context_needed else []
    assert events == [*draft, "save", "poll", "clear"]
    assert propose.call_count == int(proposals_needed)
    assert runner._assemble_async_prefill_bootstrap.call_count == int(
        is_async and proposals_needed
    )
    if is_async and partial_prefill:
        assert runner._pre_async_results is None


@pytest.mark.parametrize(
    "method,is_async,verify",
    [
        (None, False, False),
        (None, True, False),
        ("mtp", False, False),
        ("mtp", True, False),
        ("mtp", False, True),
        ("mtp", True, True),
        ("ngram", False, False),
    ],
)
@pytest.mark.parametrize("with_connector", [False, True])
def test_device_drafter_runs_before_kv_connector_save(
    method, is_async, verify, with_connector
):
    events: list[str] = []

    def propose(**kwargs):
        if method == "ngram":
            assert kwargs["sampled_token_ids"] == [[7]]
        events.append("draft")
        return torch.tensor([[8]]) if is_async else None

    runner = _fake_runner(method, is_async, verify, propose)
    connector = _recording_connector(events)

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=with_connector,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy),
    ):
        output = TPUModelRunner._sample_tokens(runner, None)

    assert isinstance(output, AsyncTPUModelRunnerOutput) == is_async
    if is_async:
        output = output.get_output()
    assert output.sampled_token_ids == [[7]]

    if not with_connector:
        assert events == ([] if method is None else ["draft"])
        assert output.kv_connector_output is None
        return
    # The device drafter writes the draft layers' KV into the blocks the
    # target just filled, so the connector may save them only afterwards.
    # ngram drafts on the host and writes no KV.
    assert (
        events
        == {
            None: ["save", "poll", "clear"],
            "mtp": ["draft", "save", "poll", "clear"],
            "ngram": ["save", "poll", "clear", "draft"],
        }[method]
    )
    assert output.kv_connector_output.finished_sending == {"sent"}
    assert output.kv_connector_output.finished_recving == {"loaded"}


def test_disjoint_previous_results_settle_after_launches():
    """A step whose batch holds none of the previous step's sampled requests
    waits for their copy only in sample_tokens, and still commits it there."""
    runner = _fake_runner(None, True, False, MagicMock())
    for name in ("_flush_disjoint_async_results", "_modify_prev_results"):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    done = SimpleNamespace(output_token_ids=[5, 0])  # 0: step k's placeholder
    events = []
    runner._pre_async_results = SimpleNamespace(
        req_ids=["done"],
        req_id_to_index_copy={"done": 0},
        request_seq_lens=[(0, done, 16, "done")],
        discard_sampled_tokens_req_indices=[],
        num_draft_per_req=None,
        wait_for_copy=lambda: events.append("wait") or torch.tensor([[71]]),
    )

    runner._flush_disjoint_async_results()
    assert runner._pre_async_results is None
    assert not events and done.output_token_ids == [5, 0]

    def launch(*args, **kwargs):
        events.append("launch")
        return _host_copy(*args, **kwargs)

    with patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=launch):
        TPUModelRunner._sample_tokens(runner, None)
    assert events == ["launch", "wait"]
    assert done.output_token_ids == [5, 71]
    assert runner._disjoint_async_results is None
    assert runner._pre_async_results.req_id_to_index_copy == {"r0": 0}


@pytest.mark.parametrize("returns", [False, True])
def test_step_without_tokens_leaves_previous_results_pending(returns):
    """The DP dummy step follows a step without tokens, so that step may not wait
    for the device; the results settle before one of their requests returns."""
    runner = _fake_runner(None, True, False, MagicMock())
    for name in (
        "_flush_disjoint_async_results",
        "_modify_prev_results",
        "_settle_results_before_their_requests_return",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    state = SimpleNamespace(output_token_ids=[5, 0])  # 0: step k's placeholder
    events = []
    runner.execute_model_state = None
    runner._async_results_skipped_a_step = False
    runner._update_states = lambda _: events.append(f"update {state.output_token_ids}")
    runner._dp_bound_next_step = lambda _: None
    runner.vllm_config = None
    runner.kv_connector_no_forward = lambda *_: "idle"
    runner._pre_async_results = SimpleNamespace(
        req_ids=["r"],
        req_id_to_index_copy={"r": 0},
        request_seq_lens=[(0, state, 16, "r")],
        discard_sampled_tokens_req_indices=[],
        num_draft_per_req=None,
        wait_for_copy=lambda: events.append("wait") or torch.tensor([[71]]),
    )

    def execute(tokens):
        return TPUModelRunner.execute_model(
            runner,
            SimpleNamespace(
                total_num_scheduled_tokens=sum(tokens.values()),
                num_scheduled_tokens=tokens,
            ),
        )

    with patch.object(tpu_runner, "has_kv_transfer_group", return_value=True):
        assert execute({}) == execute({}) == "idle"
    assert events == ["update [5, 0]"] * 2
    # The next step with tokens; its launch is out of scope here.
    runner._pcp_enabled = False
    runner._reorder_batch_for_rpa = MagicMock(side_effect=StopIteration)
    with pytest.raises(StopIteration):
        execute({"r" if returns else "new": 16})
    assert events[2:] == (["wait", "update [5, 71]"] if returns else ["update [5, 0]"])
    assert not runner._async_results_skipped_a_step
