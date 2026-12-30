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
"""Order of the KV connector calls around the drafter in sample_tokens."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import _host_copy_state
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)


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
    connector.get_transfer_results.side_effect = logged(
        "poll",
        KVConnectorTransferResults(
            finished_sending={"sent"}, finished_recving={"loaded"}
        ),
    )
    connector.clear_connector_metadata.side_effect = clear
    connector.get_block_ids_with_load_errors.return_value = set()
    connector.build_connector_worker_meta.return_value = None
    connector.get_kv_connector_stats.return_value = None
    return connector


def _fake_runner(method, is_async, verify, propose, fence=False):
    """The runner state sample_tokens reads for one request sampling token 7
    (drafting token 8 when async)."""
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"r0": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    async_source = ([torch.tensor([7, 8])], {0: 0}, None, {"r0": 1})
    runner = SimpleNamespace(
        _pp_handoff=None,
        _dp_step_other_decode=False,
        num_prompt_logprobs={},
        _thinking_budget=None,
        _device_decode=None,
        _trace_replay=None,
        model_config=SimpleNamespace(max_logprobs=5),
        execute_model_state=SimpleNamespace(
            scheduler_output=scheduler_output,
            draft_chunks=[],
            logits_list=[torch.zeros(1, 16)],
            num_reqs_list=[1],
            spec_decode_metadata_list=[object() if verify else None],
            mamba_state_indices_list=None,
            mamba_boundary_plans=None,
            mamba_window_boundaries=None,
            pooler_output_list=[],
            top_tokens=False,
            distributed_sampling_modes=[],
            kv_save_nan_check=None,
            prompt_logprobs_chunks=[],
        ),
        input_batch=SimpleNamespace(
            max_num_logprobs=None,
            num_logprobs={},
            logprob_token_ids={},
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
        _mtp_prefill_only=False,
        _fence_spec_kv_under_token_copy=fence,
        _is_dspark_pd_producer=False,
        _adaptive_verification=None,
        _routed_experts=None,
        is_pooling_model=False,
        drafter=SimpleNamespace(),
        spec_decode_manager=SimpleNamespace(propose_draft_token_ids=propose),
        _get_sampling_generator=lambda: None,
        _greedy_sample=lambda _logits: torch.tensor([7]),
        _min_tokens_batch_state=lambda: {},
        _repetition_penalty=SimpleNamespace(begin_step=lambda _batch: False),
        _sample_spec_verify_chunk=lambda *_args: torch.tensor([[7, -1]]),
        _update_mamba_slot_read_offsets=lambda *_args: None,
        _two_slot_ckpts=False,
        _update_num_xla_graphs=lambda *_args: None,
        _modify_prev_results=lambda: None,
        _sync_replicated_drafts_across_tp=lambda drafts: drafts,
        _assemble_async_spec_substitution=lambda *_args: async_source,
        _assemble_async_prefill_bootstrap=lambda *_args: async_source,
        _update_placeholder=lambda *_args: {"r0": 0},
        _stage_timing=MagicMock(),
    )
    runner._stage_timing.take_samples.return_value = ([], [])
    runner._async_drafter = runner.drafter
    for name in (
        "_sample_chunk_logits",
        "_sample_plain_chunk",
        "_plain_chunk_processors",
        "maybe_wait_for_kv_save",
        "get_finished_kv_transfers",
        "_build_kv_connector_output",
        "_finish_sampled_step",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    return runner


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
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        output = TPUModelRunner.sample_tokens(runner, None)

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


@pytest.mark.parametrize("is_async", [False, True])
def test_spec_kv_fence_runs_after_drafter_before_connector_save(is_async):
    """A Stage-3 producer that registers KV blocks ahead of the finish
    enqueues the drafter's graph through its draft-token output and re-arms
    the sampled-token copy's ready event behind it, after the drafter and
    before the connector save, so the first token leaving the device proves
    the step's KV is written."""
    events: list[str] = []

    def propose(**kwargs):
        events.append("draft")
        return torch.tensor([[8]]) if is_async else None

    def fence(tensors, *, wait):
        # The drafter's device output (the draft tokens) roots the enqueue.
        assert len(tensors) == 1 and tensors[0].tolist() == [[8]]
        assert wait is False
        events.append("fence")

    def host_copy(chunks, lengths, **kwargs):
        state = _host_copy_state(chunks, lengths, **kwargs)
        state.fence_pending_device_work = lambda: events.append("rearm")
        return state

    runner = _fake_runner("mtp", is_async, False, propose, fence=True)
    connector = _recording_connector(events)
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch("vllm_torchtpu.runner.tpu_runner.synchronize_tensors", side_effect=fence),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=host_copy),
    ):
        output = TPUModelRunner.sample_tokens(runner, None)

    if is_async:
        output = output.get_output()
    assert output.sampled_token_ids == [[7]]
    expected = ["draft", "fence", "rearm"] if is_async else ["draft", "rearm"]
    assert events == expected + ["save", "poll", "clear"]


@pytest.mark.parametrize(
    "method,verify",
    [(None, False), ("mtp", False), ("mtp", True)],
    ids=["no_drafter", "drafter", "drafter_verify"],
)
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_sample_tokens_finishes_the_step_in_order(method, is_async, verify):
    """After sampling: the previous step's tokens are applied (async), the
    drafter proposes, the KV connector saves, polls and clears, and then,
    under async scheduling, the drafts are pinned across TP ranks, the
    substitution source is built and the step's placeholders are parked
    with it."""
    events: list = []

    def propose(**_kwargs):
        events.append("draft")
        return torch.tensor([[8]]) if is_async else None

    def pin(drafts):
        events.append("pin")
        return drafts

    # Both real assemblers return a rejected count (the bootstrap's is
    # zeros), so `_park_async_spec_source` pads the source to
    # `_async_spec_source_rows()` * (1 + K) tokens and the counts to
    # `_async_spec_source_rows()`.
    # The bootstrap's drafts belong to the next step, so like the real one
    # it gives this step 0 drafts per request; the spec source gives 1.
    rejected = torch.zeros(1, dtype=torch.int32)

    def assembler(event, num_drafts):
        def assemble(*_args):
            events.append(event)
            return [torch.tensor([7, 8])], {0: 0}, rejected, num_drafts

        return assemble

    def placeholders(discard, seq_lens, indices, num_drafts=None):
        rows = [(row, req_id, seq_len) for row, _state, seq_len, req_id in seq_lens]
        events.append(("placeholders", list(discard), rows, dict(indices), num_drafts))
        return {"r0": 0}

    runner = _fake_runner(method, is_async, verify, propose)
    runner._modify_prev_results = lambda: events.append("apply")
    runner._sync_replicated_drafts_across_tp = pin
    runner.max_num_reqs = 2
    # One chunk per step: the async-spec source holds max_num_reqs rows.
    runner._async_spec_source_rows = lambda: runner.max_num_reqs
    runner._park_async_spec_source = TPUModelRunner._park_async_spec_source.__get__(
        runner
    )
    runner._assemble_async_spec_substitution = assembler("spec source", {0: 1})
    runner._assemble_async_prefill_bootstrap = assembler("bootstrap source", {0: 0})
    runner._update_placeholder = placeholders
    connector = _recording_connector(events)
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        output = TPUModelRunner.sample_tokens(runner, None)

    assert isinstance(output, AsyncTPUModelRunnerOutput) == is_async
    drafter = ["draft"] if method else []
    if not is_async:
        assert events == [*drafter, "save", "poll", "clear"]
        assert output.sampled_token_ids == [[7]]
        assert runner.requests["r0"].output_token_ids == [7]
        return
    rows = [(0, "r0", 1)]
    parked = runner._pre_async_results
    expected = ["apply", *drafter, "save", "poll", "clear", "pin"]
    num_drafts = None
    if method:
        source = "spec source" if verify else "bootstrap source"
        num_drafts = {0: 1} if verify else {0: 0}
        expected += [source, ("placeholders", [], rows, {0: 0}, num_drafts)]
        assert parked.next_tokens_tpu.tolist() == [7, 8, 0, 0]
        assert parked.spec_decode_num_rejected_tokens.tolist() == [0, 0]
    else:
        expected += [("placeholders", [], rows, {0: 0}, None)]
    assert events == expected
    assert parked.num_draft_per_req == num_drafts
    assert parked.req_ids == ["r0"] and parked.req_id_to_index_copy == {"r0": 0}
    assert parked.copy_state is output.copy_state
    assert output.get_output().sampled_token_ids == [[7]]
