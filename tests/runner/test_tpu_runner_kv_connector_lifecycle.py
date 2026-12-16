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
from model_features_test_utils import turn_on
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
        _trace_replay=None,
        execute_model_state=SimpleNamespace(
            scheduler_output=scheduler_output,
            draft_chunks=[],
            logits_list=[torch.zeros(1, 16)],
            num_reqs_list=[1],
            spec_decode_metadata_list=[object() if verify else None],
            mamba_state_indices_list=None,
            mamba_boundary_plans=None,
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
@pytest.mark.parametrize(
    "draft_first", [None, False, True], ids=["default", "off", "on"]
)
def test_device_drafter_runs_before_kv_connector_save(
    monkeypatch, method, is_async, verify, with_connector, draft_first
):
    if draft_first is None:
        # The field left unconfigured: no directory asks for it.
        turn_on(monkeypatch)
    else:
        turn_on(monkeypatch, draft_before_prev_copy_wait=draft_first)
    events: list[str] = []

    def propose(**kwargs):
        if method == "ngram":
            assert kwargs["sampled_token_ids"] == [[7]]
        events.append("draft")
        return torch.tensor([[8]]) if is_async else None

    runner = _fake_runner(method, is_async, verify, propose)
    # Record when the wait on the previous step's sampled-token copy runs.
    runner._modify_prev_results = lambda: events.append("wait")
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

    # Async scheduling waits on the previous step's copy, before the draft
    # by default. With SharedFeatures.draft_before_prev_copy_wait the wait
    # runs after the draft launch so the draft overlaps the previous forward;
    # with a connector it still runs before the save, which relies on the
    # previous forward having finished.
    # ngram is sync only; it drafts on the host after the connector's save.
    expected = [] if method is None else ["draft"]
    if is_async:
        expected = expected + ["wait"] if draft_first else ["wait"] + expected
    if not with_connector:
        assert events == expected
        assert output.kv_connector_output is None
        return
    # The device drafter writes the draft layers' KV into the blocks the
    # target just filled, so the connector may save them only afterwards.
    # With the field on the order is draft, wait, save, poll, clear.
    if method == "ngram":
        assert events == ["save", "poll", "clear", "draft"]
    else:
        assert events == expected + ["save", "poll", "clear"]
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


def test_partial_prefill_seed_is_the_same_before_and_after_the_rollback():
    """SharedFeatures.draft_before_prev_copy_wait runs the draft before
    `_modify_prev_results` rolls back the previous step's optimistic
    placeholders. The draft's host-read seeds come from
    `Eagle3Proposer._seed_overrides` (partial-prefill rows only, from the
    prompt), so they must not depend on that rollback: the real seed
    overrides give the same tokens before and after the real rollback."""
    from vllm import SamplingParams

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
    )
    from vllm_torchtpu.spec_decode.eagle3 import INVALID_TOKEN_ID, Eagle3Proposer

    def state(req_id, prompt, num_computed, output):
        return CachedRequestState(
            req_id=req_id,
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=SamplingParams(temperature=0, max_tokens=32),
            generator=None,
            block_ids=([1],),
            num_computed_tokens=num_computed,
            output_token_ids=list(output),
        )

    # "p" is a partial prefill (its sampled token is discarded); "d" decodes
    # with two drafts, so the previous step appended three placeholders, of
    # which one token (55) is accepted.
    prefill = state("p", list(range(100, 120)), 8, [])
    decode = state("d", list(range(10)), 12, [0, 0, 0])
    token_ids_cpu = np.zeros((2, 32), dtype=np.int32)
    token_ids_cpu[0, :20] = prefill.prompt_token_ids
    token_ids_cpu[1, :10] = decode.prompt_token_ids
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        requests={"p": prefill, "d": decode},
        input_batch=SimpleNamespace(
            req_id_to_index={"p": 0, "d": 1},
            num_tokens_no_spec=np.array([12, 13]),
            token_ids_cpu=token_ids_cpu,
        ),
        _pre_async_results=SimpleNamespace(
            req_ids=["p", "d"],
            request_seq_lens=[(0, prefill, 12, "p"), (1, decode, 13, "d")],
            discard_sampled_tokens_req_indices=[0],
            num_draft_per_req={1: 2},
            wait_for_copy=lambda: torch.tensor([[7, -1, -1], [55, -1, -1]]),
        ),
    )
    proposer = SimpleNamespace(runner=runner)
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"p": 4, "d": 3})

    def seeds():
        return Eagle3Proposer._seed_overrides(
            proposer, scheduler_output, ["p", "d"], 0, np.arange(2), {0}
        ).tolist()

    before = seeds()
    TPUModelRunner._modify_prev_results(runner)
    after = seeds()
    assert decode.output_token_ids == [55]  # the rollback ran
    assert int(runner.input_batch.num_tokens_no_spec[1]) == 11
    # The partial prefill seeds from its next prompt token (8 + 4 = 12); the
    # decode row keeps the device seed.
    assert before == after == [112, INVALID_TOKEN_ID]
