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
"""Unit tests for async scheduling on a DSpark PD producer."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from vllm.v1.core.sched.scheduler import Scheduler

import vllm_torchtpu.core.raiden_pd as raiden_pd
import vllm_torchtpu.runner.tpu_runner as tr
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnector,
    is_dspark_pd_producer,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer


def _make_dspark_producer_vllm_config(
    *,
    async_scheduling: bool = True,
    pp_size: int = 1,
    disable_hybrid: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            max_num_seqs=8,
            disable_hybrid_kv_cache_manager=disable_hybrid,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=7,
            use_eagle=lambda: True,
        ),
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=True,
            kv_connector="TPURaidenConnector",
            kv_connector_extra_config={"packed_staging_rows": 64},
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )


def _make_producer_runner(
    *,
    async_scheduling: bool = True,
    updated_draft_kv: bool = True,
) -> tuple[TPUModelRunner, mock.MagicMock, mock.MagicMock]:
    """Minimal TPUModelRunner stub exercising sample_tokens on a DSpark producer."""
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vllm_config = _make_dspark_producer_vllm_config(
        async_scheduling=async_scheduling
    )
    runner.scheduler_config = runner.vllm_config.scheduler_config
    runner.speculative_config = runner.vllm_config.speculative_config
    runner.parallel_config = runner.vllm_config.parallel_config
    runner.model_config = SimpleNamespace(is_multimodal_model=False, seed=0)
    runner.cache_config = SimpleNamespace(block_size=128)
    runner.device = torch.device("cpu")
    runner._sampling_generator = torch.Generator()
    runner._sampler_shard_geometry = None
    runner.is_pooling_model = False
    runner._pp_is_first = True
    runner._pp_is_last = True
    runner._mtp_prefill_only = False
    runner._is_dspark_pd_producer = True
    runner.max_num_reqs = 8
    runner.num_reqs_paddings = [8]
    runner.num_tokens_paddings = [16]
    runner._pp_wave = None
    runner._token_copy_handoff = None
    runner._dp_step_other_decode = False
    runner._pre_async_results = None
    runner._min_tokens = {}
    runner._min_tokens_batch_state = lambda: {}
    runner._stage_timing = mock.MagicMock()
    runner._stage_timing.take_samples.return_value = ([], [])
    runner.input_batch = SimpleNamespace(
        max_num_logprobs=None,
        all_greedy=True,
        num_reqs=1,
        req_ids=["req-1"],
        req_id_to_index={"req-1": 0},
        generators={},
        num_tokens_no_spec=np.array([4], dtype=np.int32),
        token_ids_cpu=np.zeros((1, 16), dtype=np.int32),
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        num_prompt_tokens=np.array([4], dtype=np.int32),
    )
    runner.requests = {
        "req-1": SimpleNamespace(
            req_id="req-1",
            num_computed_tokens=0,
            num_tokens=4,
            output_token_ids=[],
        )
    }

    drafter = DFlashProposer.__new__(DFlashProposer)
    drafter_prepare = mock.MagicMock(return_value=updated_draft_kv)
    drafter.prepare_prefill_handoff = drafter_prepare  # type: ignore[method-assign]
    runner.drafter = drafter
    runner.spec_decode_manager = SimpleNamespace(
        propose_draft_token_ids=mock.MagicMock(
            side_effect=AssertionError("DSpark PD producer must never propose drafts")
        ),
        stage_draft_token_ids_for_host=mock.MagicMock(),
    )
    runner._update_num_xla_graphs = mock.MagicMock()
    runner._update_mamba_slot_read_offsets = lambda *_a: None
    runner._greedy_sample = lambda _logits: torch.tensor(
        [42, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32
    )
    runner._update_placeholder = lambda *_a: {"req-1": 0}
    runner.maybe_overlap_kv_connector_drain = mock.MagicMock()
    runner._modify_prev_results = mock.MagicMock()
    runner.maybe_wait_for_kv_save = mock.MagicMock()
    runner.get_finished_kv_transfers = mock.MagicMock(
        return_value=(None, None, set(), None, set(), None, None)
    )
    runner._sync_replicated_drafts_across_tp = lambda drafts: drafts
    bootstrap_mock = mock.MagicMock(
        side_effect=AssertionError("DSpark PD producer must not run prefill bootstrap")
    )
    runner._assemble_async_prefill_bootstrap = bootstrap_mock
    runner.structured_decoding_manager = SimpleNamespace(
        get_chunk_inputs=lambda *_a: None
    )

    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={"req-1": 4},
        scheduled_spec_decode_tokens={},
        has_structured_output_requests=False,
        finished_req_ids=set(),
        total_num_scheduled_tokens=4,
    )
    runner.execute_model_state = ExecuteModelState(
        scheduler_output=scheduler_output,
        logits_list=[torch.zeros((8, 16), dtype=torch.float32)],
        pooler_output_list=[],
        num_reqs_list=[1],
        spec_decode_metadata_list=[None],
        mamba_state_indices_list=[None],
        kv_save_nan_check=None,
    )
    return runner, drafter_prepare, bootstrap_mock


def test_raiden_pd_scheduler_init_zeros_spec_tokens_for_dspark_producer(monkeypatch):
    """raiden_pd.patch_scheduler_init() zeros num_spec_tokens on DSpark PD
    producers so upstream Scheduler.schedule() never triggers pad_spec_decode
    on 1-token prefix-cache or Host DRAM offload hits."""
    cfg_prod = _make_dspark_producer_vllm_config(async_scheduling=True)
    assert is_dspark_pd_producer(cfg_prod) is True

    cfg_cons = _make_dspark_producer_vllm_config(async_scheduling=True)
    cfg_cons.kv_transfer_config.is_kv_producer = False
    assert is_dspark_pd_producer(cfg_cons) is False

    def _fake_sched_init(self, vllm_config, *args, **kwargs):
        self.vllm_config = vllm_config
        self.num_spec_tokens = vllm_config.speculative_config.num_speculative_tokens
        self.num_lookahead_tokens = 2
        self._spec_decode_step_blocks = 1
        self.dynamic_sd_lookup = [0, 7]
        self.finished_req_ids_dict = None

    monkeypatch.setattr(Scheduler, "__init__", _fake_sched_init)
    monkeypatch.setattr(
        Scheduler, "_tpu_raiden_pd_completion_patch", False, raising=False
    )
    monkeypatch.setattr(raiden_pd, "send_completion_enabled", lambda _cfg: False)

    raiden_pd.patch_scheduler_init()

    prod_sched = Scheduler.__new__(Scheduler)
    Scheduler.__init__(prod_sched, cfg_prod)
    assert prod_sched.num_spec_tokens == 0
    assert prod_sched.num_lookahead_tokens == 0
    assert prod_sched._spec_decode_step_blocks == 0
    assert prod_sched.dynamic_sd_lookup is None

    cons_sched = Scheduler.__new__(Scheduler)
    Scheduler.__init__(cons_sched, cfg_cons)
    assert cons_sched.num_spec_tokens == 7
    assert cons_sched.num_lookahead_tokens == 2
    assert cons_sched._spec_decode_step_blocks == 1
    assert cons_sched.dynamic_sd_lookup == [0, 7]


def test_dspark_pd_producer_execute_model_rejects_decode_and_spec_verify():
    """execute_model fails fast before any forward if a DSpark PD producer
    receives decode tokens past the prompt boundary or spec verify tokens."""
    runner, _, _ = _make_producer_runner(async_scheduling=True)
    runner.execute_model_state = None
    guard_skipper = SimpleNamespace(pending=False)
    runner._guard_eval_skipper = guard_skipper  # type: ignore[assignment]
    runner._lm_head_dump = None
    runner._update_states = mock.MagicMock()
    runner._reorder_batch_for_rpa = mock.MagicMock(
        side_effect=AssertionError("must fail before batch reorder / forward")
    )

    # Case 1: num_computed + num_tokens > num_prompt (decode token past prompt).
    runner.input_batch.num_computed_tokens_cpu = np.array([4], dtype=np.int32)
    runner.input_batch.num_prompt_tokens = np.array([4], dtype=np.int32)
    sched_decode = SimpleNamespace(
        total_num_scheduled_tokens=1,
        num_scheduled_tokens={"req-1": 1},
        scheduled_spec_decode_tokens={},
    )
    with pytest.raises(RuntimeError, match="DSpark PD producer supports prefill"):
        runner.execute_model(sched_decode)

    # Case 2: non-empty scheduled_spec_decode_tokens.
    runner.input_batch.num_computed_tokens_cpu = np.array([0], dtype=np.int32)
    sched_spec = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"req-1": 4},
        scheduled_spec_decode_tokens={"req-1": [1, 2]},
    )
    with pytest.raises(RuntimeError, match="refusing speculative verification"):
        runner.execute_model(sched_spec)


def test_flush_disjoint_async_results_overlaps_busy_steps_and_flushes_idle():
    """DSpark PD producers skip pre-forward stall on busy steps (retiring in
    sample_tokens behind the next forward) while still flushing on idle steps."""
    runner, _, _ = _make_producer_runner(async_scheduling=True)
    runner._pre_async_results = SimpleNamespace(req_id_to_index_copy={"prev-req": 0})
    runner.input_batch.req_ids = ["next-req"]
    runner.input_batch.num_reqs = 1

    # Busy step on a DSpark PD producer keeps _pre_async_results for sample_tokens.
    runner._flush_disjoint_async_results(has_forward=True)
    runner._modify_prev_results.assert_not_called()
    assert runner._pre_async_results is not None

    # Zero-token step has no sample_tokens(), so it must flush immediately.
    runner._flush_disjoint_async_results(has_forward=False)
    runner._modify_prev_results.assert_called_once()
    assert runner._pre_async_results is None

    # Non-producer async workers keep the existing disjoint-batch flush on busy steps.
    runner._is_dspark_pd_producer = False
    runner._modify_prev_results.reset_mock()
    runner._pre_async_results = SimpleNamespace(req_id_to_index_copy={"prev-req": 0})
    runner._flush_disjoint_async_results(has_forward=True)
    runner._modify_prev_results.assert_called_once()
    assert runner._pre_async_results is None


def test_dspark_pd_producer_async_sample_tokens_nonblocking_sync_and_fence(
    monkeypatch,
):
    """Under async_scheduling=True, draft KV updates enqueue via wait=False and
    re-arm copy_state's fence event once without duplicate fencing or bootstrap."""
    runner, drafter_prepare, bootstrap_mock = _make_producer_runner(
        async_scheduling=True, updated_draft_kv=True
    )
    # Enable register-ahead to verify the second spec-KV fence block is skipped.
    monkeypatch.setattr(
        tr.dist_utils, "get_stage3_register_ahead_enabled", lambda: True
    )
    assert runner._fence_spec_kv_under_token_copy is True

    sync_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        tr,
        "synchronize_tensors",
        lambda tensors=None, wait=True: sync_calls.append((tensors, bool(wait))),
    )
    fake_copy_state = mock.MagicMock()
    fake_copy_state.sampled_token_ids_cpu = torch.tensor([42], dtype=torch.int32)
    monkeypatch.setattr(
        tr.AsyncTPUCopyState,
        "from_device_chunks",
        classmethod(lambda cls, *_a, **_kw: fake_copy_state),
    )

    out = runner.sample_tokens(grammar_output=None)
    drafter_prepare.assert_called_once()
    bootstrap_mock.assert_not_called()
    assert sync_calls == [(None, False)]
    fake_copy_state.fence_pending_device_work.assert_called_once()
    assert isinstance(out, tr.AsyncTPUModelRunnerOutput)
    assert runner._pre_async_results is not None
    assert runner._pre_async_results.spec_decode_num_rejected_tokens is None
    assert runner._pre_async_results.num_draft_per_req is None


def test_dspark_pd_producer_async_sample_tokens_skips_sync_when_draft_skipped(
    monkeypatch,
):
    """When prepare_prefill_handoff() skips all zero-slot chunks (returns False),
    neither synchronize_tensors nor fence_pending_device_work is invoked even if
    register-ahead fencing is enabled."""
    runner, drafter_prepare, _ = _make_producer_runner(
        async_scheduling=True, updated_draft_kv=False
    )
    monkeypatch.setattr(
        tr.dist_utils, "get_stage3_register_ahead_enabled", lambda: True
    )
    sync_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        tr,
        "synchronize_tensors",
        lambda tensors=None, wait=True: sync_calls.append((tensors, bool(wait))),
    )
    fake_copy_state = mock.MagicMock()
    monkeypatch.setattr(
        tr.AsyncTPUCopyState,
        "from_device_chunks",
        classmethod(lambda cls, *_a, **_kw: fake_copy_state),
    )

    runner.sample_tokens(grammar_output=None)
    drafter_prepare.assert_called_once()
    assert sync_calls == []
    fake_copy_state.fence_pending_device_work.assert_not_called()


def test_dspark_pd_producer_sync_sample_tokens_blocks_when_draft_updated(monkeypatch):
    """Under sync scheduling, draft KV updates still call blocking
    synchronize_tensors()."""
    runner, drafter_prepare, _ = _make_producer_runner(
        async_scheduling=False, updated_draft_kv=True
    )
    sync_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        tr,
        "synchronize_tensors",
        lambda tensors=None, wait=True: sync_calls.append((tensors, bool(wait))),
    )
    fake_copy_state = mock.MagicMock()
    fake_copy_state.handoff = None
    fake_copy_state.sampled_token_ids_cpu = torch.tensor([42], dtype=torch.int32)
    monkeypatch.setattr(
        tr.AsyncTPUCopyState,
        "from_device_chunks",
        classmethod(lambda cls, *_a, **_kw: fake_copy_state),
    )

    runner.sample_tokens(grammar_output=None)
    drafter_prepare.assert_called_once()
    assert sync_calls == [(None, True)]
    fake_copy_state.fence_pending_device_work.assert_not_called()


def test_dspark_pd_producer_precompile_substitute_skips_spec_stride(monkeypatch):
    """DSpark PD producer never runs async verify, so substitute_placeholder_token
    precompile only warms stride-1 num_reqs buckets."""
    runner, _, _ = _make_producer_runner(async_scheduling=True)
    runner._precompile_timed = lambda name: mock.MagicMock(  # type: ignore[assignment]
        __enter__=lambda s: None, __exit__=lambda s, *a: False
    )
    seen_next_lens: list[int] = []
    monkeypatch.setattr(
        tr,
        "_substitute_placeholder_token",
        lambda inp, _ci, _pi, nxt: seen_next_lens.append(int(nxt.shape[0])) or inp,
    )
    monkeypatch.setattr(tr, "synchronize_tensors", lambda *_a, **_kw: None)

    runner._precompile_substitute_placeholder_token()
    assert seen_next_lens == [8]


def test_kv_connector_no_forward_retires_packed_sends(monkeypatch):
    """On a no-forward step, packed Stage-3 sends are retired across nested
    TPUMultiConnector trees without invoking sibling connectors' wait_for_save."""
    runner, _, _ = _make_producer_runner(async_scheduling=True)
    events: list[str] = []
    runner.maybe_setup_kv_connector = mock.MagicMock(
        side_effect=lambda *_a, **_kw: events.append("setup")
    )
    runner.get_finished_kv_transfers = mock.MagicMock(
        side_effect=lambda *_a, **_kw: (
            events.append("poll") or (None, None, set(), None, set(), None, None)
        )
    )

    tpu_conn = TPUConnector.__new__(TPUConnector)
    tpu_conn.wait_for_packed_sends = mock.MagicMock(  # type: ignore[method-assign]
        side_effect=lambda: events.append("wait_packed")
    )
    other_conn = mock.MagicMock(spec=["wait_for_save"])
    inner_multi = TPUMultiConnector.__new__(TPUMultiConnector)
    inner_multi._connectors = [tpu_conn]
    outer_multi = TPUMultiConnector.__new__(TPUMultiConnector)
    outer_multi._connectors = [inner_multi, other_conn]

    monkeypatch.setattr(tr, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(tr, "get_kv_transfer_group", lambda: outer_multi)

    runner.kv_connector_no_forward(
        SimpleNamespace(finished_req_ids=set()), runner.vllm_config
    )
    assert events == ["setup", "wait_packed", "poll"]
    other_conn.wait_for_save.assert_not_called()

    # TPUMultiConnector.wait_for_packed_sends() forwards directly as well.
    events.clear()
    outer_multi.wait_for_packed_sends()
    assert events == ["wait_packed"]
