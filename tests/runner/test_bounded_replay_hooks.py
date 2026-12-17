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
"""Spec tests for bounded-replay tracking and HostScheduleSnapshot metadata."""

import contextlib
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from runner_input_test_utils import _make_runner, _scheduler_output

from vllm_torchtpu import utils
from vllm_torchtpu.layers.core.attention_metadata import HostScheduleSnapshot
from vllm_torchtpu.runner import min_tokens
from vllm_torchtpu.runner.bounded_replay import BoundedReplayTracker
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


def _make_update_states_runner() -> TPUModelRunner:
    """Minimal TPUModelRunner shell for exercising `_update_states` directly."""
    runner = object.__new__(TPUModelRunner)
    runner.speculative_config = None
    runner._min_tokens = min_tokens.MinTokensTracker()
    runner._mamba_state_pos = {}
    runner._mamba_slot_by_req_id = {}
    runner._free_mamba_slots = []
    runner._mamba_offset_seeded = set()
    runner._pre_async_results = None
    runner.requests = {}
    runner._install_spec_token_room_guard = lambda: None
    return runner


def test_should_track_and_evict_replay_starts_in_update_states() -> None:
    runner = _make_update_states_runner()
    sched_out = SimpleNamespace(
        finished_req_ids={"finished_req"},
        preempted_req_ids={"preempted_req"},
        kv_cache_block_copies=None,
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="new_replayed",
                replay_start=16,
                prompt_token_ids=[],
                sampling_params=None,
            ),
            SimpleNamespace(
                req_id="new_plain",
                replay_start=0,
                prompt_token_ids=[],
                sampling_params=None,
            ),
            SimpleNamespace(
                req_id="resumed_req",
                replay_start=24,
                prompt_token_ids=[],
                sampling_params=None,
            ),
            SimpleNamespace(
                req_id="resumed_zero",
                replay_start=0,
                prompt_token_ids=[],
                sampling_params=None,
            ),
        ],
    )
    runner._bounded_replay = None
    with patch.object(GPUModelRunner, "_update_states", return_value=False):
        assert TPUModelRunner._update_states(runner, sched_out) is False
    assert runner._bounded_replay is None

    runner._bounded_replay = BoundedReplayTracker()
    with patch.object(GPUModelRunner, "_update_states", return_value=True):
        assert TPUModelRunner._update_states(runner, sched_out) is True
    assert runner._bounded_replay.replay_starts == {
        "new_replayed": 16,
        "resumed_req": 24,
    }

    runner._bounded_replay.replay_starts = {
        "finished_req": 16,
        "preempted_req": 20,
        "resumed_req": 8,
        "resumed_zero": 10,
        "survivor": 12,
    }
    with patch.object(GPUModelRunner, "_update_states", return_value=True):
        assert TPUModelRunner._update_states(runner, sched_out) is True
    assert runner._bounded_replay.replay_starts == {
        "survivor": 12,
        "new_replayed": 16,
        "resumed_req": 24,
    }


def test_host_schedule_model_mixin_opt_in() -> None:
    class _HostScheduleDummy(torch.nn.Module, utils.HostScheduleModel):
        pass

    class _PlainDummy(torch.nn.Module):
        pass

    assert isinstance(_HostScheduleDummy(), utils.HostScheduleModel)
    assert not isinstance(_PlainDummy(), utils.HostScheduleModel)


@pytest.mark.parametrize("needs_host_schedule", [False, True])
@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("dp_size_and_lockstep", [(1, False), (8, True)])
@pytest.mark.parametrize("profiling", [False, True])
def test_should_populate_host_schedule_across_layouts_and_dummy_modes(
    needs_host_schedule: bool,
    pcp_size: int,
    dp_size_and_lockstep: tuple[int, bool],
    profiling: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dp_size, dp_lockstep = dp_size_and_lockstep
    if pcp_size > 1:
        pcp_mod = "vllm_torchtpu.layers.core.pcp_sequence_layout"
        monkeypatch.setattr(f"{pcp_mod}._get_native_pcp_rank", lambda: 0)
        monkeypatch.setattr(f"{pcp_mod}._get_native_pcp_world_size", lambda: pcp_size)
    runner = _make_runner(
        num_computed_tokens=[4, 0],
        prompt_tokens=[8, 6],
        scheduled_tokens=[2, 6],
        token_paddings=[16],
        pcp_size=pcp_size,
        max_num_reqs=4,
    )
    runner._needs_host_schedule = needs_host_schedule
    runner.dp_size = dp_size
    runner.dp_rank = 0
    runner._dp_vocab_logits = False
    runner.parallel_config.data_parallel_size = dp_size
    runner.parallel_config.enable_expert_parallel = False
    runner.vllm_config.compilation_config.fast_moe_cold_start = False
    runner._bounded_replay.replay_starts = {"req0": 4}
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([2, 6]), 0, 0, 0)
    ctx = runner._attn_metadata_builder_ctx
    expected_prep = (
        HostScheduleSnapshot(
            query_start_loc=(0, 2, 8, 8, 8),
            seq_lens=(6, 6, 0, 0),
            prompt_lens=(8, 6, 0, 0),
            replay_starts=(4, 0, 0, 0),
        )
        if needs_host_schedule and pcp_size == 1
        else None
    )
    assert ctx.host_schedule == expected_prep

    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_forward_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors", lambda *_a, **_kw: None
    )
    runner.maybe_select_dummy_loras = lambda *_a, **_kw: contextlib.nullcontext()
    runner._record_input_staging_fence = lambda: None
    runner._dp_lockstep_enabled = lambda: dp_lockstep
    runner._dp_num_tokens_across_dp = lambda _n: None
    runner.compute_selected_logits = lambda out, _idx: out
    runner._profile_inputs = {}
    runner.vocab_size = 128
    runner._pp_topk_buffer = None
    runner._profile_input = MethodType(TPUModelRunner._profile_input, runner)
    runner.forward_model = lambda *, positions, **_kw: (
        torch.zeros((positions.shape[-1], 4), dtype=torch.float32),
        None,
    )
    TPUModelRunner._dummy_run(
        runner,
        8,
        4,
        2,
        use_max_model_len=True,
        dp_lockstep=dp_lockstep,
        profile_prefix=0 if profiling else None,
    )
    dummy_ctx = runner._attn_metadata_builder_ctx
    expected_dummy = (
        HostScheduleSnapshot.zeros(4)
        if needs_host_schedule and dp_lockstep and not profiling and pcp_size == 1
        else None
    )
    assert dummy_ctx.host_schedule == expected_dummy


def test_should_slice_prompt_and_replay_snapshots_at_nonzero_start_index() -> None:
    runner = _make_runner(
        num_computed_tokens=[2, 3, 6],
        prompt_tokens=[10, 20, 30],
        scheduled_tokens=[1, 1, 1],
        token_paddings=[16],
        pcp_size=1,
        max_num_reqs=4,
    )
    runner._needs_host_schedule = True
    runner._bounded_replay.replay_starts = {"req0": 55, "req2": 77}
    TPUModelRunner._prepare_inputs(runner, _scheduler_output([1, 1, 1]), 1, 3, 3)
    ctx = runner._attn_metadata_builder_ctx
    assert ctx.host_schedule is not None
    assert ctx.host_schedule.query_start_loc == (0, 1, 2, 2, 2)
    assert ctx.host_schedule.seq_lens == (4, 7, 0, 0)
    assert ctx.host_schedule.prompt_lens == (20, 30, 0, 0)
    assert ctx.host_schedule.replay_starts == (0, 77, 0, 0)
    assert all(
        type(v) is int
        for seq in (
            ctx.host_schedule.query_start_loc,
            ctx.host_schedule.seq_lens,
            ctx.host_schedule.prompt_lens,
            ctx.host_schedule.replay_starts,
        )
        for v in seq
    )
