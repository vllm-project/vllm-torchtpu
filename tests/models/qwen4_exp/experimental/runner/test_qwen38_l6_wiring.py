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
"""CPU unit tests for L6 hook wiring on Qwen38Runner and QwenAsyncTPUCopyState."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutKind,
)
from vllm_torchtpu.models.qwen4_exp.experimental import inputs as qwen_inputs_mod
from vllm_torchtpu.models.qwen4_exp.experimental.runner import async_output as qwen_ao
from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as qwen_runner_mod
from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncPreResults,
)


class _StopAfterReorder(Exception):
    """Sentinel raised once execute_model reaches _dp_coordinated_step."""


def _make_execute_runner(so):
    runner = object.__new__(Qwen38Runner)
    runner.execute_model_state = None
    runner._adaptive_verification = None
    runner._mtp_prefill_only = False
    runner._routed_experts = None
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.speculative_config = None
    runner._pre_async_results = None
    runner.most_model_len = None
    runner.num_reqs_most_model_len = None
    runner.num_reqs_max_model_len = 8
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["r0", "r1"],
        num_computed_tokens_cpu=np.array([10, 12], dtype=np.int32),
        num_prompt_tokens=np.array([5, 5], dtype=np.int32),
    )
    runner._l6_begin_step = MagicMock()
    runner._update_states = MagicMock()
    runner._reorder_batch_for_rpa = MagicMock(return_value=(2, 2))
    runner._count_input_chunks = MagicMock(return_value=(1, 2))
    runner._any_decode = MagicMock(return_value=True)
    runner._dp_local_prompt_logprob_rows = MagicMock(return_value=0)
    runner._dp_coordinated_step = MagicMock(side_effect=_StopAfterReorder())
    return runner


def _make_so():
    return SimpleNamespace(
        total_num_scheduled_tokens=2,
        scheduled_new_reqs=[],
        finished_req_ids=set(),
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=[]),
        preempted_req_ids=[],
        num_scheduled_tokens={"r0": 1, "r1": 1},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        aux_output_connector_metadata=None,
    )


def test_execute_model_wires_steady_and_aotskip_when_active(monkeypatch):
    so = _make_so()
    runner = _make_execute_runner(so)

    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", True)
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "on", lambda _r: True)
    drop_mock = MagicMock()
    reorder_mock = MagicMock(return_value=(2, 2, 1, 2))
    aot_step_mock = MagicMock()
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "drop", drop_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "reorder_and_count", reorder_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "_handles", [object()])
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "on_step", aot_step_mock)

    with pytest.raises(_StopAfterReorder):
        Qwen38Runner.execute_model.__wrapped__(runner, so)

    runner._l6_begin_step.assert_called_once_with(so)
    drop_mock.assert_not_called()
    aot_step_mock.assert_called_once_with()
    reorder_mock.assert_called_once_with(runner, so)
    runner._reorder_batch_for_rpa.assert_not_called()
    runner._count_input_chunks.assert_not_called()


def test_execute_model_drops_steady_when_lever_off(monkeypatch):
    so = _make_so()
    runner = _make_execute_runner(so)

    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", True)
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "on", lambda _r: False)
    drop_mock = MagicMock()
    reorder_mock = MagicMock()
    aot_step_mock = MagicMock()
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "drop", drop_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "reorder_and_count", reorder_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "_handles", [])
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "on_step", aot_step_mock)

    with pytest.raises(_StopAfterReorder):
        Qwen38Runner.execute_model.__wrapped__(runner, so)

    drop_mock.assert_called_once_with(runner)
    aot_step_mock.assert_not_called()
    reorder_mock.assert_not_called()
    runner._reorder_batch_for_rpa.assert_called_once_with(so)
    runner._count_input_chunks.assert_called_once_with(so)


def test_execute_model_noop_when_l6_inactive(monkeypatch):
    so = _make_so()
    runner = _make_execute_runner(so)

    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", False)
    drop_mock = MagicMock()
    reorder_mock = MagicMock()
    aot_step_mock = MagicMock()
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "drop", drop_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "reorder_and_count", reorder_mock)
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "_handles", [object()])
    monkeypatch.setattr(qwen_runner_mod._l6_aot, "on_step", aot_step_mock)

    with pytest.raises(_StopAfterReorder):
        Qwen38Runner.execute_model.__wrapped__(runner, so)

    runner._l6_begin_step.assert_not_called()
    drop_mock.assert_not_called()
    aot_step_mock.assert_not_called()
    reorder_mock.assert_not_called()
    runner._reorder_batch_for_rpa.assert_called_once_with(so)
    runner._count_input_chunks.assert_called_once_with(so)


def test_execute_model_stamps_ro_fast_seq_for_carry_lean(monkeypatch):
    """Two steady steps on Qwen38Runner.execute_model stamp `_l6_steady_ro.fast_seq`
    so VLLM_TPU_L6_CARRY_LEAN and VLLM_TPU_L6_PREP_SHORT see the same-step verdict."""
    _l6_ab = pytest.importorskip("vllm_torchtpu.core.l6_ab")
    _l6_steady = pytest.importorskip("vllm_torchtpu.runner.l6_steady")
    _l6_aot = pytest.importorskip("vllm_torchtpu.compilation.l6_aotskip")

    so = _make_so()
    runner = _make_execute_runner(so)
    seq = [10]
    monkeypatch.setattr(_l6_ab, "ACTIVE", True)
    monkeypatch.setattr(_l6_ab, "on", lambda lever: lever == "steady")
    monkeypatch.setattr(_l6_ab, "step_seq", lambda: seq[0])
    monkeypatch.setattr(_l6_ab, "note", lambda *args, **kwargs: None)
    monkeypatch.setattr(_l6_aot, "_handles", [])
    monkeypatch.setattr(_l6_steady, "_CHECK", [0])

    # Step 1: full reorder + record.
    with pytest.raises(_StopAfterReorder):
        Qwen38Runner.execute_model.__wrapped__(runner, so)
    assert runner._l6_steady_ro.fast_seq == -1

    # Step 2: unchanged batch -> ro_fast stamps fast_seq == current step_seq.
    seq[0] = 11
    with pytest.raises(_StopAfterReorder):
        Qwen38Runner.execute_model.__wrapped__(runner, so)
    assert runner._l6_steady_ro.fast_seq == 11


def _make_prepare_runner():
    runner = object.__new__(Qwen38Runner)
    runner.device = torch.device("cpu")
    runner.reorder_batch_threshold = 1
    runner.most_model_len = None
    runner.num_reqs_most_model_len = None
    runner.num_reqs_max_model_len = 4
    runner.max_num_reqs = 4
    runner.uses_mrope = False
    runner._pcp_enabled = False
    runner._mtp_enabled = False
    runner.pcp_manager = None
    runner.lora_config = None
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner._pre_async_results = None
    runner._prefill_ckpt_units = None
    runner._prefill_ckpt_offsets_cpu = None
    runner._has_mamba_state = True
    runner._unified_kv_layout = False
    runner.mamba_slot_read_offsets = torch.zeros(4, dtype=torch.int32)
    runner._mamba_ckpt_window = 1
    runner._combined_request_distribution_cpu = torch.zeros(6, dtype=torch.int32)
    runner._request_distribution_cpu = torch.zeros(3, dtype=torch.int32)
    runner._fast_token_substitution = False
    runner._decode_device_cache_key = None
    runner._cached_query_start_loc = None
    runner._cached_logits_indices = None
    runner._cached_request_distribution = None
    runner.empty_slot_mappings = {}
    runner.arange_np = np.arange(16, dtype=np.int32)
    runner.positions_cpu = torch.zeros(16, dtype=torch.int32)
    runner.positions_np = runner.positions_cpu.numpy()
    runner.input_ids_cpu = torch.zeros(16, dtype=torch.int32)
    runner.query_start_loc_cpu = torch.zeros(16, dtype=torch.int32)
    runner.query_start_loc_np = runner.query_start_loc_cpu.numpy()
    runner.seq_lens_cpu = torch.zeros(16, dtype=torch.int32)
    runner.seq_lens_np = runner.seq_lens_cpu.numpy()
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["r0", "r1"],
        num_computed_tokens_cpu=np.array([10, 12, 0, 0], dtype=np.int32),
        token_ids_cpu=np.zeros((4, 32), dtype=np.int32),
        token_ids_cpu_tensor=torch.zeros((4, 32), dtype=torch.int32),
    )
    runner._wait_input_staging_fence = MagicMock()
    runner.get_pcp_planner = MagicMock(
        return_value=SimpleNamespace(reserve_host_token_capacity=MagicMock())
    )
    runner._check_attention_schedule = MagicMock()
    layout_plan = SimpleNamespace(
        descriptor=DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
        global_num_tokens=2,
        global_padded_num_tokens=4,
        local_num_tokens=2,
        local_padded_num_tokens=4,
        token_slice=slice(0, 4),
        logits_indices_cpu=None,
        kind=SequenceLayoutKind.ALL,
    )
    runner.sequence_layout_planner = SimpleNamespace(
        prepare_real=MagicMock(return_value=layout_plan)
    )
    runner._upload_unless_unchanged = MagicMock(side_effect=lambda _k, t: t.clone())
    runner._build_mamba_state_indices = MagicMock(
        return_value=torch.zeros(4, dtype=torch.int32)
    )
    runner._build_attention_metadata = MagicMock(return_value=({"layer0": "md"}, None))
    runner._prepare_async_token_substitution_indices = MagicMock(return_value=([], []))
    runner._collect_mamba_state_seed_copies = MagicMock()
    return runner


def test_prepare_inputs_short_circuits_with_pshort(monkeypatch):
    so = _make_so()
    runner = _make_prepare_runner()
    sentinel = ("short_result",)
    pshort_mock = MagicMock(return_value=sentinel)
    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", True)
    monkeypatch.setattr(qwen_runner_mod._l6_pshort, "run", pshort_mock)
    monkeypatch.setenv("VLLM_TPU_SEED_COPIES_LATE", "1")

    out = runner._prepare_inputs(so, 0, 2, 2)

    assert out is sentinel
    pshort_mock.assert_called_once_with(
        runner, so, 0, 2, 2, 2, collect_seed_copies=False
    )
    runner._build_attention_metadata.assert_not_called()


def test_prepare_inputs_passes_steady_bounds_and_carry_reuse(monkeypatch):
    so = _make_so()
    runner = _make_prepare_runner()
    fake_l6 = SimpleNamespace(carry=None, qsl_dev=None, subst_out=None)

    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", True)
    monkeypatch.setattr(qwen_runner_mod._l6_pshort, "run", MagicMock(return_value=None))
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "on", lambda _r: True)
    monkeypatch.setattr(
        qwen_runner_mod._l6_steady,
        "seq_lens_bound",
        lambda _r, _s, _n, _ns: (np.array([11, 13]), 2),
    )
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "on", lambda: True)
    monkeypatch.setattr(
        qwen_runner_mod._decode_carry, "begin", MagicMock(return_value=fake_l6)
    )
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "end", MagicMock())
    reuse_upload_mock = MagicMock(side_effect=lambda _r, _slot, t, _tag: t.clone())
    monkeypatch.setattr(
        qwen_runner_mod._decode_carry, "reuse_upload", reuse_upload_mock
    )
    ctx_cls = qwen_runner_mod.AttentionMetadataBuilderContext
    ctx_fields = {f.name for f in dataclass_fields(ctx_cls)}
    if "steady_seq_lens_hi" not in ctx_fields:
        monkeypatch.setattr(
            qwen_runner_mod,
            "AttentionMetadataBuilderContext",
            lambda **kw: SimpleNamespace(**kw),
        )

    runner._prepare_inputs(so, 0, 2, 2)

    ctx = runner._attn_metadata_builder_ctx
    assert ctx.steady_seq_lens_hi is not None
    np.testing.assert_array_equal(ctx.steady_seq_lens_hi, np.array([11, 13]))
    assert ctx.steady_max_rejected == 2

    runner._build_mamba_state_indices.assert_called_once_with(
        0, 2, 4, reuse_slot="l6_mamba_state_indices"
    )
    reuse_upload_mock.assert_called_once()
    assert reuse_upload_mock.call_args.args[1] == "l6_comb_request_distribution"
    assert reuse_upload_mock.call_args.args[3] == "comb"


def test_prepare_inputs_steady_off_leaves_bounds_none(monkeypatch):
    so = _make_so()
    runner = _make_prepare_runner()
    pshort_mock = MagicMock(return_value=("should_not_be_called",))

    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", False)
    monkeypatch.setattr(qwen_runner_mod._l6_pshort, "run", pshort_mock)
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "on", lambda: False)

    runner._prepare_inputs(so, 0, 2, 2)

    pshort_mock.assert_not_called()
    ctx = runner._attn_metadata_builder_ctx
    assert getattr(ctx, "steady_seq_lens_hi", None) is None
    assert getattr(ctx, "steady_max_rejected", 0) == 0


def test_prepare_inputs_zeroes_padded_seq_lens_when_decode_carry_on(monkeypatch):
    """Under L6 decode carry, Qwen38Runner._prepare_inputs must zero padded
    seq_lens_np slots even when VLLM_TPU_ZERO_PADDED_SEQ_LENS is unset, so
    CarryState.seq_pad matches l6_prep_short / l6_carry_lean."""
    so = _make_so()
    runner = _make_prepare_runner()
    runner.seq_lens_np[:] = 9999
    fake_l6 = SimpleNamespace(carry=None, qsl_dev=None, subst_out=None)

    monkeypatch.delenv("VLLM_TPU_ZERO_PADDED_SEQ_LENS", raising=False)
    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", True)
    monkeypatch.setattr(qwen_runner_mod._l6_pshort, "run", MagicMock(return_value=None))
    monkeypatch.setattr(qwen_runner_mod._l6_steady, "on", lambda _r: False)
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "on", lambda: True)
    monkeypatch.setattr(
        qwen_runner_mod._decode_carry, "begin", MagicMock(return_value=fake_l6)
    )
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "end", MagicMock())
    monkeypatch.setattr(
        qwen_runner_mod._decode_carry,
        "reuse_upload",
        MagicMock(side_effect=lambda _r, _slot, t, _tag: t.clone()),
    )

    runner._prepare_inputs(so, 0, 2, 2)

    np.testing.assert_array_equal(runner.seq_lens_np[:2], np.array([11, 13]))
    assert np.all(runner.seq_lens_np[2:] == 0)

    # With decode_carry off and VLLM_TPU_ZERO_PADDED_SEQ_LENS unset, existing
    # non-zeroing behavior is unchanged.
    runner.seq_lens_np[:] = 9999
    monkeypatch.setattr(qwen_runner_mod._l6_ab, "ACTIVE", False)
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "on", lambda: False)
    runner._prepare_inputs(so, 0, 2, 2)
    np.testing.assert_array_equal(runner.seq_lens_np[:2], np.array([11, 13]))
    assert np.all(runner.seq_lens_np[2:] == 9999)


def test_modify_prev_results_and_qwen_async_output_wire_toklists(monkeypatch):
    tokens = torch.tensor([[10, 11, INVALID_TOKEN_ID], [20, INVALID_TOKEN_ID, -1]])
    has_l6_lists_field = "l6_lists" in {
        f.name for f in dataclass_fields(qwen_ao.QwenAsyncTPUCopyState)
    }
    monkeypatch.setattr(qwen_ao._l6_ab, "ACTIVE", has_l6_lists_field)
    monkeypatch.setattr(qwen_ao._l6_ab, "on", lambda lever: lever == "toklists")
    monkeypatch.setenv("VLLM_TPU_HOST_TOKEN_LISTS", "1")

    # Fake Event so from_device_chunks works on CPU without TPU runtime.
    fake_event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setattr(
        torch,
        "tpu",
        SimpleNamespace(Event=lambda: fake_event),
        raising=False,
    )
    copy_state = qwen_ao.QwenAsyncTPUCopyState.from_device_chunks([tokens], [2])
    if has_l6_lists_field:
        assert copy_state.l6_lists is True
    else:
        copy_state.l6_lists = True

    # QwenAsyncTPUModelRunnerOutput delegates to super() when l6_lists is True.
    out_obj = qwen_ao.QwenAsyncTPUModelRunnerOutput(
        model_runner_output=ModelRunnerOutput(req_ids=[], sampled_token_ids=[]),
        copy_state=copy_state,
        discard_sampled_tokens_req_indices=[],
    )
    assert out_obj.get_output().sampled_token_ids == [[10, 11], [20]]

    # Qwen38Runner._modify_prev_results uses l6_main_rows when l6_lists is True
    # and forwards per-request rejections to _decode_carry.record_rejected.
    called = []
    orig_l6_main_rows = qwen_runner_mod.l6_main_rows

    def spy_l6_main_rows(cs, n_reqs, max_gen, tok_cpu):
        called.append((cs, n_reqs, max_gen))
        if orig_l6_main_rows is not None:
            return orig_l6_main_rows(cs, n_reqs, max_gen, tok_cpu)
        return qwen_ao.valid_token_lists(tok_cpu)

    record_rej_mock = MagicMock()
    monkeypatch.setattr(qwen_runner_mod, "l6_main_rows", spy_l6_main_rows)
    monkeypatch.setattr(qwen_runner_mod._decode_carry, "on", lambda: True)
    monkeypatch.setattr(
        qwen_runner_mod._decode_carry, "record_rejected", record_rej_mock
    )

    req0 = SimpleNamespace(output_token_ids=[99, 99, 99])
    req1 = SimpleNamespace(output_token_ids=[99, 99, 99])
    runner = object.__new__(Qwen38Runner)
    runner.input_batch = SimpleNamespace(
        req_id_to_index={"r0": 0, "r1": 1},
        num_tokens_no_spec=np.array([5, 5], dtype=np.int32),
        token_ids_cpu=np.zeros((2, 16), dtype=np.int32),
    )
    pre = AsyncPreResults(
        req_ids=["r0", "r1"],
        next_tokens_tpu=tokens,
        request_seq_lens=[(0, req0, 5, "r0"), (1, req1, 5, "r1")],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"r0": 0, "r1": 1},
        copy_state=copy_state,
        num_draft_per_req={0: 2, 1: 2},
    )
    runner._pre_async_results = pre

    runner._modify_prev_results()

    assert len(called) == 1
    assert req0.output_token_ids == [10, 11]
    assert req1.output_token_ids == [20]
    assert runner.input_batch.num_tokens_no_spec.tolist() == [4, 3]
    record_rej_mock.assert_called_once_with(runner, pre, {"r0": 1, "r1": 2})


def test_adapter_adapt_carry_gates_substitution_and_fused_prep(monkeypatch):
    adapter = object.__new__(qwen_inputs_mod.Qwen4ExpAdapter)
    monkeypatch.setattr(qwen_inputs_mod.envs, "VLLM_TPU_SUBST_IN_STEP_INPUTS", True)
    monkeypatch.setattr(qwen_inputs_mod.envs, "VLLM_TPU_QWEN4_FUSED_PREP_CHECK", False)
    monkeypatch.setattr(
        qwen_inputs_mod.plan,
        "value",
        lambda k: "1" if k == "VLLM_TPU_QWEN4_FUSED_PREP" else "",
    )

    monkeypatch.setattr(qwen_inputs_mod._adapt_carry, "on", lambda: False)
    assert adapter.accepts_substitution() is True

    sentinel = {"from_adapt_carry": True}
    prepare_mock = MagicMock(return_value=sentinel)
    monkeypatch.setattr(qwen_inputs_mod._adapt_carry, "on", lambda: True)
    monkeypatch.setattr(qwen_inputs_mod._adapt_carry, "adapter_prepare", prepare_mock)
    assert adapter.accepts_substitution() is False

    snap = SimpleNamespace()
    assert adapter._prepare_inputs_fused(snap) is sentinel
    prepare_mock.assert_called_once_with(adapter, snap)
