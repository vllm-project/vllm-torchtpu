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
"""Unit tests for VLLM_TPU_L6_ADAPT_CARRY (runner/adapt_carry.py)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import l6_ab
from vllm_torchtpu.models.qwen4_exp.experimental import inputs as qwen_inputs
from vllm_torchtpu.runner import adapt_carry, decode_carry
from vllm_torchtpu.runner.tpu_runner_async_output import subtract_substitute_extract


def _reset_l6(monkeypatch, val: str = "", check: int = 0) -> None:
    if val:
        monkeypatch.setenv("VLLM_TPU_L6_ADAPT_CARRY", val)
    else:
        monkeypatch.delenv("VLLM_TPU_L6_ADAPT_CARRY", raising=False)
    if check:
        monkeypatch.setenv("VLLM_TPU_L6_ADAPT_CARRY_CHECK", str(check))
    else:
        monkeypatch.delenv("VLLM_TPU_L6_ADAPT_CARRY_CHECK", raising=False)
    monkeypatch.delenv("VLLM_TPU_L6_AB_PERIOD_MS", raising=False)
    monkeypatch.delenv("VLLM_TPU_L6_AB_STEPS", raising=False)
    l6_ab._resolve()
    l6_ab.begin_step()


def test_env_default_off_compile_ignored_and_l6_registered(monkeypatch):
    _reset_l6(monkeypatch, "")
    assert envs.VLLM_TPU_L6_ADAPT_CARRY == ""
    assert envs.VLLM_TPU_L6_ADAPT_CARRY_CHECK == 0
    assert "adcarry" in l6_ab.LEVERS
    assert l6_ab.LEVERS["adcarry"] == "VLLM_TPU_L6_ADAPT_CARRY"
    assert "VLLM_TPU_L6_ADAPT_CARRY" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "VLLM_TPU_L6_ADAPT_CARRY_CHECK" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert adapt_carry.flag_set() is False
    assert adapt_carry.on() is False

    _reset_l6(monkeypatch, "1")
    assert adapt_carry.flag_set() is True
    assert adapt_carry.on() is True


@pytest.mark.parametrize("kind", ["postfwd", "carry"])
@pytest.mark.parametrize("window", [True, False])
@pytest.mark.parametrize("pooled", [True, False])
def test_merged_functions_bit_exact_with_two_programs(kind, window, pooled):
    qwen_inputs = pytest.importorskip(
        "vllm_torchtpu.models.qwen4_exp.experimental.inputs"
    )
    rows, tokens, spec_window, ngram_size, eos = 4, 16, 4, 3, 999
    width = (spec_window - 1) + ngram_size - 1
    step_delta = spec_window

    # Two active requests (0, 1) with 4 tokens each; rows 2..3 padded.
    seq_lens_prev = torch.tensor([14, 22, 0, 0], dtype=torch.int32)
    positions_prev = torch.tensor(
        [10, 11, 12, 13, 18, 19, 20, 21] + [0] * 8, dtype=torch.int32
    )
    num_rejected = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    seq_idx = torch.tensor([0, 1, -1, -1], dtype=torch.int32)
    pos_idx = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1] + [-1] * 8, dtype=torch.int32)
    input_ids_prev = torch.zeros(tokens, dtype=torch.int32)
    cur_idx = torch.arange(8, dtype=torch.int32)
    pre_idx = torch.arange(8, dtype=torch.int32)
    next_tokens = torch.arange(100, 108, dtype=torch.int32)
    logits_idx = torch.arange(tokens, dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int32)

    post_args = (
        seq_lens_prev,
        positions_prev,
        num_rejected,
        seq_idx,
        pos_idx,
        input_ids_prev,
        cur_idx,
        pre_idx,
        next_tokens,
        logits_idx,
        target_idx,
    )
    starts = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
    state = torch.tensor([5, 7, 0, 0], dtype=torch.int32)
    scalars = torch.tensor([0, 2, 0, 1, -1, -1], dtype=torch.int32)
    rec_width = ngram_size - 1 + spec_window + 2
    previous = torch.zeros((rows + 1, rec_width), dtype=torch.int32)
    current = torch.zeros((rows + 1, rec_width), dtype=torch.int32)
    if window:
        store = torch.arange(rows * (width + 1), dtype=torch.int32).reshape(
            rows, width + 1
        )
        store[:, -1] = torch.tensor([10, 18, 0, 0], dtype=torch.int32)
    else:
        store = torch.arange(rows * 64, dtype=torch.int32).reshape(rows, 64)

    statics = dict(
        window=window,
        pooled=pooled,
        spec_window=spec_window,
        eos_token_id=eos,
        ngram_size=ngram_size,
    )
    tail = (starts, state, store, scalars, previous, current)
    if kind == "carry":
        merged = adapt_carry.merged_carry(step_delta, *post_args, *tail, **statics)
        ref_post = decode_carry.carry_subtract_substitute_extract(
            step_delta, *post_args
        )
    else:
        merged = adapt_carry.merged_postfwd(*post_args, *tail, **statics)
        ref_post = subtract_substitute_extract(*post_args)

    ref_ad = qwen_inputs.fused_step_inputs(
        starts,
        ref_post[0],
        state,
        store,
        scalars,
        previous,
        current,
        ref_post[2],
        **statics,
        functional=True,
    )
    expected = tuple(ref_post) + tuple(ref_ad)
    assert len(merged) == len(expected) == 9
    for a, b in zip(merged, expected, strict=True):
        assert torch.equal(a, b)


def test_rows_and_window_reusable_guards():
    prev_dict = {"r0": 0, "r1": 1}
    rec = (10, ("r0", "r1"), prev_dict)
    assert adapt_carry.rows_reusable(rec, ("r0", "r1"), prev_dict, 0, True) is True
    assert adapt_carry.rows_reusable(rec, ("r1", "r0"), prev_dict, 0, True) is False
    assert (
        adapt_carry.rows_reusable(rec, ("r0", "r1"), dict(prev_dict), 0, True) is False
    )
    assert adapt_carry.rows_reusable(rec, ("r0", "r1"), prev_dict, 1, True) is False
    assert adapt_carry.rows_reusable(rec, ("r0", "r1"), prev_dict, 0, False) is False

    win = ((4, 6), 2, torch.zeros((4, 6), dtype=torch.int32))
    ctx_ok = np.array([10, 12], dtype=np.int32)
    nsched_ok = np.array([4, 4], dtype=np.int32)
    assert adapt_carry.window_reusable(win, 4, 5, 2, ctx_ok, nsched_ok, 4, True, True)
    # Refused when not carried, rows not ok, ctx < width, nsched < spec_window,
    # or win grew.
    assert not adapt_carry.window_reusable(
        win, 4, 5, 2, ctx_ok, nsched_ok, 4, False, True
    )
    assert not adapt_carry.window_reusable(
        win, 4, 5, 2, ctx_ok, nsched_ok, 4, True, False
    )
    assert not adapt_carry.window_reusable(
        win, 4, 5, 2, np.array([4, 12]), nsched_ok, 4, True, True
    )
    assert not adapt_carry.window_reusable(
        win, 4, 5, 2, ctx_ok, np.array([2, 4]), 4, True, True
    )
    assert not adapt_carry.window_reusable(
        ((4, 6), 3, win[2]), 4, 5, 2, ctx_ok, nsched_ok, 4, True, True
    )


def test_end_to_end_run_merged_and_adapter_prepare_cpu(monkeypatch):
    pytest.importorskip("vllm_torchtpu.models.qwen4_exp.experimental.inputs")
    _reset_l6(monkeypatch, "1")
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen_plan

    monkeypatch.setattr(
        qwen_plan,
        "value",
        lambda k: {
            "VLLM_TPU_QWEN4_FUSED_PREP": True,
            "VLLM_TPU_QWEN4_NGRAM_WINDOW": "1",
            "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL": True,
        }[k],
    )
    monkeypatch.setattr(adapt_carry, "program_carry", adapt_carry.merged_carry)
    monkeypatch.setattr(adapt_carry, "program_postfwd", adapt_carry.merged_postfwd)

    rows, tokens, spec_window, ngram_size, eos = 4, 16, 4, 3, 999
    rec_width = ngram_size - 1 + spec_window + 2

    class FakeAdapter:
        pooled = True
        spec_window = 4
        config = types.SimpleNamespace(eos_token_id=eos, ngram_size=ngram_size)
        token_store = None

        def __init__(self, runner):
            self.runner = runner
            self._previous_rows = {}
            self._current_rows = {}
            self._recent = [
                torch.zeros((rows + 1, rec_width), dtype=torch.int32),
                torch.zeros((rows + 1, rec_width), dtype=torch.int32),
            ]
            self._window_prev = None

        def _recent_buffers(self, device):
            return self._recent[0], self._recent[1]

        def _host_upload(self, arr):
            return torch.from_numpy(arr.copy())

        def _scalars_upload(self, arr):
            return torch.from_numpy(arr.copy())

        def _block_tables(self, snapshot, r):
            return [torch.zeros((r, 2), dtype=torch.int32)] * 2

    token_ids_cpu = torch.arange(rows * 64, dtype=torch.int32).reshape(rows, 64)
    runner = types.SimpleNamespace(
        warmup_done=True,
        device=torch.device("cpu"),
        supports_mm_inputs=False,
        uses_mrope=False,
        _pcp_enabled=False,
        input_batch=types.SimpleNamespace(
            req_ids=["r0", "r1"],
            num_reqs=2,
            token_ids_cpu_tensor=token_ids_cpu,
            num_computed_tokens_cpu=np.array([14, 22, 0, 0], dtype=np.int32),
        ),
        _adc_warm_keys=set(),
    )
    adapter = FakeAdapter(runner)
    runner.model_adapter = adapter

    starts = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
    post_args = (
        torch.tensor([14, 22, 0, 0], dtype=torch.int32),
        torch.tensor([10, 11, 12, 13, 18, 19, 20, 21] + [0] * 8, dtype=torch.int32),
        torch.tensor([1, 2, 0, 0], dtype=torch.int32),
        torch.tensor([0, 1, -1, -1], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0, 1, 1, 1, 1] + [-1] * 8, dtype=torch.int32),
        torch.zeros(tokens, dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.arange(100, 108, dtype=torch.int32),
        torch.arange(tokens, dtype=torch.int32),
        torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int32),
    )
    caller_key = (spec_window,) + tuple((tuple(a.shape), a.dtype) for a in post_args)
    runner._adc_warm_keys.add(adapt_carry.warm_key(caller_key, True))

    l6_ab.begin_step()
    nsched = np.array([4, 4], dtype=np.int32)
    adc = adapt_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        query_start_loc=starts,
        state_indices=None,
    )
    assert adc is not None
    post_out = adapt_carry.run_merged(
        runner, adc, "carry", post_args, caller_key, spec_window
    )
    assert post_out is not None and len(post_out) == 4
    assert "_adc_parked" in adapter.__dict__

    runner._attn_metadata_builder_ctx = types.SimpleNamespace(
        query_start_loc=starts, seq_lens=post_out[0], mamba_state_indices=None
    )
    from vllm_torchtpu.runner.model_adapters import ModelInputSnapshot

    snapshot = ModelInputSnapshot(
        token_store=None,
        row_start=0,
        num_requests=2,
        num_tokens_padded=tokens,
        attention_metadata={},
        input_ids=post_out[2],
    )
    kwargs = adapt_carry.adapter_prepare(adapter, snapshot)
    assert kwargs is not None
    assert "ngram_context" in kwargs and "context_lens" in kwargs
    assert "_adc_parked" not in adapter.__dict__

    # Step 2 (steady): swap adapter dicts as begin_step() does; expect rows + win reuse!
    adapter._previous_rows, adapter._current_rows = adapter._current_rows, {}
    adapter._recent.reverse()
    l6_ab.begin_step()
    adc2 = adapt_carry.begin(
        runner,
        start_index=0,
        num_reqs=2,
        nsched=nsched,
        query_start_loc=starts,
        state_indices=None,
    )
    assert adc2 is not None
    post_out2 = adapt_carry.run_merged(
        runner, adc2, "carry", post_args, caller_key, spec_window
    )
    assert post_out2 is not None
    parked = adapter._adc_parked
    assert parked.staged.rows_ok is True
    assert parked.staged.win_reused is True

    # discard() clears parked output cleanly.
    adapt_carry.discard(runner)
    assert "_adc_parked" not in adapter.__dict__
