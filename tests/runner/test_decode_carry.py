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
"""The decode carry (runner/decode_carry.py): it runs by rule, the carried
program reproduces the upload path exactly, the host-side check refuses every
step where it would not, and _prepare_inputs wires it in.
"""

import contextlib
import types
from unittest import mock

import numpy as np
import pytest
import torch

from tests.runner.test_async_spec_warmups import (  # noqa: F401 (fresh_dynamo)
    _count_compiles,
    _inside_execute_model,
    fresh_dynamo,
)
from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind
from vllm_torchtpu.runner import decode_carry as dc
from vllm_torchtpu.runner.tpu_runner import (
    _padded_substitution_indices,
    _substitute_placeholder_token_impl,
)
from vllm_torchtpu.runner.tpu_runner_async_output import (
    carry_subtract_and_substitute_draft_token_ids,
    extract_draft_token_ids,
    subtract_and_substitute_draft_token_ids,
    subtract_num_rejected_tokens,
)

K = 3
D = K + 1


def _engine(*, max_num_seqs=1, async_scheduling=True, section=None):
    """A scheduler config and an engine config whose ``tpu_draft_path`` section
    is `section` (the decode carry on unless given)."""
    ns = types.SimpleNamespace
    scheduler_config = ns(max_num_seqs=max_num_seqs, async_scheduling=async_scheduling)
    if section is None:
        section = {"decode_carry": True}
    return scheduler_config, ns(additional_config={"tpu_draft_path": section})


def test_the_rule_holds_for_a_batch1_async_engine_with_the_option():
    assert dc.rule_holds(*_engine()) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"section": {}},
        {"section": {"decode_carry": False}},
        {"max_num_seqs": 2},
        {"async_scheduling": False},
    ],
)
def test_the_rule_is_off_outside_it(kwargs):
    assert dc.rule_holds(*_engine(**kwargs)) is False


def test_the_rule_is_off_without_an_additional_config():
    scheduler_config, _ = _engine()
    vllm_config = types.SimpleNamespace(additional_config=None)
    assert dc.rule_holds(scheduler_config, vllm_config) is False


def test_off_never_carries_records_or_tags():
    """A runner whose rule does not hold (decided in __init__) never checks,
    records or tags."""
    r = types.SimpleNamespace(_decode_carry_enabled=False, _pre_async_results=None)
    kw = dict(
        start_index=0,
        num_reqs=1,
        num_scheduled_tokens_per_req_list=[4],
        total_num_scheduled_tokens=4,
        padded_total_num_scheduled_tokens=4,
        target_num_reqs=4,
    )
    assert dc.check(r, layout_plan=None, **kw) is None
    assert dc.record(r, sub_pairs=((0, 4),), seq_lens=torch.zeros(4), **kw) is False
    res = types.SimpleNamespace(decode_carry_seq=None)
    dc.tag_results(r, res)
    assert res.decode_carry_seq is None


def _mrope_buffer(cpu):
    """The host side of a CpuGpuBuffer built with_numpy, as _make_buffer
    builds the runner's mrope positions: ``.np`` shares ``.cpu``'s memory."""
    return types.SimpleNamespace(cpu=cpu, np=cpu.numpy())


def test_carry_fast_positions_match():
    """The mrope positions read through the buffer's numpy view are the torch
    slice's values as int64, follow in-place updates of the CPU tensor and
    follow a replaced buffer (the context-parallel layout grows it by
    building a new one)."""
    buf = torch.arange(3 * 16, dtype=torch.int32).reshape(3, 16)
    runner = types.SimpleNamespace(uses_mrope=True, mrope_positions=_mrope_buffer(buf))
    ref = np.asarray(buf[:, :5].numpy(), dtype=np.int64)
    fast = dc._host_positions(runner, 5)
    assert fast.dtype == ref.dtype == np.int64 and np.array_equal(fast, ref)
    buf[1, 2] = 999  # the numpy view sees in-place updates
    assert dc._host_positions(runner, 5)[1, 2] == 999
    runner.mrope_positions = _mrope_buffer(torch.zeros(3, 32, dtype=torch.int32))
    assert dc._host_positions(runner, 5).sum() == 0


def test_the_runners_mrope_buffer_has_a_numpy_view_of_its_cpu_tensor():
    """_host_positions reads ``mrope_positions.np``: the buffer the runner's
    _make_buffer builds (the M-RoPE override in __init__ and the
    context-parallel layout's growth) has one, sharing the CPU tensor."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    owner = types.SimpleNamespace(device=torch.device("cpu"))
    buf = TPUModelRunner._make_buffer(owner, 3, 9, dtype=torch.int32)
    buf.cpu[2, 7] = 5
    assert buf.np.shape == (3, 9) and buf.np[2, 7] == 5
    assert np.shares_memory(buf.np, buf.cpu.numpy())


def _indices(num_reqs, target, padded_total):
    seq_idx = np.full(target, -1, dtype=np.int32)
    seq_idx[:num_reqs] = np.arange(num_reqs)
    pos_idx = np.full(padded_total, -1, dtype=np.int32)
    pos_idx[: num_reqs * D] = np.repeat(np.arange(num_reqs), D)
    cur = np.arange(num_reqs * D, dtype=np.int32)
    src = np.arange(num_reqs * D, dtype=np.int32)  # prev index i -> span [i*D, i*D+D)
    subst = _padded_substitution_indices(padded_total, cur, src)
    return torch.from_numpy(seq_idx), torch.from_numpy(pos_idx), torch.from_numpy(subst)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "num_reqs,target,padded_total,mrope",
    [
        (1, 4, 4, False),
        (2, 4, 8, True),
        (3, 4, 16, True),
        (3, 8, 16, False),
    ],
)
def test_carry_matches_upload_path_over_many_steps(
    num_reqs, target, padded_total, mrope, compiled
):
    """`compiled` traces the carry program in one graph, as the runner's
    dynamic=False program is, with step_delta a Python int baked in."""
    carry = (
        torch.compile(
            carry_subtract_and_substitute_draft_token_ids,
            backend="eager",
            fullgraph=True,
            dynamic=False,
        )
        if compiled
        else carry_subtract_and_substitute_draft_token_ids
    )
    rng = np.random.default_rng(num_reqs * 100 + padded_total)
    total = num_reqs * D
    seq_idx, pos_idx, subst = _indices(num_reqs, target, padded_total)
    stale = np.array(
        [0] * num_reqs + list(rng.integers(5, 50, target - num_reqs)), dtype=np.int32
    )
    logits_idx = torch.arange(padded_total, dtype=torch.int32)
    target_logits_idx = torch.tensor(
        [0, 1, 2] * max(1, padded_total // 3), dtype=torch.int32
    )[: padded_total - 1]

    def host_arrays(S):
        seq = stale.copy()
        seq[:num_reqs] = S
        nc = S - D
        pos = np.zeros(padded_total, dtype=np.int32)
        pos[:total] = np.repeat(nc, D) + np.tile(np.arange(D), num_reqs)
        p = torch.from_numpy(pos)
        return torch.from_numpy(seq), (p.unsqueeze(0).repeat(3, 1) if mrope else p)

    S = rng.integers(1000, 90000, num_reqs).astype(np.int32)
    r_prev = rng.integers(0, D, num_reqs).astype(np.int32)
    # step 0: the upload path, as the runner runs it today
    seq_h, pos_h = host_arrays(S)
    ids0 = torch.zeros(padded_total, dtype=torch.int32)
    nt = torch.from_numpy(rng.integers(1, 1000, num_reqs * D).astype(np.int32))
    prev = subtract_and_substitute_draft_token_ids(
        seq_h,
        pos_h,
        torch.from_numpy(r_prev),
        seq_idx,
        pos_idx,
        ids0,
        subst,
        nt,
        logits_idx,
        target_logits_idx,
    )
    for step in range(30):
        r_now = rng.integers(0, D, num_reqs).astype(np.int32)
        S = (
            S + D - r_prev
        )  # the scheduler's optimistic advance, corrected by last step's rejections
        seq_h, pos_h = host_arrays(S)
        nt = torch.from_numpy(rng.integers(1, 1000, num_reqs * D).astype(np.int32))
        ref = subtract_and_substitute_draft_token_ids(
            seq_h,
            pos_h,
            torch.from_numpy(r_now),
            seq_idx,
            pos_idx,
            torch.zeros(padded_total, dtype=torch.int32),
            subst,
            nt,
            logits_idx,
            target_logits_idx,
        )
        # The unfused path every step without the carry takes: subtract in
        # _prepare_inputs, then substitute and extract in execute_model.
        un_seq, un_pos = subtract_num_rejected_tokens(
            seq_h, pos_h, torch.from_numpy(r_now), seq_idx, pos_idx
        )
        un_ids = _substitute_placeholder_token_impl(
            torch.zeros(padded_total, dtype=torch.int32), subst, nt
        )
        unfused = (
            un_seq,
            un_pos,
            un_ids,
            extract_draft_token_ids(un_ids, logits_idx, target_logits_idx),
        )
        for a, b in zip(unfused, ref):
            assert torch.equal(a, b), (step, a, b)
        got = carry(
            prev[0],
            prev[1],
            D,
            torch.from_numpy(r_now),
            seq_idx,
            pos_idx,
            prev[2],
            subst,
            nt,
            logits_idx,
            target_logits_idx,
        )
        for a, b in zip(got, ref):
            assert torch.equal(a, b), (step, a, b)
        prev = got
        r_prev = r_now


class _Pre:
    def __init__(self, req_ids):
        self.spec_decode_num_rejected_tokens = torch.zeros(4, dtype=torch.int32)
        self.req_id_to_index_copy = {r: i for i, r in enumerate(req_ids)}
        self.next_tokens_tpu = torch.zeros(16, dtype=torch.int32)
        self.decode_carry_seq = None


def _runner(req_ids, target=4):
    r = types.SimpleNamespace()
    r._decode_carry_enabled = True
    r._decode_carry_state = None
    r._decode_carry_rej = None
    r.input_batch = types.SimpleNamespace(req_ids=list(req_ids), num_reqs=len(req_ids))
    r.seq_lens_np = np.zeros(16, dtype=np.int32)
    r.seq_lens_np[len(req_ids) : target] = 77  # stale padding
    r.positions_np = np.zeros(64, dtype=np.int32)
    r.uses_mrope = False
    r._pcp_enabled = False
    r._last_sequence_layout_plan = types.SimpleNamespace(kind=SequenceLayoutKind.ALL)
    r.speculative_config = types.SimpleNamespace(num_speculative_tokens=K)
    r.position_ids = torch.zeros(len(req_ids) * D, dtype=torch.int32)
    r.input_ids = torch.zeros(len(req_ids) * D, dtype=torch.int32)
    return r


def _set_host(r, S):
    n = len(S)
    r.seq_lens_np[:n] = S
    r.positions_np[: n * D] = np.repeat(np.asarray(S) - D, D) + np.tile(np.arange(D), n)


def _steady(req_ids=("a", "b"), r_prev=(1, 0), advance=None):
    """Runner after a recorded step N, with step N+1's host arrays set; returns
    (runner, kwargs)."""
    n = len(req_ids)
    r = _runner(req_ids)
    S = np.array([5000, 7000][:n], dtype=np.int32)
    _set_host(r, S)
    pre_n = _Pre(req_ids)
    dc.tag_results(r, pre_n)
    r._pre_async_results = pre_n
    kw = dict(
        start_index=0,
        num_reqs=n,
        num_scheduled_tokens_per_req_list=[D] * n,
        total_num_scheduled_tokens=n * D,
        padded_total_num_scheduled_tokens=n * D,
        target_num_reqs=4,
    )
    assert dc.record(
        r, sub_pairs=tuple((i, D) for i in range(n)), seq_lens=torch.zeros(4), **kw
    )
    # sample_tokens(N): _modify_prev_results reads back step N-1's rejections
    # (the ones subtracted at N)
    dc.record_rejected(r, pre_n, dict(zip(req_ids, r_prev)))
    pre_n1 = _Pre(req_ids)
    dc.tag_results(r, pre_n1)
    r._pre_async_results = pre_n1
    adv = advance if advance is not None else [D - x for x in r_prev]
    _set_host(r, S + np.array(adv, dtype=np.int32))
    kw["layout_plan"] = types.SimpleNamespace(kind=SequenceLayoutKind.ALL)
    return r, kw


def test_check_accepts_the_steady_state():
    r, kw = _steady()
    st = dc.check(r, **kw)
    assert st is not None and st.step_delta == D


def test_check_refuses_when_the_scheduler_advanced_differently():
    # a ignores its rejected draft (e.g. capped near max_model_len)
    r, kw = _steady(advance=[D, D])
    assert dc.check(r, **kw) is None


def test_check_refuses_stale_rejections():
    r, kw = _steady()
    r._decode_carry_rej = (r._decode_carry_rej[0] + 99, r._decode_carry_rej[1])
    assert dc.check(r, **kw) is None


def test_check_refuses_changed_padding_slot():
    r, kw = _steady()
    r.seq_lens_np[3] = 78
    assert dc.check(r, **kw) is None


def test_check_refuses_changed_batch():
    r, kw = _steady()
    r.input_batch.req_ids = ["a", "c"]
    assert dc.check(r, **kw) is None
    r, kw = _steady()
    kw["num_scheduled_tokens_per_req_list"] = [D, 1]
    assert dc.check(r, **kw) is None


def test_check_refuses_a_position_jump():
    r, kw = _steady()
    r.positions_np[2] += 1
    assert dc.check(r, **kw) is None


def test_check_refuses_unmapped_request():
    r, kw = _steady()
    del r._pre_async_results.req_id_to_index_copy["b"]
    assert dc.check(r, **kw) is None


def test_disabled_never_carries_the_steady_state():
    # Off (any engine outside the rule) refuses even a step it would carry.
    r, kw = _steady()
    r._decode_carry_enabled = False
    assert dc.check(r, **kw) is None
    kw.pop("layout_plan")
    assert (
        dc.record(r, sub_pairs=((0, D), (1, D)), seq_lens=torch.zeros(4), **kw) is False
    )


# The runner wiring: _prepare_inputs with the carry on, against the same steps
# with it off.


class _TpuTyped(torch.Tensor):
    """A CPU tensor whose ``device`` reads as a TPU device, so _prepare_inputs
    takes the steps the carry runs on (a subtraction on TPU)."""

    @property
    def device(self):
        return types.SimpleNamespace(type="tpu")


_SUBTRACT_PROGRAMS = (
    "compiled_carry_subtract_and_substitute_draft_token_ids",
    "compiled_subtract_num_rejected_tokens",
    "compiled_subtract_rejected_packed",
)


@pytest.fixture
def subtract_programs(monkeypatch):
    """The runner's subtraction programs, recorded (they run their eager bodies
    off TPU), the placeholder substitution as its eager body, and TPU events
    as stand-ins; yields the names of the programs called, in order."""
    from runner_input_test_utils import _fake_tpu_events

    import vllm_torchtpu.runner.tpu_runner as tpu_runner

    _fake_tpu_events(monkeypatch)
    monkeypatch.setattr(
        tpu_runner, "_substitute_placeholder_token", _substitute_placeholder_token_impl
    )
    called: list[str] = []
    for name in _SUBTRACT_PROGRAMS:
        program = getattr(tpu_runner, name)

        def run(*args, _program=program, _name=name):
            called.append(_name)
            return _program(*args)

        monkeypatch.setattr(tpu_runner, name, run)
    return called


def _mrope_fill(runner):
    """M-RoPE positions as a text request has them, three distinct rows: each
    token's position, + 1000 and + 2000 (the stub's default fill is by
    column, which no real step has)."""

    def fill(scheduler_output):
        cpu = runner.mrope_positions.cpu
        pos = runner.input_batch.num_computed_tokens_cpu[0] + np.arange(
            scheduler_output.num_scheduled_tokens["req0"]
        )
        n = len(pos)
        for row in range(3):
            cpu[row, :n] = torch.from_numpy(pos + 1000 * row)

    return fill


def _prepare_runner(carry_on, token_paddings, uses_mrope=False, room=0):
    """A batch-1 async MTP decode runner (K=3) on the _prepare_inputs stand-in
    of the runner tests, its sequence lengths staged on 'TPU' and its host
    input ids still holding an earlier step's. `room` sizes the stand-in's
    token and block tables for that many more tokens."""
    from runner_input_test_utils import _make_runner

    from vllm_torchtpu.bounded_cache import BoundedCache
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpeculativeDecodingManager,
    )
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = _make_runner(
        num_computed_tokens=[20],
        prompt_tokens=[20],
        scheduled_tokens=[D + room],
        token_paddings=list(token_paddings),
        pcp_size=1,
        uses_mrope=uses_mrope,
    )
    if uses_mrope:
        runner._calc_mrope_positions = _mrope_fill(runner)
    runner.input_ids_cpu += 1000 + torch.arange(
        len(runner.input_ids_cpu), dtype=torch.int32
    )
    # The request's 20 committed tokens and step 0's 1 + K placeholders.
    runner.input_batch.num_tokens_no_spec = np.array([20 + D], dtype=np.int32)
    runner.scheduler_config.async_scheduling = True
    runner.speculative_config = types.SimpleNamespace(num_speculative_tokens=K)
    runner.spec_decode_manager = SpeculativeDecodingManager(runner)
    runner._decode_carry_enabled = carry_on
    runner._decode_carry_state = None
    runner._decode_carry_rej = None
    runner._fused_async_subst_done = False
    runner._prepare_async_token_substitution_indices = types.MethodType(
        TPUModelRunner._prepare_async_token_substitution_indices, runner
    )
    runner._async_subst_prep_cache = BoundedCache(16)
    runner._last_sequence_layout_plan = None
    # The Qwen3.5 MTP default: substitution indices cached on the device.
    runner._fast_token_substitution = True
    runner._async_subst_dev_cache = BoundedCache(16)
    runner._cached_subst_key = None
    runner._cached_substitution_indices = None
    runner.seq_lens_cpu = runner.seq_lens_cpu.as_subclass(_TpuTyped)
    return runner


def _results(runner, req_state, rejected, step, n_sched=D, mapped=True):
    """The previous step's async results for the one request: `rejected` of its
    n_sched - 1 drafts rejected, so its copied-back row holds n_sched - rejected
    sampled tokens, and its next tokens distinct per step. Unmapped: the
    results map another request only."""
    from runner_output_test_utils import _host_copy_state

    from vllm_torchtpu.runner.tpu_runner_async_output import (
        INVALID_TOKEN_ID,
        AsyncPreResults,
    )

    bound = runner.max_num_reqs * D
    row = [500 + 10 * step + j for j in range(n_sched - rejected)]
    row += [INVALID_TOKEN_ID] * (D - len(row))
    pre = AsyncPreResults(
        req_ids=["req0"],
        next_tokens_tpu=torch.arange(bound, dtype=torch.int32) + 100 * step,
        request_seq_lens=[(0, req_state, 0, "req0")],
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy={"req0": 0} if mapped else {"gone": 0},
        copy_state=_host_copy_state([torch.tensor([row], dtype=torch.int32)], [1]),
        spec_decode_num_rejected_tokens=torch.tensor(
            [rejected] + [0] * (runner.max_num_reqs - 1), dtype=torch.int32
        ),
        num_draft_per_req={0: n_sched - 1},
    )
    dc.tag_results(runner, pre)
    return pre


def _execute_model_inputs(runner, out):
    """The step's input ids and drafts as execute_model finishes them after
    _prepare_inputs (its async substitution block, line for line): a carried
    step's program already substituted and extracted; any other step
    substitutes now and re-sources the drafts from the device. The tests
    `test_execute_model_*_step` below run the real execute_model on both
    branches."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        compiled_extract_draft_token_ids,
    )

    cur, src, md = out[5], out[6], out[7]
    if runner._fused_async_subst_done:
        runner._fused_async_subst_done = False
        before = None
        input_ids = runner.input_ids
    else:
        before = None if md is None else md.draft_token_ids
        input_ids = TPUModelRunner._apply_async_token_substitution(
            runner,
            runner.input_ids,
            cur,
            src,
            spec_decode_metadata=md if len(cur) > 0 else None,
        )
    if md is not None and len(cur) > 0 and md.draft_token_ids is before:
        md.draft_token_ids = compiled_extract_draft_token_ids(
            input_ids, md.final_logits_indices, md.target_logits_indices
        )
    return input_ids, None if md is None else md.draft_token_ids


def _step(runner, called, scheduler_output):
    """One step through _prepare_inputs and execute_model's substitution:
    (seq_lens, positions, input_ids, drafts) as lists, and the subtraction
    programs it called, then _SUBSTITUTED if _prepare_inputs left execute_model
    nothing to substitute."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    del called[:]
    out = TPUModelRunner._prepare_inputs(runner, scheduler_output, 0, 0)
    if runner._fused_async_subst_done:
        called.append(_SUBSTITUTED)
    input_ids, drafts = _execute_model_inputs(runner, out)
    values = (
        out[0]["layer.0"].seq_lens.tolist(),
        runner.position_ids.tolist(),
        input_ids.tolist(),
        None if drafts is None else drafts.tolist(),
    )
    return values, list(called)


def _decode_steps(
    called,
    *,
    carry_on,
    verify_drafts_at_last_step=True,
    token_paddings=(4, 8, 16),
    uses_mrope=False,
):
    """Two steady async-spec decode steps through _prepare_inputs, as the
    runner runs them: step N consumes step N-1's results (2 drafts rejected),
    TPUModelRunner._modify_prev_results reads that count back from the copied
    tokens, and step N+1 consumes step N's results (1 rejected), the host
    having advanced by 1 + K - 2. Returns the runner, each step's (seq_lens,
    position_ids, input_ids, draft_token_ids), the subtraction programs called
    per step, and per readback the number of the results read back and the
    runner's recorded rejected counts."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = _prepare_runner(carry_on, token_paddings, uses_mrope)
    req_state = types.SimpleNamespace(output_token_ids=[0] * D)
    outs, calls, recorded = [], [], []
    pre_prev = _results(runner, req_state, rejected=2, step=0)
    for step, verify in ((1, True), (2, verify_drafts_at_last_step)):
        runner._pre_async_results = pre_prev
        scheduler_output = types.SimpleNamespace(
            total_num_scheduled_tokens=D,
            num_scheduled_tokens={"req0": D},
            scheduled_spec_decode_tokens={"req0": [1, 2, 3]} if verify else {},
        )
        values, step_calls = _step(runner, called, scheduler_output)
        outs.append(values)
        calls.append(step_calls)
        # sample_tokens: roll back the previous step's placeholders (with the
        # carry on, recording its rejected count), then add this step's.
        TPUModelRunner._modify_prev_results(runner)
        recorded.append((pre_prev.decode_carry_seq, runner._decode_carry_rej))
        runner.input_batch.num_tokens_no_spec[0] += D
        req_state.output_token_ids += [0] * D
        rejected = int(pre_prev.spec_decode_num_rejected_tokens[0])
        pre_prev = _results(runner, req_state, rejected=1, step=step)
        runner.input_batch.num_computed_tokens_cpu[0] += D - rejected
    return runner, outs, calls, recorded


_UNFUSED = "compiled_subtract_num_rejected_tokens"
_CARRY = "compiled_carry_subtract_and_substitute_draft_token_ids"
_SUBSTITUTED = "substituted in _prepare_inputs"


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_prepare_inputs_carries_a_steady_step_like_the_upload_path(
    subtract_programs, uses_mrope
):
    """With the carry on, _modify_prev_results records each step's rejected
    count under that step's number; the first step takes the unfused path of
    an engine without the carry and keeps its corrected tensors; the second
    steady step feeds them to the carry program instead of uploading, and its
    sequence lengths, positions (every M-RoPE row), input ids and drafts equal
    the upload path's."""
    upload, upload_outs, upload_calls, upload_rec = _decode_steps(
        subtract_programs, carry_on=False, uses_mrope=uses_mrope
    )
    carried, carried_outs, carried_calls, carried_rec = _decode_steps(
        subtract_programs, carry_on=True, uses_mrope=uses_mrope
    )
    assert [rej for _, rej in upload_rec] == [None, None]
    (seq1, rej1), (seq2, rej2) = carried_rec
    assert rej1 == (seq1, {"req0": 2}) and rej2 == (seq2, {"req0": 1})
    assert upload_calls == [[_UNFUSED]] * 2
    assert carried_calls == [[_UNFUSED], [_CARRY, _SUBSTITUTED]]
    assert carried_outs == upload_outs
    # 20 computed + 4 scheduled - 2 rejected, then + 4 - 1.
    assert upload_outs[0][0][0] == 22 and upload_outs[1][0][0] == 25
    if uses_mrope:
        # Host positions 22..25 (20 + 4 - 2 computed) less the 1 rejected, in
        # all three rows.
        assert upload_outs[1][1] == [
            [21 + 1000 * row + j for j in range(D)] for row in range(3)
        ]
    assert carried._decode_carry_state is not None
    assert upload._decode_carry_state is None


def test_prepare_inputs_reuploads_when_the_draft_step_is_not_taken(
    subtract_programs,
):
    """A carried step that verifies no drafts uploads its inputs after all,
    subtracts with the unfused program, matches the upload path and clears
    the carried state; execute_model then substitutes as without the carry."""
    _, upload_outs, _, _ = _decode_steps(
        subtract_programs, carry_on=False, verify_drafts_at_last_step=False
    )
    carried, carried_outs, carried_calls, _ = _decode_steps(
        subtract_programs, carry_on=True, verify_drafts_at_last_step=False
    )
    assert carried_calls[1] == [_UNFUSED]
    assert carried_outs == upload_outs
    assert carried._decode_carry_state is None
    assert carried._fused_async_subst_done is False


def test_a_padded_carried_step_substitutes_every_real_slot_over_zero_padding(
    subtract_programs,
):
    """What makes a carried step equal the upload path, where the step pads
    (4 tokens in an 8-token bucket) and the host buffer holds an earlier
    step's ids: every real slot takes its id from the previous step's device
    tokens (source index above -1, padding sources -1), and the input-id
    padding is zero on the host and in the carried tensor."""
    _, upload_outs, _, _ = _decode_steps(
        subtract_programs, carry_on=False, token_paddings=(8, 16)
    )
    carried, carried_outs, carried_calls, _ = _decode_steps(
        subtract_programs, carry_on=True, token_paddings=(8, 16)
    )
    assert carried_calls[1] == [_CARRY, _SUBSTITUTED]
    destinations, sources = carried._cached_substitution_indices.tolist()
    assert destinations[:D] == list(range(D))
    assert min(sources[:D]) >= 0 and sources[D:] == [-1] * (8 - D)
    assert carried.input_ids_cpu[D:8].tolist() == [0] * (8 - D)
    assert carried_outs[1][2][D:] == [0] * (8 - D)
    assert carried_outs == upload_outs


_EVENTS = ("steady", "no_drafts", "fewer_drafts", "unmapped", "position_jump")


def _drive(called, *, carry_on, uses_mrope, seed, steps=60):
    """`steps` async-spec decode steps of one request through _prepare_inputs
    and execute_model's substitution, with random rejections and random events
    drawn from `seed`: a step with no drafts to verify (a carried step falls
    back to the upload), a step with fewer drafts (a different token count),
    results that do not map the request (a changed batch), and a scheduler
    that advanced by one more token than the rejections give. Returns each
    step's values and subtraction programs."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    rng = np.random.default_rng(seed)
    runner = _prepare_runner(carry_on, (2, 4, 8, 16), uses_mrope, room=8 * steps)
    req_state = types.SimpleNamespace(output_token_ids=[0] * D)
    pre_prev = _results(runner, req_state, rejected=int(rng.integers(0, D)), step=0)
    outs, calls = [], []
    weights = [0.7, 0.075, 0.075, 0.075, 0.075]
    for step in range(1, steps + 1):
        event = _EVENTS[rng.choice(len(_EVENTS), p=weights)]
        n_sched = 2 if event == "fewer_drafts" else D
        runner._pre_async_results = pre_prev
        drafts = [] if event == "no_drafts" else list(range(1, n_sched))
        scheduler_output = types.SimpleNamespace(
            total_num_scheduled_tokens=n_sched,
            num_scheduled_tokens={"req0": n_sched},
            scheduled_spec_decode_tokens={"req0": drafts} if drafts else {},
        )
        values, step_calls = _step(runner, called, scheduler_output)
        outs.append(values)
        calls.append(step_calls)
        TPUModelRunner._modify_prev_results(runner)
        runner.input_batch.num_tokens_no_spec[0] += n_sched
        req_state.output_token_ids += [0] * n_sched
        consumed = int(pre_prev.spec_decode_num_rejected_tokens[0])
        rejected = int(rng.integers(0, n_sched)) if drafts else 0
        pre_prev = _results(
            runner,
            req_state,
            rejected=rejected,
            step=step,
            n_sched=n_sched,
            mapped=event != "unmapped",
        )
        advance = n_sched - consumed + (event == "position_jump")
        runner.input_batch.num_computed_tokens_cpu[0] += advance
    return outs, calls


@pytest.mark.parametrize("uses_mrope", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_carried_steps_equal_uncarried_steps_over_random_runs(
    subtract_programs, uses_mrope, seed
):
    """The same random run with the carry on and off gives every step the same
    sequence lengths, positions (all three M-RoPE rows), substituted input
    ids and drafts, through rejections of every count, steps without drafts
    (a carried step falls back), steps with fewer drafts, results that do not
    map the request and a scheduler advance the rejections do not explain.
    The carry must actually run (at least 10 carried steps per run), and with
    it off no step is carried."""
    off, off_calls = _drive(
        subtract_programs, carry_on=False, uses_mrope=uses_mrope, seed=seed
    )
    on, on_calls = _drive(
        subtract_programs, carry_on=True, uses_mrope=uses_mrope, seed=seed
    )
    for step, (a, b) in enumerate(zip(on, off)):
        assert a == b, (step, on_calls[step], a, b)
    carried = sum(c == [_CARRY, _SUBSTITUTED] for c in on_calls)
    assert not any(_CARRY in c for c in off_calls)
    assert carried >= 10, on_calls
    # Every other step of the carried run took the unfused path (or none).
    assert all(c in ([_CARRY, _SUBSTITUTED], [_UNFUSED], []) for c in on_calls)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("all_hold", True),
        ("no_subtraction", False),
        ("inputs_off_tpu", False),
        ("no_device_inputs", False),
        ("no_previous_results", False),
        ("no_device_source", False),
        ("no_metadata", False),
        ("verify_rows_short_of_the_bucket", False),
    ],
)
def test_draft_token_step_predicate(case, expected):
    """_subtracts_with_draft_token_program, which decides both a carried
    step's program and whether a step's tensors may be carried: each condition
    on its own turns it off, including a verify step whose final logits rows
    fall short of the token bucket."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    t = torch.zeros(4, dtype=torch.int32)
    runner = types.SimpleNamespace(
        _pre_async_results=types.SimpleNamespace(next_tokens_tpu=t),
        input_ids=torch.zeros(16, dtype=torch.int32),
    )
    subtracts = True
    seq_lens = t.as_subclass(_TpuTyped)
    indices = np.arange(4)
    md = types.SimpleNamespace(final_logits_indices=torch.zeros(16, dtype=torch.int32))
    if case == "no_subtraction":
        subtracts = False
    elif case == "inputs_off_tpu":
        seq_lens = t
    elif case == "no_device_inputs":
        indices = np.arange(0)
    elif case == "no_previous_results":
        runner._pre_async_results = None
    elif case == "no_device_source":
        runner._pre_async_results.next_tokens_tpu = None
    elif case == "no_metadata":
        md = None
    elif case == "verify_rows_short_of_the_bucket":
        md.final_logits_indices = torch.zeros(12, dtype=torch.int32)

    assert (
        TPUModelRunner._subtracts_with_draft_token_program(
            runner, subtracts, seq_lens, indices, md
        )
        is expected
    )


# The warm-up: the carry program at every shape a carried step serves.


def _warmup_runner(*, carry_on, paddings, lockstep=False, uses_mrope=False):
    """The fields _precompile_async_spec_glue reads, for a K=3 MTP engine at
    max_num_seqs 1 with max-model-len and most-model-len chunks (8 and 4)."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    runner = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=K),
        scheduler_config=types.SimpleNamespace(max_num_seqs=1, async_scheduling=True),
        _is_async_drafter=True,
        drafter=Eagle3Proposer.__new__(Eagle3Proposer),
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=4,
        most_model_len=1024,
        num_tokens_paddings=list(paddings),
        uses_mrope=uses_mrope,
        device=torch.device("cpu"),
        _decode_carry_enabled=carry_on,
        _dp_lockstep_enabled=lambda: lockstep,
        _precompile_timed=lambda name: contextlib.nullcontext(),
        _mtp_prefill_only=False,
    )
    for name in (
        "_chunk_request_capacities",
        "_async_spec_source_rows",
        "_async_spec_glue_shapes",
        "_verify_logits_paddings",
        "_precompile_decode_carry",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    runner.structured_decoding_manager = types.SimpleNamespace(
        target_grammar_bitmask_cpu=torch.zeros((max(paddings), 1))
    )
    return runner


def _record_carry_warmup(monkeypatch):
    import vllm_torchtpu.runner.tpu_runner as tpu_runner

    calls: list = []

    def carry(*args):
        calls.append((torch.is_grad_enabled(), args))
        return args[0], args[1], args[6], args[6]

    monkeypatch.setattr(
        tpu_runner, "compiled_carry_subtract_and_substitute_draft_token_ids", carry
    )
    for name in (
        "compiled_subtract_num_rejected_tokens",
        "compiled_subtract_rejected_packed",
        "compiled_extract_draft_token_ids",
    ):
        monkeypatch.setattr(tpu_runner, name, lambda *a: (a[0], a[0]))
    return calls


@pytest.mark.parametrize("uses_mrope", [False, True])
@pytest.mark.parametrize("lockstep", [False, True])
@pytest.mark.parametrize(
    "paddings", [[4, 8, 16, 32], [2, 4, 16, 32], [1, 2, 4, 16, 32]]
)
def test_decode_carry_program_is_warmed_at_every_carried_shape(
    monkeypatch, paddings, lockstep, uses_mrope
):
    """A carried step is one request (max_num_seqs == 1) with its bonus token
    and 1 to K drafts, padded to the first token bucket at or above that count
    (under EP-DP lockstep, to the DP-wide bucket, which can be any of at least
    two tokens), at either chunk request count (8 and 4), with
    step_delta = 1 + K. The warm-up compiles exactly those shapes, with
    serving's dtypes and argument shapes: int32 throughout, positions [3, N]
    under M-RoPE, the parked source rows * (1 + K) and rejected counts of
    rows, and the final and target logits indices [N] as two tensors, under
    no_grad as execute_model runs it. With K = 3 the carried counts 2 to 4
    pad to bucket 4 alone, or to 2 and 4 (also when the engine has a
    one-token bucket)."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    calls = _record_carry_warmup(monkeypatch)
    runner = _warmup_runner(
        carry_on=True, paddings=paddings, lockstep=lockstep, uses_mrope=uses_mrope
    )
    TPUModelRunner._precompile_async_spec_glue(runner)
    buckets = (
        {t for t in paddings if t >= 2}
        if lockstep
        else {min(t for t in paddings if t >= n) for n in range(2, K + 2)}
    )
    served = {(t, c) for t in buckets for c in (8, 4)}
    warmed = [(args[6].shape[0], args[0].shape[0]) for _, args in calls]
    assert set(warmed) == served and len(warmed) == len(served)
    rows = runner._async_spec_source_rows()
    for grad, args in calls:
        n = args[6].shape[0]
        assert not grad
        assert args[2] == 1 + K
        assert tuple(args[1].shape) == ((3, n) if uses_mrope else (n,))
        assert tuple(args[3].shape) == (rows,)
        assert tuple(args[4].shape) == (args[0].shape[0],)
        assert tuple(args[5].shape) == (n,)
        assert tuple(args[7].shape) == (2, n)
        assert tuple(args[8].shape) == (rows * (1 + K),)
        assert tuple(args[9].shape) == tuple(args[10].shape) == (n,)
        assert args[9] is not args[10]
        tensors = [a for i, a in enumerate(args) if i != 2]
        assert all(a.dtype == torch.int32 for a in tensors)


@pytest.mark.parametrize("uses_mrope", [False, True])
def test_lockstep_carry_warmup_runs_the_real_program_at_every_bucket(uses_mrope):
    """Under EP-DP lockstep the warm-up sweeps the token buckets a carried
    step can be raised to. A one-token bucket is not one of them (a carried
    step holds a draft and its bonus), and the program's draft extraction
    could not run there: it reads the row after the first logits index. With
    a one-token bucket in the engine's buckets, the warm-up runs the real
    program (eager on CPU) at every other bucket and chunk request count."""
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner = _warmup_runner(
        carry_on=True, paddings=[1, 2, 4, 8], lockstep=True, uses_mrope=uses_mrope
    )

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    with torch.no_grad():
        TPUModelRunner._precompile_decode_carry(
            runner, runner._async_spec_source_rows(), zeros
        )
    assert dc.token_buckets(runner) == [2, 4, 8]


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("uses_mrope", [False, True])
def test_the_warmed_decode_carry_serves_a_carried_step_without_compiling(
    monkeypatch, uses_mrope
):
    """The real carry program, compiled whole with static shapes and owned
    arguments as on TPU, warmed by _precompile_async_spec_glue, then called
    from inside execute_model as _prepare_inputs calls it on a carried step,
    at every (token bucket, chunk request count) a carried step serves: no
    call compiles. The carried seq_lens, positions and input ids are the
    previous step's tensors, which a model forward stamped dynamic; the
    final and target logits indices are two tensors. A warm-up in another
    grad mode, with one tensor for both indices, or with [N] positions under
    M-RoPE, leaves a carried step to compile while serving."""
    import vllm_torchtpu.runner.tpu_runner as tpu_runner
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    compiles = _count_compiles(
        monkeypatch,
        tpu_runner,
        "compiled_carry_subtract_and_substitute_draft_token_ids",
    )
    for name in (
        "compiled_subtract_num_rejected_tokens",
        "compiled_subtract_rejected_packed",
        "compiled_extract_draft_token_ids",
    ):
        monkeypatch.setattr(tpu_runner, name, lambda *a: (a[0], a[0]))
    runner = _warmup_runner(
        carry_on=True, paddings=[2, 4, 16, 32], uses_mrope=uses_mrope
    )
    TPUModelRunner._precompile_async_spec_glue(runner)
    served = [(t, c) for t in (2, 4) for c in (8, 4)]
    warmed = len(compiles)
    assert warmed == len(served)
    rows = runner._async_spec_source_rows()

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    for num_tokens, chunk_reqs in served:
        seq_lens = zeros(chunk_reqs)
        positions = zeros(3, num_tokens) if uses_mrope else zeros(num_tokens)
        input_ids = zeros(num_tokens)
        for carried in (seq_lens, positions, input_ids):
            torch._dynamo.mark_dynamic(carried, carried.ndim - 1)
        indices = torch.from_numpy(
            np.stack(
                (
                    np.zeros(num_tokens, dtype=np.int32),
                    np.full(num_tokens, -1, dtype=np.int32),
                )
            )
        )

        def carried_step(
            seq_lens=seq_lens,
            positions=positions,
            input_ids=input_ids,
            indices=indices,
            num_tokens=num_tokens,
            chunk_reqs=chunk_reqs,
        ):
            tpu_runner.compiled_carry_subtract_and_substitute_draft_token_ids(
                seq_lens,
                positions,
                1 + K,
                zeros(rows),
                zeros(chunk_reqs),
                zeros(num_tokens),
                input_ids,
                indices,
                zeros(rows * (1 + K)),
                # Final and target logits indices: two tensors of the metadata.
                zeros(num_tokens),
                zeros(num_tokens),
            )

        _inside_execute_model(carried_step)
    assert len(compiles) == warmed, compiles[warmed:]


@pytest.mark.parametrize("uses_mrope", [False, True])
@pytest.mark.parametrize("carry_on", [False, True])
def test_uncarried_subtraction_is_warmed_in_the_form_serving_runs(
    monkeypatch, carry_on, uses_mrope
):
    """On TPU, _prepare_inputs uploads 1-D positions and seq_lens as one
    tensor for the packed subtraction, except under M-RoPE and under the
    decode carry (whose program takes them as two tensors). There every
    uncarried step, and every carried step that falls back, runs the unfused
    subtraction. The warm-up compiles the form serving runs at every
    (token bucket, chunk request count) of `_async_spec_glue_shapes`, with
    positions [3, N] under M-RoPE and [N] otherwise, and not the other form."""
    import vllm_torchtpu.runner.tpu_runner as tpu_runner
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    _record_carry_warmup(monkeypatch)
    unfused: list = []
    packed: list = []

    def subtract(*args):
        unfused.append(args)
        return args[0], args[1]

    def subtract_packed(*args):
        packed.append(args)
        return args[0], args[0]

    monkeypatch.setattr(tpu_runner, "compiled_subtract_num_rejected_tokens", subtract)
    monkeypatch.setattr(
        tpu_runner, "compiled_subtract_rejected_packed", subtract_packed
    )
    runner = _warmup_runner(
        carry_on=carry_on, paddings=[4, 8, 16, 32], uses_mrope=uses_mrope
    )
    TPUModelRunner._precompile_async_spec_glue(runner)
    shapes, _ = runner._async_spec_glue_shapes()
    if carry_on or uses_mrope:
        assert packed == []
        warmed = [(args[4].shape[0], args[0].shape[0]) for args in unfused]
        assert sorted(warmed) == sorted(shapes)
        for args in unfused:
            n = args[4].shape[0]
            assert tuple(args[1].shape) == ((3, n) if uses_mrope else (n,))
            assert all(a.dtype == torch.int32 for a in args)
    else:
        assert unfused == []
        assert sorted((args[4].shape[0], args[1]) for args in packed) == sorted(shapes)


def test_decode_carry_program_is_not_warmed_without_the_carry(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    calls = _record_carry_warmup(monkeypatch)
    TPUModelRunner._precompile_async_spec_glue(
        _warmup_runner(carry_on=False, paddings=[4, 8, 16])
    )
    assert calls == []


# execute_model after _prepare_inputs: the real method, on one verify chunk.


def _execute_one_verify_chunk(monkeypatch, *, carried):
    """One verify chunk (request r0: its bonus token and K drafts in a bucket
    of 1 + K) through the real TPUModelRunner.execute_model on an async
    engine, with _prepare_inputs replaced by one that returns the chunk's
    substitution indices and spec-decode metadata and, for a carried step,
    sets _fused_async_subst_done as the decode carry's program does. Returns
    the runner, the metadata, the drafts it came with, the runner's input
    ids, the forward stand-in and the substitution and extraction calls."""
    from runner_output_test_utils import step_runner

    import vllm_torchtpu.runner.tpu_runner as tpu_runner
    from vllm_torchtpu.runner.model_adapters import ModelHooks

    def no_context(*_args, **_kwargs):
        return contextlib.nullcontext()

    calls: list = []
    extracted = torch.full((K,), 99, dtype=torch.int32)

    def extract(*args):
        calls.append("extract")
        return extracted

    def substitute(ids, *_args, **_kwargs):
        calls.append("substitute")
        return ids + 100

    monkeypatch.setattr(tpu_runner, "compiled_extract_draft_token_ids", extract)
    monkeypatch.setattr(tpu_runner, "has_kv_transfer_group", lambda: False)
    monkeypatch.setattr(tpu_runner, "set_forward_context", no_context)
    monkeypatch.setattr(tpu_runner, "set_vllm_model_wrapper_context", no_context)
    drafts = torch.tensor([12, 13, 14], dtype=torch.int32)
    md = types.SimpleNamespace(
        draft_token_ids=drafts,
        draft_lengths=None,
        final_logits_indices=torch.arange(D),
        target_logits_indices=torch.arange(K),
    )
    input_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
    forward = mock.MagicMock(return_value=(torch.ones(D, 2), None))
    runner = step_runner(
        [[("r0", D)]],
        D,
        forward,
        model_hooks=ModelHooks(),
        scheduler_config=types.SimpleNamespace(async_scheduling=True),
        _unmap_disjoint_async_results=lambda: None,
        _apply_async_token_substitution=substitute,
        input_ids=input_ids,
        sequence_layout_planner=types.SimpleNamespace(
            maybe_select_logits_hidden_states=lambda *_args: None
        ),
        _finalize_hidden_states=lambda hs, _plan: hs,
        _logits_at_dp_vocab_rows=lambda hs, idx: hs[idx],
    )
    stock_prepare = runner._prepare_inputs
    indices = torch.arange(D, dtype=torch.int32)

    def prepare_inputs(so, start_index, *args):
        out = list(stock_prepare(so, start_index, *args))
        out[5] = out[6] = indices
        out[7] = md
        runner._fused_async_subst_done = carried
        return tuple(out)

    runner._prepare_inputs = prepare_inputs
    scheduler_output = types.SimpleNamespace(
        total_num_scheduled_tokens=D,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": D},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    assert runner.execute_model(scheduler_output) is None
    return runner, md, drafts, input_ids, forward, calls


def test_execute_model_skips_its_substitution_after_a_carried_step(monkeypatch):
    """After a carried step the decode carry's program has substituted the
    input ids and extracted the drafts: execute_model forwards the runner's
    input ids as they are, keeps the drafts, runs neither the substitution
    nor the extraction, and clears the flag for the next chunk."""
    runner, md, drafts, input_ids, forward, calls = _execute_one_verify_chunk(
        monkeypatch, carried=True
    )
    assert calls == []
    assert runner._fused_async_subst_done is False
    assert md.draft_token_ids is drafts
    assert forward.call_count == 1
    assert forward.call_args.kwargs["input_ids"] is input_ids


def test_execute_model_substitutes_after_an_uncarried_step(monkeypatch):
    """Any other step (the carry off, or not carried) substitutes the input
    ids and re-sources the drafts from them, as an engine without the carry
    does."""
    runner, md, _drafts, input_ids, forward, calls = _execute_one_verify_chunk(
        monkeypatch, carried=False
    )
    assert calls == ["substitute", "extract"]
    assert runner._fused_async_subst_done is False
    assert md.draft_token_ids.tolist() == [99] * K
    assert forward.call_args.kwargs["input_ids"].tolist() == [111, 112, 113, 114]
