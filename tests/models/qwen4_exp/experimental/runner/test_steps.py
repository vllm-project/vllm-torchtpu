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
"""Qwen3.8-Flash runner steps (`runner/steps.py`): the model's `ModelHooks`
on the stock `TPUModelRunner`, and the shared features its profiles turn on.
The shared features themselves are tested with the runner (tests/runner)."""

import contextlib
import dataclasses
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.models.qwen4_exp.experimental import oneshot_all_reduce, plan
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.errors import (
    MegakernelSetupError,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import steps, verify
from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
    RunnerSteps,
    SkipUnchangedTokenPaddingState,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
    VocabShardLogits,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    Eagle3Proposer as FolderEagle3Proposer,
)
from vllm_torchtpu.runner import model_adapters
from vllm_torchtpu.runner.model_adapters import ForwardInputs, VerifyChunk
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.fixture(autouse=True)
def _served_padding_flags(monkeypatch):
    """The served c1-c32 token padding switch the padding tests follow."""
    set_features(monkeypatch, VLLM_TPU_TOKEN_PADDING_REUSE=True)


class _FolderDrafter(FolderEagle3Proposer):
    """The folder's EAGLE/MTP proposer with only the given methods stubbed
    (no __init__: the steps check its class, not its state)."""

    def __init__(self, **methods):
        self.__dict__.update(methods)


def _steps(**runner_attrs):
    s = RunnerSteps()
    s.runner = SimpleNamespace(**runner_attrs)
    s._init_runner_steps()
    return s


def test_steps_override_only_hook_points():
    """No copied runner method: every public hook the steps define is a
    `ModelHooks` hook, and nothing they define shadows a runner method."""
    hooks = {n for n in vars(model_adapters.ModelHooks) if not n.startswith("__")}
    for name in vars(RunnerSteps):
        if name.startswith("__"):
            continue
        if not name.startswith("_"):
            assert name in hooks or name == "compute_selected_local_logits", name
        assert name in hooks or not hasattr(TPUModelRunner, name), name


@pytest.mark.parametrize("max_rows", [0, 4])
def test_the_model_all_reduce_is_the_one_shot_all_reduce(monkeypatch, max_rows):
    """The TP all-reduce the steps give the runner to install: the one-shot
    all-reduce under VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS, else none (vLLM's)."""
    set_features(monkeypatch, VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS=max_rows)
    impl = _steps().get_model_all_reduce(None)
    if max_rows:
        assert isinstance(impl, oneshot_all_reduce.OneShotTPAllReduce)
        assert impl.max_rows == max_rows
    else:
        assert impl is None


def test_init_sets_the_runner_state_the_tier_reads():
    s = _steps()
    assert s._megakernel is None
    assert s.runner.warmup_done is False
    assert s._candidate_bounds is None


def test_capture_hooks_bind_the_megakernel_then_mark_warmup_done():
    calls = []
    s = _steps()
    s._megakernel = SimpleNamespace(bind_and_warmup=calls.append)
    s.before_capture(s.runner)
    assert calls == [s.runner] and s.runner.warmup_done is False
    s.after_warmup(s.runner)
    assert s.runner.warmup_done is True


def test_try_forward_without_a_megakernel_keeps_the_stock_forward():
    s = _steps()
    inputs = ForwardInputs(input_ids=None, positions=torch.zeros(1))
    assert s.try_forward(s.runner, inputs) is None


@pytest.mark.parametrize("out", ["h", ("h", "aux")])
def test_try_forward_returns_the_megakernel_step(out):
    s = _steps()
    s._megakernel = SimpleNamespace(try_forward=lambda runner, *a, **k: (True, out))
    inputs = ForwardInputs(input_ids=None, positions=torch.zeros(1))
    got = s.try_forward(s.runner, inputs)
    assert got == (out if isinstance(out, tuple) else ("h", None))
    s._megakernel = SimpleNamespace(try_forward=lambda runner, *a, **k: (False, None))
    assert s.try_forward(s.runner, inputs) is None


def test_try_forward_runs_the_stock_model_while_suppressed():
    """Inside `megakernel_adapter.suppressed(runner)` (dummy, precompile and
    profile forwards) the driver is not asked, and draft step 0 sees no
    whole-step target forward; outside it the driver serves again."""
    from vllm_torchtpu.megakernel import adapter as megakernel_adapter

    s = _steps()
    calls = []

    def try_forward(runner, *args, **kwargs):
        calls.append(args)
        runner._mk_whole_step = True
        return True, "h"

    s._megakernel = SimpleNamespace(try_forward=try_forward)
    inputs = ForwardInputs(input_ids="ids", positions="pos")
    assert s.try_forward(s.runner, inputs) == ("h", None)
    assert s.runner._mk_whole_step is True
    with megakernel_adapter.suppressed(s.runner):
        assert s.try_forward(s.runner, inputs) is None
    assert len(calls) == 1
    assert s.runner._mk_whole_step is False
    assert s.try_forward(s.runner, inputs) == ("h", None)
    assert len(calls) == 2


@pytest.mark.parametrize("takes_model_kwargs", [True, False])
def test_try_forward_passes_model_kwargs_to_a_driver_that_takes_them(
    takes_model_kwargs,
):
    # Qwen38SegmentDriver sets takes_model_kwargs and reads model_kwargs; a
    # driver without the flag gets only the positional arguments.
    s = _steps()
    seen = []

    def try_forward(runner, *args, **kwargs):
        seen.append((args, kwargs))
        return True, "h"

    s._megakernel = SimpleNamespace(try_forward=try_forward)
    if takes_model_kwargs:
        s._megakernel.takes_model_kwargs = True
    model_kwargs = {"mm_features": object()}
    inputs = ForwardInputs(
        input_ids="ids",
        positions="pos",
        inputs_embeds="embeds",
        intermediate_tensors="it",
        model_kwargs=model_kwargs,
    )
    assert s.try_forward(s.runner, inputs) == ("h", None)
    [(args, kwargs)] = seen
    assert args == ("ids", "pos", "embeds", "it")
    if takes_model_kwargs:
        assert kwargs == {"model_kwargs": model_kwargs}
        assert kwargs["model_kwargs"] is model_kwargs
    else:
        assert kwargs == {}


def test_megakernel_failures_are_fatal_unless_fallback(monkeypatch):
    s = _steps()
    assert s.warmup_failure_is_fatal(s.runner, MegakernelSetupError("x"))
    assert not s.warmup_failure_is_fatal(s.runner, RuntimeError("x"))
    monkeypatch.setattr(steps, "VLLM_TPU_MK_ALLOW_FALLBACK", True)
    assert not s.warmup_failure_is_fatal(s.runner, MegakernelSetupError("x"))


def _chunk(logits, **kw):
    return VerifyChunk(
        logits=logits,
        md=SimpleNamespace(draft_token_ids=object()),
        grammar_output=None,
        scheduler_output=None,
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=False,
        sampling_generator=None,
        **kw,
    )


def test_verify_chunk_hands_back_the_offsets_its_program_scattered():
    s = _steps()
    seen = []

    def candidate(logits, md, so, start, end, gen):
        seen.append((s._fused_read_offsets, s._verify_seed_chunk))
        s._fused_read_offsets_applied = True
        s._fused_row_offsets = "offsets"
        return "tokens"

    s._sample_spec_verify_candidate_chunk = candidate
    groups = [torch.zeros(4)]
    out = s.sample_verify_chunk(
        s.runner,
        _chunk(
            VocabShardLogits("L"), mamba_indices=groups, num_reqs=2, draft_chunk="d"
        ),
    )
    assert out == ("tokens", "offsets")
    assert seen == [((groups, 2), "d")]
    assert s._verify_seed_chunk is None
    # Outside sample_tokens (no slot groups) only the tokens come back.
    assert s.sample_verify_chunk(s.runner, _chunk(VocabShardLogits("L"))) == "tokens"


def test_candidate_seed_args_read_the_chunk_sample_verify_chunk_set(monkeypatch):
    """VLLM_TPU_CANDIDATE_VERIFY_SEED: the drafter chunk sample_verify_chunk
    names lives on the steps (the adapter), so the verify program gets the
    drafter's seed arguments for it instead of leaving the seed to a program
    of its own in the drafter."""
    set_features(monkeypatch, VLLM_TPU_CANDIDATE_VERIFY_SEED=True)
    calls = []
    drafter = _FolderDrafter(
        verify_seed_args=lambda chunk, width, partial, so: (
            calls.append((chunk, width, partial, so)) or ("seed", chunk)
        )
    )
    s = _steps(_is_async_drafter=True, _async_drafter=drafter)
    s._partial_request_indices = lambda so: []
    md = SimpleNamespace(bonus_logits_indices=torch.zeros(3))
    seen = []

    def candidate(logits, md_, so, start, end, gen):
        seen.append(s._candidate_seed_args(md, so))
        return "tokens"

    s._sample_spec_verify_candidate_chunk = candidate
    assert (
        s.sample_verify_chunk(s.runner, _chunk(VocabShardLogits("L"), draft_chunk="d"))
        == "tokens"
    )
    assert seen == [("seed", "d")]
    assert calls == [("d", 3, [], None)]
    # Outside a verify chunk there is no drafter chunk to seed.
    assert s._candidate_seed_args(md, None) is None
    # Core's proposers (any drafter that is not the folder's class, even
    # with the same method names) keep their own seed.
    s.runner._async_drafter = SimpleNamespace(verify_seed_args=drafter.verify_seed_args)
    s._verify_seed_chunk = "d"
    assert s._candidate_seed_args(md, None) is None
    s.runner._async_drafter = drafter
    assert s._candidate_seed_args(md, None) == ("seed", "d")
    s.runner._is_async_drafter = False
    assert s._candidate_seed_args(md, None) is None


def test_verify_chunk_leaves_cpu_and_greedy_chunks_to_the_runner(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_VERIFY_FUSED=True)
    s = _steps()
    assert s.sample_verify_chunk(s.runner, _chunk(torch.zeros(4, 8))) is None


class _TpuLogits:
    """Logits on a TPU device (the guard reads only the device type)."""

    device = SimpleNamespace(type="tpu")


@pytest.mark.parametrize(
    "case, taken",
    [
        ({}, True),
        ({"min_toks": {5: 1}}, True),
        ({"fused": False}, False),
        ({"all_greedy": True}, False),
        ({"top_tokens": True}, False),
        ({"grammar_output": object()}, False),
        ({"processors": (object(),)}, False),
        ({"min_toks": {1: 1}}, False),
    ],
)
def test_verify_chunk_takes_the_fused_program_only_without_an_exclusion(
    monkeypatch, case, taken
):
    """VLLM_TPU_VERIFY_FUSED: a TPU chunk takes the fused program unless it is
    all greedy, wants top tokens, has a grammar, chunk processors or a
    min_tokens row inside the chunk (a min_tokens row outside it does not
    count)."""
    case = dict(case)
    set_features(monkeypatch, VLLM_TPU_VERIFY_FUSED=case.pop("fused", True))
    s = _steps()
    calls = []
    s._sample_spec_verify_fused = lambda *a: calls.append(a) or "tokens"
    gen = torch.Generator()
    chunk = dataclasses.replace(_chunk(_TpuLogits()), sampling_generator=gen, **case)
    out = s.sample_verify_chunk(s.runner, chunk)
    if not taken:
        assert out is None and calls == []
        return
    assert out == "tokens"
    assert calls == [(chunk.logits, chunk.md, 0, 2, gen)]


class _TpuReadOffsets:
    """A TPU-typed mamba_slot_read_offsets that records its scatters."""

    device = SimpleNamespace(type="tpu")
    dtype = torch.int32

    def __init__(self):
        self.puts = []

    def index_put_(self, indices, values):
        self.puts.append((indices[0].tolist(), values.tolist()))


def _fused_verify_steps(monkeypatch, *, read_offsets=None, topk_candidates=0):
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import main_features

    monkeypatch.setattr(
        main_features,
        "_current",
        main_features.SharedFeatures(fused_read_offset_update=True),
    )
    params = []
    s = _steps(
        rejection_sampler=SimpleNamespace(
            synthetic_conditional_rates="rates", synthetic_mode="mode"
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
        _build_padded_sampling_params=lambda start, end, bonus, temp_dtype: (
            params.append((start, end, bonus, temp_dtype)) or ("t", "k", "p")
        ),
        _sampler_topk_candidates=lambda start, end, _: topk_candidates,
        mamba_slot_read_offsets=read_offsets,
        _num_reqs_tensor=lambda n: ("num_reqs", n),
        device=torch.device("cpu"),
        vocab_size=16,
    )
    calls = []

    def program(name):
        def fn(*args):
            calls.append((name, args))
            # With the read-offset fold (a trailing request count) the program
            # also returns the rows' offsets (one past the 3-wide groups here).
            if isinstance(args[-1], tuple):
                return "out", torch.tensor([7, 8, 9, 10])
            return "out"

        return fn

    monkeypatch.setattr(verify, "_verify_fused_compiled", program("three_draws"))
    monkeypatch.setattr(verify, "_verify_fused_one_draw_compiled", program("one_draw"))
    return s, calls, params


def _fused_verify_md():
    return SimpleNamespace(
        bonus_logits_indices=torch.zeros(4, dtype=torch.int32),
        target_logits_indices=torch.zeros(6, dtype=torch.int32),
        draft_token_ids=torch.zeros(6, dtype=torch.int32),
        draft_lengths="lengths",
        segment_ids="segments",
        group_indices="groups",
    )


@pytest.mark.parametrize("one_draw", [False, True])
@pytest.mark.parametrize(
    "topk_candidates, candidates_only, expect_only",
    [(0, True, False), (2, False, False), (2, True, True)],
)
def test_fused_verify_passes_the_draws_and_candidate_switches(
    monkeypatch, one_draw, topk_candidates, candidates_only, expect_only
):
    """`_sample_spec_verify_fused`: three uniform draws (bonus [rows, vocab],
    accept [drafts], recover [targets, vocab]) for the three-draw program,
    one flat draw of their total for VLLM_TPU_VERIFY_ONE_DRAW; the top-k
    candidate count and VLLM_TPU_SAMPLER_CANDIDATES_ONLY (only with
    candidates) reach the program."""
    set_features(
        monkeypatch,
        VLLM_TPU_VERIFY_ONE_DRAW=one_draw,
        VLLM_TPU_SAMPLER_CANDIDATES_ONLY=candidates_only,
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS=False,
    )
    s, calls, params = _fused_verify_steps(monkeypatch, topk_candidates=topk_candidates)
    md = _fused_verify_md()
    logits = torch.zeros(6, 16, dtype=torch.bfloat16)
    s._fused_read_offsets = (None, 0)
    assert s._sample_spec_verify_fused(logits, md, 1, 3, torch.Generator()) == "out"
    assert params == [(1, 3, md.bonus_logits_indices, torch.bfloat16)]
    [(name, args)] = calls
    assert args[0] is logits
    assert args[1] is md.bonus_logits_indices and args[2] is md.target_logits_indices
    assert args[3:6] == ("t", "k", "p")
    if one_draw:
        assert name == "one_draw"
        [u] = args[6:7]
        assert tuple(u.shape) == (4 * 16 + 6 + 6 * 16,) and u.dtype == torch.float32
        rest = args[7:]
    else:
        assert name == "three_draws"
        assert [tuple(u.shape) for u in args[6:9]] == [(4, 16), (6,), (6, 16)]
        rest = args[9:]
    assert rest[0] is md.draft_token_ids
    assert rest[1:] == (
        "lengths",
        "segments",
        "groups",
        "rates",
        2,
        "mode",
        topk_candidates,
        expect_only,
    )
    assert s._fused_read_offsets_applied is False


@pytest.mark.parametrize(
    "groups, puts",
    [
        # One [width] group per mamba group: offsets cut to the width.
        (
            [torch.tensor([3, 5, 7]), torch.tensor([4, 6, 8])],
            [([3, 5, 7, 4, 6, 8], [7, 8, 9, 7, 8, 9])],
        ),
        # A [G, width] stack (VLLM_TPU_STAGED_WALK_STACKED) is split in rows.
        (
            [torch.tensor([[3, 5, 7], [4, 6, 8]])],
            [([3, 5, 7, 4, 6, 8], [7, 8, 9, 7, 8, 9])],
        ),
        # A single group scatters without a concat.
        ([torch.tensor([3, 5, 7, 9, 11])], [([3, 5, 7, 9, 11], [7, 8, 9, 10, 0])]),
    ],
)
def test_fused_verify_scatters_the_read_offsets_it_returns(monkeypatch, groups, puts):
    """VLLM_TPU_VERIFY_FUSED_READ_OFFSETS: the program takes the request count
    and returns the rows' read offsets, which are cut or zero-padded to the
    slot groups' width and scattered into every group's slots."""
    set_features(
        monkeypatch,
        VLLM_TPU_VERIFY_ONE_DRAW=False,
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS=True,
    )
    offsets = _TpuReadOffsets()
    s, calls, _ = _fused_verify_steps(monkeypatch, read_offsets=offsets)
    s._fused_read_offsets = (groups, 3)
    s._fused_read_offsets_applied = False
    out = s._sample_spec_verify_fused(
        torch.zeros(6, 16), _fused_verify_md(), 0, 3, None
    )
    assert out == "out"
    [(_, args)] = calls
    assert args[-1] == ("num_reqs", 3)
    assert offsets.puts == puts
    width = groups[0].shape[-1]
    assert s._fused_row_offsets.tolist() == puts[0][1][:width]
    assert s._fused_read_offsets_applied is True


@pytest.mark.parametrize(
    "case", ["no_groups", "feature_off", "no_offsets", "cpu_offsets"]
)
def test_fused_verify_leaves_the_read_offsets_without_the_fold(monkeypatch, case):
    set_features(
        monkeypatch,
        VLLM_TPU_VERIFY_ONE_DRAW=False,
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS=case != "feature_off",
    )
    offsets = {
        "no_offsets": None,
        "cpu_offsets": torch.zeros(16, dtype=torch.int32),
    }.get(case, _TpuReadOffsets())
    s, calls, _ = _fused_verify_steps(monkeypatch, read_offsets=offsets)
    groups = [] if case == "no_groups" else [torch.tensor([3, 5, 7])]
    s._fused_read_offsets = (groups, 3)
    s._fused_read_offsets_applied = False
    assert (
        s._sample_spec_verify_fused(torch.zeros(6, 16), _fused_verify_md(), 0, 3, None)
        == "out"
    )
    [(_, args)] = calls
    assert args[-1] is False
    assert s._fused_read_offsets_applied is False
    if isinstance(offsets, _TpuReadOffsets):
        assert offsets.puts == []


@pytest.mark.parametrize("one_draw", [False, True])
@pytest.mark.parametrize("blocks", [0, 2])
@pytest.mark.parametrize("fold", [False, True])
def test_fused_verify_warmup_runs_each_candidate_variant(
    monkeypatch, one_draw, blocks, fold
):
    """`_precompile_verify_fused` at one bucket: the program `_sample_spec_
    verify_fused` would pick (one or three draws, same shapes and dtypes),
    without and (when the runner has top-k candidate blocks) with
    candidates; with the read-offset fold only the request-count variant."""
    set_features(
        monkeypatch,
        VLLM_TPU_VERIFY_ONE_DRAW=one_draw,
        VLLM_TPU_SAMPLER_CANDIDATES_ONLY=True,
        VLLM_TPU_VERIFY_FUSED_READ_OFFSETS=fold,
    )
    synced = []
    monkeypatch.setattr(steps, "synchronize_tensors", synced.append)
    s, calls, _ = _fused_verify_steps(monkeypatch, read_offsets=_TpuReadOffsets())
    s.runner._topk_candidate_blocks = lambda: blocks
    logits = torch.zeros(8, 16, dtype=torch.bfloat16)
    bonus = torch.zeros(4, dtype=torch.int32)
    target = torch.zeros(8, dtype=torch.int32)
    draft = torch.zeros(8, dtype=torch.int32)
    accept_u = torch.zeros(8)
    recover_u = torch.zeros(8, 16)
    s._precompile_verify_fused(
        logits,
        bonus,
        target,
        draft,
        "lengths",
        "segments",
        "groups",
        accept_u,
        recover_u,
    )
    candidates = [0, blocks] if blocks else [0]
    assert len(calls) == len(synced) == len(candidates)
    for (name, args), topk in zip(calls, candidates):
        assert name == ("one_draw" if one_draw else "three_draws")
        temps, top_k, top_p = args[3:6]
        assert (temps.dtype, tuple(temps.shape)) == (torch.bfloat16, (4, 1))
        assert (top_k.dtype, tuple(top_k.shape)) == (torch.int32, (4, 1))
        assert (top_p.dtype, tuple(top_p.shape)) == (torch.float32, (4, 1))
        if one_draw:
            assert tuple(args[6].shape) == (4 * 16 + 8 + 8 * 16,)
            rest = args[7:]
        else:
            assert tuple(args[6].shape) == (4, 16)
            assert args[7] is accept_u and args[8] is recover_u
            rest = args[9:]
        assert rest[0] is draft
        assert rest[1:9] == (
            "lengths",
            "segments",
            "groups",
            "rates",
            2,
            "mode",
            topk,
            topk > 0,
        )
        assert rest[9:] == ((("num_reqs", 1),) if fold else ())


def test_verify_logits_decides_once_per_step(monkeypatch):
    s = _steps()
    decided = []
    s._samples_candidates = lambda so: decided.append(so) or True
    s._verify_projects_logits = lambda h, i: True
    so = object()
    for _ in range(3):
        out = s.verify_logits(s.runner, so, "hidden", "indices")
        assert isinstance(out, VocabShardLogits) and out.local is None
    assert decided == [so]
    s._samples_candidates = lambda so: False
    assert s.verify_logits(s.runner, object(), "hidden", "indices") is None


def test_verify_logits_takes_the_shared_hook_call():
    """The shared runner calls verify_logits with the chunk's spec-decode
    metadata and row range as keywords (tpu_runner execute_model)."""
    import inspect

    from vllm_torchtpu.runner.model_adapters import ModelHooks

    base = inspect.signature(ModelHooks.verify_logits).parameters
    own = inspect.signature(RunnerSteps.verify_logits).parameters
    assert list(own) == list(base)
    s = _steps()
    s._samples_candidates = lambda so: False
    assert (
        s.verify_logits(
            s.runner,
            object(),
            "hidden",
            "indices",
            md=object(),
            cur_start_idx=0,
            cur_end_idx=4,
        )
        is None
    )


def test_verify_logits_selects_the_local_logits_without_the_folded_projection(
    monkeypatch,
):
    """With the projection not folded into the verify program (here: CPU
    hidden states, so `_verify_projects_logits` is False even with
    VLLM_TPU_CANDIDATE_VERIFY_LOGITS on), verify_logits hands back this
    rank's vocab-shard logits of the selected rows."""
    set_features(monkeypatch, VLLM_TPU_CANDIDATE_VERIFY_LOGITS=True)
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    s = _steps()
    s._candidate_head = SimpleNamespace(
        quant_method=SimpleNamespace(apply=lambda head, x, bias: x @ weight.T)
    )
    # The program's Python function (tpu_compile compiles it for TPU).
    fn = RunnerSteps.compute_selected_local_logits
    s.compute_selected_local_logits = getattr(
        fn, "_torchdynamo_orig_callable", fn
    ).__get__(s)
    s._samples_candidates = lambda so: True
    hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    indices = torch.tensor([4, 1], dtype=torch.int32)
    out = s.verify_logits(s.runner, object(), hidden, indices)
    assert isinstance(out, VocabShardLogits) and out.hidden is None
    assert torch.equal(out.local, hidden[[4, 1]] @ weight.T)


def _precompile_steps(monkeypatch, *, k=3, warm_lengths=False):
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import main_features

    monkeypatch.setattr(
        main_features,
        "_current",
        main_features.SharedFeatures(warm_spec_logits_lengths=warm_lengths),
    )
    monkeypatch.setattr(steps, "synchronize_tensors", lambda *a: None)
    s = _steps(
        num_tokens_paddings=[8, 16, 32, 64],
        num_reqs_paddings=[4, 8],
        max_num_reqs=8,
        vocab_size=16,
        speculative_config=SimpleNamespace(num_speculative_tokens=k),
        model_config=SimpleNamespace(get_hidden_size=lambda: 8),
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        _is_async_drafter=True,
        _precompile_timed=lambda name: contextlib.nullcontext(),
    )
    s.runner._spec_verify_bucket_reachable = (
        TPUModelRunner._spec_verify_bucket_reachable.__get__(s.runner)
    )
    return s


@pytest.mark.parametrize("warm_lengths", [False, True])
def test_precompile_sweeps_the_verify_buckets_and_local_logits(
    monkeypatch, warm_lengths
):
    """`precompile` warms the fused and candidate verify programs at the
    reachable (logits length, num_reqs) buckets up to max_num_reqs * (K + 1)
    tokens, and the vocab-shard local logits at the gathered logits' shapes
    (plus every verify logits length with warm_spec_logits_lengths)."""
    set_features(monkeypatch, VLLM_TPU_VERIFY_FUSED=True)
    s = _precompile_steps(monkeypatch, warm_lengths=warm_lengths)
    s._candidate_bounds = torch.tensor([0, 16], dtype=torch.int32)
    fused, candidate, local = [], [], []
    s._precompile_verify_fused = lambda logits, bonus, *rest: fused.append(
        (tuple(logits.shape), bonus.shape[0])
    )
    s._precompile_candidate_verify = lambda n, r, *rest: candidate.append((n, r))
    s.compute_selected_local_logits = lambda h, i: local.append(
        (tuple(h.shape), h.dtype, i.shape[0])
    )
    s.precompile(s.runner)
    # K=3, 8 requests: logits lengths up to 32; (32, 4) is unreachable
    # (4 requests give at most 16 positions).
    buckets = [(8, 4), (8, 8), (16, 4), (16, 8), (32, 8)]
    assert candidate == buckets
    assert fused == [((n, 16), r) for n, r in buckets]
    gathered = [(n, r) for n in (8, 16, 32, 64) for r in (4, 8)]
    # Length 8 is a num_reqs bucket, already warmed; 64 is past 32.
    lengths = [(16, 16), (32, 16), (64, 16), (32, 32), (64, 32)]
    assert local == [
        ((n, 8), torch.bfloat16, r)
        for n, r in gathered + (lengths if warm_lengths else [])
    ]


@pytest.mark.parametrize("drafter, fused", [(False, True), (True, False)])
def test_precompile_skips_without_an_async_drafter_or_a_verify_program(
    monkeypatch, drafter, fused
):
    set_features(monkeypatch, VLLM_TPU_VERIFY_FUSED=fused)
    s = _precompile_steps(monkeypatch)
    s.runner._is_async_drafter = drafter
    s._precompile_verify_fused = s._precompile_candidate_verify = (
        s.compute_selected_local_logits
    ) = lambda *a: pytest.fail("warmed")
    s.precompile(s.runner)


class _TpuOffsets:
    device = SimpleNamespace(type="tpu")

    def clone(self):
        return "scratch"


@pytest.mark.parametrize("folds", [False, True])
def test_candidate_verify_warmup_covers_each_program_variant(monkeypatch, folds):
    """`_precompile_candidate_verify` at one bucket: the plain program, and
    with the folds on the folded projection (hidden rows) at every read-offset
    slot-group set and every async seed key, plus the plain program with the
    folded scatter."""
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import main_features

    set_features(
        monkeypatch,
        VLLM_TPU_CANDIDATE_VERIFY_LOGITS=folds,
        VLLM_TPU_CANDIDATE_VERIFY_RO=folds,
        VLLM_TPU_CANDIDATE_VERIFY_SEED=folds,
    )
    monkeypatch.setattr(
        main_features,
        "_current",
        main_features.SharedFeatures(fused_read_offset_update=True),
    )
    monkeypatch.setattr(steps, "synchronize_tensors", lambda *a: None)
    seed_keys = [("ignored", "a"), ("ignored", "b")]
    s = _steps(
        model_config=SimpleNamespace(get_hidden_size=lambda: 8),
        _hidden_states_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        mamba_slot_read_offsets=_TpuOffsets(),
        _is_async_drafter=True,
        _async_drafter=_FolderDrafter(
            async_seed_warm_args=lambda n, r: seed_keys if (n, r) == (16, 4) else []
        ),
        _get_sampling_generator=lambda: None,
    )
    s._candidate_head = SimpleNamespace(num_embeddings_per_partition=32)
    s._ro_slot_group_shapes = lambda: {((6,), (6,))}
    calls = []

    def sample(local, md, start, end, gen, ro, hidden_rows, seed):
        calls.append(
            (
                None if local is None else tuple(local.shape),
                None if ro is None else (ro[0], [tuple(g.shape) for g in ro[1]]),
                None if hidden_rows is None else tuple(hidden_rows[0].shape),
                None if seed is None else seed[1:],
            )
        )
        assert tuple(md.draft_lengths.shape) == (4,)
        if seed is not None:
            assert seed[0] is md.draft_lengths
        return torch.zeros(1)

    s._sample_spec_verify_candidates = sample
    z = torch.zeros(16, dtype=torch.int32)
    s._precompile_candidate_verify(
        16, 4, z, torch.zeros(4, dtype=torch.int32), z, torch.zeros(4), z, z
    )
    ro = ("scratch", [(6,), (6,)])
    if not folds:
        assert calls == [((16, 32), None, None, None)]
        return
    assert calls == [
        ((16, 32), None, None, None),
        ((16, 32), ro, None, None),
        (None, ro, (16, 8), None),
        (None, ro, (16, 8), ("a",)),
        (None, ro, (16, 8), ("b",)),
    ]


def test_partial_request_indices_marks_short_rows_once_per_step():
    """The batch rows a step leaves short of their tokens (a partial prefill
    chunk); computed once per scheduler output and again for the next."""
    reqs = {
        "done": SimpleNamespace(num_computed_tokens=10, num_tokens=12),
        "part": SimpleNamespace(num_computed_tokens=0, num_tokens=100),
        "dec": SimpleNamespace(num_computed_tokens=50, num_tokens=51),
        "idle": SimpleNamespace(num_computed_tokens=0, num_tokens=9),
    }
    s = _steps(
        requests=reqs,
        input_batch=SimpleNamespace(
            req_ids=["done", "part", "dec", "idle"], num_reqs=3
        ),
    )
    first = SimpleNamespace(num_scheduled_tokens={"done": 2, "part": 64, "dec": 1})
    assert s._partial_request_indices(first) == [1]
    assert s.runner._partial_requests == (first, [1])
    # Same step: the cached rows, even if the inputs moved.
    reqs["dec"].num_tokens = 99
    assert s._partial_request_indices(first) == [1]
    # The next step recomputes: "dec" is now short of its 99 tokens and "part"
    # finishes.
    second = SimpleNamespace(num_scheduled_tokens={"done": 2, "part": 100, "dec": 1})
    assert s._partial_request_indices(second) == [2]
    assert s.runner._partial_requests == (second, [2])


def test_profiles_turn_on_the_shared_runner_features():
    """Every SharedFeatures field the reference runner copy implemented is
    mapped from a plan feature or always on."""
    fields = set(plan.SHARED_FEATURES) | set(plan.ALWAYS_SHARED_FEATURES)
    for name in (
        "sampling_params_reuse",
        "sampling_params_memo",
        "sampling_copies_whole",
        "spec_tail_compiled",
        "subst_fresh_ids",
        "subst_extract_fused",
        "seed_copies_late",
        "extract_after_forward",
        "host_token_lists",
        "pinned_token_copy",
        "steady_decode_metadata",
        "zero_padded_seq_lens",
        "warm_spec_logits_lengths",
        "direct_dispatch",
        "fused_read_offset_update",
        "spec_seed_rows_compiled",
        "draft_before_prev_copy_wait",
        "stage_timing_needs_sink",
    ):
        assert name in fields, name
    for name in plan.SHARED_FEATURES.values():
        assert name in plan.features(), name


# --- #2651: token padding mask upload skip -----------------------------------


def test_padding_mask_reuse_skips_unchanged_rows():
    state = SkipUnchangedTokenPaddingState.create(8, "cpu")
    state.update(3, 8)
    assert state.local_padding_mask.tolist() == [False] * 3 + [True] * 5
    state.local_padding_mask[0] = True  # a skipped write leaves this alone
    state.update(3, 8)
    assert state.local_padding_mask[0]
    state.update(2, 8)
    assert state.local_padding_mask.tolist() == [False] * 2 + [True] * 6
    state.update(3, 8)
    assert state.local_padding_mask.tolist() == [False] * 3 + [True] * 5


def _loaded_steps(state, driver=None, shared_driver=None):
    s = _steps(
        _pp_is_last=True,
        is_pooling_model=True,
        _token_padding_state=state,
        _megakernel=shared_driver,
    )
    with mock.patch(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.maybe_create",
        return_value=driver,
    ):
        s.on_load(s.runner)
    return s


def test_on_load_keeps_the_driver_off_the_runner_megakernel_slot():
    """`runner._megakernel` is the shared megakernel adapter's slot: the
    runner's capture, forward and KV budget, and the worker, call it with that
    adapter's interface. This directory's driver stays on the adapter, and
    the shared one is dropped (one driver per runner)."""
    calls = []
    driver = SimpleNamespace(
        bind_and_warmup=lambda runner: calls.append("bind"),
        try_forward=lambda runner, *a, **k: (True, "h"),
    )
    s = _loaded_steps(None, driver=driver, shared_driver=object())
    assert s._megakernel is driver
    assert s.runner._megakernel is None
    s.before_capture(s.runner)
    assert calls == ["bind"]
    inputs = ForwardInputs(input_ids=None, positions=torch.zeros(1))
    assert s.try_forward(s.runner, inputs) == ("h", None)


@pytest.mark.parametrize("with_state", [False, True])
def test_on_load_swaps_in_the_skipping_padding_state(with_state):
    mask = torch.zeros(8, dtype=torch.bool)
    state = (
        token_padding.TokenPaddingState(local_padding_mask=mask) if with_state else None
    )
    try:
        s = _loaded_steps(state)
        got = s.runner._token_padding_state
        if with_state:
            assert isinstance(got, SkipUnchangedTokenPaddingState)
            assert got.local_padding_mask is mask
            assert token_padding._padding_state is got
        else:
            assert got is None
    finally:
        token_padding.set_padding_state(None)


def test_on_load_keeps_the_sequence_parallel_rank_of_the_padding_state():
    """With sequence-parallel MoE the runner's state carries this rank's TP
    rank and size, which the MoE padding mask reads."""
    shared = token_padding.TokenPaddingState.create(
        8, "cpu", sequence_parallel_rank=1, sequence_parallel_size=2
    )
    try:
        got = _loaded_steps(shared).runner._token_padding_state
        assert isinstance(got, SkipUnchangedTokenPaddingState)
        assert got.sequence_parallel_rank is shared.sequence_parallel_rank
        assert got.sequence_parallel_size == 2
    finally:
        token_padding.set_padding_state(None)


def test_on_load_preserves_device_qsl_mask(monkeypatch):
    set_features(
        monkeypatch,
        VLLM_TPU_TOKEN_PADDING_REUSE=True,
        VLLM_TPU_MTP_DRAFT_PADDING_MASK=False,
    )
    state = token_padding.TokenPaddingState.create(16, "cpu", use_device_qsl_mask=True)

    def _fail_copy(*_args, **_kwargs):
        raise AssertionError("unexpected H2D copy on local_padding_mask")

    state.local_padding_mask.copy_ = _fail_copy  # type: ignore[method-assign]
    try:
        got = _loaded_steps(state).runner._token_padding_state
        assert isinstance(got, SkipUnchangedTokenPaddingState)
        assert got.use_device_qsl_mask is True
        got.update(3, 16)
        got.update_from_device(3, 16, lambda: torch.zeros(16, dtype=torch.bool))
        got.update(0, 16)
    finally:
        token_padding.set_padding_state(None)


def test_on_load_rejects_device_qsl_mask_with_mtp_draft_padding_mask(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_MTP_DRAFT_PADDING_MASK=True)
    state = token_padding.TokenPaddingState.create(16, "cpu", use_device_qsl_mask=True)
    try:
        with pytest.raises(
            NotImplementedError, match="VLLM_TPU_MTP_DRAFT_PADDING_MASK"
        ):
            _loaded_steps(state)
    finally:
        token_padding.set_padding_state(None)


def test_on_load_keeps_the_shared_padding_state_without_reuse(monkeypatch):
    set_features(
        monkeypatch,
        VLLM_TPU_TOKEN_PADDING_REUSE=False,
        VLLM_TPU_PREFLAT_FWD_ARGS=False,
        VLLM_TPU_MTP_DRAFT_PADDING_MASK=False,
    )
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(8, dtype=torch.bool)
    )
    try:
        s = _loaded_steps(state)
        assert s.runner._token_padding_state is state
    finally:
        token_padding.set_padding_state(None)


@pytest.mark.parametrize("preflat", ["0", "1"])
@pytest.mark.parametrize("reuse", ["0", "1"])
def test_padding_state_switches_keep_the_shared_mask_values(
    monkeypatch, preflat, reuse
):
    """VLLM_TPU_PREFLAT_FWD_ARGS / TOKEN_PADDING_REUSE / the draft's
    update_from_device (VLLM_TPU_MTP_DRAFT_PADDING_MASK): after every write the
    mask holds what the shared state's write would hold."""
    set_features(
        monkeypatch,
        VLLM_TPU_PREFLAT_FWD_ARGS=preflat == "1",
        VLLM_TPU_TOKEN_PADDING_REUSE=reuse == "1",
    )
    state = SkipUnchangedTokenPaddingState.create(128, "cpu")
    ref = token_padding.TokenPaddingState.create(128, "cpu")
    plan_steps = [(3, 8), (3, 8), (2, 16), (100, 128), (3, 8), (5, 64), (5, 64)]
    for i, (valid, padded) in enumerate(plan_steps):
        if i % 2:

            def device_mask(v=valid, p=padded):
                host = torch.zeros(128, dtype=torch.bool)
                host[v:p] = True
                return host

            state.update_from_device(valid, padded, device_mask)
        else:
            state.update(valid, padded)
        ref.update(valid, padded)
        assert torch.equal(
            state.get_local_padding_mask(padded), ref.local_padding_mask[:padded]
        )


# --- VLLM_TPU_MAMBA_TAIL_FOLD: prefill checkpoint units ------------------------


def _tail_fold_kv_cache_config(
    *, alignments=(64, 64), block_sizes=(256, 256), hash_block_size=1024
):
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    groups = [
        KVCacheGroupSpec(
            ["attn.0"],
            FullAttentionSpec(
                block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
            ),
        )
    ]
    for gid, (alignment, block_size) in enumerate(zip(alignments, block_sizes)):
        groups.append(
            KVCacheGroupSpec(
                [f"gdn.{gid}"],
                MambaSpec(
                    block_size=block_size,
                    shapes=((3, 768), (4, 128, 128)),
                    dtypes=(torch.bfloat16, torch.float32),
                    mamba_cache_mode="align",
                    num_speculative_blocks=1,
                    num_prefill_checkpoint_blocks=0 if alignment is None else 1,
                    prefill_checkpoint_alignment=alignment,
                ),
            )
        )
    config = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    config.hash_block_size = hash_block_size
    config.cache_hit_alignment_tokens = hash_block_size
    return config


def _tail_fold_steps(monkeypatch, *, enabled=True, lookahead=0):
    set_features(monkeypatch, VLLM_TPU_MAMBA_TAIL_FOLD=enabled)
    monkeypatch.setattr(steps, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    return _steps(
        _prefill_ckpt_units=None,
        max_num_reqs=4,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(use_eagle_block_drop=lambda: True),
            num_hash_lookahead_tokens=lookahead,
        ),
    )


@pytest.mark.parametrize("lookahead", [0, 4])
def test_tail_fold_places_the_checkpoints_with_the_engine_core_units(
    monkeypatch, lookahead
):
    from vllm_torchtpu.gdn_pool_layout import PrefillCheckpointUnits

    s = _tail_fold_steps(monkeypatch, lookahead=lookahead)
    s.on_kv_cache_config(s.runner, _tail_fold_kv_cache_config())
    assert s.runner._prefill_ckpt_units == PrefillCheckpointUnits(
        hash_block_size=1024,
        cache_hit_alignment_tokens=1024,
        mamba_block_size=512,  # the Mamba block across the PCP group
        alignment=64,
        # Dropped with the EAGLE block unless the hash looks ahead.
        drop_eagle_block=not lookahead,
        num_hash_lookahead_tokens=lookahead,
    )
    offsets = s.runner._prefill_ckpt_offsets_cpu
    assert offsets.shape == (4,) and offsets.dtype == torch.int32


def _shared_units(monkeypatch, config, lookahead):
    """What the shared `TPUModelRunner._init_prefill_checkpoint_units` places
    for `config` with its gate (`prefill_checkpoint_enabled`) open, or the
    ValueError it raises."""
    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setattr(tpu_runner, "prefill_checkpoint_enabled", lambda _c: True)
    monkeypatch.setattr(
        tpu_runner, "get_pcp_group", lambda: SimpleNamespace(world_size=2)
    )
    runner = SimpleNamespace(
        max_num_reqs=4,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(use_eagle_block_drop=lambda: True),
            num_hash_lookahead_tokens=lookahead,
        ),
    )
    try:
        TPUModelRunner._init_prefill_checkpoint_units(runner, config)
    except ValueError as e:
        return str(e)
    return runner._prefill_ckpt_units, runner._prefill_ckpt_offsets_cpu


@pytest.mark.parametrize("lookahead", [0, 4])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"alignments": (None, None)},
        {"alignments": (64, 128)},
        {"block_sizes": (256, 512)},
        {"hash_block_size": None},
    ],
    ids=["placed", "no_blocks", "alignments", "block_sizes", "no_hash_block"],
)
def test_tail_fold_units_match_the_shared_method(monkeypatch, kwargs, lookahead):
    """The tail fold places checkpoints with the shared method's body past its
    gate (copied into the folder): for each config the two give the same
    units and offsets buffer, or the same error. A change to the shared units
    that the copy misses fails here."""
    want = _shared_units(monkeypatch, _tail_fold_kv_cache_config(**kwargs), lookahead)
    s = _tail_fold_steps(monkeypatch, lookahead=lookahead)
    s.runner._prefill_ckpt_offsets_cpu = None
    try:
        s.on_kv_cache_config(s.runner, _tail_fold_kv_cache_config(**kwargs))
    except ValueError as e:
        assert str(e) == want
        return
    assert not isinstance(want, str), want
    units, offsets = want
    assert s.runner._prefill_ckpt_units == units
    got = s.runner._prefill_ckpt_offsets_cpu
    if offsets is None:
        assert got is None
    else:
        assert (got.shape, got.dtype) == (offsets.shape, offsets.dtype)


@pytest.mark.parametrize("case", ["off", "no_checkpoint_blocks", "already_set"])
def test_tail_fold_leaves_the_units_alone(monkeypatch, case):
    s = _tail_fold_steps(monkeypatch, enabled=case != "off")
    config = _tail_fold_kv_cache_config(
        alignments=(None, None) if case == "no_checkpoint_blocks" else (64, 64)
    )
    if case == "already_set":
        s.runner._prefill_ckpt_units = "shared"
    s.on_kv_cache_config(s.runner, config)
    assert s.runner._prefill_ckpt_units == ("shared" if case == "already_set" else None)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"alignments": (64, 128)}, "one alignment and block size"),
        ({"block_sizes": (256, 512)}, "one alignment and block size"),
        ({"hash_block_size": None}, "hash_block_size and cache_hit_alignment"),
    ],
)
def test_tail_fold_rejects_checkpoints_it_cannot_place(monkeypatch, kwargs, match):
    s = _tail_fold_steps(monkeypatch)
    with pytest.raises(ValueError, match=match):
        s.on_kv_cache_config(s.runner, _tail_fold_kv_cache_config(**kwargs))
    assert s.runner._prefill_ckpt_units is None
