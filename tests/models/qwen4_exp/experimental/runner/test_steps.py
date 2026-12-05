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

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

# TODO(DRZDONG): drop this guard once #2608, #4212, #3566, #4192 are on main. Until then
# the shared code this module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.runner.model_adapters import ModelHooks  # noqa: F401
    from vllm_torchtpu.spec_decode.utils import DraftColumns  # noqa: F401
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #4212, #3566, #4192 (not on main yet)",
        allow_module_level=True,
    )

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.models.qwen4_exp.experimental import plan
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.errors import (
    MegakernelSetupError,
)
from vllm_torchtpu.models.qwen4_exp.experimental.runner import steps
from vllm_torchtpu.models.qwen4_exp.experimental.runner.steps import (
    RunnerSteps,
    SkipUnchangedTokenPaddingState,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
    VocabShardLogits,
)
from vllm_torchtpu.runner import model_adapters
from vllm_torchtpu.runner.model_adapters import ForwardInputs, VerifyChunk
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.fixture(autouse=True)
def _served_padding_flags(monkeypatch):
    """The served c1-c32 token padding switch the padding tests follow."""
    set_features(monkeypatch, VLLM_TPU_TOKEN_PADDING_REUSE=True)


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


def test_init_sets_the_runner_state_the_tier_reads():
    s = _steps()
    assert s.runner._megakernel is None
    assert s.runner.warmup_done is False
    assert s._candidate_bounds is None


def test_capture_hooks_bind_the_megakernel_then_mark_warmup_done():
    calls = []
    s = _steps()
    s.runner._megakernel = SimpleNamespace(bind_and_warmup=calls.append)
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
    s.runner._megakernel = SimpleNamespace(
        try_forward=lambda runner, *a, **k: (True, out)
    )
    inputs = ForwardInputs(input_ids=None, positions=torch.zeros(1))
    got = s.try_forward(s.runner, inputs)
    assert got == (out if isinstance(out, tuple) else ("h", None))
    s.runner._megakernel = SimpleNamespace(
        try_forward=lambda runner, *a, **k: (False, None)
    )
    assert s.try_forward(s.runner, inputs) is None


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
    drafter = SimpleNamespace(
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


def test_verify_chunk_leaves_cpu_and_greedy_chunks_to_the_runner(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_VERIFY_FUSED=True)
    s = _steps()
    assert s.sample_verify_chunk(s.runner, _chunk(torch.zeros(4, 8))) is None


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


def _loaded_steps(state):
    s = _steps(
        _pp_is_last=True,
        is_pooling_model=True,
        _token_padding_state=state,
    )
    with mock.patch(
        "vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.maybe_create",
        return_value=None,
    ):
        s.on_load(s.runner)
    return s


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
