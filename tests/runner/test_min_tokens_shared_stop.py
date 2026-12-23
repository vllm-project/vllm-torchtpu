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
"""CPU parity, fallback, and precompile tests for tpu_min_tokens_shared_stop_where."""

from __future__ import annotations

import contextlib
import functools
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import (
    plain_step_runner,
    run_sample_tokens,
)
from vllm import SamplingParams

from vllm_torchtpu.additional_config_flags import (
    MIN_TOKENS_SHARED_STOP_WHERE_KEY,
    additional_config_bool,
)
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import min_tokens, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_runner(
    *,
    synthetic: bool = False,
    min_tokens_shared_stop_where: bool = False,
    max_draft_tokens: int = 3,
) -> SimpleNamespace:
    spec_config = SimpleNamespace(
        num_speculative_tokens=max_draft_tokens,
        rejection_sample_method="synthetic" if synthetic else "strict",
        synthetic_acceptance_rates=[0.5] * max_draft_tokens if synthetic else None,
    )
    runner = SimpleNamespace(
        device="cpu",
        _hidden_states_dtype=torch.float32,
        _min_tokens_shared_stop_where=min_tokens_shared_stop_where,
        speculative_config=spec_config,
        rejection_sampler=rs.RejectionSampler(spec_config, torch.device("cpu")),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        _free_h2d_sources={},
        _apply_temperature=lambda logits, temps: logits
        / torch.where(temps == 0.0, 1.0, temps),
        _sampler_applies_topk_topp=lambda: False,
        _build_padded_sampling_params=lambda _s, _e, logits: (
            torch.full((logits.shape[0], 1), 0.7),
            torch.zeros((logits.shape[0], 1), dtype=torch.int32),
            torch.ones((logits.shape[0], 1)),
        ),
        _sampler_topk_candidates=lambda *_args: 0,
        _greedy_sample=lambda x: torch.argmax(x, dim=-1, keepdim=True),
        _gather_spec_draft_probs=lambda *_args: None,
    )
    for name in (
        "_sample_spec_verify_chunk",
        "_sample_chunk_logits",
        "_mask_min_tokens",
        "spec_bonus_and_target_logits",
        "spec_bonus_and_target_tokens",
        "spec_gather_bonus_and_target_logits",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
    runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(runner)
    return runner


def _make_md(draft_lengths: list[int], draft_tokens: list[int]) -> SimpleNamespace:
    offsets = np.cumsum([0, *(n + 1 for n in draft_lengths)])
    target_idx = []
    bonus_idx = []
    seg_ids = []
    grp_ids = []
    for req_idx, n in enumerate(draft_lengths):
        start = int(offsets[req_idx])
        target_idx.extend(range(start, start + n))
        bonus_idx.append(start + n)
        seg_ids.extend([req_idx] * n)
        grp_ids.extend(range(n))
    return SimpleNamespace(
        draft_token_ids=torch.tensor(draft_tokens, dtype=torch.int32),
        draft_lengths=torch.tensor(draft_lengths, dtype=torch.int32),
        draft_lengths_cpu=np.array(draft_lengths, dtype=np.int32),
        target_logits_indices=torch.tensor(target_idx, dtype=torch.int32),
        bonus_logits_indices=torch.tensor(bonus_idx, dtype=torch.int32),
        segment_ids=torch.tensor(seg_ids, dtype=torch.int64),
        group_indices=torch.tensor(grp_ids, dtype=torch.int32),
    )


def _tracker_state(
    entries: list[tuple[str, int, int, list[int], bool]],
) -> min_tokens.MinTokensState:
    tracker = min_tokens.MinTokensTracker()
    req_to_idx: dict[str, int] = {}
    outputs: dict[str, int] = {}
    for idx, (req_id, min_toks, num_out, stop_ids, structured) in enumerate(entries):
        params = SamplingParams(min_tokens=min_toks, stop_token_ids=stop_ids)
        if structured:
            params.structured_outputs = object()  # type: ignore[assignment]
        tracker.add(req_id, params)
        req_to_idx[req_id] = idx
        outputs[req_id] = num_out
    return tracker.batch_state(req_to_idx, lambda rid: outputs[rid])


def test_flag_defaults_off() -> None:
    assert TPUModelRunner._min_tokens_shared_stop_where is False
    assert additional_config_bool(None, MIN_TOKENS_SHARED_STOP_WHERE_KEY) is False


def test_extract_shared_stop_set_contracts() -> None:
    valid = np.array(
        [
            [2, 5, 2, 2, 2, 2, 2, 2],
            [-1, -1, -1, -1, -1, -1, -1, -1],
            [2, 5, 2, 2, 2, 2, 2, 2],
        ],
        dtype=np.int32,
    )
    restore_off = np.zeros(3, dtype=np.bool_)
    out = min_tokens.extract_shared_stop_set(valid, restore_off, vocab_size=8)
    assert out is not None
    active, shared = out
    assert active.dtype == np.bool_
    assert shared.dtype == np.int32
    assert active.flags.c_contiguous and shared.flags.c_contiguous
    assert active.tolist() == [True, False, True]
    assert shared.tolist() == [2, 5, 2, 2, 2, 2, 2, 2]

    # restore=True rejected
    assert (
        min_tokens.extract_shared_stop_set(
            valid, np.array([False, False, True]), vocab_size=8
        )
        is None
    )
    # width != 8 rejected
    assert (
        min_tokens.extract_shared_stop_set(
            np.tile(valid, (1, 2)), restore_off, vocab_size=8
        )
        is None
    )
    # heterogeneous stop sets rejected
    hetero = valid.copy()
    hetero[2, 1] = 6
    assert min_tokens.extract_shared_stop_set(hetero, restore_off, vocab_size=8) is None
    # mixed -1 in active row rejected
    mixed_neg = valid.copy()
    mixed_neg[0, 7] = -1
    assert (
        min_tokens.extract_shared_stop_set(mixed_neg, restore_off, vocab_size=8) is None
    )
    # out-of-vocab id rejected
    assert min_tokens.extract_shared_stop_set(valid, restore_off, vocab_size=5) is None
    # non-int32 dtype rejected
    assert (
        min_tokens.extract_shared_stop_set(
            valid.astype(np.int64), restore_off, vocab_size=8
        )
        is None
    )
    # all inactive rejected
    all_inactive = np.full((2, 8), -1, dtype=np.int32)
    assert (
        min_tokens.extract_shared_stop_set(
            all_inactive, np.zeros(2, dtype=np.bool_), vocab_size=8
        )
        is None
    )
    # empty table rejected
    assert (
        min_tokens.extract_shared_stop_set(
            np.empty((0, 8), dtype=np.int32),
            np.empty((0,), dtype=np.bool_),
            vocab_size=8,
        )
        is None
    )


@pytest.mark.parametrize("synthetic", [False, True], ids=["strict", "synthetic"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_shared_stop_where_matches_scatter_and_stages_h2d(
    synthetic: bool,
    dtype: torch.dtype,
) -> None:
    # r0: rows 0..3 (active only on rows 0..1 because min_tokens=5, num_out=3).
    # r1: rows 4..5 (all active, same stop ids).
    logits = torch.tensor(
        [
            [0.0, 5.0, 4.0, 4.0, 1.0, 5.0, 2.0, 0.0],  # stop 1/5 masked -> tie 2,3
            [1.0, 9.0, 0.0, 0.0, 2.0, 8.0, 3.0, 3.0],  # stop 1/5 masked -> tie 6,7
            [0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # inactive: keep stop 1
            [0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 2.0, 0.0],  # bonus r0 inactive: keep stop 5
            [0.0, 8.0, 0.0, 0.0, 0.0, 9.0, 0.0, 4.0],  # active: pick 7
            [2.0, 8.0, 2.0, 0.0, 0.0, 7.0, 1.0, 0.0],  # active bonus: tie 0,2
        ],
        dtype=dtype,
    )
    snapshot = logits.clone()
    md = _make_md([3, 1], [2, 6, 1, 7])
    min_toks = _tracker_state(
        [
            ("r0", 5, 3, [5, 1], False),
            ("r1", 10, 0, [1, 5], False),
        ]
    )

    def run(enabled: bool) -> tuple[torch.Tensor, int, int]:
        runner = _make_runner(synthetic=synthetic, min_tokens_shared_stop_where=enabled)
        dense_spy = MagicMock(wraps=runner.spec_bonus_and_target_logits)
        masked_spy = MagicMock(wraps=min_tokens.spec_bonus_and_target_argmax_masked)
        runner.spec_bonus_and_target_logits = dense_spy
        gen = torch.Generator(device="cpu").manual_seed(99)
        with (
            patch.object(min_tokens, "spec_bonus_and_target_argmax_masked", masked_spy),
            torch.compiler.set_stance("force_eager"),
        ):
            out = runner._sample_spec_verify_chunk(
                logits,
                md,
                grammar_output=None,
                scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
                cur_start_idx=0,
                cur_end_idx=2,
                all_greedy=True,
                sampling_generator=gen,
                min_toks=min_toks,
            )
        if enabled:
            assert len(runner._unfenced_h2d_sources) == 2
            active_host, _ = runner._unfenced_h2d_sources[0]
            ids_host, _ = runner._unfenced_h2d_sources[1]
            assert active_host.shape == (6,) and active_host.dtype == torch.bool
            assert ids_host.shape == (8,) and ids_host.dtype == torch.int32
            assert active_host.tolist() == [True, True, False, False, True, True]
        return out, dense_spy.call_count, masked_spy.call_count

    ref_out, *ref_counts = run(False)
    opt_out, *opt_counts = run(True)

    assert ref_counts == [1, 0]
    assert opt_counts == [0, 1]
    assert torch.equal(opt_out, ref_out)
    assert torch.equal(logits, snapshot)


@pytest.mark.parametrize(
    ("vocab_size", "descending", "expected_tokens"),
    [
        # all 8 slots masked -> all -inf -> argmax 0 matches drafts [0, 0, 0]
        (8, False, [0, 0, 0, 0]),
        # descending logits -> argmax 8 rejects draft 0 -> [8, -1, -1, -1]
        (9, True, [8, -1, -1, -1]),
    ],
    ids=["all_neginf_vocab8", "descending_vocab9"],
)
def test_shared_stop_where_masks_every_stop_slot(
    vocab_size: int,
    descending: bool,
    expected_tokens: list[int],
) -> None:
    logits = (
        torch.arange(vocab_size - 1, -1, -1, dtype=torch.float32)
        if descending
        else torch.arange(vocab_size, dtype=torch.float32)
    ).repeat(4, 1)
    md = _make_md([3], [0, 0, 0])
    min_toks = _tracker_state([("r0", 10, 0, [0, 1, 2, 3, 4, 5, 6, 7], False)])

    def run(enabled: bool) -> tuple[torch.Tensor, int]:
        runner = _make_runner(min_tokens_shared_stop_where=enabled)
        masked_spy = MagicMock(wraps=min_tokens.spec_bonus_and_target_argmax_masked)
        with (
            patch.object(min_tokens, "spec_bonus_and_target_argmax_masked", masked_spy),
            torch.compiler.set_stance("force_eager"),
        ):
            out = runner._sample_spec_verify_chunk(
                logits,
                md,
                grammar_output=None,
                scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
                cur_start_idx=0,
                cur_end_idx=1,
                all_greedy=True,
                sampling_generator=None,
                min_toks=min_toks,
            )
        return out, masked_spy.call_count

    ref_out, ref_count = run(False)
    opt_out, opt_count = run(True)

    assert ref_count == 0
    assert opt_count == 1
    assert torch.equal(opt_out, ref_out)
    assert opt_out[0].tolist() == expected_tokens


@pytest.mark.parametrize(
    "case",
    [
        "heterogeneous",
        "restore",
        "wide",
        "disallowed",
        "non_greedy",
        "grammar",
        "processor",
    ],
)
def test_shared_stop_where_fallbacks(case: str) -> None:
    logits = torch.zeros(6, 16, dtype=torch.float32)
    logits[:, 1] = 5.0
    logits[:, 4] = 2.0
    md = _make_md([3, 1], [4, 4, 4, 4])

    def build_case(enabled: bool):
        runner = _make_runner(min_tokens_shared_stop_where=enabled)
        allow_shared = True
        all_greedy = True
        grammar_output = None
        processors: tuple[object, ...] = ()
        if case == "heterogeneous":
            min_toks = _tracker_state(
                [("r0", 10, 0, [1], False), ("r1", 10, 0, [2], False)]
            )
        elif case == "restore":
            min_toks = _tracker_state(
                [("r0", 10, 0, [1], True), ("r1", 10, 0, [1], True)]
            )
        elif case == "wide":
            min_toks = _tracker_state([("r0", 10, 0, list(range(9)), False)])
        elif case == "disallowed":
            min_toks = _tracker_state([("r0", 10, 0, [1], False)])
            allow_shared = False
        elif case == "non_greedy":
            min_toks = _tracker_state([("r0", 10, 0, [1], False)])
            all_greedy = False
        elif case == "grammar":
            min_toks = _tracker_state([("r0", 10, 0, [1], False)])
            grammar_output = object()
            runner.structured_decoding_manager = SimpleNamespace(
                mask_spec_logits=lambda t, b, *_args: (t, b)
            )
        else:
            min_toks = _tracker_state([("r0", 10, 0, [1], False)])
            processors = (
                SimpleNamespace(
                    prepare_logits=lambda t, b, d, *_args: (t, b, d),
                    finish=lambda _out: None,
                ),
            )
        return runner, min_toks, allow_shared, all_greedy, grammar_output, processors

    ref_runner, ref_mt, ref_allow, ref_greedy, ref_gram, ref_proc = build_case(False)
    with torch.compiler.set_stance("force_eager"):
        ref_out = ref_runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=ref_gram,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=ref_greedy,
            sampling_generator=torch.Generator().manual_seed(7),
            min_toks=ref_mt,
            processors=ref_proc,  # type: ignore[arg-type]
            allow_shared_stop_mask=ref_allow,
        )

    runner, min_toks, allow_shared, all_greedy, grammar_output, processors = build_case(
        True
    )
    dense_spy = MagicMock(wraps=runner.spec_bonus_and_target_logits)
    gather_spy = MagicMock(wraps=runner.spec_gather_bonus_and_target_logits)
    masked_spy = MagicMock(wraps=min_tokens.spec_bonus_and_target_argmax_masked)
    runner.spec_bonus_and_target_logits = dense_spy
    runner.spec_gather_bonus_and_target_logits = gather_spy

    with (
        patch.object(min_tokens, "spec_bonus_and_target_argmax_masked", masked_spy),
        torch.compiler.set_stance("force_eager"),
    ):
        out = runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=grammar_output,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=all_greedy,
            sampling_generator=torch.Generator().manual_seed(7),
            min_toks=min_toks,
            processors=processors,  # type: ignore[arg-type]
            allow_shared_stop_mask=allow_shared,
        )

    assert masked_spy.call_count == 0
    if case in ("non_greedy", "grammar", "processor"):
        assert gather_spy.call_count == 1
        assert dense_spy.call_count == 0
    else:
        assert dense_spy.call_count == 1
    assert torch.equal(out, ref_out)
    if case == "wide":
        # Wide stop set (0..8) masks both token 1 and draft token 4 -> rejects to 9.
        assert out[0].tolist() == [9, -1, -1, -1]
    elif case in ("heterogeneous", "restore", "disallowed"):
        # Row 0 (request r0) is below min_tokens and masks stop token 1 -> picks 4.
        assert out[0].tolist() == [4, 4, 4, 4]


@pytest.mark.parametrize("needs_logprobs", [False, True])
def test_sample_tokens_gates_shared_stop_where_on_logprobs(
    needs_logprobs: bool,
) -> None:
    logits = torch.zeros(4, 16, dtype=torch.float32)
    logits[:, 3] = 5.0
    logits[:, 5] = 2.0
    runner = plain_step_runner(logits)
    runner._min_tokens_shared_stop_where = True
    runner._min_tokens.add("r0", SamplingParams(min_tokens=6, stop_token_ids=[3]))
    runner.requests["r0"] = SimpleNamespace(
        req_id="r0",
        num_computed_tokens=0,
        num_tokens=1,
        output_token_ids=[0],
        prompt_token_ids=None,
    )
    runner.input_batch.req_output_token_ids = [runner.requests["r0"].output_token_ids]
    md = _make_md([3], [5, 5, 5])
    md.final_logits_indices = torch.arange(logits.shape[0], dtype=torch.int32)
    runner.execute_model_state.spec_decode_metadata_list = [md]
    spec_config = SimpleNamespace(
        method="ngram",
        num_speculative_tokens=3,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner.speculative_config = spec_config
    runner.rejection_sampler = rs.RejectionSampler(spec_config, torch.device("cpu"))
    runner.spec_logprob_row_tokens = TPUModelRunner.spec_logprob_row_tokens.__get__(
        runner
    )
    runner.gather_logprobs = TPUModelRunner.gather_logprobs.__get__(runner)
    runner._sample_spec_verify_chunk = TPUModelRunner._sample_spec_verify_chunk.__get__(
        runner
    )
    runner._gather_spec_draft_probs = lambda *_args: None
    runner.spec_bonus_and_target_logits = (
        TPUModelRunner.spec_bonus_and_target_logits.__get__(runner)
    )
    runner.spec_gather_bonus_and_target_logits = (
        TPUModelRunner.spec_gather_bonus_and_target_logits.__get__(runner)
    )
    if needs_logprobs:
        runner.input_batch.max_num_logprobs = 1
        runner.input_batch.num_logprobs = {"r0": 1}

    masked_spy = MagicMock(wraps=min_tokens.spec_bonus_and_target_argmax_masked)
    with patch.object(min_tokens, "spec_bonus_and_target_argmax_masked", masked_spy):
        output = run_sample_tokens(runner)

    assert masked_spy.call_count == (0 if needs_logprobs else 1)
    assert output.sampled_token_ids == [[5, 5, 5, 5]]


def test_masked_helper_fx_graph_has_no_scatter_or_reshape() -> None:
    logits = torch.randn(4, 32, dtype=torch.float32)
    bonus_idx = torch.tensor([3], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2], dtype=torch.int32)
    active = torch.tensor([True, False, True, False], dtype=torch.bool)
    stop_ids = torch.tensor([1, 5, 1, 1, 1, 1, 1, 1], dtype=torch.int32)

    captured: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, _inputs):
        captured.append(gm)
        return gm

    orig = min_tokens.spec_bonus_and_target_argmax_masked.__wrapped__
    compiled = torch.compile(orig, backend=backend, fullgraph=True, dynamic=False)
    torch._dynamo.reset()
    try:
        bonus_out, target_out = compiled(
            logits, bonus_idx, target_idx, active, stop_ids
        )
    finally:
        torch._dynamo.reset()

    assert len(captured) == 1
    ops = [
        str(n.target)
        for n in captured[0].graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    assert not any("scatter" in op or "reshape" in op or "view" in op for op in ops), (
        ops
    )
    ref_bonus, ref_target = orig(logits, bonus_idx, target_idx, active, stop_ids)
    assert torch.equal(bonus_out, ref_bonus)
    assert torch.equal(target_out, ref_target)


@pytest.mark.parametrize(
    ("flag_enabled", "dp_size", "enable_ep", "expect_enabled", "expect_warning"),
    [
        pytest.param(True, 2, True, False, True, id="dp2-ep-disables-warns"),
        pytest.param(True, 1, True, True, False, id="dp1-ep-keeps-enabled"),
        pytest.param(True, 2, False, True, False, id="dp2-no-ep-keeps-enabled"),
        pytest.param(False, 2, True, False, False, id="flag-off-no-warning"),
    ],
)
def test_init_min_tokens_shared_stop_where_disables_under_dp_lockstep(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    flag_enabled: bool,
    dp_size: int,
    enable_ep: bool,
    expect_enabled: bool,
    expect_warning: bool,
) -> None:
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
        ),
        _min_tokens_shared_stop_where=False,
    )
    runner._dp_lockstep_enabled = TPUModelRunner._dp_lockstep_enabled.__get__(runner)
    vllm_config = SimpleNamespace(
        additional_config={MIN_TOKENS_SHARED_STOP_WHERE_KEY: flag_enabled}
    )
    with caplog.at_level(logging.WARNING, logger=tpu_runner.logger.name):
        TPUModelRunner._init_min_tokens_shared_stop_where(
            runner,  # type: ignore[arg-type]
            vllm_config,  # type: ignore[arg-type]
        )

    assert runner._min_tokens_shared_stop_where is expect_enabled
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    if expect_warning:
        assert len(warnings) == 1
        assert MIN_TOKENS_SHARED_STOP_WHERE_KEY in warnings[0]
        assert "lockstep" in warnings[0].lower()
    else:
        assert warnings == []


@pytest.mark.parametrize(
    ("enabled", "dp_lockstep"),
    [
        pytest.param(False, False, id="off"),
        pytest.param(True, False, id="on"),
        pytest.param(True, True, id="on-dp-lockstep"),
    ],
)
@pytest.mark.parametrize("rejection_sample_method", ["strict", "synthetic"])
def test_precompile_warms_shared_stop_masked_helper(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    dp_lockstep: bool,
    rejection_sample_method: str,
) -> None:
    monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)

    is_synthetic = rejection_sample_method == "synthetic"
    spec_config = SimpleNamespace(
        num_speculative_tokens=3,
        rejection_sample_method=rejection_sample_method,
        synthetic_acceptance_rates=[0.5, 0.5, 0.5] if is_synthetic else None,
    )
    real_sampler = rs.RejectionSampler(spec_config, torch.device("cpu"))
    rs_calls: list[dict[str, object]] = []

    class _SamplerSpy:
        synthetic_mode = real_sampler.synthetic_mode

        def __call__(self, *args, **kwargs):
            rs_calls.append(kwargs)
            return real_sampler(*args, **kwargs)

    runner = SimpleNamespace(
        _is_async_drafter=True,
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if dp_lockstep else 1,
            enable_expert_parallel=dp_lockstep,
        ),
        speculative_config=spec_config,
        rejection_sampler=_SamplerSpy(),
        num_tokens_paddings=[8, 16],
        num_reqs_paddings=[4],
        max_num_reqs=4,
        vocab_size=16,
        _greedy_head_owner=None,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _topk_candidate_blocks=lambda: 0,
        drafter=None,
    )
    runner._dp_lockstep_enabled = TPUModelRunner._dp_lockstep_enabled.__get__(runner)
    TPUModelRunner._init_min_tokens_shared_stop_where(
        runner,  # type: ignore[arg-type]
        SimpleNamespace(additional_config={MIN_TOKENS_SHARED_STOP_WHERE_KEY: enabled}),  # type: ignore[arg-type]
    )
    assert runner._min_tokens_shared_stop_where is (enabled and not dp_lockstep)
    runner._max_spec_verify_len = functools.partial(
        TPUModelRunner._max_spec_verify_len, runner
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    runner._spec_verify_warm_pairs = functools.partial(
        TPUModelRunner._spec_verify_warm_pairs, runner
    )
    expected_pairs = runner._spec_verify_warm_pairs()
    assert expected_pairs == [(8, 4), (16, 4)]

    masked_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_masked = min_tokens.spec_bonus_and_target_argmax_masked

    def spy_masked(*args, **kwargs):
        masked_calls.append((args[3], args[4]))
        return orig_masked(*args, **kwargs)

    monkeypatch.setattr(min_tokens, "spec_bonus_and_target_argmax_masked", spy_masked)
    runner.spec_bonus_and_target_logits = (
        TPUModelRunner.spec_bonus_and_target_logits.__get__(runner)
    )
    runner.spec_gather_bonus_and_target_logits = (
        TPUModelRunner.spec_gather_bonus_and_target_logits.__get__(runner)
    )

    with torch.compiler.set_stance("force_eager"):
        TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]

    argmax_calls = [kw for kw in rs_calls if kw.get("target_argmax") is not None]
    assert len(argmax_calls) == len(masked_calls)
    if enabled and not dp_lockstep:
        assert len(masked_calls) == len(expected_pairs) == 2
        assert sorted(active_rows.shape[0] for active_rows, _ in masked_calls) == [
            8,
            16,
        ]
        for active_rows, shared_stop_ids in masked_calls:
            assert active_rows.dtype == torch.bool and active_rows.ndim == 1
            assert shared_stop_ids.dtype == torch.int32
            assert shared_stop_ids.shape == (8,)
        for kw in argmax_calls:
            assert kw["target_logits"] is None
            assert kw["target_argmax"] is not None
            assert (kw["accept_u"] is not None) is is_synthetic
    else:
        assert len(masked_calls) == 0
