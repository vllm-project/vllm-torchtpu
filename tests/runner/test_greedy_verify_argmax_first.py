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
"""CPU parity, fallback, FX graph, and precompile tests for spec_verify_argmax."""

from __future__ import annotations

import contextlib
import functools
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import min_tokens, spec_verify_argmax, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_runner(
    *,
    synthetic: bool = False,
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


def _min_tokens_state(stop_ids: list[int]) -> min_tokens.MinTokensState:
    tracker = min_tokens.MinTokensTracker()
    tracker.add("r0", SamplingParams(min_tokens=10, stop_token_ids=stop_ids))
    return tracker.batch_state({"r0": 0}, lambda _req_id: 0)


def _dense_greedy_reference(
    runner: SimpleNamespace,
    logits: torch.Tensor,
    md: SimpleNamespace,
    min_toks: min_tokens.MinTokensState | None,
    gen: torch.Generator,
) -> torch.Tensor:
    logits_ref = logits
    if min_toks:
        logits_ref = runner._mask_min_tokens(
            logits_ref,
            min_tokens.verify_logits_rows(min_toks, 0, md.draft_lengths_cpu.tolist()),
            min_toks,
        )
    bonus_token_ids = torch.argmax(
        torch.index_select(logits_ref, 0, md.bonus_logits_indices), dim=-1
    )
    target_logits = torch.index_select(logits_ref, 0, md.target_logits_indices)
    accept_u = (
        torch.rand(
            md.draft_token_ids.shape,
            dtype=torch.float32,
            device=logits.device,
            generator=gen,
        )
        if runner.rejection_sampler.synthetic_mode
        else None
    )
    return runner.rejection_sampler(
        draft_token_ids=md.draft_token_ids,
        num_draft_tokens=md.draft_lengths,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=md.segment_ids,
        group_indices=md.group_indices,
        max_draft_tokens=runner.speculative_config.num_speculative_tokens,
        accept_u=accept_u,
    )


@pytest.mark.parametrize("synthetic", [False, True], ids=["strict", "synthetic"])
@pytest.mark.parametrize("use_min_tokens", [False, True], ids=["plain", "min_tokens"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_greedy_verify_argmax_first_matches_dense_reference(
    synthetic: bool,
    use_min_tokens: bool,
    dtype: torch.dtype,
) -> None:
    # Include exact ties so tie-breaking parity is verified alongside normal rows.
    logits = torch.tensor(
        [
            [0.0, 4.0, 4.0, 1.0, 2.0, 0.0, 3.0, -1.0],  # tie at 1, 2
            [1.0, 0.0, 5.0, 2.0, 0.0, 3.0, 1.0, 0.0],  # argmax 2
            [0.0, 1.0, 0.0, 6.0, 6.0, 0.0, 2.0, 0.0],  # tie at 3, 4
            [0.0, 0.0, 0.0, 7.0, 0.0, 5.0, 2.0, 0.0],  # bonus req 0: argmax 3
            [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # tie at 0, 1
            [0.0, 3.0, 1.0, 0.0, 5.0, 0.0, 0.0, 5.0],  # bonus req 1: tie at 4, 7
        ],
        dtype=dtype,
    )
    logits_snapshot = logits.clone()
    md = _make_md([3, 1], [1, 2, 0, 0])
    min_toks = _min_tokens_state([1, 3]) if use_min_tokens else None

    runner = _make_runner(synthetic=synthetic)
    ref_gen = torch.Generator(device="cpu").manual_seed(1234)
    opt_gen = torch.Generator(device="cpu").manual_seed(1234)
    with (
        patch.object(
            spec_verify_argmax,
            "spec_bonus_and_target_argmax",
            wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
        ) as argmax_spy,
        torch.compiler.set_stance("force_eager"),
    ):
        ref_out = _dense_greedy_reference(runner, logits, md, min_toks, ref_gen)
        opt_out = runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            sampling_generator=opt_gen,
            top_tokens=False,
            min_toks=min_toks,
            processors=(),
        )

    assert argmax_spy.call_count == 1
    assert torch.equal(opt_out, ref_out)
    assert torch.equal(logits, logits_snapshot)


def test_fallbacks_bypass_argmax_first() -> None:
    logits = torch.zeros(6, 8, dtype=torch.float32)
    logits[:, 2] = 3.0
    md = _make_md([3, 1], [2, 2, 2, 2])

    # Non-greedy fallback
    runner = _make_runner()
    gather_spy = MagicMock(wraps=runner.spec_gather_bonus_and_target_logits)
    runner.spec_gather_bonus_and_target_logits = gather_spy
    with (
        patch.object(
            spec_verify_argmax,
            "spec_bonus_and_target_argmax",
            wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
        ) as argmax_spy,
        torch.compiler.set_stance("force_eager"),
    ):
        runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(7),
        )
    assert argmax_spy.call_count == 0
    assert gather_spy.call_count == 1

    # Grammar fallback
    runner = _make_runner()
    runner.structured_decoding_manager = SimpleNamespace(
        mask_spec_logits=lambda t, b, *_args: (t, b)
    )
    with (
        patch.object(
            spec_verify_argmax,
            "spec_bonus_and_target_argmax",
            wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
        ) as argmax_spy,
        torch.compiler.set_stance("force_eager"),
    ):
        runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=object(),
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            sampling_generator=None,
        )
    assert argmax_spy.call_count == 0

    # Processor fallback
    runner = _make_runner()
    proc = SimpleNamespace(
        prepare_logits=lambda t, b, d, *_args: (t, b, d),
        finish=lambda _out: None,
    )
    with (
        patch.object(
            spec_verify_argmax,
            "spec_bonus_and_target_argmax",
            wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
        ) as argmax_spy,
        torch.compiler.set_stance("force_eager"),
    ):
        runner._sample_spec_verify_chunk(
            logits,
            md,
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            sampling_generator=None,
            processors=(proc,),
        )
    assert argmax_spy.call_count == 0

    # top_tokens path bypasses argmax_first
    runner = _make_runner()
    tokens_spy = MagicMock(wraps=runner.spec_bonus_and_target_tokens)
    runner.spec_bonus_and_target_tokens = tokens_spy
    with (
        patch.object(
            spec_verify_argmax,
            "spec_bonus_and_target_argmax",
            wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
        ) as argmax_spy,
        torch.compiler.set_stance("force_eager"),
    ):
        runner._sample_spec_verify_chunk(
            torch.zeros(6, 1, dtype=torch.int64),
            md,
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=True,
            sampling_generator=None,
            top_tokens=True,
        )
    assert argmax_spy.call_count == 0
    assert tokens_spy.call_count == 1


def test_helper_fx_graph_gathers_only_1d_token_ids() -> None:
    logits = torch.randn(4, 32, dtype=torch.float32)
    bonus_idx = torch.tensor([3], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2], dtype=torch.int32)

    captured: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, _inputs):
        captured.append(gm)
        return gm

    orig = spec_verify_argmax.spec_bonus_and_target_argmax.__wrapped__
    compiled = torch.compile(orig, backend=backend, dynamic=False)
    torch._dynamo.reset()
    try:
        bonus_out, target_out = compiled(logits, bonus_idx, target_idx)
    finally:
        torch._dynamo.reset()

    assert len(captured) == 1
    call_nodes = [
        n for n in captured[0].graph.nodes if n.op in ("call_function", "call_method")
    ]
    argmax_nodes = [n for n in call_nodes if "argmax" in str(n.target)]
    select_nodes = [n for n in call_nodes if "index_select" in str(n.target)]
    assert len(argmax_nodes) == 1
    assert len(select_nodes) == 2
    assert all(n.args[0] is argmax_nodes[0] for n in select_nodes)
    assert bonus_out.shape == (1,) and bonus_out.dtype == torch.int64
    assert target_out.shape == (3,) and target_out.dtype == torch.int64
    ref_bonus, ref_target = orig(logits, bonus_idx, target_idx)
    assert torch.equal(bonus_out, ref_bonus)
    assert torch.equal(target_out, ref_target)


def test_precompile_warms_argmax_first_and_dense_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)

    spec_config = SimpleNamespace(
        num_speculative_tokens=3,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner = SimpleNamespace(
        _is_async_drafter=True,
        speculative_config=spec_config,
        rejection_sampler=rs.RejectionSampler(spec_config, torch.device("cpu")),
        num_tokens_paddings=[8],
        num_reqs_paddings=[2],
        max_num_reqs=2,
        vocab_size=16,
        _greedy_head_owner=None,
        _hidden_states_dtype=torch.float32,
        device="cpu",
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _topk_candidate_blocks=lambda: 0,
        drafter=None,
    )
    runner._max_spec_verify_len = functools.partial(
        TPUModelRunner._max_spec_verify_len, runner
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    runner._spec_verify_warm_pairs = functools.partial(
        TPUModelRunner._spec_verify_warm_pairs, runner
    )
    calls: list[str] = []
    rs_calls: list[bool] = []
    orig_rs = runner.rejection_sampler

    def wrapped_rs(**kwargs):
        rs_calls.append(kwargs.get("target_logits") is None)
        return orig_rs(**kwargs)

    runner.rejection_sampler = wrapped_rs
    runner.rejection_sampler.synthetic_mode = False

    orig_argmax = spec_verify_argmax.spec_bonus_and_target_argmax

    def spy_argmax(*args, **kwargs):
        calls.append("spec_bonus_and_target_argmax")
        return orig_argmax(*args, **kwargs)

    monkeypatch.setattr(spec_verify_argmax, "spec_bonus_and_target_argmax", spy_argmax)

    orig_gather = TPUModelRunner.spec_gather_bonus_and_target_logits

    def spy_gather(self_arg, *args, **kwargs):
        calls.append("spec_gather_bonus_and_target_logits")
        return orig_gather(self_arg, *args, **kwargs)

    runner.spec_gather_bonus_and_target_logits = functools.partial(spy_gather, runner)

    with torch.compiler.set_stance("force_eager"):
        TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]

    assert calls.count("spec_bonus_and_target_argmax") == 1
    assert calls.count("spec_gather_bonus_and_target_logits") == 1
    assert rs_calls.count(True) == 1
    assert rs_calls.count(False) == 3
