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
"""Tests for the per-chunk sampling helpers of ``TPUModelRunner``."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.runner import min_tokens, spec_verify_argmax, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

NEG_INF = float("-inf")


@pytest.fixture(autouse=True)
def _eager_kernels():
    """Run the ``@torch.compile(backend="tpu")`` helpers eagerly on CPU."""
    with torch.compiler.set_stance("force_eager"):
        yield


def _runner(
    *, all_greedy: bool = True, spec_k: int | None = None, synthetic: bool = False
) -> SimpleNamespace:
    """Sampling at temp 0.7 with top-k 2; strict or synthetic verify."""
    spec_config = (
        None
        if spec_k is None
        else SimpleNamespace(
            num_speculative_tokens=spec_k,
            rejection_sample_method="synthetic" if synthetic else "strict",
            synthetic_acceptance_rates=[0.5] * spec_k if synthetic else None,
        )
    )
    runner = SimpleNamespace(
        vllm_config=None,
        input_batch=SimpleNamespace(
            req_ids=["r0"], all_greedy=all_greedy, no_top_k=True, no_top_p=True
        ),
        speculative_config=spec_config,
        rejection_sampler=(
            None
            if spec_config is None
            else RejectionSampler(spec_config, torch.device("cpu"))
        ),
        _stage_timing=MagicMock(),
        drafter=None,
        # The state `stage_h2d_upload` uses for the min_tokens stop table.
        device=torch.device("cpu"),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
        _greedy_sample=lambda x: torch.argmax(x, dim=-1, keepdim=True),
        _sampler_topk_candidates=lambda *_args: 0,
        _build_padded_sampling_params=lambda _start, _end, logits: (
            torch.full((logits.shape[0], 1), 0.7),
            torch.full((logits.shape[0], 1), 2, dtype=torch.int32),
            torch.ones((logits.shape[0], 1)),
        ),
    )
    for fn in (
        TPUModelRunner._sample_chunk_logits,
        TPUModelRunner._sample_plain_chunk,
        TPUModelRunner._sample_spec_verify_chunk,
        TPUModelRunner._gather_spec_draft_probs,
        TPUModelRunner._mask_min_tokens,
        TPUModelRunner._apply_temperature,
        TPUModelRunner._sampler_applies_topk_topp,
        TPUModelRunner.spec_bonus_and_target_tokens,
        TPUModelRunner.spec_gather_bonus_and_target_logits,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))
    runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(runner)
    return runner


def _below_min_tokens(stop_token: int) -> min_tokens.MinTokensState:
    """Batch row 0 is a request with no output yet, below ``min_tokens=10``."""
    tracker = min_tokens.MinTokensTracker()
    tracker.add("r0", SamplingParams(min_tokens=10, stop_token_ids=[stop_token]))
    return tracker.batch_state({"r0": 0}, lambda _req_id: 0)


@pytest.mark.parametrize("all_greedy", [True, False], ids=["greedy", "sampled"])
@pytest.mark.parametrize("is_spec_step", [False, True], ids=["plain", "spec_step"])
def test_plain_chunk_masks_then_samples(is_spec_step: bool, all_greedy: bool) -> None:
    runner = _runner(all_greedy=all_greedy)
    grammar_calls: list[str] = []

    def block_99(logits: torch.Tensor) -> torch.Tensor:
        out = logits.clone()
        out[0, 99] = NEG_INF
        return out

    def mask_logits(logits, _grammar_output, _start, _end):
        grammar_calls.append("plain")
        return block_99(logits)

    def mask_spec_logits(target, logits, _grammar_output, spec_tokens, *_args):
        grammar_calls.append(f"spec:{spec_tokens}")
        return target, block_99(logits)

    runner.structured_decoding_manager = SimpleNamespace(
        mask_logits=mask_logits, mask_spec_logits=mask_spec_logits
    )
    # Row 0 prefers token 99 (grammar-blocked), then the stop token 12 (below
    # min_tokens), then token 40; every other logit is far below token 40, so
    # sampling picks it too.
    raw = torch.full((4, 128), -20.0)
    raw[0, 99], raw[0, 12], raw[0, 40] = 20.0, 9.0, 6.0

    selected, logprob_logits = runner._sample_plain_chunk(
        raw.clone(),
        cur_start_idx=0,
        cur_end_idx=1,
        top_tokens=False,
        all_greedy=all_greedy,
        sampling_generator=torch.Generator().manual_seed(0),
        grammar_output=object(),
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={"r0": [5]}),
        is_spec_step=is_spec_step,
        min_toks=_below_min_tokens(12),
    )

    assert int(selected[0, 0]) == 40
    assert grammar_calls == ["spec:{'r0': [5]}" if is_spec_step else "plain"]
    # Logprobs see the grammar mask but not the min_tokens mask.
    assert logprob_logits[0, 99].item() == NEG_INF
    assert logprob_logits[0, 12].item() == 9.0
    assert logprob_logits[0, 40].item() == 6.0


def test_plain_chunk_top_tokens_returns_the_greedy_tokens() -> None:
    runner = _runner()
    tokens = torch.tensor([[30], [0], [0], [0]])

    def sample(min_toks: min_tokens.MinTokensState):
        return runner._sample_plain_chunk(
            tokens,
            cur_start_idx=0,
            cur_end_idx=1,
            top_tokens=True,
            all_greedy=True,
            sampling_generator=None,
            grammar_output=None,
            scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
            is_spec_step=False,
            min_toks=min_toks,
        )

    selected, logprob_values = sample({})
    assert selected is tokens and logprob_values is tokens
    # _greedy_top_tokens_this_step keeps a step with a request below min_tokens
    # on the full logits, so the top-tokens path never sees one.
    with pytest.raises(AssertionError):
        sample(_below_min_tokens(12))


def _verify_md(drafts: list[int], pad_tokens: int = 4, pad_reqs: int = 4):
    """One request with ``drafts``; rows 0..n-1 are targets, row n is its bonus."""
    n = len(drafts)
    pad = pad_tokens - n
    return SimpleNamespace(
        draft_token_ids=torch.tensor(drafts + [0] * pad, dtype=torch.int32),
        draft_lengths=torch.tensor([n] + [0] * (pad_reqs - 1), dtype=torch.int32),
        draft_lengths_cpu=np.array([n]),
        target_logits_indices=torch.tensor(
            list(range(n)) + [0] * pad, dtype=torch.int32
        ),
        bonus_logits_indices=torch.tensor(
            [n] + [0] * (pad_reqs - 1), dtype=torch.int32
        ),
        segment_ids=torch.tensor([0] * n + [1] * pad, dtype=torch.int64),
        group_indices=torch.tensor(list(range(n)) + [0] * pad, dtype=torch.int32),
    )


@pytest.mark.parametrize("mode", ["greedy", "top_tokens", "random"])
def test_spec_verify_chunk_accepts_drafts_and_samples_the_bonus(mode: str) -> None:
    runner = _runner(all_greedy=mode != "random", spec_k=2)
    gathered = MagicMock(side_effect=runner.spec_gather_bonus_and_target_logits)
    runner.spec_gather_bonus_and_target_logits = gathered
    # The target rows prefer the drafts 30 and 31 and the bonus row 32, far above
    # every other logit, so sampling at temperature 0.7 agrees with greedy.
    logits = torch.full((4, 128), -20.0)
    for row, tok in enumerate((30, 31, 32)):
        logits[row, tok] = 6.0
    values = torch.argmax(logits, -1, keepdim=True) if mode == "top_tokens" else logits

    with patch.object(
        spec_verify_argmax,
        "spec_bonus_and_target_argmax",
        side_effect=spec_verify_argmax.spec_bonus_and_target_argmax,
    ) as fused:
        out = runner._sample_spec_verify_chunk(
            values,
            _verify_md([30, 31]),
            None,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            1,
            mode != "random",
            torch.Generator().manual_seed(0),
            mode == "top_tokens",
            {},
        )

    assert out[0].tolist() == [30, 31, 32]
    # Only an all-greedy chunk on the full logits takes the fused verify prelude.
    expected_preludes = {"greedy": (1, 0), "top_tokens": (0, 0), "random": (0, 1)}
    assert (fused.call_count, gathered.call_count) == expected_preludes[mode]


@pytest.mark.parametrize("all_greedy", [True, False], ids=["greedy", "random"])
def test_spec_verify_chunk_applies_grammar_then_min_tokens(all_greedy: bool) -> None:
    runner = _runner(all_greedy=all_greedy, spec_k=2)
    seen_by_grammar: list[float] = []

    def mask_spec_logits(target, bonus, *_args):
        # The grammar runs first: it still sees the stop token's logit.
        seen_by_grammar.append(bonus[0, 12].item())
        bonus = bonus.clone()
        bonus[0, 32] = NEG_INF
        return target, bonus

    runner.structured_decoding_manager = SimpleNamespace(
        mask_spec_logits=mask_spec_logits,
    )
    # The bonus row prefers token 32 (grammar-blocked), then the stop token 12
    # (below min_tokens), then token 33.
    logits = torch.full((4, 128), -20.0)
    logits[0, 30] = logits[1, 31] = 6.0
    logits[2, 32], logits[2, 12], logits[2, 33] = 7.0, 6.5, 6.0

    out = runner._sample_spec_verify_chunk(
        logits,
        _verify_md([30, 31]),
        object(),
        SimpleNamespace(scheduled_spec_decode_tokens={"r0": [30, 31]}),
        0,
        1,
        all_greedy,
        torch.Generator().manual_seed(0),
        False,
        _below_min_tokens(12),
    )

    assert out[0].tolist() == [30, 31, 33]
    assert seen_by_grammar == [6.5]


def _two_request_verify_md(drafts: tuple[int, int]):
    """Requests with one draft each: logits rows target 0, bonus 1, target 2,
    bonus 3; two padding draft slots belong to padding request 2."""
    return SimpleNamespace(
        draft_token_ids=torch.tensor([*drafts, 0, 0], dtype=torch.int32),
        draft_lengths=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        draft_lengths_cpu=np.array([1, 1]),
        target_logits_indices=torch.tensor([0, 2, 0, 0], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([1, 3, 0, 0], dtype=torch.int32),
        segment_ids=torch.tensor([0, 1, 2, 2], dtype=torch.int64),
        group_indices=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
    )


def _verify(runner, logits, md, start, end, *, all_greedy=False):
    return runner._sample_spec_verify_chunk(
        logits,
        md,
        None,
        SimpleNamespace(scheduled_spec_decode_tokens={}),
        start,
        end,
        all_greedy,
        torch.Generator().manual_seed(0),
        False,
        {},
    )


def test_spec_verify_chunks_verify_against_their_own_draft_probs() -> None:
    """Probabilistic DSpark drafting: each verify chunk hands its own
    requests to the drafter's gather_draft_probs, and the q it returns is the
    rejection sampler's draft_probs."""
    runner = _runner(all_greedy=False, spec_k=1)
    runner.input_batch.req_ids = ["r0", "r1", "r2"]
    sampler = runner.rejection_sampler
    runner.rejection_sampler = MagicMock(side_effect=lambda **kw: sampler(**kw))
    runner.rejection_sampler.synthetic_mode = False
    vocab = 128

    def one_hot(token: int) -> torch.Tensor:
        return torch.nn.functional.one_hot(torch.tensor(token), vocab).float()

    # Chunk 0 (r0, r1). r0 drafted 30 from q(30) = 1e-9, below its target
    # p(30) ~ 6e-7 (logit 0 against token 40's 10, at temperature 0.7), so
    # min(1, p / q) accepts it; verified as one-hot it is rejected for 40.
    # r1 drafted 31 from a one-hot q, which its target accepts.
    q0 = torch.full((4, vocab), 1.0 / vocab)
    q0[0] = one_hot(40) * (1 - 1e-9)
    q0[0, 30] = 1e-9
    q0[1] = one_hot(31)
    logits0 = torch.full((4, vocab), -20.0)
    logits0[0, 30], logits0[0, 40] = 0.0, 10.0
    logits0[1, 50] = logits0[2, 31] = logits0[3, 51] = 10.0
    # Chunk 1 (r2) drafted 32 from a one-hot q.
    q1 = torch.full((4, vocab), 1.0 / vocab)
    q1[0] = one_hot(32)
    logits1 = torch.full((4, vocab), -20.0)
    logits1[0, 32] = logits1[1, 52] = 10.0

    gathers = []
    q_by_chunk = [q0, q1]

    def gather_draft_probs(req_ids, draft_lengths_cpu, segment_ids, group_indices):
        gathers.append(
            (req_ids, draft_lengths_cpu.tolist(), segment_ids, group_indices)
        )
        return q_by_chunk[len(gathers) - 1]

    drafter = object.__new__(DSparkProposer)
    drafter.probabilistic = True
    drafter.gather_draft_probs = gather_draft_probs
    runner.drafter = drafter

    md0, md1 = _two_request_verify_md((30, 31)), _verify_md([32])
    out0 = _verify(runner, logits0, md0, 0, 2)
    out1 = _verify(runner, logits1, md1, 2, 3)

    # Each chunk's own requests, and its metadata's device indices.
    assert [g[:2] for g in gathers] == [(["r0", "r1"], [1, 1]), (["r2"], [1])]
    for (*_, segment_ids, group_indices), md in zip(gathers, (md0, md1)):
        assert segment_ids is md.segment_ids
        assert group_indices is md.group_indices
    calls = runner.rejection_sampler.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["draft_probs"] is q0
    assert calls[1].kwargs["draft_probs"] is q1
    assert out0[:2].tolist() == [[30, 50], [31, 51]]
    assert out1[0].tolist() == [32, 52]

    # The same chunk verified as one-hot (no q) rejects r0's draft.
    drafter.probabilistic = False
    out0 = _verify(runner, logits0, _two_request_verify_md((30, 31)), 0, 2)
    assert calls[-1].kwargs["draft_probs"] is None
    assert out0[:2].tolist() == [[40, -1], [31, 51]]


def test_all_greedy_spec_verify_chunk_gathers_no_draft_probs() -> None:
    """A step whose batch is all greedy after a probabilistic draft step (its
    sampled requests finished) verifies as one-hot, so it gathers no q."""
    runner = _runner(all_greedy=True, spec_k=1)
    runner.input_batch.req_ids = ["r0", "r1"]
    sampler = runner.rejection_sampler
    runner.rejection_sampler = MagicMock(side_effect=lambda **kw: sampler(**kw))
    runner.rejection_sampler.synthetic_mode = False
    drafter = object.__new__(DSparkProposer)
    drafter.probabilistic = True
    drafter.gather_draft_probs = MagicMock(return_value=torch.zeros(4, 128))
    runner.drafter = drafter
    logits = torch.full((4, 128), -20.0)
    logits[0, 30] = logits[1, 50] = logits[2, 31] = logits[3, 51] = 10.0

    out = _verify(
        runner, logits, _two_request_verify_md((30, 31)), 0, 2, all_greedy=True
    )

    drafter.gather_draft_probs.assert_not_called()
    assert runner.rejection_sampler.call_args.kwargs["draft_probs"] is None
    assert out[:2].tolist() == [[30, 50], [31, 51]]


def test_spec_verify_chunk_skips_fused_verify_for_probabilistic_drafter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``tpu_verify_fused=True``, a probabilistic DSpark drafter skips
    ``_sample_spec_verify_chunk_fused`` and uses the separate path that gathers
    ``draft_probs``; a non-probabilistic drafter still takes the fused path."""
    from vllm_torchtpu.additional_config_flags import VERIFY_FUSED_KEY

    warn = MagicMock()
    monkeypatch.setattr(tpu_runner.logger, "warning_once", warn)

    fake_tpu_device = SimpleNamespace(type="tpu")
    real_rand = torch.rand

    def _cpu_rand(*args, **kwargs):
        if kwargs.get("device") is fake_tpu_device:
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return real_rand(*args, **kwargs)

    monkeypatch.setattr(torch, "rand", _cpu_rand)

    class _FakeTpuLogits(torch.Tensor):
        @property
        def device(self) -> SimpleNamespace:  # type: ignore[override]
            return fake_tpu_device

    def _make_runner(probabilistic: bool, *, fused: bool = True):
        runner = _runner(all_greedy=False, spec_k=1)
        runner.vllm_config = SimpleNamespace(
            additional_config={VERIFY_FUSED_KEY: fused}
        )
        runner.input_batch.req_ids = ["r0", "r1"]
        sampler = runner.rejection_sampler
        runner.rejection_sampler = MagicMock(side_effect=lambda **kw: sampler(**kw))
        runner.rejection_sampler.synthetic_mode = False
        runner._sample_spec_verify_chunk_fused = MagicMock(
            return_value=torch.tensor([[99, 98], [97, 96]], dtype=torch.int32)
        )
        drafter = object.__new__(DSparkProposer)
        drafter.probabilistic = probabilistic
        drafter.gather_draft_probs = MagicMock(return_value=torch.full((4, 128), 0.25))
        runner.drafter = drafter
        return runner

    # Probabilistic drafter: must NOT take fused verify; must gather draft_probs.
    prob_runner = _make_runner(probabilistic=True)
    logits_prob = torch.full((4, 128), -20.0)
    logits_prob[0, 30] = logits_prob[1, 50] = 10.0
    logits_prob[2, 31] = logits_prob[3, 51] = 10.0
    _verify(
        prob_runner,
        logits_prob.as_subclass(_FakeTpuLogits),
        _two_request_verify_md((30, 31)),
        0,
        2,
        all_greedy=False,
    )
    prob_runner._sample_spec_verify_chunk_fused.assert_not_called()
    prob_runner.drafter.gather_draft_probs.assert_called_once()
    assert prob_runner.rejection_sampler.call_args.kwargs["draft_probs"] is not None
    warn.assert_called_once()
    warn_msg = warn.call_args.args[0] % warn.call_args.args[1:]
    assert VERIFY_FUSED_KEY in warn_msg
    assert "probabilistic" in warn_msg
    warn.reset_mock()

    # Flag off on TPU with a non-probabilistic drafter: must NOT take fused verify
    # and must NOT warn.
    off_runner = _make_runner(probabilistic=False, fused=False)
    _verify(
        off_runner,
        logits_prob.as_subclass(_FakeTpuLogits),
        _two_request_verify_md((30, 31)),
        0,
        2,
        all_greedy=False,
    )
    off_runner._sample_spec_verify_chunk_fused.assert_not_called()
    assert not tpu_runner._verify_fused_enabled(
        SimpleNamespace(additional_config={VERIFY_FUSED_KEY: False}),
        prob_runner.drafter,
    )
    warn.assert_not_called()

    # Non-probabilistic drafter with flag on: takes the fused verify path on TPU
    # without warning.
    det_runner = _make_runner(probabilistic=False)
    out = _verify(
        det_runner,
        logits_prob.as_subclass(_FakeTpuLogits),
        _two_request_verify_md((30, 31)),
        0,
        2,
        all_greedy=False,
    )
    det_runner._sample_spec_verify_chunk_fused.assert_called_once()
    det_runner.drafter.gather_draft_probs.assert_not_called()
    warn.assert_not_called()
    assert out.tolist() == [[99, 98], [97, 96]]


# Per-chunk processor hooks (``chunk_processors``).


def _grammar_blocking(token: int) -> SimpleNamespace:
    """A structured-decoding stub whose grammar masks ``token`` in row 0."""

    def block(logits: torch.Tensor) -> torch.Tensor:
        out = logits.clone()
        out[0, token] = NEG_INF
        return out

    def mask_logits(logits, *_args):
        return block(logits)

    def mask_spec_logits(target, logits, *_args):
        return target, block(logits)

    return SimpleNamespace(
        mask_logits=mask_logits,
        mask_spec_logits=mask_spec_logits,
    )


class _PlainRecorder:
    """Records every hook call; ``apply`` writes ``value`` to column ``col``."""

    def __init__(self, name: str, col: int, value: float, events: list[str]):
        self.name, self.col, self.value, self.events = name, col, value, events

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        # The grammar (99) and min_tokens (12) masks, then column 50 as the
        # previous processor left it.
        seen = tuple(logits[0, c].item() for c in (99, 12, 50))
        self.events.append(f"{self.name}.apply{seen}")
        out = logits.clone()
        out[0, self.col] = self.value
        return out

    def override_top_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.events.append(f"{self.name}.override:{int(token_ids[0, 0])}")
        return token_ids * 2 + int(self.value > 0)

    def on_sampled(self, token_ids: torch.Tensor) -> None:
        self.events.append(f"{self.name}.sampled:{int(token_ids[0, 0])}")


@pytest.mark.parametrize("all_greedy", [True, False], ids=["greedy", "sampled"])
@pytest.mark.parametrize("is_spec_step", [False, True], ids=["plain", "spec_step"])
def test_plain_chunk_processors_run_in_order_after_the_masks(
    is_spec_step: bool, all_greedy: bool
) -> None:
    runner = _runner(all_greedy=all_greedy)
    runner.structured_decoding_manager = _grammar_blocking(99)
    raw = torch.full((4, 128), -20.0)
    raw[0, 99], raw[0, 12], raw[0, 50], raw[0, 40] = 20.0, 9.0, -3.0, 6.0
    events: list[str] = []
    # p1 promotes token 50 over token 40; p2 masks it again.
    procs = [
        _PlainRecorder("p1", 50, 100.0, events),
        _PlainRecorder("p2", 50, NEG_INF, events),
    ]

    selected, logprob_logits = runner._sample_plain_chunk(
        raw.clone(),
        cur_start_idx=0,
        cur_end_idx=1,
        top_tokens=False,
        all_greedy=all_greedy,
        sampling_generator=torch.Generator().manual_seed(0),
        grammar_output=object(),
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={"r0": [5]}),
        is_spec_step=is_spec_step,
        min_toks=_below_min_tokens(12),
        processors=procs,
    )

    assert events == [
        f"p1.apply({NEG_INF}, {NEG_INF}, -3.0)",
        f"p2.apply({NEG_INF}, {NEG_INF}, 100.0)",
        "p1.sampled:40",
        "p2.sampled:40",
    ]
    assert int(selected[0, 0]) == 40
    # Logprobs see none of the processors.
    assert logprob_logits[0, 50].item() == -3.0


def test_plain_chunk_top_tokens_overrides_in_order_then_on_sampled() -> None:
    runner = _runner()
    events: list[str] = []
    procs = [
        _PlainRecorder("p1", 50, 100.0, events),
        _PlainRecorder("p2", 50, NEG_INF, events),
    ]

    selected, _ = runner._sample_plain_chunk(
        torch.tensor([[30], [0], [0], [0]]),
        cur_start_idx=0,
        cur_end_idx=1,
        top_tokens=True,
        all_greedy=True,
        sampling_generator=None,
        grammar_output=None,
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
        is_spec_step=False,
        min_toks={},
        processors=procs,
    )

    # Each processor rewrites the previous one's tokens; on_sampled then sees
    # the final tokens.
    assert events == [
        "p1.override:30",
        "p2.override:61",
        "p1.sampled:122",
        "p2.sampled:122",
    ]
    assert int(selected[0, 0]) == 122


class _SpecRecorder:
    """Records every hook call. Optionally rejects draft ``reject_draft``, or
    makes target row ``target[0]`` prefer token ``target[1]``, or makes the
    bonus row prefer token ``bonus``."""

    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        reject_draft: int | None = None,
        target: tuple[int, int] | None = None,
        bonus: int | None = None,
    ):
        self.name, self.events = name, events
        self.reject_draft, self.target, self.bonus = reject_draft, target, bonus

    def _drafts(self, draft_token_ids: torch.Tensor) -> torch.Tensor:
        if self.reject_draft is None:
            return draft_token_ids
        return torch.where(
            draft_token_ids == self.reject_draft, -1, draft_token_ids
        ).to(draft_token_ids.dtype)

    def prepare_logits(self, target_logits, bonus_logits, draft_token_ids, *_args):
        self.events.append(f"{self.name}.prepare_logits")
        if self.target is not None:
            target_logits = target_logits.clone()
            target_logits[self.target[0], self.target[1]] = 50.0
        if self.bonus is not None:
            bonus_logits = bonus_logits.clone()
            bonus_logits[0, self.bonus] = 50.0
        return target_logits, bonus_logits, self._drafts(draft_token_ids)

    def prepare_tokens(self, target_argmax, bonus_token_ids, draft_token_ids, *_args):
        self.events.append(f"{self.name}.prepare_tokens")
        if self.target is not None:
            target_argmax = target_argmax.clone()
            target_argmax[self.target[0]] = self.target[1]
        if self.bonus is not None:
            bonus_token_ids = bonus_token_ids.clone()
            bonus_token_ids[0] = self.bonus
        return target_argmax, bonus_token_ids, self._drafts(draft_token_ids)

    def finish(self, next_tokens: torch.Tensor) -> None:
        self.events.append(f"{self.name}.finish:{next_tokens[0].tolist()}")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"bonus": 33}, [30, 31, 33]),
        ({"target": (1, 34)}, [30, 34, -1]),
        ({"reject_draft": 31}, [30, 31, -1]),
    ],
    ids=["bonus_row", "target_row", "draft"],
)
@pytest.mark.parametrize("mode", ["greedy", "top_tokens", "random"])
def test_spec_verify_chunk_uses_what_the_processors_return(
    mode: str, change: dict, expected: list[int]
) -> None:
    runner = _runner(all_greedy=mode != "random", spec_k=2)
    gathered = MagicMock(side_effect=runner.spec_gather_bonus_and_target_logits)
    runner.spec_gather_bonus_and_target_logits = gathered
    logits = torch.full((4, 128), -20.0)
    for row, tok in enumerate((30, 31, 32)):
        logits[row, tok] = 6.0
    values = torch.argmax(logits, -1, keepdim=True) if mode == "top_tokens" else logits
    events: list[str] = []

    with patch.object(
        spec_verify_argmax,
        "spec_bonus_and_target_argmax",
        side_effect=spec_verify_argmax.spec_bonus_and_target_argmax,
    ) as fused:
        out = runner._sample_spec_verify_chunk(
            values,
            _verify_md([30, 31]),
            None,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            1,
            mode != "random",
            torch.Generator().manual_seed(0),
            mode == "top_tokens",
            {},
            [_SpecRecorder("p1", events), _SpecRecorder("p2", events, **change)],
        )

    assert out[0].tolist() == expected
    prepare = "prepare_tokens" if mode == "top_tokens" else "prepare_logits"
    assert events == [
        f"p1.{prepare}",
        f"p2.{prepare}",
        f"p1.finish:{expected}",
        f"p2.finish:{expected}",
    ]
    # A chunk with processors never takes the fused greedy verify prelude.
    assert fused.call_count == 0
    assert gathered.call_count == (0 if mode == "top_tokens" else 1)


@pytest.mark.parametrize("all_greedy", [True, False], ids=["greedy", "random"])
def test_spec_verify_chunk_processors_run_after_grammar_and_min_tokens(
    all_greedy: bool,
) -> None:
    runner = _runner(all_greedy=all_greedy, spec_k=2)
    runner.structured_decoding_manager = _grammar_blocking(32)
    # The bonus row prefers token 32 (grammar-blocked), then the stop token 12
    # (below min_tokens), then token 33.
    logits = torch.full((4, 128), -20.0)
    logits[0, 30] = logits[1, 31] = 6.0
    logits[2, 32], logits[2, 12], logits[2, 33] = 7.0, 6.5, 6.0
    seen: list[tuple[float, float]] = []

    class _Recorder(_SpecRecorder):
        def prepare_logits(self, target_logits, bonus_logits, *args):
            seen.append((bonus_logits[0, 32].item(), bonus_logits[0, 12].item()))
            return super().prepare_logits(target_logits, bonus_logits, *args)

    out = runner._sample_spec_verify_chunk(
        logits,
        _verify_md([30, 31]),
        object(),
        SimpleNamespace(scheduled_spec_decode_tokens={"r0": [30, 31]}),
        0,
        1,
        all_greedy,
        torch.Generator().manual_seed(0),
        False,
        _below_min_tokens(12),
        [_Recorder("p1", [], bonus=35)],
    )

    assert seen == [(NEG_INF, NEG_INF)]
    assert out[0].tolist() == [30, 31, 35]


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_padded_sampling_params_uploads_are_staged(
    logits_dtype: torch.dtype,
) -> None:
    """`_build_padded_sampling_params` fills three host tensors for the chunk
    and uploads each through `stage_h2d_upload`, which keeps it alive until a
    fence recorded after the upload has been waited on. On CPU an upload
    returns its host tensor, so each returned tensor is one held in
    `_unfenced_h2d_sources`."""
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vocab_size=100,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([0.5, 0.7, 0.9]),
            top_k_cpu_tensor=torch.tensor([5, 100, 7], dtype=torch.int32),
            top_p_cpu_tensor=torch.tensor([0.8, 0.9, 1.0]),
        ),
        _unfenced_h2d_sources=[],
        _registered_h2d_sources=set(),
    )

    params = TPUModelRunner._build_padded_sampling_params(
        runner, 1, 3, torch.zeros((4, 100), dtype=logits_dtype)
    )

    assert [id(t) for t in params] == [
        id(host) for host, _ in runner._unfenced_h2d_sources
    ]
    # Batch rows 1-2, padded to the chunk's 4 rows with neutral values; a
    # top-k at or above the vocabulary size means no top-k (0).
    temps_tensor = params[0]
    assert temps_tensor.dtype == torch.float32
    assert torch.equal(temps_tensor[0, 0], torch.tensor(0.7, dtype=torch.float32))
    temperatures, top_k, top_p = (t[:, 0].tolist() for t in params)
    assert temperatures == pytest.approx([0.7, 0.9, 1.0, 1.0])
    assert top_k == [0, 7, 0, 0]
    assert top_p == pytest.approx([0.9, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("synthetic", [False, True], ids=["strict", "synthetic"])
@pytest.mark.parametrize("use_min_tokens", [False, True], ids=["plain", "min_tokens"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_greedy_verify_argmax_first_matches_dense_reference(
    synthetic: bool,
    use_min_tokens: bool,
    dtype: torch.dtype,
) -> None:
    # r0 has 3 drafts (rows 0..2, bonus 3); r1 has 1 draft (row 4, bonus 5).
    # Include exact ties so tie-breaking parity is verified alongside normal rows.
    logits = torch.tensor(
        [
            [0.0, 4.0, 4.0, 1.0, 2.0, 0.0, 3.0, -1.0],  # tie at 1, 2
            [1.0, 0.0, 5.0, 2.0, 0.0, 3.0, 1.0, 0.0],  # argmax 2
            [0.0, 1.0, 0.0, 6.0, 6.0, 0.0, 2.0, 0.0],  # tie at 3, 4
            [0.0, 0.0, 0.0, 7.0, 0.0, 5.0, 2.0, 0.0],  # bonus r0: argmax 3
            [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # tie at 0, 1
            [0.0, 3.0, 1.0, 0.0, 5.0, 0.0, 0.0, 5.0],  # bonus r1: tie at 4, 7
        ],
        dtype=dtype,
    )
    snapshot = logits.clone()
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([1, 2, 0, 0], dtype=torch.int32),
        draft_lengths=torch.tensor([3, 1], dtype=torch.int32),
        draft_lengths_cpu=np.array([3, 1], dtype=np.int32),
        target_logits_indices=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([3, 5], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
    )
    min_toks = _below_min_tokens(1) if use_min_tokens else None
    runner = _runner(all_greedy=True, spec_k=3, synthetic=synthetic)

    # Reference dense-prelude verify: mask min_tokens, gather target_logits, call
    # RejectionSampler with target_logits instead of target_argmax.
    ref_gen = torch.Generator(device="cpu").manual_seed(1234)
    logits_ref = (
        runner._mask_min_tokens(
            logits,
            min_tokens.verify_logits_rows(min_toks, 0, md.draft_lengths_cpu.tolist()),
            min_toks,
        )
        if min_toks
        else logits
    )
    ref_bonus = torch.argmax(
        torch.index_select(logits_ref, 0, md.bonus_logits_indices), dim=-1
    )
    ref_target = torch.index_select(logits_ref, 0, md.target_logits_indices)
    ref_u = (
        torch.rand(
            md.draft_token_ids.shape,
            dtype=torch.float32,
            device=logits.device,
            generator=ref_gen,
        )
        if synthetic
        else None
    )
    ref_out = runner.rejection_sampler(
        draft_token_ids=md.draft_token_ids,
        num_draft_tokens=md.draft_lengths,
        target_logits=ref_target,
        bonus_token_ids=ref_bonus,
        segment_ids=md.segment_ids,
        group_indices=md.group_indices,
        max_draft_tokens=3,
        accept_u=ref_u,
    )

    opt_gen = torch.Generator(device="cpu").manual_seed(1234)
    with patch.object(
        spec_verify_argmax,
        "spec_bonus_and_target_argmax",
        wraps=spec_verify_argmax.spec_bonus_and_target_argmax,
    ) as argmax_spy:
        opt_out = runner._sample_spec_verify_chunk(
            logits,
            md,
            None,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            2,
            True,
            opt_gen,
            False,
            min_toks,
            (),
        )

    assert argmax_spy.call_count == 1
    assert torch.equal(opt_out, ref_out)
    assert torch.equal(logits, snapshot)


def test_helper_fx_graph_gathers_only_1d_token_ids() -> None:
    logits = torch.randn(4, 32, dtype=torch.float32)
    bonus_idx = torch.tensor([3], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2], dtype=torch.int32)
    captured: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, _inputs):
        captured.append(gm)
        return gm

    orig = spec_verify_argmax.spec_bonus_and_target_argmax.__wrapped__
    compiled = torch.compile(orig, backend=backend, fullgraph=True, dynamic=False)
    torch._dynamo.reset()
    try:
        with torch.compiler.set_stance("default"):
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
