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
"""The runner hands the non-greedy verify to a model's spec_verify_sampler."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.runner import spec_verify_sampler as svs
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

K = 3
VOCAB = 64


class _Recorder:
    def __init__(self):
        self.calls: list[svs.SpecVerifyInputs] = []
        self.precompiles: list[tuple[svs.SpecVerifyInputs, list]] = []

    def sample(self, inputs):
        self.calls.append(inputs)
        return torch.full((inputs.temperatures.shape[0], K + 1), 7)

    def precompile(self, inputs, sampler_variants):
        self.precompiles.append((inputs, list(sampler_variants)))


class _Unfused(Exception):
    pass


def _unfused(*args, **kwargs):
    raise _Unfused


def _metadata(num_reqs=2, padded_num_reqs=4, num_tokens=8):
    lens = [K, 1][:num_reqs]
    return SimpleNamespace(
        draft_token_ids=torch.arange(num_tokens, dtype=torch.int32),
        draft_lengths=torch.tensor(lens + [0] * (padded_num_reqs - num_reqs)),
        draft_lengths_cpu=torch.tensor(lens),
        target_logits_indices=torch.zeros(num_tokens, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(padded_num_reqs, dtype=torch.int32),
        segment_ids=torch.zeros(num_tokens, dtype=torch.int64),
        group_indices=torch.zeros(num_tokens, dtype=torch.int32),
    )


def _runner(sampler, no_top_k=True):
    runner = SimpleNamespace(
        _spec_verify_sampler=sampler,
        vocab_size=VOCAB,
        input_batch=SimpleNamespace(
            temperature_cpu_tensor=torch.tensor([1.0, 0.5]),
            top_k_cpu_tensor=torch.tensor([VOCAB, 5 if not no_top_k else VOCAB]),
            top_p_cpu_tensor=torch.tensor([0.9, 1.0]),
            no_top_k=no_top_k,
        ),
        rejection_sampler=RejectionSampler(),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _sampler_topk_candidates=lambda start, end, grammar: 0,
        _sampler_applies_topk_topp=lambda: True,
        spec_bonus_and_target_logits=_unfused,
        spec_gather_bonus_and_target_logits=_unfused,
    )
    runner._build_padded_sampling_params = (
        TPUModelRunner._build_padded_sampling_params.__get__(runner)
    )
    return runner


def _verify(runner, md, *, all_greedy=False, processors=(), seed=0):
    return TPUModelRunner._sample_spec_verify_chunk(
        runner,
        torch.randn((8, VOCAB)),
        md,
        grammar_output=None,
        scheduler_output=SimpleNamespace(),
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=all_greedy,
        sampling_generator=torch.Generator().manual_seed(seed),
        processors=processors,
    )


@pytest.mark.parametrize("no_top_k", [True, False])
def test_model_sampler_gets_the_runner_draws_in_order(no_top_k):
    sampler = _Recorder()
    md = _metadata()
    out = _verify(_runner(sampler, no_top_k), md, seed=3)
    assert torch.equal(out, torch.full((4, K + 1), 7))
    (inputs,) = sampler.calls
    # The unfused path draws the bonus noise, then accept, then recover.
    g = torch.Generator().manual_seed(3)
    assert torch.equal(inputs.bonus_u, torch.rand((4, VOCAB), generator=g))
    assert torch.equal(inputs.accept_u, torch.rand((8,), generator=g))
    assert torch.equal(inputs.recover_u, torch.rand((8, VOCAB), generator=g))
    # Per-request params padded to the request bucket, neutral padding.
    assert inputs.temperatures.shape == (4, 1)
    assert inputs.temperatures.view(-1).tolist() == [1.0, 0.5, 1.0, 1.0]
    assert inputs.top_k.view(-1).tolist() == [0, 0 if no_top_k else 5, 0, 0]
    assert inputs.any_top_k is (not no_top_k)
    assert inputs.max_draft_tokens == K
    assert inputs.synthetic_mode is False
    assert inputs.topk_candidates == 0 and inputs.apply_topk_topp is True
    assert inputs.draft_token_ids is md.draft_token_ids
    assert inputs.num_draft_tokens is md.draft_lengths


@pytest.mark.parametrize(
    "sampler,all_greedy,processors",
    [
        (None, False, ()),
        (_Recorder(), True, ()),
        (_Recorder(), False, (object(),)),
    ],
)
def test_runner_keeps_its_verify(sampler, all_greedy, processors):
    """No model sampler, an all-greedy chunk or chunk processors: the runner's
    own verify runs."""
    with pytest.raises(_Unfused):
        _verify(
            _runner(sampler), _metadata(), all_greedy=all_greedy, processors=processors
        )
    if sampler is not None:
        assert not sampler.calls


class _Model(torch.nn.Module):
    """A target model class that declares the capability."""

    def __init__(self, sampler):
        super().__init__()
        self._sampler = sampler

    def spec_verify_sampler(self):
        return self._sampler


def test_model_spec_verify_sampler():
    assert svs.model_spec_verify_sampler(SimpleNamespace()) is None
    # A plain module without the method keeps the runner's verify.
    assert not isinstance(torch.nn.Linear(1, 1), svs.SupportsSpecVerifySampler)
    assert svs.model_spec_verify_sampler(torch.nn.Linear(1, 1)) is None
    assert isinstance(_Model(None), svs.SupportsSpecVerifySampler)
    assert svs.model_spec_verify_sampler(_Model(None)) is None
    sampler = _Recorder()
    assert svs.model_spec_verify_sampler(_Model(sampler)) is sampler
    with pytest.raises(TypeError, match="sample\\(\\) and"):
        svs.model_spec_verify_sampler(_Model(True))


class _ModuleSampler(torch.nn.Module, _Recorder):
    def __init__(self):
        torch.nn.Module.__init__(self)
        _Recorder.__init__(self)


def test_a_sampler_that_is_a_module_is_accepted():
    """The method returns the sampler, so a sampler that is an `nn.Module`
    (registered as a submodule of the model) works too."""
    sampler = _ModuleSampler()
    model = _Model(sampler)
    assert "_sampler" in model._modules
    assert svs.model_spec_verify_sampler(model) is sampler


@pytest.mark.parametrize("blocks", [0, 2])
def test_precompile_hands_the_sampler_variants(blocks):
    sampler = _Recorder()
    runner = SimpleNamespace(
        _spec_verify_sampler=sampler,
        rejection_sampler=RejectionSampler(),
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        vocab_size=VOCAB,
        _topk_candidate_blocks=lambda: blocks,
    )
    num_tokens, num_reqs = 8, 2
    svs.precompile_spec_verify(
        runner,
        torch.zeros((num_tokens, VOCAB), dtype=torch.bfloat16),
        torch.zeros(num_reqs, dtype=torch.int32),
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.zeros(num_reqs, dtype=torch.int32),
        torch.zeros(num_tokens, dtype=torch.int64),
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.zeros(num_tokens, dtype=torch.float32),
        torch.zeros((num_tokens, VOCAB), dtype=torch.float32),
    )
    ((inputs, variants),) = sampler.precompiles
    want = [(0, True), (0, False)] + ([(blocks, True)] if blocks else [])
    assert variants == want
    assert inputs.temperatures.shape == (num_reqs, 1)
    assert inputs.temperatures.dtype == torch.bfloat16
    assert inputs.bonus_u.shape == (num_reqs, VOCAB)
    assert inputs.max_draft_tokens == K


# A real runner verify: two requests with drafts of 3 and 1 over a vocabulary
# of 8. Request 0 has 2 outputs, min_tokens 4 and stop token 1, so its draft
# positions 0-1 are below min_tokens; every row prefers token 1.
_MIN_TOKS = {0: (4, 2, (1,), False)}
_STOP = 1


def _real_verify_md():
    draft_lengths = [3, 1]
    return SimpleNamespace(
        draft_token_ids=torch.tensor([1, 1, 1, 2], dtype=torch.int32),
        draft_lengths=torch.tensor(draft_lengths, dtype=torch.int32),
        draft_lengths_cpu=np.array(draft_lengths),
        target_logits_indices=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([3, 5], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
    )


def _real_logits(seed=0):
    # Flat enough that the draws decide most tokens; the stop token leads.
    logits = torch.randn((6, 8), generator=torch.Generator().manual_seed(seed))
    logits[:, _STOP] += 1.0
    return logits


def _real_runner(sampler):
    """The runner's own verify programs on CPU, at temperature 1, with
    `sampler` as the model's `spec_verify_sampler`."""
    runner = object.__new__(TPUModelRunner)
    runner.input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.tensor([1.0, 1.0]),
        top_k_cpu_tensor=torch.tensor([8, 8]),
        top_p_cpu_tensor=torch.tensor([1.0, 1.0]),
        no_top_k=True,
        no_top_p=True,
    )
    runner.vocab_size = 8
    spec_config = SimpleNamespace(
        num_speculative_tokens=K,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner.speculative_config = spec_config
    runner.rejection_sampler = RejectionSampler(spec_config, torch.device("cpu"))
    runner.sample_from_logits_func = runner.sample_from_logits
    runner._sampler_topk_candidates = lambda *_args: 0
    runner._spec_verify_sampler = sampler
    return runner


def _real_verify(runner, logits, grammar_output=None, seed=0):
    with torch.compiler.set_stance("force_eager"):
        return TPUModelRunner._sample_spec_verify_chunk(
            runner,
            logits,
            _real_verify_md(),
            grammar_output,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            2,
            False,
            torch.Generator().manual_seed(seed),
            False,
            _MIN_TOKS,
        )


class _ReferenceSampler:
    """A `SpecVerifySampler` built from the runner's own programs: the bonus
    sample and the rejection sampler of its non-greedy branch."""

    def __init__(self, runner):
        self.runner = runner

    def sample(self, inputs):
        runner = self.runner
        bonus_logits, target_logits = runner.spec_gather_bonus_and_target_logits(
            inputs.logits, inputs.bonus_logits_indices, inputs.target_logits_indices
        )
        bonus = runner.sample_from_logits_func(
            bonus_logits,
            inputs.temperatures,
            inputs.bonus_u,
            inputs.top_k,
            inputs.top_p,
            all_greedy=False,
            topk_candidates=inputs.topk_candidates,
            apply_topk_topp=inputs.apply_topk_topp,
        )
        seg = inputs.segment_ids
        return runner.rejection_sampler(
            draft_token_ids=inputs.draft_token_ids,
            num_draft_tokens=inputs.num_draft_tokens,
            target_logits=target_logits,
            bonus_token_ids=bonus.view(-1),
            segment_ids=seg,
            group_indices=inputs.group_indices,
            max_draft_tokens=inputs.max_draft_tokens,
            temperatures=inputs.temperatures[seg],
            top_k=inputs.top_k[seg],
            top_p=inputs.top_p[seg],
            accept_u=inputs.accept_u,
            recover_u=inputs.recover_u,
            do_sampling=True,
            topk_candidates=inputs.topk_candidates,
            apply_topk_topp=inputs.apply_topk_topp,
        )

    def precompile(self, inputs, sampler_variants):
        pass


@pytest.mark.parametrize("seed", range(8))
def test_reference_sampler_returns_the_runner_branch_tokens(seed):
    """A sampler built from the runner's programs, handed the runner's draws,
    returns the tokens of the runner's own non-greedy branch for the same
    seed, with request 0 below min_tokens. A change to the draws, their order
    or the parameters in either path fails this."""
    logits = _real_logits(seed)
    want = _real_verify(_real_runner(None), logits, seed=seed)
    runner = _real_runner(None)
    runner._spec_verify_sampler = _ReferenceSampler(runner)
    got = _real_verify(runner, logits, seed=seed)
    assert torch.equal(got, want)
    # The stop token is never selected below min_tokens (positions 0-1).
    assert _STOP not in want[0, :2].tolist()


def test_sampler_gets_the_logits_with_min_tokens_stops_masked():
    """Without a grammar, the min_tokens rows are masked on the full logits
    before the sampler sees them: only request 0's draft rows 0-1 lose the
    stop token."""
    sampler = _Recorder()
    logits = _real_logits()
    _real_verify(_real_runner(sampler), logits)
    (inputs,) = sampler.calls
    masked = inputs.logits
    assert (masked[:2, _STOP] < -1e30).all()
    assert torch.equal(masked[2:], logits[2:])
    assert torch.equal(masked[:2, :_STOP], logits[:2, :_STOP])


def test_a_grammar_chunk_keeps_the_runners_verify():
    """With a grammar, the runner's own verify runs (the grammar masks the
    gathered rows), and its tokens equal a run without a model sampler."""
    sampler = _Recorder()
    grammar_output = object()
    manager = SimpleNamespace(
        mask_spec_logits=lambda target, bonus, *_args: (target, bonus),
        mask_invalid_draft_tokens=lambda drafts, *_args, **_kwargs: drafts,
    )
    logits = _real_logits()
    runner = _real_runner(sampler)
    runner.structured_decoding_manager = manager
    got = _real_verify(runner, logits, grammar_output)
    assert not sampler.calls
    control = _real_runner(None)
    control.structured_decoding_manager = manager
    assert torch.equal(got, _real_verify(control, logits, grammar_output))
