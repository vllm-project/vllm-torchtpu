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
"""TPU_GREEDY_TOP_TOKENS: the vocabulary-parallel argmax against the
full-logits argmax, and when a step may take it."""

import logging
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.config import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    LogitsProcessorWithLoRA,
    LoRAMapping,
)
from vllm.lora.layers import logits_processor as lora_lp_module
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.lora.torch_punica_tpu import PunicaWrapperTPU
from vllm_torchtpu.runner import greedy_top_tokens, min_tokens
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, num_pad, bias=None):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            num_org_vocab_padding=num_pad,
            num_added_elements=0,
        )
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start, dtype=torch.int32)
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(num_pad, dtype=torch.int32)
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: (
                x @ layer.weight.T + bias if bias is not None else x @ layer.weight.T
            )
        )


class _Owner(torch.nn.Module):
    def __init__(self, head, vocab_size=None):
        super().__init__()
        self.lm_head = head
        # get_top_tokens masks a shard's ids at or past the processor's
        # vocab_size, so a sharded head needs the full vocabulary here.
        vocab_size = head.weight.shape[0] if vocab_size is None else vocab_size
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(vocab_size)


def _shards(weight, tp_size, bias=None):
    """Split [vocab, H] into tp_size shards, padding the tail with rows that
    would win the argmax if the padding mask were missing."""
    vocab, hidden = weight.shape
    per_rank = math.ceil(vocab / tp_size)
    pad_len = per_rank * tp_size - vocab
    pad_rows = torch.full((pad_len, hidden), 1e4, dtype=weight.dtype)
    padded = torch.cat([weight, pad_rows])
    padded_bias = (
        torch.cat([bias, torch.full((pad_len,), 1e4, dtype=bias.dtype)])
        if bias is not None
        else None
    )
    shards = []
    for rank in range(tp_size):
        start = rank * per_rank
        num_pad = max(0, start + per_rank - vocab) if start < vocab else per_rank
        shard_bias = (
            padded_bias[start : start + per_rank] if padded_bias is not None else None
        )
        shards.append(
            _HeadShard(
                padded[start : start + per_rank],
                start,
                tp_size,
                num_pad,
                bias=shard_bias,
            )
        )
    return shards


def _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch, bias=None):
    """vLLM's get_top_tokens on every rank, the all-gather played back from
    the pairs each rank contributed."""
    shards = _shards(weight, tp_size, bias=bias)
    pairs = []

    def record(pair, dim):
        pairs.append(pair)
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record)
    vocab = weight.shape[0]
    for shard in shards:
        greedy_top_tokens.top_tokens(_Owner(shard, vocab), hidden_states)
    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    return greedy_top_tokens.top_tokens(_Owner(shards[0], vocab), hidden_states)


def _full_logits_tokens(weight, hidden_states, bias=None):
    logits = hidden_states @ weight.T
    if bias is not None:
        logits = logits + bias
    return torch.argmax(logits, dim=-1, keepdim=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_top_tokens_match_full_logits_argmax(monkeypatch, dtype, tp_size):
    gen = torch.Generator().manual_seed(tp_size)
    weight = torch.randn(301, 32, generator=gen).to(dtype)
    hidden_states = torch.randn(17, 32, generator=gen).to(dtype)

    got = _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch)

    assert got.dtype == torch.int64 and got.shape == (17, 1)
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


@pytest.mark.parametrize("tp_size", [1, 4])
def test_ties_resolve_to_the_lowest_token_id(monkeypatch, tp_size):
    # 16 tokens, 4 per rank. Row 0 ties ids 5 and 13 (ranks 1 and 3); row 1
    # ties ids 6 and 7 inside rank 1; row 2 ties every id.
    weight = torch.zeros(16, 3)
    weight[[5, 13], 0] = 2.0
    weight[[6, 7], 1] = 2.0
    hidden_states = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])

    got = _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch)

    assert got.view(-1).tolist() == [5, 6, 0]
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


def _lora_owner(monkeypatch, bias=None):
    """A 64-token head whose logits processor is vLLM's LoRA wrapper, fed by
    PunicaWrapperTPU. Request 0 uses adapter 3, whose delta lifts token 7
    from 9.5 to 10.5, past token 42 at 10.0; request 1 uses no adapter."""
    vocab, hidden = 64, 4
    weight = torch.zeros(vocab, hidden)
    weight[42, 0], weight[7, 0] = 10.0, 9.5
    owner = _Owner(_HeadShard(weight, 0, 1, 0, bias=bias))

    # A single rank, with no process group to gather over.
    monkeypatch.setattr(
        lora_lp_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(lora_lp_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", lambda t: t)
    monkeypatch.setattr(lp_module, "tensor_model_parallel_gather", lambda t: t)
    processor = LogitsProcessorWithLoRA(
        owner.logits_processor, hidden, torch.float32, torch.device("cpu"), None
    )
    processor.create_lora_weights(
        2, LoRAConfig(max_lora_rank=8, max_loras=2, lora_dtype=torch.float32)
    )
    # Slot 1: rank 0 reads hidden dim 0 and adds it to token 7.
    processor.lora_a_stacked[1, 0, 0, 0] = 1.0
    processor.lora_b_stacked[1, 0, 7, 0] = 1.0
    punica = PunicaWrapperTPU(8, 2, "cpu")
    punica.update_metadata(LoRAMapping((3, 0), (3, 0)), [None, 3], 3, vocab)
    processor.set_mapping(punica)
    owner.logits_processor = processor
    return owner


def test_top_tokens_include_the_lm_head_lora_delta(monkeypatch):
    """The LoRA wrapper forwards get_top_tokens to the base layer, which would
    drop the delta and pick token 42 for both rows."""
    owner = _lora_owner(monkeypatch)
    hidden_states = torch.tensor([[1.0, 0, 0, 0]] * 2)

    tokens = greedy_top_tokens.top_tokens(owner, hidden_states)

    assert tokens.dtype == torch.int64
    assert tokens.tolist() == [[7], [42]]


def test_top_tokens_lora_respects_suppress_token_ids(monkeypatch):
    """Suppressing LoRA's winning token 7 on row 0 falls back to token 42."""
    owner = _lora_owner(monkeypatch)
    setattr(owner, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR, (7,))
    hidden_states = torch.tensor([[1.0, 0, 0, 0]] * 2)

    tokens = greedy_top_tokens.top_tokens(owner, hidden_states)

    assert tokens.dtype == torch.int64
    assert tokens.tolist() == [[42], [42]]


def test_top_tokens_include_lm_head_lora_delta_and_bias(monkeypatch):
    """The LoRA branch forwards lm_head.bias; bias flips row 1 from 42 to 3."""
    bias = torch.zeros(64)
    bias[3] = 10.2  # beats token 42 (10.0) on row 1, loses to token 7 (10.5) on row 0
    owner = _lora_owner(monkeypatch, bias=bias)
    hidden_states = torch.tensor([[1.0, 0, 0, 0]] * 2)

    tokens = greedy_top_tokens.top_tokens(owner, hidden_states)
    expected = torch.argmax(
        owner.logits_processor(owner.lm_head, hidden_states, bias),
        dim=-1,
        keepdim=True,
    )

    assert torch.equal(tokens, expected)
    assert tokens.tolist() == [[7], [3]]


def test_head_owner_resolves_through_the_lora_wrapper(monkeypatch):
    owner = _lora_owner(monkeypatch)

    assert greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False) is owner


def test_resolve_head_owner_refuses_other_logits_processor_wrappers():
    """Such a wrapper forwards get_top_tokens to the processor it wraps, so
    the vocabulary-parallel argmax would skip the wrapper's own logits."""

    class Wrapper(BaseLayerWithLoRA):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

    owner = _Owner(_shards(torch.zeros(8, 2), 1)[0])
    owner.logits_processor = Wrapper(owner.logits_processor)
    assert hasattr(owner.logits_processor, "get_top_tokens")

    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False)


def _batch(*params, max_num_logprobs=None, logprob_token_ids=None):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        logprob_token_ids={} if logprob_token_ids is None else logprob_token_ids,
        req_ids=[*requests, None],
        req_id_to_index={r: i for i, r in enumerate(requests)},
    )
    return input_batch, requests


def test_step_eligible_for_greedy_batches_only():
    greedy = SamplingParams(temperature=0)
    assert greedy_top_tokens.step_eligible(*_batch(greedy, greedy))
    assert not greedy_top_tokens.step_eligible(
        *_batch(greedy, SamplingParams(temperature=0.6))
    )
    assert not greedy_top_tokens.step_eligible(*_batch(greedy, max_num_logprobs=2))
    assert not greedy_top_tokens.step_eligible(
        *_batch(greedy, logprob_token_ids={"r0": [1, 2]})
    )
    assert greedy_top_tokens.step_eligible(
        *_batch(greedy, logprob_token_ids={"r0": []})
    )


def test_structured_output_falls_back_to_full_logits():
    grammar = SamplingParams(
        temperature=0, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )
    assert not greedy_top_tokens.step_eligible(
        *_batch(SamplingParams(temperature=0), grammar)
    )


def test_resolve_head_owner_finds_the_nested_language_model():
    owner = _Owner(_shards(torch.zeros(8, 2), 2)[0])
    model = torch.nn.Module()
    model.language_model = owner

    assert greedy_top_tokens.resolve_head_owner(model, dp_lockstep=False) is owner


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_top_tokens_forward_head_bias(monkeypatch, tp_size):
    gen = torch.Generator().manual_seed(10 + tp_size)
    weight = torch.randn(65, 16, generator=gen)
    hidden_states = torch.randn(9, 16, generator=gen)
    # Large per-token bias flips the argmax relative to unbiased logits.
    bias = torch.randn(65, generator=gen) * 20.0

    got = _vocab_parallel_top_tokens(
        weight, hidden_states, tp_size, monkeypatch, bias=bias
    )

    expected = _full_logits_tokens(weight, hidden_states, bias=bias)
    assert torch.equal(got, expected)
    assert not torch.equal(got, _full_logits_tokens(weight, hidden_states))


def test_resolve_head_owner_refuses_unsupported_models():
    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        greedy_top_tokens.resolve_head_owner(torch.nn.Linear(2, 2), False)
    with pytest.raises(NotImplementedError, match="expert-parallel data"):
        greedy_top_tokens.resolve_head_owner(
            _Owner(_shards(torch.zeros(8, 2), 2)[0]), dp_lockstep=True
        )

    class CustomLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            return hidden_states

    CustomLogitsModel.compute_logits.__module__ = "vllm_torchtpu.models.fake"
    custom = CustomLogitsModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_custom = custom.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(custom, False)
    assert custom.logits_processor is orig_custom

    class PostProcessedLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            logits = self.logits_processor(self.lm_head, hidden_states)
            return logits + 1.0

    post = PostProcessedLogitsModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_post = post.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(post, False)
    assert post.logits_processor is orig_post

    class PreProcessedHiddenModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, object())

    pre = PreProcessedHiddenModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_pre = pre.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(pre, False)
    assert pre.logits_processor is orig_pre

    class SwappedHeadModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(torch.nn.Linear(2, 8), hidden_states)

    swapped = SwappedHeadModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_swapped = swapped.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(swapped, False)
    assert swapped.logits_processor is orig_swapped

    class RaisingLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            raise RuntimeError("expects tensor hidden_states")

    raising = RaisingLogitsModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_raising = raising.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(raising, False)
    assert raising.logits_processor is orig_raising

    class DoubleCallLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            self.logits_processor(self.lm_head, object())
            return self.logits_processor(self.lm_head, hidden_states)

    double_call = DoubleCallLogitsModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_double = double_call.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(double_call, False)
    assert double_call.logits_processor is orig_double

    class ReplacedOutputModel(_Owner):
        def compute_logits(self, hidden_states):
            self.logits_processor(self.lm_head, hidden_states)
            return object()

    replaced = ReplacedOutputModel(_shards(torch.zeros(8, 2), 1)[0])
    orig_replaced = replaced.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(replaced, False)
    assert replaced.logits_processor is orig_replaced


def test_resolve_head_owner_accepts_passthrough_tpu_compute_logits():
    class PassthroughTpuModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states)

    PassthroughTpuModel.compute_logits.__module__ = "vllm_torchtpu.models.fake"
    model = PassthroughTpuModel(_shards(torch.zeros(8, 2), 2)[0])
    orig_processor = model.logits_processor
    assert greedy_top_tokens.resolve_head_owner(model, dp_lockstep=False) is model
    assert model.logits_processor is orig_processor


def test_resolve_head_owner_requires_exact_head_bias_match():
    shard_with_bias = _shards(torch.zeros(8, 2), 2, bias=torch.ones(8))[0]

    class ForwardBiasModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)

    ok_model = ForwardBiasModel(shard_with_bias)
    orig_ok = ok_model.logits_processor
    assert greedy_top_tokens.resolve_head_owner(ok_model, dp_lockstep=False) is ok_model
    assert ok_model.logits_processor is orig_ok

    class DropBiasModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states)

    drop_model = DropBiasModel(shard_with_bias)
    orig_drop = drop_model.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(drop_model, dp_lockstep=False)
    assert drop_model.logits_processor is orig_drop

    class ExtraBiasModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states, torch.zeros(4))

    extra_model = ExtraBiasModel(_shards(torch.zeros(8, 2), 2)[0])
    orig_extra = extra_model.logits_processor
    with pytest.raises(NotImplementedError, match="custom pre- or post-processing"):
        greedy_top_tokens.resolve_head_owner(extra_model, dp_lockstep=False)
    assert extra_model.logits_processor is orig_extra


def _runner(weight, speculative_config=None):
    owner = _Owner(_shards(weight, 1)[0])
    runner = object.__new__(TPUModelRunner)
    runner.is_pooling_model = False
    runner.model = SimpleNamespace(compute_logits=lambda h: h @ weight.T)
    runner._greedy_head_owner = owner
    runner.speculative_config = speculative_config
    runner.drafter = None
    runner._min_tokens = min_tokens.MinTokensTracker()
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: False)
    return runner


def test_runner_selected_top_tokens_match_selected_logits_argmax():
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(64, 8, generator=gen)
    hidden_states = torch.randn(12, 8, generator=gen)
    indices = torch.tensor([11, 0, 3, 3], dtype=torch.int32)
    runner = _runner(weight)

    with torch.compiler.set_stance("force_eager"):
        tokens = TPUModelRunner.compute_selected_top_tokens(
            runner, hidden_states, indices
        )
        logits = TPUModelRunner.compute_selected_logits(runner, hidden_states, indices)

    assert torch.equal(tokens, torch.argmax(logits, dim=-1, keepdim=True))


def test_runner_step_choice():
    greedy = SamplingParams(temperature=0)
    runner = _runner(torch.zeros(8, 2))
    runner.input_batch, runner.requests = _batch(greedy)
    assert runner._greedy_top_tokens_this_step()

    runner._greedy_head_owner = None
    assert not runner._greedy_top_tokens_this_step()

    spec = _runner(torch.zeros(8, 2), SimpleNamespace(num_speculative_tokens=3))
    spec.input_batch, spec.requests = _batch(greedy)
    assert spec._greedy_top_tokens_this_step()
    # A mixed greedy / sampled batch verifies on the full logits.
    spec.input_batch, spec.requests = _batch(greedy, SamplingParams(temperature=0.6))
    assert not spec._greedy_top_tokens_this_step()


K = 3


def _verify_chunk(monkeypatch, synthetic):
    """Three requests at k=3: all drafts accepted, rejected at the second
    draft, rejected at the first of two drafts. Rows are the vocab-parallel
    logits of a 4-rank head; one target row is an exact tie. Entries are
    quarters, so every logit is exact in fp32 whatever order a CPU's matmul
    sums in, and the tie holds on every host."""
    gen = torch.Generator().manual_seed(7)
    weight = torch.randint(-8, 9, (96, 16), generator=gen).float() / 4
    weight[20] *= 3
    weight[50] = weight[20]
    draft_lengths = [3, 3, 2]
    rows = sum(d + 1 for d in draft_lengths)
    hidden_states = torch.randint(-8, 9, (rows, 16), generator=gen).float() / 4
    hidden_states[4] = weight[20]
    logits = hidden_states @ weight.T
    assert torch.topk(logits[4], 2).indices.sort().values.tolist() == [20, 50]
    argmax = torch.argmax(logits, dim=-1)

    target_rows, bonus_rows, drafts, segments, groups = [], [], [], [], []
    row = 0
    for req, length in enumerate(draft_lengths):
        for pos in range(length):
            target_rows.append(row + pos)
            segments.append(req)
            groups.append(pos)
            token = int(argmax[row + pos])
            rejected = (req == 1 and pos == 1) or (req == 2 and pos == 0)
            drafts.append((token + 1) % 96 if rejected else token)
        bonus_rows.append(row + length)
        row += length + 1
    md = SimpleNamespace(
        draft_token_ids=torch.tensor(drafts, dtype=torch.int32),
        draft_lengths=torch.tensor(draft_lengths, dtype=torch.int32),
        target_logits_indices=torch.tensor(target_rows, dtype=torch.int32),
        bonus_logits_indices=torch.tensor(bonus_rows, dtype=torch.int32),
        segment_ids=torch.tensor(segments, dtype=torch.int64),
        group_indices=torch.tensor(groups, dtype=torch.int32),
        draft_flags=None,
    )
    spec_config = SimpleNamespace(
        num_speculative_tokens=K,
        rejection_sample_method="synthetic" if synthetic else "strict",
        synthetic_acceptance_rates=[0.9, 0.5, 0.2] if synthetic else None,
    )
    runner = _runner(weight, spec_config)
    runner.rejection_sampler = RejectionSampler(spec_config, torch.device("cpu"))
    tokens = _vocab_parallel_top_tokens(weight, hidden_states, 4, monkeypatch)
    return runner, logits, tokens, md


def _sample(runner, values, md, top_tokens, seed=0):
    with torch.compiler.set_stance("force_eager"):
        return TPUModelRunner._sample_spec_verify_chunk(
            runner,
            values,
            md,
            None,
            None,
            0,
            3,
            True,
            torch.Generator().manual_seed(seed),
            top_tokens,
        )


def test_verify_on_top_tokens_matches_full_logits(monkeypatch):
    runner, logits, tokens, md = _verify_chunk(monkeypatch, synthetic=False)

    full = _sample(runner, logits, md, top_tokens=False)
    top = _sample(runner, tokens, md, top_tokens=True)

    assert torch.equal(top, full)
    assert tokens[4].item() == 20  # the tie row, accepted as req 1's first draft
    argmax = torch.argmax(logits, dim=-1).tolist()
    drafts = md.draft_token_ids.tolist()
    assert full.tolist() == [
        [*drafts[0:3], argmax[3]],  # all accepted + bonus
        [drafts[3], argmax[5], -1, -1],  # rejected at the second draft
        [argmax[8], -1, -1, -1],  # rejected at the first draft
    ]


@pytest.mark.parametrize("seed", range(4))
def test_synthetic_verify_on_top_tokens_matches_full_logits(monkeypatch, seed):
    runner, logits, tokens, md = _verify_chunk(monkeypatch, synthetic=True)

    full = _sample(runner, logits, md, top_tokens=False, seed=seed)
    top = _sample(runner, tokens, md, top_tokens=True, seed=seed)

    assert torch.equal(top, full)


def test_rejection_sampler_refuses_argmax_for_sampling():
    with pytest.raises(ValueError, match="needs target_logits"):
        RejectionSampler()(
            draft_token_ids=torch.zeros(1, dtype=torch.int32),
            num_draft_tokens=torch.ones(1, dtype=torch.int32),
            target_logits=None,
            bonus_token_ids=torch.zeros(1, dtype=torch.int64),
            segment_ids=torch.zeros(1, dtype=torch.int64),
            group_indices=torch.zeros(1, dtype=torch.int32),
            max_draft_tokens=1,
            do_sampling=True,
            target_argmax=torch.zeros(1, dtype=torch.int64),
        )


def test_log_step_path_logs_each_path_once():
    # Captured on the "vllm" logger at its configured level: a record that
    # does not reach it never reaches the server log either.
    if hasattr(vllm_logger, "_print_info_once"):
        vllm_logger._print_info_once.cache_clear()
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("vllm")
    # Another test may have raised the level or called logging.disable();
    # either drops the record before any handler runs.
    old_level = logger.level
    old_disable = logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logging.disable(logging.NOTSET)
    try:
        # The runner's warmup steps hold only synthetic "__..__" requests.
        greedy_top_tokens.log_step_path(True, ["__spec_warmup_0__", None])
        greedy_top_tokens.log_step_path(False, ["__spec_warmup_b2_0__"])
        assert records == []
        for is_spec_step in (True, False, True, False, False):
            greedy_top_tokens.log_step_path(is_spec_step, ["__spec_warmup_1__", "r0"])
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)
    assert [r.getMessage() for r in records] == [
        "TPU_GREEDY_TOP_TOKENS: a speculative verify step took the top tokens",
        "TPU_GREEDY_TOP_TOKENS: a non-speculative step took the top tokens",
    ]


class _PassthroughOwner(_Owner):
    """Language-model owner with a real passthrough ``compute_logits``."""

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(
            self.lm_head, hidden_states, getattr(self.lm_head, "bias", None)
        )


def _make_gemma4_model(
    language_model: torch.nn.Module,
    suppress_token_ids: object,
) -> torch.nn.Module:
    """Build a real ``Gemma4ForConditionalGeneration`` without allocating weights."""
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    model = Gemma4ForConditionalGeneration.__new__(Gemma4ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = language_model
    model._suppress_token_ids = suppress_token_ids  # type: ignore[assignment]
    return model


def test_find_passthrough_defaults_closed_and_admits_gemma4_on_opt_in(monkeypatch):
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    owner = _PassthroughOwner(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
    model = _make_gemma4_model(owner, [0, 31, 32, 31, 63])

    # Opt-in: admits Gemma 4 without creating or mutating _suppress_token_ids_cache,
    # and exercises the real language_model.compute_logits passthrough check.
    resolved, reason = greedy_top_tokens.find_passthrough_head_owner(
        model, allow_suppress_tokens=True
    )
    assert resolved is owner and reason is None
    assert distributed_sampling_ops.get_suppress_token_ids(owner) == (0, 31, 32, 63)
    assert not hasattr(model, "_suppress_token_ids_cache")

    # Default-closed: callers without allow_suppress_tokens=True refuse and do
    # not attach SUPPRESS_TOKEN_IDS_ATTR.
    fresh_owner = _PassthroughOwner(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
    fresh_model = _make_gemma4_model(fresh_owner, [0, 31, 32, 31, 63])
    resolved_default, reason_default = greedy_top_tokens.find_passthrough_head_owner(
        fresh_model
    )
    assert resolved_default is None and reason_default is not None
    assert not hasattr(fresh_owner, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR)

    # Empty or None _suppress_token_ids with a passthrough language_model but a
    # mutating wrapper compute_logits must be refused (not admitted with empty mask).
    monkeypatch.setattr(
        Gemma4ForConditionalGeneration,
        "compute_logits",
        lambda self, h: self.language_model.compute_logits(h) + 1.0,
    )
    for empty_ids in (None, []):
        bad_owner = _PassthroughOwner(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
        bad_model = _make_gemma4_model(bad_owner, empty_ids)
        res_empty, reason_empty = greedy_top_tokens.find_passthrough_head_owner(
            bad_model, allow_suppress_tokens=True
        )
        assert res_empty is None and reason_empty is not None


def test_load_model_passes_allow_suppress_tokens_for_tpu_greedy_top_tokens(monkeypatch):
    import vllm_torchtpu.envs as envs
    from tests.runner.test_model_hooks import patch_load_model_deps
    from vllm_torchtpu.runner import distributed_sampling
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class _StopAtDraft(Exception):
        pass

    events: list[object] = []
    model = torch.nn.Linear(1, 1)
    patch_load_model_deps(monkeypatch, model, events)
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    monkeypatch.setattr(
        distributed_sampling,
        "get_vocab_parallel_sampling_config",
        lambda _c: distributed_sampling.VocabParallelSamplingConfig.OFF,
    )
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(
        greedy_top_tokens,
        "resolve_head_owner",
        lambda m, dp, **kw: seen.append(kw) or m,
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Gemma4ForConditionalGeneration", quantization=None
        ),
        kv_cache_manager=SimpleNamespace(),
        device_config=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
            additional_config={},
        ),
        speculative_config=None,
        pcp_manager=None,
        load_config=None,
        mesh=None,
        lora_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        is_pooling_model=False,
        _pp_is_last=True,
        _get_sampling_generator=lambda: None,
        _resolve_bf16_moe_skip_policy=lambda: None,
        _prompt_logprobs_unsupported_reason=lambda: None,
        _init_token_lookback=lambda: None,
        _dp_lockstep_enabled=lambda: False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=None,
        _candidate_head=None,
        _is_async_drafter=True,
        _load_async_drafter=lambda: (_ for _ in ()).throw(_StopAtDraft()),
    )
    with pytest.raises(_StopAtDraft):
        TPUModelRunner.load_model(runner)
    assert seen == [{"allow_suppress_tokens": True}]


def test_production_callers_opt_in_for_gemma4_suppress_tokens():
    from vllm_torchtpu.runner import distributed_sampling

    head = _shards(torch.zeros(64, 4, dtype=torch.bfloat16), 2)[0]
    head.num_embeddings = 64
    head.org_vocab_size = 64
    owner = _PassthroughOwner(head, vocab_size=64)
    model = _make_gemma4_model(owner, [0, 5])

    assert distributed_sampling.resolve_head_owner(model, dp_lockstep=False) is owner
    assert distributed_sampling_ops.get_suppress_token_ids(owner) == (0, 5)
    assert (
        distributed_sampling.resolve_greedy_head_owner(
            model,
            dp_lockstep=False,
            config=distributed_sampling.VocabParallelSamplingConfig.GREEDY,
        )
        is owner
    )
    with pytest.raises(NotImplementedError):
        greedy_top_tokens.resolve_head_owner(model, dp_lockstep=False)
    assert (
        greedy_top_tokens.resolve_head_owner(
            model, dp_lockstep=False, allow_suppress_tokens=True
        )
        is owner
    )


@pytest.mark.parametrize(
    "bad_suppress",
    [
        [-1],
        [64],
        [True],
        ["5"],
        torch.tensor([1, 2]),
    ],
)
def test_find_passthrough_rejects_invalid_suppress_token_ids(bad_suppress):
    owner = _Owner(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
    model = _make_gemma4_model(owner, bad_suppress)

    resolved, reason = greedy_top_tokens.find_passthrough_head_owner(
        model, allow_suppress_tokens=True
    )

    assert resolved is None and reason is not None
    assert "invalid or out-of-range" in reason


def test_find_passthrough_rejects_gemma4_with_overridden_or_non_passthrough_lm():
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    # Subclass overriding compute_logits -> refused even with opt-in.
    class _CustomGemma4(Gemma4ForConditionalGeneration):
        def compute_logits(self, hidden_states):
            return super().compute_logits(hidden_states)

    owner = _Owner(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
    sub = _CustomGemma4.__new__(_CustomGemma4)
    torch.nn.Module.__init__(sub)
    sub.language_model = owner
    sub._suppress_token_ids = [0, 5]  # type: ignore[assignment]
    resolved, reason = greedy_top_tokens.find_passthrough_head_owner(
        sub, allow_suppress_tokens=True
    )
    assert resolved is None and reason is not None

    # Non-passthrough language_model.compute_logits -> refused even with opt-in.
    class _MutatingLM(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states) + 1.0

    bad_owner = _MutatingLM(_shards(torch.zeros(64, 4), 2)[0], vocab_size=64)
    bad_model = _make_gemma4_model(bad_owner, [0, 5])
    resolved2, reason2 = greedy_top_tokens.find_passthrough_head_owner(
        bad_model, allow_suppress_tokens=True
    )
    assert resolved2 is None and reason2 is not None


@pytest.mark.parametrize(
    ("setup_kind", "expected_substr"),
    [
        ("logits_as_input", "logits_as_input=True with suppress_tokens"),
        ("added_vocab", "added vocabulary elements and suppress_tokens"),
        ("parallel_group", "custom parallel_group and suppress_tokens"),
        ("missing_buffer", "not registered as buffers"),
    ],
)
def test_find_passthrough_rejects_incompatible_head_with_suppress_tokens(
    setup_kind, expected_substr
):
    head = _shards(torch.zeros(64, 4), 2)[0]
    owner = _Owner(head, vocab_size=64)
    if setup_kind == "logits_as_input":
        owner.logits_processor.logits_as_input = True
    elif setup_kind == "added_vocab":
        head.shard_indices.num_added_elements = 1
    elif setup_kind == "parallel_group":
        head.parallel_group = object()
    elif setup_kind == "missing_buffer":
        del head._buffers["org_vocab_start_index"]
    model = _make_gemma4_model(owner, [0, 5])

    resolved, reason = greedy_top_tokens.find_passthrough_head_owner(
        model, allow_suppress_tokens=True
    )

    assert resolved is None and reason is not None
    assert expected_substr in reason


def test_find_passthrough_admits_lora_head_with_suppress_tokens_without_buffers(
    monkeypatch,
):
    owner = _lora_owner(monkeypatch)
    del owner.lm_head._buffers["org_vocab_start_index"]
    model = _make_gemma4_model(owner, [0, 5])

    resolved, reason = greedy_top_tokens.find_passthrough_head_owner(
        model, allow_suppress_tokens=True
    )

    assert resolved is owner and reason is None
    assert distributed_sampling_ops.get_suppress_token_ids(owner) == (0, 5)


def test_top_tokens_with_suppress_tokens_masks_tail_past_org_vocab_size():
    """Cut-tail columns >= processor.org_vocab_size must be masked out."""
    vocab, cut_vocab = 32, 28
    weight = torch.zeros(vocab, 2, dtype=torch.float32)
    weight[5, 0] = 10.0  # best valid token in [0, cut_vocab)
    weight[vocab - 1, 0] = 100.0  # huge logit in cut tail [cut_vocab, vocab)
    head = _shards(weight, tp_size=1)[0]
    owner = _Owner(head, vocab_size=cut_vocab)
    setattr(owner, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR, (0,))

    hidden_states = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    got = greedy_top_tokens.top_tokens(owner, hidden_states)
    assert got.tolist() == [[5]]


def test_candidate_sampling_resolve_refuses_suppress_tokens(monkeypatch):
    """candidate_sampling.resolve refuses models with static suppress_tokens."""
    from vllm_torchtpu.runner import candidate_sampling

    head = _shards(torch.zeros(64, 4, dtype=torch.bfloat16), 2)[0]
    head.num_embeddings = 64
    head.org_vocab_size = 64
    head.num_embeddings_per_partition = 32
    head.register_buffer("org_vocab_end_index", torch.tensor(32, dtype=torch.int32))
    owner = _Owner(head, vocab_size=64)
    model = _make_gemma4_model(owner, [0, 5])
    runner = SimpleNamespace(
        model=model,
        drafter=None,
        parallel_config=SimpleNamespace(
            world_size=2,
            tensor_parallel_size=2,
            decode_context_parallel_size=1,
            data_parallel_size=1,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    warnings: list[str] = []
    monkeypatch.setattr(candidate_sampling, "sampling_drafter", lambda _d: None)
    monkeypatch.setattr(candidate_sampling, "model_hooks", lambda _r: None)
    monkeypatch.setattr(candidate_sampling, "hooks_own_verify", lambda _h: False)
    monkeypatch.setattr(
        candidate_sampling.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )

    assert candidate_sampling.resolve(runner) is None
    assert any("compute_logits performs custom" in w for w in warnings), warnings


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_top_tokens_with_suppress_tokens_and_soft_cap_matches_full_logits(
    monkeypatch, dtype, tp_size
):
    vocab, hidden, rows = 65, 8, 6
    gen = torch.Generator().manual_seed(100 + tp_size)
    weight = torch.randn(vocab, hidden, generator=gen).to(dtype)
    hidden_states = torch.randn(rows, hidden, generator=gen).to(dtype)
    # Suppress token 0, shard boundary tokens, and the highest-scoring token
    # of row 0 so the mask changes the argmax across shards.
    full_raw = hidden_states @ weight.T
    soft_cap = 30.0
    full_capped = torch.tanh(full_raw / soft_cap) * soft_cap
    row0_best = int(torch.argmax(full_capped[0]).item())
    suppress_ids = sorted({0, row0_best, 16, 17, vocab - 1})
    expected_logits = full_capped.clone()
    expected_logits[:, suppress_ids] = float("-inf")
    expected = torch.argmax(expected_logits, dim=-1, keepdim=True)

    shards = _shards(weight, tp_size)
    owners = []
    for shard in shards:
        o = _Owner(shard, vocab)
        o.logits_processor.soft_cap = soft_cap
        setattr(
            o, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR, tuple(suppress_ids)
        )
        owners.append(o)

    if tp_size == 1:
        got = greedy_top_tokens.top_tokens(owners[0], hidden_states)
    else:
        pairs = []

        def record(pair, dim=-1):
            pairs.append(pair)
            return pair.repeat(1, tp_size)

        monkeypatch.setattr(
            distributed_sampling_ops, "tensor_model_parallel_all_gather", record
        )
        for o in owners:
            greedy_top_tokens.top_tokens(o, hidden_states)
        monkeypatch.setattr(
            distributed_sampling_ops,
            "tensor_model_parallel_all_gather",
            lambda pair, dim=-1: torch.cat(pairs, dim=-1),
        )
        got = greedy_top_tokens.top_tokens(owners[0], hidden_states)

    assert got.dtype == torch.int64 and got.shape == (rows, 1)
    assert torch.equal(got, expected)
    assert int(got[0].item()) not in suppress_ids


def test_top_tokens_bf16_soft_cap_saturation_tie_breaks_to_lowest_unsuppressed_id(
    monkeypatch,
):
    """In bf16, large distinct logits saturate to ``soft_cap`` after tanh;
    tie-breaking must match full-logits argmax (lowest unsuppressed token id)."""
    vocab, hidden, tp_size = 32, 2, 4
    weight = torch.zeros(vocab, hidden, dtype=torch.bfloat16)
    # Token 2 (rank 0) is suppressed; token 10 (rank 1) has raw logit 120,
    # token 25 (rank 3) has raw logit 200 — both saturate to 30.0 in bf16.
    weight[2, 0] = 300.0
    weight[10, 0] = 120.0
    weight[25, 0] = 200.0
    hidden_states = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
    suppress_ids = (2, 28)

    shards = _shards(weight, tp_size)
    owners = []
    for shard in shards:
        o = _Owner(shard, vocab)
        o.logits_processor.soft_cap = 30.0
        setattr(o, distributed_sampling_ops.SUPPRESS_TOKEN_IDS_ATTR, suppress_ids)
        owners.append(o)

    pairs = []
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda pair, dim=-1: (pairs.append(pair), pair.repeat(1, tp_size))[1],
    )
    for o in owners:
        greedy_top_tokens.top_tokens(o, hidden_states)
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda pair, dim=-1: torch.cat(pairs, dim=-1),
    )
    got = greedy_top_tokens.top_tokens(owners[0], hidden_states)

    full = torch.tanh((hidden_states @ weight.T) / 30.0) * 30.0
    full[:, list(suppress_ids)] = float("-inf")
    expected = torch.argmax(full, dim=-1, keepdim=True)
    assert got.item() == 10
    assert torch.equal(got, expected)
