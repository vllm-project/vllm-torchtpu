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

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.lora.torch_punica_tpu import PunicaWrapperTPU
from vllm_torchtpu.runner import greedy_top_tokens, min_tokens, trace_replay
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, num_pad, bias=None):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, num_org_vocab_padding=num_pad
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


class _ShardedHead(torch.nn.Module):
    """Vocab-parallel head shard matching TPU registered shard-bound buffers."""

    def __init__(
        self,
        weight: torch.Tensor,
        padded_start: int,
        tp_size: int,
        org_vocab_size: int,
        *,
        num_added: int = 0,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        shard_vocab = weight.shape[0]
        org_start = min(padded_start, org_vocab_size)
        org_end = min(padded_start + shard_vocab, org_vocab_size)
        num_pad = shard_vocab - (org_end - org_start)
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.org_vocab_size = org_vocab_size
        self.num_embeddings_per_partition = shard_vocab
        self.shard_indices = SimpleNamespace(
            padded_org_vocab_start_index=padded_start,
            padded_org_vocab_end_index=padded_start + shard_vocab,
            org_vocab_start_index=org_start,
            org_vocab_end_index=org_end,
            num_org_vocab_padding=num_pad,
            num_added_elements=num_added,
        )
        self.register_buffer(
            "org_vocab_start_index",
            torch.tensor(org_start, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "num_org_vocab_padding",
            torch.tensor(num_pad, dtype=torch.int64),
            persistent=False,
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: (
                x @ layer.weight.T + bias if bias is not None else x @ layer.weight.T
            )
        )


def _sharded_owners(
    weight: torch.Tensor,
    tp_size: int,
    *,
    shard_vocab: int | None = None,
    scale: float = 1.0,
    soft_cap: float | None = None,
    bias: torch.Tensor | None = None,
):
    vocab, hidden = weight.shape
    if shard_vocab is None:
        per_rank = ((math.ceil(vocab / tp_size) + 31) // 32) * 32
    else:
        per_rank = shard_vocab
    pad_len = per_rank * tp_size - vocab
    pad_rows = torch.full((pad_len, hidden), 1e4, dtype=weight.dtype)
    padded = torch.cat([weight, pad_rows])
    padded_bias = (
        torch.cat([bias, torch.full((pad_len,), 1e4, dtype=bias.dtype)])
        if bias is not None
        else None
    )
    owners = []
    for rank in range(tp_size):
        start = rank * per_rank
        shard_bias = (
            padded_bias[start : start + per_rank] if padded_bias is not None else None
        )
        head = _ShardedHead(
            padded[start : start + per_rank],
            start,
            tp_size,
            vocab,
            bias=shard_bias,
        )
        owner = _Owner(head, vocab)
        owner.logits_processor.scale = scale
        owner.logits_processor.soft_cap = soft_cap
        owners.append(owner)
    return owners


def _run_masked_greedy_lockstep(
    owners,
    hidden_states: torch.Tensor,
    require_sd: torch.Tensor,
    full_bitmask: torch.Tensor,
    monkeypatch,
) -> list[torch.Tensor]:
    import threading

    from vllm_torchtpu.layers.adapter.sample import (
        distributed_sampling as distributed_sampling_ops,
    )

    tp_size = len(owners)
    shard_vocab = owners[0].lm_head.num_embeddings_per_partition
    shard_words = shard_vocab // 32
    total_words = full_bitmask.shape[1]
    arange = torch.arange(32, dtype=torch.int32)

    if tp_size == 1:
        local_bm = torch.zeros((hidden_states.shape[0], shard_words), dtype=torch.int32)
        avail = min(shard_words, total_words)
        local_bm[:, :avail] = full_bitmask[:, :avail]
        return [
            distributed_sampling_ops.masked_greedy_top_tokens(
                owners[0], hidden_states, require_sd, local_bm, arange
            )
        ]

    tls = threading.local()
    barrier = threading.Barrier(tp_size)
    slots: list[torch.Tensor | None] = [None] * tp_size
    outputs: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def lockstep_gather(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        slots[tls.rank] = tensor
        barrier.wait()
        gathered = torch.cat([t for t in slots if t is not None], dim=dim)
        barrier.wait()
        return gathered

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", lockstep_gather
    )

    def worker(rank: int) -> None:
        tls.rank = rank
        try:
            padded_start = owners[
                rank
            ].lm_head.shard_indices.padded_org_vocab_start_index
            ws = padded_start // 32
            avail = max(0, min(shard_words, total_words - ws))
            local_bm = torch.zeros(
                (hidden_states.shape[0], shard_words), dtype=torch.int32
            )
            if avail > 0:
                local_bm[:, :avail] = full_bitmask[:, ws : ws + avail]
            outputs[rank] = distributed_sampling_ops.masked_greedy_top_tokens(
                owners[rank], hidden_states, require_sd, local_bm, arange
            )
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return [out for out in outputs if out is not None]


def _reference_masked_greedy(
    weight: torch.Tensor,
    hidden_states: torch.Tensor,
    require_sd: torch.Tensor,
    full_bitmask: torch.Tensor,
    *,
    scale: float = 1.0,
    soft_cap: float | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm_torchtpu.layers.adapter.sample.token_bitmask import unpack_token_bitmask

    logits = hidden_states @ weight.T
    if bias is not None:
        logits = logits + bias
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    if scale != 1.0:
        logits = logits * scale
    allowed = unpack_token_bitmask(
        full_bitmask, torch.arange(32, dtype=torch.int32), weight.shape[0]
    )
    masked = torch.where(
        ~require_sd | allowed, logits, torch.full_like(logits, float("-inf"))
    )
    return torch.argmax(masked, dim=-1, keepdim=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("soft_cap", [None, 30.0])
def test_masked_greedy_top_tokens_matches_full_logits(
    monkeypatch, dtype, tp_size, soft_cap
):
    gen = torch.Generator().manual_seed(100 + tp_size)
    # Non-multiple of 32 vocab_size (301) so the final shard exercises padding masking.
    vocab, hidden, batch = 301, 16, 12
    weight = (torch.randn(vocab, hidden, generator=gen) * 0.5).to(dtype)
    bias = (torch.randn(vocab, generator=gen) * 0.25).to(dtype)
    hidden_states = torch.randn(batch, hidden, generator=gen).to(dtype)
    num_words = (vocab + 31) // 32
    full_bitmask = torch.randint(
        torch.iinfo(torch.int32).min,
        torch.iinfo(torch.int32).max,
        (batch, num_words),
        dtype=torch.int32,
        generator=gen,
    )
    # Mix structured and unconstrained rows; fill unconstrained bitmask rows with 0
    # (garbage/block-all) to prove ~require_sd ignores bitmask bytes completely.
    require_sd = torch.tensor([[i % 2 == 0] for i in range(batch)], dtype=torch.bool)
    full_bitmask[1::2] = 0

    owners = _sharded_owners(weight, tp_size, scale=0.85, soft_cap=soft_cap, bias=bias)
    outs = _run_masked_greedy_lockstep(
        owners, hidden_states, require_sd, full_bitmask, monkeypatch
    )
    expected = _reference_masked_greedy(
        weight,
        hidden_states,
        require_sd,
        full_bitmask,
        scale=0.85,
        soft_cap=soft_cap,
        bias=bias,
    )
    for out in outs:
        assert out.dtype == torch.int64 and out.shape == (batch, 1)
        assert torch.equal(out, expected)


def test_masked_greedy_edge_cases_bit31_all_inf_ties_and_all_zero(monkeypatch):
    # 256 tokens across TP=4 (64 tokens = 2 words per rank).
    vocab, hidden, tp_size = 256, 4, 4
    weight = torch.zeros((vocab, hidden), dtype=torch.bfloat16)
    # Row 0: only bit 31 of the last word (token 255) is allowed;
    # all lower shards are -inf.
    weight[255, 0] = -100.0  # Very negative finite bf16 still beats -inf!
    weight[10, 0] = 50.0  # Disallowed by mask.
    # Row 1: exact cross-rank tie between token 65 (rank 1) and token 193 (rank 3).
    weight[[65, 193], 1] = 3.0
    weight[0, 1] = 10.0  # Disallowed by mask.
    # Row 2: degenerate all-zero mask across all ranks -> returns token 0
    # (matches full argmax).
    weight[120, 2] = 5.0
    # Row 3: unconstrained (require_sd=False) with all-zero bitmask ->
    # ignores mask, picks 200.
    weight[200, 3] = 7.0

    hidden_states = torch.eye(4, dtype=torch.bfloat16)
    require_sd = torch.tensor([[True], [True], [True], [False]], dtype=torch.bool)
    full_bitmask = torch.zeros((4, 8), dtype=torch.int32)
    # Row 0: set ONLY bit 31 of word 7 (token 255 = 7*32 + 31 -> int32 min -2^31).
    full_bitmask[0, 7] = -2147483648
    # Row 1: allow tokens 65 (word 2, bit 1) and 193 (word 6, bit 1).
    full_bitmask[1, 2] = 1 << 1
    full_bitmask[1, 6] = 1 << 1
    # Row 2 & Row 3: bitmask stays all zeros.

    owners = _sharded_owners(weight, tp_size)
    outs = _run_masked_greedy_lockstep(
        owners, hidden_states, require_sd, full_bitmask, monkeypatch
    )
    expected = _reference_masked_greedy(weight, hidden_states, require_sd, full_bitmask)
    assert expected.view(-1).tolist() == [255, 65, 0, 200]
    for out in outs:
        assert torch.equal(out, expected)


@pytest.mark.parametrize("tp_size", [2, 8])
def test_masked_greedy_spmd_compile_symmetry_and_zero_recompiles(monkeypatch, tp_size):
    from vllm_torchtpu.layers.adapter.sample import (
        distributed_sampling as distributed_sampling_ops,
    )

    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t] * tp_size, dim=dim),
    )
    vocab, hidden = 500, 16  # Non-multiple of 32 -> padding on trailing shard(s).
    owners = _sharded_owners(
        torch.zeros((vocab, hidden), dtype=torch.bfloat16), tp_size, soft_cap=30.0
    )
    shard_words = owners[0].lm_head.num_embeddings_per_partition // 32
    h = torch.zeros((8, hidden), dtype=torch.bfloat16)
    req_slice = torch.zeros((16, 1), dtype=torch.bool)[:8]
    bm_slice = torch.zeros((16, shard_words), dtype=torch.int32)[:8]
    arange = torch.arange(32, dtype=torch.int32)

    codes: list[str] = []
    for r in range(tp_size):
        torch._dynamo.reset()

        def backend(gm, _example_inputs, bucket=codes):
            bucket.append(gm.code)
            return gm.forward

        compiled = torch.compile(
            distributed_sampling_ops.masked_greedy_top_tokens,
            backend=backend,
            fullgraph=True,
            dynamic=False,
        )
        compiled(owners[r], h, req_slice, bm_slice, arange)
        # Second call with standalone tensors (runtime H2D copy) must not recompile.
        req_rt = torch.ones((8, 1), dtype=torch.bool)
        bm_rt = torch.full((8, shard_words), -1, dtype=torch.int32)
        compiled(owners[r], h, req_rt, bm_rt, arange)

    assert len(codes) == tp_size
    for r in range(1, tp_size):
        assert codes[r] == codes[0]


def test_resolve_sharded_greedy_sd_owner_admission_and_fallbacks():
    from vllm_torchtpu.layers.adapter import dp_vocab_parallel

    valid_owner = _sharded_owners(torch.zeros((128, 4)), tp_size=2)[0]
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            valid_owner, dp_lockstep=False, vocab_size=128
        )
        is valid_owner
    )

    # TpuLogitsProcessor is also accepted.
    tpu_lp_owner = _sharded_owners(torch.zeros((128, 4)), tp_size=2)[0]
    with patch.object(
        lp_module,
        "get_current_vllm_config",
        return_value=SimpleNamespace(model_config=None),
    ):
        tpu_lp_owner.logits_processor = dp_vocab_parallel.TpuLogitsProcessor(128)
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            tpu_lp_owner, dp_lockstep=False, vocab_size=128
        )
        is tpu_lp_owner
    )

    # Unaligned shard_vocab (e.g. 96 / 2 = 48, 48 % 32 == 16) -> rejected cleanly.
    unaligned_head = _ShardedHead(torch.zeros((48, 4)), 0, tp_size=2, org_vocab_size=96)
    unaligned_owner = _Owner(unaligned_head, 96)
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            unaligned_owner, dp_lockstep=False, vocab_size=96
        )
        is None
    )

    # Speculative, dp_lockstep, DP_VOCAB_ATTR, added vocab, missing buffers,
    # vocab_size mismatch, soft_cap <= 0, logits_as_input -> all rejected.
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            valid_owner, dp_lockstep=False, vocab_size=128, speculative=True
        )
        is None
    )
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            valid_owner, dp_lockstep=True, vocab_size=128
        )
        is None
    )
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            valid_owner, dp_lockstep=False, vocab_size=129
        )
        is None
    )

    dp_owner = _sharded_owners(torch.zeros((128, 4)), tp_size=2)[0]
    setattr(dp_owner.lm_head, dp_vocab_parallel.DP_VOCAB_ATTR, True)
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            dp_owner, dp_lockstep=False, vocab_size=128
        )
        is None
    )

    added_head = _ShardedHead(
        torch.zeros((64, 4)), 0, tp_size=2, org_vocab_size=128, num_added=4
    )
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            _Owner(added_head, 128), dp_lockstep=False, vocab_size=128
        )
        is None
    )

    no_buf_owner = _sharded_owners(torch.zeros((128, 4)), tp_size=2)[0]
    del no_buf_owner.lm_head._buffers["num_org_vocab_padding"]
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            no_buf_owner, dp_lockstep=False, vocab_size=128
        )
        is None
    )

    bad_cap_owner = _sharded_owners(torch.zeros((128, 4)), tp_size=2, soft_cap=0.0)[0]
    assert (
        greedy_top_tokens.resolve_sharded_greedy_sd_owner(
            bad_cap_owner, dp_lockstep=False, vocab_size=128
        )
        is None
    )


def test_step_eligible_sharded_sd_and_warning_suppression():
    greedy = SamplingParams(temperature=0)
    grammar = SamplingParams(
        temperature=0, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )
    non_greedy_grammar = SamplingParams(
        temperature=0.7, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )

    # Unconstrained greedy -> step_eligible=True, step_eligible_sharded_sd=False.
    assert greedy_top_tokens.step_eligible(*_batch(greedy, greedy))
    assert not greedy_top_tokens.step_eligible_sharded_sd(*_batch(greedy, greedy))

    # Structured / mixed50 greedy -> step_eligible_sharded_sd=True.
    assert greedy_top_tokens.step_eligible_sharded_sd(*_batch(greedy, grammar))
    assert not greedy_top_tokens.step_eligible_sharded_sd(
        *_batch(greedy, non_greedy_grammar)
    )
    assert not greedy_top_tokens.step_eligible_sharded_sd(
        *_batch(grammar, max_num_logprobs=1)
    )
    assert not greedy_top_tokens.step_eligible_sharded_sd(
        *_batch(grammar, logprob_token_ids={"r0": [1]})
    )

    # Runner gating suppresses the full-logits warning when sharded owner is present.
    runner = _runner(torch.zeros(64, 4))
    runner._sharded_greedy_sd_owner = object()
    runner._thinking_budget = None
    runner._trace_replay = None
    runner.input_batch, runner.requests = _batch(greedy, grammar)

    if hasattr(vllm_logger, "_print_warning_once"):
        vllm_logger._print_warning_once.cache_clear()
    records = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = records.append
    vllm_log = logging.getLogger("vllm")
    old_level = vllm_log.level
    old_disable = logging.root.manager.disable
    vllm_log.addHandler(handler)
    vllm_log.setLevel(logging.WARNING)
    logging.disable(logging.NOTSET)
    try:
        assert not runner._greedy_top_tokens_this_step()
        assert runner._sharded_greedy_sd_this_step()
    finally:
        vllm_log.removeHandler(handler)
        vllm_log.setLevel(old_level)
        logging.disable(old_disable)
    assert not any("gather the full logits" in r.getMessage() for r in records)

    # Active thinking budget gates sharded greedy SD off.
    runner._thinking_budget = SimpleNamespace(requests={"r0": 100})
    assert not runner._sharded_greedy_sd_this_step()
    runner._thinking_budget = None

    # A traced request gates it off while in input_batch, not while preempted.
    replay = trace_replay.TraceReplayTracker(
        max_num_reqs=4, device=torch.device("cpu"), upload=lambda _key, host: host
    )
    runner._trace_replay = replay

    def new_req(req_id):
        params = SimpleNamespace(trace_decode_token_ids=[7])
        return SimpleNamespace(req_id=req_id, sampling_params=params)

    replay.update_states(
        SimpleNamespace(
            scheduled_new_reqs=[new_req("preempted_req")], finished_req_ids=set()
        )
    )
    assert runner._sharded_greedy_sd_this_step()
    replay.update_states(
        SimpleNamespace(scheduled_new_reqs=[new_req("r0")], finished_req_ids=set())
    )
    assert not runner._sharded_greedy_sd_this_step()
    runner._trace_replay = None


def test_precompile_sharded_greedy_sd_runs_unrotated(monkeypatch):
    import contextlib

    from vllm_torchtpu.runner import tpu_runner
    from vllm_torchtpu.structured_decoding import StructuredDecodingManager

    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")

    owner = _sharded_owners(torch.zeros((128, 8)), tp_size=2)[0]
    paddings = [8, 16, 32, 64]
    seen_select: list[tuple[int, int]] = []
    seen_sample: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    @contextlib.contextmanager
    def _timed(_name: str):
        yield

    fake_runner = SimpleNamespace(
        vocab_size=128,
        max_num_reqs=64,
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(req_id_to_index={}),
        speculative_config=None,
        num_tokens_paddings=[16, 64],
        num_reqs_paddings=paddings,
        _mtp_prefill_only=False,
        _sharded_greedy_sd_owner=owner,
        _distributed_sampling_owner=None,
        _hidden_states_dtype=torch.bfloat16,
        model_config=SimpleNamespace(get_hidden_size=lambda: 8),
        get_pcp_planner=lambda: SimpleNamespace(
            uses_selected_logits_hidden_states=False
        ),
        _precompile_timed=_timed,
        select_sample_hidden_states=lambda h, idx: (
            seen_select.append((h.shape[0], idx.shape[0])) or h.index_select(0, idx)
        ),
        sample_sharded_greedy_sd=lambda h, req, bm, ar: (
            seen_sample.append((h.shape[0], tuple(req.shape), tuple(bm.shape)))
            or torch.zeros((h.shape[0], 1), dtype=torch.int64)
        ),
    )
    sd_mgr = StructuredDecodingManager(fake_runner)
    sd_mgr.configure_sharded_vocab(owner)
    fake_runner.structured_decoding_manager = sd_mgr

    TPUModelRunner._precompile_sharded_greedy_sd(fake_runner)
    # Exact unrotated order even with TPU_PRECOMPILE_PEER_REPLAY=1 & LOCAL_RANK=3.
    assert [row[0] for row in seen_sample] == paddings
    assert all(req_s == (n, 1) and bm_s == (n, 2) for n, req_s, bm_s in seen_sample)
    assert seen_select == [(16, 8), (16, 16), (64, 8), (64, 16), (64, 32), (64, 64)]


@pytest.mark.parametrize("grammar_is_none", [False, True])
def test_runner_execute_model_and_sample_tokens_sharded_greedy_sd_e2e(
    grammar_is_none,
):
    import contextlib
    from unittest.mock import MagicMock

    import numpy as np
    from runner_output_test_utils import _host_copy_state

    from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
    from vllm_torchtpu.structured_decoding import StructuredDecodingManager

    # 2 requests: r0 structured greedy, r1 unconstrained greedy (mixed50).
    vocab, hidden = 64, 4
    weight = torch.zeros((vocab, hidden), dtype=torch.float32)
    weight[10, 0] = 5.0  # Unconstrained argmax for r0
    weight[3, 0] = 2.0  # Allowed constrained argmax for r0
    weight[42, 1] = 6.0  # Unconstrained argmax for r1
    owner = _sharded_owners(weight, tp_size=1)[0]

    greedy = SamplingParams(temperature=0.0)
    grammar = SamplingParams(
        temperature=0.0, structured_outputs=StructuredOutputsParams(regex="[a]+")
    )
    ib, reqs = _batch(grammar, greedy)
    ib.num_reqs = 2
    ib.req_ids = ["r0", "r1"]
    ib.num_tokens_no_spec = [1, 1]
    ib.token_ids_cpu = np.zeros((2, 8), dtype=np.int32)
    for st in reqs.values():
        st.num_computed_tokens = 0
        st.num_tokens = 1
        st.output_token_ids = []

    h_step = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    select_calls: list[int] = []
    full_logits_calls: list[int] = []

    def _prepare_inputs(_so, start_index, _num_decode, _num_windowed):
        empty = torch.empty(0, dtype=torch.int32)
        return (
            None,
            torch.arange(2, dtype=torch.int32),
            2,
            2,
            2,
            empty,
            empty,
            None,
            None,
            None,
        )

    runner = SimpleNamespace(
        model_adapter=None,
        _pp_handoff=None,
        _dp_step_other_decode=False,
        _thinking_budget=None,
        _trace_replay=None,
        _routed_experts=None,
        _pp_is_first=True,
        _pp_is_last=True,
        _pp_pending_scheduler_output=None,
        _pp_pending_kv_save_nan_check=None,
        execute_model_state=None,
        _update_states=lambda _so: None,
        scheduler_config=SimpleNamespace(async_scheduling=False),
        _mtp_prefill_only=False,
        _reorder_batch_for_rpa=lambda _so: (0, 0),
        _count_input_chunks=lambda _so: (1, 2),
        _dp_coordinated_step=lambda *_a, **_kw: (None, 1),
        _dp_local_prompt_logprob_rows=lambda _so: 0,
        _dp_step_prompt_logprob_rows=0,
        _dp_num_tokens_across_dp=lambda _n: None,
        supports_mm_inputs=False,
        phase_based_profiler=None,
        _is_async_drafter=False,
        _greedy_head_owner=owner,
        _sharded_greedy_sd_owner=owner,
        _distributed_sampling_owner=None,
        vocab_size=vocab,
        max_num_reqs=8,
        device=torch.device("cpu"),
        num_tokens_paddings=[8],
        _min_tokens=SimpleNamespace(any_in=lambda _idx: False),
        _min_tokens_batch_state=lambda: {},
        _repetition_penalty=SimpleNamespace(
            active=lambda _ib: False, begin_step=lambda _ib: False
        ),
        vllm_config=SimpleNamespace(),
        maybe_setup_kv_connector=lambda *_a, **_kw: None,
        input_batch=ib,
        requests=reqs,
        num_prompt_logprobs={},
        _run_dp_dummy_chunk=MagicMock(),
        query_start_loc_np=np.zeros(4, dtype=np.int32),
        _last_sequence_layout_plan=None,
        position_ids=torch.zeros(2, dtype=torch.int32),
        _flush_mamba_state_seed_copies=lambda: None,
        _reset_read_offsets_for_new_requests=lambda *_a: None,
        input_ids=torch.zeros(2, dtype=torch.int32),
        _apply_async_token_substitution=lambda ids, *_a: ids,
        _record_input_staging_fence=lambda: None,
        _get_model_inputs=lambda ids, _mm: (ids, None),
        _token_padding_update=lambda _n: None,
        _pp_take_topk_indices=lambda *_a: None,
        mesh=None,
        _kv_cache_bundle=None,
        _stage_timing=MagicMock(),
        is_pooling_model=False,
        pcp_manager=None,
        sequence_layout_planner=SimpleNamespace(
            maybe_select_logits_hidden_states=lambda _hs, _plan, _idx: None,
            finalize_hidden_states=lambda hs, _plan: hs,
        ),
        select_sample_hidden_states=lambda h, idx: (
            select_calls.append(idx.shape[0]) or h.index_select(0, idx)
        ),
        _logits_at_dp_vocab_rows=lambda h, idx: (
            full_logits_calls.append(idx.shape[0]) or torch.zeros((idx.shape[0], vocab))
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(
            mamba_state_indices=None, unified_mamba_state_indices=None, seq_lens=None
        ),
        mamba_slot_read_offsets=None,
        speculative_config=None,
        _fence_spec_kv_under_token_copy=False,
        _is_dspark_pd_producer=False,
        _adaptive_verification=None,
        _get_sampling_generator=lambda: None,
        _update_mamba_slot_read_offsets=lambda *_a: None,
        _update_num_xla_graphs=lambda *_a: None,
        _prepare_inputs=_prepare_inputs,
        forward_model=MagicMock(return_value=(h_step, None)),
    )
    runner._stage_timing.stage.side_effect = lambda *_a, **_kw: contextlib.nullcontext()
    runner._stage_timing.host_stage.side_effect = lambda *_a, **_kw: (
        contextlib.nullcontext()
    )
    runner._stage_timing.take_samples.return_value = ([], [])
    sd_mgr = StructuredDecodingManager(runner)
    sd_mgr.configure_sharded_vocab(owner)
    runner.structured_decoding_manager = sd_mgr

    for name in (
        "_any_decode",
        "_readmit_trimmed_drafts",
        "_greedy_top_tokens_this_step",
        "_sharded_greedy_sd_this_step",
        "_distributed_sampling_step_eligible",
        "_finalize_hidden_states",
        "_maybe_select_logits_hidden_states",
        "_sample_plain_chunk",
        "_plain_chunk_processors",
        "_sample_sharded_greedy_sd",
        "sample_sharded_greedy_sd",
        "maybe_wait_for_kv_save",
        "get_finished_kv_transfers",
        "_build_kv_connector_output",
        "_sample_tokens_pp_intermediate_stage",
        "sample_tokens",
        "execute_model",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=2,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 1, "r1": 1},
        finished_req_ids=set(),
        has_structured_output_requests=not grammar_is_none,
        scheduled_spec_decode_tokens={},
    )
    grammar_output = (
        None
        if grammar_is_none
        else SimpleNamespace(
            structured_output_request_ids=["r0"],
            # Allow only token 3 (bit 3 of word 0) for r0.
            grammar_bitmask=np.array([[1 << 3, 0]], dtype=np.int32),
        )
    )

    with (
        torch.compiler.set_stance("force_eager"),
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        runner.execute_model(scheduler_output)
        assert runner.execute_model_state is not None
        assert runner.execute_model_state.top_tokens is False
        assert runner.execute_model_state.sharded_greedy_sd is True
        out = runner.sample_tokens(grammar_output)

    assert select_calls == [2]
    assert full_logits_calls == []
    if grammar_is_none:
        assert out.sampled_token_ids == [[10], [42]]
    else:
        assert out.sampled_token_ids == [[3], [42]]
