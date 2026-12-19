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

import ast
import contextlib
import inspect
import logging
import math
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from runner_input_test_utils import _make_sample_runner
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.config import DeviceConfig, LoRAConfig, VllmConfig, set_current_vllm_config
from vllm.config.reasoning import ReasoningConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    LogitsProcessorWithLoRA,
    LoRAMapping,
)
from vllm.lora.layers import logits_processor as lora_lp_module
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers import vocab_parallel_embedding as vpe
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

import vllm_torchtpu
from tests.runner.greedy_top_tokens_test_utils import set_greedy_top_tokens
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.lora.torch_punica_tpu import PunicaWrapperTPU
from vllm_torchtpu.runner import (
    distributed_sampling,
    greedy_top_tokens,
    min_tokens,
    tpu_runner,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import CachedRequestState


@pytest.fixture(autouse=True)
def _tpu_logits_processor_heads(monkeypatch):
    """The patch registry installs the TPU heads at platform activation and
    worker init; these tests apply the same callback and restore vLLM's
    LogitsProcessor afterwards."""
    monkeypatch.setattr(
        LogitsProcessor, "get_top_tokens", LogitsProcessor.get_top_tokens
    )
    monkeypatch.setattr(
        LogitsProcessor,
        "get_topk_candidates",
        getattr(LogitsProcessor, "get_topk_candidates", None),
        raising=False,
    )
    greedy_top_tokens.patch_logits_processor_heads()


def test_importing_the_module_does_not_patch_logits_processor():
    """Only the registered patch replaces vLLM's methods; an import alone
    (tpu_runner imports this module in every process) leaves them alone."""
    code = (
        "from vllm.model_executor.layers.logits_processor import LogitsProcessor\n"
        "upstream = LogitsProcessor.get_top_tokens\n"
        "from vllm_torchtpu.runner import greedy_top_tokens as g\n"
        "assert LogitsProcessor.get_top_tokens is upstream\n"
        "assert not hasattr(LogitsProcessor, 'get_topk_candidates')\n"
        "g.patch_logits_processor_heads()\n"
        "assert LogitsProcessor.get_top_tokens is g.tpu_get_top_tokens\n"
        "assert LogitsProcessor.get_topk_candidates is g.tpu_get_topk_candidates\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, num_pad, org_vocab_size=None, bias=None):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, num_org_vocab_padding=num_pad
        )
        # The whole head's vocabulary, padded and real (VocabParallelEmbedding).
        self.org_vocab_size_padded = weight.shape[0] * tp_size
        self.org_vocab_size = (
            self.org_vocab_size_padded - num_pad
            if org_vocab_size is None
            else org_vocab_size
        )
        # No added vocabulary.
        self.num_embeddings = self.org_vocab_size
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
                vocab,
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


def test_target_head_stays_stock_under_ep_dp_with_a_tp_head():
    # Busy engines would choose fast/stock per step; idle lockstep dummies
    # always replay the stock logits program.
    assert greedy_top_tokens.target_head_dp_mode(False, 8) == "fast"
    assert greedy_top_tokens.target_head_dp_mode(True, 1) == "fast"
    assert greedy_top_tokens.target_head_dp_mode(True, 2) == "stock"
    assert greedy_top_tokens.target_head_dp_mode(True, 8) == "stock"


def test_draft_head_resolves_under_ep_dp_lockstep(monkeypatch):
    """DP4 x TP2: the draft's argmax program is the same on busy and idle
    engines, so the proposer resolves its head owner as off lockstep, where
    the target's would refuse."""
    from vllm_torchtpu.spec_decode import eagle3

    owner = _Owner(_shards(torch.zeros(8, 2), 2)[0])
    seen = []

    def resolve(model, dp_lockstep):
        seen.append(dp_lockstep)
        return owner

    set_greedy_top_tokens(monkeypatch)
    monkeypatch.setattr(greedy_top_tokens, "resolve_head_owner", resolve)
    proposer = SimpleNamespace(
        draft_model=SimpleNamespace(draft_id_to_target_id=None),
        vllm_config=SimpleNamespace(),
        runner=SimpleNamespace(_dp_lockstep_enabled=lambda: True),
        _dp_lockstep_sharded=lambda: False,
        _draft_replicated=True,
    )
    eagle3.Eagle3Proposer._init_draft_greedy_head(proposer)
    assert seen == [False]
    assert proposer._draft_greedy_head_owner is owner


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


def test_heads_with_added_vocabulary_keep_the_full_logits():
    """A head with added vocabulary holds it after each shard's padding: 250
    tokens padded to 256, then the 40 added ones in rows 256 to 295. The
    argmax and the top-32 candidates mask only the shard's last 6 rows and
    map row r to id r, so padding rows stay live and token 250 comes back as
    256. Neither TPU_GREEDY_TOP_TOKENS nor tpu_vocab_parallel_sampling takes
    such a head; the same head without the added rows is taken."""

    def owner(num_embeddings):
        module = torch.nn.Module()
        module.lm_head = vpe.ParallelLMHead(
            num_embeddings,
            8,
            params_dtype=torch.float32,
            org_num_embeddings=250,
            padding_size=64,
            disable_tp=True,
        )
        module.logits_processor = LogitsProcessor(num_embeddings, 250)
        return module

    greedy = distributed_sampling.VocabParallelSamplingConfig.GREEDY
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        added, plain = owner(290), owner(250)
    assert added.lm_head.weight.shape[0] == 320
    with pytest.raises(NotImplementedError, match="40 added vocabulary rows"):
        greedy_top_tokens.resolve_head_owner(added, dp_lockstep=False)
    assert distributed_sampling.resolve_greedy_head_owner(added, False, greedy) is None
    assert greedy_top_tokens.resolve_head_owner(plain, dp_lockstep=False) is plain
    assert distributed_sampling.resolve_greedy_head_owner(plain, False, greedy) is plain


def test_heads_with_added_vocabulary_are_refused_on_every_rank(monkeypatch):
    """TP 2: 250 tokens padded to 256 and 10 added ones padded to 64 give each
    rank 128 original rows and 32 added rows. Rank 0 holds all 10 added
    tokens and rank 1 none, so rank 1's own shard_indices.num_added_elements
    is 0. Rank 1 must still refuse the head, as rank 0 does, or the ranks
    would disagree; the same head without the added rows is taken."""
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)

    def owner(num_embeddings):
        module = torch.nn.Module()
        module.lm_head = vpe.ParallelLMHead(
            num_embeddings,
            8,
            params_dtype=torch.float32,
            org_num_embeddings=250,
            padding_size=64,
        )
        module.logits_processor = LogitsProcessor(num_embeddings, 250)
        return module

    greedy = distributed_sampling.VocabParallelSamplingConfig.GREEDY
    with (
        patch.object(vpe, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(vpe, "get_tensor_model_parallel_world_size", return_value=2),
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))),
    ):
        added, plain = owner(260), owner(250)
    assert added.lm_head.tp_size == 2
    assert added.lm_head.weight.shape[0] == 160
    assert added.lm_head.shard_indices.num_added_elements == 0
    with pytest.raises(NotImplementedError, match="10 added vocabulary rows"):
        greedy_top_tokens.resolve_head_owner(added, dp_lockstep=False)
    assert distributed_sampling.resolve_greedy_head_owner(added, False, greedy) is None
    assert distributed_sampling.resolve_head_owner(added, dp_lockstep=False) is None
    assert greedy_top_tokens.resolve_head_owner(plain, dp_lockstep=False) is plain
    assert distributed_sampling.resolve_greedy_head_owner(plain, False, greedy) is plain
    assert distributed_sampling.resolve_head_owner(plain, dp_lockstep=False) is plain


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
    runner._draft_path_greedy_top_tokens = False
    # Main's distributed sampling off, as by default.
    runner._distributed_sampling_owner = None
    runner.speculative_config = speculative_config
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


def test_runner_topk_candidates_step_choice(monkeypatch):
    from vllm_torchtpu import envs

    sampled = SamplingParams(temperature=0.6, top_k=20)
    runner = _runner(torch.zeros(8, 2))
    runner.input_batch, runner.requests = _batch(sampled)
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    # Main's default (no candidate blocks) keeps the full logits.
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 0)
    assert not runner._topk_candidates_this_step()

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    assert runner._topk_candidates_this_step()

    # A head owner from main's tpu_vocab_parallel_sampling alone: main samples
    # those steps from the full logits, and so does this step.
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", False)
    assert tpu_runner._packed_candidates_owner(runner._greedy_head_owner, False) is None
    assert not runner._topk_candidates_this_step()
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    assert runner._topk_candidates_this_step()

    # A request below min_tokens needs the full logits to mask its stops.
    runner._min_tokens.add(
        "r0",
        SamplingParams(temperature=0.6, top_k=20, min_tokens=4, stop_token_ids=[2]),
    )
    assert not runner._topk_candidates_this_step()
    runner._min_tokens = min_tokens.MinTokensTracker()
    assert runner._topk_candidates_this_step()

    # A request with repetition_penalty needs the full logits to penalize.
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: True)
    assert not runner._topk_candidates_this_step()
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: False)
    assert runner._topk_candidates_this_step()

    # A request with logprob_token_ids and no logprobs: sample_tokens computes
    # those logprobs from the full logits, and asserts that no packed-candidate
    # step needs logprobs.
    runner.input_batch, runner.requests = _batch(
        sampled, logprob_token_ids={"r0": [1, 2]}
    )
    assert runner.input_batch.max_num_logprobs is None
    assert not runner._topk_candidates_this_step()
    runner.input_batch, runner.requests = _batch(sampled)
    assert runner._topk_candidates_this_step()

    # An engine that runs main's distributed sampling samples the step there.
    runner._distributed_sampling_owner = runner._greedy_head_owner
    assert not runner._topk_candidates_this_step()
    runner._distributed_sampling_owner = None

    # A LoRA lm_head: the candidates would drop its delta.
    runner._greedy_head_owner = _lora_owner(monkeypatch)
    assert not greedy_top_tokens.topk_candidates_supported(runner._greedy_head_owner)
    assert not runner._topk_candidates_this_step()

    runner._greedy_head_owner = None
    assert not runner._topk_candidates_this_step()


def test_candidate_head_warmup_follows_the_serving_gate(monkeypatch):
    """The candidate heads are warmed only where steps can serve from them:
    with TPU_GREEDY_TOP_TOKENS and the option on and a head that gives
    candidates, not under an lm_head LoRA, not with either option off, and not
    where main's distributed sampling samples the steps."""
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    runner = _runner(torch.zeros(8, 2))
    calls = []
    runner.compute_selected_topk_candidates = lambda *args: calls.append(args)
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 2)
    runner.num_tokens_paddings = [16]
    runner._selected_logits_lengths = lambda _num_tokens: [8]
    runner._hidden_states_dtype = torch.float32
    runner.device = torch.device("cpu")
    runner._precompile_timed = lambda _name: contextlib.nullcontext()
    runner.get_pcp_planner = lambda: SimpleNamespace(
        uses_selected_logits_hidden_states=False
    )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda _out: None)

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(calls) == 1
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 0)
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(calls) == 1
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    runner._distributed_sampling_owner = runner._greedy_head_owner
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(calls) == 1
    runner._distributed_sampling_owner = None
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", False)
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(calls) == 1
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    runner._greedy_head_owner = _lora_owner(monkeypatch)
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(calls) == 1


def test_packed_sampler_is_warmed_only_where_steps_can_take_it(monkeypatch):
    """_precompile_sample_from_logits warms sample_from_packed_candidates under
    the serving gate's conditions: with TPU_GREEDY_TOP_TOKENS and the candidate
    option on, and not where main's distributed sampling samples the steps. A
    head owner set by main's tpu_vocab_parallel_sampling alone warms nothing."""
    from vllm_torchtpu import envs

    packed = []
    runner = SimpleNamespace(
        num_reqs_paddings=[4],
        _hidden_states_dtype=torch.float32,
        device=torch.device("cpu"),
        _dummy_logits=lambda n: torch.zeros((n, 8)),
        _topk_candidate_blocks=lambda: 0,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        sample_from_logits_func=lambda *_a, **_k: torch.zeros(1),
        sample_from_packed_candidates=lambda *a: packed.append(a[0].shape),
        speculative_config=None,
        _greedy_head_owner=_Owner(_shards(torch.zeros(8, 2), 1)[0]),
        _draft_path_greedy_top_tokens=False,
        _distributed_sampling_owner=None,
    )
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *_a: None)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)

    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", False)
    TPUModelRunner._precompile_sample_from_logits(runner)
    assert packed == []

    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    runner._distributed_sampling_owner = runner._greedy_head_owner
    TPUModelRunner._precompile_sample_from_logits(runner)
    assert packed == []

    runner._distributed_sampling_owner = None
    TPUModelRunner._precompile_sample_from_logits(runner)
    assert packed == [(4, 2 * greedy_top_tokens.LOCAL_TOPK_CANDIDATES)]


def test_the_packed_candidates_follow_the_draft_path_section_without_the_env_key(
    monkeypatch,
):
    """p08's decode leg: the Qwen3.5 default turns
    tpu_draft_path.greedy_top_tokens on, TPU_SAMPLER_TOPK_CANDIDATES is 40 and
    TPU_GREEDY_TOP_TOKENS is unset. The steps then take the packed candidates
    and both candidate warmups run, as with the key at 1; a set key still
    wins, and with the section off and the key unset nothing changes."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.spec_decode import draft_path_options

    if "TPU_GREEDY_TOP_TOKENS" in vars(envs):
        monkeypatch.delattr(envs, "TPU_GREEDY_TOP_TOKENS")
    monkeypatch.delenv("TPU_GREEDY_TOP_TOKENS", raising=False)
    assert envs.TPU_GREEDY_TOP_TOKENS is None
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *_a: None)
    section_on = SimpleNamespace(
        additional_config={"tpu_draft_path": {"greedy_top_tokens": True}}
    )

    sampled = SamplingParams(temperature=0.6, top_k=20)
    runner = _runner(torch.zeros(8, 2))
    runner.input_batch, runner.requests = _batch(sampled)
    runner._draft_path_greedy_top_tokens = draft_path_options.get(
        section_on
    ).greedy_top_tokens
    assert runner._topk_candidates_this_step()

    heads = []
    runner.compute_selected_topk_candidates = lambda *args: heads.append(args)
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 2)
    runner.num_tokens_paddings = [16]
    runner._selected_logits_lengths = lambda _num_tokens: [8]
    runner._hidden_states_dtype = torch.float32
    runner.device = torch.device("cpu")
    runner._precompile_timed = lambda _name: contextlib.nullcontext()
    runner.get_pcp_planner = lambda: SimpleNamespace(
        uses_selected_logits_hidden_states=False
    )
    TPUModelRunner._precompile_compute_topk_candidates(runner)
    assert len(heads) == 1

    packed = []
    sampler = SimpleNamespace(
        num_reqs_paddings=[4],
        _hidden_states_dtype=torch.float32,
        device=torch.device("cpu"),
        _dummy_logits=lambda n: torch.zeros((n, 8)),
        _topk_candidate_blocks=lambda: 0,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        sample_from_logits_func=lambda *_a, **_k: torch.zeros(1),
        sample_from_packed_candidates=lambda *a: packed.append(a[0].shape),
        speculative_config=None,
        _greedy_head_owner=runner._greedy_head_owner,
        _draft_path_greedy_top_tokens=True,
        _distributed_sampling_owner=None,
    )
    TPUModelRunner._precompile_sample_from_logits(sampler)
    assert packed == [(4, 2 * greedy_top_tokens.LOCAL_TOPK_CANDIDATES)]

    # A set key wins over the section.
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", False)
    assert not runner._topk_candidates_this_step()
    # The section off and the key unset: off, as on main.
    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", None)
    runner._draft_path_greedy_top_tokens = False
    assert not runner._topk_candidates_this_step()


def test_the_candidate_block_verify_takes_some_but_not_all_of_the_vocabulary():
    """Serving and its warmup share the rule: the candidate blocks must be
    some of the vocabulary but not all of it."""
    assert tpu_runner._candidate_block_verify_fits(40, 248320)
    assert not tpu_runner._candidate_block_verify_fits(0, 248320)
    assert not tpu_runner._candidate_block_verify_fits(248320 // 128, 248320)


def test_runner_keeps_thinking_budget_steps_off_the_topk_candidates(monkeypatch):
    from vllm.config.reasoning import ReasoningConfig

    from vllm_torchtpu import envs
    from vllm_torchtpu.runner.thinking_budget_tracker import ThinkingBudgetTracker

    monkeypatch.setattr(envs, "TPU_GREEDY_TOP_TOKENS", True)
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    sampled = SamplingParams(temperature=0.6, top_k=20)
    runner = _runner(torch.zeros(8, 2))
    runner.input_batch, runner.requests = _batch(sampled, sampled)
    reasoning = ReasoningConfig(reasoning_parser="qwen3")
    reasoning._reasoning_start_token_ids = [5]
    reasoning._reasoning_end_token_ids = [6]
    reasoning._natural_reasoning_end_token_ids = [6]
    reasoning._enabled = True
    runner._thinking_budget = ThinkingBudgetTracker(
        reasoning, max_num_reqs=4, device=torch.device("cpu")
    )
    # Thinking budgets configured, but no request has one.
    assert runner._topk_candidates_this_step()

    # A budgeted request outside the batch leaves the step on the candidates.
    runner._thinking_budget.add(
        "elsewhere", SamplingParams(thinking_token_budget=8), [1]
    )
    assert runner._topk_candidates_this_step()

    # One in the batch needs the full logits: its chunk processors cannot
    # rewrite packed candidates.
    runner._thinking_budget.add("r1", SamplingParams(thinking_token_budget=8), [1])
    assert not runner._topk_candidates_this_step()
    runner._thinking_budget.discard(["r1"])
    assert runner._topk_candidates_this_step()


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


def _fused_greedy_verifies_and_unfused(monkeypatch, synthetic, seed, device):
    """Both fused greedy verifies run on `device` (from the logits, then from
    the top tokens) and the unfused two-step path on CPU, on _verify_chunk's
    three requests, as token lists."""
    runner, logits, tokens, md = _verify_chunk(monkeypatch, synthetic=synthetic)
    sampler = runner.rejection_sampler
    # The draws the unfused path takes from its generator at `seed`.
    accept_u = (
        torch.rand(
            md.draft_token_ids.shape, generator=torch.Generator().manual_seed(seed)
        )
        if synthetic
        else None
    )

    def on_device(t):
        return None if t is None else t.to(device)

    args = (
        on_device(md.bonus_logits_indices),
        on_device(md.target_logits_indices),
        on_device(md.draft_token_ids),
        on_device(md.draft_lengths),
        on_device(md.segment_ids),
        on_device(md.group_indices),
        K,
        on_device(accept_u),
        on_device(sampler.synthetic_conditional_rates),
        sampler.synthetic_mode,
    )
    from_logits = tpu_runner._fused_greedy_verify_from_logits(on_device(logits), *args)
    from_tokens = tpu_runner._fused_greedy_verify_from_top_tokens(
        on_device(tokens), *args
    )
    full = _sample(runner, logits, md, top_tokens=False, seed=seed)
    return from_logits.cpu().tolist(), from_tokens.cpu().tolist(), full.tolist()


@pytest.mark.parametrize(("synthetic", "seed"), [(False, 0), (True, 0), (True, 3)])
def test_fused_greedy_verify_matches_the_unfused_path(monkeypatch, synthetic, seed):
    # On TPU, _sample_spec_verify_chunk runs the greedy verify as one program
    # from the logits or from the top tokens; same tokens as the two-step path.
    with torch.compiler.set_stance("force_eager"):
        from_logits, from_tokens, full = _fused_greedy_verifies_and_unfused(
            monkeypatch, synthetic, seed, torch.device("cpu")
        )

    assert from_logits == full
    assert from_tokens == full


@pytest.mark.tpu_test
@pytest.mark.parametrize(("synthetic", "seed"), [(False, 0), (True, 0), (True, 3)])
def test_fused_greedy_verifies_compiled_on_tpu_match_the_unfused_path(
    monkeypatch, synthetic, seed
):
    """Both fused greedy verifies, compiled on TPU, give the unfused path's
    tokens (eager, CPU), the exact tie row included."""
    import torch_tpu  # noqa: F401

    from_logits, from_tokens, full = _fused_greedy_verifies_and_unfused(
        monkeypatch, synthetic, seed, torch.device("tpu")
    )

    assert from_logits == full
    assert from_tokens == full


def test_sampler_draws_in_graph_only_for_the_candidate_samplers_on_tpu(monkeypatch):
    from vllm_torchtpu import envs

    runner = _runner(torch.zeros(8, 2))
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 40)
    runner.device = torch.device("cpu")
    assert not runner._sampler_draws_in_graph()
    runner.device = SimpleNamespace(type="tpu", index=0)
    assert runner._sampler_draws_in_graph()
    # Without the candidate samplers every draw stays on the sampling
    # generator, so main's random stream is unchanged.
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 0)
    assert not runner._sampler_draws_in_graph()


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


def _resolved_owners(weight, tp_size, quantize, python_pad, bias=None):
    """One resolved head owner per TP shard, with vLLM's stock LogitsProcessor
    (each shard quantized to W8A8 FP8 first with `quantize`). With
    `python_pad`, every shard's Python padding count is overwritten after its
    tensor buffers are registered, so only the buffer knows the padding."""
    owners = []
    for shard in _shards(weight, tp_size, bias=bias):
        if quantize:
            greedy_top_tokens.quantize_lm_head(shard, "fp8")
        owner = _Owner(shard)
        owner.logits_processor.vocab_size = weight.shape[0]
        greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False)
        if python_pad is not None:
            shard.shard_indices.num_org_vocab_padding = python_pad
        owners.append(owner)
    return owners


def _vocab_parallel_top_tokens_dim0(
    weight, hidden_states, tp_size, monkeypatch, quantize=False, python_pad=None
):
    """Play back tensor_model_parallel_all_gather honoring dim=0 (as
    DeviceCommunicatorBase.all_gather does on TPU)."""
    owners = _resolved_owners(weight, tp_size, quantize, python_pad)

    recorded = []
    seen_dims = []

    def record_dim0(tensor, dim=-1):
        seen_dims.append(dim)
        recorded.append(tensor)
        if dim == 0:
            return tensor.repeat(tp_size, *([1] * (tensor.ndim - 1)))
        return tensor.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record_dim0)
    for owner in owners:
        greedy_top_tokens.top_tokens(owner, hidden_states)

    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim=-1: torch.cat(recorded, dim=dim),
    )
    out = greedy_top_tokens.top_tokens(owners[0], hidden_states)
    if tp_size > 1:
        assert all(d == 0 for d in seen_dims)
        assert all(
            t.dtype == torch.float32 and t.shape == (hidden_states.shape[0], 2)
            for t in recorded
        )
    return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_tpu_dim0_and_buffer_top_tokens_match_full_logits_argmax(
    monkeypatch, dtype, tp_size
):
    gen = torch.Generator().manual_seed(100 + tp_size)
    weight = torch.randn(301, 32, generator=gen).to(dtype)
    hidden_states = torch.randn(17, 32, generator=gen).to(dtype)

    got = _vocab_parallel_top_tokens_dim0(weight, hidden_states, tp_size, monkeypatch)

    assert got.dtype == torch.int64 and got.shape == (17, 1)
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


@pytest.mark.parametrize("tp_size", [1, 4])
def test_bfloat16_negative_zero_and_positive_zero_ties(monkeypatch, tp_size):
    weight = torch.full((16, 2), -1.0, dtype=torch.bfloat16)
    # Row 0: token 1 has -0.0 (-1.0 * 0.0 + 0.0), token 5 has +0.0, rest are -2.0.
    weight[:, 1] = -2.0
    weight[1, 1] = torch.tensor(-0.0, dtype=torch.bfloat16)
    weight[5, 1] = torch.tensor(0.0, dtype=torch.bfloat16)
    hidden_states = torch.tensor([[0.0, 1.0]], dtype=torch.bfloat16)

    got = _vocab_parallel_top_tokens_dim0(weight, hidden_states, tp_size, monkeypatch)

    assert got.item() == 1
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


@pytest.mark.parametrize("quantize", [False, True], ids=["bf16", "w8a8"])
@pytest.mark.parametrize("path", ["top_tokens", "topk_candidates"])
def test_every_rank_masks_its_padding_from_the_head_buffer(monkeypatch, path, quantize):
    """Each rank masks its vocab padding with the head's num_org_vocab_padding
    buffer, a program input, so every rank runs one compiled program. Here the
    shards' Python padding counts are zeroed, so a path that decided or masked
    from them would let a padding row (built to win) through."""
    gen = torch.Generator().manual_seed(7)
    vocab, tp_size = 301, 4  # 76 rows per rank; the last rank pads 3
    weight = torch.randn(vocab, 32, generator=gen) * 0.01
    hidden_states = torch.rand(7, 32, generator=gen) + 0.1
    if path == "top_tokens":
        got = _vocab_parallel_top_tokens_dim0(
            weight, hidden_states, tp_size, monkeypatch, quantize, python_pad=0
        )
        assert int(got.max()) < vocab
        if not quantize:
            assert torch.equal(got, _full_logits_tokens(weight, hidden_states))
    else:
        packed = _vocab_parallel_topk_candidates_dim0(
            weight, hidden_states, tp_size, monkeypatch, quantize, python_pad=0
        )
        num_cand = greedy_top_tokens.LOCAL_TOPK_CANDIDATES * tp_size
        cand_logits, cand_ids = packed[:, :num_cand], packed[:, num_cand:]
        assert int(cand_ids[cand_logits > -1e30].max()) < vocab


def _vocab_parallel_topk_candidates_dim0(
    weight,
    hidden_states,
    tp_size,
    monkeypatch,
    quantize=False,
    python_pad=None,
    bias=None,
):
    """Play back tensor_model_parallel_all_gather honoring dim=0 for
    tpu_get_topk_candidates across all TP shards."""
    owners = _resolved_owners(weight, tp_size, quantize, python_pad, bias)

    recorded = []
    seen_dims = []

    def record_dim0(tensor, dim=-1):
        seen_dims.append(dim)
        recorded.append(tensor)
        if dim == 0:
            return tensor.repeat(tp_size, *([1] * (tensor.ndim - 1)))
        return tensor.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record_dim0)
    for owner in owners:
        greedy_top_tokens.topk_candidates(owner, hidden_states)

    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim=-1: torch.cat(recorded, dim=dim),
    )
    out = greedy_top_tokens.topk_candidates(owners[0], hidden_states)
    k_local = greedy_top_tokens.LOCAL_TOPK_CANDIDATES
    if tp_size > 1:
        assert all(d == 0 for d in seen_dims)
        assert all(
            t.dtype == torch.float32 and t.shape == (hidden_states.shape[0], k_local, 2)
            for t in recorded
        )
    return out


class _StepStopped(Exception):
    pass


class _EntryRunner:
    """A runner stand-in that runs `call` at execute_model's first read of it,
    inside the grad mode execute_model gives its body, then stops."""

    def __init__(self, call):
        self._call = call

    def __getattr__(self, name):
        self._call()
        raise _StepStopped


# Per family of sampling programs: the two programs execute_model calls under
# its no_grad, and the warm-up that compiles them.
_WARMED_PROGRAMS = {
    "topk_candidates": (
        "compute_selected_topk_candidates",
        "compute_topk_candidates_from_hidden_states",
        "_precompile_compute_topk_candidates",
    ),
    "top_tokens": (
        "compute_selected_top_tokens",
        "compute_top_tokens_from_hidden_states",
        "_precompile_compute_top_tokens",
    ),
}


def _serving_compiles(monkeypatch, pcp, family, drafter):
    """Compile the family's real programs on a CPU head, warm them with the
    runner's warm-up, then call them from inside execute_model at a warmed
    shape; return what that call compiled. With `drafter`, an async drafter
    (K = 1) and a verify step's 16 logits rows, which is no request bucket."""
    selected_name, from_hidden_name, warm_name = _WARMED_PROGRAMS[family]
    torch._dynamo.reset()
    try:
        gen = torch.Generator().manual_seed(5)
        owner = _Owner(_HeadShard(torch.randn(256, 16, generator=gen), 0, 1, 0))
        greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False)
        compiles = []

        def backend(gm, example_inputs):
            compiles.append(len(example_inputs))
            return gm.forward

        def compiled(method):
            fn = inspect.unwrap(getattr(TPUModelRunner, method))
            return torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)

        selected, from_hidden = compiled(selected_name), compiled(from_hidden_name)
        runner = SimpleNamespace(
            _greedy_head_owner=owner,
            _draft_path_greedy_top_tokens=False,
            model_config=SimpleNamespace(get_hidden_size=lambda: 16),
            num_tokens_paddings=[8, 16],
            num_reqs_paddings=[4, 8],
            max_num_reqs=8,
            _is_async_drafter=drafter,
            _mtp_prefill_only=False,
            speculative_config=SimpleNamespace(num_speculative_tokens=1),
            _hidden_states_dtype=torch.float32,
            device=torch.device("cpu"),
            get_pcp_planner=lambda: SimpleNamespace(
                uses_selected_logits_hidden_states=pcp
            ),
            _update_num_xla_graphs=lambda _name: None,
            # The top-token warm-up warms the candidates first; not under test.
            _precompile_compute_topk_candidates=lambda: None,
            # Main's distributed sampling off, as by default.
            _distributed_sampling_owner=None,
        )
        # The real pass timer, which runs each warm-up under no_grad.
        runner._precompile_timed = TPUModelRunner._precompile_timed.__get__(runner)
        setattr(runner, selected_name, lambda h, i: selected(runner, h, i))
        setattr(runner, from_hidden_name, lambda h: from_hidden(runner, h))
        runner._selected_logits_lengths = lambda n: (
            TPUModelRunner._selected_logits_lengths(runner, n)
        )
        runner._from_hidden_states_lengths = lambda: (
            TPUModelRunner._from_hidden_states_lengths(runner)
        )
        runner._spec_verify_bucket_reachable = lambda n, r: (
            TPUModelRunner._spec_verify_bucket_reachable(runner, n, r)
        )
        monkeypatch.setattr(tpu_runner, "_packed_candidates_owner", lambda o, _on: o)
        monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
        getattr(TPUModelRunner, warm_name)(runner)
        warmed = len(compiles)
        assert warmed, "the warm-up compiled nothing"

        rows = 16 if drafter else 8
        assert (rows in runner.num_reqs_paddings) != drafter

        def serve():
            getattr(runner, selected_name)(
                torch.zeros(16, 16), torch.zeros(rows, dtype=torch.int32)
            )
            if pcp:
                getattr(runner, from_hidden_name)(torch.zeros(rows, 16))

        with pytest.raises(_StepStopped):
            TPUModelRunner.execute_model(_EntryRunner(serve), None)
        return compiles[warmed:]
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("drafter", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_the_warmed_topk_candidates_serve_execute_model_without_compiling(
    monkeypatch, pcp, drafter
):
    """execute_model computes a step's packed top-k candidates under its
    no_grad, and dynamo guards on grad mode. The real candidate programs,
    warmed by _precompile_compute_topk_candidates and then called from inside
    execute_model at a warmed shape, do not compile again; with an async
    drafter, that includes a verify length that is no request bucket."""
    assert _serving_compiles(monkeypatch, pcp, "topk_candidates", drafter) == []


@pytest.mark.parametrize("drafter", [False, True])
@pytest.mark.parametrize("pcp", [False, True])
def test_the_warmed_top_tokens_serve_execute_model_without_compiling(
    monkeypatch, pcp, drafter
):
    """The same for the greedy top-token programs, which execute_model also
    calls under its no_grad: warmed by _precompile_compute_top_tokens, they do
    not compile again, also at an async drafter's verify length."""
    assert _serving_compiles(monkeypatch, pcp, "top_tokens", drafter) == []


@pytest.mark.parametrize("vocab_size", [301, 2100])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_tpu_topk_candidates_contain_global_top20(
    monkeypatch, vocab_size, dtype, tp_size
):
    gen = torch.Generator().manual_seed(200 + vocab_size + tp_size)
    # Give every row 20 clearly separated top tokens placed across several
    # blocks of 64 per shard so both the 2-stage block reducer (shard_vocab >=
    # 2048, 32 blocks of 64) and the direct topk fallback (shard_vocab < 2048)
    # preserve the exact global Top-20.
    weight = (torch.randn(vocab_size, 16, generator=gen) * 0.1).to(dtype)
    hidden_states = torch.zeros(5, 16, dtype=dtype)
    per_rank = math.ceil(vocab_size / tp_size)
    for r in range(5):
        hidden_states[r, r % 16] = 1.0
        # Choose up to 8 blocks of 64 inside each shard
        eligible_ids = []
        for rank in range(tp_size):
            shard_start = rank * per_rank
            shard_end = min(vocab_size, (rank + 1) * per_rank)
            if shard_end <= shard_start:
                continue
            n_blocks = math.ceil((shard_end - shard_start) / 64)
            chosen_blks = torch.randperm(n_blocks, generator=gen)[: min(8, n_blocks)]
            for b in chosen_blks.tolist():
                b_start = shard_start + b * 64
                b_end = min(shard_end, b_start + 64)
                eligible_ids.extend(range(b_start, b_end))
        perm = torch.randperm(len(eligible_ids), generator=gen)[:20]
        top_ids = [eligible_ids[i] for i in perm.tolist()]
        for rank_idx, tid in enumerate(top_ids):
            weight[tid, r % 16] = float(50 - rank_idx)

    packed = _vocab_parallel_topk_candidates_dim0(
        weight, hidden_states, tp_size, monkeypatch
    )
    num_cand = greedy_top_tokens.LOCAL_TOPK_CANDIDATES * tp_size
    assert packed.dtype == torch.float32
    assert packed.shape == (5, 2 * num_cand)

    cand_logits = packed[:, :num_cand]
    cand_ids = packed[:, num_cand:].to(torch.int64)
    # Out-of-vocab padding tokens must never appear as valid unmasked candidates.
    valid_mask = cand_logits > -1e30
    assert int(cand_ids[valid_mask].max().item()) < vocab_size

    full_logits = (hidden_states @ weight.T).to(torch.float32)
    ref_top20_vals, ref_top20_ids = torch.topk(full_logits, k=20, dim=-1)
    cand_top20_vals, cand_top20_pos = torch.topk(cand_logits, k=20, dim=-1)
    cand_top20_ids = torch.gather(cand_ids, 1, cand_top20_pos)

    assert torch.equal(cand_top20_ids, ref_top20_ids)
    assert torch.allclose(cand_top20_vals, ref_top20_vals, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("quantize", [False, True], ids=["bf16", "w8a8"])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_topk_candidates_forward_head_bias(monkeypatch, tp_size, quantize):
    """The packed candidates are those of the logits with the head's bias
    added, as top_tokens' token is: a biased head's global top-20 tokens and
    logits come out of the candidates exactly. A W8A8 head with a bias takes
    the full-precision path, since the quantized local top-32 adds no bias."""
    gen = torch.Generator().manual_seed(40 + tp_size)
    vocab = 301
    weight = torch.randn(vocab, 16, generator=gen) * 0.1
    hidden_states = torch.randn(5, 16, generator=gen)
    # A bias far larger than the logits decides the top tokens.
    bias = torch.randn(vocab, generator=gen) * 20.0

    packed = _vocab_parallel_topk_candidates_dim0(
        weight, hidden_states, tp_size, monkeypatch, quantize=quantize, bias=bias
    )

    num_cand = greedy_top_tokens.LOCAL_TOPK_CANDIDATES * tp_size
    cand_logits = packed[:, :num_cand]
    cand_ids = packed[:, num_cand:].to(torch.int64)
    ref_vals, ref_ids = torch.topk(hidden_states @ weight.T + bias, k=20, dim=-1)
    top_vals, top_pos = torch.topk(cand_logits, k=20, dim=-1)
    assert torch.equal(torch.gather(cand_ids, 1, top_pos), ref_ids)
    assert torch.allclose(top_vals, ref_vals, atol=1e-4, rtol=1e-4)
    unbiased_ids = torch.topk(hidden_states @ weight.T, k=20, dim=-1).indices
    assert not torch.equal(unbiased_ids, ref_ids)


def test_topk_candidates_step_eligible():
    greedy = SamplingParams(temperature=0)
    top20 = SamplingParams(temperature=0.6, top_k=20, top_p=0.95)
    top32 = SamplingParams(temperature=0.6, top_k=32, top_p=1.0)
    top64 = SamplingParams(temperature=0.6, top_k=64, top_p=0.95)
    no_topk = SamplingParams(temperature=0.6, top_k=-1, top_p=0.95)

    # Pure top-k <= 32 or mixed greedy + top-k <= 32 is eligible.
    assert greedy_top_tokens.topk_candidates_step_eligible(*_batch(top20, top32))
    assert greedy_top_tokens.topk_candidates_step_eligible(*_batch(greedy, top20))

    # Pure greedy uses greedy_top_tokens.step_eligible instead.
    assert not greedy_top_tokens.topk_candidates_step_eligible(*_batch(greedy, greedy))
    # Logprobs require full logits, the logprobs of named token ids too (a
    # request with logprob_token_ids and no logprobs leaves max_num_logprobs
    # None); an empty id list asks for none.
    assert not greedy_top_tokens.topk_candidates_step_eligible(
        *_batch(top20, max_num_logprobs=1)
    )
    assert not greedy_top_tokens.topk_candidates_step_eligible(
        *_batch(top20, logprob_token_ids={"r0": [1, 2]})
    )
    assert greedy_top_tokens.topk_candidates_step_eligible(
        *_batch(top20, logprob_token_ids={"r0": []})
    )
    # Unbounded top_k or top_k > 32 falls back to full logits.
    assert not greedy_top_tokens.topk_candidates_step_eligible(*_batch(top20, top64))
    assert not greedy_top_tokens.topk_candidates_step_eligible(*_batch(top20, no_topk))
    # Structured outputs or penalties fall back to full logits.
    grammar = SamplingParams(
        temperature=0.6,
        top_k=20,
        structured_outputs=StructuredOutputsParams(regex="[ab]+"),
    )
    assert not greedy_top_tokens.topk_candidates_step_eligible(*_batch(top20, grammar))
    penalized = SamplingParams(temperature=0.6, top_k=20, presence_penalty=0.5)
    assert not greedy_top_tokens.topk_candidates_step_eligible(
        *_batch(top20, penalized)
    )


def test_topk_candidates_step_eligible_bounds_every_requests_top_k():
    """The 1 <= top_k <= 32 bound holds whatever the request id: a request
    without top-k is refused under a "__"-prefixed id too (the runner's
    sampled warm-ups set top_k instead, see _spec_warmup_top_k)."""
    no_topk = SamplingParams(temperature=1.0)
    top32 = SamplingParams(temperature=1.0, top_k=32)

    def batch(params):
        requests = {"__spec_warmup_0__": SimpleNamespace(sampling_params=params)}
        input_batch = SimpleNamespace(
            all_greedy=False,
            max_num_logprobs=None,
            logprob_token_ids={},
            req_ids=[*requests, None],
            req_id_to_index={r: i for i, r in enumerate(requests)},
        )
        return input_batch, requests

    assert not greedy_top_tokens.topk_candidates_step_eligible(*batch(no_topk))
    assert greedy_top_tokens.topk_candidates_step_eligible(*batch(top32))


def test_log_topk_candidates_step_path_logs_each_path_once():
    if hasattr(vllm_logger, "_print_info_once"):
        vllm_logger._print_info_once.cache_clear()
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("vllm")
    # As in test_log_step_path_logs_each_path_once: the record must reach the
    # "vllm" logger whatever level or logging.disable() another test left.
    old_level = logger.level
    old_disable = logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logging.disable(logging.NOTSET)
    try:
        greedy_top_tokens.log_topk_candidates_step_path(
            True, ["__spec_warmup_0__", None]
        )
        greedy_top_tokens.log_topk_candidates_step_path(False, ["__spec_warmup_b2_0__"])
        assert records == []
        for is_spec_step in (True, False, True, False):
            greedy_top_tokens.log_topk_candidates_step_path(
                is_spec_step, ["__spec_warmup_1__", "r0"]
            )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)
    assert [r.getMessage() for r in records] == [
        "TPU_GREEDY_TOP_TOKENS: a speculative verify step took vocab-parallel "
        "top-32 candidates",
        "TPU_GREEDY_TOP_TOKENS: a non-speculative step took vocab-parallel "
        "top-32 candidates",
    ]


def test_runner_sample_from_packed_candidates_and_verify_chunk(monkeypatch):
    gen = torch.Generator().manual_seed(42)
    weight = torch.randn(128, 16, generator=gen) * 0.1
    # Row 0 (req 0 draft 0): token 10 dominates
    # Row 1 (req 0 draft 1): token 20 dominates
    # Row 2 (req 0 bonus): token 30 dominates
    # Row 3 (req 1 draft 0): token 90 dominates
    # Row 4 (req 1 bonus): token 100 dominates
    hidden_states = torch.zeros(5, 16)
    for r, tok in enumerate([10, 20, 30, 90, 100]):
        hidden_states[r, r] = 1.0
        weight[tok, r] = 50.0

    spec_config = SimpleNamespace(
        num_speculative_tokens=2,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner = _runner(weight, spec_config)
    runner.vocab_size = 128
    runner.rejection_sampler = RejectionSampler(spec_config, torch.device("cpu"))
    runner.input_batch = SimpleNamespace(
        temperature_cpu_tensor=torch.full((2,), 0.6, dtype=torch.float32),
        top_k_cpu_tensor=torch.full((2,), 20, dtype=torch.int32),
        top_p_cpu_tensor=torch.full((2,), 0.95, dtype=torch.float32),
    )

    packed = _vocab_parallel_topk_candidates_dim0(weight, hidden_states, 2, monkeypatch)
    runner._greedy_head_owner.lm_head.tp_size = 2
    num_cand = packed.shape[-1] // 2

    # 1. sample_from_packed_candidates picks the dominant tokens
    # [10, 20, 30, 90, 100].
    temps = torch.full((5, 1), 0.6, dtype=torch.float32)
    u = torch.full((5, num_cand), 0.5, dtype=torch.float32)
    top_k = torch.full((5, 1), 20, dtype=torch.int32)
    top_p = torch.full((5, 1), 0.95, dtype=torch.float32)
    with torch.compiler.set_stance("force_eager"):
        sampled = TPUModelRunner.sample_from_packed_candidates(
            runner, packed, temps, u, top_k, top_p
        )
    assert sampled.view(-1).tolist() == [10, 20, 30, 90, 100]

    # 2. Verify _sample_spec_verify_chunk with topk_candidates_packed=True:
    # req 0 drafts [10, 99] -> draft 0 (10) accepted, draft 1 (99) rejected and
    # recovers 20
    # req 1 drafts [90] -> draft 0 (90) accepted + bonus 100
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([10, 99, 90], dtype=torch.int32),
        draft_lengths=torch.tensor([2, 1], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1, 3], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([2, 4], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 0], dtype=torch.int32),
    )
    with torch.compiler.set_stance("force_eager"):
        out = TPUModelRunner._sample_spec_verify_chunk(
            runner,
            packed,
            md,
            None,
            None,
            0,
            2,
            False,
            torch.Generator().manual_seed(0),
            top_tokens=False,
            topk_candidates_packed=True,
        )
    assert out.tolist() == [[10, 20, -1], [90, 100, -1]]


def _packed(rows):
    """Packed candidates, one `(candidate logits, candidate ids)` per row."""
    return torch.tensor(
        [list(logits) + [float(i) for i in ids] for logits, ids in rows],
        dtype=torch.float32,
    )


@pytest.mark.parametrize("spec_step", [False, True])
def test_sample_tokens_samples_plain_chunks_from_packed_candidates(spec_step):
    """sample_tokens on a step with packed top-k candidates samples a plain
    chunk from them through _sample_plain_chunk: request p (top_k = 1) gets
    its top candidate and the greedy request g the tied candidate with the
    lowest id, never a column of the packed tensor. In a speculative step
    the plain chunk follows request v's verify chunk."""
    req_ids = (["v"] if spec_step else []) + ["p", "g"]
    sampled = {"v": (0.0, 0), "p": (0.6, 1), "g": (0.0, 0)}
    requests = {
        rid: CachedRequestState(
            req_id=rid,
            prompt_token_ids=[1, 2],
            mm_features=[],
            sampling_params=SamplingParams(temperature=sampled[rid][0]),
            generator=None,
            block_ids=([0],),
            num_computed_tokens=2,
            output_token_ids=[],
        )
        for rid in req_ids
    }
    runner = _make_sample_runner(
        ReasoningConfig(),
        req_ids,
        requests,
        all_greedy=False,
        spec_k=1 if spec_step else None,
    )
    batch = runner.input_batch
    batch.no_top_k = False
    batch.temperature_cpu_tensor = torch.tensor([sampled[r][0] for r in req_ids])
    batch.top_k_cpu_tensor = torch.tensor(
        [sampled[r][1] for r in req_ids], dtype=torch.int32
    )
    batch.top_p_cpu_tensor = torch.ones(len(req_ids))
    for fn in (
        TPUModelRunner._build_padded_sampling_params,
        TPUModelRunner.sample_from_packed_candidates,
    ):
        setattr(runner, fn.__name__, fn.__get__(runner))

    plain = _packed(
        [
            ([1.0, 9.0, 3.0, 2.0], [101, 102, 103, 104]),  # p: 102
            ([5.0, 5.0, 1.0, 0.0], [207, 203, 209, 211]),  # g: 203
            ([0.0, 0.0, 0.0, 0.0], [1, 2, 3, 4]),  # padding rows
            ([0.0, 0.0, 0.0, 0.0], [1, 2, 3, 4]),
        ]
    )
    logits_list, num_reqs_list, md_list = [plain], [2], [None]
    scheduled, spec_tokens = {"p": 1, "g": 1}, {}
    if spec_step:
        # v drafts 302, its target's top candidate, so it is accepted and
        # followed by its bonus row's top candidate, 311.
        verify = _packed(
            [
                ([2.0, 7.0, 1.0, 0.0], [301, 302, 303, 304]),
                ([7.0, 1.0, 0.0, 0.0], [311, 312, 313, 314]),
            ]
        )
        md = SimpleNamespace(
            draft_token_ids=torch.tensor([302], dtype=torch.int32),
            draft_lengths=torch.tensor([1], dtype=torch.int32),
            draft_lengths_cpu=[1],
            target_logits_indices=torch.tensor([0], dtype=torch.int32),
            bonus_logits_indices=torch.tensor([1], dtype=torch.int32),
            segment_ids=torch.tensor([0], dtype=torch.int64),
            group_indices=torch.tensor([0], dtype=torch.int32),
        )
        logits_list, num_reqs_list, md_list = [verify, plain], [1, 2], [md, None]
        scheduled, spec_tokens = {"v": 2, **scheduled}, {"v": [302]}
    runner.execute_model_state = SimpleNamespace(
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens=scheduled,
            scheduled_spec_decode_tokens=spec_tokens,
            finished_req_ids=set(),
            has_structured_output_requests=False,
        ),
        draft_chunks=[],
        logits_list=logits_list,
        num_reqs_list=num_reqs_list,
        spec_decode_metadata_list=md_list,
        mamba_state_indices_list=None,
        mamba_boundary_plans=None,
        pooler_output_list=[],
        top_tokens=False,
        topk_candidates_packed=True,
        distributed_sampling_modes=[],
        kv_save_nan_check=None,
        prompt_logprobs_chunks=[],
    )

    def host_copy(chunks, lengths, **kwargs):
        return AsyncTPUCopyState(
            chunks_cpu=[c.detach().cpu() for c in chunks],
            chunk_real_lens=list(lengths),
            copy_ready_event=MagicMock(),
            **kwargs,
        )

    with (
        patch.object(tpu_runner, "has_kv_transfer_group", return_value=False),
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=host_copy),
        torch.compiler.set_stance("force_eager"),
    ):
        out = TPUModelRunner.sample_tokens(runner, None)
    expected = ([[302, 311]] if spec_step else []) + [[102], [203]]
    assert out.sampled_token_ids == expected


# Rank 1 of 2 of a vocabulary of 250 base ids and 40 added ids (250-289),
# padded to 64: its shard holds base ids 128-249, 6 rows of base padding, and
# added ids 282-289 (rank 0 holds added ids 250-281).
_VOCAB_SHARD_BOUNDS = {
    "org_vocab_start_index": 128,
    "org_vocab_end_index": 250,
    "num_org_vocab_padding": 6,
    "added_vocab_start_index": 282,
    "added_vocab_end_index": 290,
}


def _vocab_shard(monkeypatch):
    """That shard's VocabParallelEmbedding, built through the TPU vocab
    patch."""
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)
    with (
        patch.object(vpe, "get_tensor_model_parallel_rank", return_value=1),
        patch.object(vpe, "get_tensor_model_parallel_world_size", return_value=2),
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))),
    ):
        return vpe.VocabParallelEmbedding(
            290, 8, params_dtype=torch.float32, org_num_embeddings=250, padding_size=64
        )


def _vllm_get_masked_input_and_mask():
    """vLLM's own get_masked_input_and_mask, which the TPU vocab patch
    replaces on its module: compiled from vLLM's source without its
    torch.compile decorator, so it runs eagerly and is never the patch."""
    (fn,) = (
        node
        for node in ast.parse(inspect.getsource(vpe)).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_masked_input_and_mask"
    )
    fn.decorator_list = []
    scope = {"torch": torch}
    exec(compile(ast.Module([fn], type_ignores=[]), vpe.__name__, "exec"), scope)
    return scope[fn.name]


def test_head_and_vocab_shard_buffers_are_int32(monkeypatch):
    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()

    head = _HeadShard(torch.zeros((16, 8)), start=16, tp_size=4, num_pad=2)
    greedy_top_tokens._ensure_head_shard_buffers(head)
    assert head.org_vocab_start_index.dtype == torch.int32
    assert head.num_org_vocab_padding.dtype == torch.int32

    # Existing int64 buffers are upgraded to int32.
    head.org_vocab_start_index = torch.tensor(16, dtype=torch.int64)
    head.num_org_vocab_padding = torch.tensor(2, dtype=torch.int64)
    greedy_top_tokens._ensure_head_shard_buffers(head)
    assert head.org_vocab_start_index.dtype == torch.int32
    assert head.num_org_vocab_padding.dtype == torch.int32

    inp = torch.tensor([0, 16, 17, 30, 31], dtype=torch.int32)
    masked, mask = vpe.get_masked_input_and_mask(
        inp,
        torch.tensor(16, dtype=torch.int32),
        torch.tensor(30, dtype=torch.int32),
        torch.tensor(2, dtype=torch.int32),
        torch.tensor(32, dtype=torch.int32),
        torch.tensor(32, dtype=torch.int32),
    )
    assert masked.dtype == torch.int32
    assert masked.tolist() == [0, 0, 1, 0, 0]
    assert mask.tolist() == [True, False, False, True, True]

    # A VocabParallelEmbedding holds its shard's bounds as int32 buffers.
    layer = _vocab_shard(monkeypatch)
    assert {
        name: getattr(layer.shard_indices, name) for name in _VOCAB_SHARD_BOUNDS
    } == _VOCAB_SHARD_BOUNDS
    buffers = {name: getattr(layer, name) for name in _VOCAB_SHARD_BOUNDS}
    assert {name: b.dtype for name, b in buffers.items()} == dict.fromkeys(
        _VOCAB_SHARD_BOUNDS, torch.int32
    )
    assert {name: b.item() for name, b in buffers.items()} == _VOCAB_SHARD_BOUNDS


@pytest.mark.parametrize("bounds", ["layer_buffers", "python_ints", "int64_tensors"])
def test_masked_vocab_ids_are_int32_and_match_vllm(monkeypatch, bounds):
    """The patched get_masked_input_and_mask takes int64 ids, as an embedding
    gets them, with the shard's bounds as the layer's buffers, as Python ints
    or as int64 tensors. It returns int32 ids with the values and the mask of
    vLLM's own function, for ids below, inside and past the shard's base ids,
    rank 0's added ids, this shard's added ids and an id past the vocabulary."""
    layer = _vocab_shard(monkeypatch)
    # Each id and its row in the shard; None: not an id of this shard.
    rows = {0: None, 127: None, 128: 0, 200: 72, 249: 121, 250: None}
    rows |= {281: None, 282: 128, 285: 131, 289: 135, 290: None}
    ids = torch.tensor(list(rows))
    args = {
        "layer_buffers": [getattr(layer, name) for name in _VOCAB_SHARD_BOUNDS],
        "python_ints": list(_VOCAB_SHARD_BOUNDS.values()),
        "int64_tensors": [torch.tensor(v) for v in _VOCAB_SHARD_BOUNDS.values()],
    }[bounds]

    masked, mask = vpe.get_masked_input_and_mask(ids, *args)
    vllm_masked, vllm_mask = _vllm_get_masked_input_and_mask()(
        ids, *_VOCAB_SHARD_BOUNDS.values()
    )

    # vLLM's function keeps the ids' int64; the patched one returns int32.
    assert ids.dtype == vllm_masked.dtype == torch.int64
    assert masked.dtype == torch.int32
    assert masked.tolist() == vllm_masked.tolist()
    assert mask.tolist() == vllm_mask.tolist()
    assert masked.tolist() == [0 if row is None else row for row in rows.values()]
    assert mask.tolist() == [row is None for row in rows.values()]


def _fused_candidate_block_inputs(blocks: int):
    """Two requests: req 0 has two drafts, req 1 has one (rows d, d, bonus)."""
    gen = torch.Generator().manual_seed(7)
    num_cand = blocks * 128
    return dict(
        logits=torch.randn(5, blocks * 128 * 2, generator=gen),
        draft_token_ids=torch.tensor([3, 9, 5], dtype=torch.int32),
        num_draft_tokens=torch.tensor([2, 1], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([2, 4], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1, 3], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 0], dtype=torch.int32),
        max_draft_tokens=2,
        req_temperatures=torch.ones((2, 1)),
        req_top_k=torch.full((2, 1), blocks // 2, dtype=torch.int32),
        req_top_p=torch.ones((2, 1)),
        accept_u=None,
        u_all=torch.rand((5, num_cand + 1), generator=gen),
        topk_candidates=blocks,
    )


def test_fused_candidate_blocks_cut_off_at_half_the_block_count(monkeypatch):
    # The runner takes the candidate-block path only while every request has
    # 1 <= top_k <= blocks // 2, so the fused sampler's k-th value needs a
    # top-(blocks // 2): 20 at TPU_SAMPLER_TOPK_CANDIDATES=40. Packed top-32
    # candidates keep a top-32.
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    real = rs.apply_top_k_top_p
    widths: list[int] = []

    def spy(logits, top_k, top_p, topk_candidates=0, max_k=0):
        widths.append(max_k)
        return real(logits, top_k, top_p, topk_candidates, max_k=max_k)

    def full_width(logits, top_k, top_p, topk_candidates=0, max_k=0):
        return real(logits, top_k, top_p, topk_candidates, max_k=8)

    sampler = RejectionSampler()
    monkeypatch.setattr(rs, "apply_top_k_top_p", spy)
    with torch.compiler.set_stance("force_eager"):
        out = sampler.fused_verify_and_sample_candidates(
            **_fused_candidate_block_inputs(8)
        )
    assert widths == [4]

    # The same tokens as the block-count width it replaces.
    monkeypatch.setattr(rs, "apply_top_k_top_p", full_width)
    with torch.compiler.set_stance("force_eager"):
        out_full = sampler.fused_verify_and_sample_candidates(
            **_fused_candidate_block_inputs(8)
        )
    assert torch.equal(out, out_full)

    widths.clear()
    monkeypatch.setattr(rs, "apply_top_k_top_p", spy)
    packed = _fused_candidate_block_inputs(8)
    packed["logits"] = torch.randn(5, 2 * 64)
    packed["u_all"] = torch.rand((5, 64 + 1))
    packed["topk_candidates"] = 0
    with torch.compiler.set_stance("force_eager"):
        sampler.fused_verify_and_sample_candidates(**packed)
    assert widths == [32]


@pytest.mark.parametrize("vocab_size", [301, 2100])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_w8a8_topk_candidates_are_each_shards_top32(monkeypatch, vocab_size, tp_size):
    """A W8A8 FP8 head takes `_quantized_head_local_topk` (its CPU path here):
    every rank's 32 candidates must be exactly the top 32 of the logits the
    quantized head computes for its full-logits path, with those logits."""
    gen = torch.Generator().manual_seed(300 + vocab_size + tp_size)
    weight = torch.randn(vocab_size, 16, generator=gen)
    hidden_states = torch.randn(5, 16, generator=gen)

    packed = _vocab_parallel_topk_candidates_dim0(
        weight, hidden_states, tp_size, monkeypatch, quantize=True
    )

    k = greedy_top_tokens.LOCAL_TOPK_CANDIDATES
    assert packed.shape == (5, 2 * k * tp_size)
    cand_logits = packed[:, : k * tp_size]
    cand_ids = packed[:, k * tp_size :].to(torch.int64)
    for rank, shard in enumerate(_shards(weight, tp_size)):
        head = greedy_top_tokens.quantize_lm_head(shard, "fp8")
        assert head._quant_mode == "fp8"
        # The quantized head's full logits (its in-place quant method's math).
        logits = greedy_top_tokens._apply_w8a8_lm_head(head, hidden_states)
        num_pad = shard.shard_indices.num_org_vocab_padding
        if num_pad:
            logits[:, -num_pad:] = -float("inf")
        start = shard.shard_indices.org_vocab_start_index
        want_vals, want_idx = torch.topk(logits, k, dim=-1)
        got_ids = cand_ids[:, rank * k : (rank + 1) * k]
        got_vals = cand_logits[:, rank * k : (rank + 1) * k]
        for row in range(5):
            assert sorted(got_ids[row].tolist()) == sorted(
                (want_idx[row] + start).tolist()
            )
            torch.testing.assert_close(
                got_vals[row].sort().values,
                want_vals[row].float().sort().values,
                rtol=0,
                atol=0,
            )


def _w8a8_head_case(num_pad):
    """A [256, 128] head shard and 8 hidden states, each with one clear
    winner; with `num_pad`, padding rows that would win unmasked. Each row
    of the hidden states is FP8 values times 2**-7 with its largest at 3.5,
    so every W8A8 activation quantizer gives those FP8 values back."""
    gen = torch.Generator().manual_seed(11)
    weight = torch.randn(256, 128, generator=gen) * 0.01
    hidden_states = torch.randn(8, 128, generator=gen)
    row_max = hidden_states.abs().amax(dim=-1, keepdim=True)
    fp8 = (hidden_states / row_max * 448).to(torch.float8_e4m3fn)
    hidden_states = fp8.float() / 128
    winners = (5, 17, 40, 63, 100, 128, 200, 250 - num_pad)
    for row, token in enumerate(winners):
        weight[token] = hidden_states[row] * 4.0
    if num_pad:
        weight[-num_pad:] = hidden_states.sum(0) * 100.0
    return weight, hidden_states, winners


def _w8a8_reference(head, hidden_states):
    """The W8A8 logits of `head` for hidden states whose activation
    quantization is exact (`_w8a8_head_case`): the hidden states times the
    dequantized weight, in FP32. Also returns the absolute sum of each
    logit's terms and the mask of the shard's real (unpadded) ids."""
    weight = head._w8a8_weight_kn.float() * head._w8a8_scale
    logits = hidden_states @ weight
    abs_sums = hidden_states.abs() @ weight.abs()
    num_pad = head.shard_indices.num_org_vocab_padding
    valid = torch.arange(logits.shape[-1]) < logits.shape[-1] - num_pad
    return logits, abs_sums, valid


def _assert_w8a8_topk32(head, hidden_states, vals, ids):
    """`(vals, ids)` are a top-32 of the W8A8 logits of `head`
    (`_w8a8_reference`) up to the TPU's rounding: each value is within
    2**-5 of the absolute sum of the terms of its id's logit, and an id
    stands in for a higher one only when their logits are within their two
    bounds.

    Every FP8 product is exact, but on TPU7x an fp8 dot does not always sum
    them exactly: depending on the layout XLA picks for its result, it can
    be a few 2**-8 of the absolute sum off. `project` in
    tests/kernels/fused_attn_proj/reference.py pins that layout to get the
    exact sum, and notes the error otherwise as about 4e-3 (rms relative).
    The bound, 2**-5, is a chosen margin above that, not derived from an
    error model; a dropped activation scale (2**-7) stays far outside it."""
    logits, abs_sums, valid = _w8a8_reference(head, hidden_states)
    tol = 2**-5 * abs_sums
    ids = ids.to(torch.int64)
    assert bool(((vals - logits.gather(1, ids)).abs() <= tol.gather(1, ids)).all())
    chosen = torch.zeros(logits.shape, dtype=torch.bool).scatter_(1, ids, True)
    lowest_chosen = (logits + tol).masked_fill(~chosen, float("inf")).amin(dim=-1)
    highest_other = (
        (logits - tol).masked_fill(chosen | ~valid, -float("inf")).amax(dim=-1)
    )
    assert bool((lowest_chosen >= highest_other).all())


def _assert_refuses_wrong_topk32(head, hidden_states, vals, ids):
    """Must-fail controls for `_assert_w8a8_topk32` on `(vals, ids)`: it
    refuses them with the activation scale (2**-7) dropped, and with each
    row's lowest candidate swapped for the row's lowest-logit id, carrying
    that id's own logit."""
    with pytest.raises(AssertionError):
        _assert_w8a8_topk32(head, hidden_states, vals * 128, ids)
    logits, _, valid = _w8a8_reference(head, hidden_states)
    far = logits.masked_fill(~valid, float("inf")).argmin(dim=-1, keepdim=True)
    low = vals.argmin(dim=-1, keepdim=True)
    swapped_ids = ids.to(torch.int64).scatter(1, low, far)
    swapped_vals = vals.scatter(1, low, logits.gather(1, far))
    with pytest.raises(AssertionError):
        _assert_w8a8_topk32(head, hidden_states, swapped_vals, swapped_ids)


@pytest.mark.parametrize("num_pad", [0, 3])
def test_w8a8_topk32_check_on_the_host_path(num_pad):
    """The TPU test's top-32 check on the host path's own top-32: it takes
    it as it is and with every value 2**-7 of the absolute sum of its terms
    low (twice 2**-8: an error of the size a TPU7x fp8 dot can make, and
    far past FP32 rounding), and refuses the must-fail controls."""
    weight, hidden_states, _ = _w8a8_head_case(num_pad)
    head = greedy_top_tokens.quantize_lm_head(_HeadShard(weight, 0, 1, num_pad), "fp8")
    vals, ids = greedy_top_tokens._quantized_head_local_topk(head, hidden_states)
    _assert_w8a8_topk32(head, hidden_states, vals, ids)
    _, abs_sums, _ = _w8a8_reference(head, hidden_states)
    low = vals - 2**-7 * abs_sums.gather(1, ids.to(torch.int64))
    _assert_w8a8_topk32(head, hidden_states, low, ids)
    _assert_refuses_wrong_topk32(head, hidden_states, vals, ids)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_pad", [0, 3])
def test_w8a8_head_pallas_ops_on_tpu(num_pad):
    """The registered jax_op bridges of the W8A8 head (fused max and fused
    top-32, each with and without vocab padding) run on TPU, pick each row's
    clear winner, and give a top-32 of the head's W8A8 logits, values and
    ids, up to the TPU's rounding (`_w8a8_reference`)."""
    import torch_tpu  # noqa: F401

    vocab_shard = 256
    weight, hidden_states, winners = _w8a8_head_case(num_pad)
    tpu = torch.device("tpu")
    heads = {
        dev: greedy_top_tokens.quantize_lm_head(
            _HeadShard(weight.to(dev), 0, 1, num_pad), "fp8"
        )
        for dev in ("cpu", tpu)
    }
    want = torch.tensor(winners, dtype=torch.int32)

    _, cpu_ids = greedy_top_tokens._quantized_head_local_max(
        heads["cpu"], hidden_states
    )
    _, tpu_ids = greedy_top_tokens._quantized_head_local_max(
        heads[tpu], hidden_states.to(tpu)
    )
    assert torch.equal(cpu_ids, want)
    assert torch.equal(tpu_ids.cpu().to(torch.int32), want)

    vals, ids = greedy_top_tokens._quantized_head_local_topk(
        heads[tpu], hidden_states.to(tpu)
    )
    vals, ids = vals.cpu(), ids.cpu().to(torch.int64)
    k = greedy_top_tokens.LOCAL_TOPK_CANDIDATES
    assert vals.shape == ids.shape == (8, k)
    top = vals.argmax(dim=-1, keepdim=True)
    assert torch.equal(ids.gather(1, top).squeeze(1), want.to(torch.int64))
    assert bool((ids < vocab_shard - num_pad).all())
    assert all(len(set(r.tolist())) == k for r in ids)
    _assert_w8a8_topk32(heads["cpu"], hidden_states, vals, ids)
    _assert_refuses_wrong_topk32(heads["cpu"], hidden_states, vals, ids)


def test_quantize_lm_head_is_w8a8_fp8_or_bf16_only():
    gen = torch.Generator().manual_seed(3)
    weight = torch.randn(64, 8, generator=gen)
    hidden_states = torch.randn(6, 8, generator=gen)
    # One clear winner per row, so FP8 rounding cannot change the argmax.
    for row, token in enumerate((5, 17, 40, 63, 0, 33)):
        weight[token] = hidden_states[row] * 4.0

    head = greedy_top_tokens.quantize_lm_head(_HeadShard(weight, 0, 1, 0), "fp8")
    assert head._quant_mode == "fp8"
    assert head._w8a8_weight_kn.dtype == torch.float8_e4m3fn
    assert torch.equal(
        greedy_top_tokens.top_tokens(_Owner(head), hidden_states),
        _full_logits_tokens(weight, hidden_states),
    )

    bf16 = greedy_top_tokens.quantize_lm_head(_HeadShard(weight, 0, 1, 0), "bf16")
    assert bf16._quant_mode is None
    assert not hasattr(bf16, "_w8a8_weight_kn")

    # The draft head stays at the checkpoint's precision, so no other
    # quantized head format exists.
    for mode in ("fp4", "w4a8", "fp4_g128"):
        with pytest.raises(ValueError, match="Unsupported LM-head quantization"):
            greedy_top_tokens.quantize_lm_head(_HeadShard(weight, 0, 1, 0), mode)


@pytest.mark.parametrize(
    "vocab_size,padded",
    [(248320, False), (151936, False), (50257, True)],
    ids=["qwen3_5_397b", "vocab_151936", "vocab_50257"],
)
def test_vocab_padding_is_decided_from_the_head(vocab_size, padded):
    """vLLM's LogitsProcessor has no padded_vocab_size, so the head paths (W8A8
    and BF16) decide from the head: padding exists when org_vocab_size_padded exceeds
    org_vocab_size, the same answer on every rank. The Qwen3.5-397B vocabulary
    (248320) is a multiple of vLLM's 64-entry padding, so its heads have none
    at any TP size; a 50257-token vocabulary pads to 50304."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        DEFAULT_VOCAB_PADDING_SIZE,
        pad_vocab_size,
    )

    assert "padded_vocab_size" not in inspect.getsource(LogitsProcessor)
    head = SimpleNamespace(
        org_vocab_size=vocab_size,
        org_vocab_size_padded=pad_vocab_size(vocab_size, DEFAULT_VOCAB_PADDING_SIZE),
    )
    assert greedy_top_tokens._has_vocab_padding(head) is padded
