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
from vllm_torchtpu.runner import greedy_top_tokens, min_tokens
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, num_pad):
        super().__init__()
        self.weight = weight
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, num_org_vocab_padding=num_pad
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _Owner(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(head.weight.shape[0])


def _shards(weight, tp_size):
    """Split [vocab, H] into tp_size shards, padding the tail with rows that
    would win the argmax if the padding mask were missing."""
    vocab, hidden = weight.shape
    per_rank = math.ceil(vocab / tp_size)
    pad_rows = torch.full((per_rank * tp_size - vocab, hidden), 1e4, dtype=weight.dtype)
    padded = torch.cat([weight, pad_rows])
    shards = []
    for rank in range(tp_size):
        start = rank * per_rank
        num_pad = max(0, start + per_rank - vocab) if start < vocab else per_rank
        shards.append(
            _HeadShard(padded[start : start + per_rank], start, tp_size, num_pad)
        )
    return shards


def _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch):
    """vLLM's get_top_tokens on every rank, the all-gather played back from
    the pairs each rank contributed."""
    shards = _shards(weight, tp_size)
    pairs = []

    def record(pair, dim):
        pairs.append(pair)
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record)
    for shard in shards:
        greedy_top_tokens.top_tokens(_Owner(shard), hidden_states)
    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    return greedy_top_tokens.top_tokens(_Owner(shards[0]), hidden_states)


def _full_logits_tokens(weight, hidden_states):
    return torch.argmax(hidden_states @ weight.T, dim=-1, keepdim=True)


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


def _lora_owner(monkeypatch):
    """A 64-token head whose logits processor is vLLM's LoRA wrapper, fed by
    PunicaWrapperTPU. Request 0 uses adapter 3, whose delta lifts token 7
    from 9.5 to 10.5, past token 42 at 10.0; request 1 uses no adapter."""
    vocab, hidden = 64, 4
    weight = torch.zeros(vocab, hidden)
    weight[42, 0], weight[7, 0] = 10.0, 9.5
    owner = _Owner(_HeadShard(weight, 0, 1, 0))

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


def _batch(*params, max_num_logprobs=None):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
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


def test_resolve_head_owner_refuses_unsupported_models():
    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        greedy_top_tokens.resolve_head_owner(torch.nn.Linear(2, 2), False)
    with pytest.raises(NotImplementedError, match="expert-parallel data"):
        greedy_top_tokens.resolve_head_owner(
            _Owner(_shards(torch.zeros(8, 2), 2)[0]), dp_lockstep=True
        )

    class TpuLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            return hidden_states

    TpuLogitsModel.compute_logits.__module__ = "vllm_torchtpu.models.fake"
    with pytest.raises(NotImplementedError, match="TPU-specific compute_logits"):
        greedy_top_tokens.resolve_head_owner(
            TpuLogitsModel(_shards(torch.zeros(8, 2), 1)[0]), False
        )


def _runner(weight, speculative_config=None):
    owner = _Owner(_shards(weight, 1)[0])
    runner = object.__new__(TPUModelRunner)
    runner.is_pooling_model = False
    runner.model = SimpleNamespace(compute_logits=lambda h: h @ weight.T)
    runner._greedy_head_owner = owner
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


def _vocab_parallel_masked(
    weight,
    hidden_states,
    stop_ids_per_row,
    tp_size,
    monkeypatch,
    *,
    mode="shared",
    bias=None,
    soft_cap=None,
    tensor_bounds=False,
):
    """Run K1 shard-local masked argmax across all ``tp_size`` ranks."""
    shards = _shards(weight, tp_size)
    if bias is not None:
        per_rank = shards[0].weight.shape[0]
        pad_b = torch.zeros(per_rank * tp_size - weight.shape[0], dtype=bias.dtype)
        full_b = torch.cat([bias, pad_b])
        for r, shard in enumerate(shards):
            shard.bias = full_b[r * per_rank : (r + 1) * per_rank]
            shard.quant_method = SimpleNamespace(
                apply=lambda layer, x, bias=None: (
                    x @ layer.weight.T if bias is None else x @ layer.weight.T + bias
                )
            )
    if tensor_bounds:
        for shard in shards:
            shard.org_vocab_start_index = torch.tensor(
                shard.shard_indices.org_vocab_start_index, dtype=torch.int32
            )
            shard.num_org_vocab_padding = torch.tensor(
                shard.shard_indices.num_org_vocab_padding, dtype=torch.int32
            )
    owners = []
    for shard in shards:
        owner = _Owner(shard)
        if soft_cap is not None:
            owner.logits_processor.soft_cap = soft_cap
        owners.append(owner)

    def _run_one(owner):
        if mode == "shared":
            row_masked, stop_tuple = stop_ids_per_row
            col_mask = torch.from_numpy(
                greedy_top_tokens.build_shard_stop_mask(owner, stop_tuple)
            )
            return greedy_top_tokens.shared_masked_top_tokens(
                owner, hidden_states, row_masked, col_mask
            )
        if mode == "per_row":
            return greedy_top_tokens.masked_top_tokens(
                owner, hidden_states, stop_ids_per_row
            )
        assert mode == "multipass"
        sl = greedy_top_tokens.shard_logits_for_greedy(owner, hidden_states)
        for s in range(0, stop_ids_per_row.shape[1], min_tokens.STOP_IDS_WIDTH):
            sl = greedy_top_tokens.mask_shard_stop_tokens(
                owner, sl, stop_ids_per_row[:, s : s + min_tokens.STOP_IDS_WIDTH]
            )
        return greedy_top_tokens.reduce_shard_top_tokens(owner, sl)

    if tp_size == 1:
        return _run_one(owners[0])
    pairs = []

    def record(pair, dim):
        pairs.append(pair)
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(greedy_top_tokens, "tensor_model_parallel_all_gather", record)
    for owner in owners:
        _run_one(owner)
    monkeypatch.setattr(
        greedy_top_tokens,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    return _run_one(owners[0])


def _full_masked_argmax(weight, hidden_states, stop_lists, bias=None, soft_cap=None):
    logits = hidden_states @ weight.T
    if bias is not None:
        logits = logits + bias
    if soft_cap is not None:
        logits = soft_cap * torch.tanh(logits / soft_cap)
    for r, stops in enumerate(stop_lists):
        for sid in stops:
            if 0 <= sid < weight.shape[0]:
                logits[r, sid] = float("-inf")
    return torch.argmax(logits, dim=-1, keepdim=True)


def test_supports_masked_top_tokens_guards():
    from vllm_torchtpu.layers.adapter import dp_vocab_parallel

    owner = _Owner(_shards(torch.zeros(16, 4), 2)[0])
    assert greedy_top_tokens.supports_masked_top_tokens(owner)
    assert not greedy_top_tokens.supports_masked_top_tokens(object())

    # Positive soft_cap allowed; non-positive rejected.
    owner.logits_processor.soft_cap = 30.0
    assert greedy_top_tokens.supports_masked_top_tokens(owner)
    owner.logits_processor.soft_cap = 0.0
    assert not greedy_top_tokens.supports_masked_top_tokens(owner)
    owner.logits_processor.soft_cap = None

    # Non-positive scale rejected.
    owner.logits_processor.scale = 0.0
    assert not greedy_top_tokens.supports_masked_top_tokens(owner)
    owner.logits_processor.scale = 1.0

    # Added vocab rejected.
    owner.lm_head.shard_indices.num_added_elements = 4
    assert not greedy_top_tokens.supports_masked_top_tokens(owner)
    owner.lm_head.shard_indices.num_added_elements = 0

    # DP vocab parallel rejected.
    setattr(owner.lm_head, dp_vocab_parallel.DP_VOCAB_ATTR, True)
    assert not greedy_top_tokens.supports_masked_top_tokens(owner)
    delattr(owner.lm_head, dp_vocab_parallel.DP_VOCAB_ATTR)

    # LogitsProcessor subclass rejected.
    class _SubLP(LogitsProcessor):
        pass

    with patch.object(
        lp_module,
        "get_current_vllm_config",
        return_value=SimpleNamespace(model_config=None),
    ):
        owner.logits_processor = _SubLP(8)
    assert not greedy_top_tokens.supports_masked_top_tokens(owner)

    # Transposed FP8 weight reports num_embeddings_per_partition.
    fp8_head = _shards(torch.zeros(16, 4), 2)[0]
    fp8_head.weight = fp8_head.weight.T.contiguous()
    fp8_head.num_embeddings_per_partition = 8
    assert greedy_top_tokens.shard_vocab_size(_Owner(fp8_head)) == 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("tensor_bounds", [False, True])
def test_shared_and_per_row_masked_top_tokens_match_full(
    monkeypatch, dtype, tp_size, tensor_bounds
):
    gen = torch.Generator().manual_seed(100 + tp_size)
    vocab, hidden = 130, 16
    weight = (torch.randint(-6, 7, (vocab, hidden), generator=gen).float() / 4).to(
        dtype
    )
    bias = (torch.randint(-4, 5, (vocab,), generator=gen).float() / 4).to(dtype)
    hidden_states = (
        torch.randint(-6, 7, (12, hidden), generator=gen).float() / 4
    ).to(dtype)
    per_rank = math.ceil(vocab / tp_size)
    # Include token 0, rank-1 local col 0 (when tp_size>1), mid, last, and OOB.
    stop_tuple = tuple(
        sorted({0, min(per_rank, vocab - 1), vocab // 2, vocab - 1, vocab + 5})
    )
    row_masked = torch.tensor(
        [[i % 2 == 0] for i in range(hidden_states.shape[0])], dtype=torch.bool
    )
    stop_lists = [
        list(stop_tuple) if bool(row_masked[i, 0]) else []
        for i in range(hidden_states.shape[0])
    ]
    ref = _full_masked_argmax(weight, hidden_states, stop_lists, bias=bias)

    got_shared = _vocab_parallel_masked(
        weight,
        hidden_states,
        (row_masked, stop_tuple),
        tp_size,
        monkeypatch,
        mode="shared",
        bias=bias,
        tensor_bounds=tensor_bounds,
    )
    assert torch.equal(got_shared, ref)

    stop_table = torch.full((hidden_states.shape[0], 8), -1, dtype=torch.int32)
    padded = list(stop_tuple) + [stop_tuple[0]] * (8 - len(stop_tuple))
    for i in range(hidden_states.shape[0]):
        if bool(row_masked[i, 0]):
            stop_table[i] = torch.tensor(padded, dtype=torch.int32)
    got_per_row = _vocab_parallel_masked(
        weight,
        hidden_states,
        stop_table,
        tp_size,
        monkeypatch,
        mode="per_row",
        bias=bias,
        tensor_bounds=tensor_bounds,
    )
    assert torch.equal(got_per_row, ref)


def test_duplicate_col0_hazard_cross_shard_ties_all_masked_and_trailing_pad(
    monkeypatch,
):
    # EC2: col 0 on rank 0 AND local col 0 on rank 1 mixed with other-shard stops.
    weight = torch.zeros(32, 4)
    weight[0, 0] = 10.0  # rank 0 local col 0
    weight[16, 1] = 10.0  # rank 1 local col 0
    weight[7, 0] = 5.0
    weight[23, 1] = 5.0
    # EC4: exact cross-shard tie between col 3 (rank 0) and col 19 (rank 1).
    weight[3, 2] = 6.0
    weight[19, 2] = 6.0
    weight[25, 2] = 4.0
    hs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # wants 0, mask [0, 29] -> must pick 7
            [0.0, 1.0, 0.0, 0.0],  # wants 16, mask [16, 5] -> must pick 23
            [0.0, 0.0, 1.0, 0.0],  # unmasked tie 3 vs 19 -> must pick 3
            [0.0, 0.0, 1.0, 0.0],  # mask [3] -> must pick 19
            [0.0, 0.0, 1.0, 0.0],  # mask [3, 19] -> must pick 25
        ]
    )
    stop_lists = [[0, 29], [16, 5], [], [3], [3, 19]]
    stop_t = torch.full((5, 8), -1, dtype=torch.int32)
    for r, s in enumerate(stop_lists):
        if s:
            stop_t[r] = torch.tensor(s + [s[0]] * (8 - len(s)), dtype=torch.int32)
    ref = _full_masked_argmax(weight, hs, stop_lists)
    assert ref.view(-1).tolist() == [7, 23, 3, 19, 25]
    got = _vocab_parallel_masked(weight, hs, stop_t, 2, monkeypatch, mode="per_row")
    assert torch.equal(got, ref)

    # EC3: >8 stop IDs (19 distinct) with 0 and 16 in chunk 0, other-shard in 1/2.
    many_r0 = [0, 16, 7, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    many_t = torch.full((2, 24), -1, dtype=torch.int32)
    many_t[0] = torch.tensor(
        many_r0 + [many_r0[0]] * (24 - len(many_r0)), dtype=torch.int32
    )
    hs2 = hs[:2]
    ref_many = _full_masked_argmax(weight, hs2, [many_r0, []])
    got_mp = _vocab_parallel_masked(
        weight, hs2, many_t, 2, monkeypatch, mode="multipass"
    )
    assert torch.equal(got_mp, ref_many)
    assert int(got_mp[0].item()) not in many_r0
    # Shared 1-D path also handles 19 stop IDs in one pass.
    got_sh19 = _vocab_parallel_masked(
        weight,
        hs2,
        (torch.tensor([[True], [False]]), tuple(sorted(many_r0))),
        2,
        monkeypatch,
        mode="shared",
    )
    assert torch.equal(got_sh19, ref_many)

    # EC5: all-masked row & trailing all-padding shard (V=10, TP=4 -> valid_w=0).
    w10 = torch.randn(10, 4)
    h10 = torch.randn(2, 4)
    all_ids = tuple(range(10))
    got_all = _vocab_parallel_masked(
        w10,
        h10,
        (torch.tensor([[True], [False]]), all_ids),
        4,
        monkeypatch,
        mode="shared",
    )
    ref_all = _full_masked_argmax(w10, h10, [list(all_ids), []])
    assert int(got_all[0].item()) == 0
    assert torch.equal(got_all, ref_all)


def test_runner_deferred_min_tokens_plain_verify_and_coexistence():
    from contextlib import nullcontext

    from vllm_torchtpu.runner.tpu_runner import _step_has_min_tokens_or_rep_pen

    # 16 tokens; token 15 is EOS.
    weight = torch.zeros(16, 4)
    weight[15, 0] = 9.0  # EOS wins unless masked
    weight[4, 0] = 6.0  # runner-up
    weight[14, 1] = 8.0  # custom stop for heterogeneous test
    weight[2, 1] = 5.0
    runner = _runner(weight, SimpleNamespace(num_speculative_tokens=3))
    runner._stage_timing = SimpleNamespace(stage=lambda _name: nullcontext())
    p_min = SamplingParams(temperature=0, min_tokens=5, stop_token_ids=[15])
    p_plain = SamplingParams(temperature=0)
    runner.input_batch, runner.requests = _batch(p_min, p_plain)
    runner._min_tokens.add("r0", p_min)

    # K1 enables greedy top_tokens for supported owner; shared helper stays True
    # so distributed_sampling continues falling back to full logits.
    assert runner._greedy_top_tokens_this_step()
    assert _step_has_min_tokens_or_rep_pen(runner)

    # Repetition penalty still disables greedy top_tokens.
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: True)
    assert not runner._greedy_top_tokens_this_step()
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: False)

    # EC6: spec verify per-position ahead mask (r0: num_output=3, min_tokens=5, K=3).
    # Rows 0,1 masked (3+0<5, 3+1<5 -> pick 4); rows 2,3 unmasked (3+2>=5 -> pick 15).
    # r1: unmasked -> rows 4..7 pick 15.
    min_state = {0: (5, 3, (15,), False)}
    vrows = min_tokens.verify_logits_rows(min_state, 0, [3, 3])
    hs = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8)
    with torch.compiler.set_stance("force_eager"):
        toks = runner._resolve_deferred_top_tokens(hs, vrows, min_state)
        assert toks.view(-1).tolist() == [4, 4, 15, 15, 15, 15, 15, 15]
        # Cached shard mask reused on second call.
        assert len(runner._greedy_stop_col_mask_cache) == 1

        # Case A: empty rows (req reached min_tokens) -> unmasked path.
        toks_a = runner._resolve_deferred_top_tokens(hs[:2], {}, {})
        assert toks_a.view(-1).tolist() == [15, 15]

        # Heterogeneous <= 8 stops in same chunk -> per-row path.
        het_state = {0: (5, 0, (15,), False), 1: (5, 0, (14,), False)}
        prows = min_tokens.plain_rows(het_state, 0, 2)
        hs_het = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        toks_het = runner._resolve_deferred_top_tokens(hs_het, prows, het_state)
        assert toks_het.view(-1).tolist() == [4, 2]

        # Heterogeneous > 8 stops in same chunk -> multi-pass path.
        big_stops = tuple(sorted({15, 4, 0, 1, 2, 3, 5, 6, 7}))
        het_big = {0: (5, 0, big_stops, False), 1: (5, 0, (14,), False)}
        toks_big = runner._resolve_deferred_top_tokens(hs_het, prows, het_big)
        assert int(toks_big[0].item()) not in big_stops
        assert int(toks_big[1].item()) == 2

        # _sample_plain_chunk deferred path resolves hidden states cleanly.
        sel, lp = runner._sample_plain_chunk(
            hs_het,
            cur_start_idx=0,
            cur_end_idx=2,
            top_tokens=True,
            top_tokens_deferred=True,
            all_greedy=True,
            sampling_generator=None,
            grammar_output=None,
            scheduler_output=SimpleNamespace(),
            is_spec_step=False,
            min_toks=het_state,
            rep_pen=False,
        )
        assert sel.view(-1).tolist() == [4, 2]
        assert lp is sel
