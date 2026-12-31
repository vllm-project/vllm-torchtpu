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
"""Vocabulary-shard speculative verification against the full-logits verify,
on fake tensor-parallel shards whose all-gather is played back from every rank."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from runner_output_test_utils import _host_copy_state
from vllm import SamplingParams
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as shared_rs
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    CANDIDATES_PER_SHARD,
    MAX_DISTRIBUTED_TOPK,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    unconditional_to_conditional_rates,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.runner import tpu_runner, vocab_shard_verify
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

_random_rejection_sample_orig = getattr(
    shared_rs._random_rejection_sample_with_segment,
    "_torchdynamo_orig_callable",
    shared_rs._random_rejection_sample_with_segment,
)

VOCAB = 16384
TP = 8
WIDTH = CANDIDATES_PER_SHARD
K = 3


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(
        self,
        weight,
        start,
        tp_size,
        *,
        bias=None,
        num_pad=0,
        num_added=0,
        num_embeddings_per_partition=None,
        vocab=VOCAB,
    ):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.num_embeddings = vocab
        self.org_vocab_size = vocab
        self.num_embeddings_per_partition = (
            weight.shape[0]
            if num_embeddings_per_partition is None
            else num_embeddings_per_partition
        )
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start, dtype=torch.int32)
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(num_pad, dtype=torch.int32)
        )
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            num_org_vocab_padding=num_pad,
            num_added_elements=num_added,
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: (
                x @ layer.weight.T + (0 if bias is None else bias)
            )
        )


class _OwnerModel(torch.nn.Module):
    """Minimal passthrough LM-head owner matching find_passthrough_head_owner."""

    def __init__(self, head, processor):
        super().__init__()
        self.lm_head = head
        self.logits_processor = processor

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)


def _owner(head, *, soft_cap=None, logits_as_input=False):
    with patch.object(
        lp_module,
        "get_current_vllm_config",
        return_value=SimpleNamespace(model_config=None),
    ):
        processor = LogitsProcessor(
            VOCAB, soft_cap=soft_cap, logits_as_input=logits_as_input
        )
    return _OwnerModel(head, processor)


def _candidates_by_play_back(weight, hidden_states, monkeypatch):
    """shard_candidates on every rank: the all-gather answers with every
    rank's pairs. Returns rank 0's result and asserts all ranks agree."""
    per_rank = weight.shape[0] // TP
    shards = [
        _HeadShard(weight[r * per_rank : (r + 1) * per_rank], r * per_rank, TP)
        for r in range(TP)
    ]
    pairs = []

    def record(pair, dim):
        pairs.append(pair)
        return pair.repeat(1, TP)

    monkeypatch.setattr(vocab_shard_verify, "tensor_model_parallel_all_gather", record)
    for shard in shards:
        vocab_shard_verify.shard_candidates(_owner(shard), hidden_states)
    monkeypatch.setattr(
        vocab_shard_verify,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    results = [
        vocab_shard_verify.shard_candidates(_owner(s), hidden_states) for s in shards
    ]
    for r in results[1:]:
        assert torch.equal(r, results[0])
    return results[0]


def _logits_and_candidates(monkeypatch, rows, seed, weight=None):
    gen = torch.Generator().manual_seed(seed)
    hidden = 64
    if weight is None:
        weight = torch.randn(VOCAB, hidden, generator=gen).to(torch.bfloat16)
    hidden_states = (torch.randn(rows, hidden, generator=gen) * 0.4).to(torch.bfloat16)
    logits = hidden_states @ weight.T
    packed = _candidates_by_play_back(weight, hidden_states, monkeypatch)
    return logits, packed


def test_candidates_are_each_rows_largest_logits(monkeypatch):
    logits, packed = _logits_and_candidates(monkeypatch, rows=24, seed=0)
    values, ids = vocab_shard_verify.merge(packed, WIDTH)
    want = torch.topk(logits.float(), WIDTH, dim=-1, sorted=True).values
    assert torch.equal(values, want)
    assert torch.equal(torch.gather(logits.float(), 1, ids), values)
    assert torch.equal(
        vocab_shard_verify.candidate_argmax(values, ids),
        torch.argmax(logits, dim=-1).to(torch.int32),
    )


def _spec_batch(num_reqs, padded_num_reqs, padded_len, draft_lengths):
    """get_spec_decode_metadata's padded indices for `draft_lengths`."""
    sampled = [d + 1 for d in draft_lengths]
    starts = [sum(sampled[:i]) for i in range(num_reqs)]
    bonus = torch.zeros(padded_num_reqs, dtype=torch.int32)
    bonus[:num_reqs] = torch.tensor([s + n - 1 for s, n in zip(starts, sampled)])
    target = [s + j for s, d in zip(starts, draft_lengths) for j in range(d)]
    seg = [i for i, d in enumerate(draft_lengths) for _ in range(d)]
    grp = [j for d in draft_lengths for j in range(d)]
    t = torch.zeros(padded_len, dtype=torch.int32)
    t[: len(target)] = torch.tensor(target, dtype=torch.int32)
    segment_ids = torch.full((padded_len,), num_reqs, dtype=torch.int64)
    segment_ids[: len(seg)] = torch.tensor(seg)
    group_indices = torch.zeros(padded_len, dtype=torch.int32)
    group_indices[: len(grp)] = torch.tensor(grp, dtype=torch.int32)
    lengths = torch.zeros(padded_num_reqs, dtype=torch.int32)
    lengths[:num_reqs] = torch.tensor(draft_lengths, dtype=torch.int32)
    return bonus, t, segment_ids, group_indices, lengths


def _params(padded_num_reqs, rows):
    """`rows`: (temperature, top_k, top_p) per real request; padding matches
    _build_padded_sampling_params (1.0, 0, 1.0)."""
    temps = torch.ones(padded_num_reqs, 1, dtype=torch.bfloat16)
    top_k = torch.zeros(padded_num_reqs, 1, dtype=torch.int32)
    top_p = torch.ones(padded_num_reqs, 1, dtype=torch.float32)
    for i, (t, k, p) in enumerate(rows):
        temps[i] = t
        top_k[i] = k
        top_p[i] = p
    return temps, top_k, top_p


def _dense_u(u_cand, ids, rows):
    dense = torch.full((rows, VOCAB), 0.5)
    return dense.scatter(1, ids, u_cand)


def _dense_bonus_tokens(logits, temperatures, top_k, top_p, u, topk_candidates):
    is_greedy = temperatures <= vocab_shard_verify.SAMPLING_EPS
    safe = torch.where(temperatures == 0.0, torch.ones_like(temperatures), temperatures)
    scaled = logits / safe
    masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates)
    u = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    noisy = masked + (-torch.log(-torch.log(u)))
    return torch.where(is_greedy, logits, noisy).argmax(dim=-1).to(torch.int32)


@pytest.mark.parametrize("synthetic", [True, False])
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_candidate_verify_matches_fused_verify(monkeypatch, synthetic, seed):
    num_reqs, padded_num_reqs, padded_len = 6, 8, 32
    draft_lengths = [3, 3, 3, 0, 3, 2]
    logits, packed = _logits_and_candidates(monkeypatch, rows=padded_len, seed=seed)
    bonus_idx, target_idx, seg, grp, lengths = _spec_batch(
        num_reqs, padded_num_reqs, padded_len, draft_lengths
    )
    temps, top_k, top_p = _params(
        padded_num_reqs,
        [
            (1.0, 20, 0.95),
            (1.0, 20, 0.95),
            (0.0, 0, 1.0),
            (1.0, 20, 0.95),
            (0.7, 10, 0.8),
            (1.0, 20, 0.95),
        ],
    )
    gen = torch.Generator().manual_seed(100 + seed)
    # Drafts: the target argmax for some slots, a candidate, or a far token.
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    draft = torch.randint(0, VOCAB, (padded_len,), generator=gen, dtype=torch.int32)
    draft[::3] = argmax[target_idx[::3].long()]
    _, ids = vocab_shard_verify.merge(packed, WIDTH)
    draft[1::3] = ids[target_idx[1::3].long(), 3].to(torch.int32)
    bonus_uc = torch.rand(padded_num_reqs, WIDTH, generator=gen)
    accept_u = torch.rand(padded_len, generator=gen)
    recover_uc = torch.rand(padded_len, WIDTH, generator=gen)
    rates = (
        torch.tensor(unconditional_to_conditional_rates([0.8, 0.5, 0.3]))
        if synthetic
        else None
    )

    bonus_logits = torch.index_select(logits, 0, bonus_idx)
    target_logits = torch.index_select(logits, 0, target_idx)
    bonus_token_ids = _dense_bonus_tokens(
        bonus_logits,
        temps,
        top_k,
        top_p,
        _dense_u(bonus_uc, ids[bonus_idx.long()], padded_num_reqs),
        64,
    )
    want = _random_rejection_sample_orig(
        draft,
        target_logits,
        lengths,
        bonus_token_ids,
        seg,
        grp,
        K,
        temps[seg],
        top_k[seg],
        top_p[seg],
        accept_u,
        _dense_u(recover_uc, ids[target_idx.long()], padded_len),
        rates,
        synthetic,
        64,
    )
    got, counts = vocab_shard_verify.verify_candidates_impl(
        packed,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        bonus_uc,
        accept_u,
        recover_uc,
        draft,
        lengths,
        seg,
        grp,
        rates,
        torch.zeros(2, dtype=torch.int32),
        K,
        synthetic,
        WIDTH,
    )
    assert torch.equal(got, want)
    # Masked rows: 5 sampled bonus rows, and the target rows of the sampled
    # requests' declared drafts (3 + 3 + 3 + 2).
    assert counts.tolist() == [0, 5 + 11]


def test_candidate_verify_full_bucket_clamps_padding_segment_ids(monkeypatch):
    """When num_reqs == padded_num_reqs, trailing padding slots carry
    segment_ids == padded_num_reqs; verify_candidates_impl must clamp before
    indexing sampling params while preserving padding exclusion in output."""
    num_reqs = padded_num_reqs = 4
    padded_len = 16
    draft_lengths = [3, 2, 3, 1]
    logits, packed = _logits_and_candidates(monkeypatch, rows=padded_len, seed=11)
    bonus_idx, target_idx, seg, grp, lengths = _spec_batch(
        num_reqs, padded_num_reqs, padded_len, draft_lengths
    )
    assert int(seg[-1]) == padded_num_reqs
    temps, top_k, top_p = _params(
        padded_num_reqs,
        [
            (0.8, 20, 0.95),
            (0.0, 0, 1.0),
            (0.9, 50, 0.9),
            (1.0, 16, 0.95),
        ],
    )
    gen = torch.Generator().manual_seed(77)
    draft = torch.randint(0, VOCAB, (padded_len,), generator=gen, dtype=torch.int32)
    bonus_uc = torch.rand(padded_num_reqs, WIDTH, generator=gen)
    accept_u = torch.rand(padded_len, generator=gen)
    recover_uc = torch.rand(padded_len, WIDTH, generator=gen)
    got, counts = vocab_shard_verify.verify_candidates_impl(
        packed,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        bonus_uc,
        accept_u,
        recover_uc,
        draft,
        lengths,
        seg,
        grp,
        None,
        torch.zeros(2, dtype=torch.int32),
        K,
        False,
        WIDTH,
    )
    assert got.shape == (padded_num_reqs, K + 1)
    # Request 3 has only 1 draft token, so slots 2..K must stay placeholder (-1).
    assert got[3, 2:].tolist() == [-1, -1]
    # 3 sampled bonus rows + (3 + 3 + 1) sampled declared draft slots.
    assert counts[1].item() == 3 + 7


def test_ties_beyond_the_candidates_are_flagged(monkeypatch):
    # Row 0's logits: one large value, then 150 ties inside rank 0's shard, so
    # the 20th largest is tied with more than CANDIDATES_PER_SHARD (128).
    hidden = 4
    weight = torch.zeros(VOCAB, hidden, dtype=torch.bfloat16)
    weight[7, 0] = 4.0
    weight[100:250, 0] = 1.0
    hidden_states = torch.zeros(2, hidden, dtype=torch.bfloat16)
    hidden_states[0, 0] = 1.0
    hidden_states[1, 1] = 1.0
    weight[300:360:3, 1] = torch.linspace(1, 2, 20).to(torch.bfloat16)
    packed = _candidates_by_play_back(weight, hidden_states, monkeypatch)
    values, _ = vocab_shard_verify.merge(packed, WIDTH)
    k = torch.full((2, 1), 20, dtype=torch.int32)
    flags = vocab_shard_verify.tie_flags(values, k, torch.ones(2, dtype=torch.bool))
    assert flags.tolist() == [True, False]


def _batch(*params, max_num_logprobs=None, vocab=VOCAB):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    temps = torch.tensor([p.temperature for p in params])
    top_k = torch.tensor([p.top_k if 0 < p.top_k < vocab else vocab for p in params])
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        logprob_token_ids={},
        num_reqs=len(params),
        req_ids=[*requests, None],
        temperature_cpu_tensor=torch.cat([temps, torch.zeros(1)]),
        top_k_cpu_tensor=torch.cat([top_k, torch.zeros(1, dtype=top_k.dtype)]),
    )
    return input_batch, requests


def test_step_eligible():
    served = SamplingParams(temperature=1.0, top_k=20, top_p=0.95)
    greedy = SamplingParams(temperature=0)
    eligible = vocab_shard_verify.step_eligible
    assert eligible(*_batch(served, served), WIDTH)
    assert eligible(*_batch(served, greedy), WIDTH)
    assert not eligible(*_batch(greedy, greedy), WIDTH)
    assert not eligible(*_batch(served, SamplingParams(temperature=1.0)), WIDTH)
    assert eligible(
        *_batch(served, SamplingParams(temperature=1.0, top_k=MAX_DISTRIBUTED_TOPK)),
        WIDTH,
    )
    assert not eligible(
        *_batch(
            served, SamplingParams(temperature=1.0, top_k=MAX_DISTRIBUTED_TOPK + 1)
        ),
        WIDTH,
    )
    assert not eligible(*_batch(served, served, max_num_logprobs=1), WIDTH)
    batch_lp, reqs_lp = _batch(served, served)
    batch_lp.logprob_token_ids = {0: [1, 2]}
    assert not eligible(batch_lp, reqs_lp, WIDTH)
    grammar = SamplingParams(
        temperature=1.0,
        top_k=20,
        structured_outputs=StructuredOutputsParams(regex="[ab]+"),
    )
    assert not eligible(*_batch(served, grammar), WIDTH)


def test_warmup_runs_the_candidate_path_when_enabled():
    assert vocab_shard_verify.warmup_sampling_kwargs(False) == [
        {"greedy": True},
        {"greedy": False},
    ]
    assert vocab_shard_verify.warmup_sampling_kwargs(True)[-1] == {
        "greedy": False,
        "candidates": True,
    }
    cap = vocab_shard_verify.max_eligible_top_k(WIDTH)
    assert cap == MAX_DISTRIBUTED_TOPK
    params = vocab_shard_verify.warmup_sampling_params(False, cap)
    assert params.temperature == 1.0 and params.top_k == cap
    assert vocab_shard_verify.warmup_sampling_params(False, 0).top_k in (0, -1)
    assert vocab_shard_verify.warmup_sampling_params(True, cap).temperature == 0.0


def test_shard_candidates_masks_vocab_padding_and_applies_bias(monkeypatch):
    gen = torch.Generator().manual_seed(7)
    per_rank = 64
    num_pad = 16
    hidden = 8
    weight = torch.randn(per_rank, hidden, generator=gen, dtype=torch.bfloat16)
    bias = torch.randn(per_rank, generator=gen, dtype=torch.bfloat16)
    # Give padded tail huge logits; shard_candidates must mask them out.
    bias[per_rank - num_pad :] = 100.0
    x = torch.randn(4, hidden, generator=gen, dtype=torch.bfloat16)
    shard = _HeadShard(weight, start=128, tp_size=1, bias=bias, num_pad=num_pad)
    monkeypatch.setattr(
        vocab_shard_verify, "tensor_model_parallel_all_gather", lambda pair, dim: pair
    )
    packed = vocab_shard_verify.shard_candidates(_owner(shard), x)
    values, ids = vocab_shard_verify.merge(packed, per_rank)
    valid_logits = (x @ weight.T + bias)[:, : per_rank - num_pad].float()
    want_vals, want_local_ids = torch.topk(valid_logits, 8, dim=-1, sorted=True)
    assert torch.equal(values[:, :8], want_vals)
    assert torch.equal(ids[:, :8], want_local_ids + 128)


def test_verify_candidates_treats_sub_eps_temp_as_greedy():
    num_reqs, padded_num_reqs, padded_len = 2, 4, 16
    # Craft candidates whose top-two gap is smaller than temp=1e-6 so softmax
    # puts ~0.475 mass on runner-up id=11; only is_greedy <= SAMPLING_EPS
    # rejects the runner-up draft and ignores bonus_u favoring the runner-up.
    vals = torch.full((padded_len, WIDTH), -100.0, dtype=torch.float32)
    vals[:, 0] = 1e-6
    vals[:, 1] = 0.9e-6
    ids = torch.arange(10, 10 + WIDTH, dtype=torch.int32).expand(padded_len, WIDTH)
    packed = torch.cat([vals.view(torch.int32), ids], dim=-1)

    # Req 0 has draft_length=2 (slot 0 rejects runner-up -> argmax id=10).
    # Req 1 has draft_length=0 (emits bonus token -> argmax id=10 despite bonus_u).
    bonus_idx, target_idx, seg, grp, lengths = _spec_batch(
        num_reqs, padded_num_reqs, padded_len, [2, 0]
    )
    temps, top_k, top_p = _params(padded_num_reqs, [(1e-6, 0, 1.0), (1e-6, 0, 1.0)])
    draft = torch.full((padded_len,), 11, dtype=torch.int32)
    bonus_uc = torch.full((padded_num_reqs, WIDTH), 0.001)
    bonus_uc[:, 1] = 0.999
    accept_u = torch.zeros(padded_len)
    recover_uc = torch.full((padded_len, WIDTH), 0.001)
    recover_uc[:, 1] = 0.999
    got, _ = vocab_shard_verify.verify_candidates_impl(
        packed,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        bonus_uc,
        accept_u,
        recover_uc,
        draft,
        lengths,
        seg,
        grp,
        None,
        torch.zeros(2, dtype=torch.int32),
        K,
        False,
        WIDTH,
    )
    # Request 0 has temp=1e-6 <= SAMPLING_EPS; must reject runner-up draft and
    # pick argmax (10). Request 1 emits its bonus token; must also pick 10.
    assert int(got[0, 0]) == 10
    assert int(got[1, 0]) == 10


@pytest.mark.parametrize(
    "case,expected_reason",
    [
        ("selected_hidden", "selected hidden states"),
        ("tp1", "not tensor-parallel"),
        ("dp_lockstep", "expert-parallel data parallelism"),
        ("lora", "LoRA"),
        ("custom_proc", "unsupported logits processor"),
        ("logits_as_input", "logits_as_input=True"),
        ("added_vocab", "added vocabulary"),
        ("bad_soft_cap", "non-positive soft_cap"),
        ("vocab_mismatch", "token vocabulary"),
        ("non_tensor_start", "not registered as buffers"),
        ("non_tensor_pad", "not registered as buffers"),
        ("tiny_shard", "shard width"),
    ],
)
def test_resolve_head_owner_rejections(monkeypatch, case, expected_reason):
    from vllm.lora.layers import LogitsProcessorWithLoRA

    warnings: list[str] = []
    monkeypatch.setattr(
        vocab_shard_verify,
        "logger",
        SimpleNamespace(warning_once=lambda msg, *args: warnings.append(msg % args)),
    )

    head = _HeadShard(torch.empty(256, 8), start=0, tp_size=2)
    owner = _owner(head)
    dp_lockstep = False
    selected_hidden = False

    if case == "selected_hidden":
        selected_hidden = True
    elif case == "tp1":
        head.tp_size = 1
    elif case == "dp_lockstep":
        dp_lockstep = True
    elif case == "lora":
        lora_proc = MagicMock(spec=LogitsProcessorWithLoRA)
        lora_proc.scale = 1.0
        owner.logits_processor = lora_proc
    elif case == "custom_proc":

        class _CustomProcessor(LogitsProcessor):
            pass

        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            owner.logits_processor = _CustomProcessor(VOCAB)
    elif case == "logits_as_input":
        owner = _owner(head, logits_as_input=True)
    elif case == "added_vocab":
        head.shard_indices.num_added_elements = 4
    elif case == "bad_soft_cap":
        owner = _owner(head, soft_cap=0.0)
    elif case == "vocab_mismatch":
        head.num_embeddings = VOCAB - 1
    elif case == "non_tensor_start":
        del head._buffers["org_vocab_start_index"]
        head.org_vocab_start_index = 0
    elif case == "non_tensor_pad":
        del head._buffers["num_org_vocab_padding"]
        head.num_org_vocab_padding = 0
    elif case == "tiny_shard":
        head.num_embeddings_per_partition = 1

    got_owner, got_width = vocab_shard_verify.resolve_head_owner(
        owner, dp_lockstep, uses_selected_logits_hidden_states=selected_hidden
    )
    assert got_owner is None and got_width == 0
    assert len(warnings) == 1
    assert expected_reason in warnings[0]


def test_resolve_head_owner_accepts_fp8_transposed_weight():
    # FP8 LM head stores transposed weight [hidden, shard_vocab], so shard
    # width must come from num_embeddings_per_partition rather than weight.shape[0].
    head = _HeadShard(
        torch.empty(8, 256),
        start=0,
        tp_size=2,
        num_embeddings_per_partition=256,
    )
    owner = _owner(head)
    got_owner, got_width = vocab_shard_verify.resolve_head_owner(owner, False)
    assert got_owner is owner
    assert got_width == CANDIDATES_PER_SHARD


def test_shard_candidates_this_step_excludes_processors():
    served = SamplingParams(temperature=1.0, top_k=20, top_p=0.95)
    input_batch, requests = _batch(served)
    input_batch.req_id_to_index = {"r0": 0}
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner._shard_head_owner = object()
    runner._shard_topk = WIDTH
    runner.drafter = None
    runner.input_batch = input_batch
    runner.requests = requests
    runner._min_tokens = SimpleNamespace(any_in=lambda ids: False)
    runner._repetition_penalty = SimpleNamespace(active=lambda batch: False)
    runner._thinking_budget = None
    assert runner._shard_candidates_this_step()

    dspark = object.__new__(tpu_runner.DSparkProposer)
    dspark.probabilistic = False
    runner.drafter = dspark
    assert runner._shard_candidates_this_step()
    dspark.probabilistic = True
    assert not runner._shard_candidates_this_step()
    runner.drafter = None

    runner._min_tokens = SimpleNamespace(any_in=lambda ids: True)
    assert not runner._shard_candidates_this_step()
    runner._min_tokens = SimpleNamespace(any_in=lambda ids: False)

    runner._repetition_penalty = SimpleNamespace(active=lambda batch: True)
    assert not runner._shard_candidates_this_step()
    runner._repetition_penalty = SimpleNamespace(active=lambda batch: False)

    runner._thinking_budget = SimpleNamespace(requests={"r0": object()})
    assert not runner._shard_candidates_this_step()


def test_disable_shard_verify_if_sampling_drafter(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_runner,
        "logger",
        SimpleNamespace(warning=lambda msg, *args: warnings.append(msg % args)),
    )
    owner = object()
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner._shard_head_owner = owner
    dspark = object.__new__(tpu_runner.DSparkProposer)
    dspark.probabilistic = False
    runner.drafter = dspark

    runner._disable_shard_verify_if_sampling_drafter()
    assert runner._shard_head_owner is owner
    assert not warnings

    dspark.probabilistic = True
    runner._disable_shard_verify_if_sampling_drafter()
    assert runner._shard_head_owner is None
    assert len(warnings) == 1
    assert "probabilistic DSpark" in warnings[0]

    # When already disabled (_shard_head_owner is None), no warning is logged.
    warnings.clear()
    runner._disable_shard_verify_if_sampling_drafter()
    assert runner._shard_head_owner is None
    assert not warnings


def test_load_model_disables_shard_verify_after_probabilistic_dspark_load(monkeypatch):
    from tests.runner.test_model_hooks import patch_load_model_deps

    events: list[str] = []
    warnings: list[str] = []
    orig_get_vp_sampling = (
        tpu_runner.distributed_sampling.get_vocab_parallel_sampling_config
    )
    patch_load_model_deps(monkeypatch, torch.nn.Linear(1, 1), events)
    monkeypatch.setattr(
        tpu_runner.distributed_sampling,
        "get_vocab_parallel_sampling_config",
        orig_get_vp_sampling,
    )
    monkeypatch.setattr(tpu_runner.envs, "TPU_GREEDY_TOP_TOKENS", False)
    monkeypatch.setattr(
        tpu_runner,
        "logger",
        SimpleNamespace(
            info=lambda *args, **kwargs: None,
            warning=lambda msg, *args: warnings.append(msg % args),
        ),
    )

    owner = object()
    monkeypatch.setattr(
        vocab_shard_verify,
        "resolve_head_owner",
        lambda model, dp, uses_selected_logits_hidden_states=False: (owner, WIDTH),
    )
    monkeypatch.setattr(
        tpu_runner.distributed_sampling,
        "resolve_greedy_head_owner",
        lambda model, dp, cfg: None,
    )
    dspark = object.__new__(tpu_runner.DSparkProposer)
    dspark.probabilistic = False
    dspark.use_confidence_head = False

    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.model_config = SimpleNamespace(
        architecture="ToyShardVerifyForCausalLM", quantization=None
    )
    runner.kv_cache_manager = SimpleNamespace()
    runner.device_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace(
        additional_config={VOCAB_PARALLEL_SAMPLING_KEY: "all"}
    )
    runner.load_config = None
    runner.mesh = None
    runner.lora_config = None
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.is_pooling_model = False
    runner._pp_is_last = True
    runner.speculative_config = SimpleNamespace(
        use_eagle=lambda: False,
        method="dflash",
    )
    runner._shard_head_owner = None
    runner._shard_topk = 0
    runner._shard_tie_counts = None
    runner.drafter = dspark
    runner.pcp_manager = None
    runner._two_slot_ckpts = False
    runner._dp_lockstep_enabled = lambda: False
    runner._get_sampling_generator = lambda: None
    runner._resolve_bf16_moe_skip_policy = lambda: None
    runner._prompt_logprobs_unsupported_reason = lambda: None
    runner._init_token_lookback = lambda: None

    def _load_async_drafter():
        # _shard_head_owner is resolved before drafter load; DSpark finalizes
        # probabilistic=True while loading the draft checkpoint.
        assert runner._shard_head_owner is owner
        dspark.probabilistic = True
        events.append("load_drafter")

    runner._load_async_drafter = _load_async_drafter
    runner._relayout_tables = lambda model: None
    runner._initialize_pallas_kernels = lambda: None
    runner._install_model_all_reduce = lambda: None
    runner._arm_hier_reduce_scatter = lambda: None
    runner._update_num_xla_graphs = lambda case: None

    tpu_runner.TPUModelRunner.load_model(runner)
    assert "load_drafter" in events
    assert runner._shard_head_owner is None
    assert len(warnings) == 1
    assert "probabilistic DSpark" in warnings[0]


def test_precompile_verify_runs_candidates_sweep_when_hook_skips_stock_verify(
    monkeypatch,
):
    """_precompile_verify_candidates_sweep must run even when
    ModelHooks.skip_verify_precompile returns True."""
    called: list[str] = []
    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner._greedy_head_owner = None
    runner._shard_head_owner = object()
    runner._precompile_rejection_sampler = lambda: called.append("rejection_sampler")
    runner._precompile_top_token_verify_sweep = lambda: called.append("top_token")
    runner._precompile_verify_candidates_sweep = lambda: called.append(
        "verify_candidates"
    )
    monkeypatch.setattr(
        tpu_runner,
        "model_hooks",
        lambda _r: SimpleNamespace(skip_verify_precompile=lambda _r: True),
    )

    tpu_runner.TPUModelRunner._precompile_verify(runner)
    assert called == ["verify_candidates"]


def test_sample_spec_verify_chunk_candidates_matches_impl_and_counts_ties(monkeypatch):
    """Runner wiring in _sample_spec_verify_chunk(..., candidates=True) matches
    verify_candidates_impl with the same seeded generator and accumulates ties."""
    num_reqs = 2
    rows = num_reqs * (K + 1)
    _, packed = _logits_and_candidates(monkeypatch, rows=rows, seed=19)
    bonus_idx = torch.tensor([K, 2 * K + 1], dtype=torch.int64)
    target_idx = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int64)
    draft_ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
    draft_lens = torch.tensor([K, K], dtype=torch.int32)
    seg_ids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    grp_idx = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    md = SimpleNamespace(
        bonus_logits_indices=bonus_idx,
        target_logits_indices=target_idx,
        draft_token_ids=draft_ids,
        draft_lengths=draft_lens,
        segment_ids=seg_ids,
        group_indices=grp_idx,
    )
    temps = torch.tensor([[0.8], [0.0]], dtype=torch.bfloat16)
    top_k = torch.tensor([[16], [0]], dtype=torch.int32)
    top_p = torch.tensor([[0.95], [1.0]], dtype=torch.float32)

    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner._shard_topk = WIDTH
    runner._shard_tie_counts = torch.zeros(2, dtype=torch.int32)
    runner._hidden_states_dtype = torch.bfloat16
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=K)
    runner.rejection_sampler = SimpleNamespace(
        synthetic_mode=False, synthetic_conditional_rates=None
    )
    runner._build_padded_sampling_params = (
        lambda s, e, logits, *, temp_dtype=None, padded_num_reqs=None: (
            temps,
            top_k,
            top_p,
        )
    )
    monkeypatch.setattr(
        tpu_runner,
        "_verify_candidates_compiled",
        vocab_shard_verify.verify_candidates_impl,
    )

    got = runner._sample_spec_verify_chunk(
        packed,
        md,
        None,
        SimpleNamespace(),
        0,
        num_reqs,
        False,
        torch.Generator().manual_seed(123),
        candidates=True,
    )

    gen = torch.Generator().manual_seed(123)
    bonus_u = torch.rand((num_reqs, WIDTH), dtype=torch.float32, generator=gen)
    accept_u = torch.rand(draft_ids.shape, dtype=torch.float32, generator=gen)
    recover_u = torch.rand(
        (target_idx.shape[0], WIDTH), dtype=torch.float32, generator=gen
    )
    want, want_counts = vocab_shard_verify.verify_candidates_impl(
        packed,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        bonus_u,
        accept_u,
        recover_u,
        draft_ids,
        draft_lens,
        seg_ids,
        grp_idx,
        None,
        torch.zeros(2, dtype=torch.int32),
        K,
        False,
        WIDTH,
    )
    assert torch.equal(got, want)
    assert torch.equal(runner._shard_tie_counts, want_counts)
    assert runner._shard_tie_counts[1].item() == 1 + K


def test_execute_model_to_sample_tokens_mixed_chunks_and_hook_bypass(monkeypatch):
    """End-to-end stand-in routing from execute_model to sample_tokens across a
    mixed verify + plain chunk step: verifies use_candidates, candidate_chunks
    zipping, _count_shard_step, and that ModelHooks.sample_verify_chunk is
    bypassed."""
    from tests.runner.runner_output_test_utils import step_runner

    verify_md = SimpleNamespace(
        bonus_logits_indices=torch.tensor([1], dtype=torch.int32),
        target_logits_indices=torch.tensor([0], dtype=torch.int32),
        draft_token_ids=torch.tensor([5], dtype=torch.int32),
        draft_lengths=torch.tensor([1], dtype=torch.int32),
        segment_ids=torch.tensor([0], dtype=torch.int64),
        group_indices=torch.tensor([0], dtype=torch.int32),
    )
    events: list[str] = []

    runner = step_runner(
        chunks=[[("r0", 2)], [("r1", 1)]],
        bucket=4,
        forward_model=lambda **_kw: (torch.zeros((4, 8), dtype=torch.float32), None),
        _shard_head_owner=object(),
        _shard_topk=WIDTH,
        _shard_steps=[0, 0],
        _shard_tie_counts=torch.zeros(2, dtype=torch.int32),
        _shard_candidates_this_step=lambda: True,
        compute_selected_candidates=lambda h, idx: (
            events.append("compute_candidates")
            or torch.zeros((2, 8), dtype=torch.int32)
        ),
        _logits_at_dp_vocab_rows=lambda h, idx: (
            events.append("compute_logits") or torch.zeros((1, 16), dtype=torch.float32)
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=1, method="eagle"),
        drafter=None,
    )
    orig_prepare = runner._prepare_inputs

    def _prepare_with_verify(so, start_index, num_decode, num_windowed):
        res = list(orig_prepare(so, start_index, num_decode, num_windowed))
        # Chunk 0 is a spec-verify chunk; chunk 1 is a plain chunk.
        res[7] = verify_md if start_index == 0 else None
        return tuple(res)

    runner._prepare_inputs = _prepare_with_verify
    runner.input_batch.all_greedy = False
    runner._count_shard_step = tpu_runner.TPUModelRunner._count_shard_step.__get__(
        runner
    )
    runner._sample_spec_verify_chunk = (
        tpu_runner.TPUModelRunner._sample_spec_verify_chunk.__get__(runner)
    )
    runner._sample_spec_verify_candidates = lambda cands, md, s, e, g: (
        events.append("verify_candidates") or torch.tensor([[5, 6]], dtype=torch.int32)
    )
    runner._sample_plain_chunk = lambda logits, *args, **kwargs: (
        events.append("sample_plain") or (torch.tensor([7], dtype=torch.int32), None)
    )
    runner._spec_chunk_processors = lambda *args, **kwargs: ()
    runner._post_sample_spec_decode = lambda *args, **kwargs: None

    def _raising_hook(*args, **kwargs):
        raise AssertionError("ModelHooks.sample_verify_chunk must be bypassed")

    monkeypatch.setattr(
        tpu_runner,
        "model_hooks",
        lambda _r: SimpleNamespace(
            sample_verify_chunk=_raising_hook,
            spec_chunk_processors=lambda _r: (),
        ),
    )

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 2, "r1": 1},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        scheduled_spec_decode_tokens={"r0": [5]},
        kv_connector_metadata=None,
    )
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=False,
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

        state = runner.execute_model_state
        assert state.candidate_chunks == [True, False]
        assert runner._shard_steps == [1, 0]
        assert events == ["compute_candidates", "compute_logits"]

        out = runner.sample_tokens(None)
    assert out is not None
    assert events == [
        "compute_candidates",
        "compute_logits",
        "verify_candidates",
        "sample_plain",
    ]


def test_candidate_argmax_breaks_ties_by_lowest_token_id():
    values = torch.tensor([[5.0, 5.0, 1.0], [3.0, 3.0, 2.0]], dtype=torch.float32)
    ids = torch.tensor([[42, 7, 1], [100, 12, 9]], dtype=torch.int64)
    got = vocab_shard_verify.candidate_argmax(values, ids)
    assert got.dtype == torch.int32
    assert got.tolist() == [7, 12]


def test_verify_candidates_flags_bf16_scaled_bonus_tie():
    """tie_flags must use the BF16 temperature-scaled bonus logits."""
    # Raw values [12.875, 12.8125] are distinct, but dividing by 0.75 in BF16 maps
    # both to 17.125, creating a tie at top_k=1 across width=2.
    vals = torch.tensor([[12.875, 12.8125], [12.875, 12.8125]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    packed = torch.cat([vals.to(torch.float32).view(torch.int32), ids], dim=-1)
    _, counts = vocab_shard_verify.verify_candidates_impl(
        packed,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([[0.75]], dtype=torch.bfloat16),
        torch.tensor([[1]], dtype=torch.int32),
        torch.tensor([[1.0]], dtype=torch.float32),
        torch.tensor([[0.5, 0.5]], dtype=torch.float32),
        torch.tensor([0.5], dtype=torch.float32),
        torch.tensor([[0.5, 0.5]], dtype=torch.float32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        None,
        torch.zeros(2, dtype=torch.int32),
        1,
        False,
        2,
    )
    # Bonus row scales to [17.125, 17.125] in BF16 -> flagged; target scales in F32.
    assert counts[0].item() >= 1
    assert counts[1].item() == 2
