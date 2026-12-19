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
"""VLLM_TPU_VERIFY_SHARD_TOPK: the spec verify on vocabulary-shard candidates
against the full-logits fused verify, on fake tensor-parallel shards whose
all-gather is played back from every rank."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _random_rejection_sample_impl,
    unconditional_to_conditional_rates,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)
from vllm_torchtpu.runner import tpu_runner, vocab_shard_verify

VOCAB = 16384
TP = 8
WIDTH = 32
K = 3


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, *, bias=None, num_pad=0):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.tp_size = tp_size
        self.num_embeddings_per_partition = weight.shape[0]
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start, dtype=torch.int32)
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(num_pad, dtype=torch.int32)
        )
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, num_org_vocab_padding=num_pad
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: (
                x @ layer.weight.T + (0 if bias is None else bias)
            )
        )


def _owner(head):
    with patch.object(
        lp_module,
        "get_current_vllm_config",
        return_value=SimpleNamespace(model_config=None),
    ):
        processor = LogitsProcessor(VOCAB)
    return SimpleNamespace(lm_head=head, logits_processor=processor)


def _candidates_by_play_back(weight, hidden_states, monkeypatch, width=WIDTH):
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
        vocab_shard_verify.shard_candidates(_owner(shard), hidden_states, width)
    monkeypatch.setattr(
        vocab_shard_verify,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    results = [
        vocab_shard_verify.shard_candidates(_owner(s), hidden_states, width)
        for s in shards
    ]
    for r in results[1:]:
        assert torch.equal(r, results[0])
    return results[0]


def _logits_and_candidates(monkeypatch, rows, seed, width=WIDTH, weight=None):
    gen = torch.Generator().manual_seed(seed)
    hidden = 64
    if weight is None:
        weight = torch.randn(VOCAB, hidden, generator=gen).to(torch.bfloat16)
    hidden_states = (torch.randn(rows, hidden, generator=gen) * 0.4).to(torch.bfloat16)
    logits = hidden_states @ weight.T
    packed = _candidates_by_play_back(weight, hidden_states, monkeypatch, width)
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k,top_p", [(20, 0.95), (20, 1.0), (5, 0.5), (31, 0.99)])
def test_keep_mask_matches_full_row_masks(monkeypatch, dtype, top_k, top_p):
    logits, packed = _logits_and_candidates(monkeypatch, rows=40, seed=1)
    values, ids = vocab_shard_verify.merge(packed, WIDTH)
    k = torch.full((40, 1), top_k, dtype=torch.int32)
    p = torch.full((40, 1), top_p, dtype=torch.float32)
    dense = apply_top_k_top_p(logits.to(dtype), k, p, 64) > MASKED_LOGIT_VALUE
    kept = vocab_shard_verify.keep_mask(values.to(dtype), k, p)
    scattered = torch.zeros_like(dense).scatter(1, ids, kept)
    flags = vocab_shard_verify.tie_flags(values, k, torch.ones(40, dtype=torch.bool))
    mismatch = (scattered != dense).any(dim=-1)
    # Only a row whose bf16 ties run past the candidates may differ, and every
    # such row is flagged. With top_k 20 of 32 none of these rows are.
    assert not (mismatch & ~flags).any()
    assert flags.any() == (top_k == 31)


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
    """`rows`: (temperature, top_k, top_p) per real request; padding as
    _padded_sampling_params pads (1.0, 0, 1.0)."""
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
    draft[::3] = argmax[torch.clamp(target_idx[::3].long() + 1, max=padded_len - 1)]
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
    want = _random_rejection_sample_impl(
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


def test_ties_beyond_the_candidates_are_flagged(monkeypatch):
    # Row 0's logits: one large value, then 40 ties inside rank 0's shard, so
    # the 20th largest is tied with more than the candidates hold.
    hidden = 4
    weight = torch.zeros(VOCAB, hidden, dtype=torch.bfloat16)
    weight[7, 0] = 4.0
    weight[100:140, 0] = 1.0
    hidden_states = torch.zeros(2, hidden, dtype=torch.bfloat16)
    hidden_states[0, 0] = 1.0
    hidden_states[1, 1] = 1.0
    weight[200:260:3, 1] = torch.linspace(1, 2, 20).to(torch.bfloat16)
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
    assert not eligible(
        *_batch(served, SamplingParams(temperature=1.0, top_k=32)), WIDTH
    )
    assert eligible(*_batch(served, SamplingParams(temperature=1.0, top_k=31)), WIDTH)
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
    assert tpu_runner._warmup_sampling_kwargs(False) == [
        {"greedy": True},
        {"greedy": False},
    ]
    assert tpu_runner._warmup_sampling_kwargs(True)[-1] == {
        "greedy": False,
        "candidates": True,
    }
    params = tpu_runner._warmup_sampling_params(False, WIDTH - 1)
    assert params.temperature == 1.0 and params.top_k == WIDTH - 1
    assert tpu_runner._warmup_sampling_params(False, 0).top_k in (0, -1)
    assert tpu_runner._warmup_sampling_params(True, WIDTH - 1).temperature == 0.0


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
    packed = vocab_shard_verify.shard_candidates(_owner(shard), x, 8)
    values, ids = vocab_shard_verify.merge(packed, 8)
    valid_logits = (x @ weight.T + bias)[:, : per_rank - num_pad].float()
    want_vals, want_local_ids = torch.topk(valid_logits, 8, dim=-1, sorted=True)
    assert torch.equal(values, want_vals)
    assert torch.equal(ids, want_local_ids + 128)


def test_verify_candidates_treats_sub_eps_temp_as_greedy(monkeypatch):
    num_reqs, padded_num_reqs, padded_len = 2, 4, 16
    logits, packed = _logits_and_candidates(monkeypatch, rows=padded_len, seed=5)
    bonus_idx, target_idx, seg, grp, lengths = _spec_batch(
        num_reqs, padded_num_reqs, padded_len, [2, 2]
    )
    temps, top_k, top_p = _params(padded_num_reqs, [(1e-6, 0, 1.0), (1.0, 16, 0.95)])
    gen = torch.Generator().manual_seed(55)
    draft = torch.randint(0, VOCAB, (padded_len,), generator=gen, dtype=torch.int32)
    bonus_uc = torch.rand(padded_num_reqs, WIDTH, generator=gen)
    accept_u = torch.rand(padded_len, generator=gen)
    recover_uc = torch.rand(padded_len, WIDTH, generator=gen)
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
    # Request 0 has temp=1e-6 <= SAMPLING_EPS and top_k=0; must take argmax.
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    assert int(got[0, 0]) == int(argmax[int(target_idx[0])])


def test_resolve_shard_head_owner_rejects_small_width_and_lora(monkeypatch):
    from vllm.lora.layers import LogitsProcessorWithLoRA

    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.speculative_config = object()
    runner.model = object()
    runner.get_pcp_planner = lambda: SimpleNamespace(
        uses_selected_logits_hidden_states=False
    )
    runner._dp_lockstep_enabled = lambda: False

    monkeypatch.setattr(tpu_runner.envs, "VLLM_TPU_VERIFY_SHARD_TOPK", 1)
    with pytest.raises(ValueError, match=">= 2"):
        runner._resolve_shard_head_owner()

    monkeypatch.setattr(tpu_runner.envs, "VLLM_TPU_VERIFY_SHARD_TOPK", 8)
    lora_owner = SimpleNamespace(
        logits_processor=object.__new__(LogitsProcessorWithLoRA),
        lm_head=SimpleNamespace(
            weight=torch.empty(64, 4),
            num_embeddings_per_partition=64,
            shard_indices=SimpleNamespace(num_org_vocab_padding=0),
        ),
    )
    monkeypatch.setattr(
        tpu_runner.greedy_top_tokens, "resolve_head_owner", lambda m, dp: lora_owner
    )
    with pytest.raises(NotImplementedError, match="LoRA"):
        runner._resolve_shard_head_owner()

    def _raise_greedy(m, dp):
        raise NotImplementedError("TPU_GREEDY_TOP_TOKENS: unsupported head")

    monkeypatch.setattr(
        tpu_runner.greedy_top_tokens, "resolve_head_owner", _raise_greedy
    )
    with pytest.raises(NotImplementedError, match="VLLM_TPU_VERIFY_SHARD_TOPK"):
        runner._resolve_shard_head_owner()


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
    assert "VLLM_TPU_VERIFY_SHARD_TOPK" in warnings[0]

    # When already disabled (_shard_head_owner is None), no warning is logged.
    warnings.clear()
    runner._disable_shard_verify_if_sampling_drafter()
    assert runner._shard_head_owner is None
    assert not warnings


def test_load_model_disables_shard_verify_after_probabilistic_dspark_load(monkeypatch):
    from tests.runner.test_model_hooks import patch_load_model_deps

    events: list[str] = []
    warnings: list[str] = []
    patch_load_model_deps(monkeypatch, torch.nn.Linear(1, 1), events)
    monkeypatch.setattr(tpu_runner.envs, "TPU_GREEDY_TOP_TOKENS", False)
    monkeypatch.setattr(tpu_runner.envs, "VLLM_TPU_VERIFY_SHARD_TOPK", WIDTH)
    monkeypatch.setattr(
        tpu_runner,
        "logger",
        SimpleNamespace(
            info=lambda *args, **kwargs: None,
            warning=lambda msg, *args: warnings.append(msg % args),
        ),
    )

    owner = object()
    dspark = object.__new__(tpu_runner.DSparkProposer)
    dspark.probabilistic = False
    dspark.use_confidence_head = False

    runner = object.__new__(tpu_runner.TPUModelRunner)
    runner.model_config = SimpleNamespace(
        architecture="ToyShardVerifyForCausalLM", quantization=None
    )
    runner.kv_cache_manager = SimpleNamespace()
    runner.device_config = SimpleNamespace()
    runner.vllm_config = SimpleNamespace(additional_config={})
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
    runner.drafter = dspark
    runner._get_sampling_generator = lambda: None
    runner._resolve_bf16_moe_skip_policy = lambda: None
    runner._prompt_logprobs_unsupported_reason = lambda: None
    runner._init_token_lookback = lambda: None
    runner._resolve_shard_head_owner = lambda: owner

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
    assert "VLLM_TPU_VERIFY_SHARD_TOPK" in warnings[0]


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
    runner._padded_sampling_params = lambda s, e, n, dtype, dev: (temps, top_k, top_p)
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


def test_verify_candidates_flags_bf16_scaled_bonus_tie():
    """tie_flags must use the BF16 temperature-scaled bonus logits."""
    # Raw values [12.875, 12.8125] are distinct, but dividing by 0.75 in BF16 maps
    # both to 17.125, creating a tie at top_k=1 across width=2.
    vals = torch.tensor([[12.875, 12.8125], [12.875, 12.8125]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    packed = torch.cat([vals.float(), ids.float()], dim=-1)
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
