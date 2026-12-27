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
"""model_plan spec_verify_row_scoped_logits (the model's
`verify_row_scoped_logits` opt-in) on the keyed row-split verify
(TPU_SAMPLER_KEYED_RNG + TPU_SAMPLER_KEYED_ROW_SPLIT): on simulated TP ranks
each rank's head (`_verify_logit_rows_from_shards` with ``split_bonus``)
returns exactly its blocks of the gathered verify and bonus rows, and the
keyed verify on those blocks (``rows_scoped``) gives the unsplit keyed
verify's tokens and counter bit for bit (CPU, uncompiled bodies). Also the
runner's opt-in and step gating."""

import types
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

VOCAB = 3 * 128
K = 7


def _verify_indices(num_reqs, padded_reqs, k, padded_len):
    """target/bonus logits indices as get_spec_decode_metadata pads them."""
    target = torch.zeros(padded_len, dtype=torch.int32)
    for r in range(num_reqs):
        target[r * k : (r + 1) * k] = torch.arange(k, dtype=torch.int32) + r * (k + 1)
    bonus = torch.zeros(padded_reqs, dtype=torch.int32)
    bonus[:num_reqs] = (torch.arange(num_reqs, dtype=torch.int32) + 1) * (k + 1) - 1
    return target, bonus


def _scoped_heads(logits, target, bonus, tp, fault=None):
    """Every rank's (bonus block, target block) from its vocab shard, the
    all-to-all emulated in two passes (record each rank's send buffer, then
    hand rank d block d of every rank's buffer, in rank order)."""
    vocab = logits.shape[1]
    width = vocab // tp
    sent = {}
    current = {}

    def all_to_all(x):
        sent[current["rank"]] = x.clone()
        if len(sent) < tp:
            return torch.zeros_like(x)
        d = current["rank"]
        src = [(s + 1) % tp if fault == "src" else s for s in range(tp)]
        return torch.stack([sent[s][d] for s in src])

    def all_gather(x):
        raise AssertionError("the row-scoped head all-gathers nothing")

    outs = []
    for _ in range(2):
        outs = []
        for r in range(tp):
            current["rank"] = r
            shard = logits[:, r * width : (r + 1) * width]
            outs.append(
                tpu_runner._verify_logit_rows_from_shards(
                    shard, bonus, target, vocab, tp, all_gather, all_to_all, True
                )
            )
    return outs


@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize(
    "num_reqs,padded_reqs,padded_len", [(4, 8, 64), (11, 16, 128), (16, 16, 128)]
)
def test_head_blocks_match_gathered_rows(tp, num_reqs, padded_reqs, padded_len):
    g = torch.Generator().manual_seed(padded_len + tp)
    logits = torch.randn(padded_len, 1024, generator=g).to(torch.bfloat16)
    target, bonus = _verify_indices(num_reqs, padded_reqs, K, padded_len)
    target_ref = logits.index_select(0, target)
    bonus_ref = logits.index_select(0, bonus)
    per_rank, bonus_per_rank = padded_len // tp, padded_reqs // tp
    for r, (bonus_block, block) in enumerate(_scoped_heads(logits, target, bonus, tp)):
        assert torch.equal(block, target_ref[r * per_rank : (r + 1) * per_rank])
        assert torch.equal(
            bonus_block, bonus_ref[r * bonus_per_rank : (r + 1) * bonus_per_rank]
        )


def test_head_fault_is_caught():
    """A rank that takes its vocab shards from the wrong source ranks gets
    other logits."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 1024, generator=g).to(torch.bfloat16)
    target, bonus = _verify_indices(4, 8, K, 64)
    ref = logits.index_select(0, bonus)[:1]
    outs = _scoped_heads(logits, target, bonus, 8, fault="src")
    assert not torch.equal(outs[0][0], ref)


def _keyed_batch(seed, num_reqs=16, synthetic=True):
    g = torch.Generator().manual_seed(seed)
    rows = num_reqs * K
    target = torch.randn(rows, VOCAB, generator=g) * 3
    lengths = torch.tensor(
        [(i * 3) % (K + 1) for i in range(num_reqs)], dtype=torch.int32
    )
    segment_ids = torch.arange(num_reqs).repeat_interleave(K)
    group_indices = torch.arange(K).repeat(num_reqs).to(torch.int32)
    draft = torch.where(
        torch.rand(rows, generator=g) < 0.7,
        target.argmax(-1),
        torch.randint(0, VOCAB, (rows,), generator=g),
    )
    draft = torch.where(group_indices < lengths[segment_ids], draft, -1)
    temps = torch.tensor([0.0, 1.0, 0.7, 1.3] * (num_reqs // 4)).view(-1, 1)
    top_k = torch.tensor([0, 0, 5, 0] * (num_reqs // 4), dtype=torch.int32).view(-1, 1)
    top_p = torch.tensor([1.0, 1.0, 1.0, 0.95] * (num_reqs // 4)).view(-1, 1)
    return dict(
        draft_token_ids=draft,
        target_logits=target.to(torch.bfloat16),
        bonus_logits=(torch.randn(num_reqs, VOCAB, generator=g) * 3).to(
            torch.bfloat16
        ),
        num_draft_tokens=lengths,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=K,
        req_temperatures=temps.to(torch.bfloat16),
        req_top_k=top_k,
        req_top_p=top_p,
        rng_counter=torch.tensor(seed * 7919 + 3, dtype=torch.int32),
        synthetic_conditional_rates=(
            torch.tensor([0.9, 0.5, 0.3, 0.3, 0.3, 0.3, 0.3]) if synthetic else None
        ),
        synthetic_mode=synthetic,
    )


def _scoped_verify(batch, tp, fault=None, variant=(0, True, True)):
    """Every rank's keyed verify on its verify and bonus row blocks, the
    all-gather emulated in two passes."""
    per_rank = batch["draft_token_ids"].shape[0] // tp
    bonus_per_rank = batch["bonus_logits"].shape[0] // tp
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * tp, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(tp)], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(tp):
                current["rank"] = r
                b = (r + 1) % tp if fault == "bonus" else r
                block = dict(batch)
                block["target_logits"] = batch["target_logits"][
                    r * per_rank : (r + 1) * per_rank
                ]
                block["bonus_logits"] = batch["bonus_logits"][
                    b * bonus_per_rank : (b + 1) * bonus_per_rank
                ]
                outs.append(
                    rs._random_rejection_sample_keyed_impl(
                        **block,
                        topk_candidates=variant[0],
                        apply_topk_topp=variant[1],
                        apply_top_k=variant[2],
                        row_split_rank=torch.tensor([r], dtype=torch.int32),
                        row_split_tp=tp,
                        bonus_rows_split=True,
                        rows_scoped=True,
                    )
                )
    return outs


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")


@pytest.mark.parametrize(
    "variant", [(0, True, True), (0, False, True), (0, True, False)]
)
@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("tp", [2, 4, 8])
def test_keyed_verify_on_row_blocks_matches_unsplit(tp, synthetic, variant):
    """The keyed verify on this rank's verify and bonus row blocks gives the
    unsplit keyed verify's tokens and counter."""
    batch = _keyed_batch(tp, synthetic=synthetic)
    expected, counter = rs._random_rejection_sample_keyed_impl(
        **batch,
        topk_candidates=variant[0],
        apply_topk_topp=variant[1],
        apply_top_k=variant[2],
    )
    for out, out_counter in _scoped_verify(batch, tp, variant=variant):
        assert torch.equal(out, expected)
        assert torch.equal(out_counter, counter)


def test_keyed_verify_bonus_block_fault_is_caught():
    """A rank sampling another rank's bonus rows changes the tokens."""
    caught = False
    for seed in range(3):
        batch = _keyed_batch(seed)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        outs = _scoped_verify(batch, 8, fault="bonus")
        caught |= any(not torch.equal(o, expected) for o, _ in outs)
    assert caught


def test_rows_scoped_needs_the_bonus_split():
    batch = _keyed_batch(0)
    with pytest.raises(ValueError, match="rows_scoped"):
        rs._random_rejection_sample_keyed_impl(
            **batch,
            row_split_rank=torch.tensor([0], dtype=torch.int32),
            row_split_tp=8,
            rows_scoped=True,
        )
    batch["bonus_logits"] = batch["bonus_logits"][:4]  # not one block of 2 rows
    with pytest.raises(ValueError, match="block"):
        rs._random_rejection_sample_keyed_impl(
            **batch,
            row_split_rank=torch.tensor([0], dtype=torch.int32),
            row_split_tp=8,
            bonus_rows_split=True,
            rows_scoped=True,
        )


def test_keyed_verify_on_row_blocks_traces_fullgraph(monkeypatch):
    """The rows_scoped keyed verify traces in one graph and runs as eager."""
    tp = 8
    monkeypatch.setattr(
        pallas_all_reduce, "tp_all_gather", lambda x, dim=0: torch.cat([x] * tp, dim)
    )
    batch = _keyed_batch(0)
    batch["target_logits"] = batch["target_logits"][: K * 2]
    batch["bonus_logits"] = batch["bonus_logits"][:2]
    args = dict(
        batch,
        row_split_rank=torch.tensor([0], dtype=torch.int32),
        row_split_tp=tp,
        bonus_rows_split=True,
        rows_scoped=True,
    )
    eager = rs._random_rejection_sample_keyed_impl(**args)
    torch._dynamo.reset()
    compiled = torch.compile(
        rs._random_rejection_sample_keyed_impl, backend="eager", fullgraph=True
    )(**args)
    assert all(torch.equal(a, b) for a, b in zip(eager, compiled))


# Runner gating.


def _runner(opt_in=True, split=(torch.tensor([0]), 8), keyed=True, shard=True):
    model = types.SimpleNamespace(verify_row_scoped_logits=lambda: opt_in)
    if shard:
        model.compute_logits_shard = lambda h: h
    runner = types.SimpleNamespace(
        model=model,
        rejection_sampler=types.SimpleNamespace(
            verify_row_split=split,
            _row_split_args=lambda logits, q: (
                split if split and logits.shape[0] >= 32 else ()
            ),
        ),
        _keyed_real_verify=lambda: keyed,
    )
    return runner


@pytest.mark.parametrize(
    "kwargs,env,want",
    [
        ({}, "1", True),
        ({"opt_in": False}, "1", False),
        ({}, "0", False),  # TPU_SAMPLER_KEYED_ROW_SPLIT off
        ({"keyed": False}, "1", False),
        ({"split": None}, "1", False),
        ({"shard": False}, "1", False),
    ],
)
def test_opt_in(monkeypatch, kwargs, env, want):
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", env)
    runner = _runner(**kwargs)
    assert TPUModelRunner._verify_row_scoped_opt_in(runner) is want


def test_model_without_the_hook_stays_off(monkeypatch):
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
    runner = _runner()
    runner.model = types.SimpleNamespace(compute_logits_shard=lambda h: h)
    assert TPUModelRunner._verify_row_scoped_opt_in(runner) is False


@pytest.mark.parametrize(
    "on,greedy,structured,logprobs,min_tokens,want",
    [
        (True, False, False, None, False, True),
        (False, False, False, None, False, False),
        (True, True, False, None, False, False),
        (True, False, True, None, False, False),
        (True, False, False, 5, False, False),
        (True, False, False, None, True, False),
    ],
)
def test_this_step(on, greedy, structured, logprobs, min_tokens, want):
    runner = types.SimpleNamespace(
        _verify_row_scoped_on=on,
        input_batch=types.SimpleNamespace(
            all_greedy=greedy, max_num_logprobs=logprobs, req_id_to_index={}
        ),
        _min_tokens=types.SimpleNamespace(any_in=lambda ids: min_tokens),
    )
    so = types.SimpleNamespace(has_structured_output_requests=structured)
    assert bool(TPUModelRunner._verify_row_scoped_this_step(runner, so)) is want


def test_keyed_row_scoped_args():
    split = (torch.tensor([3]), 8)
    runner = _runner(split=split)
    rank, tp, bonus_split, rows_scoped = TPUModelRunner._keyed_row_scoped_args(
        runner, 64
    )
    assert rank is split[0] and tp == 8 and bonus_split and rows_scoped
    with pytest.raises(AssertionError):
        TPUModelRunner._keyed_row_scoped_args(runner, 16)


def test_sample_keyed_rows_scoped_passes_blocks(monkeypatch):
    """`_sample_real_verify_keyed(rows_scoped=True)` hands the program the
    blocks as they are, per-request params of every bonus row, and the row
    split with bonus_rows_split and rows_scoped."""
    seen = {}

    def fake(*args):
        seen["args"] = args
        return torch.zeros(1), torch.zeros((), dtype=torch.int32)

    monkeypatch.setattr(tpu_runner, "random_rejection_sample_keyed", fake)
    params = {}

    def padded(start, end, num, dtype, device):
        params["num"] = num
        return (torch.ones(num, 1), torch.zeros(num, 1), torch.ones(num, 1))

    split = (torch.tensor([1]), 8)
    runner = _runner(split=split)
    runner.speculative_config = types.SimpleNamespace(num_speculative_tokens=K)
    runner.rejection_sampler.synthetic_conditional_rates = None
    runner.rejection_sampler.synthetic_mode = False
    runner._log_spec_glue_once = lambda msg: None
    runner._padded_sampling_params = padded
    runner._build_padded_sampling_params = None  # not taken
    runner._keyed_row_split_args = None  # not taken
    runner._keyed_row_scoped_args = types.MethodType(
        TPUModelRunner._keyed_row_scoped_args, runner
    )
    runner._sampler_topk_candidates = lambda s, e, g: 0
    runner._sampler_applies_topk_topp = lambda: True
    runner._sampler_applies_top_k = lambda: True
    runner._note_real_verify_variant = lambda *a: None
    runner._get_synthetic_rng_counter = lambda: torch.zeros((), dtype=torch.int32)
    md = types.SimpleNamespace(
        draft_token_ids=torch.zeros(16 * K, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(16, dtype=torch.int32),
        draft_lengths=torch.zeros(16, dtype=torch.int32),
        segment_ids=None,
        group_indices=None,
    )
    target_block = torch.zeros(2 * K, VOCAB)
    bonus_block = torch.zeros(2, VOCAB)
    TPUModelRunner._sample_real_verify_keyed(
        runner, bonus_block, target_block, md, None, 0, 16, rows_scoped=True
    )
    args = seen["args"]
    assert args[1] is target_block and args[2] is bonus_block
    assert params["num"] == 16
    assert args[-4] is split[0] and args[-3:] == (8, True, True)
