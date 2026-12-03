# SPDX-License-Identifier: Apache-2.0
"""TPU_SAMPLER_KEYED_ROW_SPLIT: the keyed real verify program
(`random_rejection_sample_keyed`, TPU_SAMPLER_KEYED_RNG) with the rejection
sampler's TPU_SPEC_VERIFY_ROW_SPLIT (and _HEAD's rank block of the target
rows) gives the unsplit keyed tokens bit for bit on 8 simulated TP ranks."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

TP = 8


def _batch(seed, synthetic, vocab=384):
    g = torch.Generator().manual_seed(seed)
    counts = [4, 3, 4, 5, 4, 4, 2, 6]  # 32 verify rows, 4 per rank at tp 8
    num_reqs = len(counts)
    total = sum(counts)
    segment_ids, group_indices = [], []
    for seq, n in enumerate(counts):
        segment_ids += [seq] * n
        group_indices += list(range(n))
    target = torch.randn(total, vocab, generator=g) * 3
    draft = torch.randint(0, vocab, (total,), generator=g, dtype=torch.int32)
    draft[5] = -1
    for r in (0, 1, 9, 17, 18, 30):
        draft[r] = int(target[r].argmax())
    return dict(
        draft_token_ids=draft,
        target_logits=target.to(torch.bfloat16),
        bonus_logits=(torch.randn(num_reqs, vocab, generator=g) * 3).to(
            torch.bfloat16
        ),
        num_draft_tokens=torch.tensor(counts, dtype=torch.int32),
        segment_ids=torch.tensor(segment_ids, dtype=torch.int64),
        group_indices=torch.tensor(group_indices, dtype=torch.int32),
        max_draft_tokens=max(counts),
        # Greedy, top-p 0.95 (served), top-k and plain requests.
        req_temperatures=torch.tensor([0.0, 1.0, 1.0, 0.7, 1.0, 1.3, 1.0, 1.0])
        .view(-1, 1)
        .to(torch.bfloat16),
        req_top_k=torch.tensor([0, 0, 0, 5, 0, 0, 0, 0], dtype=torch.int32).view(
            -1, 1
        ),
        req_top_p=torch.tensor([1.0, 0.95, 0.95, 1.0, 0.95, 0.8, 0.95, 0.95]).view(
            -1, 1
        ),
        rng_counter=torch.tensor(seed * 7919 + 3, dtype=torch.int32),
        synthetic_conditional_rates=(
            torch.tensor([0.9, 0.8, 0.6, 0.5, 0.4, 0.3]) if synthetic else None
        ),
        synthetic_mode=synthetic,
    )


def _split_run(batch, presplit=False, fault=None):
    """Every rank's (tokens, counter) under the split, the all-gather
    emulated in two passes (record each rank's words, then hand every rank
    their rank-ordered concatenation)."""
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * TP, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(TP)], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(TP):
                current["rank"] = r
                block = (r + 1) % TP if fault == "rank" else r
                args = dict(batch)
                if presplit:
                    per = batch["target_logits"].shape[0] // TP
                    args["target_logits"] = batch["target_logits"][
                        block * per : (block + 1) * per
                    ]
                outs.append(
                    rs._random_rejection_sample_keyed_impl(
                        **args,
                        row_split_rank=torch.tensor([block], dtype=torch.int32),
                        row_split_tp=TP,
                    )
                )
    return outs


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("presplit", [False, True], ids=["gathered", "head"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_keyed_row_split_matches_unsplit(monkeypatch, synthetic, presplit, seed):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    for out, out_counter in _split_run(batch, presplit=presplit):
        assert torch.equal(out, expected)
        assert torch.equal(out_counter, counter)


def test_keyed_row_split_fault_is_caught(monkeypatch):
    """A rank computing the wrong block changes the tokens on some seed."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    caught = False
    for seed in range(4):
        batch = _batch(seed, False)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        outs = _split_run(batch, presplit=True, fault="rank")
        caught |= any(not torch.equal(o, expected) for o, _ in outs)
    assert caught


def _runner(split):
    from vllm_torchtpu.runner import tpu_runner

    sampler = rs.RejectionSampler()
    sampler.verify_row_split = split
    fake = SimpleNamespace(
        rejection_sampler=sampler, _spec_glue_logged=set(), logged=[]
    )
    fake._log_spec_glue_once = fake.logged.append
    return tpu_runner, fake


def test_keyed_row_split_args_gate(monkeypatch):
    split = (torch.tensor([3], dtype=torch.int32), TP)
    tpu_runner, fake = _runner(split)
    fn = tpu_runner.TPUModelRunner._keyed_row_split_args
    full = torch.zeros(32, 16)
    block = torch.zeros(4, 16)
    monkeypatch.delenv("TPU_SAMPLER_KEYED_ROW_SPLIT", raising=False)
    assert fn(fake, full, 32) == ()
    with pytest.raises(ValueError, match="block"):
        fn(fake, block, 32)
    monkeypatch.setenv("TPU_SAMPLER_KEYED_ROW_SPLIT", "1")
    assert fn(fake, full, 32) is split
    assert fn(fake, block, 32) is split
    assert fake.logged == ["TPU_SAMPLER_KEYED_ROW_SPLIT"] * 2
    # Rows that do not divide by tp stay unsplit (gathered head only).
    assert fn(fake, torch.zeros(30, 16), 30) == ()
    tpu_runner, fake = _runner(None)
    assert fn(fake, full, 32) == ()
