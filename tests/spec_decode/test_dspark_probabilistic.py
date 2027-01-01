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
"""CPU tests for DSpark probabilistic drafting (q sampling + q lookup)."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.spec_decode import dspark
from vllm_torchtpu.spec_decode.dspark import DSparkProposer, _probabilistic_markov

V, H, BLOCK = 8, 4, 3


class _FakeDraft:
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(H, V, generator=g)
        self.markov = torch.randn(V, V, generator=g) * 0.7

    def compute_draft_logits(self, h):
        return h @ self.w

    def markov_embed(self, prev):
        return prev

    def markov_bias(self, prev):
        return self.markov[prev]

    def map_draft_to_target(self, ids):
        return ids


def _probs_fn():
    f = dspark._draft_probs_from_logits
    return getattr(f, "_torchdynamo_orig_callable", f)


def test_markov_samples_follow_returned_q():
    draft = _FakeDraft()
    rows = 4000
    hidden = torch.randn(1, BLOCK, H).expand(rows, BLOCK, H).reshape(rows * BLOCK, H)
    prev = torch.full((rows,), 3, dtype=torch.long)
    temps = torch.full((rows,), 0.8)
    counts = torch.zeros(V)
    q0 = None
    for step in range(10):
        ids, q_logits = _probabilistic_markov(
            draft, hidden, prev, rows, BLOCK, 0, temps,
            torch.tensor(step + 1, dtype=torch.int32),
        )
        assert ids.shape == (rows, BLOCK) and q_logits.shape == (rows, BLOCK, V)
        q0 = torch.softmax(q_logits[0, 0].float(), -1)
        counts += torch.bincount(ids[:, 0], minlength=V).float()
        # Step 2's q depends on the sampled step-1 token (Markov bias).
        r = int((ids[:, 0] != ids[0, 0]).nonzero()[0])
        assert not torch.equal(q_logits[0, 1], q_logits[r, 1])
    emp = counts / counts.sum()
    assert 0.5 * (emp - q0).abs().sum() < 0.02


def test_greedy_rows_take_argmax():
    draft = _FakeDraft()
    rows = 16
    hidden = torch.randn(rows * BLOCK, H)
    prev = torch.arange(rows) % V
    temps = torch.zeros(rows)
    ids, q_logits = _probabilistic_markov(
        draft, hidden, prev, rows, BLOCK, 0, temps, torch.tensor(5, dtype=torch.int32)
    )
    logits = (hidden @ draft.w).view(rows, BLOCK, V)
    expect = (logits[:, 0] + draft.markov[prev]).argmax(-1)
    assert torch.equal(ids[:, 0], expect)


def test_take_draft_probs_maps_rows_by_request(monkeypatch):
    K = 2
    q_chunk = torch.randn(3, K, V).to(torch.bfloat16)  # 3 bucketed rows
    stub = SimpleNamespace(
        probabilistic=True,
        _vocab_parallel_markov=False,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _draft_q=[(q_chunk, 0, ["a", "b"])],
    )
    # Verify order differs from the proposal order; "b" verifies 1 draft.
    monkeypatch.setattr(dspark, "_draft_probs_from_logits", _probs_fn())
    out = DSparkProposer.take_draft_probs(stub, ["b", "a"], [1, 2], 4)
    flat = q_chunk.reshape(-1, V).float()
    expect_rows = [1 * K + 0, 0 * K + 0, 0 * K + 1, 0]
    assert torch.allclose(out, torch.softmax(flat[expect_rows], -1))
    # Unknown request -> None (verifier falls back to one-hot, still exact).
    assert DSparkProposer.take_draft_probs(stub, ["zz"], [1], 1) is None


class _FakeDraftShard:
    """Rank ``rank`` of ``_FakeDraft`` with a vocab-parallel head of
    ``width`` columns per rank (the last shard padded past V)."""

    def __init__(self, full, rank, tp, width):
        self.full, self.rank, self.width = full, rank, width
        pad = tp * width - V
        self.w = torch.nn.functional.pad(full.w, (0, pad))
        self.markov = torch.nn.functional.pad(full.markov, (0, pad))
        self.cols = slice(rank * width, (rank + 1) * width)
        self.vocab_shard_start = torch.tensor(float(rank * width))
        mask = torch.arange(width) >= V - rank * width
        self.vocab_shard_pad_mask = mask if bool(mask.any()) else None
        self.lm_head = SimpleNamespace(org_vocab_size=V, tp_size=tp)

    def compute_draft_logits_shard(self, h):
        return (h @ self.w)[:, self.cols]

    def markov_embed(self, prev):
        return prev

    def markov_bias_shard(self, prev):
        return self.markov[prev][:, self.cols]

    def map_draft_to_target(self, ids):
        return ids


def _shard_run(full, tp, width, args):
    import threading
    from unittest import mock

    slots, barrier, local = {}, threading.Barrier(tp), threading.local()

    def gather(x, dim=-1):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    outs, errors = [None] * tp, []

    def run(r):
        local.rank = r
        try:
            outs[r] = dspark._probabilistic_markov_shard(
                _FakeDraftShard(full, r, tp, width), *args
            )[0]
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    with mock.patch("vllm.distributed.tensor_model_parallel_all_gather", gather):
        threads = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if errors:
        raise errors[0]
    return outs


import pytest  # noqa: E402


@pytest.mark.parametrize("tp,width", [(2, 4), (3, 3)], ids=["even", "padded"])
def test_shard_draws_equal_gathered(tp, width):
    """Per-rank Gumbel-max + (max, id) exchange draws the gathered path's
    tokens, greedy and sampled rows alike, including a padded last shard."""
    full = _FakeDraft()
    rows = 64
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(rows * BLOCK, H, generator=g)
    prev = torch.arange(rows) % V
    temps = torch.tensor([0.0, 0.7, 1.0, 1.3] * (rows // 4))
    for step in range(3):
        counter = torch.tensor(step * 7 + 1, dtype=torch.int32)
        args = (hidden, prev, rows, BLOCK, 0, temps, counter)
        expect, _ = _probabilistic_markov(full, *args)
        for out in _shard_run(full, tp, width, args):
            assert torch.equal(out, expect)


def test_shard_draws_catch_wrong_shard():
    """Positive control: a rank holding the wrong vocab start changes draws."""
    full = _FakeDraft()
    rows = 64
    hidden = torch.randn(rows * BLOCK, H, generator=torch.Generator().manual_seed(4))
    prev = torch.arange(rows) % V
    temps = torch.ones(rows)
    args = (hidden, prev, rows, BLOCK, 0, temps, torch.tensor(9, dtype=torch.int32))
    expect, _ = _probabilistic_markov(full, *args)
    orig = _FakeDraftShard.__init__

    def bad_init(self, full_, rank, tp, width):
        orig(self, full_, rank, tp, width)
        self.vocab_shard_start = torch.tensor(float(((rank + 1) % tp) * width))

    _FakeDraftShard.__init__ = bad_init
    try:
        outs = _shard_run(full, 2, 4, args)
    finally:
        _FakeDraftShard.__init__ = orig
    assert not torch.equal(outs[0], expect)


@pytest.mark.parametrize("bucket_rows", [2, 4, 8, 16])
@pytest.mark.parametrize("num_reqs", list(range(1, 8)))
def test_take_draft_probs_warmup_shapes_stay_in_range(
    monkeypatch, num_reqs, bucket_rows
):
    """Spec-decode warm-up shapes (R = 1..7 requests, draft buckets that can
    hold fewer rows than requests): every gathered q row is inside the stored
    q, and a request without a row falls back to one-hot (None)."""
    K = 7
    seen = {}

    def bounded(q_all, index):
        assert int(index.max()) < q_all.shape[0]
        assert int(index.min()) >= 0
        seen["rows"] = index.shape[0]
        return torch.softmax(q_all.index_select(0, index).float(), -1)

    monkeypatch.setattr(dspark, "_draft_probs_from_logits", bounded)
    req_ids = [f"r{i}" for i in range(num_reqs)]
    stub = SimpleNamespace(
        probabilistic=True,
        _vocab_parallel_markov=False,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _draft_q=[(torch.randn(bucket_rows, K, V).to(torch.bfloat16), 0, req_ids)],
    )
    num_rows = -(-num_reqs * (K + 1) // 16) * 16
    out = DSparkProposer.take_draft_probs(stub, req_ids, [K] * num_reqs, num_rows)
    if num_reqs <= bucket_rows:
        assert out is not None and out.shape == (num_rows, V)
        assert seen["rows"] == num_rows
    else:
        assert out is None


@pytest.mark.parametrize("tp,width", [(2, 4), (3, 3)], ids=["even", "padded"])
def test_shard_q_equals_gathered_q(tp, width):
    """keep_q: the ranks' q shards, concatenated and trimmed to V, are the
    gathered path's q logits."""
    import threading
    from unittest import mock

    full = _FakeDraft()
    rows = 16
    hidden = torch.randn(rows * BLOCK, H, generator=torch.Generator().manual_seed(5))
    prev = torch.arange(rows) % V
    temps = torch.tensor([0.7, 1.0, 1.3, 0.9] * (rows // 4))
    args = (hidden, prev, rows, BLOCK, 0, temps, torch.tensor(3, dtype=torch.int32))
    _, expect_q = _probabilistic_markov(full, *args)
    slots, barrier, local = {}, threading.Barrier(tp), threading.local()

    def gather(x, dim=-1):
        slots[local.rank] = x.clone()
        barrier.wait()
        out = torch.cat([slots[r] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    qs = [None] * tp

    def run(r):
        local.rank = r
        _, qs[r] = dspark._probabilistic_markov_shard(
            _FakeDraftShard(full, r, tp, width), *args, keep_q=True
        )

    with mock.patch("vllm.distributed.tensor_model_parallel_all_gather", gather):
        ts = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    got = torch.cat(qs, dim=-1)[..., :V]
    assert torch.equal(got, expect_q)


@pytest.mark.parametrize("tp", [2, 4])
def test_q_rows_a2a_gives_rank_row_block(tp):
    """The all-to-all path hands rank r exactly rows [r*rows/tp, ...) of the
    full q softmax; the gathered path gives every row."""
    import threading
    from unittest import mock

    width = 4
    vocab = tp * width - 1  # a padded last shard
    full_logits = torch.randn(12, tp * width).to(torch.bfloat16)
    full_logits[:, vocab:] = float("-inf")
    index = torch.tensor([3, 0, 7, 7, 11, 2, 5, 1], dtype=torch.int32)
    expect = torch.softmax(full_logits[index.long(), :vocab].float(), -1)
    rows = index.shape[0]
    slots, barrier, local = {}, threading.Barrier(tp), threading.local()

    def a2a(x, out_split, in_split, group):
        slots[local.rank] = x.clone()  # [tp, rows/tp, width]: block d -> rank d
        barrier.wait()
        out = torch.stack([slots[s][local.rank] for s in range(tp)], 0)
        barrier.wait()
        return out

    def gather(x, dim=-1):
        slots[("g", local.rank)] = x.clone()
        barrier.wait()
        out = torch.cat([slots[("g", r)] for r in range(tp)], dim=dim)
        barrier.wait()
        return out

    f_a2a = getattr(dspark._draft_probs_rows_a2a, "_torchdynamo_orig_callable", dspark._draft_probs_rows_a2a)
    f_g = getattr(dspark._draft_probs_rows_gathered, "_torchdynamo_orig_callable", dspark._draft_probs_rows_gathered)
    outs, gouts = [None] * tp, [None] * tp

    def run(r):
        local.rank = r
        shard = full_logits[:, r * width : (r + 1) * width]
        outs[r] = f_a2a(shard, index, tp, vocab)
        gouts[r] = f_g(shard, index, vocab)

    with mock.patch(
        "torch.distributed._functional_collectives.all_to_all_single", a2a
    ), mock.patch(
        "vllm.distributed.get_tp_group", lambda: SimpleNamespace(device_group=None)
    ), mock.patch("vllm.distributed.tensor_model_parallel_all_gather", gather):
        ts = [threading.Thread(target=run, args=(r,)) for r in range(tp)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    per = rows // tp
    for r in range(tp):
        assert torch.equal(outs[r], expect[r * per : (r + 1) * per])
        assert torch.equal(gouts[r], expect)
