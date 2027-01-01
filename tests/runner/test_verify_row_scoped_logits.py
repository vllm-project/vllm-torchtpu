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
"""TPU_SPEC_VERIFY_ROW_SCOPED_LOGITS: on 8 simulated TP ranks, each rank's
`compute_verify_logit_rows` returns exactly its blocks of the gathered target
and bonus rows of `compute_selected_logits` +
`spec_gather_bonus_and_target_logits`, and the keyed verify on those blocks
gives the unsplit tokens bit for bit (CPU, uncompiled bodies)."""

import types

import pytest
import torch
import vllm.distributed

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

TP = 8


def _body(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


def _verify_indices(num_reqs, padded_reqs, k, padded_len):
    """target/bonus logits indices as get_spec_decode_metadata pads them."""
    target = torch.zeros(padded_len, dtype=torch.int32)
    for r in range(num_reqs):
        target[r * k : (r + 1) * k] = torch.arange(k, dtype=torch.int32) + r * (k + 1)
    bonus = torch.zeros(padded_reqs, dtype=torch.int32)
    bonus[:num_reqs] = (torch.arange(num_reqs, dtype=torch.int32) + 1) * (k + 1) - 1
    return target, bonus


def _scoped_heads(monkeypatch, hs, w, logits_indices, target, bonus, fault=None):
    """Every rank's (target block, bonus rows), the all-to-all emulated in two
    passes (record each rank's send buffer, then hand rank d block d of every
    rank's buffer, in rank order)."""
    vocab = w.shape[1]
    width = vocab // TP
    sent = {}
    current = {}

    def all_to_all(x):
        sent[current["rank"]] = x.clone()
        if len(sent) < TP:
            return torch.zeros_like(x)
        d = current["rank"]
        src = [(s + 1) % TP if fault == "src" else s for s in range(TP)]
        return torch.stack([sent[s][d] for s in src])

    monkeypatch.setattr(tpu_runner, "_tp_all_to_all", all_to_all)
    monkeypatch.setattr(
        tpu_runner, "_ROW_GATHER_OP", lambda x, idx: x.index_select(0, idx)
    )
    monkeypatch.setattr(
        vllm.distributed, "get_tp_group", lambda: types.SimpleNamespace(world_size=TP)
    )
    head = _body(TPUModelRunner.compute_verify_logit_rows)
    outs = []
    for _ in range(2):
        outs = []
        for r in range(TP):
            current["rank"] = r
            model = types.SimpleNamespace(
                compute_logits_shard=lambda h, r=r: (h @ w)[
                    :, r * width : (r + 1) * width
                ],
                logits_processor=types.SimpleNamespace(org_vocab_size=vocab),
            )
            outs.append(
                head(
                    types.SimpleNamespace(
                        model=model,
                        _fused_logit_rows_all_to_all=lambda *a, **kw: None,
                    ),
                    hs,
                    logits_indices,
                    target,
                    bonus,
                )
            )
    return outs


@pytest.mark.parametrize(
    "num_reqs,padded_reqs,padded_len", [(4, 8, 32), (11, 16, 96), (16, 16, 128)]
)
def test_head_rows_match_gathered_rows(monkeypatch, num_reqs, padded_reqs, padded_len):
    k, hidden, vocab = 7, 64, 1024
    g = torch.Generator().manual_seed(padded_len)
    w = torch.randn(hidden, vocab, generator=g).to(torch.bfloat16)
    hs = torch.randn(padded_len + 5, hidden, generator=g).to(torch.bfloat16)
    logits_indices = torch.randperm(padded_len + 5, generator=g)[:padded_len].to(
        torch.int32
    )
    target, bonus = _verify_indices(num_reqs, padded_reqs, k, padded_len)
    logits = hs.index_select(0, logits_indices) @ w
    target_ref = logits.index_select(0, target)
    bonus_ref = logits.index_select(0, bonus)
    per_rank = padded_len // TP
    bonus_per_rank = padded_reqs // TP
    for r, (block, bonus_block) in enumerate(
        _scoped_heads(monkeypatch, hs, w, logits_indices, target, bonus)
    ):
        assert torch.equal(block, target_ref[r * per_rank : (r + 1) * per_rank])
        assert torch.equal(
            bonus_block, bonus_ref[r * bonus_per_rank : (r + 1) * bonus_per_rank]
        )


def test_head_fault_is_caught(monkeypatch):
    """A rank that takes its vocab shards from the wrong source ranks gets
    other logits."""
    k, hidden, vocab = 7, 64, 1024
    g = torch.Generator().manual_seed(0)
    w = torch.randn(hidden, vocab, generator=g).to(torch.bfloat16)
    hs = torch.randn(32, hidden, generator=g).to(torch.bfloat16)
    logits_indices = torch.arange(32, dtype=torch.int32)
    target, bonus = _verify_indices(4, 8, k, 32)
    ref = (hs @ w).index_select(0, bonus)[:1]
    outs = _scoped_heads(monkeypatch, hs, w, logits_indices, target, bonus, fault="src")
    assert not torch.equal(outs[0][1], ref)


def test_head_traces_fullgraph_with_the_armed_gather(monkeypatch):
    """The head's row gather is the op `_arm_row_gather` built eagerly: Dynamo
    traces the body in one graph (it cannot build a jax_op while tracing)."""
    pytest.importorskip("torch_tpu")
    tpu_runner._arm_row_gather()
    monkeypatch.setattr(tpu_runner, "_tp_all_to_all", lambda x: x)
    group = types.SimpleNamespace(world_size=TP)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    graphs = []

    def capture(gm, inputs):
        graphs.append(gm)
        return lambda *args: (torch.zeros(4, 128), torch.zeros(1, 128))

    w = torch.randn(64, 128)
    model = types.SimpleNamespace(
        compute_logits_shard=lambda h: (h @ w)[:, :16],
        logits_processor=types.SimpleNamespace(org_vocab_size=128),
    )
    target, bonus = _verify_indices(4, 8, 7, 32)
    head = torch.compile(
        _body(TPUModelRunner.compute_verify_logit_rows), backend=capture, fullgraph=True
    )
    head(
        types.SimpleNamespace(
            model=model,
            _fused_logit_rows_all_to_all=lambda *a, **kw: None,
        ),
        torch.randn(32, 64),
        torch.arange(32, dtype=torch.int32),
        target,
        bonus,
    )
    ops = [n.target for n in graphs[0].graph.nodes if n.op == "call_function"]
    assert torch.ops.pallas.row_gather_in_bounds.default in ops


def _keyed_batch(seed, vocab=384):
    g = torch.Generator().manual_seed(seed)
    # 32 verify rows (4 per rank at tp 8), 16 requests (2 bonus rows per rank)
    counts = [2, 2, 3, 1, 2, 2, 2, 2, 2, 2, 2, 3, 1, 2, 2, 2]
    segment_ids, group_indices = [], []
    for seq, n in enumerate(counts):
        segment_ids += [seq] * n
        group_indices += list(range(n))
    total, reqs = sum(counts), len(counts)
    return dict(
        draft_token_ids=torch.randint(
            0, vocab, (total,), generator=g, dtype=torch.int32
        ),
        target_logits=(torch.randn(total, vocab, generator=g) * 3).to(torch.bfloat16),
        bonus_logits=(torch.randn(reqs, vocab, generator=g) * 3).to(torch.bfloat16),
        num_draft_tokens=torch.tensor(counts, dtype=torch.int32),
        segment_ids=torch.tensor(segment_ids, dtype=torch.int64),
        group_indices=torch.tensor(group_indices, dtype=torch.int32),
        max_draft_tokens=max(counts),
        req_temperatures=torch.linspace(0.5, 1.3, reqs).view(-1, 1).to(torch.bfloat16),
        req_top_k=torch.zeros((reqs, 1), dtype=torch.int32),
        req_top_p=torch.linspace(0.8, 1.0, reqs).view(-1, 1),
        rng_counter=torch.tensor(seed * 7919 + 3, dtype=torch.int32),
        # Mostly rejecting, so some requests take their bonus token and some
        # a recovered one.
        synthetic_conditional_rates=torch.tensor([0.9, 0.5, 0.3]),
        synthetic_mode=True,
    )


def _scoped_verify(monkeypatch, batch, fault=None):
    """Every rank's keyed verify on its verify and bonus row blocks, the
    all-gather emulated in two passes."""
    per_rank = batch["draft_token_ids"].shape[0] // TP
    bonus_per_rank = batch["bonus_logits"].shape[0] // TP
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * TP, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(TP)], dim=dim)

    outs = []
    for stub in (record, gather):
        monkeypatch.setattr(pallas_all_reduce, "tp_all_gather", stub)
        outs = []
        for r in range(TP):
            current["rank"] = r
            b = (r + 1) % TP if fault == "bonus" else r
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
                    row_split_rank=torch.tensor([r], dtype=torch.int32),
                    row_split_tp=TP,
                    rows_scoped=True,
                )
            )
    return outs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_keyed_verify_on_row_blocks_matches_unsplit(monkeypatch, seed):
    """The keyed verify on this rank's verify and bonus row blocks gives the
    unsplit keyed verify's tokens and counter."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _keyed_batch(seed)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    for out, out_counter in _scoped_verify(monkeypatch, batch):
        assert torch.equal(out, expected)
        assert torch.equal(out_counter, counter)


def test_keyed_verify_bonus_block_fault_is_caught(monkeypatch):
    """A rank sampling another rank's bonus rows changes the tokens."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    caught = False
    for seed in range(3):
        batch = _keyed_batch(seed)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        outs = _scoped_verify(monkeypatch, batch, fault="bonus")
        caught |= any(not torch.equal(o, expected) for o, _ in outs)
    assert caught


def test_keyed_verify_on_row_blocks_traces_fullgraph(monkeypatch):
    """The rows_scoped keyed verify traces in one graph and runs as eager."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(
        pallas_all_reduce, "tp_all_gather", lambda x, dim=0: torch.cat([x] * TP, dim)
    )
    batch = _keyed_batch(0)
    batch["target_logits"] = batch["target_logits"][:4]
    batch["bonus_logits"] = batch["bonus_logits"][:2]
    args = dict(
        batch, row_split_rank=torch.tensor([0], dtype=torch.int32), row_split_tp=TP
    )
    eager = rs._random_rejection_sample_keyed_impl(**args, rows_scoped=True)
    compiled = torch.compile(
        rs._random_rejection_sample_keyed_impl, backend="eager", fullgraph=True
    )(**args, rows_scoped=True)
    assert all(torch.equal(a, b) for a, b in zip(eager, compiled))
