# SPDX-License-Identifier: Apache-2.0
"""The seeded DFlash draft (`_tpu_build_dflash_inputs_seed`) after warm-up.

r3e c48/c56 served runs recompiled the seed builder after ready: a
prefill-only chunk at a large token bucket (position_ids 2048) with a request
count warm-up had paired only with other token buckets (guards: position_ids
size, then ``padded_len == ...``). The program was keyed on the token bucket
x the request bucket, and warm-up cannot visit every pair.

With TPU_DFLASH_SEED_FROM_SEQ_LENS the builder anchors on the target's
per-request lengths (request-bucket shaped) instead of the token positions:
one program per request bucket, whatever the token bucket. Here Dynamo on CPU
(a counting backend): warm at a small token bucket, replay at 2048 / 3072 /
4096 / 6144 tokens -> 0 new graphs; and the anchors are bit for bit the
position-based ones."""

import numpy as np
import pytest
import torch

from tests.spec_decode.test_dflash import _make_chunk
from tests.sampdraft.test_draft_fold import _proposer
from vllm_torchtpu.runner.tpu_runner import _get_padded_num_reqs_with_upper_limit
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

MAX_REQS = 16
SERVING_TOKENS = (2048, 3072, 4096, 6144)
REQ_COUNTS = (1, 2, 3, 4, 5, 8, 9, 16)


class _Counter:
    def __init__(self):
        self.graphs = 0

    def __call__(self, gm, example_inputs):
        self.graphs += 1
        return gm.forward


def _orig(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


@pytest.fixture
def counted(monkeypatch):
    torch._dynamo.reset()
    old = (
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_recompile_limit,
    )
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_recompile_limit = 1024
    counter = _Counter()
    monkeypatch.setattr(
        DFlashProposer,
        "_tpu_build_dflash_inputs_seed",
        torch.compile(
            _orig(DFlashProposer._tpu_build_dflash_inputs_seed),
            backend=counter,
            fullgraph=True,
            dynamic=False,
        ),
    )
    try:
        yield counter
    finally:
        (
            torch._dynamo.config.cache_size_limit,
            torch._dynamo.config.accumulated_recompile_limit,
        ) = old
        torch._dynamo.reset()


def _seed_chunk(num_reqs, bucket, seed=0):
    """A prefill-only chunk of `num_reqs` prompt chunks filling up to
    `bucket` tokens, positions consecutive from each request's computed
    length, seq_lens = computed + scheduled (the target's metadata)."""
    g = torch.Generator().manual_seed(seed + 31 * num_reqs + bucket)
    per = max(1, bucket // num_reqs)
    q_lens = [int(torch.randint(1, per + 1, (1,), generator=g)) for _ in range(num_reqs)]
    computed = torch.randint(0, 9000, (num_reqs,), generator=g).tolist()
    qsl = [0]
    positions = []
    for q, c in zip(q_lens, computed):
        positions += list(range(c, c + q))
        qsl.append(qsl[-1] + q)
    positions += [0] * (bucket - len(positions))
    qsl += [qsl[-1]] * (MAX_REQS + 1 - len(qsl))
    seq_lens = [c + q for c, q in zip(computed, q_lens)]
    seq_lens += [0] * (MAX_REQS - num_reqs)
    chunk = _make_chunk(
        num_reqs=num_reqs,
        start_index=0,
        device=torch.device("cpu"),
        query_start_loc_np=np.array(qsl, dtype=np.int32),
        position_ids=torch.tensor(positions, dtype=torch.int32),
        aux_hidden_states=[torch.zeros(1, 4)],
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
    )
    rows = _get_padded_num_reqs_with_upper_limit(num_reqs, MAX_REQS)
    device_seed = torch.randint(1, 900, (rows,), generator=g, dtype=torch.int32)
    return chunk, device_seed


def _prepare(p, num_reqs, bucket, seed=0):
    chunk, device_seed = _seed_chunk(num_reqs, bucket, seed)
    return p._prepare_dflash_inputs(chunk, device_seed=device_seed)


@pytest.mark.parametrize("from_seq_lens", ["1", "0"])
def test_large_token_buckets_hit_the_warmed_seed_program(
    counted, monkeypatch, from_seq_lens
):
    """Warm-up at a small token bucket per request count, then serving's
    seeded chunks at 2048 / 3072 / 4096 / 6144 tokens with the same counts:
    0 new Dynamo graphs. Without the switch (the served r3e code) every
    replayed token bucket compiles again."""
    monkeypatch.setenv("TPU_DFLASH_SEED_FROM_SEQ_LENS", from_seq_lens)
    p = _proposer()
    p._max_model_len = 1 << 16  # no position clamp in the compared range
    for n in REQ_COUNTS:
        _prepare(p, n, 64)
    warmed = counted.graphs
    assert warmed > 0
    for bucket in SERVING_TOKENS:
        for n in REQ_COUNTS:
            _prepare(p, n, bucket, seed=1)
    new = counted.graphs - warmed
    if from_seq_lens == "1":
        assert new == 0, f"{new} seed graphs compiled after warm-up"
    else:
        assert new > 0  # the bug this switch fixes


def test_seed_programs_are_keyed_on_request_buckets_only(counted, monkeypatch):
    """One program per draft bucket: the switch adds no programs, it drops
    the token-bucket dimension (here 4 token buckets x the request buckets
    without it)."""
    monkeypatch.setenv("TPU_DFLASH_SEED_FROM_SEQ_LENS", "1")
    p = _proposer()
    p._max_model_len = 1 << 16  # no position clamp in the compared range
    for bucket in (64,) + SERVING_TOKENS:
        for n in REQ_COUNTS:
            _prepare(p, n, bucket)
    buckets = {
        (
            _get_padded_num_reqs_with_upper_limit(n, MAX_REQS),
            p._get_padded_len(n * p.block_size),
        )
        for n in REQ_COUNTS
    }
    assert counted.graphs == len(buckets)


@pytest.mark.parametrize("bucket", (64,) + SERVING_TOKENS)
@pytest.mark.parametrize("num_reqs", REQ_COUNTS)
def test_seq_lens_anchor_is_bitwise_the_position_anchor(monkeypatch, bucket, num_reqs):
    """The seed builder's (input_ids, positions, seq_lens) from the lengths
    equal the ones from the positions, bit for bit, for every request count
    and token bucket; a fault control (lengths off by one) is caught."""
    monkeypatch.setattr(
        DFlashProposer,
        "_tpu_build_dflash_inputs_seed",
        _orig(DFlashProposer._tpu_build_dflash_inputs_seed),
    )
    p = _proposer()
    p._max_model_len = 1 << 16  # no position clamp in the compared range
    chunk, device_seed = _seed_chunk(num_reqs, bucket, seed=7)
    monkeypatch.setenv("TPU_DFLASH_SEED_FROM_SEQ_LENS", "0")
    want = p._prepare_dflash_inputs(chunk, device_seed=device_seed)
    monkeypatch.setenv("TPU_DFLASH_SEED_FROM_SEQ_LENS", "1")
    assert p._seed_target_seq_lens(chunk) is chunk.attn_ctx.seq_lens
    got = p._prepare_dflash_inputs(chunk, device_seed=device_seed)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and torch.equal(g, w)
    chunk.attn_ctx.seq_lens = chunk.attn_ctx.seq_lens + 1
    bad = p._prepare_dflash_inputs(chunk, device_seed=device_seed)
    assert not torch.equal(bad[1], want[1])


def test_layout_override_keeps_the_positions(monkeypatch):
    """A layout override (or M-RoPE positions) keeps the position anchor."""
    monkeypatch.setenv("TPU_DFLASH_SEED_FROM_SEQ_LENS", "1")
    p = _proposer()
    p._max_model_len = 1 << 16  # no position clamp in the compared range
    chunk, _ = _seed_chunk(3, 64)
    chunk.attn_ctx.position_ids_override = torch.zeros(64, dtype=torch.int32)
    assert p._seed_target_seq_lens(chunk) is None
    chunk.attn_ctx.position_ids_override = None
    chunk.position_ids = chunk.position_ids.unsqueeze(0).expand(3, -1)
    assert p._seed_target_seq_lens(chunk) is None
