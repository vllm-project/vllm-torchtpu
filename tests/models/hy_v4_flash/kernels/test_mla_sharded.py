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
"""TPU tests of the Hy4-Flash DSA attention over caches split by token.

Eight ranks share each request's positions in 128-token pieces. Each rank
writes its share (`write_kv_sharded`) and attends every query over it
(`hy4_flash_mla_sharded`); weighed by their log-sum-exp with the sinks, the
ranks' outputs must match `hy4_flash_mla` over the whole caches.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.hy_v4_flash.kernels import dsa_compact_sc, mla

pytestmark = pytest.mark.tpu_test

SHARDS = 8
PIECE = 128
BLOCK = SHARDS * PIECE
BLOCKS_PER_SEQ = 6
SLOTS = 8
HEADS = 32
WORDS = 128
NUM_TOKENS = 512
SCALE = 192**-0.5
# (kv_len, q_len): decodes, verify windows of 1 + 7 (one across a block
# edge, one the first tokens of its request), then prefill chunks.
REQUESTS = [(700, 1), (5000, 1), (3001, 8), (9, 8), (4100, 300), (1030, 130)]
VERIFY_END = 4


def _fp8_bytes(x):
    x8 = jnp.asarray(x, jnp.float32).astype(jnp.float8_e4m3fn)
    return np.asarray(jax.lax.bitcast_convert_type(x8, jnp.uint8))


class _Batch:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.seq_lens = np.zeros(SLOTS, np.int32)
        self.starts = np.zeros(SLOTS + 1, np.int32)
        for i, (kv, q) in enumerate(REQUESTS):
            self.seq_lens[i] = kv
            self.starts[i + 1] = self.starts[i] + q
        self.starts[len(REQUESTS) + 1 :] = self.starts[len(REQUESTS)]
        self.total = int(self.starts[len(REQUESTS)])
        self.blocks = len(REQUESTS) * BLOCKS_PER_SEQ + 1
        perm = rng.permutation(self.blocks - 1) + 1
        self.tables = np.zeros((SLOTS, BLOCKS_PER_SEQ), np.int32)
        for i in range(len(REQUESTS)):
            self.tables[i] = perm[i * BLOCKS_PER_SEQ : (i + 1) * BLOCKS_PER_SEQ]
        self.meta = [
            jnp.asarray(self.seq_lens),
            jnp.asarray(self.tables.reshape(-1)),
            jnp.asarray(self.starts),
            jnp.asarray([2, VERIFY_END, len(REQUESTS)], jnp.int32),
        ]
        latent = [rng.standard_normal((kv, 512)) * 2 for kv, _ in REQUESTS]
        pe = [rng.standard_normal((kv, 64)) for kv, _ in REQUESTS]
        self.whole = self._caches(BLOCK)
        self.local = [self._caches(PIECE) for _ in range(SHARDS)]
        # The local slots that hold a request's position.
        self.held = [np.zeros(self.local[0][0].shape[:2], bool) for _ in range(SHARDS)]
        for i, (kv, q) in enumerate(REQUESTS):
            for pos in range(kv - q):
                self.store(i, pos, latent[i][pos], pe[i][pos])
        self.kv_c = np.zeros((NUM_TOKENS, 512), np.float32)
        self.k_pe = np.zeros((NUM_TOKENS, 64), np.float32)
        for i, (kv, q) in enumerate(REQUESTS):
            self.kv_c[self.starts[i] : self.starts[i + 1]] = latent[i][kv - q :]
            self.k_pe[self.starts[i] : self.starts[i + 1]] = pe[i][kv - q :]
        # This step's latents as the caches keep them (bf16).
        self.kv_c = np.asarray(jnp.asarray(self.kv_c, jnp.bfloat16), np.float32)
        self.k_pe = np.asarray(jnp.asarray(self.k_pe, jnp.bfloat16), np.float32)

    def _caches(self, page):
        nope = self.rng.integers(0, 256, (self.blocks, page, 512)).astype(np.uint8)
        rope = self.rng.integers(0, 256, (self.blocks, page, 128)).astype(np.uint8)
        return nope, rope

    def store(self, i, pos, latent, pe):
        block = self.tables[i, pos // BLOCK]
        for (nope, rope), slot in (
            (self.whole, pos % BLOCK),
            (self.local[pos // PIECE % SHARDS], pos % PIECE),
        ):
            self.held[pos // PIECE % SHARDS][block, pos % PIECE] = True
            nope[block, slot] = _fp8_bytes(latent)
            rope[block, slot, :64] = _fp8_bytes(pe)
            rope[block, slot, 64:] = 0

    def store_step(self):
        for i, (kv, q) in enumerate(REQUESTS):
            for j, pos in enumerate(range(kv - q, kv)):
                t = self.starts[i] + j
                self.store(i, pos, self.kv_c[t], self.k_pe[t])

    @staticmethod
    def device(caches):
        nope, rope = caches
        page = nope.shape[1]
        return (
            jnp.asarray(nope.reshape(-1, page, 4, 128)),
            jnp.asarray(rope.reshape(-1, page // 4, 4, 128)),
        )

    def step_latents(self):
        return (
            jnp.asarray(self.kv_c, jnp.bfloat16),
            jnp.asarray(self.k_pe, jnp.bfloat16),
        )


def _attend_sharded(batch, q_nope, q_pe, words, **options):
    """Every rank writes its share of the step and attends over it."""
    write = jax.jit(
        mla.write_kv_sharded, static_argnames=("shards",), donate_argnums=(0, 1)
    )
    attend = jax.jit(
        mla.hy4_flash_mla_sharded,
        static_argnames=(
            "shards",
            "sm_scale",
            "bkv",
            "skip_pages",
            "skip_min_context",
            "compact_prefill",
            "compact_bq",
            "compact_bkv",
            "compact_windows",
            "compact_windows_min_context",
        ),
    )
    outs, lses, caches = [], [], []
    for rank in range(SHARDS):
        nope, rope = write(
            *batch.device(batch.local[rank]),
            *batch.step_latents(),
            *batch.meta,
            jnp.int32(rank),
            shards=SHARDS,
        )
        caches.append((np.asarray(nope), np.asarray(rope)))
        out, lse = attend(
            q_nope,
            q_pe,
            nope,
            rope,
            *batch.meta,
            words,
            jnp.int32(rank),
            shards=SHARDS,
            sm_scale=SCALE,
            **options,
        )
        outs.append(np.asarray(out, np.float32))
        lses.append(np.asarray(lse))
    return np.stack(outs), np.stack(lses), caches


def _merge(outs, lses, sinks):
    """The whole-context output: the ranks' outputs weighed by their share of
    the softmax denominator, the sink's share in it, each term rounded to
    bf16 as it crosses the reduce-scatter (`merge_rank_outputs`)."""
    sink = np.broadcast_to(sinks, lses.shape[1:])[None]
    total = np.logaddexp.reduce(np.concatenate([lses, sink]), axis=0)
    weighted = outs * np.exp(lses - total)[..., None]
    weighted = np.asarray(jnp.asarray(weighted, jnp.bfloat16), np.float32)
    return weighted.sum(axis=0)


def _fp8_values(u8):
    x8 = jax.lax.bitcast_convert_type(jnp.asarray(u8), jnp.float8_e4m3fn)
    return np.asarray(x8.astype(jnp.float32))


def _reference(batch, q_nope, q_pe, words, sinks):
    """f32 softmax with the sink over the keys each row may see: positions
    up to its own whose group bit is set (bit `p % 128 // 4` of word
    `p // 128`)."""
    nope = _fp8_values(batch.whole[0])
    rope = _fp8_values(batch.whole[1][..., :64])
    q_nope = np.asarray(q_nope, np.float32)
    q_pe = np.asarray(q_pe, np.float32)
    words = np.asarray(words)[:, 0].view(np.uint32)
    out = np.zeros(q_nope.shape, np.float32)
    for i, (kv, q) in enumerate(REQUESTS):
        for j in range(q):
            t, pos = batch.starts[i] + j, kv - q + j
            keys = np.arange(pos + 1)
            bits = words[t, keys // 128] >> (keys % 128 // 4).astype(np.uint32)
            keys = keys[(bits & 1) == 1]
            if not len(keys):
                continue
            blocks = batch.tables[i, keys // BLOCK]
            k_nope = nope[blocks, keys % BLOCK]
            k_pe = rope[blocks, keys % BLOCK]
            scores = (q_nope[t] @ k_nope.T + q_pe[t] @ k_pe.T) * SCALE
            top = np.maximum(scores.max(axis=1), sinks)
            p = np.exp(scores - top[:, None])
            denom = p.sum(axis=1) + np.exp(sinks - top)
            out[t] = p @ k_nope / denom[:, None]
    return out


def _paged_bits(rng, batch):
    """Each request's rows select groups in two of four pieces the request
    chose, so most of a rank's pages go unread by every row of a block."""
    bits = np.zeros((NUM_TOKENS, 1, WORDS, 32), bool)
    for i, (kv, q) in enumerate(REQUESTS):
        chosen = rng.choice(_cdiv(kv, PIECE), min(4, _cdiv(kv, PIECE)), replace=False)
        for t in range(batch.starts[i], batch.starts[i + 1]):
            for w in rng.choice(chosen, min(2, len(chosen)), replace=False):
                bits[t, 0, w] = rng.random(32) < 0.3
    return bits


def _cdiv(a, b):
    return -(-a // b)


@pytest.mark.parametrize(
    "pattern, options",
    [
        ("scattered", {}),
        ("scattered", {"skip_pages": True, "skip_min_context": 0}),
        ("paged", {"skip_pages": True, "skip_min_context": 0}),
        # Two blocks of four listed pages for the longer requests.
        ("paged", {"skip_pages": True, "skip_min_context": 0, "bkv": 512}),
        # No prefill reaches the threshold: every page is read.
        ("paged", {"skip_pages": True}),
    ],
)
def test_sharded_caches_and_attention_match_the_whole_caches(pattern, options):
    _check_against_whole_caches(pattern, options)


def _check_against_whole_caches(pattern, options):
    batch = _Batch(0)
    rng = batch.rng
    q_nope = jnp.asarray(rng.standard_normal((NUM_TOKENS, HEADS, 512)), jnp.bfloat16)
    q_pe = jnp.asarray(rng.standard_normal((NUM_TOKENS, HEADS, 64)), jnp.bfloat16)
    if pattern == "scattered":
        # Few groups a row, so one key more or less moves the output past the
        # tolerance; the short requests' rows see no key on most ranks.
        bits = rng.random((NUM_TOKENS, 1, WORDS, 32)) < 0.01
    else:
        bits = _paged_bits(rng, batch)
    words = (bits * (1 << np.arange(32, dtype=np.uint64))).sum(-1)
    words = jnp.asarray(words.astype(np.uint32).view(np.int32))
    sinks = rng.standard_normal(HEADS).astype(np.float32)

    outs, lses, caches = _attend_sharded(batch, q_nope, q_pe, words, **options)
    batch.store_step()
    # `write_kv` writes whole 4-token RoPE rows, so it may also write the
    # slots past a request's last position, which no query sees.
    for rank, (nope, rope) in enumerate(caches):
        want_nope, want_rope = batch.local[rank]
        held = batch.held[rank]
        np.testing.assert_array_equal(nope.reshape(want_nope.shape), want_nope)
        np.testing.assert_array_equal(
            rope.reshape(want_rope.shape)[held], want_rope[held]
        )

    rows = batch.total
    want = _reference(batch, q_nope, q_pe, words, sinks)
    got = _merge(outs, lses, sinks)
    # Within 1% of each row's largest value (bf16 outputs and weighed terms);
    # a row of 4 to 40 keys moves by about a key's share, far past that.
    scale = np.abs(want[:rows]).max(axis=(1, 2), keepdims=True)
    err = np.abs(got[:rows] - want[:rows])
    assert (err <= 0.01 * scale + 4e-3).all(), err.max()
    assert not got[rows:].any()
    # A rank whose keys a row can't see gives it no output and no weight.
    unseen = lses == mla.LSE_NONE
    assert unseen[:, rows:].all() and unseen[:, :rows].any()
    assert not outs[unseen].any()


def test_local_kv_lens_count_each_ranks_positions():
    lens = np.arange(0, 3 * BLOCK + 5)
    counts = [
        np.asarray(mla.local_kv_lens(jnp.asarray(lens), jnp.int32(r), SHARDS, PIECE))
        for r in range(SHARDS)
    ]
    for r, count in enumerate(counts):
        want = [(np.arange(n) // PIECE % SHARDS == r).sum() for n in lens]
        np.testing.assert_array_equal(count, want)
    np.testing.assert_array_equal(sum(counts), lens)


def test_page_lists_hold_each_query_blocks_live_pages():
    rng = np.random.default_rng(3)
    # Request rows 0..2 (none), 2..13, 13..13 (empty), 13..40; rows 40.. idle.
    cu_q = np.array([0, 2, 13, 13, 40, 40], np.int32)
    first, end, bq, width = 1, 4, 8, 128
    words = rng.integers(-(2**31), 2**31, (48, 1, width), dtype=np.int64)
    words = np.where(rng.random(words.shape) < 0.05, words, 0).astype(np.int32)
    lists, counts = mla.page_lists(
        jnp.asarray(words), jnp.asarray(cu_q), first, end, bq
    )
    lists = np.asarray(lists).view(np.uint8).reshape(-1, width)
    counts = np.asarray(counts)
    g = 0
    for s in range(first, end):
        for r0 in range(cu_q[s], cu_q[s + 1], bq):
            live = np.flatnonzero(words[r0 : min(r0 + bq, cu_q[s + 1]), 0].any(axis=0))
            assert counts[g] == len(live), (s, r0)
            np.testing.assert_array_equal(lists[g, : len(live)], live)
            g += 1
    assert not counts[g:].any()


def _compact(bq, bkv, stage_pages=512):
    sc_info = get_sparse_core_info()
    if sc_info is None:
        pytest.skip("needs SparseCores")
    return functools.partial(
        dsa_compact_sc.compact_prefill_blocks,
        shards=SHARDS,
        bq=bq,
        bkv=bkv,
        stage_pages=stage_pages,
        sc_info=sc_info,
    )


@pytest.mark.parametrize("pattern", ["scattered", "paged"])
@pytest.mark.parametrize("bq, bkv", [(16, 512), (32, 256), (16, 1024)])
def test_compacted_prefill_blocks_match_the_whole_caches(pattern, bq, bkv):
    options = dict(
        skip_pages=True,
        skip_min_context=0,
        compact_prefill=_compact(bq, bkv),
        compact_bq=bq,
        compact_bkv=bkv,
    )
    _check_against_whole_caches(pattern, options)


def test_too_many_compact_pages_fall_back_to_the_pages():
    # One compact page can't hold a step's blocks: the pages are read.
    options = dict(
        skip_pages=True,
        skip_min_context=0,
        compact_prefill=_compact(16, 512, stage_pages=1),
        compact_bq=16,
        compact_bkv=512,
    )
    _check_against_whole_caches("paged", options)


@pytest.mark.parametrize("pattern", ["scattered", "paged"])
@pytest.mark.parametrize(
    "skip_min_context, window_pages",
    [
        # A long prefill: the windows' copies run first, in their own pages.
        (0, 64),
        # No prefill reaches the threshold: the windows alone are compacted.
        (8192, 64),
        # One compact page can't hold the windows: they read the pages.
        (0, 1),
        (8192, 1),
    ],
)
def test_compacted_windows_match_the_whole_caches(
    pattern, skip_min_context, window_pages
):
    options = dict(
        skip_pages=True,
        skip_min_context=skip_min_context,
        compact_prefill=_compact(16, 512),
        compact_bq=16,
        compact_bkv=512,
        compact_windows=_compact(16, 512, stage_pages=window_pages),
        compact_windows_min_context=0,
    )
    _check_against_whole_caches(pattern, options)


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_block_plan_counts_each_blocks_union(rank):
    batch = _Batch(1)
    rng = batch.rng
    bits = _paged_bits(rng, batch)
    words = (bits * (1 << np.arange(32, dtype=np.uint64))).sum(-1)
    words = jnp.asarray(words.astype(np.uint32).view(np.int32))
    local = mla.shard_words(words, jnp.int32(rank), SHARDS)
    bq, bkv, page = 16, 512, PIECE
    plan = jax.jit(
        dsa_compact_sc._block_plan,
        static_argnames=("shards", "bq", "bkv", "page", "stage_pages"),
    )(
        local,
        batch.meta[0],
        batch.meta[2],
        jnp.int32(VERIFY_END),
        jnp.int32(len(REQUESTS)),
        jnp.int32(rank),
        shards=SHARDS,
        bq=bq,
        bkv=bkv,
        page=page,
        stage_pages=4096,
    )
    size = dsa_compact_sc.block_meta_size(bq)
    meta = np.asarray(plan.meta).reshape(-1, size)
    seq_c = np.asarray(plan.seq_lens)
    cu = np.asarray(plan.query_start_loc)
    b = 0
    for i in range(VERIFY_END, len(REQUESTS)):
        kv, q = REQUESTS[i]
        for start in range(0, q, bq):
            rows = min(bq, q - start)
            t0 = batch.starts[i] + start
            p0, p_last = kv - q + start, kv - q + start + rows - 1
            g0, g_last = p0 // 4, p_last // 4
            groups = np.flatnonzero(bits[t0 : t0 + rows, 0].any(axis=0).reshape(-1))
            ctx = [g for g in groups if g < g0 and g // 32 % SHARDS == rank]
            own = [
                g // 32 // SHARDS * 32 + g % 32 if g // 32 % SHARDS == rank else -1
                for g in range(g0, g_last + 1)
            ]
            n = len(ctx) + len(own)
            assert meta[b, 0] == t0 and meta[b, 6] == rows, (b, meta[b])
            assert meta[b, 2] == len(ctx) and meta[b, 4] == n, (b, meta[b], len(ctx))
            assert list(meta[b, 8 : 8 + len(own)]) == own
            assert seq_c[b] == 4 * (n - 1) + p_last % 4 + 1
            assert cu[b] == t0
            b += 1
    assert int(plan.count) == b and bool(plan.use)
    assert not seq_c[b:].any()
