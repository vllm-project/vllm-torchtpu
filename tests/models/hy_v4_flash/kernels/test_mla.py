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
"""TPU tests of the Hy4-Flash masked MLA kernel.

The TensorCore cache writer fills the caches; the reference is float32 numpy
over the same FP8 values: `hy4_flash_mla` must match a dense softmax (with
the sink in the denominator) over the keys each token may see.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.utils.cost_estimates import kernel_cost_estimates
from vllm_torchtpu.kernels.mla import tensorcore_kv_write
from vllm_torchtpu.models.hy_v4_flash.kernels import mla

pytestmark = pytest.mark.tpu_test

PAGE = 256
PAGES_PER_SEQ = 8
PAGES = 48
SLOTS = 8
# (kv_len, q_len): two decodes, then prefill chunks (one starts mid-page and
# mid-rope-tile, one is a whole first chunk).
REQUESTS = [(700, 1), (1801, 1), (1500, 300), (1290, 515), (5, 5)]
# Two decodes, two verify windows of 1 + 5 tokens (one across the page at
# 1024, one the first tokens of its request), then a prefill chunk.
VERIFY_REQUESTS = [(700, 1), (1801, 1), (1027, 6), (6, 6), (1500, 300)]
NUM_TOKENS = 1152
SCALE = 256**-0.5


def _fp8_bytes(x):
    x8 = jnp.asarray(x, jnp.float32).astype(jnp.float8_e4m3fn)
    return np.asarray(jax.lax.bitcast_convert_type(x8, jnp.uint8))


def _fp8_values(u8):
    x8 = jax.lax.bitcast_convert_type(jnp.asarray(u8), jnp.float8_e4m3fn)
    return np.asarray(x8.astype(jnp.float32))


class _Batch:
    def __init__(self, seed, requests=REQUESTS, verify_end=None):
        """`requests` with two decodes first; with `verify_end`, the requests
        from there to `verify_end` are verify windows."""
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.requests = requests
        self.seq_lens = np.zeros(SLOTS, np.int32)
        self.starts = np.zeros(SLOTS + 1, np.int32)
        for i, (kv, q) in enumerate(requests):
            self.seq_lens[i] = kv
            self.starts[i + 1] = self.starts[i] + q
        self.starts[len(requests) + 1 :] = self.starts[len(requests)]
        self.total = int(self.starts[len(requests)])
        perm = rng.permutation(PAGES - 1)
        self.tables = np.zeros((SLOTS, PAGES_PER_SEQ), np.int32)
        for i in range(len(requests)):
            self.tables[i] = perm[i * PAGES_PER_SEQ : (i + 1) * PAGES_PER_SEQ]
        self.meta = [
            jnp.asarray(self.seq_lens),
            jnp.asarray(self.tables.reshape(-1)),
            jnp.asarray(self.starts),
            jnp.asarray([2, verify_end or len(requests), len(requests)], jnp.int32),
        ]
        # Latents of every position; earlier positions are already cached.
        self.latent = [
            (rng.standard_normal((kv, 512)) * 2).astype(np.float32)
            for kv, _ in requests
        ]
        self.pe = [
            rng.standard_normal((kv, 64)).astype(np.float32) for kv, _ in requests
        ]
        self.nope = rng.integers(0, 256, (PAGES, PAGE, 512)).astype(np.uint8)
        self.rope = rng.integers(0, 256, (PAGES, PAGE, 128)).astype(np.uint8)
        for i, (kv, q) in enumerate(requests):
            for pos in range(kv - q):
                self._store(i, pos, self.latent[i][pos], self.pe[i][pos])
        self.kv_c = np.zeros((NUM_TOKENS, 512), np.float32)
        self.k_pe = np.zeros((NUM_TOKENS, 64), np.float32)
        for i, (kv, q) in enumerate(requests):
            self.kv_c[self.starts[i] : self.starts[i + 1]] = self.latent[i][kv - q :]
            self.k_pe[self.starts[i] : self.starts[i + 1]] = self.pe[i][kv - q :]

    def slot(self, i, pos):
        return self.tables[i, pos // PAGE], pos % PAGE

    def _store(self, i, pos, latent, pe):
        page, slot = self.slot(i, pos)
        self.nope[page, slot] = _fp8_bytes(latent)
        self.rope[page, slot, :64] = _fp8_bytes(pe)
        self.rope[page, slot, 64:] = 0

    def caches(self):
        return (
            jnp.asarray(self.nope.reshape(PAGES, PAGE, 4, 128)),
            jnp.asarray(self.rope.reshape(PAGES, PAGE // 4, 4, 128)),
        )


def _write(batch):
    kv_c = jnp.asarray(batch.kv_c, jnp.bfloat16)
    k_pe = jnp.asarray(batch.k_pe, jnp.bfloat16)
    write = jax.jit(tensorcore_kv_write.write_kv, donate_argnums=(0, 1))
    nope, rope = write(*batch.caches(), kv_c, k_pe, *batch.meta)
    # The expected caches: this step's (bf16-rounded) latents stored.
    kv_c, k_pe = np.asarray(kv_c, np.float32), np.asarray(k_pe, np.float32)
    for i, (kv, q) in enumerate(batch.requests):
        for j, pos in enumerate(range(kv - q, kv)):
            t = batch.starts[i] + j
            batch._store(i, pos, kv_c[t], k_pe[t])
    return nope, rope


def _sink_stack(sinks, rng, col=3, layers=5):
    """`sinks` `[H]` as column `col` of a stack of `layers` layers' sinks,
    and its column index."""
    stack = rng.standard_normal((len(sinks), layers)).astype(np.float32)
    stack[:, col] = sinks
    return jnp.asarray(stack), jnp.asarray([col], jnp.int32)


def _reference(batch, q_nope, q_pe, sinks, visible, k_scale=1.0):
    out = np.zeros(q_nope.shape, np.float32)
    for i, (kv, q) in enumerate(batch.requests):
        keys = np.arange(kv)
        pages, slots = batch.tables[i, keys // PAGE], keys % PAGE
        k_nope = _fp8_values(batch.nope[pages, slots]) * k_scale
        k_pe = _fp8_values(batch.rope[pages, slots, :64]) * k_scale
        for j in range(q):
            t, pos = batch.starts[i] + j, kv - q + j
            m = (keys <= pos) & visible(t, pos, keys)
            s = (q_nope[t] @ k_nope[m].T + q_pe[t] @ k_pe[m].T) * SCALE
            top = s.max(1, keepdims=True)
            e = np.exp(s - top)
            denom = e.sum(1, keepdims=True) + np.exp(sinks[:, None] - top)
            out[t] = (e @ k_nope[m]) / denom
    return out


# The decode call's window items span the window in 256 or 128-token DMA
# chunks (three or five per item); DSA items are page-sized. A window's
# prefill blocks read one item in 64 or 32-token pieces, or aligned blocks.
CONFIGS = [
    {},
    {"window_chunk": 128, "decode_bufs": 4, "k_scale": 0.5, "prefill_chunk": 32},
    {"prefill_chunk": None},
]


@pytest.mark.parametrize("config", CONFIGS, ids=["default", "chunk128", "blocks"])
@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_matches_reference(dsa, config):
    _check_reference(_Batch(1), dsa, config)


# The verify call as `_kernel` (None), and as `_verify_kernel` with one, three
# and seven KV blocks in flight (more than the windows have).
@pytest.mark.parametrize("chunk", [None, 32, 64], ids=["blocks", "c32", "c64"])
@pytest.mark.parametrize("depth", [None, 2, 4, 8])
@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_runs_verify_windows_in_small_query_blocks(dsa, depth, chunk):
    if chunk is not None and (dsa or depth is None):
        pytest.skip("only the two-stage kernel's sliding windows take chunks")
    _check_reference(
        _Batch(3, VERIFY_REQUESTS, verify_end=4),
        dsa,
        {"verify_bq": 8, "verify_depth": depth, "verify_chunk": chunk},
    )


def test_mla_verify_chunks_past_the_page_table_are_masked():
    # A window ending 3 tokens before the table's last position: its chunks
    # run 61 tokens past the request's last page.
    requests = [(700, 1), (1801, 1), (PAGES_PER_SEQ * PAGE - 3, 6), (6, 6)]
    _check_reference(
        _Batch(5, requests, verify_end=4),
        False,
        {"verify_bq": 8, "verify_depth": 4, "verify_chunk": 64},
    )


@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_verify_pipeline_matches_the_one_stage_kernel_bit_for_bit(dsa):
    """The two-stage verify kernel runs each block's operations in the same
    order as `_kernel`, so its output is the same to the bit."""
    batch = _Batch(4, VERIFY_REQUESTS, verify_end=4)
    nope, rope = _write(batch)
    heads = 4 if dsa else 8
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    words = None
    if dsa:
        bits = rng.integers(0, 2**32, (NUM_TOKENS, 1, 128), dtype=np.uint64)
        words = jnp.asarray(bits.astype(np.uint32).view(np.int32))
    sinks = _sink_stack(rng.standard_normal(heads).astype(np.float32), rng)

    def run(depth):
        return jax.jit(
            lambda *a: mla.hy4_flash_mla(
                *a,
                window=None if dsa else 512,
                sm_scale=SCALE,
                decode_bkv=PAGE,
                prefill_bkv=PAGE,
                verify_bq=8,
                verify_depth=depth,
                verify_chunk=None,
            )
        )(q_nope, q_pe, nope, rope, *batch.meta, *sinks, words)

    one_stage, two_stage = run(None), run(4)
    np.testing.assert_array_equal(
        np.asarray(one_stage.view(jnp.uint16)), np.asarray(two_stage.view(jnp.uint16))
    )


@pytest.mark.parametrize("verify", [False, True], ids=["plain", "verify"])
@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_fused_call_matches_the_separate_calls_bit_for_bit(dsa, verify):
    """One call runs each of the separate calls' kernels on its requests."""
    batch = _Batch(5, VERIFY_REQUESTS, verify_end=4) if verify else _Batch(5, REQUESTS)
    nope, rope = _write(batch)
    heads = 4 if dsa else 8
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    words = None
    if dsa:
        bits = rng.integers(0, 2**32, (NUM_TOKENS, 1, 128), dtype=np.uint64)
        words = jnp.asarray(bits.astype(np.uint32).view(np.int32))
    sinks = _sink_stack(rng.standard_normal(heads).astype(np.float32), rng)

    def run(fused):
        return jax.jit(
            lambda *a: mla.hy4_flash_mla(
                *a,
                window=None if dsa else 512,
                sm_scale=SCALE,
                decode_bkv=PAGE,
                prefill_bkv=PAGE,
                verify_bq=8 if verify else None,
                fused=fused,
            )
        )(q_nope, q_pe, nope, rope, *batch.meta, *sinks, words)

    separate, fused = run(False), run(True)
    np.testing.assert_array_equal(
        np.asarray(separate.view(jnp.uint16)), np.asarray(fused.view(jnp.uint16))
    )


@pytest.mark.parametrize("verify", [False, True], ids=["plain", "verify"])
@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_fused_call_writes_the_caches_as_write_kv(dsa, verify):
    """The fused call's cache write is `write_kv`'s kernel, before the
    attention, so the caches and the output are the same to the bit."""
    batch = _Batch(6, VERIFY_REQUESTS, verify_end=4) if verify else _Batch(6, REQUESTS)
    heads = 4 if dsa else 8
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    words = None
    if dsa:
        bits = rng.integers(0, 2**32, (NUM_TOKENS, 1, 128), dtype=np.uint64)
        words = jnp.asarray(bits.astype(np.uint32).view(np.int32))
    sinks = _sink_stack(rng.standard_normal(heads).astype(np.float32), rng)
    kv_c = jnp.asarray(batch.kv_c, jnp.bfloat16)
    k_pe = jnp.asarray(batch.k_pe, jnp.bfloat16)
    options = dict(
        window=None if dsa else 512,
        sm_scale=SCALE,
        decode_bkv=PAGE,
        prefill_bkv=PAGE,
        verify_bq=8 if verify else None,
    )

    def separate(*caches):
        written = tensorcore_kv_write.write_kv(*caches, kv_c, k_pe, *batch.meta)
        out = mla.hy4_flash_mla(
            q_nope, q_pe, *written, *batch.meta, *sinks, words, **options
        )
        return out, *written

    def fused(*caches):
        latents = (kv_c, k_pe)
        return mla.hy4_flash_mla(
            q_nope, q_pe, *caches, *batch.meta, *sinks, words, write=latents, **options
        )

    want = jax.jit(separate)(*batch.caches())
    got = jax.jit(fused)(*batch.caches())
    for g, w in zip(got, want):
        np.testing.assert_array_equal(
            np.asarray(g.view(jnp.uint8)), np.asarray(w.view(jnp.uint8))
        )


def _check_reference(batch, dsa, config):
    nope, rope = _write(batch)
    heads = 4 if dsa else 8
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    sinks = rng.standard_normal(heads).astype(np.float32)
    words = None
    window = 512
    if dsa:
        # Random groups before each token's own, plus its own (the tail).
        groups = {}
        bits = np.zeros((NUM_TOKENS, 1, 128), np.uint32)
        for i, (kv, q) in enumerate(batch.requests):
            for j in range(q):
                t, pos = batch.starts[i] + j, kv - q + j
                g = np.arange(pos // 4)
                chosen = set(g[rng.random(len(g)) < 0.3].tolist()) | {pos // 4}
                for c in chosen:
                    bits[t, 0, c // 32] |= np.uint32(1 << (c % 32))
                groups[t] = np.asarray(sorted(chosen))
        words = jnp.asarray(bits.view(np.int32))

        def visible(t, pos, keys):
            return np.isin(keys // 4, groups[t])

    else:

        def visible(t, pos, keys):
            return keys > pos - window

    got = jax.jit(
        lambda *a: mla.hy4_flash_mla(
            *a,
            window=None if dsa else window,
            sm_scale=SCALE,
            decode_bkv=PAGE,
            prefill_bkv=PAGE,
            **config,
        )
    )(q_nope, q_pe, nope, rope, *batch.meta, *_sink_stack(sinks, rng), words)
    got = np.asarray(got, np.float32)
    want = _reference(
        batch,
        np.asarray(q_nope, np.float32),
        np.asarray(q_pe, np.float32),
        sinks,
        visible,
        config.get("k_scale", 1.0),
    )
    total = batch.total
    rel = np.linalg.norm(got[:total] - want[:total]) / np.linalg.norm(want[:total])
    assert rel < 1e-2, rel
    np.testing.assert_allclose(got[:total], want[:total], atol=0.05, rtol=0)
    assert (got[total:] == 0).all()


def test_mla_takes_q_pe_in_128_lanes_without_a_pad():
    # The attention prologue writes q_pe in the kernel's 128 lanes, zeros past
    # the 64 RoPE dims: the call then pads nothing and gives the same output.
    batch = _Batch(1)
    nope, rope = _write(batch)
    heads = 8
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    sinks = _sink_stack(rng.standard_normal(heads).astype(np.float32), rng)
    call = jax.jit(
        lambda *a: mla.hy4_flash_mla(
            *a, window=512, sm_scale=SCALE, decode_bkv=PAGE, prefill_bkv=PAGE
        )
    )

    def args(q):
        return (q_nope, q, nope, rope, *batch.meta, *sinks, None)

    padded = jnp.pad(q_pe, ((0, 0), (0, 0), (0, 64)))
    got = call(*args(padded))

    np.testing.assert_array_equal(
        np.asarray(got, np.float32), np.asarray(call(*args(q_pe)), np.float32)
    )
    assert "stablehlo.pad" in call.lower(*args(q_pe)).as_text()
    assert "stablehlo.pad" not in call.lower(*args(padded)).as_text()


def test_mla_zeroes_the_rows_past_the_scheduled_tokens():
    # The output buffer is not zero-filled first: XLA reuses the donated NaN
    # buffer for it, so rows past the scheduled tokens must be written.
    batch = _Batch(2)
    nope, rope = _write(batch)
    heads = 4
    rng = batch.rng
    q_nope = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 512)) * 0.05, jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.standard_normal((NUM_TOKENS, heads, 64)) * 0.05, jnp.bfloat16
    )
    sinks = _sink_stack(rng.standard_normal(heads).astype(np.float32), rng)

    @functools.partial(jax.jit, donate_argnums=0)
    def call(stale, *a):
        del stale
        return mla.hy4_flash_mla(
            *a, window=512, sm_scale=SCALE, decode_bkv=PAGE, prefill_bkv=PAGE
        )

    stale = jnp.full((NUM_TOKENS, heads, 512), jnp.nan, jnp.bfloat16)
    got = call(stale, q_nope, q_pe, nope, rope, *batch.meta, *sinks, None)

    got = np.asarray(got, np.float32)
    assert np.isfinite(got[: batch.total]).all()
    assert (got[batch.total :] == 0).all()


@pytest.mark.parametrize("dsa", [False, True], ids=["window", "dsa"])
def test_mla_estimates_bound_each_calls_queries_and_reads(dsa):
    heads = 4 if dsa else 8
    rng = np.random.default_rng(0)
    q_nope = jnp.zeros((NUM_TOKENS, heads, 512), jnp.bfloat16)
    q_pe = jnp.zeros((NUM_TOKENS, heads, 64), jnp.bfloat16)
    nope = jnp.zeros((PAGES, PAGE, 4, 128), jnp.uint8)
    rope = jnp.zeros((PAGES, PAGE // 4, 4, 128), jnp.uint8)
    words = jnp.zeros((NUM_TOKENS, 1, 128), jnp.int32) if dsa else None

    def estimates(fused):
        return kernel_cost_estimates(
            lambda *a: mla.hy4_flash_mla(
                *a,
                window=None if dsa else 512,
                sm_scale=SCALE,
                decode_bkv=PAGE,
                prefill_bkv=PAGE,
                fused=fused,
            ),
            q_nope,
            q_pe,
            nope,
            rope,
            *_Batch(1).meta,
            *_sink_stack(np.zeros(heads, np.float32), rng),
            words,
        )

    got = estimates(False)
    (decode,) = (v for k, v in got.items() if k.startswith("hy4_flash_mla_decode"))
    (prefill,) = (v for k, v in got.items() if k.startswith("hy4_flash_mla-"))
    # The fused call estimates the separate calls' sum.
    (fused,) = estimates(True).values()
    for key in ("flops", "transcendentals", "bytes_accessed"):
        assert fused[key] == decode[key] + prefill[key]
    # A decode query per request slot; the other tokens in blocks of 128.
    decodes, prefills, blocks = (
        SLOTS,
        NUM_TOKENS - SLOTS,
        -(-(NUM_TOKENS - SLOTS) // 128),
    )
    # The whole context of a request's pages (DSA); the decode's window of
    # three 256-token chunks, the prefill block's window and its own tokens.
    context = PAGES_PER_SEQ * PAGE
    decode_span, prefill_span = (context, context) if dsa else (768, 512 + 128)
    row = 2 * heads * (512 + 128 + 512) + (128 * 4 if dsa else 0)
    for est, queries, span, reads in (
        (decode, decodes, decode_span, decodes * decode_span),
        (prefill, prefills, prefill_span, blocks * prefill_span),
    ):
        assert est["flops"] == 2 * queries * span * heads * (2 * 512 + 64)
        assert est["transcendentals"] == queries * span * heads
        assert est["bytes_accessed"] == reads * (512 + 128) + queries * row


def test_mla_verify_estimate_bounds_its_queries_by_the_window():
    heads = 4
    rng = np.random.default_rng(0)
    q_nope = jnp.zeros((NUM_TOKENS, heads, 512), jnp.bfloat16)
    q_pe = jnp.zeros((NUM_TOKENS, heads, 64), jnp.bfloat16)
    nope = jnp.zeros((PAGES, PAGE, 4, 128), jnp.uint8)
    rope = jnp.zeros((PAGES, PAGE // 4, 4, 128), jnp.uint8)
    words = jnp.zeros((NUM_TOKENS, 1, 128), jnp.int32)
    got = kernel_cost_estimates(
        lambda *a: mla.hy4_flash_mla(
            *a,
            window=None,
            sm_scale=SCALE,
            decode_bkv=PAGE,
            prefill_bkv=PAGE,
            verify_bq=8,
            fused=False,
        ),
        q_nope,
        q_pe,
        nope,
        rope,
        *_Batch(3, VERIFY_REQUESTS, verify_end=4).meta,
        *_sink_stack(np.zeros(heads, np.float32), rng),
        words,
    )
    (verify,) = (v for k, v in got.items() if k.startswith("hy4_flash_mla-dsa-bq8-"))
    (prefill,) = (v for k, v in got.items() if k.startswith("hy4_flash_mla-dsa-bq128-"))
    # A block of 8 queries per request slot, each reading the whole context.
    context = PAGES_PER_SEQ * PAGE
    assert verify["flops"] == 2 * SLOTS * 8 * context * heads * (2 * 512 + 64)
    assert prefill["flops"] == (
        2 * (NUM_TOKENS - SLOTS) * context * heads * (2 * 512 + 64)
    )
