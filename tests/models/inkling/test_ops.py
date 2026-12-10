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
"""Inkling ops against the float64 oracles in reference.py (CPU)."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tests.models.inkling import reference
from tests.models.inkling.attention_reference import segment_loop_attention
from vllm_torchtpu.models.inkling.kernels import short_conv as conv_kernel
from vllm_torchtpu.models.inkling.kernels.rel_bias import relative_bias
from vllm_torchtpu.models.inkling.ops import attention, ragged, sconv

_HEAD_DIM = 128
_D_REL = 4
_KERNEL = 4
# bf16 inputs and bf16 attention probabilities (as in HF) against float64.
_ATTN_TOL = dict(atol=2e-2, rtol=2e-2)
_CONV_TOL = dict(atol=1e-2, rtol=1e-2)


@dataclass(frozen=True)
class Req:
    context: int
    query: int

    @property
    def seq_len(self) -> int:
        return self.context + self.query


def _metadata(
    reqs: list[Req], max_num_seqs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(query_start_loc, seq_lens, request_distribution)`` as the runner pads
    them: the padded request tail repeats the token total and has length 0."""
    starts = np.cumsum([0] + [r.query for r in reqs])
    qsl = np.full(max_num_seqs + 1, starts[-1], np.int32)
    qsl[: len(starts)] = starts
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[: len(reqs)] = [r.seq_len for r in reqs]
    return qsl, seq_lens, np.array([0, 0, len(reqs)], np.int32)


def _bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0):
    return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)


def _f64(x: jax.Array) -> np.ndarray:
    return np.asarray(x.astype(jnp.float32), np.float64)


@dataclass
class _AttentionCase:
    reqs: list[Req]
    num_q_heads: int
    num_kv_heads: int
    page_size: int
    window: int | None
    rel_extent: int
    num_tokens: int
    max_num_seqs: int = 8
    log_scaling: tuple[float, float] | None = None


def _run_attention(case: _AttentionCase, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    bs, kv_heads, heads = case.page_size, case.num_kv_heads, case.num_q_heads
    pages_needed = [math.ceil(r.seq_len / bs) for r in case.reqs]
    pages_per_seq = max(pages_needed) + 1
    num_pages = sum(pages_needed) + 2  # page 0 is the null block
    rows = 2 * kv_heads + (2 * kv_heads) % 2
    cache = _bf16(rng, (num_pages, bs, rows // 2, 2, _HEAD_DIM))
    owned = rng.permutation(np.arange(1, num_pages))
    tables = np.zeros((case.max_num_seqs, pages_per_seq), np.int32)
    used = 0
    for i, (req, n) in enumerate(zip(case.reqs, pages_needed, strict=True)):
        tables[i, :n] = owned[used : used + n]
        used += n
        if case.window is not None:
            # vLLM's sliding-window manager frees pages left of the window.
            first_live = max(req.context - case.window + 1, 0) // bs
            tables[i, :first_live] = 0
    qsl, seq_lens, dist = _metadata(case.reqs, case.max_num_seqs)

    t = case.num_tokens
    q = _bf16(rng, (t, heads, _HEAD_DIM), 0.6)
    k = _bf16(rng, (t, kv_heads, _HEAD_DIM), 0.6)
    v = _bf16(rng, (t, kv_heads, _HEAD_DIM))
    rel_states = _bf16(rng, (t, heads, _D_REL), 2)
    rel_proj = _bf16(rng, (_D_REL, case.rel_extent))
    # q and k are RMS-normalized per head in the model, hence 1/d.
    q = q * 8
    k = k * 8
    scale = 1.0 / _HEAD_DIM

    fn = jax.jit(
        functools.partial(
            attention.rel_paged_attention,
            sm_scale=scale,
            sliding_window=case.window,
            log_scaling=case.log_scaling,
            interpret=True,
        )
    )
    out, new_cache = fn(
        q, k, v, rel_states, rel_proj, cache,
        jnp.asarray(tables.reshape(-1)), jnp.asarray(seq_lens), jnp.asarray(qsl),
        jnp.asarray(dist),
    )  # fmt: skip

    cache_np = np.asarray(cache).copy()
    for i, req in enumerate(case.reqs):
        tok = slice(qsl[i], qsl[i + 1])
        positions = np.arange(req.context, req.seq_len)
        pages = tables[i, positions // bs]
        flat = cache_np[pages, positions % bs].reshape(req.query, -1, _HEAD_DIM)
        flat[:, 0 : 2 * kv_heads : 2] = np.asarray(k[tok])
        flat[:, 1 : 2 * kv_heads : 2] = np.asarray(v[tok])
        cache_np[pages, positions % bs] = flat.reshape(req.query, *cache_np.shape[2:])
        # Keys of every position, read from the expected cache.
        all_pos = np.arange(req.seq_len)
        kv = cache_np[tables[i, all_pos // bs], all_pos % bs].reshape(
            req.seq_len, -1, _HEAD_DIM
        )
        expected = reference.attention(
            _f64(q[tok]),
            np.asarray(kv[:, 0 : 2 * kv_heads : 2], np.float64),
            np.asarray(kv[:, 1 : 2 * kv_heads : 2], np.float64),
            _f64(rel_states[tok]),
            _f64(rel_proj),
            positions,
            scale=scale,
            window=case.window,
            log_scaling=case.log_scaling,
        )
        np.testing.assert_allclose(_f64(out[tok]), expected, **_ATTN_TOL)
    total = qsl[-1]
    assert not np.any(_f64(out[total:])), "padded tokens must return zeros"
    np.testing.assert_array_equal(
        np.asarray(new_cache).view(np.uint16), cache_np.view(np.uint16)
    )


_MIXED = [
    Req(100, 1),  # decode
    Req(31, 1),  # decode: key 0 at distance 31 = window - 1
    Req(32, 1),  # decode: key 0 at distance 32 = window, outside
    Req(40, 37),  # chunked-prefill continuation
    Req(0, 45),  # new prefill
]


@pytest.mark.parametrize("window", [32, None], ids=["sliding", "global"])
@pytest.mark.parametrize("kv_heads,heads", [(2, 6), (1, 3)])
def test_attention_mixed_batch(window: int | None, kv_heads: int, heads: int) -> None:
    """Decode, continuation and new prefill in one step; rel_extent < window
    covers zero bias inside the window and global context > window."""
    _run_attention(
        _AttentionCase(
            _MIXED, heads, kv_heads, page_size=16, window=window, rel_extent=24,
            num_tokens=96,
        )
    )  # fmt: skip


@pytest.mark.parametrize(
    "window,rel_extent,log_scaling",
    [(512, 512, None), (None, 1024, (128000, 0.1))],
    ids=["sliding", "global"],
)
def test_attention_model_geometry(
    window: int | None, rel_extent: int, log_scaling: tuple[float, float] | None
) -> None:
    """TP16 shard of the real model: 4 q heads, 1 KV head, 128-token pages; a
    512-token window and bias extent (sliding) or a 1024-token extent with the
    (here inert) log scaling (global); distances at both edges."""
    reqs = [Req(511, 1), Req(512, 1), Req(1023, 1), Req(1100, 130), Req(0, 60)]
    _run_attention(
        _AttentionCase(
            reqs, 4, 1, page_size=128, window=window, rel_extent=rel_extent,
            num_tokens=256, log_scaling=log_scaling,
        )
    )  # fmt: skip


@pytest.mark.parametrize("window", [32, None], ids=["sliding", "global"])
def test_attention_log_scaling(window: int | None) -> None:
    """tau > 1 past n_floor scales q and the bias of each row."""
    _run_attention(
        _AttentionCase(
            _MIXED, 6, 2, page_size=16, window=window, rel_extent=24,
            num_tokens=96, log_scaling=(20.0, 0.5),
        )
    )  # fmt: skip


def test_attention_decode_only() -> None:
    """One-token segments (chunk 1) with few requests in a small bucket."""
    reqs = [Req(5, 1), Req(64, 1), Req(17, 1)]
    _run_attention(
        _AttentionCase(reqs, 6, 2, page_size=16, window=32, rel_extent=24, num_tokens=8)
    )


def test_attention_far_key_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Global layers give the same result with one-page far key blocks (the
    two-pass softmax)."""
    monkeypatch.setattr(attention, "_FAR_BLOCK_BYTES", 1)
    _run_attention(
        _AttentionCase(
            _MIXED, 6, 2, page_size=16, window=None, rel_extent=24, num_tokens=96
        ),
        seed=1,
    )


@pytest.mark.parametrize("window", [64, None], ids=["sliding", "global"])
def test_attention_matches_segment_loop(window: int | None) -> None:
    """The vectorized path matches the segment-loop oracle on many requests."""
    rng = np.random.default_rng(3)
    page_size, pages_per_seq, max_num_seqs, num_tokens = 16, 24, 12, 512
    reqs = [Req(int(c), int(n)) for c, n in zip(
        rng.integers(0, 200, 10), [1, 1, 1, 2, 3, 40, 130, 7, 1, 90], strict=True
    )]  # fmt: skip
    num_pages = max_num_seqs * pages_per_seq + 1
    tables = rng.permutation(np.arange(1, num_pages))[: max_num_seqs * pages_per_seq]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    args = (
        _bf16(rng, (num_tokens, 4, _HEAD_DIM), 0.6),
        _bf16(rng, (num_tokens, 2, _HEAD_DIM), 0.6),
        _bf16(rng, (num_tokens, 2, _HEAD_DIM)),
        _bf16(rng, (num_tokens, 4, _D_REL), 2),
        _bf16(rng, (_D_REL, 48)),
        _bf16(rng, (num_pages, page_size, 2, 2, _HEAD_DIM)),
        jnp.asarray(tables, jnp.int32),
        jnp.asarray(seq_lens),
        jnp.asarray(qsl),
        jnp.asarray(dist),
    )
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, sliding_window=window,
                  log_scaling=(50.0, 0.3))  # fmt: skip
    out, cache = jax.jit(
        functools.partial(attention.rel_paged_attention, **kwargs, interpret=True)
    )(*args)
    ref_out, ref_cache = jax.jit(functools.partial(segment_loop_attention, **kwargs))(
        *args
    )
    np.testing.assert_array_equal(
        np.asarray(cache).view(np.uint16), np.asarray(ref_cache).view(np.uint16)
    )
    np.testing.assert_allclose(_f64(out), _f64(ref_out), atol=8e-3, rtol=8e-3)


@pytest.mark.parametrize("window", [16, None], ids=["sliding", "global"])
def test_attention_value_matmul_forms_agree(window: int | None) -> None:
    """Interpret-mode equivalence of the two value-matmul forms: one KV head
    (interleaved) and the same head twice (V sliced out, the form for several
    KV heads with grouped queries) give the same output. The TPU miscompile
    the sliced form avoids shows only in on-device runs."""
    rng = np.random.default_rng(5)
    reqs = [Req(40, 1), Req(0, 30), Req(70, 20)]
    qsl, seq_lens, dist = _metadata(reqs, 4)
    num_tokens, page_size, pages_per_seq = 64, 16, 8
    num_pages = 4 * pages_per_seq + 1
    tables = rng.permutation(np.arange(1, num_pages)).astype(np.int32)
    q = _bf16(rng, (num_tokens, 4, _HEAD_DIM))
    k = _bf16(rng, (num_tokens, 1, _HEAD_DIM))
    v = _bf16(rng, (num_tokens, 1, _HEAD_DIM))
    rel = _bf16(rng, (num_tokens, 4, _D_REL))
    proj = _bf16(rng, (_D_REL, 24))
    cache = _bf16(rng, (num_pages, page_size, 1, 2, _HEAD_DIM))
    fn = jax.jit(
        functools.partial(
            attention.rel_paged_attention, sm_scale=0.1, sliding_window=window,
            interpret=True,
        )
    )  # fmt: skip
    meta = tuple(jnp.asarray(a) for a in (tables, seq_lens, qsl, dist))
    one, _ = fn(q, k, v, rel, proj, cache, *meta)
    two, _ = fn(
        q, jnp.repeat(k, 2, 1), jnp.repeat(v, 2, 1), rel, proj,
        jnp.repeat(cache.reshape(num_pages, page_size, 1, 2 * _HEAD_DIM), 2, 2)
        .reshape(num_pages, page_size, 2, 2, _HEAD_DIM),
        *meta,
    )  # fmt: skip
    np.testing.assert_allclose(_f64(two), _f64(one), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("rows", [1, 8])
def test_relative_bias(rows: int) -> None:
    """bias[s, h, c, k] = rel[s, h, c] . proj[:, shift[s] + c - k], 0 outside."""
    rng = np.random.default_rng(0)
    rel = np.asarray(_bf16(rng, (3, 2, rows, _D_REL)).astype(jnp.float32))
    proj = np.asarray(_bf16(rng, (_D_REL, 40)).astype(jnp.float32))
    shift = np.array([0, 17, 45], np.int32)
    out = relative_bias(
        jnp.asarray(rel), jnp.asarray(proj), jnp.asarray(shift),
        num_keys=64, max_shift=45, interpret=True,
    )  # fmt: skip
    col = shift[:, None, None] + np.arange(rows)[:, None] - np.arange(64)
    ok = (col >= 0) & (col < 40)
    gathered = np.where(ok[None], proj[:, np.clip(col, 0, 39)], 0)
    expected = np.einsum("shcr,rsck->shck", rel, gathered)
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-5, rtol=1e-5)


def test_ragged_lookups() -> None:
    """Sequence ids skip zero-length sequences; lookups match indexing."""
    qsl = jnp.asarray([0, 3, 3, 5, 6, 6], jnp.int32)
    seq = ragged.token_sequence_ids(qsl, 8)
    np.testing.assert_array_equal(seq, [0, 0, 0, 2, 2, 3, 4, 4])
    table = jnp.asarray([7, 8, 9, 10, 11], jnp.int32)
    np.testing.assert_array_equal(ragged.lookup(table, seq), np.asarray(table)[seq])
    np.testing.assert_array_equal(
        ragged.rank_positions(jnp.cumsum(jnp.asarray([1, 0, 1, 1, 0])), 4),
        [0, 2, 3, 5],
    )


def test_segment_table() -> None:
    """Segments split requests at the chunk grid and at request starts."""
    seq_ids = jnp.asarray([0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3], jnp.int32)
    start, length, segment, offset = attention._segment_table(
        seq_ids, jnp.int32(11), chunk=4, num_segments=9
    )
    np.testing.assert_array_equal(start[:5], [0, 3, 4, 8, 10])
    np.testing.assert_array_equal(length, [3, 1, 4, 2, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(segment[:11], [0, 0, 0, 1, 2, 2, 2, 2, 3, 3, 4])
    np.testing.assert_array_equal(offset[:11], [0, 1, 2, 0, 0, 1, 2, 3, 0, 1, 0])


# --- short convolution -------------------------------------------------------

_CONV_REQS = [
    Req(5, 1),  # decode
    Req(2, 1),  # decode with a partly zero state
    Req(0, 1),  # new, one token
    Req(0, 2),
    Req(1, 2),
    Req(7, 3),
    Req(0, 9),
    Req(4, 6),
]


def _state_of(history: np.ndarray, channels: int) -> np.ndarray:
    """The last K-1 inputs, oldest first, zero-padded on the left."""
    rows = np.zeros((_KERNEL - 1, channels), history.dtype)
    n = min(len(history), _KERNEL - 1)
    if n:
        rows[-n:] = history[-n:]
    return rows


@pytest.mark.parametrize(
    "channels,num_tokens",
    [(16, 32), (128, 32), (128, 4096)],
    ids=["xla", "step_kernel", "tiled_kernel"],
)
def test_short_conv_mixed_batch(channels: int, num_tokens: int) -> None:
    """XLA path, the one-tile step kernel (state by DMA), and the tiled kernel
    over row blocks that requests cross."""
    rng = np.random.default_rng(0)
    chan_offset, num_slots = 8, 12
    width = chan_offset + channels + 16
    reqs, max_num_seqs = _CONV_REQS, 10
    slots = rng.permutation(num_slots)[: len(reqs)]
    state_indices = np.zeros(max_num_seqs, np.int32)  # padded rows alias slot 0
    state_indices[: len(reqs)] = slots
    state_indices[-1] = -1
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)

    pool = np.array(_bf16(rng, (num_slots, _KERNEL - 1, width)))
    expected_pool = pool.copy()
    x = np.asarray(_bf16(rng, (num_tokens, channels)))
    taps = rng.standard_normal((_KERNEL, channels)).astype(np.float32)
    expected_y = np.zeros((num_tokens, channels))
    ch = slice(chan_offset, chan_offset + channels)
    for i, req in enumerate(reqs):
        tok = slice(qsl[i], qsl[i + 1])
        history = np.asarray(_bf16(rng, (req.context, channels)))
        pool[slots[i], :, ch] = _state_of(history, channels)
        full = np.concatenate([history, x[tok]])
        expected_y[tok] = reference.short_conv(full, taps)[req.context :]
        expected_pool[slots[i], :, ch] = _state_of(full, channels)
    for i, req in enumerate(reqs):
        if req.context == 0:
            # A new request ignores the stale state left in its slot.
            pool[slots[i], :, ch] = np.asarray(_bf16(rng, (_KERNEL - 1, channels)))

    y, new_pool = jax.jit(
        functools.partial(
            sconv.ragged_short_conv, chan_offset=chan_offset, interpret=True
        )
    )(
        jnp.asarray(x), jnp.asarray(pool), jnp.asarray(taps),
        jnp.asarray(state_indices), jnp.asarray(qsl), jnp.asarray(dist),
        jnp.asarray(seq_lens),
    )  # fmt: skip
    assert y.dtype == jnp.bfloat16
    np.testing.assert_allclose(_f64(y), expected_y, **_CONV_TOL)
    assert not np.any(_f64(y[qsl[-1] :])), "padded tokens must return zeros"
    np.testing.assert_array_equal(
        np.asarray(new_pool).view(np.uint16), expected_pool.view(np.uint16)
    )


@pytest.mark.parametrize("channels", [16, 128], ids=["xla", "step_kernel"])
def test_short_conv_two_steps_equal_one(channels: int) -> None:
    """State carried across steps of 1/2/3/>3 tokens reproduces one long step."""
    rng = np.random.default_rng(1)
    num_slots = 4
    splits = [(1, 1), (2, 1), (3, 2), (5, 4)]  # (first, second) query lengths
    lengths = [a + b for a, b in splits]
    seqs = [np.asarray(_bf16(rng, (n, channels))) for n in lengths]
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
    slots = jnp.asarray([2, 0, 3, 1], jnp.int32)
    conv = jax.jit(
        functools.partial(sconv.ragged_short_conv, chan_offset=0, interpret=True)
    )

    def step(reqs: list[Req], parts: list[slice], pool: jax.Array):
        qsl, seq_lens, dist = _metadata(reqs, len(reqs))
        x = np.concatenate([s[p] for s, p in zip(seqs, parts, strict=True)])
        # Padding rows, to the kernel's 16-row tiles.
        x = np.pad(x, ((0, -len(x) % 16), (0, 0)))
        return conv(
            jnp.asarray(x), pool, taps, slots, jnp.asarray(qsl),
            jnp.asarray(dist), jnp.asarray(seq_lens),
        )  # fmt: skip

    empty = jnp.zeros((num_slots, _KERNEL - 1, channels), jnp.bfloat16)
    y_one, pool_one = step(
        [Req(0, n) for n in lengths], [slice(0, n) for n in lengths], empty
    )
    y_a, pool_a = step(
        [Req(0, a) for a, _ in splits], [slice(0, a) for a, _ in splits], empty
    )
    y_b, pool_b = step(
        [Req(a, b) for a, b in splits], [slice(a, a + b) for a, b in splits], pool_a
    )
    starts_one = np.cumsum([0, *lengths])
    starts_a = np.cumsum([0] + [a for a, _ in splits])
    starts_b = np.cumsum([0] + [b for _, b in splits])
    for i, (a, b) in enumerate(splits):
        joined = np.concatenate(
            [y_a[starts_a[i] : starts_a[i] + a], y_b[starts_b[i] : starts_b[i] + b]]
        )
        np.testing.assert_array_equal(
            np.asarray(joined).view(np.uint16),
            np.asarray(y_one[starts_one[i] : starts_one[i + 1]]).view(np.uint16),
        )
    np.testing.assert_array_equal(
        np.asarray(pool_b).view(np.uint16), np.asarray(pool_one).view(np.uint16)
    )


def test_short_conv_kernel_matches_xla_path() -> None:
    """The Pallas kernel and the XLA path agree to bf16 rounding (their fp32
    contraction may differ) on a ragged batch across 16-row blocks."""
    rng = np.random.default_rng(4)
    num_tokens, channels, max_num_seqs = 208, 256, 12
    reqs = [Req(int(c), int(n)) for c, n in zip(
        rng.integers(0, 9, 10), [1, 1, 2, 3, 40, 70, 7, 1, 31, 50], strict=True
    )]  # fmt: skip
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    _, qsl_c, query_lens = sconv.clip_query_start_loc(jnp.asarray(qsl), dist)
    total = jnp.minimum(qsl_c[-1], num_tokens)
    seq_ids = ragged.token_sequence_ids(qsl_c, num_tokens)
    offset = jnp.arange(num_tokens) - ragged.lookup(qsl_c[:-1], seq_ids)
    x = _bf16(rng, (num_tokens, channels))
    window = _bf16(rng, (max_num_seqs * (_KERNEL - 1), channels))
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
    expected = sconv._shifted_sum(x, window, taps, seq_ids, offset, total)
    actual = conv_kernel.short_conv(
        x, window.astype(jnp.float32), taps, qsl_c[:-1], qsl_c[1:], total[None],
        interpret=True,
    )  # fmt: skip
    np.testing.assert_allclose(_f64(actual), _f64(expected), rtol=2**-7, atol=1e-3)


def test_taps_by_lag() -> None:
    """HF nn.Conv1d weights put the current token last; lag 0 is current."""
    weight = torch.randn(6, 1, _KERNEL)
    taps = sconv.taps_by_lag(weight)
    for lag in range(_KERNEL):
        torch.testing.assert_close(taps[lag], weight[:, 0, _KERNEL - 1 - lag])


# --- torch entry points under Dynamo's fake tensors ----------------------------


def test_torch_entry_points_trace_under_fake_tensors() -> None:
    with FakeTensorMode():
        t, seqs = 16, 4
        meta = dict(
            query_start_loc=torch.empty(seqs + 1, dtype=torch.int32),
            request_distribution=torch.empty(3, dtype=torch.int32),
            seq_lens=torch.empty(seqs, dtype=torch.int32),
        )
        q = torch.empty(t, 4, _HEAD_DIM, dtype=torch.bfloat16)
        kv = torch.empty(t, 1, _HEAD_DIM, dtype=torch.bfloat16)
        for window, log_scaling in ((None, (128000, 0.1)), (8, None)):
            out = attention.inkling_attention(
                q, kv, kv,
                torch.empty(t, 4, _D_REL, dtype=torch.bfloat16),
                torch.empty(_D_REL, 32, dtype=torch.bfloat16),
                torch.empty(9, 16, 1, 2, _HEAD_DIM, dtype=torch.bfloat16),
                block_tables=torch.empty(seqs * 4, dtype=torch.int32),
                sm_scale=1 / _HEAD_DIM, sliding_window=window,
                log_scaling=log_scaling, **meta,
            )  # fmt: skip
            assert out.shape == q.shape
            assert out.dtype == q.dtype

        pool = torch.empty(5, _KERNEL - 1, 64, dtype=torch.bfloat16)
        x = torch.empty(t, 32, dtype=torch.bfloat16)
        y = sconv.inkling_short_conv(
            x, pool, torch.empty(_KERNEL, 32),
            state_indices=torch.empty(seqs, dtype=torch.int32),
            chan_offset=32, **meta,
        )  # fmt: skip
        assert y.shape == x.shape
        assert y.dtype == x.dtype
