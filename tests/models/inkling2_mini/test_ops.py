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
"""Inkling2 ops against the float64 oracles in reference.py (CPU)."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
    statically_known_true,
)

from tests.models.inkling2_mini import reference
from tests.models.inkling2_mini.attention_reference import segment_loop_attention
from vllm_torchtpu.models.inkling2_mini import conv_state as conv_state_mod
from vllm_torchtpu.models.inkling2_mini import model as model_mod
from vllm_torchtpu.models.inkling2_mini.kernels import (
    attn_res_mix,
    rel_sink_attention,
    short_conv_planes,
    short_conv_rows,
    short_conv_step,
)
from vllm_torchtpu.models.inkling2_mini.ops import attention, attn_res, sconv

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
    rel_states = jnp.asarray(rng.standard_normal((t, heads, _D_REL)) * 2, jnp.float32)
    rel_proj = jnp.asarray(rng.standard_normal((_D_REL, case.rel_extent)), jnp.float32)
    sink = jnp.asarray(rng.standard_normal((t, heads)) * 2, jnp.float32)
    scale = _HEAD_DIM**-0.5

    fn = jax.jit(
        functools.partial(
            attention.rel_sink_paged_attention,
            sm_scale=scale,
            sliding_window=case.window,
        )
    )
    out, new_cache = fn(
        q, k, v, rel_states, rel_proj, sink, cache,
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
            _f64(sink[tok]),
            positions,
            scale=scale,
            window=case.window,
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


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
def test_attention_model_geometry(window: int | None) -> None:
    """TP16 shard of the real model: 3 q heads, 1 KV head, 128-token pages,
    1024-token window and rel extent; distances 1023/1024 at the window edge."""
    reqs = [Req(1023, 1), Req(1024, 1), Req(1100, 130), Req(2000, 2), Req(0, 60)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=256,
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
    monkeypatch.setattr(attention, "_FAR_BLOCK_LOGITS_BYTES", 1)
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
        jnp.asarray(rng.standard_normal((num_tokens, 4, _D_REL)) * 2, jnp.float32),
        jnp.asarray(rng.standard_normal((_D_REL, 48)), jnp.float32),
        jnp.asarray(rng.standard_normal((num_tokens, 4)) * 2, jnp.float32),
        _bf16(rng, (num_pages, page_size, 2, 2, _HEAD_DIM)),
        jnp.asarray(tables, jnp.int32),
        jnp.asarray(seq_lens),
        jnp.asarray(qsl),
        jnp.asarray(dist),
    )
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, sliding_window=window)
    out, cache = jax.jit(
        functools.partial(attention.rel_sink_paged_attention, **kwargs)
    )(*args)
    ref_out, ref_cache = jax.jit(functools.partial(segment_loop_attention, **kwargs))(
        *args
    )
    np.testing.assert_array_equal(
        np.asarray(cache).view(np.uint16), np.asarray(ref_cache).view(np.uint16)
    )
    np.testing.assert_allclose(_f64(out), _f64(ref_out), atol=8e-3, rtol=8e-3)


def _kernel_case(
    reqs,
    *,
    heads,
    kv_heads,
    page_size,
    rel_extent,
    num_tokens,
    seed,
    split=True,
    rel_dtype=jnp.float32,
):
    """Inputs with the one-token decodes first, as the runner orders them;
    ``split=False`` leaves them in the mixed range (the mixed kernel runs them,
    as when the decode kernel's blocks do not fit)."""
    rng = np.random.default_rng(seed)
    reqs = sorted(reqs, key=lambda r: r.query != 1)
    max_num_seqs, pages_per_seq = (
        len(reqs) + 2,
        max(math.ceil(r.seq_len / page_size) for r in reqs),
    )
    num_pages = max_num_seqs * pages_per_seq + 1
    tables = rng.permutation(np.arange(1, num_pages))[: max_num_seqs * pages_per_seq]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    dist[:2] = sum(r.query == 1 for r in reqs) if split else 0
    args = (
        _bf16(rng, (num_tokens, heads, _HEAD_DIM), 1.5),
        _bf16(rng, (num_tokens, kv_heads, _HEAD_DIM)),
        _bf16(rng, (num_tokens, kv_heads, _HEAD_DIM)),
        jnp.asarray(rng.standard_normal((num_tokens, heads, _D_REL)) * 2, rel_dtype),
        jnp.asarray(rng.standard_normal((_D_REL, rel_extent)), jnp.bfloat16),
        jnp.asarray(rng.standard_normal((num_tokens, heads)) * 2, jnp.float32),
        _bf16(rng, (num_pages, page_size, kv_heads, 2, _HEAD_DIM)),
        jnp.asarray(tables, jnp.int32),
        jnp.asarray(seq_lens),
        jnp.asarray(qsl),
        jnp.asarray(dist),
    )
    return reqs, args


@pytest.mark.parametrize(
    "split, rel_dtype",
    [(True, jnp.float32), (False, jnp.float32), (True, jnp.bfloat16)],
    ids=["decode-kernel", "mixed-only", "bf16-rel-states"],
)
@pytest.mark.parametrize(
    "heads, kv_heads, page_size, window, rel_extent, num_tokens",
    [
        (3, 1, 128, 1024, 1024, 512),  # the TP8 shard of the real model
        (3, 1, 128, None, 1024, 512),
        (3, 1, 128, 1024, 1024, 1024),  # wide mixed blocks
        (3, 1, 128, None, 1024, 1024),
        (3, 1, 128, 1024, 1024, 32),  # a decode bucket: 32-token query blocks
        (3, 1, 128, None, 1024, 32),
        (4, 2, 16, 40, 48, 256),
        (4, 2, 16, None, 24, 256),
        (4, 2, 16, 40, 48, 1024),  # masks in the table, window < bias extent
        (4, 2, 16, None, 24, 1024),
    ],
    ids=[
        "model-sliding", "model-global", "model-sliding-wide", "model-global-wide",
        "model-sliding-bucket", "model-global-bucket", "small-sliding", "small-global",
        "small-sliding-wide", "small-global-wide",
    ],
)  # fmt: skip
def test_kernel_matches_reference(
    heads, kv_heads, page_size, window, rel_extent, num_tokens, split, rel_dtype
) -> None:
    """The Pallas kernel (interpreted) against the XLA reference: outputs, and
    the cache at every position a later step can read (with a window, the
    keys of the last query block's window)."""
    big = page_size == 128
    reqs = (
        [Req(5190, 1), Req(900, 1), Req(1023, 1), Req(1024, 1), Req(0, 1),
         Req(0, 300), Req(1500, 130)]
        if big
        else [Req(70, 1), Req(5, 1), Req(0, 1), Req(130, 1), Req(0, 150),
              Req(40, 37), Req(63, 2)]
    )  # fmt: skip
    if num_tokens < 128:
        reqs = [Req(5190, 1), Req(900, 1), Req(1023, 1), Req(1500, 9), Req(0, 7)]
    reqs, args = _kernel_case(
        reqs, heads=heads, kv_heads=kv_heads, page_size=page_size,
        rel_extent=rel_extent, num_tokens=num_tokens, seed=5, split=split,
        rel_dtype=rel_dtype,
    )  # fmt: skip
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, sliding_window=window)
    ref_out, ref_cache = attention.rel_sink_paged_attention(*args, **kwargs)
    out, cache = rel_sink_attention.rel_sink_ragged_paged_attention(
        *args, **kwargs, interpret=pltpu.InterpretParams()
    )
    np.testing.assert_allclose(_f64(out), _f64(ref_out), atol=2e-2, rtol=2e-2)

    tables = np.asarray(args[7]).reshape(len(reqs) + 2, -1)
    bq = rel_sink_attention.default_block_sizes(
        page_size, tables.shape[1], window, decode=False, num_tokens=num_tokens
    ).bq
    for i, req in enumerate(reqs):
        first = req.context
        if window is not None:
            last_block = req.context + (req.query - 1) // bq * bq
            first = max(first, max(last_block - window + 1, 0) // page_size * page_size)
        pos = np.arange(first, req.seq_len)
        pages, slots = tables[i, pos // page_size], pos % page_size
        np.testing.assert_array_equal(
            np.asarray(cache[pages, slots]).view(np.uint16),
            np.asarray(ref_cache[pages, slots]).view(np.uint16),
        )


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
@pytest.mark.parametrize("num_tokens", [1024, 32], ids=["wide", "bucket"])
def test_kernel_bf16_sink(window: int | None, num_tokens: int) -> None:
    """The bf16 sink the model passes (one aux lane, packed in wide buckets)
    gives the same outputs and cache as its fp32 cast."""
    reqs = [Req(5190, 1), Req(900, 1), Req(1500, 9), Req(0, 7)]
    if num_tokens >= 1024:
        reqs += [Req(0, 300), Req(1500, 130)]
    reqs, args = _kernel_case(
        reqs, heads=3, kv_heads=1, page_size=128, rel_extent=1024,
        num_tokens=num_tokens, seed=7, split=True, rel_dtype=jnp.bfloat16,
    )  # fmt: skip
    sink = args[5].astype(jnp.bfloat16)
    kwargs = dict(
        sm_scale=_HEAD_DIM**-0.5,
        sliding_window=window,
        interpret=pltpu.InterpretParams(),
    )
    outs = [
        rel_sink_attention.rel_sink_ragged_paged_attention(
            *args[:5], s, *args[6:], **kwargs
        )
        for s in (sink, sink.astype(jnp.float32))
    ]
    for got, want in zip(*outs):
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )


def test_packed_kv_is_the_cache_row_bits() -> None:
    """The packed K/V words are the bits of a cache row [Hkv, 2, D]: k in the
    low half, as the kernels' u32 view of the cache reads it."""
    rng = np.random.default_rng(0)
    k = jnp.asarray(rng.standard_normal((40, 2, 128)) * 3, jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((40, 2, 128)), jnp.bfloat16)
    k = k.at[0, 0, 0].set(jnp.nan).at[1, 0, 0].set(-0.0).at[2, 0, 0].set(jnp.inf)
    rows = jnp.concatenate([k, v], -1).reshape(40, 2, 2, 128)
    words = jax.lax.bitcast_convert_type(jnp.swapaxes(rows, -1, -2), jnp.uint32)
    packed = rel_sink_attention.packed_kv(k, v)
    assert packed.shape == (40, 2, 1, 128) and packed.dtype == jnp.uint32
    np.testing.assert_array_equal(np.asarray(packed[:, :, 0]), np.asarray(words))


def test_packed_rows_unpack_bit_for_bit() -> None:
    """``packed_rows`` words give back the bf16 query and the aux lanes."""
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((40, 3, 128)) * 3, jnp.bfloat16)
    q = q.at[0, 0, 0].set(jnp.nan).at[1, 0, 0].set(-0.0).at[2, 0, 0].set(jnp.inf)
    aux = jnp.asarray(rng.standard_normal((40, 3, 128)), jnp.bfloat16)
    q_out, aux_out = rel_sink_attention._unpack_rows(
        rel_sink_attention.packed_rows(q, aux.astype(jnp.float32))
    )
    for got, want in ((q_out, q), (aux_out, aux)):
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint32),
            np.asarray(want.astype(jnp.float32)).view(np.uint32),
        )


def test_bf16_pieces_sum_exactly() -> None:
    """fp32 sinks reach the kernels as bf16 pieces that sum back exactly."""
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal(4096) * 10.0 ** rng.integers(-6, 6, 4096))
    x = x.astype(jnp.float32)
    p0, p1, p2 = rel_sink_attention._bf16_pieces(x)
    total = (p0.astype(jnp.float32) + p1.astype(jnp.float32)) + p2.astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(total), np.asarray(x))
    (bf16,) = rel_sink_attention._bf16_pieces(x.astype(jnp.bfloat16))
    assert bf16.dtype == jnp.bfloat16
    inf = rel_sink_attention._bf16_pieces(jnp.asarray([-jnp.inf], jnp.float32))
    assert [float(p[0]) for p in inf] == [-np.inf, 0.0, 0.0]


@pytest.mark.parametrize(
    "page_size, pages_per_seq, window, kv_heads, fits",
    [
        (128, 64, None, 1, True),  # the served TP8 shard
        (128, 64, 1024, 1, True),
        (128, 36, None, 1, True),  # max_kv not a multiple of the tile
        (256, 20, None, 1, True),
        (16, 24, 40, 2, True),
        (8, 64, None, 1, True),
        (128, 1024, None, 1, False),  # 128k context: one block does not fit
        (128, 64, None, 8, False),  # TP1: 8 KV heads
    ],
)
def test_decode_block_sizes(page_size, pages_per_seq, window, kv_heads, fits) -> None:
    """Decode blocks hold a sequence's keys in whole lane-group tiles, within
    the decode kernel's VMEM budget; otherwise decodes go to the mixed kernel."""
    bs = rel_sink_attention.default_block_sizes(
        page_size, pages_per_seq, window, decode=True, num_kv_heads=kv_heads
    )
    assert (bs is not None) == fits
    if bs is None:
        return
    span = pages_per_seq * page_size if window is None else window
    assert bs.bkv >= span and bs.bkv % page_size == 0
    assert bs.bkv_c % 128 == 0 and bs.bkv % bs.bkv_c == 0
    block_bytes = 2 * bs.bkv * kv_heads * 2 * _HEAD_DIM * 2
    budget = rel_sink_attention._DECODE_KV_BUDGET_BYTES
    assert bs.seqs >= 1 and bs.seqs * block_bytes <= budget


@pytest.mark.parametrize(
    "page_size, pages_per_seq, window, num_tokens, expected",
    [
        (128, 64, 1024, 128, (128, 1280, 256)),  # the served TP8 shard
        (128, 64, None, 128, (128, 4096, 1024)),
        (128, 64, 1024, 32, (32, 1280, 256)),  # a decode bucket
        (128, 64, None, 16, (16, 4096, 1024)),
        (128, 64, 1024, 8192, (256, 1280, 1280)),  # wide: one tile per block
        (128, 64, None, 8192, (256, 4096, 1024)),
        (256, 64, None, 128, (128, 4096, 1024)),
        (16, 24, 40, 512, (128, 192, 32)),
        (16, 24, 40, 1024, (256, 304, 304)),
    ],
)
def test_mixed_block_sizes(page_size, pages_per_seq, window, num_tokens, expected):
    """The mixed kernel's blocks: whole pages, whole tiles, capped in tokens;
    wide blocks from ``WIDE_MIXED_MIN_TOKENS`` padded tokens, query blocks no
    longer than a smaller bucket."""
    bs = rel_sink_attention.default_block_sizes(
        page_size, pages_per_seq, window, decode=False, num_tokens=num_tokens
    )
    assert (bs.bq, bs.bkv, bs.bkv_c) == expected
    assert bs.bkv % page_size == 0 and bs.bkv % bs.bkv_c == 0


@pytest.mark.parametrize(
    "num_tokens, window, bkv_c, expected",
    [
        (8192, 1024, 1280, True),  # the served wide sliding blocks
        (8192, None, 1024, True),
        (512, 1024, 256, False),  # not a wide bucket
        (8192, 2048, 1408, False),  # the window ends past the bias extent
        (8192, 1024, 64, False),  # tiles under a page: far tiles possible
    ],
)
def test_masks_in_table(num_tokens, window, bkv_c, expected) -> None:
    """The mixed kernel masks through the bias table only where that is exact."""
    bs = rel_sink_attention.BlockSizes(256, 1408, bkv_c)
    got = rel_sink_attention.masks_in_table(bs, num_tokens, 128, 1024, window)
    assert got == expected


def test_segment_table() -> None:
    """Segments split requests at the chunk grid and at request starts."""
    qsl = jnp.asarray([0, 3, 3, 10, 11, 11], jnp.int32)
    seq_ids = jnp.asarray([0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3], jnp.int32)
    start, length, segment = attention._segment_table(
        qsl, seq_ids, jnp.int32(11), chunk=4, num_segments=9
    )
    np.testing.assert_array_equal(start[:5], [0, 3, 4, 8, 10])
    np.testing.assert_array_equal(length, [3, 1, 4, 2, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(segment[:11], [0, 0, 0, 1, 2, 2, 2, 2, 3, 3, 4])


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
# One token each: the step kernel's dense decode path.
_CONV_DECODE_REQS = [Req(5, 1), Req(2, 1), Req(0, 1), Req(1, 1), Req(9, 1)]


def _state_of(history: np.ndarray, channels: int) -> np.ndarray:
    """The last K-1 inputs, oldest first, zero-padded on the left."""
    rows = np.zeros((_KERNEL - 1, channels), history.dtype)
    n = min(len(history), _KERNEL - 1)
    if n:
        rows[-n:] = history[-n:]
    return rows


@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    "num_tokens",
    [32, sconv._STEP_KERNEL_MAX_TOKENS + 32, sconv._STEP_KERNEL_MAX_TOKENS + 33],
    ids=["step_kernel", "pair_merge", "gather_merge"],
)
@pytest.mark.parametrize(
    "reqs", [_CONV_REQS, _CONV_DECODE_REQS], ids=["mixed", "decode"]
)
@pytest.mark.parametrize("pool_rows", [_KERNEL - 1, _KERNEL], ids=["rows3", "rows4"])
def test_short_conv_mixed_batch(
    heads: int | None, num_tokens: int, reqs: list[Req], pool_rows: int
) -> None:
    _check_short_conv(heads, num_tokens, reqs, max_num_seqs=10, pool_rows=pool_rows)


# Requests whose first and last rows straddle the large-step kernel's
# 256-row tiles.
_CONV_LARGE_REQS = [
    Req(0, 254),
    Req(4, 3),
    Req(2, 1),
    Req(0, 2),
    Req(9, 250),
    Req(1, 5),
    Req(6, 1),
]


def test_short_conv_rows_fit_bounds_state_rows() -> None:
    """The served shapes fit; enough requests' state rows do not."""
    for channels in (256, 2304):
        assert short_conv_rows.rows_fit(8192, channels, 32, _KERNEL - 1, jnp.bfloat16)
    assert not short_conv_rows.rows_fit(8192, 2304, 256, _KERNEL - 1, jnp.bfloat16)


@pytest.mark.parametrize("pool_rows", [_KERNEL - 1, _KERNEL], ids=["rows3", "rows4"])
@pytest.mark.parametrize("num_tokens", [160, 1024], ids=["one_tile", "tiles"])
def test_short_conv_large_step_tiles(num_tokens: int, pool_rows: int) -> None:
    """Static-tap streams of steps past the step kernel run tiled_short_conv."""
    reqs = _CONV_REQS if num_tokens == 160 else _CONV_LARGE_REQS
    assert short_conv_rows.rows_fit(num_tokens, 256, 10, _KERNEL - 1, jnp.bfloat16)
    _check_short_conv(
        None, num_tokens, reqs, max_num_seqs=10, pool_rows=pool_rows, channels=256
    )


@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
def test_short_conv_decode_bucket_below_max_num_seqs(heads: int | None) -> None:
    """A decode bucket with fewer token rows than request rows (16 vs 32 when
    served): the step kernel's dense path keeps the first T requests."""
    _check_short_conv(heads, 8, _CONV_DECODE_REQS, max_num_seqs=10)


def _check_short_conv(
    heads: int | None,
    num_tokens: int,
    reqs: list[Req],
    *,
    max_num_seqs: int,
    pool_rows: int = _KERNEL - 1,
    channels: int = 16,
) -> None:
    rng = np.random.default_rng(0)
    chan_offset, num_slots = 8, 12
    width = channels + 24
    slots = rng.permutation(num_slots)[: len(reqs)]
    state_indices = np.zeros(max_num_seqs, np.int32)  # padded rows alias slot 0
    state_indices[: len(reqs)] = slots
    state_indices[-1] = -1
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)

    pool = np.array(_bf16(rng, (num_slots, pool_rows, width)))
    expected_pool = pool.copy()
    x = np.asarray(_bf16(rng, (num_tokens, channels)))
    taps = rng.standard_normal((_KERNEL, channels)).astype(np.float32)
    dyn = None if heads is None else rng.standard_normal((num_tokens, heads, _KERNEL))
    dyn = None if dyn is None else np.asarray(jnp.asarray(dyn, jnp.bfloat16))
    expected_y = np.zeros((num_tokens, channels))
    ch = slice(chan_offset, chan_offset + channels)
    for i, req in enumerate(reqs):
        tok = slice(qsl[i], qsl[i + 1])
        history = np.asarray(_bf16(rng, (req.context, channels)))
        pool[slots[i], : _KERNEL - 1, ch] = _state_of(history, channels)
        full = np.concatenate([history, x[tok]])
        dyn_full = None
        if dyn is not None:
            dyn_full = np.concatenate(
                [np.zeros((req.context, heads, _KERNEL)), dyn[tok]]
            )
        expected_y[tok] = reference.short_conv(full, taps, dyn_full)[req.context :]
        expected_pool[slots[i], : _KERNEL - 1, ch] = _state_of(full, channels)
    for i, req in enumerate(reqs):
        if req.context == 0:
            # A new request ignores the stale state left in its slot.
            pool[slots[i], : _KERNEL - 1, ch] = np.asarray(
                _bf16(rng, (_KERNEL - 1, channels))
            )

    y, new_pool = jax.jit(
        functools.partial(
            sconv.ragged_short_conv, chan_offset=chan_offset, interpret=True
        )
    )(
        jnp.asarray(x), jnp.asarray(pool), jnp.asarray(taps),
        None if dyn is None else jnp.asarray(dyn),
        jnp.asarray(state_indices), jnp.asarray(qsl), jnp.asarray(dist),
        jnp.asarray(seq_lens),
    )  # fmt: skip
    assert y.dtype == jnp.bfloat16
    np.testing.assert_allclose(_f64(y), expected_y, **_CONV_TOL)
    # Rows past the state are spare: only the state rows are checked.
    state = (slice(None), slice(_KERNEL - 1))
    np.testing.assert_array_equal(
        np.asarray(new_pool)[state].view(np.uint16),
        expected_pool[state].view(np.uint16),
    )


@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
def test_short_conv_two_steps_equal_one(heads: int | None) -> None:
    """State carried across steps of 1/2/3/>3 tokens reproduces one long step."""
    rng = np.random.default_rng(1)
    channels, num_slots = 16, 4
    splits = [(1, 1), (2, 1), (3, 2), (5, 4)]  # (first, second) query lengths
    lengths = [a + b for a, b in splits]
    seqs = [np.asarray(_bf16(rng, (n, channels))) for n in lengths]
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
    dyns = [
        None if heads is None else np.asarray(_bf16(rng, (n, heads, _KERNEL)))
        for n in lengths
    ]
    slots = jnp.asarray([2, 0, 3, 1], jnp.int32)
    conv = jax.jit(
        functools.partial(sconv.ragged_short_conv, chan_offset=0, interpret=True)
    )

    def step(reqs: list[Req], parts: list[slice], pool: jax.Array):
        qsl, seq_lens, dist = _metadata(reqs, len(reqs))
        x = np.concatenate([s[p] for s, p in zip(seqs, parts, strict=True)])
        dyn = None
        if heads is not None:
            dyn = jnp.asarray(
                np.concatenate([d[p] for d, p in zip(dyns, parts, strict=True)])
            )
        return conv(
            jnp.asarray(x), pool, taps, dyn, slots, jnp.asarray(qsl),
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


_ROW_BLOCK_LAYOUTS = {
    # 512-token steps cut at row 256.
    "straddling_prefill": [Req(37, 1)] * 5 + [Req(0, 300), Req(12, 100)],
    "straddling_with_context": [Req(300, 1)] * 3 + [Req(900, 320)],
    "cut_in_first_rows": [Req(5, 1)] * 2 + [Req(0, 253), Req(40, 150)],
    "short_request_across": [Req(5, 1)] * 2 + [Req(0, 253), Req(7, 2), Req(0, 50)],
    "all_in_first_block": [Req(5, 1)] * 4 + [Req(0, 200)],
}


@pytest.mark.parametrize("channels", [256, 16], ids=["tiled", "xla"])
@pytest.mark.parametrize("layout", list(_ROW_BLOCK_LAYOUTS))
def test_short_conv_row_blocks_equal_one_step(channels: int, layout: str) -> None:
    """A step's conv run as two row blocks, each a step of its own rows
    (conv_state._row_block_metadata), reproduces the one step bit for bit."""
    rng = np.random.default_rng(2)
    reqs, num_tokens, split, max_num_seqs, num_slots = (
        _ROW_BLOCK_LAYOUTS[layout], 512, 256, 8, 12,
    )  # fmt: skip
    assert channels % 128 or sconv.rows_fit(
        split, channels, max_num_seqs, _KERNEL - 1, jnp.bfloat16
    )
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    slots = np.full(max_num_seqs, -1, np.int32)
    slots[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    x = _bf16(rng, (num_tokens, channels))
    pool = _bf16(rng, (num_slots, _KERNEL - 1, 2 * channels))
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)) * 0.3, jnp.float32)
    conv = jax.jit(
        functools.partial(sconv.ragged_short_conv, chan_offset=channels, interpret=True)
    )

    def step(x, pool, qsl, seq_lens):
        return conv(
            x, pool, taps, None, jnp.asarray(slots), jnp.asarray(qsl),
            jnp.asarray(dist), jnp.asarray(seq_lens),
        )  # fmt: skip

    y_one, pool_one = step(x, pool, qsl, seq_lens)
    ys, block_pool = [], pool
    for start, rows in ((0, split), (split, num_tokens - split)):
        block_qsl, block_seq_lens = conv_state_mod._row_block_metadata(
            torch.from_numpy(qsl), torch.from_numpy(seq_lens), start, rows
        )
        y, block_pool = step(
            x[start : start + rows], block_pool, block_qsl.numpy(),
            block_seq_lens.numpy(),
        )  # fmt: skip
        ys.append(y)
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(ys)).view(np.uint16),
        np.asarray(y_one).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(block_pool).view(np.uint16), np.asarray(pool_one).view(np.uint16)
    )


@pytest.mark.parametrize(
    "reqs,num_tokens",
    [
        (_CONV_DECODE_REQS, 8),
        ([Req(5, 1)] * 9, 16),
        (_CONV_REQS, 32),
        ([Req(5, 1)] * 9, 32),
        ([Req(2, 1), Req(0, 2), Req(1, 3), Req(6, 1), Req(0, 1)], 16),
        ([Req(5, 1)] * 3 + [Req(0, 4)], 32),
        ([Req(5, 1)] * 6 + [Req(0, 50), Req(3, 2)], sconv._STEP_KERNEL_MAX_TOKENS),
    ],
    ids=[
        "decode_bucket_below",
        "decode",
        "mixed",
        "decode_32",
        "short_heads",
        "padded",
        "large",
    ],
)
def test_planes_path_matches_per_stream_kernels(
    reqs: list[Req], num_tokens: int
) -> None:
    """A visit's convs on the planes path (the key/value call reads every
    stream's windows, the later calls take them from its planes, the last
    writes every stream's new windows) give bitwise the ys and pools of one
    state read and write per stream, a dynamic-tap visit included."""
    rng = np.random.default_rng(5)
    widths = (128, 128, 256, 256)  # key, value, attention output, MoE output
    offsets = [int(o) for o in np.cumsum((0, *widths))]
    num_visits, num_slots, max_num_seqs = 2, 12, 10
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(np.arange(1, num_slots))[: len(reqs)]
    state_indices[-1] = -1
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    metadata = tuple(map(jnp.asarray, (state_indices, qsl, dist, seq_lens)))
    pools = [
        jnp.asarray(_bf16(rng, (num_slots, _KERNEL, offsets[-1])))
        for _ in range(num_visits)
    ]
    xs = [[_bf16(rng, (num_tokens, w)) for w in widths] for _ in range(num_visits)]
    taps = [[_bf16(rng, (_KERNEL, w)) for w in widths] for _ in range(num_visits)]
    dyns = [None, tuple(_bf16(rng, (num_tokens, 1, _KERNEL)) for _ in range(2))]

    def per_stream(pools):
        ys = []
        for v in range(num_visits):
            for lo, hi in ((0, 2), (2, 3), (3, 4)):
                out, pools[v] = sconv.ragged_short_convs(
                    xs[v][lo:hi], pools[v], taps[v][lo:hi],
                    dyns[v] if lo == 0 else None, *metadata,
                    chan_offset=offsets[lo], interpret=True,
                )  # fmt: skip
                ys += out
        return ys, pools

    def planes_path(pools):
        ys = []
        for v in range(num_visits):
            (k, vv), planes, kv_rows, table, pools[v] = sconv._planes_read(
                pools[v], tuple(xs[v][:2]), tuple(taps[v][:2]), dyns[v],
                metadata, interpret=True,
            )  # fmt: skip
            y_a = short_conv_planes.planes_conv_step(
                xs[v][2], taps[v][2], planes, table, chan_offset=offsets[2],
                interpret=True,
            )  # fmt: skip
            y_m, pools[v] = short_conv_planes.planes_write_step(
                xs[v][3], taps[v][3], xs[v][2], kv_rows, planes, pools[v], table,
                chan_offset=offsets[3], interpret=True,
            )  # fmt: skip
            ys += [k, vv, y_a, y_m]
        return ys, pools

    ys_a, pools_a = jax.jit(per_stream)(list(pools))
    ys_b, pools_b = jax.jit(planes_path)(list(pools))
    for a, b in zip([*ys_a, *pools_a], [*ys_b, *pools_b], strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16)
        )


@pytest.mark.parametrize("heads", [None, 1], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    "num_tokens",
    [32, sconv._STEP_KERNEL_MAX_TOKENS + 32],
    ids=["step_kernel", "xla"],
)
@pytest.mark.parametrize(
    "reqs", [_CONV_REQS, _CONV_DECODE_REQS], ids=["mixed", "decode"]
)
def test_short_convs_match_one_stream_each(
    heads: int | None, num_tokens: int, reqs: list[Req]
) -> None:
    """Two streams at adjacent channels in one call (the key and value convs)
    give bitwise what one call per stream gives."""
    rng = np.random.default_rng(2)
    channels, width, num_slots, max_num_seqs = 16, 40, 12, 10
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    metadata = tuple(map(jnp.asarray, (state_indices, qsl, dist, seq_lens)))
    pool = jnp.asarray(_bf16(rng, (num_slots, _KERNEL, width)))
    xs = [jnp.asarray(_bf16(rng, (num_tokens, channels))) for _ in range(2)]
    taps = [jnp.asarray(_bf16(rng, (_KERNEL, channels))) for _ in range(2)]
    dyns = None
    if heads is not None:
        dyns = [jnp.asarray(_bf16(rng, (num_tokens, heads, _KERNEL))) for _ in range(2)]

    def one_each(pool: jax.Array):
        ys = []
        for i in range(2):
            y, pool = sconv.ragged_short_conv(
                xs[i], pool, taps[i], None if dyns is None else dyns[i], *metadata,
                chan_offset=8 + i * channels, interpret=True,
            )  # fmt: skip
            ys.append(y)
        return tuple(ys), pool

    both = functools.partial(sconv.ragged_short_convs, chan_offset=8, interpret=True)
    ys_a, pool_a = jax.jit(one_each)(pool)
    ys_b, pool_b = jax.jit(both)(xs, pool, taps, dyns, *metadata)
    for a, b in zip([*ys_a, pool_a], [*ys_b, pool_b], strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16)
        )


def test_short_conv_step_vmem_gate() -> None:
    """The step kernel stages every request's state rows: it serves the
    README's 32 sequences at the 2304-channel streams, not 256."""
    fits = functools.partial(
        short_conv_step.step_fits, history=_KERNEL - 1, state_dtype=jnp.bfloat16
    )
    hidden, kv = 2304, 128
    for tokens in (16, 32, sconv._STEP_KERNEL_MAX_TOKENS):
        assert fits(tokens, hidden, 32, weights_shape=(_KERNEL, hidden))
        assert fits(tokens, kv, 32, weights_shape=(_KERNEL, tokens, kv))
        assert not fits(tokens, hidden, 256, weights_shape=(_KERNEL, hidden))
    assert not fits(16, kv, 32, weights_shape=(_KERNEL, kv), history=8)
    with pytest.raises(ValueError, match="step_fits"):
        short_conv_step.short_conv_step(
            (jnp.zeros((16, hidden), jnp.bfloat16),),
            jnp.zeros((257, _KERNEL - 1, hidden), jnp.bfloat16),
            (jnp.zeros((_KERNEL, hidden), jnp.float32),),
            *(jnp.zeros(256, jnp.int32) for _ in range(4)),
            jnp.zeros(1, jnp.int32),
            num_tap_sets=1,
            chan_offset=0,
        )


def test_taps_by_lag() -> None:
    """HF nn.Conv1d weights put the current token last; lag 0 is current."""
    weight = torch.randn(6, 1, _KERNEL)
    taps = sconv.taps_by_lag(weight)
    for lag in range(_KERNEL):
        torch.testing.assert_close(taps[lag], weight[:, 0, _KERNEL - 1 - lag])


# --- block attention residual -------------------------------------------------


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("num_blocks", [1, 8])
def test_block_attn_res(num_queries: int, num_blocks: int) -> None:
    gen = torch.Generator().manual_seed(0)
    hidden = 256
    blocks = [
        (torch.randn(5, hidden, generator=gen) * (i + 1)).bfloat16()
        for i in range(num_blocks)
    ]
    partial = torch.randn(5, hidden, generator=gen) * 3
    queries = torch.randn(num_queries, hidden, generator=gen) * 4
    outs = attn_res.block_attn_res(blocks, partial, queries)
    expected = reference.block_attn_res(
        [b.float().numpy() for b in [*blocks, partial]], queries.numpy()
    )
    assert len(outs) == num_queries
    for out, exp in zip(outs, expected, strict=True):
        assert out.dtype == torch.float32
        np.testing.assert_allclose(out.numpy(), exp, atol=1e-5, rtol=1e-5)


_LAYER_INPUT_OPS = (
    "norm1", "norm3", "gated1", "gated3",
    "norm1_pending", "norm3_pending", "gated3_pending",
)  # fmt: skip


def _host_layer_input_ops(monkeypatch: pytest.MonkeyPatch, block_tokens: int) -> None:
    """Runs ``attn_res.fused_layer_input``'s jax ops on the host, interpreted."""
    monkeypatch.setattr(
        attn_res,
        "attn_res_mix",
        functools.partial(
            attn_res_mix.attn_res_mix, interpret=True, block_tokens=block_tokens
        ),
    )

    def host(fn):
        def call(*args):
            dtype = args[4].dtype
            out = fn(
                *(
                    jnp.asarray(a.float().numpy()).astype(
                        jnp.bfloat16 if a.dtype == torch.bfloat16 else a.numpy().dtype
                    )
                    if isinstance(a, torch.Tensor)
                    else a
                    for a in args
                )
            )
            outs = out if isinstance(out, tuple) else (out,)
            outs = tuple(
                torch.from_numpy(np.asarray(o.astype(jnp.float32))).to(dtype)
                for o in outs
            )
            return outs if isinstance(out, tuple) else outs[0]

        return call

    for name in _LAYER_INPUT_OPS:
        monkeypatch.setattr(
            attn_res, f"_{name}_op", host(getattr(attn_res, f"_{name}"))
        )


@pytest.mark.parametrize(
    "num_blocks,num_partial,num_queries,num_outputs,gated",
    [
        (2, 1, 1, 1, False),  # local layer input
        (3, 1, 3, 3, False),  # global layer input
        (4, 2, 1, 1, False),  # MoE input after a block boundary's blocks
        (3, 1, 1, 3, True),  # local input of a core pass >= 1
        (3, 1, 3, 3, True),  # global input of a core pass >= 1
        (3, 2, 1, 1, True),  # MoE input of a core pass >= 1
    ],
)
def test_fused_layer_input_matches_torch(
    monkeypatch: pytest.MonkeyPatch,
    num_blocks: int,
    num_partial: int,
    num_queries: int,
    num_outputs: int,
    gated: bool,
) -> None:
    """Mix, message gates and norms in one kernel against the torch path, over
    three 16-row tiles: whole, part real and past the real tokens (zeros)."""
    _host_layer_input_ops(monkeypatch, block_tokens=16)
    gen = torch.Generator().manual_seed(0)
    tokens, real, hidden, rank, eps = 48, 27, 256, 64, 1e-6

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    blocks = [randn(tokens, hidden, scale=i + 1) for i in range(num_blocks)]
    partial = [randn(tokens, hidden, scale=1.5) for _ in range(num_partial)]
    queries = randn(num_queries, hidden, scale=0.05, dtype=torch.float32)
    weights = [1 + randn(hidden, scale=0.1) for _ in range(num_outputs)]
    xs = attn_res.block_attn_res(blocks, sum(p.float() for p in partial), queries, eps)
    inputs = [xs[o if num_queries > 1 else 0] for o in range(num_outputs)]
    gates = None
    if gated:
        offset = 0 if num_outputs == 3 else 3
        message_blocks = [randn(tokens, hidden, scale=2.0)]
        last = randn(tokens, hidden, scale=0.7)
        message_queries = randn(4, hidden, scale=0.05, dtype=torch.float32)
        modules = []
        for _ in range(num_outputs):
            gate = model_mod.Inkling2MessageGate(hidden, rank, eps, torch.bfloat16)
            gate.down_weight.data = randn(rank, 2 * hidden, scale=(2 * hidden) ** -0.5)
            gate.forget_gain.data[:, :rank] = randn(2 * hidden, rank, scale=0.3)
            modules.append(gate)
        messages = attn_res.block_attn_res(message_blocks, last, message_queries, eps)
        inputs = [
            gate(x, messages[offset + o])
            for o, (gate, x) in enumerate(zip(modules, inputs, strict=True))
        ]
        gates = attn_res.MessageGates(
            blocks=message_blocks,
            last=last,
            queries=message_queries,
            query_offset=offset,
            down=[g.down_weight for g in modules],
            forget_gain=[g.forget_gain for g in modules],
        )
    total = torch.tensor([real], dtype=torch.int32)
    outs = attn_res.fused_layer_input(
        blocks, partial, queries, weights, total, eps, gates
    )
    assert len(outs) == num_outputs
    for out, x, w in zip(outs, inputs, weights, strict=True):
        expected = model_mod.rms_norm(x, w, eps, torch.bfloat16)
        assert out.dtype == torch.bfloat16
        assert torch.all(out[real:] == 0)
        torch.testing.assert_close(
            out[:real].float(), expected[:real].float(), atol=2e-2, rtol=2e-2
        )


def test_real_tokens() -> None:
    qsl = torch.tensor([0, 5, 9, 9, 9], dtype=torch.int32)
    dist = torch.tensor([0, 1, 2], dtype=torch.int32)
    assert attn_res.real_tokens(qsl, dist, 16, qsl.device).tolist() == [9]
    assert attn_res.real_tokens(qsl, dist, 8, qsl.device).tolist() == [8]
    assert attn_res.real_tokens(None, None, 16, qsl.device).tolist() == [16]
    # Traced with a dynamic token count, as the model's forward is.
    traced = torch.compile(
        lambda h: attn_res.real_tokens(qsl, dist, h.shape[0], h.device),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    assert traced(torch.empty(16, 4)).tolist() == [9]
    assert traced(torch.empty(8, 4)).tolist() == [8]


@pytest.mark.parametrize("num_outputs", [1, 3])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("real", [64, 40, 20])
def test_fused_layer_input_row_parts(
    monkeypatch: pytest.MonkeyPatch, gated: bool, real: int, num_outputs: int
) -> None:
    """The two row halves of a layer input, each read from the full sources
    or with the last partial term holding just the half's rows (as a row-half
    step passes the attention output and the hidden state), are the whole
    input's rows bit for bit."""
    _host_layer_input_ops(monkeypatch, block_tokens=16)
    gen = torch.Generator().manual_seed(1)
    tokens, hidden, rank = 64, 256, 64

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    blocks = [randn(tokens, hidden, scale=i + 1) for i in range(3)]
    partial = [randn(tokens, hidden, scale=1.5), randn(tokens, hidden)]
    queries = randn(num_outputs, hidden, scale=0.05, dtype=torch.float32)
    weights = [1 + randn(hidden, scale=0.1) for _ in range(num_outputs)]
    gates = None
    if gated:
        gates = attn_res.MessageGates(
            blocks=[randn(tokens, hidden, scale=2.0)],
            last=randn(tokens, hidden, scale=0.7),
            queries=randn(4, hidden, scale=0.05, dtype=torch.float32),
            query_offset=4 - num_outputs,
            down=[randn(rank, 2 * hidden, scale=0.05) for _ in range(num_outputs)],
            forget_gain=[
                randn(2 * hidden, 128, scale=0.05) for _ in range(num_outputs)
            ],
        )
    total = torch.tensor([real], dtype=torch.int32)

    def layer_input(partial, row_part):
        return torch.stack(
            attn_res.fused_layer_input(
                blocks, partial, queries, weights, total, 1e-6, gates, row_part
            )
        )

    whole = layer_input(partial, (0, 1))
    halves = [layer_input(partial, (part, 2)) for part in range(2)]
    assert all(h.shape == (num_outputs, tokens // 2, hidden) for h in halves)
    local = [
        layer_input([partial[0], last], (part, 2))
        for part, last in enumerate(partial[-1].chunk(2))
    ]
    for parts in (halves, local):
        np.testing.assert_array_equal(
            torch.cat(parts, dim=1).view(torch.int16).numpy(),
            whole.view(torch.int16).numpy(),
        )


@pytest.mark.parametrize("num_outputs,gated", [(1, False), (3, False), (3, True)])
@pytest.mark.parametrize("num_parts", [1, 2])
def test_fused_layer_input_sums_the_pending_residual(
    monkeypatch: pytest.MonkeyPatch, gated: bool, num_parts: int, num_outputs: int
) -> None:
    """Given the residual stream's pending terms (h + a + out, each holding
    just the part's rows), the layer input is the one of the summed state
    bit for bit, and returns that state, rounded as the residual add rounds
    it (``model.settle``); summed without the rounding, the inputs differ."""
    _host_layer_input_ops(monkeypatch, block_tokens=16)
    gen = torch.Generator().manual_seed(2)
    tokens, real, hidden, rank = 64, 40, 256, 64

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    blocks = [randn(tokens, hidden, scale=i + 1) for i in range(3)]
    terms = [randn(tokens, hidden, scale=s) for s in (1.5, 1.0, 0.4)]
    queries = randn(num_outputs, hidden, scale=0.05, dtype=torch.float32)
    weights = [1 + randn(hidden, scale=0.1) for _ in range(num_outputs)]
    gates = None
    if gated:
        gates = attn_res.MessageGates(
            blocks=[randn(tokens, hidden, scale=2.0)],
            last=randn(tokens, hidden, scale=0.7),
            queries=randn(4, hidden, scale=0.05, dtype=torch.float32),
            query_offset=0,
            down=[randn(rank, 2 * hidden, scale=0.05) for _ in range(num_outputs)],
            forget_gain=[
                randn(2 * hidden, 128, scale=0.05) for _ in range(num_outputs)
            ],
        )
    total = torch.tensor([real], dtype=torch.int32)
    settled = model_mod.settle(terms, torch.bfloat16)

    def layer_input(partial, part, pending=False):
        return attn_res.fused_layer_input(
            blocks, partial, queries, weights, total, 1e-6, gates,
            (part, num_parts), pending,
        )  # fmt: skip

    for part in range(num_parts):
        rows = slice(part * tokens // num_parts, (part + 1) * tokens // num_parts)
        expected = layer_input([settled], part)
        *outs, state = layer_input([t[rows] for t in terms], part, pending=True)
        assert len(outs) == num_outputs
        for out, exp in zip(outs, expected, strict=True):
            np.testing.assert_array_equal(
                out.view(torch.int16).numpy(), exp.view(torch.int16).numpy()
            )
        live = min(max(real - rows.start, 0), tokens // num_parts)
        np.testing.assert_array_equal(
            state[:live].view(torch.int16).numpy(),
            settled[rows][:live].view(torch.int16).numpy(),
        )
    if gates is None:
        # The kernel summing the same terms without the rounding (interpreted
        # directly, as no op takes three plain terms) gives other inputs.
        def to_jax(t):
            dtype = jnp.bfloat16 if t.dtype == torch.bfloat16 else t.numpy().dtype
            return jnp.asarray(t.float().numpy()).astype(dtype)

        first = slice(0, tokens // num_parts)
        unrounded = attn_res.attn_res_mix(
            [to_jax(b) for b in blocks], [to_jax(t[first]) for t in terms],
            to_jax(queries), [to_jax(w) for w in weights], to_jax(total),
            eps=1e-6, row_part=(0, num_parts),
        )  # fmt: skip
        expected = layer_input([settled], 0)
        assert any(
            not np.array_equal(np.asarray(u.astype(jnp.float32)), e.float().numpy())
            for u, e in zip(unrounded, expected, strict=True)
        )


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_gated_layer_input_row_halves(
    monkeypatch: pytest.MonkeyPatch, num_outputs: int
) -> None:
    """One-query gated inputs on 64-row tiles gate each tile's row halves
    apart; the outputs are the unsplit (16-row tile) kernel's bit for bit, a
    part-real last tile included."""
    gen = torch.Generator().manual_seed(4)
    tokens, real, hidden, rank = 128, 90, 256, 64

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    blocks = [randn(tokens, hidden, scale=i + 1) for i in range(3)]
    partial = [randn(tokens, hidden, scale=1.5)]
    queries = randn(1, hidden, scale=0.05, dtype=torch.float32)
    weights = [1 + randn(hidden, scale=0.1) for _ in range(num_outputs)]
    gates = attn_res.MessageGates(
        blocks=[randn(tokens, hidden, scale=2.0)],
        last=randn(tokens, hidden, scale=0.7),
        queries=randn(4, hidden, scale=0.05, dtype=torch.float32),
        query_offset=4 - num_outputs,
        down=[randn(rank, 2 * hidden, scale=0.05) for _ in range(num_outputs)],
        forget_gain=[randn(2 * hidden, 128, scale=0.05) for _ in range(num_outputs)],
    )
    total = torch.tensor([real], dtype=torch.int32)

    def outputs(block_tokens):
        _host_layer_input_ops(monkeypatch, block_tokens=block_tokens)
        return attn_res.fused_layer_input(
            blocks, partial, queries, weights, total, 1e-6, gates
        )

    for split, whole in zip(outputs(64), outputs(16), strict=True):
        np.testing.assert_array_equal(
            split.view(torch.int16).numpy(), whole.view(torch.int16).numpy()
        )


# --- torch entry points under Dynamo's fake tensors ----------------------------


def test_torch_entry_points_trace_under_fake_tensors() -> None:
    with FakeTensorMode():
        t, seqs = 16, 4
        meta = dict(
            query_start_loc=torch.empty(seqs + 1, dtype=torch.int32),
            request_distribution=torch.empty(3, dtype=torch.int32),
            seq_lens=torch.empty(seqs, dtype=torch.int32),
        )
        q = torch.empty(t, 3, _HEAD_DIM, dtype=torch.bfloat16)
        kv = torch.empty(t, 1, _HEAD_DIM, dtype=torch.bfloat16)
        out = attention.inkling2_attention(
            q, kv, kv,
            torch.empty(t, 3, _D_REL), torch.empty(_D_REL, 32), torch.empty(t, 3),
            torch.empty(9, 16, 1, 2, _HEAD_DIM, dtype=torch.bfloat16),
            block_tables=torch.empty(seqs * 4, dtype=torch.int32),
            sm_scale=0.1, sliding_window=None, **meta,
        )  # fmt: skip
        assert out.shape == q.shape
        assert out.dtype == q.dtype

        pool = torch.empty(5, _KERNEL - 1, 64, dtype=torch.bfloat16)
        x = torch.empty(t, 32, dtype=torch.bfloat16)
        for dyn in (None, torch.empty(t, 2, _KERNEL)):
            y = sconv.inkling2_short_conv(
                x, pool, torch.empty(_KERNEL, 32), dyn_taps=dyn,
                state_indices=torch.empty(seqs, dtype=torch.int32),
                chan_offset=32, **meta,
            )  # fmt: skip
            assert y.shape == x.shape
            assert y.dtype == x.dtype
        for dyn in (None, torch.empty(t, 1, _KERNEL)):
            k, v = sconv.inkling2_short_conv_pair(
                (x, x), pool, (torch.empty(_KERNEL, 32),) * 2,
                dyn_taps=None if dyn is None else (dyn, dyn),
                state_indices=torch.empty(seqs, dtype=torch.int32),
                chan_offset=0, **meta,
            )  # fmt: skip
            assert k.shape == v.shape == x.shape
            assert k.dtype == v.dtype == x.dtype

        pool = torch.empty(5, _KERNEL, 128, dtype=torch.bfloat16)
        conv_meta = (torch.empty(seqs, dtype=torch.int32), *meta.values())
        dyn = torch.empty(t, 1, _KERNEL)
        for dyn_taps in (None, (dyn, dyn)):
            k, v, planes = sconv.planes_kv_convs(
                pool, (x, x), (torch.empty(_KERNEL, 32),) * 2, dyn_taps, conv_meta
            )
            assert k.shape == v.shape == x.shape
            assert [p.shape for p in planes[:2]] == [(t, 128)] * 2
            assert planes.kv_rows.shape == (2, seqs, 64)
            assert planes.table.shape == (8 * seqs,)
            assert all(p.dtype == torch.int32 for p in planes[:4])
            y, planes = sconv.planes_conv(x, torch.empty(_KERNEL, 32), planes, 64)
            assert y.shape == x.shape
            assert planes.carried is x
            y = sconv.planes_write(pool, x, torch.empty(_KERNEL, 32), planes, 96)
            assert y.shape == x.shape

        h = torch.empty(t, 256, dtype=torch.bfloat16)
        total = torch.empty(1, dtype=torch.int32)
        w = torch.empty(256, dtype=torch.bfloat16)
        for num_outputs in (1, 3):
            gates = attn_res.MessageGates(
                blocks=[h],
                last=h,
                queries=torch.empty(4, 256),
                query_offset=0,
                down=[torch.empty(64, 512, dtype=torch.bfloat16)] * num_outputs,
                forget_gain=[torch.empty(512, 64, dtype=torch.bfloat16)] * num_outputs,
            )
            for g in (None, gates):
                outs = attn_res.fused_layer_input(
                    [h, h], [h], torch.empty(num_outputs, 256), [w] * num_outputs,
                    total, 1e-6, g,
                )  # fmt: skip
                assert [o.shape for o in outs] == [h.shape] * num_outputs
                assert all(o.dtype == h.dtype for o in outs)
                # A row part whose partial terms may hold only the part's rows.
                for partial in ([h[: t // 2]], [h, h[: t // 2]], [h[: t // 2]] * 2):
                    outs = attn_res.fused_layer_input(
                        [h], partial, torch.empty(num_outputs, 256),
                        [w] * num_outputs, total, 1e-6, g, (1, 2),
                    )  # fmt: skip
                    assert [o.shape for o in outs] == [(t // 2, 256)] * num_outputs
                if g is not None and num_outputs == 1:
                    continue  # MoE inputs take no pending terms
                # The pending residual's terms, summed and returned after the
                # outputs.
                outs = attn_res.fused_layer_input(
                    [h], [h[: t // 2]] * 3, torch.empty(num_outputs, 256),
                    [w] * num_outputs, total, 1e-6, g, (1, 2), pending=True,
                )  # fmt: skip
                assert [o.shape for o in outs] == [(t // 2, 256)] * (num_outputs + 1)
                assert all(o.dtype == h.dtype for o in outs)


def test_traced_row_parts_add_up_to_the_step() -> None:
    """Under a symbolic token count the row parts' traced sizes add up to the
    step's, so tensors joined from the parts keep the step's token count (and
    do not leave a second size symbol for the positions in the trace)."""
    mode = FakeTensorMode(shape_env=ShapeEnv())
    dims = StatelessSymbolicContext(
        dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
    )
    h = mode.from_tensor(
        torch.empty(64, 256, dtype=torch.bfloat16), symbolic_context=dims
    )
    with mode:
        total = torch.empty(1, dtype=torch.int32)
        w = torch.empty(256, dtype=torch.bfloat16)
        for num_outputs in (1, 3):
            parts = [
                attn_res.fused_layer_input(
                    [h], [h_part], torch.empty(num_outputs, 256),
                    [w] * num_outputs, total, 1e-6, None, (part, 2),
                )[0]
                for part, h_part in enumerate(h.chunk(2))
            ]  # fmt: skip
            rows = sum(p.shape[0] for p in parts)
            assert statically_known_true(rows == h.shape[0])
