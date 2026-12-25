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

from tests.models.inkling2_mini import reference
from tests.models.inkling2_mini.attention_reference import segment_loop_attention
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import merge_kv
from vllm_torchtpu.models.inkling2_mini.kernels import (
    attn_res_norm,
    q_rel_sink,
    q_send,
    rel_sink_attention,
    sharded_conv,
    short_conv,
)
from vllm_torchtpu.models.inkling2_mini.ops import (
    attention,
    attn_res,
    head_exchange,
    sconv,
)
from vllm_torchtpu.models.inkling2_mini.ops import q_rel_sink as q_rel_sink_op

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
    kv_dtype: jnp.dtype = jnp.bfloat16
    # Value of the cache rows no request has written: the tails of the
    # requests' last pages and the pages they do not own.
    unwritten: float | None = None
    # Block-table row length; default one page more than the longest request.
    pages_per_seq: int | None = None


def _run_attention(
    case: _AttentionCase,
    seed: int = 0,
    attend=attention.rel_sink_paged_attention,
    **attend_kwargs,
) -> None:
    rng = np.random.default_rng(seed)
    bs, kv_heads, heads = case.page_size, case.num_kv_heads, case.num_q_heads
    pages_needed = [math.ceil(r.seq_len / bs) for r in case.reqs]
    pages_per_seq = case.pages_per_seq or max(pages_needed) + 1
    num_pages = sum(pages_needed) + 2  # page 0 is the null block
    packing = 4 // jnp.dtype(case.kv_dtype).itemsize
    rows = -(-2 * kv_heads // packing) * packing
    cache = _bf16(rng, (num_pages, bs, rows // packing, packing, _HEAD_DIM)).astype(
        case.kv_dtype
    )
    # The cache by token, [pages * stride, page_size, 2 * kv_heads, head_dim]:
    # head h's K and V at rows 2h, 2h + 1 (the kernel's cache_view).
    tokens = np.array(
        rel_sink_attention.cache_tokens(rel_sink_attention.cache_view(cache, kv_heads))
    )
    stride = tokens.shape[0] // num_pages
    owned = rng.permutation(np.arange(1, num_pages))
    tables = np.zeros((case.max_num_seqs, pages_per_seq), np.int32)
    used = 0
    for i, (req, n) in enumerate(zip(case.reqs, pages_needed, strict=True)):
        tables[i, :n] = owned[used : used + n]
        used += n
        if case.unwritten is not None:
            tokens[tables[i, n - 1] * stride, req.context - (n - 1) * bs :] = (
                case.unwritten
            )
        if case.window is not None:
            # vLLM's sliding-window manager frees pages left of the window.
            first_live = max(req.context - case.window + 1, 0) // bs
            tables[i, :first_live] = 0
    if case.unwritten is not None:
        tokens[0] = case.unwritten
        tokens[owned[used:] * stride] = case.unwritten
    cache = jnp.asarray(
        rel_sink_attention.view_of_tokens(jnp.asarray(tokens), packing)
    ).reshape(cache.shape)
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
            attend, sm_scale=scale, sliding_window=case.window, **attend_kwargs
        )
    )
    out, new_cache = fn(
        q, k, v, rel_states, rel_proj, sink, cache,
        jnp.asarray(tables.reshape(-1)), jnp.asarray(seq_lens), jnp.asarray(qsl),
        jnp.asarray(dist),
    )  # fmt: skip

    expected = tokens.copy()
    for i, req in enumerate(case.reqs):
        tok = slice(qsl[i], qsl[i + 1])
        positions = np.arange(req.context, req.seq_len)
        pages = tables[i, positions // bs] * stride
        kv = jnp.stack([k[tok], v[tok]], axis=2).astype(case.kv_dtype)
        expected[pages, positions % bs] = np.asarray(kv).reshape(
            req.query, -1, _HEAD_DIM
        )
        # The request's last group holds zeros past its tokens.
        tail = np.arange(req.seq_len, -(-req.seq_len // packing) * packing)
        tail = tail[tail // bs == (req.seq_len - 1) // bs]
        expected[tables[i, tail // bs] * stride, tail % bs] = 0
        # Keys of every position, read from the expected cache.
        all_pos = np.arange(req.seq_len)
        kv = expected[tables[i, all_pos // bs] * stride, all_pos % bs]
        expected_out = reference.attention(
            _f64(q[tok]),
            np.asarray(kv[:, 0::2], np.float64),
            np.asarray(kv[:, 1::2], np.float64),
            _f64(rel_states[tok]),
            _f64(rel_proj),
            _f64(sink[tok]),
            positions,
            scale=scale,
            window=case.window,
        )
        np.testing.assert_allclose(_f64(out[tok]), expected_out, **_ATTN_TOL)
    total = qsl[-1]
    assert not np.any(_f64(out[total:])), "padded tokens must return zeros"
    expected = rel_sink_attention.view_of_tokens(jnp.asarray(expected), packing)
    np.testing.assert_array_equal(
        np.asarray(new_cache).view(np.uint8),
        np.asarray(expected).reshape(cache.shape).view(np.uint8),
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


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
def test_attention_fp8_kv_cache(window: int | None) -> None:
    """--kv-cache-dtype fp8 at the TP16 shard geometry: K/V are written as
    e4m3 and attended upcast, against float64 on the cached e4m3 values."""
    reqs = [Req(1023, 1), Req(1100, 130), Req(2000, 2), Req(0, 60)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=256, kv_dtype=jnp.float8_e4m3fn,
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


# --- Pallas kernel (CPU interpreter) -------------------------------------------

_PALLAS = functools.partial(
    rel_sink_attention.rel_sink_paged_attention, interpret=pltpu.InterpretParams()
)
# Small blocks reach far-key blocks, several q blocks per request and KV blocks
# crossing requests at these lengths.
_SMALL_BLOCKS = dict(block_q=16, block_kv_prefill=128, block_kv_decode=256)


@pytest.mark.parametrize("window", [64, None], ids=["sliding", "global"])
@pytest.mark.parametrize(
    "kv_heads,heads,kv_dtype",
    [
        (1, 3, jnp.float8_e4m3fn),
        (1, 3, jnp.bfloat16),
        (2, 6, jnp.float8_e4m3fn),
        (2, 6, jnp.bfloat16),
    ],
)
@pytest.mark.parametrize("blocks", [{}, _SMALL_BLOCKS], ids=["default", "small"])
def test_pallas_attention(
    window: int | None, kv_heads: int, heads: int, kv_dtype: jnp.dtype, blocks: dict
) -> None:
    """Decodes at and around page and window edges, a continuation and a new
    prefill; padded tokens return zeros and the cache matches byte for byte."""
    reqs = [Req(0, 1), Req(127, 1), Req(128, 1), Req(700, 1), Req(300, 37)]
    reqs += [Req(0, 45), Req(130, 3)]
    _run_attention(
        _AttentionCase(
            reqs, heads, kv_heads, page_size=128, window=window, rel_extent=96,
            num_tokens=96, kv_dtype=kv_dtype,
        ),
        attend=_PALLAS,
        **blocks,
    )  # fmt: skip


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
def test_pallas_attention_model_geometry(window: int | None) -> None:
    """TP16 shard of the real model with an fp8 cache: 1024-token window and
    rel extent, ~5k-token decodes beside a chunked prefill."""
    reqs = [Req(1023, 1), Req(1024, 1), Req(5073, 1), Req(1100, 130), Req(0, 60)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=200, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_PALLAS,
    )  # fmt: skip


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
@pytest.mark.parametrize("heads", [3, 6], ids=["resident", "rows"])
def test_pallas_attention_wide_bucket(window: int | None, heads: int) -> None:
    """A 1024-token bucket, whose prefill blocks attend head by head, with
    prefills of several q blocks beside decodes: with 3 query heads q and the
    output stay in VMEM, with 6 the blocks' rows are too tall for that and
    they move as fp32 rows."""
    reqs = [Req(1023, 1), Req(5073, 1), Req(1100, 600), Req(0, 300), Req(2000, 100)]
    _run_attention(
        _AttentionCase(
            reqs, heads, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=1024, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_PALLAS,
    )  # fmt: skip


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
@pytest.mark.parametrize(
    "kv_heads,heads,kv_dtype", [(1, 3, jnp.float8_e4m3fn), (2, 6, jnp.bfloat16)]
)
def test_pallas_attention_band_blocks(
    window: int | None, kv_heads: int, heads: int, kv_dtype: jnp.dtype
) -> None:
    """Prefill blocks of a wide bucket attend in bands: blocks whose window
    (global: bias extent) starts before the sequence (a new prefill of several
    blocks, a continuation crossing that start), global blocks with far
    blocks before their bands, a whole block and short ones."""
    reqs = [Req(1023, 1), Req(5073, 1), Req(900, 700), Req(0, 1000), Req(4000, 384)]
    reqs += [Req(2000, 17)]
    _run_attention(
        _AttentionCase(
            reqs, heads, kv_heads, page_size=128, window=window, rel_extent=1024,
            num_tokens=2176, kv_dtype=kv_dtype,
        ),
        attend=_PALLAS,
    )  # fmt: skip


def _pallas_reversed_proj(q, k, v, rel_states, rel_proj, *args, **kwargs):
    """The kernel fed ``rel_proj`` as the model stores it (columns reversed)."""
    return _PALLAS(
        q, k, v, rel_states, rel_proj[:, ::-1], *args, rel_proj_reversed=True, **kwargs
    )


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
def test_pallas_attention_reversed_rel_proj(window: int | None) -> None:
    """The model's load-time reversed ``rel_proj`` gives the same attention."""
    reqs = [Req(1023, 1), Req(5073, 1), Req(1100, 130), Req(0, 60)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=200, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_pallas_reversed_proj,
    )  # fmt: skip


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
@pytest.mark.parametrize("decode_group", [None, 3])
def test_pallas_attention_decode_groups(window: int | None, decode_group) -> None:
    """Eleven ~5k-token decodes: several decode groups, the last one padded
    with repeats of its last request."""
    reqs = [Req(5000 + 61 * i, 1) for i in range(11)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=window, rel_extent=1024,
            num_tokens=16, max_num_seqs=16, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_PALLAS,
        decode_group=decode_group,
    )  # fmt: skip


@pytest.mark.parametrize("decode_group", [None, 2])
def test_pallas_attention_large_decode_groups(decode_group) -> None:
    """Twenty-one window decodes in a 32-token bucket: groups of twice the
    decode group first, then decode groups, the last padded with repeats of
    its last request; short contexts' blocks reach rows no request wrote (NaN
    here)."""
    contexts = [0, 127, 1023, 1151, 3000] + [5000 + 61 * i for i in range(16)]
    _run_attention(
        _AttentionCase(
            [Req(c, 1) for c in contexts], 3, 1, page_size=128, window=1024,
            rel_extent=1024, num_tokens=32, max_num_seqs=32,
            kv_dtype=jnp.float8_e4m3fn, unwritten=float("nan"),
        ),
        attend=_PALLAS,
        decode_group=decode_group,
    )  # fmt: skip


@pytest.mark.parametrize("decode_group,decode_sets", [(None, 3), (2, 2), (3, 4)])
def test_pallas_attention_decodes_skip_unwritten_rows(
    decode_group, decode_sets
) -> None:
    """Window decodes whose blocks reach cache rows no request wrote (NaN
    here) on either side of the last two pages, and short contexts whose
    block holds pages past the context."""
    contexts = (0, 1, 127, 128, 500, 895, 896, 1023, 1024, 1151, 1152, 3000, 5073)
    _run_attention(
        _AttentionCase(
            [Req(c, 1) for c in contexts], 3, 1, page_size=128, window=1024,
            rel_extent=1024, num_tokens=16, max_num_seqs=16,
            kv_dtype=jnp.float8_e4m3fn, unwritten=float("nan"),
        ),
        attend=_PALLAS,
        decode_group=decode_group,
        decode_sets=decode_sets,
    )  # fmt: skip


@pytest.mark.parametrize("decode_width_step,dma_pages", [(None, 8), (256, 3)])
def test_pallas_attention_global_decodes_skip_unwritten_rows(
    decode_width_step, dma_pages
) -> None:
    """Global decodes whose last page holds cache rows no request wrote (NaN
    here) past the context, and whose widths start before the context."""
    contexts = (0, 1, 127, 128, 255, 256, 500, 1023, 1024, 1151, 1900)
    _run_attention(
        _AttentionCase(
            [Req(c, 1) for c in contexts], 3, 1, page_size=128, window=None,
            rel_extent=96, num_tokens=16, max_num_seqs=16,
            kv_dtype=jnp.float8_e4m3fn, unwritten=float("nan"),
        ),
        attend=_PALLAS,
        decode_width_step=decode_width_step,
        dma_pages=dma_pages,
    )  # fmt: skip


@pytest.mark.parametrize("window", [1024, None], ids=["sliding", "global"])
def test_pallas_attention_decodes_at_block_table_end(window: int | None) -> None:
    """Decodes whose sequence fills its block-table row, the longest in the
    table's last row: a window decode's page past its key and a global
    decode's last page are the row's last entries."""
    contexts = (5000, 2047, 4991, 8190)
    _run_attention(
        _AttentionCase(
            [Req(c, 1) for c in contexts], 3, 1, page_size=128, window=window,
            rel_extent=1024, num_tokens=16, max_num_seqs=4,
            kv_dtype=jnp.float8_e4m3fn, unwritten=float("nan"), pages_per_seq=64,
        ),
        attend=_PALLAS,
    )  # fmt: skip


def test_pallas_attention_window_decodes_past_short_block_table() -> None:
    """Window decodes whose block-table rows (4 pages) are shorter than their
    decode block (9 pages): the pages past a row are not read from it."""
    contexts = (0, 100, 300, 510)
    _run_attention(
        _AttentionCase(
            [Req(c, 1) for c in contexts], 3, 1, page_size=128, window=1024,
            rel_extent=1024, num_tokens=16, max_num_seqs=4,
            kv_dtype=jnp.float8_e4m3fn, unwritten=float("nan"), pages_per_seq=4,
        ),
        attend=_PALLAS,
    )  # fmt: skip


@pytest.mark.parametrize("window", [64, None], ids=["sliding", "global"])
def test_pallas_attention_takes_rel_sink_rows(window: int | None) -> None:
    """The decode q_rel_sink kernel's ``rel | sink`` rows passed as they are
    (``sink`` None) give the output and cache of the model's split: bf16 rel
    and fp32 sink, bitwise."""
    rng = np.random.default_rng(3)
    t, heads, kv_heads, page_size, pages_per_seq = 16, 3, 1, 128, 4
    reqs = [Req(5, 1), Req(127, 1), Req(128, 1), Req(300, 1), Req(0, 1)]
    qsl, seq_lens, dist = _metadata(reqs, 8)
    tables = np.zeros((8, pages_per_seq), np.int32)
    tables[: len(reqs)] = rng.permutation(np.arange(1, 1 + 8 * pages_per_seq))[
        : len(reqs) * pages_per_seq
    ].reshape(len(reqs), pages_per_seq)
    cache = _bf16(rng, (1 + 8 * pages_per_seq, page_size, 1, 4, _HEAD_DIM)).astype(
        jnp.float8_e4m3fn
    )
    q = jnp.asarray(_bf16(rng, (t, heads, _HEAD_DIM), 0.6), jnp.float32)
    k = _bf16(rng, (t, kv_heads, _HEAD_DIM), 0.6)
    v = _bf16(rng, (t, kv_heads, _HEAD_DIM))
    # Rows as the kernel returns them: fp32 holding bf16 values.
    rel_sink = jnp.asarray(_bf16(rng, (t, 1, heads * (_D_REL + 1)), 2.0), jnp.float32)
    rel = rel_sink[:, 0, : heads * _D_REL].astype(jnp.bfloat16)
    sink = rel_sink[:, 0, heads * _D_REL :]
    # In the model's dtype, which its rel is cast to.
    rel_proj = jnp.asarray(rng.standard_normal((_D_REL, 96)), jnp.bfloat16)
    common = (cache, tables.reshape(-1), seq_lens, qsl, dist)
    kwargs = dict(sm_scale=_HEAD_DIM**-0.5, sliding_window=window)
    attend = jax.jit(functools.partial(_PALLAS, **kwargs))
    want = attend(q, k, v, rel.reshape(t, heads, _D_REL), rel_proj, sink, *common)
    got = attend(q, k, v, rel_sink, rel_proj, None, *common)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8)
        )


@pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize("kv_heads", [1, 2, 3])
def test_packed_kv_matches_merge_kv(kv_dtype, kv_heads: int) -> None:
    """The kernel's K/V operand (``packed_kv``, which interpret mode does not
    run) holds the bytes of ``merge_kv``'s cache rows, NaN/inf/-0 included."""
    rng = np.random.default_rng(0)
    k, v = (
        jnp.asarray(rng.standard_normal((37, kv_heads, 128)) * 3, jnp.bfloat16)
        for _ in range(2)
    )
    k = k.at[0, 0, 0].set(jnp.nan).at[1, 0, 1].set(-0.0).at[2, 0, 2].set(jnp.inf)
    merged = merge_kv(k.astype(kv_dtype), v.astype(kv_dtype))
    words = jax.lax.bitcast_convert_type(jnp.moveaxis(merged, -2, -1), jnp.uint32)
    packed = rel_sink_attention.packed_kv(k, v, kv_dtype)
    np.testing.assert_array_equal(np.asarray(packed), np.asarray(words)[:, :, None])


@pytest.mark.parametrize("dma_pages", [1, 3, 8])
def test_pallas_attention_decode_widths(dma_pages: int) -> None:
    """Global decodes at and around multiples of the decode width step, beside
    a prefill, with page copies in runs that do not divide every block."""
    reqs = [Req(c, 1) for c in (0, 255, 256, 511, 1300, 1900)] + [Req(300, 40)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=None, rel_extent=96,
            num_tokens=64, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_PALLAS,
        decode_width_step=256,
        dma_pages=dma_pages,
    )  # fmt: skip


def test_pallas_attention_default_decode_widths() -> None:
    """Global decodes under the default sizes with a block of three 1024-key
    widths (24 pages per sequence)."""
    reqs = [Req(100, 1), Req(1023, 1), Req(1500, 1), Req(2900, 1), Req(300, 40)]
    _run_attention(
        _AttentionCase(
            reqs, 3, 1, page_size=128, window=None, rel_extent=96,
            num_tokens=64, kv_dtype=jnp.float8_e4m3fn,
        ),
        attend=_PALLAS,
    )  # fmt: skip


def test_pallas_attention_global_ring_over_vmem_budget() -> None:
    """A bf16 cache with 4 KV heads: the global decode block is capped below
    the context, so a long decode walks several blocks."""
    reqs = [Req(5000, 1), Req(4100, 1), Req(200, 1), Req(0, 20)]
    _run_attention(
        _AttentionCase(
            reqs, 8, 4, page_size=128, window=None, rel_extent=96,
            num_tokens=32, kv_dtype=jnp.bfloat16,
        ),
        attend=_PALLAS,
    )  # fmt: skip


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
# One token per request: the kernel's slot-order decode path.
_DECODE_REQS = [Req(5, 1), Req(2, 1), Req(0, 1), Req(1, 1), Req(9, 1), Req(0, 1)]


# The XLA reference and the Pallas kernel the TPU entry points run (interpreted).
_CONV_IMPLS = {
    "reference": sconv.ragged_short_conv,
    "kernel": functools.partial(short_conv.short_conv, interpret=True),
}


def _state_of(history: np.ndarray, channels: int) -> np.ndarray:
    """The last K-1 inputs, oldest first, zero-padded on the left."""
    rows = np.zeros((_KERNEL - 1, channels), history.dtype)
    n = min(len(history), _KERNEL - 1)
    if n:
        rows[-n:] = history[-n:]
    return rows


@pytest.mark.parametrize("impl", list(_CONV_IMPLS))
@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
@pytest.mark.parametrize("reqs", [_CONV_REQS, _DECODE_REQS], ids=["mixed", "decode"])
def test_short_conv_mixed_batch(reqs: list[Req], heads: int | None, impl: str) -> None:
    rng = np.random.default_rng(0)
    channels, chan_offset, width, num_slots = 16, 8, 40, 12
    max_num_seqs, num_tokens = 10, 32
    slots = rng.permutation(num_slots)[: len(reqs)]
    state_indices = np.zeros(max_num_seqs, np.int32)  # padded rows alias slot 0
    state_indices[: len(reqs)] = slots
    state_indices[-1] = -1
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)

    pool = np.array(_bf16(rng, (num_slots, _KERNEL - 1, width)))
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
        pool[slots[i], :, ch] = _state_of(history, channels)
        full = np.concatenate([history, x[tok]])
        dyn_full = None
        if dyn is not None:
            dyn_full = np.concatenate(
                [np.zeros((req.context, heads, _KERNEL)), dyn[tok]]
            )
        expected_y[tok] = reference.short_conv(full, taps, dyn_full)[req.context :]
        expected_pool[slots[i], :, ch] = _state_of(full, channels)
    for i, req in enumerate(reqs):
        if req.context == 0:
            # A new request ignores the stale state left in its slot.
            pool[slots[i], :, ch] = np.asarray(_bf16(rng, (_KERNEL - 1, channels)))

    conv = functools.partial(_CONV_IMPLS[impl], chan_offset=chan_offset)
    y, new_pool = jax.jit(conv)(
        jnp.asarray(x), jnp.asarray(pool), jnp.asarray(taps),
        None if dyn is None else jnp.asarray(dyn),
        jnp.asarray(state_indices), jnp.asarray(qsl), jnp.asarray(dist),
        jnp.asarray(seq_lens),
    )  # fmt: skip
    assert y.dtype == jnp.bfloat16
    np.testing.assert_allclose(_f64(y), expected_y, **_CONV_TOL)
    np.testing.assert_array_equal(
        np.asarray(new_pool).view(np.uint16), expected_pool.view(np.uint16)
    )


@pytest.mark.parametrize("impl", list(_CONV_IMPLS))
@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
def test_short_conv_two_steps_equal_one(heads: int | None, impl: str) -> None:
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
    conv = jax.jit(functools.partial(_CONV_IMPLS[impl], chan_offset=0))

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


_BLOCK_REQS = [Req(9, 1)] * 3 + [Req(0, 300), Req(3, 2), Req(40, 251), Req(1, 1)]


@pytest.mark.parametrize(
    "heads,channels,num_tokens",
    [
        (None, 256, 768),
        (1, 128, 768),
        (None, 2304, 48),  # Inkling-2-Mini's hidden size: one block of 18 tiles
        (None, 2304, 768),
        (None, 4608, 768),  # Inkling-2-Small's: three channel blocks
        (None, 200, 48),  # a width that is not a multiple of 128
        (16, 2048, 768),  # dynamic taps over two channel blocks
    ],
)
def test_short_conv_kernel_token_blocks(
    heads: int | None, channels: int, num_tokens: int
) -> None:
    """The kernel against the reference over token and channel blocks:
    requests that cross a block edge, short requests with state, padded
    tokens, and a request whose slot is out of range."""
    rng = np.random.default_rng(2)
    chan_offset, num_slots, max_num_seqs = 128, 12, 10
    width = chan_offset + channels
    reqs = _BLOCK_REQS if num_tokens > 256 else _CONV_REQS
    reqs = reqs + [Req(0, 2)]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    state_indices[2] = num_slots
    args = (
        _bf16(rng, (num_tokens, channels)),
        _bf16(rng, (num_slots, _KERNEL - 1, width)),
        jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32),
        None if heads is None else _bf16(rng, (num_tokens, heads, _KERNEL)),
        jnp.asarray(state_indices),
        jnp.asarray(qsl),
        jnp.asarray(dist),
        jnp.asarray(seq_lens),
    )
    want_y, want_pool = jax.jit(
        functools.partial(sconv.ragged_short_conv, chan_offset=chan_offset)
    )(*args)
    y, pool = jax.jit(
        functools.partial(_CONV_IMPLS["kernel"], chan_offset=chan_offset)
    )(*args)
    np.testing.assert_array_equal(
        np.asarray(pool).view(np.uint16), np.asarray(want_pool).view(np.uint16)
    )
    # Bit-exact on TPU; the CPU interpreter may contract a multiply-add.
    np.testing.assert_allclose(_f64(y), _f64(want_y), rtol=2**-7, atol=1e-6)
    assert not np.any(_f64(y[qsl[-1] :])), "padded tokens must return zeros"


@pytest.mark.parametrize("odd_slot", ["out_of_range", "negative", "shared"])
@pytest.mark.parametrize(
    "heads,channels,num_slots",
    [
        (None, 4608, 12),
        (2, 256, 12),
        (None, 200, 12),
        # Pools large enough to split the stream into two channel blocks.
        (None, 4608, 200),
        (2, 4608, 200),
    ],
    ids=str,
)
def test_short_conv_kernel_decode_step(
    odd_slot: str, heads: int | None, channels: int, num_slots: int
) -> None:
    """A decode step at the served widths, against the reference, with and
    without one request whose slot the decode path cannot take (it is out of
    range, negative, or another request's)."""
    rng = np.random.default_rng(4)
    chan_offset, max_num_seqs, num_tokens = 128, 10, 16
    reqs = [Req(9, 1)] * 6 + [Req(0, 1), Req(2, 1)]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    conv = jax.jit(_CONV_IMPLS["kernel"], static_argnames="chan_offset")
    ref = jax.jit(sconv.ragged_short_conv, static_argnames="chan_offset")
    odd = {"out_of_range": num_slots, "negative": -1, "shared": state_indices[1]}
    for slot in (None, odd[odd_slot]):
        indices = state_indices.copy()
        if slot is not None:
            indices[5] = slot
        args = (
            _bf16(rng, (num_tokens, channels)),
            _bf16(rng, (num_slots, _KERNEL - 1, chan_offset + channels)),
            jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32),
            None if heads is None else _bf16(rng, (num_tokens, heads, _KERNEL)),
            jnp.asarray(indices),
            jnp.asarray(qsl),
            jnp.asarray(dist),
            jnp.asarray(seq_lens),
        )
        want_y, want_pool = ref(*args, chan_offset=chan_offset)
        y, pool = conv(*args, chan_offset=chan_offset)
        if slot is None or odd_slot != "shared":  # the reference keeps the first
            np.testing.assert_array_equal(
                np.asarray(pool).view(np.uint16), np.asarray(want_pool).view(np.uint16)
            )
        np.testing.assert_allclose(_f64(y), _f64(want_y), rtol=2**-7, atol=1e-6)
        assert not np.any(_f64(y[len(reqs) :])), "padded tokens must return zeros"


@pytest.mark.parametrize(
    "reqs,num_tokens",
    [
        ([Req(9, 1)] * 6 + [Req(0, 1), Req(2, 1)], 16),  # decode: the chain
        ([Req(9, 1)] * 6 + [Req(0, 3)], 16),  # a prefill row: calls write
        ([Req(9, 1)] * 6 + [Req(0, 1)], 128),  # no decode path: plain calls
    ],
    ids=["decode", "mixed", "unchained"],
)
@pytest.mark.parametrize("heads", [None, 2], ids=["static", "dynamic"])
def test_short_conv_chain_matches_separate_calls(
    reqs: list[Req], num_tokens: int, heads: int | None
) -> None:
    """Three streams of one pool as a chain (the first prefetches the
    second's rows and defers its own, the second continues, the last writes)
    give the outputs and pool of three separate calls."""
    rng = np.random.default_rng(6)
    widths, num_slots, max_num_seqs = (256, 512, 512), 12, 10
    offsets = (0, 256, 768)
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    xs = [_bf16(rng, (num_tokens, c)) for c in widths]
    taps = [jnp.asarray(rng.standard_normal((_KERNEL, c)), jnp.float32) for c in widths]
    dyn = None if heads is None else _bf16(rng, (num_tokens, heads, _KERNEL))
    pool = _bf16(rng, (num_slots, _KERNEL - 1, sum(widths)))
    meta = tuple(jnp.asarray(a) for a in (state_indices, qsl, dist, seq_lens))

    @jax.jit
    def separate(pool):
        ys = []
        for i, (x, t, offset) in enumerate(zip(xs, taps, offsets, strict=True)):
            y, pool = short_conv.short_conv(
                x, pool, t, dyn if i == 0 else None, *meta,
                chan_offset=offset, interpret=True,
            )  # fmt: skip
            ys.append(y)
        return ys, pool

    @jax.jit
    def chained(pool):
        conv = functools.partial(
            short_conv.short_conv_chained, state_indices=meta[0],
            query_start_loc=meta[1], request_distribution=meta[2],
            seq_lens=meta[3], widest=max(widths), interpret=True,
        )  # fmt: skip
        y0, pool, new0, rows1 = conv(
            xs[0], pool, taps[0], dyn, chan_offset=offsets[0],
            prefetch=(offsets[1], widths[1]), defer=True,
        )  # fmt: skip
        y1, pool, new1, rows2 = conv(
            xs[1], pool, taps[1], None, chan_offset=offsets[1], rows=rows1,
            flush=(new0, offsets[0]), prefetch=(offsets[2], widths[2]), defer=True,
        )  # fmt: skip
        y2, pool, _, _ = conv(
            xs[2], pool, taps[2], None, chan_offset=offsets[2], rows=rows2,
            flush=(new1, offsets[1]),
        )  # fmt: skip
        return [y0, y1, y2], pool

    want_ys, want_pool = separate(pool)
    ys, got_pool = chained(pool)
    np.testing.assert_array_equal(
        np.asarray(got_pool).view(np.uint16), np.asarray(want_pool).view(np.uint16)
    )
    for y, want in zip(ys, want_ys, strict=True):
        np.testing.assert_array_equal(_f64(y), _f64(want))


@pytest.mark.parametrize("impl", list(_CONV_IMPLS))
@pytest.mark.parametrize("heads", [None, 1], ids=["static", "dynamic"])
def test_short_conv_adjacent_streams_in_one_call(heads: int | None, impl: str) -> None:
    """Two streams with adjacent channels (the key and value convs) give the
    same outputs and state in one call over both as in two calls."""
    rng = np.random.default_rng(3)
    channels, num_slots, max_num_seqs, num_tokens = 128, 12, 10, 48
    reqs = _CONV_REQS
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    meta = tuple(map(jnp.asarray, (state_indices, qsl, dist, seq_lens)))
    pool = _bf16(rng, (num_slots, _KERNEL - 1, 2 * channels + 64))
    xs = [_bf16(rng, (num_tokens, channels)) for _ in range(2)]
    taps = [
        jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
        for _ in range(2)
    ]
    dyns = [
        None if heads is None else _bf16(rng, (num_tokens, heads, _KERNEL))
        for _ in range(2)
    ]
    conv = jax.jit(_CONV_IMPLS[impl], static_argnames="chan_offset")
    y_k, two = conv(xs[0], pool, taps[0], dyns[0], *meta, chan_offset=0)
    y_v, two = conv(xs[1], two, taps[1], dyns[1], *meta, chan_offset=channels)
    y, one = conv(
        jnp.concatenate(xs, 1),
        pool,
        jnp.concatenate(taps, 1),
        None if heads is None else jnp.concatenate(dyns, 1),
        *meta,
        chan_offset=0,
    )
    np.testing.assert_array_equal(
        np.asarray(one).view(np.uint16), np.asarray(two).view(np.uint16)
    )
    np.testing.assert_allclose(
        _f64(y), _f64(jnp.concatenate([y_k, y_v], 1)), rtol=2**-7, atol=1e-6
    )


# Requests whose rows cross shard boundaries of 8 rows (tp 4, 32 tokens): a
# 2-row request across one, a 9-row request across two, decodes in shard 0.
_SHARDED_CONV_REQS = [
    Req(5, 1),
    Req(0, 1),
    Req(2, 1),
    Req(4, 6),
    Req(1, 2),
    Req(7, 3),
    Req(0, 9),
    Req(3, 2),
]


@pytest.mark.parametrize("tp_size", [4, 16])
def test_sharded_conv_kernel_matches_reference(tp_size: int, monkeypatch) -> None:
    """``sharded_short_conv``'s rows from ``kernels/sharded_conv.py``
    (interpreted) against its XLA path, every rank, with requests that start
    inside a shard, carry state, span shards and leave padding."""
    monkeypatch.setattr(
        sconv.sharded_conv,
        "sharded_conv_rows",
        functools.partial(sharded_conv.sharded_conv_rows, interpret=True),
    )
    rng = np.random.default_rng(5)
    channels, chan_offset, width, num_slots = 256, 64, 384, 12
    max_num_seqs, num_tokens = 10, 32 * tp_size
    lens = [1, 1, 1, 9, num_tokens - 30, 5]
    qsl = np.full(max_num_seqs + 1, sum(lens), np.int32)
    qsl[: len(lens) + 1] = np.cumsum([0, *lens])
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[: len(lens)] = np.asarray(lens) + np.asarray([7, 0, 3, 2, 40, 0])
    dist = np.array([0, 0, len(lens)], np.int32)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(lens)] = rng.permutation(num_slots)[: len(lens)]
    meta = tuple(map(jnp.asarray, (state_indices, qsl, dist, seq_lens)))
    pool = _bf16(rng, (num_slots, _KERNEL - 1, width))
    x = _bf16(rng, (num_tokens, channels))
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
    exchanged = sconv.exchange_rows(
        x, meta[1], meta[2], tp_size=tp_size, history=_KERNEL - 1
    )
    sharded = jax.jit(
        sconv.sharded_short_conv,
        static_argnames=("tp_size", "chan_offset", "kernel"),
    )
    for r, shard in enumerate(jnp.split(x, tp_size)):
        args = (shard, exchanged, pool, taps, *meta, jnp.asarray([r], jnp.int32))
        want_y, want_pool = sharded(
            *args, tp_size=tp_size, chan_offset=chan_offset, kernel=False
        )
        y, new_pool = sharded(
            *args, tp_size=tp_size, chan_offset=chan_offset, kernel=True
        )
        np.testing.assert_array_equal(
            np.asarray(new_pool).view(np.uint16),
            np.asarray(want_pool).view(np.uint16),
        )
        # Bitwise on TPU; the interpreter's fp32 contractions may move a value
        # across one bf16 rounding boundary.
        np.testing.assert_allclose(_f64(y), _f64(want_y), rtol=2**-7, atol=0)


@pytest.mark.parametrize("tp_size", [2, 4, 16])
@pytest.mark.parametrize("num_reqs", [8, 4], ids=["full", "padded"])
def test_sharded_short_conv_matches_full(tp_size: int, num_reqs: int) -> None:
    """Each rank's shard convolved with the summed exchange rows of the
    ranks' partial sums (or of their complete shards) equals its rows of the
    unsharded conv (the reference, and so the kernel), and every rank writes
    the unsharded pool.
    At tp 16 a shard (2 rows) is shorter than the history, so a lag reads two
    shards back."""
    rng = np.random.default_rng(4)
    channels, chan_offset, width, num_slots = 16, 8, 40, 12
    max_num_seqs, num_tokens = 10, 32
    reqs = _SHARDED_CONV_REQS[:num_reqs]
    qsl, seq_lens, dist = _metadata(reqs, max_num_seqs)
    state_indices = np.zeros(max_num_seqs, np.int32)
    state_indices[: len(reqs)] = rng.permutation(num_slots)[: len(reqs)]
    meta = tuple(map(jnp.asarray, (state_indices, qsl, dist, seq_lens)))
    pool = _bf16(rng, (num_slots, _KERNEL - 1, width))
    x = _bf16(rng, (num_tokens, channels))
    taps = jnp.asarray(rng.standard_normal((_KERNEL, channels)), jnp.float32)
    full = jax.jit(sconv.ragged_short_conv, static_argnames="chan_offset")
    expected_y, expected_pool = full(
        x, pool, taps, None, *meta, chan_offset=chan_offset
    )

    shards = jnp.split(x, tp_size)
    ranks = [jnp.asarray([r], jnp.int32) for r in range(tp_size)]
    # Partial sums that add up to x exactly: half of every row on each of two
    # ranks (halving is exact in bf16 here), zero on the others.
    half = x * jnp.asarray(0.5, x.dtype)
    partials = [half, half] + [jnp.zeros_like(x)] * (tp_size - 2)
    exchange = jax.jit(sconv.exchange_rows, static_argnames=("tp_size", "history"))
    exchanged = sum(
        exchange(p, meta[1], meta[2], tp_size=tp_size, history=_KERNEL - 1)
        for p in partials
    )
    # The same rows from complete shards: each rank fills the rows it owns.
    shard_exchange = jax.jit(
        sconv.shard_exchange_rows, static_argnames=("tp_size", "history")
    )
    from_shards = sum(
        shard_exchange(s, meta[1], meta[2], r, tp_size=tp_size, history=_KERNEL - 1)
        for s, r in zip(shards, ranks, strict=True)
    )
    np.testing.assert_array_equal(
        np.asarray(from_shards).view(np.uint16),
        np.asarray(exchanged).view(np.uint16),
    )
    sharded = jax.jit(
        sconv.sharded_short_conv, static_argnames=("tp_size", "chan_offset")
    )
    ys = []
    for s, r in zip(shards, ranks, strict=True):
        y, new_pool = sharded(
            s, exchanged, pool, taps, *meta, r, tp_size=tp_size, chan_offset=chan_offset
        )
        np.testing.assert_array_equal(
            np.asarray(new_pool).view(np.uint16),
            np.asarray(expected_pool).view(np.uint16),
        )
        ys.append(y)
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(ys)).view(np.uint16),
        np.asarray(expected_y).view(np.uint16),
    )


@pytest.mark.parametrize("tp_size", [4, 16])
@pytest.mark.parametrize("num_reqs", [8, 4], ids=["full", "padded"])
def test_exchange_rows_reads_permuted_blocks(tp_size: int, num_reqs: int) -> None:
    """A partial whose row blocks a device-sorted collective permuted gives,
    with the blocks' positions, the exchange rows of the partial in rank order
    (bit for bit); without them it does not (the check can fail). At tp 16 a
    shard (2 rows) is shorter than the history, so halos cross blocks."""
    rng = np.random.default_rng(7)
    max_num_seqs, num_tokens, channels = 10, 32, 16
    qsl, _, dist = _metadata(_SHARDED_CONV_REQS[:num_reqs], max_num_seqs)
    qsl, dist = jnp.asarray(qsl), jnp.asarray(dist)
    partial = _bf16(rng, (num_tokens, channels))
    positions = rng.permutation(tp_size).astype(np.int32)
    blocks = np.asarray(partial).reshape(tp_size, -1, channels)
    permuted = np.empty_like(blocks)
    permuted[positions] = blocks  # shard r's rows at block positions[r]
    permuted = jnp.asarray(permuted.reshape(num_tokens, channels))
    exchange = jax.jit(sconv.exchange_rows, static_argnames=("tp_size", "history"))
    kw = dict(tp_size=tp_size, history=_KERNEL - 1)
    want = exchange(partial, qsl, dist, **kw)
    got = exchange(permuted, qsl, dist, block_positions=jnp.asarray(positions), **kw)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )
    blind = exchange(permuted, qsl, dist, **kw)
    assert not np.array_equal(np.asarray(blind), np.asarray(want))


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


def _attn_res_norm_inputs(rows, num_blocks, num_queries, num_last, hidden=4608):
    """Sources whose RMS grows with depth, as the residual stream's does."""
    rng = np.random.default_rng(100 * num_blocks + 10 * num_queries + num_last)
    scales = np.geomspace(1.0, 30.0, num_blocks + num_last)
    sources = [_bf16(rng, (rows, hidden), s) for s in scales]
    queries = jnp.asarray(
        rng.standard_normal((num_queries, hidden)) * 0.05, jnp.float32
    )
    num_outputs = 3 if num_queries == 3 else 1
    weights = [_bf16(rng, (hidden,), 0.2) + 1 for _ in range(num_outputs)]
    return sources[:num_blocks], sources[num_blocks:], queries, weights


def _attn_res_norm_reference(blocks, last, queries, weights, eps=1e-6):
    """float64 ``rms_norm(block_attn_res(...), w)`` per weight."""
    sources = [_f64(b) for b in blocks] + [sum(_f64(x) for x in last)]
    mixes = reference.block_attn_res(sources, np.asarray(queries), eps)
    outs = []
    for o, w in enumerate(weights):
        x = mixes[o if len(mixes) > 1 else 0]
        outs.append(x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * _f64(w))
    return outs


def _assert_bf16_close(got: jax.Array, want: np.ndarray) -> None:
    # bf16 outputs: a reduction order other than the reference's may move a
    # value across one rounding boundary.
    np.testing.assert_allclose(_f64(got), want, rtol=2**-8, atol=1e-5)


@pytest.mark.parametrize(
    "rows,hidden", [(16, 4608), (32, 4608), (16, 384), (128, 4608), (48, 384)], ids=str
)
@pytest.mark.parametrize("num_blocks", [0, 1, 4, 8])
@pytest.mark.parametrize(
    "num_queries,num_last", [(1, 1), (3, 1), (1, 2)], ids=["local", "global", "moe"]
)
def test_attn_res_norm_kernel(
    rows: int, hidden: int, num_blocks: int, num_queries: int, num_last: int
) -> None:
    """The fused kernel (interpreted) against the float64 mix and norm, for a
    local, a global and an MoE layer input; decode rows in one block, more
    rows on the row-tile grid."""
    blocks, last, queries, weights = _attn_res_norm_inputs(
        rows, num_blocks, num_queries, num_last, hidden
    )
    outs, inv_rms = attn_res_norm.attn_res_norm(
        blocks, last, queries, weights, eps=1e-6, last_inv_rms=True, interpret=True
    )
    want = _attn_res_norm_reference(blocks, last, queries, weights)
    assert len(outs) == len(weights)
    for out, exp in zip(outs, want, strict=True):
        assert out.dtype == jnp.bfloat16 and out.shape == (rows, hidden)
        _assert_bf16_close(out, exp)
    # Every source's inverse RMS, on every lane of its row.
    sources = [*blocks, sum(x.astype(jnp.float32) for x in last)]
    assert len(inv_rms) == len(sources)
    for r, src in zip(inv_rms, sources, strict=True):
        assert r.shape == (rows, attn_res_norm.INV_RMS_LANES)
        want_r = 1 / np.sqrt((_f64(src) ** 2).mean(-1, keepdims=True) + 1e-6)
        np.testing.assert_allclose(_f64(r), np.broadcast_to(want_r, r.shape), rtol=1e-5)


@pytest.mark.parametrize("num_blocks", [0, 1, 4, 8])
@pytest.mark.parametrize(
    "num_queries,num_last", [(1, 1), (3, 1), (1, 2)], ids=["local", "global", "moe"]
)
def test_attn_res_norm_cached_inv_rms_is_bitwise(
    num_blocks: int, num_queries: int, num_last: int
) -> None:
    """A block-boundary layer's two mixes: the attention input (blocks, h)
    returns h's inverse RMS, and the MoE input (blocks + [h]) given every
    block's is bitwise the call that computes them all."""
    blocks, last, queries, weights = _attn_res_norm_inputs(
        32, num_blocks + 1, num_queries, num_last
    )
    *blocks, h = blocks
    kernel = functools.partial(attn_res_norm.attn_res_norm, eps=1e-6, interpret=True)
    _, inv_rms = kernel(blocks, [h], queries[:1], weights[:1], last_inv_rms=True)
    want, want_rms = kernel([*blocks, h], last, queries, weights)
    got, got_rms = kernel([*blocks, h], last, queries, weights, block_inv_rms=inv_rms)
    assert not got_rms
    for x, y in zip([*want, *want_rms], [*got, *inv_rms], strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # The cached values are used: another block's makes a different mix.
    swapped = [inv_rms[-1], *inv_rms[1:-1], inv_rms[0]] if num_blocks else inv_rms
    bad, _ = kernel([*blocks, h], last, queries, weights, block_inv_rms=swapped)
    assert num_blocks == 0 or not np.array_equal(
        np.asarray(bad[0]), np.asarray(want[0])
    )


@pytest.mark.parametrize("rows", [48, 128])
@pytest.mark.parametrize(
    "num_queries,num_last", [(1, 1), (3, 1), (1, 2)], ids=["local", "global", "moe"]
)
def test_attn_res_norm_grid_is_bitwise_the_decode_block(
    rows: int, num_queries: int, num_last: int
) -> None:
    """A row-tile grid call computes each row as the decode block call of 16 of
    its rows does: rows are independent and run the same instructions."""
    blocks, last, queries, weights = _attn_res_norm_inputs(
        rows, 4, num_queries, num_last
    )
    kernel = functools.partial(attn_res_norm.attn_res_norm, eps=1e-6, interpret=True)
    _, inv_rms = kernel(
        blocks[:2], [blocks[2]], queries[:1], weights[:1], last_inv_rms=True
    )
    got = kernel(blocks, last, queries, weights, block_inv_rms=inv_rms)
    for start in range(0, rows, 16):
        piece = slice(start, start + 16)
        want = kernel(
            [b[piece] for b in blocks],
            [x[piece] for x in last],
            queries,
            weights,
            block_inv_rms=[r[piece] for r in inv_rms],
        )
        for x, y in zip([*want[0], *want[1]], [*got[0], *got[1]], strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y)[piece])


@pytest.mark.parametrize(
    "fault", ["drop_last_term", "drop_block", "unit_norm_weight", "swap_queries"]
)
def test_attn_res_norm_kernel_tolerance_catches_faults(fault: str) -> None:
    """The tolerance of ``test_attn_res_norm_kernel`` rejects a kernel fed the
    wrong operands."""
    blocks, last, queries, weights = _attn_res_norm_inputs(32, 4, 3, 1)
    if fault == "drop_last_term":
        blocks, last, queries, weights = _attn_res_norm_inputs(32, 4, 1, 2)
    want = _attn_res_norm_reference(blocks, last, queries, weights)
    if fault == "drop_last_term":
        last = last[:1]
    elif fault == "drop_block":
        blocks = blocks[1:]
    elif fault == "unit_norm_weight":
        weights = [jnp.ones_like(w) for w in weights]
    else:
        queries = queries[::-1]
    outs, _ = attn_res_norm.attn_res_norm(
        blocks, last, queries, weights, eps=1e-6, interpret=True
    )
    with pytest.raises(AssertionError):
        _assert_bf16_close(outs[0], want[0])


@pytest.mark.parametrize(
    "rows, num_blocks, num_queries, num_last, cached",
    [(128, 1, 1, 1, False), (128, 4, 1, 2, True), (64, 8, 3, 1, True)],
    ids=["one-block", "moe", "global"],
)
def test_attn_res_split_matches_one_call(
    rows: int, num_blocks: int, num_queries: int, num_last: int, cached: bool
) -> None:
    """A mix as ``attn_res_prefix`` of its blocks and ``attn_res_norm_prefixed``
    of the last source (interpreted) against the float64 mix and norm, within
    the one-call kernel's tolerance; inverse RMS as the one call returns them."""
    blocks, last, queries, weights = _attn_res_norm_inputs(
        rows, num_blocks + 1, num_queries, num_last
    )
    *blocks, _ = blocks
    kernel = functools.partial(attn_res_norm.attn_res_norm, eps=1e-6, interpret=True)
    inv_rms = []
    if cached:
        _, inv_rms = kernel(
            blocks[:-1], [blocks[-1]], queries[:1], weights[:1], last_inv_rms=True
        )
    mixes, lses, prefix_rms = attn_res_norm.attn_res_prefix(
        blocks, [queries], eps=1e-6, block_inv_rms=inv_rms, interpret=True
    )
    outs, last_rms = attn_res_norm.attn_res_norm_prefixed(
        (mixes, lses), last, queries, weights, eps=1e-6, last_inv_rms=True,
        interpret=True,
    )  # fmt: skip
    want = _attn_res_norm_reference(blocks, last, queries, weights)
    for out, exp in zip(outs, want, strict=True):
        assert out.dtype == jnp.bfloat16 and out.shape == (rows, 4608)
        _assert_bf16_close(out, exp)
    one_call, want_rms = kernel(
        blocks, last, queries, weights, block_inv_rms=inv_rms, last_inv_rms=True
    )
    for x, y in zip([*prefix_rms, *last_rms], want_rms, strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # Interpreted, the merge's rounding lands on the one call's bf16 outputs.
    for x, y in zip(outs, one_call, strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_attn_res_prefix_query_arrays_are_independent() -> None:
    """One prefix call for a layer's two mixes (input and MoE queries) is
    bitwise the two calls of one query array each."""
    blocks, _, queries, _ = _attn_res_norm_inputs(128, 4, 3, 1)
    moe_query = queries[:1] * 0.7
    prefix = functools.partial(attn_res_norm.attn_res_prefix, eps=1e-6, interpret=True)
    mixes, lses, _ = prefix(blocks, [queries, moe_query])
    mixes_in, lses_in, _ = prefix(blocks, [queries])
    mixes_moe, lses_moe, _ = prefix(blocks, [moe_query])
    for x, y in zip(
        [*mixes, *lses], [*mixes_in, *mixes_moe, *lses_in, *lses_moe], strict=True
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("fault", ["drop_block", "zero_lse"])
def test_attn_res_split_tolerance_catches_faults(fault: str) -> None:
    """The tolerance rejects a prefix missing a block and a prefix whose
    log-sum-exps are lost (blocks and last source misweighted)."""
    blocks, last, queries, weights = _attn_res_norm_inputs(128, 5, 1, 1)
    *blocks, _ = blocks
    want = _attn_res_norm_reference(blocks, last, queries, weights)
    prefix_blocks = blocks[1:] if fault == "drop_block" else blocks
    mixes, lses, _ = attn_res_norm.attn_res_prefix(
        prefix_blocks, [queries], eps=1e-6, interpret=True
    )
    if fault == "zero_lse":
        lses = [jnp.zeros_like(x) for x in lses]
    outs, _ = attn_res_norm.attn_res_norm_prefixed(
        (mixes, lses), last, queries, weights, eps=1e-6, interpret=True
    )
    with pytest.raises(AssertionError):
        _assert_bf16_close(outs[0], want[0])


# --- decode q / relative-state / sink projection ------------------------------

_QRS_DIMS = dict(num_heads=3, head_dim=_HEAD_DIM, d_rel=16)
_QRS_CLIPS = dict(qk_clip=22.627416997969522, rel_clip=8.0)


def _q_rel_sink_inputs(rows: int, with_tau: bool, hidden: int = 4608):
    """The three projections ([out, in], as checkpointed) and the scales of a
    model-geometry rank, sized so each clip binds on some rows of some heads:
    head norms ~ 11 * (1, 2, 3) against qk_clip, ~ 4 * (1, 2, 3) against
    rel_clip."""
    rng = np.random.default_rng(rows + with_tau)
    heads, head_dim, d_rel = _QRS_DIMS.values()
    x = rng.standard_normal((rows, hidden)) * rng.uniform(0.5, 1.5, (rows, 1))
    head_scale = np.arange(1.0, heads + 1)[:, None]
    return dict(
        x=jnp.asarray(x, jnp.bfloat16),
        wq=_bf16(rng, (heads * head_dim, hidden), hidden**-0.5),
        wr=_bf16(rng, (heads * d_rel, hidden), hidden**-0.5),
        ws=_bf16(rng, (heads, hidden), 4 * hidden**-0.5),
        q_scale=jnp.asarray(
            head_scale * rng.uniform(0.7, 1.3, (heads, head_dim)), jnp.bfloat16
        ),
        r_scale=jnp.asarray(
            head_scale * rng.uniform(0.7, 1.3, (heads, d_rel)), jnp.bfloat16
        ),
        tau=jnp.asarray(1 + 0.6 * rng.uniform(size=rows), jnp.float32)
        if with_tau
        else None,
    )


def _q_rel_sink_stacked(wq, wr, ws, q_scale, r_scale):
    """The kernel's weight and scale row, as the model stacks them at load."""
    q_start, rel_start, sink_start, width = q_rel_sink.stacked_columns(
        *_QRS_DIMS.values()
    )
    weight = jnp.zeros((wq.shape[1], width), jnp.bfloat16)
    scale = jnp.zeros((1, width), jnp.float32)
    for start, w in ((q_start, wq), (rel_start, wr), (sink_start, ws)):
        weight = weight.at[:, start : start + w.shape[0]].set(w.T)
    for start, s in ((q_start, q_scale.reshape(-1)), (rel_start, r_scale.reshape(-1))):
        scale = scale.at[0, start : start + s.size].set(s.astype(jnp.float32))
    scale = scale.at[0, sink_start : sink_start + ws.shape[0]].set(1.0)
    return weight, scale


def _q_rel_sink_reference(x, wq, wr, ws, q_scale, r_scale, tau):
    """float64 q and ``rel | sink`` of ``Inkling2Attention.forward``."""
    rows = x.shape[0]
    heads = q_scale.shape[0]

    def clip(v, scale, threshold):
        v = v.reshape(rows, heads, -1) * _f64(scale)
        norm = np.sqrt((v * v).sum(-1, keepdims=True))
        v = v * np.minimum(threshold / (norm + 1e-6), 1.0)
        return v * (1.0 if tau is None else _f64(tau)[:, None, None])

    x = _f64(x)
    q = clip(x @ _f64(wq).T, q_scale, _QRS_CLIPS["qk_clip"])
    rel = clip(x @ _f64(wr).T, r_scale, _QRS_CLIPS["rel_clip"])
    rel_sink = np.concatenate([rel.reshape(rows, -1), x @ _f64(ws).T], axis=1)
    return q.reshape(rows, 1, -1), rel_sink[:, None]


def _q_rel_sink_kernel(x, wq, wr, ws, q_scale, r_scale, tau):
    weight, scale = _q_rel_sink_stacked(wq, wr, ws, q_scale, r_scale)
    return q_rel_sink.q_rel_sink(
        x,
        weight,
        scale,
        None if tau is None else tau[None],
        **_QRS_DIMS,
        **_QRS_CLIPS,
        interpret=True,
    )


def _assert_rows_close(got: jax.Array, want: np.ndarray) -> None:
    # Each row's worst error against its largest value: the outputs' bf16
    # rounding, at most ~2**-8 of the row's largest value.
    err = np.abs(_f64(got) - want).max(-1) / np.abs(want).max(-1)
    assert err.max() < 2**-6, err.max()


@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("with_tau", [False, True], ids=["local", "global"])
def test_q_rel_sink_kernel(rows: int, with_tau: bool) -> None:
    """The decode projection kernel (interpreted) against the float64 q and
    ``rel | sink`` of a local and a global layer."""
    inputs = _q_rel_sink_inputs(rows, with_tau)
    q, rel_sink = _q_rel_sink_kernel(**inputs)
    want_q, want_rel_sink = _q_rel_sink_reference(**inputs)
    assert q.dtype == rel_sink.dtype == jnp.float32
    assert q.shape == want_q.shape and rel_sink.shape == want_rel_sink.shape
    _assert_rows_close(q, want_q)
    _assert_rows_close(rel_sink, want_rel_sink)
    # rel and sink hold bf16 values, as the attention kernel's bias reads them.
    np.testing.assert_array_equal(rel_sink, rel_sink.astype(jnp.bfloat16))


@pytest.mark.parametrize(
    "fault", ["unit_q_scale", "rel_heads_shifted", "q_heads_swapped", "no_tau"]
)
def test_q_rel_sink_kernel_tolerance_catches_faults(fault: str) -> None:
    """The tolerance of ``test_q_rel_sink_kernel`` rejects a kernel fed the
    wrong operands: q without its scale, relative-state heads shifted one
    lane off, q heads in the wrong order, a global layer without tau."""
    inputs = _q_rel_sink_inputs(32, with_tau=True)
    want_q, want_rel_sink = _q_rel_sink_reference(**inputs)
    if fault == "unit_q_scale":
        inputs["q_scale"] = jnp.ones_like(inputs["q_scale"])
    elif fault == "rel_heads_shifted":
        inputs["wr"] = jnp.roll(inputs["wr"], 1, axis=0)
    elif fault == "q_heads_swapped":
        inputs["q_scale"] = inputs["q_scale"][::-1]
    else:
        inputs["tau"] = None
    got = dict(zip(("q", "rel_sink"), _q_rel_sink_kernel(**inputs), strict=True))
    want = {"q": want_q, "rel_sink": want_rel_sink}
    targets = {
        "unit_q_scale": ["q"],
        "rel_heads_shifted": ["rel_sink"],
        "q_heads_swapped": ["q"],
        "no_tau": ["q", "rel_sink"],
    }[fault]
    for output in targets:
        with pytest.raises(AssertionError):
            _assert_rows_close(got[output], want[output])


# --- sequence-parallel q send buffer ------------------------------------------


def _q_send_inputs(rows: int, size: int, heads: int, hidden: int = 4608):
    """x, the q projection ([in, out], as the linear method flips it) and the
    per-head scale of a sequence-parallel step, sized so the clip binds on
    some heads (head norms ~ 11 * (1, 2, 3) against qk_clip)."""
    rng = np.random.default_rng(rows + size)
    x = rng.standard_normal((rows, hidden)) * rng.uniform(0.5, 1.5, (rows, 1))
    head_scale = np.tile(np.arange(1.0, 4.0), -(-heads // 3))[:heads, None]
    scale = 11 * head_scale * rng.uniform(0.7, 1.3, (heads, _HEAD_DIM))
    return (
        jnp.asarray(x, jnp.bfloat16),
        _bf16(rng, (hidden, heads * _HEAD_DIM), hidden**-0.5),
        jnp.asarray(scale, jnp.bfloat16),
    )


def _q_send_reference(x, weight, scale, size: int) -> np.ndarray:
    """float64 ``l2_clip(x @ weight, qk_clip, scale)`` in the send layout of
    ``Inkling2Attention.forward_token_shard``."""
    rows, heads = x.shape[0], scale.shape[0]
    v = (_f64(x) @ _f64(weight)).reshape(rows, heads, -1) * _f64(scale)
    norm = np.sqrt((v * v).sum(-1, keepdims=True))
    v = v * np.minimum(_QRS_CLIPS["qk_clip"] / (norm + 1e-6), 1.0)
    return v.reshape(rows, size, -1).transpose(1, 0, 2)


def _q_send_kernel(x, weight, scale, size: int, block_ranks: int = 2) -> jax.Array:
    return q_send.q_send(
        x, weight, scale, size=size, qk_clip=_QRS_CLIPS["qk_clip"],
        block_ranks=block_ranks, interpret=True,
    )  # fmt: skip


def _assert_send_close(got: jax.Array, want: np.ndarray) -> None:
    # Each (block, row)'s worst error against its largest value: one bf16
    # rounding, at most ~2**-8.
    err = np.abs(_f64(got) - want).max(-1) / np.abs(want).max(-1)
    assert err.max() < 2**-7, err.max()


@pytest.mark.parametrize(
    "rows, size, heads, block_ranks",
    [(32, 16, 48, 2), (16, 16, 48, 1), (48, 4, 12, 2), (32, 3, 9, 2)],
)
def test_q_send_kernel(rows: int, size: int, heads: int, block_ranks: int) -> None:
    """The q send kernel (interpreted) against the float64 clipped q in the
    send layout, at the model's TP16 geometry and others (a block count that
    does not divide the ranks runs one rank a step)."""
    x, weight, scale = _q_send_inputs(rows, size, heads)
    got = _q_send_kernel(x, weight, scale, size, block_ranks)
    assert got.shape == (size, rows, heads * _HEAD_DIM // size)
    assert got.dtype == jnp.bfloat16
    _assert_send_close(got, _q_send_reference(x, weight, scale, size))


@pytest.mark.parametrize("fault", ["unit_scale", "heads_swapped", "ranks_rolled"])
def test_q_send_kernel_tolerance_catches_faults(fault: str) -> None:
    """The tolerance of ``test_q_send_kernel`` rejects q without its scale,
    heads in the wrong order and blocks sent to the wrong ranks."""
    x, weight, scale = _q_send_inputs(32, 16, 48)
    want = _q_send_reference(x, weight, scale, 16)
    if fault == "unit_scale":
        got = _q_send_kernel(x, weight, jnp.ones_like(scale), 16)
    elif fault == "heads_swapped":
        got = _q_send_kernel(x, weight, scale[::-1], 16)
    else:
        got = jnp.roll(_q_send_kernel(x, weight, scale, 16), 1, axis=0)
    with pytest.raises(AssertionError):
        _assert_send_close(got, want)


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

        conv = functools.partial(
            sconv.inkling2_short_conv_chain, pool=pool,
            state_indices=torch.empty(seqs, dtype=torch.int32), widest=32, **meta,
        )  # fmt: skip
        taps = torch.empty(_KERNEL, 16)
        for dyn in (None, torch.empty(t, 2, _KERNEL)):
            y, new_rows, rows = conv(
                x[:, :16], taps=taps, dyn_taps=dyn, prefetch=(16, 16),
                chan_offset=0,
            )  # fmt: skip
            assert y.shape == (t, 16) and new_rows.shape == (_KERNEL - 1, 5, 16)
            y, new_rows, rows = conv(
                x[:, :16], taps=taps, rows=rows, flush=(new_rows, 0),
                prefetch=(32, 32), chan_offset=16,
            )  # fmt: skip
            assert rows.shape == (_KERNEL - 1, 5, 32)
            y, *rest = conv(
                x, taps=torch.empty(_KERNEL, 32), rows=rows, flush=(new_rows, 16),
                chan_offset=32,
            )  # fmt: skip
            assert y.shape == x.shape and rest == [None, None]

        send = head_exchange.q_send(
            torch.empty(t, 4608, dtype=torch.bfloat16),
            torch.empty(4608, 6 * _HEAD_DIM, dtype=torch.bfloat16),
            torch.empty(6, _HEAD_DIM, dtype=torch.bfloat16), size=2, qk_clip=1.0,
        )  # fmt: skip
        assert send.shape == (2, t, 3 * _HEAD_DIM) and send.dtype == torch.bfloat16

        heads = torch.empty(4, t, 8, dtype=torch.bfloat16)
        gate = torch.empty(t, 32, dtype=torch.bfloat16)
        for flipped in (True, False):
            weight = torch.empty((32, 24) if flipped else (24, 32))
            out = head_exchange.gated_head_output(heads, gate, weight, flipped)
            assert out.shape == (t, 24) and out.dtype == heads.dtype

        tp_size, rank = 4, torch.empty(1, dtype=torch.int32)
        shard = torch.empty(t // tp_size, 32, dtype=torch.bfloat16)
        exchanged = sconv.inkling2_exchange_rows(
            x, query_start_loc=meta["query_start_loc"],
            request_distribution=meta["request_distribution"],
            tp_size=tp_size, history=_KERNEL - 1,
        )  # fmt: skip
        assert exchanged.shape == ((tp_size - 1 + seqs) * (_KERNEL - 1), 32)
        from_blocks = sconv.inkling2_exchange_block_rows(
            x, query_start_loc=meta["query_start_loc"],
            request_distribution=meta["request_distribution"],
            block_positions=torch.empty(tp_size, dtype=torch.int32),
            tp_size=tp_size, history=_KERNEL - 1,
        )  # fmt: skip
        assert from_blocks.shape == exchanged.shape
        from_shard = sconv.inkling2_shard_exchange_rows(
            shard, query_start_loc=meta["query_start_loc"],
            request_distribution=meta["request_distribution"], rank=rank,
            tp_size=tp_size, history=_KERNEL - 1,
        )  # fmt: skip
        assert from_shard.shape == exchanged.shape
        assert from_shard.dtype == shard.dtype
        y = sconv.inkling2_sharded_short_conv(
            shard, exchanged, pool, torch.empty(_KERNEL, 32),
            state_indices=torch.empty(seqs, dtype=torch.int32), rank=rank,
            tp_size=tp_size, chan_offset=32, **meta,
        )  # fmt: skip
        assert y.shape == shard.shape
        assert y.dtype == shard.dtype

        x = torch.empty(32, 4608, dtype=torch.bfloat16)
        width = q_rel_sink_op.stacked_columns(3, _HEAD_DIM, _D_REL)[-1]
        for tau in (None, torch.empty(32)):
            q, rel_sink = q_rel_sink_op.q_rel_sink(
                x, torch.empty(4608, width, dtype=torch.bfloat16),
                torch.empty(width), tau, num_heads=3, head_dim=_HEAD_DIM,
                d_rel=_D_REL, qk_clip=1.0, rel_clip=1.0,
            )  # fmt: skip
            assert (q.shape, q.dtype) == ((32, 1, 3 * _HEAD_DIM), torch.float32)
            assert rel_sink.shape == (32, 1, 3 * (_D_REL + 1))

        rows_h = torch.empty(64, 4608, dtype=torch.bfloat16)
        query, moe_query = torch.empty(3, 4608), torch.empty(1, 4608)
        prefix, prefix_rms = attn_res.attn_res_prefix_kernel(
            [rows_h, rows_h], [query, moe_query], 1e-6
        )
        assert len(prefix[0]) == len(prefix[1]) == 4 and len(prefix_rms) == 2
        assert (
            prefix[0][0].shape == rows_h.shape and prefix[0][0].dtype == torch.float32
        )
        outs, last_rms = attn_res.attn_res_norm_prefixed_kernel(
            (prefix[0][:3], prefix[1][:3]), [rows_h], query,
            [torch.empty(4608, dtype=torch.bfloat16)] * 3, 1e-6, last_inv_rms=True,
        )  # fmt: skip
        assert [o.shape for o in outs] == [rows_h.shape] * 3 and len(last_rms) == 1

        h = torch.empty(32, 4608, dtype=torch.bfloat16)
        norm_weight = torch.empty(4608, dtype=torch.bfloat16)
        inv_rms = torch.empty(32, 128)
        outs, new_rms = attn_res.attn_res_norm_kernel(
            [h, h], [h, h], torch.empty(3, 4608), [norm_weight] * 3, 1e-6, [inv_rms]
        )
        assert [(o.shape, o.dtype) for o in outs] == [(h.shape, h.dtype)] * 3
        assert [(r.shape, r.dtype) for r in new_rms] == [(inv_rms.shape, inv_rms.dtype)]


# --- sequence-parallel attention: gated output on the returned head blocks -----


def _gated_head_output_inputs(size: int = 4, rows: int = 8, width: int = 16):
    keys = jax.random.split(jax.random.key(0), 3)
    hidden = 24
    heads = jax.random.normal(keys[0], (size, rows, width), jnp.float32)
    gate = jax.random.normal(keys[1], (rows, size * width), jnp.float32)
    weight = jax.random.normal(keys[2], (size * width, hidden), jnp.float32) * 0.1
    return [x.astype(jnp.bfloat16) for x in (heads, gate, weight)]


def _gated_head_output_reference(heads, gate, weight):
    """The stacked form: the blocks side by side in head order, gated, then
    the output projection, in float64."""
    stacked = np.concatenate(list(np.asarray(heads, np.float64)), axis=-1)
    gate = np.asarray(gate, np.float64)
    return (stacked / (1 + np.exp(-gate))) @ np.asarray(weight, np.float64)


@pytest.mark.parametrize("flipped", [True, False])
def test_gated_head_output_matches_stacked_blocks(flipped: bool) -> None:
    heads, gate, weight = _gated_head_output_inputs()
    w = weight if flipped else weight.T
    got = head_exchange.gated_head_output_jax(heads, gate, w, int(flipped))
    assert got.dtype == jnp.bfloat16 and got.shape == (heads.shape[1], weight.shape[1])
    want = _gated_head_output_reference(heads, gate, weight)
    np.testing.assert_allclose(np.asarray(got, np.float64), want, rtol=2e-2, atol=2e-2)


def test_gated_head_output_tolerance_catches_block_order() -> None:
    """Blocks taken in the wrong order (rank r's heads read as rank r+1's)."""
    heads, gate, weight = _gated_head_output_inputs()
    got = head_exchange.gated_head_output_jax(
        jnp.roll(heads, 1, axis=0), gate, weight, 1
    )
    want = _gated_head_output_reference(heads, gate, weight)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            np.asarray(got, np.float64), want, rtol=2e-2, atol=2e-2
        )
