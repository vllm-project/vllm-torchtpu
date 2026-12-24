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
"""Kimi-K3.1's sparse MLA prefill attention by per-row token gathers (CPU,
Pallas TPU interpret mode): rows with fewer selected keys than slots must
not read unwritten gather-table rows (0 x NaN in P V)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import dsa_prefill
from vllm_torchtpu.megakernel.kimi_k3.kernels import mla_sparse_prefill as sp

pytestmark = pytest.mark.cpu_test

CAPACITY, WINDOW, HEADS = 512, 64, 4


def _window_only_case(seed=0):
    rng = np.random.default_rng(seed)
    latent = jnp.asarray(rng.standard_normal((WINDOW, 576), np.float32) * 0.7).astype(
        jnp.bfloat16
    )
    q = rng.standard_normal((WINDOW, HEADS, 256), np.float32)
    q[..., 192:] = 0
    query = jnp.asarray(q * 0.1).astype(jnp.bfloat16)
    up = jnp.asarray(
        rng.standard_normal((512, HEADS * 256), np.float32) / np.sqrt(512)
    ).astype(jnp.bfloat16)
    # Every arena page unwritten (NaN bytes); no cached prefix, so every arena page
    # maps to slot 0.
    pages = jnp.full((2, 128, 4, 640), jnp.nan, jnp.float32).astype(jnp.float8_e4m3fn)
    order = jnp.zeros((1 + CAPACITY // 512,), jnp.int32)
    segments = jnp.asarray([0, WINDOW, 0, 0, 0], jnp.int32)
    valid = dsa_prefill.candidate_valid(
        segments,
        jnp.asarray([WINDOW], jnp.int32),
        count=1,
        tokens=WINDOW,
        capacity=CAPACITY,
    )
    return query, latent, up, pages, order, dsa_prefill.pack_bits(valid)


def _reference(query, latent, up, row):
    """f64 attention of window row ``row`` over window tokens ``0..row``
    (FP8-rounded latents)."""
    lat = np.asarray(latent.astype(jnp.float8_e4m3fn).astype(jnp.float32), np.float64)[
        : row + 1
    ]
    q = np.asarray(query.astype(jnp.float32), np.float64)[row]
    w = np.asarray(up.astype(jnp.float32), np.float64).reshape(512, HEADS, 256)
    out = np.zeros((HEADS, 128))
    for h in range(HEADS):
        logits = (
            lat[:, :512] @ (w[:, h, :128] @ q[h, :128])
            + lat[:, 512:576] @ q[h, 128:192]
        )
        p = np.exp2(logits - logits.max())
        out[h] = (p @ (lat[:, :512] @ w[:, h, 128:])) / p.sum()
    return out


def test_rows_with_fewer_keys_than_slots_ignore_unwritten_pages():
    query, latent, up, pages, order, words = _window_only_case()
    rows = np.asarray([0, 1, 30, 63])
    with pltpu.force_tpu_interpret_mode():
        out = sp.attend_rows(
            query[rows],
            latent,
            up,
            pages,
            order,
            words[rows],
            capacity=CAPACITY,
            gather=lambda table, index, end: table[index],
            topk=128,
        )
    out = np.asarray(out.astype(jnp.float32))
    assert np.isfinite(out).all()
    for i, row in enumerate(rows):
        want = _reference(query, latent, up, int(row))
        np.testing.assert_allclose(out[i], want, atol=5e-3 * np.abs(want).max())


def test_rows_without_keys_skip_their_gather():
    query, latent, up, pages, order, words = _window_only_case()
    rows = np.asarray([0, 5, 1, 30, 63, 7, 9, 11])
    live = np.asarray([True, False, True, True, True, False, False, False])
    words = jnp.where(jnp.asarray(live)[:, None], words[rows], 0)
    ends = []
    fp8_nan = jax.lax.bitcast_convert_type(jnp.int8(0x7F), jnp.float8_e4m3fn)

    def gather(table, index, end):
        ends.append(int(end))
        written = (jnp.arange(index.shape[0]) < end)[:, None]
        return jnp.where(written, table[index], fp8_nan)  # past end

    with pltpu.force_tpu_interpret_mode():
        out = sp.attend_rows(
            query[rows],
            latent,
            up,
            pages,
            order,
            words,
            capacity=CAPACITY,
            gather=gather,
            topk=128,
        )
    out = np.asarray(out.astype(jnp.float32))
    assert ends == [5 * 128]
    assert np.isfinite(out).all()
    for i, row in enumerate(rows):
        if not live[i]:
            assert not out[i].any()
            continue
        want = _reference(query, latent, up, int(row))
        np.testing.assert_allclose(out[i], want, atol=5e-3 * np.abs(want).max())


def test_selected_columns_match_the_bits():
    rng = np.random.default_rng(1)
    bits = rng.random((8, 1024)) < 0.05
    words = dsa_prefill.pack_bits(jnp.asarray(bits))
    columns, counts = jax.jit(lambda w: sp.selected_columns(w, topk=128))(words)
    columns, counts = np.asarray(columns), np.asarray(counts)
    for r in range(8):
        want = np.flatnonzero(bits[r])
        assert counts[r] == want.size
        np.testing.assert_array_equal(columns[r, : counts[r]], want)
        assert not columns[r, counts[r] :].any()


@pytest.mark.parametrize("scattered", [False, True])
def test_token_rows_follow_the_arena_order(scattered):
    # A serving order is a few runs (a sequence's pages on one rank); a scattered
    # one has more runs than the comparison path holds and must take the gather.
    rng = np.random.default_rng(2)
    pages, capacity = 224, 256 * 512
    if scattered:
        slots = 1 + rng.permutation(pages)
    else:
        slots = np.concatenate([r * 40 + 1 + np.arange(28) for r in range(8)])
    order = np.zeros(1 + capacity // 512, np.int32)
    order[0], order[1 : 1 + pages] = pages, slots
    columns = rng.integers(0, pages * 512, (4, 300)).astype(np.int32)
    got = sp.token_rows(
        jnp.asarray(columns), jnp.asarray(order), capacity=capacity, runs=64
    )
    want = order[1 + columns // 512] * 512 + columns % 512
    np.testing.assert_array_equal(np.asarray(got), want)


def test_split_queries_keep_sharp_softmaxes_exact():
    # Large logits (a sharp softmax, as layer 3's): the absorbed queries' BF16
    # rounding dominates the error unless they are split in two BF16 parts.
    rng = np.random.default_rng(11)
    capacity, window, heads, rows, topk = 1024, 64, 8, 8, 256
    latent = rng.standard_normal((capacity, 576)).astype(np.float32)
    pages = np.zeros((3, 512, 640), np.float32)
    order = np.zeros(1 + capacity // 512, np.int32)
    order[0], order[1:3] = 2, [2, 0]
    pages[2, :, :576], pages[0, :, :576] = latent[:512], latent[512:]
    pages = jnp.asarray(pages).astype(jnp.float8_e4m3fn).reshape(3, 128, 4, 640)
    window_latent = jnp.asarray(rng.standard_normal((window, 576)), jnp.float32)
    window_latent = window_latent.astype(jnp.bfloat16)
    bits = np.zeros((rows, capacity + window), bool)
    for i in range(rows):
        bits[i, rng.choice(1000, topk, replace=False)] = True
    up = jnp.asarray(
        rng.standard_normal((512, heads * 256)) / np.sqrt(512), jnp.float32
    )
    up = up.astype(jnp.bfloat16)
    q = rng.standard_normal((rows, heads, 256)).astype(np.float32)
    q[..., 192:] = 0
    query = jnp.asarray(q).astype(jnp.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        out = np.asarray(
            sp.attend_rows(
                query,
                window_latent,
                up,
                pages,
                jnp.asarray(order),
                dsa_prefill.pack_bits(jnp.asarray(bits)),
                capacity=capacity,
                gather=lambda table, index, end: table[index],
                topk=topk,
            ).astype(jnp.float32)
        )

    def fp8(x):
        return np.asarray(
            jnp.asarray(x).astype(jnp.float8_e4m3fn).astype(jnp.float32), np.float64
        )

    arena, window64 = fp8(latent), fp8(np.asarray(window_latent.astype(jnp.float32)))
    w = np.asarray(up.astype(jnp.float32), np.float64).reshape(512, heads, 256)
    for i in range(rows):
        cols = np.flatnonzero(bits[i])
        lat = np.concatenate(
            (arena[cols[cols < capacity]], window64[cols[cols >= capacity] - capacity])
        )
        qi = np.asarray(query[i].astype(jnp.float32), np.float64)
        want = np.zeros((heads, 128))
        for h in range(heads):
            logits = lat[:, :512] @ (w[:, h, :128] @ qi[h, :128])
            logits += lat[:, 512:576] @ qi[h, 128:192]
            p = np.exp2(logits - logits.max())
            want[h] = ((p @ lat[:, :512]) @ w[:, h, 128:]) / p.sum()
        np.testing.assert_allclose(out[i], want, atol=5e-3 * np.abs(want).max())


@pytest.mark.parametrize("heads_per_step", [1, 2])
def test_absorb_kernel_matches_the_einsum(heads_per_step):
    # Integer-valued operands, so every sum is exact whatever its order.
    rng = np.random.default_rng(5)
    rows, heads = 64, 4
    query = jnp.asarray(rng.integers(-8, 9, (rows, heads, 256)), jnp.bfloat16)
    up = jnp.asarray(rng.integers(-8, 9, (512, heads * 256)), jnp.bfloat16)
    want = sp.absorb_parts_tiles(query, up)
    with pltpu.force_tpu_interpret_mode():
        got = sp.absorb_parts_tiles_kernel(query, up.T, heads_per_step=heads_per_step)
    for a, b in zip(want, got, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(
            np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        )


def _token_keys(keys):
    """``token_keys``' layout of FP8 keys ``[R, topk, 640]``: int32 latent words
    ``[R, topk, 128]``, word ``j`` of key ``t`` its lanes ``[4 j, 4 j + 4)``, and
    int32 rope words ``[R, topk / 8, 128]``, key ``m topk / 8 + i``'s 16 (lanes
    ``[512, 576)``) at row ``i``, lanes ``[16 m, 16 m + 16)``."""
    rows, topk, _ = keys.shape
    words = np.asarray(jax.lax.bitcast_convert_type(keys, jnp.uint8)).view(np.int32)
    rope = words[..., 128:144].reshape(rows, 8, topk // 8, 16).transpose(0, 2, 1, 3)
    return jnp.asarray(words[..., :128]), jnp.asarray(
        rope.reshape(rows, topk // 8, 128)
    )


def test_stage_steps_zero_their_keyless_rows():
    # The stage's layout (query tiles, token_keys' words, STEP_ROWS rows a step)
    # with keyless rows, whose keys may be unwritten (NaN codes), after live rows
    # of their step; a live row's slots past its count read zero rows.
    rng = np.random.default_rng(3)
    rows, heads, topk = 16, 8, 256
    latent = rng.standard_normal((rows, topk, 640)).astype(np.float32)
    latent[..., 576:] = 0
    counts = rng.integers(1, topk + 1, rows).astype(np.int32)
    counts[[5, 6, 7, 15]] = 0
    fp8 = jnp.asarray(latent).astype(jnp.float8_e4m3fn)
    codes = np.array(jax.lax.bitcast_convert_type(fp8, jnp.uint8))
    for r in range(rows):
        codes[r, counts[r] :] = 0x7F if counts[r] == 0 else 0
    keys = jax.lax.bitcast_convert_type(jnp.asarray(codes), jnp.float8_e4m3fn)
    nope = (rng.standard_normal((heads, rows, 512)) * 0.1).astype(np.float32)
    # The query tiles' nope and zero lanes hold values the rope part must not read.
    query = jnp.asarray(
        rng.standard_normal((rows // sp.TILE_ROWS, heads, sp.TILE_ROWS, 256)) * 0.1
    ).astype(jnp.bfloat16)
    rope = np.asarray(query[..., 128:192].astype(jnp.float32))
    with pltpu.force_tpu_interpret_mode():
        out = sp.mla_sparse_rows(
            (jnp.asarray(nope), query),
            _token_keys(keys),
            jnp.asarray(counts),
            rows=sp.STEP_ROWS,
            tiles=True,
        )
    out = np.asarray(out)
    assert np.isfinite(out).all()
    k = np.asarray(fp8.astype(jnp.float32), np.float64)
    for r in range(rows):
        if not counts[r]:
            assert not out[r].any()
            continue
        kr = k[r, : counts[r]]
        logits = nope[:, r] @ kr[:, :512].T
        logits += rope[r // sp.TILE_ROWS, :, r % sp.TILE_ROWS] @ kr[:, 512:576].T
        p = np.exp2(logits - logits.max(axis=1, keepdims=True))
        want = (p @ kr[:, :512]) / p.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(out[r], want, atol=5e-3 * np.abs(want).max())


def _token_table(rows):
    """``token_rows_table``'s layout of FP8 rows ``[R, 640]`` (as uint8): int32
    ``[R * 9 / 8, 128]``, each token's latent words in one row, then each
    eight tokens' rope words in one row."""
    count = rows.shape[0]
    words = np.ascontiguousarray(rows[:, :576]).view(np.int32)
    return np.concatenate((words[:, :128], words[:, 128:].reshape(count // 8, 128)))


def test_token_table_of_a_pushed_table_writes_only_its_window():
    rows, window, used = 2048, 128, 700
    rng = np.random.default_rng(0)
    table = rng.integers(0, 120, (rows, 640), dtype=np.uint8)
    fp8 = jax.lax.bitcast_convert_type(jnp.asarray(table), jnp.float8_e4m3fn)
    with pltpu.force_tpu_interpret_mode():
        tokens = sp.token_rows_table(fp8, fp8[rows - window :], used)
        # A pushed table: its used rows written, the window's rows not yet.
        pushed = (
            tokens.at[rows - window : rows]
            .set(0)
            .at[(rows + (rows - window) // 8) :]
            .set(0)
        )
        again = sp.token_rows_table(pushed, fp8[rows - window :], used)
    written = -(-used // 512) * 512
    for part in (slice(0, written), slice(rows - window, rows)):
        want = _token_table(table[part])
        latent = slice(part.start, part.stop)
        rope = slice(rows + part.start // 8, rows + part.stop // 8)
        for got in (tokens, again):
            got = np.asarray(got)
            np.testing.assert_array_equal(
                np.concatenate((got[latent], got[rope])), want
            )
