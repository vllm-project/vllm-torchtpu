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
"""TPU_DCP_MLA_UNCAPPED_BODY: the uncapped DCP body's levers attend exactly
like the plain body on every kv rung.

One chunk of pre-gathered top-k tiles (SparseCore layout, padded rope rows)
is attended with and without the levers and must give the same output and
lse bit for bit. Its grid steps cover every kv rung, an all-empty step and
empty tokens; keys past each token's kv_len hold fp8 NaN bytes, so a lever
that let one reach a live score or the PV would turn the output NaN. The
kernel runs on TPU, or on CPU in the Pallas TPU interpreter.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout, native_sc_gather

pytestmark = pytest.mark.tpu_test

HEADS, NOPE, TOPK, BZ = 64, 512, 2048, 16
NAN_BYTE = 0x7F

# kv_len per token, one 16-token grid step per row: rungs 256, 512, 1024 and
# 2048 (the step's longest row picks it), an all-empty step, a step with
# empty tokens beside a full one, and steps between the half and full rungs.
KV_LENS = np.concatenate(
    [
        np.r_[1, 255, 256, 7, 0, 100, np.arange(10) * 23 + 3],
        np.r_[257, 512, 300, 1, np.arange(12) * 37 + 5],
        np.r_[1023, 1024, 513, 999, np.arange(12) * 71 + 11],
        np.r_[2048, 1025, 1500, 0, 2047, np.arange(11) * 151 + 9],
        np.zeros(16, np.int64),
        np.r_[0, 0, 2048, np.zeros(13, np.int64)],
        np.r_[1100, 1025, 1152, np.arange(13) * 61 + 17],
        np.r_[1400, 1281, 0, np.arange(13) * 97 + 29],
    ]
).astype(np.int32)


def _finite_bytes(rng, shape):
    """Random fp8 e4m3fn bytes without the two NaN codes."""
    b = rng.integers(0, 0x7F, shape, dtype=np.uint8)
    return b | (rng.integers(0, 2, shape, dtype=np.uint8) << 7)


def gathered_chunk(seed, kv_lens=KV_LENS):
    """Per-token gathered tiles: live keys finite, every key past kv_len NaN."""
    rng = np.random.default_rng(seed)
    tokens = kv_lens.shape[0]
    nope = np.full((tokens, TOPK, 4 * 128), NAN_BYTE, np.uint8)
    rope = np.full((tokens, TOPK, 128), NAN_BYTE, np.uint8)
    for t, kv in enumerate(kv_lens):
        nope[t, :kv] = _finite_bytes(rng, (kv, 512))
        rope[t, :kv, :64] = _finite_bytes(rng, (kv, 64))
        rope[t, :kv, 64:] = 0
    nope_words = native_sc_cache_layout.pack_nope(nope.reshape(tokens, TOPK, 4, 128))
    rope_words = native_sc_cache_layout.pack_selected_rope_for_tc(rope.reshape(-1, 128))
    return (
        nope_words.reshape(tokens, TOPK, 128),
        rope_words.reshape(tokens, TOPK // 4, 128),
    )


def packed_rope_rows(rope_words: np.ndarray) -> np.ndarray:
    """Padded gathered rope rows [tokens, topk / 4, 128] as the gather's
    `packed_out` writes them: [tokens, topk / 8, 128]."""
    rows = native_sc_gather.PACKED_OUT_ROWS
    quads = rope_words.reshape(-1, 2, rows, 128)[
        ..., : native_sc_gather.QUAD_ROPE_WORDS
    ]
    packed = np.concatenate([quads[:, 0], quads[:, 1]], axis=-1)
    return packed.reshape(rope_words.shape[0], -1, 128)


def attend(chunk, levers, kv_lens=KV_LENS, seed=0, packed=False, rope=None, widths=()):
    tokens = kv_lens.shape[0]
    rng = np.random.default_rng(seed + 1)
    q = jnp.asarray(rng.standard_normal((tokens, HEADS, NOPE)) * 0.5, jnp.bfloat16)
    q_pe = jnp.asarray(
        rng.standard_normal((tokens, HEADS, sparse_mla.Q_ROPE_DIM)) * 0.5,
        jnp.bfloat16,
    )
    pages = jnp.zeros((1, 8, 128), jnp.uint32)

    @jax.jit
    def run(q, q_pe, nope, rope, kv_lens):
        return sparse_mla.sparse_attention_chunk(
            q,
            pages,
            pages,
            kv_lens,
            None,
            jnp.full((tokens, HEADS), -jnp.inf, jnp.float32),
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=0.0625,
            k_scale=0.75,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            topk_override=TOPK,
            is_dcp_mode=True,
            q_pe=q_pe,
            lse_lane_dense=True,
            lse_mask_empty=True,
            row_levers=levers,
            pre_gathered=(nope, rope, None),
            packed_gather=packed,
            row_widths=widths,
        )

    if rope is None:
        rope = packed_rope_rows(chunk[1]) if packed else chunk[1]
    out, lse = run(q, q_pe, jnp.asarray(chunk[0]), jnp.asarray(rope), kv_lens)
    return np.asarray(out.astype(jnp.float32)), np.asarray(lse)


@pytest.fixture
def interpret_on_cpu(monkeypatch):
    if jax.devices()[0].platform == "tpu":
        return
    pallas_call = pl.pallas_call

    def interpreted(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams()
        return pallas_call(*args, **kwargs)

    monkeypatch.setattr(sparse_mla.pl, "pallas_call", interpreted)


LEVER_SETS = {
    "default": sparse_mla.DCP_UNCAPPED_BODY_DEFAULT,
    "default_pair": sparse_mla.DCP_UNCAPPED_BODY_DEFAULT + ("pair",),
}


@pytest.mark.parametrize("name", sorted(LEVER_SETS))
def test_uncapped_dcp_levers_attend_bit_identically(interpret_on_cpu, name):
    chunk = gathered_chunk(seed=20261212)
    out0, lse0 = attend(chunk, ())
    out1, lse1 = attend(chunk, LEVER_SETS[name])
    live = KV_LENS > 0
    assert np.isfinite(out0[live]).all() and np.isfinite(lse0[live]).all()
    np.testing.assert_array_equal(out0[~live], 0)
    assert np.all(lse0[~live] == -np.inf)
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


WIDTHS = (256, 512, 1024, 1152, 1280, 1536, 1792)


@pytest.mark.parametrize("name", sorted(LEVER_SETS) + ["plain"])
def test_uncapped_dcp_row_widths_attend_bit_identically(interpret_on_cpu, name):
    """Row widths in place of the kv rungs: each step attends the narrowest
    width covering its longest kv_len, with the same output and lse."""
    chunk = gathered_chunk(seed=20261214)
    out0, lse0 = attend(chunk, ())
    out1, lse1 = attend(chunk, LEVER_SETS.get(name, ()), widths=WIDTHS, packed=True)
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


def test_a_live_nan_key_changes_the_output(interpret_on_cpu):
    """Positive control: the comparison sees one poisoned live key."""
    chunk = gathered_chunk(seed=11)
    out0, _ = attend(chunk, LEVER_SETS["default"])
    nope = chunk[0].copy()
    nope[48, 0] = np.uint32(0x7F7F7F7F)  # token 48 (kv_len 2048), key 0
    out1, _ = attend((nope, chunk[1]), LEVER_SETS["default"])
    assert np.isnan(out1[48]).any() and not np.isnan(out0[48]).any()


@pytest.mark.parametrize("name", sorted(LEVER_SETS) + ["plain"])
def test_uncapped_dcp_packed_rope_rows_attend_bit_identically(interpret_on_cpu, name):
    """TPU_SPARSE_MLA_GATHER_PACKED_ROPE on the uncapped DCP chunk: the kernel
    restores the padded rope rows in VMEM, so every score is unchanged."""
    levers = LEVER_SETS.get(name, ())
    chunk = gathered_chunk(seed=20261213)
    out0, lse0 = attend(chunk, ())
    out1, lse1 = attend(chunk, levers, packed=True)
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)


def test_swapped_packed_quads_change_the_output(interpret_on_cpu):
    """Positive control: keys read from the wrong quad of a packed row."""
    chunk = gathered_chunk(seed=13)
    out0, _ = attend(chunk, LEVER_SETS["default"], packed=True)
    packed = packed_rope_rows(chunk[1])
    swapped = packed.reshape(-1, 2, 64)[:, ::-1].reshape(packed.shape)
    out1, _ = attend(chunk, LEVER_SETS["default"], packed=True, rope=swapped)
    assert not np.array_equal(out0, out1)


GATHER_PAGES, GATHER_PAGE = 64, 512


def _gathered_both_ways(kv_lens, *, packed, seed):
    """One chunk's uncapped DCP gather, pipelined vs ring (dead atoms
    skipped), from a random packed-rope pool; rope rows expanded."""
    rng = np.random.default_rng(seed)
    tokens = kv_lens.shape[0]
    words = (GATHER_PAGES, GATHER_PAGE, 128)
    nope = jnp.asarray(rng.integers(0, 2**32, words, dtype=np.uint64).astype(np.uint32))
    rope_shape = (GATHER_PAGES, GATHER_PAGE // 8, 128)
    rope = jnp.asarray(
        rng.integers(0, 2**32, rope_shape, dtype=np.uint64).astype(np.uint32)
    )
    pos = rng.integers(0, GATHER_PAGES * GATHER_PAGE, (tokens, TOPK), dtype=np.int32)
    topk = np.where(np.arange(TOPK)[None, :] < kv_lens[:, None], pos, -1)
    pages = jnp.asarray(rng.permutation(GATHER_PAGES).astype(np.int32))
    cu = jnp.array([0, tokens], jnp.int32)
    q = jnp.zeros((tokens, HEADS, NOPE), jnp.bfloat16)
    q_pe = jnp.zeros((tokens, HEADS, sparse_mla.Q_ROPE_DIM), jnp.bfloat16)

    @jax.jit
    def run(topk):
        kv, phys = sparse_mla.prepare_gather_indices(
            topk,
            pages,
            cu,
            page_size=GATHER_PAGE,
            total_num_pages=GATHER_PAGES,
            is_dcp_mode=True,
            num_valid_tokens=jnp.int32(tokens),
        )
        kw = dict(
            start_pos=0,
            end_pos=tokens,
            token_end=jnp.int32(tokens),
            sm_scale=1.0,
            k_scale=1.0,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            is_dcp_mode=True,
            topk_override=TOPK,
            q_pe=q_pe,
            lse_lane_dense=True,
            lse_mask_empty=True,
            live_gather_all_chunks=True,
            packed_rope=True,
            gather_only=True,
        )
        a = sparse_mla.sparse_attention_chunk(q, nope, rope, kv, phys, None, **kw)
        b = sparse_mla.sparse_attention_chunk(
            q,
            nope,
            rope,
            kv,
            phys,
            None,
            gather_ring_buffers=4,
            packed_gather=packed,
            **kw,
        )
        b_rope = b[1]
        if packed:
            b_rope = native_sc_gather.expand_packed_rope(b_rope.reshape(-1, 128))
        return a[0], a[1], b[0], b_rope.reshape(a[1].shape)

    return [np.asarray(x) for x in run(jnp.asarray(topk))]


@pytest.mark.parametrize("packed", [False, True])
def test_ring_gather_matches_the_pipelined_gather_on_live_slots(packed):
    if jax.devices()[0].platform != "tpu":
        pytest.skip("the SparseCore gather needs a TPU")
    rng = np.random.default_rng(5)
    kv_lens = np.concatenate(
        [
            np.full(32, TOPK),
            rng.binomial(TOPK, 0.5, 64),
            32 * rng.binomial(TOPK // 32, 0.6, 64),
            np.r_[0, 1, 63, 64, 65, 1023, 1024, 1025, np.zeros(88, np.int64)],
        ]
    ).astype(np.int32)
    a_nope, a_rope, b_nope, b_rope = _gathered_both_ways(kv_lens, packed=packed, seed=9)
    live = np.arange(TOPK)[None, :] < kv_lens[:, None]
    np.testing.assert_array_equal(b_nope[live], a_nope[live])
    quad_live = np.arange(TOPK // 4)[None, :] * 4 + 3 < kv_lens[:, None]
    words = native_sc_gather.QUAD_ROPE_WORDS
    np.testing.assert_array_equal(
        b_rope[quad_live][:, :words], a_rope[quad_live][:, :words]
    )


def test_uncapped_dcp_live_rows_full_tiles_attend_bit_identically(interpret_on_cpu):
    """The "lrows" lever at the full width: a step whose every token fills the
    tile takes the one-DMA fetch, a step with one short token the live rows."""
    kv_lens = np.r_[np.full(16, TOPK), np.full(15, TOPK), 1600].astype(np.int32)
    chunk = gathered_chunk(seed=20261215, kv_lens=kv_lens)
    out0, lse0 = attend(chunk, (), kv_lens=kv_lens)
    out1, lse1 = attend(
        chunk,
        sparse_mla.DCP_UNCAPPED_BODY_DEFAULT,
        kv_lens=kv_lens,
        widths=(1280, 1536),
        packed=True,
    )
    np.testing.assert_array_equal(out1, out0)
    np.testing.assert_array_equal(lse1, lse0)
