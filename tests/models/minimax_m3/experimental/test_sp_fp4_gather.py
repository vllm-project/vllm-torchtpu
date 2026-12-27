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
"""The 4-bit FFN gather format (sp_fp4_gather, `fp4_rows`) on
CPU in interpret mode: the packed rows `fp4_rows.pack` writes, unpacked by
`sp_norm.fp4_words`, against a NumPy model of the format; and the fused
`sp_norm.add_norm_quant` with ``fp4`` against its e4m3 outputs."""

import functools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import words_to_rows
from vllm_torchtpu.models.minimax_m3.experimental.kernels import fp4_rows, sp_norm

EPS = 1e-6


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


def _quantize(nf):
    """`fp4_rows.pack` of f32 rows as one interpret-mode kernel."""
    rows, hidden = nf.shape
    amax = jnp.max(jnp.abs(nf), axis=-1, keepdims=True)

    def kernel(nf_ref, amax_ref, packed_ref, s4_ref, scratch_ref):
        s4_ref[...] = fp4_rows.pack(nf_ref[...], amax_ref[...], packed_ref, scratch_ref)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows // 2, fp4_rows.packed_lanes(hidden)), jnp.int32),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ),
        scratch_shapes=[pltpu.VMEM(fp4_rows.scratch_shape(rows, hidden), jnp.int32)],
        interpret=True,
    )(nf, amax)


def _model(nf):
    """The format in NumPy f32: (e4m3 values ``v [R, H]``, ``s4 [R, 1]``)
    with ``v * s4`` the rows' 4-bit approximation."""
    rows, hidden = nf.shape
    one = np.float32(1)
    amax = np.abs(nf).max(-1, keepdims=True)
    s4 = np.maximum(amax, np.float32(1e-12)) * np.float32(fp4_rows.S4_PER_AMAX)
    x = nf.reshape(rows, 4, -1, fp4_rows.LANES)  # [row, quarter, tile, lane]
    bmax = np.abs(x).max(2, keepdims=True)
    y = bmax * (one / (np.float32(fp4_rows.E2M1_MAX) * s4))[:, :, None, None]
    k = np.ceil(np.log2(np.maximum(y, np.float32(1e-38)))).clip(
        fp4_rows.K_MIN, fp4_rows.K_MAX
    )
    inv = np.exp2(-k).astype(np.float32) * (one / s4)[:, :, None, None]
    e2m1 = (x * inv).astype(ml_dtypes.float4_e2m1fn).astype(np.float32)
    return (e2m1 * np.exp2(k)).reshape(rows, hidden).astype(np.float32), s4


def _rows(rng, rows, hidden):
    channel = np.exp(rng.normal(0.0, 0.7, hidden))
    x = rng.standard_normal((rows, hidden)) * channel
    x[:, rng.choice(hidden, 4, replace=False)] *= 30.0  # outlier channels
    x[1] = 0.0  # an all-zero row
    x[2] *= 1e-6  # a small row: s4 follows it
    x[3, 5] = 1e4  # one value dwarfs the row: other blocks at k's lower clamp
    return x.astype(np.float32)


@pytest.mark.parametrize("rows, hidden", [(16, 6144), (64, 2048)])
def test_fp4_rows_round_trip_matches_model(rows, hidden):
    nf = _rows(np.random.default_rng(rows), rows, hidden)
    packed, s4 = _quantize(jnp.asarray(nf))
    assert packed.shape == (rows // 2, hidden // 4 + 128)
    words = sp_norm.fp4_words(packed, interpret=True)
    assert words.shape == (rows, hidden // 4) and words.dtype == jnp.int32
    got = np.asarray(words_to_rows(words, jnp.float8_e4m3fn)).astype(np.float32)
    want, want_s4 = _model(nf)
    np.testing.assert_array_equal(np.asarray(s4), want_s4)
    np.testing.assert_array_equal(got, want)
    assert np.abs(got).max() <= fp4_rows.ROW_TOP
    real = np.abs(nf).max(-1) > 0
    err = np.linalg.norm(got * want_s4 - nf, axis=-1)[real]
    assert (err / np.linalg.norm(nf, axis=-1)[real]).max() < 0.2


def test_fp4_words_detects_shuffled_rows():
    """The unpack reads rows in the packed order: swapping two packed word
    rows (two rows each) moves those rows."""
    nf = _rows(np.random.default_rng(7), 32, 2048)
    packed, _ = _quantize(jnp.asarray(nf))
    swapped = np.asarray(packed).copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    a = np.asarray(sp_norm.fp4_words(packed, interpret=True))
    b = np.asarray(sp_norm.fp4_words(jnp.asarray(swapped), interpret=True))
    np.testing.assert_array_equal(a[[2, 3, 0, 1]], b[:4])
    np.testing.assert_array_equal(a[4:], b[4:])


def test_add_norm_quant_fp4():
    rng = np.random.default_rng(0)
    rows, hidden = 256, 2048
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)), jnp.bfloat16)
    weight = jnp.asarray(1.0 + 0.1 * rng.standard_normal(hidden), jnp.float32)
    call = functools.partial(sp_norm.add_norm_quant, eps=EPS, interpret=True)
    res, q, scale = call(shard, update, weight)
    out = call(shard, update, weight, fp4=True)
    assert len(out) == 5
    for a, b in zip(out[:3], (res, q, scale)):
        np.testing.assert_array_equal(
            np.asarray(a, np.float32), np.asarray(b, np.float32)
        )
    packed, s4 = out[3:]
    assert packed.shape == (rows // 2, hidden // 4 + 128) and s4.shape == (rows, 1)
    np.testing.assert_allclose(
        np.asarray(s4) * fp4_rows.ROW_TOP, np.asarray(scale) * 448.0, rtol=1e-6
    )
    v = np.asarray(words_to_rows(sp_norm.fp4_words(packed, interpret=True), q.dtype))
    e4m3 = np.asarray(q, np.float32) * np.asarray(scale)
    rel = np.linalg.norm(v.astype(np.float32) * np.asarray(s4) - e4m3) / np.linalg.norm(
        e4m3
    )
    assert 0.02 < rel < 0.2, rel
