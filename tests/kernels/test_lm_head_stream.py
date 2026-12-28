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
"""The streaming bf16 LM head (TPU_LM_HEAD_STREAM) in interpret
mode: 512x4 async ring logits against an f32 reference rounded once, a vocab
that is not a whole number of chunks, VMEM budget checks, and the slot-major
Markov layout."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels import lm_head_stream as kernel  # noqa: E402

HIDDEN = 256


def _inputs(rows, vocab, seed=0):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((rows, HIDDEN)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((vocab, HIDDEN)) * 0.1, jnp.bfloat16)
    return x, w


def _reference(x, w):
    """f32 products of the bf16 operands, rounded to bf16 once."""
    return jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)


@pytest.mark.parametrize(
    "rows,vocab",
    [(1, 512), (8, 1024), (16, 1536 + 432), (32, 1000)],
)
def test_logits_match_reference(rows, vocab):
    x, w = _inputs(rows, vocab)
    out = kernel.lm_head_logits(x, w, interpret=pltpu.InterpretParams())
    assert out.shape == (rows, vocab) and out.dtype == jnp.bfloat16
    ref = np.asarray(_reference(x, w), np.float32)
    got = np.asarray(out, np.float32)
    # One bf16 rounding of an f32 sum in either order: at most an ulp apart.
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
    assert np.mean(got == ref) > 0.99


@pytest.mark.parametrize("rows,rp", [(2, 16), (5, 16), (18, 32)])
def test_slots_layout(rows, rp):
    k, vs = 7, 4000
    vp = 7168  # markov_argmax.padded_vocab(4000); 4 tiles of 1792
    x, w = _inputs(rows * k, vs, seed=rows)
    out = kernel.lm_head_logits_slots(
        x, w, k, rp, vp, bv=1792, interpret=pltpu.InterpretParams()
    )
    assert out.shape == (k, rp, vp) and out.dtype == jnp.bfloat16
    got = np.asarray(out, np.float32)
    flat = np.asarray(
        kernel.lm_head_logits(x, w, interpret=pltpu.InterpretParams()),
        np.float32,
    )
    # out[s, r] is request r's slot s = row r * k + s (within 1 ULP).
    want = flat.reshape(rows, k, vs).transpose(1, 0, 2)
    np.testing.assert_allclose(got[:, :rows, :vs], want, rtol=1e-2, atol=1e-2)
    assert np.all(got[:, :rows, vs:] == -np.inf)
    assert np.all(got[:, rows:, :] == 0)


def test_ring_and_slots_fit_budget():
    mib = 1 << 20
    budget = 64 * mib - kernel.VMEM_HEADROOM  # tpu7x: 56 MiB
    # MiniMax-M3.1 (H=6144, vs=25008): ring streams up to MAX_ROWS=256.
    for rows in (8, 16, 32, 64, 128, 256):
        assert kernel.fits(rows, 6144, 25008, budget)
    assert not kernel.fits(257, 6144, 25008, budget)
    # Fused forms (received rows go to HBM): up to A2A_MAX_ROWS, e.g. the split
    # verify head's 256 target + 32 bonus rows at the 256-token bucket.
    for rows in (8, 48, 128, 288, kernel.A2A_MAX_ROWS):
        assert kernel.fits_all_to_all(rows, 6144, 25008, budget)
    assert not kernel.fits_all_to_all(kernel.A2A_MAX_ROWS + 8, 6144, 25008, budget)
    assert not kernel.fits_all_to_all(64, 6144, 25000, budget)  # tail of 424 rows
    # Slots budget preserved for DSpark Markov.
    assert kernel.block_v(16, 6144, budget) == 1792
    assert kernel.block_v(256, 6144, budget) == 1792
    assert kernel.block_v(448, 6144, budget) == 896
    assert kernel.block_v(16, 16384, budget) is None
    assert kernel.block_v(16, 6144, 2 * mib) is None
