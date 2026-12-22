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
"""The streaming bf16 LM head (TPU_LM_HEAD_STREAM) in interpret mode: logits
against an f32 reference rounded once, vocabs with and without a tail chunk
and shorter than the ring, and the VMEM fit."""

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
    [
        (1, 512),  # one chunk, no tail
        (16, 4 * 512 + 432),  # tail chunk (the 25008-row shard's shape)
        (14, 6 * 512),  # more chunks than the ring, no tail
        (63, 9 * 512 + 128),
        (96, 2 * 512 + 16),  # fewer full chunks than the ring, a tail
        (4, 3 * 512 + 8),  # a tail shorter than one bf16 sublane tile
    ],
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


def test_tail_columns_written():
    """A fault the reference must catch: the tail chunk's columns."""
    x, w = _inputs(8, 2 * 512 + 432)
    got = np.asarray(kernel.lm_head_logits(x, w, interpret=pltpu.InterpretParams()))
    ref = np.asarray(_reference(x, w))
    assert np.array_equal(got[:, 1024:] != 0, ref[:, 1024:] != 0)
    assert np.abs(got[:, 1024:].astype(np.float32)).sum() > 0


def test_fits_budget():
    mib = 1 << 20
    budget = 64 * mib - kernel.VMEM_HEADROOM  # tpu7x
    # MiniMax-M3.1's shard (25008 x 6144): served verify and draft rows fit.
    for rows in (1, 14, 16, 63, 96, 256):
        assert kernel.fits(rows, 6144, 25008, budget)
    assert not kernel.fits(1024, 6144, 25008, budget)
    assert not kernel.fits(16, 6144, 25008, 8 * mib)
    assert not kernel.fits(16, 6144, 100, budget)  # shorter than one chunk
