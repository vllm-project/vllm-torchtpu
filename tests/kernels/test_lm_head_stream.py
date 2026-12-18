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
mode: logits against an f32 reference rounded once, a vocab that is not a
whole number of weight tiles, and the slot-major Markov layout."""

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
    "rows,vocab,block",
    [(1, 512, 256), (16, 4000, 1792), (126, 1000, 384), (300, 2000, 896)],
)
def test_logits_match_reference(rows, vocab, block):
    x, w = _inputs(rows, vocab)
    out = kernel.lm_head_logits(x, w, bv=block, interpret=pltpu.InterpretParams())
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
        kernel.lm_head_logits(x, w, bv=1792, interpret=pltpu.InterpretParams()),
        np.float32,
    )
    # out[s, r] is request r's slot s = row r * k + s, bit for bit.
    want = flat.reshape(rows, k, vs).transpose(1, 0, 2)
    np.testing.assert_array_equal(got[:, :rows, :vs], want)
    assert np.all(got[:, :rows, vs:] == -np.inf)
    assert np.all(got[:, rows:, :] == 0)


def test_block_fits_budget():
    mib = 1 << 20
    budget = 64 * mib - kernel.VMEM_HEADROOM  # tpu7x
    # MiniMax-M3.1 (hidden 6144): the largest tile up to ~300 rows, then half.
    assert kernel.block_v(16, 6144, budget) == 1792
    assert kernel.block_v(256, 6144, budget) == 1792
    assert kernel.block_v(448, 6144, budget) == 896
    # Wider heads take smaller tiles; no tile, no stream.
    assert kernel.block_v(16, 12288, budget) == 896
    assert kernel.block_v(16, 16384, budget) is None
    assert kernel.block_v(16, 6144, 2 * mib) is None
    for rows, hidden in ((1, 6144), (512, 6144), (512, 8192)):
        bv = kernel.block_v(rows, hidden, budget)
        assert kernel._vmem_bytes(rows, hidden, bv, rows) <= budget
    # A call held to another call's tile (the split verify head's
    # `tile_rows`): 320 rows take 1792, which 384 rows do not fit.
    assert kernel.block_v(320, 6144, budget) == 1792
    assert not kernel.tile_fits(384, 6144, 1792, budget)
    assert kernel.tile_fits(512, 6144, 896, budget)
    # Its merged call at 512 verify rows: 512 target + 64 bonus rows.
    assert kernel.tile_fits(576, 6144, 896, budget)


def test_a_held_call_is_bounded_by_vmem_only():
    """`StreamLMHeadMethod.fits` (a call held to another call's tile) admits
    rows past `kernel.MAX_ROWS` while their buffers fit; `block` does not."""
    import torch

    from vllm_torchtpu.layers.adapter.lm_head_stream import StreamLMHeadMethod

    method = StreamLMHeadMethod(64 * (1 << 20) - kernel.VMEM_HEADROOM)
    x = torch.empty(0, 6144, dtype=torch.bfloat16)
    w = torch.empty(25008, 6144, dtype=torch.bfloat16)
    assert method.block(576, x, w) is None
    assert method.fits(576, x, w, 896, 576)
    assert not method.fits(576, x, w, 1792, 576)
    assert not method.fits(576, x.float(), w, 896, 576)
