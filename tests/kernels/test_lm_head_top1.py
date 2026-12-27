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
"""LM head shard top-1 kernel vs the XLA ops it replaces.

The reference is what the served path compiles on vLLM's [shard, hidden] head:
the bf16 ``F.linear`` dot, the padding mask, then ``torch.max(dim=-1)`` (first
index among equal maxima). The kernel reads the same head stored hidden-major.
``interpret=True`` runs the kernel body on the host, where both sides take
the same dot, so the tile walk, the remainder tile, the padding mask and the
tie rule are gated bit for bit without a TPU. The ``tpu_test`` case runs the
compiled kernel, whose dot sums in another order than XLA's.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_torchtpu.kernels import lm_head_top1 as k

DN = (((1,), (1,)), ((), ()))


def _hidden_major(w):
    """[n, k] -> the stored [k, padded_width(n)], zero columns past n."""
    n = w.shape[0]
    return jnp.pad(w.T, ((0, 0), (0, k.padded_width(n) - n)))


def _reference(valid, x, w):
    logits = lax.dot_general(x, w, DN, preferred_element_type=jnp.bfloat16)
    cols = lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    logits = jnp.where(cols < valid, logits, -jnp.inf)
    return (
        logits,
        jnp.max(logits, axis=1, keepdims=True).astype(jnp.float32),
        jnp.argmax(logits, axis=1, keepdims=True).astype(jnp.int32),
    )


def _inputs(m, kdim, n, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, kdim), dtype=np.float32) * 0.05
    x = rng.standard_normal((m, kdim), dtype=np.float32)
    # Exact ties: duplicate weight rows inside one tile, across tiles and in
    # the remainder tile, and rows of x that make each pair the row maximum.
    pairs = [(3, 5), (100, k.TILE + 7), (n - 9, n - 2), (k.TILE - 1, k.TILE)]
    for r, (a, b) in enumerate(pairs[:m]):
        w[b] = w[a]
        x[r] = 8.0 * w[a]
    return jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)


@pytest.mark.parametrize("with_logits", [True, False])
@pytest.mark.parametrize(
    "m,n,pad",
    [
        (4, 7760, 0),
        (64, 7760, 0),
        (8, 7760, 2000),  # the padding mask reaches into the looped tiles
        (16, 31040, 0),
        (16, 1040, 0),
        (16, 1040, 30),
        (1, 512, 0),
    ],
)  # 7760 and 1040 end in a remainder tile with stored lane padding
def test_matches_reference(m, n, pad, with_logits):
    x, w = _inputs(m, 256, n)
    valid = jnp.array([n - pad], jnp.int32)
    ref_logits, ref_max, ref_arg = _reference(valid[0], x, w)
    out = k.lm_head_top1(valid, x, _hidden_major(w), n, with_logits, interpret=True)
    if with_logits:
        np.testing.assert_array_equal(
            np.asarray(out[0], np.float32), np.asarray(ref_logits, np.float32)
        )
    np.testing.assert_array_equal(np.asarray(out[-2]), np.asarray(ref_max))
    np.testing.assert_array_equal(np.asarray(out[-1]), np.asarray(ref_arg))


def test_ties_resolve_to_the_first_column():
    n = 1040
    x, w = _inputs(4, 256, n)
    _, _, arg = k.lm_head_top1(
        jnp.array([n], jnp.int32), x, _hidden_major(w), n, True, interpret=True
    )
    np.testing.assert_array_equal(np.asarray(arg[:, 0]), [3, 100, n - 9, k.TILE - 1])


def test_padding_never_wins():
    """A padding column holding the largest logit is masked to -inf."""
    n, pad = 1040, 16
    x, w = _inputs(2, 256, n)
    w = w.at[n - 1].set(x[0] * 4)
    logits, _, arg = k.lm_head_top1(
        jnp.array([n - pad], jnp.int32), x, _hidden_major(w), n, True, interpret=True
    )
    assert int(arg[0, 0]) < n - pad
    assert np.all(np.isneginf(np.asarray(logits[:, n - pad :], np.float32)))


def test_supports():
    assert k.supports(64, 8192, 7760)
    assert k.supports(k.MAX_M, 8192, 7760)
    assert not k.supports(k.MAX_M + 1, 8192, 7760)
    assert not k.supports(64, 8200, 7760)  # k not lane-aligned
    assert k.padded_width(7760) == 7808 and k.padded_width(7808) == 7808


def test_refuses_unsupported_shapes():
    x = jnp.zeros((k.MAX_M + 1, 256), jnp.bfloat16)
    w = jnp.zeros((256, 512), jnp.bfloat16)
    with pytest.raises(ValueError):
        k.lm_head_top1(jnp.array([512], jnp.int32), x, w, 512, False, interpret=True)
    with pytest.raises(ValueError):
        k.lm_head_top1(
            jnp.array([512], jnp.int32),
            x[:4].astype(jnp.float32),
            w.astype(jnp.float32),
            512,
            False,
        )
    with pytest.raises(ValueError):  # [n, k] instead of the stored [k, n_pad]
        k.lm_head_top1(jnp.array([512], jnp.int32), x[:4], w.T, 512, False)


@pytest.mark.tpu_test
@pytest.mark.parametrize("m", [1, 16, 64, 128])
def test_compiled_kernel_against_xla(m):
    """The served shard [7760, 8192]: logits within 2 bf16 ulp of XLA's dot,
    and every row's argmax equal (each row has a clear winner)."""
    n, kdim = 7760, 8192
    rng = np.random.default_rng(m)
    w = rng.standard_normal((n, kdim), dtype=np.float32) * 0.02
    x = rng.standard_normal((m, kdim), dtype=np.float32)
    x += 60.0 * w[rng.permutation(n)[:m]]
    x, w = jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)
    valid = jnp.array([n], jnp.int32)
    ref_logits, ref_max, ref_arg = jax.jit(_reference)(valid[0], x, w)
    logits, mx, arg = jax.jit(k.lm_head_top1, static_argnums=(3, 4))(
        valid, x, _hidden_major(w), n, True
    )
    ref = np.asarray(ref_logits, np.float32)
    ulp = np.spacing(np.maximum(np.abs(ref), 2.0**-6).astype(np.float32)) * 2.0**16
    assert np.all(np.abs(np.asarray(logits, np.float32) - ref) <= 2 * ulp)
    np.testing.assert_array_equal(np.asarray(arg), np.asarray(ref_arg))
    np.testing.assert_array_equal(np.asarray(mx), np.asarray(ref_max))
