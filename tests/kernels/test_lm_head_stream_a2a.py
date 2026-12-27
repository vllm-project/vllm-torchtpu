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
"""`lm_head_logits_all_to_all` (both all-to-all and ``gather=True`` all-gather)
in interpret mode over 8 CPU devices: bitwise what `lm_head_logits` then an
all-to-all or all-gather deliver, with the pad columns of a partial last chunk
zero. Needs XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels import lm_head_stream as kernel  # noqa: E402

N = 8
HIDDEN = 256


def _case(rows, vocab, gather=False, seed=0):
    """(fused [N * N, rpr, vp], reference [N * N, rpr, vocab]) for shard r on
    rank r."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((N * rows, HIDDEN)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((N * vocab, HIDDEN)) * 0.1, jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    interp = pltpu.InterpretParams()

    def fn(x_, w_):
        rank = jax.lax.axis_index("x").astype(jnp.int32).reshape(1)
        fused = kernel.lm_head_logits_all_to_all(
            x_, w_, rank, N, gather=gather, interpret=interp
        )
        shard = kernel.lm_head_logits(x_, w_, interpret=interp)
        if gather:
            ref = jax.lax.all_gather(shard, "x", axis=0, tiled=False)
        else:
            ref = jax.lax.all_to_all(
                shard.reshape(N, rows // N, vocab), "x", 0, 0, tiled=False
            )
        return fused, ref

    f = jax.jit(
        jax.shard_map(
            fn,
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=(P("x"),) * 2,
            check_vma=False,
        )
    )
    return tuple(np.asarray(a.astype(jnp.float32)) for a in f(x, w))


@pytest.mark.parametrize(
    "rows,vocab",
    [(8, 512), (16, 512 + 432), (24, 1024), (64, 512 + 16)],
)
def test_matches_head_then_all_to_all(rows, vocab):
    fused, ref = _case(rows, vocab, gather=False)
    vp = kernel.padded_vocab(vocab)
    assert fused.shape == (N * N, rows // N, vp)
    np.testing.assert_array_equal(fused[..., :vocab], ref)
    assert not fused[..., vocab:].any()


@pytest.mark.parametrize(
    "rows,vocab",
    [(8, 512 + 432), (16, 1024)],
)
def test_matches_head_then_all_gather(rows, vocab):
    fused, ref = _case(rows, vocab, gather=True, seed=7)
    vp = kernel.padded_vocab(vocab)
    assert fused.shape == (N * N, rows, vp)
    np.testing.assert_array_equal(fused[..., :vocab], ref)
    assert not fused[..., vocab:].any()


def test_misplaced_block_is_caught():
    """The check above tells a block from the wrong source rank."""
    fused, ref = _case(16, 512, gather=False, seed=3)
    swapped = fused.reshape(N, N, 2, -1)[:, ::-1].reshape(fused.shape)
    assert not np.array_equal(swapped[..., :512], ref)


def test_rows_must_split_over_ranks():
    x = jnp.zeros((12, HIDDEN), jnp.bfloat16)
    w = jnp.zeros((512, HIDDEN), jnp.bfloat16)
    with pytest.raises(ValueError):
        kernel.lm_head_logits_all_to_all(
            x, w, jnp.zeros((1,), jnp.int32), N, gather=False
        )


def test_tail_must_be_sublane_tiles():
    x = jnp.zeros((8, HIDDEN), jnp.bfloat16)
    w = jnp.zeros((520, HIDDEN), jnp.bfloat16)
    with pytest.raises(ValueError):
        kernel.lm_head_logits_all_to_all(
            x, w, jnp.zeros((1,), jnp.int32), N, gather=False
        )
