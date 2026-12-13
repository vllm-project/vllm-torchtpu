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
"""On-TPU tests for the LM head + logits all-gather kernel
(kernels/collectives/lm_head_all_gather.py): every rank's logits are XLA's
matmul and all-gather laid out by vocab block, for whole and padded row
tiles, and row counts past the kernel take XLA's path inside the same body.

The kernel accumulates each logit's float32 dot over k in another order than
XLA's matmul, so a logit may round to the neighbouring bf16 value (tpu7x, k
12288: about 2 in 10,000 logits, one bf16 ulp). The comparison allows that
and nothing near a misplaced block, whose logits differ by the logits' own
size."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import lm_head_all_gather as lmh

P = jax.sharding.PartitionSpec

pytestmark = [pytest.mark.tpu_test, pytest.mark.multichip]


@pytest.fixture(autouse=True)
def _needs_tpus():
    # A fixture, not a module-level skipif: touching the backend during
    # collection claims the TPU (tests/conftest.py).
    if jax.default_backend() != "tpu" or jax.device_count() < 2:
        pytest.skip("needs at least 2 TPU devices")


def _mesh():
    devices = sorted(jax.devices(), key=lambda d: d.id)
    return jax.sharding.Mesh(np.asarray(devices), ("d",))


def _run(mesh, body, xs, ws, blocks):
    """The jitted body over the mesh and its inputs; mesh index i holds vocab
    block blocks[i]."""
    n, m, k = xs.shape
    v = ws.shape[1]
    fn = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("d"),) * 3, out_specs=P("d"), check_vma=False
        )
    )
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    x = jax.device_put(jnp.asarray(xs.reshape(n * m, k)), sharding)
    w = jax.device_put(jnp.asarray(ws.reshape(n * v, k)), sharding)
    ranks = np.asarray([[d, *blocks] for d in range(n)], np.int32).reshape(-1)
    return fn, x, w, jax.device_put(jnp.asarray(ranks), sharding)


def _xla(x, w, ranks, *, axis_name):
    """XLA's matmul and all-gather, in mesh order."""
    del ranks
    y = jax.lax.dot_general(
        x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(x.dtype)
    return jax.lax.all_gather(y, axis_name, axis=1, tiled=True)


def _inputs(n, m, v, k, seed):
    rng = np.random.default_rng(seed)
    xs = rng.standard_normal((n, m, k), dtype=np.float32).astype(jnp.bfloat16)
    ws = (rng.standard_normal((n, v, k), dtype=np.float32) * 0.02).astype(jnp.bfloat16)
    return xs, ws


def _by_block(want, blocks, v):
    """Mesh-order logits [m, n * v] laid out in vocab-block order."""
    out = np.empty_like(want)
    for i, b in enumerate(blocks):
        out[:, b * v : (b + 1) * v] = want[:, i * v : (i + 1) * v]
    return out


def _check(m, v, k, kernel_path):
    mesh = _mesh()
    n = mesh.devices.size
    # Mesh index i holds vocab block n - 1 - i: the output must follow the
    # blocks, not the mesh.
    blocks = list(range(n))[::-1]
    xs, ws = _inputs(n, m, v, k, seed=m * 31 + v)
    body = functools.partial(lmh.lm_head_all_gather, axis_name="d", n=n)
    fn, x, w, ranks = _run(mesh, body, xs, ws, blocks)
    hlo = fn.lower(x, w, ranks).as_text()
    assert (lmh.kernel_name(n, max(16, m), v, k) in hlo) == kernel_path
    out = np.asarray(fn(x, w, ranks).astype(jnp.float32)).reshape(n, m, n * v)
    ref_fn = _run(mesh, functools.partial(_xla, axis_name="d"), xs, ws, blocks)[0]
    ref = np.asarray(ref_fn(x, w, ranks).astype(jnp.float32)).reshape(n, m, n * v)
    want = _by_block(ref[0], blocks, v)
    for d in range(n):
        np.testing.assert_array_equal(out[d], out[0])
    if kernel_path:
        # One bf16 ulp of the larger operand, and for logits near zero, where
        # the two float32 sums can differ by more than their ulp, a floor
        # far below a misplaced block's error (the logits' own size).
        bound = np.maximum(
            np.maximum(np.abs(out[0]), np.abs(want)) * 2.0**-7,
            1e-3 * np.abs(want).max(),
        )
        excess = np.abs(out[0] - want) - bound
        assert excess.max() <= 0, f"worst excess {excess.max()} at {excess.argmax()}"
        frac = np.mean(out[0] != want)
        assert frac < 1e-3, f"{frac:.2e} of logits differ"
    else:
        np.testing.assert_array_equal(out[0], want)
    return fn, x, w, ranks, out


@pytest.mark.parametrize("m", [1, 8, 16, 32])
@pytest.mark.parametrize(("v", "k"), [(4096, 12288), (16384, 12288), (2048, 1024)])
def test_kernel_matches_xla_on_every_rank(m, v, k):
    assert lmh.supported(8, 16, v, k)
    fn, x, w, ranks, out = _check(m, v, k, kernel_path=True)
    # Back-to-back calls reuse the barrier and the semaphores.
    for _ in range(5):
        again = np.asarray(fn(x, w, ranks).astype(jnp.float32)).reshape(out.shape)
        np.testing.assert_array_equal(again, out)


def test_rows_past_the_kernel_take_xla():
    _check(64, 2048, 1024, kernel_path=False)


def test_supported():
    assert lmh.supported(8, 16, 16384, 12288)
    assert lmh.supported(8, 32, 16384, 12288)
    assert not lmh.supported(8, 8, 16384, 12288)
    assert not lmh.supported(8, 48, 16384, 12288)
    assert not lmh.supported(8, 16, 16384, 1000)
    assert not lmh.supported(8, 16, 1000, 12288)
