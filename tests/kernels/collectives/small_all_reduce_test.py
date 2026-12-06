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
"""On-TPU tests for the small all-reduce kernel (kernels/collectives/
small_all_reduce.py): exact f32-then-bf16 sums, identical on every rank, for
whole and padded row tiles, and the psum path above max_bytes."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import small_all_reduce as sar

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


def _run(mesh, xs, max_bytes):
    n, m, h = xs.shape
    body = functools.partial(sar.all_reduce, axis_name="d", n=n, max_bytes=max_bytes)
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("d"), P("d")),
            out_specs=P("d"),
            check_vma=False,
        )
    )
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    x = jax.device_put(jnp.asarray(xs.reshape(n * m, h)), sharding)
    rank = jax.device_put(jnp.arange(n, dtype=jnp.int32), sharding)
    return fn, x, rank


def _reference(xs):
    """Sum in rank order in f32, rounded to bf16 once."""
    acc = np.zeros(xs.shape[1:], np.float32)
    for d in range(xs.shape[0]):
        acc = acc + np.asarray(xs[d], np.float32)
    return acc


@pytest.mark.parametrize("h", [1024, 4096])
@pytest.mark.parametrize("m", [1, 8, 16, 24, 64])
def test_kernel_matches_reference_on_every_rank(m, h):
    mesh = _mesh()
    n = mesh.devices.size
    if h % (n * 128):
        pytest.skip(f"h={h} does not split over {n} ranks")
    rng = np.random.default_rng(m * 31 + h)
    xs = rng.standard_normal((n, m, h), dtype=np.float32).astype(jnp.bfloat16)
    fn, x, rank = _run(mesh, xs, max_bytes=1 << 20)
    out = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(n, m, h)
    want = _reference(xs).astype(jnp.bfloat16).astype(np.float32)
    for d in range(n):
        np.testing.assert_array_equal(out[d], want)
    # Back-to-back calls reuse the barrier and the semaphores.
    for _ in range(10):
        again = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(n, m, h)
        np.testing.assert_array_equal(again, out)


def test_above_max_bytes_takes_psum():
    mesh = _mesh()
    n = mesh.devices.size
    m, h = 32, 1024
    xs = (np.arange(n * m * h) % 7 - 3).reshape(n, m, h).astype(jnp.bfloat16)
    # max_bytes below one row tile: the kernel path is never taken.
    fn, x, rank = _run(mesh, xs, max_bytes=1024)
    assert "small_all_reduce" not in fn.lower(x, rank).as_text()
    out = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(n, m, h)
    np.testing.assert_array_equal(out[0], np.asarray(xs, np.float32).sum(0))


def test_kernel_path_is_taken_under_max_bytes():
    mesh = _mesh()
    n = mesh.devices.size
    xs = np.zeros((n, 16, n * 128), jnp.bfloat16)
    fn, x, rank = _run(mesh, xs, max_bytes=1 << 20)
    assert "small_all_reduce" in fn.lower(x, rank).as_text()


def test_supported():
    tr = sar.tile_rows()
    assert sar.supported(8, tr, 4096, jnp.bfloat16)
    assert not sar.supported(8, tr, 4096, jnp.float32)
    assert not sar.supported(8, tr + 1, 4096, jnp.bfloat16)
    assert not sar.supported(8, tr, 1000, jnp.bfloat16)
    assert not sar.supported(1, tr, 4096, jnp.bfloat16)


def _hypercube_mesh():
    """The host's 8 devices in ascending device id, or skip."""
    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) != 8 or "7x" not in devices[0].device_kind.lower():
        pytest.skip("needs the 8 TensorCores of one tpu7x 2x2x1 host")
    return jax.sharding.Mesh(np.asarray(devices), ("d",))


def _run_hypercube(mesh, xs):
    n, m, h = xs.shape
    body = functools.partial(
        sar.all_reduce, axis_name="d", n=n, max_bytes=0, hypercube_max_bytes=1 << 30
    )
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("d"), P("d")),
            out_specs=P("d"),
            check_vma=False,
        )
    )
    sharding = jax.sharding.NamedSharding(mesh, P("d"))
    x = jax.device_put(jnp.asarray(xs.reshape(n * m, h)), sharding)
    rank = jax.device_put(jnp.arange(n, dtype=jnp.int32), sharding)
    return fn, x, rank


@pytest.mark.parametrize("m", [16, 24, 128, 512])
def test_hypercube_exact_on_integer_sums(m):
    mesh = _hypercube_mesh()
    h = 4096
    d = np.arange(8)[:, None, None]
    r = np.arange(m)[None, :, None]
    c = np.arange(h)[None, None, :] // 128
    xs = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(jnp.bfloat16)
    fn, x, rank = _run_hypercube(mesh, xs)
    assert "hypercube_all_reduce" in fn.lower(x, rank).as_text()
    out = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(8, m, h)
    want = np.asarray(xs, np.float32).sum(0)
    for k in range(8):
        np.testing.assert_array_equal(out[k], want)


def test_hypercube_random_ranks_equal_and_accurate():
    mesh = _hypercube_mesh()
    m, h = 256, 4096
    xs = np.random.default_rng(0).standard_normal((8, m, h), np.float32)
    xs = xs.astype(jnp.bfloat16)
    fn, x, rank = _run_hypercube(mesh, xs)
    out = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(8, m, h)
    for k in range(1, 8):
        np.testing.assert_array_equal(out[k], out[0])
    # Three bf16 roundings of partial sums: within a few bf16 ulps of the sum.
    want = _reference(xs)
    assert np.max(np.abs(out[0] - want)) <= 0.125
    for _ in range(10):
        again = np.asarray(fn(x, rank).astype(jnp.float32)).reshape(8, m, h)
        np.testing.assert_array_equal(again, out)
