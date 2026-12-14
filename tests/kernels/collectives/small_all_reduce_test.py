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
"""Tests for the recursive-doubling small all-reduce kernel."""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax import lax
from jax._src import test_util as jtu

from vllm_torchtpu.kernels.collectives import small_all_reduce as sar

jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec


def _mesh(n: int) -> jax.sharding.Mesh:
    # The kernel addresses peers by mesh index: ascending device id.
    devices = sorted(jax.devices(), key=lambda d: d.id)[:n]
    return jax.sharding.Mesh(np.asarray(devices), ("x",))


def _all_reduce(x, mesh, calls=1, *, kernel=True):
    n = mesh.devices.size

    def body(block, rank):
        for _ in range(calls):  # dependent calls, as consecutive layers make
            out = (
                sar.small_all_reduce(block, rank, num_ranks=n)
                if kernel
                else lax.psum(block, "x")
            )
            block = (out.astype(jnp.float32) / n).astype(block.dtype)
        return out

    rank = jnp.arange(n, dtype=jnp.int32)
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
    )(x, rank)


class SupportedTest(parameterized.TestCase):
    @parameterized.parameters(
        (4, 16, 2048, jnp.bfloat16, True),
        (8, 64, 4096, jnp.bfloat16, True),
        (2, 16, 128, jnp.bfloat16, True),
        (1, 16, 2048, jnp.bfloat16, False),
        (6, 16, 2048, jnp.bfloat16, False),
        (4, 8, 2048, jnp.bfloat16, False),
        (4, 16, 2000, jnp.bfloat16, False),
        (4, 16, 2048, jnp.float32, False),
        (4, 0, 2048, jnp.bfloat16, False),
    )
    def test_supported(self, n, rows, hidden, dtype, want):
        self.assertEqual(sar.supported(n, rows, hidden, dtype), want)

    @parameterized.parameters((16, True), (64, True), (128, False))
    def test_takes_up_to_max_bytes(self, rows, want):
        self.assertEqual(sar.takes(4, rows, 2048, jnp.bfloat16), want)


class SmallAllReduceTest(jtu.JaxTestCase):
    def setUp(self):
        super().setUp()
        if not jtu.is_device_tpu_at_least(7):
            self.skipTest("needs tpu7x")

    @parameterized.product(n=(2, 4, 8), rows=(16, 64), hidden=(2048,))
    def test_sum_exact_and_identical_on_every_rank(self, n, rows, hidden):
        if jax.device_count() < n:
            self.skipTest(f"Need {n} devices, got {jax.device_count()}")
        # Integers small enough that every partial sum is exact in bf16, and a
        # different value per rank, row and lane block: a block from the wrong
        # peer, or a dropped round, changes the sum.
        r = np.arange(n)[:, None, None]
        i = np.arange(rows)[None, :, None]
        c = np.arange(hidden)[None, None, :] // 128
        x = ((r * 7 + i * 3 + c * 5) % 13 - 6).astype(np.float32)
        out = _all_reduce(
            jnp.asarray(x.reshape(n * rows, hidden), jnp.bfloat16), _mesh(n)
        )
        got = np.asarray(out, np.float32).reshape(n, rows, hidden)
        np.testing.assert_array_equal(got, np.broadcast_to(x.sum(0), got.shape))

    @parameterized.parameters(4, 8)
    def test_chained_calls_match_xla(self, n):
        if jax.device_count() < n:
            self.skipTest(f"Need {n} devices, got {jax.device_count()}")
        rows, hidden = 16, 2048
        x = jax.random.normal(jax.random.key(0), (n * rows, hidden), jnp.bfloat16)
        mesh = _mesh(n)
        got = np.asarray(_all_reduce(x, mesh, calls=6), np.float32)
        want = np.asarray(_all_reduce(x, mesh, calls=6, kernel=False), np.float32)
        blocks = got.reshape(n, rows, hidden)
        for k in range(1, n):  # replicated: the same bits on every rank
            np.testing.assert_array_equal(blocks[k], blocks[0])
        # Both round sums of bf16 values to bf16, in different orders: a few
        # elements differ by an ulp, the whole by far less than a dropped peer.
        rel_err = np.linalg.norm(got - want) / np.linalg.norm(want)
        self.assertLess(rel_err, 1e-2)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
