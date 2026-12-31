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
"""Hy4-Flash Engram rows gathered from pinned host memory."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.models.hy_v4_flash.kernels import engram_gather

HEAD_DIM = 96


def test_pack_tiles_puts_two_rows_in_each_sublane():
    rows = np.arange(33 * 3, dtype=np.uint32).reshape(33, 3)
    tiles = engram_gather.pack_tiles(rows)
    assert tiles.shape == (3, 8, 128)
    # Row 16 j + 2 s + half sits in tile j, sublane s, lanes 64 * half ...
    np.testing.assert_array_equal(tiles[1, 2, 64:67], rows[16 + 5])
    np.testing.assert_array_equal(tiles[2, 0, :3], rows[32])
    assert not tiles[2, 0, 64:].any() and not tiles[1, 2, 67:].any()


def test_pack_tiles_rejects_wide_rows():
    with pytest.raises(ValueError, match="at most 64"):
        engram_gather.pack_tiles(np.zeros((2, 65), np.uint32))


def _host_table(rng, count):
    """Random bf16 rows and their host table (`[8, tiles * 128]` u32)."""
    values = rng.standard_normal((count, HEAD_DIM)).astype(ml_dtypes.bfloat16)
    words = values.view(np.uint16).view(np.uint32)  # [count, HEAD_DIM / 2]
    tiles = engram_gather.pack_tiles(words)
    host = np.ascontiguousarray(tiles.transpose(1, 0, 2).reshape(8, -1))
    sharding = jax.sharding.SingleDeviceSharding(
        jax.devices()[0], memory_kind="pinned_host"
    )
    return values, jax.device_put(host, sharding)


@pytest.mark.tpu_test
@pytest.mark.parametrize("sparse_core", [False, True])
@pytest.mark.parametrize("tokens", [1, 5, 40, 300])
def test_gather_returns_each_heads_rows(tokens, sparse_core):
    rng = np.random.default_rng(tokens)
    counts = (1000, 777)
    tables = [_host_table(rng, count) for count in counts]
    rows = np.stack([rng.integers(0, n, tokens) for n in counts], axis=1)
    rows[0] = [0, counts[1] - 1]  # The first and the last row.
    live = rng.random(tokens) < 0.8
    out = jax.jit(
        engram_gather.engram_gather,
        static_argnames=("head_dim", "sparse_core", "sparse_core_min_tokens"),
    )(
        jnp.asarray(rows, jnp.int32),
        jnp.asarray(live),
        [table for _, table in tables],
        head_dim=HEAD_DIM,
        # The SparseCores' copies, where the chip has them, for any chunk,
        # held back until `after` exists.
        sparse_core=sparse_core,
        sparse_core_min_tokens=0,
        after=jnp.zeros((8, 128), jnp.float32) if sparse_core else None,
    )
    expect = np.concatenate(
        [values[rows[:, h]] for h, (values, _) in enumerate(tables)], axis=1
    )
    expect[~live] = 0
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), expect.view(np.uint16)
    )
