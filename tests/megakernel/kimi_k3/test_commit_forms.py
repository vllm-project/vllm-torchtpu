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
"""The attention DP2 verify's commit forms write the bytes of the forms they
replace (Pallas TPU interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import paged

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def interpret(monkeypatch):
    monkeypatch.setattr(
        pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_tile_rows_commit_writes_the_row_loops_bytes(interpret, seed):
    rng = np.random.default_rng(seed)
    blocks_n, layers, batch, pool_map = 7, 3, 16, (2, 0, 3)
    pools = [
        jnp.asarray(rng.integers(0, 255, (blocks_n, 128, 4, 640), dtype=np.uint8)).view(
            jnp.float8_e4m3fn
        )
        for _ in range(4)
    ]
    index_cache = jnp.asarray(
        rng.integers(0, 255, (blocks_n, layers, 512 + 32, 128), dtype=np.uint8)
    )
    rows = jnp.asarray(rng.standard_normal((batch, layers, 640)), jnp.float8_e4m3fn)
    # Four requests of four tokens: one tile, a tile edge, a negative block, then
    # padding rows on one token; one row's block is past the pools.
    starts = (30, 69, 990, 0)
    positions = np.concatenate([np.arange(s, s + 4) for s in starts]).astype(np.int32)
    positions[12:] = 0
    blocks = np.repeat(np.array([3, 5, -2, 0], np.int32), 4)
    blocks[7] = 9
    owned = rng.integers(0, 2, batch).astype(bool)
    owned[:4] = owned[12:] = True
    keys = jnp.asarray(rng.integers(0, 255, (batch, layers, 128)), jnp.int32)
    exponents = jnp.asarray(rng.integers(0, 255, (batch, layers)), jnp.int32)
    outputs = []
    for tile_rows in (False, True):
        pool_out, cache_out = paged._commit_latent_rows_fused(
            list(pools),
            rows,
            jnp.asarray(positions),
            jnp.asarray(blocks),
            jnp.asarray(owned),
            pool_map,
            (index_cache, keys, exponents),
            tile_rows=tile_rows,
        )
        outputs.append(
            [np.asarray(p.view(jnp.uint8)) for p in pool_out] + [np.asarray(cache_out)]
        )
    for row_loop, tiles in zip(*outputs, strict=True):
        np.testing.assert_array_equal(tiles, row_loop)
    assert any(
        (a != np.asarray(b.view(jnp.uint8))).any() for a, b in zip(outputs[0], pools)
    )


@pytest.mark.parametrize("block", [4, 8])
def test_dp2_slab_commit_writes_the_kernels_slab_rows(interpret, block):
    """dspark_dp2_slab_commit puts request j's two slabs where the draft kernel wrote
    them into the ring: the 128-row slabs of its first and last new rows."""
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark_dp2

    rng = np.random.default_rng(block)
    requests, layers, window = 4, 5, 2048
    group = requests // 2  # rank 0's group: requests 0 and 1
    cache = rng.standard_normal((1, requests, layers, window, 128)).astype(np.float32)
    cache = jnp.asarray(cache, jnp.bfloat16)
    slabs = rng.standard_normal((1, group, layers, 2, 128, 128)).astype(np.float32)
    slabs = np.asarray(jnp.asarray(slabs, jnp.bfloat16))
    position = np.array([126, 2045, 5, 300], np.int32)  # a slab edge, the window's
    scalars = np.concatenate([position, np.zeros(2 * requests, np.int32)])
    expected = np.array(cache)
    for j in range(group):
        starts = [(position[j] + k) % window // 128 * 128 for k in (0, block - 1)]
        if starts[0] == starts[1]:  # the kernel's two slabs are then the same
            slabs[0, j, :, 1] = slabs[0, j, :, 0]
        for i, start in enumerate(starts):
            expected[0, j, :, start : start + 128] = slabs[0, j, :, i]

    def local(scalars, slabs, cache):
        return dspark_dp2._commit_slabs(scalars, slabs[0], cache[0], block)[None]

    mesh = Mesh(np.array(jax.devices()[:1]), ("tp",))
    commit = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P(), P("tp"), P("tp")),
        out_specs=P("tp"),
        check_vma=False,
    )
    out = jax.jit(commit)(jnp.asarray(scalars), jnp.asarray(slabs), cache)
    np.testing.assert_array_equal(
        np.asarray(out).view(np.uint16), expected.view(np.uint16)
    )
