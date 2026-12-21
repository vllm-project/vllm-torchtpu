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
"""On-device TPU tests for Pallas staging DMA pack/unpack kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.staging_dma import make_dma_programs
from vllm_torchtpu.offload.raiden_staging import PoolGeometry, StagingLayout

pytestmark = pytest.mark.tpu_test


@pytest.mark.parametrize("contiguous_leftover", [False, True])
@pytest.mark.parametrize("n_valid", [0, 1, 2, 3, 7, 8])
def test_staging_dma_tpu_num_valid_and_contiguous_leftover(
    contiguous_leftover: bool, n_valid: int
) -> None:
    """Verify on-device Mosaic lowering, double-buffered semaphore ordering,
    padded-tail skipping, and contiguous leftover narrow-page round-trip."""
    nb = 10
    geoms = [
        ((nb, 4, 4, 1024), jnp.uint8),
        ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((nb, 8, 2, 4, 128), jnp.float8_e4m3fn),
        ((nb, 7, 4, 128), jnp.uint8),
        ((nb, 4, 128), jnp.float32),
    ]
    pool_geoms = tuple(
        PoolGeometry(shape=s, dtype=jnp.dtype(d).name, itemsize=jnp.dtype(d).itemsize)
        for s, d in geoms
    )
    layout = StagingLayout(
        num_blocks=nb,
        rows=10,
        pools=pool_geoms,
        dma=True,
        wide_pages=True,
        contiguous_leftover=contiguous_leftover,
    )
    assert layout.dma_plan is not None

    rng = np.random.default_rng(13 + n_valid + int(contiguous_leftover))
    src_pools = []
    for s, d in geoms:
        if jnp.dtype(d).itemsize == 4:
            raw = rng.integers(0, 2**32, size=s, dtype=np.uint32).view(np.float32)
            src_pools.append(jnp.asarray(raw))
        else:
            arr = jnp.asarray(rng.integers(0, 256, size=s, dtype=np.uint8))
            src_pools.append(
                jax.lax.bitcast_convert_type(arr, d) if d != jnp.uint8 else arr
            )

    pack_fn, unpack_fn = make_dma_programs(layout, interpret=False)
    pad_block, pad_row = 9, 9
    real_blocks = list(range(n_valid))
    real_rows = list(range(n_valid))
    blocks = jnp.asarray(real_blocks + [pad_block] * (8 - n_valid), dtype=jnp.int32)
    rows = jnp.asarray(real_rows + [pad_row] * (8 - n_valid), dtype=jnp.int32)
    valid = jnp.asarray([n_valid], dtype=jnp.int32)

    init_staging = jnp.zeros(layout.staging_shape, jnp.int8)
    init_staging = init_staging.at[pad_row].set(jnp.int8(0x5A))
    staging = jax.jit(pack_fn)(init_staging, src_pools, blocks, rows, valid)
    jax.block_until_ready(staging)
    if n_valid < 8:
        assert np.all(np.asarray(staging[pad_row]) == np.int8(0x5A))

    dst_pools = []
    for p in src_pools:
        z = jnp.zeros_like(p)
        sentinel = (
            jnp.float32(3.25)
            if p.dtype == jnp.float32
            else jax.lax.bitcast_convert_type(jnp.uint8(0xA5), p.dtype)
        )
        dst_pools.append(z.at[pad_block].set(sentinel))
    out = jax.jit(unpack_fn)(dst_pools, staging, rows, blocks, valid)
    jax.block_until_ready(out)

    for k, (src, dst) in enumerate(zip(src_pools, out)):
        sb = np.asarray(jax.lax.bitcast_convert_type(src, jnp.uint8))
        db = np.asarray(jax.lax.bitcast_convert_type(dst, jnp.uint8))
        for b in real_blocks:
            assert np.array_equal(db[b], sb[b]), f"pool={k} block={b}"
        if n_valid < 8:
            want_pad = np.asarray(
                jax.lax.bitcast_convert_type(dst_pools[k][pad_block], jnp.uint8)
            )
            assert np.array_equal(db[pad_block], want_pad), f"pad pool={k}"
