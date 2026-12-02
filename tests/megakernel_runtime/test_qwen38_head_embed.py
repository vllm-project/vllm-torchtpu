# SPDX-License-Identifier: Apache-2.0
"""HeadEmbedReduce's per-rank body: both row paths return every element's owner bits.

Run: JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 \
     PYTHONPATH=src pytest --noconftest <this file>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel_runtime.qwen38_head_embed import MERGE_MAX_ROWS, reduce_shard

R, H = 8, 256


@pytest.mark.parametrize("n", [4, MERGE_MAX_ROWS, 16])
@pytest.mark.parametrize("dtype", [jnp.int8, jnp.int16])
@pytest.mark.parametrize("gathered", [False, True])
def test_reduce_shard_returns_the_owners_bits(n, dtype, gathered):
    rng = np.random.default_rng(n)
    emb = rng.standard_normal((n, H)).astype(np.float32)
    emb[0, :4] = -0.0
    emb = np.asarray(jnp.asarray(emb, jnp.bfloat16))
    owner = rng.integers(0, R, size=(n, H))
    parts = np.stack([np.where(owner == r, emb, np.zeros_like(emb)) for r in range(R)])
    info = jnp.iinfo(dtype)
    raw = rng.integers(info.min, info.max + 1, size=(16 * n, 40)).astype(dtype)
    # One owner per row, as the PLE raw lookup (a row never straddles two shards).
    row_owner = rng.integers(0, R, size=(16 * n, 1))
    raws = np.stack([np.where(row_owner == r, raw, np.zeros_like(raw)) for r in range(R)])

    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp = P("tp")
    # `gathered`: the one-shot path's local sum, with XLA's all-gather standing in for
    # the remote-DMA kernel (same blocks in rank order).
    gather = (lambda x: jax.lax.all_gather(x, "tp")) if gathered else None
    f = jax.jit(jax.shard_map(lambda a, b: reduce_shard(a, b, "tp", gather), mesh=mesh,
                              in_specs=(tp, tp), out_specs=(tp, tp), check_vma=False))
    got_e, got_r = f(jnp.asarray(parts.reshape(R * n, H)), jnp.asarray(raws.reshape(R * 16 * n, 40)))
    got_e = np.asarray(got_e).reshape(R, n, H)
    got_r = np.asarray(got_r).reshape(R, 16 * n, 40)
    for r in range(R):
        # -0.0 + 0.0 = +0.0, as the separate embedding all-reduce: compare bit patterns
        # against the f32 sum rounded to bf16.
        want = np.asarray(jnp.asarray(parts.astype(np.float32).sum(0), jnp.bfloat16))
        np.testing.assert_array_equal(got_e[r].view(np.uint16), want.view(np.uint16))
        np.testing.assert_array_equal(got_r[r], raw)
