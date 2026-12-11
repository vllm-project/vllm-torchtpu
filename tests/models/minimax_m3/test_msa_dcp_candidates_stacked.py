# SPDX-License-Identifier: Apache-2.0
"""Stacked-layer caches (layer=) through the DCP write + candidates path (`msa_dcp.msa_write_and_candidates_dcp`
-> `_class_candidates` -> `msa_indexer.class_plan` / `msa.partial_block_scores` -> `msa_indexer.block_scores`):
kv / index ``[L, ...]`` stacks (row = decoder layer) and 4-bit scale stacks (share 1: one page per layer) give the
per-layer call's candidates and written rows, for a static and a traced layer (L = 3, the middle layer); the other
layers' rows are untouched. Pallas interpret mode on CPU."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from tests.models.minimax_m3 import dcp_fused_spmd as spmd  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp  # noqa: E402

TOPK, L, LAYER = 16, 3, 1


def _u(x):
    x = np.asarray(x)
    return x.view(np.uint16) if x.dtype.itemsize == 2 else x.view(np.uint8 if x.dtype.itemsize == 1 else np.uint32)


@pytest.mark.parametrize("ctx", [[300, 900, 40], [2000] * 6])
def test_write_and_candidates_stacked(ctx):
    rng = np.random.default_rng(len(ctx))
    num_tokens, _, meta, pages = spmd.step(ctx, 0, rng, 128)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    k, v, iq = (bf(num_tokens, 1, spmd.D) for _ in range(3))
    ik = bf(num_tokens, spmd.D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    layers = [spmd.caches(True, pages, rng) for _ in range(L)]  # [layer][rank] (kv, index, scale)
    for r in range(spmd.DCP):
        kv_s, idx_s, sc_s = (jnp.stack([layers[l][r][i] for l in range(L)]) for i in range(3))
        kv1, idx1, sc1 = layers[LAYER][r]
        want = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv1, idx1, *meta, dist, topk=TOPK, init_blocks=0, local_blocks=1, rank=r,
            dcp=spmd.DCP, scale_cache=sc1, interpret=True)

        def stacked(lay, kv_s=kv_s, idx_s=idx_s, sc_s=sc_s, r=r):
            return msa_dcp.msa_write_and_candidates_dcp(
                k, v, iq, ik, kv_s, idx_s, *meta, dist, topk=TOPK, init_blocks=0, local_blocks=1, rank=r,
                dcp=spmd.DCP, scale_cache=sc_s, interpret=True, layer=lay, scale_share=1)

        for got in (stacked(LAYER), jax.jit(stacked)(jnp.int32(LAYER))):
            # outputs: written kv / index / scale (stacks), candidates
            assert np.array_equal(_u(got[-1]), _u(want[-1])), r
            for i in range(3):
                assert np.array_equal(_u(got[i][LAYER]), _u(want[i])), (r, i)
                for other in (0, 2):
                    assert np.array_equal(_u(got[i][other]), _u(layers[other][r][i])), (r, i, other)
