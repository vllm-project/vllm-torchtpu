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
"""The range one-hot MoE combine vs a float64 reference, in interpret mode.

``interpret=True`` runs the kernel body on the host: the range bookkeeping,
the tile padding, the double buffering and the masking of rows the GMM never
wrote are gated without a TPU. It does not gate Mosaic lowering.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.moe_range_unpermute import range_onehot_unpermute

HIDDEN, TOPK, EXPERTS = 256, 8, 128


def _routing(tokens, kind, rng, LOCAL):
    if kind == "uniform":
        ids = np.stack([rng.permutation(EXPERTS)[:TOPK] for _ in range(tokens)])
    elif kind == "all_local":
        ids = np.stack([rng.permutation(LOCAL)[:TOPK] for _ in range(tokens)])
    elif kind == "one_expert":
        ids = np.stack(
            [
                np.r_[3, 16 + rng.permutation(EXPERTS - 16)[: TOPK - 1]]
                for _ in range(tokens)
            ]
        )
    elif kind == "none_local":
        ids = np.stack(
            [LOCAL + rng.permutation(EXPERTS - LOCAL)[:TOPK] for _ in range(tokens)]
        )
    else:
        raise ValueError(kind)
    return ids


def _case(tokens, kind, seed=0, poison=None, local=16, **kwargs):
    LOCAL = local
    rng = np.random.default_rng(seed)
    ids = _routing(tokens, kind, rng, LOCAL)
    valid = (ids < LOCAL).reshape(-1)
    keys = np.where(valid, ids.reshape(-1), LOCAL)
    order = np.argsort(keys, kind="stable")
    m = tokens * TOPK
    revert = np.empty(m, np.int32)
    revert[order] = np.arange(m, dtype=np.int32)
    group_sizes = np.bincount(ids.reshape(-1)[valid], minlength=LOCAL).astype(np.int32)
    x = rng.standard_normal((m, HIDDEN)).astype(np.float32)
    x[int(valid.sum()) :] = np.nan  # rows the GMM never writes
    if poison is not None:
        x[revert[poison]] = np.nan  # a non-finite routed row inside the prefix
    w = rng.uniform(0.0, 2.0, m).astype(np.float32)
    xb = np.asarray(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32), np.float64)
    wb = np.asarray(jnp.asarray(w, jnp.bfloat16).astype(jnp.float32), np.float64)
    terms = np.where(valid[:, None], xb[revert] * wb[:, None], 0.0)
    ref = terms.reshape(tokens, TOPK, HIDDEN).sum(axis=1)
    out = range_onehot_unpermute(
        jnp.asarray(x, jnp.bfloat16),
        jnp.asarray(revert),
        jnp.asarray(w, jnp.bfloat16),
        jnp.asarray(valid),
        jnp.asarray(group_sizes),
        topk=TOPK,
        interpret=True,
        **kwargs,
    )
    return np.asarray(out.astype(jnp.float32), np.float64), ref


@pytest.mark.parametrize("tokens", [64, 256, 1000, 1024])
@pytest.mark.parametrize("kind", ["uniform", "all_local", "one_expert", "none_local"])
def test_matches_reference(tokens, kind):
    out, ref = _case(tokens, kind)
    assert out.shape == ref.shape
    assert np.isfinite(out).all()
    # One bf16 rounding of an f32 sum of exact products.
    np.testing.assert_allclose(out, ref, rtol=2**-7, atol=1e-6 * np.abs(ref).max())


# Inkling-2-Small's group holds 72 local experts (48 own + 24 replicated):
# a block's tiles take several chunks.
@pytest.mark.parametrize("tokens", [256, 770])
@pytest.mark.parametrize("kind", ["uniform", "all_local", "none_local"])
def test_many_experts(tokens, kind):
    out, ref = _case(tokens, kind, local=72)
    assert out.shape == ref.shape
    assert np.isfinite(out).all()
    # One bf16 rounding of an f32 sum of exact products.
    np.testing.assert_allclose(out, ref, rtol=2**-7, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("kind", ["uniform", "all_local"])
@pytest.mark.parametrize(
    "chunk_tiles, contract_tiles",
    [
        (16, ()),  # every block spans chunks, each contracted whole
        (48, (8, 16, 24, 32)),  # one-chunk blocks at a smaller size, or whole
        (64, ()),  # one-chunk blocks with no smaller size: contracted whole
    ],
)
def test_chunking_matches_reference(kind, chunk_tiles, contract_tiles):
    # A uniform 256-token block copies ~31 tiles, an all-local one ~130.
    out, ref = _case(
        512,
        kind,
        seed=2,
        chunk_tiles=chunk_tiles,
        contract_tiles=contract_tiles,
    )
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, ref, rtol=2**-7, atol=1e-6 * np.abs(ref).max())


def test_non_finite_routed_row_is_zeroed_not_spread():
    tokens = 512
    rng = np.random.default_rng(1)
    ids = _routing(tokens, "uniform", rng, 16)
    route = int(np.flatnonzero((ids < 16).reshape(-1))[100])
    out, ref = _case(tokens, "uniform", seed=1, poison=route)
    owner = route // TOPK
    others = np.arange(tokens) != owner
    assert np.isfinite(out).all()
    np.testing.assert_allclose(
        out[others], ref[others], rtol=2**-7, atol=1e-6 * np.abs(ref[others]).max()
    )
