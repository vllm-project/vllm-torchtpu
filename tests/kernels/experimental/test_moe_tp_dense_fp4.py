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
"""TP-dense fp4 decode MoE kernel (routing built in the kernel) vs the host reference.

``interpret=True`` runs the kernel body on the host: the in-kernel hit list
(zero-weight and padded routes skipped) and per-expert weights are gated without
a TPU. It does not gate Mosaic lowering.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import (
    pack,
    reference,
    tp_dense_moe_packed,
)

E, K, FS, N, TOPK = 16, 512, 256, 1024, 4


def _case(rows, pad_rows, seed):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((rows, K)), jnp.bfloat16)
    w1 = jnp.asarray(rng.uniform(-6, 6, (E, K, 2 * FS)), jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.uniform(1e-3, 1e-2, (E, K // 128, 2 * FS)), jnp.float32)
    w2 = jnp.asarray(rng.uniform(-6, 6, (E, FS, N)), jnp.float4_e2m1fn)
    s2 = jnp.asarray(rng.uniform(1e-3, 1e-2, (E, FS // 128, N)), jnp.float32)
    ids = np.stack([rng.choice(E, TOPK, replace=False) for _ in range(rows)]).astype(
        np.int32
    )
    tw = rng.uniform(0.1, 1.0, (rows, TOPK)).astype(np.float32)
    tw[0, 1] = 0.0  # a zero-weight route
    if pad_rows:
        tw[rows - pad_rows :] = 0.0  # padded tokens: zero weights, ids arbitrary
        ids[rows - 1, 0] = E + 5
    return x, ids, tw, (w1, s1, w2, s2)


def _gw_hit(ids, tw):
    """The routing operands of `reference`, built on the host."""
    rows = ids.shape[0]
    gw = np.zeros((E, rows, 128), np.float32)
    for r in range(rows):
        for j in range(TOPK):
            if tw[r, j] != 0 and 0 <= ids[r, j] < E:
                gw[ids[r, j], r, :] += tw[r, j]
    hit = np.flatnonzero(gw[:, :, 0].any(axis=1)).astype(np.int32)
    return jnp.asarray(gw), jnp.asarray(hit), jnp.asarray([hit.size], jnp.int32)


@pytest.mark.parametrize("rows,pad_rows", [(8, 0), (8, 3), (16, 5), (24, 0), (8, 8)])
@pytest.mark.parametrize("bd2", [False, True])
def test_matches_reference(rows, pad_rows, bd2):
    x, ids, tw, (w1, s1, w2, s2) = _case(rows, pad_rows, seed=rows + pad_rows)
    W, S = pack(w1, s1, w2, s2)
    out = tp_dense_moe_packed(
        x,
        jnp.asarray(ids),
        jnp.asarray(tw),
        W,
        S,
        fs=FS,
        act="swigluoai",
        bd2=bd2,
        interpret=True,
    )
    gw, hit, nhit = _gw_hit(ids, tw)
    ref = reference(x, gw, w1, s1, w2, s2, hit, nhit, act="swigluoai")
    out = np.asarray(out.astype(jnp.float32))
    ref = np.asarray(ref)
    if pad_rows == rows:
        assert not out.any()
        return
    np.testing.assert_allclose(out, ref, atol=2e-2 * np.abs(ref).max(), rtol=0)
