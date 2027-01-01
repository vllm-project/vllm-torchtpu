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
"""TPU_MOE_ROUTE_PREP: `moe_route_prep.route_prep` (Pallas interpret) gives
the XLA path's group sizes, permute and combine one-hots bit for bit, and
`fused_moe_func` with the flag on returns the same bits as with it off."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.megablox import moe_route_prep as R
from vllm_torchtpu.layers.core import fused_moe_gmm as F

_ROUTE_PREP = R.route_prep
# ROUTE_PREP_ON_TPU=1 runs the kernel compiled (on a TPU host) instead of interpreted.
_INTERPRET = os.environ.get("ROUTE_PREP_ON_TPU", "0") != "1"


def _case(num_tokens, topk, groups, ep, start, seed, bad=True):
    rng = np.random.default_rng(seed)
    total = groups * ep
    # Distinct experts per token, like a top-k (ties within a token's routes
    # and across tokens both occur: few local groups, many tokens).
    ids = np.stack([rng.choice(total, topk, replace=False) for _ in range(num_tokens)])
    ids = np.where(rng.random(ids.shape) < 0.05, -1, ids).astype(np.int32)
    w = rng.uniform(0.01, 1.0, ids.shape).astype(np.float32)
    if bad:
        w[0, 0] = np.nan
        w[-1, -1] = np.inf
    return jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(start)


def _reference(ids, w, start, groups):
    """fused_moe_func's EP remap + prepare_routed_gmm_inputs + moe_gmm's dense
    one-hot matrices."""
    num_tokens, topk = ids.shape
    w = jnp.where(jnp.isfinite(w), w, 0)
    local = ids - start
    valid = (local >= 0) & (local < groups)
    w = jnp.where(valid, w, 0)
    ids = jnp.where(valid, local, -1)
    hidden = jnp.ones((num_tokens, 128), jnp.bfloat16)
    _, sizes, revert, w_flat, vmask, *_ = F.prepare_routed_gmm_inputs(
        hidden,
        ids,
        w,
        local_num_experts=groups,
        topk=topk,
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=num_tokens * topk,
    )
    oh = jax.nn.one_hot(revert.reshape(num_tokens, topk), revert.size, dtype=w.dtype)
    perm = oh.sum(axis=1)
    comb = (
        oh
        * w_flat.reshape(num_tokens, topk)[..., None]
        * vmask.reshape(num_tokens, topk)[..., None]
    ).sum(axis=1)
    return perm, comb, sizes


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


CASES = [  # tokens, topk, local groups, ep, start
    (8, 4, 18, 8, 0),
    (24, 4, 18, 8, 36),
    (40, 4, 18, 8, 126),
    (32, 4, 18, 8, 54),
    (16, 8, 6, 4, 6),
    (48, 4, 18, 8, 72),
    (64, 4, 18, 8, 18),
    (96, 4, 18, 8, 90),
]


@pytest.mark.parametrize("t,k,g,ep,start", CASES)
def test_route_prep_bitwise(t, k, g, ep, start):
    ids, w, s = _case(t, k, g, ep, start, seed=t + start)
    perm, comb, sizes = R.route_prep(ids, w, s, num_groups=g, interpret=_INTERPRET)
    rp, rc, rs = jax.jit(_reference, static_argnums=3)(ids, w, s, g)
    assert perm.shape == rp.shape == (t, t * k) and comb.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(sizes), np.asarray(rs))
    np.testing.assert_array_equal(_bits(perm), _bits(rp))
    np.testing.assert_array_equal(_bits(comb), _bits(rc))
    assert int(np.asarray(sizes).sum()) > 0  # some routes are local


def test_route_prep_fault_control():
    """The test sees a tie-break change: reversing the order among routes of
    the same expert moves rows of the permute."""
    t, k, g, ep, start = 24, 4, 18, 8, 36
    ids, w, s = _case(t, k, g, ep, start, seed=1)
    perm, _, _ = R.route_prep(ids, w, s, num_groups=g, interpret=_INTERPRET)
    rev = ids[::-1]  # same multiset per expert, other route order
    rp, _, _ = jax.jit(_reference, static_argnums=3)(rev, w[::-1], s, g)
    assert not np.array_equal(_bits(perm), _bits(rp[::-1]))


def _fused(monkeypatch, on, t, start, row_mask):
    jax.clear_caches()  # the flags are read at trace time
    k, g, ep, h = 4, 18, 8, 256
    ids, w, s = _case(t, k, g, ep, start, seed=100 + t)
    hidden = jax.random.normal(jax.random.key(t), (t, h), jnp.float32).astype(
        jnp.bfloat16
    )
    hidden = hidden.at[1, 3].set(jnp.nan)
    w1 = jnp.zeros((g, h, 2 * h), jnp.float4_e2m1fn)
    w2 = jnp.zeros((g, h, h), jnp.float4_e2m1fn)
    monkeypatch.setattr(envs, "TPU_MOE_ROUTE_PREP", on)
    monkeypatch.setattr(envs, "TPU_MOE_DECODE_STREAM_ROW_MASK", row_mask)
    monkeypatch.setattr(F, "decode_stream_applies", lambda *a, **kw: True)

    def fake_mlp(x, w1, w2, gs, **kw):
        # Depends on every row and on the group sizes; rows past the prefix
        # are garbage (NaN) like unwritten kernel output.
        rows = jnp.arange(x.shape[0])[:, None]
        tot = gs.sum()
        out = (x.astype(jnp.float32) * 1.5 + jnp.cumsum(gs)[rows % gs.shape[0]]).astype(
            x.dtype
        )
        out = jnp.where(rows < tot, out, jnp.nan).astype(x.dtype)
        if kw.get("row_mask"):
            return out, (rows < tot).astype(jnp.int32)
        return out

    monkeypatch.setattr(F, "gmm_v2_mlp", fake_mlp)
    called = []
    monkeypatch.setattr(
        R, "route_prep", lambda *a, **kw: called.append(1) or _ROUTE_PREP(*a, **kw)
    )
    monkeypatch.setattr(F, "_DENSE_FP4_MAX_TOKENS", 0)
    out = F.fused_moe_func(
        hidden,
        w1,
        w2,
        None,
        None,
        None,
        None,
        w,
        ids,
        experts_start=s,
        topk=k,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=t * k,
    )
    return out, bool(called)


@pytest.mark.parametrize("t,start", [(24, 36), (40, 0), (8, 126)])
@pytest.mark.parametrize("row_mask", [True, False])
def test_fused_moe_route_prep_bitwise(monkeypatch, t, start, row_mask):
    ref, used_ref = _fused(monkeypatch, False, t, start, row_mask)
    new, used = _fused(monkeypatch, True, t, start, row_mask)
    assert not used_ref, "ref used"
    assert used, "new not used"
    assert new.shape == ref.shape == (t, 256)
    np.testing.assert_array_equal(_bits(new), _bits(ref))
    assert np.isfinite(np.asarray(new[2:].astype(jnp.float32))).all()


@pytest.mark.parametrize("t", [8, 16, 24, 32, 40, 48, 64])
def test_route_prep_compiles_for_tpu7x(monkeypatch, t):
    """Deviceless tpu7x compile at the c16 decode shapes (topk 4, 18 groups)."""
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    mesh = Mesh(np.array(topo.devices), ("x",))
    sh = NamedSharding(mesh, P("x"))
    n = len(topo.devices)
    args = (
        jax.ShapeDtypeStruct((n * t, 4), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((n * t, 4), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((n,), jnp.int32, sharding=sh),
    )

    def body(ids, w, s):
        p, c, g = R.route_prep(ids, w, s[0], num_groups=18, interpret=False)
        return p, c, g

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 3,
            out_specs=(P("x"),) * 3,
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = fn.lower(*args)
    assert "tpu_custom_call" in lowered.as_text()  # the Mosaic kernel, not interpret
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered.compile()
