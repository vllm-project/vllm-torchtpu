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
"""kernels/megablox/pair_combine.py (TPU_MOE_PAIR_COMBINE): the TensorCore
combine by routed-row pairs in interpret mode against the XLA combine, its
shape rules, fused_moe_gmm's routing to it, and a deviceless tpu7x compile."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.megablox import pair_combine as pc  # noqa: E402

TOPK = 4


def _case(num_tokens, hidden, num_experts=8, seed=0, invalid=0.1):
    """Expert-sorted rows x [T * k, H], each route's row, weights, valid."""
    rng = np.random.default_rng(seed)
    routes = num_tokens * TOPK
    ids = rng.integers(0, num_experts, routes)
    order = np.argsort(ids, kind="stable")
    revert = np.empty_like(order)
    revert[order] = np.arange(routes)
    x = jnp.asarray(rng.standard_normal((routes, hidden)), jnp.bfloat16)
    w = jnp.asarray(rng.random(routes), jnp.bfloat16)
    valid = jnp.asarray(rng.random(routes) >= invalid)
    return x, jnp.asarray(revert, jnp.int32), w, valid


def _reference(x, pos, w, valid, num_tokens):
    rows = x[pos].astype(jnp.float32) * w[:, None].astype(jnp.float32)
    rows = jnp.where(valid[:, None], rows, 0)
    return rows.reshape(num_tokens, TOPK, -1).sum(1)


def test_supported():
    bf16 = jnp.bfloat16
    assert pc.supported(1024, 4096, 6144, TOPK, bf16, bf16)
    assert not pc.supported(1000, 4000, 6144, TOPK, bf16, bf16)  # token blocks
    assert not pc.supported(1024, 4096, 6144, TOPK, bf16, jnp.float32)
    assert not pc.supported(1024, 4096, 6100, TOPK, bf16, bf16)  # lanes
    assert not pc.supported(16384, 65536, 6144, TOPK, bf16, bf16)  # SMEM routes


@pytest.mark.parametrize("num_tokens", [64, 128])
def test_pair_combine_interpret(num_tokens):
    x, pos, w, valid = _case(num_tokens, 256, seed=num_tokens)
    got = pc.pair_combine(x, pos, w, valid, topk=TOPK, interpret=True)
    want = _reference(x, pos, w, valid, num_tokens)
    assert got.shape == (num_tokens, 256) and got.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want), rtol=2**-7, atol=2**-6
    )


def test_compiles_for_tpu7x():
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    mesh = Mesh(np.array(topo.devices[:1]), ("x",))
    sh = NamedSharding(mesh, P())
    t, h = 4096, 6144
    assert pc.supported(t, t * TOPK, h, TOPK, jnp.bfloat16, jnp.bfloat16)
    args = (
        jax.ShapeDtypeStruct((t * TOPK, h), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((t * TOPK,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((t * TOPK,), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((t * TOPK,), jnp.bool_, sharding=sh),
    )
    f = jax.jit(lambda *a: pc.pair_combine(*a, topk=TOPK))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()


@pytest.mark.parametrize("flag", [False, True])
def test_moe_gmm_routes_to_pair_combine(monkeypatch, flag):
    """fused_moe_gmm's non-EP combine takes the pair kernel only with the flag
    (prefill-sized top-4 steps); its result matches the XLA combine."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

    monkeypatch.setattr(envs, "TPU_MOE_PAIR_COMBINE", flag)
    calls = []
    real = pc.pair_combine

    def spy(*args, **kwargs):
        calls.append(args[1].shape)
        return real(*args, **kwargs, interpret=True)

    monkeypatch.setattr(pc, "pair_combine", spy)
    t, h, e = 1024, 256, 8
    x, pos, w, valid = _case(t, h, num_experts=e, seed=1, invalid=0.0)
    group_sizes = jnp.full((e,), t * TOPK // e, jnp.int32)
    monkeypatch.setattr(fmg, "gmm_wrapper", lambda lhs, *a, **k: lhs)
    w1 = jnp.zeros((e, h, 2 * h), jnp.bfloat16)  # the GMMs are stubbed
    w2 = jnp.zeros((e, h, h), jnp.bfloat16)
    out = fmg.moe_gmm(
        x, w1, None, None, w2, None, None, group_sizes, pos, w, valid,
        jnp.zeros((t * TOPK,), jnp.int32),
        activation="silu", num_tokens=t, topk=TOPK, use_ep=False,
        use_sparse_core=False,
    )  # fmt: skip
    want = _reference(x, pos, w, valid, t)
    assert bool(calls) == flag
    np.testing.assert_allclose(
        np.asarray(out, np.float32), np.asarray(want), rtol=2**-7, atol=2**-6
    )
