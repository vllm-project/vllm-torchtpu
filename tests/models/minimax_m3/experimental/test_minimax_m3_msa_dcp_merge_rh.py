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
"""`msa_dcp_merge_rh.merge` in interpret mode over 8 CPU devices against a
float64 LSE merge (XLA_FLAGS=--xla_force_host_platform_device_count=8)."""

import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (  # noqa: E402
    msa_dcp_merge_rh as rhm,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4  # noqa: E402

N, H, D = 8, 64, 128


@pytest.fixture(autouse=True)
def _d_tree(monkeypatch):
    """Tests written on the decode tree: its code paths (`d_tree`)."""
    from tests.models.minimax_m3.experimental.d_tree import pin_d_tree

    pin_d_tree(monkeypatch)


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices(order):
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]


ORDERS = [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)]


@pytest.mark.parametrize("order", ORDERS)
def test_layout_table_owners(order):
    tab = rhm.layout_table(_devices(order))
    for k in range(N):
        assert tab[rhm.rh.OWN, tab[rhm.OWNER + k, 0]] == k
    assert (tab[rhm.OWNER:] == tab[rhm.OWNER:, :1]).all()


def _inputs(num_tokens, seed=3):
    rng = np.random.default_rng(seed)
    o = rng.standard_normal((N, H, num_tokens, D)).astype(np.float32)
    o = np.array(jnp.asarray(o, jnp.bfloat16).astype(jnp.float32))
    lse = rng.uniform(-30.0, 30.0, (N, H, num_tokens)).astype(np.float32)
    # Ranks that attended nothing for a token: -inf LSE and a zero partial
    # (as msa_sparse_attention_lse writes it).
    dead = rng.random((N, H, num_tokens)) < 0.2
    lse[dead] = -np.inf
    o[dead] = 0.0
    lse[:, :, 5] = -np.inf  # a token no rank attended
    o[:, :, 5] = 0.0
    return o, lse


def _reference(o, lse):
    """float64 merge, rounded to bf16, unrotated: [T, H, D]."""
    lse64 = lse.astype(np.float64)
    peak = lse64.max(axis=0)
    peak = np.where(np.isinf(peak), 0.0, peak)
    w = np.exp(lse64 - peak[None])
    s = w.sum(axis=0)
    w = np.where(s[None] > 0, w / np.where(s > 0, s, 1.0)[None], 0.0)
    merged = np.where(w[..., None] > 0, o.astype(np.float64) * w[..., None], 0.0).sum(axis=0)
    merged = np.asarray(jnp.asarray(merged, jnp.bfloat16).astype(jnp.float32), np.float64)
    out = merged @ msa_fp4.hadamard(D).T.astype(np.float64) / D
    return out.transpose(1, 0, 2)


@pytest.mark.parametrize(
    "num_tokens,wire,order,parts",
    [(32, "i8", ORDERS[0], 1), (16, "bf16", ORDERS[1], 2), (64, "bf16", ORDERS[0], 4),
     (96, "i8", ORDERS[1], 2)],
)
def test_merge_matches_reference(monkeypatch, num_tokens, wire, order, parts):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(rhm, "DIRECT_MAX_TOKENS", 0)  # the tree at every size
    rhm._call.cache_clear()
    tab = rhm.layout_table(_devices(order))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def body(o, lse, rank):
        return rhm.merge(o[0], lse[0], rank, tab, "x", wire=wire, parts=parts,
                         interpret=True)[None]

    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 3, out_specs=P("x"),
                              check_vma=False))
    o, lse = _inputs(num_tokens)
    got = f(jnp.asarray(o, jnp.bfloat16), jnp.asarray(lse), jnp.arange(N, dtype=jnp.int32))
    got = np.asarray(got.astype(jnp.float32))  # [N, T, H / N, D]
    got = got.transpose(1, 0, 2, 3).reshape(num_tokens, H, D)
    ref = _reference(o, lse)
    assert np.isfinite(got).all()
    assert (got[5] == 0).all()
    err = np.linalg.norm(got - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-30)
    live = np.linalg.norm(ref, axis=-1) > 0
    # bf16: one rounding of each wire partial (~2^-9) on top of the reference's;
    # int8: per-row absmax (~1/254 of the row's max per element) twice.
    tol = 2e-2 if wire == "i8" else 8e-3
    assert np.median(err[live]) < tol / 3, np.median(err[live])
    assert err[live].max() < tol, err[live].max()


@pytest.mark.parametrize("num_tokens,wire", [(16, "bf16"), (32, "i8"), (128, "i8")])
def test_merge_parts_same_bits(monkeypatch, num_tokens, wire):
    """Head parts change when a part goes on to the next hop, not its values:
    the default parts and four parts give the bits of one part."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(rhm, "DIRECT_MAX_TOKENS", 0)  # the tree at every size
    tab = rhm.layout_table(_devices(ORDERS[0]))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    o, lse = _inputs(num_tokens)
    outs = []
    for parts in (1, None, 4):
        rhm._call.cache_clear()

        def body(o, lse, rank, parts=parts):
            return rhm.merge(o[0], lse[0], rank, tab, "x", wire=wire, parts=parts,
                             interpret=True)[None]

        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("x"),) * 3,
                                  out_specs=P("x"), check_vma=False))
        outs.append(np.asarray(f(jnp.asarray(o, jnp.bfloat16), jnp.asarray(lse),
                                 jnp.arange(N, dtype=jnp.int32)).astype(jnp.float32)))
    assert rhm.default_parts(wire, num_tokens) == 2
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0], outs[2])


@pytest.mark.parametrize(
    "tokens,rh_max,i8_min,wire",
    [(16, 512, 64, "bf16"), (48, 512, 64, "bf16"), (64, 512, 64, "i8"), (480, 512, 64, "i8"),
     (192, 512, 0, "bf16"), (512, 384, 64, None), (192, 0, 64, None), (1024, 512, 64, None)],
)
def test_merge_rh_wire(monkeypatch, tokens, rh_max, i8_min, wire):
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads

    model_plan.pin_value("dcp_heads_merge_rh_max_tokens", rh_max, monkeypatch)
    model_plan.pin_value("dcp_heads_merge_rh_i8_min_tokens", i8_min, monkeypatch)
    out = jax.ShapeDtypeStruct((H, tokens, D), jnp.bfloat16)
    assert msa_dcp_heads.merge_rh_wire(out) == wire


def test_merge_rh_table_layouts(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads

    model_plan.pin_value("dcp_heads_merge_rh_max_tokens", 512, monkeypatch)
    devs = _devices(ORDERS[1])
    assert (msa_dcp_heads.merge_rh_table(devs, N) == rhm.layout_table(devs)).all()
    assert msa_dcp_heads.merge_rh_table(devs[:4], 4) is None
    one_core = [_Dev(i, (i % 4, i // 4, 0), 0) for i in range(N)]  # 8 single-core chips
    assert msa_dcp_heads.merge_rh_table(one_core, N) is None
    model_plan.pin_value("dcp_heads_merge_rh_max_tokens", 0, monkeypatch)
    assert msa_dcp_heads.merge_rh_table(devs, N) is None


@pytest.mark.parametrize(
    "num_tokens,order", [(16, ORDERS[0]), (32, ORDERS[1]), (64, ORDERS[0])]
)
def test_direct_merge_same_bits_as_all_to_all(monkeypatch, num_tokens, order):
    """Steps of up to `DIRECT_MAX_TOKENS` rows merge in one hop: the bits of
    the all-to-all merge (`msa_dcp_heads._merge_partials_a2a`), close to the
    float64 merge (also at 32 / 64 rows, past the default limit)."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads

    limit = max(rhm.DIRECT_MAX_TOKENS, num_tokens)
    monkeypatch.setattr(rhm, "DIRECT_MAX_TOKENS", limit)
    rhm._call_direct.cache_clear()
    tab = rhm.layout_table(_devices(order))
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def run(merge):
        f = jax.jit(jax.shard_map(merge, mesh=mesh, in_specs=(P("x"),) * 3,
                                  out_specs=P("x"), check_vma=False))
        ranks = jnp.arange(N, dtype=jnp.int32)
        got = f(jnp.asarray(o, jnp.bfloat16), jnp.asarray(lse), ranks)
        return np.asarray(got.astype(jnp.float32))

    o, lse = _inputs(num_tokens, seed=num_tokens)
    direct = run(lambda o, lse, rank: rhm.merge(
        o[0], lse[0], rank, tab, "x", wire="bf16", interpret=True)[None])
    a2a = run(lambda o, lse, rank: msa_dcp_heads._merge_partials_a2a(
        o[0], lse[0], "x", interpret=True)[None])
    np.testing.assert_array_equal(direct, a2a)
    got = direct.transpose(1, 0, 2, 3).reshape(num_tokens, H, D)
    ref = _reference(o, lse)
    assert (got[5] == 0).all()
    norm = np.linalg.norm(ref, axis=-1)
    err = np.linalg.norm(got - ref, axis=-1) / np.maximum(norm, 1e-30)
    assert err[norm > 0].max() < 8e-3, err[norm > 0].max()
