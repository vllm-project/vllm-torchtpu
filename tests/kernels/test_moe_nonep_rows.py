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
"""TPU_MOE_NONEP_ROWS (non-EP MoE row movement, PP x TP1 prefill): every item
is bitwise vs the default path. "sort": prepare_routed_gmm_inputs' outputs
equal the comparison-sort ones; "permute": the pair gather (interpret mode)
equals the XLA row gather, -0 and NaN rows included; "combine": the pair
combine (interpret mode) equals ragged_gather_reduce_v3's arithmetic (f32
zero, route-order adds of exact bf16 products, one bf16 round), with uneven
and empty experts, invalid routes, NaN rows past the GMM prefix, tokens off
the 64-token blocks and token pieces. Plus moe_gmm's routing and deviceless
tpu7x compiles."""

import functools
import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.extend import core as jax_core  # noqa: E402

from vllm_torchtpu.kernels.megablox import pair_combine as pc  # noqa: E402
from vllm_torchtpu.kernels.megablox import pair_gather as pg  # noqa: E402
from vllm_torchtpu.layers.core import fused_moe_gmm as fmg  # noqa: E402

TOPK = 4


def _bits(a):
    a = np.asarray(a)
    return a.view(np.uint16) if a.dtype.itemsize == 2 else a.view(np.uint32)


def _assert_bitwise(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype
    np.testing.assert_array_equal(_bits(got), _bits(want))


def _routing(t, e, seed, skew=True, empty=(), pad_tokens=0):
    """ids [T, k] (distinct per token), bf16 weights with the last
    ``pad_tokens`` tokens zero (skipped padded tokens)."""
    rng = np.random.default_rng(seed)
    p = np.ones(e)
    if skew:
        p = rng.pareto(1.0, e) + 0.05
    p[list(empty)] = 0
    p /= p.sum()
    ids = np.stack([rng.choice(e, TOPK, replace=False, p=p) for _ in range(t)])
    w = rng.uniform(0.05, 1.0, (t, TOPK)).astype(np.float32)
    if pad_tokens:
        w[-pad_tokens:] = 0
    return jnp.asarray(ids, jnp.int32), jnp.asarray(w).astype(jnp.bfloat16)


def _prepare(monkeypatch, items, x, ids, w, e, skip):
    monkeypatch.setattr(fmg, "_NONEP_ROWS", frozenset(items))
    return fmg.prepare_routed_gmm_inputs(
        x,
        ids,
        w,
        local_num_experts=e,
        topk=TOPK,
        use_ep=False,
        use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
        skip_padded_tokens=skip,
        with_valid_count=True,
    )


def _interpret_gather(monkeypatch, calls):
    real = pg.pair_gather

    def spy(*args, **kwargs):
        calls.append(args[1].shape)
        return real(*args, **kwargs, interpret=True)

    monkeypatch.setattr(pg, "pair_gather", spy)


def test_items():
    assert fmg._nonep_rows_items("") == frozenset()
    assert fmg._nonep_rows_items("all") == {"sort", "combine", "permute"}
    assert fmg._nonep_rows_items("1") == {"sort", "combine", "permute"}
    assert fmg._nonep_rows_items(" sort + combine ") == {"sort", "combine"}
    with pytest.raises(ValueError):
        fmg._nonep_rows_items("sort+fast")


@pytest.mark.parametrize(
    "t,e,skip,empty,pad",
    [
        (1024, 128, True, (3, 77, 127), 37),  # 4096 routes, skewed, empties
        (768, 16, False, (0,), 0),  # 3072 routes, few experts
        (2048, 128, True, (), 0),  # 8192 routes, every route valid
    ],
)
def test_sort_and_permute_bitwise(monkeypatch, t, e, skip, empty, pad):
    rng = np.random.default_rng(t + e)
    x = rng.standard_normal((t, 256)).astype(np.float32)
    x[5, :7] = -0.0
    x[9, 3] = np.nan
    x[11, 4] = np.inf
    x = jnp.asarray(x).astype(jnp.bfloat16)
    ids, w = _routing(t, e, seed=t, empty=empty, pad_tokens=pad)
    old = _prepare(monkeypatch, (), x, ids, w, e, skip)
    calls = []
    _interpret_gather(monkeypatch, calls)
    for items in (("sort",), ("permute",), ("sort", "permute")):
        new = _prepare(monkeypatch, items, x, ids, w, e, skip)
        assert bool(calls) == ("permute" in items)
        calls.clear()
        for name, a, b in zip(
            ("x", "group_sizes", "revert", "weights", "valid", "tokens"),
            old[:6],
            new[:6],
            strict=True,
        ):
            assert a is not None and b is not None, name
            _assert_bitwise(b, a)
        if "sort" in items:
            assert int(new[6][0]) == int(old[1].sum())


@pytest.mark.parametrize("t,h", [(64, 256), (256, 512)])
def test_pair_gather_interpret(t, h):
    rng = np.random.default_rng(t)
    x = rng.standard_normal((t, h)).astype(np.float32)
    x[1, :5] = -0.0
    x[2, 9] = np.nan
    x = jnp.asarray(x).astype(jnp.bfloat16)
    m = 512
    idx = jnp.asarray(rng.integers(0, t, m), jnp.int32)
    idx = idx.at[:4].set(jnp.array([t - 1, 0, 1, t - 2], jnp.int32))
    assert pg.supported(t, m, h, jnp.bfloat16)
    got = pg.pair_gather(x, idx, interpret=True)
    _assert_bitwise(got, x[idx])


def test_pair_gather_supported():
    bf16 = jnp.bfloat16
    assert pg.supported(8192, 32768, 6144, bf16)
    assert pg.supported(16384, 65536, 6144, bf16)
    assert not pg.supported(8192, 32768, 6144, jnp.float32)
    assert not pg.supported(8200, 32768, 6144, bf16)  # source tiles
    assert not pg.supported(8192, 32100, 6144, bf16)  # output blocks
    assert not pg.supported(32768, 131072, 6144, bf16)  # SMEM indices
    assert not pg.supported(8192, 32768, 6100, bf16)  # lanes


def _v3_reference(y, pos, w, valid, t):
    """ragged_gather_reduce_v3's arithmetic: f32 zero, valid routes added in
    route order as exact f32 products, one bf16 round."""
    y32 = np.asarray(y.astype(jnp.float32))
    pos = np.asarray(pos).reshape(t, TOPK)
    w32 = np.asarray(w.astype(jnp.float32)).reshape(t, TOPK)
    valid = np.asarray(valid).reshape(t, TOPK)
    acc = np.zeros((t, y32.shape[1]), np.float32)
    for k in range(TOPK):
        term = y32[pos[:, k]] * w32[:, k : k + 1]
        acc = np.where(valid[:, k : k + 1], acc + term, acc).astype(np.float32)
    return jnp.asarray(acc).astype(jnp.bfloat16)


def _combine_case(t, e, h, seed, skip=True, empty=(), pad=0):
    ids, w = _routing(t, e, seed, empty=empty, pad_tokens=pad)
    ids_flat = np.asarray(ids).reshape(-1)
    w_flat = np.asarray(w.astype(jnp.float32)).reshape(-1)
    valid = (w_flat != 0) if skip else np.ones_like(w_flat, bool)
    keys = np.where(valid, ids_flat, e)
    order = np.argsort(keys, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(order.size)
    gs = np.bincount(ids_flat[valid], minlength=e).astype(np.int32)
    count = int(valid.sum())
    rng = np.random.default_rng(seed + 1)
    y = (rng.standard_normal((t * TOPK, h)) * 3).astype(np.float32)
    y[:count:97] = -0.0
    y[count:] = np.nan  # rows past the computed prefix are never written
    return (
        jnp.asarray(y).astype(jnp.bfloat16),
        jnp.asarray(gs),
        jnp.asarray(pos.astype(np.int32)),
        w.reshape(-1),
        jnp.asarray(valid),
    )


def _interpret_combine(monkeypatch, calls):
    real = pc.pair_combine

    def spy(*args, **kwargs):
        calls.append(args[1].shape[0])
        return real(*args, **kwargs, interpret=True)

    monkeypatch.setattr(pc, "pair_combine", spy)


@pytest.mark.parametrize(
    "t,e,skip,empty,pad,max_routes",
    [
        (256, 128, True, (1, 50), 20, None),  # one call
        (200, 16, True, (), 9, None),  # tokens padded to 256
        (448, 32, False, (5,), 0, 1024),  # pieces of 256 + 192 tokens
    ],
)
def test_pair_combine_matches_v3(monkeypatch, t, e, skip, empty, pad, max_routes):
    if max_routes is not None:
        monkeypatch.setattr(pc, "_MAX_ROUTES", max_routes)
    y, gs, pos, w, valid = _combine_case(t, e, 256, seed=t, skip=skip, empty=empty, pad=pad)
    calls = []
    _interpret_combine(monkeypatch, calls)
    assert fmg._nonep_pair_combine_ok(y, TOPK, w)
    got = fmg._nonep_pair_combine(y, gs, pos, w, valid, num_tokens=t, topk=TOPK)
    per, padded = fmg._nonep_pair_tokens(t, TOPK)
    assert sum(calls) == padded * TOPK and max(calls) <= per * TOPK
    _assert_bitwise(got, _v3_reference(y, pos, w, valid, t))


class _FakeSc:
    num_lanes = 16
    num_cores = 2
    num_subcores = 16


class _FakeTpu:
    num_lanes = 128
    vmem_capacity_bytes = 1024 * 1024
    sparse_core = _FakeSc()


@pytest.mark.parametrize("on", [False, True])
def test_moe_gmm_routes_v3_steps(monkeypatch, on):
    """moe_gmm's non-EP step that takes v3 takes the pair combine with the
    item; its result is v3's arithmetic."""
    import inspect

    if "_routed_mlp(" not in inspect.getsource(fmg.moe_gmm):
        pytest.skip("this tree's moe_gmm runs the GMMs inline; the routing stub needs _routed_mlp")
    monkeypatch.setattr(fmg, "_NONEP_ROWS", frozenset(("combine",) if on else ()))
    monkeypatch.setattr(fmg.pltpu, "get_tpu_info", lambda: _FakeTpu())
    monkeypatch.setattr(fmg, "get_sparse_core_info", lambda info: _FakeSc())
    monkeypatch.setattr(fmg, "token_block_alignment", lambda h, info: 64)
    v3_calls, pair_calls = [], []
    monkeypatch.setattr(
        fmg, "ragged_gather_reduce_v3", lambda *a, **k: v3_calls.append(1) or a[0][:1]
    )
    _interpret_combine(monkeypatch, pair_calls)
    # Routes above the one-hot cutoff (2048); gmm2 rows x 4 B >= 60% of the
    # fake VMEM.
    t, e, h = 1024, 32, 128
    y, gs, pos, w, valid = _combine_case(t, e, h, seed=3, pad=11)
    monkeypatch.setattr(fmg, "_routed_mlp", lambda *a, **k: y)
    out = fmg.moe_gmm(
        y, None, None, None, None, None, None, gs, pos, w, valid, pos,
        activation="swigluoai", num_tokens=t, topk=TOPK, use_ep=False,
        use_sparse_core=True, onehot_moe_permute_threshold=2048,
    )  # fmt: skip
    assert bool(v3_calls) != on and bool(pair_calls) == on
    if on:
        _assert_bitwise(out, _v3_reference(y, pos, w, valid, t))


def _tpu7x_mesh():
    from jax.experimental import topologies
    from jax.sharding import Mesh

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    return Mesh(np.array(topo.devices[:1]), ("x",))


def test_pair_gather_compiles_for_tpu7x():
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = _tpu7x_mesh()
    sh = NamedSharding(mesh, P())
    t, m, h = 8192, 32768, 6144
    args = (
        jax.ShapeDtypeStruct((t, h), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((m,), jnp.int32, sharding=sh),
    )
    f = jax.jit(lambda *a: pg.pair_gather(*a))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()


def test_pair_combine_8192_compiles_for_tpu7x():
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = _tpu7x_mesh()
    sh = NamedSharding(mesh, P())
    t, h = 8192, 6144
    r = t * TOPK
    args = (
        jax.ShapeDtypeStruct((r, h), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((128,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((r,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((r,), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((r,), jnp.bool_, sharding=sh),
    )
    f = jax.jit(
        lambda y, gs, pos, w, v: fmg._nonep_pair_combine(
            y, gs, pos, w, v, num_tokens=t, topk=TOPK
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        f.lower(*args).compile()


def test_items_e4m3():
    assert fmg._nonep_rows_items("combine+e4m3") == {"combine", "e4m3"}
    assert fmg._nonep_rows_items("all+e4m3") == {"sort", "combine", "permute", "e4m3"}
    assert "e4m3" not in fmg._nonep_rows_items("all")


def _f32_gathers(jaxpr):
    n = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "gather" and eqn.outvars[0].aval.dtype == jnp.float32:
            n += 1
        for sub in jax_core.jaxprs_in_params(eqn.params):
            n += _f32_gathers(sub)
    return n


@pytest.mark.parametrize(
    "t,skip,pad",
    [(1024, True, 37), (2048, False, 0), (512, True, 5)],  # 4096, 8192, 2048 routes
)
def test_e4m3_row_scales_sorted_with_routes(monkeypatch, t, skip, pad):
    """prepare_routed_gmm_inputs(row_scale=...) on the non-EP path: the routed
    rows come with row_scale[tokens], bit for bit, invalid routes included.
    Past the counting sort's envelope the scales ride the argsort's payload,
    so no f32 gather is traced; within it they are gathered."""
    monkeypatch.setattr(fmg, "_NONEP_ROWS", frozenset(("e4m3",)))
    monkeypatch.setattr(fmg, "_COUNTING_SORT", True)
    monkeypatch.setattr(fmg, "_SINGLE_SORT", True)
    e = 128
    ids, w = _routing(t, e, seed=t, empty=(3,), pad_tokens=pad)
    x = jnp.zeros((t, 256), jnp.float8_e4m3fn)
    scale = jax.random.uniform(jax.random.key(t), (t, 1), jnp.float32)

    def prep(s):
        return fmg.prepare_routed_gmm_inputs(
            x,
            ids,
            w,
            local_num_experts=e,
            topk=TOPK,
            use_ep=False,
            use_sparse_core=True,
            onehot_moe_permute_threshold=2048,
            skip_padded_tokens=skip,
            with_valid_count=True,
            row_scale=s,
        )

    (_, got), *_, tokens, _ = prep(scale)
    _assert_bitwise(got, scale[tokens])
    payload = t * TOPK > fmg._SINGLE_SORT_MAX_ROWS
    assert _f32_gathers(jax.make_jaxpr(prep)(scale).jaxpr) == (0 if payload else 1)


@pytest.mark.parametrize("t,skip,pad", [(1024, True, 37), (768, False, 0)])
def test_e4m3_rows_equal_quantized_permuted_rows(monkeypatch, t, skip, pad):
    """TPU_MOE_NONEP_ROWS "e4m3": fused_moe_func hands gate_up e4m3 rows and
    row scales that equal quantize_rows_fp8 of the bf16 rows the plain path
    hands it (gate_up's own per-row quant on one k tile), bit for bit, on the
    same groups. The GMM is stubbed to capture its inputs."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.megablox import gmm_v2 as G

    e, h = 128, 256
    ids, w = _routing(t, e, seed=t, pad_tokens=pad)
    x = jax.random.normal(jax.random.key(t), (t, h), jnp.float32).astype(jnp.bfloat16)
    x = x.at[5].set(0)  # all-zero token: scale 0
    w1 = jnp.zeros((e, h, 2 * h), jnp.float4_e2m1fn)
    w2 = jnp.zeros((e, h, h), jnp.float4_e2m1fn)
    s1 = jnp.ones((e, h // 128, 1, 2 * h), jnp.float32)
    s2 = jnp.ones((e, h // 128, 1, h), jnp.float32)
    monkeypatch.setattr(envs, "TPU_GMM_FP8_W8A8", True)
    monkeypatch.setattr(fmg, "decode_stream_applies", lambda *a, **k: False)
    seen = {}

    def stub(lhs, w1_, w2_, gs, **kw):
        seen["lhs"], seen["scale"], seen["gs"] = lhs, kw.get("lhs_scale"), gs
        return jnp.zeros((lhs.shape[0], h), jnp.bfloat16)

    monkeypatch.setattr(fmg, "gmm_v2_mlp", stub)
    # Combine through XLA (stubbed GMM output is all zeros anyway).
    monkeypatch.setattr(fmg, "_NONEP_ROWS", frozenset())
    jax.clear_caches()
    def run():
        with jax.disable_jit():  # the stub captures concrete arrays
            return _run()

    _run = functools.partial(
        fmg.fused_moe_func, x, w1, w2, s1, s2, None, None, w, ids,
        jnp.zeros((), jnp.int32), topk=TOPK, activation="swigluoai",
        use_ep=False, use_sparse_core=True, onehot_moe_permute_threshold=2048,
        skip_padded_tokens=skip,
    )
    run()
    base_lhs, base_gs = seen["lhs"], seen["gs"]
    assert seen["scale"] is None and base_lhs.dtype == jnp.bfloat16
    monkeypatch.setattr(fmg, "_NONEP_ROWS", frozenset(("e4m3",)))
    jax.clear_caches()  # fused_moe_func is jitted; the items are read at trace
    run()
    assert seen["lhs"].dtype == jnp.float8_e4m3fn and seen["scale"] is not None
    np.testing.assert_array_equal(np.asarray(seen["gs"]), np.asarray(base_gs))
    rows = int(np.asarray(base_gs).sum())
    want8, want_s = G.quantize_rows_fp8(base_lhs[:rows])
    np.testing.assert_array_equal(
        np.asarray(seen["lhs"][:rows]).view(np.uint8), np.asarray(want8).view(np.uint8)
    )
    np.testing.assert_array_equal(np.asarray(seen["scale"][:rows]), np.asarray(want_s))
