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
"""The one-shot TP all-reduce (`tp_all_reduce.all_reduce_oneshot`) and its
row range (`pallas_all_reduce.set_oneshot_rows`, MiniMax M3 plan knob
tp_ar_oneshot_rows; env fallback TPU_TP_PALLAS_ALL_REDUCE_ONESHOT_ROWS)."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402

N = 8


@pytest.fixture
def par(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setattr(par, "_ONESHOT_ROWS", None)
    monkeypatch.setattr(par, "_ONESHOT_SET", False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_ONESHOT_ROWS", 0,
                        raising=False)
    return par


def _route_calls(monkeypatch, par):
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce_oneshot",
                        lambda x, r, n, e=False: calls.append("oneshot") or x)
    monkeypatch.setattr(par.kernel, "all_reduce",
                        lambda x, r, n, d=0, e=False: calls.append("pallas") or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append("hier") or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, *a, **k: calls.append("rh") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    return calls


def test_parse_oneshot_rows(par):
    assert par.parse_oneshot_rows("") is None
    assert par.parse_oneshot_rows("off") is None
    assert par.parse_oneshot_rows("40-64") == (40, 64)
    assert par.parse_oneshot_rows("48") == (1, 48)
    for bad in ("64-40", "0-8", "x"):
        with pytest.raises(ValueError):
            par.parse_oneshot_rows(bad)


def test_knob_over_env(par, monkeypatch):
    """The knob's range when set; else the env var's rows 1-N; else off."""
    assert par.oneshot_rows() is None
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_ONESHOT_ROWS", 48,
                        raising=False)
    assert par.oneshot_rows() == (1, 48)
    par.set_oneshot_rows("40-64")
    assert par.oneshot_rows() == (40, 64)
    par.set_oneshot_rows("")
    assert par.oneshot_rows() == (1, 48)


@pytest.mark.parametrize("small", [False, True])
def test_oneshot_only_inside_the_range(par, monkeypatch, small):
    """tp_ar_oneshot_rows "40-64": the 40..64-row buckets (multiples of 8) run
    the one-shot kernel ahead of every other path (the small path included);
    the buckets outside keep their path."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier

    devs = [type("D", (), dict(id=i, coords=((i // 2) % 2, (i // 2) // 2, 0),
                               core_on_chip=i % 2))() for i in range(N)]
    tab = hier.layout_table(devs)
    par.set_oneshot_rows("40-64")
    got = {}
    for rows in (8, 16, 32, 40, 48, 56, 64, 72, 96):
        calls = _route_calls(monkeypatch, par)
        body = par._body(N, 786432, "x", direct_rows=16, hier_rows=64, hier_tab=tab,
                         hier_mode="full", hier_min_rows=32, rh_tab=tab,
                         rh_min_rows=64, rh_mode="bf16",
                         small_tab=tab if small else None,
                         small_mode="full" if small else None,
                         oneshot=par.oneshot_rows())
        body(np.zeros((rows, 6144), np.float32), None)
        (got[rows],) = calls
    inside = {r for r, c in got.items() if c == "oneshot"}
    assert inside == {40, 48, 56, 64}, got
    # Off: no bucket takes it.
    calls = _route_calls(monkeypatch, par)
    par._body(N, 786432, "x", oneshot=None)(np.zeros((48, 6144), np.float32), None)
    assert calls == ["pallas"]


def test_oneshot_selftest_rows(par):
    par.set_oneshot_rows("40-64")
    assert par._oneshot_selftest_rows() == (40, 64)
    par.set_oneshot_rows("33-39")
    assert par._oneshot_selftest_rows() == ()


def test_oneshot_ok():
    assert flat.oneshot_ok(64, 6144, N)
    assert not flat.oneshot_ok(60, 6144, N)  # not whole sublane tiles
    assert not flat.oneshot_ok(1024, 6144, N)  # past the VMEM cap


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(
        flat.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    flat._call.cache_clear()
    flat._call_oneshot.cache_clear()
    yield
    flat._call.cache_clear()
    flat._call_oneshot.cache_clear()


def _run(parts, oneshot):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    rows = parts.shape[1]
    if oneshot:
        fn = lambda x, r: flat.all_reduce_oneshot(x, r, N)  # noqa: E731
    else:
        fn = lambda x, r: flat.all_reduce(x, r, N, 16)  # noqa: E731
    f = jax.shard_map(fn, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"),
                      check_vma=False)
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)
    out = jax.jit(f)(x, ranks)
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


@pytest.mark.parametrize("rows", [8, 16, 32, 40, 48, 64])
def test_oneshot_same_bits_as_flat(interpret, rows):
    """Each element summed in rank order in f32: the flat kernel's bits."""
    rng = np.random.default_rng(rows)
    parts = rng.standard_normal((N, rows, 2048)).astype(np.float32)
    got = _run(parts, True)
    want = _run(parts, False)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want[i])


def test_oneshot_cost_estimate_and_unchecked_dma():
    """_call_oneshot disables bounds/semaphore checks (as _call) and attaches
    cost_estimate iff estimate=True."""
    plain = flat._call_oneshot(N, 48, 6144, False)
    est = flat._call_oneshot(N, 48, 6144, True)
    rank = jax.ShapeDtypeStruct((1,), jnp.int32)
    x = jax.ShapeDtypeStruct((48, 6144), jnp.bfloat16)
    (pe,) = [e for e in jax.make_jaxpr(plain)(rank, x).jaxpr.eqns if e.primitive.name == "pallas_call"]
    (ee,) = [e for e in jax.make_jaxpr(est)(rank, x).jaxpr.eqns if e.primitive.name == "pallas_call"]
    assert pe.params["cost_estimate"] is None
    assert ee.params["cost_estimate"].flops == flat.cost_estimate(48 * 6144 * 2).flops
    for eqn in (pe, ee):
        cp = eqn.params["compiler_params"]
        assert cp.disable_bounds_checks is True
        assert cp.disable_semaphore_checks is True


def test_body_forwards_estimate_to_oneshot(par, monkeypatch):
    seen = []
    monkeypatch.setattr(
        par.kernel,
        "all_reduce_oneshot",
        lambda x, r, n, e=False: seen.append(e) or x,
    )
    for est in (False, True):
        body = par._body(N, 786432, "x", estimate=est, oneshot=(8, 64))
        body(np.zeros((16, 6144), np.float32), None)
    assert seen == [False, True]


def test_flat_sums_and_rh_args_respect_oneshot_and_small_ar(par, monkeypatch):
    """flat_sums returns True when oneshot takes the shape (even if small_ar is
    armed); rh_args returns None when oneshot or small_ar takes the shape."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh

    devs = [type("D", (), dict(id=i, coords=((i // 2) % 2, (i // 2) // 2, 0),
                               core_on_chip=i % 2))() for i in range(N)]
    rh_tab = rh.layout_table(devs)
    mesh = type("M", (), {"size": N})()
    op_args = (mesh, 589824, 16, 0, 0, None, rh_tab)
    armed = par._Armed(
        ranks=tuple(range(N)), op=None, rank=None, rank_ordered=True,
        mesh=mesh, max_bytes=589824, op_args=op_args,
    )
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", 64, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16", raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3", raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", 512, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", 512, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", 0, raising=False)
    monkeypatch.setattr(par, "_SMALL_AR_ARMED", True)
    monkeypatch.setattr(par, "_SMALL_AR_PATH", "hier")
    # Small path owns <= 64 rows: flat_sums False, rh_args None at 64, e4m3 at 128..512.
    assert not par.flat_sums(op_args, 32, 6144)
    assert par.rh_args(armed, 64, 6144) is None
    assert par.rh_args(armed, 128, 6144)["mode"] == "e4m3"
    assert par.rh_args(armed, 512, 6144)["mode"] == "e4m3"
    # Oneshot 8-64 overrides small path: flat_sums True for 8..64, rh_args still None at 64.
    par.set_oneshot_rows("8-64")
    for r in (8, 16, 32, 48, 64):
        assert par.flat_sums(op_args, r, 6144), r
        assert par.rh_args(armed, r, 6144) is None, r
    assert par.rh_args(armed, 128, 6144)["mode"] == "e4m3"
    # Even with small_ar disarmed, oneshot 8-64 still blocks rh_args at 64.
    monkeypatch.setattr(par, "_SMALL_AR_ARMED", False)
    assert par.rh_args(armed, 64, 6144) is None
    assert par.rh_args(armed, 128, 6144)["mode"] == "e4m3"
