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
"""Pack 5D: compliant FP8 e4m3/e4m3rs support in `ar_norm.py`, 128-lane tail
support in `tp_all_reduce_rh.all_reduce_add_norm_proj` (for `dcp_group_kv_proj`
qkv_n=2688), and opt-in <=32-row small-row fusion (`oneshot_add_norm` /
`residual_ar` with `weight_hoisted=True`) without displacing 48..512."""

from __future__ import annotations

import dataclasses
import functools
import math
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.distributed import pallas_all_reduce as par  # noqa: E402
from vllm_torchtpu.kernels.collectives import residual_ar as rar  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh  # noqa: E402
from vllm_torchtpu.models.minimax_m3.experimental import (  # noqa: E402
    ar_norm,
    plan as model_plan,
)

N = 8
# MiniMax-M3.1 TP=8 / DCP=8 shapes
H_MM31 = 6144
K_IN_MM31 = 1024
QKV_1536 = 1536
QKV_2688 = 2688  # with dcp_group_kv_proj=on (2688 % 256 == 128, % 128 == 0)
# Compact shapes for fast 8-CPU Pallas interpret tests
H_CPU = 2048
K_IN_CPU = 256
EPS = 1e-6


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple[int, int, int]
    core_on_chip: int


def _tab():
    order = (3, 6, 0, 5, 1, 7, 2, 4)
    return rh.layout_table(
        [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]
    )


def _cpu_mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _tpu7x_topology():
    from jax.experimental import topologies

    try:
        return topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:
        pytest.skip(f"no deviceless tpu7x topology: {e}")


@pytest.fixture
def interpret_rh(monkeypatch):
    _cpu_mesh()
    monkeypatch.setattr(
        rh.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    monkeypatch.setattr(
        flat.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    for f in (rh._call, rh._call_q, flat._call_oneshot, flat._call_oneshot_add_norm):
        f.cache_clear()
    yield
    for f in (rh._call, rh._call_q, flat._call_oneshot, flat._call_oneshot_add_norm):
        f.cache_clear()


def _configure_w3_ar(monkeypatch, *, wire="e4m3", mode="bf16", small_hier=True):
    """Pin pallas_all_reduce env + model opt-ins to match s18c2-v12-w3."""
    for k, v in (
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", 64),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", mode),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", wire),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", 384),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", 512),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", 2),
        ("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", 0),
        ("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", 0),
    ):
        monkeypatch.setattr(envs, k, v)
    monkeypatch.setattr(par, "_RH_WIRE", wire if wire in rh.F8_MODES else "bf16")
    monkeypatch.setattr(par, "_RH_BF16_ROWS", 512)
    monkeypatch.setattr(par, "_SMALL_AR_PATH", "hier" if small_hier else "off")
    monkeypatch.setattr(par, "_SMALL_AR_ARMED", small_hier)
    monkeypatch.setattr(par, "_ONESHOT_ROWS", (8, 32))
    monkeypatch.setattr(par, "_ONESHOT_SET", True)


def _armed(mesh, rh_tab):
    return par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=None,
        rank_ordered=True,
        mesh=mesh,
        max_bytes=589824,
        op_args=(mesh, 589824, 0, 0, 0, None, rh_tab),
    )


# ---------------------------------------------------------------------------
# 1. Bucket qualification & compliance gates (no TPU required)
# ---------------------------------------------------------------------------


def test_ar_norm_e4m3_bucket_qualification_w3(monkeypatch):
    """Under s18c2-v12-w3 (e4m3 wire, oneshot 8-32, hier 40-64, RH 96-512),
    verify exact row buckets for stats / norm / norm_o / stats_qkv (both
    qkv_n=2688 with dcp_group_kv_proj and qkv_n=1536)."""
    _configure_w3_ar(monkeypatch, wire="e4m3", small_hier=True)
    armed = _armed(_cpu_mesh(), _tab())
    lo, hi = 64, 512

    norm_rows = [
        r
        for r in range(64, 513, 32)
        if ar_norm.kernel_args(armed, r, H_MM31, lo, hi, "norm") is not None
    ]
    stats_rows = [
        r
        for r in range(64, 513, 32)
        if ar_norm.kernel_args(armed, r, H_MM31, lo, hi, "stats") is not None
    ]
    norm_o_rows = [
        r
        for r in range(64, 513, 32)
        if ar_norm.proj_kernel_args(armed, r, H_MM31, K_IN_MM31, lo, hi) is not None
    ]
    qkv2688_rows = [
        r
        for r in range(64, 513, 32)
        if ar_norm.stats_qkv_kernel_args(armed, r, H_MM31, QKV_2688, lo, hi) is not None
    ]
    qkv1536_rows = [
        r
        for r in range(64, 513, 32)
        if ar_norm.stats_qkv_kernel_args(armed, r, H_MM31, QKV_1536, lo, hi) is not None
    ]

    # 64 takes hier small path; 96 takes bf16 norm epilogue; 128..512 take e4m3.
    assert norm_rows == list(range(96, 513, 32))
    assert stats_rows == list(range(128, 513, 32))
    # The o_proj prologue within the epilogue kernels' 48 MiB cap
    # (q_vmem_bytes, res and r no longer VMEM windows); the qkv epilogue
    # within it by its scoped limit and, with its outputs, within
    # Q_VMEM_TOTAL_BYTES (55.3 MiB at 512 rows for 2688 columns).
    assert norm_o_rows == list(range(128, 481, 32))
    assert qkv2688_rows == list(range(128, 481, 32))
    assert qkv1536_rows == list(range(128, 513, 32))
    for r in stats_rows:
        assert ar_norm.kernel_args(armed, r, H_MM31, lo, hi, "stats")["mode"] == "e4m3"

    # Without hier small path, 64 also enters e4m3 RH for all 4 ops.
    _configure_w3_ar(monkeypatch, wire="e4m3", small_hier=False)
    assert ar_norm.kernel_args(armed, 64, H_MM31, lo, hi, "stats")["mode"] == "e4m3"
    assert ar_norm.proj_kernel_args(armed, 64, H_MM31, K_IN_MM31, lo, hi) is not None
    assert (
        ar_norm.stats_qkv_kernel_args(armed, 64, H_MM31, QKV_2688, lo, hi) is not None
    )

    # e4m3rs uses non-q_ag VMEM estimate (smaller than e4m3).
    _configure_w3_ar(monkeypatch, wire="e4m3rs", small_hier=True)
    assert (
        ar_norm.kernel_args(armed, 256, H_MM31, lo, hi, "stats")["mode"] == "e4m3rs"
    )
    assert rh.q_vmem_bytes(256, H_MM31, rh._q_ag("e4m3rs"), "stats") < rh.q_vmem_bytes(
        256, H_MM31, rh._q_ag("e4m3"), "stats"
    )

    # Negative control: plain bf16 / f32 RH modes keep unfused XLA math.
    _configure_w3_ar(monkeypatch, wire="bf16", mode="bf16", small_hier=True)
    assert ar_norm.kernel_args(armed, 256, H_MM31, lo, hi, "norm") is None
    assert ar_norm.kernel_args(armed, 256, H_MM31, lo, hi, "stats") is None


def test_q_limit_bytes_counts_scratch():
    """An epilogue `_call_q`'s scoped limit: its scratch, the projection
    temporaries and the prologue's weight, below the old footprint (which
    the plain all-reduce keeps); the stats_qkv values of the commit table."""
    for rows in (128, 192, 256, 352, 448, 512):
        plain = rh.q_limit_bytes(rows, H_MM31, 2, True)
        assert plain == rh.q_vmem_bytes(rows, H_MM31, True, parts=2) + (4 << 20)
        for epi, k_in, q_cols in (("norm", 0, 0), ("norm", K_IN_MM31, 0),
                                  ("stats", 0, QKV_2688), ("stats", 0, 0)):
            parts = rh.parts_for(H_MM31 // 8, 2)
            shapes = rh._q_scratch(rows, H_MM31, parts, True, epi, k_in, q_cols, "e4m3")
            scratch = sum(
                math.prod(s.shape) * jnp.dtype(s.dtype).itemsize
                for s in shapes
                if s.memory_space == pltpu.VMEM
            )
            limit = rh.q_limit_bytes(rows, H_MM31, 2, True, epi, k_in, q_cols)
            footprint = rh.q_vmem_bytes(rows, H_MM31, True, epi, k_in, q_cols, 2)
            assert scratch < limit < footprint + (4 << 20)
    mib = {r: rh.q_limit_bytes(r, H_MM31, 2, True, "stats", 0, QKV_2688) / 2**20
           for r in (192, 448)}
    assert round(mib[192], 1) == 27.0 and round(mib[448], 1) == 37.9


def test_small_fused_parsing_and_disjoint_from_48_512(monkeypatch):
    """Opt-in small-row fusion defaults OFF, validates bounds strictly <=32,
    uses 1-round oneshot_add_norm on 8..32 under s18c2-v12-w3, and never
    touches 40..512."""
    assert envs.TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED == ""
    assert envs.TPU_MINIMAX_M3_AR_NORM_QKV_MIN_ROWS == 0
    assert ar_norm.parse_small_fused("") == ("off", 0)
    assert ar_norm.parse_small_fused("0") == ("off", 0)
    assert ar_norm.parse_small_fused("off") == ("off", 0)
    assert ar_norm.parse_small_fused("norm") == ("norm", 32)
    assert ar_norm.parse_small_fused("oneshot") == ("norm", 32)
    assert ar_norm.parse_small_fused("1") == ("full", 32)
    assert ar_norm.parse_small_fused("full") == ("full", 32)
    assert ar_norm.parse_small_fused("16") == ("full", 16)
    for bad in ("40", "48", "64", "12", "0-32", "i8"):
        with pytest.raises(ValueError):
            ar_norm.parse_small_fused(bad)

    _configure_w3_ar(monkeypatch, wire="e4m3", small_hier=True)
    armed = _armed(_cpu_mesh(), _tab())
    for r in (8, 16, 24, 32):
        assert ar_norm.small_norm_kind(armed, r, H_MM31, 32) == "oneshot"
    for r in (40, 48, 56, 64, 96, 128, 512):
        assert ar_norm.small_norm_kind(armed, r, H_MM31, 32) is None
    # When oneshot is disabled and hier takes 8..32 (non-flat), small_norm_kind
    # refuses cleanly so it never disagrees with hier's reduction order.
    monkeypatch.setattr(par, "_ONESHOT_ROWS", None)
    monkeypatch.setattr(par, "_ONESHOT_SET", False)
    monkeypatch.setattr(envs, "TPU_TP_PALLAS_ALL_REDUCE_ONESHOT_ROWS", 0)
    for r in (8, 16, 24, 32):
        assert ar_norm.small_norm_kind(armed, r, H_MM31, 32) is None


# ---------------------------------------------------------------------------
# 2. 8-CPU Interpret-mode numerical & bitwise parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", rh.F8_MODES)
@pytest.mark.parametrize("rows,qkv_n", [(64, 256), (160, 384)])
def test_ar_norm_e4m3_bodies_bitwise_and_qkv_tail(
    interpret_rh, monkeypatch, mode, rows, qkv_n
):
    """End-to-end `_op_bodies` under e4m3 / e4m3rs (including qkv_n=384, a
    non-256 multiple of 128 lanes matching dcp_group_kv_proj's 2688 tail):
    - stats.r, norm.r, norm_o.r, norm_o.out, stats_qkv.r: BITWISE equal
    - stats.inv, norm.out: within _SELFTEST_REL_TOL (2^-7)
    - stats_qkv.out: within _SELFTEST_QKV_REL_TOL (2^-6) of scale."""
    _configure_w3_ar(monkeypatch, wire=mode, small_hier=False)
    model_plan.pin_value("ar_norm_cost_estimate", True, monkeypatch)
    mesh = _cpu_mesh()
    tab = _tab()
    armed = _armed(mesh, tab)
    body_stats, body_norm, body_norm_o, body_stats_qkv = ar_norm._op_bodies(
        armed,
        H_CPU,
        EPS,
        64,
        512,
        o_plan="64-512",
        qkv_plan="64-512",
        proj_rows=(64, 512),
        qkv_rows=(64, 512),
    )

    rng = np.random.default_rng(rows + qkv_n + (1 if mode == "e4m3" else 2))
    x = jnp.asarray(rng.standard_normal((N * rows, H_CPU)), jnp.bfloat16)
    res = jnp.asarray(4 * rng.standard_normal((rows, H_CPU)), jnp.bfloat16)
    w = jnp.asarray(1.0 + 0.1 * rng.standard_normal((H_CPU,)), jnp.float32)
    a = jnp.asarray(rng.standard_normal((N * rows, K_IN_CPU)), jnp.bfloat16)
    wo = jnp.asarray(rng.standard_normal((N * K_IN_CPU, H_CPU)) * 4, jnp.float8_e4m3fn)
    so = jnp.asarray(2.0 ** rng.integers(-8, -4, (N * H_CPU,)), jnp.bfloat16)
    wq = jnp.asarray(rng.standard_normal((N * H_CPU, qkv_n)) * 4, jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-9, -6, (N * qkv_n,)), jnp.bfloat16)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

    def _widen_ref(inp, wt, sc):
        out = []
        for c0 in range(0, wt.shape[1], rh.PROJ_COLS):
            c1 = min(c0 + rh.PROJ_COLS, wt.shape[1])
            yb = jnp.dot(
                inp, wt[:, c0:c1].astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            out.append(yb.astype(jnp.bfloat16) * sc[c0:c1].reshape(1, -1))
        return jnp.concatenate(out, axis=1)

    def fn(x_, res_, w_, a_, wo_, so_, wq_, sq_, rank_):
        # Reference unfused e4m3 RH AR + XLA math
        y_ref = rh.all_reduce(x_, rank_, tab, mode, 2, True, par.RH_Q_GROUP_MIN_ROWS)
        r_ref = (y_ref.astype(jnp.float32) + res_.astype(jnp.float32)).astype(jnp.bfloat16)
        rf = r_ref.astype(jnp.float32)
        inv_ref = jax.lax.rsqrt(jnp.mean(rf * rf, axis=-1) + EPS)
        n_ref = (rf * inv_ref[:, None] * w_).astype(jnp.bfloat16)

        st_r, st_inv = body_stats(x_, res_, rank_)
        nm_out, nm_r = body_norm(x_, res_, w_, rank_)

        o_proj_ref = _widen_ref(a_, wo_, so_)
        no_ref_n, no_ref_r = body_norm(o_proj_ref, res_, w_, rank_)
        no_got_n, no_got_r = body_norm_o(a_, wo_, so_, res_, w_, rank_)

        qkv_got, qkv_r = body_stats_qkv(x_, res_, w_, wq_, sq_, rank_)
        xn = (st_r.astype(jnp.float32) * st_inv[:, None] * w_).astype(jnp.bfloat16)
        qkv_ref = _widen_ref(xn, wq_, sq_)
        return (
            r_ref, inv_ref, n_ref,
            st_r, st_inv, nm_out, nm_r,
            no_ref_n, no_ref_r, no_got_n, no_got_r,
            qkv_got, qkv_r, qkv_ref,
        )

    px = P("x")
    sharded = jax.jit(
        jax.shard_map(
            fn,
            mesh=mesh,
            in_specs=(px, P(), P(), px, px, px, px, px, px),
            out_specs=(px,) * 14,
            check_vma=False,
        )
    )
    jaxpr = str(jax.make_jaxpr(sharded)(x, res, w, a, wo, so, wq, sq, ranks))
    assert f"tp_all_reduce_rh_{mode}_stats-m_{rows}" in jaxpr
    assert f"tp_all_reduce_rh_{mode}_norm-m_{rows}" in jaxpr
    assert f"tp_all_reduce_rh_{mode}_proj_norm-m_{rows}" in jaxpr
    assert f"tp_all_reduce_rh_{mode}_proj_stats-m_{rows}" in jaxpr

    outs = [np.asarray(v.astype(jnp.float32)) for v in sharded(x, res, w, a, wo, so, wq, sq, ranks)]
    (
        r_ref, inv_ref, n_ref,
        st_r, st_inv, nm_out, nm_r,
        no_ref_n, no_ref_r, no_got_n, no_got_r,
        qkv_got, qkv_r, qkv_ref,
    ) = outs

    np.testing.assert_array_equal(st_r, r_ref)
    np.testing.assert_array_equal(nm_r, r_ref)
    np.testing.assert_array_equal(no_got_r, no_ref_r)
    np.testing.assert_array_equal(no_got_n, no_ref_n)
    np.testing.assert_array_equal(qkv_r, st_r)

    assert np.all(np.abs(st_inv - inv_ref) <= np.abs(inv_ref) * ar_norm._SELFTEST_REL_TOL + 1e-30)
    assert np.all(np.abs(nm_out - n_ref) <= np.abs(n_ref) * ar_norm._SELFTEST_REL_TOL + 1e-30)
    qkv_scale = float(np.abs(qkv_ref).max()) or 1.0
    assert float(np.abs(qkv_got - qkv_ref).max()) <= ar_norm._SELFTEST_QKV_REL_TOL * qkv_scale
    assert np.isfinite(qkv_got).all() and qkv_scale > 0


@pytest.mark.parametrize("rows", [8, 16, 24, 32])
def test_oneshot_add_norm_bitwise_and_race_free(monkeypatch, rows):
    """`all_reduce_oneshot_add_norm` produces bitwise-equal `r` to
    `all_reduce_oneshot` + add, 1-ULP `normed`, and zero DMA/buffer races."""
    mesh = _cpu_mesh()
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ip

    monkeypatch.setattr(
        flat.pl,
        "pallas_call",
        functools.partial(
            pl.pallas_call, interpret=pltpu.InterpretParams(detect_races=True)
        ),
    )
    flat._call_oneshot.cache_clear()
    flat._call_oneshot_add_norm.cache_clear()
    try:
        rng = np.random.default_rng(rows + 101)
        x = jnp.asarray(rng.standard_normal((N * rows, H_CPU)), jnp.bfloat16)
        res = jnp.asarray(4 * rng.standard_normal((rows, H_CPU)), jnp.bfloat16)
        w = jnp.asarray(1.0 + 0.1 * rng.standard_normal((H_CPU,)), jnp.float32)
        ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

        def fn(x_, res_, w_, r_):
            y = flat.all_reduce_oneshot(x_, r_, N, estimate=True)
            r_ref = (y.astype(jnp.float32) + res_.astype(jnp.float32)).astype(jnp.bfloat16)
            rf = r_ref.astype(jnp.float32)
            inv = jax.lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + EPS)
            n_ref = (rf * inv * w_[None, :]).astype(jnp.bfloat16)
            n_got, r_got = flat.all_reduce_oneshot_add_norm(
                x_, res_, w_, r_, N, EPS, estimate=True
            )
            return n_got, r_got, n_ref, r_ref

        f = jax.jit(
            jax.shard_map(
                fn,
                mesh=mesh,
                in_specs=(P("x"), P(), P(), P("x")),
                out_specs=(P("x"),) * 4,
                check_vma=False,
            )
        )
        n_got, r_got, n_ref, r_ref = (
            np.asarray(v.astype(jnp.float32)) for v in f(x, res, w, ranks)
        )
        assert not ip.races.races_found
        np.testing.assert_array_equal(r_got, r_ref)
        ulp = np.maximum(np.abs(n_ref), 2.0**-100) * 2.0**-7
        assert np.all(np.abs(n_got - n_ref) <= ulp)
        per_core = r_got.reshape(N, rows, H_CPU)
        for i in range(1, N):
            np.testing.assert_array_equal(per_core[i], per_core[0])
    finally:
        flat._call_oneshot.cache_clear()
        flat._call_oneshot_add_norm.cache_clear()


def test_residual_ar_weight_hoisted_matches_gemma_weight(monkeypatch):
    """`residual_ar.{ar_add_norm,matmul_ar_norm,ar_add_norm_matmul}` with
    `weight_hoisted=True` and f32 `1 + w` match `weight_hoisted=False` with
    stored `w` on 8 CPU devices (interpret mode)."""
    mesh = _cpu_mesh()
    from types import SimpleNamespace

    fake_info = SimpleNamespace(
        num_sublanes=8,
        num_lanes=128,
        vmem_capacity_bytes=64 << 20,
        get_sublane_tiling=lambda dtype: 16 if dtype == jnp.bfloat16 else 8,
    )
    ip = pltpu.InterpretParams()
    monkeypatch.setattr(rar.pltpu, "get_tpu_info", lambda: fake_info)
    rows, h, k_in, qkv_n = 16, 1024, 128, 128
    rng = np.random.default_rng(77)
    x = jnp.asarray(rng.standard_normal((N * rows, h)), jnp.bfloat16)
    res = jnp.asarray(2 * rng.standard_normal((N * rows, h)), jnp.bfloat16)
    nw_raw = jnp.asarray(0.1 * rng.standard_normal((h,)), jnp.bfloat16)
    nw_hoisted = nw_raw.astype(jnp.float32) + 1.0
    a = jnp.asarray(rng.standard_normal((N * rows, k_in)), jnp.bfloat16)
    wo = jnp.asarray(rng.standard_normal((N * k_in, h)) * 2, jnp.float8_e4m3fn)
    so = jnp.asarray(2.0 ** rng.integers(-8, -4, (N * h,)), jnp.bfloat16)
    wq = jnp.asarray(rng.standard_normal((N * h, qkv_n)) * 2, jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-8, -4, (N * qkv_n,)), jnp.bfloat16)
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)

    def fn(x_, res_, nwr_, nwh_, a_, wo_, so_, wq_, sq_, r_):
        an0 = rar.ar_add_norm(x_, res_, nwr_, r_, N, EPS, interpret=ip)
        an1 = rar.ar_add_norm(
            x_, res_, nwh_, r_, N, EPS, interpret=ip, weight_hoisted=True
        )
        mo0 = rar.matmul_ar_norm(
            a_, wo_, so_, res_, nwr_, r_, N, EPS, interpret=ip
        )
        mo1 = rar.matmul_ar_norm(
            a_, wo_, so_, res_, nwh_, r_, N, EPS, interpret=ip, weight_hoisted=True
        )
        aq0 = rar.ar_add_norm_matmul(
            x_, res_, nwr_, wq_, sq_, r_, N, EPS, interpret=ip
        )
        aq1 = rar.ar_add_norm_matmul(
            x_, res_, nwh_, wq_, sq_, r_, N, EPS, interpret=ip, weight_hoisted=True
        )
        return (*an0, *an1, *mo0, *mo1, *aq0, *aq1)

    px = P("x")
    f = jax.jit(
        jax.shard_map(
            fn,
            mesh=mesh,
            in_specs=(px, px, P(), P(), px, px, px, px, px, px),
            out_specs=(px,) * 12,
            check_vma=False,
        )
    )
    outs = [
        np.asarray(v.astype(jnp.float32))
        for v in f(x, res, nw_raw, nw_hoisted, a, wo, so, wq, sq, ranks)
    ]
    for i, label in enumerate(("ar_add_norm", "matmul_ar_norm", "ar_add_norm_matmul")):
        got_y, got_r = outs[4 * i + 2], outs[4 * i + 3]
        want_y, want_r = outs[4 * i], outs[4 * i + 1]
        np.testing.assert_array_equal(got_r, want_r, err_msg=f"{label}.r")
        np.testing.assert_array_equal(got_y, want_y, err_msg=f"{label}.out")
        assert np.isfinite(got_y).all() and np.abs(got_y).max() > 0


def test_forward_ar_norm_small_fused_routing_keeps_48_512_intact(monkeypatch):
    """`MiniMaxM3DecoderLayer.forward_ar_norm` routes <=32 to fused ops ONLY
    when `_ar_norm_small_{o,qkv}_max_rows > 0`, leaving 48..96 on unfused
    `op_norm` + `fp8_split` and 97..512 on `widen_norm_applies`."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from vllm_torchtpu.models.minimax_m3.experimental import (
        model as mm3_model,
        norm_hoist,
        quant,
        sp_o_proj,
    )

    calls = []

    class _FakeLinear:
        def __init__(self, k, n):
            self.weight = torch.empty((k, n), dtype=torch.float8_e4m3fn)
            self.weight_scale = torch.ones((n,), dtype=torch.bfloat16)

    class _FakeAttn:
        def __init__(self):
            self.qkv_proj = _FakeLinear(64, 32)
            self.o_proj = _FakeLinear(32, 64)

        def __call__(self, positions, hidden_states, index_reuse=None, project=True, qkv=None):
            calls.append(("attn", project, qkv is not None))
            t = qkv.shape[0] if qkv is not None else hidden_states.shape[0]
            return torch.zeros((t, 32 if not project else 64), dtype=torch.bfloat16)

    layer = SimpleNamespace(
        self_attn=_FakeAttn(),
        input_layernorm=SimpleNamespace(weight=torch.zeros(64)),
        post_attention_layernorm=SimpleNamespace(weight=torch.zeros(64)),
        mlp=lambda x: x,
        is_moe_layer=False,
        _mesh_rank=torch.zeros((1, 1), dtype=torch.int32),
        _ar_norm_ops=(
            lambda x, r, rk: (calls.append(("stats", x.shape[0])) or r, torch.ones(x.shape[0])),
            lambda x, r, w, rk: (calls.append(("norm", x.shape[0])) or x, r),
        ),
        _ar_norm_proj_op=lambda a, w, s, r, nw, rk: (calls.append(("norm_o", a.shape[0])) or r, r),
        _ar_norm_qkv_op=lambda x, r, nw, w, s, rk: (
            calls.append(("stats_qkv", x.shape[0])) or torch.zeros((x.shape[0], 32), dtype=torch.bfloat16),
            r,
        ),
        _ar_norm_small_o_max_rows=32,
        _ar_norm_small_qkv_max_rows=32,
    )
    monkeypatch.setattr(norm_hoist, "gemma_weight", lambda n: torch.ones(64))
    monkeypatch.setattr(sp_o_proj, "local_weight", lambda lin: lin.weight)
    monkeypatch.setattr(quant, "widen_norm_applies", lambda lin, rows: 97 <= rows <= 512)

    for rows, want in (
        (16, [("stats_qkv", 16), ("attn", False, True), ("norm_o", 16)]),
        (32, [("stats_qkv", 32), ("attn", False, True), ("norm_o", 32)]),
        # 48..96 must NEVER be displaced by small-row fusion!
        (48, [("norm", 48), ("attn", True, False), ("norm", 48)]),
        (96, [("norm", 96), ("attn", True, False), ("norm", 96)]),
        # 97..512 stays on widen_norm_applies -> stats_qkv + norm_o!
        (128, [("stats_qkv", 128), ("attn", False, True), ("norm_o", 128)]),
    ):
        calls.clear()
        x = torch.zeros((rows, 64), dtype=torch.bfloat16)
        mm3_model.MiniMaxM3DecoderLayer.forward_ar_norm(
            layer, torch.zeros((rows,), dtype=torch.int64), x, x
        )
        assert calls == want, (rows, calls, want)

    # With small-row fusion off (default 0), 16..32 also stays on op_norm + attn.
    layer._ar_norm_small_o_max_rows = 0
    layer._ar_norm_small_qkv_max_rows = 0
    calls.clear()
    x = torch.zeros((16, 64), dtype=torch.bfloat16)
    mm3_model.MiniMaxM3DecoderLayer.forward_ar_norm(
        layer, torch.zeros((16,), dtype=torch.int64), x, x
    )
    assert calls == [("norm", 16), ("attn", True, False), ("norm", 16)]


def test_ar_norm_arm_selftest_partial_fallback(monkeypatch):
    """When `ar_norm.arm` passes `base` + `norm_o` under e4m3 but `small_norm_o`
    fails self-test, ops rebuild cleanly with `_fb` tag leaving `small_norm_o`
    out while keeping e4m3 RH `ar_norm` + `norm_o` armed."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm_torchtpu.models.minimax_m3.experimental import (
        model as mm3_model,
        quant,
        sp_o_proj,
    )

    _configure_w3_ar(monkeypatch, wire="e4m3", small_hier=True)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_AR_NORM_SMALL_FUSED", "full")
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_AR_NORM_QKV_MIN_ROWS", 0)
    model_plan.pin_value("ar_norm_o_proj", True, monkeypatch)
    model_plan.pin_value("ar_norm_qkv", True, monkeypatch)
    model_plan.pin_value("ar_norm_qkv_min_rows", 256, monkeypatch)
    model_plan.pin_value("ar_norm_qkv_max_rows", 320, monkeypatch)
    model_plan.pin_value("dcp_heads_fold_max_tokens", 0, monkeypatch)
    model_plan.pin_value("fp8_cast_norm", False, monkeypatch)

    mesh = _cpu_mesh()
    tab = _tab()
    armed = par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=torch.zeros((1, 1), dtype=torch.int32),
        rank_ordered=True,
        mesh=mesh,
        max_bytes=589824,
        op_args=(mesh, 589824, 0, 0, 0, None, tab),
    )

    class _Lin(torch.nn.Module):
        def __init__(self, k, n, plan_str):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.empty((k, n), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            self.weight_scale = torch.nn.Parameter(
                torch.ones((n,), dtype=torch.bfloat16), requires_grad=False
            )
            self.reduce_results = True
            self.__dict__[quant._WIDEN_ATTR] = (plan_str, 97, 512)

    class _FakeNorm(GemmaRMSNorm):
        def __init__(self, hidden, eps):
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.zeros(hidden), requires_grad=False)
            self.variance_epsilon = eps

    class _FakeLayer(mm3_model.MiniMaxM3DecoderLayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.input_layernorm = _FakeNorm(H_MM31, eps=EPS)
            self.post_attention_layernorm = _FakeNorm(H_MM31, eps=EPS)
            self.self_attn = SimpleNamespace(
                o_proj=_Lin(K_IN_MM31, H_MM31, "97-512"),
                qkv_proj=_Lin(H_MM31, QKV_2688, "97-512"),
            )
            self.is_moe_layer = False
            self.mlp = SimpleNamespace(down_proj=SimpleNamespace(reduce_results=True))

    class _FakeModel(mm3_model.MiniMaxM3Model):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.config = SimpleNamespace(hidden_size=H_MM31)
            self.residual_ar_armed = False
            self.ar_norm_armed = False
            self.dp_attention = False
            self.layers = torch.nn.ModuleList([_FakeLayer()])
            self.norm = _FakeNorm(H_MM31, eps=EPS)

    fake_tp = SimpleNamespace(ranks=list(range(N)), world_size=N, cpu_group=None)
    monkeypatch.setattr(ar_norm, "get_tp_group", lambda: fake_tp)
    monkeypatch.setattr(ar_norm.pallas_all_reduce, "armed_for", lambda r: armed)
    monkeypatch.setattr(
        ar_norm.torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * N),
    )
    monkeypatch.setattr(sp_o_proj, "local_weight", lambda lin: lin.weight)
    monkeypatch.setattr(
        rar.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_sublanes=8,
            num_lanes=128,
            vmem_capacity_bytes=64 << 20,
            get_sublane_tiling=lambda dtype: 16 if dtype == jnp.bfloat16 else 8,
        ),
    )
    make_calls = []

    def fake_make_ops(*args, **kwargs):
        make_calls.append(kwargs)
        return ("stats_op", "norm_op", "norm_o_op", "stats_qkv_op")

    monkeypatch.setattr(ar_norm, "_make_ops", fake_make_ops)
    monkeypatch.setattr(
        ar_norm,
        "_selftest",
        lambda *a, **kw: {
            "base": True,
            "norm_o": True,
            "stats_qkv": True,
            "small_norm": True,
            "small_norm_o": False,  # inject partial failure
            "small_stats_qkv": True,
        },
    )

    m = _FakeModel()
    assert ar_norm.arm(m, 64, 512) == 1
    assert m.ar_norm_armed is True
    assert len(make_calls) == 2
    assert make_calls[0]["proj_rows"] == (128, 224)
    assert make_calls[0]["qkv_rows"] == (256, 288)
    assert make_calls[0]["small_o_max_rows"] == 32
    assert make_calls[0]["small_qkv_max_rows"] == 32
    # Rebuild dropped small_o_max_rows while keeping RH norm_o + stats_qkv + small_qkv!
    assert make_calls[1]["tag"] == "_fb"
    assert make_calls[1]["proj_rows"] == (128, 224)
    assert make_calls[1]["qkv_rows"] == (256, 288)
    assert make_calls[1]["small_o_max_rows"] == 0
    assert make_calls[1]["small_qkv_max_rows"] == 32
    layer = m.layers[0]
    assert layer._ar_norm_proj_op == "norm_o_op"
    assert layer._ar_norm_qkv_op == "stats_qkv_op"
    assert layer._ar_norm_small_o_max_rows == 0
    assert layer._ar_norm_small_qkv_max_rows == 32
    assert layer.self_attn.o_proj.reduce_results is False
    assert layer.mlp.down_proj.reduce_results is False


# ---------------------------------------------------------------------------
# 3. REAL deviceless tpu7x:2x2x1 compilation tests (MiniMax-M3.1 shapes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 480, 512])
def test_rh_e4m3_norm_and_stats_compile_tpu7x(rows):
    """`all_reduce_add_norm` (all buckets incl. bf16 fallback @ 96) and
    `all_reduce_add_stats` (q_supported buckets) in mode e4m3 compile cleanly
    on deviceless tpu7x:2x2x1 at MiniMax-M3.1 H=6144."""
    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:N]), ("x",))
    tab = _tab()
    sh_x = NamedSharding(mesh, P("x"))
    sh_r = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    res = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    w = jax.ShapeDtypeStruct((H_MM31,), jnp.float32, sharding=sh_r)
    rk = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh_x)

    fn_norm = jax.jit(
        jax.shard_map(
            lambda x_, res_, w_, r_: rh.all_reduce_add_norm(
                x_, res_, w_, r_, tab, EPS, "e4m3", 2, par.RH_Q_GROUP_MIN_ROWS, True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn_norm.lower(x, res, w, rk).compile()
        if rh.q_supported(rows, par.RH_Q_GROUP_MIN_ROWS):
            fn_stats = jax.jit(
                jax.shard_map(
                    lambda x_, res_, r_: rh.all_reduce_add_stats(
                        x_, res_, r_, tab, EPS, "e4m3", 2, par.RH_Q_GROUP_MIN_ROWS, True
                    ),
                    mesh=mesh,
                    in_specs=(P("x"), P("x"), P("x")),
                    out_specs=(P("x"), P("x")),
                    check_vma=False,
                )
            )
            fn_stats.lower(x, res, rk).compile()


@pytest.mark.parametrize("rows", [64, 128, 160, 192, 224])
def test_rh_e4m3_proj_add_norm_compiles_tpu7x(rows):
    """`all_reduce_proj_add_norm` (norm_o, K_IN=1024, H=6144) in mode e4m3
    compiles cleanly on deviceless tpu7x:2x2x1 across every <=32 MiB bucket."""
    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:N]), ("x",))
    tab = _tab()
    sh_x = NamedSharding(mesh, P("x"))
    sh_r = NamedSharding(mesh, P())
    a = jax.ShapeDtypeStruct((N * rows, K_IN_MM31), jnp.bfloat16, sharding=sh_x)
    wo = jax.ShapeDtypeStruct((N * K_IN_MM31, H_MM31), jnp.float8_e4m3fn, sharding=sh_x)
    so = jax.ShapeDtypeStruct((N * H_MM31,), jnp.bfloat16, sharding=sh_x)
    res = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    w = jax.ShapeDtypeStruct((H_MM31,), jnp.float32, sharding=sh_r)
    rk = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh_x)
    fn = jax.jit(
        jax.shard_map(
            lambda a_, wo_, so_, res_, w_, r_: rh.all_reduce_proj_add_norm(
                a_, wo_, so_, res_, w_, r_, tab, EPS, "e4m3", 2, par.RH_Q_GROUP_MIN_ROWS, True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P("x"), P("x"), P(), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(a, wo, so, res, w, rk).compile()


@pytest.mark.parametrize(
    "rows,qkv_n",
    [
        (128, QKV_2688),
        (160, QKV_2688),
        (192, QKV_2688),
        (256, QKV_2688),
        (288, QKV_2688),
        (256, QKV_1536),
        (320, QKV_1536),
    ],
)
def test_rh_e4m3_add_norm_proj_compiles_tpu7x(rows, qkv_n):
    """`all_reduce_add_norm_proj` (stats_qkv) in mode e4m3 compiles cleanly on
    deviceless tpu7x:2x2x1 for both dcp_group_kv_proj qkv_n=2688 (128-lane
    tail) and standard qkv_n=1536."""
    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:N]), ("x",))
    tab = _tab()
    sh_x = NamedSharding(mesh, P("x"))
    sh_r = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    res = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    w = jax.ShapeDtypeStruct((H_MM31,), jnp.float32, sharding=sh_r)
    wq = jax.ShapeDtypeStruct((N * H_MM31, qkv_n), jnp.float8_e4m3fn, sharding=sh_x)
    sq = jax.ShapeDtypeStruct((N * qkv_n,), jnp.bfloat16, sharding=sh_x)
    rk = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh_x)
    fn = jax.jit(
        jax.shard_map(
            lambda x_, res_, w_, wq_, sq_, r_: rh.all_reduce_add_norm_proj(
                x_, res_, w_, wq_, sq_, r_, tab, EPS, "e4m3", 2, par.RH_Q_GROUP_MIN_ROWS, True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn.lower(x, res, w, wq, sq, rk).compile()


@pytest.mark.parametrize("rows", [8, 16, 24, 32])
def test_small_fused_kernels_compile_tpu7x(rows):
    """Opt-in <=32-row kernels (`all_reduce_oneshot_add_norm`, plus
    `residual_ar` `ar_add_norm`, `matmul_ar_norm`, `ar_add_norm_matmul` with
    `weight_hoisted=True` and f32 norm weights) compile cleanly on deviceless
    tpu7x:2x2x1 at MiniMax-M3.1 TP8/DCP8 shapes."""
    topo = _tpu7x_topology()
    mesh = Mesh(np.array(topo.devices[:N]), ("x",))
    sh_x = NamedSharding(mesh, P("x"))
    sh_r = NamedSharding(mesh, P())
    x = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    res = jax.ShapeDtypeStruct((N * rows, H_MM31), jnp.bfloat16, sharding=sh_x)
    w = jax.ShapeDtypeStruct((H_MM31,), jnp.float32, sharding=sh_r)
    rk = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh_x)
    a = jax.ShapeDtypeStruct((N * rows, K_IN_MM31), jnp.bfloat16, sharding=sh_x)
    wo = jax.ShapeDtypeStruct((N * K_IN_MM31, H_MM31), jnp.float8_e4m3fn, sharding=sh_x)
    so = jax.ShapeDtypeStruct((N * H_MM31,), jnp.bfloat16, sharding=sh_x)
    wq = jax.ShapeDtypeStruct((N * H_MM31, QKV_2688), jnp.float8_e4m3fn, sharding=sh_x)
    sq = jax.ShapeDtypeStruct((N * QKV_2688,), jnp.bfloat16, sharding=sh_x)

    fn_os = jax.jit(
        jax.shard_map(
            lambda x_, res_, w_, r_: flat.all_reduce_oneshot_add_norm(
                x_, res_, w_, r_, N, EPS, estimate=True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    fn_ar = jax.jit(
        jax.shard_map(
            lambda x_, res_, w_, r_: rar.ar_add_norm(
                x_, res_, w_, r_, N, EPS, weight_hoisted=True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    fn_o = jax.jit(
        jax.shard_map(
            lambda a_, wo_, so_, res_, w_, r_: rar.matmul_ar_norm(
                a_, wo_, so_, res_, w_, r_, N, EPS, weight_hoisted=True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P("x"), P("x"), P(), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    fn_qkv = jax.jit(
        jax.shard_map(
            lambda x_, res_, w_, wq_, sq_, r_: rar.ar_add_norm_matmul(
                x_, res_, w_, wq_, sq_, r_, N, EPS, weight_hoisted=True
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x"), P(), P("x"), P("x"), P("x")),
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        fn_os.lower(x, res, w, rk).compile()
        fn_ar.lower(x, res, w, rk).compile()
        fn_o.lower(a, wo, so, res, w, rk).compile()
        fn_qkv.lower(x, res, w, wq, sq, rk).compile()
