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
"""TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_RH_EPILOGUE (models/minimax_m3/residual_ar.py):
above the fused calls' rows, the e4m3-wire RH all-reduce makes the new
residual in its epilogue (and runs o_proj in its prologue); op_a / op_b give
the bits of the unfused path (the same all-reduce, then the add + norm and
the projections in XLA). Pallas interpret mode over 8 CPU devices."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import dataclasses  # noqa: E402
import functools  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("torch_tpu")
jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh  # noqa: E402

N = 8
H, K_IN, QKV_N = 2048, 256, 256
MAX_ROWS = 32  # TPU_MINIMAX_M3_FUSED_RESIDUAL_AR of all1
QMIN = 128  # pallas_all_reduce.RH_Q_GROUP_MIN_ROWS
EPS = 1e-6


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _tab():
    order = (3, 6, 0, 5, 1, 7, 2, 4)
    return rh.layout_table(
        [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]
    )


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(np.array(jax.devices()[:N]), ("x",))


@pytest.fixture
def interpret(monkeypatch):
    _mesh()
    monkeypatch.setattr(
        rh.pl,
        "pallas_call",
        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    for f in (rh._call, rh._call_q):
        f.cache_clear()
    yield
    for f in (rh._call, rh._call_q):
        f.cache_clear()


def _bodies(mode, epilogue_on, o_prologue):
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    tab = _tab()

    def reduce(x, rank):
        return rh.all_reduce(x, rank, tab, mode, 2, False, QMIN)

    def epilogue(rows, hidden, k_in=0):
        if not rh.q_supported(rows, QMIN):
            return None
        if k_in and not rh.proj_supported(rows, hidden, k_in, mode, QMIN):
            return None
        return {"tab": tab, "mode": mode, "parts": 2, "q_group_min_rows": QMIN}

    return residual_ar._op_bodies(
        N,
        MAX_ROWS,
        reduce,
        EPS,
        False,
        False,
        False,
        epilogue if epilogue_on else None,
        o_prologue,
        True,
    )


def _operands(rows, seed):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((N * rows, H)), jnp.bfloat16)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    nw = jnp.asarray(0.1 * rng.standard_normal((H,)), jnp.bfloat16)
    wq = jnp.asarray(rng.standard_normal((N * H, QKV_N)) * 4, jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-10, -6, (N * QKV_N,)), jnp.bfloat16)
    a = jnp.asarray(rng.standard_normal((N * rows, K_IN)), jnp.bfloat16)
    wo = jnp.asarray(rng.standard_normal((N * K_IN, H)) * 4, jnp.float8_e4m3fn)
    so = jnp.asarray(2.0 ** rng.integers(-10, -6, (N * H,)), jnp.bfloat16)
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    return x, res, nw, wq, sq, a, wo, so, ranks


def _run(mode, rows, epilogue_on, o_prologue):
    body_a, body_b = _bodies(mode, epilogue_on, o_prologue)

    def fn(x, res, nw, wq, sq, a, wo, so, rank):
        qkv, r_a = body_a(x, res, nw, wq, sq, rank)
        normed, r_b = body_b(a, wo, so, r_a, nw, rank)
        return qkv, r_a, normed, r_b

    x = P("x")
    f = jax.jit(
        jax.shard_map(
            fn,
            mesh=_mesh(),
            in_specs=(x, P(), P(), x, x, x, x, x, x),
            out_specs=(x,) * 4,
            check_vma=False,
        )
    )
    args = _operands(rows, rows + 17)
    names = str(jax.make_jaxpr(f)(*args))
    outs = [np.asarray(v.astype(jnp.float32)) for v in f(*args)]
    return outs, names


@pytest.mark.parametrize("mode", rh.F8_MODES)
@pytest.mark.parametrize("rows", [64, 160])
def test_epilogue_is_unfused_bits(interpret, mode, rows):
    """op_a's qkv and r and op_b's normed and r: bitwise equal with and
    without the epilogue (and the o_proj prologue); r and normed the same on
    every core."""
    want, names_off = _run(mode, rows, False, False)
    assert "_stats-m_" not in names_off
    for o_prologue in (False, True):
        got, names = _run(mode, rows, True, o_prologue)
        assert f"tp_all_reduce_rh_{mode}_stats-m_{rows}" in names
        if o_prologue:
            assert f"tp_all_reduce_rh_{mode}_proj_stats-m_{rows}" in names
        for g, w, label in zip(got, want, ("qkv", "r_a", "normed", "r_b")):
            np.testing.assert_array_equal(g, w, err_msg=f"{label} {o_prologue}")
        for g in got[1:]:  # r and normed (qkv: each core's own columns)
            per_core = g.reshape(N, rows, -1)
            for i in range(1, N):
                np.testing.assert_array_equal(per_core[i], per_core[0])
    # Not vacuous: the residual moved and the outputs are finite.
    assert np.isfinite(np.concatenate([w.ravel() for w in want])).all()
    assert np.abs(want[1]).max() > 0 and np.abs(want[2]).max() > 0


def test_epilogue_bad_residual_is_caught(interpret, monkeypatch):
    """The bitwise check sees an epilogue that drops one ulp of r."""
    orig = rh.all_reduce_add_stats

    def wrong(*args, **kwargs):
        r, inv = orig(*args, **kwargs)
        return (r.astype(jnp.float32) * 1.01).astype(jnp.bfloat16), inv

    want, _ = _run("e4m3", 64, False, False)
    monkeypatch.setattr(rh, "all_reduce_add_stats", wrong)
    got, _ = _run("e4m3", 64, True, False)
    assert not np.array_equal(got[1], want[1])


def _armed(rh_tab):
    from vllm_torchtpu.distributed import pallas_all_reduce as par

    mesh = _mesh()
    return par._Armed(
        ranks=tuple(range(N)),
        op=None,
        rank=None,
        rank_ordered=True,
        mesh=mesh,
        max_bytes=589824,
        op_args=(mesh, 589824, 0, 0, 0, None, rh_tab),
    )


def _all2_env(monkeypatch, wire="e4m3", mode="bf16"):
    from vllm_torchtpu import envs

    for k, v in (
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", 64),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", mode),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", wire),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", 384),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", 512),
        ("TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS", 2),
        ("TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS", 8),
    ):
        monkeypatch.setattr(envs, k, v)


def test_epilogue_rows_all2(monkeypatch):
    """The rows the epilogue takes under all2's all-reduce env (RH from 64
    rows, e4m3 wire, bf16 rows to 512, the hierarchical kernel from 8 rows):
    the e4m3-tiled RH rows within AR_NORM's 64..512 only. Rows below the RH
    kernel's (the hierarchical / flat kernels') and rows mode e4m3 runs in
    bf16 keep the unfused math; so does every row without the e4m3 wire, and
    the int8 modes."""
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    _all2_env(monkeypatch)
    armed = _armed(_tab())
    h, k_in = 6144, 384

    def takes(rows, k=0, lo=64, hi=512):
        return residual_ar.rh_epilogue_args(armed, rows, h, lo, hi, k) is not None

    for rows in (8, 16, 32, 56, 96, 520):
        assert not takes(rows), rows
    for rows in (64, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 480, 512):
        assert takes(rows), rows
        assert residual_ar.rh_epilogue_args(armed, rows, h, 64, 512)["mode"] == "e4m3"
    assert not takes(256, lo=64, hi=192)
    # The o_proj prologue fits the widening kernel's VMEM limit at decode rows.
    assert takes(64, k_in) and takes(256, k_in)
    _all2_env(monkeypatch, wire="")
    assert not any(takes(r) for r in (64, 256, 512))
    _all2_env(monkeypatch, wire="", mode="i8")
    assert not any(takes(r) for r in (64, 256))


def test_epilogue_q_group_96_and_f8_xchg(monkeypatch):
    """RH_Q_GROUP_MIN_ROWS=96 + RH_F8_XCHG_MIN_ROWS=64 admits M=96 with xchg=True
    and accounts for xchg scratch in VMEM checks."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    _all2_env(monkeypatch)
    monkeypatch.setattr(envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_Q_GROUP_MIN_ROWS", 96)
    monkeypatch.setattr(envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS", 64)
    armed = _armed(_tab())
    h, k_in = 6144, 384
    args_96 = residual_ar.rh_epilogue_args(armed, 96, h, 64, 512, k_in)
    assert args_96 is not None
    assert args_96["mode"] == "e4m3"
    assert args_96["q_group_min_rows"] == 96
    assert args_96.get("xchg") is True

    # VMEM boundary check: xchg=True uses less VMEM than xchg=False on e4m3
    # (2 ag slots vs 4); tightening _PROJ_VMEM_LIMIT between the two must admit
    # xchg=True and reject xchg=False.
    v_x = rh.q_vmem_bytes(96, h, True, "stats", k_in, xchg=True) + (4 << 20)
    v_no = rh.q_vmem_bytes(96, h, True, "stats", k_in, xchg=False) + (4 << 20)
    assert v_x < v_no
    monkeypatch.setattr(residual_ar, "_PROJ_VMEM_LIMIT", v_x)
    assert residual_ar.rh_epilogue_args(armed, 96, h, 64, 512, k_in) is not None
    monkeypatch.setattr(envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F8_XCHG_MIN_ROWS", 0)
    assert residual_ar.rh_epilogue_args(armed, 96, h, 64, 512, k_in) is None


def test_ops_construct_with_epilogue(monkeypatch):
    """jax_op smoke: the op pairs with the epilogue (and prologue) build."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    _all2_env(monkeypatch)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_RH_EPILOGUE", True)
    armed = _armed(_tab())
    epilogue = residual_ar._epilogue(armed)
    assert epilogue is not None
    for o_prologue, tag in ((True, "_rhp_t"), (False, "_rh_t")):
        op_a, op_b = residual_ar._make_ops(
            armed, MAX_ROWS, EPS, epilogue, o_prologue, tag
        )
        assert f"minimax_m3_residual_ar_a{tag}" in str(op_a)
        assert f"minimax_m3_residual_ar_b{tag}" in str(op_b)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_FUSED_RESIDUAL_AR_RH_EPILOGUE", False)
    assert residual_ar._epilogue(armed) is None
