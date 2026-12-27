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
"""Large decode buckets (rows >= 96): the flat Pallas all-reduce is exact
there too (regression for the D1 "max_rel 1e28" report, a metric artifact),
and the recursive-halving kernel (TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS) in
interpret mode over 8 CPU devices."""

import dataclasses
import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh  # noqa: E402

N = 8
H = 6144


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices(order):
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]


ORDERS = [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)]


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("order", ORDERS)
def test_layout_table(order, balanced):
    devs = _devices(order)
    tab = rh.layout_table(devs, balanced)
    owned = sorted(int(tab[rh.OWN, i]) for i in range(N))
    assert owned == list(range(N))
    for i, d in enumerate(devs):
        sib, p2, p3 = (int(tab[r, i]) for r in (rh.SIB, rh.P2, rh.P3))
        assert devs[sib].coords == d.coords and devs[sib].core_on_chip != d.core_on_chip
        for p in (p2, p3):
            assert devs[p].core_on_chip == d.core_on_chip and devs[p].coords != d.coords
        # Partners are symmetric and p3 owns P3OWN.
        assert tab[rh.SIB, sib] == i and tab[rh.P2, p2] == i and tab[rh.P3, p3] == i
        assert tab[rh.OWN, p3] == tab[rh.P3OWN, i]
        order_i = list(tab[rh.ORDER:rh.ORDER + 4, i])
        assert order_i[3] == tab[rh.OWN, i] and order_i[2] == tab[rh.P3OWN, i]
        # p2 owns one of the first two, and they are p2's last two.
        assert tab[rh.OWN, p2] in order_i[:2]
        assert list(tab[rh.ORDER + 2:rh.ORDER + 4, p2]) == order_i[:2]
        assert list(tab[rh.SIBORDER:rh.SIBORDER + 4, i]) == list(
            tab[rh.ORDER:rh.ORDER + 4, sib])
    if balanced:  # core 0 crosses x first, core 1 y first
        for i, d in enumerate(devs):
            dx = devs[int(tab[rh.P2, i])].coords[0] != d.coords[0]
            assert dx == (d.core_on_chip == 0)


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    for m in (rh, flat):
        monkeypatch.setattr(
            m.pl, "pallas_call",
            functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
        )
    _clear_caches()
    yield
    _clear_caches()


def _clear_caches():
    for c in (rh._call, rh._call_q, rh._call1, rh._call1_q, rh._call1_q1, flat._call):
        c.cache_clear()


def _shard(fn, n_in=1):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * n_in,
                                 out_specs=P("x"), check_vma=False))


def _ranks():
    return np.arange(N, dtype=np.int32).reshape(N, 1)


def _run_rh(parts, order, mode, nparts=1, balanced=True):
    tab = rh.layout_table(_devices(order), balanced)
    rows = parts.shape[1]
    f = _shard(lambda x, r: rh.all_reduce(x, r, tab, mode, nparts), 2)
    out = f(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


def _run_flat(parts, direct_rows):
    rows = parts.shape[1]
    f = _shard(lambda x, r: flat.all_reduce(x, r, N, direct_rows), 2)
    out = f(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


def _random_parts(rows, hidden, seed=7):
    rng = np.random.default_rng(seed)
    return np.asarray(
        jnp.asarray(rng.standard_normal((N, rows, hidden)), jnp.bfloat16).astype(jnp.float32))


def _bf16(a):
    return np.asarray(jnp.asarray(a, jnp.bfloat16).astype(jnp.float32))


def _rank_order_sum(parts):
    acc = parts[0].astype(np.float32)
    for i in range(1, N):
        acc = acc + parts[i].astype(np.float32)
    return _bf16(acc)


@pytest.mark.parametrize("rows,direct_rows", [(96, 0), (128, 16), (160, 0), (192, 16), (256, 0)])
def test_flat_kernel_exact_at_large_rows(interpret, rows, direct_rows):
    """Regression (D1 report of max_rel 1e28 at rows >= 96): the flat kernel
    returns the f32 rank-order sum rounded once, on every core, on the [16, w]
    view and on the direct layout. The 1e28 came from dividing by exact zeros
    of the psum reference, not from the kernel."""
    parts = _random_parts(rows, H, seed=rows)
    got = _run_flat(parts, direct_rows)
    want = _rank_order_sum(parts)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("mode", ("f32", "bf16"))
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(8, 1), (16, 2), (24, 3)])
def test_rh_integer_sums_are_exact(interpret, mode, order, rows, nparts):
    """Every chunk part lands in its place on every core."""
    hidden = 3072
    d = np.arange(N)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    parts = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
    out = _run_rh(parts, order, mode, nparts)
    for i in range(N):
        np.testing.assert_array_equal(out[i], parts.sum(0))


def _tree_ref(parts, order, mode, balanced=True):
    """The kernel's reduction tree, chunk by chunk, on the host."""
    devs = _devices(order)
    tab = rh.layout_table(devs, balanced)
    w = parts.shape[2] // N
    rnd = (lambda a: a) if mode == "f32" else _bf16
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)
        p2, p3 = int(tab[rh.P2, i]), int(tab[rh.P3, i])

        def s1(j):
            sib = int(tab[rh.SIB, j])
            return rnd(parts[j][:, sl] + parts[sib][:, sl])

        def s2(j):
            return rnd(s1(j) + s1(int(tab[rh.P2, j])))

        del p2
        out[:, sl] = _bf16(s2(i) + s2(p3))
    return out


@pytest.mark.parametrize("mode", ("f32", "bf16"))
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(32, 1), (96, 2)])
def test_rh_bits_follow_the_tree(interpret, mode, order, rows, nparts):
    parts = _random_parts(rows, H, seed=rows + 3)
    got = _run_rh(parts, order, mode, nparts)
    want = _tree_ref(parts, order, mode)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("rows", [96, 128, 160, 192, 256])
def test_rh_precision_at_large_rows(interpret, rows):
    """Mode f32: within the error of one rounding of the exact sum (it differs
    from the flat kernel only in the f32 add order); mode bf16: a bf16 tree."""
    parts = _random_parts(rows, H, seed=rows + 11)
    exact = parts.astype(np.float64).sum(0)
    rel1 = np.linalg.norm(_bf16(exact) - exact) / np.linalg.norm(exact)
    for mode, bound in (("f32", 1.05), ("bf16", 2.5)):
        got = _run_rh(parts, ORDERS[1], mode, 2)
        for i in range(1, N):
            np.testing.assert_array_equal(got[i], got[0])
        rel = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
        assert rel < bound * rel1, (mode, rel, rel1)
    flat_out = _run_flat(parts, 16)
    got = _run_rh(parts, ORDERS[0], "f32", 2)
    # Same precision class as the flat kernel: at most 1 bf16 ulp apart.
    assert np.max(np.abs(got[0] - flat_out[0]) / np.maximum(np.abs(flat_out[0]), 2.0**-8)) <= 2.0**-7


def _q_round(a):
    """The int8 modes' payload rounding of an f32 [rows, w] chunk."""
    q, sc = rh.quantize(jnp.asarray(a, jnp.float32))
    return np.asarray(rh.dequantize(q, sc))


@jax.jit
def _q_add(keep, sent):
    """keep + the receiver's dequantized copy of `sent`, as one XLA program
    (the kernel's add of a dequantized partial, so XLA contracts it alike)."""
    return keep + rh.dequantize(*rh.quantize(sent))


def _q_tree_ref(parts, order, mode):
    """Modes i8 / i8rs on the host: stage-1 sums exact, every chip-to-chip
    reduce-scatter send rounded by `quantize`, the total rounded by it once
    more (i8) before bf16."""
    tab = rh.layout_table(_devices(order))
    w = parts.shape[2] // N
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)

        def s1(j):
            return parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]

        def s2(j):
            return np.asarray(_q_add(s1(j), s1(int(tab[rh.P2, j]))))

        total = np.asarray(_q_add(s2(i), s2(int(tab[rh.P3, i]))))
        out[:, sl] = _bf16(_q_round(total) if mode == "i8" else total)
    return out


@pytest.mark.parametrize("mode", ("i8", "i8rs"))
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(64, 1), (128, 2)])
def test_rh_int8_bits_follow_the_tree(interpret, mode, order, rows, nparts):
    """Every core returns the host model's bits (so all 8 agree)."""
    parts = np.array(_random_parts(rows, H, seed=rows + 5))
    parts[:, : rows // 2, :128] *= 32.0  # rows of very different scale (bf16-exact)
    got = _run_rh(parts, order, mode, nparts)
    want = _q_tree_ref(parts, order, mode)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


def test_rh_int8_quantize_mutation_is_caught(interpret):
    """Positive control: a model that skips the stage-3 rounding differs."""
    parts = _random_parts(64, H, seed=21)
    got = _run_rh(parts, ORDERS[0], "i8rs", 1)
    tab = rh.layout_table(_devices(ORDERS[0]))
    w = H // N
    i = 0
    k = int(tab[rh.OWN, i])
    sl = slice(k * w, (k + 1) * w)
    s1 = lambda j: parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]  # noqa: E731
    s2 = lambda j: s1(j) + _q_round(s1(int(tab[rh.P2, j])))  # noqa: E731
    wrong = _bf16(s2(i) + s2(int(tab[rh.P3, i])))
    assert not np.array_equal(got[i][:, sl], wrong)


@pytest.mark.parametrize("rows", [64, 128, 256])
def test_rh_int8_precision(interpret, rows):
    """qar_all_reduce's class (0.8-0.9% rel L2 per call); i8rs below i8, both
    above mode bf16 (0.31%)."""
    parts = _random_parts(rows, H, seed=rows + 17)
    exact = parts.astype(np.float64).sum(0)
    rels = {}
    for mode in ("i8", "i8rs", "bf16"):
        got = _run_rh(parts, ORDERS[1], mode, 2)
        assert np.isfinite(got).all()
        rels[mode] = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    assert rels["i8"] < 0.012 and rels["i8rs"] < rels["i8"], rels
    assert rels["bf16"] < rels["i8rs"], rels


def test_rh_int8_zero_and_other_rows(interpret):
    """All-zero groups stay zero; rows that are not a multiple of 64 run
    mode bf16 (same bits)."""
    zeros = np.zeros((N, 64, H), np.float32)
    assert not _run_rh(zeros, ORDERS[0], "i8", 2).any()
    parts = _random_parts(96, H, seed=4)
    np.testing.assert_array_equal(_run_rh(parts, ORDERS[1], "i8", 2),
                                  _run_rh(parts, ORDERS[1], "bf16", 2))


def test_rh_int8_ici_bytes():
    """The int8 legs move <= 0.57x the bf16 bytes at 256 rows."""
    w = H // N
    bf16 = 256 * w * 2
    i8 = 256 * w + rh.QSCALE_ROWS * w * 4
    assert i8 / bf16 <= 0.57


def _add_norm_ref(y, res, w, eps):
    r = (res.astype(jnp.float32) + y.astype(jnp.float32)).astype(jnp.bfloat16)
    rf = r.astype(jnp.float32)
    inv = lax.rsqrt(jnp.mean(rf * rf, -1, keepdims=True) + eps)
    return (rf * inv * w).astype(jnp.bfloat16), r


@pytest.mark.parametrize("rows", [8, 96])
def test_rh_add_norm(interpret, rows):
    """The fused epilogue: r is bitwise res + AR; normed within 1 bf16 ulp of
    the XLA formula on the same r."""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    parts = _random_parts(rows, H, seed=5)
    rng = np.random.default_rng(1)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def fn(x, r, res_, w_):
        normed, rr = rh.all_reduce_add_norm(x, res_, w_, r, tab, eps, "f32", 2)
        y = rh.all_reduce(x, r, tab, "f32", 2)
        rn, rr_ref = _add_norm_ref(y, res_, w_, eps)
        return normed, rr, rn, rr_ref

    f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"), P("x"), P(), P()),
                              out_specs=(P("x"),) * 4, check_vma=False))
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)
    normed, rr, rn, rr_ref = (np.asarray(a.astype(jnp.float32)) for a in f(x, _ranks(), res, w))
    np.testing.assert_array_equal(rr, rr_ref)
    ulp = np.maximum(np.abs(rn), 2.0**-100) * 2.0**-7
    assert np.all(np.abs(normed - rn) <= ulp)


@pytest.mark.parametrize("kind,rows", [("flat", 96), ("f32", 16), ("bf16", 16), ("i8", 64),
                                       ("i8rs", 64)])
def test_no_races(monkeypatch, kind, rows):
    """Interpret-mode race detection over the 8 cores' DMAs and buffers."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ip

    for m in (rh, flat):
        monkeypatch.setattr(
            m.pl, "pallas_call",
            functools.partial(pl.pallas_call,
                              interpret=pltpu.InterpretParams(detect_races=True)),
        )
    rh._call.cache_clear()
    rh._call_q.cache_clear()
    flat._call.cache_clear()
    try:
        parts = _random_parts(rows, H, seed=2)
        out = _run_flat(parts, 0) if kind == "flat" else _run_rh(parts, ORDERS[1], kind, 2)
        assert np.isfinite(out).all()
        assert not ip.races.races_found
    finally:
        rh._call.cache_clear()
        rh._call_q.cache_clear()
        flat._call.cache_clear()


@pytest.mark.parametrize(
    "rows,max_bytes,rh_min,want",
    [
        (96, 589824, 0, "psum"),  # rh off: unchanged
        (96, 4194304, 0, "pallas"),  # cap raised, rh off
        (96, 589824, 64, "rh"),  # rh range does not depend on the byte cap
        (256, 589824, 64, "rh"),
        (32, 589824, 64, "hier"),  # below the rh minimum
        (64, 589824, 64, "rh"),
        (64, 4194304, 64, "rh"),  # rh before hier
        (312, 589824, 64, "rh"),
        (320, 589824, 64, "qar"),  # qar first
        (100, 589824, 64, "psum"),  # rows not a multiple of 8
        (100, 4194304, 64, "pallas"),
    ],
)
def test_size_routing(monkeypatch, rows, max_bytes, rh_min, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0: calls.append("pallas") or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append("hier") or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append("rh") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    devs = _devices(range(N))
    body = par._body(N, max_bytes, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     hier_rows=64, hier_tab=hier.layout_table(devs), hier_min_rows=32,
                     rh_tab=rh.layout_table(devs), rh_min_rows=rh_min)
    body(np.zeros((rows, H), np.float32), None)
    assert calls == [want]


@pytest.mark.parametrize(
    "rows,mode,rh_max,want",
    [
        (320, "i8", 0, "qar"),  # off: unchanged
        (320, "f32", 512, "qar"),  # f32 does not extend
        (320, "bf16", 512, "rh"),  # bf16 extends up to 384 rows
        (336, "bf16", 384, "rh"),
        (384, "bf16", 512, "rh"),
        (448, "bf16", 512, "qar"),  # above the bf16 cap
        (512, "bf16", 512, "qar"),
        (384, "bf16", 320, "qar"),  # above RH_MAX_ROWS
        (320, "i8", 512, "rh"),  # ahead of qar
        (384, "i8", 512, "rh"),
        (448, "i8rs", 512, "rh"),
        (512, "i8", 512, "rh"),
        (576, "i8", 512, "qar"),  # above RH_MAX_ROWS
        (336, "i8", 512, "qar"),  # not a multiple of 64 above the byte cap
        (312, "i8", 512, "rh"),  # under the byte cap: as before
        (256, "i8", 512, "rh"),
    ],
)
def test_rh_max_rows_routing(monkeypatch, rows, mode, rh_max, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append("rh") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    devs = _devices(range(N))
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     rh_tab=rh.layout_table(devs), rh_min_rows=64, rh_mode=mode,
                     rh_max_rows=rh_max)
    body(np.zeros((rows, H), np.float32), None)
    assert calls == [want]


def test_rh_extended_vmem_fallback():
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    assert par.rh_extended(512, H, N, 64, 512, "i8")
    # VMEM above the scoped budget: falls back (qar / psum route).
    assert not par.rh_extended(1024, H, N, 64, 1024, "i8")
    assert par.rh_extended(384, H, N, 64, 512, "bf16")
    assert not par.rh_extended(512, H, N, 64, 512, "bf16")
    assert not par.rh_extended(320, H, N, 64, 512, "f32")


@pytest.mark.parametrize("rows", [320, 384])
def test_rh_bf16_large_rows_bits(interpret, rows):
    """bf16 in the extended range: the bf16 tree's bits."""
    parts = _random_parts(rows, H, seed=rows + 1)
    got = _run_rh(parts, ORDERS[1], "bf16", 2)
    want = _tree_ref(parts, ORDERS[1], "bf16")
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("rows", [320, 512])
def test_rh_int8_large_rows_bits(interpret, rows):
    """The extended range runs the same kernel: host-model bits at 320/512."""
    parts = _random_parts(rows, H, seed=rows)
    got = _run_rh(parts, ORDERS[1], "i8", 2)
    want = _q_tree_ref(parts, ORDERS[1], "i8")
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


def test_rh_barrier_weights_identify_the_partner():
    """Each staged entry-barrier wait passes only once its own partner signalled:
    no subset of the lighter partners' signals reaches a heavier partner's weight
    (the waits' placement is guarded by test_no_races)."""
    heavy_first = (rh._SIB_SIGNAL, rh._P2_SIGNAL, rh._P3_SIGNAL)
    for i, w in enumerate(heavy_first):
        assert sum(heavy_first[i + 1:]) < w


def test_rh_kernel_cap():
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    assert par.rh_applies(336, H, N, 64)  # 4128768 B
    assert not par.rh_applies(344, H, N, 64)  # above 4 MiB
    assert not par.rh_applies(96, H + 128, N, 64)
    assert not par.rh_applies(96, H, 4, 64)


def test_flag_default_off(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS == 0
    assert par._rh_table(None, 8) is None
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS == 0


# ---- 1hop transport (TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP): the default kernel's bits

ONEHOP_ENV = "TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP"


@pytest.mark.parametrize("order", ORDERS)
def test_onehop_table(order):
    devs = _devices(order)
    tab = rh.layout_table(devs)
    t1 = rh.onehop_table(tab)
    np.testing.assert_array_equal(t1[:rh._TAB_ROWS], tab)
    np.testing.assert_array_equal(np.asarray(rh.onehop_table(jnp.asarray(tab))), t1)
    h = hier.layout_table(devs)
    for i in range(N):
        d = int(t1[rh.DIAG, i])
        assert d == h[hier.AT + (h[hier.POS, i] ^ 3), i]
        assert t1[rh.DIAG, d] == i and d == t1[rh.P3, t1[rh.P2, i]]
        # ORDER = [own_D, own_P2, own_P3, own]: what the 1hop round sends to each peer.
        peers = (d, t1[rh.P2, i], t1[rh.P3, i], i)
        assert [t1[rh.ORDER + j, i] for j in range(4)] == [t1[rh.OWN, q] for q in peers]


def test_onehop_default_off(monkeypatch):
    """Off (default): all_reduce / all_reduce_add_norm call the default kernels
    on layout_table; on: the 1hop kernels on onehop_table."""
    from vllm_torchtpu import envs

    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    assert envs.TPU_TP_PALLAS_ALL_REDUCE_RH_ONEHOP is False
    calls = []

    def rec(name):
        def make(*key):
            def run(rank, tab, x, *rest):
                calls.append((name, tab.shape[0]))
                return x
            return run
        return make

    for name in ("_call", "_call_q", "_call1", "_call1_q"):
        monkeypatch.setattr(rh, name, rec(name))
    tab = rh.layout_table(_devices(ORDERS[1]))
    x = jnp.zeros((64, H), jnp.bfloat16)
    r = jnp.zeros((1,), jnp.int32)
    wv = jnp.ones((H,), jnp.float32)
    for on in (False, True):
        if on:
            monkeypatch.setenv(ONEHOP_ENV, "1")
        calls.clear()
        rh.all_reduce(x, r, tab, "bf16", 2)
        rh.all_reduce(x, r, tab, "i8", 2)
        rh.all_reduce_add_norm(x, x, wv, r, tab, 1e-6, "f32", 2)
        sfx, rows = ("1", rh._TAB_ROWS + 1) if on else ("", rh._TAB_ROWS)
        want = [f"_call{sfx}", f"_call{sfx}_q", f"_call{sfx}"]
        assert calls == [(name, rows) for name in want]


def _run_both(monkeypatch, parts, order, mode, nparts):
    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    ref = _run_rh(parts, order, mode, nparts)
    monkeypatch.setenv(ONEHOP_ENV, "1")
    got = _run_rh(parts, order, mode, nparts)
    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    return ref, got


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("nparts", [1, 2])
@pytest.mark.parametrize(
    "mode,rows",
    [(m, r) for m in ("f32", "bf16") for r in (8, 64, 128)]
    + [(m, r) for m in ("i8", "i8rs") for r in (64, 128)],
)
def test_rh1_bits_match_default(interpret, monkeypatch, mode, rows, nparts, order):
    parts = np.array(_random_parts(rows, H, seed=rows + 31))
    if mode in rh.Q_MODES:
        parts[:, : rows // 2, :128] *= 32.0  # rows of very different scale (bf16-exact)
    ref, got = _run_both(monkeypatch, parts, order, mode, nparts)
    for i in range(N):
        np.testing.assert_array_equal(got[i], ref[i])
    tree = _q_tree_ref if mode in rh.Q_MODES else _tree_ref
    np.testing.assert_array_equal(got[0], tree(parts, order, mode))


@pytest.mark.parametrize("mode", ["f32", "bf16"])
@pytest.mark.parametrize("rows,nparts", [(8, 1), (64, 2)])
def test_rh1_add_norm_bits_match_default(interpret, monkeypatch, mode, rows, nparts):
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    parts = _random_parts(rows, H, seed=rows + 9)
    rng = np.random.default_rng(2)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)

    def fn(x_, r, res_, w_):
        return rh.all_reduce_add_norm(x_, res_, w_, r, tab, eps, mode, nparts)

    def run():
        f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"), P("x"), P(), P()),
                                  out_specs=(P("x"),) * 2, check_vma=False))
        return [np.asarray(a.astype(jnp.float32)) for a in f(x, _ranks(), res, w)]

    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    ref = run()
    monkeypatch.setenv(ONEHOP_ENV, "1")
    got = run()
    for a, b in zip(got, ref, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind,rows",
                         [("f32", 16), ("bf16", 16), ("i8", 64), ("i8rs", 64)])
def test_rh1_no_races(monkeypatch, kind, rows):
    """Interpret-mode race detection over the 1hop kernels' DMAs and buffers."""
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ip

    monkeypatch.setattr(
        rh.pl, "pallas_call",
        functools.partial(pl.pallas_call,
                          interpret=pltpu.InterpretParams(detect_races=True)),
    )
    monkeypatch.setenv(ONEHOP_ENV, "1")
    _clear_caches()
    try:
        parts = _random_parts(rows, H, seed=2)
        out = _run_rh(parts, ORDERS[1], kind, 2)
        assert np.isfinite(out).all()
        assert not ip.races.races_found
    finally:
        _clear_caches()


def test_rh1_vmem_below_default():
    for m in (64, 128, 256, 512):
        for mode in ("f32", "bf16"):
            new = rh.vmem_bytes_1hop(m, H, mode, True)
            assert new < rh.vmem_bytes(m, H, mode, True)
        for q_ag in (False, True):
            assert rh.q_vmem_bytes_1hop(m, H, q_ag) < rh.q_vmem_bytes(m, H, q_ag)


@pytest.mark.parametrize("mode,rows,fused", [
    ("f32", 64, False), ("bf16", 64, False), ("bf16", 128, False), ("bf16", 256, False),
    ("bf16", 384, False), ("i8", 64, False), ("i8", 256, False), ("i8", 512, False),
    ("i8rs", 128, False), ("i8rs", 512, False), ("f32", 64, True), ("bf16", 128, True),
])
def test_rh1_compiles_for_tpu7x(monkeypatch, mode, rows, fused):
    """Mosaic lowers and compiles the 1hop kernels for a deviceless tpu7x 2x2x1."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setenv(ONEHOP_ENV, "1")
    _clear_caches()
    devs = list(topo.devices)
    mesh = Mesh(np.array(devs), ("x",))
    tab = rh.layout_table(devs)
    sh = NamedSharding(mesh, P("x"))
    x = jax.ShapeDtypeStruct((N * rows, H), jnp.bfloat16, sharding=sh)
    r = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh)
    if fused:
        rep = NamedSharding(mesh, P())
        res = jax.ShapeDtypeStruct((N * rows, H), jnp.bfloat16, sharding=sh)
        wv = jax.ShapeDtypeStruct((H,), jnp.float32, sharding=rep)
        f = jax.jit(jax.shard_map(
            lambda x_, r_, res_, w_: rh.all_reduce_add_norm(x_, res_, w_, r_, tab, 1e-6,
                                                            mode, 2),
            mesh=mesh, in_specs=(P("x"), P("x"), P("x"), P()), out_specs=(P("x"),) * 2,
            check_vma=False))
        args = (x, r, res, wv)
    else:
        f = jax.jit(jax.shard_map(lambda x_, r_: rh.all_reduce(x_, r_, tab, mode, 2),
                                  mesh=mesh, in_specs=(P("x"), P("x")),
                                  out_specs=P("x"), check_vma=False))
        args = (x, r)
    try:
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            txt = f.lower(*args).as_text()
            assert "tp_all_reduce_rh1_" in txt
            f.lower(*args).compile()
    finally:
        _clear_caches()


# ---- mode i8q1 (1hop transport, int8 reduce-scatter round) ----------------------

GROUP_ENV = "TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS"


@functools.partial(jax.jit, static_argnums=4)
def _q1_total(own, p2, p3, d, groups):
    """The owner's i8q1 sum (as one XLA program, like the kernel's) and the
    all-gather rounding of the total."""
    v = own
    for sent in (p2, p3, d):
        v = v + rh.dequantize(*rh.quantize(sent, groups))
    return rh.dequantize(*rh.quantize(v, groups))


def _q1_ref(parts, order, g):
    tab = rh.onehop_table(rh.layout_table(_devices(order)))
    rows = parts.shape[1]
    w = parts.shape[2] // N
    groups = rows // g if g else rh.QSCALE_ROWS
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)

        def pair(j, sl=sl):
            return parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]

        peers = [int(tab[r, i]) for r in (rh.P2, rh.P3, rh.DIAG)]
        out[:, sl] = _bf16(np.asarray(_q1_total(pair(i), *map(pair, peers), groups)))
    return out


Q1_SHAPES = [(64, 0), (128, 0), (96, 16), (96, 32)]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("nparts", [1, 2])
@pytest.mark.parametrize("rows,g", Q1_SHAPES)
def test_rh_i8q1_bits(interpret, monkeypatch, rows, g, nparts, order):
    """Same bits on all 8 cores, equal to the host model."""
    monkeypatch.setenv(GROUP_ENV, str(g))
    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    parts = np.array(_random_parts(rows, H, seed=rows + g + 41))
    parts[:, : rows // 2, :128] *= 32.0  # rows of very different scale (bf16-exact)
    got = _run_rh(parts, order, "i8q1", nparts)
    want = _q1_ref(parts, order, g)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("rows,g", [(128, 0), (96, 16), (96, 32)])
def test_rh_i8q1_precision(interpret, monkeypatch, rows, g):
    """Mode i8's precision class: rel L2 vs the exact sum near mode i8's (on
    64-row multiples) and under qar's 1.2%."""
    monkeypatch.setenv(GROUP_ENV, str(g))
    parts = _random_parts(rows, H, seed=rows + 17)
    exact = parts.astype(np.float64).sum(0)

    def rel(mode, p):
        got = _run_rh(p, ORDERS[1], mode, 2)
        return np.linalg.norm(got[0] - exact[: p.shape[1]]) / np.linalg.norm(exact)

    r1 = rel("i8q1", parts)
    ref_parts = parts if rows % 64 == 0 else _random_parts(128, H, seed=rows + 17)
    if rows % 64:
        exact = ref_parts.astype(np.float64).sum(0)
    r8 = rel("i8", ref_parts)
    assert r1 < 0.012 and r1 < 1.5 * r8, (r1, r8)


def test_rh_i8q1_routing(monkeypatch):
    """i8q1 always takes the 1hop kernel (RH_ONEHOP off too), with the group
    env in its key; rows it cannot tile run mode bf16 on the default kernel."""
    calls = []

    def rec(name):
        def make(*key):
            def run(rank, tab, x, *rest):
                calls.append((name, key, tab.shape[0]))
                return x
            return run
        return make

    for name in ("_call", "_call_q", "_call1", "_call1_q", "_call1_q1"):
        monkeypatch.setattr(rh, name, rec(name))
    monkeypatch.delenv(ONEHOP_ENV, raising=False)
    tab = rh.layout_table(_devices(ORDERS[1]))
    r = jnp.zeros((1,), jnp.int32)
    cases = [(0, 64, "_call1_q1"), (0, 96, "_call"), (16, 96, "_call1_q1"),
             (32, 96, "_call1_q1"), (24, 96, "_call1_q1"), (40, 96, "_call"),
             (12, 96, "_call")]
    for g, rows, want in cases:
        monkeypatch.setenv(GROUP_ENV, str(g))
        calls.clear()
        rh.all_reduce(jnp.zeros((rows, H), jnp.bfloat16), r, tab, "i8q1", 2)
        name, key, nrows = calls[0]
        assert name == want, (g, rows, calls)
        if want == "_call1_q1":
            assert key == (rows, H, 2, g) and nrows == rh._TAB_ROWS + 1
        else:
            assert key[2] == "bf16" and nrows == rh._TAB_ROWS


def test_rh_mode_rows(monkeypatch):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS: an int8 op's rows in a listed
    range take that int8 mode, in `_body` too; other rows, and ops of a
    non-int8 mode (the draft's bf16), keep their own."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    env = "TPU_TP_PALLAS_ALL_REDUCE_RH_MODE_ROWS"
    monkeypatch.delenv(env, raising=False)
    assert par.rh_rows_mode(96, "i8") == "i8"
    monkeypatch.setenv(env, "i8q1@64-96; i8rs@200-210")
    want = {32: "i8", 64: "i8q1", 96: "i8q1", 128: "i8", 208: "i8rs", 256: "i8"}
    assert {r: par.rh_rows_mode(r, "i8") for r in want} == want
    assert par.rh_rows_mode(96, "bf16") == "bf16"
    for bad in ("bf16@64-96", "i8q1@64", "i8q1", "i8q1@96-64"):
        monkeypatch.setenv(env, bad)
        with pytest.raises(ValueError):
            par.rh_rows_mode(96, "i8")
    monkeypatch.setenv(env, "i8q1@64-96")
    seen = []

    def rec(x, rank, tab, mode, parts):
        seen.append((x.shape[0], mode))
        return x

    monkeypatch.setattr(par.rh_ar, "all_reduce", rec)
    tab = rh.layout_table(_devices(ORDERS[1]))
    body = par._body(N, 589824, "x", rh_tab=tab, rh_min_rows=64, rh_mode="i8",
                     rh_parts=2, rh_max_rows=512)
    for rows in (64, 96, 128, 192):
        body(jnp.zeros((rows, H), jnp.bfloat16), jnp.zeros((1,), jnp.int32))
    assert seen == [(64, "i8q1"), (96, "i8q1"), (128, "i8"), (192, "i8")]


def test_rh_i8q1_default_off_and_draft(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", raising=False)
    monkeypatch.delenv(GROUP_ENV, raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE == "f32"
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_Q1_GROUP_ROWS == 0
    # The draft all-reduce never takes the int8 payload.
    assert par.draft_rh_mode("i8q1") == "bf16"
    assert par.target_ar_quantized((None,) * 6 + (object(),), "i8q1")


@pytest.mark.parametrize("g,want", [(0, 128), (16, 0), (32, 0), (40, 0)])
def test_rh_i8q1_pad_q(monkeypatch, g, want):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_PAD_Q pads T96 to 128 rows for i8q1 with the
    default scale layout; a group that tiles 96 rows needs no pad, one that
    tiles neither 96 nor 128 rows gets none (the bucket runs bf16)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setenv(GROUP_ENV, str(g))
    assert par.rh_pad_rows(96, H, N, 64, 0, "i8q1") == want
    assert par.rh_extended(512, H, N, 64, 512, "i8q1") == (g in (0, 16, 32))


def test_rh_i8q1_no_races(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ip

    monkeypatch.setattr(
        rh.pl, "pallas_call",
        functools.partial(pl.pallas_call,
                          interpret=pltpu.InterpretParams(detect_races=True)),
    )
    monkeypatch.setenv(GROUP_ENV, "16")
    _clear_caches()
    try:
        out = _run_rh(_random_parts(96, H, seed=3), ORDERS[1], "i8q1", 2)
        assert np.isfinite(out).all()
        assert not ip.races.races_found
    finally:
        _clear_caches()


@pytest.mark.parametrize("rows,g", [(64, 0), (96, 16), (96, 32), (128, 0), (256, 0)])
def test_rh_i8q1_compiles_for_tpu7x(monkeypatch, rows, g):
    """Mosaic lowers and compiles mode i8q1 for a deviceless tpu7x 2x2x1
    (scale tiles of 6 and 3 live rows at T96)."""
    from jax.experimental import topologies
    from jax.sharding import NamedSharding

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setenv(GROUP_ENV, str(g))
    _clear_caches()
    devs = list(topo.devices)
    mesh = Mesh(np.array(devs), ("x",))
    tab = rh.layout_table(devs)
    sh = NamedSharding(mesh, P("x"))
    x = jax.ShapeDtypeStruct((N * rows, H), jnp.bfloat16, sharding=sh)
    r = jax.ShapeDtypeStruct((N, 1), jnp.int32, sharding=sh)
    f = jax.jit(jax.shard_map(lambda x_, r_: rh.all_reduce(x_, r_, tab, "i8q1", 2),
                              mesh=mesh, in_specs=(P("x"), P("x")),
                              out_specs=P("x"), check_vma=False))
    try:
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            assert "tp_all_reduce_rh1_i8q1" in f.lower(x, r).as_text()
            f.lower(x, r).compile()
    finally:
        _clear_caches()


_CODECS = {"e2m1": (rh.quantize_f4, rh.dequantize_f4), "i4": (rh.quantize_i4, rh.dequantize_i4)}


def _f4_add(keep, sent, codec="e2m1"):
    """keep + the receiver's decoded copy of `sent` (mode e2m1). Eager, not
    one XLA program: XLA's excess precision would keep the bf16 scale in f32
    across the fused encode / decode, which the kernel's bf16 buffer rounds."""
    enc, dec = _CODECS[codec]
    return keep + dec(*enc(sent))


def _f4_tree_ref(parts, order, codec="e2m1"):
    """Mode e2m1 on the host: `_q_tree_ref`'s tree with the e2m1 codec."""
    tab = rh.layout_table(_devices(order))
    w = parts.shape[2] // N
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)

        def s1(j):
            return parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]

        def s2(j):
            return np.asarray(_f4_add(s1(j), s1(int(tab[rh.P2, j])), codec))

        total = np.asarray(_f4_add(s2(i), s2(int(tab[rh.P3, i])), codec))
        enc, dec = _CODECS[codec]
        q, sc = enc(jnp.asarray(total, jnp.float32))
        out[:, sl] = _bf16(np.asarray(dec(q, sc)))
    return out


def test_f4_codec_round_trip():
    """The e2m1 grid is exact; values round to the nearest grid point of
    their group's scale; signs and zero groups survive."""
    g = rh.F4_GROUP_ROWS
    grid = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    v = np.zeros((128, 128), np.float32)
    v[:16, :8] = np.tile(np.concatenate([grid, -grid])[:, None], (1, 8))
    v[16:32, 8:16] = 6.0 * 0.3  # one value a group: exact (it is the max)
    q, s = rh.quantize_f4(jnp.asarray(v))
    assert q.dtype == jnp.int8 and q.shape == (64, 128)
    assert s.dtype == jnp.bfloat16 and s.shape == (128 // g, 128)
    back = np.asarray(rh.dequantize_f4(q, s))
    np.testing.assert_allclose(back, v, rtol=2e-2, atol=0)
    assert not back[32:].any()
    x = np.random.default_rng(0).standard_normal((256, 256)).astype(np.float32)
    back = np.asarray(rh.dequantize_f4(*rh.quantize_f4(jnp.asarray(x))))
    rel = np.linalg.norm(back - x) / np.linalg.norm(x)
    assert 0.05 < rel < 0.15, rel


@pytest.mark.parametrize("codec", rh.F4_MODES)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(128, 1), (256, 2)])
def test_rh_e2m1_bits_follow_the_tree(interpret, codec, order, rows, nparts):
    """Every core returns the host model's bits (so all 8 agree)."""
    parts = np.array(_random_parts(rows, H, seed=rows + 9))
    parts[:, : rows // 2, :128] *= 32.0
    got = _run_rh(parts, order, codec, nparts)
    want = _f4_tree_ref(parts, order, codec)
    for i in range(N):
        np.testing.assert_array_equal(got[i], got[0])
    if codec == "e2m1":  # threshold compares: the host's bits exactly
        np.testing.assert_array_equal(got[0], want)
    else:  # floor(v / s + 1/2): a rare rounding tie lands on the other side
        assert np.mean(got[0] != want) < 1e-3


def test_rh_e2m1_precision_and_fallback(interpret):
    """~10% rel L2 a call (i8 ~0.8%); rows e2m1 cannot tile run mode i8."""
    parts = _random_parts(256, H, seed=33)
    exact = parts.astype(np.float64).sum(0)
    got = _run_rh(parts, ORDERS[1], "e2m1", 2)
    assert np.isfinite(got).all()
    rel = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    i8 = _run_rh(parts, ORDERS[1], "i8", 2)
    rel8 = np.linalg.norm(i8[0] - exact) / np.linalg.norm(exact)
    assert rel8 < rel < 0.2, (rel, rel8)
    assert not rh.f4_supported(64) and rh.f4_supported(128)
    small = _random_parts(64, H, seed=34)
    np.testing.assert_array_equal(_run_rh(small, ORDERS[0], "e2m1", 2),
                                  _run_rh(small, ORDERS[0], "i8", 2))


def test_rh_e2m1_ici_bytes():
    """The e2m1 legs move 0.75 bytes an element, <= 0.72x mode i8's at 512 rows."""
    w = H // N
    m = 512
    f4 = m * w // 2 + (m // rh.F4_GROUP_ROWS) * w * 2
    i8 = m * w + rh.QSCALE_ROWS * w * 4
    assert f4 / (m * w) == 0.75 and f4 / i8 <= 0.72


def test_i4_codec_and_precision(interpret):
    """int4 codes: its grid within the scale's round-up, signs kept; the tree's error is in
    e2m1's class (both ~10% rel L2 a call on gaussian partials)."""
    v = np.zeros((128, 128), np.float32)
    v[:15, 0] = np.arange(-7, 8)
    back = np.asarray(rh.dequantize_i4(*rh.quantize_i4(jnp.asarray(v))))
    # the scale is rounded up (x (1 + 2^-7)), so the grid comes back within 1%
    np.testing.assert_allclose(back[:15, 0], np.arange(-7, 8), rtol=1e-2)
    parts = _random_parts(256, H, seed=35)
    exact = parts.astype(np.float64).sum(0)
    rel = {}
    for codec in rh.F4_MODES:
        got = _run_rh(parts, ORDERS[0], codec, 2)
        rel[codec] = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    assert all(0.03 < r < 0.2 for r in rel.values()), rel


@pytest.mark.parametrize(
    "rows,mode,pad_min,want",
    [
        (288, "i8", 0, ("rh", 288)),  # off: unchanged (RH bf16 inside the kernel)
        (352, "i8", 0, ("qar", 352)),
        (96, "i8", 160, ("rh", 96)),  # below the pad minimum
        (160, "i8", 160, ("rh", 192)),
        (224, "i8", 160, ("rh", 256)),
        (288, "i8", 160, ("rh", 320)),
        (352, "i8", 160, ("rh", 384)),  # ahead of qar
        (480, "i8rs", 160, ("rh", 512)),
        (256, "i8", 160, ("rh", 256)),  # already a multiple of 64
        (520, "i8", 160, ("qar", 520)),  # padded size above RH_MAX_ROWS
        (100, "i8", 64, ("psum", 100)),  # rows not a multiple of 8
        (288, "bf16", 160, ("rh", 288)),  # bf16 (the draft op's mode): no padding
        (144, "i8", 136, ("rh", 192)),  # c32/c64 K-retune buckets with MIN=136
        (168, "i8", 136, ("rh", 192)),
        (136, "i8", 136, ("rh", 192)),
        (128, "i8", 136, ("rh", 128)),  # multiple of 64: int8 kernel as is
        (144, "i8", 160, ("rh", 144)),  # MIN=160 leaves 144 on RH bf16
    ],
)
def test_rh_pad64_routing(monkeypatch, rows, mode, pad_min, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append(("rh", x.shape[0])) or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2",
                        lambda x, r, t: calls.append(("qar", x.shape[0])) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append(("psum", x.shape[0])) or x)
    devs = _devices(range(N))
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     rh_tab=rh.layout_table(devs), rh_min_rows=64, rh_mode=mode,
                     rh_max_rows=512, rh_pad64_min_rows=pad_min)
    out = body(jnp.ones((rows, H), jnp.bfloat16), None)
    assert calls == [want]
    assert out.shape == (rows, H)


@pytest.mark.parametrize(
    "rows,want",
    [
        (160, ("rh", 192, "i8")),  # pad64 below the 4-bit range
        (224, ("rh", 256, "i8")),  # padded to 256 but stays int8, not i4
        (136, ("rh", 192, "i8")),
        (192, ("rh", 192, "i8")),  # multiple of 64: int8 as is
        (256, ("rh", 256, "i4")),  # the 4-bit range keeps its route
        (288, ("rh", 288, "i8")),  # >= 256: no pad64, the unpadded route as before
        (512, ("rh", 512, "i4")),
    ],
)
def test_rh_pad64_below_f4_range(monkeypatch, rows, want):
    """Target op "i8f4" (RH_F4_CODEC=i4, RH_F4_MIN_ROWS=256) with
    PAD64_MIN_ROWS=136: rows >= 256 keep the 4-bit route; pad64 covers the
    non-64 buckets in [136, 256) and runs int8 there."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_MIN_ROWS", 256, raising=False)
    monkeypatch.setattr(par.envs, "TPU_TP_PALLAS_ALL_REDUCE_RH_F4_CODEC", "i4", raising=False)
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append(("rh", x.shape[0], m)) or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2",
                        lambda x, r, t: calls.append(("qar", x.shape[0], None)) or x)
    monkeypatch.setattr(par.lax, "psum",
                        lambda x, a: calls.append(("psum", x.shape[0], None)) or x)
    devs = _devices(range(N))
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     rh_tab=rh.layout_table(devs), rh_min_rows=64, rh_mode="i8f4",
                     rh_max_rows=512, rh_pad64_min_rows=136)
    out = body(jnp.ones((rows, H), jnp.bfloat16), None)
    assert calls == [want]
    assert out.shape == (rows, H)


def test_rh_pad64_rows():
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    assert par.rh_pad64_rows(288, H, N, 64, 512, "i8") == 320
    assert par.rh_pad64_rows(480, H, N, 64, 512, "i8rs") == 512
    assert par.rh_pad64_rows(320, H, N, 64, 512, "i8") == 0  # no padding needed
    assert par.rh_pad64_rows(480, H, N, 64, 448, "i8") == 0  # 512 above RH_MAX_ROWS
    assert par.rh_pad64_rows(288, H, N, 64, 512, "bf16") == 0
    assert par.rh_pad64_rows(288, H, N, 0, 512, "i8") == 0  # RH off
    assert par.rh_pad64_rows(32, H, N, 64, 512, "i8") == 0  # below RH_MIN_ROWS


def test_rh_pad64_flag_default_off(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS", raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PAD64_MIN_ROWS == 0


# RH_PAD64_MIN_ROWS pads for modes i8 / i8rs (the host q-tree model covers
# those; e2m1 / i4 and the 1hop i8q1 have their own routes and references).
@pytest.mark.parametrize("mode", ("i8", "i8rs"))
@pytest.mark.parametrize("rows,pad_min", [(160, 160), (288, 160), (144, 136), (168, 136)])
def test_rh_pad64_bits(interpret, mode, rows, pad_min):
    """The padded route returns, on every core, the bits of the int8 kernel on
    the zero-padded input sliced back (== the host q-tree model of the
    padded input), and the pad rows do not leak into the real rows."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    padded = -(-rows // 64) * 64
    tab = rh.layout_table(_devices(ORDERS[1]))
    body = par._body(N, 589824, "x", direct_rows=16, rh_tab=tab, rh_min_rows=64,
                     rh_mode=mode, rh_parts=2, rh_max_rows=512, rh_pad64_min_rows=pad_min)
    parts = np.array(_random_parts(rows, H, seed=rows + 3))
    parts[:, : rows // 3, :128] *= 32.0  # rows of very different scale (bf16-exact)
    out = _shard(body, 2)(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
    got = np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)
    pparts = np.zeros((N, padded, H), np.float32)
    pparts[:, :rows] = parts
    ref_kernel = _run_rh(pparts, ORDERS[1], mode, 2)[:, :rows]
    want = _q_tree_ref(pparts, ORDERS[1], mode)[:rows]
    for i in range(N):
        np.testing.assert_array_equal(got[i], ref_kernel[i])
        np.testing.assert_array_equal(got[i], want)
    # Lossy vs mode bf16 on the unpadded rows, in the int8 class.
    exact = parts.astype(np.float64).sum(0)
    rel = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    assert rel < 0.012, rel
