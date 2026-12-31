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


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("order", ORDERS)
def test_layout_table(order, balanced, cross):
    devs = _devices(order)
    tab = rh.layout_table(devs, balanced, cross)
    owned = sorted(int(tab[rh.OWN, i]) for i in range(N))
    assert owned == list(range(N))
    for i, d in enumerate(devs):
        sib, p2, p3 = (int(tab[r, i]) for r in (rh.SIB, rh.P2, rh.P3))
        assert devs[sib].coords == d.coords and devs[sib].core_on_chip != d.core_on_chip
        for p in (p2, p3):
            assert devs[p].coords != d.coords
            assert (devs[p].core_on_chip != d.core_on_chip) == cross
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
    if balanced:  # half 0 crosses x first, half 1 y first: per chip, one core each
        for i, d in enumerate(devs):
            dx = devs[int(tab[rh.P2, i])].coords[0] != d.coords[0]
            assert dx == (int(tab[rh.OWN, i]) < N // 2)
            assert dx != (devs[int(tab[rh.P2, int(tab[rh.SIB, i])])].coords[0]
                          != d.coords[0])


@pytest.mark.parametrize("order", ORDERS)
def test_code_table_is_the_table(order):
    """The kernel's compiled-in table reads every entry of `layout_table`."""
    tab = rh.layout_table(_devices(order))
    code = rh._CodeTable(tuple(int(v) for v in tab.ravel()))
    for row in range(tab.shape[0]):
        for i in range(N):
            assert int(code[row, jnp.int32(i)]) == tab[row, i]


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
    for f in (rh._call, rh._call_q, rh._call_mlp, rh._call_linear, rh._call_ag,
              flat._call):
        f.cache_clear()


def _shard(fn, n_in=1):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * n_in,
                                 out_specs=P("x"), check_vma=False))


def _ranks():
    return np.arange(N, dtype=np.int32).reshape(N, 1)


def _run_rh(parts, order, mode, nparts=1, balanced=True, q_group_min_rows=None,
            xchg=False, cross=False):
    tab = rh.layout_table(_devices(order), balanced, cross)
    rows = parts.shape[1]
    f = _shard(lambda x, r: rh.all_reduce(x, r, tab, mode, nparts,
                                          q_group_min_rows=q_group_min_rows,
                                          xchg=xchg), 2)
    out = f(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


def _run_rh_epilogue(parts, order, epi, nparts):
    """r of mode i8's epilogue `epi` over a residual of ones."""
    tab = rh.layout_table(_devices(order))
    rows = parts.shape[1]
    res = jnp.ones((rows, H), jnp.bfloat16)
    w = jnp.ones((H,), jnp.float32)

    def fn(x, r):
        if epi == "norm":
            return rh.all_reduce_add_norm(x, res, w, r, tab, 1e-6, "i8", nparts)[1]
        return rh.all_reduce_add_stats(x, res, r, tab, 1e-6, "i8", nparts)[0]

    out = _shard(fn, 2)(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), _ranks())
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


@pytest.mark.parametrize("xchg", (False, True))
@pytest.mark.parametrize("mode", ("f32", "bf16"))
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(8, 1), (16, 2), (24, 3)])
def test_rh_integer_sums_are_exact(interpret, mode, order, rows, nparts, xchg):
    """Every chunk part lands in its place on every core."""
    hidden = 3072
    d = np.arange(N)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    parts = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
    out = _run_rh(parts, order, mode, nparts, xchg=xchg)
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


@pytest.mark.parametrize("xchg", (False, True))
@pytest.mark.parametrize("mode", ("f32", "bf16"))
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(32, 1), (96, 2)])
def test_rh_bits_follow_the_tree(interpret, mode, order, rows, nparts, xchg):
    """xchg: the third-level exchange sums the same pairs, the same bits."""
    parts = _random_parts(rows, H, seed=rows + 3)
    got = _run_rh(parts, order, mode, nparts, xchg=xchg)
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


@pytest.mark.parametrize("mode", rh.Q_MODES)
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


@pytest.mark.parametrize("mode,rows,xchg", [("f32", 32, False), ("bf16", 96, True),
                                            ("i8", 128, False), ("e4m3", 64, False)])
@pytest.mark.parametrize("order", ORDERS)
def test_rh_cross_partners_same_bits(interpret, mode, rows, xchg, order):
    """`layout_table`'s cross moves each half to the other core on half the
    chips; the tree, and so every output bit, stays."""
    parts = np.array(_random_parts(rows, H, seed=rows + 9))
    qmin = rh.QSCALE_GROUP_ROWS * 4
    want = _run_rh(parts, order, mode, 2, q_group_min_rows=qmin, xchg=xchg)
    got = _run_rh(parts, order, mode, 2, q_group_min_rows=qmin, xchg=xchg, cross=True)
    np.testing.assert_array_equal(got, want)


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


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(64, 1), (128, 2)])
def test_rh_all_gather(interpret, order, rows, nparts):
    """Every rank gets chunk tab[OWN, r] of rank r's input, bitwise."""
    w = 768
    tab = rh.layout_table(_devices(order))
    parts = _random_parts(rows, w, seed=3)
    f = _shard(lambda x, r: rh.all_gather(x, r, tab, nparts), 2)
    out = f(jnp.asarray(parts.reshape(N * rows, w), jnp.bfloat16), _ranks())
    out = np.asarray(out.astype(jnp.float32)).reshape(N, rows, N * w)
    want = np.zeros((rows, N * w), np.float32)
    for r in range(N):
        k = int(tab[rh.OWN, r])
        want[:, k * w:(k + 1) * w] = parts[r]
    for r in range(N):
        np.testing.assert_array_equal(out[r], want)


def _streamed_epilogue_case(rows, seed):
    rng = np.random.default_rng(seed)
    parts = _random_parts(rows, H, seed=seed)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    return rng, jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16), res, w


def _close(got, want, rel):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    assert np.isfinite(got).all()
    assert np.max(np.abs(got - want)) <= rel * np.max(np.abs(want))


@pytest.mark.parametrize("rows,mode", [(16, "f32"), (64, "bf16")])
def test_rh_add_norm_mlp(interpret, rows, mode):
    """r is bitwise the add epilogue's; y matches the SwiGLU-OAI MLP of normed
    (XLA) within the tile summation order and the bf16 roundings."""
    eps, i2 = 1e-6, 3072
    act = (7.0, 1.702, 1.0)
    tab = rh.layout_table(_devices(ORDERS[1]))
    rng, x, res, w = _streamed_epilogue_case(rows, seed=13)
    w_gu = jnp.asarray(rng.standard_normal((H, i2)) / np.sqrt(H), jnp.bfloat16)
    w_dn = jnp.asarray(rng.standard_normal((i2 // 2, H)) / np.sqrt(i2), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def fn(x_, r, res_, w_, gu_w, dn_w):
        y, rr = rh.all_reduce_add_norm_mlp(x_, res_, w_, gu_w, dn_w, r, tab, eps, act,
                                           mode, 2)
        normed, rr_ref = rh.all_reduce_add_norm(x_, res_, w_, r, tab, eps, mode, 2)
        gu = jnp.dot(normed, gu_w, preferred_element_type=jnp.float32)
        gu = gu.astype(jnp.bfloat16).astype(jnp.float32)
        g = jnp.minimum(gu[:, : i2 // 2], act[0])
        u = jnp.clip(gu[:, i2 // 2:], -act[0], act[0])
        a = (g * jax.nn.sigmoid(act[1] * g) * (u + act[2])).astype(jnp.bfloat16)
        ref = jnp.dot(a, dn_w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        return y, rr, ref, rr_ref

    f = jax.jit(jax.shard_map(fn, mesh=mesh,
                              in_specs=(P("x"), P("x"), P(), P(), P(), P()),
                              out_specs=(P("x"),) * 4, check_vma=False))
    y, rr, ref, rr_ref = (np.asarray(a.astype(jnp.float32))
                          for a in f(x, _ranks(), res, w, w_gu, w_dn))
    np.testing.assert_array_equal(rr, rr_ref)
    _close(y, ref, 2.0**-5)


@pytest.mark.parametrize("rows", [64, 160, 224, 256, 320])
def test_mlp_slots_widen_only_where_gate_up_starves(rows):
    """The wide VMEM limit applies only where the base limit fits but leaves
    fewer than MLP_MIN_GU_SLOTS gate_up tiles in flight, and its tiles fit it;
    a shape the base limit does not fit stays unsupported."""
    i2 = 3072
    base = rh._mlp_slots(rows, H, i2, "bf16", True, rh.MLP_VMEM_BYTES)
    slots = rh.mlp_slots(rows, H, i2, "bf16", True)
    if base is None:
        assert slots is None
        return
    g, d = slots
    if base[0] >= rh.MLP_MIN_GU_SLOTS:
        assert (g, d) == base
    else:
        assert g >= rh.MLP_MIN_GU_SLOTS
        need = rh.mlp_vmem_bytes(rows, H, i2, g, d, "bf16", True) + (4 << 20)
        assert need <= rh.MLP_VMEM_WIDE_BYTES


@pytest.mark.parametrize("rows,mode,nparts", [(16, "f32", 2), (96, "bf16", 3)])
def test_rh_fused_xchg_same_bits(interpret, rows, mode, nparts):
    """The MLP and linear kernels give the same bits with the all-reduce's
    third-level exchange as without it."""
    eps, i2, n = 1e-6, 3072, 1280
    act = (7.0, 1.702, 1.0)
    tab = rh.layout_table(_devices(ORDERS[1]))
    rng, x, res, w = _streamed_epilogue_case(rows, seed=19)
    w_gu = jnp.asarray(rng.standard_normal((H, i2)) / np.sqrt(H), jnp.bfloat16)
    w_dn = jnp.asarray(rng.standard_normal((i2 // 2, H)) / np.sqrt(i2), jnp.bfloat16)
    w_lin = jnp.asarray(rng.standard_normal((H, n)) / np.sqrt(H), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def fn(x_, r, res_, w_, gu_w, dn_w, lin_w):
        outs = []
        for xchg in (False, True):
            outs += rh.all_reduce_add_norm_mlp(x_, res_, w_, gu_w, dn_w, r, tab, eps,
                                               act, mode, nparts, xchg=xchg)
            outs += rh.all_reduce_add_norm_linear(x_, res_, w_, lin_w, r, tab, eps,
                                                  mode, nparts, xchg=xchg)
        return tuple(outs)

    f = jax.jit(jax.shard_map(fn, mesh=mesh,
                              in_specs=(P("x"), P("x"), P(), P(), P(), P(), P()),
                              out_specs=(P("x"),) * 8, check_vma=False))
    outs = [np.asarray(a.astype(jnp.float32))
            for a in f(x, _ranks(), res, w, w_gu, w_dn, w_lin)]
    for plain, xchg in zip(outs[:4], outs[4:]):
        np.testing.assert_array_equal(xchg, plain)


def _add_norm_linear_case(rows, mode, n, shuffle_chunks=False):
    """(out, r, out_ref, r_ref) of `all_reduce_add_norm_linear` against the add
    epilogue and an XLA full-K f32 dot of its normed rows. `shuffle_chunks`
    feeds the kernel a weight whose first two LIN_KT-row chunks are swapped."""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    rng, x, res, w = _streamed_epilogue_case(rows, seed=17)
    w_lin = jnp.asarray(rng.standard_normal((H, n)) / np.sqrt(H), jnp.bfloat16)
    w_kernel = w_lin
    if shuffle_chunks:
        k = rh.LIN_KT
        w_kernel = jnp.concatenate([w_lin[k:2 * k], w_lin[:k], w_lin[2 * k:]])
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))

    def fn(x_, r, res_, w_, wk, wl):
        out, rr = rh.all_reduce_add_norm_linear(x_, res_, w_, wk, r, tab, eps, mode, 2)
        normed, rr_ref = rh.all_reduce_add_norm(x_, res_, w_, r, tab, eps, mode, 2)
        ref = jnp.dot(normed, wl, preferred_element_type=jnp.float32)
        return out, rr, ref.astype(jnp.bfloat16), rr_ref

    f = jax.jit(jax.shard_map(fn, mesh=mesh,
                              in_specs=(P("x"), P("x"), P(), P(), P(), P()),
                              out_specs=(P("x"),) * 4, check_vma=False))
    return tuple(np.asarray(a.astype(jnp.float32))
                 for a in f(x, _ranks(), res, w, w_kernel, w_lin))


@pytest.mark.parametrize("rows,mode,n", [(8, "bf16", 1280), (16, "f32", 1280),
                                         (64, "bf16", 256)])
def test_rh_add_norm_linear(interpret, rows, mode, n):
    """r is bitwise the add epilogue's; out matches an XLA full-K f32 dot of the
    epilogue's normed rows within one bf16 rounding."""
    out, rr, ref, rr_ref = _add_norm_linear_case(rows, mode, n)
    np.testing.assert_array_equal(rr, rr_ref)
    ulp = np.maximum(np.abs(ref), 2.0**-100) * 2.0**-7
    assert np.all(np.abs(out - ref) <= ulp)


def test_rh_add_norm_linear_misplaced_chunk_is_caught(interpret):
    """A weight whose row chunks land in the wrong place fails the check above."""
    out, _, ref, _ = _add_norm_linear_case(16, "f32", 256, shuffle_chunks=True)
    ulp = np.maximum(np.abs(ref), 2.0**-100) * 2.0**-7
    assert np.any(np.abs(out - ref) > ulp)


def test_rh_add_norm_linear_gate():
    """Shapes the kernel takes: multiples of 8 rows within its VMEM, a hidden of
    whole LIN_KT chunks, 128-lane outputs."""
    assert rh.linear_fits(8, H, 1280) and rh.linear_fits(320, H, 1280)
    assert not rh.linear_fits(320, H, 1280, "f32")
    assert not rh.linear_fits(512, H, 1280)
    assert not rh.linear_fits(128, H, 1300)
    assert not rh.linear_fits(128, H + 128, 1280)
    tab = rh.layout_table(_devices(ORDERS[1]))
    x = jnp.zeros((128, H), jnp.bfloat16)
    with pytest.raises(ValueError):
        rh.all_reduce_add_norm_linear(x, x, jnp.ones((H,), jnp.float32),
                                      jnp.zeros((H, 1280), jnp.bfloat16),
                                      jnp.zeros((1,), jnp.int32), tab, 1e-6, "i8")


@pytest.mark.parametrize("mode", rh.PAYLOAD_MODES)
@pytest.mark.parametrize("rows,nparts", [(64, 2), (160, 2), (128, 1)])
def test_rh_int8_add_epilogues(interpret, mode, rows, nparts):
    """The payload modes' epilogues (int8 and the e4m3 wire): r is bitwise
    res + the all-reduce in the same mode on every
    core; the inverse RMS within f32 summation order of the XLA formula;
    normed within 1 bf16 ulp of it on the same r."""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    parts = _random_parts(rows, H, seed=rows + 3)
    rng = np.random.default_rng(rows)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    qmin = rh.QSCALE_GROUP_ROWS * 4

    def fn(x, r, res_, w_):
        normed, rr = rh.all_reduce_add_norm(x, res_, w_, r, tab, eps, mode, nparts, qmin)
        rs, inv = rh.all_reduce_add_stats(x, res_, r, tab, eps, mode, nparts, qmin)
        y = rh.all_reduce(x, r, tab, mode, nparts, q_group_min_rows=qmin)
        rn, rr_ref = _add_norm_ref(y, res_, w_, eps)
        rf = rr_ref.astype(jnp.float32)
        inv_ref = lax.rsqrt(jnp.mean(rf * rf, -1) + eps)
        return normed, rr, rs, inv, rn, rr_ref, inv_ref

    f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"), P("x"), P(), P()),
                              out_specs=(P("x"),) * 7, check_vma=False))
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)
    normed, rr, rs, inv, rn, rr_ref, inv_ref = (
        np.asarray(a.astype(jnp.float32)) for a in f(x, _ranks(), res, w))
    np.testing.assert_array_equal(rr, rr_ref)
    np.testing.assert_array_equal(rs, rr_ref)
    np.testing.assert_allclose(inv, inv_ref, rtol=1e-5)
    ulp = np.maximum(np.abs(rn), 2.0**-100) * 2.0**-7
    assert np.all(np.abs(normed - rn) <= ulp)
    # Every core holds the same r (the all-reduce's bits are core-independent).
    per_core = rr.reshape(N, rows, H)
    for i in range(1, N):
        np.testing.assert_array_equal(per_core[i], per_core[0])


def _proj_operands(rows, k_in, seed):
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.standard_normal((N * rows, k_in)), jnp.bfloat16)
    wo = jnp.asarray(rng.standard_normal((N * k_in, H)) * 4, jnp.float8_e4m3fn)
    so = jnp.asarray(2.0 ** rng.integers(-8, -4, (N * H,)), jnp.bfloat16)
    return a, wo, so


def _widen_ref(a, wo, so):
    """models/minimax_m3/kernels/e4m3_dot.py `widen_matmul`'s math, block by block."""
    cols = rh.PROJ_COLS
    out = [(jnp.dot(a, wo[:, c:c + cols].astype(jnp.bfloat16),
                    preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            * so[c:c + cols].reshape(1, cols)) for c in range(0, wo.shape[1], cols)]
    return jnp.concatenate(out, axis=1)


@pytest.mark.parametrize("mode", rh.PAYLOAD_MODES)
@pytest.mark.parametrize("rows,nparts,k_in",
                         [(128, 2, 1024), (192, 1, 256), (160, 2, 1024)])
def test_rh_int8_proj_add_norm_is_unfused_bits(interpret, mode, rows, nparts, k_in):
    """The projection prologue gives the bits of the projection followed by
    the unfused int8 all-reduce + add + norm, on every core (o_proj per rank:
    a different weight and scale on each core)."""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    a, wo, so = _proj_operands(rows, k_in, rows + k_in)
    rng = np.random.default_rng(rows + 1)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    w = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    qmin = rh.QSCALE_GROUP_ROWS * 4
    assert rh.proj_supported(rows, H, k_in, mode, qmin)

    def fn(a_, wo_, so_, r, res_, w_):
        got = rh.all_reduce_proj_add_norm(a_, wo_, so_, res_, w_, r, tab, eps, mode,
                                          nparts, qmin)
        want = rh.all_reduce_add_norm(_widen_ref(a_, wo_, so_), res_, w_, r, tab, eps,
                                      mode, nparts, qmin)
        return (*got, *want)

    f = jax.jit(jax.shard_map(fn, mesh=mesh,
                              in_specs=(P("x"), P("x"), P("x"), P("x"), P(), P()),
                              out_specs=(P("x"),) * 4, check_vma=False))
    n_got, r_got, n_want, r_want = (np.asarray(v.astype(jnp.float32))
                                    for v in f(a, wo, so, _ranks(), res, w))
    np.testing.assert_array_equal(r_got, r_want)
    np.testing.assert_array_equal(n_got, n_want)
    assert np.isfinite(n_got).all() and np.abs(r_got - np.asarray(
        jnp.tile(res, (N, 1)).astype(jnp.float32))).max() > 0
    for i in range(1, N):
        np.testing.assert_array_equal(r_got.reshape(N, rows, H)[i],
                                      r_got.reshape(N, rows, H)[0])


@pytest.mark.parametrize("mode", rh.F8_MODES)
@pytest.mark.parametrize("rows,nparts,k_in", [(64, 2, 384), (160, 2, 256)])
def test_rh_e4m3_proj_add_stats_is_unfused_bits(interpret, mode, rows, nparts, k_in):
    """The o_proj prologue with the stats epilogue: r is the bits of the XLA
    projection (residual_ar's `reference_matmul`) followed by the unfused
    e4m3 all-reduce and the add; the inverse RMS that of the stats epilogue
    without the prologue."""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    a, wo, so = _proj_operands(rows, k_in, rows + k_in + 1)
    rng = np.random.default_rng(rows + 2)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    qmin = rh.QSCALE_GROUP_ROWS * 4
    assert rh.proj_supported(rows, H, k_in, mode, qmin)

    def fn(a_, wo_, so_, r, res_):
        r_got, inv_got = rh.all_reduce_proj_add_stats(a_, wo_, so_, res_, r, tab, eps,
                                                      mode, nparts, qmin)
        x = (jnp.dot(a_, wo_.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
             .astype(jnp.bfloat16) * so_.reshape(1, -1))
        y = rh.all_reduce(x, r, tab, mode, nparts, q_group_min_rows=qmin)
        r_want = (res_.astype(jnp.float32) + y.astype(jnp.float32)).astype(jnp.bfloat16)
        _, inv_want = rh.all_reduce_add_stats(x, res_, r, tab, eps, mode, nparts, qmin)
        return r_got, inv_got, r_want, inv_want

    f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("x"),) * 4 + (P(),),
                              out_specs=(P("x"),) * 4, check_vma=False))
    r_got, inv_got, r_want, inv_want = (np.asarray(v.astype(jnp.float32))
                                        for v in f(a, wo, so, _ranks(), res))
    np.testing.assert_array_equal(r_got, r_want)
    np.testing.assert_array_equal(inv_got, inv_want)
    assert np.abs(r_got - np.asarray(jnp.tile(res, (N, 1)).astype(jnp.float32))).max() > 0


def test_rh_int8_proj_scale_mutation_is_caught(interpret):
    """The bitwise check sees a prologue fed the wrong column scales (every
    block taking the first block's)."""
    rows, k_in = 64, 256
    tab = rh.layout_table(_devices(ORDERS[0]))
    a, wo, so = _proj_operands(rows, k_in, 5)
    res = jnp.zeros((rows, H), jnp.bfloat16)
    w = jnp.ones((H,), jnp.float32)
    f = _shard(lambda a_, wo_, so_, r: rh.all_reduce_proj_add_norm(
        a_, wo_, so_, res, w, r, tab, 1e-6, "i8", 2)[1], 4)
    good = np.asarray(f(a, wo, so, _ranks()).astype(jnp.float32))
    first = so.reshape(N, H)[:, :rh.PROJ_COLS]
    bad_so = jnp.tile(first, (1, H // rh.PROJ_COLS)).reshape(-1)
    bad = np.asarray(f(a, wo, bad_so, _ranks()).astype(jnp.float32))
    assert not np.array_equal(good, bad)


@pytest.mark.parametrize("mode", rh.Q_MODES)
@pytest.mark.parametrize("rows,nparts,n_out",
                         [(128, 2, 1536), (160, 2, 256), (192, 1, 512)])
def test_rh_int8_add_norm_proj(interpret, mode, rows, nparts, n_out):
    """The stats epilogue's projection: r bitwise as all_reduce_add_stats; q
    within f32 summation order of its own formula (bf16(r * g) projected,
    times the inverse RMS), and as close to the exact (f32) projection of
    the normalized rows as the separate normalize-then-project
    (`widen_norm_matmul`'s math) is. (The cores' inverse RMS differ in their
    last bits, as all_reduce_add_stats' do: each sums its own half first.)"""
    eps = 1e-6
    tab = rh.layout_table(_devices(ORDERS[1]))
    parts = _random_parts(rows, H, seed=rows + 11)
    rng = np.random.default_rng(rows + 2)
    res = jnp.asarray(4 * rng.standard_normal((rows, H)), jnp.bfloat16)
    g = jnp.asarray(1 + 0.1 * rng.standard_normal((H,)), jnp.float32)
    wq = jnp.asarray(rng.standard_normal((H, n_out)) * 4, jnp.float8_e4m3fn)
    sq = jnp.asarray(2.0 ** rng.integers(-9, -6, (n_out,)), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    qmin = rh.QSCALE_GROUP_ROWS * 4
    assert rh.stats_proj_supported(rows, H, n_out, mode, qmin)

    def fn(x, r, res_, g_, wq_, sq_):
        q, rr = rh.all_reduce_add_norm_proj(x, res_, g_, wq_, sq_, r, tab, eps, mode,
                                            nparts, qmin)
        rs, inv = rh.all_reduce_add_stats(x, res_, r, tab, eps, mode, nparts, qmin)
        w16 = wq_.astype(jnp.bfloat16)
        xg = (rs.astype(jnp.float32) * g_).astype(jnp.bfloat16)
        own = (jnp.dot(xg, w16, preferred_element_type=jnp.float32)
               * inv[:, None]).astype(jnp.bfloat16) * sq_
        xn = (rs.astype(jnp.float32) * inv[:, None] * g_).astype(jnp.bfloat16)
        sep = jnp.dot(xn, w16, preferred_element_type=jnp.float32).astype(
            jnp.bfloat16) * sq_
        xf = rs.astype(jnp.float32) * inv[:, None] * g_
        exact = jnp.dot(xf, wq_.astype(jnp.float32), precision="highest") * sq_.astype(
            jnp.float32)
        return q, rr, rs, own, sep, exact

    specs = (P("x"), P("x"), P(), P(), P(), P())
    f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=specs, out_specs=(P("x"),) * 6,
                              check_vma=False))
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)
    q, rr, rs, own, sep, exact = (np.asarray(a.astype(jnp.float32))
                                  for a in f(x, _ranks(), res, g, wq, sq))
    np.testing.assert_array_equal(rr, rs)
    np.testing.assert_allclose(q, own, rtol=2.0**-6, atol=np.abs(own).max() * 2.0**-12)
    err_q = np.linalg.norm(q - exact) / np.linalg.norm(exact)
    err_sep = np.linalg.norm(sep - exact) / np.linalg.norm(exact)
    assert err_q <= 1.25 * err_sep, (err_q, err_sep)


def test_rh_int8_add_stats_refuses_other_rows():
    tab = rh.layout_table(_devices(ORDERS[0]))
    x = jnp.zeros((96, H), jnp.bfloat16)
    with pytest.raises(ValueError):
        rh.all_reduce_add_stats(x, x, jnp.zeros((1,), jnp.int32), tab, 1e-6, "i8", 2)


@pytest.mark.parametrize("kind,rows", [("flat", 96), ("f32", 16), ("bf16", 16), ("i8", 64),
                                       ("i8rs", 64), ("i8_norm", 64), ("i8_stats", 64),
                                       ("i8_proj", 64), ("i8_stats_proj", 64)])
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
        if kind == "flat":
            out = _run_flat(parts, 0)
        elif kind == "i8_stats_proj":
            tab = rh.layout_table(_devices(ORDERS[1]))
            res = jnp.ones((rows, H), jnp.bfloat16)
            g = jnp.ones((H,), jnp.float32)
            wq = jnp.ones((H, 256), jnp.float8_e4m3fn)
            sq = jnp.ones((256,), jnp.bfloat16)
            fn = _shard(lambda x, r: rh.all_reduce_add_norm_proj(
                x, res, g, wq, sq, r, tab, 1e-6, "i8", 2)[0], 2)
            out = np.asarray(fn(jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16),
                                _ranks()).astype(jnp.float32))
        elif kind == "i8_proj":
            tab = rh.layout_table(_devices(ORDERS[1]))
            a, wo, so = _proj_operands(rows, 256, 3)
            res = jnp.ones((rows, H), jnp.bfloat16)
            w = jnp.ones((H,), jnp.float32)
            fn = _shard(lambda a_, wo_, so_, r: rh.all_reduce_proj_add_norm(
                a_, wo_, so_, res, w, r, tab, 1e-6, "i8", 2)[1], 4)
            out = np.asarray(fn(a, wo, so, _ranks()).astype(jnp.float32))
        elif kind.startswith("i8_"):
            out = _run_rh_epilogue(parts, ORDERS[1], kind[3:], 2)
        else:
            out = _run_rh(parts, ORDERS[1], kind, 2)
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
        (64, 589824, 64, "rh"),  # above the hier kernel's byte cap
        (64, 4194304, 64, "hier"),  # hier before rh in both ranges
        (72, 4194304, 64, "rh"),  # above HIER_ROWS
        (312, 589824, 64, "rh"),
        (320, 589824, 64, "qar"),  # qar first
        (100, 589824, 64, "psum"),  # rows not a multiple of 8
        (100, 4194304, 64, "pallas"),
    ],
)
def test_size_routing(monkeypatch, rows, max_bytes, rh_min, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0, e=False: calls.append("pallas") or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append("hier") or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        calls.append("rh") or x)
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
        (320, "bf16", 512, "rh"),  # bf16 extends up to 512 rows
        (336, "bf16", 384, "rh"),
        (384, "bf16", 512, "rh"),
        (448, "bf16", 512, "rh"),
        (512, "bf16", 512, "rh"),
        (576, "bf16", 1024, "qar"),  # above the bf16 cap
        (384, "bf16", 320, "qar"),  # above RH_MAX_ROWS
        (320, "i8", 512, "rh"),  # ahead of qar
        (384, "i8", 512, "rh"),
        (448, "i8rs", 512, "rh"),
        (512, "i8", 512, "rh"),
        (576, "i8", 512, "qar"),  # above RH_MAX_ROWS
        (336, "i8", 512, "qar"),  # not a multiple of 32 above the byte cap
        (352, "i8", 512, "rh"),  # 32-row scale groups, ahead of qar
        (480, "i8", 512, "rh"),
        (312, "i8", 512, "rh"),  # under the byte cap: as before
        (256, "i8", 512, "rh"),
    ],
)
def test_rh_max_rows_routing(monkeypatch, rows, mode, rh_max, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        calls.append("rh") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    devs = _devices(range(N))
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     rh_tab=rh.layout_table(devs), rh_min_rows=64, rh_mode=mode,
                     rh_max_rows=rh_max)
    body(np.zeros((rows, H), np.float32), None)
    assert calls == [want]


def test_rh_transport(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", raising=False)
    assert par.rh_transport(64, H, 2) == (False, 2)
    assert par.rh_transport(96, H, 2) == (True, 3)
    assert par.rh_transport(192, H, 2) == (True, 3)
    assert par.rh_transport(208, H, 2) == (True, 3)
    assert par.rh_transport(224, H, 2) == (True, 2)
    assert par.rh_transport(512, H, 2) == (True, 2)
    assert par.rh_transport(128, 4096, 2) == (False, 2)  # no plan for that size
    plan = "64-128:xchg:1, 160-160:rh:3"
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", plan)
    assert par.rh_transport(64, H, 2) == (True, 1)
    assert par.rh_transport(160, H, 2) == (False, 3)
    assert par.rh_transport(192, H, 2) == (False, 2)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_PLAN", "none")
    assert par.rh_transport(128, H, 2) == (False, 2)
    for bad in ("64:xchg:2", "64-32:xchg:2", "64-64:i8:2", "64-64:xchg:0"):
        with pytest.raises(ValueError):
            par.parse_rh_plan(bad)


def test_rh_extended_vmem_fallback():
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    assert par.rh_extended(512, H, N, 64, 512, "i8")
    assert par.rh_extended(480, H, N, 64, 512, "i8")
    # VMEM above the scoped budget: falls back (qar / psum route).
    assert not par.rh_extended(1024, H, N, 64, 1024, "i8")
    assert par.rh_extended(384, H, N, 64, 512, "bf16")
    assert par.rh_extended(512, H, N, 64, 512, "bf16")  # the 512-row cap
    assert not par.rh_extended(576, H, N, 64, 1024, "bf16")
    assert not par.rh_extended(320, H, N, 64, 512, "f32")


@pytest.mark.parametrize("mode", ["bf16", "f32"])
@pytest.mark.parametrize("rows", [128, 512])
def test_rh_xchg_bits(interpret, rows, mode):
    """The third-level exchange (xchg, cmp7548f47b comparison run): the same
    bits as the default stage order on every core."""
    parts = _random_parts(rows, H, seed=rows + 7)
    got = _run_rh(parts, ORDERS[1], mode, 2, xchg=True)
    want = _tree_ref(parts, ORDERS[1], mode)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


def test_rh_xchg_vmem_and_gate():
    """xchg adds one [m, w] stage-3 slot; the per-bucket plan picks it."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    w = H // N
    assert rh.vmem_bytes(512, H, "bf16", False, True) - rh.vmem_bytes(
        512, H, "bf16", False) == 512 * w * 2
    assert rh.vmem_bytes(64, H, "f32", False, True) - rh.vmem_bytes(
        64, H, "f32", False) == 64 * w * 4
    assert par.rh_transport(64, H, 2) == (False, 2)
    assert par.rh_transport(128, H, 2) == (True, 3)
    assert par.rh_transport(512, H, 2) == (True, 2)
    # 512 bf16 rows still fit the extended VMEM budget with xchg.
    assert par.rh_ar.vmem_bytes(512, H, "bf16", False, True) + (4 << 20) <= (
        par.RH_EXT_VMEM_BYTES)


@pytest.mark.parametrize("rows", [64, 128, 256, 512])
def test_rh_xchg_routing(monkeypatch, rows):
    """The op body passes xchg=True only for the buckets `rh_transport` plans
    the third-level exchange for, and otherwise keeps the call without it."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    seen = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        seen.append(kw.get("xchg")) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: seen.append("psum") or x)
    devs = _devices(range(N))
    body = par._body(N, 589824, "x", rh_tab=rh.layout_table(devs), rh_min_rows=64,
                     rh_mode="bf16", rh_max_rows=512)
    body(np.zeros((rows, H), np.float32), None)
    xchg, _ = par.rh_transport(rows, H, 2, "bf16")
    assert seen == [True if xchg else None]


@pytest.mark.parametrize("rows", [320, 384, 448, 512])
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


@pytest.mark.parametrize("rows", [96, 288])
def test_rh_int8_group_rows_bits(interpret, rows):
    """Multiples of 32 rows that are not of 64 (one scale row per 32 rows):
    host-model bits on every core."""
    parts = np.array(_random_parts(rows, H, seed=rows + 3))
    parts[:, :32, :128] *= 32.0  # a scale group of very different scale
    got = _run_rh(parts, ORDERS[1], "i8", 2, q_group_min_rows=rows)
    want = _q_tree_ref(parts, ORDERS[1], "i8")
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)
    rel = np.linalg.norm(got[0] - parts.sum(0)) / np.linalg.norm(parts.sum(0))
    assert rel < 0.012, rel


@pytest.mark.parametrize("rows,want", [(96, False), (128, True), (288, True),
                                       (352, True), (480, True), (336, False),
                                       (320, True)])
def test_rh_int8_group_rows_gate(rows, want):
    """The dispatcher's int8 range: multiples of 64, and of 32 from
    RH_Q_GROUP_MIN_ROWS (96 keeps mode bf16)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    assert rh.q_supported(rows, par.RH_Q_GROUP_MIN_ROWS) == want
    assert rh.q_supported(rows) == (rows % 64 == 0)
    assert rh.qscale_rows(rows) == (rh.QSCALE_ROWS if rows % 64 == 0 else rows // 32)


def test_rh_barrier_weights_identify_the_partner():
    """Each staged wait of `_rh_stages` passes only once its own partner signalled: no
    subset of the lighter partners' signals reaches a heavier partner's weight. (The
    waits' placement is guarded by test_no_races.)"""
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


def test_rh_bf16_rows_knob(monkeypatch):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS: bf16 RH takes the buckets up to
    the knob (448-512-row verify all-reduces) instead of psum / qar, within
    the VMEM bound; off by default; the int8 modes keep the env max rows."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", raising=False)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS == 0
    assert par._rh_max_rows("bf16") == 384 and par._rh_bf16_cap() == 512
    assert not par.rh_extended(512, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "515")  # 8-row tiles
    assert par._rh_max_rows("bf16") == 512 and par._rh_bf16_cap() == 512
    for rows in (448, 480, 512):
        assert par.rh_extended(rows, H, N, 64, par._rh_max_rows("bf16"), "bf16")
        assert par.rh_applies(rows, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    assert not par.rh_extended(520, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    assert par._rh_max_rows("i8") == 384
    assert not par.rh_extended(512, H, N, 64, par._rh_max_rows("i8"), "i8")
    assert par._rh_max_rows("f32") == 384
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "2048")  # VMEM bound
    assert not par.rh_extended(2048, H, N, 64, par._rh_max_rows("bf16"), "bf16")


@pytest.mark.parametrize("knob,rows,want", [(0, 448, "qar"), (0, 512, "qar"),
                                            (512, 448, "rh"), (512, 512, "rh"),
                                            (512, 576, "qar")])
def test_rh_bf16_rows_knob_routing(monkeypatch, knob, rows, want):
    """The op body routes the 448-512-row bf16 buckets to RH with the knob."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", str(knob))
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        calls.append("rh") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    body = par._body(N, 589824, "x", direct_rows=16, qar_min_rows=320, qar_tab=object(),
                     rh_tab=rh.layout_table(_devices(range(N))), rh_min_rows=64,
                     rh_mode="bf16", rh_max_rows=par._rh_max_rows("bf16"))
    body(np.zeros((rows, H), np.float32), None)
    assert calls == [want]


def _pallas_eqn(call, rows, tab_operand=True):
    tab = [jax.ShapeDtypeStruct((rh._TAB_ROWS, N), jnp.int32)] if tab_operand else []
    jaxpr = jax.make_jaxpr(call)(
        jax.ShapeDtypeStruct((1,), jnp.int32),
        *tab,
        jax.ShapeDtypeStruct((rows, H), jnp.bfloat16),
    )
    (eqn,) = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "pallas_call"]
    return eqn


@pytest.mark.parametrize("kind", ["bf16", "i8"])
def test_rh_estimate_changes_only_the_cost(kind):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE: the kernel call states the
    bf16 all-reduce's cost and is otherwise the same call (same bits)."""
    rows = 128

    def call(est):
        if kind == "bf16":
            return rh._call(rows, H, "bf16", 2, False, 0.0, est)
        table = rh._flat(rh.layout_table(_devices(ORDERS[0])))
        return rh._call_q(rows, H, 2, True, estimate=est, table=table)

    tab = kind == "bf16"
    plain, est = _pallas_eqn(call(False), rows, tab), _pallas_eqn(call(True), rows, tab)
    assert plain.params["cost_estimate"] is None
    assert est.params["cost_estimate"].flops == flat.cost_estimate(rows * H * 2).flops
    for k in plain.params:
        if k != "cost_estimate":
            assert str(plain.params[k]) == str(est.params[k]), k


@pytest.mark.parametrize("knob", [False, True])
def test_rh_estimate_knob_routes_to_rh_kernel(monkeypatch, knob):
    """The knob reaches the target op body's RH call (not the flat one)."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE", "1" if knob else "0")
    seen = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        seen.append(("rh", e)) or x)
    monkeypatch.setattr(par.kernel, "all_reduce",
                        lambda x, r, n, d=0, e=False: seen.append(("flat", e)) or x)
    tab = rh.layout_table(_devices(range(N)))
    assert par._rh_estimate(tab) == knob and not par._rh_estimate(None)
    body = par._body(N, 589824, "x", direct_rows=16, rh_tab=tab, rh_min_rows=64,
                     rh_mode="bf16", rh_estimate=par._rh_estimate(tab))
    body(np.zeros((128, H), np.float32), None)
    body(np.zeros((32, H), np.float32), None)
    assert seen == [("rh", knob), ("flat", False)]


def test_rh_estimate_default_off(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE", raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_COST_ESTIMATE is False
    assert not par._rh_estimate(rh.layout_table(_devices(range(N))))


@functools.partial(jax.jit, static_argnums=2)
def _w_add(keep, sent, wire):
    """`_q_add` with the payload `wire`."""
    return keep + rh.dequantize(*rh.quantize(sent, wire))


def _w_round(a, wire):
    q, sc = rh.quantize(jnp.asarray(a, jnp.float32), wire)
    return np.asarray(rh.dequantize(q, sc))


def _f8_tree_ref(parts, order, mode):
    """Modes e4m3 / e4m3rs on the host: `_q_tree_ref` with the fp8 payload."""
    tab = rh.layout_table(_devices(order))
    w = parts.shape[2] // N
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)

        def s1(j):
            return parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]

        def s2(j):
            return np.asarray(_w_add(s1(j), s1(int(tab[rh.P2, j])), "e4m3"))

        total = np.asarray(_w_add(s2(i), s2(int(tab[rh.P3, i])), "e4m3"))
        out[:, sl] = _bf16(_w_round(total, "e4m3") if mode == "e4m3" else total)
    return out


def test_e4m3_quantize_is_fp8():
    """The e4m3 payload is float8_e4m3fn with scale absmax / 448 (not int8)."""
    v = jnp.asarray(np.random.default_rng(0).standard_normal((64, 128)), jnp.float32)
    q, s = rh.quantize(v, "e4m3")
    assert q.dtype == jnp.float8_e4m3fn and s.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(q.astype(jnp.float32)))) == 448.0
    rel = float(jnp.linalg.norm(rh.dequantize(q, s) - v) / jnp.linalg.norm(v))
    assert 0.005 < rel < 0.04, rel
    qi, _ = rh.quantize(v)
    assert qi.dtype == jnp.int8


@pytest.mark.parametrize("mode", rh.F8_MODES)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,nparts", [(64, 1), (128, 2)])
def test_rh_e4m3_bits_follow_the_tree(interpret, mode, order, rows, nparts):
    """Every core returns the host model's bits (so all 8 agree)."""
    parts = np.array(_random_parts(rows, H, seed=rows + 9))
    parts[:, : rows // 2, :128] *= 32.0
    got = _run_rh(parts, order, mode, nparts)
    want = _f8_tree_ref(parts, order, mode)
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("rows", [288, 512])
def test_rh_e4m3_group_and_large_rows_bits(interpret, rows):
    """32-row scale groups (288) and the top verify bucket (512)."""
    parts = np.array(_random_parts(rows, H, seed=rows + 11))
    parts[:, :32, :128] *= 32.0
    got = _run_rh(parts, ORDERS[1], "e4m3", 2, q_group_min_rows=128)
    want = _f8_tree_ref(parts, ORDERS[1], "e4m3")
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@pytest.mark.parametrize("rows", [64, 256])
def test_rh_e4m3_precision(interpret, rows):
    """Within the arming bound (0.05); e4m3rs below e4m3; bf16 below both."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    parts = _random_parts(rows, H, seed=rows + 23)
    exact = parts.astype(np.float64).sum(0)
    rels = {}
    for mode in ("e4m3", "e4m3rs", "bf16"):
        got = _run_rh(parts, ORDERS[1], mode, 2)
        assert np.isfinite(got).all()
        rels[mode] = np.linalg.norm(got[0] - exact) / np.linalg.norm(exact)
    assert rels["e4m3"] < par.rh_selftest_bound("e4m3") and rels["e4m3rs"] < rels["e4m3"], rels
    assert rels["bf16"] < rels["e4m3rs"], rels


def test_rh_e4m3_zero_and_other_rows(interpret):
    zeros = np.zeros((N, 64, H), np.float32)
    assert not _run_rh(zeros, ORDERS[0], "e4m3", 2).any()
    parts = _random_parts(96, H, seed=5)
    np.testing.assert_array_equal(_run_rh(parts, ORDERS[1], "e4m3", 2),
                                  _run_rh(parts, ORDERS[1], "bf16", 2))


def test_rh_e4m3_epilogue_gates():
    """The e4m3 wire takes the epilogue kernels (`_call_q` builds them); other
    wires and rows the mode does not tile are refused; the int8-only callers
    (models/minimax_m3/ar_norm.py, gated on Q_MODES) still exclude it."""
    rh._call_q(64, H, 1, True, "norm", 1e-6, wire="e4m3")
    rh._call_q(64, H, 1, False, "stats", 1e-6, k_in=384, wire="e4m3")
    with pytest.raises(ValueError):
        rh._call_q(64, H, 1, True, wire="i4")
    with pytest.raises(ValueError):
        rh._call_q(64, H, 1, True, "stats", 1e-6, q_cols=256, k_in=384, wire="e4m3")
    x = jnp.zeros((96, H), jnp.bfloat16)
    with pytest.raises(ValueError):
        rh.all_reduce_add_stats(x, x, jnp.zeros((1,), jnp.int32),
                                rh.layout_table(_devices(range(N))), 1e-6, "e4m3", 2)
    assert rh.proj_supported(64, H, 384, "e4m3") and not rh.proj_supported(64, H, 384, "bf16")
    assert "e4m3" not in rh.Q_MODES and set(rh.F8_MODES) <= set(rh.PAYLOAD_MODES)


def test_rh_wire_knob(monkeypatch):
    """TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE: off by default; only replaces mode
    bf16 (RH_MODE stays the compliance value); no int8 choice; the draft and
    the epilogue routing stay bf16 / unfused; the wire takes bf16's row
    range on rows it does not tile and the bf16 rows knob above 384."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", raising=False)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE == "bf16"
    assert par.target_rh_mode() == "bf16"
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3")
    assert par.target_rh_mode() == "e4m3"
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_MODE == "bf16"
    assert par.draft_rh_mode(par.target_rh_mode()) == "bf16"
    for mode in ("f32", "i8"):  # only mode bf16 is replaced
        monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", mode)
        assert par.target_rh_mode() == mode
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    for bad in ("i8", "int8", "i8rs"):
        monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", bad)
        with pytest.raises(ValueError):
            par.envs.TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE  # noqa: B018
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_WIRE", "e4m3")
    tab = rh.layout_table(_devices(range(N)))
    assert par.target_ar_quantized((None, 0, 0, 0, 0, None, tab), "e4m3")
    assert not par.target_ar_quantized((None, 0, 0, 0, 0, None, tab), "bf16")
    assert par.rh_selftest_bound("e4m3") == 0.05 and par.rh_selftest_bound("bf16") == 0.01
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", raising=False)
    assert par._rh_max_rows("e4m3") == 384
    assert not par.rh_extended(448, H, N, 64, par._rh_max_rows("e4m3"), "e4m3")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    assert par._rh_max_rows("e4m3") == 512
    for rows in (384, 448, 480, 512):  # 480: 32-row scale groups
        assert par.rh_extended(rows, H, N, 64, 512, "e4m3"), rows
    assert par.rh_extended(392, H, N, 64, 512, "e4m3")  # bf16 rows, bf16 range
    assert not par.rh_extended(576, H, N, 64, 512, "e4m3")


@pytest.mark.parametrize("rows,want", [(96, "rh"), (448, "rh"), (512, "rh"), (576, "psum")])
def test_rh_wire_routing(monkeypatch, rows, want):
    """The target op body sends the e4m3 mode to the RH kernel over 1-512 rows."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_BF16_ROWS", "512")
    calls = []
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1, e=False, g=None, **kw:
                        calls.append(("rh", m)) or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append(("psum", None)) or x)
    body = par._body(N, 589824, "x", direct_rows=16,
                     rh_tab=rh.layout_table(_devices(range(N))), rh_min_rows=64,
                     rh_mode="e4m3", rh_max_rows=par._rh_max_rows("e4m3"))
    body(np.zeros((rows, H), np.float32), None)
    assert calls == [(want, "e4m3" if want == "rh" else None)]


def test_extend_rh_bf16_rows(monkeypatch):
    """model_plan tp_ar_rh_bf16_rows: bf16 RH takes the buckets up to the
    opt-in (448-512-row verify ARs) instead of psum, within the VMEM bound;
    off by default; the env max rows and the 384 cap stay as before."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setattr(par, "_RH_BF16_ROWS", 0)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    assert not par.rh_extended(512, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    assert par._rh_max_rows("bf16") == 384
    par.extend_rh_bf16_rows(515)  # rounded down to whole 8-row tiles
    assert par._RH_BF16_ROWS == 512
    assert par._rh_max_rows("bf16") == 512
    for rows in (448, 480, 512):
        assert par.rh_extended(rows, H, N, 64, par._rh_max_rows("bf16"), "bf16")
        assert par.rh_applies(rows, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    assert not par.rh_extended(520, H, N, 64, par._rh_max_rows("bf16"), "bf16")
    # The int8 modes keep the env max rows; the VMEM bound still applies.
    assert par._rh_max_rows("i8") == 384
    assert not par.rh_extended(512, H, N, 64, par._rh_max_rows("i8"), "i8")
    par.extend_rh_bf16_rows(2048)
    assert not par.rh_extended(2048, H, N, 64, par._rh_max_rows("bf16"), "bf16")


def test_set_rh_wire(monkeypatch):
    """model_plan tp_ar_rh_wire: replaces the recipe's mode bf16 on the
    target op only; off by default; other env modes are left alone; the fp8
    modes take the bf16 opt-in's row range (512) on multiples of 64 and
    bf16's on the rest."""
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.setattr(par, "_RH_WIRE", "bf16")
    monkeypatch.setattr(par, "_RH_BF16_ROWS", 0)
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MAX_ROWS", "384")
    assert par.target_rh_mode() == "bf16"
    with pytest.raises(ValueError):
        par.set_rh_wire("i8")  # integer wire is not a model option
    par.set_rh_wire("e4m3")
    assert par.target_rh_mode() == "e4m3"
    assert par.draft_rh_mode(par.target_rh_mode()) == "bf16"
    assert par.target_ar_quantized((None, 0, 0, 0, 0, None, object()), "e4m3")
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "f32")
    assert par.target_rh_mode() == "f32"
    monkeypatch.setenv("TPU_TP_PALLAS_ALL_REDUCE_RH_MODE", "bf16")
    assert par._rh_max_rows("e4m3") == 384
    par.extend_rh_bf16_rows(512)
    assert par._rh_max_rows("e4m3") == 512 and par._rh_max_rows("i8") == 384
    mx = par._rh_max_rows("e4m3")
    for rows in (384, 448, 512):
        assert par.rh_extended(rows, H, N, 64, mx, "e4m3")
    assert par.rh_extended(480, H, N, 64, mx, "e4m3")  # bf16 rows, bf16 opt-in
    assert not par.rh_extended(576, H, N, 64, mx, "e4m3")
    assert par.rh_selftest_bound("e4m3") == 0.05 and par.rh_selftest_bound("i8") == 0.03
    assert par.rh_selftest_bound("bf16") == 0.01
    par.set_rh_wire("bf16")
    assert par.target_rh_mode() == "bf16"


def test_rh_e4m3_ici_bytes():
    """The fp8 legs move about half the bf16 bytes: <= 0.57x at 256 rows,
    <= 0.54x at 512 (the same as int8; scales are 8 f32 rows per chunk)."""
    w = H // N
    for rows, bound in ((256, 0.57), (512, 0.54)):
        fp8 = rows * w * jnp.dtype(rh.FP8).itemsize + rh.QSCALE_ROWS * w * 4
        assert fp8 / (rows * w * 2) <= bound
