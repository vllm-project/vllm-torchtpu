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
"""TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS: the two-level small all-reduce
(interpret mode over 8 CPU devices), its layout table and its dispatch."""

import dataclasses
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
from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier  # noqa: E402

N = 8


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def _devices(order):
    """Mesh entries for mesh order `order` of physical ids 2 * chip + core,
    chips x-major over the 2x2 grid."""
    return [_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order]


ORDERS = [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)]


@pytest.mark.parametrize("order", ORDERS)
def test_layout_table(order):
    devs = _devices(order)
    tab = hier.layout_table(devs)
    for i, d in enumerate(devs):
        s = devs[tab[hier.SIB, i]]
        assert s.coords == d.coords and s.core_on_chip != d.core_on_chip
        assert tab[hier.CORE, i] == d.core_on_chip
        assert tab[hier.AT + tab[hier.POS, i], i] == i
        peers = [devs[tab[hier.AT + q, i]] for q in range(4)]
        assert len({p.coords for p in peers}) == 4
        assert all(p.core_on_chip == d.core_on_chip for p in peers)
    with pytest.raises(ValueError):
        hier.layout_table(devs[:4])


@pytest.fixture
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    for m in (hier, flat):
        monkeypatch.setattr(
            m.pl,
            "pallas_call",
            functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()),
        )
    hier._call.cache_clear()
    hier._call_q.cache_clear()
    flat._call.cache_clear()
    yield
    hier._call.cache_clear()
    hier._call_q.cache_clear()
    flat._call.cache_clear()


def _run(parts, order, direct_rows, mode="ag"):
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    tab = hier.layout_table(_devices(order))
    ranks = np.arange(N, dtype=np.int32).reshape(N, 1)
    rows = parts.shape[1]
    if mode == "flat":
        fn = lambda x, r: flat.all_reduce(x, r, N, direct_rows)  # noqa: E731
    else:
        fn = lambda x, r: hier.all_reduce(x, r, tab, direct_rows, mode)  # noqa: E731
    f = jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=(P("x"), P("x")),
        out_specs=P("x"),
        check_vma=False,
    )
    x = jnp.asarray(parts.reshape(N * rows, -1), jnp.bfloat16)
    out = jax.jit(f)(x, ranks)
    return np.asarray(out.astype(jnp.float32)).reshape(N, rows, -1)


# full_i8 rounds its int8 payload: not exact on integers (test_full_i8_bits).
@pytest.mark.parametrize("mode", [m for m in hier.MODES if m != "full_i8"])
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,direct_rows", [(32, 0), (32, 8), (8, 8), (24, 0)])
def test_integer_sums_are_exact(interpret, mode, order, rows, direct_rows):
    """Integer partials sum exactly in any order: every chunk must land in
    its place on every core."""
    hidden = 2048
    d = np.arange(N)[:, None, None]
    r = np.arange(rows)[None, :, None]
    c = np.arange(hidden)[None, None, :] // 128
    parts = (((d + 1) * 3 + r * 5 + c * 7) % 11 - 5).astype(np.float32)
    out = _run(parts, order, direct_rows, mode)
    for i in range(N):
        np.testing.assert_array_equal(out[i], parts.sum(0))


def _random_parts(rows, hidden, seed=7):
    rng = np.random.default_rng(seed)
    return np.asarray(
        jnp.asarray(rng.standard_normal((N, rows, hidden)), jnp.bfloat16).astype(jnp.float32)
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,direct_rows", [(32, 8), (24, 0)])
def test_ag_mode_is_bitwise_flat(interpret, order, rows, direct_rows):
    """Mode "ag" keeps the flat reduce-scatter: the same bits as
    tp_all_reduce, with chunks owned by mesh index in any mesh order."""
    parts = _random_parts(rows, 2048, seed=rows)
    got = _run(parts, order, direct_rows, "ag")
    want = _run(parts, order, direct_rows, "flat")
    np.testing.assert_array_equal(got, want)


def test_full_mode_agrees_and_rounds_like_a_tree(interpret):
    """Mode "full": all cores get the same bits, and the error against the
    exact sum is of bf16-rounding size (two roundings)."""
    rows, hidden = 32, 2048
    parts = _random_parts(rows, hidden)
    out = _run(parts, ORDERS[1], 8, "full")
    for i in range(1, N):
        np.testing.assert_array_equal(out[i], out[0])
    exact = parts.astype(np.float64).sum(0)
    rel = np.linalg.norm(out[0] - exact) / np.linalg.norm(exact)
    one_rounding = np.asarray(jnp.asarray(exact, jnp.bfloat16).astype(jnp.float32))
    rel1 = np.linalg.norm(one_rounding - exact) / np.linalg.norm(exact)
    assert rel < 2.5 * rel1, (rel, rel1)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows,direct_rows", [(48, 0), (32, 8)])
def test_full_mode_bits(interpret, order, rows, direct_rows):
    """Mode "full" bit for bit: each chip's pair sum rounded to bf16, then the
    4 pair sums added in chip order in f32 and rounded once."""
    parts = _random_parts(rows, 2048, seed=rows + 1)
    got = _run(parts, order, direct_rows, "full")
    devs = _devices(order)
    chips = sorted({d.coords for d in devs})
    acc = np.zeros(parts.shape[1:], np.float32)
    for chip in chips:
        a, b = (i for i, d in enumerate(devs) if d.coords == chip)
        pair = jnp.asarray(parts[a] + parts[b], jnp.bfloat16).astype(jnp.float32)
        acc = acc + np.asarray(pair)
    want = np.asarray(jnp.asarray(acc, jnp.bfloat16).astype(jnp.float32))
    for i in range(N):
        np.testing.assert_array_equal(got[i], want)


@functools.partial(jax.jit, static_argnums=2)
def _q_add(keep, sent, s):
    """keep + the receiver's dequantized copy of `sent`, as one XLA program
    (the kernel's add of a dequantized partial, so XLA contracts it alike)."""
    return keep + hier.dequantize(*hier.quantize(sent, s))


def _full_i8_model(parts, order):
    """Mode full_i8 on the host: chunk k = core * 4 + pos is reduced by that
    core; its own chip's pair sum (f32) plus the other chips' pair sums, each
    int8-quantized by its sender, added in _PEERS order (f32); the total is
    quantized once and every core gets its dequantized bf16 bits."""
    devs = _devices(order)
    tab = hier.layout_table(devs)
    rows, hidden = parts.shape[1:]
    w = hidden // N
    s = hier.q_scale_rows(rows)
    out = np.zeros((rows, hidden), np.float32)
    for i in range(N):
        pos, core = tab[hier.POS, i], tab[hier.CORE, i]
        k = core * 4 + pos
        cols = slice(k * w, (k + 1) * w)

        def pair(p, i=i, cols=cols):
            a = tab[hier.AT + p, i]
            b = tab[hier.SIB, a]
            return jnp.asarray(parts[a, :, cols]) + jnp.asarray(parts[b, :, cols])

        acc = pair(pos)
        for mask in hier._PEERS:
            acc = _q_add(acc, pair(pos ^ mask), s)
        tot = hier.dequantize(*hier.quantize(acc, s)).astype(jnp.bfloat16)
        out[:, cols] = np.asarray(tot.astype(jnp.float32))
    return out


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows", [32, 64, 96])
def test_full_i8_bits(interpret, order, rows):
    """Every core returns the same bits, the host model's (floor(v / s + 1/2):
    a rare rounding tie may land on the other side)."""
    parts = _random_parts(rows, 2048, seed=rows + 3)
    got = _run(parts, order, 0, "full_i8")
    want = _full_i8_model(parts, order)
    for i in range(N):
        np.testing.assert_array_equal(got[i], got[0])
    assert np.mean(got[0] != want) < 1e-4


def test_full_i8_precision(interpret, monkeypatch):
    """int8 legs: the error against the exact sum stays in the int8 class
    (tp_all_reduce_rh i8's ~1% rel L2), far above bf16 rounding, far below 3%;
    and the bits test's model tells a wrong scale grouping apart."""
    rows, hidden = 96, 2048
    parts = _random_parts(rows, hidden, seed=11)
    out = _run(parts, ORDERS[0], 0, "full_i8")
    exact = parts.astype(np.float64).sum(0)
    rel = np.linalg.norm(out[0] - exact) / np.linalg.norm(exact)
    assert 1e-3 < rel < 0.02, rel
    monkeypatch.setattr(hier, "q_scale_rows", lambda m: 1)
    assert np.mean(out[0] != _full_i8_model(parts, ORDERS[0])) > 0.1


def test_full_i8_shapes():
    assert [hier.q_scale_rows(m) for m in (32, 64, 96, 128, 160)] == [4, 8, 6, 8, 5]
    assert hier.q_supported(96, 6144) and hier.q_supported(64, 6144)
    assert not hier.q_supported(48, 6144)  # not whole int8 row tiles
    assert not hier.q_supported(96, 6144 + 128)


@pytest.mark.parametrize(
    "rows,mode,hq_max,want",
    [
        (64, "i8", 96, "hier_i8"),
        (96, "i8", 96, "hier_i8"),  # RH would fall back to bf16 here
        (128, "i8", 96, "rh"),  # above the cap
        (96, "i8", 0, "rh"),  # flag off
        (96, "bf16", 96, "rh"),  # the draft op's mode: never int8
        (96, "i8f4", 96, "hier_i8"),
        (96, "e2m1", 96, "rh"),
        (32, "i8", 96, "pallas"),  # below RH_MIN_ROWS
    ],
)
def test_rh_hier_i8_routing(monkeypatch, rows, mode, hq_max, want):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0: calls.append("pallas") or x)
    monkeypatch.setattr(par.rh_ar, "all_reduce",
                        lambda x, r, t, m="f32", p=1: calls.append("rh") or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append(
                            "hier_i8" if m == "full_i8" else "hier") or x)
    tab = hier.layout_table(_devices(range(N)))
    body = par._body(N, 589824, "x", direct_rows=16, rh_tab=object(), rh_min_rows=64,
                     rh_mode=mode, rh_max_rows=512, rh_pad64_min_rows=136,
                     hq_tab=tab if hq_max else None, hq_max_rows=hq_max)
    body(np.zeros((rows, 6144), np.float32), None)
    assert calls == [want]


def test_parts():
    assert hier._parts(2304) == 2  # 48 rows of 6144 on the [16, w] view
    assert hier._parts(768) == 2  # [rows, 6144] direct
    assert hier._parts(384) == 1  # 3 lane tiles


def test_supported():
    assert hier.supported(32, 6144)
    assert hier.supported(16, 12288)
    assert not hier.supported(32, 6144 + 128)
    assert flat.direct_ok(32, 6144, N, 8)


@pytest.mark.parametrize(
    "rows,hier_rows,direct_rows,want,min_rows",
    [
        (24, 48, 8, "pallas", 32),  # below the hier minimum
        (32, 48, 8, "hier", 32),
        (32, 64, 8, "hier", 0),
        (32, 64, 0, "hier", 0),  # [16, w] view
        (48, 64, 8, "hier", 0),  # 589824 B, at the byte cap
        (48, 40, 8, "pallas", 0),  # above the hier cap
        (32, 0, 8, "pallas", 0),  # flag off
        (512, 1024, 8, "psum", 0),  # above the byte cap
        (1024, 1024, 8, "qar", 0),  # qar first
    ],
)
def test_size_routing(monkeypatch, rows, hier_rows, direct_rows, want, min_rows):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    calls = []
    monkeypatch.setattr(par.kernel, "all_reduce", lambda x, r, n, d=0: calls.append("pallas") or x)
    monkeypatch.setattr(par.hier_ar, "all_reduce",
                        lambda x, r, t, d=0, m="ag": calls.append("hier") or x)
    monkeypatch.setattr(par.qar, "all_reduce_v2", lambda x, r, t: calls.append("qar") or x)
    monkeypatch.setattr(par.lax, "psum", lambda x, a: calls.append("psum") or x)
    tab = hier.layout_table(_devices(range(N)))
    body = par._body(N, 589824, "x", direct_rows=direct_rows, qar_min_rows=1024,
                     qar_tab=object(), hier_rows=hier_rows, hier_tab=tab,
                     hier_min_rows=min_rows)
    body(np.zeros((rows, 6144), np.float32), None)
    assert calls == [want]


def test_flag_default_off(monkeypatch):
    par = pytest.importorskip("vllm_torchtpu.distributed.pallas_all_reduce")
    monkeypatch.delenv("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", raising=False)
    assert par.envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS == 0
    assert par._hier_table(None, 8, 6144) is None


def test_cost_estimate_states_the_call_duration():
    # XLA reads the call's time from its flops: 96 rows should price at the
    # fitted ~22 us, and the price should grow with the payload.
    rows = (48, 96, 160)
    flops = [hier._cost_estimate(r * 6144 * 2).flops for r in rows]
    us = [f / hier._PEAK_FLOPS_PER_US for f in flops]
    assert 14 < us[0] < us[1] < us[2]
    assert abs(us[1] - 22.0) < 1.5
