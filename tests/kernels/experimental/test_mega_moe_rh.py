# SPDX-License-Identifier: Apache-2.0
"""Kernel A (mega_moe) with rh: both in-kernel all-reduces run kernels/collectives/tp_all_reduce_rh's
recursive-halving protocol (modes bf16 / i8 / i8rs). Pallas TPU interpret over 8 CPU devices
(XLA_FLAGS=--xla_force_host_platform_device_count=8). Per rank, bitwise:

  residual = bf16(served RH all-reduce(o_proj partial) + residual)
  out      = served RH all-reduce(bf16(shared + routed))   (shared / routed from the kernel's debug outputs)

where "served RH" is tp_all_reduce_rh.all_reduce itself (interpret) on the same rows, and, independently, a host
model of the protocol's tree (the chunk owner's stage-1 / 2 / 3 sums and roundings; int8: tp_all_reduce_rh.quantize
on every chip-to-chip send)."""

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
from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh  # noqa: E402
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: E402
from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack  # noqa: E402

N, E, FS, IS = 8, 16, 256, 128
F32, BF16 = jnp.float32, jnp.bfloat16


@pytest.fixture(autouse=True)
def interpret(monkeypatch):
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    monkeypatch.setattr(flat.pl, "pallas_call",
                        functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams()))
    monkeypatch.setattr(mk, "SHARED_CK", 256)
    monkeypatch.setattr(mk, "SHARED_CN", 512)
    for c in (rh._call, rh._call_q, mk._build):
        c.cache_clear()
    yield
    for c in (rh._call, rh._call_q, mk._build):
        c.cache_clear()


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


ORDERS = [tuple(range(N)), (3, 6, 0, 5, 1, 7, 2, 4)]


def _tab(order):
    return rh.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in order])


def _weights(h, seed=0):
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    w1 = jnp.asarray(g(N, E, h, 2 * FS) * 2).astype(jnp.float4_e2m1fn)
    s1 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, h // 128, 2 * FS)), F32)
    w2 = jnp.asarray(g(N, E, FS, h) * 2).astype(jnp.float4_e2m1fn)
    s2 = jnp.asarray(rng.uniform(0.002, 0.01, (N, E, FS // 128, h)), F32)
    tw, ts = zip(*[pack(w1[r], s1[r], w2[r], s2[r]) for r in range(N)])
    return dict(norm_w=jnp.asarray(1 + 0.1 * g(h), F32), gate_w=jnp.asarray(g(E, h) * 0.05),
                bias=jnp.asarray(g(E) * 0.01),
                sh_w1=jnp.asarray(g(N, h, 2 * IS) * 64).astype(jnp.float8_e4m3fn),
                sh_s1=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, 2 * IS)), BF16),
                sh_w2=jnp.asarray(g(N, IS, h) * 64).astype(jnp.float8_e4m3fn),
                sh_s2=jnp.asarray(2.0 ** rng.integers(-12, -9, (N, h)), BF16),
                tw=jnp.stack(tw), ts=jnp.stack(ts))


NAMES = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "tw", "ts")
REP = ("norm_w", "gate_w", "bias")


def _run(t, h, mode, parts=2, order=ORDERS[0], seed=1, served_mode=None, mk_kw=None):
    """Per rank: Kernel A with rh (debug), and the served RH all-reduce (mode served_mode, default = mode) of the
    kernel's own AR inputs: the o_proj partial and bf16(shared + routed). Returns numpy arrays [N, ...]."""
    tab = _tab(order)
    served_mode = served_mode or mode
    mesh = Mesh(np.array(jax.devices()[:N]), ("x",))
    rng = np.random.default_rng(seed)
    xa = jnp.asarray(rng.standard_normal((N, t, h)) * 0.3, BF16)
    xa = xa.at[:, : t // 2, :128].multiply(32.0)  # rows of very different scale (int8 scale groups)
    res = jnp.broadcast_to(jnp.asarray(rng.standard_normal((1, t, h)), BF16), (N, t, h))
    ranks = jnp.arange(N, dtype=jnp.int32).reshape(N, 1)
    wts = _weights(h, seed)

    def body(xa, res, rank, *w):
        args = [w[i] if NAMES[i] in REP else w[i][0] for i in range(len(NAMES))]
        out, rn, (xn, g, sh, rt) = mk.mega_moe(xa[0], res[0], *args, rank, None, n=N, debug=True, interpret=True,
                                               rh=(tab, mode, parts, 8), **(mk_kw or {}))
        part = (sh.astype(F32) + rt.astype(F32)).astype(BF16)
        y1 = rh.all_reduce(xa[0], rank, tab, served_mode, parts)
        rn_want = (y1.astype(F32) + res[0].astype(F32)).astype(BF16)
        out_want = rh.all_reduce(part, rank, tab, served_mode, parts)
        return tuple(a[None] for a in (out, rn, out_want, rn_want, xa[0], part))

    specs = [P("x")] * 3 + [P() if nm in REP else P("x") for nm in NAMES]
    f = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=(P("x"),) * 6, check_vma=False)
    outs = jax.jit(f)(xa, res, ranks, *[wts[nm] for nm in NAMES])
    return [np.asarray(a.astype(F32)) for a in outs], tab, np.asarray(res[0].astype(F32))


def _bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def _bf16(a):
    return np.asarray(jnp.asarray(a, BF16).astype(F32))


@jax.jit
def _q_add(keep, sent):
    """keep + the receiver's dequantized copy of `sent`, as one XLA program (as the kernel adds it)."""
    return keep + rh.dequantize(*rh.quantize(sent))


def _q_round(a):
    return np.asarray(rh.dequantize(*rh.quantize(jnp.asarray(a, F32))))


def _host_tree(parts, tab, mode):
    """The RH protocol's sum tree on the host: chunk k is reduced by its owner along stage 1 (sibling), 2 (p2), 3
    (p3); bf16: every partial rounded to bf16; i8 / i8rs: every chip-to-chip send rounded by `quantize`, i8 also the
    total (the all-gather payload)."""
    w = parts.shape[2] // N
    out = np.zeros(parts.shape[1:], np.float32)
    for i in range(N):
        k = int(tab[rh.OWN, i])
        sl = slice(k * w, (k + 1) * w)

        def s1(j):
            v = parts[j][:, sl] + parts[int(tab[rh.SIB, j])][:, sl]
            return _bf16(v) if mode == "bf16" else v

        def s2(j):
            if mode == "bf16":
                return _bf16(s1(j) + s1(int(tab[rh.P2, j])))
            return np.asarray(_q_add(s1(j), s1(int(tab[rh.P2, j]))))

        if mode == "bf16":
            total = s2(i) + s2(int(tab[rh.P3, i]))
        else:
            total = np.asarray(_q_add(s2(i), s2(int(tab[rh.P3, i]))))
        out[:, sl] = _bf16(_q_round(total) if mode == "i8" else total)
    return out


def _check(outs, tab, res, mode):
    out, rn, out_want, rn_want, xa, part = outs
    for r in range(N):
        # bits == the served RH kernel on the same AR inputs (AR1 through the residual, AR2 = out)
        assert np.array_equal(_bits(rn[r]), _bits(rn_want[r])), ("AR1 vs served", r)
        assert np.array_equal(_bits(out[r]), _bits(out_want[r])), ("AR2 vs served", r)
        assert np.array_equal(_bits(out[r]), _bits(out[0])), ("ranks agree", r)
    # and == the host model of the protocol's sum order / roundings
    y1 = _host_tree(xa, tab, mode)
    assert np.array_equal(_bits(rn[0]), _bits(_bf16(y1 + res))), "AR1 vs host tree"
    assert np.array_equal(_bits(out[0]), _bits(_host_tree(part, tab, mode))), "AR2 vs host tree"


@pytest.mark.parametrize("t,h,mode,parts,order", [
    (16, 1024, "bf16", 2, ORDERS[0]),
    (24, 2048, "bf16", 2, ORDERS[1]),   # 2 column parts per chunk (w = 256)
    (64, 2048, "i8", 2, ORDERS[0]),     # served c32 T64 form (i8, 2 parts)
    (64, 1024, "i8rs", 1, ORDERS[1]),
])
def test_rh_matches_served_rh(t, h, mode, parts, order):
    outs, tab, res = _run(t, h, mode, parts, order)
    _check(outs, tab, res, mode)


def test_rh_i8_on_96_rows_runs_bf16():
    """Served fallback: rows % 64 != 0 run mode bf16 (the served kernel's bits; i8 is not tiled at 96 rows)."""
    assert mk.rh_normalize("rh_i8", 96, 1024, N) == "rh_bf16@2"
    assert mk.rh_normalize("rh_i8@1", 64, 1024, N) == "rh_i8@1"
    outs, tab, res = _run(48, 1024, "i8", 1, served_mode="bf16")
    _check(outs, tab, res, "bf16")


@pytest.mark.parametrize("mine,served", [("bf16", "i8"), ("i8", "bf16")])
def test_rh_mode_mismatch_is_caught(mine, served):
    """Fault control: the kernel in one mode must not pass as the served kernel in the other."""
    (out, rn, out_want, rn_want, *_), _, _ = _run(64, 1024, mine, 1, served_mode=served)
    assert not np.array_equal(_bits(rn), _bits(rn_want))
    assert not np.array_equal(_bits(out), _bits(out_want))


def test_rh_layout_mismatch_is_caught():
    """Fault control: a host tree over another mesh order (other owners / pairings) differs from the kernel's."""
    outs, tab, res = _run(16, 1024, "bf16", 1, ORDERS[0])
    xa = outs[4]
    other = _tab(ORDERS[1])
    assert not np.array_equal(_bits(outs[1][0]), _bits(_bf16(_host_tree(xa, other, "bf16") + res)))


def test_rh_builds_with_qkvn_and_refuses_bad_forms():
    """qkvn composes with rh (the epilogue runs per RH landing chunk; numerics in test_mega_moe_qkvn)."""
    for form in ("rh_bf16@2", "rh_i8@4"):
        mk._build(N, 64, 1024, E, 4, 2 * IS, 1024 + 2 * FS, 8, 2 * FS, 3, 1e-6, 2.0, True, "bf16", False, False, None,
                  "swigluoai", jnp.dtype(F32), jnp.dtype(jnp.float4_e2m1fn), jnp.dtype(jnp.float8_e4m3fn), True,
                  None, form, 1, False, 0, False, None, 1, None, frozenset(), False, "entry", 1024)
    assert mk.rh_form("rh") == ("bf16", mk.RH_DEFAULT_PARTS)
    with pytest.raises(ValueError):
        mk.rh_form("rh_f16")
    with pytest.raises(ValueError):
        mk.rh_normalize("rh_bf16", 12, 1024, N)
    assert mk.rh_form("full") is None and mk.is_hier("full") and not mk.is_hier("rh_bf16")
