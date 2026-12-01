# SPDX-License-Identifier: Apache-2.0
"""q38 T2B COLLHC: H8's row cap above 256 and its reduce-scatter / all-gather halves (CPU, 8 host devices).

What changed (src): ``tp8_hier_all_reduce.MAX_ROWS_LIMIT = 384`` is the largest cap a caller may pass (the default
stays ``MAX_ROWS = 256``); ``tp8_hier_all_reduce_local`` takes ``max_rows`` and ``part`` ("full" | "rs" | "ag");
``tp8_ar_decode_fn.max_rows()`` accepts VLLM_TPU_DECODE_TP_AR_MAX_ROWS up to 384 (unset = 256) and ``local_body``
passes the cap to the kernel.

Pre-stated checks:
- the cap: env parsing (unset 256, 288 / 384 accepted, out-of-range raises), ``supports`` at the limit, the kernel
  refusing 288 rows without the cap, and the op body choosing the kernel (not ``lax.psum``) at 288 / 384 only with it;
- H8 at 288 rows (cap 384) bitwise its declared order (``reference``) on every member;
- the halves: ``rs`` keeps every column but the member's own shard bitwise equal to its input and puts the finished
  shard (bitwise the full kernel's) in its own columns; ``ag(rs(x))`` is bitwise ``full(x)`` and ``reference(x)``,
  in separate programs and composed in one, at 112 / 192 / 288 rows; two rs + ag rounds back to back in one program;
- the halves' schedules (traced from the real kernel code): one barrier with exactly the members written to, before
  the first remote copy; receive and send semaphores balanced (the full kernel's protocol checker);
- argument checks: ``part`` other than full / rs / ag, and a half with ``ag="direct"``, raise.

Needs 8 host devices: JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 (skipped otherwise).
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

if importlib.util.find_spec("vllm") is None:  # no vLLM: stub its logger (tp8_ar_decode_fn imports nothing of it)
    import logging

    _v = types.ModuleType("vllm")
    _vl = types.ModuleType("vllm.logger")
    _vl.init_logger = logging.getLogger
    _v.logger = _vl
    sys.modules.setdefault("vllm", _v)
    sys.modules.setdefault("vllm.logger", _vl)

from vllm_torchtpu.models.qwen4_exp.exp.kernels.collectives import tp8_ar_decode_fn as ar  # noqa: E402
from vllm_torchtpu.models.qwen4_exp.exp.kernels.collectives import tp8_hier_all_reduce as h8  # noqa: E402

H = 2560
SCRAMBLED = ((3, 6), (0, 5), (7, 2), (1, 4))


def _proto():
    """The full kernel's schedule checker, from tests/arfix/test_tp8_hier_all_reduce.py (one source of truth)."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "arfix", "test_tp8_hier_all_reduce.py")
    spec = importlib.util.spec_from_file_location("q38_t2b_h8_proto", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m._protocol_violations


@pytest.fixture(scope="module")
def mesh():
    if jax.default_backend() != "cpu" or jax.device_count() < 8:
        pytest.skip("needs 8 host devices (see module docstring)")
    return Mesh(np.asarray(jax.devices()[:8]), ("tp",))


def _bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def _normal(rows, seed, hidden=H):
    rng = np.random.default_rng(seed)
    return h8._bf16_round(rng.standard_normal((8, rows, hidden)).astype(np.float32))


def _put(mesh, x):
    return jax.device_put(jnp.asarray(x, jnp.bfloat16), NamedSharding(mesh, P("tp")))


def _global(mesh, part, wire="bf16", pairs=h8.DEFAULT_PAIRS, max_rows=h8.MAX_ROWS_LIMIT):
    return lambda a: h8.tp8_hier_all_reduce(a, mesh=mesh, axis="tp", pairs=pairs, ag="fwd", wire=wire,
                                            max_rows=max_rows, interpret=True, part=part)


def _np(y):
    return np.asarray(y).astype(np.float32)


def _same_on_members(out):
    return all(np.array_equal(_bits(out[0]), _bits(out[r])) for r in range(8))


def _own_columns(pairs, hidden=H):
    """{member: (start, width)} of the shard each member finishes."""
    table = h8.shard_table(hidden)
    return {pairs[c][k]: table[k][c] for c in range(4) for k in range(2)}


# ---------------------------------------------------------------- the cap


def test_max_rows_env(monkeypatch):
    monkeypatch.delenv(ar.MAX_ROWS_ENV, raising=False)
    assert ar.max_rows() == 256 == h8.MAX_ROWS
    for v in ("", " "):
        monkeypatch.setenv(ar.MAX_ROWS_ENV, v)
        assert ar.max_rows() == 256
    for v, want in (("288", 288), ("384", 384), ("256", 256), ("16", 16), ("272", 272)):
        monkeypatch.setenv(ar.MAX_ROWS_ENV, v)
        assert ar.max_rows() == want
    for v in ("400", "390", "512", "8", "0", "250", "x", "-16"):
        monkeypatch.setenv(ar.MAX_ROWS_ENV, v)
        with pytest.raises(ValueError):
            ar.max_rows()


def test_compile_factors_follow_the_cap(monkeypatch):
    monkeypatch.delenv(ar.MAX_ROWS_ENV, raising=False)
    monkeypatch.delenv(ar.PAD16_ENV, raising=False)
    monkeypatch.delenv(ar.ENV, raising=False)
    assert ar.compile_factors() == {}
    monkeypatch.setenv(ar.ENV, "h8")
    assert ar.compile_factors() == {ar.ENV: "h8", ar.MAX_ROWS_ENV: "256"}
    monkeypatch.setenv(ar.MAX_ROWS_ENV, "288")
    assert ar.compile_factors() == {ar.ENV: "h8", ar.MAX_ROWS_ENV: "288"}


def test_supports_limit():
    assert h8.MAX_ROWS == 256 and h8.MAX_ROWS_LIMIT == 384
    assert not h8.supports(288, H, jnp.bfloat16)  # default cap unchanged
    assert h8.supports(288, H, jnp.bfloat16, 288) and h8.supports(288, H, jnp.bfloat16, 384)
    assert h8.supports(384, H, jnp.bfloat16, 384) and not h8.supports(384, H, jnp.bfloat16, 368)
    assert h8.supports(384, H, jnp.bfloat16, 1024) and not h8.supports(400, H, jnp.bfloat16, 1024)  # the limit
    assert not h8.supports(280, H, jnp.bfloat16, 384)  # not 16-row tiles


def test_kernel_refuses_288_without_the_cap(mesh):
    spec = jax.ShapeDtypeStruct((8, 288, H), jnp.bfloat16)

    def body(a, cap):
        return h8.tp8_hier_all_reduce_local(a[0], axis="tp", max_rows=cap, interpret=True)[None]

    with pytest.raises(ValueError, match="unsupported shape"):
        jax.make_jaxpr(lambda a: jax.shard_map(lambda b: body(b, h8.MAX_ROWS), mesh=mesh, in_specs=(P("tp"),),
                                               out_specs=P("tp"), check_vma=False)(a))(spec)
    jax.make_jaxpr(lambda a: jax.shard_map(lambda b: body(b, 384), mesh=mesh, in_specs=(P("tp"),),
                                           out_specs=P("tp"), check_vma=False)(a))(spec)


def _engaged(mesh, rows, cap, wire="bf16"):
    """(kernel calls in the jaxpr, psum equations in the jaxpr, all-reduce in the lowered program) of the op body."""
    fn = ar.global_fn(mesh, axis="tp", pairs=h8.DEFAULT_PAIRS, wire=wire, max_rows_=cap, interpret=True)
    txt = str(jax.make_jaxpr(fn)(jax.ShapeDtypeStruct((8 * rows, H), jnp.bfloat16)))
    kern = len(re.findall(r"tp8_hier_all_reduce_fwd_" + wire, txt))
    psum = len(re.findall(r"\bpsum\w*", txt))  # psum / psum2 / psum_invariant, whichever this jax prints
    arg = jax.ShapeDtypeStruct((8 * rows, H), jnp.bfloat16, sharding=NamedSharding(mesh, P("tp")))
    low = jax.jit(fn).lower(arg).as_text()
    return kern, psum, ("all_reduce" in low or "all-reduce" in low)


@pytest.mark.parametrize("rows,cap,want_kernel", [(288, 384, True), (288, 288, True), (288, 256, False),
                                                  (384, 384, True), (384, 368, False), (256, 256, True),
                                                  (112, 384, True), (400, 384, False)])
def test_op_body_takes_the_kernel_only_under_the_cap(mesh, rows, cap, want_kernel):
    kern, psum, has_ar = _engaged(mesh, rows, cap)
    if want_kernel:
        assert kern >= 1 and psum == 0 and not has_ar, (kern, psum, has_ar)
    else:
        assert kern == 0 and psum >= 1 and has_ar, (kern, psum, has_ar)


def test_h8_bitwise_declared_order_at_288(mesh):
    x = _normal(288, 288)
    fn = ar.global_fn(mesh, axis="tp", pairs=h8.DEFAULT_PAIRS, wire="bf16", max_rows_=384, interpret=True)
    out = _np(jax.jit(fn)(jax.device_put(jnp.asarray(x.reshape(8 * 288, H), jnp.bfloat16),
                                         NamedSharding(mesh, P("tp"))))).reshape(8, 288, H)
    assert _same_on_members(out)
    assert int((_bits(out[0]) != _bits(h8.reference(x))).sum()) == 0


# ---------------------------------------------------------------- the halves


@pytest.mark.parametrize("rows", [112, 192, 288])
def test_rs_then_ag_bitwise_full(mesh, rows):
    x = _normal(rows, 1000 + rows)
    xs = _put(mesh, x)
    full = _np(jax.jit(_global(mesh, "full"))(xs))
    rs = _np(jax.jit(_global(mesh, "rs"))(_put(mesh, x)))
    agrs = _np(jax.jit(_global(mesh, "ag"))(_put(mesh, rs)))
    comp = _np(jax.jit(lambda a: _global(mesh, "ag")(_global(mesh, "rs")(a)))(_put(mesh, x)))
    ref = h8.reference(x)
    assert _same_on_members(full) and int((_bits(full[0]) != _bits(ref)).sum()) == 0
    own = _own_columns(h8.DEFAULT_PAIRS)
    for m in range(8):
        s, w = own[m]
        assert np.array_equal(_bits(rs[m][:, s:s + w]), _bits(full[m][:, s:s + w])), f"member {m}: own shard"
        keep = np.ones(H, bool)
        keep[s:s + w] = False
        assert np.array_equal(_bits(rs[m][:, keep]), _bits(x[m][:, keep])), f"member {m}: other columns moved"
    for name, y in (("ag(rs) separate", agrs), ("ag(rs) composed", comp)):
        assert int((_bits(y) != _bits(full)).sum()) == 0, f"{name} differs from full"


def test_rs_wire_f32_matches_full(mesh):
    x = _normal(112, 77)
    full = _np(jax.jit(_global(mesh, "full", wire="f32"))(_put(mesh, x)))
    comp = _np(jax.jit(lambda a: _global(mesh, "ag", wire="f32")(_global(mesh, "rs", wire="f32")(a)))(_put(mesh, x)))
    assert int((_bits(comp) != _bits(full)).sum()) == 0
    assert int((_bits(full[0]) != _bits(h8.reference(x, wire="f32"))).sum()) == 0


def test_halves_scrambled_placement(mesh):
    x = _normal(64, 5)
    full = _np(jax.jit(_global(mesh, "full", pairs=SCRAMBLED))(_put(mesh, x)))
    comp = _np(jax.jit(lambda a: _global(mesh, "ag", pairs=SCRAMBLED)(_global(mesh, "rs", pairs=SCRAMBLED)(a)))(
        _put(mesh, x)))
    assert int((_bits(comp) != _bits(full)).sum()) == 0
    assert int((_bits(full[0]) != _bits(h8.reference(x, SCRAMBLED))).sum()) == 0


def test_halves_back_to_back(mesh):
    """rs, ag, then rs, ag again on (sum + a fresh partial) in one program (barrier / semaphore reuse across halves)."""
    rows = 32
    x0, x1 = _normal(rows, 300), _normal(rows, 301)

    def prog(a0, a1):
        y0 = _global(mesh, "ag")(_global(mesh, "rs")(a0))
        cur = (y0.astype(jnp.float32) + a1.astype(jnp.float32)).astype(jnp.bfloat16)
        return y0, _global(mesh, "ag")(_global(mesh, "rs")(cur))

    y0, y1 = (_np(v) for v in jax.jit(prog)(_put(mesh, x0), _put(mesh, x1)))
    r0 = h8.reference(x0)
    assert int((_bits(y0[0]) != _bits(r0)).sum()) == 0 and _same_on_members(y0)
    r1 = h8.reference(h8._bf16_round(r0[None] + x1))
    assert int((_bits(y1[0]) != _bits(r1)).sum()) == 0 and _same_on_members(y1)


@pytest.mark.parametrize("pairs", [h8.DEFAULT_PAIRS, SCRAMBLED], ids=["default", "scrambled"])
@pytest.mark.parametrize("part", ["rs", "ag"])
@pytest.mark.parametrize("rows", [16, 112])
def test_halves_schedule_protocol(mesh, monkeypatch, rows, part, pairs):
    check = _proto()
    trace = []
    monkeypatch.setattr(h8, "_SCHEDULE_TRACE", trace)
    jax.make_jaxpr(_global(mesh, part, pairs=pairs))(jax.ShapeDtypeStruct((8, rows, H), jnp.bfloat16))
    assert trace, "nothing traced"
    bad = check(trace)
    assert not bad, bad
    starts = [e for e in trace if e[1] == "start"]
    if part == "ag":  # step 3 only: 4 shard sends + 3 forwards per member, no pair-sum traffic
        assert len(starts) == 8 * 7 and not any(e[3][0] in ("s1s", "s2s") for e in starts)
    else:  # steps 1-2 only: 4 half blocks to the other core + 3 pair-sum blocks per member
        assert len(starts) == 8 * 7 and not any(e[3][0] in ("s3s", "fws") for e in starts)


def test_part_arguments():
    x = jax.ShapeDtypeStruct((112, H), jnp.bfloat16)
    with pytest.raises(ValueError, match="part must be one of"):
        jax.make_jaxpr(lambda a: h8.tp8_hier_all_reduce_local(a, axis="tp", part="half", interpret=True))(x)
    with pytest.raises(ValueError, match="fwd all-gather only"):
        jax.make_jaxpr(lambda a: h8.tp8_hier_all_reduce_local(a, axis="tp", ag="direct", part="rs",
                                                              interpret=True))(x)
    assert h8._part_name("full", "fwd", "bf16") == "tp8_hier_all_reduce_fwd_bf16"
    assert h8._part_name("rs", "fwd", "bf16") == "tp8_hier_rs_bf16" and h8._part_name("ag", "fwd", "f32") == "tp8_hier_ag_fwd"
