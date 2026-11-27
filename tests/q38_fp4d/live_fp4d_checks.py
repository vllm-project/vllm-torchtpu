# SPDX-License-Identifier: Apache-2.0
"""q38 FP4D living-line CPU checks (FP4D-2, DSTEP lane; light dev process). Run from the tree root under Q38_FORM=b1|b3|d1121 with
JAX_PLATFORMS=cpu, PYTHONPATH=src and 8 host devices (--xla_force_host_platform_device_count=8). Flag VLLM_TPU_FP4_DECODE_EXPERTS
(layers/adapter/fused_moe_decode.py of the form). Legs (each prints 'FP4D-LIVE <form> Ln ... -> PASS|FAIL'; last line
'FP4D-LIVE <form> PASS|FAIL legs L0=.. L1=.. ...'):
  L0 flag parse: unset / '' / '0' -> False, '1' -> True, 'true' / '2' -> ValueError.
  L1 requant exactness (_fp4_requant_local on random FP8 experts + per-channel scales, one all-zero column): fp4 / f32 dtypes and
     shapes; scale = absmax(f) / 6 (<= 1 f32 ulp vs numpy); q bitwise == numpy RNE e2m1 of clip(f / scale); |q s - f| <= s. Mutants
     (absmax / 4; input scale ignored) must be caught.
  L2 sharded requant: _fp4_requant_fn(mesh) on an 8-device EP mesh == _fp4_requant_local on the whole array (bitwise).
  L3 interpreter bitwise through the form adapter _layer (small experts, rows 16 / 192 / 288 = dense / AR2D / routed): fp4 weights
     == fp8 weights widened from them (same scales), and a live negative (one fp4 w1 row of rank 0's active expert 0 set to 6) differs.
  L4 above the token cap: _layer hands _gmm_layer (stubbed) float8_e4m3fn weights equal to the widened fp4 ones (bitwise output of the
     stub vs the fp8-widened call); a perturbed fp4 weight changes the stub output.
  L5 key-off: with FP8 weights, jaxpr(_layer) of the form == jaxpr(_layer) of the base adapter 8ad74e0b + base kernel c2364f9b
     (fixtures) at the served geometry, rows 16 / 112 / 192 / 288, cap 384; source locations and addresses masked. Controls: base ==
     base (NEG), fp8 vs fp4 differ (POS).
  L6 arm_runner_models passes fp4_experts=True for the target model only when the flag is set (drafter stays FP8); unset -> False.
  L7 compile factors: the key enters _tpu_compile_env_factors only when set.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import re
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FORM = os.environ.get("Q38_FORM", "")
N = 8
IGEO = dict(H=2560, E=2, I=128, ISP=128, IS=80, K=2)
FLASH = dict(H=2560, E=64, I=640, ISP=128, IS=80, K=10)
SERVED = dict(n_ranks=N, expert_parallel=True, shared_gated=True, routed_scale=1.0, fold="xla", routed_min=208, ar2d_min=192,
              exact_width=True, padding_mask=False)
BASE_ADAPTER_MD5 = "8ad74e0b"
BASE_KERNEL_MD5 = "c2364f9b35f424f7362dbd7a534f453a"
RESULTS: dict[str, int] = {}


def leg(name, ok, detail=""):
    RESULTS[name] = 0 if ok else 1
    print(f"FP4D-LIVE {FORM} {name} {detail} -> {'PASS' if ok else 'FAIL'}", flush=True)


def guarded(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001  a crashed leg is a failed leg
        import traceback

        traceback.print_exc()
        leg(name, False, f"EXCEPTION {type(e).__name__}: {str(e)[:600]}")


if FORM not in ("b1", "b3", "d1121"):
    raise SystemExit(f"Q38_FORM must be b1, b3 or d1121 (got {FORM!r})")
import vllm_torchtpu  # noqa: E402,F401  the form gate

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import ml_dtypes  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.fused_moe_decode import fused_moe_decode_kernel as km  # noqa: E402
from vllm_torchtpu.layers.adapter import fused_moe_decode as ad  # noqa: E402

want = os.path.join("_forms", FORM, "vllm_torchtpu")
assert want in ad.__file__ and want in km.__file__, (ad.__file__, km.__file__)
print(f"FP4D-LIVE {FORM} adapter {ad.__file__} md5 {hashlib.md5(open(ad.__file__, 'rb').read()).hexdigest()} kernel md5 "
      f"{hashlib.md5(open(km.__file__, 'rb').read()).hexdigest()} jax {jax.__version__}", flush=True)
INFO = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
pltpu.get_tpu_info = lambda: INFO
km._vmem_capacity = lambda: INFO.vmem_capacity_bytes
F4, F8 = jnp.float4_e2m1fn, jnp.float8_e4m3fn
AX = ad.EP_AXIS_NAME
DEVS = jax.devices()
assert len(DEVS) >= N, f"need {N} host devices, got {len(DEVS)}"
MESH = Mesh(np.array(DEVS[:N]), (AX,))


def bits(a):
    a = np.asarray(a)
    return a.view(np.uint8) if a.dtype.itemsize == 1 else np.ascontiguousarray(a, np.float32).view(np.uint32)


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(bits(a), bits(b)))


def load_fixture(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- L0
def l0():
    seen, ok = [], True
    for v, want_v in (("", False), ("0", False), ("1", True), (None, False)):
        if v is None:
            os.environ.pop(ad.FP4_EXPERTS_ENV, None)
        else:
            os.environ[ad.FP4_EXPERTS_ENV] = v
        got = ad.fp4_experts_requested()
        seen.append(f"{v!r}->{got}")
        ok &= got is want_v
    for v in ("true", "2"):
        os.environ[ad.FP4_EXPERTS_ENV] = v
        try:
            ad.fp4_experts_requested()
            ok = False
            seen.append(f"{v!r}->no error")
        except ValueError:
            seen.append(f"{v!r}->ValueError")
    os.environ.pop(ad.FP4_EXPERTS_ENV, None)
    leg("L0", ok, " ".join(seen))


# ---------------------------------------------------------------- L1
def rand_fp8(rng, shape, zero_col=True):
    w = np.clip(rng.standard_normal(shape) * 60.0, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    if zero_col:
        w[:, :, 3] = 0
    return w


def rand_scale(rng, e, n):
    return (rng.uniform(0.5, 1.5, (e, 1, 1, n)) * 1e-3).astype(np.float32)


def check_requant(fn, w8, s8):
    """(ok, detail) for fn(w8, s8) -> (q, scale) against the numpy rule."""
    q, sc = fn(jnp.asarray(w8), jnp.asarray(s8))
    q, sc = np.asarray(q), np.asarray(sc)
    e, k, n = w8.shape
    if q.dtype != np.dtype(ml_dtypes.float4_e2m1fn) or q.shape != (e, k, n) or sc.dtype != np.float32 or sc.shape != (e, 1, 1, n):
        return False, f"dtype/shape q {q.dtype} {q.shape} scale {sc.dtype} {sc.shape}"
    f = w8.astype(np.float32) * s8.reshape(e, 1, n)
    want_sc = (np.abs(f).max(axis=1, keepdims=True) / np.float32(6.0)).astype(np.float32).reshape(e, 1, 1, n)
    rel = np.abs(sc - want_sc) / np.maximum(want_sc, np.float32(1e-30))
    sc_ok = bool(np.all(rel <= 1.2e-7)) and bool(np.all((sc == 0) == (want_sc == 0)))
    s3 = sc.reshape(e, 1, n)
    inv = np.where(s3 == 0, np.float32(0), np.float32(1) / s3).astype(np.float32)
    want_q = np.clip(f * inv, -6, 6).astype(ml_dtypes.float4_e2m1fn)
    q_ok = bool(np.array_equal(q.view(np.uint8), want_q.view(np.uint8)))
    err = np.abs(q.astype(np.float32) * s3 - f)
    bound_ok = bool(np.all(err <= s3 * 1.0001 + 1e-30))
    zero_ok = bool(np.all(q[:, :, 3].astype(np.float32) == 0) and np.all(sc[:, 0, 0, 3] == 0))
    return sc_ok and q_ok and bound_ok and zero_ok, f"scale {sc_ok} (max rel {float(rel.max()):.2e}) q {q_ok} bound {bound_ok} zero-col {zero_ok}"


def l1():
    rng = np.random.default_rng(7)
    w8, s8 = rand_fp8(rng, (2, 512, 256)), rand_scale(rng, 2, 256)
    ok, det = check_requant(jax.jit(ad._fp4_requant_local), w8, s8)
    from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor as qn

    def mut_absmax4(w, s):
        f = w.astype(jnp.float32) * s.astype(jnp.float32).reshape(s.shape[0], 1, s.shape[-1])
        q, sc = qn(f * 1.5, block=w.shape[1], pack=False)
        return q, sc
    def mut_noscale(w, s):
        return qn(w.astype(jnp.float32), block=w.shape[1], pack=False)
    caught = []
    for nm, m in (("absmax_x1.5", mut_absmax4), ("input_scale_ignored", mut_noscale)):
        mok, _ = check_requant(jax.jit(m), w8, s8)
        caught.append(f"{nm}:{'caught' if not mok else 'SURVIVED'}")
    leg("L1", ok and all(c.endswith("caught") for c in caught), f"{det}; mutants {' '.join(caught)}")


# ---------------------------------------------------------------- L2
def l2():
    rng = np.random.default_rng(11)
    w8, s8 = rand_fp8(rng, (N * 2, 512, 256)), rand_scale(rng, N * 2, 256)
    sh = NamedSharding(MESH, P(AX))
    wq, sq = jax.jit(ad._fp4_requant_fn(MESH))(jax.device_put(jnp.asarray(w8), sh), jax.device_put(jnp.asarray(s8), sh))
    rq, rs = jax.jit(ad._fp4_requant_local)(jnp.asarray(w8), jnp.asarray(s8))
    ok = same_bits(wq, rq) and same_bits(sq, rs)
    leg("L2", ok, f"sharded {tuple(wq.shape)} {wq.dtype} / {tuple(sq.shape)} == local: {ok}")


# ---------------------------------------------------------------- shared harness
def bench_mod():
    return load_fixture("q38_fp4d_bench_for_live", os.path.join(HERE, "tpu_bench_fp4d.py"))


def operands(geo, m, n, seed=0):
    b = bench_mod()
    rng = np.random.default_rng([seed, m])
    x = rng.standard_normal((m, geo["H"])).astype(np.float32)
    tw, ti = b.r3_routing(m, n, geo["E"], geo["K"], seed)
    rank = np.stack([np.arange(N), np.arange(N) * geo["E"]], 1).astype(np.int32)
    return rank, x, tw, ti


def weights(geo, seed=0):
    """Random FP8 experts + scales, their FP4 requant (the lever's rule), the widened FP8, a perturbed FP4 w1, the shared expert."""
    rng = np.random.default_rng([seed, 99])
    H, E, I, ISP, IS = geo["H"], N * geo["E"], geo["I"], geo["ISP"], geo["IS"]
    w1 = rand_fp8(rng, (E, H, 2 * I), zero_col=False)
    w2 = rand_fp8(rng, (E, I, H), zero_col=False)
    s1, s2 = rand_scale(rng, E, 2 * I), rand_scale(rng, E, H)
    rq = jax.jit(ad._fp4_requant_local)
    q1, t1 = rq(jnp.asarray(w1), jnp.asarray(s1))
    q2, t2 = rq(jnp.asarray(w2), jnp.asarray(s2))
    q1p = jnp.asarray(np.asarray(q1)).at[0, 0, :].set(jnp.asarray(6.0, F4))
    col = (np.arange(2 * ISP) % ISP < IS)
    sw1 = (rng.standard_normal((N, H, 2 * ISP)) * 0.02 * col).astype(np.float32)
    row = (np.arange(ISP) < IS)[:, None]
    sw2 = (rng.standard_normal((N, ISP, H)) * 0.02 * row).astype(np.float32)
    gate = (rng.standard_normal((1, H)) * 0.02).astype(np.float32)
    shared = (jnp.asarray(sw1.reshape(N * H, 2 * ISP), jnp.bfloat16), jnp.ones((N * 2 * ISP,), jnp.float32),
              jnp.asarray(sw2.reshape(N * ISP, H), jnp.bfloat16), jnp.ones((N * H,), jnp.float32), jnp.asarray(gate, jnp.bfloat16))
    return {"f4": (q1, q2, t1, t2), "f8w": (q1.astype(F8), q2.astype(F8), t1, t2), "f4neg": (q1p, q2, t1, t2),
            "f8raw": (jnp.asarray(w1), jnp.asarray(w2), jnp.asarray(s1), jnp.asarray(s2)), "shared": shared}


def program(layer_fn, geo, max_tokens):
    rep, d = P(), P(AX)
    in_specs = (d, rep, rep, rep, d, d, d, d, d, d, d, d, rep)  # rank x tw ti | w1 w2 w1s w2s sw1 sw1s sw2 sw2s | gate
    kw = dict(SERVED, topk=geo["K"], max_tokens=max_tokens)

    def body(rank, x, tw, ti, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, gate):
        return layer_fn(rank, x, w1, w2, w1s, w2s, sw1, sw1s, sw2, sw2s, gate, tw, ti, **kw)[None]

    return jax.jit(jax.shard_map(body, mesh=MESH, in_specs=in_specs, out_specs=d, check_vma=False))


def call_args(geo, m, n, wts, which):
    rank, x, tw, ti = operands(geo, m, n)
    d, rep = NamedSharding(MESH, P(AX)), NamedSharding(MESH, P())
    put = lambda a, s: jax.device_put(a, s)  # noqa: E731
    head = (put(jnp.asarray(rank), d), put(jnp.asarray(x, jnp.bfloat16), rep), put(jnp.asarray(tw, jnp.bfloat16), rep),
            put(jnp.asarray(ti, jnp.int32), rep))
    w = tuple(put(a, d) for a in wts[which]) + tuple(put(a, d) for a in wts["shared"][:4]) + (put(wts["shared"][4], rep),)
    return head + w


# ---------------------------------------------------------------- L3
def l3():
    geo = IGEO
    wts = weights(geo)
    saved = ad._kernel_body
    ad._kernel_body = functools.partial(km.fused_moe_decode, interpret=pltpu.InterpretParams())
    try:
        res = []
        for m in (16, 192, 288):
            prog = program(ad._layer, geo, 384)
            o4 = np.asarray(prog(*call_args(geo, m, 2, wts, "f4"))).astype(np.float32)
            o8 = np.asarray(prog(*call_args(geo, m, 2, wts, "f8w"))).astype(np.float32)
            on = np.asarray(prog(*call_args(geo, m, 2, wts, "f4neg"))).astype(np.float32)
            bw = same_bits(o4, o8)
            neg = int(np.count_nonzero(bits(on) != bits(o8)))
            fin = bool(np.isfinite(o4).all())
            res.append((m, bw, neg, fin))
            print(f"FP4D-LIVE {FORM} L3 rows {m}: bitwise {bw} negative_bits_diff {neg} finite {fin}", flush=True)
    finally:
        ad._kernel_body = saved
    leg("L3", all(bw and neg > 0 and fin for _, bw, neg, fin in res), f"rows {[r[0] for r in res]}")


# ---------------------------------------------------------------- L4
def l4():
    geo = IGEO
    wts = weights(geo, seed=3)
    seen = []
    saved = ad._gmm_layer

    def stub(x, w1, w2, w1_scale, w2_scale, *rest, **kw):
        seen.append((str(w1.dtype), str(w2.dtype)))
        acc = (jnp.sum(w1.astype(jnp.float32) * 1.0e-3) + jnp.sum(w2.astype(jnp.float32) * 1.0e-3)
               + jnp.sum(w1_scale) + jnp.sum(w2_scale))
        return (x.astype(jnp.float32) + acc).astype(x.dtype)

    ad._gmm_layer = stub
    try:
        prog = program(ad._layer, geo, 64)
        o4 = np.asarray(prog(*call_args(geo, 96, 2, wts, "f4"))).astype(np.float32)
        o8 = np.asarray(prog(*call_args(geo, 96, 2, wts, "f8w"))).astype(np.float32)
        on = np.asarray(prog(*call_args(geo, 96, 2, wts, "f4neg"))).astype(np.float32)
    finally:
        ad._gmm_layer = saved
    f8 = str(jnp.dtype(F8))
    dt_ok = bool(seen) and all(s == (f8, f8) for s in seen)
    bw = same_bits(o4, o8)
    neg = int(np.count_nonzero(bits(on) != bits(o8)))
    leg("L4", dt_ok and bw and neg > 0, f"stub saw {sorted(set(seen))}; fp4 == widened {bw}; negative_bits_diff {neg}")


# ---------------------------------------------------------------- L5
MASK = [(re.compile(r"\S+\.py:\d+(:\d+)?"), "<SRC>"), (re.compile(r"0x[0-9a-fA-F]+"), "<ADDR>"),
        (re.compile(r"q38_fp4d_base_\w+"), "<MOD>")]


def norm(txt):
    for rx, rep in MASK:
        txt = rx.sub(rep, txt)
    return txt


def l5():
    geo = FLASH
    bad = os.path.join(HERE, "fixtures")
    ak = os.path.join(bad, "base_fused_moe_decode_kernel.py")
    aa = os.path.join(bad, "base_adapter_fused_moe_decode.py")
    assert hashlib.md5(open(ak, "rb").read()).hexdigest() == BASE_KERNEL_MD5
    assert hashlib.md5(open(aa, "rb").read()).hexdigest().startswith(BASE_ADAPTER_MD5)
    bk = load_fixture("q38_fp4d_base_kernel", ak)
    bk._vmem_capacity = lambda: INFO.vmem_capacity_bytes
    ba = load_fixture("q38_fp4d_base_adapter", aa)
    ba._kernel_body = bk.fused_moe_decode
    E, H, I = N * geo["E"], geo["H"], geo["I"]

    def specs(m, wdt):
        sd = jax.ShapeDtypeStruct
        return (sd((N, 2), jnp.int32), sd((m, H), jnp.bfloat16), sd((m, geo["K"]), jnp.bfloat16), sd((m, geo["K"]), jnp.int32),
                sd((E, H, 2 * I), wdt), sd((E, I, H), wdt), sd((E, 1, 1, 2 * I), jnp.float32), sd((E, 1, 1, H), jnp.float32),
                sd((N * H, 2 * geo["ISP"]), jnp.bfloat16), sd((N * 2 * geo["ISP"],), jnp.float32), sd((N * geo["ISP"], H), jnp.bfloat16),
                sd((N * H,), jnp.float32), sd((1, H), jnp.bfloat16))

    def jx(layer_fn, m, wdt):
        return norm(str(jax.make_jaxpr(program(layer_fn, geo, 384))(*specs(m, wdt))))

    rows, ok = [], True
    for m in (16, 112, 192, 288):
        new8, base8, base8b, new4 = jx(ad._layer, m, F8), jx(ba._layer, m, F8), jx(ba._layer, m, F8), jx(ad._layer, m, F4)
        ident, negc, posc = new8 == base8, base8 == base8b, new8 != new4
        rows.append(f"{m}:ident={ident},neg={negc},pos={posc},len={len(new8)}")
        ok &= ident and negc and posc
        if not ident:
            a, b = new8.splitlines(), base8.splitlines()
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"FP4D-LIVE {FORM} L5 rows {m} first diff line {k}:\n  new  {a[k][:400] if k < len(a) else None}\n  base "
                  f"{b[k][:400] if k < len(b) else None}", flush=True)
    leg("L5", ok, " ".join(rows))


# ---------------------------------------------------------------- L6
def l6():
    calls = []
    saved = ad.arm_fused_moe_decode

    def rec(model, what="model", padding_mask=False, **kw):
        calls.append((what, bool(kw.get("fp4_experts", False))))
        return 1

    import torch

    runner = types.SimpleNamespace(model=torch.nn.Linear(1, 1), drafter=types.SimpleNamespace(draft_model=torch.nn.Linear(1, 1)))
    ad.arm_fused_moe_decode = rec
    try:
        os.environ[ad.FP4_EXPERTS_ENV] = "1"
        ad.arm_runner_models(runner)
        on = list(calls)
        calls.clear()
        os.environ.pop(ad.FP4_EXPERTS_ENV, None)
        ad.arm_runner_models(runner)
        off = list(calls)
    finally:
        ad.arm_fused_moe_decode = saved
        os.environ.pop(ad.FP4_EXPERTS_ENV, None)
    ok = on == [("target model", True), ("draft model", False)] and off == [("target model", False), ("draft model", False)]
    leg("L6", ok, f"flag 1 -> {on}; unset -> {off}")


# ---------------------------------------------------------------- L7
def l7():
    from vllm_torchtpu.compilation import tpu_compiler as tc

    os.environ.pop(ad.FP4_EXPERTS_ENV, None)
    off = tc._tpu_compile_env_factors()
    os.environ[ad.FP4_EXPERTS_ENV] = "1"
    on = tc._tpu_compile_env_factors()
    os.environ.pop(ad.FP4_EXPERTS_ENV, None)
    k = ad.FP4_EXPERTS_ENV
    ok = k not in off and on.get(k) == "1" and {a: b for a, b in on.items() if a != k} == off
    leg("L7", ok, f"unset: key present {k in off}; set: {on.get(k)!r}; other factors equal {ok}")


LEGS = [("L0", l0), ("L1", l1), ("L2", l2), ("L3", l3), ("L4", l4), ("L5", l5), ("L6", l6), ("L7", l7)]
if __name__ == "__main__":
    only = sys.argv[1:] or [n for n, _ in LEGS]
    for name, fn in LEGS:
        if name in only:
            guarded(name, fn)
    v = "PASS" if RESULTS and all(r == 0 for r in RESULTS.values()) and len(RESULTS) == len(only) else "FAIL"
    print(f"FP4D-LIVE {FORM} {v} legs {' '.join(f'{k}={x}' for k, x in RESULTS.items())}", flush=True)
    sys.exit(0 if v == "PASS" else 1)
