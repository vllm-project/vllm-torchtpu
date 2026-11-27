#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""q38 MOED-3 XCHG living-line CPU dev checks (run by q38_moed3/run_xchg_cpu.sh on a CDK CPU job; 0 TPU chips).

Levers on branch q38-moed2-xchg, all default off, in _forms/b1, b3, d1121 (kernel / adapter / moe_ar_h8 byte-identical across forms):
  ROW-EXIT  FUSED_MOE_DECODE_ROW_EXIT=xla: kernel calls at the all-to-all buckets (>= 64 rows, whole 16-row tiles, not AR2D) take
            DMOE-M's D1a row reduce-scatter exit + an XLA row all-gather (bitwise the flat exchange by construction).
  MFC-AR    VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS=N (+ VLLM_TPU_MOE_DECODE_AR_REDUCE h8 | xla): kernel buckets >= N emit this rank's bf16
            partial (partial_sum, no in-kernel collective) and H8 or an XLA psum reduces it (NB).
  + the AR2D-PAD / AR2D-SPLIT / ROW_RS_2D compile keys (bytes from q38-bfmoe-rsx 56b8d970ef, already in the forms).
Every leg runs in its OWN process with Q38_FORM=<form> (the form gate binds at the first `import vllm_torchtpu`).
Logic credit: MOED-2 q38_moed2/p1pe_cpu_checks.py (structure of ident / env / interp / aot), MOE1P (bench lib, unchanged copy).

  ident <form>          key-off PROGRAM identity: location-normalised jaxpr of the served path (adapter _layer -> kernel wrapper ->
                        pallas_call with the kernel body) of THIS form with every key off, against the BASE path = the 87d0ff36f6 P1
                        form adapter + kernel (fixtures, sha256 349767a8 / a5e2cd3d), rows 64 / 96 / 112 / 192 / 288 x FOLD xla /
                        kernel. Controls: NEG (base twice) identical; SHIFT (base kernel + 7 comment lines) identical; M1 BODY (base
                        kernel + one add) differs. POS_RX (row_exit=xla): differs with -rowrs + all_gather at the all-to-all rows,
                        IDENTICAL to base at 192 (AR2D, not applicable). POS_MFC (ar_h8 xla, N=64): differs, carries _ps + psum.
  env <form>            the off path imports no moe_ar_h8; key parse (ROW_EXIT, MIN_ROWS, REDUCE); moe_ar_h8.config and the adapter's
                        _mfcar_config; the form's compile-cache factors per key (absent when unset, the value when set, every other
                        factor equal); checker controls M2a / M2b / M2c must FAIL.
  interp <form> <rows>  CPU interpreter (8 host devices, IGEO), FOLD xla + kernel per row:
                        RX  (all-to-all rows only) ROW-EXIT on vs off BITWISE, live negative differs, healthy, engaged (engaged line
                            + row-RS trace only on the RX arm); mutant M4 (the row exit's left half doubled) must break bitwise.
                        MFC the partials P (op with an all-gather reducer): PM = bf16(rank-order f32 ftz sum of P) BITWISE the off
                            output at all-to-all rows (the partial is exactly the flat exchange's input), within TOL at AR2D rows;
                            H8 arm (bf16 wire, cap 384, interpreter) BITWISE tp8_hier_all_reduce.reference(P); XLA psum arm (the
                            adapter's own reducer) within TOL of PM; both healthy + engaged; mutant M5 (partial doubled) must
                            break the PM check. TOL = 2^-7 x max|PM| (pre-stated; NB reduce order).
  aot <form> <rows>     deviceless tpu7x:2x2x1 compile (FLASH geometry, one served call) of FOLD xla / kernel x {off, RX, MFC-xla,
                        MFC-h8 (cap 384)}: every arm compiles, every fused-MoE kernel name carries exactly the expected tags, the
                        expected collective / H8 kernel is in the HLO, engaged lines exactly on the arms that apply.
Each leg prints one XCHG_CPU_<LEG> <form> ... -> PASS|FAIL line; exit 0 iff it passes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
ROWS = (64, 96, 112, 192, 288)
KEYS = ("FUSED_MOE_DECODE_KERNEL_PRIME_EARLY", "FUSED_MOE_DECODE_KERNEL_AR2D_PAD", "FUSED_MOE_DECODE_KERNEL_AR2D_SPLIT",
        "FUSED_MOE_DECODE_KERNEL_ROW_RS_2D", "FUSED_MOE_DECODE_ROW_EXIT", "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS",
        "VLLM_TPU_MOE_DECODE_AR_REDUCE", "VLLM_TPU_DECODE_TP_AR", "VLLM_TPU_DECODE_TP_AR_MAX_ROWS")
RX_ENV = "FUSED_MOE_DECODE_ROW_EXIT"
MIN_ENV = "VLLM_TPU_MOE_DECODE_AR_H8_MIN_ROWS"
RED_ENV = "VLLM_TPU_MOE_DECODE_AR_REDUCE"
# the XCHG forms' files (also pinned by PINS_XCHG)
WANT_KERNEL = "cfc0ccf385a203cbd8a9a29eb6baefc5eefe07ea512502433b0f2bc7135c47a9"
WANT_ADAPTER = "6c4242b4c0fd932df9ba083fa68d81b29446ee672c071b9da5e7a74ca5df7f51"
WANT_MOEARH8 = "66f651941444378582f887594fa0046328a0c0e03e38ff5492f2233c39b88e15"
LOC = re.compile(r"[^\s'\"(),=\[\]{}]*\.py(?::\d+)?(?::\d+)?")
ADDR = re.compile(r" at 0x[0-9a-f]+")
MODNAME = re.compile(r"q38_moed3_(?:base|shift|body|m4|m5)_(?:kernel|adapter)")
RX_HEAD = "q38 MOED-2 ROW-EXIT engaged for "
MFC_HEAD = "q38 MFC-AR engaged for "
KN = re.compile(r"fused_moe_decode_fold(_ps)?-e_(\d+)-m_(\d+)-h_(\d+)-i_(\d+)-is_(\d+)(?:_bf16)?-n_(\d+)-buffers_(\d+)"
                r"((?:-(?:ib_\d+|rb_\d+|rt_\d+|rl_[a-z]+|sa|pp|ar2d|vr|pe|ap|as|rowrs2d|rowrs))*)")
AG = re.compile(r"\ball-gather(?:-start)?\(")
AR = re.compile(r"\ball-reduce(?:-start)?\(")
M1_ANCHOR = "    acc_ref[...] = jnp.zeros((m, h), jnp.float32)\n"
M4_ANCHOR = "                out_ref[:ln, :half] = left.astype(out_ref.dtype)\n"
M4_REPL = "                out_ref[:ln, :half] = (left + left).astype(out_ref.dtype)\n"
M5_ANCHOR = "        out_ref[...] = acc_ref[...].astype(out_ref.dtype)\n        return\n"
M5_REPL = "        out_ref[...] = (acc_ref[...] * 2.0).astype(out_ref.dtype)\n        return\n"
CFG_X = (64, "xla", (), 0)


def norm(txt: str) -> str:
    return MODNAME.sub("<mod>", ADDR.sub(" at <addr>", LOC.sub("<loc>", txt)))


def sha256_file(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(name, path, text=None):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    if text is None:
        spec.loader.exec_module(m)
    else:
        exec(compile(text, path, "exec"), m.__dict__)  # noqa: S102  fixture / mutant copies only (CPU dev check)
    sys.modules[name] = m
    return m


def bench():
    sys.path.insert(0, HERE)
    import moe1p_bench_lib as tb
    return tb


def ktags(mm) -> list:
    """Tags of one fused-MoE kernel name match: its '-' suffix tags, then 'ps' for the partial exit."""
    return [t for t in mm[9].split("-") if t] + (["ps"] if mm[1] else [])


def rx_applies(tb, rows: int) -> bool:
    return rows % 16 == 0 and rows >= 64 and not tb.ar2d_expected(rows)


def want_tags(tb, rows: int, arm: str) -> list:
    routed = list(tb.ROUTED_TAGS) if tb.routed_expected(rows) else []
    ar2d = tb.ar2d_expected(rows)
    if arm.startswith("mfc"):
        return routed + ["ps"]
    if arm == "rx" and rx_applies(tb, rows):
        return routed + ["rowrs"]
    return routed + (["ar2d"] if ar2d else [])


class _Grab(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, rec):
        try:
            self.lines.append(rec.getMessage())
        except Exception:  # noqa: BLE001
            self.lines.append(str(rec.msg))


def capture(logger, fn, *args):
    """fn(*args) with every INFO line of logger captured (trace-time lines of the adapter)."""
    g = _Grab()
    lvl = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(g)
    try:
        out = fn(*args)
    finally:
        logger.removeHandler(g)
        logger.setLevel(lvl)
    return out, list(g.lines)


def setenv(k, v):
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v


def form_modules(form: str):
    """Import the form's kernel + adapter (vllm_torchtpu first, before jax) and prove they ARE the XCHG form files."""
    got = os.environ.get("Q38_FORM", "").strip()
    if got != form:
        raise SystemExit(f"XCHG_FORM {form} FAIL: Q38_FORM={got!r} (the body sets it per process)")
    set_keys = [k for k in KEYS if os.environ.get(k, "").strip()]
    if set_keys:
        raise SystemExit(f"XCHG_FORM {form} FAIL: {set_keys} set in the environment (the arms pass their options per call)")
    import vllm_torchtpu  # noqa: F401  the form gate binds here
    from vllm_torchtpu.kernels.experimental.fused_moe_decode import fused_moe_decode_kernel as kmod
    from vllm_torchtpu.layers.adapter import fused_moe_decode as adapter

    tag = f"/_forms/{form}/vllm_torchtpu/"
    kf, af = os.path.realpath(kmod.__file__), os.path.realpath(adapter.__file__)
    ks, as_ = sha256_file(kf), sha256_file(af)
    body_is = adapter._kernel_body is kmod.fused_moe_decode
    ok = tag in kf and tag in af and body_is and ks == WANT_KERNEL and as_ == WANT_ADAPTER
    print(f"XCHG_FORM {form} kernel {kf} sha256 {ks[:16]} adapter {af} sha256 {as_[:16]} body_is_kernel {body_is} -> "
          f"{'ok' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        raise SystemExit(f"XCHG_FORM {form} FAIL: not the XCHG form files")
    return kmod, adapter


def leg_ident(form: str) -> int:
    kmod, adapter = form_modules(form)
    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    tb = bench()
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    pltpu.get_tpu_info = lambda: info
    kpath = os.path.join(FIX, "base_fused_moe_decode_kernel.py")
    apath = os.path.join(FIX, "base_adapter_fused_moe_decode.py")
    with open(kpath) as f:
        ktext = f.read()
    if ktext.count(M1_ANCHOR) != 1:
        print(f"XCHG_CPU_IDENT {form} FAIL (body-mutant anchor not found once)")
        return 1
    mods = {"base": load("q38_moed3_base_kernel", kpath),
            "shift": load("q38_moed3_shift_kernel", kpath, "# shift\n" * 7 + ktext),
            "body": load("q38_moed3_body_kernel", kpath, ktext.replace(M1_ANCHOR, M1_ANCHOR.rstrip("\n") + " + 0.0\n"))}
    for m in mods.values():
        m._vmem_capacity = lambda: info.vmem_capacity_bytes
    kmod._vmem_capacity = lambda: info.vmem_capacity_bytes
    base_ad = load("q38_moed3_base_adapter", apath)
    devs = jax.devices()
    assert len(devs) >= tb.N, f"need {tb.N} host devices, got {len(devs)}"
    mesh = Mesh(devs[:tb.N], ("d",))
    geo = tb.FLASH
    names = ("rank", "x", "tw", "ti") + tb.MSC_W

    def jaxpr_of(layer_fn, kbody, rows, fold, extra=None):
        sp = tb.msc_specs(geo, rows)
        args = [jax.ShapeDtypeStruct(sp[k][0], sp[k][1]) for k in names]
        kw = dict(tb.SERVED, fold=fold)
        kw.update(extra or {})
        mod = sys.modules[layer_fn.__module__]
        saved = mod._kernel_body
        mod._kernel_body = kbody
        try:
            def body(rank, x, tw, ti, *W):
                return layer_fn(rank, x, *W[:-1], W[-1], tw, ti, **kw)[None]
            f = jax.shard_map(body, mesh=mesh, in_specs=tuple(sp[k][2] for k in names), out_specs=P("d"), check_vma=False)
            return norm(str(jax.make_jaxpr(f)(*args)))
        finally:
            mod._kernel_body = saved

    bad, n = 0, 0
    for rows in ROWS:
        for fold in ("xla", "kernel"):
            n += 1
            try:
                base = jaxpr_of(base_ad._layer, mods["base"].fused_moe_decode, rows, fold)
                new = jaxpr_of(adapter._layer, kmod.fused_moe_decode, rows, fold)
                neg = jaxpr_of(base_ad._layer, mods["base"].fused_moe_decode, rows, fold)
                shift = jaxpr_of(base_ad._layer, mods["shift"].fused_moe_decode, rows, fold)
                body = jaxpr_of(base_ad._layer, mods["body"].fused_moe_decode, rows, fold)
                rx = jaxpr_of(adapter._layer, kmod.fused_moe_decode, rows, fold, {"row_exit": "xla"})
                mfc = jaxpr_of(adapter._layer, kmod.fused_moe_decode, rows, fold, {"ar_h8": CFG_X})
                app = rx_applies(tb, rows)
                has_k = "fused_moe_decode_fold-" in new and "pallas_call" in new
                r = {"NEW==BASE": new == base, "NEG": neg == base, "SHIFT_same": shift == base, "M1_BODY_differs": body != base,
                     "kernel_in_jaxpr": has_k,
                     "POS_RX": (rx != base and "-rowrs" in rx and "all_gather" in rx and "-rowrs" not in new) if app
                     else rx == base,
                     "POS_MFC": mfc != base and "fused_moe_decode_fold_ps-" in mfc and "psum" in mfc and "_ps-" not in new}
                ok = all(r.values())
                first = ""
                if new != base:
                    a, b = new.split("\n"), base.split("\n")
                    i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                    first = (f" first diff line {i}: new {a[i][:160] if i < len(a) else None!r} "
                             f"base {b[i][:160] if i < len(b) else None!r}")
                print(f"XCHG_IDENT {form} rows {rows} fold {fold} rx_applies {app}: {r} jaxpr_lines {new.count(chr(10))}{first}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"XCHG_IDENT {form} rows {rows} fold {fold} ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
            bad += not ok
    ok = not bad and n == 2 * len(ROWS)
    print(f"XCHG_CPU_IDENT {form} {n - bad}/{n} -> {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def factors_check(fn, key: str, val: str, base=None) -> tuple:
    """(ok, detail): with `base` env set, fn() without `key` must not carry it; with key = val it must carry val and every other
    factor must be equal."""
    base = dict(base or {})
    saved = {k: os.environ.get(k) for k in set(base) | {key}}
    try:
        for k, v in base.items():
            os.environ[k] = v
        os.environ.pop(key, None)
        off = fn()
        os.environ[key] = val
        on = fn()
    finally:
        for k, v in saved.items():
            setenv(k, v)
    others = {k: v for k, v in on.items() if k != key} == off
    ok = key not in off and on.get(key) == val and others
    return ok, f"unset has key {key in off}, set value {on.get(key)!r}, others equal {others}"


def leg_env(form: str) -> int:
    pre = sorted(k for k in sys.modules if k.endswith("moe_ar_h8"))
    kmod, adapter = form_modules(form)
    bad = 0
    from vllm_torchtpu.compilation import tpu_compiler

    tag = f"/_forms/{form}/vllm_torchtpu/"
    if tag not in os.path.realpath(tpu_compiler.__file__):
        print(f"XCHG_ENV {form} tpu_compiler from {tpu_compiler.__file__}: not the form's")
        bad += 1
    f0 = tpu_compiler._tpu_compile_env_factors()
    cfg0 = adapter._mfcar_config(None)
    imported = sorted(k for k in sys.modules if k.endswith("moe_ar_h8"))
    ok = cfg0 is None and not imported and not pre
    print(f"XCHG_ENV {form} off path: _mfcar_config {cfg0} moe_ar_h8 modules before {pre} after {imported} -> "
          f"{'ok' if ok else 'BAD'}")
    bad += not ok
    if adapter.ROW_EXIT_ENV != RX_ENV:
        print(f"XCHG_ENV {form} key name {adapter.ROW_EXIT_ENV!r} != {RX_ENV}")
        bad += 1
    for val, want in ((None, ""), ("", ""), ("0", ""), ("xla", "xla"), (" xla ", "xla"), ("1", "raise"), ("XLA", "raise"),
                      ("true", "raise")):
        setenv(RX_ENV, val)
        try:
            got = adapter.row_exit_mode()
        except ValueError:
            got = "raise"
        print(f"XCHG_ENV {form} parse {RX_ENV}={val!r} -> {got!r} (want {want!r})")
        bad += got != want
    setenv(RX_ENV, None)
    from vllm_torchtpu.kernels.collectives import moe_ar_h8 as mah

    mf = os.path.realpath(mah.__file__)
    ms = sha256_file(mf)
    ok = tag in mf and ms == WANT_MOEARH8
    print(f"XCHG_ENV {form} moe_ar_h8 {mf} sha256 {ms[:16]} -> {'ok' if ok else 'MISMATCH'}")
    bad += not ok
    for val, want in ((None, 0), ("", 0), ("64", 64), (" 256 ", 256), ("16", 16), ("0", "raise"), ("65", "raise"),
                      ("272", "raise"), ("x", "raise")):
        setenv(MIN_ENV, val)
        try:
            got = mah.min_rows()
        except ValueError:
            got = "raise"
        print(f"XCHG_ENV {form} parse {MIN_ENV}={val!r} -> {got!r} (want {want!r})")
        bad += got != want
    setenv(MIN_ENV, None)
    for val, want in ((None, "h8"), ("", "h8"), ("h8", "h8"), ("xla", "xla"), ("psum", "raise")):
        setenv(RED_ENV, val)
        try:
            got = mah.reducer()
        except ValueError:
            got = "raise"
        print(f"XCHG_ENV {form} parse {RED_ENV}={val!r} -> {got!r} (want {want!r})")
        bad += got != want
    setenv(RED_ENV, None)

    import types

    import numpy as np

    class _Mesh:
        devices = np.array([types.SimpleNamespace(id=i) for i in range(8)], dtype=object)

    pairs8 = ((0, 1), (2, 3), (4, 5), (6, 7))
    cases = (
        ("h8 without TP_AR raises", {MIN_ENV: "64"}, lambda: mah.config(tuple(range(8))), "raise"),
        ("xla config", {MIN_ENV: "64", RED_ENV: "xla"}, lambda: mah.config(()), (64, "xla", (), 0)),
        ("h8 config", {MIN_ENV: "64", "VLLM_TPU_DECODE_TP_AR": "h8", "VLLM_TPU_DECODE_TP_AR_MAX_ROWS": "384"},
         lambda: mah.config(tuple(range(8))), (64, "bf16", pairs8, 384)),
        ("adapter h8 config", {MIN_ENV: "64", "VLLM_TPU_DECODE_TP_AR": "h8", "VLLM_TPU_DECODE_TP_AR_MAX_ROWS": "384"},
         lambda: adapter._mfcar_config(_Mesh()), (64, "bf16", pairs8, 384)),
        ("adapter xla config", {MIN_ENV: "64", RED_ENV: "xla"}, lambda: adapter._mfcar_config(_Mesh()), (64, "xla", (), 0)),
        ("engaged xla 64", {}, lambda: (mah.engaged(64, 2560, np.dtype("float32"), (64, "xla", (), 0)),
                                        mah.engaged(48, 2560, np.dtype("float32"), (64, "xla", (), 0))), (True, False)),
    )
    for nm, env, fn, want in cases:
        saved = {k: os.environ.get(k) for k in KEYS}
        try:
            for k in KEYS:
                os.environ.pop(k, None)
            for k, v in env.items():
                os.environ[k] = v
            try:
                got = fn()
            except (RuntimeError, ValueError):
                got = "raise"
        finally:
            for k, v in saved.items():
                setenv(k, v)
        print(f"XCHG_ENV {form} {nm}: {got!r} (want {want!r})")
        bad += got != want
    fx = tpu_compiler._tpu_compile_env_factors
    for key, val, base in ((RX_ENV, "xla", None), ("FUSED_MOE_DECODE_KERNEL_AR2D_PAD", "1", None),
                           ("FUSED_MOE_DECODE_KERNEL_AR2D_SPLIT", "1", None), ("FUSED_MOE_DECODE_KERNEL_ROW_RS_2D", "1", None),
                           ("FUSED_MOE_DECODE_KERNEL_PRIME_EARLY", "1", None), (MIN_ENV, "64", None),
                           (RED_ENV, "xla", {MIN_ENV: "64"})):
        try:
            ok, det = factors_check(fx, key, val, base)
        except Exception as e:  # noqa: BLE001
            ok, det = False, f"ERROR {type(e).__name__}: {str(e)[:300]}"
        print(f"XCHG_ENV {form} compile factors {key}={val!r} (base {base}): {det} -> {'ok' if ok else 'MISMATCH'}")
        bad += not ok
    setenv(RED_ENV, "xla")
    try:
        f_red_only = fx()
    finally:
        setenv(RED_ENV, None)
    ok = f_red_only == f0 and fx() == f0
    print(f"XCHG_ENV {form} compile factors {RED_ENV} alone (MFC off) unchanged {f_red_only == f0}, all unset again {fx() == f0}"
          f" -> {'ok' if ok else 'MISMATCH'}")
    bad += not ok
    k = RX_ENV
    fakes = {"M2a_key_always": lambda: {"A": 1, k: os.environ.get(k, "")},
             "M2b_key_never": lambda: {"A": 1},
             "M2c_other_moves": lambda: ({"A": 2, k: os.environ[k]} if os.environ.get(k) else {"A": 1})}
    killed = 0
    for nm, fn in fakes.items():
        ok, det = factors_check(fn, k, "xla")
        killed += not ok
        print(f"XCHG_ENV {form} control {nm}: {det} -> {'killed' if not ok else 'SURVIVED'}")
    bad += killed != len(fakes)
    print(f"XCHG_CPU_ENV {form} controls {killed}/{len(fakes)} killed -> {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    return 0 if not bad else 1


def leg_interp(form: str, rows_list) -> int:
    import functools
    import warnings

    import numpy as np

    kmod, adapter = form_modules(form)
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from vllm_torchtpu.kernels.collectives import moe_ar_h8 as mah
    from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8

    tb = bench()
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    pltpu.get_tpu_info = lambda: info
    kmod._vmem_capacity = lambda: info.vmem_capacity_bytes
    with open(kmod.__file__) as f:
        ktext = f.read()
    if ktext.count(M4_ANCHOR) != 1 or ktext.count(M5_ANCHOR) != 1:
        print(f"XCHG_CPU_INTERP {form} FAIL (M4 anchor x{ktext.count(M4_ANCHOR)}, M5 anchor x{ktext.count(M5_ANCHOR)}; want 1 each)")
        return 1
    m4 = load("q38_moed3_m4_kernel", kmod.__file__, ktext.replace(M4_ANCHOR, M4_REPL))
    m5 = load("q38_moed3_m5_kernel", kmod.__file__, ktext.replace(M5_ANCHOR, M5_REPL))
    m4._vmem_capacity = m5._vmem_capacity = lambda: info.vmem_capacity_bytes
    devs = jax.devices()
    by_id = {d.id: d for d in devs}
    if len(by_id) < tb.N:
        print(f"XCHG_CPU_INTERP {form} FAIL (need {tb.N} host devices, got {len(by_id)})")
        return 1
    order = tb.ENGINE_ORDER if all(i in by_id for i in tb.ENGINE_ORDER) else tuple(range(tb.N))
    mesh = Mesh(np.array([by_id[i] for i in order]), ("d",))
    geo = tb.IGEO
    W = tb.msc_weights(mesh, geo, 0)
    wargs = tuple(W[k] for k in tb.MSC_W)
    names = ("rank", "x", "tw", "ti") + tb.MSC_W
    served = adapter._kernel_body
    cfg_h = (64, "bf16", h8.DEFAULT_PAIRS, 384)

    def gather_reduce(out, cfg):
        return lax.all_gather(out, "d")

    def h8_reduce(out, cfg):
        return mah.reduce_partial(out, axis="d", cfg=cfg, interpret=True)

    def operands(rows, perturb):
        vals = tb.host_operands(geo, rows, tb.N_EQ_I, 0)
        if perturb:
            twp = np.array(vals["tw"], np.float32, copy=True)
            twp[rows - 3, 0] *= 2.0
            vals = dict(vals, tw=twp)
        sp = tb.msc_specs(geo, rows)
        ops = {k: jax.device_put(jnp.asarray(v, sp[k][1]), NamedSharding(mesh, sp[k][2])) for k, v in vals.items()}
        return tuple(ops[k] for k in ("rank", "x", "tw", "ti")) + wargs

    def run(kbody, rows, fold, extra, args, reduce=None):
        kw = dict(tb.SERVED, fold=fold)
        kw.update(extra)
        sp = tb.msc_specs(geo, rows)

        def body(rank, x, tw, ti, *Wt):
            return adapter._layer(rank, x, *Wt[:-1], Wt[-1], tw, ti, **kw)[None]

        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(sp[k][2] for k in names), out_specs=P("d"),
                                  check_vma=False))
        saved_k, saved_r = adapter._kernel_body, adapter._mfcar_reduce
        adapter._kernel_body = functools.partial(kbody, interpret=True)
        if reduce is not None:
            adapter._mfcar_reduce = reduce
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                comp, lines = capture(adapter.logger, lambda *a: f.lower(*a).compile(), *args)
        finally:
            adapter._kernel_body, adapter._mfcar_reduce = saved_k, saved_r
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = np.asarray(jax.device_get(comp(*args))).astype(np.float32)
        txt = comp.as_text()
        found = list(KN.finditer(txt))
        tags = sorted({t for mm in found for t in ktags(mm)})
        return out, lines, tags, len(found)

    def healthy(o):
        return bool(all(np.array_equal(tb._bits(o[0]), tb._bits(o[i])) for i in range(tb.N))) and bool(np.isfinite(o).all())

    def pm_model(pp):
        acc = np.asarray(pp[0], np.float32)
        for s in range(1, pp.shape[0]):
            acc = h8._add(acc, np.asarray(pp[s], np.float32), True)
        return h8._bf16_round(acc)

    def pm_check(off0, pp, strict):
        pm = pm_model(pp)
        if strict:
            c = tb.bitcmp(off0, pm)
            return bool(c["bitwise"]), f"PM bitwise {c['bitwise']} diff {c['n_bits_diff']} of {c['n_elems']}", pm
        tol = 2.0 ** -7 * float(np.max(np.abs(pm)))
        err = float(np.max(np.abs(off0 - pm)))
        return err <= tol and tol > 0, f"PM max_err {err:.3e} tol {tol:.3e}", pm

    bad, cells, kills, kill_cells = 0, 0, 0, 0
    for rows in rows_list:
        a0, a1 = operands(rows, False), operands(rows, True)
        app = rx_applies(tb, rows)
        for fold in ("xla", "kernel"):
            cells += 1
            ok = True
            try:
                off, l_off, t_off, n_off = run(served, rows, fold, {}, a0)
                off_ok = healthy(off) and not any(ln.startswith(RX_HEAD) or ln.startswith(MFC_HEAD) for ln in l_off) \
                    and "rowrs" not in t_off and "ps" not in t_off
                print(f"XCHG_INTERP {form} rows {rows} fold {fold} OFF: healthy {healthy(off)} kernels {n_off} tags {t_off} -> "
                      f"{'ok' if off_ok else 'BAD'}", flush=True)
                ok = ok and off_ok
                if app:
                    rx, l_rx, t_rx, n_rx = run(served, rows, fold, {"row_exit": "xla"}, a0)
                    neg, _, _, _ = run(served, rows, fold, {"row_exit": "xla"}, a1)
                    bw = tb.bitcmp(off, rx)
                    nd = tb.bitcmp(off, neg)["n_bits_diff"]
                    eng = (f"{RX_HEAD}{rows} tokens" in l_rx and any("row-RS exit" in ln for ln in l_rx)
                           and not any("row-RS exit" in ln for ln in l_off))
                    tag_ok = (n_rx == 0 and n_off == 0) or ("rowrs" in t_rx and "rowrs" not in t_off)
                    r_ok = bool(bw["bitwise"]) and nd > 0 and healthy(rx) and eng and tag_ok
                    print(f"XCHG_INTERP {form} rows {rows} fold {fold} RX: bitwise {bw['bitwise']} diff {bw['n_bits_diff']} of "
                          f"{bw['n_elems']} negative_diff {nd} healthy {healthy(rx)} engaged {eng} tags {t_rx} (names {n_rx}) -> "
                          f"{'ok' if r_ok else 'BAD'}", flush=True)
                    ok = ok and r_ok
                    try:
                        mo, _, _, _ = run(m4.fused_moe_decode, rows, fold, {"row_exit": "xla"}, a0)
                        md = tb.bitcmp(off, mo)
                        k = not md["bitwise"]
                        how = f"bitwise {md['bitwise']} diff {md['n_bits_diff']}"
                    except Exception as e:  # noqa: BLE001
                        k, how = True, f"crashed {type(e).__name__}: {str(e)[:300]}"
                    kill_cells += 1
                    kills += k
                    print(f"XCHG_INTERP {form} rows {rows} fold {fold} mutant M4 (row exit left half doubled): {how} -> "
                          f"{'killed' if k else 'SURVIVED'}", flush=True)
                gp, l_g, t_g, n_g = run(served, rows, fold, {"ar_h8": CFG_X}, a0, reduce=gather_reduce)
                pp = gp[0]
                p_ok, p_det, pm = pm_check(off[0], pp, app)
                ph, l_h, t_h, n_h = run(served, rows, fold, {"ar_h8": cfg_h}, a0, reduce=h8_reduce)
                href = h8.reference(pp, h8.DEFAULT_PAIRS, "bf16")
                hb = tb.bitcmp(href, ph[0])
                px, l_x, t_x, n_x = run(served, rows, fold, {"ar_h8": CFG_X}, a0)
                tol = 2.0 ** -7 * float(np.max(np.abs(pm)))
                xerr = float(np.max(np.abs(px[0] - pm)))
                xb = tb.bitcmp(pm, px[0])
                mline = f"{MFC_HEAD}{rows} tokens:"
                e_h = any(ln.startswith(mline) for ln in l_h) and any("partial exit (MFC-AR)" in ln for ln in l_h)
                e_x = any(ln.startswith(mline) for ln in l_x) and any("partial exit (MFC-AR)" in ln for ln in l_x)
                tg_ok = all((n == 0 and n_off == 0) or "ps" in t for n, t in ((n_g, t_g), (n_h, t_h), (n_x, t_x)))
                m_ok = (p_ok and bool(hb["bitwise"]) and healthy(ph) and healthy(px) and healthy(gp) and xerr <= tol and tol > 0
                        and e_h and e_x and tg_ok)
                print(f"XCHG_INTERP {form} rows {rows} fold {fold} MFC: {p_det} ({'strict' if app else 'tol, AR2D row'}); H8 vs "
                      f"reference bitwise {hb['bitwise']} diff {hb['n_bits_diff']}; XLA psum max_err {xerr:.3e} tol {tol:.3e} "
                      f"(bits diff {xb['n_bits_diff']} of {xb['n_elems']}); healthy g {healthy(gp)} h {healthy(ph)} x "
                      f"{healthy(px)}; engaged h {e_h} x {e_x}; tags g {t_g} h {t_h} x {t_x} -> {'ok' if m_ok else 'BAD'}",
                      flush=True)
                ok = ok and m_ok
                try:
                    g5, _, _, _ = run(m5.fused_moe_decode, rows, fold, {"ar_h8": CFG_X}, a0, reduce=gather_reduce)
                    k5_ok, k5_det, _ = pm_check(off[0], g5[0], app)
                    k = not k5_ok
                    how = k5_det
                except Exception as e:  # noqa: BLE001
                    k, how = True, f"crashed {type(e).__name__}: {str(e)[:300]}"
                kill_cells += 1
                kills += k
                print(f"XCHG_INTERP {form} rows {rows} fold {fold} mutant M5 (partial doubled): {how} -> "
                      f"{'killed' if k else 'SURVIVED'}", flush=True)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"XCHG_INTERP {form} rows {rows} fold {fold} ERROR {type(e).__name__}: {str(e)[:900]}", flush=True)
            bad += not ok
    ok = not bad and cells == 2 * len(rows_list) and kill_cells > 0 and kills == kill_cells
    print(f"XCHG_CPU_INTERP {form} rows {list(rows_list)} cells ok {cells - bad}/{cells} mutants killed {kills}/{kill_cells} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 1


def leg_aot(form: str, rows: int) -> int:
    kmod, adapter = form_modules(form)
    import jax
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import numpy as np

    from vllm_torchtpu.kernels.collectives import tp8_ar_decode_fn as ar
    from vllm_torchtpu.kernels.collectives import tp8_hier_all_reduce as h8

    tb = bench()
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    pltpu.get_tpu_info = lambda: info
    kmod._vmem_capacity = lambda: info.vmem_capacity_bytes
    devs = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    by_id = {d.id: d for d in devs}
    if len(by_id) < tb.N:
        print(f"XCHG_CPU_AOT {form} FAIL (topology has {len(by_id)} devices)")
        return 1
    order = tb.ENGINE_ORDER if all(i in by_id for i in tb.ENGINE_ORDER) else tuple(range(tb.N))
    mesh = Mesh(np.array([by_id[i] for i in order]), ("d",))
    ids = tuple(int(d.id) for d in mesh.devices.flat)
    try:
        pairs, psrc = ar.pairs_from_device_ids(ids), "device ids"
    except RuntimeError as e:
        pairs, psrc = h8.DEFAULT_PAIRS, f"default ({str(e)[:120]})"
    cfg_h = (64, "bf16", pairs, 384)
    print(f"XCHG_AOT {form} mesh ids {ids} H8 pairs {pairs} from {psrc}", flush=True)
    geo = tb.FLASH
    names = ("rank", "x", "tw", "ti") + tb.MSC_W
    app = rx_applies(tb, rows)
    arms = (("off", {}), ("rx", {"row_exit": "xla"}), ("mfcx", {"ar_h8": CFG_X}), ("mfch", {"ar_h8": cfg_h}))
    bad, n = 0, 0
    for fold in ("xla", "kernel"):
        n_ag0 = n_ar0 = None
        for arm, extra in arms:
            n += 1
            kw = dict(tb.SERVED, fold=fold)
            kw.update(extra)
            try:
                with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
                    sp = tb.msc_specs(geo, rows)
                    argv_ = [jax.ShapeDtypeStruct(sp[k][0], sp[k][1], sharding=NamedSharding(mesh, sp[k][2])) for k in names]

                    def body(rank, x, tw, ti, *Wt):
                        return adapter._layer(rank, x, *Wt[:-1], Wt[-1], tw, ti, **kw)[None]

                    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(sp[k][2] for k in names), out_specs=P("d"),
                                              check_vma=False))
                    low, lines = capture(adapter.logger, f.lower, *argv_)
                    txt = low.compile().as_text()
                kern = sorted({mm[0] for mm in KN.finditer(txt)})
                got = [ktags(KN.match(nm)) for nm in kern]
                want = want_tags(tb, rows, arm)
                rows_ok = all(int(KN.match(nm)[3]) == rows for nm in kern)
                tags_ok = bool(kern) and rows_ok and all(g == want for g in got)
                n_ag, n_ar = len(AG.findall(txt)), len(AR.findall(txt))
                if arm == "off":
                    n_ag0, n_ar0 = n_ag, n_ar
                rxl = [ln for ln in lines if ln.startswith(RX_HEAD)]
                mfl = [ln for ln in lines if ln.startswith(MFC_HEAD)]
                if arm == "rx" and app:
                    c_ok = n_ag > (n_ag0 or 0) and rxl == [f"{RX_HEAD}{rows} tokens"] and not mfl
                elif arm == "rx":
                    c_ok = not rxl and not mfl and n_ag == n_ag0 and n_ar == n_ar0
                elif arm == "mfcx":
                    c_ok = n_ar > (n_ar0 or 0) and bool(mfl) and all(ln.startswith(f"{MFC_HEAD}{rows} tokens:") for ln in mfl) \
                        and not rxl
                elif arm == "mfch":
                    c_ok = "tp8_hier_all_reduce" in txt and bool(mfl) \
                        and all(ln.startswith(f"{MFC_HEAD}{rows} tokens:") for ln in mfl) and not rxl
                else:
                    c_ok = not rxl and not mfl and "tp8_hier_all_reduce" not in txt
                ok = tags_ok and c_ok
                print(f"XCHG_AOT {form} rows {rows} fold {fold} arm {arm}: compiled True kernels {len(kern)} tags {got} want "
                      f"{want} all-gather {n_ag} all-reduce {n_ar} h8 {'tp8_hier_all_reduce' in txt} rx_lines {len(rxl)} "
                      f"mfc_lines {len(mfl)} hlo_sha {hashlib.sha256(txt.encode()).hexdigest()[:16]} -> {'ok' if ok else 'BAD'}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"XCHG_AOT {form} rows {rows} fold {fold} arm {arm}: ERROR {type(e).__name__}: {str(e)[:1200]}", flush=True)
            bad += not ok
    want_n = 2 * len(arms)
    print(f"XCHG_CPU_AOT {form} rows {rows} {n - bad}/{n} -> {'PASS' if not bad and n == want_n else 'FAIL'}", flush=True)
    return 0 if not bad and n == want_n else 1


def main():
    if len(sys.argv) < 3:
        print("usage: xchg_cpu_checks.py ident|env <form> | interp <form> <rows,rows> | aot <form> <rows>")
        return 2
    leg, form = sys.argv[1], sys.argv[2]
    if form not in ("b1", "b3", "d1121"):
        print(f"XCHG form {form!r} not built")
        return 2
    if leg == "ident":
        return leg_ident(form)
    if leg == "env":
        return leg_env(form)
    if leg == "interp":
        return leg_interp(form, tuple(int(v) for v in sys.argv[3].split(",")))
    if leg == "aot":
        return leg_aot(form, int(sys.argv[3]))
    print(f"unknown leg {leg!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
