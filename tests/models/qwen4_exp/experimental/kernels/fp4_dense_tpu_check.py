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
"""TPU check of the QWEN4_EXP_FP4_DENSE bl-form kernels (run as a script on a
4-chip tpu7x pod: `python3 fp4_dense_tpu_check.py [linear|hc|moe|torch ...]`).

linear: kernels/fp4_linear.fp4_matmul vs x @ dequant(q, s) at the per-rank decode
        shapes, both widen modes, timed against the BF16 XLA dot.
hc:     hc_decode_cmp on FP4 down/up vs the same kernel on the dequantized BF16
        weights (with and without the combine prologue), timed.
moe:    the q38 fused MoE decode kernel on 8 devices with an FP4 shared expert vs
        the dequantized BF16 shared expert (fold and unfolded), plus a must-fail
        control (unit scales).
torch:  the torch side: fp4pc.quant_kn / fp4_dense.quant_rows through
        torch_tpu, and fp4_dense.fp4_linear's FP4 and BF16 buckets.
Prints one `RESULT <json>` line per part; exits non-zero on a failed check.
"""

import json
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
FAIL = []


def check(name, ok, **info):
    if not ok:
        FAIL.append(name)
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, default=str), flush=True)


def codes(y):
    a = jnp.abs(y)
    m = sum(
        (c).astype(jnp.uint8)
        for c in (a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5.0)
    )
    return m + jnp.signbit(y).astype(jnp.uint8) * 8


def pack_last(c):
    """uint8 codes [..., M] -> float4_e2m1fn [..., M] (low nibble = even index)."""
    u = c[..., 0::2] | (c[..., 1::2] << 4)
    return jax.lax.bitcast_convert_type(u, jnp.float4_e2m1fn).reshape(c.shape)


def quant_kn(w):
    """[K, N] -> (fp4 [K, N], s [N]): per-output-channel (column) absmax/6."""
    w = w.astype(jnp.float32)
    s = jnp.max(jnp.abs(w), axis=0) / 6.0
    c = codes(jnp.clip(w / jnp.where(s == 0, 1, s)[None, :], -6, 6))
    return pack_last(c), s, c


def quant_rows(w):
    """[N, K] -> (fp4 [N, K] packed along K, s [N])."""
    w = w.astype(jnp.float32)
    s = jnp.max(jnp.abs(w), axis=1) / 6.0
    c = codes(jnp.clip(w / jnp.where(s == 0, 1, s)[:, None], -6, 6))
    return pack_last(c), s, c


def lut(c):
    v = jnp.asarray(np.concatenate([E2M1, -E2M1]))
    return v[c.astype(jnp.int32)]


def loop_time(f, args, perturb_idx=0, n=100):
    """us per call: f called n times in one jitted fori_loop on perturbed input."""

    def run(*a):
        def body(i, acc):
            b = list(a)
            b[perturb_idx] = (a[perturb_idx].astype(jnp.float32) * (1 + i * 1e-4)).astype(
                a[perturb_idx].dtype
            )
            y = f(*b)
            y0 = y[0] if isinstance(y, (tuple, list)) else y
            return acc + y0[0, 0].astype(jnp.float32)

        return jax.lax.fori_loop(0, n, body, jnp.float32(0))

    g = jax.jit(run)
    g(*args).block_until_ready()
    t0 = time.perf_counter()
    g(*args).block_until_ready()
    return (time.perf_counter() - t0) / n * 1e6


def part_linear():
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.fp4_linear import fp4_matmul

    shapes = {
        "gdn_qkvz": (2560, 2048),
        "gdn_out": (768, 2560),
        "qsa_q": (2560, 1536),
        "qsa_kv": (2560, 256),
        "qsa_o": (768, 2560),
        "qsa_o_group": (3072, 2560),
        "idx_qk": (2560, 640),
        "mtp_fc": (2560, 2560),
        "ple_key": (2560, 10240),
        "ple_value": (2560, 2560),
    }
    ms = (64, 96, 256, 288, 384, 1536)
    key = jax.random.key(0)
    rows = []
    for name, (k, n) in shapes.items():
        kw, kx = jax.random.split(jax.random.fold_in(key, k * 7 + n))
        w = (jax.random.normal(kw, (k, n), jnp.float32) * 0.02).astype(jnp.bfloat16)
        q, s, c = quant_kn(w)
        wq = lut(c) * s[None, :]
        check(
            f"linear/pack_order/{name}",
            bool(jnp.array_equal(q.astype(jnp.float32), lut(c))),
        )
        wb = w  # the served BF16 weight
        for m in ms:
            if name not in ("mtp_fc",) and m == 1536:
                continue
            x = jax.random.normal(jax.random.fold_in(kx, m), (m, k), jnp.float32).astype(
                jnp.bfloat16
            )
            ref = jnp.dot(x.astype(jnp.float32), wq)
            row = {"shape": name, "K": k, "N": n, "M": m}
            for mode in ("e4m3", "bf16"):
                try:
                    f = jax.jit(lambda a, b, cc, mode=mode: fp4_matmul(a, b, cc, mode=mode))
                    y = f(x, q, s).astype(jnp.float32)
                    err = float(jnp.max(jnp.abs(y - ref)) / jnp.max(jnp.abs(ref)))
                    check(f"linear/{name}/M{m}/{mode}", err < 2e-2, rel_err=err)
                    row[f"us_{mode}"] = round(
                        loop_time(lambda a, b, cc, mode=mode: fp4_matmul(a, b, cc, mode=mode), (x, q, s)), 2
                    )
                except Exception as exc:  # report and continue
                    check(f"linear/{name}/M{m}/{mode}", False, error=repr(exc)[:400])
            row["us_bf16_dot"] = round(
                loop_time(
                    lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(
                        jnp.bfloat16
                    ),
                    (x, wb),
                ),
                2,
            )
            row["bytes_bf16"] = k * n * 2
            row["bytes_fp4"] = k * n // 2 + 4 * n
            rows.append(row)
            print("TIME " + json.dumps(row), flush=True)
    print("RESULT linear " + json.dumps(rows), flush=True)


def part_hc():
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.hc_decode_cmp import (
        hc_decode_mix_cmp,
    )

    hc, hidden, lowrank = 4, 2560, 320
    width = hc * hidden
    key = jax.random.key(1)
    ks = jax.random.split(key, 8)
    weight = (jax.random.normal(ks[0], (width,)) * 0.1).astype(jnp.bfloat16)
    down = (jax.random.normal(ks[1], (lowrank, width)) * 0.02).astype(jnp.bfloat16)
    up = (jax.random.normal(ks[2], (width, lowrank)) * 0.05).astype(jnp.bfloat16)
    inject = (jax.random.normal(ks[3], (hc, width)) * 0.02).astype(jnp.bfloat16)
    qd, sd, cd = quant_rows(down)
    qu, su, cu = quant_rows(up)
    down_deq = (lut(cd) * sd[:, None]).astype(jnp.bfloat16)
    up_deq = (lut(cu) * su[:, None]).astype(jnp.bfloat16)
    kw = dict(branches=hc, hidden=hidden, eps=1e-6)
    rows = []
    for t in (64, 256):
        x = jax.random.normal(jax.random.fold_in(ks[4], t), (t, width)).astype(jnp.bfloat16)
        blk = jax.random.normal(jax.random.fold_in(ks[5], t), (t, hidden)).astype(jnp.bfloat16)
        pinj = jax.random.uniform(jax.random.fold_in(ks[6], t), (t, hc), jnp.float32)
        for prologue in (False, True):
            extra = dict(block=blk, prev_injection=pinj) if prologue else {}
            tag = f"hc/T{t}/{'combine' if prologue else 'mix'}"
            try:
                ref = jax.jit(lambda *a: hc_decode_mix_cmp(*a, **kw, **extra))(
                    x, weight, down_deq, up_deq, inject
                )
                got = jax.jit(
                    lambda a, b, c, d, e, f, g: hc_decode_mix_cmp(
                        a, b, c, d, e, down_s=f, up_s=g, **kw, **extra
                    )
                )(x, weight, qd, qu, inject, sd, su)
                errs = []
                for r, g in zip(ref, got):
                    if r is None:
                        continue
                    rf, gf = r.astype(jnp.float32), g.astype(jnp.float32)
                    errs.append(float(jnp.max(jnp.abs(rf - gf)) / (jnp.max(jnp.abs(rf)) + 1e-30)))
                check(tag, max(errs) < 2e-2, rel_errs=errs)
                row = {"T": t, "prologue": prologue}
                row["us_bf16"] = round(
                    loop_time(lambda *a: hc_decode_mix_cmp(*a, **kw, **extra), (x, weight, down, up, inject)), 2
                )
                row["us_fp4"] = round(
                    loop_time(
                        lambda a, b, c, d, e, f, g: hc_decode_mix_cmp(
                            a, b, c, d, e, down_s=f, up_s=g, **kw, **extra
                        ),
                        (x, weight, qd, qu, inject, sd, su),
                    ),
                    2,
                )
                rows.append(row)
                print("TIME " + json.dumps(row), flush=True)
            except Exception as exc:
                check(tag, False, error=repr(exc)[:600])
                traceback.print_exc()
    print("RESULT hc " + json.dumps(rows), flush=True)


def part_moe():
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.fused_moe_decode import (
        kernel as kmod,
    )

    n_dev = 8
    devs = jax.devices()
    if len(devs) < n_dev:
        check("moe/devices", False, have=len(devs))
        return
    H, INTER, IS, E, TOPK, M = 2560, 640, 128, 64, 10, 64
    F8 = jnp.float8_e4m3fn
    mesh = Mesh(np.asarray(devs[:n_dev]), ("d",))
    sh, rep = NamedSharding(mesh, P("d")), NamedSharding(mesh, P())
    rng = np.random.default_rng(0)

    def q8(w, axis):
        s = np.max(np.abs(w), axis=axis, keepdims=True) / 448.0
        return jnp.asarray(w / s).astype(F8), s.astype(np.float32)

    w1, w1s = q8(rng.normal(size=(n_dev, E, H, 2 * INTER)).astype(np.float32) * 0.02, 2)
    w2, w2s = q8(rng.normal(size=(n_dev, E, INTER, H)).astype(np.float32) * 0.02, 2)
    sw1 = jnp.asarray(rng.normal(size=(n_dev, H, 2 * IS)) * 0.02, jnp.float32)
    sw2 = jnp.asarray(rng.normal(size=(n_dev, IS, H)) * 0.02, jnp.float32)
    q1 = [quant_kn(sw1[r]) for r in range(n_dev)]
    q2 = [quant_kn(sw2[r]) for r in range(n_dev)]
    fp4_sw1 = jnp.stack([a[0] for a in q1])
    fp4_s1 = jnp.stack([a[1] for a in q1])[:, None, :]
    fp4_sw2 = jnp.stack([a[0] for a in q2])
    fp4_s2 = jnp.stack([a[1] for a in q2])[:, None, :]
    deq_sw1 = jnp.stack([(lut(a[2]) * a[1][None, :]).astype(jnp.bfloat16) for a in q1])
    deq_sw2 = jnp.stack([(lut(a[2]) * a[1][None, :]).astype(jnp.bfloat16) for a in q2])
    ones1 = jnp.ones((n_dev, 1, 2 * IS), jnp.float32)
    ones2 = jnp.ones((n_dev, 1, H), jnp.float32)
    gate = jnp.asarray(rng.normal(size=(1, H)) * 0.02, jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(M, H)), jnp.bfloat16)
    ids = jnp.asarray(np.stack([rng.choice(n_dev * E, TOPK, replace=False) for _ in range(M)]), jnp.int32)
    tw = jnp.asarray(rng.dirichlet(np.ones(TOPK), size=M), jnp.bfloat16)
    rank = jax.device_put(np.stack([np.arange(n_dev), np.arange(n_dev) * E], 1).astype(np.int32), sh)

    def run(shared, fold):
        def body(rk, a1, a2, a1s, a2s, s1, s1s, s2, s2s, xb, gb, twb, idb):
            common = (xb, a1[0], a2[0], a1s[0][:, :, None, :], a2s[0][:, :, None, :], s1[0])
            if fold:
                return kmod.fused_moe_decode(
                    rk, *common, s1s[0], s2[0], s2s[0], gb, twb, idb,
                    n_ranks=n_dev, expert_start="rank", fold=True, gate_in_kernel=False,
                )[None]
            return kmod.fused_moe_decode(
                rk[0, :1], *common, s1s[0], s2[0], s2s[0], gb.reshape(-1, 1), twb, idb,
                n_ranks=n_dev, expert_start=rk[0, 1],
            )[None]

        args = [rank, *(jax.device_put(a, sh) for a in (w1, w2, w1s, w2s, *shared))]
        args += [jax.device_put(a, rep) for a in (x, gate, tw, ids)]
        f = jax.jit(
            jax.shard_map(body, mesh=mesh, in_specs=(P("d"),) * 9 + (P(),) * 4,
                          out_specs=P("d"), check_vma=False)
        )
        return np.asarray(f(*args).astype(jnp.float32))

    for fold in (False, True):
        tag = f"moe/shared_fp4/{'fold' if fold else 'unfolded'}"
        try:
            ref = run((deq_sw1, ones1, deq_sw2, ones2), fold)
            got = run((fp4_sw1, fp4_s1, fp4_sw2, fp4_s2), fold)
            bad = run((fp4_sw1, ones1, fp4_sw2, ones2), fold)
            err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
            ctrl = float(np.max(np.abs(bad - ref)) / np.max(np.abs(ref)))
            agree = bool(all(np.array_equal(got[0], got[r]) for r in range(n_dev)))
            check(tag, err < 2e-2 and ctrl > 5e-2 and agree, rel_err=err, unit_scale_rel=ctrl, ranks_agree=agree)
        except Exception as exc:
            check(tag, False, error=repr(exc)[:800])
            traceback.print_exc()


def part_torch():
    import torch
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.models.qwen4_exp.experimental import fp4pc
    from vllm_torchtpu.models.qwen4_exp.experimental.fp4_dense import (
        fp4_linear,
        quant_rows,
    )

    dev = torch.device("tpu")
    torch.manual_seed(0)
    for k, n in ((2560, 2048), (768, 2560)):
        w_nk = (torch.randn(n, k) * 0.02).to(torch.bfloat16)
        w_dev = w_nk.to(dev)
        q, s = fp4pc.quant_kn(w_dev.t())
        check(f"torch/quant_kn/{k}x{n}", q.dtype == fp4pc.F4X2 and tuple(q.shape) == (k, n // 2),
              dtype=str(q.dtype), shape=tuple(q.shape))
        wq = fp4pc.dequant_kn(q.cpu(), s.cpu())  # f32 [K, N]
        for m in (64, 384, 2048):
            x = torch.randn(m, k).to(torch.bfloat16)
            y = fp4_linear(x.to(dev), w_dev, q, s, True).cpu().float()
            if m <= 1536:
                ref = x.float() @ wq
                tag = f"torch/fp4_linear/{k}x{n}/M{m}/fp4"
            else:
                ref = x.float() @ w_nk.float().t()
                tag = f"torch/fp4_linear/{k}x{n}/M{m}/bf16_bucket"
            err = float((y - ref).abs().max() / ref.abs().max())
            check(tag, err < 2e-2, rel_err=err)
        qr, sr = quant_rows(w_dev)
        back = fp4pc.values(fp4pc.unpack(qr.cpu())) * sr.cpu()[:, None]
        err = float((back - w_nk.float()).abs().max() / w_nk.float().abs().max())
        check(f"torch/quant_rows/{k}x{n}", tuple(qr.shape) == (n, k // 2) and err < 0.2, rel_err=err)


def part_tune():
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.fp4_linear import (
        fp4_dot_xla,
        fp4_matmul,
    )

    shapes = {"gdn_qkvz": (2560, 2048), "qsa_o": (768, 2560), "mtp_fc": (2560, 2560),
              "ple_key": (2560, 10240), "qsa_o_group": (3072, 2560)}
    key = jax.random.key(5)
    for name, (k, n) in shapes.items():
        w = (jax.random.normal(jax.random.fold_in(key, n), (k, n)) * 0.02).astype(jnp.bfloat16)
        q, s, c = quant_kn(w)
        for m in (64, 256, 384):
            x = jax.random.normal(jax.random.fold_in(key, m), (m, k)).astype(jnp.bfloat16)
            ref = jnp.dot(x.astype(jnp.float32), lut(c) * s[None, :])
            row = {"shape": name, "M": m}
            row["bf16_dot"] = round(loop_time(lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16), (x, w)), 2)
            try:
                y = jax.jit(fp4_dot_xla)(x, q, s).astype(jnp.float32)
                row["xla_fp4_err"] = float(jnp.max(jnp.abs(y - ref)) / jnp.max(jnp.abs(ref)))
                row["xla_fp4"] = round(loop_time(fp4_dot_xla, (x, q, s)), 2)
            except Exception as exc:
                row["xla_fp4"] = repr(exc)[:200]
            for tk in sorted({k, 512, 1024, 2048} & {d for d in (512, 1024, 2048, k) if k % d == 0}):
                for tn in (128, 256, 512, 1024, 2048):
                    if n % tn:
                        continue
                    t = (m, tk, tn)
                    try:
                        f = lambda a, b, cc, t=t: fp4_matmul(a, b, cc, tile=t)
                        y = jax.jit(f)(x, q, s).astype(jnp.float32)
                        e = float(jnp.max(jnp.abs(y - ref)) / jnp.max(jnp.abs(ref)))
                        row[f"k{tk}n{tn}"] = round(loop_time(f, (x, q, s)), 2) if e < 2e-2 else f"err{e:.3f}"
                    except Exception as exc:
                        row[f"k{tk}n{tn}"] = "x:" + repr(exc)[:80]
            print("TUNE " + json.dumps(row), flush=True)


PARTS = {"tune": part_tune, "linear": part_linear, "hc": part_hc, "moe": part_moe, "torch": part_torch}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(PARTS):
        print(f"=== {name}", flush=True)
        try:
            PARTS[name]()
        except Exception as exc:
            check(f"{name}/crash", False, error=repr(exc)[:800])
            traceback.print_exc()
    print("FAILED " + json.dumps(FAIL) if FAIL else "ALL PASS", flush=True)
    sys.exit(1 if FAIL else 0)
