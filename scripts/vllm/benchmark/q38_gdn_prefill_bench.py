#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbench of the Qwen3.8-Flash prefill GDN kernel (fused_conv1d_gdn_per_seq_b1_c64)
under the VLLM_TPU_GDN_PREFILL_* variants, one TensorCore, in one process.

The call is the PP8 prefill rank's per-layer PER_SEQ call (Q38_FORM=b1): 16 kq heads,
48 value heads, head dims 128, conv dim 10240, kernel 4, bf16 2D qkv rows taken as the
q|k|v columns of the [tokens, 16384] qkvz projection (VLLM_TPU_GDN_PREFILL_BF16_QKV_2D,
_QKV_FROM_PROJ), dense states (the pooled plan changes only the per-sequence state
copies), prefill_only. Q38GDN_BENCH_CHUNK sets the chunk (default 64).

Variants: --variant TAG:ENV=V,ENV=V (repeatable; TAG alone is the served kernel). The
kernel reads its options at trace time, so each variant sets its environment, traces its
own jitted functions and restores the environment. Every key any variant sets is reset
to the served value (unset) for the others.

Time: K calls chained in one jitted fori_loop (states threaded), wall time over the
loop / K, median of --reps loops. Variants run in interleaved rounds (forward, then
reverse order), so a variant's spread over rounds gives the A-A spread.
Numerics: each variant's final states and last output after the K chained calls
against the first variant's (bit-equal share, max |diff|, relative L2), and on a parity
case (two sequences of --parity-tokens, one resuming from a state, one fresh, partial
last tiles) against a token-by-token f32 reference, as the largest ratio to the kernel
tests' tolerances (rtol = atol = 2e-2 output and conv state, 3e-2 recurrent). --profile
DIR adds each variant's kernel device time per call from a trace of two loops.

    python scripts/vllm/benchmark/q38_gdn_prefill_bench.py --out /tmp/q38gdn \
        --variant base --variant stack:VLLM_TPU_GDN_PREFILL_TINV_MODE=doubling,...

--compile-only lowers and compiles each variant's program with one call and prints the
compile time (for a deviceless libtpu, with LIBTPU_INIT_ARGS asking for the LLO dumps).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

os.environ.setdefault("Q38_FORM", "b1")
SERVED_ENV = {
    "VLLM_TPU_GDN_PREFILL_BF16_QKV_2D": "1",
    "VLLM_TPU_GDN_PREFILL_QKV_FROM_PROJ": "1",
    "VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT": "1",
}
for _k, _v in SERVED_ENV.items():
    os.environ[_k] = _v

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from vllm_torchtpu.kernels.gdn.v3 import wrapper  # noqa: E402
from vllm_torchtpu.kernels.gdn.v3.input_layout import QKVColumns  # noqa: E402

N_KQ, N_V, D_K, D_V, KSZ = 16, 48, 128, 128, 4
DIM = N_KQ * D_K * 2 + N_V * D_V
PROJ = DIM + N_V * D_V


def parse_variant(spec: str) -> tuple[str, dict[str, str]]:
    tag, _, rest = spec.partition(":")
    env = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        env[k] = v
    return tag, env


class EnvScope:
    def __init__(self, env: dict[str, str], all_keys: set[str]):
        self.env, self.all_keys = env, all_keys

    def __enter__(self):
        # fused_conv1d_gdn is jitted and its trace cache is not keyed by the
        # environment the kernel reads.
        jax.clear_caches()
        self.saved = {k: os.environ.get(k) for k in self.all_keys}
        for k in self.all_keys:
            os.environ.pop(k, None)
        os.environ.update(self.env)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def correlate(case, repeat):
    """Rows repeated in runs of `repeat` tokens (equal keys within a run), the
    write gate b near 1 and slow decay: the chunk's T = I + A has A entries
    near 1 below the diagonal, the regime real repeated text reaches."""
    tokens = case["proj"].shape[0]
    idx = (jnp.arange(tokens) // repeat) * repeat
    return dict(
        case,
        proj=case["proj"][idx],
        b=jnp.abs(case["b"][idx]) + 3.0,
        a=case["a"][idx] - 4.0,
        a_log=case["a_log"] - 3.0,
    )


def make_case(key, lens, flags, context=90000, scale=1.0):
    """Inputs of one PER_SEQ call: len(lens) sequences; sequence i resumes from a
    state of `context` earlier tokens when flags[i]."""
    num_seqs = len(lens)
    tokens = int(sum(lens))
    ks = iter(jax.random.split(key, 12))

    def normal(shape, s, dtype=jnp.bfloat16):
        return (jax.random.normal(next(ks), shape, jnp.float32) * s).astype(dtype)

    proj = normal((tokens, PROJ), 0.5 * scale)
    b = normal((tokens, N_V), 1.0, jnp.float32)
    a = normal((tokens, N_V), 1.0, jnp.float32)
    conv_weight = normal((DIM, 1, KSZ), 0.3)
    a_log = jnp.log(jax.random.uniform(next(ks), (N_V,), jnp.float32, 1.0, 16.0))
    dt_bias = normal((N_V,), 0.5, jnp.float32)
    conv_state = normal((num_seqs + 1, KSZ - 1, DIM), 0.5)
    rec_state = normal((num_seqs + 1, N_V, D_K, D_V), 0.05, jnp.float32)
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    seq_lens = np.array(
        [n + (context if f else 0) for n, f in zip(lens, flags)], np.int32
    )
    return dict(
        proj=proj,
        b=b,
        a=a,
        conv_weight=conv_weight,
        a_log=a_log,
        dt_bias=dt_bias,
        conv_state=conv_state,
        rec_state=rec_state,
        query_start_loc=jnp.asarray(qsl),
        state_indices=jnp.arange(1, num_seqs + 1, dtype=jnp.int32),
        distribution=jnp.asarray([0, num_seqs, num_seqs], jnp.int32),
        seq_lens=jnp.asarray(seq_lens),
    )


def gdn_call(case, conv_state, rec_state):
    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
        QKVColumns(case["proj"], DIM),
        case["b"],
        case["a"],
        conv_state,
        rec_state,
        case["conv_weight"],
        None,
        case["a_log"],
        case["dt_bias"],
        case["query_start_loc"],
        case["state_indices"],
        case["distribution"],
        case["seq_lens"],
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D_K,
        d_v=D_V,
        kernel_size=KSZ,
        prefill_only=True,
        zero_initialize_out=False,
        mixed_tile_size=int(os.environ.get("Q38GDN_BENCH_CHUNK", "64")),
    )
    return conv_out, rec_out, out


def build_loop(case, calls):
    """K chained calls in one program; the carry holds the states and the last
    call's output."""

    def body(_, carry):
        cs, rs, _ = carry
        return gdn_call(case, cs, rs)

    def run(cs, rs):
        out0 = jnp.zeros((case["proj"].shape[0], N_V * D_V), case["proj"].dtype)
        return jax.lax.fori_loop(0, calls, body, (cs, rs, out0))

    return jax.jit(run)


def reference(case, lens, flags):
    """Token-by-token f32 GDN over the case (conv, SiLU, l2 norms, gated delta rule)."""
    hp = jax.lax.Precision.HIGHEST
    qkv_all = case["proj"][:, :DIM].astype(jnp.float32)
    w = case["conv_weight"][:, 0, :].astype(jnp.float32)  # [DIM, K]
    outs, convs, recs = [], [], []
    start = 0
    for i, n in enumerate(lens):
        x = qkv_all[start : start + n]
        c0 = (
            case["conv_state"][i + 1].astype(jnp.float32)
            if flags[i]
            else jnp.zeros((KSZ - 1, DIM))
        )
        s0 = case["rec_state"][i + 1] if flags[i] else jnp.zeros((N_V, D_K, D_V))
        xf = jnp.concatenate([c0, x], axis=0)
        conv = sum(xf[k : k + n] * w[:, k][None] for k in range(KSZ))
        convs.append(xf[-(KSZ - 1) :])
        y = jax.nn.silu(conv)
        q = y[:, : N_KQ * D_K].reshape(n, N_KQ, D_K)
        k = y[:, N_KQ * D_K : 2 * N_KQ * D_K].reshape(n, N_KQ, D_K)
        v = y[:, 2 * N_KQ * D_K :].reshape(n, N_V, D_V)
        rep = N_V // N_KQ
        q = jnp.repeat(q, rep, axis=1)
        k = jnp.repeat(k, rep, axis=1)
        q = q / jnp.sqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * D_K**-0.5
        k = k / jnp.sqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
        beta = jax.nn.sigmoid(case["b"][start : start + n])
        g = -jnp.exp(case["a_log"])[None] * jax.nn.softplus(
            case["a"][start : start + n] + case["dt_bias"][None]
        )

        def step(s, xs):
            qt, kt, vt, bt, gt = xs
            eg = jnp.exp(gt)[:, None]
            ks = jnp.einsum("hd,hdm->hm", kt, s, precision=hp)
            vn = bt[:, None] * (vt - eg * ks)
            qs = jnp.einsum("hd,hdm->hm", qt, s, precision=hp)
            o = eg * qs + jnp.sum(qt * kt, -1, keepdims=True) * vn
            s = s * eg[:, :, None] + jnp.einsum("hd,hm->hdm", kt, vn, precision=hp)
            return s, o

        sN, o = jax.lax.scan(step, s0, (q, k, v, beta, g))
        outs.append(o.reshape(n, N_V * D_V))
        recs.append(sN)
        start += n
    return jnp.concatenate(outs, 0), jnp.stack(convs), jnp.stack(recs)


def viol(x, ref, tol):
    x = np.asarray(x, np.float32)
    ref = np.asarray(ref, np.float32)
    ratio = float(np.max(np.abs(x - ref) / (tol + tol * np.abs(ref))))
    rel_l2 = float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-30))
    return ratio, rel_l2


def compare(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    return dict(
        bit_equal=float(np.mean(a == b)),
        max_abs=float(np.max(np.abs(a - b))),
        rel_l2=float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
    )


def device_times(path, match="fused_conv1d_gdn"):
    """Per-call device time of the kernel op and the other ops of the program,
    from the trace's TensorCore "XLA Ops" lines."""
    import glob

    from jax.profiler import ProfileData

    files = sorted(glob.glob(os.path.join(path, "**", "*.xplane.pb"), recursive=True))
    if not files:
        return {"error": "no xplane"}
    prof = ProfileData.from_file(files[0])
    kernel, other = [], {}
    for plane in prof.planes:
        if not plane.name.startswith("/device:TPU:") or "SparseCore" in plane.name:
            continue
        for ln in plane.lines:
            if ln.name != "XLA Ops":
                continue
            for e in ln.events:
                name = e.name.split(" = ")[0].lstrip("%")
                if name.startswith(match):
                    kernel.append(e.duration_ns / 1e3)
                else:
                    other[name] = other.get(name, 0.0) + e.duration_ns / 1e3
    top = sorted(other.items(), key=lambda kv: -kv[1])[:6]
    return dict(
        kernel_calls=len(kernel),
        kernel_us_median=statistics.median(kernel) if kernel else None,
        kernel_us_min=min(kernel) if kernel else None,
        other_us_total=round(sum(other.values()), 1),
        other_top=[(k, round(v, 1)) for k, v in top],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--tokens", type=int, default=6400)
    p.add_argument("--seqs", type=int, default=1)
    p.add_argument("--context", type=int, default=90000)
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--parity-tokens", type=int, default=1000)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--parity-tags", default="", help="comma list; empty: every variant")
    p.add_argument(
        "--parity-repeat",
        type=int,
        default=0,
        help="parity rows repeated in runs of this many tokens (correlate())",
    )
    p.add_argument("--profile", default="")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    variants = [parse_variant(s) for s in (args.variant or ["base"])]
    all_keys = set().union(*(set(e) for _, e in variants))
    rec_path = os.path.join(args.out, "results.jsonl")

    def emit(row):
        print("ROW " + json.dumps(row), flush=True)
        with open(rec_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    per = args.tokens // args.seqs
    lens = [per] * args.seqs
    case = make_case(
        jax.random.key(0), lens, [args.context > 0] * len(lens), args.context
    )
    tiles = sum(-(-n // 64) for n in lens)  # 64-token tiles, also for other chunk sizes
    pl_len = args.parity_tokens
    par_lens = [pl_len, pl_len]
    par_flags = [True, False]
    par_case = (
        None if args.compile_only else make_case(jax.random.key(1), par_lens, par_flags)
    )
    ref = None
    if par_case is not None and args.parity_repeat:
        par_case = correlate(par_case, args.parity_repeat)
    if par_case is not None and pl_len > 0:
        ref = jax.jit(lambda c: reference(c, par_lens, par_flags))(par_case)
        ref = jax.tree.map(np.asarray, ref)

    fns = {}
    base_outs = None
    parity_tags = (
        set(filter(None, args.parity_tags.split(","))) if args.parity_tags else None
    )
    for tag, env in variants:
        with EnvScope(env, all_keys):
            loop = build_loop(case, 1 if args.compile_only else args.calls)
            t0 = time.time()
            try:
                loop_c = loop.lower(case["conv_state"], case["rec_state"]).compile()
            except Exception as e:  # noqa: BLE001
                emit(
                    dict(
                        tag=tag, env=env, failed=f"{type(e).__name__}: {str(e)[:2000]}"
                    )
                )
                continue
            ct = time.time() - t0
            row = dict(
                tag=tag,
                env=env,
                compile_s=round(ct, 1),
                tiles=tiles,
                tokens=args.tokens,
                seqs=args.seqs,
            )
            if args.compile_only:
                emit(row)
                continue
            outs = jax.tree.map(
                np.asarray,
                loop_c(jnp.copy(case["conv_state"]), jnp.copy(case["rec_state"])),
            )
            if base_outs is None:
                base_outs = outs
            else:
                for name, x, y in zip(("conv", "rec", "out"), outs, base_outs):
                    row[f"vs_base_{name}"] = compare(x, y)
            if ref is not None and (parity_tags is None or tag in parity_tags):
                ps = jax.jit(lambda cs, rs: gdn_call(par_case, cs, rs))
                pc, pr, po = jax.tree.map(
                    np.asarray, ps(par_case["conv_state"], par_case["rec_state"])
                )
                r_out, r_conv, r_rec = ref
                row["parity"] = dict(
                    out=viol(po, r_out, 2e-2),
                    conv=viol(pc[1:], r_conv, 2e-2),
                    rec=viol(pr[1:], r_rec, 3e-2),
                )
            fns[tag] = loop_c
            emit(row)
    if args.compile_only:
        return

    def time_loop(fn):
        cs, rs = jnp.copy(case["conv_state"]), jnp.copy(case["rec_state"])
        jax.block_until_ready(fn(cs, rs))
        ts = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(cs, rs))
            ts.append((time.perf_counter() - t0) / args.calls * 1e6)
        return statistics.median(ts)

    tags = [t for t, _ in variants if t in fns]
    times = {t: [] for t in tags}
    for r in range(args.rounds):
        order = tags if r % 2 == 0 else list(reversed(tags))
        for t in order:
            times[t].append(time_loop(fns[t]))
    base = statistics.median(times[tags[0]]) if tags else None
    for t in tags:
        med = statistics.median(times[t])
        emit(
            dict(
                tag=t,
                us_per_call=round(med, 1),
                rounds_us=[round(x, 1) for x in times[t]],
                spread_pct=round(100 * (max(times[t]) - min(times[t])) / med, 2),
                us_per_tile=round(med / tiles, 3),
                vs_first=round(med / base, 4),
            )
        )
    if args.profile:
        for t in tags:
            d = os.path.join(args.profile, t)
            cs, rs = jnp.copy(case["conv_state"]), jnp.copy(case["rec_state"])
            jax.block_until_ready(fns[t](cs, rs))
            jax.profiler.start_trace(d)
            for _ in range(2):
                jax.block_until_ready(fns[t](cs, rs))
            jax.profiler.stop_trace()
            emit(dict(tag=t, device=device_times(d)))
    print("Q38GDN_BENCH_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
