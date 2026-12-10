# SPDX-License-Identifier: Apache-2.0
"""Device time of form b1's prefill HC kernels as served against
TPU_QWEN4_HC_PREFILL_COMPARE (hc_prefill_cmp.py), ABBA.

Run with Q38_FORM=b1 and PYTHONPATH=src on one TPU. Arm A is the served b1
set (hc_prefill_fused.py with norm bf16ep64 and down_asm; the mlp -> attn fold
with the reread prologue; up weight row-major, as TPU_QWEN4_HC_UP_ROW_MAJOR
lays it out). Arm B is the cmp set (up weight lowrank-major, the default
layout, so its transpose is a bitcast). ``B_rm`` times the cmp set with the
row-major up weight, which costs a relayout copy a call.

Each arm runs two chains in one jit each, outputs feeding the next call as in
a decoder layer: "layer" = fold combine-mix then the attn -> mlp combine-mix
(the block input is the previous mixed output); "edge" = the plain mix then
the separate gated_residual combine. Device durations come from an xprof
trace's "XLA Ops" line on TPU 0: every op of the chain, grouped by kernel
name, the rest as "other".

A pipeline stage of L layers with the fold runs 1 mix, L combine-mixes,
L - 1 fold combine-mixes and 1 gated_residual; ``HCB1_STAGE`` prints that sum
per arm and round. Rounds run A B B A (ABBA) per row count; the A-A spread is
|A1 - A2| / mean(A).

usage: Q38_FORM=b1 PYTHONPATH=src python tools/hc_pcmp/bench_b1.py
       [--tokens 6400,8192,3200] [--layers 7] [--iters 12] [--chains 3]
Writes JSON to $HCB1_OUT/bench.json when that is set.
"""

import argparse
import functools
import glob
import json
import os
import shutil
import statistics
import sys
import tempfile

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xspace  # noqa: E402

from vllm_torchtpu.kernels.qwen4_exp.gated_residual import (
    gated_residual_fn,  # noqa: E402
)
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_cmp import (
    hc_prefill_mix_cmp,  # noqa: E402
)
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_fused import (
    hc_prefill_mix,  # noqa: E402
)

BRANCHES, HIDDEN, LOWRANK, EPS, TILE = 4, 2560, 320, 1e-6, 256
WIDTH = BRANCHES * HIDDEN
# --smoke: a CPU dry run of the script (interpret mode, narrow hidden size).
INTERPRET = False
# Op-name markers on the "XLA Ops" line, longest first when matching.
MARKS = {
    "fold": "qwen4exp_hc_prefill_combine_inj_m256_rr_da",
    "combine": "qwen4exp_hc_prefill_combine_inj_m256_da",
    "mix": "qwen4exp_hc_prefill_inj_m256_da",
    "cmp_combine": "qwen4exp_hc_prefill_cmp_combine_inj_m256",
    "cmp_mix": "qwen4exp_hc_prefill_cmp_inj_m256",
    "gated_residual": "gated_residual_b4",
}


def _arm_fns(arm, tokens):
    partial = bool(tokens % TILE)
    static = dict(
        branches=BRANCHES,
        hidden=HIDDEN,
        eps=EPS,
        token_tile=TILE,
        partial=partial,
        interpret=INTERPRET,
    )
    combine = gated_residual_fn(BRANCHES, HIDDEN, TILE, partial, INTERPRET)
    if arm == "A":

        def mix(x, w, up, **kw):
            return hc_prefill_mix(
                x, *w[:2], up, w[2], **static, norm_impl="bf16ep64", down_asm=True, **kw
            )

        fold = lambda x, w, up, **kw: mix(x, w, up, reread=True, **kw)  # noqa: E731
    else:

        def mix(x, w, up, **kw):
            return hc_prefill_mix_cmp(x, *w[:2], up, w[2], **static, **kw)

        fold = mix

    def layer(weights, up_in, residual, block, injection):
        up = up_in if arm in ("A", "B_rm") else up_in.T
        residual, block, injection = _combine(
            fold, weights, up, residual, block, injection
        )
        return _combine(mix, weights, up, residual, block, injection)

    def edge(weights, up_in, residual, block, injection):
        up = up_in if arm in ("A", "B_rm") else up_in.T
        mixed, inj = mix(residual, weights, up)
        return combine(residual, mixed, inj), mixed, inj

    return layer, edge


def _combine(fn, weights, up, residual, block, injection):
    mixed, inj, combined = fn(
        residual, weights, up, block=block, prev_injection=injection
    )
    return combined, mixed, inj


def _chain(step, iters):
    def chain(weights, up_in, *carry):
        return jax.lax.fori_loop(0, iters, lambda _, c: step(weights, up_in, *c), carry)

    return jax.jit(chain)


def _durations(trace_dir):
    """Durations (us) of every op on TPU 0's "XLA Ops" line, by kernel key."""
    out = {}
    for path in glob.glob(
        os.path.join(trace_dir, "plugins", "profile", "*", "*.xplane.pb")
    ):
        space = xspace.load(path)
        for plane in space.planes:
            if plane.name != "/device:TPU:0":
                continue
            ops = plane.line("XLA Ops")
            if ops is None:
                continue
            md = plane.event_metadata
            for _start, dur, mid in ops.timed():
                e = md.get(mid)
                name = (e.name + " " + e.display_name) if e is not None else ""
                key = "other"
                for k in sorted(MARKS, key=lambda k: -len(MARKS[k])):
                    if MARKS[k] in name:
                        key = k
                        break
                out.setdefault(key, []).append(dur / 1e6)
    return out


def _stat(per, field, label, key):
    v = per.get(f"{label}.{key}")
    return v[field] if v else 0.0


def _run(fn, args, chains):
    jax.block_until_ready(fn(*args))
    trace_dir = tempfile.mkdtemp(prefix="hcb1-")
    jax.profiler.start_trace(trace_dir)
    for _ in range(chains):
        jax.block_until_ready(fn(*args))
    jax.profiler.stop_trace()
    durs = _durations(trace_dir)
    shutil.rmtree(trace_dir, ignore_errors=True)
    return durs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="6400,8192,3200")
    parser.add_argument("--layers", type=int, default=7)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--chains", type=int, default=3)
    parser.add_argument(
        "--rm", type=int, default=1, help="also time B_rm (row-major up)"
    )
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    if opts.smoke:
        global HIDDEN, WIDTH, INTERPRET
        from jax.experimental.pallas import tpu as pltpu

        HIDDEN, INTERPRET = 256, pltpu.InterpretParams()
        WIDTH = BRANCHES * HIDDEN
        opts.tokens, opts.iters, opts.chains = "512", 1, 1
    keys = jax.random.split(jax.random.key(0), 8)
    bf16 = jnp.bfloat16
    weights = (
        (0.3 * jax.random.normal(keys[3], (WIDTH,))).astype(bf16),
        (0.02 * jax.random.normal(keys[4], (LOWRANK, WIDTH))).astype(bf16),
        (0.02 * jax.random.normal(keys[6], (BRANCHES, WIDTH))).astype(bf16),
    )
    up_rm = (0.05 * jax.random.normal(keys[5], (WIDTH, LOWRANK))).astype(bf16)
    # [lowrank, W] materialized: the bytes of the default (lowrank-major) layout.
    up_lr = jnp.asarray(up_rm.T)
    kind = jax.devices()[0].device_kind
    print(f"HCB1 device {kind}, {opts.iters} calls x {opts.chains}", flush=True)
    results = []
    order = ["A", "B", "B", "A"] + (["B_rm"] if opts.rm else [])
    for tokens in [int(t) for t in opts.tokens.split(",")]:
        residual = (4.0 * jax.random.normal(keys[0], (tokens, WIDTH))).astype(bf16)
        block = jax.random.normal(keys[1], (tokens, HIDDEN)).astype(bf16)
        gate = (
            2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (tokens, BRANCHES)))
        ).astype(jnp.float32)
        fns = {}
        for rnd, arm in enumerate(order):
            if arm not in fns:
                layer, edge = _arm_fns(arm, tokens)
                fns[arm] = (_chain(layer, opts.iters), _chain(edge, opts.iters))
            # Arm B's chain hands the kernel up_lr.T, which the kernel transposes
            # back: transpose(transpose(up_lr)) is up_lr, no copy.
            up_in = up_lr if arm == "B" else up_rm
            row = dict(tokens=tokens, round=rnd, arm=arm)
            per = {}
            for label, fn in zip(("layer", "edge"), fns[arm]):
                durs = _run(fn, (weights, up_in, residual, block, gate), opts.chains)
                calls = opts.iters * opts.chains
                for key, vals in durs.items():
                    med = statistics.median(vals)
                    per[f"{label}.{key}"] = dict(
                        n=len(vals),
                        median=med,
                        min=min(vals),
                        max=max(vals),
                        per_iter=sum(vals) / calls,
                    )
            row["ops"] = per
            n = opts.layers

            med = functools.partial(_stat, per, "median")
            other = functools.partial(_stat, per, "per_iter", key="other")
            if arm == "A":
                stage = (
                    (n - 1) * med("layer", "fold")
                    + n * med("layer", "combine")
                    + med("edge", "mix")
                    + med("edge", "gated_residual")
                )
            else:
                stage = (
                    (2 * n - 1) * med("layer", "cmp_combine")
                    + med("edge", "cmp_mix")
                    + med("edge", "gated_residual")
                )
            # Non-kernel ops a layer iteration (weight prep, relayout copies): a stage
            # runs about n of them.
            stage_other = n * other("layer")
            row.update(stage_us=stage, stage_other_us=stage_other)
            results.append(row)
            parts = " ".join(
                f"{k} {v['median']:.2f}(n{v['n']})"
                for k, v in sorted(per.items())
                if not k.endswith(".other")
            )
            print(
                f"HCB1_TIME tokens {tokens} round {rnd} arm {arm}: {parts}; "
                f"other a layer iter {other('layer'):.2f} us, "
                f"an edge iter {other('edge'):.2f} us",
                flush=True,
            )
            print(
                f"HCB1_STAGE tokens {tokens} round {rnd} arm {arm} layers {n}: kernels "
                f"{stage:.1f} us + other {stage_other:.1f} us",
                flush=True,
            )
        a = [r for r in results if r["tokens"] == tokens and r["arm"] == "A"]
        b = [r for r in results if r["tokens"] == tokens and r["arm"] == "B"]
        am = statistics.mean(r["stage_us"] + r["stage_other_us"] for r in a)
        bm = statistics.mean(r["stage_us"] + r["stage_other_us"] for r in b)
        if not am:
            print(f"HCB1_ABBA tokens {tokens}: no device ops found", flush=True)
            continue
        spread = abs(a[0]["stage_us"] - a[1]["stage_us"]) / statistics.mean(
            r["stage_us"] for r in a
        )
        print(
            f"HCB1_ABBA tokens {tokens}: A {am:.1f} us, B {bm:.1f} us "
            f"a {opts.layers}-layer stage (B - A {bm - am:+.1f} us, "
            f"{bm / am - 1:+.1%}); A-A spread {spread:.2%}",
            flush=True,
        )
    out = os.environ.get("HCB1_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "bench.json"), "w") as f:
            json.dump(dict(results=results, layers=opts.layers), f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
