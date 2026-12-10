# SPDX-License-Identifier: Apache-2.0
"""Form b1's index-q rope at the served prefill step, the default form against
VLLM_TPU_QSA_PREFILL_IQ_DENSE's half-dense form (qsa.index_rope_halfdense), ABBA.

Run with Q38_FORM=b1 and PYTHONPATH=src on one TPU. Each form runs the gemma
norm and the rope of qsa.produce's iq call on [T, 4, 128] (Flash's index
heads and dim, rotary 64) in a chain of calls inside one jit (each output is
the next input); the time a call is the chain's wall time over its calls.
Prints IQB1_TIME per round, IQB1_ABBA per row count and IQB1_BITWISE (the two
forms' outputs compared bit for bit).

usage: Q38_FORM=b1 PYTHONPATH=src python tools/qsa_glue/bench_iq_b1.py
       [--tokens 6400,8192]
"""

import argparse
import statistics
import sys
import time

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.qwen4_exp import qsa

HEADS, DIM, ROTARY, EPS, POSITIONS = 4, 128, 64, 1e-6, 131072


def _form(name):
    rope = qsa.index_rope if name == "base" else qsa.index_rope_halfdense

    def call(x, positions, trig, weight):
        return rope(qsa.gemma_norm(x, weight, EPS), positions, trig, ROTARY)

    return call


def _chain(call, iters):
    def chain(x, positions, trig, weight):
        return jax.lax.fori_loop(
            0, iters, lambda _, v: call(v, positions, trig, weight).astype(v.dtype), x
        )

    return jax.jit(chain)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="6400,8192")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--reps", type=int, default=5)
    opts = parser.parse_args()
    keys = jax.random.split(jax.random.key(1), 4)
    trig = jax.random.uniform(
        keys[0], (POSITIONS, ROTARY), minval=-1.0, maxval=1.0
    ).astype(jnp.bfloat16)
    weight = (0.1 * jax.random.normal(keys[1], (DIM,))).astype(jnp.bfloat16)
    print(f"IQB1 device {jax.devices()[0].device_kind}", flush=True)
    for tokens in [int(t) for t in opts.tokens.split(",")]:
        x = jax.random.normal(keys[2], (tokens, HEADS, DIM)).astype(jnp.bfloat16)
        positions = jax.random.randint(keys[3], (tokens,), 0, POSITIONS)
        one = {f: jax.jit(_form(f)) for f in ("base", "dense")}
        outs = {f: one[f](x, positions, trig, weight) for f in one}
        same = bool(
            jnp.array_equal(
                jax.lax.bitcast_convert_type(outs["base"], jnp.uint16),
                jax.lax.bitcast_convert_type(outs["dense"], jnp.uint16),
            )
        )
        print(
            f"IQB1_BITWISE tokens {tokens}: {'equal' if same else 'DIFFERENT'}",
            flush=True,
        )
        chains = {f: _chain(_form(f), opts.iters) for f in one}
        for f in chains:
            jax.block_until_ready(chains[f](x, positions, trig, weight))
        per = {}
        for rnd, f in enumerate(["base", "dense", "dense", "base"]):
            times = []
            for _ in range(opts.reps):
                t0 = time.perf_counter()
                jax.block_until_ready(chains[f](x, positions, trig, weight))
                times.append((time.perf_counter() - t0) / opts.iters * 1e6)
            med = statistics.median(times)
            per.setdefault(f, []).append(med)
            print(
                f"IQB1_TIME tokens {tokens} round {rnd} form {f}: {med:.2f} us a call",
                flush=True,
            )
        a, b = statistics.mean(per["base"]), statistics.mean(per["dense"])
        spread = abs(per["base"][0] - per["base"][1]) / a
        print(
            f"IQB1_ABBA tokens {tokens}: base {a:.2f} us, dense {b:.2f} us "
            f"({b - a:+.2f} us, {b / a - 1:+.1%}); A-A spread {spread:.2%}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
