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
"""Microbench of the non-EP MoE permute and combine (PP x TP1 prefill stage
shape), default path vs TPU_MOE_NONEP_ROWS items, with output SHA256s.

One device (one TensorCore, as one PP stage), served functions called
directly: `fused_moe_gmm.prepare_routed_gmm_inputs(use_ep=False)` (routing
sort + row permute) and `moe_gmm`'s non-EP combine dispatch on a stand-in gmm
output (the routed MLP swapped out while it traces, as p_moe_gmm_bench does).
Each variant traces with `fused_moe_gmm._NONEP_ROWS` set to its items.

Stages (ms, median of --iters calls of --inner straight-line copies):
  permute_old / permute_sort / permute_sort_permute
  gather_xla / gather_pair      (the row gather alone, same token ids)
  combine_old (ragged_gather_reduce_v3) / combine_pair, each with a stand-in
  producer pass of the gmm output (combine_producer times it alone)
Each line: PPROWS {json} with ms and the SHA256 of every output; a
PPROWS_CHECK line per pair says whether the new SHA equals the old one (and
the differing element count if not).

Usage: PYTHONPATH=src python3 tools/minimax_m3/pp_rows_bench.py
  [--tokens 8192,16384] [--routing uniform,skew] [--iters 20] [--inner 8]
"""

import argparse
import hashlib
import json
import os
import statistics
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.megablox import pair_gather as pg
from vllm_torchtpu.layers.core import fused_moe_gmm as fmg

HIDDEN = 6144
EXPERTS = 128
TOPK = 4
ONEHOT = 2048
# The P recipe's TPU_MOE_SKIP_PADDED_TOKENS=1 with MIN_ROUTES 2049.
SKIP_PADDED = True
PAD_TOKENS = 61  # zero-weight (padded) tokens at the end of the batch


def sha(a) -> str:
    return hashlib.sha256(np.asarray(jax.device_get(a)).tobytes()).hexdigest()


def routing(tokens: int, kind: str, seed: int):
    k = jax.random.key(seed)
    logits = jax.random.normal(k, (tokens, EXPERTS), jnp.float32)
    if kind == "skew":
        # Hot experts: a Zipf-like bias (max/mean expert load ~4-6x).
        bias = 3.0 * jnp.log1p(1.0 / (1.0 + jnp.arange(EXPERTS, dtype=jnp.float32)))
        bias = bias.at[jnp.array([5, 64, 127])].set(-1e9)  # empty experts
        logits = logits + jax.random.permutation(jax.random.fold_in(k, 9), bias)
    scores = jax.nn.sigmoid(logits)
    w, ids = lax.top_k(scores, TOPK)
    w = w / w.sum(-1, keepdims=True) * 2.0
    w = w.at[tokens - PAD_TOKENS :].set(0.0)
    return w.astype(jnp.bfloat16), ids.astype(jnp.int32)


def with_items(items, fn):
    """jit(fn) traced now with _NONEP_ROWS = items (then restored)."""
    f = jax.jit(fn)

    def run(*args):
        old = fmg._NONEP_ROWS
        fmg._NONEP_ROWS = frozenset(items)
        try:
            return f(*args)
        finally:
            fmg._NONEP_ROWS = old

    return run


def looped(fn, inner):
    """``inner`` straight-line copies chained by optimization barriers; every
    copy's output is returned."""

    def body(*a):
        outs, prev = [], ()
        for _ in range(inner):
            a, prev = lax.optimization_barrier((a, prev))
            prev = fn(*a)
            outs.append(prev)
        return tuple(outs)

    return body


def time_it(name, items, fn, args, a, extra):
    rec = {"name": name, "items": "+".join(sorted(items)), **extra}
    try:
        f = with_items(items, looped(fn, a.inner))
        t0 = time.perf_counter()
        outs = jax.block_until_ready(f(*args))
        rec["compile_s"] = round(time.perf_counter() - t0, 2)
        for _ in range(a.warmup):
            jax.block_until_ready(f(*args))
        samples = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            jax.block_until_ready(f(*args))
            samples.append((time.perf_counter() - t0) * 1e3 / a.inner)
        first = outs[0] if isinstance(outs[0], tuple) else (outs[0],)
        rec.update(
            ok=True,
            median_ms=round(statistics.median(samples), 4),
            min_ms=round(min(samples), 4),
            sha=[sha(o) for o in first],
        )
        out = first
    except Exception as e:  # noqa: BLE001 - one stage failing keeps the rest
        traceback.print_exc()
        rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:1500])
        out = None
    print("PPROWS " + json.dumps(rec), flush=True)
    return rec, out


def check(name, old, new, recs):
    rec = {"name": name}
    if old[1] is None or new[1] is None:
        rec["equal"] = None
    else:
        rec["equal"] = old[0]["sha"] == new[0]["sha"]
        if not rec["equal"]:
            diffs = []
            for x, y in zip(old[1], new[1], strict=True):
                xa = np.asarray(jax.device_get(x))
                ya = np.asarray(jax.device_get(y))
                if xa.shape != ya.shape:
                    diffs.append(f"shape {xa.shape} vs {ya.shape}")
                    continue
                xb = xa.view(np.uint16) if xa.dtype.itemsize == 2 else xa.view(np.uint8)
                yb = ya.view(np.uint16) if ya.dtype.itemsize == 2 else ya.view(np.uint8)
                diffs.append(int((xb != yb).sum()))
            rec["differing_elements"] = diffs
        if old[0].get("median_ms") and new[0].get("median_ms"):
            rec["speedup"] = round(old[0]["median_ms"] / new[0]["median_ms"], 3)
    recs.append(rec)
    print("PPROWS_CHECK " + json.dumps(rec), flush=True)


def run(tokens, kind, a, recs):
    extra = {"tokens": tokens, "routing": kind}
    print(f"[pprows] === tokens {tokens} routing {kind} on {jax.devices()[0]} ===", flush=True)
    kx = jax.random.key(a.seed + tokens)
    x = jax.random.normal(kx, (tokens, HIDDEN), jnp.float32).astype(jnp.bfloat16)
    w, ids = routing(tokens, kind, a.seed + 1)

    def permute(x, w, ids):
        out = fmg.prepare_routed_gmm_inputs(
            x, ids, w, local_num_experts=EXPERTS, topk=TOPK, use_ep=False,
            use_sparse_core=True, onehot_moe_permute_threshold=ONEHOT,
            skip_padded_tokens=SKIP_PADDED, with_valid_count=False,
        )  # fmt: skip
        return out[:6]

    p_old = time_it("permute_old", (), permute, (x, w, ids), a, extra)
    p_sort = time_it("permute_sort", ("sort",), permute, (x, w, ids), a, extra)
    p_new = time_it(
        "permute_sort_permute", ("sort", "permute"), permute, (x, w, ids), a, extra
    )
    check(f"t{tokens}_{kind}_permute_sort", p_old, p_sort, recs)
    check(f"t{tokens}_{kind}_permute_sort_permute", p_old, p_new, recs)
    if p_old[1] is None:
        return
    xs, gs, rev, wf, valid, tok = p_old[1]
    gsn = np.asarray(jax.device_get(gs))
    load = {
        "valid_routes": int(gsn.sum()),
        "max_rows_per_expert": int(gsn.max()),
        "empty_experts": int((gsn == 0).sum()),
    }
    print("PPROWS_LOAD " + json.dumps({**extra, **load}), flush=True)

    def gather_xla(x, tok):
        return x[tok]

    def gather_pair(x, tok):
        return pg.pair_gather(x, tok)

    g_old = time_it("gather_xla", (), gather_xla, (x, tok), a, extra)
    g_new = time_it("gather_pair", (), gather_pair, (x, tok), a, extra)
    check(f"t{tokens}_{kind}_gather", g_old, g_new, recs)

    # Stand-in gmm2 output: random rows in the computed prefix, NaN past it
    # (the GMM never writes those rows).
    count = int(gsn.sum())
    y = jax.random.normal(jax.random.fold_in(kx, 2), xs.shape, jnp.float32) * 3
    y = jnp.where(jnp.arange(y.shape[0])[:, None] < count, y, jnp.nan)
    y = y.astype(jnp.bfloat16)

    def combine(y_base, one, gs, rev, wf, valid):
        # The served gmm2 output is an intermediate of the step: a producer
        # pass (x 1, exact) stands for it, so the pair path's edge zeroing is
        # in place as served. combine_producer times that pass alone.
        y = y_base * one
        orig = fmg._routed_mlp
        fmg._routed_mlp = lambda *a_, **k_: y
        try:
            return fmg.moe_gmm(
                y, None, None, None, None, None, None, gs, rev, wf, valid, rev,
                activation="swigluoai", num_tokens=tokens, topk=TOPK, use_ep=False,
                use_sparse_core=True, onehot_moe_permute_threshold=ONEHOT,
            )  # fmt: skip
        finally:
            fmg._routed_mlp = orig

    one = jnp.ones((), jnp.bfloat16)
    cargs = (y, one, gs, rev, wf, valid)
    c_prod = time_it("combine_producer", (), lambda y_, o_: y_ * o_, (y, one), a, extra)
    recs.append(c_prod[0])
    c_old = time_it("combine_old", (), combine, cargs, a, extra)
    c_new = time_it("combine_pair", ("combine",), combine, cargs, a, extra)
    check(f"t{tokens}_{kind}_combine", c_old, c_new, recs)
    for r in (p_old, p_sort, p_new, g_old, g_new, c_old, c_new):
        recs.append(r[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="8192,16384")
    p.add_argument("--routing", default="uniform,skew")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--inner", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    recs = []
    for t in [int(v) for v in a.tokens.split(",") if v]:
        for kind in [v for v in a.routing.split(",") if v]:
            try:
                run(t, kind, a, recs)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    checks = [r for r in recs if "equal" in r]
    ok = bool(checks) and all(r["equal"] for r in checks)
    print(f"PPROWS_DONE all_equal={ok}", flush=True)
    out = os.environ.get("CDK_OUTPUT_DIR")
    if out:
        os.makedirs(os.path.join(out, "pprows"), exist_ok=True)
        with open(os.path.join(out, "pprows", "result.json"), "w") as f:
            json.dump(recs, f, indent=1)


if __name__ == "__main__":
    main()
