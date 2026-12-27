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
"""Microbench (K24, from K21's): the MSA decode indexer of one DCP rank at the served c64
layout (DCP 4, two folded index heads per rank, 4-bit index pages with folded
scales, 64 request slots, 1M-token block tables, 8 rows per request).

Parts per layer (fori chains, slope between `--layers / 4` and `--layers`):
``chain`` = rotate + `msa.partial_block_scores` + `msa_dcp.local_candidates`
(the decode indexer of `msa_write_and_candidates_dcp`), ``scores`` = without
the top-k, ``kernel`` = the fold + the small class's kernel only. With
`--xprof` each arm's chain is traced and its device ops summed by name.

Each arm is ``name=ENV:VAL;ENV:VAL`` (``OPT`` = DECODE_OPT, ``K21`` =
indexer_decode_k21, ``PPS`` = small pages per step). Every
arm's candidates and live scores are compared bit for bit with the first
arm's.

Also per arm: the chain's compile time, the process's peak RSS, and an
audit of every Pallas call in the chain and in the decode attention
(`msa_dcp.msa_attend_dcp`) whose scalar prefetch holds the whole block table.

    PYTHONPATH=src python scripts/bench_decode_k24.py --smoke
"""

import argparse
import functools
import glob
import os
import resource
import statistics
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
from minimax_knob_env import environ  # noqa: E402  (scripts/)

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_dcp,
    msa_fp4,
    msa_indexer,
)

PAGE, D, ROWS = 128, 128, 8
ALIAS = {
    "OPT": "indexer_decode_opt",
    "K21": "indexer_decode_k21",
    "FOLD": "index_fold_opt",
}


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="32,64,96,128")
    p.add_argument("--ctx", default="30000,100000,230000")
    p.add_argument("--arms", default="base=")
    p.add_argument("--parts", default="chain,scores,kernel")
    p.add_argument("--dcp", type=int, default=4)
    p.add_argument("--mns", type=int, default=64)
    p.add_argument("--max-len", type=int, default=1 << 20)
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--xprof", default="")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def build(T, ctx, A, rng):
    reqs = max(1, T // ROWS)
    c = (ctx * rng.uniform(0.95, 1.05, reqs)).astype(np.int64)
    sl = c + ROWS
    logical = -(-sl // (A.dcp * PAGE))
    pps = A.max_len // (A.dcp * PAGE)
    num_pages = int(logical.sum()) + 1
    tables = np.zeros((A.mns, pps), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    s = np.zeros(A.mns, np.int32)
    s[:reqs] = sl
    cu = np.full(A.mns + 1, reqs * ROWS, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
    nib = jnp.asarray(rng.integers(0, 16, (num_pages, PAGE, D), np.uint8))
    sc = rng.uniform(0.02, 0.2, (num_pages, PAGE))
    idx = jax.jit(msa_fp4.pack_rows)(nib, jnp.asarray(sc, jnp.float32))
    return s, tables.reshape(-1), cu, reqs, idx


def op_sums(trace_dir, n):
    from vllm_torchtpu.tools import xplane_pb2

    sums = {}
    for path in glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"), recursive=True):
        space = xplane_pb2.XSpace()
        with open(path, "rb") as f:
            space.ParseFromString(f.read())
        for plane in space.planes:
            if not plane.name.startswith("/device:TPU:0"):
                continue
            for line in plane.lines:
                if line.name != "XLA Ops":
                    continue
                for ev in line.events:
                    raw = plane.event_metadata[ev.metadata_id].name
                    name = raw.split(" = ")[0].lstrip("%").split(".")[0]
                    if environ.get("K24_RAW_OPS"):
                        name = raw.lstrip("%")[:150]
                    sums[name] = sums.get(name, 0.0) + ev.duration_ps / 1e6 / n
    return sorted(sums.items(), key=lambda kv: -kv[1])


def _pallas_calls(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for value in eqn.params.values():
            for sub in value if isinstance(value, (tuple, list)) else [value]:
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    yield from _pallas_calls(sub)


def audit(jaxpr, big):
    """(Pallas calls whose scalar prefetch holds a `big`-entry operand, all
    Pallas calls) of `jaxpr`."""
    calls = list(_pallas_calls(jaxpr))
    n = 0
    for eqn in calls:
        k = eqn.params["grid_mapping"].num_index_operands
        n += any(int(np.prod(v.aval.shape)) >= big for v in eqn.invars[:k])
    return n, len(calls)


def parse_arms(spec):
    arms = []
    for item in spec.split(","):
        name, _, sets = item.partition("=")
        kv = {}
        for s in filter(None, sets.split(";")):
            k, v = s.split(":", 1)
            kv[ALIAS.get(k, k)] = v
        arms.append((name, kv))
    return arms


def apply_arm(kv, base_env, base_pps):
    jax.clear_caches()
    for k, v in base_env.items():
        if v is None:
            environ.pop(k, None)
        else:
            environ[k] = v
    msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP = base_pps
    for k, v in kv.items():
        if k == "PPS":
            msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP = int(v)
        else:
            environ[k] = v


def main():
    A = _parse()
    if A.smoke:
        A.layers, A.iters, A.max_len, A.mns = 2, 1, 1 << 16, 8
        A.tokens, A.ctx = "16", "6000"
    g = A.dcp // 2
    arms = parse_arms(A.arms)
    keys = set(ALIAS.values())
    for _, kv in arms:
        keys |= set(kv)
    keys.discard("PPS")
    base_env = {k: environ.get(k) for k in keys}
    base_pps = msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP
    print(f"devices {jax.devices()[:1]} dcp {A.dcp} g {g} mns {A.mns} max_len {A.max_len} "
          f"env {base_env} pps {base_pps} arms {arms}", flush=True)  # fmt: skip
    rank = jnp.asarray([A.dcp - 1], jnp.int32)
    for ctx in (int(x) for x in A.ctx.split(",")):
        for T in (int(t) for t in A.tokens.split(",")):
            rng = np.random.default_rng(T * 7 + ctx)
            sl, tb, cu, reqs, idx = build(T, ctx, A, rng)
            sl, tb, cu = jnp.asarray(sl), jnp.asarray(tb), jnp.asarray(cu)
            nseq = jnp.asarray(reqs, jnp.int32)
            lens = msa_dcp.local_seq_lens(sl, block_size=PAGE, rank=rank, dcp=A.dcp)
            lp = np.asarray(-(-lens // PAGE))
            pps_small = msa_indexer.DEFAULT_SMALL_PAGES_PER_STEP
            groups = int(np.sum(np.maximum(-(-lp[:reqs] // pps_small), 1)))
            iq = jnp.asarray(rng.standard_normal((T, g, D)), jnp.bfloat16)
            _, pos, _ = msa.token_positions(T, sl, cu)
            hg, pool_a = 16, 256
            kv_a = msa_fp4.pack_rows(jnp.asarray(
                rng.integers(0, 16, (pool_a, PAGE, g * 2 * D), np.uint8)))  # fmt: skip
            kv_sc = jnp.asarray(
                rng.uniform(0.01, 0.03, (pool_a, msa_fp4.scale_rows(g), PAGE)), jnp.float32)
            aq = jnp.asarray(rng.standard_normal((T, g * hg, D)), jnp.bfloat16)
            blk = rng.integers(0, max(1, ctx // PAGE), (T, g, A.topk)).astype(np.float32)
            acand = np.concatenate([np.zeros_like(blk), blk], -1).reshape(1, T, -1)
            acand = jnp.asarray(np.repeat(acand, A.dcp, 0), jnp.float32)
            case = f"ctx{ctx // 1000}K T{T}"
            print(f"CASE {case} reqs {reqs} live_pages {int(lp[:reqs].sum())} "
                  f"(one {PAGE * D // 2 + 4 * PAGE} B copy each) groups(pps{pps_small}) {groups}",
                  flush=True)  # fmt: skip

            def scores_fn(q, idx):
                q = msa_fp4.rotate_queries(q)
                return msa.partial_block_scores(
                    q, idx, lens, tb, cu, nseq, shards=1, interpret=A.smoke
                ).reshape(g * T, 1, -1)

            def chain_fn(q, idx):
                # As msa_write_and_candidates_dcp's decode branch.
                s_ = scores_fn(q, idx)
                c_s, c_b = msa_dcp.local_candidates(
                    s_, jnp.tile(pos, g), block_size=PAGE, topk=A.topk, init_blocks=0,
                    local_blocks=1, rank=rank, dcp=A.dcp, interpret=A.smoke,
                )  # fmt: skip
                return msa_dcp.pack_candidates(c_s, c_b)

            def attn_fn(q, cand):
                return msa_dcp.msa_attend_dcp(
                    q, kv_a, cand, sl, tb, cu, sm_scale=0.088, topk=A.topk, rank=rank,
                    dcp=A.dcp, scale_cache=kv_sc, interpret=A.smoke,
                )  # fmt: skip

            def kernel_fn(q, idx):
                q = msa_fp4.rotate_queries(q)
                folded, _ = msa.fold_index_heads(q, lens, cu)
                plan = msa_indexer.class_plan(
                    folded[:, None], idx, lens, tb, g * cu, nseq, interpret=A.smoke,
                    fp8_q=False, **msa.block_score_options(g),
                )  # fmt: skip
                return plan.small().scores

            fns = {"chain": chain_fn, "scores": scores_fn, "kernel": kernel_fn}

            def chain(fn, n, x, idx):
                def body(_, c):
                    link, acc = c
                    y = fn(x + link, idx)
                    v = y.reshape(-1)[0].astype(jnp.float32)
                    return (v * 0).astype(x.dtype), acc + v

                init = (jnp.zeros((), x.dtype), jnp.zeros((), jnp.float32))
                return jax.lax.fori_loop(0, n, body, init)[1]

            ref = []

            def run_arm(name, kv):
                apply_arm(kv, base_env, base_pps)
                cand = np.asarray(jax.jit(chain_fn)(iq, idx))
                sc = np.asarray(jax.jit(scores_fn)(iq, idx)).reshape(g, T, -1)
                req = np.minimum(np.arange(T) // ROWS, reqs - 1)
                live = np.arange(sc.shape[-1])[None, :] < lp[req][:, None]
                sc = np.where(live[None], sc, 0)
                if not ref:
                    ref.append((cand, sc, {}))
                same_c = cand.view(np.uint32).tobytes() == ref[0][0].view(np.uint32).tobytes()
                same_s = sc.shape == ref[0][1].shape and (
                    sc.view(np.uint32).tobytes() == ref[0][1].view(np.uint32).tobytes()
                )
                try:
                    t0 = time.perf_counter()
                    jax.jit(functools_partial(chain, chain_fn), static_argnums=0).lower(
                        A.layers, iq, idx).compile()  # fmt: skip
                    comp = time.perf_counter() - t0
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                    big = tb.size
                    n_chain = audit(jax.make_jaxpr(chain_fn)(iq, idx).jaxpr, big)
                    n_attn = audit(jax.make_jaxpr(attn_fn)(aq, acand).jaxpr, big)
                    print(f"AUDIT {case} {name}: chain compile {comp:.1f} s, peak RSS {rss:.2f} GiB; "
                          f"pallas calls prefetching the whole {big}-entry table: chain "
                          f"{n_chain[0]}/{n_chain[1]}, decode attention {n_attn[0]}/{n_attn[1]}",
                          flush=True)  # fmt: skip
                except Exception as e:  # the audit must not stop the timings
                    print(f"AUDIT {case} {name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
                out = []
                for part in A.parts.split(","):
                    f = jax.jit(functools_partial(chain, fns[part]), static_argnums=0)

                    def timed(n):
                        jax.block_until_ready(f(n, iq, idx))
                        ts = []
                        for _ in range(A.iters):
                            t0 = time.perf_counter()
                            jax.block_until_ready([f(n, iq, idx) for _ in range(4)])
                            ts.append((time.perf_counter() - t0) / 4)
                        return statistics.median(ts)

                    nlo, nhi = max(1, A.layers // 4), A.layers
                    us = (timed(nhi) - timed(nlo)) / (nhi - nlo) * 1e6
                    ref[0][2].setdefault(part, us)
                    out.append(f"{part} {us:7.1f} ({(us / ref[0][2][part] - 1) * 100:+.1f}%)")
                    if part == "chain" and A.xprof:
                        d = tempfile.mkdtemp(dir=A.xprof)
                        jax.block_until_ready(f(nhi, iq, idx))
                        with jax.profiler.trace(d):
                            jax.block_until_ready(f(nhi, iq, idx))
                        top = op_sums(d, nhi)
                        total = sum(t for _, t in top)
                        print(f"OPS {case} {name}: device {total:.1f} us/layer", flush=True)
                        for n_, t in top[: 16 if environ.get("K24_RAW_OPS") else 10]:
                            print(f"OPS   {t:8.2f}  {n_[:110]}", flush=True)
                print(f"RES {case:16s} {name:12s} " + " | ".join(out)
                      + f" | cands_bitwise {same_c} scores_bitwise {same_s}", flush=True)  # fmt: skip

            for name, kv in arms:
                try:
                    run_arm(name, kv)
                except Exception as e:  # keep the other arms
                    print(f"RES {case:16s} {name:12s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            del idx


def functools_partial(f, fn):
    def g(n, x, idx):
        return f(fn, n, x, idx)

    return g


if __name__ == "__main__":
    main()
