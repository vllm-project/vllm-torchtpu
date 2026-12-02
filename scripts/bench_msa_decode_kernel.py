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
"""Microbench: the served c48 / c64 DCP-4 MSA decode attention of one rank
(`msa_dcp.msa_attend_selected_dcp`: page keys, work-list kernel, one
`minimax_m3_msa_sparse_attention_lse` call over both KV heads) on one
TensorCore, per variant:

  base       served S1 env (ONE_CALL, WORK_LIST_KERNEL, max-free, MXU mask,
             K1=1, K16=1)
  nop        K16 "nop" probe: page copies, no attention work (wrong output)
  nopd       K16 "nopd" probe: no copies, no attention work (wrong output)
  pair       TPU_MINIMAX_M3_MSA_DECODE_OPT=pair (table scalar-prefetched)
  pairrows   TPU_MINIMAX_M3_MSA_DECODE_OPT=pair+rows

L chained layers in one program (each layer's selection depends on the
previous output through a zero add); per-layer cost = (t_L - t_1) / (L - 1)
of median times. Requests: 8 verify rows, 100-150K context, top-16 blocks per
KV head, each row = block 0 + its own block + 14 from a per-request pool of
`--pool` blocks (served-like); this rank holds every 4th block. Table: 64+
sequences x 2048 pages (s32[131072], as served). Prints one JSON line per
(T, pool) with us/layer per variant, x60 ms/step, and bitwise flags vs base.
"""

import argparse
import json
import os
import statistics
import time

for _k, _v in (
    ("TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL", "1"),
    ("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL", "1"),
    ("TPU_TIGHT_VMEM", "1"),
    ("TPU_MINIMAX_M3_MSA_PREFILL_K1", "1"),
    ("TPU_MINIMAX_M3_KV4_SHARED_SCALES", "1"),
):
    os.environ.setdefault(_k, _v)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp,
    msa_fp4,
)

PAGE, D, TOPK, ROWS, RANK, ROW0 = 128, 128, 16, 8, 1, 4
# --dcp 4 (c48 / c64): 2 KV heads a rank, 32 query heads; --dcp 2 (c4 / c16 /
# c32): 1 KV head, 16 query heads. Table: 1M tokens / (DCP * PAGE) a sequence.
DCP, G, HQ, PPS_SEQ, MAX_SEQS = 4, 2, 32, 2048, 64
K16 = "rls+one+k2560"
VARIANTS = {
    "base": {"K16": K16, "OPT": ""},
    "nop": {"K16": K16 + "+nop", "OPT": ""},
    "nopd": {"K16": K16 + "+nopd", "OPT": ""},
    "pair": {"K16": K16, "OPT": "pair"},
    "pairrows": {"K16": K16, "OPT": "pair+rows"},
    # TPU_MINIMAX_M3_MSA_DECODE_ROW_SPAN=1: table-row windows copy only the
    # rows their group spans.
    "span": {"K16": K16, "OPT": "", "SPAN": 1},
    "pairrowsspan": {"K16": K16, "OPT": "pair+rows", "SPAN": 1},
    "pairrowsnop": {"K16": K16 + "+nop", "OPT": "pair+rows"},
    "pairrowsspannop": {"K16": K16 + "+nop", "OPT": "pair+rows", "SPAN": 1},
    # TPU_MINIMAX_M3_MSA_DECODE_DIRECT_PAGES=1: page ids resolved before the
    # kernel, no table / row ring in it.
    "direct": {"K16": K16, "OPT": "", "DIRECT": 1},
    "pairdirect": {"K16": K16, "OPT": "pair", "DIRECT": 1},
    "pairrowsdirect": {"K16": K16, "OPT": "pair+rows", "DIRECT": 1},
    "pairdirectnop": {"K16": K16 + "+nop", "OPT": "pair", "DIRECT": 1},
    # ROW_SPAN=w<N>: one N-row window copy when the group spans <= N rows.
    "pairrowsw4": {"K16": K16, "OPT": "pair+rows", "SPAN": "w4"},
    "pairrowsw8": {"K16": K16, "OPT": "pair+rows", "SPAN": "w8"},
    "pairrowsw2": {"K16": K16, "OPT": "pair+rows", "SPAN": "w2"},
    "w4": {"K16": K16, "OPT": "", "SPAN": "w4"},
    "pairrowsw4nop": {"K16": K16 + "+nop", "OPT": "pair+rows", "SPAN": "w4"},
    # probe (same bits): table-row copies on DMA queue 1
    "pairrowsq1": {"K16": K16, "OPT": "pair+rows", "RQ": 1},
    "pairrowsw4q1": {"K16": K16, "OPT": "pair+rows", "SPAN": "w4", "RQ": 1},
    # rows copied N groups ahead (default 2)
    "pairrowsa4": {"K16": K16, "OPT": "pair+rows", "AHEAD": 4},
    "pairrowsa6": {"K16": K16, "OPT": "pair+rows", "AHEAD": 6},
    "pairrowsa10": {"K16": K16, "OPT": "pair+rows", "AHEAD": 10},
    # probes (wrong output): no table rows at all; and also no compute
    "pairnorows": {"K16": K16, "OPT": "pair+rows", "NOROWS": 1},
    "pairnorowsnop": {"K16": K16 + "+nop", "OPT": "pair+rows", "NOROWS": 1},
    # one page-sized wait per page (loop) instead of per set bit
    "pairrowswl": {"K16": K16, "OPT": "pair+rows", "WL": 1},
    "pairrowswlnop": {"K16": K16 + "+nop", "OPT": "pair+rows", "WL": 1},
    # probes (wrong output): no page waits; no waits and no rows
    "pairnowaitnop": {"K16": K16 + "+nop", "OPT": "pair+rows", "NOWAIT": 1},
    "pairnowaitnorowsnop": {"K16": K16 + "+nop", "OPT": "pair+rows", "NOWAIT": 1,
                            "NOROWS": 1},
}


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="128,256,384,512")
    p.add_argument("--pools", default="20")
    p.add_argument("--variants", default="base,nop,nopd,pair,pairrows")
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--ctx", default="100000:150000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU interpret, tiny")
    p.add_argument("--dcp", type=int, default=4, choices=(2, 4))
    p.add_argument("--max-seqs", type=int, default=0, help="table rows (0: 64 / 32)")
    return p.parse_args()


def build(args, num_tokens, pool, rng):
    reqs = num_tokens // ROWS
    lo, hi = (int(x) for x in args.ctx.split(":"))
    ctx = rng.integers(lo, hi + 1, reqs)
    seq_lens = ctx + ROWS
    max_seqs = max(reqs, MAX_SEQS)
    mine = -(-seq_lens // (DCP * PAGE))  # this rank's logical pages per seq
    num_pages = int(mine.sum()) + 1
    tables = np.zeros((max_seqs, PPS_SEQ), np.int32)
    perm = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : mine[j]] = perm[at : at + mine[j]]
        at += mine[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, num_tokens, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS

    def selection():
        sel = np.full((num_tokens, G, TOPK), -1, np.int32)
        for j in range(reqs):
            nb = int(-(-seq_lens[j] // PAGE))
            for g in range(G):
                pl = rng.choice(np.arange(1, nb - 1), pool, replace=False)
                for i in range(ROWS):
                    own = (ctx[j] + i) // PAGE
                    picks = rng.choice(pl[pl != own], TOPK - 2, replace=False)
                    sel[j * ROWS + i, g] = np.concatenate([[0, own], picks])
        return sel

    sels = np.stack([selection() for _ in range(args.layers)])
    q = rng.standard_normal((num_tokens, HQ, D)).astype(np.float32)
    kv = jax.random.randint(
        jax.random.PRNGKey(int(rng.integers(1 << 30))),
        (num_pages, PAGE // 8, 4, 2 * G * D), 0, 256, jnp.int32,
    ).astype(jnp.uint8)  # fmt: skip
    scale = jax.random.uniform(
        jax.random.PRNGKey(int(rng.integers(1 << 30))),
        (num_pages, 8, PAGE), jnp.float32, 0.02, 0.1,
    )  # fmt: skip
    qd = msa_fp4.rotate_queries(jnp.asarray(q, jnp.bfloat16))
    pages_hit = 0
    for t in range(0, num_tokens, ROWS):  # mean union per tile per head
        for g in range(G):
            u = np.unique(sels[0, t : t + ROWS, g])
            pages_hit += int(np.sum(u % DCP == RANK))
    return (
        qd, kv, scale, jnp.asarray(sels),
        jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu),
    ), pages_hit / max(1, (num_tokens // ROWS) * G)  # fmt: skip


def program(num_layers, interpret):
    def body(q, kv, scale, sels, seq_lens, tables, cu):
        scale = msa_fp4.with_row0(scale, ROW0)
        outs, link = [], None
        for i in range(num_layers):
            sel = sels[i] if link is None else sels[i] + link
            out, lse = msa_dcp.msa_attend_selected_dcp(
                q, kv, sel, seq_lens, tables, cu,
                sm_scale=D**-0.5, rank=RANK, dcp=DCP, scale_cache=scale,
                interpret=interpret,
            )  # fmt: skip
            link = (out[0, 0, 0] * 0).astype(jnp.int32)
            outs.append((out, lse))
        return outs[0], outs[-1]

    return jax.jit(body)


def time_it(fn, ops, iters):
    jax.block_until_ready(fn(*ops))
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*ops))
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e6


def run_variant(name, ops, args):
    v = VARIANTS[name]
    os.environ[msa_attention_lse.K16_ENV] = v["K16"]
    os.environ[msa_attention_lse.DECODE_ROW_SPAN_ENV] = str(v.get("SPAN", 0))
    os.environ["TPU_MINIMAX_M3_MSA_PROBE_ROWS_QUEUE"] = str(v.get("RQ", 0))
    os.environ["TPU_MINIMAX_M3_MSA_DECODE_ROWS_AHEAD"] = str(v.get("AHEAD", 2))
    os.environ["TPU_MINIMAX_M3_MSA_PROBE_NOROWS"] = str(v.get("NOROWS", 0))
    os.environ["TPU_MINIMAX_M3_MSA_DECODE_WAIT_LOOP"] = str(v.get("WL", 0))
    os.environ["TPU_MINIMAX_M3_MSA_PROBE_NOWAIT"] = str(v.get("NOWAIT", 0))
    os.environ[msa_attention_lse.DECODE_DIRECT_PAGES_ENV] = "1" if v.get("DIRECT") else "0"
    if v["OPT"]:
        os.environ[msa_attention_lse.DECODE_OPT_ENV] = v["OPT"]
    else:
        os.environ.pop(msa_attention_lse.DECODE_OPT_ENV, None)
    jax.clear_caches()
    L = args.layers
    f1, fl = program(1, args.smoke), program(L, args.smoke)
    t0 = time.perf_counter()
    res = jax.block_until_ready(fl(*ops))
    compile_s = time.perf_counter() - t0
    t1, tl = time_it(f1, ops, args.iters), time_it(fl, ops, args.iters)
    return (tl - t1) / (L - 1), t1, compile_s, res


def main():
    args = _parse()
    global DCP, G, HQ, PPS_SEQ, MAX_SEQS
    if args.dcp == 2:
        DCP, G, HQ, PPS_SEQ, MAX_SEQS = 2, 1, 16, 4096, 32
    MAX_SEQS = args.max_seqs or MAX_SEQS
    msa_attention_lse.MAX_FREE = True
    msa_attention_lse.MXU_MASK = True
    if args.smoke:
        args.layers, args.iters = 2, 1
    print("devices", jax.devices(), flush=True)
    for pool in (int(x) for x in args.pools.split(",")):
        for T in (int(x) for x in args.tokens.split(",")):
            rng = np.random.default_rng(args.seed + T + pool)
            ops, union = build(args, T, pool, rng)
            line = {"T": T, "pool": pool, "union_pages_per_tile": round(union, 2)}
            ref, results = None, {}
            for name in args.variants.split(","):
                try:
                    per, t1, cs, res = run_variant(name, ops, args)
                except Exception as e:  # noqa: BLE001
                    line[name] = f"ERR {type(e).__name__}: {str(e)[:300]}"
                    print("ERR", name, T, repr(e)[:2000], flush=True)
                    continue
                line[name] = round(per, 2)
                line[name + "_t1"] = round(t1, 2)
                line[name + "_compile_s"] = round(cs, 1)
                if name == "base":
                    ref = res
                if "nop" in name or "norows" in name or "nowait" in name:
                    continue
                results[name] = res
                # vs base; a "span" variant also vs its variant without it
                for tag, other in (
                    ("_bitwise", ref if name != "base" else None),
                    ("_bitwise_vs_nospan", results.get(name.replace("span", "") or "base")
                     if "span" in name else None),
                    ("_bitwise_vs_pairrows", results.get("pairrows")
                     if name.startswith("pairrows") and name != "pairrows"
                     or "direct" in name else None),
                ):
                    if other is not None:
                        line[name + tag] = all(
                            bool(jnp.array_equal(x, y))
                            for x, y in zip(jax.tree.leaves(other), jax.tree.leaves(res))
                        )
            if isinstance(line.get("base"), float):
                for name in ("pair", "pairrows", "span", "pairrowsspan", "direct",
                             "pairdirect", "pairrowsdirect", "pairrowsw4", "pairrowsw8",
                             "pairrowsw2", "w4", "pairrowsq1", "pairrowsw4q1",
                             "pairrowsa4", "pairrowsa6", "pairrowsa10", "pairrowswl"):
                    if isinstance(line.get(name), float):
                        line[name + "_save_ms_x60"] = round(
                            (line["base"] - line[name]) * 60 / 1000, 3
                        )
            print("MSADEC " + json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
