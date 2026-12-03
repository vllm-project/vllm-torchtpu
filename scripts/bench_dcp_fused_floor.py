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
"""Microbench: decomposition and A/B arms of the fused DCP-2 decode attention
(`msa_dcp_fused`) at the served c4 / c16 settings (4-bit KV with a shared
scale page, max-free softmax + MXU mask, TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT
rows+mt by default).

Each arm is ``name=OPT/PROBE[/ENV=V;ENV=V]``: the fused call traced with
TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=OPT, TPU_MINIMAX_M3_DCP_FUSED_DECODE_PROBE
=PROBE (removal arms, `msa_dcp_fused.PROBE_ENV`) and the extra env. The
per-layer cost is the slope ``(t_L - t_1) / (L - 1)`` of L chained layers
(`bench_dcp_fused_decode.program`'s chain). Arms with no probe are compared
bit for bit with the first arm.

    PYTHONPATH=.:src python scripts/bench_dcp_fused_floor.py --tokens 8 \\
        --ctx 76000:80000 --max-seqs 4 --arms base=rows+mt/,empty=rows+mt/empty
"""

import argparse
import json
import os
import statistics
import sys
import time

os.environ.setdefault("TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL", "1")
os.environ.setdefault("TPU_TIGHT_VMEM", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

import bench_dcp_fused_decode as base_bench  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa,
    msa_dcp,
    msa_attention_lse,
    msa_dcp_fused,
    msa_fp4,
)

AXIS = base_bench.AXIS
D, TOPK = base_bench.D, base_bench.TOPK


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="8")
    p.add_argument("--layers", type=int, default=30)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--ctx", default="76000:80000")
    p.add_argument("--pool", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seqs", type=int, default=4)
    p.add_argument("--table-pages", type=int, default=4096)
    p.add_argument("--row0", type=int, default=4, help="shared scale page row")
    p.add_argument("--arms", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--scores", action="store_true",
                   help="layers take block scores [T, 1, P]: candidates call + fused, or folded (env MSAFLOOR_FOLD=1)")
    p.add_argument("--trace-dir", default="", help="xprof trace of the L-layer program per traced arm")
    p.add_argument("--trace-arms", default="", help="comma list of arm names to trace (default all)")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def _arms(spec):
    out = []
    for item in spec.split(","):
        name, rest = item.split("=", 1)
        parts = rest.split("/")
        opt = parts[0]
        prb = parts[1] if len(parts) > 1 else ""
        env = {}
        if len(parts) > 2 and parts[2]:
            for kv in parts[2].split(";"):
                k, v = kv.split(":", 1) if ":" in kv else kv.split("=", 1)
                env[k] = v
        out.append((name, opt, prb, env))
    return out


FOLD = dict(init_blocks=1, local_blocks=1, depth=6)


def program(mesh, num_layers, interpret, row0, scores_mode=False):
    fold = os.environ.get("MSAFLOOR_FOLD", "0") == "1"

    def body(rank, q, kv, cands, seq_lens, tables, cu, scale, had):
        outs = []
        link = None
        scale = msa_fp4.with_row0(scale, row0)
        num_tokens = q.shape[2]
        pos = msa.token_positions(num_tokens, seq_lens, cu)[1]
        for layer in range(num_layers):
            c = cands[layer]
            if link is not None:
                c = c + link
            kw = {}
            if scores_mode and fold:
                # MSAFLOOR_FOLD_LOCAL: a different forced-local count (a fault for tests).
                local = int(os.environ.get("MSAFLOOR_FOLD_LOCAL", FOLD["local_blocks"]))
                kw = {"from_scores": dict(FOLD, local_blocks=local)}
            elif scores_mode:  # served: the candidates call, then the fused call
                c = msa_dcp.decode_candidates_packed(
                    c, pos, block_size=base_bench.PAGE, topk=TOPK, init_blocks=1,
                    local_blocks=1, rank=rank, dcp=2, depth=6, interpret=interpret,
                )  # fmt: skip
            out = msa_dcp_fused.fused_attend_and_merge(
                rank, q[layer], kv, c, seq_lens, tables, cu, scale, had,
                axis=AXIS, dcp=2, sm_scale=D**-0.5, topk=TOPK, interpret=interpret, **kw,
            )  # fmt: skip
            link = out[0, 0].astype(jnp.float32) * 0.0
            outs.append(out)
        return jnp.stack(outs)

    s, ls, r = P(AXIS), P(None, AXIS), P()
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(s, ls, s, ls, r, r, r, s, r),
            out_specs=P(None, AXIS),
            check_vma=False,
        )
    )


def main():
    args = _parse()
    msa_attention_lse.MAX_FREE = True
    msa_attention_lse.MXU_MASK = True
    if args.smoke:
        args.layers, args.iters, args.rounds = 3, 1, 1
    mesh = Mesh(np.asarray(base_bench._pair()), (AXIS,))
    print(f"devices {list(mesh.devices)}; layers {args.layers}", flush=True)
    arms = _arms(args.arms)
    for T in (int(x) for x in args.tokens.split(",")):
        rng = np.random.default_rng(args.seed + T)
        meta, num_pages, q, cands = base_bench.build_step(args, T, rng)
        if args.scores:
            # Per-rank block scores over the table's columns (rank r's rows r*T..).
            cands = rng.standard_normal((args.layers, 2 * T, 1, args.table_pages)).astype(np.float32)
        inputs = base_bench.build_inputs(mesh, meta, num_pages, q, cands, rng, True)
        row = {"tag": args.tag, "tokens": T, "ctx": args.ctx, "max_seqs": args.max_seqs,
               "pages_per_rank": num_pages}  # fmt: skip
        outs = {}
        first = None
        compiled = {}
        for name, opt, prb, env in arms:
            saved = {}
            settings = {msa_dcp_fused.FUSED_OPT_ENV: opt, msa_dcp_fused.PROBE_ENV: prb}
            settings.update(env)
            for k, v in settings.items():
                saved[k] = os.environ.get(k)
                os.environ[k] = v
            try:
                jax.clear_caches()
                progs = [
                    program(mesh, n, args.smoke, args.row0, args.scores).lower(*inputs).compile()
                    for n in (1, args.layers)
                ]
                res = np.asarray(progs[1](*inputs).astype(jnp.float32))
                compiled[name] = progs
            except Exception as e:  # noqa: BLE001
                print(f"T {T:4d} {name} ERR {type(e).__name__}: {str(e)[:1500]}", flush=True)
                row[name] = f"ERR {type(e).__name__}"
                continue
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            row[name] = {"finite": bool(np.isfinite(res).all())}
            if first is None:
                first = name
                outs[name] = res
            elif not prb:
                row[name]["bitwise_vs_" + first] = bool(np.array_equal(res, outs[first]))
                diff = res.astype(np.float64) - outs[first].astype(np.float64)
                denom = np.linalg.norm(outs[first].astype(np.float64)) or 1.0
                row[name]["rel_l2"] = float(np.linalg.norm(diff) / denom)

        def timed(prog):
            jax.block_until_ready(prog(*inputs))
            samples = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                jax.block_until_ready(prog(*inputs))
                samples.append(time.perf_counter() - t0)
            return statistics.median(samples) * 1e3

        # Rounds over all arms (drift hits every arm alike); per arm the
        # median of the per-round slopes and their spread.
        slopes = {name: [] for name in compiled}
        n = max(args.layers - 1, 1)
        for _ in range(args.rounds):
            for name, (p1, pl_) in compiled.items():
                t1, tl = timed(p1), timed(pl_)
                slopes[name].append((tl - t1) / n * 1e3)
        if args.trace_dir:
            want = set(args.trace_arms.split(",")) if args.trace_arms else set(compiled)
            for name, (_, pl_) in compiled.items():
                if name not in want:
                    continue
                jax.block_until_ready(pl_(*inputs))
                with jax.profiler.trace(os.path.join(args.trace_dir, f"{args.tag}_t{T}_{name}")):
                    for _ in range(3):
                        jax.block_until_ready(pl_(*inputs))
        for name, xs in slopes.items():
            row[name]["us"] = round(statistics.median(xs), 3)
            row[name]["us_rounds"] = [round(x, 2) for x in xs]
            print(
                f"T {T:4d} {name:14s} us/layer {row[name]['us']:7.2f} rounds "
                f"{row[name]['us_rounds']} "
                f"{ {k: v for k, v in row[name].items() if k.startswith(('bitwise', 'rel'))} }",
                flush=True,
            )
        print("MSAFLOOR " + json.dumps(row, default=str), flush=True)


if __name__ == "__main__":
    main()
