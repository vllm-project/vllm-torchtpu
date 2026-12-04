"""Microbench: the DCP-4 heads merge (several KV heads per group) as served
(`msa_dcp_heads.merge_partials`: LSE all-gather + weighting + bf16
reduce-scatter + unrotation; K25 "merge" weighting kernel as in the c48/c64
env), as the all-to-all + f32 merge, and as one Pallas call
(`msa_dcp_merge_remote`, TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS).

Two chains over the 8 TensorCores of a 2x2x1 slice, mesh (lane 2, dcp 4):

- ``merge``: L chained merges of head-major partials ``[32, T, 128]`` bf16
  and LSEs ``[32, T]`` (each layer's LSEs depend on the previous output
  through a tiny add, the same in every variant);
- ``attn``: the served DCP attention chain of `bench_dcp4_fused_decode`
  (`msa_dcp_heads._dcp_attend`, all served kernels) with only the merge
  switched by the env (variants rs / pm).

Per-layer cost = slope ``(t_L - t_1) / (L - 1)`` of median times. Prints one
JSON line per T: us/layer per variant, pallas-vs-a2a differing elements
(bitwise expected for "pm") and rel L2 vs the served RS merge. Every T
compiles the call on TPU (compile proof at those row counts).

    PYTHONPATH=src python scripts/bench_dcp_merge_remote.py --tokens 48,96,128,256
"""

import argparse
import json
import os
import statistics
import sys
import time

os.environ.setdefault("TPU_MINIMAX_M3_DECODE_GLUE_K25", "merge+fold")
for _k, _v in (
    ("TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL", "1"),
    ("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL", "1"),
    ("TPU_TIGHT_VMEM", "1"),
):
    os.environ.setdefault(_k, _v)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads  # noqa: E402

LANE, AXIS = "lane", "dcp"
DCP, HL, D = 4, 8, 128
BOTH, LANES = (LANE, AXIS), 2


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="48,96,128,256")
    p.add_argument("--mode", default="merge", choices=("merge", "attn"))
    p.add_argument("--variants", default="rs,a2a,pm,pmp")
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU interpret, 1 group")
    return p.parse_args()


def _set_flag(variant):
    envs.TPU_MINIMAX_M3_DCP_MERGE_PALLAS_MAX_TOKENS = (
        1024 if variant in ("pm", "pmp") else 0
    )


def merge_program(mesh, num_layers, variant, interpret):
    pipelined = variant == "pmp"

    def body(rank, outs, lses):
        res, link = [], None
        r = rank[0]
        for i in range(num_layers):
            lse = lses[i]
            if link is not None:
                lse = lse + link
            if variant in ("pm", "pmp"):
                o = msa_dcp_heads.msa_dcp_merge_remote.merge_partials_remote(
                    outs[i], lse, r, axis=AXIS, dcp=DCP, interpret=interpret,
                    pipelined=pipelined,
                )  # fmt: skip
            else:
                o = msa_dcp_heads.merge_partials(
                    outs[i], lse, AXIS, rs_out_precision=True,
                    a2a=variant == "a2a", interpret=interpret,
                )  # fmt: skip
            link = o[0, 0, 0].astype(jnp.float32) * 0.0
            res.append(o)
        return jnp.stack(res)

    s = P(BOTH)
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(s, P(None, BOTH), P(None, BOTH)),
            out_specs=P(None, None, BOTH),
            check_vma=False,
        )
    )


def merge_inputs(mesh, T, L, rng):
    n = LANES * DCP
    nh = DCP * HL
    out = rng.standard_normal((L, n * nh, T, D)).astype(np.float32)
    lse = (rng.standard_normal((L, n * nh, T)) * 3 + 5).astype(np.float32)
    dead = rng.uniform(size=(L, n, 1, T)) < 0.1
    dead[:, ::DCP] = False  # every row keeps a live rank
    dead = np.repeat(dead, nh, axis=2).reshape(L, n * nh, T)
    out = np.where(dead[..., None], 0.0, out)
    lse = np.where(dead, -np.inf, lse).astype(np.float32)
    ranks = np.tile(np.arange(DCP, dtype=np.int32), LANES)
    sh = NamedSharding(mesh, P(None, BOTH))
    return (
        jax.device_put(jnp.asarray(ranks), NamedSharding(mesh, P(BOTH))),
        jax.device_put(jnp.asarray(out, jnp.bfloat16), sh),
        jax.device_put(jnp.asarray(lse), sh),
    )


def timed(prog, inputs, iters):
    jax.block_until_ready(prog(*inputs))
    jax.block_until_ready(prog(*inputs))
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(prog(*inputs))
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples) * 1e3, min(samples) * 1e3


def main():
    global BOTH, LANES
    args = _parse()
    if args.smoke:
        args.layers, args.iters = 2, 1
        BOTH, LANES = AXIS, 1
    devs = np.asarray(jax.devices()[: LANES * DCP])
    mesh = (
        Mesh(devs, (AXIS,))
        if LANES == 1
        else Mesh(devs.reshape(LANES, DCP), (LANE, AXIS))
    )
    print(f"mesh {mesh.devices.tolist()} layers {args.layers} mode {args.mode}", flush=True)
    variants = args.variants.split(",")
    if args.mode == "attn":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import bench_dcp4_fused_decode as B  # noqa: E402

        B.BOTH, B.LANES = BOTH, LANES
        from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

        msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
        variants = [v for v in variants if v in ("rs", "pm")]
        battr = argparse.Namespace(
            layers=args.layers, ctx="6000:9000" if args.smoke else "100000:150000",
            pool=20,
        )  # fmt: skip
    for T in (int(x) for x in args.tokens.split(",")):
        rng = np.random.default_rng(args.seed + T)
        if args.mode == "merge":
            inputs = merge_inputs(mesh, T, args.layers, rng)
        else:
            meta, num_pages, q, cands = B.build_step(battr, T, rng)
            inputs = B.build_inputs(mesh, meta, num_pages, q, cands, rng)
        row = {"mode": args.mode, "tokens": T}
        outs = {}
        for v in variants:
            _set_flag(v)
            if args.mode == "merge":
                p1 = merge_program(mesh, 1, v, args.smoke)
                pl_ = merge_program(mesh, args.layers, v, args.smoke)
            else:
                # the env picks the merge at trace time: rs = served, pm = Pallas
                p1 = B.program(mesh, 1, "rs", args.smoke)
                pl_ = B.program(mesh, args.layers, "rs", args.smoke)
            try:
                (t1, t1m), (tl, tlm) = timed(p1, inputs, args.iters), timed(
                    pl_, inputs, args.iters
                )
            except Exception as e:  # report and go on (compile proof per T)
                row[v] = {"error": repr(e)[:400]}
                print(f"T {T:4d} {v:4s} ERROR {e!r}"[:600], flush=True)
                continue
            n = max(args.layers - 1, 1)
            row[v] = dict(
                t1_ms=round(t1, 4),
                tl_ms=round(tl, 4),
                us_per_layer=round((tl - t1) / n * 1e3, 2),
                us_per_layer_min=round((tlm - t1m) / n * 1e3, 2),
            )
            outs[v] = np.asarray(pl_(*inputs).astype(jnp.float32))
            print(f"T {T:4d} {v:4s} {row[v]}", flush=True)
        _set_flag("rs")
        for v in ("pm", "pmp"):
            if v not in outs:
                continue
            f = outs[v]
            row[f"{v}_finite"] = bool(np.isfinite(f).all())
            if "a2a" in outs:
                row[f"{v}_vs_a2a_differ"] = int(np.sum(f != outs["a2a"]))
                row[f"{v}_vs_a2a_maxabs"] = float(np.max(np.abs(f - outs["a2a"])))
            if "rs" in outs:
                a = outs["rs"].astype(np.float64)
                row[f"{v}_vs_rs_rel_l2"] = float(
                    np.linalg.norm(f - a) / max(np.linalg.norm(a), 1e-30)
                )
                row[f"{v}_save_vs_rs_us"] = round(
                    row["rs"]["us_per_layer"] - row[v]["us_per_layer"], 2
                )
                row[f"{v}_save_ms_x60"] = round(row[f"{v}_save_vs_rs_us"] * 60 / 1e3, 3)
        print("MERGE4 " + json.dumps(row), flush=True)
    print("MERGE4_DONE", flush=True)


if __name__ == "__main__":
    main()
