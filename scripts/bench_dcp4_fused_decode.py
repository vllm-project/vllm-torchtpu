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
"""Microbench: the DCP-4 decode attention over 2 KV heads per group,
unfused (`msa_dcp_heads._dcp_attend` with the served bf16 reduce-scatter
merge, and with the all-to-all merge) vs fused
(`msa_dcp_fused4.fused_attend_and_merge`).

One SPMD program over the 8 TensorCores of a 2x2x1 slice, mesh (lane 2,
dcp 4) as `get_or_create_dcp_mesh` builds it, runs L chained layers (each
layer's candidates depend on the previous layer's output through a tiny add,
the same in every variant); the per-layer cost is the slope ``(t_L - t_1) /
(L - 1)`` of median times. Requests are 8 verify rows over 100-150K tokens
of context, 4-bit KV (the layer's scales at row 4 of a shared scale page),
top-16 blocks per KV head with a request's rows picking from a pool of ~20
blocks (as served). Prints one JSON line per T plus the outputs' agreement:
fused vs a2a element count that differs (bitwise expected), fused vs the
served RS merge rel L2.

    PYTHONPATH=src python scripts/bench_dcp4_fused_decode.py --tokens 8,32,64,128
"""

import argparse
import json
import os
import statistics
import time

from minimax_knob_env import environ  # noqa: E402  (scripts/)

# The served c48 / c64 (DCP 4) decode settings of the unfused path.
for _k, _v in (
    ("msa_decode_work_list_kernel", "1"),
    ("msa_decode_one_call", "1"),
    ("TPU_TIGHT_VMEM", "1"),
):
    environ.setdefault(_k, _v)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.models.minimax_m3.experimental.kernels import (  # noqa: E402
    msa_attention_lse,
    msa_dcp_fused4,
    msa_dcp_heads,
    msa_fp4,
)

LANE, AXIS = "lane", "dcp"
DCP, PAGE, D, HL, G, TOPK, ROWS = 4, 128, 128, 8, 2, 16, 8
ROW0 = 4  # the layer's K/V scale rows on a shared scale page
# The sharded axes and the number of DCP groups (lanes). The CPU interpreter
# takes remote DMAs on a 1-D mesh only: --smoke runs one group.
BOTH, LANES = (LANE, AXIS), 2


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="8,32,64,128")
    p.add_argument("--variants", default="rs,a2a,fused")
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--ctx", default="100000:150000")
    p.add_argument("--pool", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU interpret, tiny shapes")
    p.add_argument("--probe", action="store_true", help="only the ref-view probes")
    return p.parse_args()


def build_step(args, num_tokens, rng):
    reqs = num_tokens // ROWS
    lo, hi = (int(x) for x in args.ctx.split(":"))
    ctx = rng.integers(lo, hi + 1, reqs)
    seq_lens = ctx + ROWS
    logical = -(-seq_lens // (DCP * PAGE))
    max_seqs = max(reqs, 16)
    pps = int(-(-(hi + ROWS) // (DCP * PAGE)))
    num_pages = int(logical.sum()) + 1
    tables = np.zeros((max_seqs, pps), np.int32)
    pages = rng.permutation(np.arange(1, num_pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = pages[at : at + logical[j]]
        at += logical[j]
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq_lens
    cu = np.full(max_seqs + 1, num_tokens, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
    meta = (sl, tables.reshape(-1), cu)

    def candidates():
        """[dcp, T, G * 2 * topk] packed candidates of each rank (one group)."""
        out = np.zeros((DCP, num_tokens, G, 2 * TOPK), np.float32)
        out[..., :TOPK] = -np.inf
        out[..., TOPK:] = -1
        for j in range(reqs):
            nb = int(-(-seq_lens[j] // PAGE))
            for g in range(G):
                pool = rng.choice(np.arange(1, nb - 1), args.pool, replace=False)
                for i in range(ROWS):
                    own = (ctx[j] + i) // PAGE
                    picks = rng.choice(pool[pool != own], TOPK - 2, replace=False)
                    blocks = np.concatenate([[0, own], picks])
                    scores = np.concatenate(
                        [[3e38, 2e38], rng.standard_normal(TOPK - 2)]
                    )
                    for r in range(DCP):
                        m = blocks % DCP == r
                        b, s = blocks[m], scores[m]
                        order = np.lexsort((b, -s))
                        t = j * ROWS + i
                        out[r, t, g, : m.sum()] = s[order]
                        out[r, t, g, TOPK : TOPK + m.sum()] = b[order]
        return out.reshape(DCP, num_tokens, -1)

    L = args.layers
    # every lane (DCP group) takes the same candidates: [L, lanes * dcp * T, W]
    cands = np.stack([candidates() for _ in range(L)])
    cands = np.concatenate([cands] * LANES, axis=1)
    cands = cands.reshape(L, LANES * DCP * num_tokens, -1)
    q = rng.standard_normal((L, num_tokens, LANES * DCP * HL, D)).astype(np.float32)
    return meta, num_pages, q, cands


def build_inputs(mesh, meta, num_pages, q, cands, rng):
    both = BOTH
    sh = NamedSharding(mesh, P(both))
    rep = NamedSharding(mesh, P())
    qsh = NamedSharding(mesh, P(None, None, both))
    csh = NamedSharding(mesh, P(None, both))
    n = LANES * DCP * num_pages
    kv = jax.jit(
        lambda key: jax.random.randint(
            key, (n, PAGE // 8, 4, 2 * G * D), 0, 256, jnp.int32
        ).astype(jnp.uint8),
        out_shardings=sh,
    )(jax.random.PRNGKey(int(rng.integers(1 << 30))))
    scale = jax.jit(
        lambda key: jax.random.uniform(key, (n, 8, PAGE), jnp.float32, 0.02, 0.1),
        out_shardings=sh,
    )(jax.random.PRNGKey(int(rng.integers(1 << 30))))
    qd = jax.device_put(jnp.asarray(q, jnp.bfloat16), qsh)
    qd = jax.jit(msa_fp4.rotate_queries, out_shardings=qsh)(qd)
    ranks = np.tile(np.arange(DCP, dtype=np.int32), LANES)
    return (
        jax.device_put(jnp.asarray(ranks), sh),
        qd,
        kv,
        scale,
        jax.device_put(jnp.asarray(cands), csh),
        *(jax.device_put(jnp.asarray(m), rep) for m in meta),
    )


def program(mesh, num_layers, variant, interpret):
    def layer(rank, q, kv, scale, c, seq_lens, tables, cu):
        if variant == "fused":
            return msa_dcp_fused4.fused_attend_and_merge(
                rank, q, kv, scale, c, seq_lens, tables, cu,
                axis=AXIS, dcp=DCP, sm_scale=D**-0.5, topk=TOPK,
                interpret=interpret,
            )  # fmt: skip
        return msa_dcp_heads._dcp_attend(
            q, kv, scale, c, seq_lens, tables, cu,
            axis=AXIS, rank=rank, dcp=DCP, sm_scale=D**-0.5, topk=TOPK,
            rs_out_precision=True, interpret=interpret,
            merge_a2a=variant == "a2a",
        )  # fmt: skip

    def body(rank, q, kv, scale, cands, seq_lens, tables, cu):
        scale = msa_fp4.with_row0(scale, ROW0)
        outs, link = [], None
        for i in range(num_layers):
            c = cands[i]
            if link is not None:
                c = c + link
            out = layer(rank, q[i], kv, scale, c, seq_lens, tables, cu)
            link = out[0, 0, 0].astype(jnp.float32) * 0.0
            outs.append(out)
        return jnp.stack(outs)

    both = BOTH
    s, r = P(both), P()
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(s, P(None, None, both), s, s, P(None, both), r, r, r),
            out_specs=P(None, None, both),
            check_vma=False,
        )
    )


def probes(interpret=False):
    """Mosaic checks of the ref views the first fused kernel fed the attention
    body: a dynamic 8-row read / write through a view of a larger buffer
    (squeezed index, static leading slice; i32, bf16, f32) and an SMEM row
    of a 2-D work-list buffer. Prints the mismatching element count each."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rng = np.random.default_rng(1)
    n8 = 8  # 8-row tiles

    def run(kernel, ins, out_shape, scratch=()):
        return pl.pallas_call(
            kernel,
            out_shape=out_shape,
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * len(ins),
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=list(scratch),
            interpret=interpret,
        )(*ins)

    res = {}
    # 1. squeezed index then dynamic rows (keys.at[h] -> .at[rows, :]), i32
    x = jnp.asarray(rng.integers(0, 1 << 20, (2, 64, 16)), jnp.int32)

    def k1(x_ref, o_ref):
        view = x_ref.at[1]

        def body(i, c):
            rows = pl.ds(pl.multiple_of(i * n8, n8), n8)
            o_ref[rows, :] = view.at[rows, :][...]
            return c

        jax.lax.fori_loop(0, 8, body, 0)

    got = run(k1, [x], jax.ShapeDtypeStruct((64, 16), jnp.int32))
    res["squeeze_i32_read"] = int(np.sum(np.asarray(got) != np.asarray(x[1])))
    # 2. static leading slice then dynamic rows (q.at[heads] -> .at[:, rows]), bf16
    y = jnp.asarray(rng.standard_normal((32, 64, 128)), jnp.bfloat16)

    def k2(y_ref, o_ref):
        view = y_ref.at[pl.ds(16, 16)]

        def body(i, c):
            rows = pl.ds(pl.multiple_of(i * n8, n8), n8)
            o_ref[:, rows, :] = view.at[:, rows, :][...].astype(jnp.float32)
            return c

        jax.lax.fori_loop(0, 8, body, 0)

    got = run(k2, [y], jax.ShapeDtypeStruct((16, 64, 128), jnp.float32))
    want = np.asarray(y[16:].astype(jnp.float32))
    res["slice_bf16_read"] = int(np.sum(np.asarray(got) != want))
    # 3. static leading slice then dynamic rows, f32 store (part_o.at[heads])
    z = jnp.asarray(rng.standard_normal((16, 64, 128)), jnp.float32)

    def k3(z_ref, o_ref):
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
        view = o_ref.at[pl.ds(16, 16)]

        def body(i, c):
            rows = pl.ds(pl.multiple_of(i * n8, n8), n8)
            view.at[:, rows, :][...] = z_ref[:, rows, :]
            return c

        jax.lax.fori_loop(0, 8, body, 0)

    got = np.asarray(run(k3, [z], jax.ShapeDtypeStruct((32, 64, 128), jnp.float32)))
    res["slice_f32_write"] = int(np.sum(got[16:] != np.asarray(z))) + int(
        np.sum(got[:16] != 0)
    )
    # 4. squeezed index then dynamic rows, f32 [1, tiles, 1, R] lse-like store
    w = jnp.asarray(rng.standard_normal((4, 1, 128)), jnp.float32)

    def k4(w_ref, o_ref):
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
        view = o_ref.at[pl.ds(1, 1)]

        def body(i, c):
            view.at[:, pl.ds(i, 1)][...] = w_ref[pl.ds(i, 1)][None]
            return c

        jax.lax.fori_loop(0, 4, body, 0)

    got = np.asarray(run(k4, [w], jax.ShapeDtypeStruct((2, 4, 1, 128), jnp.float32)))
    res["slice_lse_write"] = int(np.sum(got[1] != np.asarray(w))) + int(
        np.sum(got[0] != 0)
    )
    # 5. SMEM [G, L] work list rows filled by DMA, read through row views
    L = 896
    v = jnp.asarray(rng.integers(0, 1 << 20, (2, 1, L)), jnp.int32)

    def k5(v_ref, o_ref, s_ref, sem):
        for h in range(2):
            c = pltpu.make_async_copy(v_ref.at[h], s_ref.at[pl.ds(h, 1)], sem.at[0])
            c.start()
            c.wait()
        for h in range(2):
            row = s_ref.at[h].at[pl.ds(512, 256)]

            def body(j, c, row=row, h=h):
                o_ref[h, j] = row[j]
                return c

            jax.lax.fori_loop(0, 256, body, 0)

    got = pl.pallas_call(
        k5,
        out_shape=jax.ShapeDtypeStruct((2, 256), jnp.int32),
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        scratch_shapes=[pltpu.SMEM((2, L), jnp.int32), pltpu.SemaphoreType.DMA((1,))],
        interpret=interpret,
    )(v)
    res["smem_rows"] = int(np.sum(np.asarray(got) != np.asarray(v[:, 0, 512:768])))
    print("DATTN4_PROBE " + json.dumps(res), flush=True)


def main():
    global BOTH, LANES
    args = _parse()
    if args.probe:
        probes(interpret=args.smoke)
        return
    if args.smoke:
        args.layers, args.iters, args.ctx = 2, 1, "6000:9000"
        BOTH, LANES = AXIS, 1
    # The served score bound is far below the max-free limit.
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    devs = np.asarray(jax.devices()[: LANES * DCP])
    if LANES == 1:
        mesh = Mesh(devs, (AXIS,))
    else:
        mesh = Mesh(devs.reshape(LANES, DCP), (LANE, AXIS))
    print(f"mesh {mesh.devices.tolist()} layers {args.layers}", flush=True)
    variants = args.variants.split(",")
    for T in (int(x) for x in args.tokens.split(",")):
        rng = np.random.default_rng(args.seed + T)
        meta, num_pages, q, cands = build_step(args, T, rng)
        inputs = build_inputs(mesh, meta, num_pages, q, cands, rng)
        row = {"tokens": T, "pages_per_rank": num_pages}
        outs = {}
        for v in variants:
            p1 = program(mesh, 1, v, args.smoke)
            pl_ = program(mesh, args.layers, v, args.smoke)

            def timed(prog, inputs=inputs):
                jax.block_until_ready(prog(*inputs))
                jax.block_until_ready(prog(*inputs))
                samples = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    jax.block_until_ready(prog(*inputs))
                    samples.append(time.perf_counter() - t0)
                return statistics.median(samples) * 1e3, min(samples) * 1e3

            (t1, t1m), (tl, tlm) = timed(p1), timed(pl_)
            n = max(args.layers - 1, 1)
            row[v] = dict(
                t1_ms=round(t1, 4),
                tl_ms=round(tl, 4),
                us_per_layer=round((tl - t1) / n * 1e3, 2),
                us_per_layer_min=round((tlm - t1m) / n * 1e3, 2),
            )
            outs[v] = np.asarray(pl_(*inputs).astype(jnp.float32))
            print(f"T {T:4d} {v:6s} {row[v]}", flush=True)
        if "fused" in outs:
            f = outs["fused"]
            row["finite"] = bool(np.isfinite(f).all())
            if "a2a" in outs:
                row["fused_vs_a2a_differ"] = int(np.sum(f != outs["a2a"]))
                # [L, T, heads, D]: differing elements per 8-row tile
                bad = (f != outs["a2a"]).reshape(f.shape[0], T // ROWS, -1)
                row["differ_per_tile"] = bad.sum(axis=(0, 2)).tolist()
                row["size"] = int(f.size)
            if "rs" in outs:
                a = outs["rs"].astype(np.float64)
                row["fused_vs_rs_rel_l2"] = float(
                    np.linalg.norm(f - a) / max(np.linalg.norm(a), 1e-30)
                )
                row["save_vs_rs_us"] = round(
                    row["rs"]["us_per_layer"] - row["fused"]["us_per_layer"], 2
                )
                row["save_vs_rs_ms_x57"] = round(row["save_vs_rs_us"] * 57 / 1e3, 3)
            if "a2a" in outs:
                row["save_vs_a2a_us"] = round(
                    row["a2a"]["us_per_layer"] - row["fused"]["us_per_layer"], 2
                )
        print("DATTN4 " + json.dumps(row), flush=True)
    print("DATTN4_DONE", flush=True)


if __name__ == "__main__":
    main()
