# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 decode step (stack + commit) on one host, without vLLM.

Run as one process over the host's 8 TensorCores, from the repository root::

    python scripts/dsv41f_mk_bench/micro/decode.py plan --rows 1,8,64
    python scripts/dsv41f_mk_bench/micro/decode.py bench --rows 1,8,16 --contexts 8192

``plan`` prints the static VMEM plan of the serving recipe at each row count.
``bench`` generates full-size dummy weights in the stock-derived kernel
layouts on device, then times ``n`` chained decode steps (stack + commit, the
next step's tokens and positions from this step's outputs) inside one
compiled ``fori_loop``: per-step time = ``(T(n2) - T(n1)) / (n2 - n1)``, the
median of ``--repeats`` pairs. ``--group 6`` times DSpark verify steps (6
rows per request); ``--engram-tables host`` reads the Engram rows from pinned
host memory as serving does. Results print as one JSON line per case.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import commit, stack
from vllm_torchtpu.megakernel.deepseek_v41.testing.decode import (
    AXIS,
    CACHE_POOLS,
    ENGRAM_VOCAB,
    PER_RANK,
    TABLES,
    device_scalars,
    dummy_weights,
    engram_geometry,
    engram_modes,
    fresh_pools,
    host_engram_table,
    make_mesh,
    step_inputs,
    weight_bytes,
)


def emit(record: dict) -> None:
    print(json.dumps(record), flush=True)


# -- the chained step --


def chain_fn(spec: stack.StackSpec, cspec: commit.CommitSpec, mesh: Mesh):
    """``f(n, scalars, weights, pools)``: ``n`` chained steps inside one
    shard_map'd ``fori_loop`` (every rank its own copy of the state)."""
    kernel = stack.stack_kernel(spec)
    committer = commit.commit_kernel(cspec)
    scalar_names = list(spec.scalar_shapes())
    weight_names = list(spec.weight_shapes())
    out_names = list(spec.output_shapes())
    shapes = spec.weight_shapes()
    pool_names = list(cspec.pool_shapes())

    def local(n, scalars, weights, pools):
        pools = {k: v.reshape(v.shape[1:]) for k, v in pools.items()}
        scalars = dict(scalars)
        tables = [scalars.pop(k) for k in TABLES]
        scalars = {k: v[0] if k in PER_RANK else v for k, v in scalars.items()}
        scalars["rank"] = scalars["rank"].reshape(1)
        ws = [
            weights[k].reshape(shapes[k][0])
            if shapes[k][2] and weights[k].shape != shapes[k][0]
            else weights[k]
            for k in weight_names
        ]

        def step(_, carry):
            sc, pools = carry
            caches = [pools[CACHE_POOLS[k]] for k in CACHE_POOLS] + tables
            outs = dict(
                zip(out_names, kernel(*(sc[k] for k in scalar_names), *ws, *caches))
            )
            committed = committer(
                sc["positions"],
                sc["swa_pages"],
                sc["swa_first"],
                sc["blocks"],
                jnp.arange(spec.requests, dtype=jnp.int32),
                *(pools[k] for k in pool_names),
                outs["swa_rows"],
                outs["records"],
                outs["record_scales"],
                outs["index_keys"],
                outs["ring_rows"],
            )
            pools = dict(zip(pool_names, committed))
            t, g, nreq = spec.rows, spec.group, spec.requests
            live = jnp.arange(spec.padded) < t
            sc = dict(sc)
            # The next step: every row's greedy token is the next input and
            # each request moves on by its rows (a fully accepted verify).
            sc["ids"] = jnp.where(live, outs["tokens"][:, 0], 0)
            sc["positions"] = jnp.where(live, sc["positions"] + g, -1)
            sc["lengths"] = jnp.where(live, sc["lengths"] + g, 0)
            sc["chunk_start"] = sc["chunk_start"] + g
            mapped = outs["mapped"][:t].reshape(nreq, g)
            if g >= 3:
                history = mapped[:, ::-1][:, :3]
            else:
                prior = sc["prior"].reshape(nreq, 3)
                history = jnp.concatenate([mapped[:, -1:], prior[:, :2]], 1)
            sc["prior"] = history.reshape(-1)
            return sc, pools

        sc, pools = lax.fori_loop(0, n, step, (scalars, pools))
        return sc["ids"][None], {k: v[None] for k, v in pools.items()}

    scalar_specs = {k: P(AXIS) if k in PER_RANK else P() for k in scalar_names}
    scalar_specs |= {k: P() for k in TABLES}
    weight_specs = {k: P(AXIS) if shapes[k][2] else P() for k in weight_names}
    pool_specs = {k: P(AXIS) for k in pool_names}
    fn = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(P(), scalar_specs, weight_specs, pool_specs),
        out_specs=(P(AXIS), pool_specs),
        check_vma=False,
    )
    return jax.jit(fn, donate_argnums=(3,))


# -- commands --


def cmd_plan(args) -> None:
    for rows in args.rows:
        spec = stack.StackSpec(
            rows=rows, group=args.group, block_columns=args.context // 256 + 2
        )
        plan = stack.vmem_plan(spec, strict=False)
        mib = {
            k: round(v / 2**20, 2)
            if isinstance(v, int)
            else {kk: round(vv / 2**20, 2) for kk, vv in v.items()}
            for k, v in plan.items()
        }
        emit(
            {
                "case": "plan",
                "rows": rows,
                "layout": spec.experts_layout,
                "algorithm": spec.algorithm,
                **mib,
            }
        )


def _is_expert(name: str) -> bool:
    return name.startswith("x_")


def cmd_bench(args) -> None:
    """Every (rows, expert layout, context, Engram placement) case in one
    process: the non-expert weights are made once, each expert layout's
    arrays once (the previous layout's are dropped when the layout
    changes)."""
    mesh = make_mesh()
    _, lines = engram_geometry(mesh.devices.size, args.engram_vocab)
    shared, experts_of, engram_of = None, {}, {}
    for rows in args.rows:
        for layout in args.experts_layouts:
            for context in args.contexts:
                base = stack.StackSpec(
                    rows=rows,
                    group=args.group,
                    experts_layout=layout,
                    engram_lines=lines,
                    block_columns=context // 256 + 2,
                )
                t0 = time.perf_counter()
                if shared is None:
                    shared = dummy_weights(base, mesh, only=lambda n: not _is_expert(n))
                kind = base.experts_layout
                if kind not in experts_of:
                    # Drop every reference to the previous layout's arrays
                    # before making the next (HBM).
                    weights = w = None
                    experts_of.clear()
                    jax.clear_caches()
                    experts_of[kind] = dummy_weights(base, mesh, only=_is_expert)
                    emit(
                        {
                            "case": "weights",
                            "layout": kind,
                            "gib_per_rank": round(
                                weight_bytes({**shared, **experts_of[kind]})
                                / 8
                                / 2**30,
                                2,
                            ),
                            "seconds": round(time.perf_counter() - t0, 1),
                        }
                    )
                weights = {**shared, **experts_of[kind]}
                for spec in engram_modes(base, args.engram_tables, args.engram_vocab):
                    w = weights
                    if spec.engram_host:
                        if "host" not in engram_of:
                            engram_of["host"] = host_engram_table(
                                spec, mesh, shared["engram_table"]
                            )
                        w = {**weights, "engram_table": engram_of["host"]}
                    bench_case(args, mesh, spec, w, context)


def bench_case(args, mesh, spec, weights, context) -> None:
    cspec = commit.CommitSpec.for_stack(spec)
    record = {
        "case": "step",
        "rows": spec.rows,
        "group": spec.group,
        "context": context,
        "layout": spec.experts_layout,
        "loop": spec.loop,
        "layers": spec.layers,
        "algorithm": spec.algorithm,
        "engram_tables": spec.engram_tables,
        "modes": [spec.attention_modes[0], spec.index_mode],
        "recipe": [
            spec.qa_depth,
            spec.qb_depth,
            spec.wo_depth,
            bool(spec.moe_prefetch),
        ],
    }
    plan = stack.vmem_plan(spec)
    record["vmem_plan_mib"] = round(plan["peak"] / 2**20, 2)
    try:
        fn = chain_fn(spec, cspec, mesh)
        scalars = device_scalars(
            step_inputs(spec, context, engram_vocab=args.engram_vocab), mesh
        )
        t0 = time.perf_counter()
        compiled = fn.lower(
            jnp.int32(1), scalars, weights, fresh_pools(cspec, mesh)
        ).compile()
        record["compile_s"] = round(time.perf_counter() - t0, 1)
        memory = compiled.memory_analysis()
        if memory is not None:  # XLA temporaries (relayouts show up here)
            record["temp_gib"] = round(memory.temp_size_in_bytes / 2**30, 2)

        def run(n):
            pools = fresh_pools(cspec, mesh)
            jax.block_until_ready(pools)
            t = time.perf_counter()
            ids, _ = compiled(jnp.int32(n), scalars, weights, pools)
            jax.block_until_ready(ids)
            return time.perf_counter() - t, ids

        _, ids = run(1)
        tokens = np.asarray(ids).reshape(spec.ranks, -1)[:, : spec.rows]
        record["ranks_agree"] = bool((tokens == tokens[0]).all())
        record["tokens"] = tokens[0][:4].tolist()
        record["all_tokens"] = tokens[0].tolist()
        # NaN logits pick token 0 (NaN ranks first) and NaN router rows route
        # nowhere, so a NaN step is fast and silent: flag it.
        if not tokens[0].any():
            record["suspect"] = "every greedy token is 0 (NaN hidden states?)"
        samples = []
        run(args.n1)
        run(args.n2)
        for _ in range(args.repeats):
            t1, _ = run(args.n1)
            t2, _ = run(args.n2)
            samples.append(1e3 * (t2 - t1) / (args.n2 - args.n1))
        record["step_ms"] = round(statistics.median(samples), 4)
        record["spread_ms"] = round(max(samples) - min(samples), 4)
        if args.trace:
            # One profiled chain of n1 steps (overlay waits need
            # --xla_tpu_show_overlay_waits_in_profiler=true in LIBTPU_INIT_ARGS).
            name = f"t{spec.rows}_g{spec.group}_c{context}"
            path = os.path.join(args.trace, name)
            with jax.profiler.trace(path):
                run(args.n1)
            record["trace"] = path
    except Exception as error:  # noqa: BLE001
        record["error"] = f"{type(error).__name__}: {str(error)[:2000]}"
    emit(record)


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v]


def _strs(text: str) -> list[str]:
    return [v for v in text.split(",") if v]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--rows", type=_ints, default=[1, 2, 4, 8, 16, 32, 64])
        p.add_argument(
            "--group", type=int, default=1, help="rows per request (6: DSpark verify)"
        )
    sub.choices["plan"].add_argument(
        "--context", type=int, default=8192, help="tokens the page tables hold"
    )
    bench = sub.choices["bench"]
    bench.add_argument("--contexts", type=_ints, default=[8192])
    bench.add_argument(
        "--experts-layouts",
        type=_strs,
        default=[""],
        help="tp (expert-TP blobs), ep (stock EP arrays) or '' (by rows)",
    )
    bench.add_argument(
        "--engram-vocab", type=int, default=ENGRAM_VOCAB, help="Engram table rows"
    )
    bench.add_argument(
        "--engram-tables",
        type=_strs,
        default=["hbm"],
        help="hbm, host (pinned host tiles, as serving reads them)",
    )
    bench.add_argument("--trace", default="", help="profile one chain per case here")
    bench.add_argument("--n1", type=int, default=4)
    bench.add_argument("--n2", type=int, default=24)
    bench.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    {"plan": cmd_plan, "bench": cmd_bench}[args.command](args)


if __name__ == "__main__":
    main()
