# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time the prefill megakernel (``prefill_stack.PrefillOps``) per window on
synthetic weights, on one host's devices without a vLLM server.

    python scripts/dsv41f_mk_bench/micro/prefill.py window --windows 2048 --cases final

A window case (``final``: one prompt ending in the window; ``final{k}``: k
prompts; ``middle``: a chunk of a long prompt; ``@{context}`` after that many
cached tokens; ``pack{k}x{rows}@{context}``) runs through the encoder,
decoder and commit ops over a bound pool, timed by a device loop over whole
windows. Every weight family is one synthetic layer that all layers read;
``--expert-layers`` gives each layer its own routed-expert operands. Prints
one JSON record per window case.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_program as pprog
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps_
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_engram as pen
from vllm_torchtpu.megakernel.deepseek_v41.testing.decode import make_mesh
from vllm_torchtpu.megakernel.deepseek_v41.testing.prefill import (
    engram_send,
    synthetic_weights,
    table_sharding,
    window_case,
    window_pool,
    window_requests,
)

F32 = jnp.float32


def _emit(record: dict) -> None:
    print(json.dumps(record), flush=True)


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v]


def slope_ms(run, n1: int, n2: int, repeats: int):
    run(n1)
    run(n2)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run(n1)
        t1 = time.perf_counter() - start
        start = time.perf_counter()
        run(n2)
        t2 = time.perf_counter() - start
        samples.append(1e3 * (t2 - t1) / (n2 - n1))
    return statistics.median(samples), samples


# -- one window end to end through prefill_stack.PrefillOps -------------------------


def window_setup(args, mesh, size: int, case: str, rng):
    """A window case's plan, spec, synthetic weights, tables and pools."""
    ranks = mesh.devices.size
    rep = NamedSharding(mesh, P())
    (window,) = pp.step_windows(window_case(size, case), windows=(size,))
    rows = size // ranks
    pool = window_pool(args.pool_blocks, args.banks)
    n_max = max(p.end for p in window.pieces) + 1
    columns = max(64, (n_max + 255) // 256 + 2)
    # ``--expert-layers``: each routed-expert family as that many operands
    # (the same arrays), each layer reading its own as with real weights.
    experts = args.expert_layers
    spec = ps_.PrefillSpec(
        window=size,
        pool=pool,
        decoder=window.decoder_size,
        block_columns=columns,
        max_position=n_max,
        weight_layers=1,
        expert_layers=experts,
        draft=args.draft,
    )
    record = {
        "case": "window",
        "W": size,
        "window": case,
        "R": window.decoder_size,
        "pieces": len(window.pieces),
        "experts": experts,
    }
    t0 = time.perf_counter()
    w = synthetic_weights(mesh, spec, rng)
    w.update({n: list(v) * experts for n, v in w.items() if n.startswith("x_")})
    # Window tables: the requests on fresh blocks, through the program's
    # window_tables (rope rows: random angles per position).
    requests, binding = window_requests(window, pool, columns, rng)
    span = max(p.num_tokens for p in window.pieces) + 8
    angles = rng.uniform(0, 2 * np.pi, (span, 32))
    rope = np.concatenate([np.cos(angles), np.sin(angles)], 1).astype(np.float32)
    host = pprog.window_tables(
        window, requests, binding, ranks=ranks, rope_swa=rope, rope_compressed=rope
    )
    eng_spec = pen.PrefillEngramSpec(rows=rows, tile=min(128, rows))
    token_rows = {i: np.asarray(r.token_ids, np.int64) for i, r in enumerate(requests)}
    host["engram_send"] = engram_send(window, token_rows, eng_spec, ranks, rng)
    t = {k: jax.device_put(v, table_sharding(mesh, k)) for k, v in host.items()}
    sizes = pool.bank_rows
    phase_pool = {
        "banks": [jax.device_put(np.zeros((n, 128), np.int32), rep) for n in sizes],
        "scale_banks": [jax.device_put(np.ones((n,), np.float32), rep) for n in sizes],
    }
    commit_pools = [*phase_pool["banks"], *phase_pool["scale_banks"]]
    record["setup_s"] = round(time.perf_counter() - t0, 1)
    return window, spec, w, t, phase_pool, commit_pools, record


def window_run(args, mesh, size: int, case: str, rng) -> dict:
    window, spec, w, t, phase_pool, commit_pools, record = window_setup(
        args, mesh, size, case, rng
    )
    ops = ps_.PrefillOps(mesh, spec)
    parts = args.parts

    @jax.jit
    def loop(count, w, t, pool, commit_pools):
        def step(i, carry):
            dep, pools_ = carry
            enc = ops.encoder_op(w, t, pool, dep)
            tail = enc["res"][0, 0, 0].astype(F32)
            dec = None
            if "decoder" in parts and spec.decoder:
                dec = ops.decoder_op(enc, w, t, pool, dep)
                out = dec["draft_swa"] if "draft_swa" in dec else dec["win_swa"]
                tail = tail + out.reshape(-1)[0].astype(F32)
            if "commit" in parts:
                pools_ = list(ops.commit_op(t, pools_, enc, dec))
                tail = tail + pools_[0][0, 0].astype(F32)
            return (tail > 3e38).astype(jnp.int32), pools_

        return lax.fori_loop(0, count, step, (jnp.int32(0), list(commit_pools)))

    try:
        t0 = time.perf_counter()
        _, commit_pools = loop(1, w, t, phase_pool, commit_pools)
        jax.block_until_ready(commit_pools)
        record["compile_s"] = round(time.perf_counter() - t0, 1)
        state = {"pools": commit_pools}

        def run(k):
            _, state["pools"] = loop(k, w, t, phase_pool, state["pools"])
            jax.block_until_ready(state["pools"])

        ms, samples = slope_ms(run, args.n1, args.n2, args.repeats)
        record["parts"] = list(parts)
        record["ms_per_window"] = round(ms, 3)
        record["spread_ms"] = round(max(samples) - min(samples), 3)
        if args.trace:
            path = f"{args.trace}/W{size}-{case}-{'-'.join(parts)}"
            jax.profiler.start_trace(path)
            run(args.n2)
            jax.profiler.stop_trace()
            record["trace"] = path
    except Exception as error:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        record["error"] = f"{type(error).__name__}: {str(error)[:1500]}"
    return record


def window_cmd(args) -> None:
    mesh = make_mesh()
    rng = np.random.default_rng(2)
    for size in args.windows:
        for case in args.cases:
            _emit(window_run(args, mesh, size, case, rng))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    win = sub.add_parser("window", help="time window cases")
    win.add_argument("--windows", type=_ints, default=[2048])
    win.add_argument("--cases", type=lambda v: v.split(","), default=["final2"])
    win.add_argument(
        "--parts", type=lambda v: v.split(","), default=["encoder", "decoder", "commit"]
    )
    win.add_argument("--pool-blocks", type=int, default=1024)
    win.add_argument("--banks", type=int, default=1, help="pool banks")
    win.add_argument(
        "--expert-layers", type=int, default=1, help="routed-expert operands per op"
    )
    win.add_argument("--n1", type=int, default=1)
    win.add_argument("--n2", type=int, default=3)
    win.add_argument("--repeats", type=int, default=3)
    win.add_argument("--trace", default="", help="xprof trace directory")
    win.add_argument(
        "--draft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write the DSpark draft layers' context KV and SWA rows",
    )
    win.set_defaults(fn=window_cmd)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
