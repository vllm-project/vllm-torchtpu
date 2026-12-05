# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark step (stack verify + commit + draft + draft commit) on one host,
without vLLM.

Run as one process over the host's 8 TensorCores, from the repository root::

    python scripts/dsv41f_mk_bench/micro/dspark.py bench --requests 1,8 --contexts 8192

``bench`` times ``n`` chained steps (``dspark.chain``) by the slope between
two step counts and reports ms per DSpark step and the tokens each request
emitted per step under the synthetic acceptance rule at ``--rates`` (the
conditional acceptance of drafts 1..5). The stack runs on dummy weights
(``testing.decode.dummy_weights``), the draft on random kernel-layout
weights (``testing.draft.synthetic_draft``). Results print as one JSON line
per case.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import draft, dspark, stack
from vllm_torchtpu.megakernel.deepseek_v41.testing import decode as decode_inputs
from vllm_torchtpu.megakernel.deepseek_v41.testing.draft import synthetic_draft


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v]


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v]


# -- the chained step ------------------------------------------------------------


def dspark_spec(requests: int, context: int, lines: int) -> dspark.DSparkSpec:
    """The stack's serving form of the verify step (its recipe's loop)."""
    # Whole 8-row tiles of Engram lines: a table of a ragged line count is
    # copied into the kernel's tiled layout on every call.
    return dspark.DSparkSpec.of(
        requests,
        synthetic=True,
        engram_lines=-(-lines // 8) * 8,
        block_columns=context // 256 + 2,
    )


def draft_operands(spec: dspark.DSparkSpec, mesh, max_position: int, host: dict):
    """The draft's state (the first verify's drafts are its input ids 1..5 of
    each request), VMEM operands, weights and zeroed SWA pools."""
    operands, _ = synthetic_draft(spec.draft, mesh, max_position - 64)
    d_vmem = {k: operands[k] for k in draft.VMEM_NAMES}
    names = list(draft.weight_shapes(spec.draft, max_position))
    d_weights = {k: operands[k] for k in names}
    ids = np.asarray(host["ids"])[: spec.stack.rows].reshape(-1, dspark.VERIFY)
    pools = jax.jit(
        lambda: jnp.zeros((mesh.devices.size, *spec.draft_pool_shape()), jnp.int32),
        out_shardings=NamedSharding(mesh, P(mesh.axis_names[0])),
    )()
    return ids[:, 1:].reshape(-1).astype(np.int32), d_vmem, d_weights, pools


# Device-op classes of the chained step (pallas_call names, else XLA glue).
CALLS = (
    ("dsv41_commit_swa", "draft_commit"),
    ("dsv41_commit", "commit"),
    ("dsv41_dspark_draft", "draft"),
    ("dsv41_stack", "verify"),
)


def trace_split(path: str, steps: int) -> dict:
    """Per-step ms of each call, of the XLA glue ops and of the idle gaps
    between device ops inside the chained loop (from the first verify call's
    start to the last draft commit's end), from rank 0's xprof capture."""
    import glob
    import os

    from vllm_torchtpu.tools import xplane_pb2

    files = sorted(glob.glob(os.path.join(path, "**", "*.xplane.pb"), recursive=True))
    space = xplane_pb2.XSpace()
    with open(files[-1], "rb") as f:
        space.ParseFromString(f.read())
    plane = next(p for p in space.planes if p.name.endswith("TPU:0"))
    line = next(ln for ln in plane.lines if ln.name == "XLA Ops")

    def kind(event):
        name = plane.event_metadata[event.metadata_id].name
        if name.startswith("%while"):  # the loop itself encloses the step
            return None
        return next((k for key, k in CALLS if name.startswith("%" + key)), "glue")

    events = sorted(
        (e.offset_ps, e.duration_ps, k) for e in line.events if (k := kind(e))
    )
    first = next(i for i, e in enumerate(events) if e[2] == "verify")
    last = max(i for i, e in enumerate(events) if e[2] == "draft_commit")
    window = events[first : last + 1]
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    busy, covered = 0, window[0][0]
    for start, duration, k in window:
        totals[k] = totals.get(k, 0) + duration
        counts[k] = counts.get(k, 0) + 1
        end = start + duration
        if end > covered:  # the union of op intervals (async copies overlap)
            busy += end - max(start, covered)
            covered = end
    span = window[-1][0] + window[-1][1] - window[0][0]
    out = {f"{k}_ms": round(v / 1e9 / steps, 4) for k, v in totals.items()}
    out |= {f"{k}_ops": round(v / steps, 1) for k, v in counts.items()}
    out["gaps_ms"] = round((span - busy) / 1e9 / steps, 4)
    out["span_ms"] = round(span / 1e9 / steps, 4)
    return out


def bench_case(args, mesh, spec: dspark.DSparkSpec, context: int) -> dict:
    record = {
        "case": "dspark",
        "B": spec.requests,
        "context": context,
        "rates": args.rates,
        "stack_layout": spec.stack.experts_layout,
        "stack_loop": spec.stack.loop,
        "long_context": spec.stack.long_context,
        "draft_moe": spec.draft.moe.layout,
        "draft_vmem_mib": spec.draft.vmem_plan()["peak"],
        "stack_vmem_mib": round(stack.vmem_plan(spec.stack)["peak"] / 2**20, 2),
    }
    host = decode_inputs.step_inputs(spec.stack, context)
    max_position = context + 64 * args.n2 + 512
    # The draft's random weights first: their generation needs room beside
    # them that the stack's weights (full DP) would not leave.
    drafts, d_vmem, d_weights, d_pools = draft_operands(spec, mesh, max_position, host)
    weights = decode_inputs.dummy_weights(spec.stack, mesh)
    scalars = decode_inputs.device_scalars(host, mesh)
    thresholds = np.zeros(8, np.int32)
    thresholds[: draft.BLOCK] = draft.rate_thresholds(args.rates)
    rep = NamedSharding(mesh, P())
    d_state = {
        "drafts": jax.device_put(jnp.asarray(drafts), rep),
        "thresholds": jax.device_put(jnp.asarray(thresholds), rep),
    }
    fn, _ = dspark.chain(spec, mesh, max_position)
    t0 = time.perf_counter()

    def run(n):
        pools = decode_inputs.fresh_pools(spec.commit, mesh)
        dp = jnp.zeros_like(d_pools)
        jax.block_until_ready((pools, dp))
        start = time.perf_counter()
        ids, tokens, _, _ = fn(
            jnp.int32(n), scalars, weights, pools, d_state, d_vmem, d_weights, dp
        )
        jax.block_until_ready(ids)
        return time.perf_counter() - start, ids, int(np.asarray(tokens).reshape(-1)[0])

    _, ids, _ = run(1)
    record["compile_s"] = round(time.perf_counter() - t0, 1)
    got = np.asarray(ids).reshape(mesh.devices.size, -1)
    record["ranks_agree"] = bool((got == got[0]).all())
    samples, emitted = [], []
    run(args.n1)
    run(args.n2)
    steps = args.n2 - args.n1
    for _ in range(args.repeats):
        t1, _, k1 = run(args.n1)
        t2, _, k2 = run(args.n2)
        samples.append(1e3 * (t2 - t1) / steps)
        emitted.append((k2 - k1) / steps / spec.requests)
    record["step_ms"] = round(statistics.median(samples), 4)
    record["spread_ms"] = round(max(samples) - min(samples), 4)
    record["tokens_per_step"] = round(statistics.median(emitted), 3)
    record["tok_s_host"] = round(
        spec.requests * record["tokens_per_step"] / record["step_ms"] * 1e3, 1
    )
    if args.trace:
        path = f"{args.trace}/b{spec.requests}_ctx{context}"
        run(args.trace_steps)
        with jax.profiler.trace(path):
            run(args.trace_steps)
        record["trace"] = trace_split(path, args.trace_steps)
    return record


def cmd_bench(args) -> None:
    mesh = decode_inputs.make_mesh()
    _, lines = decode_inputs.engram_geometry(mesh.devices.size)
    table = {}
    if args.rates_json:
        with open(args.rates_json) as f:
            table = json.load(f)
    for context in args.contexts:
        for requests in args.requests:
            spec = dspark_spec(requests, context, lines)
            args.rates = table.get(f"{context}:{requests}", args.default_rates)
            try:
                record = bench_case(args, mesh, spec, context)
            except Exception as error:  # noqa: BLE001
                record = {
                    "case": "dspark",
                    "B": requests,
                    "context": context,
                    "error": f"{type(error).__name__}: {str(error)[:2000]}",
                }
            jax.clear_caches()
            print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--requests", type=_ints, default=_ints("1,8"))
    bench.add_argument("--contexts", type=_ints, default=_ints("8192"))
    bench.add_argument(
        "--rates",
        dest="default_rates",
        type=_floats,
        default=_floats("0.8,0.75,0.78,0.77,0.8"),
        help="conditional acceptance of drafts 1..5 (draft k is accepted with "
        "this probability once drafts 1..k-1 are); the default gives an "
        "acceptance length of about 3.5 tokens per step",
    )
    bench.add_argument("--rates-json", default="", help='{"context:B": rates} per case')
    bench.add_argument("--n1", type=int, default=2)
    bench.add_argument("--n2", type=int, default=8)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--trace", default="", help="xprof capture directory")
    bench.add_argument("--trace-steps", type=int, default=4)
    args = parser.parse_args()
    {"bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
