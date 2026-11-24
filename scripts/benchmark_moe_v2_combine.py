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
"""Microbenchmark: the fused EP MoE v2 combine stage on one TPU core.

Times `layer._combine_arrivals` (FP8 or bf16 wire rows, bf16 out) per arm at
prefill shapes: `xla` vs `windowed` over SMEM, `prefetch` vs `windowed` within
it. Kernel arms are forced, so `windowed` also runs below the layer's
`kernel.COMBINE_WINDOW_MIN_ROW_BYTES`. Prints best and median us, `floor_us`
(rows read and output written once at HBM bandwidth) and HBM temp bytes.

Run:  python scripts/benchmark_moe_v2_combine.py --hidden 2048 3072 4096 7168
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel, layer

WIRES = {"fp8": jnp.float8_e4m3fn, "bf16": jnp.bfloat16}
OUT = jnp.bfloat16
LANES = 128
SCALE_LANES = 128


def _inputs(t_local, topk, hidden, wire, seed=0):
    """Distinct arrival rows per pair, as a dispatch lands them."""
    rng = np.random.default_rng(seed)
    recv_rows = t_local * topk + 256
    scale_rows = -(-recv_rows // SCALE_LANES)
    arrivals = jnp.asarray(
        rng.standard_normal((recv_rows, hidden // LANES, LANES), dtype=np.float32)
    ).astype(wire)
    pos = rng.permutation(recv_rows)[: t_local * topk].reshape(t_local, topk)
    scales = rng.uniform(0.5, 1.5, (scale_rows, SCALE_LANES)).astype(np.float32)
    weights = rng.uniform(0.0, 0.3, (t_local, topk)).astype(np.float32)
    return (
        arrivals,
        jnp.asarray(scales),
        jnp.asarray(pos, jnp.int32),
        jnp.asarray(pos, jnp.int32),  # one scale per arrival row
        jnp.asarray(weights),
    )


@contextlib.contextmanager
def _arm(name, t_local, topk):
    """Make `_combine_arrivals` trace into arm `name`'s combine."""
    real_info = pltpu.get_tpu_info
    real_uses = layer.combine_uses_kernel
    real_reason = layer.combine_misfit_reason
    real_min_row_bytes = kernel.COMBINE_WINDOW_MIN_ROW_BYTES
    layer.combine_uses_kernel = lambda *a, **k: name != "xla"
    layer.combine_misfit_reason = lambda *a, **k: "forced XLA arm"
    # The builder enforces the layer's row cutoff too.
    kernel.COMBINE_WINDOW_MIN_ROW_BYTES = 0
    if name == "windowed" and kernel.combine_tables_fit(t_local, topk):
        short = dataclasses.replace(
            real_info(),
            smem_capacity_bytes=host.SMEM_HEADROOM_BYTES
            + kernel.combine_prefetch_bytes(t_local, topk)
            - 1,
        )
        pltpu.get_tpu_info = lambda: short
    # The builder memoizes on its arguments, which do not include the SMEM
    # size, so each arm builds afresh.
    kernel._COMBINE_CACHE.clear()
    try:
        yield
    finally:
        pltpu.get_tpu_info = real_info
        layer.combine_uses_kernel = real_uses
        layer.combine_misfit_reason = real_reason
        kernel.COMBINE_WINDOW_MIN_ROW_BYTES = real_min_row_bytes
        kernel._COMBINE_CACHE.clear()


def _compile(name, args):
    t_local, topk = args[2].shape
    with _arm(name, t_local, topk):
        names = []
        pallas_call = kernel.pl.pallas_call

        def recording_pallas_call(*a, **kw):
            names.append(kw.get("name", ""))
            return pallas_call(*a, **kw)

        kernel.pl.pallas_call = recording_pallas_call
        try:
            # Every token routed, as in a prefill step without padding.
            routes = jnp.ones((t_local, 1), jnp.bool_)
            compiled = (
                jax.jit(lambda *a: layer._combine_arrivals(*a, routes, OUT))
                .lower(*args)
                .compile()
            )
        finally:
            kernel.pl.pallas_call = pallas_call
    # Kernel names are moe_v2_combine[_windowed]_t<t_local>_k<topk>_b<step>.
    kinds = {"moe_v2_combine": "prefetch", "moe_v2_combine_windowed": "windowed"}
    built = sorted({kinds.get(n.split("_t")[0], n) for n in names}) or ["xla"]
    if built != [name]:
        raise RuntimeError(f"arm {name} built {built}")
    return compiled


def _time(fn, args, iters, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            out = fn(*args)
        jax.block_until_ready(out)
        samples.append((time.perf_counter() - start) / iters * 1e6)
    return samples


def _bytes(stats, field):
    value = getattr(stats, field, None)
    return "n/a" if value is None else str(value)


def bench_point(t_local, arms, topk, hidden, iters, repeats, rounds, wire="fp8"):
    with jax.default_device(jax.devices()[0]):
        args = _inputs(t_local, topk, hidden, WIRES[wire])
        compiled = {name: _compile(name, args) for name in arms}
        outs = {}
        for name, fn in compiled.items():
            outs[name] = np.asarray(jax.block_until_ready(fn(*args)), np.float32)
            for _ in range(3):
                out = fn(*args)
            jax.block_until_ready(out)
        samples = {name: [] for name in arms}
        for _ in range(rounds):
            for name, fn in compiled.items():
                samples[name] += _time(fn, args, iters, repeats)
    info = pltpu.get_tpu_info()
    moved = t_local * topk * hidden * jnp.dtype(WIRES[wire]).itemsize
    moved += t_local * hidden * jnp.dtype(OUT).itemsize
    floor = moved / info.mem_bw_bytes_per_second * 1e6
    best = {name: min(s) for name, s in samples.items()}
    for name in arms:
        stats = compiled[name].memory_analysis()
        print(
            f"BENCH t_local={t_local} topk={topk} hidden={hidden} wire={wire} "
            f"arm={name} best_us={best[name]:.1f} "
            f"median_us={float(np.median(samples[name])):.1f} "
            f"floor_us={floor:.1f} floor_pct={100 * floor / best[name]:.1f} "
            f"temp_bytes={_bytes(stats, 'temp_size_in_bytes')} "
            f"peak_bytes={_bytes(stats, 'peak_memory_in_bytes')}",
            flush=True,
        )
    base, new = arms
    diff = float(np.max(np.abs(outs[new] - outs[base])))
    print(
        f"BENCH t_local={t_local} {new}_over_{base}={best[new] / best[base]:.4f} "
        f"max_abs_diff={diff:g}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--over-smem",
        nargs="*",
        type=int,
        default=[16384, 32768],
        help="t_local values whose pos and coef tables exceed SMEM, timed "
        "xla vs windowed.",
    )
    parser.add_argument(
        "--in-smem",
        nargs="*",
        type=int,
        default=[8192],
        help="t_local values whose tables fit SMEM, timed prefetch vs "
        "windowed. SMEM is reported one byte short of the tables, so the same "
        "shape builds windows: the cost of streaming the tables.",
    )
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument(
        "--hidden",
        nargs="+",
        type=int,
        default=[4096],
        help="Pass several, and --wire bf16 for 2-byte rows, to see where "
        "windowed starts to win.",
    )
    parser.add_argument("--wire", choices=sorted(WIRES), default="fp8")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="A point's arms run interleaved this many times; each reports "
        "the best of rounds x repeats means of --iters back-to-back calls, "
        "compile and warmup excluded.",
    )
    args = parser.parse_args(argv)
    if any(h % LANES for h in args.hidden):
        parser.error(f"--hidden must be multiples of {LANES}")
    timing = (args.iters, args.repeats, args.rounds, args.wire)
    for t_local in args.over_smem:
        if kernel.combine_tables_fit(t_local, args.topk):
            raise SystemExit(f"t_local={t_local}: the tables fit SMEM")
    for t_local in args.in_smem:
        if not kernel.combine_tables_fit(t_local, args.topk):
            raise SystemExit(f"t_local={t_local}: the tables do not fit SMEM")
    for hidden in args.hidden:
        for t_local in args.over_smem:
            bench_point(t_local, ("xla", "windowed"), args.topk, hidden, *timing)
        for t_local in args.in_smem:
            bench_point(t_local, ("prefetch", "windowed"), args.topk, hidden, *timing)


if __name__ == "__main__":
    main()
