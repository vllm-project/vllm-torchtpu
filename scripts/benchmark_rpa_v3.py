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
"""Paired A/B microbenchmark for RPA v3 baseline vs. transposed P @ V.

Times `ragged_paged_attention` with `use_transposed_pv=False` and `True` on
the same TPU device across `RPAm` (mixed/prefill), `RPAp` (fixed-length
`chunk_prefill_size`), and `RPAd` (decode) shapes. Wall-clock timings always
run with the profiler off. When `--xprof-dir` is given, XProf traces are
captured separately and `RPA{d,p,m}` device kernel durations are parsed from
the resulting `.xplane.pb` files.

Run:
    python scripts/benchmark_rpa_v3.py --output-json /tmp/rpa_v3.json
    python scripts/benchmark_rpa_v3.py --xprof-dir /tmp/rpa_xprof --xprof-all
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_kernel
from vllm_torchtpu.tools import xplane_pb2

_RPA_OP_RE = re.compile(
    r"^%(RPA([dpm])-p_\d+-bq_\d+_\d+-bkv_\d+_\d+"
    r"(?:-sw_\d+)?(?:-kv_update_only)?(?:-tpv)?)\b"
)

_DTYPES = {
    "bfloat16": jnp.bfloat16,
    "float32": jnp.float32,
    "float8_e4m3fn": jnp.float8_e4m3fn,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    stage: str  # "d", "p", or "m"
    num_kv_heads: int
    num_q_heads: int
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    distribution: tuple[int, int, int]
    head_dim: int = 128
    page_size: int = 128
    max_num_tokens: int | None = None
    q_dtype: str = "bfloat16"
    kv_dtype: str = "bfloat16"
    chunk_prefill_size: int | None = None


def _default_cases() -> list[BenchCase]:
    # (name, h_kv, h_q, seq_len, head_dim, kv_dtype) for single-seq RPAm prefill.
    rpam_specs = [
        ("prefill_llama3_70b_tp8_hkv1_g8_s16384", 1, 8, 16384, 128, "bfloat16"),
        ("prefill_llama3_70b_tp4_g8_s32768", 2, 16, 32768, 128, "bfloat16"),
        ("prefill_llama3_70b_tp8_hkv1_g8_s8192", 1, 8, 8192, 128, "bfloat16"),
        ("prefill_qwen3_235b_tp2_g16_s16384", 2, 32, 16384, 128, "bfloat16"),
        ("prefill_llama3_70b_tp4_g8_s8192", 2, 16, 8192, 128, "bfloat16"),
        ("prefill_llama3_8b_tp2_g4_s8192", 4, 16, 8192, 128, "bfloat16"),
        ("fp8_kv_prefill_g8_s16384", 2, 16, 16384, 128, "float8_e4m3fn"),
        ("fp8_kv_prefill_g8_s4096", 2, 16, 4096, 128, "float8_e4m3fn"),
        ("prefill_d256_hkv1_g8_s8192", 1, 8, 8192, 256, "bfloat16"),
        ("prefill_d256_hkv2_g8_s8192", 2, 16, 8192, 256, "bfloat16"),
    ]
    cases = [
        BenchCase(
            name,
            "m",
            h_kv,
            h_q,
            (s,),
            (s,),
            (0, 0, 1),
            head_dim=d,
            kv_dtype=kv_dt,
        )
        for name, h_kv, h_q, s, d, kv_dt in rpam_specs
    ]
    # Explicit RpaCase.PREFILL (RPAp, chunk_prefill_size set).
    for kv_len, chunk in ((2048, 512), (8192, 2048), (16384, 2048)):
        cases.append(
            BenchCase(
                f"prefill_mode_g8_s{kv_len}_c{chunk}",
                "p",
                2,
                16,
                (chunk,),
                (kv_len,),
                (0, 1, 1),
                chunk_prefill_size=chunk,
            )
        )
    # Combined decode + prefill batch and pure decode fallback (RPAd).
    cases.extend(
        [
            BenchCase(
                "mixed_decode16_prefill2_g8",
                "m",
                2,
                16,
                (1,) * 16 + (128, 128),
                (1024,) * 16 + (1024, 2048),
                (16, 16, 18),
                max_num_tokens=512,
            ),
            BenchCase(
                "decode_b64_kv2048_g8",
                "d",
                2,
                16,
                (1,) * 64,
                (2048,) * 64,
                (64, 64, 64),
            ),
        ]
    )
    return cases


def _attention_flops(case: BenchCase, *, stage: str | None = None) -> float:
    d_end, p_end, m_end = case.distribution
    bounds = {"d": (0, d_end), "p": (d_end, p_end), "m": (p_end, m_end)}
    lo, hi = (0, len(case.q_lens)) if stage is None else bounds[stage]
    pairs = sum(
        ql * (kl - ql) + ql * (ql + 1) / 2.0
        for ql, kl in zip(case.q_lens[lo:hi], case.kv_lens[lo:hi], strict=True)
    )
    return 4.0 * pairs * case.num_q_heads * case.head_dim


def _make_inputs(case: BenchCase, *, seed: int = 0) -> dict[str, Any]:
    q_dtype = _DTYPES[case.q_dtype]
    kv_dtype = _DTYPES[case.kv_dtype]
    num_seqs = len(case.q_lens)
    total_q = sum(case.q_lens)
    max_num_tokens = case.max_num_tokens or total_q
    if max_num_tokens < total_q:
        raise ValueError(f"{case.name}: {max_num_tokens=} < {total_q=}")

    pages_per_seq = max(
        8, max((kl + case.page_size - 1) // case.page_size for kl in case.kv_lens)
    )
    total_pages = num_seqs * pages_per_seq
    cache_shape = rpa_kernel.get_kv_cache_shape(
        total_pages, case.page_size, case.num_kv_heads, case.head_dim, kv_dtype
    )
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    scale = 0.25 if kv_dtype == jnp.float8_e4m3fn else 0.5
    q = (
        jax.random.normal(
            k1, (max_num_tokens, case.num_q_heads, case.head_dim), jnp.float32
        )
        * scale
    ).astype(q_dtype)
    k = (
        jax.random.normal(
            k2, (max_num_tokens, case.num_kv_heads, case.head_dim), jnp.float32
        )
        * scale
    ).astype(kv_dtype)
    v = (
        jax.random.normal(
            k3, (max_num_tokens, case.num_kv_heads, case.head_dim), jnp.float32
        )
        * scale
    ).astype(kv_dtype)
    kv_cache = (jax.random.normal(k4, cache_shape, jnp.float32) * scale).astype(
        kv_dtype
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "kv_cache": kv_cache,
        "meta": (
            jnp.asarray(case.kv_lens, jnp.int32),
            jnp.arange(total_pages, dtype=jnp.int32),
            jnp.asarray(np.cumsum([0, *case.q_lens], dtype=np.int32)),
            jnp.asarray(case.distribution, jnp.int32),
        ),
        "total_q": total_q,
    }


def _parse_xplane_rpa_us(trace_dir: Path) -> dict[str, dict[str, Any]]:
    """Returns median device duration (us) and op name per RPA stage."""
    by_stage: dict[str, tuple[str, list[float]]] = {}
    for pb_path in sorted(trace_dir.rglob("*.xplane.pb")):
        space = xplane_pb2.XSpace()
        space.ParseFromString(pb_path.read_bytes())
        for plane in space.planes:
            if "TPU" not in plane.name:
                continue
            for line in plane.lines:
                if "XLA Ops" not in line.name:
                    continue
                for event in line.events:
                    meta = plane.event_metadata.get(event.metadata_id)
                    if meta is None:
                        continue
                    match = _RPA_OP_RE.match(meta.name)
                    if match is None:
                        continue
                    op_name, stage = match.group(1), match.group(2)
                    entry = by_stage.setdefault(stage, (op_name, []))
                    entry[1].append(event.duration_ps / 1e6)
    return {
        stage: {
            "op_name": op_name,
            "median_us": round(statistics.median(durs), 2),
            "min_us": round(min(durs), 2),
            "count": len(durs),
        }
        for stage, (op_name, durs) in sorted(by_stage.items())
    }


def _run_arm(
    case: BenchCase,
    inp: dict[str, Any],
    *,
    use_transposed_pv: bool,
    warmup: int,
    iters: int,
    trace_dir: Path | None,
    trace_steps: int,
    keep_first_output: bool,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    sm_scale = case.head_dim**-0.5

    @functools.partial(jax.jit, donate_argnames=("q", "kv_cache"))
    def step(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution):
        return rpa_kernel.ragged_paged_attention(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            chunk_prefill_size=case.chunk_prefill_size,
            use_transposed_pv=use_transposed_pv,
        )

    k, v, meta = inp["k"], inp["v"], inp["meta"]
    q = inp["q"].copy()
    kv_cache = inp["kv_cache"].copy()
    jax.block_until_ready((q, k, v, kv_cache, *meta))

    t_compile = time.perf_counter()
    compiled = step.lower(q, k, v, kv_cache, *meta).compile()
    compile_s = time.perf_counter() - t_compile
    mem = compiled.memory_analysis()

    first_out: tuple[np.ndarray, np.ndarray] | None = None
    if keep_first_output:
        q, kv_cache = compiled(q, k, v, kv_cache, *meta)
        first_out = (
            np.asarray(q[: inp["total_q"]].astype(jnp.float32)),
            np.asarray(jax.lax.bitcast_convert_type(kv_cache, jnp.uint8)),
        )

    for _ in range(warmup):
        q, kv_cache = compiled(q, k, v, kv_cache, *meta)
    jax.block_until_ready((q, kv_cache))

    # Measure wall-clock latency with the profiler off.
    times_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        q, kv_cache = compiled(q, k, v, kv_cache, *meta)
        jax.block_until_ready((q, kv_cache))
        times_us.append((time.perf_counter() - t0) * 1e6)

    flops = _attention_flops(case)
    arr = np.asarray(times_us, dtype=np.float64)
    wall_med_us = float(np.median(arr))
    result: dict[str, Any] = {
        "use_transposed_pv": use_transposed_pv,
        "compile_s": round(compile_s, 3),
        "temp_size_bytes": int(mem.temp_size_in_bytes),
        "generated_code_bytes": int(mem.generated_code_size_in_bytes),
        "wall_median_us": round(wall_med_us, 2),
        "wall_min_us": round(float(np.min(arr)), 2),
        "wall_p90_us": round(float(np.percentile(arr, 90)), 2),
        "wall_tflops": round(flops / (wall_med_us * 1e-6) / 1e12, 2),
    }

    # Capture XProf separately so tracing never perturbs wall-clock timings.
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        with jax.profiler.trace(str(trace_dir)):
            for _ in range(trace_steps):
                q, kv_cache = compiled(q, k, v, kv_cache, *meta)
            jax.block_until_ready((q, kv_cache))
        stages = _parse_xplane_rpa_us(trace_dir)
        result["xprof_stages"] = stages
        if case.stage in stages:
            kern_us = stages[case.stage]["median_us"]
            result["kernel_op"] = stages[case.stage]["op_name"]
            result["kernel_median_us"] = kern_us
            stage_flops = _attention_flops(case, stage=case.stage)
            result["kernel_tflops"] = round(stage_flops / (kern_us * 1e-6) / 1e12, 2)
    return result, first_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired A/B benchmark for RPA v3 baseline vs. transposed P @ V."
    )
    parser.add_argument("--mode", choices=("both", "baseline", "tpv"), default="both")
    parser.add_argument("--filter", type=str, default=None, help="Case-name regex.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--xprof-dir", type=Path, default=None)
    parser.add_argument("--xprof-all", action="store_true")
    parser.add_argument(
        "--xprof-case",
        type=str,
        default="prefill_llama3_70b_tp4_g8_s8192",
        help="Case to trace when --xprof-dir is set without --xprof-all.",
    )
    parser.add_argument("--trace-steps", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    cases = _default_cases()
    if args.filter:
        pat = re.compile(args.filter)
        cases = [c for c in cases if pat.search(c.name)]
    if not cases:
        raise ValueError(f"No benchmark cases matched --filter={args.filter!r}")

    device_kind = jax.devices()[0].device_kind
    print(f"Device: {device_kind} | JAX: {jax.__version__} | mode={args.mode}")
    arms = (
        [("baseline", False), ("tpv", True)]
        if args.mode == "both"
        else [(args.mode, args.mode == "tpv")]
    )
    rows: list[dict[str, Any]] = []
    for case in cases:
        inp = _make_inputs(case, seed=0)
        want_trace = args.xprof_dir is not None and (
            args.xprof_all or case.name == args.xprof_case
        )
        row: dict[str, Any] = {"name": case.name, "stage": case.stage}
        outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for label, use_tpv in arms:
            tdir = (
                args.xprof_dir / case.name / label
                if want_trace and args.xprof_dir is not None
                else None
            )
            res, first = _run_arm(
                case,
                inp,
                use_transposed_pv=use_tpv,
                warmup=args.warmup,
                iters=args.iters,
                trace_dir=tdir,
                trace_steps=args.trace_steps,
                keep_first_output=(args.mode == "both"),
            )
            row[label] = res
            if first is not None:
                outputs[label] = first
        if args.mode == "both":
            b_out, b_kv = outputs["baseline"]
            t_out, t_kv = outputs["tpv"]
            denom = max(float(np.linalg.norm(b_out)), 1e-12)
            row["rel_l2"] = round(float(np.linalg.norm(t_out - b_out)) / denom, 6)
            row["kv_exact"] = bool(np.array_equal(b_kv, t_kv))
            b_wall = row["baseline"]["wall_median_us"]
            t_wall = row["tpv"]["wall_median_us"]
            row["wall_speedup"] = round(b_wall / t_wall, 4)
            if (
                "kernel_median_us" in row["baseline"]
                and "kernel_median_us" in row["tpv"]
            ):
                b_us = row["baseline"]["kernel_median_us"]
                t_us = row["tpv"]["kernel_median_us"]
                speedup = round(b_us / t_us, 4)
                row["kernel_speedup"] = speedup
                metric = "kernel"
            else:
                b_us, t_us, speedup, metric = (
                    b_wall,
                    t_wall,
                    row["wall_speedup"],
                    "wall",
                )
            print(
                f"{case.name:<40} [{metric}] {b_us:>9.1f} -> {t_us:>9.1f} us "
                f"({speedup:.3f}x) rel_l2={row['rel_l2']:.5f} "
                f"kv_exact={row['kv_exact']}"
            )
        else:
            res = row[args.mode]
            us = res.get("kernel_median_us", res["wall_median_us"])
            print(f"{case.name:<40} {us:>9.1f} us (wall {res['wall_median_us']:.1f})")
        rows.append(row)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device_kind": device_kind,
            "jax_version": jax.__version__,
            "mode": args.mode,
            "warmup": args.warmup,
            "iters": args.iters,
            "cases": rows,
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
