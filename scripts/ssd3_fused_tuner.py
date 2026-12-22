#!/usr/bin/env python3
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
"""Offline tuner for fused Mamba-3 SSD-3 Pallas decode and ragged-prefill kernels.

Sweeps ``(head_block, vmem_limit_bytes)`` across target model geometries on a
TPU host, validates numerical parity against the pure-JAX float32 reference,
and prints copy-pasteable entries for
``src/vllm_torchtpu/kernels/ssd_scan/tuned_params.py``.

By default each candidate runs in a fresh child subprocess so Mosaic TPU
compiler VMEM OOMs cannot poison the rest of the sweep; pass ``--in-process``
for a faster sweep on a single TPU runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

MIB = 1024 * 1024


@dataclass(frozen=True)
class Ssd3ModelPreset:
    """Model layer geometry for Mamba-3 SSD-3 kernel tuning."""

    name: str
    num_heads: int
    head_dim: int
    d_state: int
    mimo_rank: int
    is_mimo: bool
    chunk_size: int
    decode_batches: tuple[int, ...]
    prefill_num_chunks: tuple[int, ...]


MODEL_PRESETS: dict[str, Ssd3ModelPreset] = {
    "mamba3-siso-1.5b-tp1": Ssd3ModelPreset(
        name="mamba3-siso-1.5b-tp1",
        num_heads=64,
        head_dim=64,
        d_state=128,
        mimo_rank=1,
        is_mimo=False,
        chunk_size=128,
        decode_batches=(1, 8, 16, 32, 64, 128),
        prefill_num_chunks=(16, 64),  # 2048 and 8192 tokens
    ),
    "mamba3-mimo-1.5b-tp1": Ssd3ModelPreset(
        name="mamba3-mimo-1.5b-tp1",
        num_heads=64,
        head_dim=64,
        d_state=128,
        mimo_rank=4,
        is_mimo=True,
        chunk_size=32,
        decode_batches=(1, 8, 16, 32, 64, 128),
        prefill_num_chunks=(64, 256),  # 2048 and 8192 tokens
    ),
    "mamba3-siso-1.5b-tp2": Ssd3ModelPreset(
        name="mamba3-siso-1.5b-tp2",
        num_heads=32,
        head_dim=64,
        d_state=128,
        mimo_rank=1,
        is_mimo=False,
        chunk_size=128,
        decode_batches=(1, 16, 64, 128),
        prefill_num_chunks=(16, 64),
    ),
    "mamba3-mimo-1.5b-tp2": Ssd3ModelPreset(
        name="mamba3-mimo-1.5b-tp2",
        num_heads=32,
        head_dim=64,
        d_state=128,
        mimo_rank=4,
        is_mimo=True,
        chunk_size=32,
        decode_batches=(1, 16, 64, 128),
        prefill_num_chunks=(64, 256),
    ),
}

DEFAULT_DECODE_HEAD_BLOCKS = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_PREFILL_HEAD_BLOCKS = (1, 2, 4, 8, 16, 32)
DEFAULT_VMEM_MIBS = (24, 32, 48, 56)


def _divisors(n: int, pool: tuple[int, ...]) -> list[int]:
    return [b for b in pool if b <= n and n % b == 0]


def _parse_int_list(raw: str) -> list[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if any(v <= 0 for v in values):
        raise ValueError(f"Expected positive integers, got {raw!r}")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--preset",
        action="append",
        choices=tuple(MODEL_PRESETS.keys()),
        help=(
            "Model preset to tune; repeat to select multiple "
            "(default: mamba3-siso-1.5b-tp1 and mamba3-mimo-1.5b-tp1)."
        ),
    )
    parser.add_argument(
        "--case",
        choices=("decode", "prefill", "both"),
        default="both",
        help="Which SSD-3 kernel path to tune (default: both).",
    )
    parser.add_argument(
        "--input-dtype", default="bfloat16", choices=("bfloat16", "float32")
    )
    parser.add_argument(
        "--rec-dtype", default="float32", choices=("float32", "bfloat16")
    )
    parser.add_argument(
        "--head-blocks",
        type=str,
        default="",
        help="Comma-separated candidate head_block values (default: valid divisors).",
    )
    parser.add_argument(
        "--vmem-mibs",
        type=str,
        default=",".join(str(x) for x in DEFAULT_VMEM_MIBS),
        help="Comma-separated candidate vmem_limit_bytes values in MiB.",
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run candidates in-process instead of isolated child subprocesses.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")

    # Child-only single-candidate arguments.
    parser.add_argument(
        "--child-case", choices=("decode", "prefill"), help=argparse.SUPPRESS
    )
    parser.add_argument("--num-heads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--head-dim", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--d-state", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--mimo-rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--is-mimo", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--chunk-size", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--num-chunks", type=int, default=16, help=argparse.SUPPRESS)
    parser.add_argument("--head-block", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--vmem-mib", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--result-path", type=Path, help=argparse.SUPPRESS)
    return parser


def _benchmark_decode_candidate(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int,
    is_mimo: bool,
    input_dtype_name: str,
    rec_dtype_name: str,
    batch_size: int,
    head_block: int,
    vmem_mib: int,
    warmups: int,
    iterations: int,
    device_index: int,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
        _ssd3_decode_inplace_reference,
        ssd3_decode_inplace_pallas,
    )

    devices = jax.local_devices()
    if not devices or devices[0].platform != "tpu":
        raise RuntimeError("ssd3_fused_tuner.py requires a TPU device")
    device = devices[device_index]

    in_dtype = jnp.dtype(input_dtype_name)
    rec_dtype = jnp.dtype(rec_dtype_name)
    k_cap = batch_size
    num_slots = max(batch_size + 4, 16)
    vmem_limit_bytes = vmem_mib * MIB

    result: dict[str, Any] = {
        "device_kind": device.device_kind,
        "case": "decode",
        "num_heads": num_heads,
        "head_dim": head_dim,
        "d_state": d_state,
        "mimo_rank": mimo_rank,
        "is_mimo": is_mimo,
        "input_dtype": input_dtype_name,
        "rec_dtype": rec_dtype_name,
        "chunk_size": 0,
        "batch_size": batch_size,
        "head_block": head_block,
        "vmem_mib": vmem_mib,
        "status": "unknown_error",
    }

    with jax.default_device(device):
        key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, 8)
        rec0 = (
            jax.random.normal(
                keys[0], (num_slots, num_heads, head_dim, d_state), dtype=jnp.float32
            ).astype(rec_dtype)
            * 0.1
        )
        X_0 = (
            jax.random.normal(keys[1], (k_cap, num_heads, mimo_rank, head_dim)) * 0.2
        ).astype(in_dtype)
        k_rot_0 = (
            jax.random.normal(keys[2], (k_cap, num_heads, mimo_rank, d_state)) * 0.2
        ).astype(in_dtype)
        q_rot_0 = (
            jax.random.normal(keys[3], (k_cap, num_heads, mimo_rank, d_state)) * 0.2
        ).astype(in_dtype)
        prev_x_0 = (
            jax.random.normal(keys[4], (k_cap, num_heads, mimo_rank, head_dim)) * 0.2
        ).astype(in_dtype)
        prev_k_0 = (
            jax.random.normal(keys[5], (k_cap, num_heads, mimo_rank, d_state)) * 0.2
        ).astype(in_dtype)
        exp_adt_0 = jnp.full((k_cap, num_heads), 0.9, dtype=jnp.float32)
        gamma_0 = jnp.full((k_cap, num_heads), 0.05, dtype=jnp.float32)
        beta_0 = jnp.full((k_cap, num_heads), 0.05, dtype=jnp.float32)
        compact_slots = jnp.arange(k_cap, dtype=jnp.int32)
        compact_valid_slot = jnp.ones((k_cap,), dtype=jnp.bool_)
        valid_init_compact = jnp.ones((k_cap,), dtype=jnp.bool_)
        compact_is_decode = jnp.ones((k_cap,), dtype=jnp.bool_)
        num_active = jnp.int32(k_cap)

        @jax.jit
        def invoke(rec_state):
            return ssd3_decode_inplace_pallas(
                rec_state,
                X_0,
                k_rot_0,
                q_rot_0,
                prev_x_0,
                prev_k_0,
                exp_adt_0,
                gamma_0,
                beta_0,
                compact_slots,
                compact_valid_slot,
                valid_init_compact,
                compact_is_decode,
                num_active,
                head_block=head_block,
                vmem_limit_bytes=vmem_limit_bytes,
            )

        try:
            t0 = time.perf_counter()
            rec_out, y_out = invoke(rec0.copy())
            jax.block_until_ready((rec_out, y_out))
            result["compile_and_first_s"] = round(time.perf_counter() - t0, 4)

            ref_rec, ref_y = _ssd3_decode_inplace_reference(
                rec0,
                X_0,
                k_rot_0,
                q_rot_0,
                prev_x_0,
                prev_k_0,
                exp_adt_0,
                gamma_0,
                beta_0,
                compact_slots,
                compact_valid_slot,
                valid_init_compact,
                compact_is_decode,
                num_active,
            )
            y_host = np.asarray(y_out, np.float32)
            rec_host = np.asarray(rec_out, np.float32)
            max_y_err = float(np.max(np.abs(y_host - np.asarray(ref_y, np.float32))))
            max_rec_err = float(
                np.max(np.abs(rec_host - np.asarray(ref_rec, np.float32)))
            )
            finite = bool(np.isfinite(y_host).all() and np.isfinite(rec_host).all())
            tol = (
                5e-2
                if (in_dtype == jnp.bfloat16 or rec_dtype == jnp.bfloat16)
                else 1e-3
            )
            result["max_y_err"] = max_y_err
            result["max_rec_err"] = max_rec_err
            if not finite or max(max_y_err, max_rec_err) > tol:
                result["status"] = "incorrect"
                return result

            rec_cur = rec0.copy()
            for _ in range(warmups):
                rec_cur, y_cur = invoke(rec_cur)
                jax.block_until_ready((rec_cur, y_cur))

            samples_us = []
            for _ in range(iterations):
                s = time.perf_counter_ns()
                rec_cur, y_cur = invoke(rec_cur)
                jax.block_until_ready((rec_cur, y_cur))
                samples_us.append((time.perf_counter_ns() - s) / 1e3)

            result.update(
                {
                    "status": "success",
                    "median_us": round(statistics.median(samples_us), 2),
                    "mean_us": round(statistics.fmean(samples_us), 2),
                    "min_us": round(min(samples_us), 2),
                }
            )
        except Exception as exc:
            msg = str(exc)
            result["status"] = (
                "oom"
                if (
                    "RESOURCE_EXHAUSTED" in msg
                    or "vmem" in msg.lower()
                    or "out of memory" in msg.lower()
                )
                else "error"
            )
            result["error"] = msg.splitlines()[0][:300]
        finally:
            cast(Any, invoke).clear_cache()
            gc.collect()
    return result


def _benchmark_prefill_candidate(
    *,
    num_heads: int,
    head_dim: int,
    d_state: int,
    mimo_rank: int,
    is_mimo: bool,
    chunk_size: int,
    num_chunks: int,
    input_dtype_name: str,
    rec_dtype_name: str,
    head_block: int,
    vmem_mib: int,
    warmups: int,
    iterations: int,
    device_index: int,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
        PackedSSD3Prefill,
        _ssd3_fused_ragged_prefill_reference,
        ssd3_fused_ragged_prefill_pallas,
    )

    devices = jax.local_devices()
    if not devices or devices[0].platform != "tpu":
        raise RuntimeError("ssd3_fused_tuner.py requires a TPU device")
    device = devices[device_index]

    in_dtype = jnp.dtype(input_dtype_name)
    rec_dtype = jnp.dtype(rec_dtype_name)
    R = mimo_rank if is_mimo else 1
    block_len = chunk_size * R
    num_tokens = num_chunks * chunk_size
    t_pad = num_tokens + chunk_size
    vmem_limit_bytes = vmem_mib * MIB

    result: dict[str, Any] = {
        "device_kind": device.device_kind,
        "case": "prefill",
        "num_heads": num_heads,
        "head_dim": head_dim,
        "d_state": d_state,
        "mimo_rank": R,
        "is_mimo": is_mimo,
        "input_dtype": input_dtype_name,
        "rec_dtype": rec_dtype_name,
        "chunk_size": chunk_size,
        "batch_size": num_tokens,
        "num_chunks": num_chunks,
        "head_block": head_block,
        "vmem_mib": vmem_mib,
        "status": "unknown_error",
    }

    with jax.default_device(device):
        key = jax.random.PRNGKey(1)
        keys = jax.random.split(key, 10)
        v_packed = (
            jax.random.normal(keys[0], (num_heads, t_pad, head_dim)) * 0.2
        ).astype(in_dtype)
        B_packed = (
            jax.random.normal(keys[1], (num_heads, t_pad * R, d_state)) * 0.2
        ).astype(in_dtype)
        C_packed = (
            jax.random.normal(keys[2], (num_heads, t_pad * R, d_state)) * 0.2
        ).astype(in_dtype)
        z_packed = (
            (jax.random.normal(keys[3], (num_heads, t_pad, head_dim)) * 0.2).astype(
                in_dtype
            )
            if is_mimo
            else None
        )
        adt_c = jnp.full(
            (num_chunks, num_heads, block_len), -0.05 / R, dtype=jnp.float32
        )
        w_c = jnp.full((num_chunks, num_heads, block_len), 0.1, dtype=jnp.float32)
        gamma_c = jnp.full((num_chunks, num_heads, block_len), 0.05, dtype=jnp.float32)
        chunk_tok_start = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size
        chunk_is_start = (jnp.arange(num_chunks, dtype=jnp.int32) == 0).astype(
            jnp.int32
        )
        chunk_has_init = jnp.zeros((num_chunks,), dtype=jnp.int32)
        chunk_init_idx = jnp.zeros((num_chunks,), dtype=jnp.int32)
        chunk_out_slot = jnp.where(
            jnp.arange(num_chunks, dtype=jnp.int32) == (num_chunks - 1),
            jnp.int32(0),
            jnp.int32(-1),
        )
        chunk_valid_len = jnp.full((num_chunks,), chunk_size, dtype=jnp.int32)
        packed = PackedSSD3Prefill(
            v_packed=v_packed,
            B_packed=B_packed,
            C_packed=C_packed,
            adt_c=adt_c,
            w_c=w_c,
            gamma_c=gamma_c,
            z_packed=z_packed,
            chunk_tok_start=chunk_tok_start,
            chunk_is_start=chunk_is_start,
            chunk_has_init=chunk_has_init,
            chunk_init_idx=chunk_init_idx,
            chunk_out_slot=chunk_out_slot,
            num_active_chunks=jnp.int32(num_chunks),
            chunk_valid_len=chunk_valid_len,
        )
        D_param = jnp.ones((num_heads,), dtype=jnp.float32) * 0.5
        mimo_x = (
            (jax.random.normal(keys[4], (num_heads, R, head_dim)) * 0.2).astype(
                jnp.float32
            )
            if is_mimo
            else None
        )
        mimo_o = (
            (jax.random.normal(keys[5], (num_heads, R, head_dim)) * 0.2).astype(
                jnp.float32
            )
            if is_mimo
            else None
        )
        mimo_z = (
            (jax.random.normal(keys[6], (num_heads, R, head_dim)) * 0.2).astype(
                jnp.float32
            )
            if is_mimo
            else None
        )
        init_h = jnp.zeros((1, num_heads, head_dim, d_state), dtype=jnp.float32)
        rec0 = jnp.zeros((4, num_heads, head_dim, d_state), dtype=rec_dtype)

        @jax.jit
        def invoke(rec_state):
            return ssd3_fused_ragged_prefill_pallas(
                packed,
                D_param,
                mimo_x,
                mimo_o,
                mimo_z,
                init_h,
                rec_state,
                chunk_size=chunk_size,
                mimo_rank=R,
                is_mimo=is_mimo,
                head_block=head_block,
                vmem_limit_bytes=vmem_limit_bytes,
                num_tokens_bucket=num_tokens,
            )

        try:
            t0 = time.perf_counter()
            y_out, rec_out = invoke(rec0.copy())
            jax.block_until_ready((y_out, rec_out))
            result["compile_and_first_s"] = round(time.perf_counter() - t0, 4)

            ref_y, ref_rec = _ssd3_fused_ragged_prefill_reference(
                packed,
                D_param,
                mimo_x,
                mimo_o,
                mimo_z,
                init_h,
                rec0,
                chunk_size=chunk_size,
                mimo_rank=R,
                is_mimo=is_mimo,
            )
            y_host = np.asarray(y_out, np.float32)
            rec_host = np.asarray(rec_out, np.float32)
            max_y_err = float(np.max(np.abs(y_host - np.asarray(ref_y, np.float32))))
            max_rec_err = float(
                np.max(np.abs(rec_host - np.asarray(ref_rec, np.float32)))
            )
            finite = bool(np.isfinite(y_host).all() and np.isfinite(rec_host).all())
            tol = (
                1e-1
                if (in_dtype == jnp.bfloat16 or rec_dtype == jnp.bfloat16)
                else 2e-3
            )
            result["max_y_err"] = max_y_err
            result["max_rec_err"] = max_rec_err
            if not finite or max(max_y_err, max_rec_err) > tol:
                result["status"] = "incorrect"
                return result

            rec_cur = rec0.copy()
            for _ in range(warmups):
                y_cur, rec_cur = invoke(rec_cur)
                jax.block_until_ready((y_cur, rec_cur))

            samples_us = []
            for _ in range(iterations):
                s = time.perf_counter_ns()
                y_cur, rec_cur = invoke(rec_cur)
                jax.block_until_ready((y_cur, rec_cur))
                samples_us.append((time.perf_counter_ns() - s) / 1e3)

            result.update(
                {
                    "status": "success",
                    "median_us": round(statistics.median(samples_us), 2),
                    "mean_us": round(statistics.fmean(samples_us), 2),
                    "min_us": round(min(samples_us), 2),
                }
            )
        except Exception as exc:
            msg = str(exc)
            result["status"] = (
                "oom"
                if (
                    "RESOURCE_EXHAUSTED" in msg
                    or "vmem" in msg.lower()
                    or "out of memory" in msg.lower()
                )
                else "error"
            )
            result["error"] = msg.splitlines()[0][:300]
        finally:
            cast(Any, invoke).clear_cache()
            gc.collect()
    return result


def _run_child(args: argparse.Namespace) -> None:
    if args.result_path is None:
        raise ValueError("--result-path is required in child mode")
    if args.child_case == "decode":
        res = _benchmark_decode_candidate(
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            d_state=args.d_state,
            mimo_rank=args.mimo_rank,
            is_mimo=args.is_mimo,
            input_dtype_name=args.input_dtype,
            rec_dtype_name=args.rec_dtype,
            batch_size=args.batch_size,
            head_block=args.head_block,
            vmem_mib=args.vmem_mib,
            warmups=args.warmups,
            iterations=args.iterations,
            device_index=args.device_index,
        )
    else:
        res = _benchmark_prefill_candidate(
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            d_state=args.d_state,
            mimo_rank=args.mimo_rank,
            is_mimo=args.is_mimo,
            chunk_size=args.chunk_size,
            num_chunks=args.num_chunks,
            input_dtype_name=args.input_dtype,
            rec_dtype_name=args.rec_dtype,
            head_block=args.head_block,
            vmem_mib=args.vmem_mib,
            warmups=args.warmups,
            iterations=args.iterations,
            device_index=args.device_index,
        )
    args.result_path.write_text(json.dumps(res, indent=2) + "\n")


def _run_candidate(
    *,
    in_process: bool,
    case: str,
    preset: Ssd3ModelPreset,
    input_dtype: str,
    rec_dtype: str,
    batch_size: int,
    num_chunks: int,
    head_block: int,
    vmem_mib: int,
    warmups: int,
    iterations: int,
    device_index: int,
    temp_dir: Path,
    idx: int,
) -> dict[str, Any]:
    if in_process:
        if case == "decode":
            return _benchmark_decode_candidate(
                num_heads=preset.num_heads,
                head_dim=preset.head_dim,
                d_state=preset.d_state,
                mimo_rank=preset.mimo_rank,
                is_mimo=preset.is_mimo,
                input_dtype_name=input_dtype,
                rec_dtype_name=rec_dtype,
                batch_size=batch_size,
                head_block=head_block,
                vmem_mib=vmem_mib,
                warmups=warmups,
                iterations=iterations,
                device_index=device_index,
            )
        return _benchmark_prefill_candidate(
            num_heads=preset.num_heads,
            head_dim=preset.head_dim,
            d_state=preset.d_state,
            mimo_rank=preset.mimo_rank,
            is_mimo=preset.is_mimo,
            chunk_size=preset.chunk_size,
            num_chunks=num_chunks,
            input_dtype_name=input_dtype,
            rec_dtype_name=rec_dtype,
            head_block=head_block,
            vmem_mib=vmem_mib,
            warmups=warmups,
            iterations=iterations,
            device_index=device_index,
        )

    result_path = temp_dir / f"res-{idx}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        f"--child-case={case}",
        f"--num-heads={preset.num_heads}",
        f"--head-dim={preset.head_dim}",
        f"--d-state={preset.d_state}",
        f"--mimo-rank={preset.mimo_rank}",
        f"--chunk-size={preset.chunk_size}",
        f"--batch-size={batch_size}",
        f"--num-chunks={num_chunks}",
        f"--input-dtype={input_dtype}",
        f"--rec-dtype={rec_dtype}",
        f"--head-block={head_block}",
        f"--vmem-mib={vmem_mib}",
        f"--warmups={warmups}",
        f"--iterations={iterations}",
        f"--device-index={device_index}",
        f"--result-path={result_path}",
    ]
    if preset.is_mimo:
        cmd.append("--is-mimo")
    completed = subprocess.run(cmd, env=os.environ.copy(), check=False)
    if result_path.exists():
        return json.loads(result_path.read_text())
    return {
        "case": case,
        "head_block": head_block,
        "vmem_mib": vmem_mib,
        "status": "process_error",
        "returncode": completed.returncode,
    }


def _print_mapping_snippet(winners: list[dict[str, Any]]) -> None:
    print(
        "\nPaste into tuned_params_mapping in "
        "src/vllm_torchtpu/kernels/ssd_scan/tuned_params.py:"
    )
    for w in winners:
        if w["case"] == "decode":
            print(
                f"    _ssd3_decode_key("
                f"device_kind={w['device_kind']!r}, "
                f"num_heads={w['num_heads']}, "
                f"head_dim={w['head_dim']}, "
                f"d_state={w['d_state']}, "
                f"mimo_rank={w['mimo_rank']}, "
                f"is_mimo={w['is_mimo']}, "
                f"input_dtype={w['input_dtype']!r}, "
                f"rec_dtype={w['rec_dtype']!r}, "
                f"batch_size={w['batch_size']}): "
                f"TunableParams(head_block={w['head_block']}, "
                f"vmem_limit_bytes={w['vmem_mib']} * MIB),  # {w['median_us']:.1f} us"
            )
        else:
            print(
                f"    _ssd3_prefill_key("
                f"device_kind={w['device_kind']!r}, "
                f"num_heads={w['num_heads']}, "
                f"head_dim={w['head_dim']}, "
                f"d_state={w['d_state']}, "
                f"chunk_size={w['chunk_size']}, "
                f"mimo_rank={w['mimo_rank']}, "
                f"is_mimo={w['is_mimo']}, "
                f"input_dtype={w['input_dtype']!r}, "
                f"rec_dtype={w['rec_dtype']!r}, "
                f"batch_size={w['batch_size']}): "
                f"TunableParams(head_block={w['head_block']}, "
                f"vmem_limit_bytes={w['vmem_mib']} * MIB),  # {w['median_us']:.1f} us"
            )


def _run_parent(args: argparse.Namespace) -> int:
    preset_names = args.preset or ["mamba3-siso-1.5b-tp1", "mamba3-mimo-1.5b-tp1"]
    cases = ("decode", "prefill") if args.case == "both" else (args.case,)
    vmem_mibs = _parse_int_list(args.vmem_mibs)
    custom_hbs = _parse_int_list(args.head_blocks) if args.head_blocks else None

    all_results: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []
    idx = 0

    with tempfile.TemporaryDirectory(prefix="ssd3-fused-tuner-") as td:
        temp_dir = Path(td)
        for pname in preset_names:
            preset = MODEL_PRESETS[pname]
            for case in cases:
                hb_pool = (
                    tuple(custom_hbs)
                    if custom_hbs is not None
                    else (
                        DEFAULT_DECODE_HEAD_BLOCKS
                        if case == "decode"
                        else DEFAULT_PREFILL_HEAD_BLOCKS
                    )
                )
                hbs = _divisors(preset.num_heads, hb_pool)
                workloads = (
                    [(b, 0) for b in preset.decode_batches]
                    if case == "decode"
                    else [(c * preset.chunk_size, c) for c in preset.prefill_num_chunks]
                )
                for batch_size, num_chunks in workloads:
                    print(
                        f"\n=== Tuning {pname} | case={case} | "
                        f"H={preset.num_heads} P={preset.head_dim} N={preset.d_state} "
                        f"R={preset.mimo_rank} batch_size={batch_size} "
                        f"candidates={len(hbs) * len(vmem_mibs)} ===",
                        flush=True,
                    )
                    cell_ok: list[dict[str, Any]] = []
                    for hb in hbs:
                        for vm in vmem_mibs:
                            idx += 1
                            res = _run_candidate(
                                in_process=args.in_process,
                                case=case,
                                preset=preset,
                                input_dtype=args.input_dtype,
                                rec_dtype=args.rec_dtype,
                                batch_size=batch_size,
                                num_chunks=num_chunks,
                                head_block=hb,
                                vmem_mib=vm,
                                warmups=args.warmups,
                                iterations=args.iterations,
                                device_index=args.device_index,
                                temp_dir=temp_dir,
                                idx=idx,
                            )
                            all_results.append(res)
                            status = res.get("status")
                            if status == "success":
                                cell_ok.append(res)
                                max_err = max(res["max_y_err"], res["max_rec_err"])
                                print(
                                    f"  hb={hb:2d} vmem={vm:2d}MiB -> "
                                    f"median={res['median_us']:8.2f} us "
                                    f"(min={res['min_us']:8.2f} us, "
                                    f"err={max_err:.2e})",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"  hb={hb:2d} vmem={vm:2d}MiB -> {status} "
                                    f"({res.get('error', '')})",
                                    flush=True,
                                )
                    if cell_ok:
                        cell_ok.sort(
                            key=lambda r: (
                                r["median_us"],
                                r["vmem_mib"],
                                r["head_block"],
                            )
                        )
                        best = cell_ok[0]
                        winners.append(best)
                        print(
                            f"  WINNER: head_block={best['head_block']}, "
                            f"vmem={best['vmem_mib']}MiB ({best['median_us']:.2f} us)",
                            flush=True,
                        )
                    if args.output:
                        args.output.write_text(
                            json.dumps(
                                {"winners": winners, "all_results": all_results},
                                indent=2,
                            )
                            + "\n"
                        )

    _print_mapping_snippet(winners)
    return 0 if winners else 1


def main() -> int:
    args = _parser().parse_args()
    if args.child:
        _run_child(args)
        return 0
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
