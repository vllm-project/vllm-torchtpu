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
"""Launch a single-host GLM-5.4 dummy server for token-ID requests."""

import argparse
import json
import os
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
_DEVICES = 8
_MODES = ("pp1", "pp4", "dcp1", "dcp2", "mtp5")


def _launch_env(mode: str | None = None) -> dict[str, str]:
    # Community hosts can lack the GCE metadata service. The device probe
    # below still checks the physical runtime independently of these hints.
    overrides = {
        "TPU_NAME": os.environ.get("TPU_NAME") or socket.gethostname(),
        "TPU_WORKER_ID": os.environ.get("TPU_WORKER_ID") or "0",
        "TPU_ACCELERATOR_TYPE": os.environ.get("TPU_ACCELERATOR_TYPE") or "tpu7x-8",
        "TPU_SKIP_MDS_QUERY": os.environ.get("TPU_SKIP_MDS_QUERY") or "1",
        "TPU_GLM_DENSE_INDEXER_V2": "1",
        "TPU_MULTIHOST_BACKEND": "mp",
        "VLLM_ENGINE_READY_TIMEOUT_S": (
            os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S") or "7200"
        ),
    }
    if mode == "pp4":
        overrides.update(
            VLLM_PP_LAYER_PARTITION="4,4,8,2",
            TPU_PP_LONE_PROMPT_CHUNKS="0",
            TPU_PP_EQUAL_COST_CHUNKS="0",
            TPU_PP_HANDOFF_DEPTH="2",
            TPU_PARALLEL_PRECOMPILE="0",
            TPU_PRECOMPILE_PEER_REPLAY="0",
            TPU_PRECOMPILE_TRACE_FIRST="0",
        )
    elif mode in ("pp1", "dcp1", "dcp2", "mtp5"):
        overrides.update(
            USE_MOE_FUSED_EP_KERNEL=os.environ.get("USE_MOE_FUSED_EP_KERNEL", "1"),
            MOE_FUSED_EP_KERNEL_MIN_TOKENS=os.environ.get(
                "MOE_FUSED_EP_KERNEL_MIN_TOKENS", "0"
            ),
            TPU_GLM52_SGL_MOE_DECODE=os.environ.get("TPU_GLM52_SGL_MOE_DECODE", "1"),
        )
    return overrides


def _check_devices(kinds: list[str], process_count: int) -> None:
    if (
        process_count != 1
        or len(kinds) != _DEVICES
        or not all(kind in ("TPU7x", "TPU v7", "TPU v7x") for kind in kinds)
    ):
        raise SystemExit(
            f"Expected one host with {_DEVICES} v7x devices, "
            f"got {process_count} JAX processes and local devices {kinds}"
        )


def _preflight(mode: str | None) -> None:
    sys.path.insert(0, str(_SRC))
    packages = ("torch", "torch-tpu", "jax", "jaxlib", "libtpu", "tokamax", "vllm")
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    sys.stdout.write(json.dumps({"python": sys.version, **versions}) + "\n")
    sys.stdout.flush()
    if not versions["torch-tpu"]:
        raise SystemExit("Missing torch-tpu. Use the vLLM TorchTPU environment.")

    import jax
    import vllm
    from vllm.platforms import current_platform

    from vllm_torchtpu.platforms import TpuPlatform
    from vllm_torchtpu.platforms.pp_validation import _torch_tpu_builds_stage_meshes

    if not isinstance(current_platform, TpuPlatform):
        raise SystemExit("Install the vllm-torchtpu platform plugin for this checkout.")
    kinds = [dev.device_kind for dev in jax.local_devices()]
    _check_devices(kinds, jax.process_count())
    report = {
        "vllm": vllm.__version__,
        "platform": type(current_platform).__name__,
        "devices": kinds,
        # This is the runtime's API check, not a PP collective smoke test.
        "stage_mesh_api": _torch_tpu_builds_stage_meshes(),
    }
    sys.stdout.write(json.dumps(report) + "\n")
    if mode == "pp4" and not report["stage_mesh_api"]:
        raise SystemExit("PP4 with EP2 requires stage-local torch_tpu Pallas meshes.")


def _serve_args(
    model: Path,
    mode: str,
    *,
    enforce_eager: bool = False,
    gpu_memory_utilization: float = 0.90,
    retain_full_kv: bool = False,
) -> list[str]:
    pp = 4 if mode == "pp4" else 1
    tp = 1 if mode in ("pp1", "pp4") else 2
    dp = _DEVICES // (tp * pp)
    dcp = 2 if mode in ("dcp2", "mtp5") else 1
    buckets = [16, 32, 48, 1024] if mode == "mtp5" else [16, 1024]
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--served-model-name=glm54",
        "--host=127.0.0.1",
        "--port=8000",
        "--api-server-count=1",
        "--load-format=dummy",
        "--skip-tokenizer-init",
        "--dtype=bfloat16",
        "--kv-cache-dtype=fp8",
        "--seed=0",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-request-id-headers",
        "--max-model-len=1048576",
        "--max-num-seqs=8",
        "--max-num-batched-tokens=1024",
        f"--gpu-memory-utilization={gpu_memory_utilization}",
        f"--pipeline-parallel-size={pp}",
        "--enable-expert-parallel",
        f"--tensor-parallel-size={tp}",
        f"--data-parallel-size={dp}",
        f"--data-parallel-size-local={dp}",
        f"--decode-context-parallel-size={dcp}",
    ]
    if not retain_full_kv:
        # vLLM >= 0.34 defaults prefix_cache_retention_interval to 0, which
        # drops intermediate SWA blocks and breaks long-prefix extend hits.
        # 2048 aligns with both PP4 (1024) and Decode DCP2 (2048) schedules.
        args.append("--prefix-cache-retention-interval=2048")
    if enforce_eager:
        args.append("--enforce-eager")
    else:
        args.extend(["--compilation-config", json.dumps({"compile_sizes": buckets})])
    if mode == "pp4":
        args.extend(["--no-async-scheduling", "--enable-chunked-prefill"])
    if dcp == 2:
        args.append("--cp-kv-cache-interleave-size=4")
    if mode == "mtp5":
        args.extend(
            [
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":5}',
                "--async-scheduling",
                "--scheduler-cls=scripts.glm54_bench.verify_scheduler.VerifyScheduler",
            ]
        )
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Directory from prepare.py")
    parser.add_argument("--mode", choices=_MODES)
    parser.add_argument(
        "--pp-handoff-depth",
        type=int,
        choices=(1, 2),
        help="PP4 only. Default 2 overlaps transfers. Use 1 for synchronous sends.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Set the KV sizing budget as a fraction of device memory.",
    )
    parser.add_argument(
        "--num-gpu-blocks-override",
        type=int,
        help="Pin the previously measured per-worker KV block count for cache replay.",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable compilation for debugging.",
    )
    parser.add_argument(
        "--retain-full-kv",
        action="store_true",
        help="Keep all Loop 1 KV for comparison; attention still uses SWA-128.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true", help="Probe the host only")
    action.add_argument("--dry-run", action="store_true", help="Show argv without TPU")
    args = parser.parse_args()
    overrides = _launch_env(args.mode)
    if args.pp_handoff_depth is not None:
        if args.mode != "pp4":
            parser.error("--pp-handoff-depth requires --mode pp4")
        overrides["TPU_PP_HANDOFF_DEPTH"] = str(args.pp_handoff_depth)
    if args.preflight:
        os.environ.update(overrides)
        _preflight(args.mode)
        return
    if args.model is None or args.mode is None:
        parser.error("Specify --model DIR and --mode, or run --preflight alone")
    model = args.model.resolve()
    config = model / "config.json"
    if not config.is_file():
        parser.error(f"Missing {config}. Run prepare.py --output {model} first.")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if (
        cfg.get("model_type") != "glm_loop_text"
        or cfg.get("num_hidden_layers") != 12
        or (cfg.get("quantization_config") or {}).get("quant_method") != "fp8"
    ):
        parser.error("Use the 12-layer FP8 model directory from prepare.py")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Memory utilization must be in (0, 1]")
    command = _serve_args(
        model,
        args.mode,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        retain_full_kv=args.retain_full_kv,
    )
    if args.num_gpu_blocks_override is not None:
        if args.num_gpu_blocks_override <= 0:
            parser.error("KV block count must be positive")
        command.append(f"--num-gpu-blocks-override={args.num_gpu_blocks_override}")
    if args.retain_full_kv:
        command.extend(["--additional-config", '{"loop_kv_cache_swa":false}'])
    if args.dry_run:
        sys.stdout.write(json.dumps({"argv": command, "env": overrides}) + "\n")
        return

    env = os.environ | overrides
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_SRC), str(_SRC.parent), env.get("PYTHONPATH")])
    )
    # PJRT owns TPU devices until process exit. Keep it out of the launcher.
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            args.mode,
            "--preflight",
        ],
        env=env,
        check=True,
        timeout=120,
    )
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
