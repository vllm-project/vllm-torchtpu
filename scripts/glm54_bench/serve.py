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
_MODES = ("pp4", "mtp5")


def launch_env(mode: str | None, *, multihost: bool = False) -> dict[str, str]:
    """Resolve just the serving controls safe to record in the launch plan."""
    env = {
        "TPU_SKIP_MDS_QUERY": "1",
        "USE_MOE_SPARSE_CORE": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
        "TPU_GLM_DENSE_INDEXER_V2": "1",
        "TPU_GLM_LOOP_SHARE_GATHER_KV": "1",
        "TPU_PALLAS_LOWERING_CACHE": "1",
        "VLLM_DISABLE_COMPILE_CACHE": "0",
        "VLLM_USE_MEGA_AOT_ARTIFACT": "0",
    }
    if not multihost:
        # The single-host preflight still checks the physical runtime.
        env.update(
            TPU_NAME=socket.gethostname(),
            TPU_WORKER_ID="0",
            TPU_ACCELERATOR_TYPE="tpu7x-8",
        )
    if mode == "mtp5":
        env.update(
            USE_MOE_FUSED_EP_KERNEL="1",
            MOE_FUSED_EP_KERNEL_MIN_TOKENS="0",
            TPU_GLM52_SGL_MOE_DECODE="1",
            TPU_MOE_SKIP_PADDED_TOKENS="1",
            TPU_GREEDY_TOP_TOKENS="1",
            TPU_DP_VOCAB_PARALLEL="1",
            TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY="1",
            VLLM_TPU_FUSED_DRAFT_LOOP="1",
            TPU_PARALLEL_PRECOMPILE="1",
            TPU_PRECOMPILE_BIGGEST_FIRST="1",
            TPU_PRECOMPILE_PEER_REPLAY="1",
            TPU_PRECOMPILE_PEER_WAIT_S="3300" if multihost else "1800",
        )
    for key, default in env.items():
        env[key] = os.environ.get(key) or default
    env.update(
        TPU_MULTIHOST_BACKEND="mp",
        TPU_USE_ROUTING_MOE="0",
        TPU_PRECOMPILE_TRACE_FIRST="0",
        VLLM_SERVER_DEV_MODE="0",
    )
    if mode == "pp4":
        # PP needs serial compilation. Decode flags inherited from another
        # launch would also disqualify EP4 from the paired MoE implementation.
        env.update(
            VLLM_PP_LAYER_PARTITION="26,28,28,24" if multihost else "4,4,8,2",
            TPU_PP_LONE_PROMPT_CHUNKS="0",
            TPU_PP_EQUAL_COST_CHUNKS="0",
            TPU_PP_HANDOFF_DEPTH="2",
            TPU_PARALLEL_PRECOMPILE="0",
            TPU_PRECOMPILE_PEER_REPLAY="0",
            USE_MOE_FUSED_EP_KERNEL="0",
            TPU_GLM52_SGL_MOE_DECODE="0",
            TPU_MOE_SKIP_PADDED_TOKENS="0",
            TPU_DP_VOCAB_PARALLEL="0",
            VLLM_TPU_FUSED_DRAFT_LOOP="0",
            TPU_GREEDY_TOP_TOKENS="0",
        )
        if multihost:
            # Only full EP4 can use the paired BF16 reduction tree.
            env["VLLM_TPU_DEVICE_ORDER"] = "0,2,4,6,1,3,5,7"
    elif mode == "mtp5":
        disabled = ("0", "false", "off", "no")
        if env["TPU_DP_VOCAB_PARALLEL"].strip().lower() in disabled:
            # Lockstep EP cannot coordinate greedy argmax with a TP-only head.
            env["TPU_GREEDY_TOP_TOKENS"] = "0"
            env["TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY"] = "0"
        if (
            env["VLLM_DISABLE_COMPILE_CACHE"] == "1"
            or env["VLLM_USE_MEGA_AOT_ARTIFACT"] == "1"
            or env["TPU_PARALLEL_PRECOMPILE"].strip().lower() in disabled
        ):
            env["TPU_PRECOMPILE_PEER_REPLAY"] = "0"
        if os.getenv("MOE_FUSED_EP_KERNEL_IMPL"):
            env["MOE_FUSED_EP_KERNEL_IMPL"] = os.environ["MOE_FUSED_EP_KERNEL_IMPL"]
            env["USE_MOE_FUSED_EP_KERNEL"] = "1"
    if "VLLM_TPU_DEVICE_ORDER" in os.environ:
        env["VLLM_TPU_DEVICE_ORDER"] = os.environ["VLLM_TPU_DEVICE_ORDER"]
    return env


def server_env(overrides: dict[str, str]) -> dict[str, str]:
    env = os.environ | overrides
    if "VLLM_PP_LAYER_PARTITION" in overrides:
        # An explicit implementation enables fused EP even with the flag off.
        env.pop("MOE_FUSED_EP_KERNEL_IMPL", None)
    else:
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_SRC), str(_SRC.parent), env.get("PYTHONPATH")])
    )
    return env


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


def serve_args(
    model: Path,
    mode: str,
    *,
    gpu_memory_utilization: float,
    hosts: int = 1,
    load_format: str = "dummy",
    record: bool = False,
) -> list[str]:
    prefill = mode == "pp4"
    pp, tp = (4, 1) if prefill else (1, 2)
    local_dp = _DEVICES // (tp * pp)
    buckets = [16, 1024] if prefill else [16, 32, 48, 1024]
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
        "--served-model-name=glm54",
        f"--load-format={load_format}",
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
        f"--data-parallel-size={hosts * local_dp}",
        f"--data-parallel-size-local={local_dp}",
        f"--decode-context-parallel-size={tp}",
        # Retain intermediate SWA blocks on both the PP4 and DCP2 boundaries.
        "--prefix-cache-retention-interval=2048",
        "--compilation-config",
        json.dumps({"compile_sizes": buckets}),
    ]
    if hosts == 1:
        args.extend(["--host=127.0.0.1", "--port=8000", "--api-server-count=1"])
    if prefill:
        args.extend(["--no-async-scheduling", "--enable-chunked-prefill"])
    else:
        if hosts == 1:
            args.extend(["--additional-config", '{"helper_compile_cache":true}'])
        scheduler = "RecordingScheduler" if record else "VerifyScheduler"
        args.extend(
            [
                "--cp-kv-cache-interleave-size=4",
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":5}',
                "--async-scheduling",
                f"--scheduler-cls=scripts.glm54_bench.verify_scheduler.{scheduler}",
            ]
        )
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Directory from prepare.py")
    parser.add_argument("--mode", choices=_MODES)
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true", help="Probe the host only")
    action.add_argument("--dry-run", action="store_true", help="Show argv without TPU")
    args = parser.parse_args()
    overrides = launch_env(args.mode)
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
    command = serve_args(
        model, args.mode, gpu_memory_utilization=args.gpu_memory_utilization
    )
    if args.num_gpu_blocks_override is not None:
        if args.num_gpu_blocks_override <= 0:
            parser.error("KV block count must be positive")
        command.append(f"--num-gpu-blocks-override={args.num_gpu_blocks_override}")
    if args.dry_run:
        sys.stdout.write(json.dumps({"argv": command, "env": overrides}) + "\n")
        return

    env = server_env(overrides)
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
