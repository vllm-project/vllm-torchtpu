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
"""Launch GLM-5.4 for token-ID requests.

Use prefill or decode for the full checkpoint (set LEADER_ADDR and HOST_RANK
on every host), or pp4 or mtp5 for the single-host 12-layer dummy model."""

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
_HOSTS = {"pp4": 1, "mtp5": 1, "prefill": 2, "decode": 4}
_BLOCKWISE_REQUANT_ENV_VARS = (
    "REQUANTIZE_BLOCK_SIZE",
    "MOE_REQUANTIZE_BLOCK_SIZE",
    "ENABLE_QUANTIZED_MATMUL_KERNEL",
)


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
            TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR="fused",
            TPU_DCP_WEIGHT_IN_OUT_DTYPE="1",
            TPU_DCP_LSE_MERGE_A2A="1",
            TPU_GLM_LOOP_LOCAL_HEAD_SWA="0",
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
    # Strip inherited blockwise requantization overrides so both prefill and
    # decode perform 1-stage online requantization from block-128x128 FP8 to
    # per-channel FP8 at load time.
    for key in _BLOCKWISE_REQUANT_ENV_VARS:
        env.pop(key, None)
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
    from torch_tpu._internal.pallas import pallas
    from vllm.platforms import current_platform

    from vllm_torchtpu.platforms import TpuPlatform

    if not isinstance(current_platform, TpuPlatform):
        raise SystemExit("Install the vllm-torchtpu platform plugin for this checkout.")
    kinds = [dev.device_kind for dev in jax.local_devices()]
    _check_devices(kinds, jax.process_count())
    report = {
        "vllm": vllm.__version__,
        "platform": type(current_platform).__name__,
        "devices": kinds,
        # This is the runtime's API check, not a PP collective smoke test.
        "stage_mesh_api": not hasattr(pallas, "_validate_pallas_mesh_world_size"),
    }
    sys.stdout.write(json.dumps(report) + "\n")
    if mode == "pp4" and not report["stage_mesh_api"]:
        raise SystemExit("PP4 with EP2 requires stage-local torch_tpu Pallas meshes.")


def serve_args(
    model: Path,
    mode: str,
    *,
    gpu_memory_utilization: float,
    rank: int,
    leader: str,
    load_format: str,
    record: bool = False,
) -> list[str]:
    hosts = _HOSTS[mode]
    prefill = mode in ("pp4", "prefill")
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
        prefill_additional_config: dict[str, object] = {
            "tpu_rope_in_graph": True,
            "model_plan": {"profile": "prefill-pp4-dp4"},
        }
        args.extend(
            [
                "--no-async-scheduling",
                "--enable-chunked-prefill",
                "--additional-config",
                json.dumps(prefill_additional_config, separators=(",", ":")),
            ]
        )
    else:
        additional_config: dict[str, object] = {
            "tpu_rope_in_graph": True,
            "model_plan": {"profile": "decode-dcp2-dp16-mtp5"},
        }
        if hosts == 1:
            additional_config["helper_compile_cache"] = True
        args.extend(
            [
                "--additional-config",
                json.dumps(additional_config, separators=(",", ":")),
            ]
        )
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
    if hosts == 1:
        return args
    args.extend(
        [
            "--language-model-only",
            "--enable-ep-weight-filter",
            f"--data-parallel-address={leader}",
            "--data-parallel-rpc-port=29500",
        ]
    )
    # With the EP weight filter, prefetch only the local tensor ranges into
    # the host page cache. Avoid demand paging remote checkpoints per tensor.
    if load_format != "dummy":
        args.append("--safetensors-load-strategy=prefetch")
    if rank == 0:
        # The profiling RPC must only be reachable from the local client.
        bind = "127.0.0.1" if record else "0.0.0.0"
        args.extend([f"--host={bind}", "--port=8000", "--api-server-count=1"])
    else:
        args.extend(["--headless", f"--data-parallel-start-rank={rank * local_dp}"])

    return args


def _check_model(model: Path, mode: str) -> None:
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if _HOSTS[mode] == 1:
        if (
            config.get("model_type") != "glm_loop_text"
            or config.get("num_hidden_layers") != 12
            or (config.get("quantization_config") or {}).get("quant_method") != "fp8"
        ):
            raise ValueError("Use the 12-layer FP8 model directory from prepare.py")
        return
    text = config.get("text_config") or config
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    if quant.get("quant_method") == "mxfp8":
        raise ValueError(
            "MXFP8 checkpoints (e.g. zai-org/GLM-5.4) are not supported directly; "
            "use the official 78-layer block-128x128 FP8 checkpoint "
            "(zai-org/GLM-5.4-FP8)"
        )
    if (
        config.get("model_type") not in ("glm_loop", "glm_loop_text")
        or text.get("num_hidden_layers") != 78
        or text.get("loop_prelude_layers", 26) != 26
        or text.get("loop_layers", 28) != 28
        or text.get("loop_cycles", 2) != 2
        or text.get("loop_coda_layers", 24) != 24
        or quant.get("quant_method") != "fp8"
        or quant.get("weight_block_size") != [128, 128]
    ):
        raise ValueError(
            "Expected a full 78-layer GLM Loop block-128x128 FP8 checkpoint "
            "(e.g. zai-org/GLM-5.4-FP8)"
        )
    if mode == "decode" and text.get("num_nextn_predict_layers", 1) < 1:
        raise ValueError("Decode needs an MTP layer")


def _host(mode: str) -> tuple[str, int]:
    leader = os.environ.get("LEADER_ADDR", "").strip()
    if not leader:
        raise ValueError("Set LEADER_ADDR to host 0's address")
    try:
        rank = int(os.environ.get("HOST_RANK", ""))
    except ValueError as exc:
        raise ValueError("Set HOST_RANK to a zero-based host index") from exc
    hosts = _HOSTS[mode]
    if not 0 <= rank < hosts:
        raise ValueError(f"HOST_RANK must be in [0, {hosts - 1}] for {mode}")
    return leader, rank


def _instrument(
    command: list[str], overrides: dict[str, str], result_dir: Path, rank: int
) -> None:
    overrides.update(
        RESULT_DIR=str(result_dir),
        HOST_RANK=str(rank),
        VLLM_SERVER_DEV_MODE="1",
        USE_PHASED_PROFILER="0",
        HOST_TRACER_LEVEL="1",
        PYTHON_TRACER_LEVEL="0",
        DEVICE_TRACER_LEVEL="1",
        TPU_TRACE_MODE="TRACE_COMPUTE",
        TPU_NUM_SPARSE_CORES_TO_TRACE="1",
    )
    profiler = dict(
        profiler="torch",
        torch_profiler_dir=str(result_dir / f"host-{rank}" / "profile"),
    )
    command.extend(
        [
            "--worker-extension-cls=scripts.glm54_bench.profile_worker.ProfileWorker",
            "--profiler-config",
            json.dumps(profiler),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, metavar="DIR")
    parser.add_argument("--mode", choices=tuple(_HOSTS))
    parser.add_argument("--load-format", choices=("auto", "safetensors", "dummy"))
    parser.add_argument(
        "--result-dir",
        type=Path,
        help="Enable benchmark instrumentation and dev RPC on an isolated network",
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true", help="Probe the host only")
    action.add_argument("--dry-run", action="store_true", help="Show argv without TPU")
    args = parser.parse_args()
    multihost = _HOSTS.get(args.mode, 1) > 1
    if not multihost and (args.result_dir or args.load_format):
        parser.error("--result-dir and --load-format require prefill or decode")
    if multihost and (args.preflight or args.num_gpu_blocks_override is not None):
        parser.error(
            "--preflight and --num-gpu-blocks-override are single-host options"
        )
    mode = {"prefill": "pp4", "decode": "mtp5"}.get(args.mode, args.mode)
    overrides = launch_env(mode, multihost=multihost)
    if args.preflight:
        os.environ.update(overrides)
        _preflight(mode)
        return
    if args.model is None or args.mode is None:
        parser.error("Specify --model DIR and --mode, or run --preflight alone")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Memory utilization must be in (0, 1]")
    model = args.model.resolve()
    try:
        leader, rank = _host(args.mode) if multihost else ("", 0)
        _check_model(model, args.mode)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    command = serve_args(
        model,
        args.mode,
        rank=rank,
        leader=leader,
        load_format=args.load_format or ("auto" if multihost else "dummy"),
        gpu_memory_utilization=args.gpu_memory_utilization,
        record=args.result_dir is not None,
    )
    if args.num_gpu_blocks_override is not None:
        if args.num_gpu_blocks_override <= 0:
            parser.error("KV block count must be positive")
        command.append(f"--num-gpu-blocks-override={args.num_gpu_blocks_override}")
    if args.result_dir is not None:
        if not args.result_dir.is_absolute():
            parser.error("--result-dir must be absolute")
        _instrument(command, overrides, args.result_dir, rank)
    plan = dict(argv=command, env=overrides)
    if args.dry_run:
        sys.stdout.write(json.dumps(plan) + "\n")
        return
    if args.result_dir is not None:
        host = args.result_dir / f"host-{rank}"
        host.mkdir(parents=True, exist_ok=False)
        (host / "profile").mkdir()
        (host / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    env = server_env(overrides)
    if not multihost:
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
