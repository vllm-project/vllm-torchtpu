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
"""Launch full GLM Loop FP8 on two prefill hosts or four decode hosts.

Run once on each host with the same LEADER_ADDR and a zero-based HOST_RANK.
The leader serves token-ID requests on port 8000. DP uses port 29500.
"""

import argparse
import json
import os
import sys
from pathlib import Path

if __package__:
    from . import serve
else:
    import serve


def _check_model(model: Path, mode: str) -> None:
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    if (
        config.get("model_type") not in ("glm_loop", "glm_loop_text")
        or text.get("num_hidden_layers") != 78
        or text.get("loop_prelude_layers", 26) != 26
        or text.get("loop_layers", 28) != 28
        or text.get("loop_cycles", 2) != 2
        or text.get("loop_coda_layers", 24) != 24
        or quant.get("quant_method") != "fp8"
    ):
        raise ValueError("Expected a full 78-layer GLM Loop FP8 checkpoint")
    if mode == "decode" and text.get("num_nextn_predict_layers", 1) < 1:
        raise ValueError("Decode needs an MTP layer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prefill", "decode"), required=True)
    parser.add_argument("--model", type=Path, required=True, metavar="DIR")
    parser.add_argument(
        "--load-format", choices=("auto", "safetensors", "dummy"), default="auto"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--result-dir",
        type=Path,
        help="Enable benchmark instrumentation and dev RPC on an isolated network",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    prefill = args.mode == "prefill"
    hosts, local_dp = (2, 2) if prefill else (4, 4)
    leader = os.environ.get("LEADER_ADDR", "").strip()
    if not leader:
        parser.error("Set LEADER_ADDR to host 0's address")
    try:
        rank = int(os.environ.get("HOST_RANK", ""))
    except ValueError:
        parser.error("Set HOST_RANK to a zero-based host index")
    if not 0 <= rank < hosts:
        parser.error(f"HOST_RANK must be in [0, {hosts - 1}] for {args.mode}")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Memory utilization must be in (0, 1]")
    model = args.model.resolve()
    try:
        _check_model(model, args.mode)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    mode = "pp4" if prefill else "mtp5"
    command = serve.serve_args(
        model,
        mode,
        hosts=hosts,
        load_format=args.load_format,
        gpu_memory_utilization=args.gpu_memory_utilization,
        record=args.result_dir is not None,
    )
    command.extend(
        [
            "--language-model-only",
            "--enable-ep-weight-filter",
            f"--data-parallel-address={leader}",
            "--data-parallel-rpc-port=29500",
        ]
    )
    # With the EP weight filter, prefetch only the local tensor ranges into
    # the host page cache. Avoid demand paging remote checkpoints per tensor.
    if args.load_format != "dummy":
        command.append("--safetensors-load-strategy=prefetch")
    if rank == 0:
        # The profiling RPC must only be reachable from the local client.
        bind = "127.0.0.1" if args.result_dir is not None else "0.0.0.0"
        command.extend([f"--host={bind}", "--port=8000", "--api-server-count=1"])
    else:
        command.extend(["--headless", f"--data-parallel-start-rank={rank * local_dp}"])

    overrides = serve.launch_env(mode, multihost=True)
    if args.result_dir is not None:
        if not args.result_dir.is_absolute():
            parser.error("--result-dir must be absolute")
        overrides.update(
            RESULT_DIR=str(args.result_dir),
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
            torch_profiler_dir=str(args.result_dir / f"host-{rank}" / "profile"),
        )
        command.extend(
            [
                "--worker-extension-cls=scripts.glm54_bench.profile_worker.ProfileWorker",
                "--profiler-config",
                json.dumps(profiler),
            ]
        )
    plan = dict(argv=command, env=overrides)
    if args.dry_run:
        sys.stdout.write(json.dumps(plan) + "\n")
        return
    if args.result_dir is not None:
        host = args.result_dir / f"host-{rank}"
        host.mkdir(parents=True, exist_ok=False)
        (host / "profile").mkdir()
        (host / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    os.execve(sys.executable, command, serve.server_env(overrides))


if __name__ == "__main__":
    main()
