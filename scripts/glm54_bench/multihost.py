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
    base = serve._serve_args(
        model, mode, gpu_memory_utilization=args.gpu_memory_utilization
    )
    # Reuse the single-host compute settings, including the exact MTP buckets.
    # Each DP replica stays on one host. Only the leader runs an API process.
    replaced = {
        "--host",
        "--port",
        "--api-server-count",
        "--load-format",
        "--data-parallel-size",
        "--data-parallel-size-local",
    }
    command = [arg for arg in base if arg.partition("=")[0] not in replaced]
    command.extend(
        [
            "--language-model-only",
            "--enable-ep-weight-filter",
            f"--load-format={args.load_format}",
            f"--data-parallel-size={hosts * local_dp}",
            f"--data-parallel-size-local={local_dp}",
            f"--data-parallel-address={leader}",
            "--data-parallel-rpc-port=29500",
        ]
    )
    if rank == 0:
        command.extend(["--host=0.0.0.0", "--port=8000", "--api-server-count=1"])
    else:
        command.extend(["--headless", f"--data-parallel-start-rank={rank * local_dp}"])

    overrides = {
        "TPU_MULTIHOST_BACKEND": "mp",
        "TPU_SKIP_MDS_QUERY": "1",
        "TPU_GLM_DENSE_INDEXER_V2": "1",
    }
    if prefill:
        overrides.update(
            VLLM_PP_LAYER_PARTITION="26,28,28,24",
            TPU_PP_HANDOFF_DEPTH="2",
            TPU_PP_LONE_PROMPT_CHUNKS="0",
            TPU_PP_EQUAL_COST_CHUNKS="0",
            TPU_PARALLEL_PRECOMPILE="0",
            TPU_PRECOMPILE_PEER_REPLAY="0",
            TPU_PRECOMPILE_TRACE_FIRST="0",
        )
    if args.dry_run:
        sys.stdout.write(json.dumps({"argv": command, "env": overrides}) + "\n")
        return

    env = os.environ | overrides
    if not prefill:
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "src"), str(root), env.get("PYTHONPATH")])
    )
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()
