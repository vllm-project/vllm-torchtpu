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
"""Check each host's GLM Loop command without importing vLLM or touching TPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.glm54_bench import multihost


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LEADER_ADDR", "leader.example")
    monkeypatch.setenv("HOST_RANK", "0")
    config = {
        "model_type": "glm_loop",
        "text_config": {"model_type": "glm_loop_text", "num_hidden_layers": 78},
        "quantization_config": {"quant_method": "fp8"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def _argv(model: Path, mode: str) -> list[str]:
    return [multihost.__file__, "--mode", mode, "--model", str(model)]


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_multihost_plan(model: Path, mode: str) -> None:
    prefill = mode == "prefill"
    hosts, pp, tp, dp, local = (2, 4, 1, 4, 2) if prefill else (4, 1, 2, 16, 4)
    for rank in range(hosts):
        plan = json.loads(
            subprocess.check_output(
                [sys.executable, *_argv(model, mode), "--dry-run"],
                env={"LEADER_ADDR": "leader.example", "HOST_RANK": str(rank)},
                cwd=model,
            )
        )
        argv, env = plan["argv"], plan["env"]
        assert argv[3:5] == ["serve", str(model.resolve())]
        flags = [a.partition("=")[0] for a in argv if a.startswith("--")]
        assert len(flags) == len(set(flags))
        assert "--additional-config" not in flags
        assert {
            "--served-model-name=glm54",
            "--language-model-only",
            "--skip-tokenizer-init",
            "--load-format=auto",
            "--gpu-memory-utilization=0.9",
            "--kv-cache-dtype=fp8",
            "--prefix-cache-retention-interval=2048",
            "--enable-expert-parallel",
            "--enable-ep-weight-filter",
            "--safetensors-load-strategy=prefetch",
            "--max-model-len=1048576",
            "--max-num-batched-tokens=1024",
            "--max-num-seqs=8",
            f"--pipeline-parallel-size={pp}",
            f"--tensor-parallel-size={tp}",
            f"--decode-context-parallel-size={tp}",
            f"--data-parallel-size={dp}",
            f"--data-parallel-size-local={local}",
            "--data-parallel-address=leader.example",
            "--data-parallel-rpc-port=29500",
        }.issubset(argv)
        assert env["TPU_MULTIHOST_BACKEND"] == "mp"
        assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200"
        assert not {"TPU_NAME", "TPU_WORKER_ID", "TPU_ACCELERATOR_TYPE"}.intersection(
            env
        )
        if rank:
            assert "--headless" in argv
            assert f"--data-parallel-start-rank={rank * local}" in argv
            assert not {"--host", "--port", "--api-server-count"}.intersection(flags)
        else:
            assert {"--host=0.0.0.0", "--port=8000", "--api-server-count=1"}.issubset(
                argv
            )
            assert not {"--headless", "--data-parallel-start-rank"}.intersection(flags)
        buckets = json.loads(argv[argv.index("--compilation-config") + 1])
        if prefill:
            assert buckets["compile_sizes"] == [16, 1024]
            assert "--enable-chunked-prefill" in argv
            assert "--no-async-scheduling" in argv
            assert "--speculative-config" not in flags
            assert env["VLLM_PP_LAYER_PARTITION"] == "26,28,28,24"
            assert env["TPU_PP_HANDOFF_DEPTH"] == "2"
            assert env["TPU_PARALLEL_PRECOMPILE"] == "0"
            assert env["TPU_PRECOMPILE_PEER_REPLAY"] == "0"
            assert env["USE_MOE_FUSED_EP_KERNEL"] == "0"
            assert env["VLLM_TPU_DEVICE_ORDER"] == "0,2,4,6,1,3,5,7"
            assert "MOE_FUSED_EP_KERNEL_MIN_TOKENS" not in env
            assert env["TPU_GLM52_SGL_MOE_DECODE"] == "0"
            assert "TPU_PRECOMPILE_BIGGEST_FIRST" not in env
            assert "TPU_PRECOMPILE_PEER_WAIT_S" not in env
        else:
            assert env["USE_MOE_FUSED_EP_KERNEL"] == "1"
            assert env["MOE_FUSED_EP_KERNEL_MIN_TOKENS"] == "0"
            assert env["TPU_GLM52_SGL_MOE_DECODE"] == "1"
            for key in (
                "TPU_PRECOMPILE_BIGGEST_FIRST",
                "TPU_PARALLEL_PRECOMPILE",
                "TPU_PRECOMPILE_PEER_REPLAY",
                "TPU_GREEDY_TOP_TOKENS",
                "TPU_DP_VOCAB_PARALLEL",
                "TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY",
                "VLLM_TPU_FUSED_DRAFT_LOOP",
                "TPU_MOE_SKIP_PADDED_TOKENS",
            ):
                assert env[key] == "1"
            assert env["TPU_PRECOMPILE_PEER_WAIT_S"] == "3300"
            assert buckets["compile_sizes"] == [16, 32, 48, 1024]
            assert "--async-scheduling" in argv
            assert "--cp-kv-cache-interleave-size=4" in argv
            assert "VLLM_PP_LAYER_PARTITION" not in env
            assert json.loads(argv[argv.index("--speculative-config") + 1]) == {
                "method": "mtp",
                "num_speculative_tokens": 5,
            }


def test_dummy_text_model_exec(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = json.loads((model / "config.json").read_text())
    text = cfg["text_config"] | {"quantization_config": cfg["quantization_config"]}
    (model / "config.json").write_text(json.dumps(text))
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4,8,2")
    monkeypatch.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
    monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "0")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_MIN_TOKENS", "1024")
    monkeypatch.setenv("TPU_GLM52_SGL_MOE_DECODE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_BIGGEST_FIRST", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_WAIT_S", "120")
    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", "9000")
    args = _argv(model, "decode") + [
        "--load-format=dummy",
        "--gpu-memory-utilization=0.75",
    ]
    with patch.object(sys, "argv", args), patch.object(os, "execve") as run:
        multihost.main()
    _, argv, env = run.call_args.args
    assert "--load-format=dummy" in argv and "--load-format=auto" not in argv
    assert not any(arg.startswith("--safetensors-load-strategy") for arg in argv)
    assert "--gpu-memory-utilization=0.75" in argv
    assert "VLLM_PP_LAYER_PARTITION" not in env
    assert env["USE_MOE_FUSED_EP_KERNEL"] == "0"
    assert env["MOE_FUSED_EP_KERNEL_MIN_TOKENS"] == "1024"
    assert env["TPU_GLM52_SGL_MOE_DECODE"] == "0"
    assert env["TPU_PRECOMPILE_BIGGEST_FIRST"] == "0"
    assert env["TPU_PRECOMPILE_PEER_WAIT_S"] == "120"
    assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "9000"
    root = Path(multihost.__file__).resolve().parents[2]
    assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(root / "src"), str(root)]


@pytest.mark.parametrize(
    ("key", "value"),
    [("HOST_RANK", "-1"), ("HOST_RANK", "2"), ("HOST_RANK", ""), ("LEADER_ADDR", "")],
)
def test_invalid_host(model, monkeypatch, capsys, key, value) -> None:
    monkeypatch.setenv(key, value)
    args = _argv(model, "prefill") + ["--dry-run"]
    with patch.object(sys, "argv", args), pytest.raises(SystemExit) as exc:
        multihost.main()
    assert exc.value.code == 2
    assert key in capsys.readouterr().err


@pytest.mark.parametrize(
    ("section", "key", "value", "error"),
    [
        ("text_config", "num_hidden_layers", 12, "78-layer"),
        ("text_config", "num_nextn_predict_layers", 0, "MTP"),
        ("quantization_config", "quant_method", "int8", "FP8"),
    ],
)
def test_invalid_checkpoint(model, section, key, value, error) -> None:
    path = model / "config.json"
    config = json.loads(path.read_text())
    config[section][key] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=error):
        multihost._check_model(model, "decode")


def test_prefill_isolates_decode_settings(model, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_DEVICE_ORDER", "")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "adaptive")
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    keys = (
        "USE_MOE_FUSED_EP_KERNEL",
        "TPU_MOE_SKIP_PADDED_TOKENS",
        "TPU_PARALLEL_PRECOMPILE",
        "TPU_DP_VOCAB_PARALLEL",
        "VLLM_SERVER_DEV_MODE",
    )
    for key in keys:
        monkeypatch.setenv(key, "1")
    with (
        patch.object(sys, "argv", _argv(model, "prefill")),
        patch.object(os, "execve") as run,
    ):
        multihost.main()
    env = run.call_args.args[2]
    assert all(env[key] == "0" for key in keys)
    assert "MOE_FUSED_EP_KERNEL_IMPL" not in env
    assert env["VLLM_TPU_DEVICE_ORDER"] == ""


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_instrumented_launch(model, mode, monkeypatch, capsys):
    monkeypatch.setenv("TPU_GREEDY_TOP_TOKENS", "0")
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-log")
    results = model / "results"
    args = _argv(model, mode) + ["--result-dir", str(results)]
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run"])
    multihost.main()
    plan = json.loads(capsys.readouterr().out)
    assert not results.exists()
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(os, "execve") as invoke:
        multihost.main()
    _, argv, env = invoke.call_args.args
    assert plan == json.loads((results / "host-0/launch.json").read_text())
    assert plan["argv"] == argv
    assert plan["env"].items() <= env.items()
    assert plan["env"]["TPU_GREEDY_TOP_TOKENS"] == "0"
    assert "UNRELATED_SECRET" not in plan["env"]
    assert "--host=127.0.0.1" in argv
    assert "--data-parallel-address=leader.example" in argv
    assert env["VLLM_SERVER_DEV_MODE"] == "1"
    assert (
        "--worker-extension-cls=scripts.glm54_bench.profile_worker.ProfileWorker"
        in argv
    )
    config = json.loads(argv[argv.index("--profiler-config") + 1])
    assert Path(config["torch_profiler_dir"]) == results / "host-0/profile"
    schedulers = [flag for flag in argv if flag.startswith("--scheduler-cls")]
    assert schedulers == (
        ["--scheduler-cls=scripts.glm54_bench.verify_scheduler.RecordingScheduler"]
        if mode == "decode"
        else []
    )
    with pytest.raises(FileExistsError):
        multihost.main()
