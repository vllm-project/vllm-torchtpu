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
"""CPU coverage of the GLM-5.4 single-host serving recipe."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.glm54_bench import prepare, serve


@pytest.fixture
def dummy_model(tmp_path: Path) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(prepare.build_config()))
    return tmp_path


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
    return [serve.__file__, "--mode", mode, "--model", str(model)]


@pytest.mark.parametrize(
    "mode,hosts,pp,tp,local",
    [
        ("pp4", 1, 4, 1, 2),
        ("mtp5", 1, 1, 2, 4),
        ("prefill", 2, 4, 1, 2),
        ("decode", 4, 1, 2, 4),
    ],
)
def test_dry_run(
    model: Path, mode: str, hosts: int, pp: int, tp: int, local: int
) -> None:
    full = hosts > 1
    if not full:
        (model / "config.json").write_text(json.dumps(prepare.build_config()))
    for rank in range(hosts):
        plan = json.loads(
            subprocess.check_output(
                [sys.executable, *_argv(model, mode), "--dry-run"],
                env={"LEADER_ADDR": "leader.example", "HOST_RANK": str(rank)},
                cwd=model,
            )
        )
        argv, env = plan["argv"], plan["env"]
        assert argv[1:5] == [
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            str(model.resolve()),
        ]
        flags = [a.partition("=")[0] for a in argv if a.startswith("--")]
        assert len(flags) == len(set(flags))
        assert "--enforce-eager" not in argv
        assert ("--additional-config" in flags) == (mode == "mtp5")
        if mode == "mtp5":
            assert json.loads(argv[argv.index("--additional-config") + 1]) == {
                "helper_compile_cache": True
            }
        assert {
            "--served-model-name=glm54",
            "--skip-tokenizer-init",
            "--load-format=auto" if full else "--load-format=dummy",
            "--gpu-memory-utilization=0.9",
            "--kv-cache-dtype=fp8",
            "--prefix-cache-retention-interval=2048",
            "--enable-expert-parallel",
            "--max-model-len=1048576",
            "--max-num-batched-tokens=1024",
            "--max-num-seqs=8",
            f"--pipeline-parallel-size={pp}",
            f"--tensor-parallel-size={tp}",
            f"--decode-context-parallel-size={tp}",
            f"--data-parallel-size={hosts * local}",
            f"--data-parallel-size-local={local}",
        }.issubset(argv)
        assert env["TPU_MULTIHOST_BACKEND"] == "mp"
        assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200"
        for key in ("TPU_NAME", "TPU_WORKER_ID", "TPU_ACCELERATOR_TYPE"):
            assert (key in env) == (not full)
        for option in (
            "--language-model-only",
            "--enable-ep-weight-filter",
            "--safetensors-load-strategy=prefetch",
            "--data-parallel-address=leader.example",
            "--data-parallel-rpc-port=29500",
        ):
            assert (option in argv) == full
        if rank:
            assert "--headless" in argv
            assert f"--data-parallel-start-rank={rank * local}" in argv
            assert not {"--host", "--port", "--api-server-count"}.intersection(flags)
        else:
            bind = "0.0.0.0" if full else "127.0.0.1"
            assert {f"--host={bind}", "--port=8000", "--api-server-count=1"}.issubset(
                argv
            )
            assert not {"--headless", "--data-parallel-start-rank"}.intersection(flags)
        buckets = json.loads(argv[argv.index("--compilation-config") + 1])
        if pp == 4:
            assert buckets["compile_sizes"] == [16, 1024]
            assert "--enable-chunked-prefill" in argv
            assert "--no-async-scheduling" in argv
            assert "--speculative-config" not in flags
            assert env["VLLM_PP_LAYER_PARTITION"] == (
                "26,28,28,24" if full else "4,4,8,2"
            )
            assert (
                env["TPU_PP_LONE_PROMPT_CHUNKS"]
                == env["TPU_PP_EQUAL_COST_CHUNKS"]
                == "0"
            )
            assert env["TPU_PP_HANDOFF_DEPTH"] == "2"
            assert env["TPU_PARALLEL_PRECOMPILE"] == "0"
            assert env["TPU_PRECOMPILE_PEER_REPLAY"] == "0"
            assert env["USE_MOE_FUSED_EP_KERNEL"] == "0"
            assert env.get("VLLM_TPU_DEVICE_ORDER") == (
                "0,2,4,6,1,3,5,7" if full else None
            )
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
            assert env["TPU_PRECOMPILE_PEER_WAIT_S"] == ("3300" if full else "1800")
            assert (
                "--scheduler-cls=scripts.glm54_bench.verify_scheduler.VerifyScheduler"
                in argv
            )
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
        serve.main()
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
    root = Path(serve.__file__).resolve().parents[2]
    assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(root / "src"), str(root)]


@pytest.mark.parametrize(
    ("key", "value"),
    [("HOST_RANK", "-1"), ("HOST_RANK", "2"), ("HOST_RANK", ""), ("LEADER_ADDR", "")],
)
def test_invalid_host(model, monkeypatch, capsys, key, value) -> None:
    monkeypatch.setenv(key, value)
    args = _argv(model, "prefill") + ["--dry-run"]
    with patch.object(sys, "argv", args), pytest.raises(SystemExit) as exc:
        serve.main()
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
        serve._check_model(model, "decode")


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
        serve.main()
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
    serve.main()
    plan = json.loads(capsys.readouterr().out)
    assert not results.exists()
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(os, "execve") as invoke:
        serve.main()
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
        serve.main()


def test_single_host_metadata_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    monkeypatch.setenv("TPU_NAME", "test-host")
    assert serve.launch_env(None)["TPU_SKIP_MDS_QUERY"] == "1"
    assert serve.launch_env(None)["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200"
    assert serve.launch_env(None)["TPU_NAME"] == "test-host"
    assert "USE_MOE_FUSED_EP_KERNEL" not in serve.launch_env(None)
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", "0")
    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", "9000")
    assert serve.launch_env(None)["TPU_SKIP_MDS_QUERY"] == "0"
    assert serve.launch_env(None)["VLLM_ENGINE_READY_TIMEOUT_S"] == "9000"
    monkeypatch.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
    monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "0")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_MIN_TOKENS", "1024")
    monkeypatch.setenv("TPU_GLM52_SGL_MOE_DECODE", "0")
    mtp_env = serve.launch_env("mtp5")
    assert mtp_env["USE_MOE_FUSED_EP_KERNEL"] == "0"
    assert mtp_env["MOE_FUSED_EP_KERNEL_MIN_TOKENS"] == "1024"
    assert mtp_env["TPU_GLM52_SGL_MOE_DECODE"] == "0"


def test_full_verify_report(capsys) -> None:
    pytest.importorskip("vllm")
    from scripts.glm54_bench.verify_scheduler import AsyncScheduler, VerifyScheduler

    scheduler = object.__new__(VerifyScheduler)
    batch = SimpleNamespace(
        num_scheduled_tokens={str(i): 6 for i in range(8)},
        scheduled_spec_decode_tokens={str(i): [1] * 5 for i in range(8)},
    )
    rows = [SimpleNamespace(request_id=str(i), new_token_ids=[i]) for i in range(8)]
    returned = {0: SimpleNamespace(outputs=rows)}
    with patch.object(AsyncScheduler, "update_from_output", return_value=returned):
        batch.scheduled_spec_decode_tokens["0"].pop()
        scheduler.update_from_output(batch, None)
        assert not capsys.readouterr().out
        batch.scheduled_spec_decode_tokens["0"].append(1)
        assert scheduler.update_from_output(batch, None) is returned
        log = capsys.readouterr().out
        assert "verify rows=48" in log
        assert "full_steps=1 returned=[1, 1, 1, 1, 1, 1, 1, 1]" in log


@pytest.mark.parametrize(
    "key,value",
    [
        ("VLLM_DISABLE_COMPILE_CACHE", "1"),
        ("VLLM_USE_MEGA_AOT_ARTIFACT", "1"),
        ("TPU_PARALLEL_PRECOMPILE", "0"),
    ],
)
def test_peer_replay_needs_cache_and_parallel_compile(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    assert serve.launch_env("mtp5")["TPU_PRECOMPILE_PEER_REPLAY"] == "0"


def test_disable_sharded_head(monkeypatch):
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "off")
    env = serve.launch_env("mtp5")
    assert env["TPU_GREEDY_TOP_TOKENS"] == "0"
    assert env["TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY"] == "0"


@pytest.mark.parametrize(
    "flag,valid,invalid",
    [
        ("--gpu-memory-utilization", "0.75", "nan"),
        ("--num-gpu-blocks-override", "16184", "0"),
    ],
)
def test_memory_budget(dummy_model, monkeypatch, capsys, flag, valid, invalid):
    args = _argv(dummy_model, "mtp5") + ["--dry-run", flag, valid]
    monkeypatch.setattr(sys, "argv", args)
    serve.main()
    argv = json.loads(capsys.readouterr().out)["argv"]
    assert [x for x in argv if x.startswith(flag)] == [f"{flag}={valid}"]
    args[-1] = invalid
    with pytest.raises(SystemExit):
        serve.main()


@pytest.mark.parametrize("case", ["missing", "pp2", "wrong-model"])
def test_refuses_invalid_launch(
    dummy_model: Path,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = dummy_model
    if case == "missing":
        model = model / "missing"
    if case == "wrong-model":
        (model / "config.json").write_text("{}")
    mode = "pp2" if case == "pp2" else "pp4"
    monkeypatch.setattr(sys, "argv", [*_argv(model, mode), "--dry-run"])
    with pytest.raises(SystemExit) as error:
        serve.main()
    assert error.value.code == 2


def test_failed_child_preflight_stops_launch(
    dummy_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", _argv(dummy_model, "pp4"))
    with (
        patch.object(serve.os, "execve") as launch,
        patch.object(
            subprocess, "run", side_effect=subprocess.CalledProcessError(1, [])
        ) as probe,
        pytest.raises(subprocess.CalledProcessError),
    ):
        serve.main()
    assert probe.call_args.args[0][-3:] == ["--mode", "pp4", "--preflight"]
    assert probe.call_args.kwargs["check"]
    launch.assert_not_called()


@pytest.mark.parametrize(
    ("kinds", "processes"), [(["TPU7x"] * 4, 1), (["cpu"] * 8, 1), (["TPU7x"] * 8, 2)]
)
def test_wrong_devices(kinds: list[str], processes: int) -> None:
    with pytest.raises(SystemExit, match="8 v7x devices"):
        serve._check_devices(kinds, processes)
