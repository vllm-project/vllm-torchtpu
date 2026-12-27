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
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.glm54_bench import prepare, serve


@pytest.fixture
def model(tmp_path: Path) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(prepare.build_config()))
    return tmp_path


def test_single_host_metadata_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPU_SKIP_MDS_QUERY", raising=False)
    monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    monkeypatch.setenv("TPU_NAME", "test-host")
    assert serve._launch_env()["TPU_SKIP_MDS_QUERY"] == "1"
    assert serve._launch_env()["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200"
    assert serve._launch_env()["TPU_NAME"] == "test-host"
    assert "USE_MOE_FUSED_EP_KERNEL" not in serve._launch_env()
    monkeypatch.setenv("TPU_SKIP_MDS_QUERY", "0")
    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", "9000")
    assert serve._launch_env()["TPU_SKIP_MDS_QUERY"] == "0"
    assert serve._launch_env()["VLLM_ENGINE_READY_TIMEOUT_S"] == "9000"
    monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "0")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_MIN_TOKENS", "1024")
    monkeypatch.setenv("TPU_GLM52_SGL_MOE_DECODE", "0")
    mtp_env = serve._launch_env("mtp5")
    assert mtp_env["USE_MOE_FUSED_EP_KERNEL"] == "0"
    assert mtp_env["MOE_FUSED_EP_KERNEL_MIN_TOKENS"] == "1024"
    assert mtp_env["TPU_GLM52_SGL_MOE_DECODE"] == "0"


@pytest.mark.parametrize(
    ("mode", "tp", "dp", "dcp"),
    [
        ("pp1", 1, 8, 1),
        ("pp4", 1, 2, 1),
        ("dcp1", 2, 4, 1),
        ("dcp2", 2, 4, 2),
        ("mtp5", 2, 4, 2),
    ],
)
def test_dry_run(
    model: Path,
    mode: str,
    tp: int,
    dp: int,
    dcp: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "USE_MOE_FUSED_EP_KERNEL",
        "MOE_FUSED_EP_KERNEL_MIN_TOKENS",
        "TPU_GLM52_SGL_MOE_DECODE",
        "VLLM_ENGINE_READY_TIMEOUT_S",
    ):
        monkeypatch.delenv(var, raising=False)
    result = subprocess.check_output(
        [
            sys.executable,
            serve.__file__,
            "--model",
            str(model),
            "--mode",
            mode,
            "--dry-run",
        ],
        text=True,
    )
    command = json.loads(result)
    argv = command["argv"]
    assert "--additional-config" not in argv
    assert argv[1:5] == [
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model.resolve()),
    ]
    assert {
        "--served-model-name=glm54",
        "--host=127.0.0.1",
        "--load-format=dummy",
        "--skip-tokenizer-init",
        "--kv-cache-dtype=fp8",
        "--prefix-cache-retention-interval=2048",
        "--enable-expert-parallel",
        f"--pipeline-parallel-size={4 if mode == 'pp4' else 1}",
        f"--tensor-parallel-size={tp}",
        f"--data-parallel-size={dp}",
        f"--data-parallel-size-local={dp}",
        f"--decode-context-parallel-size={dcp}",
    }.issubset(argv)
    assert "--enforce-eager" not in argv
    assert ("--no-async-scheduling" in argv) == (mode == "pp4")
    if mode == "pp4":
        assert "--enable-chunked-prefill" in argv
        assert "--max-num-batched-tokens=1024" in argv
        env = command["env"]
        assert env["VLLM_PP_LAYER_PARTITION"] == "4,4,8,2"
        assert env["TPU_PP_HANDOFF_DEPTH"] == "2"
        assert (
            env["TPU_PP_LONE_PROMPT_CHUNKS"] == env["TPU_PP_EQUAL_COST_CHUNKS"] == "0"
        )
        assert (
            env["TPU_PRECOMPILE_PEER_REPLAY"] == env["TPU_PARALLEL_PRECOMPILE"] == "0"
        )
        assert "USE_MOE_FUSED_EP_KERNEL" not in env
        assert "MOE_FUSED_EP_KERNEL_MIN_TOKENS" not in env
        assert "TPU_GLM52_SGL_MOE_DECODE" not in env
    else:
        env = command["env"]
        assert "VLLM_PP_LAYER_PARTITION" not in env
        assert env["USE_MOE_FUSED_EP_KERNEL"] == "1"
        assert env["MOE_FUSED_EP_KERNEL_MIN_TOKENS"] == "0"
        assert env["TPU_GLM52_SGL_MOE_DECODE"] == "1"
    assert command["env"]["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200"
    assert ("--cp-kv-cache-interleave-size=4" in argv) == (dcp == 2)
    buckets = json.loads(argv[argv.index("--compilation-config") + 1])["compile_sizes"]
    assert buckets[-1] == 1024
    if mode == "mtp5":
        assert "--async-scheduling" in argv
        assert (
            "--scheduler-cls=scripts.glm54_bench.verify_scheduler.VerifyScheduler"
            in argv
        )
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec == {"method": "mtp", "num_speculative_tokens": 5}
        assert 48 in buckets
    else:
        assert "--speculative-config" not in argv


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


def test_eager_debug_omits_compile_buckets(model: Path) -> None:
    argv = serve._serve_args(model, "pp4", enforce_eager=True)
    assert "--enforce-eager" in argv
    assert "--compilation-config" not in argv


def test_full_kv_reference_retains_window_semantics(model: Path) -> None:
    result = subprocess.check_output(
        [
            sys.executable,
            serve.__file__,
            "--model",
            str(model),
            "--mode",
            "pp1",
            "--retain-full-kv",
            "--dry-run",
        ],
        text=True,
    )
    argv = json.loads(result)["argv"]
    assert json.loads(argv[argv.index("--additional-config") + 1]) == {
        "loop_kv_cache_swa": False
    }
    assert not any(arg.startswith("--prefix-cache-retention-interval") for arg in argv)
    assert json.loads((model / "config.json").read_text())["loop_swa_window"] == 128


def test_pp4_depth(model: Path, monkeypatch, capsys) -> None:
    args = [
        "serve.py",
        "--model",
        str(model),
        "--dry-run",
        "--pp-handoff-depth",
        "1",
        "--mode",
        "pp4",
    ]
    monkeypatch.setattr(sys, "argv", args)
    serve.main()
    assert json.loads(capsys.readouterr().out)["env"]["TPU_PP_HANDOFF_DEPTH"] == "1"
    args[-1] = "pp1"
    with pytest.raises(SystemExit):
        serve.main()


def test_mtp5_memory_budget(model: Path, monkeypatch, capsys) -> None:
    args = [
        "serve.py",
        "--model",
        str(model),
        "--mode",
        "mtp5",
        "--dry-run",
        "--gpu-memory-utilization",
        "0.75",
    ]
    monkeypatch.setattr(sys, "argv", args)
    serve.main()
    argv = json.loads(capsys.readouterr().out)["argv"]
    assert [x for x in argv if x.startswith("--gpu-memory-utilization")] == [
        "--gpu-memory-utilization=0.75"
    ]
    args[-1] = "nan"
    with pytest.raises(SystemExit):
        serve.main()


def test_repeat_with_pinned_kv(model: Path, monkeypatch, capsys) -> None:
    args = [
        "serve.py",
        "--model",
        str(model),
        "--mode",
        "dcp2",
        "--dry-run",
        "--num-gpu-blocks-override",
        "16184",
    ]
    monkeypatch.setattr(sys, "argv", args)
    serve.main()
    argv = json.loads(capsys.readouterr().out)["argv"]
    assert "--num-gpu-blocks-override=16184" in argv
    args[-1] = "0"
    with pytest.raises(SystemExit):
        serve.main()


@pytest.mark.parametrize("case", ["missing", "pp2", "wrong-model"])
def test_refuses_invalid_launch(
    model: Path,
    case: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if case == "missing":
        model = model / "missing"
    if case == "wrong-model":
        (model / "config.json").write_text("{}")
    mode = "pp2" if case == "pp2" else "pp1"
    monkeypatch.setattr(
        sys, "argv", ["serve.py", "--mode", mode, "--model", str(model), "--dry-run"]
    )
    with pytest.raises(SystemExit) as error:
        serve.main()
    assert error.value.code == 2


def test_failed_child_preflight_stops_launch(
    model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["serve.py", "--mode", "pp4", "--model", str(model)]
    )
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
