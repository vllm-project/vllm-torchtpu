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
"""The default serving mode of run_benchmarks.sh must not see spec_bench knobs."""

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "scripts" / "vllm" / "benchmarking"


def _run(config: str, extra_env: dict[str, str], *args: str):
    env = {**os.environ, **extra_env}
    return subprocess.run(
        ["bash", "run_benchmarks.sh", "--config", config, "--dry-run", *args],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _dry_run(config: str, extra_env: dict[str, str]) -> str:
    result = _run(config, extra_env)
    return result.stdout + result.stderr


def test_serving_mode_ignores_served_model_name_env(tmp_path: Path):
    """An exported SERVED_MODEL_NAME must not rename the model in serving mode.

    The serving client sends `--model $MODEL` only, so renaming the server
    would make every request fail.
    """
    results_dir = tmp_path / "results"
    output = _dry_run(
        "qwen3-0.6b-tp1",
        {"SERVED_MODEL_NAME": "renamed-model", "RESULTS_DIR": str(results_dir)},
    )

    assert "vllm serve" in output
    assert "--served-model-name renamed-model" not in output
    config = json.loads((results_dir / "config.json").read_text())
    assert "spec_method" not in config


def test_spec_bench_mode_uses_served_model_name_env(tmp_path: Path):
    output = _dry_run(
        "qwen3-0.6b-ngram",
        {
            "SERVED_MODEL_NAME": "renamed-model",
            "RESULTS_DIR": str(tmp_path / "results"),
        },
    )

    assert "--served-model-name renamed-model" in output


def test_spec_bench_mode_writes_valid_config_json(tmp_path: Path):
    """spec_bench configs set no RANDOM_RANGE_RATIO / EVAL_TOLERANCE; config.json
    must still be valid JSON (the upload scripts parse it) and record the sweep."""
    results_dir = tmp_path / "results"
    result = _run(
        "qwen3-0.6b-ngram",
        {"RESULTS_DIR": str(results_dir)},
    )
    assert result.returncode == 0, result.stdout + result.stderr

    config = json.loads((results_dir / "config.json").read_text())

    assert config["random_range_ratio"] is None
    assert config["eval_tolerance"] is None
    assert config["benchmark_mode"] == "spec_bench"
    assert config["spec_method"] == "ngram"
    assert config["spec_draft_model"] is None
    assert config["spec_draft_tp"] is None
    assert config["spec_k_list"] == "0 1 2 4"
    assert config["spec_bs_list"] == "1"
    assert config["spec_bench_category"] == "summarization"
    assert config["spec_num_prompts"] == 20
    assert config["spec_warmup_prompts"] == 5
    assert config["spec_reps"] == 1


def test_spec_bench_mode_rejects_external_host():
    """--host skips the per-(BS, K) server restart, so every cell would hit the
    same server; spec_bench must refuse it."""
    result = _run("qwen3-0.6b-ngram", {}, "--host", "localhost")

    assert result.returncode != 0
    assert "--host" in result.stdout + result.stderr


@pytest.mark.parametrize("bad_mode", ["spec-bench", "perf", "eval", "unknown"])
def test_invalid_benchmark_mode_rejected(bad_mode: str, tmp_path: Path):
    """Any BENCHMARK_MODE other than serving or spec_bench must fail fast."""
    result = _run(
        "qwen3-0.6b-tp1",
        {"RESULTS_DIR": str(tmp_path / "results")},
        "--mode",
        bad_mode,
    )

    assert result.returncode != 0
    assert "BENCHMARK_MODE" in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("var_name", "bad_value"),
    [
        ("SPEC_K_LIST", "0 x 2"),
        ("SPEC_K_LIST", "-1"),
        ("SPEC_K_LIST", "   "),
        ("SPEC_BS_LIST", "1 four"),
        ("SPEC_BS_LIST", "0"),
        ("SPEC_BS_LIST", "   "),
        ("SPEC_REPS", "two"),
        ("SPEC_REPS", "0"),
        ("SPEC_NUM_PROMPTS", "many"),
        ("SPEC_NUM_PROMPTS", "0"),
        ("SPEC_WARMUP_PROMPTS", "five"),
        ("SPEC_WARMUP_PROMPTS", "-1"),
    ],
)
def test_spec_bench_validates_numeric_knobs(
    var_name: str, bad_value: str, tmp_path: Path
):
    """Non-integer or out-of-range SPEC_* numeric settings must fail fast."""
    env = {
        "RESULTS_DIR": str(tmp_path / "results"),
        "SPEC_METHOD": "ngram",
        var_name: bad_value,
    }
    result = _run("qwen3-0.6b-tp1", env, "--mode", "spec_bench")

    assert result.returncode != 0
    assert var_name in result.stdout + result.stderr


def test_spec_bench_client_passes_max_concurrency_and_tokenizer(tmp_path: Path):
    """run_spec_bench_client must cap concurrency to $bs and share tokenizer lookup."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    server_flag = tmp_path / "server_up"
    argv_log = tmp_path / "vllm_bench_argv.jsonl"
    dataset = tmp_path / "question.jsonl"
    dataset.write_text(
        '{"question_id": 1, "category": "summarization", "turns": ["hi"]}\n'
    )

    vllm_stub = bin_dir / "vllm"
    vllm_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys, time\n"
        "if sys.argv[1:2] == ['serve']:\n"
        f"    pathlib.Path({str(server_flag)!r}).write_text('up')\n"
        "    time.sleep(60)\n"
        "    sys.exit(0)\n"
        "if sys.argv[1:3] == ['bench', 'serve']:\n"
        "    args = sys.argv[3:]\n"
        f"    with open({str(argv_log)!r}, 'a') as f:\n"
        "        f.write(json.dumps(args) + '\\n')\n"
        "    out = args[args.index('--result-filename') + 1]\n"
        "    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)\n"
        "    pathlib.Path(out).write_text(json.dumps({\n"
        "        'duration': 1.0, 'completed': 1, 'output_throughput': 10.0\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    vllm_stub.chmod(0o755)

    curl_stub = bin_dir / "curl"
    curl_stub.write_text(f"#!/bin/bash\n[ -f {shlex.quote(str(server_flag))} ]\n")
    curl_stub.chmod(0o755)

    pkill_stub = bin_dir / "pkill"
    pkill_stub.write_text(
        f"#!/bin/bash\nrm -f {shlex.quote(str(server_flag))}\nexit 0\n"
    )
    pkill_stub.chmod(0o755)

    sleep_stub = bin_dir / "sleep"
    sleep_stub.write_text("#!/bin/bash\nexit 0\n")
    sleep_stub.chmod(0o755)

    results_dir = tmp_path / "results"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RESULTS_DIR": str(results_dir),
        "SPEC_METHOD": "ngram",
        "SPEC_K_LIST": "0",
        "SPEC_BS_LIST": "4",
        "SPEC_WARMUP_PROMPTS": "0",
        "SPEC_NUM_PROMPTS": "8",
        "SPEC_REPS": "1",
        "SPEC_BENCH_DATASET": str(dataset),
        "TOKENIZER": "/custom/tokenizer",
    }
    result = subprocess.run(
        [
            "bash",
            "run_benchmarks.sh",
            "--config",
            "qwen3-0.6b-tp1",
            "--mode",
            "spec_bench",
        ],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    calls = [json.loads(line) for line in argv_log.read_text().splitlines()]
    assert len(calls) == 1
    bench_args = calls[0]
    assert "--max-concurrency" in bench_args
    assert bench_args[bench_args.index("--max-concurrency") + 1] == "4"
    assert "--tokenizer" in bench_args
    assert bench_args[bench_args.index("--tokenizer") + 1] == "/custom/tokenizer"


def test_qwen35_spec_configs_avoid_ineffective_or_deprecated_flags():
    """Qwen3.5 spec configs use SPEC_METHOD=mtp and omit ineffective template flags."""
    mtp_cfg = (SCRIPT_DIR / "configs" / "qwen3.5-397b-fp8-mtp.sh").read_text()
    dflash_cfg = (SCRIPT_DIR / "configs" / "qwen3.5-35b-fp8-dflash.sh").read_text()

    assert 'SPEC_METHOD="mtp"' in mtp_cfg
    assert "qwen3_next_mtp" not in mtp_cfg
    assert "--default-chat-template-kwargs" not in mtp_cfg
    assert "--default-chat-template-kwargs" not in dflash_cfg


def _extra_serve_args_tokens(config: Path) -> list[str]:
    """EXTRA_SERVE_ARGS split the way run_benchmarks.sh expands $server_cmd."""
    script = (
        f"source {shlex.quote(str(config))} >/dev/null 2>&1; "
        'printf "%s\\n" $EXTRA_SERVE_ARGS'
    )
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    ).stdout
    return [t for t in out.split("\n") if t]


SPEC_CONFIGS = sorted(
    p
    for p in (SCRIPT_DIR / "configs").glob("*.sh")
    if 'BENCHMARK_MODE="spec_bench"' in p.read_text()
    or 'DATASET_NAME="spec_bench"' in p.read_text()
)


@pytest.mark.parametrize("config", SPEC_CONFIGS, ids=lambda p: p.stem)
def test_spec_bench_extra_serve_args_survive_word_splitting(config: Path):
    """No quote characters reach vllm serve, and every JSON value parses."""
    for token in _extra_serve_args_tokens(config):
        assert not token.startswith(("'", '"')) and not token.endswith(("'", '"')), (
            token
        )
        if token.startswith("{"):
            json.loads(token)
        elif "={" in token:
            json.loads(token.split("=", 1)[1])


def _install_serving_stubs(
    tmp_path: Path,
    *,
    curl_fails: bool = False,
    curl_download_payload: str | None = None,
):
    """Install minimal vllm/curl/pkill/sleep stubs in tmp_path/bin."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    server_flag = tmp_path / "server_up"
    serve_called = tmp_path / "serve_called"
    argv_log = tmp_path / "vllm_bench_argv.jsonl"

    vllm_stub = bin_dir / "vllm"
    vllm_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys, time\n"
        "if sys.argv[1:2] == ['serve']:\n"
        f"    pathlib.Path({str(serve_called)!r}).write_text('called')\n"
        f"    flag = pathlib.Path({str(server_flag)!r})\n"
        "    flag.write_text('up')\n"
        "    for _ in range(120):\n"
        "        if not flag.exists():\n"
        "            break\n"
        "        time.sleep(0.1)\n"
        "    sys.exit(0)\n"
        "if sys.argv[1:3] == ['bench', 'serve']:\n"
        "    args = sys.argv[3:]\n"
        f"    with open({str(argv_log)!r}, 'a') as f:\n"
        "        f.write(json.dumps(args) + '\\n')\n"
        "    out = args[args.index('--result-filename') + 1]\n"
        "    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)\n"
        "    pathlib.Path(out).write_text(json.dumps({\n"
        "        'duration': 1.0, 'completed': 1, 'output_throughput': 10.0\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    vllm_stub.chmod(0o755)

    curl_stub = bin_dir / "curl"
    if curl_fails:
        curl_stub.write_text("#!/bin/bash\nexit 1\n")
    elif curl_download_payload is not None:
        curl_stub.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "if '-o' in sys.argv and any(\n"
            "    a.endswith('question.jsonl') for a in sys.argv\n"
            "):\n"
            "    target = sys.argv[sys.argv.index('-o') + 1]\n"
            "    if target != '/dev/null':\n"
            f"        pathlib.Path(target).write_text({curl_download_payload!r})\n"
            "        sys.exit(0)\n"
            f"sys.exit(0 if pathlib.Path({str(server_flag)!r}).exists() else 1)\n"
        )
    else:
        curl_stub.write_text(f"#!/bin/bash\n[ -f {shlex.quote(str(server_flag))} ]\n")
    curl_stub.chmod(0o755)

    pkill_stub = bin_dir / "pkill"
    pkill_stub.write_text(
        f"#!/bin/bash\nrm -f {shlex.quote(str(server_flag))}\nexit 0\n"
    )
    pkill_stub.chmod(0o755)

    sleep_stub = bin_dir / "sleep"
    sleep_stub.write_text("#!/bin/bash\nexit 0\n")
    sleep_stub.chmod(0o755)

    return bin_dir, serve_called, argv_log


def test_serving_mode_spec_bench_fails_before_server_when_download_fails(
    tmp_path: Path,
):
    """A missing spec_bench dataset whose download fails must exit before vllm serve."""
    bin_dir, serve_called, _ = _install_serving_stubs(tmp_path, curl_fails=True)
    missing = tmp_path / "missing.jsonl"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RESULTS_DIR": str(tmp_path / "results"),
        "DATASET_NAME": "spec_bench",
        "DATASET_PATH": str(missing),
    }
    result = subprocess.run(
        ["bash", "run_benchmarks.sh", "--config", "qwen3-0.6b-tp1"],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "ERROR: Spec-Bench dataset not found" in combined
    assert str(missing) in combined
    assert not serve_called.exists()


def test_serving_mode_spec_bench_downloads_and_passes_dataset_path_to_client(
    tmp_path: Path,
):
    """Serving mode with missing spec_bench DATASET_PATH downloads it and passes it."""
    payload = '{"question_id": 1, "category": "summarization", "turns": ["hi"]}\n'
    bin_dir, serve_called, argv_log = _install_serving_stubs(
        tmp_path, curl_download_payload=payload
    )
    dataset = tmp_path / "downloaded_question.jsonl"
    assert not dataset.exists()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RESULTS_DIR": str(tmp_path / "results"),
        "DATASET_NAME": "spec_bench",
        "DATASET_PATH": str(dataset),
        "BENCHMARK_WARMUP_RUNS": "0",
    }
    result = subprocess.run(
        ["bash", "run_benchmarks.sh", "--config", "qwen3-0.6b-tp1"],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert dataset.exists()
    assert dataset.read_text() == payload
    assert serve_called.exists()
    calls = [json.loads(line) for line in argv_log.read_text().splitlines()]
    assert len(calls) == 1
    bench_args = calls[0]
    assert bench_args[bench_args.index("--dataset-name") + 1] == "spec_bench"
    assert bench_args[bench_args.index("--dataset-path") + 1] == str(dataset)


def test_spec_bench_mode_downloads_missing_spec_bench_dataset_to_exact_path(
    tmp_path: Path,
):
    """spec_bench mode downloads a missing SPEC_BENCH_DATASET to that exact path."""
    payload = '{"question_id": 1, "category": "summarization", "turns": ["hi"]}\n'
    bin_dir, serve_called, argv_log = _install_serving_stubs(
        tmp_path, curl_download_payload=payload
    )
    dataset = tmp_path / "custom_spec_bench.jsonl"
    assert not dataset.exists()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RESULTS_DIR": str(tmp_path / "results"),
        "SPEC_METHOD": "ngram",
        "SPEC_K_LIST": "0",
        "SPEC_BS_LIST": "1",
        "SPEC_WARMUP_PROMPTS": "0",
        "SPEC_NUM_PROMPTS": "1",
        "SPEC_REPS": "1",
        "SPEC_BENCH_DATASET": str(dataset),
    }
    result = subprocess.run(
        [
            "bash",
            "run_benchmarks.sh",
            "--config",
            "qwen3-0.6b-tp1",
            "--mode",
            "spec_bench",
        ],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert dataset.exists()
    assert dataset.read_text() == payload
    assert serve_called.exists()
    calls = [json.loads(line) for line in argv_log.read_text().splitlines()]
    assert len(calls) == 1
    assert calls[0][calls[0].index("--dataset-path") + 1] == str(dataset)


def test_serving_mode_spec_bench_unset_dataset_path_dry_run(tmp_path: Path):
    """beam-1.0-501b-fp8-tp8-ep-dflash2 resolves unset DATASET_PATH in dry-run."""
    results_dir = tmp_path / "results"
    env = {k: v for k, v in os.environ.items() if k != "DATASET_PATH"}
    env["RESULTS_DIR"] = str(results_dir)
    result = subprocess.run(
        [
            "bash",
            "run_benchmarks.sh",
            "--config",
            "beam-1.0-501b-fp8-tp8-ep-dflash2",
            "--dry-run",
        ],
        cwd=SCRIPT_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    assert (
        "Using Spec-Bench dataset: /workspace/datasets/spec_bench_question.jsonl"
        in output
    )
    config = json.loads((results_dir / "config.json").read_text())
    assert config["dataset_name"] == "spec_bench"
