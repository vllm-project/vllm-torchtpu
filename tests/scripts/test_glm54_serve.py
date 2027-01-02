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
"""GLM-5.4 checkpoint preparation, server launch and readiness checks."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from scripts.glm54_bench import prepare, serve, smoke


def _prepare(output: Path, *, full: bool = False, mode: str | None = None) -> Path:
    command = [sys.executable, prepare.__file__, "--output", str(output)]
    if full:
        command.append("--full")
    if mode is not None:
        command.extend(["--mode", mode])
    subprocess.run(command, check=True)
    return output


@pytest.fixture
def dummy_model(tmp_path: Path) -> Path:
    return _prepare(tmp_path)


def test_prepare_dummy_config(dummy_model: Path) -> None:
    config = json.loads((dummy_model / "config.json").read_text())
    mapping = json.loads((dummy_model / "layer_map.json").read_text())
    assert config["model_type"] == "glm_loop_text"
    assert config["architectures"] == ["GlmLoopForCausalLM"]
    assert config["num_hidden_layers"] == mapping["mtp_physical"] == 12
    assert config["num_nextn_predict_layers"] == 1
    assert mapping["mtp_original"] == 78
    original = mapping["physical_to_original"]
    assert original == [*range(4), *range(26, 32), 54, 55]
    assert [original[i] for i in mapping["effective_to_physical"]] == [
        *range(4),
        *range(26, 32),
        *range(26, 32),
        54,
        55,
    ]
    assert config["mlp_layer_types"] == ["dense"] * 3 + ["sparse"] * 9
    assert config["indexer_types"] == [
        "full" if i in (0, 1, 2, 26, 30, 54) else "shared" for i in original
    ]
    quant = config["quantization_config"]
    assert quant["quant_method"] == "fp8"
    assert quant["weight_block_size"] == [128, 128]
    assert "model.layers.12.mlp.gate" in quant["ignored_layers"]


def test_reject_mixed_model_directory(tmp_path: Path) -> None:
    existing = tmp_path / "config.json"
    existing.write_text("existing")
    result = subprocess.run(
        [sys.executable, prepare.__file__, "--output", tmp_path],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "empty output directory" in result.stderr
    assert existing.read_text() == "existing"
    assert not (tmp_path / "layer_map.json").exists()


def test_route_a_expands_the_generated_config(dummy_model: Path) -> None:
    pytest.importorskip("vllm")
    from vllm_torchtpu.models.glm_loop.config import (
        GlmLoopTextConfig,
        _patched_hf_config_override,
        expand_glm_loop_config,
    )

    mapping = json.loads((dummy_model / "layer_map.json").read_text())
    cfg = GlmLoopTextConfig.from_pretrained(dummy_model, local_files_only=True)
    layout = expand_glm_loop_config(cfg)
    assert list(layout.effective_to_physical) == mapping["effective_to_physical"]
    assert cfg.index_topk_pattern == "FFFSFSSSFSSSSSSSFS"
    assert (
        cfg.quantization_config["ignored_layers"].count("model.layers.16.mlp.gate") == 1
    )
    draft = _patched_hf_config_override(cfg)
    assert draft.num_hidden_layers == mapping["mtp_physical"]
    assert draft.architectures == ["GlmLoopMTPModel"]
    assert "mtp.model.layers.12.mlp.gate" in draft.quantization_config["ignored_layers"]


def test_prepare_full_model(tmp_path: Path) -> None:
    _prepare(tmp_path, full=True)
    config = json.loads((tmp_path / "config.json").read_text())
    mapping = json.loads((tmp_path / "layer_map.json").read_text())
    assert config["num_hidden_layers"] == mapping["mtp_physical"] == 78
    assert config["n_routed_experts"] == 256
    assert mapping["effective_to_physical"] == [*range(54), *range(26, 78)]
    assert config["indexer_types"][38:42] == ["full", "shared", "shared", "shared"]
    assert "model.layers.78.mlp.gate" in config["quantization_config"]["ignored_layers"]


@pytest.mark.parametrize(
    ("mode", "expected_experts", "ep", "expected_per_device"),
    [
        (None, 256, None, None),
        ("pp4", 128, 2, 64),
        ("mtp5", 64, 8, 8),
    ],
)
def test_prepare_mode_calibrates_routed_experts(
    tmp_path: Path,
    mode: str | None,
    expected_experts: int,
    ep: int | None,
    expected_per_device: int | None,
) -> None:
    model_dir = _prepare(tmp_path, mode=mode)
    config = json.loads((model_dir / "config.json").read_text())
    assert config["num_hidden_layers"] == 12
    assert config["n_routed_experts"] == expected_experts
    assert config["num_experts_per_tok"] == 8
    if mode is not None:
        assert ep is not None and expected_per_device is not None
        assert config["n_routed_experts"] // ep == expected_per_device
        serve._check_model(model_dir, mode)


def test_prepare_rejects_full_with_mode_and_invalid_mode(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            prepare.__file__,
            "--output",
            str(tmp_path),
            "--full",
            "--mode",
            "mtp5",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "not allowed with argument" in result.stderr
    with pytest.raises(ValueError, match="cannot be combined"):
        prepare.build_config(full=True, mode="mtp5")
    with pytest.raises(ValueError, match="Unsupported 4-chip calibration mode"):
        prepare.build_config(mode="prefill")


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LEADER_ADDR", "leader.example")
    monkeypatch.setenv("HOST_RANK", "0")
    config = {
        "model_type": "glm_loop",
        "text_config": {"model_type": "glm_loop_text", "num_hidden_layers": 78},
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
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
    tmp_path: Path, mode: str, hosts: int, pp: int, tp: int, local: int
) -> None:
    full = hosts > 1
    # Feed the actual generated checkpoint into each recipe.
    model = _prepare(tmp_path, full=full)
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
        assert "--additional-config" in flags
        expected_profile = (
            "prefill-pp4-dp4" if mode in ("pp4", "prefill") else "decode-dcp2-dp16-mtp5"
        )
        if mode == "mtp5":
            assert json.loads(argv[argv.index("--additional-config") + 1]) == {
                "tpu_rope_in_graph": True,
                "model_plan": {"profile": expected_profile},
                "helper_compile_cache": True,
            }
        else:
            assert json.loads(argv[argv.index("--additional-config") + 1]) == {
                "tpu_rope_in_graph": True,
                "model_plan": {"profile": expected_profile},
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
            assert env["TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR"] == "fused"
            assert env["TPU_GLM_LOOP_LOCAL_HEAD_SWA"] == "0"
            for key in (
                "TPU_PRECOMPILE_BIGGEST_FIRST",
                "TPU_PARALLEL_PRECOMPILE",
                "TPU_PRECOMPILE_PEER_REPLAY",
                "TPU_GREEDY_TOP_TOKENS",
                "TPU_DP_VOCAB_PARALLEL",
                "TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY",
                "VLLM_TPU_FUSED_DRAFT_LOOP",
                "TPU_MOE_SKIP_PADDED_TOKENS",
                "TPU_DCP_WEIGHT_IN_OUT_DTYPE",
                "TPU_DCP_LSE_MERGE_A2A",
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
    monkeypatch.setenv("TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR", "auto")
    monkeypatch.setenv("TPU_DCP_WEIGHT_IN_OUT_DTYPE", "0")
    monkeypatch.setenv("TPU_DCP_LSE_MERGE_A2A", "0")
    monkeypatch.setenv("TPU_GLM_LOOP_LOCAL_HEAD_SWA", "1")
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
    assert env["TPU_GLM_DENSE_INDEXER_DECODE_SELECTOR"] == "auto"
    assert env["TPU_DCP_WEIGHT_IN_OUT_DTYPE"] == "0"
    assert env["TPU_DCP_LSE_MERGE_A2A"] == "0"
    assert env["TPU_GLM_LOOP_LOCAL_HEAD_SWA"] == "1"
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


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_official_fp8_checkpoint_accepted(tmp_path: Path, mode: str) -> None:
    config = {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": {
            "model_type": "glm_loop_text",
            "num_hidden_layers": 78,
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_cycles": 2,
            "loop_coda_layers": 24,
            "num_nextn_predict_layers": 1,
        },
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.language_model.embed_tokens",
                "lm_head",
            ],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    serve._check_model(tmp_path, mode)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("quant_config", "expected"),
    [
        (
            {
                "quant_method": "mxfp8",
                "weight_block_size": [1, 32],
                "scale_fmt": "ue8m0",
            },
            r"MXFP8.*zai-org/GLM-5\.4.*zai-org/GLM-5\.4-FP8",
        ),
        (
            {"quant_method": "fp8"},
            r"78-layer.*block-128x128 FP8.*zai-org/GLM-5\.4-FP8",
        ),
        (
            {"quant_method": "fp8", "weight_block_size": [64, 64]},
            r"78-layer.*block-128x128 FP8.*zai-org/GLM-5\.4-FP8",
        ),
    ],
)
def test_invalid_quantization_config(
    model: Path, mode: str, quant_config: dict[str, object], expected: str
) -> None:
    path = model / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"] = quant_config
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=expected):
        serve._check_model(model, mode)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_strips_blockwise_requantization_env(
    model: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in (
        ("REQUANTIZE_BLOCK_SIZE", "128"),
        ("MOE_REQUANTIZE_BLOCK_SIZE", "128"),
        ("ENABLE_QUANTIZED_MATMUL_KERNEL", "1"),
    ):
        monkeypatch.setenv(key, value)
    with (
        patch.object(sys, "argv", _argv(model, mode)),
        patch.object(os, "execve") as run,
    ):
        serve.main()
    env = run.call_args.args[2]
    assert "REQUANTIZE_BLOCK_SIZE" not in env
    assert "MOE_REQUANTIZE_BLOCK_SIZE" not in env
    assert "ENABLE_QUANTIZED_MATMUL_KERNEL" not in env
    assert env["TPU_PALLAS_LOWERING_CACHE"] == "1"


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


@pytest.mark.parametrize("fault", [None, "empty", "divergence", "no_hit", "truncated"])
def test_cold_and_extend(monkeypatch, fault):
    sent = []

    def complete(port, rank, payload):
        assert (port, rank) == (8000, 1)
        sent.append(payload)
        count = payload["max_tokens"]
        warm = len(sent) == 3
        ids = [4] * count
        if fault == "empty":
            ids = []
        if warm and fault == "divergence":
            ids[-1] += 1
        return {
            "choices": [{"token_ids": ids}],
            "usage": {
                "prompt_tokens": len(payload["prompt"]),
                "completion_tokens": count - int(fault == "truncated"),
                "prompt_tokens_details": {
                    "cached_tokens": 4096 if warm and fault != "no_hit" else 0
                },
            },
        }

    monkeypatch.setattr(smoke, "_complete", complete)
    if fault:
        with pytest.raises(ValueError, match="DP 1"):
            smoke.probe(8000, 1, 0)
        return
    assert smoke.probe(8000, 1, 0)["token_ids"] == [4] * 16
    cold, prime, warm = sent
    assert cold["prompt"] == warm["prompt"]
    assert cold["cache_salt"] != prime["cache_salt"] == warm["cache_salt"]
    assert prime["prompt"][:4112] == warm["prompt"][:4112]
    assert prime["prompt"][4112] != warm["prompt"][4112]


def test_short_prompt_skips_priming(monkeypatch):
    calls = []

    def request(port, rank, prompt, salt, expected_hit, count):
        calls.append((len(prompt), expected_hit, count))
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    assert "cached_tokens" not in smoke.probe(8000, 0, 11, 127, 8)
    assert calls == [(127, 0, 8)]


def test_decode_wave_sends_eight_distinct_requests_per_rank(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    requests = []

    def request(port, rank, prompt, salt, expected_hit, count):
        if count == 64:
            requests.append((rank, tuple(prompt), salt))
        return [42] * count

    monkeypatch.setattr(smoke, "_request", request)
    monkeypatch.setattr(
        sys, "argv", ["smoke.py", "--decode-batch", "--output", str(output)]
    )
    smoke.main()
    assert Counter(r for r, _, _ in requests) == {0: 8, 1: 8, 2: 8, 3: 8}
    assert len({p for _, p, _ in requests}) == 32
    assert len({s for _, _, s in requests}) == 32
    assert len(json.loads(output.read_text())["decode"]) == 32


def test_wait_ready_polls_until_healthy_and_records_elapsed(tmp_path, monkeypatch):
    attempts = iter([OSError("booting"), 503, 200])
    sleeps = []
    ticks = iter([10.0, 12.0, 14.0, 17.5])

    def make_conn(host, port, timeout):
        assert (host, port, timeout) == ("127.0.0.1", 8000, 10)
        conn = Mock()
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            conn.request.side_effect = outcome
        else:
            conn.getresponse.return_value.status = outcome
            conn.getresponse.return_value.read.return_value = b""
        return conn

    monkeypatch.setattr(smoke, "HTTPConnection", make_conn)
    monkeypatch.setattr(smoke.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(smoke.time, "sleep", sleeps.append)
    monkeypatch.setattr(smoke, "probe", lambda port, rank, seed: {"ok": True})
    out = tmp_path / "ready.json"
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--wait-ready", "--output", str(out)])
    smoke.main()
    payload = json.loads(out.read_text())
    assert payload["ready_wait_s"] == 7.5
    assert payload["probe"] == {"ok": True}
    assert sleeps == [2.0, 2.0]


def test_wait_ready_times_out_when_server_stays_unhealthy(monkeypatch):
    conn = Mock()
    conn.request.side_effect = OSError("refused")
    ticks = iter([100.0, 115.0])
    monkeypatch.setattr(smoke, "HTTPConnection", lambda *a, **k: conn)
    monkeypatch.setattr(smoke.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    with pytest.raises(TimeoutError, match="within 12s"):
        smoke.wait_ready(8000, 12)
