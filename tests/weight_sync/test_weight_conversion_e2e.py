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
"""Tier 2 TPU E2E parity test for the Distributed RL Weight Conversion Protocol.

Verifies that a vLLM TPU engine initialized with ``load_format="dummy"``,
warmed with a request and prefix-cache reset, and populated via:

1. ``collective_rpc("get_weight_mapping_manifest")``
2. Pure-PyTorch ``from_hf(dst_rule, hf_weights)`` staged to a temp ``.safetensors``
3. ``collective_rpc("apply_converted_weights", args=(weights_path, dst_rule))``

produces identical greedy tokens and matching logprobs compared to a baseline
``LLM(...)`` loaded through standard vLLM ``load_model()``.

Run via pytest (on a TPU host):
    pytest tests/weight_sync/test_weight_conversion_e2e.py -v
"""

from __future__ import annotations

import gc
import glob
import importlib.util
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from vllm_torchtpu.weight_sync.weight_conversion import from_hf, validate_manifest


# Check availability without importing torch_tpu or initializing JAX/PJRT at
# collection time (see tests/conftest.py::pytest_collection_finish).
def _has_torch_tpu() -> bool:
    try:
        return importlib.util.find_spec("torch_tpu") is not None
    except ValueError:
        return False


_HAS_TORCH_TPU = _has_torch_tpu()

_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)

DEFAULT_PROMPTS = [
    "The capital of France is",
    "In mathematics, the Pythagorean theorem states that",
    "Write a Python function to compute factorial:",
    "Hello, my name is",
]


@contextmanager
def _isolated_tpu_launch_env() -> Iterator[None]:
    """Save, clear, and restore TPU bootstrap env vars around an LLM run."""
    saved = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    for k in _TPU_LAUNCH_ENV_KEYS:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def load_hf_state_dict(
    model_name_or_path: str,
    *,
    revision: str | None = None,
) -> dict[str, torch.Tensor]:
    """Load raw Hugging Face checkpoint tensors on CPU from disk or HF Hub."""
    local_dir = Path(model_name_or_path)
    if not local_dir.is_dir():
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(
            repo_id=model_name_or_path,
            revision=revision,
            allow_patterns=["*.safetensors", "*.bin"],
        )
        local_dir = Path(downloaded)

    safetensor_files = sorted(glob.glob(str(local_dir / "*.safetensors")))
    state_dict: dict[str, torch.Tensor] = {}
    if safetensor_files:
        from safetensors.torch import load_file

        for path in safetensor_files:
            state_dict.update(load_file(path, device="cpu"))
        return state_dict

    bin_files = sorted(glob.glob(str(local_dir / "pytorch_model*.bin")))
    if bin_files:
        for path in bin_files:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            state_dict.update(loaded)
        return state_dict

    raise FileNotFoundError(
        f"No .safetensors or pytorch_model*.bin files found under {local_dir}"
    )


def _extract_tokens_and_logprobs(
    outputs: list[Any],
) -> list[tuple[list[int], list[float]]]:
    """Extract per-prompt generated token IDs and chosen-token logprobs."""
    extracted: list[tuple[list[int], list[float]]] = []
    for req_out in outputs:
        completion = req_out.outputs[0]
        token_ids = list(completion.token_ids)
        chosen_logprobs: list[float] = []
        if completion.logprobs:
            for tok_id, step_lp in zip(token_ids, completion.logprobs):
                if step_lp and tok_id in step_lp:
                    chosen_logprobs.append(float(step_lp[tok_id].logprob))
        extracted.append((token_ids, chosen_logprobs))
    return extracted


def compare_generation_outputs(
    baseline_results: list[tuple[list[int], list[float]]],
    converted_results: list[tuple[list[int], list[float]]],
    *,
    max_logprob_diff: float = 0.05,
) -> None:
    """Assert exact greedy token match and bounded logprob drift."""
    assert len(baseline_results) == len(converted_results), (
        f"Output count mismatch: {len(baseline_results)} vs {len(converted_results)}"
    )
    for idx, ((base_toks, base_lps), (conv_toks, conv_lps)) in enumerate(
        zip(baseline_results, converted_results)
    ):
        assert base_toks == conv_toks, (
            f"Prompt {idx}: token mismatch:\n"
            f"  baseline : {base_toks}\n"
            f"  converted: {conv_toks}"
        )
        assert base_lps and len(base_lps) == len(base_toks), (
            f"Prompt {idx}: expected {len(base_toks)} baseline logprobs, "
            f"got {len(base_lps)}"
        )
        assert len(base_lps) == len(conv_lps), (
            f"Prompt {idx}: logprob count mismatch: {len(base_lps)} vs {len(conv_lps)}"
        )
        for step, (b_lp, c_lp) in enumerate(zip(base_lps, conv_lps)):
            diff = abs(b_lp - c_lp)
            assert diff <= max_logprob_diff, (
                f"Prompt {idx} step {step}: logprob diff {diff:.5f} exceeds "
                f"tolerance {max_logprob_diff} "
                f"(baseline={b_lp:.5f}, converted={c_lp:.5f})"
            )


def _shutdown_llm(llm: Any) -> None:
    """Explicitly shut down vLLM's engine core before releasing references."""
    llm.llm_engine.engine_core.shutdown()


def _save_converted_weights(weights: dict[str, torch.Tensor], path: Path) -> None:
    """Persist converted CPU tensors to safetensors, cloning shared storage."""
    from safetensors.torch import save_file

    seen_storages: set[int] = set()
    serializable: dict[str, torch.Tensor] = {}
    for key, tensor in weights.items():
        cpu_tensor = tensor.detach().cpu().contiguous()
        storage_ptr = cpu_tensor.untyped_storage().data_ptr()
        if cpu_tensor.nbytes > 0 and storage_ptr in seen_storages:
            cpu_tensor = cpu_tensor.clone()
        seen_storages.add(cpu_tensor.untyped_storage().data_ptr())
        serializable[key] = cpu_tensor
    save_file(serializable, str(path))


def _build_tiny_qwen3_moe_checkpoint(
    ckpt_dir: Path,
    *,
    vocab_size: int = 151936,
    hidden_size: int = 512,
    intermediate_size: int = 1024,
    moe_intermediate_size: int = 256,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 4,
    head_dim: int = 64,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    seed: int = 42,
) -> Path:
    """Write a deterministic bf16 Qwen3Moe HF checkpoint with per-expert keys."""
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "moe_intermediate_size": moe_intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    (ckpt_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    gen = torch.Generator().manual_seed(seed)

    def _rand(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).to(
            torch.bfloat16
        )

    def _norm(dim: int) -> torch.Tensor:
        return torch.ones(dim, dtype=torch.bfloat16)

    q_dim = num_attention_heads * head_dim
    kv_dim = num_key_value_heads * head_dim
    weights: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _rand(vocab_size, hidden_size),
        "model.norm.weight": _norm(hidden_size),
        "lm_head.weight": _rand(vocab_size, hidden_size),
    }
    for layer_idx in range(num_hidden_layers):
        pfx = f"model.layers.{layer_idx}"
        weights[f"{pfx}.self_attn.q_proj.weight"] = _rand(q_dim, hidden_size)
        weights[f"{pfx}.self_attn.k_proj.weight"] = _rand(kv_dim, hidden_size)
        weights[f"{pfx}.self_attn.v_proj.weight"] = _rand(kv_dim, hidden_size)
        weights[f"{pfx}.self_attn.o_proj.weight"] = _rand(hidden_size, q_dim)
        weights[f"{pfx}.self_attn.q_norm.weight"] = _norm(head_dim)
        weights[f"{pfx}.self_attn.k_norm.weight"] = _norm(head_dim)
        weights[f"{pfx}.input_layernorm.weight"] = _norm(hidden_size)
        weights[f"{pfx}.post_attention_layernorm.weight"] = _norm(hidden_size)
        weights[f"{pfx}.mlp.gate.weight"] = _rand(num_experts, hidden_size)
        for expert_idx in range(num_experts):
            epfx = f"{pfx}.mlp.experts.{expert_idx}"
            weights[f"{epfx}.gate_proj.weight"] = _rand(
                moe_intermediate_size, hidden_size
            )
            weights[f"{epfx}.up_proj.weight"] = _rand(
                moe_intermediate_size, hidden_size
            )
            weights[f"{epfx}.down_proj.weight"] = _rand(
                hidden_size, moe_intermediate_size
            )
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    return ckpt_dir


def run_e2e_parity(
    *,
    model: str = "Qwen/Qwen2.5-0.5B",
    tensor_parallel_size: int = 1,
    enable_expert_parallel: bool = False,
    expert_axis_grouped: bool = True,
    tokenizer: str | None = None,
    dtype: str | None = None,
    max_model_len: int = 256,
    max_tokens: int = 16,
    gpu_memory_utilization: float = 0.6,
    max_logprob_diff: float = 0.05,
    prompts: list[str] | None = None,
) -> None:
    """Run baseline vs dummy+converted-weights E2E parity check on TPU."""
    from torch_tpu._internal.utils import hardware
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    from tests.tpu_release import wait_for_tpu_release

    num_devices = hardware.get_tpu_device_count()
    if num_devices < tensor_parallel_size:
        pytest.skip(
            f"Requires >= {tensor_parallel_size} TPU devices, found {num_devices}"
        )

    test_prompts = prompts or DEFAULT_PROMPTS
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        logprobs=1,
    )
    common_kwargs: dict[str, Any] = {
        "model": model,
        "tensor_parallel_size": tensor_parallel_size,
        "enable_expert_parallel": enable_expert_parallel,
        "max_model_len": max_model_len,
        "max_num_seqs": max(8, len(test_prompts)),
        "max_num_batched_tokens": max(256, max_model_len),
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": False,
    }
    if tokenizer is not None:
        common_kwargs["tokenizer"] = tokenizer
    if dtype is not None:
        common_kwargs["dtype"] = dtype

    # 1. Baseline: standard vLLM checkpoint load_model()
    with _isolated_tpu_launch_env():
        baseline_llm = LLM(**common_kwargs)
        try:
            baseline_outputs = baseline_llm.generate(
                test_prompts, sampling_params=sampling_params
            )
            baseline_results = _extract_tokens_and_logprobs(baseline_outputs)
        finally:
            _shutdown_llm(baseline_llm)
            del baseline_llm
            gc.collect()
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

    # 2. Protocol path: dummy init -> serve & reset prefix cache ->
    #    get_weight_mapping_manifest -> from_hf -> apply_converted_weights
    hf_weights = load_hf_state_dict(model)

    with _isolated_tpu_launch_env():
        rl_llm = LLM(**common_kwargs, load_format="dummy")
        try:
            # Exercise updating a live worker that already served requests and
            # populated prefix-cache blocks under the previous (dummy) weights.
            rl_llm.generate(test_prompts[:1], sampling_params=sampling_params)
            rl_llm.reset_prefix_cache()

            manifest_kwargs = (
                {"expert_axis_grouped": expert_axis_grouped}
                if not expert_axis_grouped
                else None
            )
            manifests = rl_llm.collective_rpc(
                "get_weight_mapping_manifest",
                kwargs=manifest_kwargs,
            )
            assert len(manifests) == tensor_parallel_size
            dst_rule = manifests[0]
            assert isinstance(dst_rule, str)
            validate_manifest(dst_rule)
            for rank_idx, rank_manifest in enumerate(manifests[1:], start=1):
                assert rank_manifest == dst_rule, (
                    f"Worker rank {rank_idx} returned a different manifest than rank 0"
                )

            converted_weights = from_hf(dst_rule, hf_weights)
            with tempfile.TemporaryDirectory() as tmp_dir:
                weights_path = Path(tmp_dir) / "converted.safetensors"
                _save_converted_weights(converted_weights, weights_path)
                rl_llm.collective_rpc(
                    "apply_converted_weights",
                    args=(str(weights_path), dst_rule),
                )

            converted_outputs = rl_llm.generate(
                test_prompts, sampling_params=sampling_params
            )
            converted_results = _extract_tokens_and_logprobs(converted_outputs)
        finally:
            _shutdown_llm(rl_llm)
            del rl_llm
            gc.collect()
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

    compare_generation_outputs(
        baseline_results,
        converted_results,
        max_logprob_diff=max_logprob_diff,
    )


def test_build_tiny_qwen3_moe_checkpoint_schema_and_keys(tmp_path: Path) -> None:
    """Verify the synthetic Qwen3Moe HF checkpoint has expected per-expert keys."""
    ckpt_dir = _build_tiny_qwen3_moe_checkpoint(
        tmp_path / "tiny_qwen3_moe",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
    )
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["architectures"] == ["Qwen3MoeForCausalLM"]
    assert cfg["num_experts"] == 4
    sd = load_hf_state_dict(str(ckpt_dir))
    assert sd["model.layers.0.mlp.gate.weight"].shape == (4, 128)
    assert sd["model.layers.0.mlp.experts.3.gate_proj.weight"].shape == (128, 128)
    assert sd["model.layers.0.mlp.experts.3.up_proj.weight"].shape == (128, 128)
    assert sd["model.layers.0.mlp.experts.3.down_proj.weight"].shape == (128, 128)
    assert all(t.dtype == torch.bfloat16 for t in sd.values())


@pytest.mark.tpu_test
@pytest.mark.spawns_tpu_workers
@pytest.mark.skipif(
    not _HAS_TORCH_TPU,
    reason="torch_tpu package is not installed",
)
@pytest.mark.parametrize("model", ["Qwen/Qwen2.5-0.5B"])
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_qwen2_5_weight_conversion_e2e(model: str, tensor_parallel_size: int) -> None:
    """Verify Qwen2.5 dense parity via dummy load + weight conversion RPC."""
    run_e2e_parity(
        model=model,
        tensor_parallel_size=tensor_parallel_size,
        enable_expert_parallel=False,
    )


@pytest.mark.multichip
@pytest.mark.nightly
@pytest.mark.spawns_tpu_workers
@pytest.mark.timeout(900)
@pytest.mark.skipif(
    not _HAS_TORCH_TPU,
    reason="torch_tpu package is not installed",
)
def test_qwen2_5_weight_conversion_e2e_tp_gt_kv_heads() -> None:
    """Verify live KV-head replication when TP=4 exceeds Qwen2.5-0.5B's 2 KV heads."""
    run_e2e_parity(
        model="Qwen/Qwen2.5-0.5B",
        tensor_parallel_size=4,
        enable_expert_parallel=False,
    )


@pytest.mark.multichip
@pytest.mark.nightly
@pytest.mark.spawns_tpu_workers
@pytest.mark.timeout(1200)
@pytest.mark.skipif(
    not _HAS_TORCH_TPU,
    reason="torch_tpu package is not installed",
)
def test_qwen3_moe_ep_weight_conversion_e2e(tmp_path: Path) -> None:
    """Verify live MoE + EP parity (exercising _resolve_sharding_coords EP group)."""
    ckpt_dir = _build_tiny_qwen3_moe_checkpoint(tmp_path / "tiny_qwen3_moe")
    run_e2e_parity(
        model=str(ckpt_dir),
        tokenizer="Qwen/Qwen2.5-0.5B",
        dtype="bfloat16",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        expert_axis_grouped=False,
    )
