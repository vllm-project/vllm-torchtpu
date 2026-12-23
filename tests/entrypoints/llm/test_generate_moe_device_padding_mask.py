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
"""End-to-end MoE greedy parity test for `tpu_moe_device_padding_mask`."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import Qwen3MoeConfig
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.utils import synchronize_tensors

pytestmark = [pytest.mark.tpu_test, pytest.mark.spawns_tpu_workers]

VOCAB_SIZE = 1024
PROMPT_LENS = (7, 19, 31, 45)
MAX_TOKENS = 12


@pytest.fixture(scope="module")
def tiny_qwen3_moe(tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp("tiny-qwen3-moe")
    config = Qwen3MoeConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=512,
        architectures=["Qwen3MoeForCausalLM"],
    )
    config.save_pretrained(model_dir)
    return str(model_dir)


def _reinit_weights(model: torch.nn.Module) -> None:
    """Deterministic seeded N(0, 1/fan_in) weights so logits are non-flat."""
    generator = torch.Generator().manual_seed(0)
    params_to_sync: list[torch.Tensor] = []
    for module in model.modules():
        # TPU linears are transposed to [in, out], experts [E, in, out],
        # while the router gate stays [out, in].
        is_tpu_linear = (
            isinstance(module, LinearBase)
            and isinstance(module.quant_method, UnquantizedLinearMethod)
            and not isinstance(module, GateLinear)
        )
        in_dim = 0 if is_tpu_linear else -1
        for param in module.parameters(recurse=False):
            shape = param.shape
            fan_in = shape[1] if len(shape) == 3 else shape[in_dim]
            value = torch.randn(shape, generator=generator) / math.sqrt(fan_in)
            if isinstance(module, RMSNorm):
                value = torch.ones(shape)
            param.data.copy_(value.to(param.dtype))
            if param.device.type == "tpu":
                params_to_sync.append(param)
        if isinstance(module, GateLinear):
            module.quant_method.process_weights_after_loading(module)
    if params_to_sync:
        synchronize_tensors(params_to_sync)


def _padding_state_info(worker) -> dict[str, int | bool]:
    runner = worker.model_runner
    state = getattr(runner, "_token_padding_state", None)
    moe_methods = [
        module.quant_method
        for module in runner.model.modules()
        if isinstance(
            getattr(module, "quant_method", None),
            VllmUnquantizedFusedMoEMethod,
        )
    ]
    return {
        "has_state": state is not None,
        "use_device_qsl_mask": bool(getattr(state, "use_device_qsl_mask", False)),
        "total_moe_layers": len(moe_methods),
        "moe_skip_layers": sum(
            1 for method in moe_methods if getattr(method, "_skip_padded_tokens", False)
        ),
    }


@pytest.mark.timeout(1800)
def test_moe_device_padding_mask_keeps_greedy_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tiny_qwen3_moe: str,
) -> None:
    """`tpu_moe_device_padding_mask` must preserve greedy MoE tokens."""
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    prompts = [
        {"prompt_token_ids": [(11 * i + j) % (VOCAB_SIZE - 16) + 8 for j in range(n)]}
        for i, n in enumerate(PROMPT_LENS)
    ]
    sampling_params = SamplingParams(
        temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True
    )

    results: dict[str, tuple[list[list[int]], dict[str, int | bool]]] = {}
    for arm, extra_cfg in (
        ("off", {}),
        ("on", {"tpu_moe_device_padding_mask": True}),
    ):
        llm = LLM(
            model=tiny_qwen3_moe,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=256,
            max_num_seqs=len(PROMPT_LENS),
            max_num_batched_tokens=256,
            gpu_memory_utilization=0.5,
            enforce_eager=False,
            seed=0,
            additional_config=extra_cfg,
        )
        try:
            llm.apply_model(_reinit_weights)
            info = llm.collective_rpc(_padding_state_info)[0]
            outputs = llm.generate(prompts, sampling_params=sampling_params)
            tokens = [list(output.outputs[0].token_ids) for output in outputs]
            results[arm] = (tokens, info)
        finally:
            # Wait for the spawned engine process before launching the next arm.
            llm.llm_engine.engine_core.shutdown()
            del llm
            cleanup_dist_env_and_memory()

    off_tokens, off_info = results["off"]
    on_tokens, on_info = results["on"]
    assert off_info == {
        "has_state": True,
        "use_device_qsl_mask": False,
        "total_moe_layers": 2,
        "moe_skip_layers": 2,
    }
    assert on_info == {
        "has_state": True,
        "use_device_qsl_mask": True,
        "total_moe_layers": 2,
        "moe_skip_layers": 2,
    }
    assert len(on_tokens) == len(PROMPT_LENS)
    assert on_tokens == off_tokens
    for token_ids in on_tokens:
        assert len(token_ids) == MAX_TOKENS
        assert all(0 <= t < VOCAB_SIZE for t in token_ids)
