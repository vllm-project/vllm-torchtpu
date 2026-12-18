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
"""
End-to-end tests for vLLM LLM generation API with MoE models on TPU.

These tests are in a separate file because MoE models require multiple
TPU devices and are resource-intensive. Keeping them separate prevents
module-scoped fixture conflicts with single-device tests.

Run with: pytest tests/entrypoints/llm/test_generate_tp_moe.py -v
"""

import os

import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from vllm_torchtpu import tpu_info
from vllm_torchtpu.models.vllm.qwen3_5_patch import _overlap_min_tokens

pytestmark = pytest.mark.multichip

MOE_MODEL_NAME = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
# The fused EP kernel serves quantized MoE layers only.
MOE_FP8_MODEL_NAME = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"

QWEN35_MOE_MODEL_NAME = "Qwen/Qwen3.5-35B-A3B-FP8"
# The FP8 all-gather threshold grows with TP, so TP2 keeps the bucket above it
# at 4096 tokens, the smallest at TP > 1.
QWEN35_OVERLAP_TP_SIZE = 2

# TPU launch env that TpuPlatform sets for the first LLM in a process and
# reuses after, so a test at a different TP must clear and restore it.
_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)

MOE_PROMPTS = [
    "The capital of France is",
    "Write one sentence about compilers.",
    "List two uses of sparse experts.",
    "Explain TPU execution briefly.",
]


def _get_local_tpu_chip_count() -> int:
    try:
        from tpu_info import device as tpu_device

        _, num_chips = tpu_device.get_local_chips()
        return num_chips
    except Exception as e:
        pytest.skip(f"Unable to detect local TPU chip count: {e}")


def _print_generation_outputs(test_name: str, outputs) -> None:
    print(f"\n{test_name} outputs:")
    for output in outputs:
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {output.outputs[0].text!r}")


def _fused_ep_serves_each_moe_layer(model) -> list[bool]:
    """Returns one bool for each MoE layer. It is True if the fused EP kernel
    serves that layer."""
    from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported

    return [
        fused_moe_ep_supported(module.routed_experts.quant_method)
        for module in model.modules()
        if isinstance(module, VllmMoERunner)
    ]


def _run_moe_generation(
    async_scheduling: bool,
    enable_expert_parallel: bool = False,
    enable_return_routed_experts: bool = False,
    model_name: str = MOE_MODEL_NAME,
    expect_fused_ep: bool = False,
):
    tp_size = _get_local_tpu_chip_count()
    if tp_size < 8:
        pytest.skip(
            f"MoE TP test expects an 8-chip agent, found {tp_size} "
            "chips; running here would silently reduce TP coverage"
        )

    # Four ~6-token prompts and 4 output tokens: 8 sequences is the only
    # request bucket a step uses; the default compiles them up to 64.
    llm = LLM(
        model=model_name,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=64,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=enable_expert_parallel,
        async_scheduling=async_scheduling,
        gpu_memory_utilization=0.6,
        enforce_eager=False,
        disable_log_stats=False,
        seed=0,
        # vLLM requires prefix caching to return routed experts.
        **(
            {"enable_return_routed_experts": True, "enable_prefix_caching": True}
            if enable_return_routed_experts
            else {}
        ),
    )
    model_config = llm.llm_engine.model_config

    try:
        if expect_fused_ep:
            # Every MoE layer must use the fused EP kernel. Any other layer
            # picks its experts in route(), so the test would pass without
            # the kernel returning any ids.
            for served in llm.apply_model(_fused_ep_serves_each_moe_layer):
                assert served and all(served), served
        outputs = llm.generate(
            MOE_PROMPTS,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=4, ignore_eos=True
            ),
        )
    finally:
        del llm
        cleanup_dist_env_and_memory()

    return tp_size, outputs, model_config


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "async_scheduling",
    [
        pytest.param(False, marks=pytest.mark.nightly, id="sync"),
        pytest.param(True, marks=pytest.mark.nightly, id="async"),
    ],
)
def test_moe_generate_with_tp_equal_local_tpu_count(async_scheduling: bool):
    tp_size, outputs, _ = _run_moe_generation(async_scheduling=async_scheduling)
    _print_generation_outputs(
        f"MoE TP ({'async' if async_scheduling else 'sync'})", outputs
    )

    assert tp_size >= 2
    assert len(outputs) == len(MOE_PROMPTS)
    assert all(len(output.outputs) == 1 for output in outputs)
    assert all(output.outputs[0].text.strip() for output in outputs)
    # Greedy decoding of "The capital of France is" must produce "Paris";
    # catches MoE channel-misalignment bugs that yield non-empty token salad.
    assert "paris" in outputs[0].outputs[0].text.lower(), (
        f"incoherent MoE output: {outputs[0].outputs[0].text!r}"
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "async_scheduling",
    [
        pytest.param(False, marks=pytest.mark.nightly, id="sync"),
        pytest.param(True, marks=pytest.mark.nightly, id="async"),
    ],
)
def test_moe_generate_with_ep_equal_local_tpu_count(async_scheduling: bool):
    tp_size, outputs, _ = _run_moe_generation(
        async_scheduling=async_scheduling,
        enable_expert_parallel=True,
    )
    _print_generation_outputs(
        f"MoE EP ({'async' if async_scheduling else 'sync'})", outputs
    )

    assert tp_size >= 2
    assert len(outputs) == len(MOE_PROMPTS)
    assert all(len(output.outputs) == 1 for output in outputs)
    assert all(output.outputs[0].text.strip() for output in outputs)
    assert "paris" in outputs[0].outputs[0].text.lower(), (
        f"incoherent MoE output: {outputs[0].outputs[0].text!r}"
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "async_scheduling,fused_ep",
    [
        pytest.param(False, False, marks=pytest.mark.nightly, id="sync"),
        pytest.param(True, False, marks=pytest.mark.nightly, id="async"),
        pytest.param(True, True, marks=pytest.mark.nightly, id="async-fused_ep"),
    ],
)
def test_moe_generate_returns_routed_experts(
    monkeypatch, async_scheduling: bool, fused_ep: bool
):
    """Every request gets one row of expert ids for each token it ran: its
    prompt and each output token but the last. A row holds k distinct experts
    in every MoE layer, so a layer whose ids the forward did not capture,
    which come back as zeros, fails the check.

    With fused_ep the fused EP kernel picks the experts instead of route()."""
    if fused_ep:
        monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "1")
        # The kernel is used only if the node can batch at least
        # MOE_FUSED_EP_KERNEL_MIN_TOKENS tokens a step, 1024 by default.
        # This test batches fewer, so the threshold is lowered.
        monkeypatch.setenv("MOE_FUSED_EP_KERNEL_MIN_TOKENS", "1")
        # apply_model pickles its function to send it to the workers, which
        # vLLM refuses without this flag.
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _, outputs, model_config = _run_moe_generation(
        async_scheduling=async_scheduling,
        enable_expert_parallel=True,
        enable_return_routed_experts=True,
        model_name=MOE_FP8_MODEL_NAME if fused_ep else MOE_MODEL_NAME,
        expect_fused_ep=fused_ep,
    )
    num_layers = model_config.get_total_num_hidden_layers()
    k = model_config.get_num_experts_per_tok()

    assert len(outputs) == len(MOE_PROMPTS)
    for output in outputs:
        completion = output.outputs[0]
        rows = completion.routed_experts
        num_tokens = len(output.prompt_token_ids) + len(completion.token_ids) - 1
        assert rows is not None, output.prompt
        assert rows.shape == (num_tokens, num_layers, k), output.prompt
        assert int(rows.max()) < model_config.get_num_experts(), output.prompt
        ids = np.sort(rows, axis=-1)
        assert np.all(ids[..., 1:] != ids[..., :-1]), output.prompt
    # The expert ids can be right while the layer's output is wrong, so the
    # text is checked as well.
    assert "paris" in outputs[0].outputs[0].text.lower(), (
        f"incoherent MoE output: {outputs[0].outputs[0].text!r}"
    )


def _sharded_residual_min_tokens(worker) -> list[int]:
    """The FP8 all-gather threshold of every backbone layer on this worker."""
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

    return [
        layer.fp8_overlap_min_tokens
        for layer in worker.model_runner.model.modules()
        if isinstance(layer, Qwen3_5DecoderLayer) and layer.uses_sharded_residual
    ]


@pytest.mark.nightly
@pytest.mark.timeout(1800)
def test_qwen35_moe_generate_with_fp8_overlap_across_threshold(
    monkeypatch: pytest.MonkeyPatch,
):
    """Qwen3.5 MoE with both overlap flags starts and generates at TP > 1.

    One compile size sits below the FP8 all-gather threshold and one at it, so
    the warmup traces the backbone on each side and hands each bucket from one
    trace to the other. The prompts prefill in the large bucket and decode in
    the small one, so both traces produce tokens.
    """
    tp_size = QWEN35_OVERLAP_TP_SIZE
    # Count chips first, since get_chip_version() reports TPU7x when it cannot tell.
    if _get_local_tpu_chip_count() < tp_size:
        pytest.skip(f"needs {tp_size} TPU chips")
    if tpu_info.get_chip_version() is not pltpu.ChipVersion.TPU_7X:
        # About 17.5 GB of FP8 weights a chip at TP2 leaves no KV cache room
        # on a 32 GB v6e chip.
        pytest.skip("Qwen3.5-35B-A3B-FP8 at TP2 needs v7x HBM")
    monkeypatch.setenv("TPU_ATTN_MOE_OVERLAP", "1")
    monkeypatch.setenv("TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", "1")
    # collective_rpc sends a function to the worker.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # Qwen3.5-35B-A3B hidden rows are 2048 bfloat16 values.
    min_tokens = _overlap_min_tokens(hidden_size=2048, tp_size=tp_size, element_size=2)
    max_num_seqs = 8

    # The TP8 tests earlier in this file leave an 8-device TORCH_TPU_TOPOLOGY
    # set; clear it for this TP2 engine and restore it after, so neither side
    # sees the other's topology.
    saved_env = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    for k in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES"):
        os.environ.pop(k, None)
    llm = None
    try:
        llm = LLM(
            model=QWEN35_MOE_MODEL_NAME,
            tensor_parallel_size=tp_size,
            max_num_batched_tokens=min_tokens,
            max_num_seqs=max_num_seqs,
            max_model_len=min_tokens // max_num_seqs,
            compilation_config={"compile_sizes": [16, min_tokens]},
            # Qwen3.5 declares a vision modality; serve the text model only.
            language_model_only=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
            gpu_memory_utilization=0.6,
            seed=0,
        )
        thresholds = llm.collective_rpc(_sharded_residual_min_tokens)
        outputs = llm.generate(
            MOE_PROMPTS,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=8, ignore_eos=True
            ),
        )
    finally:
        if llm is not None:
            del llm
        cleanup_dist_env_and_memory()
        for k, val in saved_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
    _print_generation_outputs("Qwen3.5 MoE FP8 overlap", outputs)

    # Both flags reached the workers, with the threshold the sizes straddle.
    assert all(set(per_rank) == {min_tokens} for per_rank in thresholds), thresholds
    assert len(outputs) == len(MOE_PROMPTS)
    assert all(output.outputs[0].text.strip() for output in outputs)
    assert "paris" in outputs[0].outputs[0].text.lower(), (
        f"incoherent MoE output: {outputs[0].outputs[0].text!r}"
    )
