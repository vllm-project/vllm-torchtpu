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
"""End-to-end TPU multichip test for vocabulary-parallel distributed sampling.

Run with: pytest tests/entrypoints/llm/test_distributed_sampling_tp.py -v
"""

import inspect
import os

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    DistributedSamplingMode,
)
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

pytestmark = pytest.mark.multichip

MODEL_NAME = "Qwen/Qwen3-0.6B"

_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)


def _get_local_tpu_chip_count() -> int:
    try:
        from tpu_info import device as tpu_device

        _, num_chips = tpu_device.get_local_chips()
        return num_chips
    except Exception as e:
        pytest.skip(f"Unable to detect local TPU chip count: {e}")


def _install_distributed_sampling_counters(worker):
    runner = worker.model_runner
    orig_dist = runner._sample_distributed
    orig_greedy = runner._greedy_top_tokens_this_step
    runner.dist_mode_counts = {}
    runner.greedy_fast_steps = 0

    def counted_dist(
        sample_hidden_states, mode, cur_start_idx, cur_end_idx, sampling_generator
    ):
        runner.dist_mode_counts[mode.value] = (
            runner.dist_mode_counts.get(mode.value, 0) + 1
        )
        return orig_dist(
            sample_hidden_states, mode, cur_start_idx, cur_end_idx, sampling_generator
        )

    def counted_greedy():
        took = orig_greedy()
        runner.greedy_fast_steps += int(took)
        return took

    orig_logprobs = runner.gather_distributed_sampled_logprobs
    runner.dist_logprob_calls = 0

    def counted_logprobs(hidden_states, sampled_tokens):
        runner.dist_logprob_calls += 1
        return orig_logprobs(hidden_states, sampled_tokens)

    runner._sample_distributed = counted_dist
    runner._greedy_top_tokens_this_step = counted_greedy
    runner.gather_distributed_sampled_logprobs = counted_logprobs


def _first_token_logprob(output) -> tuple[float, int]:
    """Logprob and rank that a ``logprobs=0`` request reports for its first token."""
    completion = output.outputs[0]
    entry = completion.logprobs[0][completion.token_ids[0]]
    return entry.logprob, entry.rank


def test_distributed_sampling_tp_runs_topk_pure_temp_mixed_and_greedy(monkeypatch):
    num_chips = _get_local_tpu_chip_count()
    if num_chips < 2:
        pytest.skip(f"Distributed sampling TP test needs >= 2 chips, found {num_chips}")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    # Save/restore TPU distributed bootstrap env vars mutated by TpuPlatform so
    # this TP=2 test does not leak a 2-chip TORCH_TPU_TOPOLOGY into subsequent
    # TP=8 tests running in the same pytest process.
    saved_env = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    llm = None
    try:
        for k in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES"):
            os.environ.pop(k, None)
        llm = LLM(
            model=MODEL_NAME,
            max_num_batched_tokens=32,
            max_num_seqs=8,
            max_model_len=64,
            tensor_parallel_size=2,
            async_scheduling=True,
            gpu_memory_utilization=0.6,
            enforce_eager=False,
            additional_config={VOCAB_PARALLEL_SAMPLING_KEY: "all"},
        )
        llm.collective_rpc(_install_distributed_sampling_counters)
        out_topk = llm.generate(
            ["Explain tensor parallelism in one sentence."],
            sampling_params=SamplingParams(
                temperature=0.8, top_k=64, top_p=0.95, max_tokens=6
            ),
        )
        out_pure = llm.generate(
            ["Name three prime numbers."],
            sampling_params=SamplingParams(temperature=1.0, max_tokens=6),
        )
        out_mixed = llm.generate(
            ["Count from one to five.", "What color is the sky?"],
            sampling_params=[
                SamplingParams(temperature=0.8, top_k=32, top_p=0.95, max_tokens=6),
                SamplingParams(temperature=1.0, max_tokens=6),
            ],
        )
        mode_counts_after_mixed = llm.collective_rpc(
            lambda worker: dict(worker.model_runner.dist_mode_counts)
        )
        out_search_topp = llm.generate(
            ["Explain nucleus sampling in one sentence."],
            sampling_params=SamplingParams(temperature=0.8, top_p=0.95, max_tokens=6),
        )
        out_search_topk_topp = llm.generate(
            ["List five colors."],
            sampling_params=SamplingParams(
                temperature=0.8, top_k=200, top_p=0.95, max_tokens=6
            ),
        )
        mode_counts_after_search = llm.collective_rpc(
            lambda worker: dict(worker.model_runner.dist_mode_counts)
        )
        out_greedy = llm.generate(
            ["2 + 2 ="],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=4),
        )
        # top_k=1 keeps only the most likely token, so its logprob must match
        # the greedy request's, which reads the full logits. The second row
        # is pure temperature, so the chunk takes the cutoff search.
        logprob_prompt = "The capital of France is"
        out_logprobs = llm.generate(
            [logprob_prompt, "What color is the sky?"],
            sampling_params=[
                SamplingParams(temperature=1.0, top_k=1, logprobs=0, max_tokens=4),
                SamplingParams(temperature=1.0, logprobs=0, max_tokens=4),
            ],
        )
        out_greedy_logprobs = llm.generate(
            [logprob_prompt],
            sampling_params=SamplingParams(temperature=0.0, logprobs=0, max_tokens=4),
        )
        mode_counts = llm.collective_rpc(
            lambda worker: worker.model_runner.dist_mode_counts
        )
        logprob_calls = llm.collective_rpc(
            lambda worker: worker.model_runner.dist_logprob_calls
        )
        greedy_steps = llm.collective_rpc(
            lambda worker: worker.model_runner.greedy_fast_steps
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

    for outs in (
        out_topk,
        out_pure,
        out_mixed,
        out_search_topp,
        out_search_topk_topp,
        out_greedy,
    ):
        assert all(len(o.outputs[0].token_ids) > 0 for o in outs)

    rank0_counts = mode_counts[0]
    assert rank0_counts.get(DistributedSamplingMode.TOPK_TOPP.value, 0) > 0
    assert rank0_counts.get(DistributedSamplingMode.PURE_TEMP.value, 0) > 0
    assert rank0_counts.get(DistributedSamplingMode.SEARCH_TOPP.value, 0) > 0
    # The top_k + pure-temperature batch, the top_k=200 request, and the
    # mixed logprobs=0 batch each take SEARCH_TOPK_TOPP.
    search_topk_topp = DistributedSamplingMode.SEARCH_TOPK_TOPP.value
    mixed_steps = mode_counts_after_mixed[0].get(search_topk_topp, 0)
    search_steps = mode_counts_after_search[0].get(search_topk_topp, 0)
    assert mixed_steps > 0
    assert search_steps > mixed_steps
    assert rank0_counts.get(search_topk_topp, 0) > search_steps
    assert greedy_steps[0] > 0

    assert logprob_calls[0] > 0
    first_token = out_logprobs[0].outputs[0].token_ids[0]
    assert first_token == out_greedy_logprobs[0].outputs[0].token_ids[0]
    logprob, rank = _first_token_logprob(out_logprobs[0])
    greedy_logprob, greedy_rank = _first_token_logprob(out_greedy_logprobs[0])
    assert logprob == pytest.approx(greedy_logprob, abs=2e-2)
    assert rank == greedy_rank


def _install_spec_verify_counters(worker):
    from vllm_torchtpu.runner import candidate_sampling, distributed_spec_verify

    runner = worker.model_runner
    orig_verify = distributed_spec_verify.sample_spec_verify
    orig_verify_sig = inspect.signature(orig_verify)
    orig_candidate = candidate_sampling.sample_verify_chunk
    orig_greedy = runner._greedy_top_tokens_this_step
    runner.spec_verify_mode_counts = {}
    runner.candidate_verify_steps = 0
    runner.greedy_fast_steps = 0

    def counted_verify(*args, **kwargs):
        bound = orig_verify_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["runner"] is runner:
            mode = bound.arguments["mode"]
            runner.spec_verify_mode_counts[mode.value] = (
                runner.spec_verify_mode_counts.get(mode.value, 0) + 1
            )
        return orig_verify(*args, **kwargs)

    def counted_candidate(r, *args, **kwargs):
        if r is runner:
            runner.candidate_verify_steps += 1
        return orig_candidate(r, *args, **kwargs)

    def counted_greedy():
        took = orig_greedy()
        runner.greedy_fast_steps += int(took)
        return took

    distributed_spec_verify.sample_spec_verify = counted_verify
    candidate_sampling.sample_verify_chunk = counted_candidate
    runner._greedy_top_tokens_this_step = counted_greedy


def _run_spec_verify_tp_modes(
    monkeypatch,
    *,
    model: str,
    speculative_config: dict[str, object],
    async_scheduling: bool,
    prompt: str,
    max_model_len: int,
    max_num_batched_tokens: int = 128,
    gpu_memory_utilization: float = 0.6,
    num_prompts: int = 1,
) -> None:
    num_chips = _get_local_tpu_chip_count()
    if num_chips < 2:
        pytest.skip(
            f"Distributed spec-verify TP test needs >= 2 chips, found {num_chips}"
        )
    # Use the full local chip count (capped at 8, matching both test models'
    # num_kv_heads=8) so 8-chip v6e hosts avoid 2x2 sub-slice initialization.
    tp_size = min(num_chips, 8)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    prompts = [prompt] * num_prompts
    mixed_count = max(2, num_prompts)
    mixed_params = [
        SamplingParams(temperature=0.8, top_k=32, top_p=0.95, max_tokens=16)
        if i % 2 == 0
        else SamplingParams(temperature=1.0, max_tokens=16)
        for i in range(mixed_count)
    ]

    saved_env = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    llm = None
    try:
        for k in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES"):
            os.environ.pop(k, None)
        llm = LLM(
            model=model,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=8,
            max_model_len=max_model_len,
            tensor_parallel_size=tp_size,
            async_scheduling=async_scheduling,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=False,
            speculative_config=speculative_config,
            additional_config={VOCAB_PARALLEL_SAMPLING_KEY: "all"},
        )
        llm.collective_rpc(_install_spec_verify_counters)
        runs = [
            llm.generate(
                prompts,
                sampling_params=SamplingParams(
                    temperature=0.8, top_k=64, top_p=0.95, max_tokens=16
                ),
            ),
            llm.generate(
                prompts,
                sampling_params=SamplingParams(temperature=1.0, max_tokens=16),
            ),
            llm.generate(
                prompts,
                sampling_params=SamplingParams(
                    temperature=0.8, top_p=0.95, max_tokens=16
                ),
            ),
            llm.generate(
                [prompt] * mixed_count,
                sampling_params=mixed_params,
            ),
        ]
        counts_after_mixed = llm.collective_rpc(
            lambda worker: dict(worker.model_runner.spec_verify_mode_counts)
        )
        runs.extend(
            [
                llm.generate(
                    prompts,
                    sampling_params=SamplingParams(
                        temperature=0.8, top_k=200, top_p=0.95, max_tokens=16
                    ),
                ),
                llm.generate(
                    prompts,
                    sampling_params=SamplingParams(temperature=0.0, max_tokens=8),
                ),
            ]
        )
        spec_counts = llm.collective_rpc(
            lambda worker: worker.model_runner.spec_verify_mode_counts
        )
        candidate_steps = llm.collective_rpc(
            lambda worker: worker.model_runner.candidate_verify_steps
        )
        greedy_steps = llm.collective_rpc(
            lambda worker: worker.model_runner.greedy_fast_steps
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

    for outs in runs:
        assert all(len(o.outputs[0].token_ids) > 0 for o in outs)

    rank0 = spec_counts[0]
    assert candidate_steps[0] > 0, f"missing candidate verify steps: {candidate_steps}"
    assert DistributedSamplingMode.TOPK_TOPP.value not in rank0, (
        f"TOPK_TOPP verify chunks should use candidate verify, got: {rank0}"
    )
    for mode in (
        DistributedSamplingMode.PURE_TEMP,
        DistributedSamplingMode.SEARCH_TOPP,
    ):
        assert rank0.get(mode.value, 0) > 0, f"missing spec verify mode {mode}: {rank0}"
    search_topk_topp = DistributedSamplingMode.SEARCH_TOPK_TOPP.value
    mixed_steps = counts_after_mixed[0].get(search_topk_topp, 0)
    assert mixed_steps > 0, f"missing mixed spec verify steps: {counts_after_mixed[0]}"
    assert rank0.get(search_topk_topp, 0) > mixed_steps, (
        f"missing top_k=200 spec verify steps: {rank0}"
    )
    assert greedy_steps[0] > 0


def test_distributed_sampling_tp_spec_verify_ngram(monkeypatch):
    # Ending with a repeated 3-gram and batching four copies makes ngram drafts
    # very likely across decode steps (though not strictly guaranteed under
    # stochastic sampling).
    prompt = " ".join(["alpha beta gamma delta"] * 12) + " alpha beta"
    _run_spec_verify_tp_modes(
        monkeypatch,
        model=MODEL_NAME,
        speculative_config={
            "method": "ngram",
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 3,
            "num_speculative_tokens": 3,
        },
        async_scheduling=False,
        prompt=prompt,
        max_model_len=128,
        num_prompts=4,
    )


@pytest.mark.timeout(1800)
def test_distributed_sampling_tp_spec_verify_eagle3_async(monkeypatch):
    _run_spec_verify_tp_modes(
        monkeypatch,
        model="NousResearch/Meta-Llama-3.1-8B-Instruct",
        speculative_config={
            "method": "eagle3",
            "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
            "num_speculative_tokens": 3,
            "draft_tensor_parallel_size": 1,
        },
        async_scheduling=True,
        prompt=(
            "Explain how speculative decoding verifies drafted tokens in one paragraph."
        ),
        max_model_len=256,
        gpu_memory_utilization=0.75,
    )
