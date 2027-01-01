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
"""End-to-end TPU tests for vocabulary-parallel sampling.

Run with: pytest tests/entrypoints/llm/test_distributed_sampling_tp.py -v
"""

import os
from collections.abc import Callable
from typing import Any

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    DistributedSamplingMode,
)
from vllm_torchtpu.layers.adapter.sample.flash_nucleus import FlashNucleusMode
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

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
    runner.dist_compilations = 0
    runner.greedy_fast_steps = 0

    def counted_dist(
        sample_hidden_states, mode, cur_start_idx, cur_end_idx, sampling_generator
    ):
        runner.dist_mode_counts[mode.value] = (
            runner.dist_mode_counts.get(mode.value, 0) + 1
        )
        compilations = torch.tpu._get_cache_stats().num_compilations
        tokens = orig_dist(
            sample_hidden_states, mode, cur_start_idx, cur_end_idx, sampling_generator
        )
        runner.dist_compilations += (
            torch.tpu._get_cache_stats().num_compilations - compilations
        )
        return tokens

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


def _with_engine(
    monkeypatch: pytest.MonkeyPatch,
    tensor_parallel_size: int,
    sampling: str,
    serve: Callable[[LLM], Any],
) -> Any:
    """Runs ``serve`` on an engine with ``tpu_vocab_parallel_sampling=sampling``
    whose workers count the sampling path of every step."""
    num_chips = _get_local_tpu_chip_count()
    if num_chips < tensor_parallel_size:
        pytest.skip(f"Needs {tensor_parallel_size} chips, found {num_chips}")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    # Save/restore TPU distributed bootstrap env vars mutated by TpuPlatform so
    # this test does not leak its TORCH_TPU_TOPOLOGY into subsequent tests
    # running in the same pytest process.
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
            tensor_parallel_size=tensor_parallel_size,
            async_scheduling=True,
            gpu_memory_utilization=0.6,
            enforce_eager=False,
            additional_config={VOCAB_PARALLEL_SAMPLING_KEY: sampling},
        )
        llm.collective_rpc(_install_distributed_sampling_counters)
        return serve(llm)
    finally:
        if llm is not None:
            del llm
        cleanup_dist_env_and_memory()
        for k, val in saved_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def _path_counts(worker) -> tuple[dict[str, int], int]:
    runner = worker.model_runner
    return dict(runner.dist_mode_counts), runner.greedy_fast_steps


@pytest.mark.multichip
@pytest.mark.parametrize("sampling", ["all", "flash_nucleus"])
def test_distributed_sampling_tp_runs_topk_pure_temp_mixed_and_greedy(
    monkeypatch, sampling
):
    """``"flash_nucleus"`` takes the ``"all"`` paths on a tensor-parallel head."""

    def serve(llm):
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
        logprob_calls = llm.collective_rpc(
            lambda worker: worker.model_runner.dist_logprob_calls
        )
        outputs = (
            out_topk,
            out_pure,
            out_mixed,
            out_search_topp,
            out_search_topk_topp,
            out_greedy,
            out_logprobs,
            out_greedy_logprobs,
        )
        return (
            outputs,
            mode_counts_after_mixed[0],
            mode_counts_after_search[0],
            llm.collective_rpc(_path_counts)[0],
            logprob_calls[0],
        )

    (
        outputs,
        mode_counts_after_mixed,
        mode_counts_after_search,
        (mode_counts, greedy_steps),
        logprob_calls,
    ) = _with_engine(monkeypatch, 2, sampling, serve)

    for outs in outputs:
        assert all(len(o.outputs[0].token_ids) > 0 for o in outs)

    assert mode_counts.get(DistributedSamplingMode.TOPK_TOPP.value, 0) > 0
    assert mode_counts.get(DistributedSamplingMode.PURE_TEMP.value, 0) > 0
    assert mode_counts.get(DistributedSamplingMode.SEARCH_TOPP.value, 0) > 0
    # The top_k + pure-temperature batch, the top_k=200 request, and the
    # mixed logprobs=0 batch each take SEARCH_TOPK_TOPP.
    search_topk_topp = DistributedSamplingMode.SEARCH_TOPK_TOPP.value
    mixed_steps = mode_counts_after_mixed.get(search_topk_topp, 0)
    search_steps = mode_counts_after_search.get(search_topk_topp, 0)
    assert mixed_steps > 0
    assert search_steps > mixed_steps
    assert mode_counts.get(search_topk_topp, 0) > search_steps
    assert greedy_steps > 0

    out_logprobs, out_greedy_logprobs = outputs[-2], outputs[-1]
    assert logprob_calls > 0
    first_token = out_logprobs[0].outputs[0].token_ids[0]
    assert first_token == out_greedy_logprobs[0].outputs[0].token_ids[0]
    logprob, rank = _first_token_logprob(out_logprobs[0])
    greedy_logprob, greedy_rank = _first_token_logprob(out_greedy_logprobs[0])
    assert logprob == pytest.approx(greedy_logprob, abs=2e-2)
    assert rank == greedy_rank


def _flash_nucleus_candidates(worker) -> int | None:
    head = worker.model_runner._flash_nucleus_head
    return None if head is None else head.max_top_k


def _sampling_compilations(worker) -> int:
    """XLA programs compiled inside vocabulary-parallel sampling calls."""
    return worker.model_runner.dist_compilations


_TOP_K = SamplingParams(temperature=0.8, top_k=64, top_p=0.95, max_tokens=6)
_PURE_TEMP = SamplingParams(temperature=1.0, max_tokens=6)
_CANDIDATES = FlashNucleusMode.CANDIDATES.value


def _flash_nucleus_cases(
    max_top_k: int,
) -> dict[str, tuple[list[SamplingParams], set[str]]]:
    """Request batches in serving order, each with the sampling modes its
    steps take; none means every step gathers full logits."""
    wide_top_k = SamplingParams(temperature=0.8, top_k=max_top_k + 1, max_tokens=6)
    return {
        "greedy": ([SamplingParams(temperature=0.0, max_tokens=4)], set()),
        "top_p": (
            [SamplingParams(temperature=0.8, top_p=0.9, max_tokens=6)],
            {_CANDIDATES},
        ),
        "top_k": ([_TOP_K], {_CANDIDATES}),
        "pure_temp": ([_PURE_TEMP], set()),
        # Both requests run for the same number of steps, so they share all
        # but the steps they start apart.
        "top_k_and_pure_temp": (
            [
                SamplingParams(
                    temperature=0.8, top_k=64, top_p=0.95, max_tokens=6, ignore_eos=True
                ),
                SamplingParams(temperature=1.0, max_tokens=6, ignore_eos=True),
            ],
            set(),
        ),
        "wide_top_k": ([wide_top_k], set()),
        "logprobs": (
            [SamplingParams(temperature=0.8, top_k=64, logprobs=1, max_tokens=6)],
            set(),
        ),
    }


@pytest.mark.tpu_test
def test_flash_nucleus_serves_each_request_kind_without_recompiling(monkeypatch):
    """Every step of each request kind takes the expected sampling path, and
    FlashNucleus sampling compiles nothing after warmup."""
    monkeypatch.setenv("VLLM_XLA_CHECK_RECOMPILATION", "1")
    max_top_k = 80
    cases = _flash_nucleus_cases(max_top_k)

    def serve(llm):
        candidates = llm.collective_rpc(_flash_nucleus_candidates)
        counts = {}
        for name, (params, _) in cases.items():
            prompts = ["Explain tensor parallelism in one sentence."] * len(params)
            outputs = llm.generate(prompts, sampling_params=params)
            assert all(len(o.outputs[0].token_ids) > 0 for o in outputs), name
            counts[name] = llm.collective_rpc(_path_counts)[0]
        return candidates, llm.collective_rpc(_sampling_compilations), counts

    candidates, compilations, counts = _with_engine(
        monkeypatch, 1, "flash_nucleus", serve
    )

    assert candidates == [max_top_k]
    assert compilations == [0]
    mode_counts, greedy_steps = {}, 0
    for name, (params, modes) in cases.items():
        new_mode_counts, new_greedy_steps = counts[name]
        grown = {
            key
            for key, count in new_mode_counts.items()
            if count > mode_counts.get(key, 0)
        }
        if len(params) > 1:
            # Every step that holds both requests gathers full logits, so
            # FlashNucleus samples fewer steps than the top-k request runs.
            candidate_steps = new_mode_counts.get(_CANDIDATES, 0) - mode_counts.get(
                _CANDIDATES, 0
            )
            assert candidate_steps < params[0].max_tokens, (name, candidate_steps)
        else:
            assert grown == modes, name
        assert (new_greedy_steps > greedy_steps) == (name == "greedy"), name
        mode_counts, greedy_steps = new_mode_counts, new_greedy_steps
