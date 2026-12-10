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
"""End-to-end TPU parity tests for shared-prefix fork prefill."""

from __future__ import annotations

import pytest
from tpu_release import wait_for_tpu_release
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

pytestmark = pytest.mark.tpu_test

MODEL_NAME = "Qwen/Qwen3-0.6B"


def _install_fork_execute_counter(worker) -> None:
    """Wrap ``_fork_runner.execute`` on the worker to record per-step fork stats."""
    fr = worker.model_runner._fork_runner
    assert fr is not None
    stats: list[tuple[int, int]] = []
    orig_execute = fr.execute

    def _counted_execute(runner, scheduler_output):
        plan = scheduler_output.fork_plan
        if plan is None:
            stats.append((0, 0))
        else:
            max_shared_branches = max(
                (
                    len(g.branch_req_ids)
                    for g in plan.groups
                    if len(g.branch_req_ids) >= 2 and any(g.branch_suffix_token_ids)
                ),
                default=0,
            )
            stats.append((int(plan.num_reqs), int(max_shared_branches)))
        return orig_execute(runner, scheduler_output)

    fr._test_fork_step_stats = stats
    fr.execute = _counted_execute


def _read_fork_execute_stats(worker) -> list[tuple[int, int]]:
    return list(worker.model_runner._fork_runner._test_fork_step_stats)


def test_qwen3_0_6b_fork_prefill_e2e_tpu_parity(monkeypatch: pytest.MonkeyPatch):
    """End-to-end TPU parity test on Qwen/Qwen3-0.6B (Fork ON vs Fork OFF)."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    shared_prefix = (
        "You are evaluating factual statements about geography, science, and "
        "history. Read the shared background carefully before answering each "
        "question with a single word.\n"
        + "Background note: The Earth orbits the Sun once every 365.25 days, "
        "water boils at 100 degrees Celsius at sea level, Paris is the capital "
        "of France, Tokyo is the capital of Japan, and oxygen has atomic "
        "number 8.\n" * 10
    )
    prompts = [
        shared_prefix + f"\nQuestion {i}: {q}\nAnswer:"
        for i, q in enumerate(
            [
                "What is the capital of France?",
                "What is the capital of Japan?",
                "What planet orbits the Sun in 365.25 days?",
                "What is the atomic number of oxygen?",
                "At what Celsius temperature does water boil at sea level?",
                "Is Paris in France? Answer Yes or No.",
                "Which city is the capital of Japan: Tokyo or Paris?",
                "Is water liquid at 20 degrees Celsius? Answer Yes or No.",
            ]
        )
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)
    common_kwargs: dict[str, object] = {
        "model": MODEL_NAME,
        "max_model_len": 1024,
        "max_num_batched_tokens": 1024,
        "max_num_seqs": 16,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.6,
        "enable_prefix_caching": False,
        "compilation_config": {"compile_sizes": [512, 1024]},
    }

    def _run_arm(
        enable_fork: bool,
    ) -> list[tuple[int, float, dict[int, tuple[float, str | None]]]]:
        llm = LLM(
            **common_kwargs,
            additional_config=(
                {"tpu_fork_prefill": True, "fork_coalesce_ms": 10.0}
                if enable_fork
                else {}
            ),
        )
        try:
            if enable_fork:
                info = llm.collective_rpc(
                    lambda w: (
                        w.model_runner._fork_runner is not None
                        and w.model_runner._fork_runner.supported,
                        list(w.model_runner._fork_runner.bucket_ladder)
                        if w.model_runner._fork_runner is not None
                        else [],
                    )
                )[0]
                assert list(info) == [True, [512, 1024]]
                llm.collective_rpc(_install_fork_execute_counter)
            else:
                has_fork = llm.collective_rpc(
                    lambda w: w.model_runner._fork_runner is not None
                )[0]
                assert has_fork is False
            outs = llm.generate(prompts, sp)
            if enable_fork:
                step_stats = llm.collective_rpc(_read_fork_execute_stats)[0]
                assert step_stats, (
                    "Expected ForkPrefillRunner.execute to run during generate()"
                )
                total_fork_reqs = sum(num_reqs for num_reqs, _ in step_stats)
                assert total_fork_reqs == len(prompts), (
                    f"Expected all {len(prompts)} prompts to execute through "
                    f"ForkPrefillRunner.execute, got {total_fork_reqs} "
                    f"({step_stats})"
                )
                assert any(max_branches >= 2 for _, max_branches in step_stats), (
                    f"Expected at least one shared-prefix multi-branch group "
                    f"(>=2 branches with non-empty suffixes), got {step_stats}"
                )
            return [
                (
                    o.outputs[0].token_ids[0],
                    o.outputs[0].logprobs[0][o.outputs[0].token_ids[0]].logprob,
                    {
                        tid: (round(lp.logprob, 4), lp.decoded_token)
                        for tid, lp in o.outputs[0].logprobs[0].items()
                    },
                )
                for o in outs
            ]
        finally:
            llm.llm_engine.engine_core.shutdown()
            del llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

    ref_results = _run_arm(enable_fork=False)
    fork_results = _run_arm(enable_fork=True)

    assert len(ref_results) == len(fork_results) == len(prompts)
    for idx, ((ref_tok, ref_lp, ref_top5), (fork_tok, fork_lp, fork_top5)) in enumerate(
        zip(ref_results, fork_results)
    ):
        assert ref_tok in fork_top5, (
            f"Prompt {idx}: ref top-1 token {ref_tok} missing from fork top-5 "
            f"(fork_top5={fork_top5}, ref_top5={ref_top5})"
        )
        fork_lp_for_ref = fork_top5[ref_tok][0]
        assert abs(fork_lp_for_ref - ref_lp) < 0.25, (
            f"Prompt {idx}: logprob drift on ref top-1 token {ref_tok} too large "
            f"(fork={fork_lp_for_ref:.4f}, ref={ref_lp:.4f}; "
            f"fork_top5={fork_top5}, ref_top5={ref_top5})"
        )
        ref_sorted = sorted((lp for lp, _ in ref_top5.values()), reverse=True)
        ref_margin = (
            ref_sorted[0] - ref_sorted[1] if len(ref_sorted) >= 2 else float("inf")
        )
        if ref_margin > 0.25:
            assert fork_tok == ref_tok, (
                f"Prompt {idx}: greedy token mismatch despite ref margin "
                f"{ref_margin:.4f} (fork={fork_tok}, ref={ref_tok}; "
                f"fork_top5={fork_top5}, ref_top5={ref_top5})"
            )
