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
"""End-to-end check of ``TPUModelRunnerV2`` on TPU: greedy generation gives the
same token ids as the default ``TPUModelRunner``."""

import multiprocessing
import traceback

import pytest
from vllm import LLM, SamplingParams

pytestmark = pytest.mark.tpu_test

MODEL_NAME = "Qwen/Qwen3-0.6B"
V2_WORKER = "vllm_torchtpu.worker.tpu_worker_v2.TPUWorkerV2"
# Logged once by the V2 runner when it builds its request state.
V2_RUNNER_LOG_LINE = "TPUModelRunnerV2: request state on Model Runner V2 interfaces"

# More prompts than `max_num_seqs`, so the last ones wait and then take the
# request rows of the ones that finish. The long prompt exceeds
# `max_num_batched_tokens` and is prefilled over several steps while the short
# ones decode.
PROMPTS = [
    "Hello, my name is",
    "The quick brown fox jumps over the lazy dog. " * 4,
    "The capital of France is",
    "The future of AI is",
    "Water boils at a temperature of",
    "List three prime numbers:",
]
MAX_TOKENS = 12


def _generate(worker_cls: str, async_scheduling: bool, queue) -> None:
    try:
        llm = LLM(
            model=MODEL_NAME,
            max_model_len=256,
            max_num_batched_tokens=16,
            max_num_seqs=4,
            enforce_eager=False,
            async_scheduling=async_scheduling,
            disable_log_stats=True,
            worker_cls=worker_cls,
        )
        outputs = llm.generate(
            PROMPTS, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
        )
        queue.put(("SUCCESS", [output.outputs[0].token_ids for output in outputs]))
    except Exception:
        queue.put(("ERROR", traceback.format_exc()))


def _generate_in_isolated_process(
    worker_cls: str, async_scheduling: bool
) -> list[list[int]]:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_generate, args=(worker_cls, async_scheduling, queue))
    process.start()
    process.join()
    status, result = queue.get()
    if status == "ERROR":
        raise RuntimeError(f"Isolated worker failed:\n{result}")
    return result


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_v2_runner_generates_the_same_tokens_as_the_default_runner(
    async_scheduling, capfd
):
    default_tokens = _generate_in_isolated_process("auto", async_scheduling)
    default_log = "".join(capfd.readouterr())
    v2_tokens = _generate_in_isolated_process(V2_WORKER, async_scheduling)
    v2_log = "".join(capfd.readouterr())

    # The engine and worker processes write their logs to the inherited
    # stdout and stderr.
    assert V2_RUNNER_LOG_LINE not in default_log
    assert V2_RUNNER_LOG_LINE in v2_log, "the V2 runner did not run"
    assert all(len(tokens) == MAX_TOKENS for tokens in default_tokens)
    assert v2_tokens == default_tokens
