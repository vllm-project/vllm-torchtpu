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
"""End-to-end TPU serving with a megakernel plugin on: a plugin whose steps run
the stock model goes through the runner's hooks (load_model creates it,
capture_model binds and warms it up, forward_model hands it the steps) and
gives the same greedy output as the server without it."""

from __future__ import annotations

from typing import Any

import pytest
from tpu_release import wait_for_tpu_release
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from tests.megakernel.adapter import toy_plugin

pytestmark = pytest.mark.tpu_test

mk_stock_plugin = toy_plugin.mk_stock_plugin

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"

PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The future of AI is",
]


def _megakernel_state(worker: Any) -> tuple[str, int]:
    """The runner's megakernel: `serving` and the steps it served, else what
    it is (`None`, or the decline)."""
    drv = worker.model_runner._megakernel
    if drv is None or not drv.serving:
        return repr(getattr(drv, "decline", drv)), 0
    return "serving", drv.program.forwards


def _generate(**extra: Any) -> tuple[list[list[int]], tuple[str, int]]:
    llm = LLM(
        model=MODEL_NAME,
        max_num_batched_tokens=256,
        max_num_seqs=8,
        max_model_len=256,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.6,
        **extra,
    )
    try:
        outputs = llm.generate(PROMPTS, SamplingParams(temperature=0.0, max_tokens=16))
        state = llm.collective_rpc(_megakernel_state)[0]
    finally:
        # Wait for the engine process to let go of the TPU before the next
        # `LLM` (this test builds two in a row).
        llm.llm_engine.engine_core.shutdown()
        del llm
        cleanup_dist_env_and_memory()
        wait_for_tpu_release()
    return [list(o.outputs[0].token_ids) for o in outputs], state


def test_megakernel_plugin_serves_the_stock_greedy_output(
    mk_stock_plugin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.delenv("VLLM_TPU_MEGAKERNEL", raising=False)
    stock, off = _generate()
    assert off == ("None", 0)
    served, on = _generate(
        additional_config={"megakernel": {"plugin": mk_stock_plugin}}
    )
    assert on[0] == "serving" and on[1] > 0, on
    assert served == stock
