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
"""KDA groups that take no scheduler blocks, end to end, with dummy weights.

Kimi-Linear, cut to four layers (three KDA, one MLA), serves on the
compact-mamba layout (``TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0``, prefix caching
off) twice: with the default ``TPU_SKIP_MAMBA_SCHEDULER_BLOCKS=1`` its KDA
groups must use RunnerSlotMambaManager, and with ``0`` the stock MambaManager. The
runner indexes KDA state by its own slot ids either way, so both runs must
produce the same greedy tokens.

Run with: pytest tests/entrypoints/llm/test_runner_slot_mamba_generate.py -v
"""

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

# The engine runs in its own process; the pytest process must not hold the
# TPU when it starts.
pytestmark = [pytest.mark.tpu_test, pytest.mark.spawns_tpu_workers]

MODEL_NAME = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
# Layers 1-3 are KDA and layer 4 is MLA (linear_attn_config counts from 1).
HF_OVERRIDES = {"num_hidden_layers": 4}
NUM_PROMPTS = 4
PROMPT_LEN = 24
MAX_TOKENS = 8


def _mamba_group_specs(worker) -> list[tuple[str, str]]:
    """(manager class, mamba type) of every layer in a mamba KV cache group."""
    from vllm.v1.kv_cache_interface import MambaSpec

    return [
        (group.manager_config.manager_cls.__name__, spec.mamba_type.name)
        for group in worker.model_runner.kv_cache_config.kv_cache_groups
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, MambaSpec)
    ]


def _generate(monkeypatch, skip_blocks: str):
    monkeypatch.setenv("TPU_SKIP_MAMBA_SCHEDULER_BLOCKS", skip_blocks)
    llm = LLM(
        model=MODEL_NAME,
        trust_remote_code=True,
        hf_overrides=HF_OVERRIDES,
        load_format="dummy",
        skip_tokenizer_init=True,
        tensor_parallel_size=1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=NUM_PROMPTS,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.6,
        seed=0,
    )
    prompts = [
        {"prompt_token_ids": [(7 * i + j) % 1000 + 100 for j in range(PROMPT_LEN)]}
        for i in range(NUM_PROMPTS)
    ]
    try:
        specs = llm.collective_rpc(_mamba_group_specs)
        outputs = llm.generate(
            prompts,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True
            ),
            use_tqdm=False,
        )
    finally:
        # Wait for the engine process to exit: the next engine in this session
        # needs the chip, and `del llm` alone does not wait for it.
        llm.llm_engine.engine_core.shutdown()
        del llm
        cleanup_dist_env_and_memory()
    tokens = [list(output.outputs[0].token_ids) for output in outputs]
    return specs, tokens


@pytest.mark.timeout(1800)
def test_kda_groups_skip_scheduler_blocks_same_tokens(monkeypatch):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    # collective_rpc sends a function to the worker.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    slot_specs, slot_tokens = _generate(monkeypatch, "1")
    stock_specs, stock_tokens = _generate(monkeypatch, "0")

    (slot_specs,) = slot_specs
    (stock_specs,) = stock_specs
    # Three KDA layers, all reporting LINEAR.
    assert len(slot_specs) == 3
    assert slot_specs == [("RunnerSlotMambaManager", "LINEAR")] * 3
    assert stock_specs == [("MambaManager", "LINEAR")] * 3

    assert len(slot_tokens) == NUM_PROMPTS
    assert all(len(t) == MAX_TOKENS for t in slot_tokens)
    assert slot_tokens == stock_tokens
