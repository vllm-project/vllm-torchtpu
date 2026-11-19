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
"""DFlash drafting under decode context parallelism (DCP 2), end to end.

The unit tests (`tests/layers/adapter/test_draft_dcp_attention.py`,
`tests/runner/test_kv_cache_manager.py`) and the one-device kernel test
(`tests/layers/adapter/test_draft_dcp_attention_tpu.py`) build the draft
attention by hand. This test runs the whole path on a TPU slice:
`DFlashProposer.load_model` marks the draft layers `kv_replicated_over_dcp`,
`initialize_kv_cache` allocates their block_size * DCP token pages, and the
draft forward reads its KV through the runner's block table at DCP 2.

The same target and draft run greedy at TP 8 with DCP 1 and with DCP 2. The
target attention merges partial results across the two DCP ranks, so the
logits can differ in the last bf16 bits; the draft tokens are therefore
compared through what the target accepts. With the same drafts and the same
greedy text, the accepted-token counts match. The prompt asks to repeat a
list of random words given at its start, so the drafts must read the
prompt's KV: a draft that attends over the wrong pages or only one rank's
share of the context proposes tokens the target rejects, and the DCP 2 count
collapses.

Qwen3-Coder-30B-A3B (4 KV heads) is the smallest target with a DFlash draft
that DCP 2 accepts on eight devices: vLLM caps DCP at TP / KV heads, which is
1 for an 8-KV-head target such as Qwen3-4B. Its draft also has 4 KV heads, so
at draft TP 8 the draft and target KV pages match, as DCP requires.

Run with: pytest tests/entrypoints/llm/test_dflash_dcp_multichip.py -v
"""

import collections

import pytest

pytestmark = [pytest.mark.tpu_test, pytest.mark.multichip]

TARGET_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
DRAFT_MODEL = "z-lab/Qwen3-Coder-30B-A3B-DFlash"
# Block size 16 drafts.
NUM_SPECULATIVE_TOKENS = 15
TP_SIZE = 8
DCP_SIZE = 2
NUM_PROMPTS = 8
MAX_TOKENS = 128
MAX_MODEL_LEN = 256
# The DCP 2 run must keep at least this share of the DCP 1 accepted tokens.
# Equal drafts give equal counts up to near-tie flips from the DCP merge; a
# draft that reads the wrong KV accepts close to none.
MIN_ACCEPTED_RATIO = 0.75

SPEC_DRAFT_METRIC = "vllm:spec_decode_num_draft_tokens"
SPEC_ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens"


# Random words the model cannot guess: repeating them needs the KV of the
# prompt's start, so a draft that reads the wrong pages cannot propose them.
RECALL_WORDS = (
    "harbor velvet quartz lantern meadow cobalt falcon ember tundra saffron "
    "orbit willow granite puzzle anchor juniper basalt"
)


def _prompts() -> list[str]:
    return [
        f"Here is a list of words: {RECALL_WORDS}.\n"
        "Repeat the list exactly, word for word, four times, one copy per "
        "line.\n"
        for _ in range(NUM_PROMPTS)
    ]


def _run(dcp_size: int) -> tuple[list[str], float, float]:
    """Greedy DFlash generation; returns (texts, draft tokens, accepted)."""
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.v1.metrics.reader import Counter

    llm = LLM(
        model=TARGET_MODEL,
        speculative_config={
            "method": "dflash",
            "model": DRAFT_MODEL,
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            # A DFlash draft shards like its target.
            "draft_tensor_parallel_size": TP_SIZE,
        },
        tensor_parallel_size=TP_SIZE,
        decode_context_parallel_size=dcp_size,
        # A draft layer under DCP shares the target's single KV cache group.
        # Set on both runs so they differ only in DCP.
        disable_hybrid_kv_cache_manager=True,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_seqs=NUM_PROMPTS,
        gpu_memory_utilization=0.6,
        disable_log_stats=False,
        seed=0,
    )
    try:
        outputs = llm.generate(
            _prompts(),
            SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True),
        )
        texts = [output.outputs[0].text for output in outputs]
        num_draft = num_accepted = 0.0
        for metric in llm.get_metrics():
            if metric.name == SPEC_DRAFT_METRIC:
                assert isinstance(metric, Counter)
                num_draft += metric.value
            elif metric.name == SPEC_ACCEPTED_METRIC:
                assert isinstance(metric, Counter)
                num_accepted += metric.value
    finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        cleanup_dist_env_and_memory()
    return texts, num_draft, num_accepted


def _modal(texts: list[str]) -> str:
    """The most common text over the identical prompts. On TPU a near-tie
    argmax can flip one row of a batch, so rows are not compared one by one."""
    return collections.Counter(texts).most_common(1)[0][0]


@pytest.mark.timeout(3600)
def test_dflash_draft_at_dcp2_matches_dcp1(
    monkeypatch: pytest.MonkeyPatch, local_tpu_chip_count: int
):
    if local_tpu_chip_count < TP_SIZE:
        pytest.skip(f"needs {TP_SIZE} chips for TP {TP_SIZE} x DCP {DCP_SIZE}")
    from tpu_release import wait_for_tpu_release

    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    ref_texts, ref_draft, ref_accepted = _run(dcp_size=1)
    wait_for_tpu_release()
    dcp_texts, dcp_draft, dcp_accepted = _run(dcp_size=DCP_SIZE)
    wait_for_tpu_release()

    print(f"DCP 1: {ref_accepted:.0f}/{ref_draft:.0f} draft tokens accepted")
    print(f"DCP {DCP_SIZE}: {dcp_accepted:.0f}/{dcp_draft:.0f} accepted")
    print(f"DCP 1 text: {_modal(ref_texts)!r}")
    print(f"DCP {DCP_SIZE} text: {_modal(dcp_texts)!r}")

    assert ref_draft > 0 and dcp_draft > 0, "no draft tokens were proposed"
    assert ref_accepted > 0, "the DCP 1 reference accepted no draft tokens"
    assert _modal(dcp_texts) == _modal(ref_texts)
    assert dcp_accepted >= MIN_ACCEPTED_RATIO * ref_accepted, (
        f"DCP {DCP_SIZE} accepted {dcp_accepted:.0f} draft tokens, DCP 1 "
        f"accepted {ref_accepted:.0f}: the draft proposes different tokens "
        "under DCP"
    )
