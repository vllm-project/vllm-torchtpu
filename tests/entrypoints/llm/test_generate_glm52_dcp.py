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
"""GLM-5.2 under decode context parallelism, end to end, with dummy weights.

A smoke test for vLLM upgrades: GLM-5.2's MLA DCP path leans on upstream
pieces (the model config hook that sets the DCP defaults, `MLAAttention`'s
weight processing, the q-replicate projection) that a vLLM bump can change
under it. Two such bumps broke it, one at startup and one in the decode
graph compile, neither visible in unit tests that stub upstream out.

The real GLM-5.2 config, cut to four layers that keep the production
pattern (three full indexers then a shared one; one dense MLP then MoE),
serves a few greedy tokens at TP 8 x DCP 8 and TP 4 x PCP 2 x DCP 8
(``USE_TPU_PCP_MANAGER=1``). Per PR: the FP8 checkpoint this repo serves,
with the model config's default (q-replicate on for pure DCP, off under
PCP). Nightly: the NVFP4 checkpoint, and q-replicate off on the bf16 one.
The weights are random, so only that it runs is checked, not what it says.

Run with: pytest tests/entrypoints/llm/test_generate_glm52_dcp.py -v
"""

from typing import Any

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
    get_kv_cache_shape,
)

pytestmark = pytest.mark.multichip

NUM_LAYERS = 4
HF_OVERRIDES = {
    "num_hidden_layers": NUM_LAYERS,
    "num_nextn_predict_layers": 0,
    # vLLM builds MoE from first_k_dense_replace and the indexer layout from
    # index_topk_pattern ("S" shares the previous layer's top-k).
    "first_k_dense_replace": 1,
    "index_topk_pattern": "FFFS",
}
EXPECTED_SKIP_TOPK = [False, False, False, True]
DCP_SIZE = 8
BLOCK_SIZE = 256
# The production interleave; one cycle is DCP_SIZE * INTERLEAVE positions.
INTERLEAVE = 4
# Long enough that every prompt spans several cycles, so each DCP rank owns
# keys and the decode merge combines all of them.
PROMPT_LEN = 80
NUM_PROMPTS = 4
MAX_TOKENS = 4


def _mla_runtime_state(model) -> list[dict[str, Any]]:
    """Runtime MLA and indexer state per MLA layer."""
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmMultiHeadLatentAttentionWrapper,
    )

    state = []
    for module in model.modules():
        if not isinstance(module, VllmMultiHeadLatentAttentionWrapper):
            continue
        impl = module.mla_attn.impl
        if module.indexer is not None and not module.skip_topk:
            indexer_op = module.indexer.indexer_op
            indexer_pcp_kv_gather: bool | None = bool(indexer_op.pcp_kv_gather)
            kv_cache = indexer_op.k_cache.kv_cache
            if isinstance(kv_cache, list):
                kv_cache = kv_cache[0]
            indexer_cache_tail: tuple[int, ...] | None = tuple(kv_cache.shape)[1:]
            indexer_head_dim: int | None = int(indexer_op.k_cache.head_dim)
        else:
            indexer_pcp_kv_gather = None
            indexer_cache_tail = None
            indexer_head_dim = None
        state.append(
            {
                "dcp_q_replicate": module.dcp_q_replicate,
                "is_sparse": module.is_sparse,
                "has_qrep_weights": module.mla_attn.W_UK_T_dcp_qrep is not None,
                "skip_topk": module.skip_topk,
                "mla_pcp_kv_gather": bool(impl.pcp_kv_gather),
                "mla_pcp_size": int(impl.pcp_size),
                "indexer_pcp_kv_gather": indexer_pcp_kv_gather,
                "indexer_cache_tail": indexer_cache_tail,
                "indexer_head_dim": indexer_head_dim,
            }
        )
    return state


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "model, tp_size, pcp_size, dcp_q_replicate, env",
    [
        # None leaves q-replicate to the GLM-5.2 config hook, which turns it on
        # for pure DCP and disables it when PCP is enabled.
        pytest.param("zai-org/GLM-5.2-FP8", 8, 1, None, {}, id="fp8"),
        pytest.param(
            "zai-org/GLM-5.2-FP8",
            4,
            2,
            None,
            {"USE_TPU_PCP_MANAGER": "1"},
            id="fp8-pcp2",
        ),
        # Block-512 MoE scales, as the NVFP4 nightly integration job serves.
        pytest.param(
            "nvidia/GLM-5.2-NVFP4",
            8,
            1,
            None,
            {"MOE_REQUANTIZE_BLOCK_SIZE": "512"},
            marks=pytest.mark.nightly,
            id="nvfp4",
        ),
        pytest.param(
            "zai-org/GLM-5.2",
            8,
            1,
            False,
            {},
            marks=pytest.mark.nightly,
            id="bf16-ag_q",
        ),
    ],
)
def test_glm52_dcp_generates(
    monkeypatch,
    local_tpu_chip_count: int,
    model: str,
    tp_size: int,
    pcp_size: int,
    dcp_q_replicate: bool | None,
    env: dict[str, str],
):
    world_size = tp_size * pcp_size
    if local_tpu_chip_count < world_size:
        pytest.skip(
            f"needs {world_size} chips for "
            f"TP {tp_size} x PCP {pcp_size} x DCP {DCP_SIZE}"
        )
    # The variable overrides dcp_q_replicate when set; leave the choice to it.
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    monkeypatch.delenv("USE_TPU_PCP_MANAGER", raising=False)
    monkeypatch.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    # apply_model sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # 8-worker PCP+DCP teardown can exceed the 5s default grace period; let
    # workers exit cleanly so /dev/vfio is released before the next test.
    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    pcp_enabled = pcp_size > 1
    q_replicate = (dcp_q_replicate is not False) and (pcp_size <= 1)

    llm = LLM(
        model=model,
        hf_overrides=HF_OVERRIDES,
        load_format="dummy",
        skip_tokenizer_init=True,
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=DCP_SIZE,
        cp_kv_cache_interleave_size=INTERLEAVE,
        dcp_q_replicate=dcp_q_replicate,
        enable_expert_parallel=True,
        block_size=BLOCK_SIZE,
        # The sparse MLA kernel reads an fp8 latent cache, as GLM-5.2 serves.
        kv_cache_dtype="fp8",
        max_model_len=1024,
        max_num_batched_tokens=512,
        max_num_seqs=NUM_PROMPTS,
        gpu_memory_utilization=0.6,
        seed=0,
    )
    prompts = [
        {"prompt_token_ids": [(7 * i + j) % 1000 + 100 for j in range(PROMPT_LEN)]}
        for i in range(NUM_PROMPTS)
    ]
    try:
        layers_per_rank = llm.apply_model(_mla_runtime_state)
        outputs = llm.generate(
            prompts,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True
            ),
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)
        del llm
        cleanup_dist_env_and_memory()

    # Both cases must prove which path they ran: a vLLM bump that drops
    # q-replicate or PCP+DCP routing silently would still generate on fallback.
    expected_indexer_layout = (
        KVLayout.HEAD_ALONG_SUBLANE if pcp_enabled else KVLayout.SEQ_ALONG_LANE
    )
    assert len(layers_per_rank) == world_size
    for layers in layers_per_rank:
        assert len(layers) == NUM_LAYERS
        assert [layer["skip_topk"] for layer in layers] == EXPECTED_SKIP_TOPK
        for layer in layers:
            assert layer["dcp_q_replicate"] == q_replicate
            assert layer["has_qrep_weights"] == (q_replicate and layer["is_sparse"])
            assert layer["mla_pcp_kv_gather"] == pcp_enabled
            assert layer["mla_pcp_size"] == pcp_size
            if not layer["skip_topk"]:
                assert layer["indexer_pcp_kv_gather"] == pcp_enabled
                assert layer["indexer_cache_tail"] is not None
                assert layer["indexer_head_dim"] is not None
                # apply_model serializes tuples via msgpack into lists.
                assert (
                    tuple(layer["indexer_cache_tail"])
                    == get_kv_cache_shape(
                        1,
                        BLOCK_SIZE,
                        layer["indexer_head_dim"],
                        kv_layout=expected_indexer_layout,
                    )[1:]
                )
        if q_replicate:
            assert any(layer["has_qrep_weights"] for layer in layers)

    assert len(outputs) == NUM_PROMPTS
    for output in outputs:
        assert len(output.outputs) == 1
        # One prefill and MAX_TOKENS - 1 decode steps each produced a token.
        assert len(output.outputs[0].token_ids) == MAX_TOKENS
