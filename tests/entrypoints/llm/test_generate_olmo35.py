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
"""OLMo 3.5 end to end on a tiny config with dummy weights, in both the
`olmo35` and Ai2's `olmo3moe` config formats: default flags, and a prefix-cache
hit on the unified pool. The prompts are token ids, so no tokenizer is needed."""

import json
import math

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory

from vllm_torchtpu.models.olmo35.config import Olmo35Config

# LLM(...) starts the engine core in a spawned child that needs the chip, so
# this module is marked spawns_tpu_workers to run before in-process TPU tests
# (see tests/conftest.py::pytest_collection_modifyitems).
pytestmark = [pytest.mark.tpu_test, pytest.mark.spawns_tpu_workers]

NUM_PROMPTS = 4
MAX_TOKENS = 8
# Room for prompts a few state blocks long in the prefix-caching test.
APC_MAX_MODEL_LEN = 8192


# The small model in Ai2's release format (`model_type: olmo3moe`). The
# auto_map points at Ai2's remote code, which is not there: the registered
# config class must be used instead.
_AI2_CONFIG = {
    "architectures": ["Olmo3MoeForCausalLM"],
    "model_type": "olmo3moe",
    "auto_map": {
        "AutoConfig": "configuration_olmo3moe.Olmo3MoeConfig",
        "AutoModelForCausalLM": "modeling_olmo3moe.Olmo3MoeForCausalLM",
    },
    "vocab_size": 1024,
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 256,
    "linear_allow_neg_eigval": True,
    "dense_layers_indices": [0],
    "dense_mlp_intermediate_size": 1024,
    "shared_expert_intermediate_size": 256,
    "moe_intermediate_size": 256,
    "latent_moe_dim": 256,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "max_position_embeddings": APC_MAX_MODEL_LEN,
    "rms_norm_eps": 1e-6,
    "embed_scale": math.sqrt(512),
    "embed_norm": True,
    "use_peri_ln": True,
    "use_rope": False,
    "use_head_qk_norm": True,
    "qk_norm_per_head_gains": True,
    "scalable_softmax": True,
    "attention_gate_type": "elementwise",
    "sliding_window": 4096,
}


@pytest.fixture(scope="module", params=["olmo35", "olmo3moe"])
def tiny_olmo35(request, tmp_path_factory: pytest.TempPathFactory) -> str:
    model_dir = tmp_path_factory.mktemp(f"tiny-{request.param}")
    if request.param == "olmo3moe":
        (model_dir / "config.json").write_text(json.dumps(_AI2_CONFIG))
        return str(model_dir)
    config = Olmo35Config(
        vocab_size=1024,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        full_attention_interval=4,
        linear_num_heads=2,
        # Value heads twice as wide as key heads, as in OLMo 3.5.
        linear_key_head_dim=128,
        linear_value_head_dim=256,
        intermediate_size=1024,
        first_k_dense_replace=1,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        moe_latent_size=256,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=APC_MAX_MODEL_LEN,
        architectures=["Olmo35ForCausalLM"],
    )
    assert config.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    config.save_pretrained(model_dir)
    return str(model_dir)


@pytest.mark.timeout(1800)
# Default flags: the unified pool, prefix caching on (vLLM's default). With
# the compact layout the config hook turns prefix caching off.
@pytest.mark.parametrize("compact", [False, True], ids=["default", "compact"])
def test_olmo35_generates_with_default_flags(
    monkeypatch, tiny_olmo35: str, compact: bool
):
    if compact:
        monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    else:
        monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    llm = LLM(
        model=tiny_olmo35,
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=1024,
        max_num_seqs=NUM_PROMPTS,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.5,
        seed=0,
    )
    try:
        caching = llm.llm_engine.vllm_config.cache_config.enable_prefix_caching
        assert caching is (not compact)
        # Prompts of different lengths, so the batch mixes prefill lengths and
        # every request then decodes several steps.
        prompts = [
            {"prompt_token_ids": [(7 * i + j) % 1000 + 10 for j in range(40 + 9 * i)]}
            for i in range(NUM_PROMPTS)
        ]
        outputs = llm.generate(
            prompts,
            sampling_params=SamplingParams(
                temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True
            ),
        )
    finally:
        _shutdown(llm)

    assert len(outputs) == NUM_PROMPTS
    for output in outputs:
        token_ids = output.outputs[0].token_ids
        assert len(token_ids) == MAX_TOKENS
        assert all(0 <= t < 1024 for t in token_ids)


def _shutdown(llm: LLM) -> None:
    # Wait for the engine process to exit: the next engine in this session
    # needs the chip, and `del llm` alone does not wait for it.
    llm.llm_engine.engine_core.shutdown()
    del llm
    cleanup_dist_env_and_memory()


@pytest.mark.timeout(1800)
# TP2 splits the KDA heads and replicates the single KV head.
@pytest.mark.parametrize(
    "tensor_parallel_size", [1, pytest.param(2, marks=pytest.mark.multichip)]
)
def test_olmo35_prefix_cache_hit_matches_miss(
    monkeypatch, tiny_olmo35: str, tensor_parallel_size: int
):
    """On the default unified pool, a request that shares a prefix of a few
    state blocks with an earlier one resumes from the cached KDA state and
    must generate the same tokens as when it runs cold."""
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    llm = LLM(
        model=tiny_olmo35,
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=APC_MAX_MODEL_LEN,
        max_num_seqs=NUM_PROMPTS,
        max_num_batched_tokens=APC_MAX_MODEL_LEN,
        gpu_memory_utilization=0.5,
        enable_prefix_caching=True,
        tensor_parallel_size=tensor_parallel_size,
        seed=0,
    )
    try:
        assert llm.llm_engine.vllm_config.cache_config.enable_prefix_caching
        # Align mode caches the KDA state only at state-block boundaries (a
        # few hundred tokens for this config), so the shared prefix spans
        # several blocks.
        shared = [(11 * j) % 1000 + 10 for j in range(4000)]
        tail_a = [(13 * j) % 1000 + 10 for j in range(37)]
        tail_b = [(17 * j) % 1000 + 10 for j in range(53)]
        assert len(shared) + len(tail_b) + MAX_TOKENS <= APC_MAX_MODEL_LEN
        params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)

        def generate(token_ids):
            (output,) = llm.generate(
                [{"prompt_token_ids": token_ids}], sampling_params=params
            )
            return output

        assert generate(shared + tail_a).num_cached_tokens == 0
        hit = generate(shared + tail_b)
        assert llm.reset_prefix_cache()
        miss = generate(shared + tail_b)
    finally:
        _shutdown(llm)

    assert hit.num_cached_tokens > 0
    assert miss.num_cached_tokens == 0
    assert len(hit.outputs[0].token_ids) == MAX_TOKENS
    assert list(hit.outputs[0].token_ids) == list(miss.outputs[0].token_ids)
