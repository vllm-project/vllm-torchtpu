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
"""OLMo 3.5 end to end on a tiny config: generation on each KV layout with
dummy weights in both the `olmo35` and Ai2's `olmo3moe` config formats, and a
prefix-cache hit on the unified pool with random weights in Ai2's format. The
prompts are token ids, so no tokenizer is needed."""

import json
import math
import os

import pytest
import torch
from safetensors.torch import save_file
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


def _random_ai2_checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random weights for `_AI2_CONFIG` under Ai2's tensor names.

    Unlike the dummy loader's near-zero weights, which make the KDA state
    halve at every token, the projections are fan-in scaled and A_log is -5,
    so the state keeps most of itself over a few hundred tokens. The
    attention output projection is zero: the tokens depend on earlier tokens
    only through the KDA layers' state.
    """
    c = _AI2_CONFIG
    gen = torch.Generator().manual_seed(seed)
    hidden, vocab = c["hidden_size"], c["vocab_size"]
    heads, dk, dv = (
        c["linear_num_key_heads"],
        c["linear_key_head_dim"],
        c["linear_value_head_dim"],
    )
    q_heads, kv_heads, head_dim = (
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    latent, experts = c["latent_moe_dim"], c["n_routed_experts"]

    def linear(out_features: int, in_features: int) -> torch.Tensor:
        w = torch.randn(out_features, in_features, generator=gen)
        return (w / math.sqrt(in_features)).to(torch.bfloat16)

    def ones(*shape: int) -> torch.Tensor:
        return torch.ones(*shape, dtype=torch.bfloat16)

    def mlp(prefix: str, inner: int, outer: int) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.gate_proj.weight": linear(inner, outer),
            f"{prefix}.up_proj.weight": linear(inner, outer),
            f"{prefix}.down_proj.weight": linear(outer, inner),
        }

    weights = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, generator=gen).to(
            torch.bfloat16
        ),
        "model.embed_norm.weight": ones(hidden),
        "model.norm.weight": ones(hidden),
        "lm_head.weight": linear(vocab, hidden),
    }
    for i, layer_type in enumerate(c["layer_types"]):
        p = f"model.layers.{i}"
        for norm in (
            "pre_attention",
            "post_attention",
            "pre_feedforward",
            "post_feedforward",
        ):
            weights[f"{p}.{norm}_layernorm.weight"] = ones(hidden)
        a = f"{p}.self_attn"
        if layer_type == "linear_attention":
            weights |= {
                f"{a}.q_proj.weight": linear(heads * dk, hidden),
                f"{a}.k_proj.weight": linear(heads * dk, hidden),
                f"{a}.v_proj.weight": linear(heads * dv, hidden),
                f"{a}.beta_proj.weight": linear(heads, hidden),
                f"{a}.f_proj_1.weight": linear(dv, hidden),
                f"{a}.f_proj_2.weight": linear(heads * dk, dv),
                f"{a}.g_proj_1.weight": linear(dv, hidden),
                f"{a}.g_proj_2.weight": linear(heads * dv, dv),
                f"{a}.g_proj_2.bias": torch.zeros(heads * dv, dtype=torch.bfloat16),
                f"{a}.A_log": torch.full((heads,), -5.0),
                f"{a}.dt_bias": torch.zeros(heads * dk),
                f"{a}.o_norm.weight": ones(dv),
                f"{a}.o_proj.weight": linear(hidden, heads * dv),
            }
            for name, channels in (
                ("q", heads * dk),
                ("k", heads * dk),
                ("v", heads * dv),
            ):
                weights[f"{a}.{name}_conv1d.weight"] = linear(channels, 4).reshape(
                    channels, 1, 4
                )
        else:
            weights |= {
                f"{a}.q_proj.weight": linear(q_heads * head_dim, hidden),
                f"{a}.k_proj.weight": linear(kv_heads * head_dim, hidden),
                f"{a}.v_proj.weight": linear(kv_heads * head_dim, hidden),
                f"{a}.g_proj.weight": linear(q_heads * head_dim, hidden),
                f"{a}.o_proj.weight": torch.zeros(
                    hidden, q_heads * head_dim, dtype=torch.bfloat16
                ),
                f"{a}.q_norm.weight": ones(q_heads, head_dim),
                f"{a}.k_norm.weight": ones(kv_heads, head_dim),
                f"{a}.ssmax_scale": torch.ones(q_heads),
            }
        if i in c["dense_layers_indices"]:
            weights |= mlp(f"{p}.mlp", c["dense_mlp_intermediate_size"], hidden)
            continue
        m = f"{p}.mlp"
        weights |= {
            f"{m}.router.gate.weight": linear(experts, hidden),
            f"{m}.latent_down_proj.weight": linear(latent, hidden),
            f"{m}.latent_up_proj.weight": linear(hidden, latent),
        }
        weights |= mlp(
            f"{m}.shared_expert", c["shared_expert_intermediate_size"], hidden
        )
        for e in range(experts):
            weights |= mlp(f"{m}.experts.{e}", c["moe_intermediate_size"], latent)
    return weights


@pytest.fixture(scope="module")
def random_olmo3moe(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The tiny model in Ai2's format with random weights on disk."""
    model_dir = tmp_path_factory.mktemp("random-olmo3moe")
    (model_dir / "config.json").write_text(json.dumps(_AI2_CONFIG))
    save_file(_random_ai2_checkpoint(), str(model_dir / "model.safetensors"))
    return str(model_dir)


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
def test_olmo35_generates_on_each_layout(monkeypatch, tiny_olmo35: str, compact: bool):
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


# TpuPlatform writes these into the parent process for a TP > 1 engine. Left
# behind, a 2-chip TORCH_TPU_TOPOLOGY breaks the next TP8 engine in the same
# pytest process ("Expected 2 worker addresses, got 8").
_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)


@pytest.fixture
def restore_tpu_launch_env():
    saved = {k: os.environ.get(k) for k in _TPU_LAUNCH_ENV_KEYS}
    for k in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES"):
        os.environ.pop(k, None)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.mark.timeout(1800)
# TP2 splits the KDA heads and replicates the single KV head.
@pytest.mark.parametrize(
    "tensor_parallel_size", [1, pytest.param(2, marks=pytest.mark.multichip)]
)
@pytest.mark.usefixtures("restore_tpu_launch_env")
def test_olmo35_prefix_cache_hit_matches_miss(
    monkeypatch, random_olmo3moe: str, tensor_parallel_size: int
):
    """On the default unified pool, a request that shares a prefix of a few
    state blocks with an earlier one resumes from the cached KDA state and
    must generate the same tokens as when it runs cold. Random weights keep
    the KDA state alive across the resume point, so a lost or wrong state
    changes the tokens; the last check proves that it does."""
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    llm = LLM(
        model=random_olmo3moe,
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
        resume = hit.num_cached_tokens
        assert 16 < resume <= len(shared)
        assert llm.reset_prefix_cache()
        miss = generate(shared + tail_b)
        # Another prefix that matches only in the last 16 tokens before the
        # resume point and after it. The three stacked 4-tap convs see 9 tokens
        # back and the attention output is zero, so it can change the tokens
        # only through the KDA recurrent state carried across the resume point.
        other = [(19 * j + 5) % 1000 + 10 for j in range(resume - 16)]
        assert llm.reset_prefix_cache()
        other_miss = generate(other + shared[resume - 16 :] + tail_b)
    finally:
        _shutdown(llm)

    assert miss.num_cached_tokens == 0
    assert len(hit.outputs[0].token_ids) == MAX_TOKENS
    assert list(hit.outputs[0].token_ids) == list(miss.outputs[0].token_ids)
    assert list(other_miss.outputs[0].token_ids) != list(miss.outputs[0].token_ids)
