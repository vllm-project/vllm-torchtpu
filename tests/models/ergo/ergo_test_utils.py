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
"""Shared pieces of the Ergo tests: the released config, checkpoint-layout
tensors and per-route references."""

import torch

from vllm_torchtpu.models.ergo import ops
from vllm_torchtpu.models.ergo.hf_config import ErgoConfig

BF16, FP32, FP8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn

# config.json of Amazon-FMR/Ergo-mxfp8 (revision b6194d88).
RELEASED_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "bos_token_id": 2,
    "eos_token_id": 1,
    "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 128,
    "hidden_size": 8192,
    "intermediate_size": 4096,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "model_flavor": "55b",
    "model_type": "ergo",
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 4096,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "quantization_config": {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
    },
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192,
    "source_tp_size": 1,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}


def hf_config(**overrides) -> ErgoConfig:
    fields = {k: v for k, v in RELEASED_CONFIG.items() if k != "architectures"}
    return ErgoConfig(**{**fields, **overrides})


def dequant(weight: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Checkpoint-layout `[..., out, in]` MXFP8 to FP32."""
    scale = torch.exp2(scale_u8.float() - 127.0)
    return weight.float() * scale.repeat_interleave(ops.MXFP8_BLOCK, dim=-1)


def random_experts(num_experts: int, hidden: int, inter: int, seed: int = 0):
    """Checkpoint-layout MXFP8 experts: E4M3 `[E, out, in]` weights, E8M0
    scale bytes near 2**-6 and positive output norm weights."""
    gen = torch.Generator().manual_seed(seed)

    def weight(*shape):
        return (torch.randn(shape, generator=gen) * 64).clamp(-448, 448).to(FP8)

    def scale(*shape):
        return torch.randint(118, 124, shape, generator=gen, dtype=torch.uint8)

    block = ops.MXFP8_BLOCK
    return {
        "up_proj": weight(num_experts, inter, hidden),
        "up_proj_scale": scale(num_experts, inter, hidden // block),
        "down_proj": weight(num_experts, hidden, inter),
        "down_proj_scale": scale(num_experts, hidden, inter // block),
        "expert_output_norm.scale": torch.rand(num_experts, hidden, generator=gen)
        + 0.5,
    }


def experts_of(tensors: dict, prefix: str) -> dict:
    """The routed-expert tensors of one MoE layer of a checkpoint."""
    names = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")
    return {
        name: tensors[f"{prefix}.{name}"]
        for name in (*names, "expert_output_norm.scale")
    }


def reference_moe_routed(x, experts, ids, weights, eps):
    """Plain per-route Ergo routed experts from checkpoint-layout tensors
    (`random_experts`, `experts_of`), in float64 with the BF16 roundings."""
    w13 = dequant(experts["up_proj"], experts["up_proj_scale"])
    w2 = dequant(experts["down_proj"], experts["down_proj_scale"])
    norm_scale = experts["expert_output_norm.scale"]
    out = torch.zeros(x.shape, dtype=torch.float64)
    xq = ops.mxfp8_quant_dequant(x).double()
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            h = (xq[t] @ w13[e].double().T).to(BF16)
            a = ops.mxfp8_quant_dequant(torch.relu(h.double()).square().to(BF16))
            y = (a.double() @ w2[e].double().T).to(BF16).double()
            route = y / torch.sqrt(y.square().mean() + eps) * norm_scale[e].double()
            out[t] += float(weights[t, k]) * route.to(BF16).double()
    return out


def assert_bf16_close(got: torch.Tensor, expected: torch.Tensor) -> None:
    """Within a few BF16 steps of the reference (the top-k sum order differs)."""
    expected = expected.double()
    tol = 4 * 2**-8 * expected.abs().amax(-1, keepdim=True)
    assert ((got.double() - expected).abs() <= tol).all()
