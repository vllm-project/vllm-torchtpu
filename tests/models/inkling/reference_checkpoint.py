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
"""A tiny random Inkling checkpoint in the released format.

Torch only, so both the repo's venv and ``make_hf_reference.py`` (which needs
a transformers with Inkling's fp32 router) build the identical tensors from a
seed. Layer 0 has a dense MLP, layer 1 bf16 routed experts (excluded from
quantization, as layer 2 of the release) and layers 2-3 ModelOpt NVFP4 ones,
with values exactly representable in bf16, so ``dequantized_experts`` gives
transformers the very weights the TPU model decodes. Layer 2 is global.
"""

from __future__ import annotations

import hashlib

import torch

BF16, FP32 = torch.bfloat16, torch.float32

# `text_config` fields, as the released config.json names them.
TINY_TEXT_CONFIG = dict(
    vocab_size=512,
    unpadded_vocab_size=500,
    hidden_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=32,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=32,
    d_rel=4,
    rel_extent=16,
    local_layer_ids=[0, 1, 3],
    sliding_window_size=8,
    sconv_kernel_size=4,
    use_sconv=True,
    use_embed_norm=True,
    rms_norm_eps=1e-6,
    # Low enough that the 24-token prompt reaches tau > 1.
    log_scaling_n_floor=8,
    log_scaling_alpha=0.1,
    dense_mlp_idx=1,
    dense_intermediate_size=256,
    intermediate_size=128,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=2,
    shared_expert_sink=True,
    route_scale=8.0,
    use_gate_bias=True,
    gate_activation="sigmoid",
    norm_after_topk=True,
    use_global_scale=True,
    logits_mup_width_multiplier=24.0,
    final_logit_softcapping=None,
)
BF16_EXPERT_LAYERS = (1,)
SEED = 1234
NVFP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_VALUES += tuple(-v for v in E2M1_VALUES)


def hf_quant_config(
    config: dict = TINY_TEXT_CONFIG, bf16_expert_layers=BF16_EXPERT_LAYERS
) -> dict:
    """The checkpoint's hf_quant_config.json: ModelOpt NVFP4, everything but
    the routed experts of the other layers excluded."""
    exclude = ["model.llm.embed", "model.llm.embed_norm", "model.llm.norm"]
    exclude.append("model.llm.unembed")
    for i in range(config["num_hidden_layers"]):
        p = f"model.llm.layers.{i}."
        exclude += [p + m for m in ("attn", "attn_norm", "attn_sconv", "mlp_norm")]
        exclude.append(p + "mlp_sconv")
        if i < config["dense_mlp_idx"]:
            exclude += [p + m for m in ("mlp.global_scale", "mlp.w13_dn", "mlp.w2_md")]
        else:
            exclude += [p + "mlp.gate", p + "mlp.shared_experts"]
            if i in bf16_expert_layers:
                exclude.append(p + "mlp.experts")
    return {
        "quantization": {
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": "none",
            "group_size": NVFP4_BLOCK,
            "exclude_modules": exclude,
        }
    }


def decode_nvfp4(
    codes: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor
) -> torch.Tensor:
    """float64 ``[E, N, K]`` of packed e2m1 ``codes`` ``[E, N, K/2]`` (even
    element in the low nibble), e4m3 ``scale`` per 16 and per-expert
    ``scale2``."""
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float64)
    codes = codes.long()
    values = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).flatten(-2)
    values = values.unflatten(-1, (-1, NVFP4_BLOCK)) * scale.double()[..., None]
    return values.flatten(-2) * scale2.double()[:, None, None]


def checkpoint_layout(
    config: dict = TINY_TEXT_CONFIG, bf16_expert_layers=BF16_EXPERT_LAYERS
) -> list[tuple[str, tuple[int, ...], torch.dtype, str]]:
    """``(name, shape, dtype, kind)`` of every text-model tensor of a
    checkpoint with ``config``; ``kind`` says how ``make_checkpoint`` fills it."""
    c = config
    hidden, vocab, kernel = c["hidden_size"], c["vocab_size"], c["sconv_kernel_size"]
    experts, inter, d_rel = c["n_routed_experts"], c["intermediate_size"], c["d_rel"]
    shared = c["n_shared_experts"]
    e4m3, u8, i64 = torch.float8_e4m3fn, torch.uint8, torch.int64
    layout = [
        ("model.llm.embed.weight", (vocab, hidden), BF16, "embed"),
        ("model.llm.embed_norm.weight", (hidden,), BF16, "gain"),
        ("model.llm.norm.weight", (hidden,), BF16, "gain"),
        ("model.llm.unembed.weight", (vocab, hidden), BF16, "linear"),
    ]
    for i in range(c["num_hidden_layers"]):
        local = i in c["local_layer_ids"]
        heads = c["swa_num_attention_heads"] if local else c["num_attention_heads"]
        kv = c["swa_num_key_value_heads"] if local else c["num_key_value_heads"]
        dim = c["swa_head_dim"] if local else c["head_dim"]
        extent = c["sliding_window_size"] if local else c["rel_extent"]
        p = f"model.llm.layers.{i}."
        layer = [
            ("attn.wq_du.weight", (heads * dim, hidden), BF16, "linear"),
            ("attn.wk_dv.weight", (kv * dim, hidden), BF16, "linear"),
            ("attn.wv_dv.weight", (kv * dim, hidden), BF16, "linear"),
            ("attn.wr_du.weight", (heads * d_rel, hidden), BF16, "linear"),
            ("attn.wo_ud.weight", (hidden, heads * dim), BF16, "linear"),
            ("attn.q_norm.weight", (dim,), BF16, "gain"),
            ("attn.k_norm.weight", (dim,), BF16, "gain"),
            ("attn.k_sconv.weight", (kv * dim, 1, kernel), BF16, "conv"),
            ("attn.v_sconv.weight", (kv * dim, 1, kernel), BF16, "conv"),
            ("attn.rel_logits_proj.proj", (d_rel, extent), BF16, "embed"),
            ("attn_norm.weight", (hidden,), BF16, "gain"),
            ("attn_sconv.weight", (hidden, 1, kernel), BF16, "conv"),
            ("mlp_norm.weight", (hidden,), BF16, "gain"),
            ("mlp_sconv.weight", (hidden, 1, kernel), BF16, "conv"),
        ]
        if i < c["dense_mlp_idx"]:
            dense = c["dense_intermediate_size"]
            layer += [
                ("mlp.w13_dn.weight", (2 * dense, hidden), BF16, "linear"),
                ("mlp.w2_md.weight", (hidden, dense), BF16, "linear"),
                ("mlp.global_scale", (1,), BF16, "gain"),
            ]
        else:
            layer += [
                ("mlp.gate.weight", (experts + shared, hidden), BF16, "linear"),
                ("mlp.gate.bias", (experts,), FP32, "linear"),
                ("mlp.gate.global_scale", (1,), FP32, "gain"),
                (
                    "mlp.shared_experts.shared_w13_weight",
                    (shared, 2 * inter, hidden),
                    BF16,
                    "linear",
                ),
                (
                    "mlp.shared_experts.shared_w2_weight",
                    (shared, hidden, inter),
                    BF16,
                    "linear",
                ),
            ]
            for name, rows, cols in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
                w = f"mlp.experts.{name}_weight"
                if i in bf16_expert_layers:
                    layer.append((w, (experts, rows, cols), BF16, "linear"))
                    continue
                layer += [
                    (w, (experts, rows, cols // 2), u8, "e2m1"),
                    (f"{w}.scale", (experts, rows, cols // NVFP4_BLOCK), e4m3, "scale"),
                    (f"{w}.scale2", (experts,), FP32, "scale2"),
                    (f"{w}.input_amax", (1,), BF16, "amax"),
                    (
                        f"{w}.original_shape",
                        (3,),
                        i64,
                        f"shape:{experts},{rows},{cols}",
                    ),
                ]
        layout += [(p + name, shape, dtype, kind) for name, shape, dtype, kind in layer]
    return layout


def _fill(gen: torch.Generator, kind: str, shape, dtype) -> torch.Tensor:
    if kind == "e2m1":
        return torch.randint(0, 256, shape, generator=gen).to(dtype)
    if kind == "scale":
        # Normal e4m3 numbers, so products with e2m1 stay bf16-exact.
        return (0.5 + 1.5 * torch.rand(shape, generator=gen)).to(dtype)
    if kind == "scale2":
        # Powers of two near ModelOpt's amax / (448 * 6).
        exponent = torch.randint(5, 8, shape, generator=gen).double()
        return torch.exp2(-exponent).to(dtype)
    if kind == "amax":
        return torch.full(shape, 3.5, dtype=dtype)
    if kind.startswith("shape:"):
        return torch.tensor([int(v) for v in kind[6:].split(",")], dtype=dtype)
    scale = {"embed": 1.0, "linear": 0.1, "conv": 0.3}
    if kind == "gain":
        return (1 + 0.1 * torch.randn(shape, generator=gen)).to(dtype)
    return (scale[kind] * torch.randn(shape, generator=gen)).to(dtype)


def make_checkpoint(
    config: dict = TINY_TEXT_CONFIG, bf16_expert_layers=BF16_EXPERT_LAYERS
) -> dict[str, torch.Tensor]:
    """The text model's random tensors under the released checkpoint's names."""
    gen = torch.Generator().manual_seed(SEED)
    return {
        name: _fill(gen, kind, shape, dtype)
        for name, shape, dtype, kind in checkpoint_layout(config, bf16_expert_layers)
    }


def dequantized_experts(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``tensors`` with every NVFP4 expert weight decoded to (exact) bf16 and
    its scales dropped, keeping the checkpoint's w13 row interleaving."""
    out = {}
    for name, tensor in tensors.items():
        if ".mlp.experts." in name and tensor.dtype == torch.uint8:
            decoded = decode_nvfp4(
                tensor, tensors[f"{name}.scale"], tensors[f"{name}.scale2"]
            )
            out[name] = decoded.to(BF16)
            assert torch.equal(out[name].double(), decoded), name
        elif ".mlp.experts." not in name or name.endswith("_weight"):
            out[name] = tensor
    return out


def digest(tensors: dict[str, torch.Tensor]) -> str:
    """sha256 over the names and bytes, to catch an RNG mismatch between envs."""
    sha = hashlib.sha256()
    for name in sorted(tensors):
        sha.update(name.encode())
        sha.update(tensors[name].contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()
