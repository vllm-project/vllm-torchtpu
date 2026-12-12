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
"""A tiny random looped Inkling2 checkpoint in the released (TML-native)
format.

Torch only, so both the repo's venv and ``make_hf_reference.py`` (which needs
a transformers with Inkling2) build the identical tensors from a seed. The
experts are NVFP4 (layers 0-6) and MXFP8 (layer 7), with values exactly
representable in bf16, so ``dequantized_experts`` gives transformers the very
weights the TPU model decodes.
"""

from __future__ import annotations

import hashlib

import torch

BF16, FP32 = torch.bfloat16, torch.float32

# `text_config` fields, as the released config.json names them.
# The loop core [2, 6) is two attention-residual blocks run three times, as
# Mini's [6, 18); layer 3 is a global core layer.
TINY_TEXT_CONFIG = dict(
    vocab_size=512,
    unpadded_vocab_size=500,
    hidden_size=128,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=32,
    d_rel=4,
    rel_extent=8,
    local_layer_ids=[0, 1, 2, 4, 6],
    sliding_window_size=8,
    sconv_kernel_size=4,
    rms_norm_eps=1e-6,
    log_scaling_n_floor=4,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=3.0,
    rel_l2_clip_threshold=1.0,
    n_layers_per_attn_res_block=2,
    n_routed_experts=8,
    num_experts_per_tok=2,
    intermediate_size=128,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    route_scale=8.0,
    use_gate_bias=True,
    final_logit_softcapping=30.0,
    loop_config=dict(
        core_start=2, core_end=6, num_passes=3, gate_rank=16, is_varloop=False
    ),
)
MXFP8_LAYERS = (7,)
SEED = 1234
NVFP4_BLOCK, MXFP8_BLOCK = 16, 32
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_VALUES += tuple(-v for v in E2M1_VALUES)


def hf_quant_config(
    config: dict = TINY_TEXT_CONFIG, mxfp8_layers: tuple[int, ...] = MXFP8_LAYERS
) -> dict:
    """The checkpoint's hf_quant_config.json, reduced to what the model reads."""
    experts = {
        fmt: [
            f"model.llm.layers.{i}.mlp.experts.{w}_weight"
            for i in range(config["num_hidden_layers"])
            if (i in mxfp8_layers) == (fmt == "mxfp8")
            for w in ("w13", "w2")
        ]
        for fmt in ("nvfp4", "mxfp8")
    }
    return {
        "quant_method": "inkling2",
        "model": {
            "parameter_groups": [
                {"compute_dtype": fmt, "tensors": names}
                for fmt, names in experts.items()
            ]
        },
    }


def decode_nvfp4(
    codes: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """float64 ``[E, N, K]`` of packed e2m1 ``codes`` ``[E, N, K/2]`` (even
    element in the low nibble), e4m3 ``scale`` per 16 and ``amax / den``."""
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float64)
    codes = codes.long()
    values = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).flatten(-2)
    values = values.unflatten(-1, (-1, NVFP4_BLOCK)) * scale.double()[..., None]
    factor = amax.double() / denominator.double()
    return values.flatten(-2) * factor[:, None, None]


def decode_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """float64 ``[E, N, K]`` of e4m3 ``weight`` with one ue8m0 scale per 32."""
    values = weight.double().unflatten(-1, (-1, MXFP8_BLOCK))
    return (values * torch.exp2(scale.double() - 127)[..., None]).flatten(-2)


_DENOMINATOR = 6.0 * 448.0


def checkpoint_layout(
    config: dict = TINY_TEXT_CONFIG, mxfp8_layers: tuple[int, ...] = MXFP8_LAYERS
) -> list[tuple[str, tuple[int, ...], torch.dtype, str]]:
    """``(name, shape, dtype, kind)`` of every text-model tensor of a
    checkpoint with ``config``; ``kind`` says how ``make_checkpoint`` fills it."""
    c = config
    hidden, vocab, kernel = c["hidden_size"], c["vocab_size"], c["sconv_kernel_size"]
    experts, inter, d_rel = c["n_routed_experts"], c["intermediate_size"], c["d_rel"]
    loop = c.get("loop_config")
    e4m3, u8 = torch.float8_e4m3fn, torch.uint8
    layout = [
        ("model.llm.embed.weight", (vocab, hidden), BF16, "embed"),
        ("model.llm.embed_norm.weight", (hidden,), BF16, "gain"),
        ("model.llm.norm.weight", (hidden,), BF16, "gain"),
        ("model.llm.unembed.weight", (vocab, hidden), BF16, "linear"),
        ("model.llm.attn_res.output_query", (hidden,), FP32, "query"),
    ]
    for i in range(c["num_hidden_layers"]):
        local = i in c["local_layer_ids"]
        heads = c["swa_num_attention_heads"] if local else c["num_attention_heads"]
        kv = c["swa_num_key_value_heads"] if local else c["num_key_value_heads"]
        dim = c["swa_head_dim"] if local else c["head_dim"]
        p = f"model.llm.layers.{i}."
        layer = [
            ("attn.wq_du.weight", (heads * dim, hidden), BF16, "linear"),
            ("attn.wk_dv.weight", (kv * dim, hidden), BF16, "linear"),
            ("attn.wv_dv.weight", (kv * dim, hidden), BF16, "linear"),
            ("attn.wr_du.weight", (heads * d_rel, hidden), BF16, "linear"),
            ("attn.wo_ud.weight", (hidden, heads * dim), BF16, "linear"),
            ("attn.gate_attn.weight", (heads * dim, hidden), BF16, "linear"),
            ("attn.attn_sink_proj.weight", (heads, hidden), BF16, "linear"),
            ("attn.q_l2_clip.scale", (heads, dim), BF16, "gain"),
            ("attn.rel_l2_clip.scale", (heads, d_rel), BF16, "gain"),
            ("attn.rel_logits_proj.proj", (d_rel, c["rel_extent"]), BF16, "embed"),
            ("attn_sconv.weight", (hidden, 1, kernel), BF16, "conv"),
            ("mlp_sconv.weight", (hidden, 1, kernel), BF16, "conv"),
            ("mlp_norm.weight", (hidden,), BF16, "gain"),
            ("mlp.gate.weight", (experts, hidden), BF16, "linear"),
            ("mlp.gate.bias", (experts,), FP32, "linear"),
        ]
        for proj in ("k", "v"):
            if local:
                layer.append(
                    (f"attn.{proj}_sconv.weight", (kv * dim, 1, kernel), BF16, "conv")
                )
            else:
                layer += [
                    (f"attn.{proj}_sconv.static_w", (kernel, kv * dim), BF16, "conv"),
                    (
                        f"attn.{proj}_sconv.weight_proj",
                        (kv * kernel, hidden),
                        BF16,
                        "linear",
                    ),
                ]
        norms = (
            ["attn_norm"] if local else ["q_input_norm", "k_input_norm", "v_input_norm"]
        )
        layer += [(f"{norm}.weight", (hidden,), BF16, "gain") for norm in norms]
        for name, rows, cols in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
            w = f"mlp.experts.{name}_weight"
            if i in mxfp8_layers:
                layer += [
                    (w, (experts, rows, cols), e4m3, "e4m3"),
                    (f"{w}_scale", (experts, rows, cols // MXFP8_BLOCK), u8, "ue8m0"),
                ]
            else:
                layer += [
                    (w, (experts, rows, cols // 2), u8, "e2m1"),
                    (f"{w}_scale", (experts, rows, cols // NVFP4_BLOCK), e4m3, "scale"),
                    (f"{w}_amax", (experts,), FP32, "amax"),
                    (f"{w}_outer_scale_denominator", (1,), FP32, "denominator"),
                ]
        if loop is not None and loop["core_start"] <= i < loop["core_end"]:
            rank = loop["gate_rank"]
            gate_shapes = {
                "down_weight": (rank, 2 * hidden),
                "forget_weight": (hidden, rank),
                "gain_weight": (hidden, rank),
            }
            layer += [
                (f"controllers.{message}.{name}", shape, BF16, "linear")
                for message in ("attn", "k", "v", "mlp")
                for name, shape in gate_shapes.items()
            ]
        layout += [(p + name, shape, dtype, kind) for name, shape, dtype, kind in layer]
        layout.append((f"model.llm.attn_res.mlp_queries.{i}", (hidden,), FP32, "query"))
        if i:
            shape = (hidden,) if local else (3, hidden)
            layout.append(
                (f"model.llm.attn_res.attn_queries.{i - 1}", shape, FP32, "query")
            )
    num_core = 0 if loop is None else loop["core_end"] - loop["core_start"]
    for name in ("queries", "kv_queries") if num_core else ():
        layout.append(
            (
                f"model.llm.middle_cycle_cross_pass_{name}",
                (2 * num_core, hidden),
                FP32,
                "query",
            )
        )
    return layout


def _fill(gen: torch.Generator, kind: str, shape, dtype) -> torch.Tensor:
    if kind == "e2m1":
        return torch.randint(0, 256, shape, generator=gen).to(dtype)
    if kind == "ue8m0":
        return torch.randint(121, 124, shape, generator=gen).to(dtype)
    if kind == "scale":
        # Normal e4m3 numbers, so products with e2m1 stay bf16-exact.
        return (0.5 + 1.5 * torch.rand(shape, generator=gen)).to(dtype)
    if kind == "amax":
        # amax / denominator is a power of two.
        exponent = torch.randint(5, 8, shape, generator=gen).double()
        return (_DENOMINATOR * torch.exp2(-exponent)).to(dtype)
    if kind == "denominator":
        return torch.full(shape, _DENOMINATOR, dtype=dtype)
    scale = {"embed": 1.0, "query": 1.0, "e4m3": 1.0, "linear": 0.1, "conv": 0.3}
    if kind == "gain":
        return (1 + 0.1 * torch.randn(shape, generator=gen)).to(dtype)
    return (scale[kind] * torch.randn(shape, generator=gen)).to(dtype)


def make_checkpoint(
    config: dict = TINY_TEXT_CONFIG, mxfp8_layers: tuple[int, ...] = MXFP8_LAYERS
) -> dict[str, torch.Tensor]:
    """The text model's random tensors under the released checkpoint's names."""
    gen = torch.Generator().manual_seed(SEED)
    return {
        name: _fill(gen, kind, shape, dtype)
        for name, shape, dtype, kind in checkpoint_layout(config, mxfp8_layers)
    }


def dequantized_experts(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``tensors`` with every expert weight decoded to (exact) bf16, keeping
    the checkpoint's w13 row interleaving."""
    out = {}
    for name, tensor in tensors.items():
        if ".mlp.experts." not in name:
            out[name] = tensor
        elif name.endswith(("w13_weight", "w2_weight")):
            if tensor.dtype == torch.uint8:
                decoded = decode_nvfp4(
                    tensor,
                    tensors[f"{name}_scale"],
                    tensors[f"{name}_amax"],
                    tensors[f"{name}_outer_scale_denominator"],
                )
            else:
                decoded = decode_mxfp8(tensor, tensors[f"{name}_scale"])
            out[name] = decoded.to(BF16)
            assert torch.equal(out[name].double(), decoded), name
    return out


def digest(tensors: dict[str, torch.Tensor]) -> str:
    """sha256 over the names and bytes, to catch an RNG mismatch between envs."""
    sha = hashlib.sha256()
    for name in sorted(tensors):
        sha.update(name.encode())
        sha.update(tensors[name].contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()
