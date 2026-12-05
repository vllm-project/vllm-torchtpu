# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stock DeepSeek-V4.1 model's weights, shared with the program in place.

In the aggregate role the runner holds the stock v2 model (its prefill path)
with its load-time conversions applied, and the program reads the same device
arrays. :func:`collect` takes them per decoder layer, by name relative to the
layer, and checks the per-rank layout the program reads, so a change on the
stock side fails at load rather than in a kernel. At TP 8 with expert
parallelism and the GMM MoE, per rank:

* attention: ``fused_wqa_wkv`` replicated ([hidden, q_lora + head_dim]);
  ``wq_b`` / ``wo_a`` / ``wo_b`` sharded by heads and output groups; FP8 with
  one FP32 scale per output channel;
* the shared expert sharded on its intermediate (FP8, per-channel scales),
  the router replicated (BF16);
* the routed experts ``experts / tp`` whole experts per rank, FP4 E2M1 with
  one FP32 scale per 512 contraction rows and output column, the intermediate
  padded to a multiple of 512: ``w13`` [E, hidden / 2, 2 x inter] and ``w2``
  [E, inter / 2, hidden] ``uint8``, two FP4 values per byte along the
  contraction (row ``2 k`` in the low nibble), so four consecutive rows are
  one u32 word of eight contraction rows;
* the embedding and the head sharded on the vocabulary.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any

import torch

FP4_BLOCK = 512
Layout = dict[str, tuple[tuple[int, ...], torch.dtype]]


@dataclasses.dataclass(frozen=True)
class StockWeights:
    """The stock model's arrays: ``layers[i]`` maps names relative to decoder
    layer ``i`` (``attn.wq_b.weight``) to its parameters and buffers, ``top``
    names relative to the language model (``lm_head.weight``) to the rest."""

    layers: tuple[Mapping[str, torch.Tensor], ...]
    top: Mapping[str, torch.Tensor]


def layer_layout(text_config: Any, tp: int) -> Layout:
    """Each checked per-layer array's per-rank shape and dtype."""
    c = text_config
    hidden, heads, head_dim = c.hidden_size, c.num_attention_heads, c.head_dim
    groups, o_lora = c.o_groups, c.o_lora_rank
    experts, inter = c.n_routed_experts, c.moe_intermediate_size
    padded = -(-inter // FP4_BLOCK) * FP4_BLOCK
    local = experts // tp
    fp8, f32, u8 = torch.float8_e4m3fn, torch.float32, torch.uint8
    routed = "ffn.experts.routed_experts."
    return {
        "attn.fused_wqa_wkv.weight": ((hidden, c.q_lora_rank + head_dim), fp8),
        "attn.fused_wqa_wkv.weight_scale": ((c.q_lora_rank + head_dim,), f32),
        "attn.wq_b.weight": ((c.q_lora_rank, heads * head_dim // tp), fp8),
        "attn.wq_b.weight_scale": ((heads * head_dim // tp,), f32),
        "attn.wo_a.weight": ((heads * head_dim // tp, groups * o_lora // tp), fp8),
        "attn.wo_a.weight_scale": ((groups * o_lora // tp,), f32),
        "attn.wo_b.weight": ((groups * o_lora // tp, hidden), fp8),
        "attn.wo_b.weight_scale": ((hidden,), f32),
        "attn.attn_sink": ((heads // tp,), f32),
        "ffn.gate.weight": ((experts, hidden), torch.bfloat16),
        "ffn.shared_experts.gate_up_proj.weight": ((hidden, 2 * inter // tp), fp8),
        "ffn.shared_experts.down_proj.weight": ((inter // tp, hidden), fp8),
        routed + "w13_weight": ((local, hidden // 2, 2 * padded), u8),
        routed + "w2_weight": ((local, padded // 2, hidden), u8),
        routed + "w13_weight_scale": ((local, hidden // FP4_BLOCK, 1, 2 * padded), f32),
        routed + "w2_weight_scale": ((local, padded // FP4_BLOCK, 1, hidden), f32),
    }


def top_layout(text_config: Any, tp: int) -> Layout:
    rows = -(-text_config.vocab_size // tp)
    shape = (rows, text_config.hidden_size)
    return {
        "model.embed_tokens.weight": (shape, torch.bfloat16),
        "lm_head.weight": (shape, torch.bfloat16),
    }


def _arrays(module: torch.nn.Module, skip: str | None = None) -> dict:
    arrays: dict[str, torch.Tensor] = dict(module.named_parameters())
    arrays.update(module.named_buffers())
    if skip is not None:
        arrays = {k: v for k, v in arrays.items() if not k.startswith(skip)}
    return arrays


def _mismatches(where: str, arrays: Mapping[str, torch.Tensor], layout: Layout):
    for name, (shape, dtype) in layout.items():
        tensor = arrays.get(name)
        if tensor is None:
            yield f"{where}{name}: missing"
        elif tuple(tensor.shape) != shape or tensor.dtype != dtype:
            yield (
                f"{where}{name}: {tuple(tensor.shape)} {tensor.dtype}, "
                f"expected {shape} {dtype}"
            )


def language_model(model: Any) -> Any:
    """The text model of a multimodal ``model``, or the model itself."""
    return model.get_language_model() if hasattr(model, "get_language_model") else model


def collect(model: Any, text_config: Any, tp: int) -> StockWeights:
    """The stock ``model``'s :class:`StockWeights`, checked against
    :func:`layer_layout` and :func:`top_layout` (raises naming mismatches)."""
    language = language_model(model)
    layers = [_arrays(layer) for layer in language.model.layers]
    broadcast = getattr(language.model.layers[0], "hc_attn_fn_broadcast", None)
    if broadcast is not None:  # layer 0's fn summed over the hc copies (an attribute)
        layers[0]["hc_attn_fn_broadcast"] = broadcast
    top = _arrays(language, skip="model.layers.")
    expected = layer_layout(text_config, tp)
    problems = [
        problem
        for index, arrays in enumerate(layers)
        for problem in _mismatches(f"layers.{index}.", arrays, expected)
    ]
    problems += _mismatches("", top, top_layout(text_config, tp))
    if problems:
        raise NotImplementedError(
            "the stock DeepSeek-V4.1 weights are not in the layout the megakernel "
            "reads (TP 8, --enable-expert-parallel, moe gmm):\n  "
            + "\n  ".join(problems[:20])
        )
    return StockWeights(tuple(layers), top)


def _tensors(model: torch.nn.Module):
    """Every tensor the modules of ``model`` hold: parameters, buffers and
    plain attributes (derived tables, processed weights)."""
    for module in model.modules():
        yield from module._parameters.values()
        yield from module._buffers.values()
        yield from module.__dict__.values()


def empty(tensors: Iterable[torch.Tensor]) -> None:
    """Drop the memory of ``tensors`` in place (every alias drops it too)."""
    for tensor in tensors:
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)


def release(models: Iterable[torch.nn.Module], keep: Iterable[torch.Tensor]) -> int:
    """Empty every device tensor of the stock ``models`` but ``keep`` (the
    arrays the program reads in place): for a program that runs the prompts
    too, so that the stock forward never runs. In place: whoever else holds
    a tensor (tied modules, the rotary cache, :class:`StockWeights`) drops its
    memory too. Returns the bytes of the emptied tensors (one emptied through
    an alias counts again)."""
    kept = {id(t) for t in keep}
    released = 0
    for model in models:
        for tensor in _tensors(model):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type == "cpu"
                or id(tensor) in kept
            ):
                continue
            released += tensor.numel() * tensor.element_size()
            empty([tensor])
    return released
