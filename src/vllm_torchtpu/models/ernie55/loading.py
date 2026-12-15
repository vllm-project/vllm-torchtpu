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
"""Checkpoint name mapping and FP8 handling for ERNIE 5.5 weight loading.

The rules follow vLLM-ERNIE's ``ernie5_5_mapper`` / ``_hc_rules``, onto this
package's module names.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch import nn

# A shard id for a parameter filled by row blocks: (ROWS, block index).
ROWS = "rows"

Transform = Callable[[torch.Tensor], torch.Tensor] | None


def _transpose(weight: torch.Tensor) -> torch.Tensor:
    # mHC mixers are stored as [in, out].
    return weight.t()


# (checkpoint prefix within a layer, parameter prefix, shard id, transform);
# the first matching rule applies. A parameter prefix of None drops the tensor.
_LAYER_RULES: tuple[tuple[str, str | None, Any, Transform], ...] = (
    ("input_layernorm.", "attn_norm.", None, None),
    ("post_attention_layernorm.", "ffn_norm.", None, None),
    *(
        rule
        for ckpt, kind in (("self_attention", "attn"), ("mlp", "ffn"))
        for rule in (
            (
                f"{ckpt}_hyper_connection.mapping_proj.weight",
                f"hc_{kind}_fn",
                None,
                _transpose,
            ),
            (f"{ckpt}_hyper_connection.bias", f"hc_{kind}_base", None, None),
            (f"{ckpt}_hyper_connection.alpha_pre", f"hc_{kind}_scale", (ROWS, 0), None),
            (
                f"{ckpt}_hyper_connection.alpha_post",
                f"hc_{kind}_scale",
                (ROWS, 1),
                None,
            ),
            (f"{ckpt}_hyper_connection.alpha_res", f"hc_{kind}_scale", (ROWS, 2), None),
        )
    ),
    # FlashIndexer gates the indexer heads only when it is enabled; not served.
    ("self_attn.core_attention.indexer.linear_gate.", None, None, None),
    ("self_attn.core_attention.indexer.flashindexer_bias", None, None, None),
    ("self_attn.core_attention.softmax_offset", "attn.attn_sink", None, None),
    (
        "self_attn.core_attention.compressor.linear_wkv.",
        "attn.compressor.fused_wkv_wgate.",
        0,
        None,
    ),
    (
        "self_attn.core_attention.compressor.linear_wgate.",
        "attn.compressor.fused_wkv_wgate.",
        1,
        None,
    ),
    ("self_attn.core_attention.", "attn.", None, None),
    ("self_attn.gate_proj.", "attn.o_gate.", None, None),
    ("self_attn.vha_postmix_U", "attn.vha.U", None, None),
    ("self_attn.vha_postmix_V", "attn.vha.V", None, None),
    ("self_attn.q_layernorm.", "attn.q_norm.", None, None),
    ("self_attn.kv_layernorm.", "attn.kv_norm.", None, None),
    ("self_attn.linear_q_down_proj.", "attn.fused_wqa_wkv.", 0, None),
    ("self_attn.linear_kv_proj.", "attn.fused_wqa_wkv.", 1, None),
    ("self_attn.linear_q_up_proj.", "attn.wq_b.", None, None),
    (
        "self_attn.linear_o_group_proj_scale_inv",
        "attn.wo_a.weight_scale_inv",
        None,
        None,
    ),
    ("self_attn.linear_o_group_proj", "attn.wo_a.weight", None, None),
    ("self_attn.o_proj.", "attn.wo_b.", None, None),
    ("self_attn.q_a_proj.", "attn.fused_qkv_a_proj.", 0, None),
    ("self_attn.kv_a_proj_with_mqa.", "attn.fused_qkv_a_proj.", 1, None),
    ("self_attn.", "attn.", None, None),
    ("mlp.gate_proj.", "ffn.gate_up_proj.", 0, None),
    ("mlp.up_proj.", "ffn.gate_up_proj.", 1, None),
    ("mlp.down_proj.", "ffn.down_proj.", None, None),
    # The two split-feature routers share one [2E, H] gate.
    ("block_sparse_moe.gate.weight_1", "ffn.gate.weight", (ROWS, 1), None),
    ("block_sparse_moe.gate.weight", "ffn.gate.weight", (ROWS, 0), None),
    (
        "block_sparse_moe.shared_experts.w1.",
        "ffn.shared_experts.gate_up_proj.",
        0,
        None,
    ),
    (
        "block_sparse_moe.shared_experts.w3.",
        "ffn.shared_experts.gate_up_proj.",
        1,
        None,
    ),
    (
        "block_sparse_moe.shared_experts.w2.",
        "ffn.shared_experts.down_proj.",
        None,
        None,
    ),
    ("block_sparse_moe.", "ffn.", None, None),
)

_GLOBAL_RULES: dict[str, tuple[str, Transform]] = {
    "lm_head.weight": ("lm_head.weight", None),
    "model.embed_tokens.weight": ("model.embed_tokens.weight", None),
    "model.norm.weight": ("model.norm.weight", None),
    "model.lm_head.multimax_ranges": ("multimax_ranges", None),
    "model.lm_head.multimax_ts": ("multimax_ts", None),
    "model.mhc_contract.hc_head_fn": ("model.hc_head_fn", _transpose),
    "model.mhc_contract.hc_head_base": ("model.hc_head_base", None),
    "model.mhc_contract.hc_head_scale": ("model.hc_head_scale", None),
}

_LAYER_NAME = re.compile(r"model\.layers\.(\d+)\.(.*)")


def checkpoint_to_param(
    name: str, num_layers: int
) -> tuple[str, Any, Transform] | None:
    """``(parameter name, shard id, transform)`` of a checkpoint tensor, or
    None for a tensor TPU does not serve (the ``model.mtp`` DSpark draft, the
    FlashIndexer gates, layers past ``num_layers``).

    Raises:
        ValueError: an unknown tensor name.
    """
    if name.startswith("model.mtp."):
        return None
    if name in _GLOBAL_RULES:
        param, transform = _GLOBAL_RULES[name]
        return param, None, transform
    match = _LAYER_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Unknown ERNIE 5.5 checkpoint tensor {name!r}")
    layer, rest = int(match.group(1)), match.group(2)
    if layer >= num_layers:
        return None
    for ckpt, param, shard_id, transform in _LAYER_RULES:
        if rest.startswith(ckpt):
            if param is None:
                return None
            return (
                f"model.layers.{layer}.{param}{rest[len(ckpt) :]}",
                shard_id,
                transform,
            )
    raise ValueError(f"Unknown ERNIE 5.5 checkpoint tensor {name!r}")


def load_rows(param: nn.Parameter, weight: torch.Tensor, block: int) -> None:
    """``param[block * n : (block + 1) * n] = weight`` with ``n = len(weight)``."""
    rows = weight.reshape(-1, *param.shape[1:]).shape[0]
    param.data[block * rows : (block + 1) * rows].copy_(
        weight.reshape(rows, *param.shape[1:])
    )


def dequantize_block_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_size: tuple[int, int]
) -> torch.Tensor:
    """BF16 ``W[i, j] * scale_inv[i // bn, j // bk]`` (exact for the
    power-of-two scales of these checkpoints)."""
    rows, cols = weight.shape
    scale = (
        scale_inv.float()
        .repeat_interleave(block_size[0], dim=0)[:rows]
        .repeat_interleave(block_size[1], dim=1)[:, :cols]
    )
    return (weight.float() * scale).to(torch.bfloat16)


class Fp8Dequantizer:
    """Pairs a block-FP8 weight with its ``weight_scale_inv`` and yields it
    dequantized to BF16 when its parameter is not FP8 (has no scale of its
    own). Routed experts pass through."""

    _SCALE = ".weight_scale_inv"

    def __init__(
        self, params: dict[str, nn.Parameter], block_size: tuple[int, int] | None
    ) -> None:
        self.params = params
        self.block_size = block_size
        self.pending: dict[tuple[str, Any], dict[str, torch.Tensor]] = {}

    def _module(self, name: str, weight: torch.Tensor) -> str | None:
        """The module of an FP8 piece that needs dequantizing, else None."""
        if ".experts." in name:
            return None
        if name.endswith(self._SCALE):
            module = name.removesuffix(self._SCALE)
        elif name.endswith(".weight") and weight.dtype == torch.float8_e4m3fn:
            module = name.removesuffix(".weight")
        else:
            return None
        return None if f"{module}{self._SCALE}" in self.params else module

    def __call__(
        self, weights: Iterable[tuple[str, torch.Tensor, Any]]
    ) -> Iterator[tuple[str, torch.Tensor, Any]]:
        for name, weight, shard_id in weights:
            module = self._module(name, weight)
            if module is None:
                yield name, weight, shard_id
                continue
            entry = self.pending.setdefault((module, shard_id), {})
            entry["scale" if name.endswith(self._SCALE) else "weight"] = weight
            if len(entry) < 2:
                continue
            del self.pending[(module, shard_id)]
            if self.block_size is None:
                raise ValueError(
                    f"{module} is block-FP8 but the model has no FP8 block "
                    "quantization config"
                )
            yield (
                f"{module}.weight",
                dequantize_block_fp8(entry["weight"], entry["scale"], self.block_size),
                shard_id,
            )

    def check_drained(self) -> None:
        if self.pending:
            raise ValueError(
                "FP8 weights without their scale (or the reverse): "
                f"{sorted(m for m, _ in self.pending)}"
            )
