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
"""Inkling's stacked routed-expert tensors into the TPU MoE methods.

The checkpoint stores each layer's routed experts stacked (``[E, ...]``) with
the w13 rows interleaved (row ``2j`` gate row ``j``, row ``2j + 1`` up row
``j``). Layers whose experts ModelOpt quantized (``hf_quant_config.json``
NVFP4, block 16) hold

    w13_weight               u8   [E, 2I, H/2]  two e2m1 codes per byte
    w13_weight.scale         e4m3 [E, 2I, H/16]
    w13_weight.scale2        f32  [E]           value = e2m1 * scale * scale2
    w13_weight.input_amax    bf16 [1]           activation amax (W4A4 only)
    w13_weight.original_shape i64 [3]           [E, 2I, H]

and the same for ``w2`` (``[E, H, I/2]``); excluded layers hold bf16
``w13_weight`` ``[E, 2I, H]`` and ``w2_weight`` ``[E, H, I]``. These are the
parameters of vLLM's ModelOpt NVFP4 MoE (``VllmNvfp4MoEMethod``, W4A16 on TPU)
and of the unquantized TPU MoE, which ``load_routed_expert_tensor`` fills
with this rank's experts and intermediate shard, w13 as [gate; up].
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.layers.adapter import moe_routing

NVFP4_BLOCK = 16
# ModelOpt's activation global scale is amax / (e4m3 max * e2m1 max).
_NVFP4_INPUT_SCALE_DENOMINATOR = 448.0 * 6.0


def experts_excluded(exclude_modules: Iterable[str], layer_id: int) -> bool:
    """Whether ModelOpt left this layer's routed experts in bf16.

    Matches the checkpoint name (``model.llm.layers.N.mlp.experts``) and
    the mapped one (``model.layers.N.mlp.experts``) alike."""
    suffix = f"layers.{layer_id}.mlp.experts"
    return any(m == suffix or m.endswith("." + suffix) for m in exclude_modules)


class _StackedExpertLoader:
    """One rank's part of a stacked ``[E, ...]`` checkpoint tensor.

    Keeps the rank's experts (expert parallelism, linear placement) and its
    intermediate shard (MoE tensor parallelism); ``elems_per_col`` is how many
    intermediate elements one stored column of w2 holds (2 for packed fp4, a
    block for a scale, 1 for bf16).
    """

    def __init__(self, layer: RoutedExperts) -> None:
        moe = layer.moe_config
        parallel = moe.moe_parallel_config
        self.num_experts = moe.num_local_experts
        self.expert_start = moe_routing.get_experts_start(layer) or 0
        self.intermediate = moe.intermediate_size_per_partition
        self.tp_rank = parallel.tp_rank

    def experts(self, loaded: torch.Tensor) -> torch.Tensor:
        return loaded.narrow(0, self.expert_start, self.num_experts)

    def w13(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        """Interleaved rows -> this rank's [gate; up] rows."""
        experts = self.experts(loaded)
        start = self.tp_rank * self.intermediate
        gate = experts[:, 0::2].narrow(1, start, self.intermediate)
        up = experts[:, 1::2].narrow(1, start, self.intermediate)
        _copy(param, torch.cat([gate, up], dim=1))

    def w2(self, param: torch.Tensor, loaded: torch.Tensor, elems_per_col: int) -> None:
        cols = self.intermediate // elems_per_col
        _copy(param, self.experts(loaded).narrow(2, self.tp_rank * cols, cols))


def _copy(param: torch.Tensor, value: torch.Tensor) -> None:
    if param.shape != value.shape or param.dtype != value.dtype:
        raise ValueError(
            f"Inkling expert tensor {tuple(value.shape)} {value.dtype} does not "
            f"fit the parameter {tuple(param.shape)} {param.dtype}."
        )
    param.data.copy_(value)


def load_routed_expert_tensor(
    layer: RoutedExperts, key: str, loaded: torch.Tensor
) -> list[str]:
    """Loads checkpoint tensor ``mlp.experts.<key>`` into ``layer``; returns
    the names of the parameters it filled."""
    loader = _StackedExpertLoader(layer)
    proj, _, field = key.partition(".")
    if proj not in ("w13_weight", "w2_weight"):
        raise ValueError(f"Unexpected Inkling expert tensor: {key}")
    w = proj.removesuffix("_weight")
    nvfp4 = layer.w13_weight.dtype == torch.uint8
    if field == "original_shape":
        # The unpacked [E, N, K]; it carries nothing the packed tensors lack.
        if not loaded.is_meta:
            full = loader.intermediate * layer.moe_config.moe_parallel_config.tp_size
            hidden = layer.moe_config.hidden_dim
            rows, cols = (2 * full, hidden) if w == "w13" else (hidden, full)
            expected = [layer.global_num_experts, rows, cols]
            if loaded.tolist() != expected:
                raise ValueError(f"Inkling {key} is {loaded.tolist()}, not {expected}.")
        return []
    if not nvfp4 and field:
        raise ValueError(
            f"Inkling expert tensor {key} belongs to NVFP4 experts, but this "
            "layer's experts are bf16 (excluded in hf_quant_config.json)."
        )
    if field == "":
        name = f"{w}_weight"
        param = getattr(layer, name)
        if w == "w13":
            loader.w13(param, loaded)
        else:
            loader.w2(param, loaded, 2 if nvfp4 else 1)
    elif field == "scale":
        name = f"{w}_weight_scale"
        param = getattr(layer, name)
        if w == "w13":
            loader.w13(param, loaded)
        else:
            loader.w2(param, loaded, NVFP4_BLOCK)
    elif field == "scale2":
        # One global scale per expert; ModelOpt's w13 holds one per gate/up.
        name = f"{w}_weight_scale_2"
        param = getattr(layer, name)
        scale = loader.experts(loaded)
        if w == "w13":
            scale = scale[:, None].expand(-1, 2)
        _copy(param, scale.contiguous())
    elif field == "input_amax":
        name = f"{w}_input_scale"
        param = getattr(layer, name)
        if not loaded.is_meta:
            amax = float(loaded.float().max())
            param.data.fill_(amax / _NVFP4_INPUT_SCALE_DENOMINATOR)
    else:
        raise ValueError(f"Unexpected Inkling expert tensor: {key}")
    return [name]
