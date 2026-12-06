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
"""Holds an MLA engine's rope sites to one numerics, read at bind.

Every path that ropes an MLA layer's rows (the prefill forward, the decode's
stock forward, the decode prologue, the indexer and its fused q prep, the
drafter's KV-only prefill) keys on its owner's `_rope_neox_permuted`: set,
it runs the half-split helpers in mla_attention_op.py, which replay
`RotaryEmbedding.forward_static` in the activation dtype; unset, it calls the
rope module, which on this plugin is the out-of-tree `Tpu*` class rotating in
FP32 (layers/adapter/rotary_embedding.py). GLM-5.2's published numerics are
the bf16 `forward_static` ones, so a GLM-5.2 engine whose read is anything
else does not start; since both engines of a served leg must read that form,
a leg whose engines differ does not start either. The megakernel's rope is
its lane key's and is compared there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

GLM52_MODEL_TYPE = "glm_moe_dsa"
GLM52_EXPECTED = "bf16"

_OOT_ROPE_MODULE = "vllm_torchtpu.layers.adapter.rotary_embedding"
_OOT_FP32_FORWARDS = ("_rotary_forward_fp32", "_static_tier1_forward")
_DTYPE_NAMES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _dtype_name(dtype: torch.dtype) -> str:
    return _DTYPE_NAMES.get(dtype, str(dtype))


def module_numerics(rotary_emb: Any, dtype: torch.dtype) -> str:
    """The numerics a rope module's own forward rotates in, for activations of
    `dtype`."""
    if getattr(rotary_emb, "_in_graph_spec", None) is not None:
        return "in-graph"
    if isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
        return "deepseek-scaling"
    forward = type(rotary_emb).forward_native
    if (
        getattr(forward, "__module__", None) == _OOT_ROPE_MODULE
        and getattr(forward, "__name__", None) in _OOT_FP32_FORWARDS
    ):
        return "fp32"
    if isinstance(rotary_emb, RotaryEmbedding) and (
        forward is RotaryEmbedding.forward_native
    ):
        return _dtype_name(dtype)
    return type(rotary_emb).__name__


def site_numerics(owner: Any, rotary_emb: Any, dtype: torch.dtype) -> str | None:
    """The numerics of one rope site: the half-split helpers' where `owner`'s
    rope columns are permuted, else `rotary_emb`'s own; None without a rope."""
    if rotary_emb is None:
        return None
    if not getattr(owner, "_rope_neox_permuted", False):
        return module_numerics(rotary_emb, dtype)
    if getattr(rotary_emb, "_in_graph_spec", None) is not None:
        return "in-graph"
    if isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
        return "deepseek-scaling"
    return _dtype_name(dtype)


def read(
    models: Iterable[nn.Module | None], dtype: torch.dtype
) -> tuple[str | None, Counter[tuple[str, str]]]:
    """The one numerics every MLA and indexer rope site of `models` runs
    ("mixed" where they differ, None without a site), and the count of sites
    per (kind, numerics)."""
    from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
        VllmTPUMultiHeadLatentAttentionWrapper,
    )

    counts: Counter[tuple[str, str]] = Counter()
    seen: set[int] = set()
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            if id(module) in seen or not isinstance(
                module, VllmTPUMultiHeadLatentAttentionWrapper
            ):
                continue
            seen.add(id(module))
            sites = [("mla", module, module.rotary_emb)]
            indexer = getattr(module, "indexer", None)
            if indexer is not None:
                sites.append(
                    ("indexer", indexer, getattr(module, "indexer_rope_emb", None))
                )
            for kind, owner, rope in sites:
                numerics = site_numerics(owner, rope, dtype)
                if numerics is not None:
                    counts[(kind, numerics)] += 1
    forms = {numerics for _, numerics in counts}
    if not forms:
        return None, counts
    return (forms.pop() if len(forms) == 1 else "mixed"), counts


def check(
    model: nn.Module, draft_model: nn.Module | None, model_config: Any
) -> str | None:
    """Logs the engine's rope numerics as read / expected with the permute
    switches, and returns the line; a GLM-5.2 engine whose read is not
    `GLM52_EXPECTED` raises. Nothing for an engine without MLA rope."""
    numerics, counts = read((model, draft_model), model_config.dtype)
    if numerics is None:
        return None
    is_glm = getattr(model_config.hf_config, "model_type", None) == GLM52_MODEL_TYPE
    expected = GLM52_EXPECTED if is_glm else "-"
    sites = ", ".join(
        f"{kind} {form} x{n}" for (kind, form), n in sorted(counts.items())
    )
    line = (
        f"Rope numerics: read {numerics} / expected {expected} "
        f"(TPU_MLA_ROPE_NEOX_PERMUTE={int(envs.TPU_MLA_ROPE_NEOX_PERMUTE)}, "
        f"TPU_INDEXER_ROPE_NEOX_PERMUTE={int(envs.TPU_INDEXER_ROPE_NEOX_PERMUTE)}; "
        f"{sites})"
    )
    logger.info("%s", line)
    if is_glm and numerics != GLM52_EXPECTED:
        raise RuntimeError(
            f"{line}: a GLM-5.2 engine ropes every row in its published "
            f"{GLM52_EXPECTED} numerics; this engine does not start"
        )
    return line
