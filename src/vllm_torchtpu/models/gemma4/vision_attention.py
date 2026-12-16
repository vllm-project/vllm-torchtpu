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
"""Gemma 4: vision attention on the shared Pallas flash attention op.

vLLM builds Gemma 4's vision tower with ``AutoModel.from_config``, so it runs
Hugging Face's ``Gemma4VisionAttention`` (``transformers.models.gemma4``).
That layer computes attention through HF's attention interface with a dense
``[batch, 1, seq, seq]`` mask, which hides the patches each image is padded
with up to the batch's patch count; on TPU that is SDPA over the full mask.

This patch keeps HF's projections, Q/K/V norms and 2D RoPE as they are and
runs attention with the vision flash attention op shared by the other vision
encoders (``layers/adapter/vision_attention.py``). Padding patches, whose
``pixel_position_ids`` are ``(-1, -1)``, form their own segment, so real
patches never attend to them; attention reads ``[batch, seq]`` segment IDs
instead of the dense mask. Layers and inputs the op does not cover run HF's
``forward``.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm_torchtpu.layers.adapter.vision_attention import (
    flash_attention_with_padding_mask,
    get_vision_flash_op,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_ARCHITECTURE = "Gemma4ForConditionalGeneration"
_OP_ATTR = "_tpu_vision_flash_op"
_PATCHED_MARKER = "_tpu_vision_flash_attention_patched"
_orig_init: Callable[..., None] | None = None
_orig_forward: Callable[..., Any] | None = None
_apply_rope: Callable[..., torch.Tensor] | None = None


def _attach_op(attn) -> None:
    """Store the shared flash attention op on a layer the kernel can serve.

    ``jax_op`` cannot be built inside a ``torch.compile`` trace, so the op is
    fetched here, eagerly at model construction. A layer with fewer K/V heads
    than Q heads keeps HF's attention: the kernel needs equal head counts.
    """
    if attn.num_key_value_groups != 1:
        logger.warning_once(
            "Gemma 4 vision attention with %d query heads per K/V head keeps "
            "HF's attention: the flash attention kernel needs equal head counts.",
            attn.num_key_value_groups,
        )
        return
    object.__setattr__(attn, _OP_ATTR, get_vision_flash_op())


def _patched_init(self, *args, **kwargs) -> None:
    assert _orig_init is not None
    _orig_init(self, *args, **kwargs)
    _attach_op(self)


def _flash_eligible(attn, hidden_states, position_embeddings, position_ids) -> bool:
    """Per-call checks; static under tracing.

    HF's encoder always passes ``position_embeddings`` and ``position_ids``,
    which HF's forward needs too; the None checks narrow their types for the
    checks below. Patch positions with a batch of 1, which HF broadcasts over
    the images, keep HF's attention: segment IDs need one row per image.
    """
    return (
        not (attn.training and attn.attention_dropout)
        and position_embeddings is not None
        and position_ids is not None
        and hidden_states.dim() == 3
        and position_ids.dim() == 3
        and position_ids.shape[:2] == hidden_states.shape[:2]
    )


def _patched_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    **kwargs,
):
    assert _orig_forward is not None
    op = getattr(self, _OP_ATTR, None)
    if op is None or not _flash_eligible(
        self, hidden_states, position_embeddings, position_ids
    ):
        return _orig_forward(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
    # Checked by _flash_eligible.
    assert position_embeddings is not None and position_ids is not None
    assert _apply_rope is not None

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings

    # Q, K and V exactly as in Gemma4VisionAttention.forward of transformers
    # 5.22.2 (models/gemma4/modeling_gemma4.py); only the attention call below
    # differs.
    query_states = self.q_proj(hidden_states).view(hidden_shape)
    query_states = self.q_norm(query_states)
    query_states = _apply_rope(query_states, cos, sin, position_ids)
    query_states = query_states.transpose(1, 2)

    key_states = self.k_proj(hidden_states).view(hidden_shape)
    key_states = self.k_norm(key_states)
    key_states = _apply_rope(key_states, cos, sin, position_ids)
    key_states = key_states.transpose(1, 2)

    value_states = self.v_proj(hidden_states).view(hidden_shape)
    value_states = self.v_norm(value_states)
    value_states = value_states.transpose(1, 2)

    # Padding patches are (-1, -1), as in Gemma4VisionModel.forward.
    valid = (position_ids != -1).any(dim=-1)
    attn_output = flash_attention_with_padding_mask(
        op, query_states, key_states, value_states, valid, self.scaling
    )
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), None


setattr(_patched_forward, _PATCHED_MARKER, True)


def maybe_patch_gemma4_vision_flash_attention(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    """Run Gemma 4 vision attention with the shared vision flash attention op.

    Returns ``False`` for a missing or non-Gemma 4 config, so the hook stays
    eligible if a Gemma 4 model loads later.
    """
    global _orig_init, _orig_forward, _apply_rope
    if model_config is None or model_config.architecture != _ARCHITECTURE:
        return False
    from transformers.models.gemma4 import modeling_gemma4

    cls = modeling_gemma4.Gemma4VisionAttention
    if getattr(cls.forward, _PATCHED_MARKER, False):
        return None
    _apply_rope = modeling_gemma4.apply_multidimensional_rope
    _orig_init, _orig_forward = cls.__init__, cls.forward
    cls.__init__ = _patched_init
    # HF annotates position_embeddings as a Tensor and the result as a 3-tuple,
    # but passes (cos, sin) and returns (output, weights).
    cls.forward = cast(Any, _patched_forward)
    logger.info(
        "Applied TPU patch: Gemma 4 vision attention on the Pallas flash "
        "attention kernel."
    )
    return None
