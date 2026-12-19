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
"""Gemma-4 vision attention: fused Q/K RMSNorm + 2D RoPE Pallas kernel.

HF ``Gemma4VisionAttention.forward`` (transformers ``modeling_gemma4``) runs
``q_norm`` / ``k_norm`` and ``apply_multidimensional_rope`` as separate ops on
``[batch, seq, heads, head_dim]`` tensors, then transposes Q and K to
``[batch, heads, seq, head_dim]`` for attention. This patch replaces those
steps with ``kernels.gemma4_vision.qk_norm_rope``, which writes Q and K
directly in attention's layout. The projections (including clipping), the V
path, the attention call and ``o_proj`` are HF's code unchanged. Layers and
inputs the kernel does not cover run HF's original ``forward``.
"""

from __future__ import annotations

import functools
import importlib
from typing import TYPE_CHECKING, Any

import jax
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_HF_MODULE = "transformers.models.gemma4.modeling_gemma4"
_ARCHITECTURE = "Gemma4ForConditionalGeneration"
_ROPE_NDIM = 2
_OPS_ATTR = "_tpu_qk_norm_rope_ops"
_PATCHED_MARKER = "_tpu_qk_norm_rope_patched"
_ops: dict[str, Any] = {}
_orig_init = None
_orig_forward = None


def _qk_norm_rope_jax(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    scale: jax.Array,
    *,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> jax.Array:
    """Module-level and annotated so ``pallas.jax_op`` can register it."""
    from vllm_torchtpu.kernels.gemma4_vision import qk_norm_rope as lib

    return lib.qk_norm_rope(
        x,
        cos,
        sin,
        scale,
        num_heads=num_heads,
        head_dim=head_dim,
        ndim=_ROPE_NDIM,
        eps=eps,
    )


def _fake_qk_norm_rope(x, cos, sin, scale, *args, **kwargs):
    """Abstract implementation for Dynamo tracing: ``[batch, heads, seq, head_dim]``."""
    batch, seq, width = x.shape
    head_dim = scale.shape[-1]
    return x.new_empty((batch, width // head_dim, seq, head_dim))


def _get_op(num_heads: int, head_dim: int, eps: float):
    name = f"pallas::gemma4_vision_qk_norm_rope_h{num_heads}_d{head_dim}_e{eps:.0e}"
    name = name.replace("-", "m").replace("+", "p").replace(".", "_")
    op = _ops.get(name)
    if op is None:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        # mesh=None: the vision tower runs per rank on local images, so the
        # kernel runs on this rank's device. torch_tpu annotates the partition
        # specs as tuples of axis-name tuples, but jax_op takes PartitionSpecs
        # at runtime (as in megakernel/adapter/jax_bridge.py).
        local_specs: Any = (P(), P(), P(), P())
        kernel: Any = functools.partial(
            _qk_norm_rope_jax, num_heads=num_heads, head_dim=head_dim, eps=eps
        )
        op = pallas.jax_op(name, kernel, mesh=None, input_partition_specs=local_specs)
        op.register_fake(_fake_qk_norm_rope)
        _ops[name] = op
    return op


def _attach_ops(attn) -> None:
    """Build the Q and K ops when the layer is constructed.

    ``pallas.jax_op`` cannot be built inside a ``torch.compile`` trace, so the
    ops are created here, eagerly at model-load time, and stored on the layer
    (outside the module registry). Layers the kernel does not cover get no ops
    and keep HF's path.
    """
    num_heads = attn.config.num_attention_heads
    head_dim = attn.head_dim
    norms = (attn.q_norm, attn.k_norm)
    if (
        attn.config.num_key_value_heads != num_heads
        or head_dim % (2 * _ROPE_NDIM) != 0
        or (num_heads * head_dim) % 128 != 0
        or not all(getattr(n, "with_scale", False) for n in norms)
    ):
        return
    ops = tuple(_get_op(num_heads, head_dim, float(n.eps)) for n in norms)
    object.__setattr__(attn, _OPS_ATTR, ops)


def _patched_init(self, *args, **kwargs):
    assert _orig_init is not None
    _orig_init(self, *args, **kwargs)
    try:
        _attach_ops(self)
    except Exception as exc:  # keep HF's path if the op cannot be built
        logger.warning("Gemma-4 vision fused Q/K norm + RoPE disabled: %s", exc)


def _fused_eligible(attn, hidden_states, cos, position_ids) -> bool:
    """Per-call layout checks; static under tracing."""
    return (
        hidden_states.dim() == 3
        and position_ids is not None
        and position_ids.shape[-1] == _ROPE_NDIM
        and cos.shape[-1] == attn.head_dim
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
    ops = getattr(self, _OPS_ATTR, None)
    if (
        ops is None
        or position_embeddings is None
        or not _fused_eligible(
            self, hidden_states, position_embeddings[0], position_ids
        )
    ):
        return _orig_forward(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )

    hf = importlib.import_module(_HF_MODULE)
    batch, seq = hidden_states.shape[:-1]
    num_heads = self.config.num_attention_heads
    cos, sin = position_embeddings
    # Same per-token cos/sin in every layer: the compiled graph can share
    # these tiles across all Q and K calls.
    cos_tiled = cos.reshape(batch, seq, self.head_dim).repeat(1, 1, num_heads)
    sin_tiled = sin.reshape(batch, seq, self.head_dim).repeat(1, 1, num_heads)

    q_op, k_op = ops
    # [batch, heads, seq, head_dim] straight from the kernel: already
    # attention's layout, so no reshape/transpose copy before attention.
    query_states = q_op(
        self.q_proj(hidden_states), cos_tiled, sin_tiled, self.q_norm.weight
    )
    key_states = k_op(
        self.k_proj(hidden_states), cos_tiled, sin_tiled, self.k_norm.weight
    )

    value_states = self.v_proj(hidden_states).view(batch, seq, -1, self.head_dim)
    value_states = self.v_norm(value_states).transpose(1, 2)

    attention_interface = hf.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, hf.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch, seq, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


setattr(_patched_forward, _PATCHED_MARKER, True)


def _is_gemma4_multimodal(model_config: ModelConfig | None) -> bool:
    if model_config is None:
        return False
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or []
    return _ARCHITECTURE in architectures


def maybe_patch_gemma4_vision_attention(
    model_config: ModelConfig | None = None,
) -> bool | None:
    """Install the fused Q/K norm + RoPE forward on ``Gemma4VisionAttention``.

    Returns ``False`` (retry at a later stage) until the model is known to be
    Gemma-4 multimodal.
    """
    global _orig_init, _orig_forward
    if not _is_gemma4_multimodal(model_config):
        return False
    if not envs.TPU_GEMMA4_VISION_FUSED_QK_NORM_ROPE:
        return None
    try:
        modeling = importlib.import_module(_HF_MODULE)
    except ImportError:
        return None
    cls = getattr(modeling, "Gemma4VisionAttention", None)
    if cls is None or getattr(cls.forward, _PATCHED_MARKER, False):
        return None
    _orig_init = cls.__init__
    _orig_forward = cls.forward
    cls.__init__ = _patched_init
    cls.forward = _patched_forward
    logger.info(
        "Applied TPU patch: fused Q/K RMSNorm + 2D RoPE Pallas kernel for "
        "Gemma-4 vision attention."
    )
    return None
