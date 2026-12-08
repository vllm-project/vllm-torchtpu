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
"""Gemma-4 vision attention: fused Q/K norm + RoPE and Pallas flash attention.

HF ``Gemma4VisionAttention.forward`` (transformers ``modeling_gemma4``) runs
``q_norm`` / ``k_norm`` and ``apply_multidimensional_rope`` as separate ops on
``[batch, seq, heads, head_dim]`` tensors, then transposes Q and K to
``[batch, heads, seq, head_dim]`` for attention. This patch replaces those
steps with ``kernels.gemma4_vision.qk_norm_rope``, which writes Q and K
directly in attention's layout.

With ``TPU_GEMMA4_VISION_FLASH_ATTENTION`` (default on), attention also moves
from HF's attention interface (SDPA with a dense ``[batch, 1, seq, seq]`` mask
on TPU) to the Pallas ``flash_attention`` kernel with segment IDs. The kernel
pads the sequence to a multiple of 128, so the Q/K kernel writes its output
already padded and only V needs a pad op; segment IDs mark real patches
(``position_ids >= 0``) so they never attend to padding.

The projections (including clipping), the V norm and ``o_proj`` are HF's code
unchanged. Layers and inputs the kernels do not cover run HF's original
``forward``.
"""

from __future__ import annotations

import functools
import importlib
from typing import TYPE_CHECKING, Any

import jax
import torch
import torch.nn.functional as F

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_HF_MODULE = "transformers.models.gemma4.modeling_gemma4"
_ARCHITECTURE = "Gemma4ForConditionalGeneration"
_ROPE_NDIM = 2
_OPS_ATTR = "_tpu_qk_norm_rope_ops"
_FLASH_ATTR = "_tpu_flash_attention_op"
# The flash kernel's sequence blocks need seq % 128 == 0.
_FLASH_PAD = 128
_FLASH_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
_flash_op = None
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
    pad_seq_to: int,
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
        pad_seq_to=pad_seq_to,
    )


def _flash_attention_jax(
    q: jax.Array, k: jax.Array, v: jax.Array, segment_ids: jax.Array
) -> jax.Array:
    """``[batch, heads, seq_pad, head_dim]`` Q/K/V, ``[batch, seq_pad]`` segments."""
    from vllm_torchtpu.kernels.flash_attention.kernel import (
        SegmentIds,
        flash_attention,
    )

    # Block sizes come from the tuning table (tuned_params.py) when the shape
    # is there, else the kernel's VMEM-aware fallback.
    return flash_attention(
        q,
        k,
        v,
        segment_ids=SegmentIds(q=segment_ids, kv=segment_ids),
        causal=False,
        sm_scale=1.0,
        vmem_limit_bytes=_FLASH_VMEM_LIMIT_BYTES,
    )


def _make_fake_qk_norm_rope(pad_seq_to: int):
    def fake(x, cos, sin, scale, *args, **kwargs):
        """Abstract implementation for Dynamo tracing."""
        batch, seq, width = x.shape
        head_dim = scale.shape[-1]
        if pad_seq_to > 0:
            seq = (seq + pad_seq_to - 1) // pad_seq_to * pad_seq_to
        return x.new_empty((batch, width // head_dim, seq, head_dim))

    return fake


def _get_op(num_heads: int, head_dim: int, eps: float, pad_seq_to: int):
    name = f"pallas::gemma4_vision_qk_norm_rope_h{num_heads}_d{head_dim}_e{eps:.0e}"
    if pad_seq_to > 0:
        name += f"_pad{pad_seq_to}"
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
            _qk_norm_rope_jax,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
            pad_seq_to=pad_seq_to,
        )
        op = pallas.jax_op(name, kernel, mesh=None, input_partition_specs=local_specs)
        op.register_fake(_make_fake_qk_norm_rope(pad_seq_to))
        _ops[name] = op
    return op


def _get_flash_op():
    global _flash_op
    if _flash_op is None:
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        # Partition specs typed Any for the same reason as in _get_op.
        local_specs: Any = (P(), P(), P(), P())
        kernel: Any = _flash_attention_jax
        op = pallas.jax_op(
            "pallas::gemma4_vision_flash_attention",
            kernel,
            mesh=None,
            input_partition_specs=local_specs,
        )
        op.register_fake(lambda q, k, v, segment_ids: torch.empty_like(q))
        _flash_op = op
    return _flash_op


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
    use_flash = envs.TPU_GEMMA4_VISION_FLASH_ATTENTION
    pad_seq_to = _FLASH_PAD if use_flash else 0
    ops = tuple(_get_op(num_heads, head_dim, float(n.eps), pad_seq_to) for n in norms)
    flash_op = _get_flash_op() if use_flash else None
    object.__setattr__(attn, _OPS_ATTR, ops)
    if flash_op is not None:
        object.__setattr__(attn, _FLASH_ATTR, flash_op)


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
    # [batch, heads, seq(_pad), head_dim] straight from the kernel: already
    # attention's layout, so no reshape/transpose copy before attention.
    query_states = q_op(
        self.q_proj(hidden_states), cos_tiled, sin_tiled, self.q_norm.weight
    )
    key_states = k_op(
        self.k_proj(hidden_states), cos_tiled, sin_tiled, self.k_norm.weight
    )

    value_states = self.v_proj(hidden_states).view(batch, seq, -1, self.head_dim)
    value_states = self.v_norm(value_states).transpose(1, 2)

    flash_op = getattr(self, _FLASH_ATTR, None)
    if flash_op is not None:
        pad = query_states.shape[2] - seq
        segment_ids = (position_ids[..., 0] >= 0).to(torch.int32)
        if pad:
            value_states = F.pad(value_states, (0, 0, 0, pad))
            segment_ids = F.pad(segment_ids, (0, pad), value=0)
        if self.scaling != 1.0:
            query_states = query_states * self.scaling
        attn_output = flash_op(query_states, key_states, value_states, segment_ids)
        attn_output = attn_output[:, :, :seq].transpose(1, 2)
        attn_output = attn_output.reshape(batch, seq, -1).contiguous()
        return self.o_proj(attn_output), None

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
