# Copyright 2025 Google LLC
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
"""TPU flash-attention for vision encoders (ViT) as an out-of-tree CustomOp.

vLLM's ``MMEncoderAttention`` is a ``CustomOp``. vllm-torchtpu registers its TPU
platform as an out-of-tree plugin, so ``CustomOp.dispatch_forward`` routes to
``forward_oot`` (vllm/model_executor/custom_op.py). Following the vLLM
device-extension design (docs/design/custom_op.md), we register an out-of-tree
subclass via ``CustomOp.register_oot`` whose ``forward_oot`` routes packed
variable-length vision attention to Pallas kernels instead of the default SDPA
(``forward_native``), which torch_tpu lowers to the slow SHLO/MATH path.

Two Pallas paths back ``TpuMMEncoderAttention``:

- **v2 (TPU v7x, BF16, ``head_dim <= 256``)**: Q-block software-pipelined
  varlen ``flash_attention_v2`` (supports MHA & GQA). Operates directly on
  token-major ``[tokens, heads, head_dim]`` + ``cu_seqlens``, skipping
  cross-image and trailing-padding blocks without dense ``segment_ids``
  expansion or 128-token sequence padding.
- **v1 fallback (non-v7x / F32 / MHA-only)**: dense Pallas ``flash_attention``
  with ``segment_ids`` derived from ``cu_seqlens``. GQA encoders on non-v7x
  and cross-attention (``q_len != kv_len``) fall back to ``forward_native``.

Set ``VLLM_TPU_VISION_ATTN_BACKEND`` to ``v1``, ``v2``, or ``auto`` (default)
to override backend selection for benchmarking or debugging.
"""

import functools
import math

import jax
import jax.numpy as jnp
import torch
import torch.nn.functional as F
from jax.experimental.pallas import tpu as pltpu
from torch_tpu._internal import pallas
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.flash_attention.kernel import SegmentIds, flash_attention
from vllm_torchtpu.kernels.flash_attention_v2 import (
    flash_attention as flash_attention_v2,
)
from vllm_torchtpu.kernels.flash_attention_v2.config import MAX_HEAD_DIM
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Flash v1 kernel q-block size; the packed sequence is padded up to a multiple.
_BLOCK_SIZE = 128
_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


@functools.lru_cache(maxsize=1)
def _is_tpu_v7x() -> bool:
    try:
        return (
            pltpu.is_tpu_device()
            and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
        )
    except Exception as exc:
        logger.warning_once(
            "Failed to probe TPU chip version for vision flash_attention_v2; "
            "falling back to v1: %s",
            exc,
        )
        return False


def _vision_flash_core(
    q: jax.Array, k: jax.Array, v: jax.Array, q_seg: jax.Array, kv_seg: jax.Array
) -> jax.Array:
    # q,k,v: [batch, num_heads, seq, head_dim]; seg: [batch, seq]. sm_scale is
    # folded into q by the caller, so use 1.0 here.
    return flash_attention(
        q,
        k,
        v,
        segment_ids=SegmentIds(q=q_seg, kv=kv_seg),
        causal=False,
        sm_scale=1.0,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
    )


def _vision_flash_v2_core(
    q: jax.Array, k: jax.Array, v: jax.Array, cu_seqlens: jax.Array
) -> jax.Array:
    # q: [tokens, num_q_heads, head_dim], k/v: [tokens, num_kv_heads, head_dim].
    # Under MMEncoderManager, callers such as DeepSeek-V4.1 zero-pad unused
    # trailing cu_seqlens slots ([0, L1, L1+L2, 0, ...]). maximum.accumulate
    # normalizes trailing zeros into repeated valid_end boundaries (no-op when
    # already monotonic) so flash_attention_v2 terminates after the last real
    # image and skips all trailing bucket padding.
    tokens = q.shape[0]
    cu = jnp.clip(jnp.maximum.accumulate(cu_seqlens.astype(jnp.int32)), 0, tokens)
    out = flash_attention_v2(
        q,
        k,
        v,
        cu,
        cu,
        causal=False,
        sm_scale=None,
    )
    valid = jnp.arange(tokens, dtype=jnp.int32) < cu[-1]
    return jnp.where(valid[:, None, None], out, 0)


@CustomOp.register_oot(name="MMEncoderAttention")
class TpuMMEncoderAttention(MMEncoderAttention):
    """MMEncoderAttention whose TPU path uses the Pallas flash kernel."""

    # Shared jax ops built once, eagerly -- never inside a compiled region.
    _vision_op = None
    _vision_op_v2 = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if TpuMMEncoderAttention._vision_op is None:
            op = pallas.jax_op("pallas::vision_flash_attention", _vision_flash_core)
            op.register_fake(lambda q, k, v, q_seg, kv_seg: torch.empty_like(q))
            TpuMMEncoderAttention._vision_op = op
        if TpuMMEncoderAttention._vision_op_v2 is None:
            op_v2 = pallas.jax_op(
                "pallas::vision_flash_attention_v2", _vision_flash_v2_core
            )
            op_v2.register_fake(lambda q, k, v, cu_seqlens: torch.empty_like(q))
            TpuMMEncoderAttention._vision_op_v2 = op_v2

    def _can_use_flash_attention_v2(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bsz: int,
        cu_seqlens: torch.Tensor | None,
    ) -> bool:
        mode = envs.VLLM_TPU_VISION_ATTN_BACKEND.lower()
        if mode == "v1":
            return False

        reason: str | None = None
        if TpuMMEncoderAttention._vision_op_v2 is None:
            # Guard for tests that instantiate via __new__ without __init__.
            reason = "vision_flash_attention_v2 op is not initialized"
        elif not (
            query.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
        ):
            reason = (
                "requires bfloat16 Q/K/V "
                f"(got {query.dtype}, {key.dtype}, {value.dtype})"
            )
        elif not (0 < self.head_size <= MAX_HEAD_DIM):
            reason = f"requires 0 < head_size <= {MAX_HEAD_DIM} (got {self.head_size})"
        elif self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads != 0:
            reason = (
                f"requires num_heads ({self.num_heads}) divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        elif cu_seqlens is not None and bsz != 1:
            # flash_attention_v2 expects 1D cu_seqlens indexing a single packed stream.
            reason = f"cu_seqlens requires batch size 1 (got bsz={bsz})"

        if reason is not None:
            if mode == "v2":
                raise ValueError(
                    f"VLLM_TPU_VISION_ATTN_BACKEND=v2 is unsupported: {reason}"
                )
            return False
        if mode == "v2":
            return True
        return _is_tpu_v7x()

    def forward_oot(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        if q_len != kv_len:
            return self.forward_native(
                query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )
        use_v2 = self._can_use_flash_attention_v2(query, key, value, bsz, cu_seqlens)
        if not use_v2 and self.num_heads != self.num_kv_heads:
            # The v1 flash kernel requires equal q/kv head counts; GQA encoders
            # fall back to the default SDPA path when v2 is unavailable.
            return self.forward_native(
                query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )
        is_reshaped = query.dim() != 4
        query, key, value = self.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        if use_v2:
            output = self._flash_attention_v2(query, key, value, cu_seqlens)
        else:
            output = self._flash_attention(query, key, value, cu_seqlens)
        if is_reshaped:
            output = output.reshape(bsz, q_len, -1)
        return output

    def _flash_attention_v2(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Token-major varlen v2 path: ``q`` has shape ``[B, S, H, D]``."""
        bsz, seq_len, num_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        if cu_seqlens is not None:
            cu = cu_seqlens.to(device=q.device, dtype=torch.int32).reshape(-1)
        else:
            cu = torch.arange(bsz + 1, dtype=torch.int32, device=q.device) * seq_len

        default_scale = head_dim**-0.5
        if not math.isclose(self.scale, default_scale, rel_tol=1e-6):
            q = q * (self.scale / default_scale)

        q_flat = q.reshape(bsz * seq_len, num_heads, head_dim).contiguous()
        k_flat = k.reshape(bsz * seq_len, num_kv_heads, head_dim).contiguous()
        v_flat = v.reshape(bsz * seq_len, num_kv_heads, head_dim).contiguous()

        op = TpuMMEncoderAttention._vision_op_v2
        assert op is not None
        out = op(q_flat, k_flat, v_flat, cu)
        return out.reshape(bsz, seq_len, num_heads, head_dim)

    def _flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        """q,k,v: ``[batch, seq, num_heads, head_dim]``; cu_seqlens packs images."""
        bsz, seq_len, num_heads, head_dim = q.shape
        pad = (-seq_len) % _BLOCK_SIZE  # flash kernel needs seq % 128 == 0
        padded = seq_len + pad

        # segment ids (compile-safe): seg[t] = number of cu_seqlens boundaries
        # <= t. Real image i -> id i+1; flash-padding positions (>=
        # cu_seqlens[-1]) -> the highest id. The kernel mask is pure equality, so
        # real tokens attend only within their image and never to padding.
        positions = torch.arange(padded, device=q.device)
        if cu_seqlens is not None:
            cu = cu_seqlens.to(positions.dtype)
            seg = (positions[None, :] >= cu[:, None]).sum(dim=0).to(torch.int32)
            seg = seg.unsqueeze(0).expand(bsz, padded).contiguous()
        else:
            seg = torch.zeros((bsz, padded), dtype=torch.int32, device=q.device)
            seg[:, :seq_len] = 1

        def _prep(x: torch.Tensor) -> torch.Tensor:
            # [b, s, h, d] -> pad seq -> [b, h, s_pad, d]
            if pad:
                x = F.pad(x, (0, 0, 0, 0, 0, pad))
            return x.permute(0, 2, 1, 3).contiguous()

        op = TpuMMEncoderAttention._vision_op
        # __init__ builds the shared op before any forward runs.
        assert op is not None
        # Fold sm_scale into q so the op stays scale-agnostic.
        out = op(_prep(q * self.scale), _prep(k), _prep(v), seg, seg)
        out = out.permute(0, 2, 1, 3)  # [b, s_pad, h, d]
        return out[:, :seq_len].contiguous()

    # vllm-torchtpu registers TpuPlatform as an out-of-tree plugin, so vLLM's
    # CustomOp.dispatch_forward routes to forward_oot. Alias forward_tpu to the
    # same impl so an in-tree TPU platform would also pick it up.
    forward_tpu = forward_oot
