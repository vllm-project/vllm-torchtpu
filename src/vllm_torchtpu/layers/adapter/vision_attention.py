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
variable-length vision attention to the Pallas ``flash_attention`` kernel
with ``segment_ids`` derived from ``cu_seqlens`` -- instead of the default SDPA
(``forward_native``), which torch_tpu lowers to the slow SHLO/MATH path. This
replaces MMEncoderAttention everywhere vLLM instantiates it (e.g. inside
Qwen2_5_VisionAttention), with no monkeypatching of vLLM internals.

GQA / head-count-mismatch encoders (e.g. Whisper/ASR) that the flash kernel
cannot serve fall back to ``forward_native``.

The path is safe under ``torch.compile`` (so the ViT can be compiled via the
native ``@support_torch_compile(is_encoder=True)`` path, see
``vit_native_compile.py``): the jax op is built eagerly in ``__init__`` (never
inside a compiled region), ``sm_scale`` is folded into ``q`` so one static op
serves every layer, and ``segment_ids`` are built with tensor ops only --
``seg[t] = #{cu_seqlens[i] <= t}`` via a broadcast compare, so each image (and
the flash padding) gets a distinct, equality-masked segment.
"""

import jax
import torch
import torch.nn.functional as F
from torch_tpu._internal import pallas
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.flash_attention.kernel import SegmentIds, flash_attention
from vllm_torchtpu.kernels.flash_attention.v6e_vision_flash_kernel import (
    LOG2E as _V6E_LOG2E,
)
from vllm_torchtpu.kernels.flash_attention.v6e_vision_flash_kernel import (
    sparse_segment_flash_attention_v6e,
    vision_flash_attention_v6e_v2,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Flash kernel q-block size; the packed sequence is padded up to a multiple.
_BLOCK_SIZE = 128
_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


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


def _vision_flash_v6e_1024_core(
    q: jax.Array, k: jax.Array, v: jax.Array, q_seg: jax.Array, kv_seg: jax.Array
) -> jax.Array:
    return sparse_segment_flash_attention_v6e(
        q,
        k,
        v,
        q_seg,
        kv_seg,
        sm_scale=1.0,
        q_prescaled_log2e=True,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        block_q=1024,
        block_k=1024,
    )


def _vision_flash_v6e_v2_core(
    q: jax.Array, k: jax.Array, v: jax.Array, cu_seqlens: jax.Array
) -> jax.Array:
    return vision_flash_attention_v6e_v2(
        q,
        k,
        v,
        cu_seqlens,
        sm_scale=None,
        vmem_limit_bytes=_VMEM_LIMIT_BYTES,
    )


@CustomOp.register_oot(name="MMEncoderAttention")
class TpuMMEncoderAttention(MMEncoderAttention):
    """MMEncoderAttention whose TPU path uses the Pallas flash kernel."""

    # One shared jax op (sm_scale folded into q -> scale-agnostic), built once,
    # eagerly -- never inside a compiled region.
    _vision_op = None
    _vision_op_v6e_1024 = None
    _vision_op_v6e_v2 = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if TpuMMEncoderAttention._vision_op is None:
            op = pallas.jax_op("pallas::vision_flash_attention", _vision_flash_core)
            op.register_fake(lambda q, k, v, q_seg, kv_seg: torch.empty_like(q))
            TpuMMEncoderAttention._vision_op = op
        self._use_v6e_1024 = bool(envs.TPU_V6E_VISION_FLASH_1024)
        self._use_v6e_v2 = bool(envs.TPU_V6E_VISION_FLASH_V2)
        if self._use_v6e_1024 and TpuMMEncoderAttention._vision_op_v6e_1024 is None:
            op1024 = pallas.jax_op(
                "pallas::vision_flash_v6e_1024", _vision_flash_v6e_1024_core
            )
            op1024.register_fake(lambda q, k, v, q_seg, kv_seg: torch.empty_like(q))
            TpuMMEncoderAttention._vision_op_v6e_1024 = op1024
            logger.info_once(
                "Registered TPU v6e 1024x1024 vision flash attention op (vmem=%d MiB).",
                _VMEM_LIMIT_BYTES // (1024 * 1024),
            )
        if self._use_v6e_v2 and TpuMMEncoderAttention._vision_op_v6e_v2 is None:
            op_v2 = pallas.jax_op(
                "pallas::vision_flash_v6e_v2", _vision_flash_v6e_v2_core
            )
            op_v2.register_fake(lambda q, k, v, cu_seqlens: torch.empty_like(q))
            TpuMMEncoderAttention._vision_op_v6e_v2 = op_v2
            logger.info_once(
                "Registered TPU v6e per-frame vision flash attention v2 op "
                "(vmem=%d MiB).",
                _VMEM_LIMIT_BYTES // (1024 * 1024),
            )

    def forward_oot(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The flash kernel requires equal q/kv head counts; GQA encoders fall
        # back to the default SDPA path.
        if self.num_heads != self.num_kv_heads:
            return self.forward_native(
                query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        if q_len != kv_len:
            return self.forward_native(
                query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )
        is_reshaped = query.dim() != 4
        query, key, value = self.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        output = self._flash_attention(query, key, value, cu_seqlens)
        if is_reshaped:
            output = output.reshape(bsz, q_len, -1)
        return output

    def _flash_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        """q,k,v: ``[batch, seq, num_heads, head_dim]``; cu_seqlens packs images."""
        bsz, seq_len, num_heads, head_dim = q.shape
        if (
            self._use_v6e_v2
            and bsz == 1
            and seq_len >= 2048
            and num_heads % 2 == 0
            and head_dim < 128
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and abs(float(self.scale) - (head_dim**-0.5)) < 1e-5
            and TpuMMEncoderAttention._vision_op_v6e_v2 is not None
        ):
            if cu_seqlens is None:
                cu_dev = torch.tensor([0, seq_len], dtype=torch.int32, device=q.device)
            else:
                cu_dev = cu_seqlens.to(device=q.device, dtype=torch.int32)
            op_v2 = TpuMMEncoderAttention._vision_op_v6e_v2
            assert op_v2 is not None
            return op_v2(q, k, v, cu_dev)

        use_v6e_1024 = (
            self._use_v6e_1024
            and seq_len >= 2048
            and head_dim <= 128
            and TpuMMEncoderAttention._vision_op_v6e_1024 is not None
        )
        block_size = 1024 if use_v6e_1024 else _BLOCK_SIZE
        pad = (-seq_len) % block_size
        padded = seq_len + pad

        def _prep(x: torch.Tensor) -> torch.Tensor:
            # [b, s, h, d] -> pad seq -> [b, h, s_pad, d]
            if pad:
                x = F.pad(x, (0, 0, 0, 0, 0, pad))
            return x.permute(0, 2, 1, 3).contiguous()

        if use_v6e_1024:
            # Compile-safe segment IDs: real tokens get 1..K, padding gets
            # q_seg=-1 / kv_seg=-2 so fully padded blocks skip KV DMA and compute.
            positions = torch.arange(padded, device=q.device)
            if cu_seqlens is not None:
                cu = cu_seqlens.to(positions.dtype)
                seg = (positions[None, :] >= cu[:, None]).sum(dim=0).to(torch.int32)
                is_pad = (positions >= cu[-1]) | (positions >= seq_len)
            else:
                seg = torch.ones((padded,), dtype=torch.int32, device=q.device)
                is_pad = positions >= seq_len
            q_seg = (
                torch.where(is_pad, -1, seg)
                .to(torch.int32)
                .unsqueeze(0)
                .expand(bsz, padded)
                .contiguous()
            )
            kv_seg = (
                torch.where(is_pad, -2, seg)
                .to(torch.int32)
                .unsqueeze(0)
                .expand(bsz, padded)
                .contiguous()
            )
            op1024 = TpuMMEncoderAttention._vision_op_v6e_1024
            assert op1024 is not None
            out = op1024(
                _prep(q * (self.scale * _V6E_LOG2E)),
                _prep(k),
                _prep(v),
                q_seg,
                kv_seg,
            )
            out = out.permute(0, 2, 1, 3)  # [b, s_pad, h, d]
            return out[:, :seq_len].contiguous()

        # segment ids (compile-safe): seg[t] = number of cu_seqlens boundaries
        # <= t. Real image i -> id i+1; padding positions (>= cu_seqlens[-1])
        # -> one more id per _BLOCK_SIZE of them. The kernel mask is pure
        # equality, so real tokens attend only within their image and never to
        # padding, and padding attends block-diagonally: the kernel skips the
        # rest (30% padding in a packed 32768-patch bucket costs 19% of its
        # attention otherwise).
        positions = torch.arange(padded, device=q.device)
        if cu_seqlens is not None:
            cu = cu_seqlens.to(positions.dtype)
            seg = (positions[None, :] >= cu[:, None]).sum(dim=0)
            seg = seg + torch.clamp(positions - cu[-1], min=0) // _BLOCK_SIZE
            seg = seg.to(torch.int32).unsqueeze(0).expand(bsz, padded).contiguous()
        else:
            seg = torch.zeros((bsz, padded), dtype=torch.int32, device=q.device)
            seg[:, :seq_len] = 1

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
