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
"""3-step execution plan for Qwen4Exp attention.

One attention layer runs three stages in sequence:
    Step 1: QKVProj  -> produces (q, kv) in ``qkv_layout``
    Step 2: CoreAttn -> takes ``qkv_layout``, produces ``o`` in ``o_layout``
    Step 3: OutProj  -> takes ``o_layout``, produces ``hidden_states``

``AttentionPlan.resolve`` picks one implementation for each stage once at
``__init__`` so that:
    1. ``qkv_proj.output_layouts(desc)`` intersects ``core_attn.input_layouts(desc)``
    2. ``core_attn.output_layouts(desc)`` intersects ``out_proj.input_layouts(desc)``
"""

from __future__ import annotations

import enum
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.dtype_utils import to_torch_dtype
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    _TPU_LANE_SIZE,
    QKVLayout,
    TensorLayout,
    unfused_o,
    unfused_qkv,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.qsa import (
    qsa_input_layouts,
    qsa_output_layouts,
)

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ModelConfig

_BATCHED_RPA_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
# 8-bit KV dtype whose wide heads fold into 128-lane rows; tokamax Batched RPA
# reads it lane-folded, and it is the only 8-bit dtype that core accepts.
_FOLDED_KV_DTYPE = torch.float8_e4m3fn


def folded_fp8_kv_geometry(
    *,
    num_kv_heads: int,
    head_dim: int,
    kv_cache_dtype: torch.dtype,
    kv_layout: KVCacheLayout,
) -> tuple[int, int] | None:
    """Returns the per-rank ``(num_kv_heads, head_size)`` of a folded fp8 KV page.

    A 32-bit sublane word holds four 8-bit rows, but a KV head fills only its
    K and V rows, so an NHD page of one 256-wide head pads to ``(1, 4, 256)``.
    Folding each head into ``head_dim // 128`` lane rows fills all four slots,
    ``(1, 4, 128)``, at half the bytes per token (``kv_nhd(fold_lanes=True)``,
    the page tokamax Batched RPA reads for 8-bit KV). Returns ``None`` (keep
    the unfolded page) unless the KV cache is ``float8_e4m3fn``, ``head_dim``
    is a multiple of 128 above 128, and the layout is the LBNHC (NHD) pool
    Batched RPA reads. Whether a layer registers it is ``kv_fold_geometry``.
    """
    if (
        kv_cache_dtype != _FOLDED_KV_DTYPE
        or head_dim <= _TPU_LANE_SIZE
        or head_dim % _TPU_LANE_SIZE != 0
        or kv_layout is not KVCacheLayout.LBNHC
    ):
        return None
    return num_kv_heads * (head_dim // _TPU_LANE_SIZE), _TPU_LANE_SIZE


def _batched_rpa_supported(desc: AttentionDesc) -> bool:
    """Whether opt-in tokamax Batched RPA matches the 5D NHD KV pool.

    Restricted to the tested bf16 / float8_e4m3fn KV dtypes with
    head_dim % 128 == 0. Tokamax reads 8-bit KV with head_dim > 128
    lane-folded; such a layer registers the folded page (``kv_fold_geometry``),
    so the allocated pool matches. Physical KV page size is validated against
    the bound KV cache in ``adapter/dense_attn.py`` because unified-pool block
    size adjustment runs after model construction.
    """
    return (
        desc.batched_rpa
        and not desc.sparse
        and desc.kv_layout is KVCacheLayout.LBNHC
        and desc.kv_cache_dtype in _BATCHED_RPA_KV_DTYPES
        and desc.head_dim > 0
        and desc.head_dim % _TPU_LANE_SIZE == 0
    )


@dataclass(frozen=True)
class AttentionDesc:
    """Static facts resolved once from vLLM configs."""

    num_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    kv_cache_dtype: torch.dtype
    kv_layout: KVCacheLayout
    sparse: bool
    batched_rpa: bool = False

    @classmethod
    def from_configs(
        cls,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sparse: bool,
        model_config: ModelConfig,
        cache_config: CacheConfig | None,
        batched_rpa: bool = False,
    ) -> AttentionDesc:
        dtype = model_config.dtype
        assert isinstance(dtype, torch.dtype)
        raw_kv_dtype = (
            cache_config.cache_dtype
            if cache_config is not None and cache_config.cache_dtype
            else "auto"
        )
        kv_dtype = dtype if raw_kv_dtype == "auto" else to_torch_dtype(raw_kv_dtype)
        kv_layout = (
            cache_config.get_resolved_kv_cache_layout()
            if cache_config is not None
            else KVCacheLayout.LBNHC
        )
        return cls(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            kv_cache_dtype=kv_dtype,
            kv_layout=kv_layout,
            sparse=sparse,
            batched_rpa=batched_rpa,
        )

    @property
    def folded_kv_geometry(self) -> tuple[int, int] | None:
        """Folded fp8 ``(num_kv_heads, head_size)`` the KV page would take.

        ``None`` when the KV dtype, head_dim or layout cannot fold. Whether a
        layer registers it depends on its core: see ``kv_fold_geometry``.
        """
        return folded_fp8_kv_geometry(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_layout=self.kv_layout,
        )


class QKVProj(enum.StrEnum):
    """Step 1: hidden_states -> (q, kv, gate)."""

    UNFUSED = "unfused"
    FUSED = "fused"

    def output_layouts(self, desc: AttentionDesc) -> tuple[QKVLayout, ...]:
        match self:
            case QKVProj.UNFUSED:
                return (unfused_qkv(desc.dtype),)
            case QKVProj.FUSED:
                # Wired in a follow-up PR alongside tokamax fused_qkv.
                return ()


class CoreAttn(enum.StrEnum):
    """Step 2: (q, kv) -> o."""

    RPA_V3 = "rpa_v3"
    BATCHED_RPA = "batched_rpa"
    QSA = "qsa"

    def input_layouts(self, desc: AttentionDesc) -> tuple[QKVLayout, ...]:
        match self:
            case CoreAttn.RPA_V3:
                return () if desc.sparse else (unfused_qkv(desc.dtype),)
            case CoreAttn.BATCHED_RPA:
                return (
                    (unfused_qkv(desc.dtype),) if _batched_rpa_supported(desc) else ()
                )
            case CoreAttn.QSA:
                return (
                    qsa_input_layouts(desc.dtype, desc.kv_layout) if desc.sparse else ()
                )

    def output_layouts(self, desc: AttentionDesc) -> tuple[TensorLayout, ...]:
        match self:
            case CoreAttn.RPA_V3:
                return () if desc.sparse else (unfused_o(desc.dtype),)
            case CoreAttn.BATCHED_RPA:
                return (unfused_o(desc.dtype),) if _batched_rpa_supported(desc) else ()
            case CoreAttn.QSA:
                return (
                    qsa_output_layouts(desc.dtype, desc.kv_layout)
                    if desc.sparse
                    else ()
                )


class OutProj(enum.StrEnum):
    """Step 3: (o, gate) -> hidden_states."""

    UNFUSED = "unfused"
    FUSED = "fused"

    def input_layouts(self, desc: AttentionDesc) -> tuple[TensorLayout, ...]:
        match self:
            case OutProj.UNFUSED:
                return (unfused_o(desc.dtype),)
            case OutProj.FUSED:
                # Wired in a follow-up PR alongside tokamax fused_out_proj.
                return ()


@dataclass(frozen=True)
class AttentionPlan:
    """Resolved 3-step plan; ``Qwen4ExpAttention.forward`` only matches on this."""

    qkv_proj: QKVProj
    core_attn: CoreAttn
    out_proj: OutProj
    qkv_layout: QKVLayout
    o_layout: TensorLayout

    @classmethod
    def resolve(
        cls,
        desc: AttentionDesc,
        *,
        qkv_proj: QKVProj | None = None,
        core_attn: CoreAttn | None = None,
        out_proj: OutProj | None = None,
    ) -> AttentionPlan:
        """Selects one compatible (qkv_proj, core_attn, out_proj) triple."""
        cores: tuple[CoreAttn, ...] = (
            (core_attn,)
            if core_attn is not None
            else (CoreAttn.QSA,)
            if desc.sparse
            else (CoreAttn.BATCHED_RPA, CoreAttn.RPA_V3)
        )
        qkv_projs = (
            (qkv_proj,) if qkv_proj is not None else (QKVProj.FUSED, QKVProj.UNFUSED)
        )
        out_projs = (
            (out_proj,) if out_proj is not None else (OutProj.FUSED, OutProj.UNFUSED)
        )

        for core, qkv, out in itertools.product(cores, qkv_projs, out_projs):
            shared_qkv = [
                lay
                for lay in core.input_layouts(desc)
                if lay in qkv.output_layouts(desc)
            ]
            shared_o = [
                lay
                for lay in core.output_layouts(desc)
                if lay in out.input_layouts(desc)
            ]
            if shared_qkv and shared_o:
                return cls(
                    qkv_proj=qkv,
                    core_attn=core,
                    out_proj=out,
                    qkv_layout=shared_qkv[0],
                    o_layout=shared_o[0],
                )

        raise ValueError(
            "No compatible Qwen4Exp attention plan "
            f"(qkv_proj={qkv_proj}, core_attn={core_attn}, out_proj={out_proj}, "
            f"sparse={desc.sparse}, kv_layout={desc.kv_layout}, dtype={desc.dtype})."
        )


def kv_fold_geometry(
    desc: AttentionDesc, plan: AttentionPlan
) -> tuple[int, int] | None:
    """Folded fp8 ``(num_kv_heads, head_size)`` the layer's KV cache registers.

    Only dense layers on tokamax Batched RPA read the folded page; RPA v3 and
    the QSA cores read the unfolded one, so every other layer gets None.
    """
    if desc.sparse or plan.core_attn is not CoreAttn.BATCHED_RPA:
        return None
    return desc.folded_kv_geometry
