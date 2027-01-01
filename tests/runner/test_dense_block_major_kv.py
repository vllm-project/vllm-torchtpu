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
"""Host-only behavior tests for dense block-major KV caches (issue #2158).

Covers:
  - Backend KV layout advertisement and PCP block sizes under BLNHC / BLHNC.
  - Platform layout resolution (NHD/HND aliases -> BLNHC/BLHNC under
    VLLM_TPU_BLOCK_MAJOR_KV=1, explicit layer-major rejection, and BLHNC hd64
    rejection).
  - Dense block-major materialization for all-attention configs (including
    CUSTOM NHD/HND and FP8 zero-fill).
  - KVCacheManager dense bundle init/binding and single-DMA Raiden registration
    with the manager's `_unified_kv_layout` both off and on (the unified-pool
    case), FLASH_ATTN and CUSTOM.
  - Forward execution on PallasAttentionBackendImpl and
    PallasBatchedRPAAttentionBackendImpl through the shared block_major=True
    RPA path.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import pytest
import torch
from vllm import envs as vllm_envs
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.attention import AttentionConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout
from vllm.v1.worker.utils import AttentionGroup, prepare_kernel_block_sizes

from vllm_torchtpu.kv_cache_materializer import materialize_kv_cache_tensors
from vllm_torchtpu.layers.adapter import attention as attn_adapter
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasBatchedRPAAttentionBackend,
    PallasBatchedRPAAttentionBackendImpl,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


def _make_dense_block_outermost_config(
    *,
    backend: type[PallasAttentionBackend],
    num_layers: int = 3,
    num_blocks: int = 4,
    block_size: int = 128,
    num_kv_heads: int = 1,
    head_size: int = 128,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[KVCacheConfig, tuple[int, ...], int]:
    """Build a block-outermost KVCacheConfig whose page bytes match `backend`."""
    page_shape = tuple(
        backend.get_kv_cache_shape(
            1,
            block_size,
            num_kv_heads,
            head_size,
            cache_dtype_str=dtype,
        )
    )[1:]
    page_bytes = math.prod(page_shape) * dtype.itemsize
    layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        page_size_padded=page_bytes,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_blocks * num_layers * page_bytes,
                layers=layer_names,
                layer_stride=page_bytes,
                block_stride=num_layers * page_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)],
    )
    return kv_cache_config, page_shape, page_bytes


def _make_vllm_config(
    *,
    backend: AttentionBackendEnum,
    layout: str | None = None,
    pcp_size: int = 1,
) -> VllmConfig:
    cfg = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=backend),
    )
    if pcp_size != 1:
        cfg.parallel_config.prefill_context_parallel_size = pcp_size
    cfg.cache_config.kv_cache_layout = layout
    return cfg


def _make_uninitialized_layout_config(
    monkeypatch, backend: AttentionBackendEnum
) -> VllmConfig:
    """Build a `VllmConfig` without running layout resolution under the test env,
    then reset `kv_cache_layout = None` so `check_and_update_config` resolves fresh."""
    with monkeypatch.context() as ctx:
        ctx.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "0")
        ctx.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        cfg = _make_vllm_config(backend=backend, layout=None)
    cfg.cache_config.kv_cache_layout = None
    return cfg


# --- 1. Backend layout advertisement & PCP block sizes -----------------------


@pytest.mark.parametrize(
    "block_major,expected",
    [
        (False, (VllmKVCacheLayout.LBNHC, VllmKVCacheLayout.LBHNC)),
        (
            True,
            (
                VllmKVCacheLayout.BLNHC,
                VllmKVCacheLayout.BLHNC,
                VllmKVCacheLayout.LBNHC,
                VllmKVCacheLayout.LBHNC,
            ),
        ),
    ],
)
def test_batched_backend_supported_kv_cache_layouts_honors_block_major(
    monkeypatch, block_major, expected
):
    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1" if block_major else "0")
    assert PallasBatchedRPAAttentionBackend.supported_kv_cache_layouts() == expected


@pytest.mark.parametrize("layout", ["LBHNC", "BLHNC"])
def test_batched_backend_pcp_block_sizes_cover_both_hnd_layouts(layout):
    cfg = _make_vllm_config(
        backend=AttentionBackendEnum.CUSTOM,
        layout=layout,
        pcp_size=2,
    )
    with set_current_vllm_config(cfg):
        assert PallasBatchedRPAAttentionBackend.get_supported_kernel_block_sizes() == [
            128,
            256,
            512,
            1024,
            2048,
            4096,
        ]


# --- 2. Platform layout resolution & hd64 gate -------------------------------


@pytest.mark.parametrize(
    "backend_enum,block_major,layout_env,expected",
    [
        (AttentionBackendEnum.FLASH_ATTN, False, None, VllmKVCacheLayout.LBNHC),
        (AttentionBackendEnum.FLASH_ATTN, False, "NHD", VllmKVCacheLayout.LBNHC),
        (AttentionBackendEnum.FLASH_ATTN, True, None, VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.FLASH_ATTN, True, "NHD", VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.FLASH_ATTN, True, "BLNHC", VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.CUSTOM, False, None, VllmKVCacheLayout.LBNHC),
        (AttentionBackendEnum.CUSTOM, False, "HND", VllmKVCacheLayout.LBHNC),
        (AttentionBackendEnum.CUSTOM, True, None, VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.CUSTOM, True, "NHD", VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.CUSTOM, True, "HND", VllmKVCacheLayout.BLHNC),
        (AttentionBackendEnum.CUSTOM, True, "BLNHC", VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.CUSTOM, True, "BLHNC", VllmKVCacheLayout.BLHNC),
    ],
)
def test_platform_resolves_block_major_and_hnd_layouts(
    monkeypatch, backend_enum, block_major, layout_env, expected
):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        cfg = _make_uninitialized_layout_config(monkeypatch, backend_enum)
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1" if block_major else "0")
        if layout_env is None:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout_env)

        TpuPlatform.check_and_update_config(cfg)
        assert cfg.cache_config.get_resolved_kv_cache_layout() is expected
        # Boundary resolution must not mutate process-wide os.environ.
        assert os.environ.get("VLLM_KV_CACHE_LAYOUT") == layout_env
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


@pytest.mark.parametrize(
    "backend_enum,layout_env",
    [
        (AttentionBackendEnum.FLASH_ATTN, "HND"),
        (AttentionBackendEnum.FLASH_ATTN, "BLHNC"),
        (AttentionBackendEnum.FLASH_ATTN, "LBNHC"),
        (AttentionBackendEnum.CUSTOM, "LBNHC"),
        (AttentionBackendEnum.CUSTOM, "LBHNC"),
    ],
)
def test_platform_rejects_incompatible_layouts_under_block_major(
    monkeypatch, backend_enum, layout_env
):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        cfg = _make_uninitialized_layout_config(monkeypatch, backend_enum)
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout_env)
        with pytest.raises(ValueError, match="valid layouts"):
            TpuPlatform.check_and_update_config(cfg)
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


def test_platform_rejects_hd64_under_blhnc(monkeypatch):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        cfg = _make_uninitialized_layout_config(
            monkeypatch, AttentionBackendEnum.CUSTOM
        )
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
        fake_arch = [SimpleNamespace(head_size=64)]
        cfg.model_config = SimpleNamespace(
            architecture="Qwen3ForCausalLM",
            architectures=["Qwen3ForCausalLM"],
            is_hybrid=False,
            hf_config=None,
            get_head_size=lambda: 64,
            model_arch_config=SimpleNamespace(
                total_num_hidden_layers=1,
                __getitem__=lambda _self, idx: fake_arch[idx],
            ),
        )
        with pytest.raises(NotImplementedError, match="head_dim==64"):
            TpuPlatform.check_and_update_config(cfg)
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


@pytest.mark.parametrize(
    "backend_enum,layout_env,expected",
    [
        (AttentionBackendEnum.CUSTOM, None, VllmKVCacheLayout.LBNHC),
        (AttentionBackendEnum.CUSTOM, "NHD", VllmKVCacheLayout.LBNHC),
        (AttentionBackendEnum.CUSTOM, "HND", VllmKVCacheLayout.LBHNC),
        # FLASH_ATTN offers only BLNHC under block-major and runs any page
        # size, so a hybrid model keeps that layout.
        (AttentionBackendEnum.FLASH_ATTN, None, VllmKVCacheLayout.BLNHC),
        (AttentionBackendEnum.FLASH_ATTN, "NHD", VllmKVCacheLayout.BLNHC),
    ],
)
def test_hybrid_unified_block_major_layout_per_backend(
    monkeypatch, backend_enum, layout_env, expected
):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        cfg = _make_uninitialized_layout_config(monkeypatch, backend_enum)

        class _FakeArchConfig:
            total_num_hidden_layers = 1

            def __getitem__(self, _idx: int):
                return SimpleNamespace(head_size=256)

        cfg.cache_config.mamba_cache_mode = "align"
        cfg.model_config = SimpleNamespace(
            architecture="Qwen3_5MoeForConditionalGeneration",
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            dtype=torch.bfloat16,
            is_hybrid=True,
            is_attention_free=False,
            enable_return_routed_experts=False,
            hf_config=None,
            hf_text_config=None,
            get_head_size=lambda: 256,
            model_arch_config=_FakeArchConfig(),
        )
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
        if layout_env is None:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", layout_env)

        TpuPlatform.check_and_update_config(cfg)
        resolved = cfg.cache_config.get_resolved_kv_cache_layout()
        assert resolved is expected
        assert os.environ.get("VLLM_KV_CACHE_LAYOUT") == layout_env
        if backend_enum is not AttentionBackendEnum.CUSTOM:
            return

        # Compute placement strides directly from the resolved layout across two
        # layers so `prepare_kernel_block_sizes` genuinely depends on the `LB*`
        # filter (a `BL*` layout yields `block_stride == 2 * page_bytes`, which
        # suppresses kernel-block splitting and fails the `[256]` assertion).
        spec = FullAttentionSpec(
            block_size=2304,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            page_size_padded=2304 * 1024,
        )
        num_blocks, num_layers = 8, 2
        layer_names = ["l0", "l1"]
        strides = compute_layout_strides(spec, num_blocks, num_layers, resolved)
        layer_stride, block_stride = strides[0], strides[1]
        assert block_stride == spec.page_size_bytes
        assert layer_stride == num_blocks * spec.page_size_bytes
        kv_cfg = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=num_blocks * num_layers * spec.page_size_bytes,
                    layers=layer_names,
                    offset=0,
                    block_stride=block_stride,
                    layer_stride=layer_stride,
                )
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)
            ],
        )
        attn_groups = [
            [
                AttentionGroup(
                    backend=PallasBatchedRPAAttentionBackend,
                    layer_names=layer_names,
                    kv_cache_spec=spec,
                    kv_cache_group_id=0,
                    metadata_builders=[],
                )
            ]
        ]
        with set_current_vllm_config(cfg):
            assert prepare_kernel_block_sizes(kv_cfg, attn_groups) == [256]
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


@pytest.mark.parametrize("via_cache_config", [False, True])
def test_hybrid_unified_block_major_rejects_explicit_block_outermost_layout(
    monkeypatch, via_cache_config
):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        cfg = _make_uninitialized_layout_config(
            monkeypatch, AttentionBackendEnum.CUSTOM
        )
        cfg.model_config = SimpleNamespace(
            architecture="Qwen3_5MoeForConditionalGeneration",
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            is_hybrid=True,
            hf_config=None,
            hf_text_config=None,
            get_head_size=lambda: 256,
            model_arch_config=SimpleNamespace(
                total_num_hidden_layers=1,
                __getitem__=lambda _self, _idx: SimpleNamespace(head_size=256),
            ),
        )
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
        if via_cache_config:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
            cfg.cache_config.kv_cache_layout = "BLNHC"
        else:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLNHC")
        with pytest.raises(ValueError, match="valid layouts"):
            TpuPlatform.check_and_update_config(cfg)
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


# --- 3. Dense materialization under block_major=True (issue #2158 crash) -----


@pytest.mark.parametrize(
    "backend_cls,layout,dtype",
    [
        (PallasAttentionBackend, "BLNHC", torch.bfloat16),
        (PallasAttentionBackend, "BLNHC", torch.float8_e4m3fn),
        (PallasBatchedRPAAttentionBackend, "BLNHC", torch.float8_e4m3fn),
        (PallasBatchedRPAAttentionBackend, "BLHNC", torch.float8_e4m3fn),
    ],
)
def test_materialize_dense_block_major_allocates_single_bundle_and_views(
    backend_cls, layout, dtype
):
    backend_enum = (
        AttentionBackendEnum.CUSTOM
        if backend_cls is PallasBatchedRPAAttentionBackend
        else AttentionBackendEnum.FLASH_ATTN
    )
    vllm_cfg = _make_vllm_config(backend=backend_enum, layout=layout)
    with set_current_vllm_config(vllm_cfg):
        kv_cfg, page_shape, _ = _make_dense_block_outermost_config(
            backend=backend_cls,
            num_layers=3,
            num_blocks=4,
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=dtype,
        )
        attn_groups = [
            [
                AttentionGroup(
                    backend=backend_cls,
                    layer_names=list(kv_cfg.kv_cache_groups[0].layer_names),
                    kv_cache_spec=kv_cfg.kv_cache_groups[0].kv_cache_spec,
                    kv_cache_group_id=0,
                )
            ]
        ]
        # Dense block-major bundles zero-fill unconditionally (including FP8)
        # so unmasked page tails stay finite under HEAD_ALONG_SUBLANE.
        zeros_calls = 0
        orig_zeros = torch.zeros

        def tracking_zeros(*args, **kwargs):
            nonlocal zeros_calls
            zeros_calls += 1
            return orig_zeros(*args, **kwargs)

        with patch("torch.zeros", side_effect=tracking_zeros):
            materialized = materialize_kv_cache_tensors(
                kv_cache_config=kv_cfg,
                attn_groups=attn_groups,
                kernel_block_sizes=[128],
                device=torch.device("cpu"),
                cache_dtype=dtype,
                block_major=True,
            )

    assert materialized.raw_tensors == []
    assert materialized.bm_pool_layout is None
    assert zeros_calls == 1
    assert materialized.dense_bundle is not None
    assert torch.all(materialized.dense_bundle.bundle.to(torch.float32) == 0.0)

    layer_names = kv_cfg.kv_cache_groups[0].layer_names
    views = [materialized.kv_caches[name] for name in layer_names]
    assert all(isinstance(v, torch.Tensor) for v in views)
    # All layer views share one contiguous [num_blocks, num_layers, *page_shape]
    # backing allocation.
    ptrs = {v.untyped_storage().data_ptr() for v in views}
    assert len(ptrs) == 1
    expected_total_bytes = 4 * 3 * math.prod(page_shape) * dtype.itemsize
    assert views[0].untyped_storage().nbytes() == expected_total_bytes
    for v in views:
        assert tuple(v.shape) == (4,) + page_shape
        assert v.dtype == dtype

    # For CUSTOM + BLHNC + FP8 + 1 KV head, the page must be half the NHD page.
    if backend_cls is PallasBatchedRPAAttentionBackend and layout == "BLHNC":
        assert page_shape[-1] == 128
        assert math.prod(page_shape) == 128 * 2 * 128

    # Mutating layer 1's view writes in place without disturbing layers 0 and 2.
    bundle_flat = (
        torch.empty(0, dtype=dtype)
        .set_(views[0].untyped_storage())
        .view((4, 3) + page_shape)
    )
    bundle_flat.zero_()
    views[1].fill_(torch.tensor(3, dtype=torch.bfloat16).to(dtype))
    assert torch.all(bundle_flat[:, 1].to(torch.float32) == 3.0)
    assert torch.all(bundle_flat[:, 0].to(torch.float32) == 0.0)
    assert torch.all(bundle_flat[:, 2].to(torch.float32) == 0.0)


@pytest.mark.parametrize(
    "block_size,kernel_block_size",
    [
        # A kernel page smaller than the scheduler block (factor > 1).
        (256, 128),
        # The unified path: vLLM never splits block-outermost placement, so it
        # hands over the 512-token block CUSTOM cannot run as one page.
        (512, 512),
        # Explicit caller kernel_block_size larger than device block size.
        (256, 512),
    ],
)
def test_materialize_dense_block_major_rejects_unsupported_kernel_block(
    block_size, kernel_block_size
):
    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLNHC")
    with set_current_vllm_config(vllm_cfg):
        kv_cfg, _, _ = _make_dense_block_outermost_config(
            backend=PallasBatchedRPAAttentionBackend,
            num_layers=2,
            num_blocks=2,
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
        )
        attn_groups = [
            [
                AttentionGroup(
                    backend=PallasBatchedRPAAttentionBackend,
                    layer_names=list(kv_cfg.kv_cache_groups[0].layer_names),
                    kv_cache_spec=kv_cfg.kv_cache_groups[0].kv_cache_spec,
                    kv_cache_group_id=0,
                )
            ]
        ]
        with pytest.raises(ValueError, match="device_block_size"):
            materialize_kv_cache_tensors(
                kv_cache_config=kv_cfg,
                attn_groups=attn_groups,
                kernel_block_sizes=[kernel_block_size],
                device=torch.device("cpu"),
                cache_dtype=torch.bfloat16,
                block_major=True,
            )


def test_materialize_dense_block_major_rejects_mla():
    mla_spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        page_size_padded=128 * 576 * 2,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * 2 * mla_spec.page_size_bytes,
                layers=["l0", "l1"],
                layer_stride=mla_spec.page_size_bytes,
                block_stride=2 * mla_spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["l0", "l1"], kv_cache_spec=mla_spec)
        ],
    )
    attn_groups = [
        [
            AttentionGroup(
                backend=PallasAttentionBackend,
                layer_names=["l0", "l1"],
                kv_cache_spec=mla_spec,
                kv_cache_group_id=0,
            )
        ]
    ]
    with pytest.raises(NotImplementedError, match="MLA"):
        materialize_kv_cache_tensors(
            kv_cache_config=kv_cfg,
            attn_groups=attn_groups,
            kernel_block_sizes=[128],
            device=torch.device("cpu"),
            cache_dtype=torch.bfloat16,
            block_major=True,
        )


# --- 4. Runner KVCacheManager init + Raiden single-DMA registration ----------


@pytest.mark.parametrize("unified_layout", [False, True])
@pytest.mark.parametrize(
    "backend_cls,layout,dtype",
    [
        (PallasAttentionBackend, "BLNHC", torch.bfloat16),
        (PallasBatchedRPAAttentionBackend, "BLNHC", torch.float8_e4m3fn),
        (PallasBatchedRPAAttentionBackend, "BLHNC", torch.float8_e4m3fn),
    ],
)
def test_kv_cache_manager_dense_block_major_both_pool_modes_and_raiden(
    monkeypatch, unified_layout, backend_cls, layout, dtype
):
    from vllm_torchtpu.offload import block_major_layout as bml
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector
    from vllm_torchtpu.runner import kv_cache_manager as kcm

    backend_enum = (
        AttentionBackendEnum.CUSTOM
        if backend_cls is PallasBatchedRPAAttentionBackend
        else AttentionBackendEnum.FLASH_ATTN
    )
    vllm_cfg = _make_vllm_config(backend=backend_enum, layout=layout)
    vllm_cfg.model_config = SimpleNamespace(
        architecture="Qwen3ForCausalLM",
        is_hybrid=False,
        use_mla=False,
        dtype=torch.bfloat16,
        get_head_size=lambda: 128,
        max_model_len=4096,
    )
    vllm_cfg.cache_config.cache_dtype = (
        "fp8" if dtype is torch.float8_e4m3fn else "auto"
    )

    with set_current_vllm_config(vllm_cfg):
        kv_cfg, page_shape, page_bytes = _make_dense_block_outermost_config(
            backend=backend_cls,
            num_layers=3,
            num_blocks=4,
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=dtype,
        )
        impl_cls = backend_cls.get_impl_cls()
        attn_layers = {}
        for name in kv_cfg.kv_cache_groups[0].layer_names:
            impl = impl_cls(
                num_heads=4,
                head_size=128,
                scale=1.0 / math.sqrt(128),
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8" if dtype is torch.float8_e4m3fn else "auto",
            )
            layer = SimpleNamespace(
                impl=impl,
                kv_cache=None,
                _k_scale_float=1.0,
                _v_scale_float=1.0,
                get_attn_backend=lambda cls=backend_cls: cls,
            )
            attn_layers[name] = layer
    vllm_cfg.compilation_config.static_forward_context = dict(attn_layers)

    mock_bt = MagicMock()
    mock_bt.max_num_blocks_per_req = 4
    mock_bt.get_cpu_tensor.return_value = torch.zeros((1, 4), dtype=torch.int32)
    runner = SimpleNamespace(
        vllm_config=vllm_cfg,
        cache_config=vllm_cfg.cache_config,
        model_config=vllm_cfg.model_config,
        parallel_config=vllm_cfg.parallel_config,
        speculative_config=None,
        device=torch.device("cpu"),
        kv_cache_dtype=dtype,
        use_spmd=False,
        enforce_eager=True,
        mesh=None,
        _unified_kv_layout=unified_layout,
        _uniform_mamba_layout=False,
        _subpage_kernel_block_size=None,
        shared_kv_cache_layers={},
        kv_caches=[],
        kv_cache_raw_tensors=[],
        bm_pool_layout=None,
        _kv_cache_bundle=None,
        block_table_cpu=torch.zeros((1, 4), dtype=torch.int32),
        input_batch=SimpleNamespace(block_table=[mock_bt]),
        attn_groups=[],
        may_reinitialize_input_batch=lambda *_a, **_kw: None,
        _resolve_tpu_group_backend=lambda *_a, **_kw: backend_cls,
        _build_mamba_copy_plan=lambda *_a, **_kw: None,
        _precompile_mamba_state_seed_copies=lambda: None,
        _precompile_dense_kv_cache_block_copies=lambda: None,
        _initialize_attention_kernels=lambda force=False: None,
        _precompile_substitute_placeholder_token=lambda: None,
    )
    manager = kcm.KVCacheManager(runner)

    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
    monkeypatch.setattr(attn_adapter.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(raiden_store, "_all_ranks_leaf_kv_cache_specs", None)
    raiden_store.record_all_ranks_leaf_kv_cache_specs([kv_cfg])

    fake_op = MagicMock(side_effect=lambda kv, q, *a, **kw: (kv, q))
    fake_op.register_fake = MagicMock()

    from vllm.config import get_current_vllm_config_or_none

    assert get_current_vllm_config_or_none() is None
    with (
        patch.object(kcm, "has_kv_transfer_group", return_value=False),
        patch.object(kcm, "synchronize_tensors"),
        patch.object(
            kcm, "get_layers_from_vllm_config", return_value=dict(attn_layers)
        ),
        patch.object(
            TpuPlatform, "_find_dense_attention_backend", return_value=backend_cls
        ),
        patch.object(attn_adapter.pallas, "jax_op", return_value=fake_op),
    ):
        manager.initialize_kv_cache(kv_cfg)

    assert isinstance(runner._kv_cache_bundle, torch.Tensor)
    assert tuple(runner._kv_cache_bundle.shape) == (4, 3) + page_shape
    assert runner._kv_cache_bundle.dtype == dtype
    assert runner.kv_cache_raw_tensors == []
    assert runner.bm_pool_layout is None
    for idx, name in enumerate(kv_cfg.kv_cache_groups[0].layer_names):
        impl = attn_layers[name].impl
        assert impl._bm_region is not None
        assert impl._bm_region[0] == idx
        assert impl._bm_region[1].num_pools == 3
        assert impl._bm_region[1].split == 1

    # Verify Raiden connector registration deduplicates views to 1 storage
    # matching the config-only BlockMajorContract.
    bound_kv_caches = {name: layer.kv_cache for name, layer in attn_layers.items()}
    captured: dict[str, object] = {}
    fake_connector = SimpleNamespace(
        connector_worker=SimpleNamespace(
            kv_cache_config=kv_cfg,
            spec=SimpleNamespace(skip_draft_kv=False),
            _init_worker=lambda canonical: captured.setdefault("c", canonical),
        ),
        _vllm_config=vllm_cfg,
    )
    TPURaidenOffloadingConnector.register_kv_caches(fake_connector, bound_kv_caches)
    canonical = captured["c"]
    assert len(canonical.tensors) == 1
    assert canonical.tensors[0].page_size_bytes == 3 * page_bytes

    with patch.object(
        TpuPlatform, "_find_dense_attention_backend", return_value=backend_cls
    ):
        contract = bml.resolve_block_major_contract(vllm_cfg, kv_cfg)
    assert contract is not None
    assert contract.fragment_count == 3
    assert contract.fragment_row_bytes == page_bytes
    assert contract.bundle_row_bytes == 3 * page_bytes


# --- 5. Forward execution on FLASH_ATTN and CUSTOM (NHD and HND) -------------


@pytest.mark.parametrize(
    "backend_cls,layout",
    [
        (PallasAttentionBackend, "BLNHC"),
        (PallasBatchedRPAAttentionBackend, "BLNHC"),
        (PallasBatchedRPAAttentionBackend, "BLHNC"),
    ],
)
def test_dense_bundle_forward_uses_backend_kernel_and_remaps_block_tables(
    monkeypatch, backend_cls, layout
):
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    backend_enum = (
        AttentionBackendEnum.CUSTOM
        if backend_cls is PallasBatchedRPAAttentionBackend
        else AttentionBackendEnum.FLASH_ATTN
    )
    vllm_cfg = _make_vllm_config(backend=backend_enum, layout=layout)
    with set_current_vllm_config(vllm_cfg):
        page_shape = tuple(
            backend_cls.get_kv_cache_shape(
                1, 128, 1, 128, cache_dtype_str=torch.bfloat16
            )
        )[1:]
        impl = backend_cls.get_impl_cls()(
            num_heads=4,
            head_size=128,
            scale=1.0 / math.sqrt(128),
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )

    num_blocks, num_layers, target_layer = 4, 3, 2
    bundle = torch.zeros((num_blocks, num_layers) + page_shape, dtype=torch.bfloat16)
    layout_obj = BlockMajorPoolLayout(
        num_blocks=num_blocks,
        num_pools=num_layers,
        split=1,
        pool_index_by_layer={f"l{i}": i for i in range(num_layers)},
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    recorded: dict[str, object] = {}

    def fake_jax_op(_op_name, wrapped_fn, **_kwargs):
        recorded["entry"] = wrapped_fn.func
        recorded["block_major"] = wrapped_fn.keywords.get("block_major")
        recorded["kv_layout"] = wrapped_fn.keywords.get("kv_layout")

        def run(kv_cache, query, key, value, seq_lens, block_tables, *rest):
            recorded["kv_shape"] = tuple(kv_cache.shape)
            recorded["block_tables"] = block_tables.clone()
            updated = kv_cache.clone()
            updated[:, target_layer] = 5.0
            return updated, query * 2.0

        run.register_fake = lambda _fn: None
        return run

    monkeypatch.setattr(attn_adapter.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(attn_adapter.pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(attn_adapter, "synchronize_tensors", lambda *_a, **_kw: None)

    attn_meta = SimpleNamespace(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_tables=torch.tensor([1, 3], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        use_pcp_streaming=False,
    )
    q = torch.ones((4, 4, 128), dtype=torch.bfloat16)
    k = torch.ones((4, 1, 128), dtype=torch.bfloat16)
    v = torch.ones((4, 1, 128), dtype=torch.bfloat16)

    with set_vllm_model_wrapper_context(
        mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=bundle
    ):
        impl.bind_block_major_bundle(target_layer, layout_obj, layer)
        out = impl.forward(layer, q, k, v, bundle[:, target_layer], attn_meta)

    expected_entry = (
        attn_adapter._pallas_rpa_kernel_batched
        if isinstance(impl, PallasBatchedRPAAttentionBackendImpl)
        else attn_adapter._pallas_rpa_kernel_default
    )
    expected_kv_layout = (
        attn_adapter.KV_LAYOUT_BY_VLLM_LAYOUT[VllmKVCacheLayout[layout]]
        if isinstance(impl, PallasBatchedRPAAttentionBackendImpl)
        else None
    )
    assert recorded["entry"] is expected_entry
    assert recorded["block_major"] is True
    assert recorded["kv_layout"] == expected_kv_layout
    assert recorded["kv_shape"] == (num_blocks, num_layers) + page_shape
    # flat_kernel_ids([1, 3], pool_index=2, num_pools=3, split=1) == [5, 11]
    assert recorded["block_tables"].tolist() == [5, 11]
    assert torch.equal(out, q * 2.0)
    assert torch.all(bundle[:, target_layer] == 5.0)
    assert torch.all(bundle[:, 0] == 0.0)
    assert torch.all(bundle[:, 1] == 0.0)


def test_dense_bundle_forward_fails_closed_without_context_bundle(monkeypatch):
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLNHC")
    with set_current_vllm_config(vllm_cfg):
        page_shape = tuple(
            PallasBatchedRPAAttentionBackend.get_kv_cache_shape(
                1, 128, 1, 128, cache_dtype_str=torch.bfloat16
            )
        )[1:]
        impl = PallasBatchedRPAAttentionBackend.get_impl_cls()(
            num_heads=4,
            head_size=128,
            scale=1.0 / math.sqrt(128),
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )
    bundle = torch.zeros((2, 2) + page_shape, dtype=torch.bfloat16)
    layout_obj = BlockMajorPoolLayout(
        num_blocks=2, num_pools=2, split=1, pool_index_by_layer={"l0": 0, "l1": 1}
    )
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    monkeypatch.setattr(attn_adapter.PallasAttentionBackendImpl, "_kernel_registry", {})
    monkeypatch.setattr(attn_adapter, "synchronize_tensors", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        attn_adapter.pallas,
        "jax_op",
        lambda *_a, **_kw: SimpleNamespace(register_fake=lambda _f: None),
    )

    # A kernel built before the bind may carry a kv_update_only variant (the
    # DFlash/DSpark draft's context K/V store); the bundle does not take it.
    impl.has_kv_update_only_kernel = True
    with set_vllm_model_wrapper_context(
        mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=bundle
    ):
        impl.bind_block_major_bundle(1, layout_obj, layer)
    assert not impl.has_kv_update_only_kernel

    attn_meta = SimpleNamespace(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_tables=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        use_pcp_streaming=False,
    )
    q = torch.ones((4, 4, 128), dtype=torch.bfloat16)
    k = torch.ones((4, 1, 128), dtype=torch.bfloat16)
    v = torch.ones((4, 1, 128), dtype=torch.bfloat16)
    with (
        set_vllm_model_wrapper_context(
            mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=None
        ),
        pytest.raises(RuntimeError, match="without kv_cache_bundle"),
    ):
        impl.forward(layer, q, k, v, bundle[:, 1], attn_meta)
    # Even with the flag set, the mounted bundle rejects kv_update_only.
    impl.has_kv_update_only_kernel = True
    with (
        set_vllm_model_wrapper_context(
            mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=bundle
        ),
        pytest.raises(NotImplementedError, match="bundle does not support"),
    ):
        impl.forward(layer, q, k, v, bundle[:, 1], attn_meta, kv_update_only=True)


@pytest.mark.parametrize("feature", ["sinks", "kv_sharing"])
def test_dense_bundle_rejects_attention_sinks_and_kv_sharing(monkeypatch, feature):
    from vllm.model_executor.layers.attention import Attention

    from vllm_torchtpu.kv_cache_materializer import materialize_dense_block_major_bundle
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )
    from vllm_torchtpu.runner import kv_cache_manager as kcm

    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLNHC")
    with set_current_vllm_config(vllm_cfg):
        extra_kwargs: dict[str, object] = {}
        if feature == "sinks":
            extra_kwargs["sinks"] = torch.zeros(4, dtype=torch.float32)
        else:
            extra_kwargs["kv_sharing_target_layer_name"] = (
                "model.layers.0.self_attn.attn"
            )
        impl_bad = PallasBatchedRPAAttentionBackend.get_impl_cls()(
            num_heads=4,
            head_size=128,
            scale=1.0 / math.sqrt(128),
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            **extra_kwargs,
        )
        kv_cfg, _, _ = _make_dense_block_outermost_config(
            backend=PallasBatchedRPAAttentionBackend,
            num_layers=1,
            num_blocks=2,
            dtype=torch.bfloat16,
        )
        dense_bundle = materialize_dense_block_major_bundle(
            kv_cache_config=kv_cfg,
            attn_backend=PallasBatchedRPAAttentionBackend,
            device=torch.device("cpu"),
        )

    layer = MagicMock(spec=Attention)
    layer.impl = impl_bad
    layer._k_scale_float = 1.0
    layer._v_scale_float = 1.0
    vllm_cfg.compilation_config.static_forward_context = {
        "model.layers.0.self_attn.attn": layer,
    }
    expected_match = "attention sinks" if feature == "sinks" else "KV-sharing"
    runner = SimpleNamespace(
        vllm_config=vllm_cfg,
        mesh=None,
        shared_kv_cache_layers=(
            {"model.layers.1.self_attn.attn": "model.layers.0.self_attn.attn"}
            if feature == "kv_sharing"
            else {}
        ),
        _kv_cache_bundle=None,
    )

    # 1. Manager bind fails closed before installing runner._kv_cache_bundle.
    with pytest.raises(NotImplementedError, match=expected_match):
        kcm.KVCacheManager(runner)._bind_dense_block_major_bundle(dense_bundle)
    assert runner._kv_cache_bundle is None

    if feature == "kv_sharing":
        # Per-layer defense-in-depth check when runner.shared_kv_cache_layers
        # is empty but an attention impl still declares kv_sharing_target_layer_name.
        runner.shared_kv_cache_layers = {}
        with pytest.raises(NotImplementedError, match=expected_match):
            kcm.KVCacheManager(runner)._bind_dense_block_major_bundle(dense_bundle)
        assert runner._kv_cache_bundle is None

    # 2. Direct impl.bind_block_major_bundle also fails closed.
    layout = dense_bundle.to_pool_layout()
    with (
        set_vllm_model_wrapper_context(
            mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=dense_bundle.bundle
        ),
        pytest.raises(NotImplementedError, match=expected_match),
    ):
        impl_bad.bind_block_major_bundle(0, layout, layer)

    # 3. Direct impl.forward with a mounted bundle also fails closed.
    attn_meta = SimpleNamespace(
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_tables=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        use_pcp_streaming=False,
    )
    q = torch.ones((4, 4, 128), dtype=torch.bfloat16)
    k = (
        None
        if feature == "kv_sharing"
        else torch.ones((4, 1, 128), dtype=torch.bfloat16)
    )
    v = (
        None
        if feature == "kv_sharing"
        else torch.ones((4, 1, 128), dtype=torch.bfloat16)
    )
    with (
        set_vllm_model_wrapper_context(
            mesh=None, vllm_config=vllm_cfg, kv_cache_bundle=dense_bundle.bundle
        ),
        pytest.raises(NotImplementedError, match="attention sinks, KV sharing"),
    ):
        impl_bad.forward(layer, q, k, v, dense_bundle.bundle[:, 0], attn_meta)


def test_direct_cache_config_nhd_hnd_alias_translated_under_block_major(monkeypatch):
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        cfg = _make_uninitialized_layout_config(
            monkeypatch, AttentionBackendEnum.CUSTOM
        )
        cfg.cache_config.kv_cache_layout = "HND"
        TpuPlatform.check_and_update_config(cfg)
        assert (
            cfg.cache_config.get_resolved_kv_cache_layout() == VllmKVCacheLayout.BLHNC
        )
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()


def test_seq_along_lane_helpers_recognize_blhnc_and_lbhnc(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer import (
        raiden_pd_validation,
        tpu_connector,
    )
    from vllm_torchtpu.layers.core import gdn_attention

    unset_cfg = cast(
        Any, SimpleNamespace(cache_config=SimpleNamespace(kv_cache_layout=None))
    )
    # setenv, not setattr: vllm.envs resolves its attributes lazily, and
    # setattr would leave the value pinned for later files.
    was_cached = vllm_envs._is_envs_cache_enabled()
    vllm_envs.disable_envs_cache()
    try:
        for val, expected in [
            ("HND", True),
            ("LBHNC", True),
            ("BLHNC", True),
            ("NHD", False),
            ("LBNHC", False),
            ("BLNHC", False),
            (None, False),
        ]:
            if val is None:
                monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
            else:
                monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", val)
            assert attn_adapter.is_seq_along_lane_vllm_config(None) is expected
            assert tpu_connector._raiden_seq_on_lane_layout(unset_cfg) is expected
            assert (
                raiden_pd_validation._raiden_seq_on_lane_layout(unset_cfg) is expected
            )

        # vLLM rejects an unknown value when it reads the variable, so this one
        # patches the attribute. patch.object deletes it on exit.
        with (
            patch.object(vllm_envs, "VLLM_KV_CACHE_LAYOUT", "BOGUS"),
            pytest.raises(ValueError, match="Unknown VLLM_KV_CACHE_LAYOUT"),
        ):
            attn_adapter.is_seq_along_lane_vllm_config(None)

        # Resolved cache_config.kv_cache_layout must win even when
        # VLLM_KV_CACHE_LAYOUT is unset (the direct CacheConfig route tested
        # above).
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        for layout_name, expected in [
            ("BLHNC", True),
            ("LBHNC", True),
            ("BLNHC", False),
            ("LBNHC", False),
        ]:
            cfg = _make_vllm_config(
                backend=AttentionBackendEnum.CUSTOM, layout=layout_name
            )
            assert attn_adapter.is_seq_along_lane_vllm_config(cfg) is expected
            assert tpu_connector._raiden_seq_on_lane_layout(cfg) is expected
            assert raiden_pd_validation._raiden_seq_on_lane_layout(cfg) is expected
    finally:
        if was_cached:
            vllm_envs.enable_envs_cache()

    # Passing seq_along_lane=True reshapes an HND/BLHNC pool with kernel_block_size
    # on axis -1 even when VLLM_KV_CACHE_LAYOUT is unset.
    hnd_pool = jnp.zeros((4, 2, 64, 4, 64), dtype=jnp.float8_e4m3fn)
    reshaped = gdn_attention._as_logical_block_pool(
        hnd_pool, pool_block_tokens=128, seq_along_lane=True
    )
    assert reshaped.shape == (2, 4, 64, 4, 64)


def test_dense_bundle_initialize_kernel_builds_block_major_op_and_distinct_layout_keys(
    monkeypatch,
):
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
    monkeypatch.setattr(attn_adapter.PallasAttentionBackendImpl, "_kernel_registry", {})

    built_calls: list[dict[str, object]] = []

    def fake_jax_op(op_name, wrapped_fn, **_kwargs):
        built_calls.append(
            {
                "op_name": op_name,
                "block_major": wrapped_fn.keywords.get("block_major"),
                "kv_layout": wrapped_fn.keywords.get("kv_layout"),
            }
        )
        op = MagicMock(side_effect=lambda kv, q, *a, **kw: (kv, q))
        op.register_fake = MagicMock()
        return op

    layout_meta = BlockMajorPoolLayout(
        num_blocks=4, num_pools=2, split=1, pool_index_by_layer={"l0": 0}
    )

    layer = SimpleNamespace(_k_scale_float=0.0, _v_scale_float=0.0)
    with patch.object(attn_adapter.pallas, "jax_op", side_effect=fake_jax_op):
        for layout_name in ("BLNHC", "BLHNC"):
            vllm_cfg = _make_vllm_config(
                backend=AttentionBackendEnum.CUSTOM, layout=layout_name
            )
            vllm_cfg.model_config = SimpleNamespace(
                architecture="Qwen3ForCausalLM", is_hybrid=False
            )
            with set_current_vllm_config(vllm_cfg):
                impl = PallasBatchedRPAAttentionBackend.get_impl_cls()(
                    num_heads=4,
                    head_size=128,
                    scale=1.0 / math.sqrt(128),
                    num_kv_heads=1,
                    alibi_slopes=None,
                    sliding_window=None,
                    kv_cache_dtype="auto",
                )
            assert impl._bm_kernel is False
            with set_vllm_model_wrapper_context(mesh=None, vllm_config=vllm_cfg):
                impl.bind_block_major_bundle(0, layout_meta, layer)
                bound_op = impl.rpa_kernel
                impl.initialize_kernel(layer)
                assert impl.rpa_kernel is bound_op

    assert len(built_calls) == 2
    assert all(call["block_major"] is True for call in built_calls)
    assert built_calls[0]["kv_layout"] != built_calls[1]["kv_layout"]
    assert built_calls[0]["op_name"] != built_calls[1]["op_name"]


def test_materialize_dense_bundle_rejects_compressed_rows_and_oversized_custom_block():
    from vllm_torchtpu.kv_cache_materializer import materialize_dense_block_major_bundle

    # 1. CUSTOM with block_size=512 (exceeds supported [128, 256]) fails closed
    # when kernel_block_size is omitted (the non-unified initialize_kv_cache path).
    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLNHC")
    with set_current_vllm_config(vllm_cfg):
        kv_cfg, _, _ = _make_dense_block_outermost_config(
            backend=PallasBatchedRPAAttentionBackend,
            num_layers=2,
            num_blocks=2,
            block_size=512,
            dtype=torch.bfloat16,
        )
        with pytest.raises(
            ValueError, match="device_block_size 512 != kernel_block_size 256"
        ):
            materialize_dense_block_major_bundle(
                kv_cache_config=kv_cfg,
                attn_backend=PallasBatchedRPAAttentionBackend,
                device=torch.device("cpu"),
            )

    # 2. Row-compressing spec (tokens_per_state > 1) raises NotImplementedError.
    spec_compressed = MagicMock(spec=FullAttentionSpec)
    spec_compressed.block_size = 128
    spec_compressed.num_kv_heads = 1
    spec_compressed.head_size = 128
    spec_compressed.dtype = torch.bfloat16
    spec_compressed.tokens_per_state = 2
    kv_cfg_comp = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["l0"], kv_cache_spec=spec_compressed)
        ],
    )
    with pytest.raises(NotImplementedError, match="row-compressing"):
        materialize_dense_block_major_bundle(
            kv_cache_config=kv_cfg_comp,
            attn_backend=PallasAttentionBackend,
            kernel_block_size=128,
            device=torch.device("cpu"),
        )


def test_bind_dense_bundle_fails_closed_on_missing_layers_without_mutating_runner(
    monkeypatch,
):
    from vllm_torchtpu.kv_cache_materializer import materialize_dense_block_major_bundle
    from vllm_torchtpu.runner import kv_cache_manager as kcm

    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLNHC")
    with set_current_vllm_config(vllm_cfg):
        kv_cfg, _, _ = _make_dense_block_outermost_config(
            backend=PallasBatchedRPAAttentionBackend,
            num_layers=2,
            num_blocks=2,
            dtype=torch.bfloat16,
        )
        dense_bundle = materialize_dense_block_major_bundle(
            kv_cache_config=kv_cfg,
            attn_backend=PallasBatchedRPAAttentionBackend,
            device=torch.device("cpu"),
        )
    vllm_cfg.compilation_config.static_forward_context = {}
    runner = SimpleNamespace(
        vllm_config=vllm_cfg,
        mesh=None,
        shared_kv_cache_layers={},
        _kv_cache_bundle=None,
    )
    with pytest.raises(NotImplementedError, match="cannot address"):
        kcm.KVCacheManager(runner)._bind_dense_block_major_bundle(dense_bundle)
    assert runner._kv_cache_bundle is None


@pytest.mark.parametrize(
    "runner_overrides,extra_kwargs,match",
    [
        ({"use_spmd": True}, {}, "SPMD"),
        (
            {
                "parallel_config": SimpleNamespace(
                    prefill_context_parallel_size=2,
                    decode_context_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            },
            {},
            "prefill context parallelism",
        ),
        (
            {
                "parallel_config": SimpleNamespace(
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=2,
                    pipeline_parallel_size=1,
                )
            },
            {},
            "decode context parallelism",
        ),
        (
            {
                "parallel_config": SimpleNamespace(
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                    pipeline_parallel_size=2,
                )
            },
            {},
            "pipeline parallelism",
        ),
        ({"speculative_config": object()}, {}, "speculative decoding"),
        (
            {"model_config": SimpleNamespace(get_head_size=lambda: 64)},
            {},
            "head_size=64",
        ),
        (
            {"shared_kv_cache_layers": {"layer.1": "layer.0"}},
            {},
            "KV-sharing layers",
        ),
        ({}, {"is_ds_v4": True}, "DSv4 packed"),
        ({}, {"is_ds_v41": True}, "DSv4.1 word-pool"),
    ],
)
def test_dense_block_major_rejects_unsupported_features(
    runner_overrides, extra_kwargs, match
):
    from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager

    runner = SimpleNamespace(
        use_spmd=False,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        speculative_config=None,
        model_config=SimpleNamespace(get_head_size=lambda: 128),
        shared_kv_cache_layers={},
    )
    for k, v in runner_overrides.items():
        setattr(runner, k, v)
    kv_cfg = SimpleNamespace(has_mamba_layers=False)
    with pytest.raises(NotImplementedError, match=match):
        KVCacheManager(runner)._check_dense_block_major_supported(
            kv_cfg, **extra_kwargs
        )


def test_kv_cache_spec_rejects_hd64_under_blhnc():
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    from vllm_torchtpu.runner import kv_cache_manager as kcm

    vllm_cfg = _make_vllm_config(backend=AttentionBackendEnum.CUSTOM, layout="BLHNC")
    attn = MagicMock(spec=Attention)
    attn.attn_type = AttentionType.DECODER
    attn.head_size = 64
    attn.num_kv_heads = 2
    runner = SimpleNamespace(
        vllm_config=vllm_cfg,
        cache_config=vllm_cfg.cache_config,
        scheduler_config=vllm_cfg.scheduler_config,
        model_config=SimpleNamespace(is_hybrid=False),
        parallel_config=vllm_cfg.parallel_config,
        _unified_kv_layout=False,
        _uniform_mamba_layout=False,
        _mamba_num_blocks=None,
        _subpage_kernel_block_size=None,
        shared_kv_cache_layers={},
        kv_cache_dtype=torch.bfloat16,
    )
    with (
        patch.object(
            kcm, "get_layers_from_vllm_config", return_value={"layer.0": attn}
        ),
        patch.object(
            TpuPlatform,
            "_find_dense_attention_backend",
            return_value=PallasBatchedRPAAttentionBackend,
        ),
        pytest.raises(NotImplementedError, match="head_dim==64"),
    ):
        kcm.KVCacheManager(runner).get_kv_cache_spec()
