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
"""Unit tests for SlidingWindowMLASpec and dual-bank HMA KV region de-aliasing."""

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.attention import Attention, MLAAttention
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.kv_cache_materializer import can_share_attention_cache
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
)
from vllm_torchtpu.layers.adapter.owned_kv_cache import TpuOwnedKVCache
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.kv_cache_manager import (
    DcpShardedAttentionLayer,
    KVCacheManager,
    LoopSourceAttentionLayer,
    _mla_with_full_attention_only,
    _resolve_attention_regions,
    check_kv_caches_cover_block_ids,
)


@dataclass
class _DualBankLayer:
    """Stand-in explicitly conforming to ``LoopSourceAttentionLayer``."""

    loop_source_layer_name: str | None = None
    use_sparse: bool = False


def _make_vllm_config(
    *,
    layout: KVCacheLayout = KVCacheLayout.LBNHC,
    disable_hybrid: bool = False,
    num_blocks: int = 4,
):
    return SimpleNamespace(
        additional_config={},
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=disable_hybrid,
            max_model_len=1048576,
            max_num_batched_tokens=1024,
            max_num_seqs=8,
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=num_blocks,
            kv_sharing_fast_prefill=False,
            prefix_cache_retention_interval=None,
        ),
        model_config=SimpleNamespace(max_model_len=1048576),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        speculative_config=None,
        num_prefill_lookahead_tokens=0,
    )


def _build_dual_bank_kv_config(
    prelude: int,
    loop: int,
    coda: int,
    *,
    mtp: int,
    block_size: int = 1024,
    num_blocks: int = 4,
    vllm_config=None,
):
    """Build MLA + SWA-MLA + Indexer specs with dual-bank prefix sources."""
    first, end = prelude + loop, prelude + 2 * loop
    eff = end + coda
    page_bytes = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
        block_size, 576, torch.float8_e4m3fn
    ) + VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        block_size, 1, 129, torch.uint8
    )
    mla_kw = dict(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=page_bytes,
    )
    idx_base = VllmTPUDeepseekV32IndexerBackend.customize_spec(
        MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=129, dtype=torch.uint8
        )
    )
    idx_spec = MLAAttentionSpec(
        block_size=idx_base.block_size,
        num_kv_heads=idx_base.num_kv_heads,
        head_size=idx_base.head_size,
        dtype=idx_base.dtype,
        page_size_padded=page_bytes,
    )
    specs: dict[str, MLAAttentionSpec] = {}
    ctx: dict[str, SimpleNamespace | _DualBankLayer] = {}
    anchors = (
        {0, 1, 2, 4, 8, 16}
        if (prelude, loop, coda) == (4, 6, 2)
        else {0, 1, *range(2, first, 4), *range(end, eff, 4)}
    )
    for slot in range(eff):
        if slot in anchors:
            k_name = f"model.layers.{slot}.self_attn.indexer.k_cache"
            specs[k_name] = idx_spec
            ctx[k_name] = MagicMock(spec=DeepseekV32IndexerCache)
        name = f"model.layers.{slot}.self_attn.mla_attn"
        if first <= slot < end:
            specs[name] = SlidingWindowMLASpec(
                **mla_kw, sliding_window=128, dcp_sharded=False
            )
            ctx[name] = _DualBankLayer(
                use_sparse=True,
                loop_source_layer_name=f"model.layers.{slot - loop}.self_attn.mla_attn",
            )
        else:
            specs[name] = MLAAttentionSpec(**mla_kw)
            ctx[name] = _DualBankLayer(use_sparse=True, loop_source_layer_name=None)
    for d in range(mtp):
        k_name = f"draft_model.layers.{d}.self_attn.indexer.k_cache"
        specs[k_name] = idx_spec
        ctx[k_name] = MagicMock(spec=DeepseekV32IndexerCache)
        d_name = f"draft_model.layers.{d}.self_attn.mla_attn"
        specs[d_name] = MLAAttentionSpec(**mla_kw)
        ctx[d_name] = _DualBankLayer(use_sparse=True, loop_source_layer_name=None)

    cfg = vllm_config or _make_vllm_config(
        layout=KVCacheLayout.LBNHC, num_blocks=num_blocks
    )
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        groups = get_kv_cache_groups(cfg, specs)
    max_group = max(len(g.layer_names) for g in groups)
    kv_config = get_kv_cache_config_from_groups(
        cfg, groups, max_group * num_blocks * specs[next(iter(specs))].page_size_bytes
    )
    return specs, ctx, groups, kv_config


def test_backends_advertise_blnhc_with_lbnhc_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLA and indexer backends advertise BLNHC after default LBNHC; plain
    PallasAttentionBackend stays on LBNHC unless VLLM_TPU_BLOCK_MAJOR_KV=1."""
    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "0")
    assert PallasAttentionBackend.supported_kv_cache_layouts() == (KVCacheLayout.LBNHC,)
    for backend in (
        PallasMLAttentionBackend,
        VllmTPUDeepseekV32IndexerBackend,
    ):
        layouts = backend.supported_kv_cache_layouts()
        assert layouts[0] == KVCacheLayout.LBNHC
        assert KVCacheLayout.BLNHC in layouts

    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "1")
    assert PallasAttentionBackend.supported_kv_cache_layouts() == (KVCacheLayout.BLNHC,)
    assert PallasMLAttentionBackend.supported_kv_cache_layouts() == (
        KVCacheLayout.BLNHC,
    )
    assert VllmTPUDeepseekV32IndexerBackend.supported_kv_cache_layouts() == (
        KVCacheLayout.BLNHC,
    )


def test_pad_native_attention_regions_skips_block_outermost() -> None:
    """Under BLNHC, MLA-family specs skip padding only when distinct
    (region, geometry) arrays fit within the scheduler's bytes_per_block."""
    cfg = _make_vllm_config(layout=KVCacheLayout.BLNHC)
    idx_spec = VllmTPUDeepseekV32IndexerBackend.customize_spec(
        MLAAttentionSpec(
            block_size=1024, num_kv_heads=1, head_size=129, dtype=torch.uint8
        )
    )
    mla_native = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        1024, 1, 576, torch.float8_e4m3fn
    )
    idx_native = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        1024, 1, 129, torch.uint8
    )
    mla_kw = dict(
        block_size=1024,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=mla_native,
    )
    cfg.compilation_config = SimpleNamespace(
        static_forward_context={
            "mla.0": SimpleNamespace(use_sparse=False),
            "mla.1": SimpleNamespace(use_sparse=False),
            "swa_mla.0": SimpleNamespace(use_sparse=False),
            "swa_mla.1": SimpleNamespace(use_sparse=False),
            "swa_mla.2": SimpleNamespace(use_sparse=False),
            "full.0": SimpleNamespace(),
            "swa.0": SimpleNamespace(),
            "index.0": MagicMock(spec=DeepseekV32IndexerCache),
            "index.1": MagicMock(spec=DeepseekV32IndexerCache),
        }
    )
    manager = KVCacheManager(
        SimpleNamespace(vllm_config=cfg, cache_config=cfg.cache_config)
    )

    # MLA before indexer: SWA at offset 0 shares mla.0's native array, so
    # total distinct (region, geometry) bytes == M + I == bytes_per_block.
    mla_first_specs = {
        "mla.0": MLAAttentionSpec(**mla_kw),
        "index.0": idx_spec,
        "mla.1": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        assert (
            manager._pad_native_attention_regions(
                mla_first_specs, PallasMLAttentionBackend
            )
            == mla_first_specs
        )

    # Indexer before MLA: SWA at offset 0 misses mla.0 (at offset I) and would
    # allocate I + 2*M against I + M budgeted -> must pad instead of skipping.
    idx_first_specs = {
        "index.0": idx_spec,
        "mla.0": MLAAttentionSpec(**mla_kw),
        "mla.1": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded_idx_first = manager._pad_native_attention_regions(
            idx_first_specs, PallasMLAttentionBackend
        )
    assert {s.page_size_bytes for s in padded_idx_first.values()} == {
        mla_native + idx_native
    }

    # Multi-layer per-spec non-colliding case: 2 MLA + 1 indexer in the full
    # group (offsets 0, M, 2*M; budget 2*M + I) with 2 SWA MLA layers (offsets
    # 0, M). Both SWA layers overlay MLA offsets, so distinct bytes == 2*M + I
    # == bytes_per_block -> skips padding. (Catches dropping len(layer_names)*.)
    assert idx_native < mla_native
    multi_skip_specs = {
        "mla.0": MLAAttentionSpec(**mla_kw),
        "mla.1": MLAAttentionSpec(**mla_kw),
        "index.0": idx_spec,
        "swa_mla.0": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
        "swa_mla.1": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        assert (
            manager._pad_native_attention_regions(
                multi_skip_specs, PallasMLAttentionBackend
            )
            == multi_skip_specs
        )

    # Multi-layer per-spec colliding case: 2 indexers + 1 MLA in the full group
    # (offsets 0, I, 2*I) with 3 SWA MLA layers (offsets 0, M, 2*M; budget 3*M).
    # Distinct bytes == 2*I + 4*M > 3*M -> must pad. (Dropping index * page
    # would collapse distinct bytes to I + 2*M < 3*M and falsely skip padding.)
    multi_pad_specs = {
        "index.0": idx_spec,
        "index.1": idx_spec,
        "mla.0": MLAAttentionSpec(**mla_kw),
        "swa_mla.0": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
        "swa_mla.1": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
        "swa_mla.2": SlidingWindowMLASpec(**mla_kw, sliding_window=128),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded_multi = manager._pad_native_attention_regions(
            multi_pad_specs, PallasMLAttentionBackend
        )
    assert {s.page_size_bytes for s in padded_multi.values()} == {
        mla_native + idx_native
    }

    # Two MLA groups with differing geometries at offset 0 exceed max(M1, M2)
    # under BLNHC -> must pad instead of skipping.
    small_mla_native = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        1024, 1, 256, torch.float8_e4m3fn
    )
    diff_geom_specs = {
        "mla.0": MLAAttentionSpec(**mla_kw),
        "mla.1": SlidingWindowMLASpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            cache_dtype_str="fp8",
            sliding_window=128,
            page_size_padded=small_mla_native,
        ),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded_diff = manager._pad_native_attention_regions(
            diff_geom_specs, PallasMLAttentionBackend
        )
    assert {s.page_size_bytes for s in padded_diff.values()} == {
        mla_native + small_mla_native
    }

    # Pure-attention HMA with incompatible native geometries must still be
    # padded under BLNHC so native arrays fit the scheduler budget.
    full_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        256, 1, 512, torch.float8_e4m3fn
    )
    swa_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        256, 6, 256, torch.float8_e4m3fn
    )
    assert full_page != swa_page
    plain_specs = {
        "full.0": FullAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.float8_e4m3fn,
            page_size_padded=max(full_page, swa_page),
        ),
        "swa.0": SlidingWindowSpec(
            block_size=256,
            num_kv_heads=6,
            head_size=256,
            dtype=torch.float8_e4m3fn,
            sliding_window=1024,
            page_size_padded=max(full_page, swa_page),
        ),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded = manager._pad_native_attention_regions(
            plain_specs, PallasAttentionBackend
        )
    assert {s.page_size_bytes for s in padded.values()} == {full_page + swa_page}

    # Mixing MLA-family specs with a plain FullAttentionSpec must also still be
    # padded under BLNHC (distinguishes all(...) from any(...)).
    mla_page = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        256, 1, 576, torch.float8_e4m3fn
    )
    drafter_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        256, 2, 128, torch.float8_e4m3fn
    )
    assert mla_page != drafter_page
    mixed_max = max(mla_page, drafter_page)
    mixed_specs = {
        "mla.0": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.float8_e4m3fn,
            cache_dtype_str="fp8",
            page_size_padded=mixed_max,
        ),
        "swa_mla.0": SlidingWindowMLASpec(
            block_size=256,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.float8_e4m3fn,
            cache_dtype_str="fp8",
            sliding_window=128,
            page_size_padded=mixed_max,
        ),
        "full.0": FullAttentionSpec(
            block_size=256,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            page_size_padded=mixed_max,
        ),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded_mixed = manager._pad_native_attention_regions(
            mixed_specs, PallasAttentionBackend
        )
    assert {s.page_size_bytes for s in padded_mixed.values()} == {
        mla_page + drafter_page
    }


@pytest.mark.parametrize("layout", ["LBNHC", "BLNHC"])
@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("disable_hma", [False, True])
def test_get_kv_cache_spec_emits_sliding_window_mla_spec(
    layout: str, use_sparse: bool, disable_hma: bool
) -> None:
    """MLAAttention layers (dense & sparse) emit SlidingWindowMLASpec and
    pad MLA-family pages under LBNHC while keeping native pages under BLNHC."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout=layout
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = disable_hma
    full_mla = MagicMock(spec=MLAAttention)
    full_mla.head_size = 576
    full_mla.use_sparse = use_sparse
    full_mla.sliding_window = None
    assert not isinstance(full_mla, DcpShardedAttentionLayer)

    swa_mla = MagicMock(spec=MLAAttention)
    swa_mla.head_size = 576
    swa_mla.use_sparse = use_sparse
    swa_mla.sliding_window = 128
    swa_mla.dcp_sharded = False
    assert isinstance(swa_mla, DcpShardedAttentionLayer)

    indexer = MagicMock(spec=DeepseekV32IndexerCache)
    indexer.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=129, dtype=torch.uint8
    )

    runner.vllm_config.compilation_config.static_forward_context = {
        "layers.0.mla": full_mla,
        "layers.1.mla": swa_mla,
        "layers.0.indexer": indexer,
    }
    # Patching to PallasAttentionBackend also verifies dense SlidingWindowMLASpec
    # is normalized through PallasMLAttentionBackend rather than plain attention.
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
    ):
        specs = runner.get_kv_cache_spec()

    assert isinstance(specs["layers.0.mla"], MLAAttentionSpec)
    assert not isinstance(specs["layers.0.mla"], SlidingWindowMLASpec)
    assert specs["layers.0.mla"].dcp_sharded is True
    assert isinstance(specs["layers.1.mla"], SlidingWindowMLASpec)
    assert specs["layers.1.mla"].sliding_window == 128
    assert specs["layers.1.mla"].dcp_sharded is False
    assert isinstance(specs["layers.0.indexer"], MLAAttentionSpec)
    assert specs["layers.0.indexer"].dtype == torch.uint8

    dense_mla_native = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        16, 1, 576, torch.float8_e4m3fn
    )
    mla_native = (
        PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
            16, 576, torch.float8_e4m3fn
        )
        if use_sparse
        else dense_mla_native
    )
    idx_native = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        16, 1, 129, torch.uint8
    )
    assert idx_native < mla_native

    if layout == "BLNHC" or disable_hma:
        assert specs["layers.0.mla"].page_size_bytes == mla_native
        assert specs["layers.1.mla"].page_size_bytes == mla_native
        assert specs["layers.0.indexer"].page_size_bytes == idx_native
    else:
        expected_lbnhc = mla_native + idx_native
        for name in ("layers.0.mla", "layers.1.mla", "layers.0.indexer"):
            assert specs[name].page_size_bytes == expected_lbnhc


def test_get_kv_cache_spec_hma_off_preserves_native_indexer_page_size() -> None:
    """With HMA off under LBNHC, indexer pages stay native instead of padding
    to MLA's 1024-token page size."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    runner = _build_mock_cpu_runner(
        block_size=1024, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout="LBNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = True

    full_mla = MagicMock(spec=MLAAttention)
    full_mla.head_size = 576
    full_mla.use_sparse = True
    full_mla.sliding_window = None

    swa_mla = MagicMock(spec=MLAAttention)
    swa_mla.head_size = 576
    swa_mla.use_sparse = True
    swa_mla.sliding_window = 128

    indexer = MagicMock(spec=DeepseekV32IndexerCache)
    indexer.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=1024, num_kv_heads=1, head_size=129, dtype=torch.uint8
    )

    runner.vllm_config.compilation_config.static_forward_context = {
        "layers.0.mla": full_mla,
        "layers.1.mla": swa_mla,
        "layers.0.indexer": indexer,
    }
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
    ):
        specs = runner.get_kv_cache_spec()

    mla_native = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
        1024, 576, torch.float8_e4m3fn
    )
    idx_native = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        1024, 1, 129, torch.uint8
    )
    assert idx_native < mla_native
    assert specs["layers.0.mla"].page_size_bytes == mla_native
    assert specs["layers.1.mla"].page_size_bytes == mla_native
    assert specs["layers.0.indexer"].page_size_bytes == idx_native


def test_check_kv_caches_cover_block_ids_validates_sliding_window_mla() -> None:
    """SlidingWindowMLASpec caches keep num_blocks in dim 0 and stay validated."""
    swa = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=128,
    )
    kv_cache_tensors = [KVCacheTensor(1024, ["swa.0"], 1024, 256, 0)]
    # Passes when tuple (sparse MLA) or single tensor (DSv4.1/dense) covers num_blocks.
    check_kv_caches_cover_block_ids(
        {"swa.0": (torch.zeros((4, 16)), torch.zeros((4, 8)))},
        kv_cache_tensors,
        4,
        lambda _: swa,
    )
    check_kv_caches_cover_block_ids(
        {"swa.0": torch.zeros((4, 16))},
        kv_cache_tensors,
        4,
        lambda _: swa,
    )
    # Fails loudly when either a tuple element or a single tensor is undersized.
    with pytest.raises(ValueError, match="holds 2 blocks"):
        check_kv_caches_cover_block_ids(
            {"swa.0": (torch.zeros((4, 16)), torch.zeros((2, 8)))},
            kv_cache_tensors,
            4,
            lambda _: swa,
        )
    with pytest.raises(ValueError, match="holds 1 blocks"):
        check_kv_caches_cover_block_ids(
            {"swa.0": torch.zeros((1, 16))},
            kv_cache_tensors,
            4,
            lambda _: swa,
        )


@pytest.mark.parametrize(
    ("prelude", "loop", "coda", "mtp", "expected_default_collisions"),
    [
        (26, 28, 24, 1, 4),
        (26, 28, 24, 0, 4),
        (4, 6, 2, 0, 2),
        (4, 6, 2, 1, 2),
        (6, 8, 8, 0, 4),
    ],
)
def test_dual_bank_region_resolution_avoids_aliasing_without_extra_hbm(
    prelude: int, loop: int, coda: int, mtp: int, expected_default_collisions: int
) -> None:
    """Dual-bank SWA layers never alias their prefix source region."""
    specs, ctx, groups, kv_config = _build_dual_bank_kv_config(
        prelude, loop, coda, mtp=mtp
    )
    defaults = {
        name: (t.offset + i * t.layer_stride, t.block_stride)
        for t in kv_config.kv_cache_tensors
        for i, name in enumerate(t.layers)
    }
    default_collisions = [
        name
        for name, mod in ctx.items()
        if isinstance(mod, LoopSourceAttentionLayer)
        and (src := mod.loop_source_layer_name) is not None
        and defaults[name] == defaults[src]
    ]
    assert len(default_collisions) == expected_default_collisions

    resolved = _resolve_attention_regions(
        kv_config.kv_cache_tensors,
        ctx,
        specs.__getitem__,
        {},
        vllm_config=_make_vllm_config(layout=KVCacheLayout.LBNHC),
        kv_cache_groups=groups,
    )
    for name, mod in ctx.items():
        if (
            isinstance(mod, LoopSourceAttentionLayer)
            and (src := mod.loop_source_layer_name) is not None
        ):
            assert resolved[name] != resolved[src]
    for group in groups:
        assert len({resolved[n] for n in group.layer_names}) == len(group.layer_names)
    assert {resolved[n] for n, m in ctx.items() if getattr(m, "use_sparse", False)} == {
        defaults[n] for n, m in ctx.items() if getattr(m, "use_sparse", False)
    }
    if (prelude, loop, coda, mtp) == (26, 28, 24, 1):
        stride = kv_config.kv_cache_tensors[0].layer_stride
        for slot, pos in ((78, 14), (79, 14), (80, 15), (81, 15)):
            assert (
                resolved[f"model.layers.{slot}.self_attn.mla_attn"][0] // stride == pos
            )


def test_initialize_kv_cache_binds_non_aliasing_sparse_mla_tensors() -> None:
    """Real KVCacheManager.initialize_kv_cache binds distinct tensors on collision."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout="LBNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    runner.vllm_config.cache_config.num_gpu_blocks_override = 2
    _, ctx, groups, kv_config = _build_dual_bank_kv_config(
        4, 6, 2, mtp=0, block_size=16, num_blocks=2, vllm_config=runner.vllm_config
    )
    runner.vllm_config.compilation_config.static_forward_context = ctx
    runner.block_table_cpu = torch.zeros((1, 2), dtype=torch.int32)
    tables = [
        MagicMock(**{"get_cpu_tensor.return_value": runner.block_table_cpu})
        for _ in groups
    ]
    runner.input_batch = SimpleNamespace(block_table=tables)

    with (
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
        patch("vllm_torchtpu.runner.kv_cache_manager.mla_dispatch.admit_layer"),
        patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"),
    ):
        runner.initialize_kv_cache(kv_config)

    bound = mock_bind.call_args.args[0]
    for name, mod in ctx.items():
        if (
            isinstance(mod, LoopSourceAttentionLayer)
            and (src := mod.loop_source_layer_name) is not None
        ):
            assert bound[name][0] is not bound[src][0]
    for group in groups:
        bound_ids = {
            id(bound[n][0]) if isinstance(bound[n], tuple) else id(bound[n])
            for n in group.layer_names
        }
        assert len(bound_ids) == len(group.layer_names)
    assert (
        len(
            {id(bound[n][0]) for n, m in ctx.items() if getattr(m, "use_sparse", False)}
        )
        == 6
    )


def test_initialize_kv_cache_dealiases_blnhc_dual_bank_collisions() -> None:
    """Under BLNHC with Full MLA before Indexer, dual-bank collisions arise
    when prelude_layers == 0 (or on a PP stage without prelude) or when
    cycles >= 3 aligns a later cycle onto cycle 0; de-aliasing resolves them
    within existing Full MLA regions without extra HBM."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout="BLNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    num_blocks = 2
    runner.vllm_config.cache_config.num_gpu_blocks_override = num_blocks
    mla_page = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
        16, 576, torch.float8_e4m3fn
    )
    idx_spec = VllmTPUDeepseekV32IndexerBackend.customize_spec(
        MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=129, dtype=torch.uint8
        )
    )
    idx_page = idx_spec.page_size_bytes
    full_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=mla_page,
        num_head_slots=1,
        state_content_bytes=mla_page // 16,
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=128,
        dcp_sharded=False,
        page_size_padded=mla_page,
        num_head_slots=1,
        state_content_bytes=mla_page // 16,
    )

    # Case 1: prelude=0, loop=4, coda=2 under BLNHC (native unpadded pages).
    # Cycle-1 SWA layers land at 0..3*M, directly colliding with cycle-0 sources.
    full_names = [f"full.{i}" for i in range(6)]
    idx_names = ["idx.0", "idx.1"]
    swa_names = [f"swa.{i}" for i in range(4)]
    ctx: dict[str, object] = (
        {n: _DualBankLayer(use_sparse=True) for n in full_names}
        | {n: MagicMock(spec=DeepseekV32IndexerCache) for n in idx_names}
        | {
            f"swa.{i}": _DualBankLayer(
                use_sparse=True, loop_source_layer_name=f"full.{i}"
            )
            for i in range(4)
        }
    )
    block_stride = len(full_names) * mla_page + len(idx_names) * idx_page
    total_size = num_blocks * block_stride
    full_group = KVCacheGroupSpec(
        layer_names=full_names + idx_names,
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={n: full_spec for n in full_names}
            | {n: idx_spec for n in idx_names},
        ),
    )
    swa_group = KVCacheGroupSpec(layer_names=swa_names, kv_cache_spec=swa_spec)
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(total_size, full_names, mla_page, block_stride, 0),
            KVCacheTensor(
                total_size,
                idx_names,
                idx_page,
                block_stride,
                len(full_names) * mla_page,
            ),
            KVCacheTensor(total_size, swa_names, mla_page, block_stride, 0),
        ],
        kv_cache_groups=[full_group, swa_group],
    )
    runner.vllm_config.compilation_config.static_forward_context = ctx
    runner.block_table_cpu = torch.zeros((1, num_blocks), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(
        block_table=[
            MagicMock(**{"get_cpu_tensor.return_value": runner.block_table_cpu})
            for _ in kv_config.kv_cache_groups
        ]
    )

    with (
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache") as mock_bind,
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
        patch("vllm_torchtpu.runner.kv_cache_manager.mla_dispatch.admit_layer"),
        patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"),
    ):
        runner.initialize_kv_cache(kv_config)

    bound = mock_bind.call_args.args[0]
    for i in range(4):
        assert bound[f"swa.{i}"][0] is not bound[f"full.{i}"][0]
    for group in kv_config.kv_cache_groups:
        bound_ids = {
            id(bound[n][0]) if isinstance(bound[n], tuple) else id(bound[n])
            for n in group.layer_names
        }
        assert len(bound_ids) == len(group.layer_names)
    assert len({id(bound[n][0]) for n in full_names + swa_names}) == len(full_names)

    # Case 2: prelude=4, loop=4, cycles=3, coda=2 under BLNHC.
    # Cycle-1 SWA overlays prelude (0..3*M, no collision), while cycle-2 SWA
    # lands at 4..7*M and collides with cycle-0 sources (full.4..full.7).
    full_c3 = [f"full.{i}" for i in range(10)]
    swa_c1 = [f"c1.{i}" for i in range(4)]
    swa_c2 = [f"c2.{i}" for i in range(4)]
    swa_c3 = swa_c1 + swa_c2
    ctx_c3: dict[str, object] = (
        {n: _DualBankLayer(use_sparse=True) for n in full_c3}
        | {n: MagicMock(spec=DeepseekV32IndexerCache) for n in idx_names}
        | {
            f"c1.{i}": _DualBankLayer(
                use_sparse=True, loop_source_layer_name=f"full.{4 + i}"
            )
            for i in range(4)
        }
        | {
            f"c2.{i}": _DualBankLayer(
                use_sparse=True, loop_source_layer_name=f"full.{4 + i}"
            )
            for i in range(4)
        }
    )
    specs_c3: dict[str, MLAAttentionSpec | SlidingWindowMLASpec] = (
        {n: full_spec for n in full_c3}
        | {n: idx_spec for n in idx_names}
        | {n: swa_spec for n in swa_c3}
    )
    stride_c3 = len(full_c3) * mla_page + len(idx_names) * idx_page
    size_c3 = num_blocks * stride_c3
    tensors_c3 = [
        KVCacheTensor(size_c3, full_c3, mla_page, stride_c3, 0),
        KVCacheTensor(size_c3, idx_names, idx_page, stride_c3, len(full_c3) * mla_page),
        KVCacheTensor(size_c3, swa_c3, mla_page, stride_c3, 0),
    ]
    groups_c3 = [
        KVCacheGroupSpec(
            layer_names=full_c3 + idx_names,
            kv_cache_spec=UniformTypeKVCacheSpecs(
                block_size=16,
                kv_cache_specs={n: full_spec for n in full_c3}
                | {n: idx_spec for n in idx_names},
            ),
        ),
        KVCacheGroupSpec(layer_names=swa_c3, kv_cache_spec=swa_spec),
    ]
    defaults_c3 = {
        name: (t.offset + i * t.layer_stride, t.block_stride)
        for t in tensors_c3
        for i, name in enumerate(t.layers)
    }
    assert all(defaults_c3[f"c1.{i}"] != defaults_c3[f"full.{4 + i}"] for i in range(4))
    assert all(defaults_c3[f"c2.{i}"] == defaults_c3[f"full.{4 + i}"] for i in range(4))
    resolved_c3 = _resolve_attention_regions(
        tensors_c3,
        ctx_c3,
        specs_c3.__getitem__,
        {},
        vllm_config=_make_vllm_config(layout=KVCacheLayout.BLNHC),
        kv_cache_groups=groups_c3,
    )
    for i in range(4):
        assert resolved_c3[f"c1.{i}"] != resolved_c3[f"full.{4 + i}"]
        assert resolved_c3[f"c2.{i}"] != resolved_c3[f"full.{4 + i}"]
    assert len({resolved_c3[n] for n in swa_c3}) == len(swa_c3)
    full_regions = {resolved_c3[n] for n in full_c3}
    assert {resolved_c3[n] for n in swa_c3}.issubset(full_regions)


def test_resolve_attention_regions_tight_cycle_and_impossible_single_region() -> None:
    """Augmenting path resolves tight cycles; 1-region pool degrades safely."""
    base_kw = dict(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=16 * 576,
    )
    spec, swa = (
        MLAAttentionSpec(**base_kw),
        SlidingWindowMLASpec(**base_kw, sliding_window=8),
    )
    stride = 2 * 16 * 576
    tensors = [
        KVCacheTensor(3 * stride, ["full.0", "full.1", "full.2"], stride, 16 * 576, 0),
        KVCacheTensor(3 * stride, ["swa.0", "swa.1", "swa.2"], stride, 16 * 576, 0),
    ]
    specs = {f"full.{i}": spec for i in range(3)} | {f"swa.{i}": swa for i in range(3)}
    ctx = {f"full.{i}": SimpleNamespace(use_sparse=True) for i in range(3)} | {
        f"swa.{i}": _DualBankLayer(use_sparse=True, loop_source_layer_name=f"full.{i}")
        for i in range(3)
    }
    assert not isinstance(ctx["full.0"], LoopSourceAttentionLayer)
    assert isinstance(ctx["swa.0"], LoopSourceAttentionLayer)
    cfg = _make_vllm_config(layout=KVCacheLayout.LBNHC)
    resolved = _resolve_attention_regions(
        tensors, ctx, specs.__getitem__, {}, vllm_config=cfg
    )
    assert len({resolved[f"swa.{i}"] for i in range(3)}) == 3
    assert all(resolved[f"swa.{i}"] != resolved[f"full.{i}"] for i in range(3))

    single = [
        KVCacheTensor(stride, ["full.0"], stride, 16 * 576, 0),
        KVCacheTensor(stride, ["swa.0"], stride, 16 * 576, 0),
    ]
    single_resolved = _resolve_attention_regions(
        single, ctx, specs.__getitem__, {}, vllm_config=cfg
    )
    assert single_resolved["swa.0"] == single_resolved["full.0"]
    noop = _resolve_attention_regions(
        [tensors[0]], ctx, specs.__getitem__, {}, vllm_config=cfg
    )
    assert [noop[f"full.{i}"][0] // stride for i in range(3)] == [0, 1, 2]


class _DummyOwnedKVCache(TpuOwnedKVCache):
    def __init__(
        self,
        one_block_shape: tuple[int, ...],
        loop_source_layer_name: str | None = None,
    ) -> None:
        self._one_block_shape = one_block_shape
        self.loop_source_layer_name = loop_source_layer_name

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, ...]:
        return (num_blocks, *self._one_block_shape[1:])

    def get_attn_backend(self):
        return PallasMLAttentionBackend

    def get_kv_cache_spec(self, vllm_config):
        return None


@pytest.mark.parametrize("kind", ["attention_subpage", "owned_mla", "indexer_vs_dense"])
def test_resolve_attention_regions_respects_geometry_buckets(kind: str) -> None:
    """Moved layers land only in regions of their own geometry bucket, never in
    an unused region of a different split, owned shape, or indexer kind."""
    page_bytes = 16 * 576
    stride = 2 * page_bytes
    r0, r1 = (0, page_bytes), (stride, page_bytes)
    tensors = [
        KVCacheTensor(3 * stride, ["src.0", "src.1"], stride, page_bytes, 0),
        KVCacheTensor(3 * stride, ["other.0"], stride, page_bytes, 2 * stride),
        KVCacheTensor(3 * stride, ["dst.0", "dst.1"], stride, page_bytes, 0),
    ]
    subpage_layout: dict[str, tuple[int, int]] = {}
    if kind == "attention_subpage":
        full_spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=page_bytes,
        )
        swa_spec = SlidingWindowSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            sliding_window=64,
            page_size_padded=page_bytes,
        )
        specs = {
            "src.0": full_spec,
            "src.1": full_spec,
            "other.0": full_spec,
            "dst.0": swa_spec,
            "dst.1": swa_spec,
        }
        ctx = {
            "src.0": SimpleNamespace(),
            "src.1": SimpleNamespace(),
            "other.0": SimpleNamespace(),
            "dst.0": _DualBankLayer(loop_source_layer_name="src.0"),
            "dst.1": SimpleNamespace(),
        }
        # Same kbs=16, different split (1 vs 2): dst must not move into r2.
        subpage_layout = {
            "src.0": (16, 1),
            "src.1": (16, 1),
            "dst.0": (16, 1),
            "dst.1": (16, 1),
            "other.0": (16, 2),
        }
    elif kind == "owned_mla":
        mla_spec = MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            page_size_padded=page_bytes,
        )
        swa_spec = SlidingWindowMLASpec(
            block_size=16,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            sliding_window=64,
            page_size_padded=page_bytes,
        )
        specs = {
            "src.0": mla_spec,
            "src.1": mla_spec,
            "other.0": mla_spec,
            "dst.0": swa_spec,
            "dst.1": swa_spec,
        }
        ctx = {
            "src.0": _DummyOwnedKVCache((1, 16, 576)),
            "src.1": _DummyOwnedKVCache((1, 16, 576)),
            "other.0": _DummyOwnedKVCache((1, 32, 288)),
            "dst.0": _DummyOwnedKVCache((1, 16, 576), loop_source_layer_name="src.0"),
            "dst.1": _DummyOwnedKVCache((1, 16, 576)),
        }
    else:
        # At block_size=1024, VllmTPUDeepseekV32IndexerBackend uses
        # SEQ_ALONG_LANE (1, 33, 4, 1024) whereas dense PallasMLAttentionBackend
        # uses (1, 256, 4, 256), giving genuinely distinct native geometries.
        mla_spec = MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=129,
            dtype=torch.uint8,
            page_size_padded=page_bytes,
        )
        swa_spec = SlidingWindowMLASpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=129,
            dtype=torch.uint8,
            sliding_window=64,
            page_size_padded=page_bytes,
        )
        specs = {
            "src.0": mla_spec,
            "src.1": mla_spec,
            "other.0": mla_spec,
            "dst.0": swa_spec,
            "dst.1": swa_spec,
        }
        ctx = {
            "src.0": SimpleNamespace(use_sparse=False),
            "src.1": SimpleNamespace(use_sparse=False),
            "other.0": MagicMock(spec=DeepseekV32IndexerCache),
            "dst.0": _DualBankLayer(use_sparse=False, loop_source_layer_name="src.0"),
            "dst.1": SimpleNamespace(use_sparse=False),
        }

    resolved = _resolve_attention_regions(
        tensors,
        ctx,
        specs.__getitem__,
        subpage_layout,
        vllm_config=_make_vllm_config(layout=KVCacheLayout.LBNHC),
    )
    assert resolved["dst.0"] == r1
    assert resolved["dst.1"] == r0


def test_resolve_attention_regions_warns_on_mixed_geometry_descriptor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skipping a colliding descriptor with mixed geometry buckets logs a warning."""
    page_bytes = 16 * 576
    stride = 2 * page_bytes
    mla_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=page_bytes,
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=64,
        page_size_padded=page_bytes,
    )
    idx_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=129,
        dtype=torch.uint8,
        page_size_padded=page_bytes,
    )
    tensors = [
        KVCacheTensor(2 * stride, ["src.0", "src.1"], stride, page_bytes, 0),
        KVCacheTensor(2 * stride, ["dst.0", "idx.0"], stride, page_bytes, 0),
    ]
    specs = {
        "src.0": mla_spec,
        "src.1": mla_spec,
        "dst.0": swa_spec,
        "idx.0": idx_spec,
    }
    ctx = {
        "src.0": SimpleNamespace(use_sparse=True),
        "src.1": SimpleNamespace(use_sparse=True),
        "dst.0": _DualBankLayer(use_sparse=True, loop_source_layer_name="src.0"),
        "idx.0": MagicMock(spec=DeepseekV32IndexerCache),
    }
    with caplog.at_level(logging.WARNING):
        resolved = _resolve_attention_regions(
            tensors,
            ctx,
            specs.__getitem__,
            {},
            vllm_config=_make_vllm_config(layout=KVCacheLayout.LBNHC),
        )
    assert resolved["dst.0"] == resolved["src.0"]
    assert any("incompatible geometry buckets" in rec.message for rec in caplog.records)


def test_resolve_attention_regions_preserves_same_group_sibling_tensors() -> None:
    """When vLLM splits one UniformTypeKVCacheSpecs group into multiple
    KVCacheTensors, reassignment must never alias a same-group sibling tensor."""
    page_bytes = 16 * 576
    stride = 2 * page_bytes
    r0, r1, r2, r3 = (
        (0, page_bytes),
        (stride, page_bytes),
        (2 * stride, page_bytes),
        (3 * stride, page_bytes),
    )
    spec_a = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=64,
        dcp_sharded=True,
        page_size_padded=page_bytes,
    )
    spec_b = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=64,
        dcp_sharded=False,
        page_size_padded=page_bytes,
    )
    full_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=page_bytes,
    )
    specs = {
        "src.0": full_spec,
        "src.1": full_spec,
        "src.2": full_spec,
        "src.3": full_spec,
        "dst.0": spec_a,
        "dst.1": spec_a,
        "sib.0": spec_b,
    }
    ctx = {
        "src.0": SimpleNamespace(use_sparse=True),
        "src.1": SimpleNamespace(use_sparse=True),
        "src.2": SimpleNamespace(use_sparse=True),
        "src.3": SimpleNamespace(use_sparse=True),
        "dst.0": _DualBankLayer(use_sparse=True, loop_source_layer_name="src.0"),
        "dst.1": SimpleNamespace(use_sparse=True),
        "sib.0": SimpleNamespace(use_sparse=True),
    }
    # dst.0, dst.1 (tensor 1) and sib.0 (tensor 2) belong to the same group.
    shared_group = KVCacheGroupSpec(
        layer_names=["dst.0", "dst.1", "sib.0"],
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"dst.0": spec_a, "dst.1": spec_a, "sib.0": spec_b},
        ),
    )
    src_group = KVCacheGroupSpec(
        layer_names=["src.0", "src.1", "src.2", "src.3"],
        kv_cache_spec=full_spec,
    )

    # Case 1: 4 pool regions (r0..r3); sib.0 sits at r2, so dst.0 must move to
    # r3 instead of aliasing its same-group sibling at r2.
    tensors_4 = [
        KVCacheTensor(
            4 * stride, ["src.0", "src.1", "src.2", "src.3"], stride, page_bytes, 0
        ),
        KVCacheTensor(4 * stride, ["dst.0", "dst.1"], stride, page_bytes, 0),
        KVCacheTensor(4 * stride, ["sib.0"], stride, page_bytes, 2 * stride),
    ]
    cfg = _make_vllm_config(layout=KVCacheLayout.LBNHC)
    resolved = _resolve_attention_regions(
        tensors_4,
        ctx,
        specs.__getitem__,
        {},
        vllm_config=cfg,
        kv_cache_groups=[src_group, shared_group],
    )
    assert resolved["dst.0"] != resolved["src.0"]
    assert resolved["dst.0"] == r3
    assert resolved["sib.0"] == r2
    assert len({resolved[n] for n in shared_group.layer_names}) == 3

    # Case 2: only 2 pool regions (r0, r1) where r0 is forbidden by src.0 and
    # r1 is occupied by same-group sibling sib.0. Reassignment must refuse to
    # alias sib.0 and keep distinct group regions.
    shared_group_2 = KVCacheGroupSpec(
        layer_names=["dst.0", "sib.0"],
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"dst.0": spec_a, "sib.0": spec_b},
        ),
    )
    tensors_2 = [
        KVCacheTensor(2 * stride, ["src.0", "src.1"], stride, page_bytes, 0),
        KVCacheTensor(2 * stride, ["dst.0"], stride, page_bytes, 0),
        KVCacheTensor(2 * stride, ["sib.0"], stride, page_bytes, stride),
    ]
    src_group_2 = KVCacheGroupSpec(
        layer_names=["src.0", "src.1"],
        kv_cache_spec=full_spec,
    )
    resolved_2 = _resolve_attention_regions(
        tensors_2,
        ctx,
        specs.__getitem__,
        {},
        vllm_config=cfg,
        kv_cache_groups=[src_group_2, shared_group_2],
    )
    assert resolved_2["dst.0"] == r0
    assert resolved_2["sib.0"] == r1
    assert len({resolved_2[n] for n in shared_group_2.layer_names}) == 2


def test_initialize_kv_cache_enforces_total_budget_under_blnhc() -> None:
    """Under BLNHC, initialize_kv_cache bounds total allocated bytes across all
    regions by kv_cache_tensors[0].size (catching unpadded I + 2*M overruns)."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout="BLNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    num_blocks = 2
    mla_native = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        16, 1, 576, torch.float8_e4m3fn
    )
    idx_native = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        16, 1, 129, torch.uint8
    )
    idx_spec = VllmTPUDeepseekV32IndexerBackend.customize_spec(
        MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=129, dtype=torch.uint8
        )
    )
    mla_spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=mla_native,
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        sliding_window=8,
        page_size_padded=mla_native,
    )
    # Indexer at offset 0, MLA at offset I, SWA at offset 0: block_stride = I + M.
    block_stride = idx_native + mla_native
    total_size = num_blocks * block_stride
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(total_size, ["idx.0"], idx_native, block_stride, 0),
            KVCacheTensor(total_size, ["mla.0"], mla_native, block_stride, idx_native),
            KVCacheTensor(total_size, ["swa.0"], mla_native, block_stride, 0),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["idx.0", "mla.0"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=16,
                    kv_cache_specs={"idx.0": idx_spec, "mla.0": mla_spec},
                ),
            ),
            KVCacheGroupSpec(layer_names=["swa.0"], kv_cache_spec=swa_spec),
        ],
    )
    runner.vllm_config.compilation_config.static_forward_context = {
        "idx.0": MagicMock(spec=DeepseekV32IndexerCache),
        "mla.0": SimpleNamespace(use_sparse=False),
        "swa.0": SimpleNamespace(use_sparse=False),
    }
    runner.block_table_cpu = torch.zeros((1, 2), dtype=torch.int32)
    tables = [
        MagicMock(**{"get_cpu_tensor.return_value": runner.block_table_cpu})
        for _ in kv_config.kv_cache_groups
    ]
    runner.input_batch = SimpleNamespace(block_table=tables)

    with (
        patch("vllm_torchtpu.utils.tpu_bind_kv_cache"),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.has_kv_transfer_group",
            return_value=False,
        ),
        patch("vllm_torchtpu.runner.kv_cache_manager.synchronize_tensors"),
        pytest.raises(AssertionError, match="exceed the total KV cache budget"),
    ):
        runner.initialize_kv_cache(kv_config)


def test_can_share_attention_cache_rejects_sliding_window_mla_and_pads_regions() -> (
    None
):
    """SlidingWindowMLASpec is excluded from shared dense-attention caches so
    distinct MLA geometries are budgeted separately in _pad_native_attention_regions."""
    swa_small = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
        sliding_window=64,
        page_size_padded=16384,
    )
    swa_large = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=128,
        page_size_padded=16384,
    )
    assert not can_share_attention_cache(
        [swa_small, swa_large], PallasMLAttentionBackend
    )
    cfg = _make_vllm_config(layout=KVCacheLayout.LBNHC)
    cfg.compilation_config = SimpleNamespace(
        static_forward_context={
            "swa.0": SimpleNamespace(use_sparse=False),
            "swa.1": SimpleNamespace(use_sparse=False),
        }
    )
    manager = KVCacheManager(
        SimpleNamespace(vllm_config=cfg, cache_config=cfg.cache_config)
    )
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded = manager._pad_native_attention_regions(
            {"swa.0": swa_small, "swa.1": swa_large}, PallasMLAttentionBackend
        )
    small_bytes = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        16, 1, 256, torch.bfloat16
    )
    large_bytes = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        16, 1, 512, torch.bfloat16
    )
    assert {s.page_size_bytes for s in padded.values()} == {small_bytes + large_bytes}


def test_mla_with_sliding_window_and_plain_drafter_pads_uniformly() -> None:
    """An MLAAttention layer with sliding_window disqualifies
    _mla_with_full_attention_only so a smaller plain drafter is padded uniformly."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    full_mla = MagicMock(spec=MLAAttention)
    full_mla.head_size = 576
    full_mla.use_sparse = False
    full_mla.sliding_window = None
    full_mla.dcp_sharded = True

    swa_mla = MagicMock(spec=MLAAttention)
    swa_mla.head_size = 576
    swa_mla.use_sparse = False
    swa_mla.sliding_window = 128
    swa_mla.dcp_sharded = False

    drafter = MagicMock(spec=Attention)
    drafter.attn_type = AttentionType.DECODER
    drafter.num_kv_heads = 2
    drafter.head_size = 128
    drafter.sliding_window = None
    drafter.kv_sharing_target_layer_name = None
    drafter.get_attn_backend.return_value = PallasAttentionBackend
    drafter.impl = SimpleNamespace(kv_cache_quantized_dtype=None)

    assert _mla_with_full_attention_only({"mla": full_mla, "draft": drafter})
    assert not _mla_with_full_attention_only(
        {"mla": full_mla, "swa": swa_mla, "draft": drafter}
    )

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.bfloat16, kv_cache_layout="LBNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = False
    layers = {"target.full": full_mla, "target.swa": swa_mla, "draft.attn": drafter}
    runner.vllm_config.compilation_config.static_forward_context = layers
    with (
        patch.object(
            TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
        ),
        patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        specs = runner.get_kv_cache_spec()

    assert runner._hybrid_uniform_page_size_bytes is not None
    assert len({s.page_size_bytes for s in specs.values()}) == 1
    assert isinstance(specs["target.swa"], SlidingWindowMLASpec)
    assert isinstance(specs["draft.attn"], FullAttentionSpec)


def test_dcp_sharded_protocol_contract() -> None:
    """VllmTPUMLAAttention implements DcpShardedAttentionLayer (default True),
    subclasses can override it to False, and non-conforming layers default to True."""
    from tests.runner.test_kv_cache_manager import _build_mock_cpu_runner

    tpu_mla = object.__new__(VllmTPUMLAAttention)
    tpu_mla.head_size = 576
    tpu_mla.use_sparse = False
    tpu_mla.sliding_window = None
    assert isinstance(tpu_mla, DcpShardedAttentionLayer)
    assert tpu_mla.dcp_sharded is True

    class _ReplicatedMLAAttention(VllmTPUMLAAttention):
        dcp_sharded: bool = False

    replicated_swa = object.__new__(_ReplicatedMLAAttention)
    replicated_swa.head_size = 576
    replicated_swa.use_sparse = False
    replicated_swa.sliding_window = 128
    assert isinstance(replicated_swa, DcpShardedAttentionLayer)
    assert replicated_swa.dcp_sharded is False

    runner = _build_mock_cpu_runner(
        block_size=16, kv_cache_dtype=torch.float8_e4m3fn, kv_cache_layout="BLNHC"
    )
    runner.scheduler_config.disable_hybrid_kv_cache_manager = True

    plain_mla = MagicMock(spec=MLAAttention)
    plain_mla.head_size = 576
    plain_mla.use_sparse = False
    plain_mla.sliding_window = None
    plain_mla.dcp_shard = False  # misspelled attribute must be ignored
    assert not isinstance(plain_mla, DcpShardedAttentionLayer)

    non_sharded_full = MagicMock(spec=MLAAttention)
    non_sharded_full.head_size = 576
    non_sharded_full.use_sparse = False
    non_sharded_full.sliding_window = None
    non_sharded_full.dcp_sharded = False
    assert isinstance(non_sharded_full, DcpShardedAttentionLayer)

    runner.vllm_config.compilation_config.static_forward_context = {
        "layers.0.mla": plain_mla,
        "layers.1.mla": non_sharded_full,
        "layers.2.mla": tpu_mla,
        "layers.3.mla": replicated_swa,
    }
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
    ):
        specs = runner.get_kv_cache_spec()

    assert specs["layers.0.mla"].dcp_sharded is True
    assert specs["layers.1.mla"].dcp_sharded is False
    assert specs["layers.2.mla"].dcp_sharded is True
    assert specs["layers.3.mla"].dcp_sharded is False


def test_pad_native_attention_regions_raises_on_missing_layer_module() -> None:
    """Missing a layer in compilation_config.static_forward_context raises
    instead of silently guessing its geometry."""
    cfg = _make_vllm_config(layout=KVCacheLayout.LBNHC)
    cfg.compilation_config = SimpleNamespace(
        static_forward_context={"mla.0": SimpleNamespace(use_sparse=False)}
    )
    manager = KVCacheManager(
        SimpleNamespace(vllm_config=cfg, cache_config=cfg.cache_config)
    )
    specs = {
        "mla.0": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
        ),
        "swa.missing": SlidingWindowMLASpec(
            block_size=16,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            sliding_window=8,
        ),
    }
    with (
        patch(
            "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
            return_value=None,
        ),
        pytest.raises(KeyError, match="swa.missing"),
    ):
        manager._pad_native_attention_regions(specs, PallasMLAttentionBackend)


def test_pad_native_attention_regions_sizes_sparse_mla_from_sparse_specs() -> None:
    """_pad_native_attention_regions sizes sparse MLA layers from their sparse
    (nope, rope) geometry rather than the dense MLA shape."""
    block_size = 16
    sparse_bytes = PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
        block_size, 576, torch.float8_e4m3fn
    )
    dense_bytes = PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
        block_size, 1, 576, torch.float8_e4m3fn
    )
    assert sparse_bytes != dense_bytes
    idx_bytes = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        block_size, 1, 129, torch.uint8
    )

    cfg = _make_vllm_config(layout=KVCacheLayout.LBNHC)
    cfg.compilation_config = SimpleNamespace(
        static_forward_context={
            "mla.0": SimpleNamespace(use_sparse=True),
            "swa.0": SimpleNamespace(use_sparse=True),
            "idx.0": MagicMock(spec=DeepseekV32IndexerCache),
        }
    )
    manager = KVCacheManager(
        SimpleNamespace(vllm_config=cfg, cache_config=cfg.cache_config)
    )
    mla_kw = dict(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=sparse_bytes,
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=129,
        dtype=torch.uint8,
        page_size_padded=sparse_bytes,
    )
    specs = {
        "mla.0": MLAAttentionSpec(**mla_kw),
        "idx.0": idx_spec,
        "swa.0": SlidingWindowMLASpec(**mla_kw, sliding_window=8),
    }
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        padded = manager._pad_native_attention_regions(specs, PallasMLAttentionBackend)
    assert {s.page_size_bytes for s in padded.values()} == {sparse_bytes + idx_bytes}
