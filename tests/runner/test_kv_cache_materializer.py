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
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import AttentionGroup

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.kv_cache_materializer import (
    PoolPageLayout,
    _can_allocate_attention_cache_directly,
    _pool_attention_geometry,
    compresses_rows,
    format_kv_cache_layout_summary,
    materialize_kv_cache_tensors,
    resolve_block_major_pool_layout,
    stored_rows,
)
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasSparseMLAPoolBackend,
)


class FakeAttentionBackend:
    @staticmethod
    def get_kv_cache_shape(
        num_blocks,
        block_size,
        num_kv_heads,
        head_size,
        cache_dtype_str,
    ):
        return (num_blocks, block_size, num_kv_heads, 2, head_size)


def make_attention_only_config(num_blocks: int = 4) -> KVCacheConfig:
    page_size = 16 * 2 * 2 * 8 * torch.bfloat16.itemsize
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page_size * num_blocks,
                layers=["model.layers.0.self_attn"],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=attn_spec,
            )
        ],
    )


def make_hybrid_config(
    num_blocks: int = 4,
    attn_dtype: torch.dtype = torch.bfloat16,
) -> KVCacheConfig:
    # Size the attention page by the actual KV dtype: the unified pool is
    # born attention-shaped, so the page bytes and the spec dtype have to
    # agree (as the real block-size derivation guarantees).
    page_size = 16 * 2 * 2 * 8 * attn_dtype.itemsize
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=attn_dtype,
        page_size_padded=page_size,
    )
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((2, 8), (2, 4, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_size,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page_size * num_blocks,
                layers=[name],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
            )
            for name in ["model.layers.0.self_attn", "model.layers.1.mamba"]
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=attn_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.1.mamba"],
                kv_cache_spec=mamba_spec,
            ),
        ],
    )


def make_attention_encoder_attention_config(num_blocks: int = 4) -> KVCacheConfig:
    page_size = 16 * 2 * 2 * 8 * torch.bfloat16.itemsize
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
    )
    encoder_spec = EncoderOnlyAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * page_size * num_blocks,
                layers=["model.layers.0.self_attn"],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
            ),
            KVCacheTensor(
                size=2 * page_size * num_blocks,
                layers=["model.layers.2.self_attn"],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
                offset=page_size * num_blocks,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=attn_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.1.encoder_attn"],
                kv_cache_spec=encoder_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.2.self_attn"],
                kv_cache_spec=attn_spec,
            ),
        ],
    )


def make_hybrid_with_encoder_gap_config(num_blocks: int = 4) -> KVCacheConfig:
    page_size = 16 * 2 * 2 * 8 * torch.bfloat16.itemsize
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
    )
    encoder_spec = EncoderOnlyAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        page_size_padded=page_size,
    )
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((2, 8), (2, 4, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_size,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page_size * num_blocks,
                layers=[name],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
            )
            for name in [
                "model.layers.0.self_attn",
                "model.layers.2.self_attn",
                "model.layers.3.mamba",
            ]
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=attn_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.1.encoder_attn"],
                kv_cache_spec=encoder_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.2.self_attn"],
                kv_cache_spec=attn_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.3.mamba"],
                kv_cache_spec=mamba_spec,
            ),
        ],
    )


def make_attention_groups(cfg: KVCacheConfig) -> list[list[AttentionGroup]]:
    return [
        [
            AttentionGroup(
                backend=FakeAttentionBackend,
                layer_names=list(group.layer_names),
                kv_cache_spec=group.kv_cache_spec,
                kv_cache_group_id=gid,
            )
        ]
        for gid, group in enumerate(cfg.kv_cache_groups)
    ]


def test_attention_only_allocates_direct_cache_without_raw_backing():
    cfg = make_attention_only_config(num_blocks=4)
    attn_group = AttentionGroup(
        backend=FakeAttentionBackend,
        layer_names=["model.layers.0.self_attn"],
        kv_cache_spec=cfg.kv_cache_groups[0].kv_cache_spec,
        kv_cache_group_id=0,
    )

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=[[attn_group]],
        kernel_block_sizes=[16],
        device=torch.device("cpu"),
        cache_dtype=torch.bfloat16,
    )

    assert materialized.raw_tensors == []
    attn_cache = materialized.kv_caches["model.layers.0.self_attn"]
    assert isinstance(attn_cache, torch.Tensor)
    assert attn_cache.shape == (4, 16, 2, 2, 8)
    assert attn_cache.dtype == torch.bfloat16
    assert attn_cache.is_contiguous()


def test_direct_attention_materialization_maps_kernel_block_sizes_after_encoder_only_gap():  # noqa: E501
    cfg = make_attention_encoder_attention_config(num_blocks=4)

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=make_attention_groups(cfg),
        kernel_block_sizes=[16, 8],
        device=torch.device("cpu"),
        cache_dtype=torch.bfloat16,
    )

    assert "model.layers.1.encoder_attn" not in materialized.kv_caches
    first_attn_cache = materialized.kv_caches["model.layers.0.self_attn"]
    second_attn_cache = materialized.kv_caches["model.layers.2.self_attn"]
    assert isinstance(first_attn_cache, torch.Tensor)
    assert isinstance(second_attn_cache, torch.Tensor)
    assert first_attn_cache.shape == (4, 16, 2, 2, 8)
    assert second_attn_cache.shape == (8, 8, 2, 2, 8)


@pytest.mark.parametrize("attn_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_hybrid_materializes_one_attention_shaped_pool(attn_dtype):
    cfg = make_hybrid_config(num_blocks=4, attn_dtype=attn_dtype)

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=_hybrid_groups(cfg),
        kernel_block_sizes=[16, 16],
        device=torch.device("cpu"),
        cache_dtype=("fp8" if attn_dtype == torch.float8_e4m3fn else "bfloat16"),
    )

    pool = materialized.raw_tensors[0]
    assert len(materialized.raw_tensors) == 1
    assert pool.dtype == attn_dtype
    assert pool.shape == (4, 16, 2, 2, 8)
    assert materialized.kv_caches["model.layers.0.self_attn"] is pool
    assert materialized.kv_caches["model.layers.1.mamba"] == [pool]


def test_hybrid_materialization_builds_raiden_logical_regions():
    cfg = make_hybrid_config(num_blocks=4, attn_dtype=torch.bfloat16)
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=_hybrid_groups(cfg),
        kernel_block_sizes=[16, 16],
        device=torch.device("cpu"),
        cache_dtype="bfloat16",
    )

    manifest = rpm.build_qwen35_pool_manifest(
        named_kv_caches=materialized.kv_caches,
        kv_cache_groups=cfg.kv_cache_groups,
        raw_tensors=materialized.raw_tensors,
        gdn_geometry=rpm.GdnHeadGeometry(
            local_key_heads=1,
            local_value_heads=1,
            key_head_dim=2,
            value_head_dim=4,
            conv_kernel_size=3,
        ),
        mamba_group_ordinal_by_layer={"model.layers.1.mamba": 0},
    )

    assert manifest.binding == rpm.BINDING_ALIASED_RAW
    assert len(manifest.storages) == 1
    assert manifest.storages[0] is materialized.raw_tensors[0]
    assert len(manifest.pools) == 3
    fa, conv, ssm = manifest.pools
    assert [fa.tag, conv.tag, ssm.tag] == [
        rpm.TAG_FA,
        f"{rpm.TAG_GDN_CONV}.g0",
        f"{rpm.TAG_GDN_SSM}.g0",
    ]
    assert all(pool.num_blocks == 4 for pool in manifest.pools)
    assert all(pool.block_stride_bytes == 1024 for pool in manifest.pools)
    assert ssm.base_offset_bytes == 0
    # Kernel-tied SSM bytes from the geometry (1 V head × 4 × 2 fp32), not
    # from the declared MambaSpec ssm shape.
    assert conv.base_offset_bytes == 1 * 4 * 2 * torch.float32.itemsize
    rpm.verify_storage_binding(
        manifest, materialized.kv_caches, materialized.raw_tensors
    )


def test_hybrid_materialization_skips_encoder_only_kernel_entry():
    cfg = make_hybrid_with_encoder_gap_config(num_blocks=4)

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=make_attention_groups(cfg),
        kernel_block_sizes=[16, 8, 16],
        device=torch.device("cpu"),
        cache_dtype="bfloat16",
    )

    assert "model.layers.1.encoder_attn" not in materialized.kv_caches
    first_attn_cache = materialized.kv_caches["model.layers.0.self_attn"]
    second_attn_cache = materialized.kv_caches["model.layers.2.self_attn"]
    mamba_cache = materialized.kv_caches["model.layers.3.mamba"]
    pool = materialized.raw_tensors[0]
    assert pool.shape == (4, 16, 2, 2, 8)
    assert first_attn_cache is pool
    assert second_attn_cache is pool
    assert mamba_cache == [pool]


@pytest.mark.parametrize("kernel_block_sizes", ([16], [16, 8, 16]))
def test_materialization_rejects_mismatched_kernel_block_size_count(kernel_block_sizes):
    cfg = make_attention_encoder_attention_config(num_blocks=4)

    with pytest.raises(ValueError):
        materialize_kv_cache_tensors(
            kv_cache_config=cfg,
            attn_groups=make_attention_groups(cfg),
            kernel_block_sizes=kernel_block_sizes,
            device=torch.device("cpu"),
            cache_dtype=torch.bfloat16,
        )


def test_hybrid_sparse_mla_pool_is_born_as_the_nope_cache():
    """A sparse MLA layer with a folded indexer cache: the scheduler page
    covers nope + rope + indexer bytes (512 + 64 + 132 per token), the pool
    holds only the NoPE latents, and the state layer shares that pool."""
    block_size, num_blocks = 256, 4
    page_size = block_size * (512 + 64 + 132)
    side_bytes = block_size * (64 + 132)
    attn_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float8_e4m3fn,
        page_size_padded=page_size,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((2, 8), (2, 4, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page_size,
    )
    names = ["model.layers.0.self_attn.attn", "model.layers.1.mamba"]
    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page_size * num_blocks,
                layers=[name],
                layer_stride=page_size * num_blocks,
                block_stride=page_size,
            )
            for name in names
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[names[0]], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=[names[1]], kv_cache_spec=mamba_spec),
        ],
    )
    groups = [
        [
            AttentionGroup(
                backend=PallasSparseMLAPoolBackend,
                layer_names=[names[0]],
                kv_cache_spec=attn_spec,
                kv_cache_group_id=0,
            )
        ],
        [
            AttentionGroup(
                backend=FakeAttentionBackend,
                layer_names=[names[1]],
                kv_cache_spec=mamba_spec,
                kv_cache_group_id=1,
            )
        ],
    ]

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=groups,
        kernel_block_sizes=[block_size, block_size],
        device=torch.device("cpu"),
        cache_dtype="fp8",
        pool_page=PoolPageLayout(torch.uint32, side_bytes),
    )

    (pool,) = materialized.raw_tensors
    assert pool.dtype == torch.uint32
    assert tuple(pool.shape) == (num_blocks, block_size, 128)
    assert materialized.kv_caches[names[0]] is pool
    assert materialized.kv_caches[names[1]] == [pool]

    rope = torch.zeros(num_blocks, block_size, 64, dtype=torch.uint8)
    summary = format_kv_cache_layout_summary(
        kv_cache_config=cfg,
        kv_caches={**materialized.kv_caches, names[0]: (pool, rope)},
        raw_tensors=materialized.raw_tensors,
        attn_groups=groups,
        side_tensors=[rope],
    )
    assert f"{names[0]}: sparse MLA (nope, rope)" in summary
    assert f"side_tensors: count=1 nbytes={rope.nbytes}" in summary


def _hybrid_groups(cfg: KVCacheConfig) -> list[list[AttentionGroup]]:
    attn_group = AttentionGroup(
        backend=FakeAttentionBackend,
        layer_names=["model.layers.0.self_attn"],
        kv_cache_spec=cfg.kv_cache_groups[0].kv_cache_spec,
        kv_cache_group_id=0,
    )
    mamba_group = AttentionGroup(
        backend=FakeAttentionBackend,
        layer_names=["model.layers.1.mamba"],
        kv_cache_spec=cfg.kv_cache_groups[1].kv_cache_spec,
        kv_cache_group_id=1,
    )
    return [[attn_group], [mamba_group]]


def test_pool_fp8_is_born_uninitialized_without_zero_fill(monkeypatch):
    # fp8 pools cannot zero-fill on TPU (and slots are overwritten before
    # use), so the pool must be allocated via torch.empty; the monkeypatch
    # makes any fp8 torch.zeros call fail loudly.
    torch_zeros = torch.zeros

    def zeros_without_fp8(*args, **kwargs):
        if kwargs.get("dtype") in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise RuntimeError("fp8 pool must not require zero_")
        return torch_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", zeros_without_fp8)
    cfg = make_hybrid_config(num_blocks=4, attn_dtype=torch.float8_e4m3fn)

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=_hybrid_groups(cfg),
        kernel_block_sizes=[16, 16],
        device=torch.device("cpu"),
        cache_dtype="fp8",
    )

    attn_cache = materialized.kv_caches["model.layers.0.self_attn"]
    mamba_cache = materialized.kv_caches["model.layers.1.mamba"]

    assert attn_cache.dtype == torch.float8_e4m3fn
    assert attn_cache.shape == (4, 16, 2, 2, 8)
    assert attn_cache is materialized.raw_tensors[0]
    assert isinstance(mamba_cache, list)
    assert len(mamba_cache) == 1
    assert mamba_cache[0] is attn_cache


def test_pool_layout_summary_shows_single_pool_state():
    cfg = make_hybrid_config(num_blocks=4)
    attn_groups = _hybrid_groups(cfg)
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=attn_groups,
        kernel_block_sizes=[16, 16],
        device=torch.device("cpu"),
        cache_dtype="bfloat16",
    )

    summary = format_kv_cache_layout_summary(
        kv_cache_config=cfg,
        kv_caches=materialized.kv_caches,
        raw_tensors=materialized.raw_tensors,
        attn_groups=attn_groups,
    )

    assert "TPU KV cache layout summary:" in summary
    # The raw backing tensor IS the attention-shaped pool (bf16, contiguous,
    # offset 0), and the mamba entry is the single pool view.
    assert "raw[0]: shape=(4, 16, 2, 2, 8) dtype=torch.bfloat16" in summary
    assert "model.layers.1.mamba: mamba states=1" in summary
    assert "state[0]: shape=(4, 16, 2, 2, 8)" in summary
    assert "contiguous=True" in summary
    assert "storage_offset_bytes=0" in summary


def test_hybrid_materialization_workload_a_geometry() -> None:
    attn_spec = FullAttentionSpec(
        block_size=1536,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        page_size_padded=None,
    )
    mamba_spec = MambaSpec(
        block_size=1536,
        shapes=[(274432,)],
        dtypes=[torch.bfloat16],
        page_size_padded=None,
    )

    norm_specs = normalize_kv_cache_specs_for_tpu(
        {
            "model.layers.0.self_attn": attn_spec,
            "model.layers.1.mamba": mamba_spec,
        },
        torch.float8_e4m3fn,
        enable_unified_kv_layout=True,
        attention_backend=PallasAttentionBackend,
    )
    norm_attn = norm_specs["model.layers.0.self_attn"]
    norm_mamba = norm_specs["model.layers.1.mamba"]
    assert norm_attn.page_size_bytes == 786432
    assert norm_mamba.page_size_bytes == 786432

    num_blocks = 2
    pool_page_bytes = norm_attn.page_size_bytes
    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=pool_page_bytes * num_blocks,
                layers=[name],
                layer_stride=pool_page_bytes * num_blocks,
                block_stride=pool_page_bytes,
            )
            for name in ["model.layers.0.self_attn", "model.layers.1.mamba"]
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=norm_attn,
            ),
            KVCacheGroupSpec(
                layer_names=["model.layers.1.mamba"],
                kv_cache_spec=norm_mamba,
            ),
        ],
    )

    attn_groups = [
        [
            AttentionGroup(
                backend=PallasAttentionBackend,
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=norm_attn,
                kv_cache_group_id=0,
            )
        ],
        [
            AttentionGroup(
                backend=PallasAttentionBackend,
                layer_names=["model.layers.1.mamba"],
                kv_cache_spec=norm_mamba,
                kv_cache_group_id=1,
            )
        ],
    ]

    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=attn_groups,
        kernel_block_sizes=[512, 512],
        device=torch.device("cpu"),
        cache_dtype="fp8",
    )

    assert len(materialized.raw_tensors) == 1
    pool = materialized.raw_tensors[0]
    assert pool.dtype == torch.float8_e4m3fn
    assert materialized.kv_caches["model.layers.0.self_attn"] is pool
    assert materialized.kv_caches["model.layers.1.mamba"] == [pool]


@pytest.mark.parametrize("hybrid", [False, True])
def test_native_placements_preserve_pool_budget_and_aliases(hybrid):
    """Whole backing sizes must not multiply allocation by the layer count."""
    from types import SimpleNamespace

    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups

    seed = make_hybrid_config() if hybrid else make_attention_only_config()
    attention = seed.kv_cache_groups[0].kv_cache_spec
    other = seed.kv_cache_groups[-1].kv_cache_spec
    groups = [
        KVCacheGroupSpec(layer_names=["attn.0", "attn.1"], kv_cache_spec=attention),
        KVCacheGroupSpec(layer_names=["alias.0", "alias.1"], kv_cache_spec=other),
    ]
    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "LBNHC"
    num_blocks = 4
    budget = 2 * num_blocks * attention.page_size_bytes

    class _StubVllmConfig:
        def __init__(self, cache_config):
            self.cache_config = cache_config
            self.parallel_config = SimpleNamespace(
                tensor_parallel_size=1,
                data_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            )
            self.attention_config = SimpleNamespace(hisparse_config=None)
            self.model_config = None

        def __getattr__(self, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return None

    config = get_kv_cache_config_from_groups(
        _StubVllmConfig(cache_config), groups, budget
    )
    assert config.num_blocks == num_blocks
    assert all(tensor.size == budget for tensor in config.kv_cache_tensors)
    assert all(len(tensor.layers) == 2 for tensor in config.kv_cache_tensors)

    result = materialize_kv_cache_tensors(
        kv_cache_config=config,
        attn_groups=make_attention_groups(config),
        kernel_block_sizes=[16, 16],
        device=torch.device("cpu"),
        cache_dtype=torch.bfloat16,
    )
    pools = [result.kv_caches[f"attn.{index}"] for index in range(2)]
    assert pools[0] is not pools[1]
    assert sum(pool.nbytes for pool in pools) == budget
    assert len(result.raw_tensors) == (2 if hybrid else 0)
    for index, pool in enumerate(pools):
        alias = result.kv_caches[f"alias.{index}"]
        assert (alias[0] if hybrid else alias) is pool
    pools[0][2].fill_(7)
    assert torch.count_nonzero(pools[0][:2]) == 0
    assert torch.count_nonzero(pools[0][3:]) == 0
    assert torch.count_nonzero(pools[1]) == 0


def test_attention_aliases_reject_mixed_native_shapes():
    """Equal byte budgets do not make differently shaped TPU caches aliases."""
    from dataclasses import replace

    config = make_attention_only_config()
    spec = config.kv_cache_groups[0].kv_cache_spec
    alias = "other.attn"
    config.kv_cache_groups.append(
        KVCacheGroupSpec(
            layer_names=[alias],
            kv_cache_spec=replace(spec, num_kv_heads=1, head_size=16),
        )
    )
    config.kv_cache_tensors.append(replace(config.kv_cache_tensors[0], layers=[alias]))
    with pytest.raises(NotImplementedError, match="identical native cache geometry"):
        materialize_kv_cache_tensors(
            kv_cache_config=config,
            attn_groups=make_attention_groups(config),
            kernel_block_sizes=[16, 16],
            device=torch.device("cpu"),
            cache_dtype=torch.bfloat16,
        )


# Row-compressing full-attention groups (tokens_per_state > 1): a page stores
# block_size // tokens_per_state rows of a block.


def _fa(block_size, tokens_per_state=1):
    return FullAttentionSpec(
        block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=tokens_per_state,
    )


def _mamba_only_config():
    mamba = MambaSpec(block_size=256, shapes=((4, 128),), dtypes=(torch.bfloat16,))
    return KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["m"], kv_cache_spec=mamba)],
    )


def _group(gid, spec):
    return AttentionGroup(
        backend=FakeAttentionBackend,
        layer_names=[f"l{gid}"],
        kv_cache_spec=spec,
        kv_cache_group_id=gid,
    )


def test_split_spec_is_described_by_its_stored_rows():
    split = _fa(512, tokens_per_state=2)
    spec, _, kernel = _pool_attention_geometry(
        _mamba_only_config(), [[_group(0, split)]], {0: 512}
    )
    assert (spec.block_size, spec.tokens_per_state, kernel) == (256, 1, 256)
    assert spec.page_size_bytes == split.page_size_bytes


def test_split_spec_honors_the_runner_kernel_block_size():
    """A smaller kernel block (in tokens) maps to proportionally fewer rows."""
    split = _fa(512, tokens_per_state=2)
    spec, _, kernel = _pool_attention_geometry(
        _mamba_only_config(), [[_group(0, split)]], {0: 256}
    )
    assert (spec.block_size, kernel) == (256, 128)


def test_split_spec_prefers_an_unsplit_group():
    split, plain = _fa(512, tokens_per_state=2), _fa(256)
    spec, _, kernel = _pool_attention_geometry(
        _mamba_only_config(),
        [[_group(0, split)], [_group(1, plain)]],
        {0: 512, 1: 256},
    )
    assert spec is plain and kernel == 256


def test_unsplit_first_group_keeps_its_geometry():
    plain = _fa(256)
    spec, _, kernel = _pool_attention_geometry(
        _mamba_only_config(), [[_group(0, plain)]], {0: 128}
    )
    assert spec is plain and kernel == 128


def test_compressed_mla_spec_is_not_token_split():
    """DSv4's MLA specs compress tokens (tokens_per_state=4); their geometry is
    unchanged."""
    mla = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    spec, _, kernel = _pool_attention_geometry(
        _mamba_only_config(), [[_group(0, mla)], [_group(1, _fa(256))]], {0: 256}
    )
    assert spec is mla and kernel == 256


def test_block_major_pool_rejects_a_row_compressing_spec():
    """The block-major layout comes from the unhalved spec, so it would not
    match a pool allocated from the stored rows: reject the combination."""
    split = _fa(512, tokens_per_state=2)
    cfg = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["a"], kv_cache_spec=split)],
    )
    with pytest.raises(NotImplementedError, match="block-major"):
        resolve_block_major_pool_layout(cfg, 256)


def test_stored_rows_needs_a_whole_number_of_rows():
    assert stored_rows(_fa(512, tokens_per_state=2)) == 256
    assert stored_rows(_fa(512)) == 512
    with pytest.raises(ValueError, match="not a multiple"):
        stored_rows(_fa(512, tokens_per_state=3))


def test_split_spec_normalizes_and_materializes_one_pool():
    """Normalization pads the split spec to its stored rows' page, so the pool
    allocated from the halved geometry matches it."""
    split = FullAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=2,
    )
    mamba = MambaSpec(block_size=1024, shapes=[(4096,)], dtypes=[torch.bfloat16])
    norm = normalize_kv_cache_specs_for_tpu(
        {"model.layers.0.self_attn": split, "model.layers.1.mamba": mamba},
        torch.float8_e4m3fn,
        enable_unified_kv_layout=True,
        attention_backend=PallasAttentionBackend,
    )
    norm_attn = norm["model.layers.0.self_attn"]
    norm_mamba = norm["model.layers.1.mamba"]
    rows_page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        512, 1, 128, torch.float8_e4m3fn
    )
    assert norm_attn.page_size_bytes == rows_page
    assert norm_mamba.page_size_bytes == rows_page

    num_blocks = 2
    names = ["model.layers.0.self_attn", "model.layers.1.mamba"]
    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=rows_page * num_blocks,
                layers=[name],
                layer_stride=rows_page * num_blocks,
                block_stride=rows_page,
            )
            for name in names
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=[names[0]], kv_cache_spec=norm_attn),
            KVCacheGroupSpec(layer_names=[names[1]], kv_cache_spec=norm_mamba),
        ],
    )
    attn_groups = [
        [
            AttentionGroup(
                backend=PallasAttentionBackend,
                layer_names=[name],
                kv_cache_spec=spec,
                kv_cache_group_id=gid,
            )
        ]
        for gid, (name, spec) in enumerate(zip(names, (norm_attn, norm_mamba)))
    ]
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=cfg,
        attn_groups=attn_groups,
        kernel_block_sizes=[1024, 1024],
        device=torch.device("cpu"),
        cache_dtype="fp8",
    )
    assert len(materialized.raw_tensors) == 1
    pool = materialized.raw_tensors[0]
    # 512 stored rows per page, not 1024 (nor a same-bytes (4, 256, ...)).
    assert pool.shape == (2, 512, 1, 4, 128)
    assert materialized.kv_caches[names[0]] is pool
    assert materialized.kv_caches[names[1]] == [pool]


@pytest.mark.parametrize(
    ("unified", "with_mamba"), [(False, True), (True, False), (False, False)]
)
def test_split_spec_needs_the_unified_attention_mamba_pool(unified, with_mamba):
    """Only the unified attention+mamba pool allocates the stored rows; the
    other layouts would allocate block_size rows on a stored-rows budget."""
    specs = {"model.layers.0.self_attn": _fa(1024, tokens_per_state=2)}
    if with_mamba:
        specs["model.layers.1.mamba"] = MambaSpec(
            block_size=1024, shapes=[(4096,)], dtypes=[torch.bfloat16]
        )
    with pytest.raises(NotImplementedError, match="unified attention\\+mamba"):
        normalize_kv_cache_specs_for_tpu(
            specs,
            torch.bfloat16,
            enable_unified_kv_layout=unified,
            attention_backend=PallasAttentionBackend,
        )
    # An exempt layer is left to its owner.
    normalize_kv_cache_specs_for_tpu(
        specs,
        torch.bfloat16,
        enable_unified_kv_layout=unified,
        exempt_layers={"model.layers.0.self_attn"},
        attention_backend=PallasAttentionBackend,
    )


def test_raiden_geometry_rejects_a_row_compressing_spec():
    """KV offload derives its page geometry from the full block size."""
    from vllm_torchtpu.offload.raiden_store import resolve_attention_geometry

    cfg = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["a"], kv_cache_spec=_fa(512, tokens_per_state=2)
            )
        ],
    )
    with pytest.raises(NotImplementedError, match="tokens_per_state"):
        resolve_attention_geometry(SimpleNamespace(), cfg)


def test_direct_attention_allocation_rejects_mixed_attention_group():
    """A group holding two distinct attention specs must not take the direct
    allocation path."""
    spec_a = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    spec_b = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    mixed_group = KVCacheGroupSpec(
        layer_names=["layer.0", "layer.1"],
        kv_cache_spec=UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={"layer.0": spec_a, "layer.1": spec_b},
        ),
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[mixed_group],
    )
    assert _can_allocate_attention_cache_directly(cfg) is False


def test_compresses_rows_handles_uniform_type_kv_cache_specs():
    """compresses_rows must unwrap UniformTypeKVCacheSpecs instead of reading
    tokens_per_state off the wrapper (which raises NotImplementedError)."""
    mla = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    mla_group_spec = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"layer.0": mla}
    )
    assert compresses_rows(mla_group_spec) is False

    compressed_fa = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    fa_group_spec = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"layer.0": compressed_fa}
    )
    assert compresses_rows(fa_group_spec) is True
