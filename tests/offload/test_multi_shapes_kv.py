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
"""Multi-shape KV layouts, decided from the recorded per-layer specs.

`has_multi_shapes_kv_caches` used to match the architecture against
DeepSeek-V4 and GLM-5.2. It now decides from the per-layer specs of all
workers recorded at the engine-core / worker hook, and refuses to answer
before they are recorded. These tests pin the decision and the geometry
`resolve_kernel_geometry` resolves on the worker and the flattened scheduler
configs of each layout, over KV cache configs planned as vLLM plans them.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.config import CacheConfig
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from tests.offload.test_offloading_config_build_patch import (
    _kv_cache_config as _qwen_hybrid_kv_cache_config,
)
from tests.offload.test_offloading_config_build_patch import (
    _mixed_mla_kv_cache_config,
)
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.offload import raiden_store

NUM_BLOCKS = 4


def _config(groups: list[tuple[str, object]]) -> KVCacheConfig:
    """A worker's KV cache config as vLLM v0.33 plans it
    (`get_kv_cache_config_from_groups`): per group, one tensor for each
    distinct spec, each sized to the whole backing allocation and placed at
    its byte offset. vLLM needs a block-outermost layout only when two or
    more groups have different page sizes; TPU then sets BLHNC (DeepSeek-V4),
    and otherwise resolves the layer-outermost LBNHC (GLM-5.2, DeepSeek-V3.2,
    MiniMax M3)."""
    kv_cache_groups = [
        KVCacheGroupSpec(names.split(","), spec) for names, spec in groups
    ]
    page_sizes = {
        leaf.page_size_bytes
        for group in kv_cache_groups
        for leaf in raiden_store.iter_leaf_kv_cache_specs(group.kv_cache_spec)
    }
    block_outermost = len(kv_cache_groups) > 1 and len(page_sizes) > 1
    cache_config = CacheConfig(num_gpu_blocks_override=NUM_BLOCKS)
    cache_config.kv_cache_layout = "BLHNC" if block_outermost else "LBNHC"
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=cache_config,
    )
    return get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, 1 << 40)


def _uniform(block_size: int, leaves: dict[str, object]) -> tuple[str, object]:
    return ",".join(leaves), UniformTypeKVCacheSpecs(
        block_size=block_size, kv_cache_specs=leaves
    )


def _minimax_m3(*, int4: bool, layers: int = 3) -> KVCacheConfig:
    """MiniMax M3 at TP8 / DCP4: per layer a ``[K | V]`` cache of 4 KV heads,
    an index cache and, for 4-bit caches (profile agentx-int4), a scale
    cache; the DSpark drafter's K/V layers, promoted to full attention with
    the hybrid manager off, join the same group."""
    block, head_dim, kv_heads = 128, 128, 4
    dtype = torch.uint8 if int4 else torch.float8_e4m3fn
    kv_width = 2 * head_dim * kv_heads // (2 if int4 else 1)
    index_width = head_dim // 2 + 4 if int4 else head_dim
    leaves: dict[str, object] = {}
    for i in range(layers):
        prefix = f"model.layers.{i}.self_attn.attn"
        leaves[prefix] = MLAAttentionSpec(
            block_size=block, num_kv_heads=1, head_size=kv_width, dtype=dtype
        )
        leaves[f"{prefix}.index_cache"] = MLAAttentionSpec(
            block_size=block, num_kv_heads=1, head_size=index_width, dtype=dtype
        )
        if int4:
            leaves[f"{prefix}.scale_cache"] = MLAAttentionSpec(
                block_size=block, num_kv_heads=1, head_size=8, dtype=torch.float32
            )
    for i in range(2):
        # The runner gives each K/V leaf at least its backend page: one fp8
        # KV head's K and V (two rows) padded to four.
        leaves[f"draft_model.layers.{i}.self_attn.attn"] = FullAttentionSpec(
            block_size=block,
            num_kv_heads=1,
            head_size=head_dim,
            dtype=torch.float8_e4m3fn,
            sliding_window=4096,
            is_draft=True,
            page_size_padded=PallasAttentionBackend.get_kv_cache_page_size_bytes(
                block, 1, head_dim, torch.float8_e4m3fn
            ),
        )
    return _config([_uniform(block, leaves)])


def _deepseek_v4() -> KVCacheConfig:
    """DeepSeek-V4: compressed (CSA, HCA) and sliding-window MLA caches next
    to indexer keys, each kind in its own group."""
    block = 256
    csa = MLAAttentionSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=584,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    hca = MLAAttentionSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        tokens_per_state=128,
    )
    indexer = MLAAttentionSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    swa = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=128,
    )
    return _config(
        [
            _uniform(block, {"l0.attn": csa, "l0.indexer": indexer, "l1.attn": hca}),
            ("l0.swa,l1.swa", swa),
        ]
    )


def _mla_only(*, draft: bool = False) -> KVCacheConfig:
    """DeepSeek-V3 / Kimi: one MLA latent shape (the MTP layer's too)."""
    mla = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    leaves: dict[str, object] = {"l0": mla, "l1": mla, "mtp": mla}
    if draft:
        # An EAGLE drafter's K/V next to the target's MLA caches.
        leaves["draft"] = FullAttentionSpec(
            block_size=256, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
        )
        return _config([_uniform(256, leaves)])
    return _config([("l0,l1,mtp", mla)])


def _dense() -> KVCacheConfig:
    attn = FullAttentionSpec(
        block_size=256, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )
    return _config([("l0,l1", attn)])


def _deepseek_v3_2() -> KVCacheConfig:
    """DeepSeek-V3.2: the MLA latent and the DSA indexer keys (fp8 keys plus
    scales, declared by `DeepseekV32IndexerCache` as an MLA spec) in one
    group. Main sent it down the single-shape path, which stops at an
    assertion; it now takes the per-array path."""
    block = 256
    return _config(
        [
            _uniform(
                block,
                {
                    "l0.attn": MLAAttentionSpec(
                        block_size=block,
                        num_kv_heads=1,
                        head_size=576,
                        dtype=torch.uint8,
                    ),
                    "l0.indexer": MLAAttentionSpec(
                        block_size=block,
                        num_kv_heads=1,
                        head_size=132,
                        dtype=torch.uint8,
                    ),
                },
            )
        ]
    )


_LAYOUTS = {
    "minimax_m3_int4": _minimax_m3(int4=True),
    "minimax_m3_fp8": _minimax_m3(int4=False),
    "deepseek_v4": _deepseek_v4(),
    "glm_5_2": _mixed_mla_kv_cache_config(num_blocks=NUM_BLOCKS),
    "deepseek_v3_2": _deepseek_v3_2(),
    "deepseek_v3": _mla_only(),
    "deepseek_v3_eagle": _mla_only(draft=True),
    "llama": _dense(),
    "qwen3_5_hybrid": _qwen_hybrid_kv_cache_config(),
}
_MULTI_SHAPES_LAYOUTS = (
    "minimax_m3_int4",
    "minimax_m3_fp8",
    "deepseek_v4",
    "glm_5_2",
    "deepseek_v3_2",
)

# `resolve_kernel_geometry` on each multi-shape layout:
# layout -> (worker config's geometry, flattened scheduler config's geometry).
# The geometry is (kernel block, per-block shapes, KV dtypes, device block).
# A full-attention leaf (the MiniMax M3 DSpark drafter's K/V layers, one fp8
# KV head of 128) adds its backend page, K/V padded from two rows to four,
# and its padded page bytes; it comes from the recorded specs, so the
# scheduler sees it too. The scheduler's config keeps one MLA leaf per group,
# so its MLA shapes are the first leaf's (#3688 makes them cover every leaf).
_DRAFTER = (128, 1, 4, 128, 65536)
_EXPECTED_GEOMETRY = {
    "minimax_m3_int4": (
        (
            128,
            {(128, 1, 512), (128, 1, 68), (128, 1, 8), _DRAFTER},
            {torch.uint8, torch.float32, torch.float8_e4m3fn},
            128,
        ),
        (
            128,
            {(128, 1, 512), _DRAFTER},
            {torch.uint8, torch.float8_e4m3fn},
            128,
        ),
    ),
    "minimax_m3_fp8": (
        (
            128,
            {(128, 1, 1024), (128, 1, 128), _DRAFTER},
            {torch.float8_e4m3fn},
            128,
        ),
        (128, {(128, 1, 1024), _DRAFTER}, {torch.float8_e4m3fn}, 128),
    ),
    "deepseek_v4": (
        (256, {(64, 1, 584), (64, 1, 132), (2, 1, 1024)}, {torch.uint8}, 256),
        (256, {(64, 1, 584)}, {torch.uint8}, 256),
    ),
    "glm_5_2": (
        (256, {(256, 1, 576), (256, 1, 256)}, {torch.uint8}, 256),
        (256, {(256, 1, 576)}, {torch.uint8}, 256),
    ),
    "deepseek_v3_2": (
        (256, {(256, 1, 576), (256, 1, 132)}, {torch.uint8}, 256),
        (256, {(256, 1, 576)}, {torch.uint8}, 256),
    ),
}


@pytest.fixture(autouse=True)
def _nothing_recorded():
    with patch.object(raiden_store, "_all_ranks_leaf_kv_cache_specs", None):
        yield


def test_vllm_planned_tensors_span_the_whole_allocation():
    # `_worker_kv_bytes_per_block` reads the first tensor's size, which vLLM
    # sets to the whole allocation: every leaf's page for one block, the
    # drafter's padded backend page included.
    worker = _LAYOUTS["minimax_m3_int4"]
    leaves = worker.kv_cache_groups[0].kv_cache_spec.kv_cache_specs.values()
    drafter_pages = [
        leaf.page_size_bytes for leaf in leaves if type(leaf) is FullAttentionSpec
    ]
    assert drafter_pages == [_DRAFTER[-1]] * 2
    assert {t.size for t in worker.kv_cache_tensors} == {
        NUM_BLOCKS * sum(leaf.page_size_bytes for leaf in leaves)
    }
    assert raiden_store._worker_kv_bytes_per_block(worker) == sum(
        leaf.page_size_bytes for leaf in leaves
    )


def test_decision_needs_the_recorded_specs():
    with pytest.raises(RuntimeError, match="were not recorded"):
        raiden_store.has_multi_shapes_kv_caches()
    with pytest.raises(RuntimeError, match="were not recorded"):
        raiden_store.resolve_kernel_geometry(SimpleNamespace(), _LAYOUTS["glm_5_2"])


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_decision_from_the_recorded_specs(layout):
    # Recorded at the engine-core / worker hook from the per-worker configs,
    # so the scheduler, whose config keeps one spec per group, and the
    # workers decide alike.
    # deepseek_v3_eagle (one MLA geometry and a drafter K/V leaf) is not
    # multi-shape: the decision counts MLA-family geometries only.
    raiden_store.record_all_ranks_leaf_kv_cache_specs([_LAYOUTS[layout]] * 8)
    assert raiden_store.has_multi_shapes_kv_caches() is (
        layout in _MULTI_SHAPES_LAYOUTS
    )


def test_resolve_kernel_geometry_rejects_heterogeneous_single_group():
    """Single-group mixed MLA + drafter K/V (deepseek_v3_eagle) must still be
    rejected on the single-shape path rather than silently adopting one leaf."""
    cfg = _LAYOUTS["deepseek_v3_eagle"]
    raiden_store.record_all_ranks_leaf_kv_cache_specs([cfg])
    with pytest.raises(AssertionError, match="uniform full-attention"):
        raiden_store.resolve_kernel_geometry(SimpleNamespace(), cfg)


def test_resolve_attention_geometry_accepts_uniform_single_group():
    """Single-group UniformTypeKVCacheSpecs with identical full-attention
    leaves must resolve to their shared geometry."""
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0", "attn.1"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=16,
                    kv_cache_specs={"attn.0": spec, "attn.1": spec},
                ),
            )
        ],
    )
    vllm_config = MagicMock()
    vllm_config.model_config.get_head_size.return_value = 64
    vllm_config.model_config.use_mla = False
    with patch.object(
        raiden_store,
        "_attention_backend_page",
        return_value=(16, (16, 2, 64)),
    ):
        spec0, kbs, shape = raiden_store.resolve_attention_geometry(vllm_config, cfg)
    assert spec0 == spec
    assert (kbs, shape) == (16, (16, 2, 64))


def test_resolve_attention_geometry_rejects_heterogeneous_hybrid_attention_group():
    """Multi-group hybrid resolution must check every attention leaf in every
    group, not only each group's representative spec."""
    spec_a = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    spec_b = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    page_bytes = max(spec_a.page_size_bytes, spec_b.page_size_bytes)
    spec_a = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        page_size_padded=page_bytes,
    )
    spec_b = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.bfloat16,
        page_size_padded=page_bytes,
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((2, 8),),
        dtypes=(torch.bfloat16,),
        page_size_padded=page_bytes,
    )
    cfg = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0", "attn.1"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=16,
                    kv_cache_specs={"attn.0": spec_a, "attn.1": spec_b},
                ),
            ),
            KVCacheGroupSpec(layer_names=["mamba.0"], kv_cache_spec=mamba),
        ],
    )
    with (
        patch(
            "vllm_torchtpu.platforms.tpu_block_size_utils.unified_kv_layout_enabled",
            return_value=True,
        ),
        pytest.raises(AssertionError, match="disagree on geometry"),
    ):
        raiden_store.resolve_attention_geometry(SimpleNamespace(), cfg)


@pytest.mark.parametrize("declared", [False, True])
def test_one_sparse_mla_geometry_is_multi_shape_where_declared(monkeypatch, declared):
    # A sparse-MLA model whose layers share one geometry (Hy4-Flash keeps its
    # indexer state outside the KV cache spec) still splits each layer's
    # cache into (nope, rope) arrays of different shapes, which its model
    # directory declares.
    raiden_store.record_all_ranks_leaf_kv_cache_specs([_LAYOUTS["deepseek_v3"]] * 8)
    assert raiden_store.has_multi_shapes_kv_caches() is False
    turn_on(monkeypatch, sparse_mla_kv_arrays_multi_shape=declared)
    assert raiden_store.has_multi_shapes_kv_caches() is declared


def test_a_layout_without_mla_layers_ignores_the_declaration(monkeypatch):
    # The declaration only covers one MLA geometry: a dense model has none.
    raiden_store.record_all_ranks_leaf_kv_cache_specs([_LAYOUTS["llama"]] * 8)
    turn_on(monkeypatch, sparse_mla_kv_arrays_multi_shape=True)
    assert raiden_store.has_multi_shapes_kv_caches() is False


@pytest.mark.parametrize("layout", _MULTI_SHAPES_LAYOUTS)
def test_geometry_on_worker_and_flattened_scheduler_config(layout):
    worker = _LAYOUTS[layout]
    scheduler = generate_scheduler_kv_cache_config([worker])
    raiden_store.record_all_ranks_leaf_kv_cache_specs([worker] * 8)
    with (
        # The TPU full-attention backend, as the drafter's layers select it
        # in the engine core (no model).
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
            "_find_dense_attention_backend",
            return_value=None,
        ),
        patch(
            "vllm.v1.attention.selector.get_attn_backend",
            return_value=PallasAttentionBackend,
        ),
        patch("vllm.config.set_current_vllm_config", return_value=nullcontext()),
    ):
        worker_geometry = raiden_store.resolve_kernel_geometry(MagicMock(), worker)
        scheduler_geometry = raiden_store.resolve_kernel_geometry(
            MagicMock(), scheduler
        )
    assert (worker_geometry, scheduler_geometry) == _EXPECTED_GEOMETRY[layout]


@pytest.mark.parametrize("int4", [True, False])
def test_draft_kv_layer_names_minimax_m3(int4):
    # The DSpark drafter's sliding-window K/V leaves next to the MLA caches.
    config = _minimax_m3(int4=int4)
    assert raiden_store.draft_kv_layer_names(config) == {
        "draft_model.layers.0.self_attn.attn",
        "draft_model.layers.1.self_attn.attn",
    }


@pytest.mark.parametrize("layout", ["deepseek_v3", "deepseek_v3_eagle", "llama"])
def test_draft_kv_layer_names_without_sliding_window_drafter(layout):
    assert raiden_store.draft_kv_layer_names(_LAYOUTS[layout]) == set()


def test_draft_kv_layer_names_keeps_target_sliding_window_layers():
    # A target sliding-window K/V layer next to MLA caches, promoted to full
    # attention under --disable-hybrid-kv-cache-manager, is not the
    # drafter's (no KVCacheSpec.is_draft): it stays in the host store.
    window = FullAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=4096,
    )
    mla = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    config = _config([_uniform(128, {"l0.attn": mla, "l1.attn": window})])
    assert raiden_store.draft_kv_layer_names(config) == set()


def test_sliding_window_spec_drafter_leaves_are_not_skipped_on_either_side():
    # With the hybrid manager on, a drafter's window layer stays a
    # SlidingWindowSpec. The workers register only FullAttentionSpec K/V
    # leaves, so the spec must not subtract its pages either: both sides see
    # no drafter layer, and skip_draft_kv raises "found no sliding-window
    # drafter K/V layers" instead of sizing the host pool past
    # cpu_bytes_to_use.
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    def window(is_draft):
        return SlidingWindowSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            sliding_window=4096,
            is_draft=is_draft,
        )

    config = _config(
        [_uniform(128, {"l0.attn": window(False), "draft.l0.attn": window(True)})]
    )
    assert raiden_store.draft_kv_layer_names(config) == set()
    with patch.object(raiden_store, "_all_ranks_leaf_kv_cache_specs", None):
        raiden_store.record_all_ranks_leaf_kv_cache_specs([config])
        assert raiden_store.all_ranks_draft_kv_bytes_per_block() == 0


def test_draft_kv_bytes_from_the_recorded_leaf_specs():
    worker = _minimax_m3(int4=True)
    with (
        patch.object(raiden_store, "_all_ranks_kv_bytes_per_block", None),
        patch.object(raiden_store, "_all_ranks_leaf_kv_cache_specs", None),
    ):
        total = raiden_store.record_all_ranks_kv_bytes_per_block([worker] * 8)
        raiden_store.record_all_ranks_leaf_kv_cache_specs([worker] * 8)
        draft = raiden_store.all_ranks_draft_kv_bytes_per_block()
    (group,) = worker.kv_cache_groups
    leaves = group.kv_cache_spec.kv_cache_specs
    per_worker = sum(
        leaves[name].page_size_bytes
        for name in raiden_store.draft_kv_layer_names(worker)
    )
    assert draft == 8 * per_worker
    assert 0 < draft < total


def test_skip_draft_kv_salts_the_namespace():
    cfg = MagicMock()
    cfg.model_config.model = "m"
    cfg.model_config.revision = "r"
    cfg.model_config.quantization = None
    cfg.cache_config.prefix_caching_hash_algo = "sha256"
    kwargs = dict(
        kernel_block_size=128,
        per_block_shape=(128, 1, 512),
        kv_dtype="uint8",
        device_block_size=128,
        world_size=8,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=8,
        rope_in_graph=False,
    )
    base = raiden_store.derive_offload_namespace(cfg, **kwargs)
    skipped = raiden_store.derive_offload_namespace(cfg, **kwargs, skip_draft_kv=True)
    assert base != skipped
    assert base == raiden_store.derive_offload_namespace(cfg, **kwargs)


def test_side_bytes_salt_the_namespace():
    cfg = MagicMock()
    cfg.model_config.model = "m"
    cfg.model_config.revision = "r"
    cfg.model_config.quantization = None
    cfg.cache_config.prefix_caching_hash_algo = "sha256"
    kwargs = dict(
        kernel_block_size=128,
        per_block_shape=(128, 1, 512),
        kv_dtype="uint8",
        device_block_size=128,
        world_size=8,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=8,
        rope_in_graph=False,
    )

    def namespace(side_bytes):
        return raiden_store.derive_offload_namespace(
            cfg, **kwargs, side_bytes_per_block=side_bytes
        )

    assert namespace(0) == raiden_store.derive_offload_namespace(cfg, **kwargs)
    assert len({namespace(0), namespace(1024), namespace(2048)}) == 3
