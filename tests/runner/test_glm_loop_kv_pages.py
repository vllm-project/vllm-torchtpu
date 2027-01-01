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
"""Global SWA grouping and page sizing across GLM Loop PP4 stages."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.models.glm_loop.layout import glm_loop_pp4_phases
from vllm_torchtpu.models.glm_loop.model import GlmLoopForCausalLM
from vllm_torchtpu.runner.kv_cache_manager import (
    KVCacheManager,
    _resolve_attention_regions,
)


def _stage_specs(rank: int, count: int = 18, *, swa: bool = True):
    specs = {}
    window = range(54, 82) if count == 106 else range(10, 16)
    anchors = (
        {0, 1, 2, 4, 8, 16}
        if count == 18
        else {0, 1, *range(2, 54, 4), *range(82, 106, 4)}
    )
    for phase in glm_loop_pp4_phases(rank, count):
        for slot in phase:
            if slot in anchors:
                index = MLAAttentionSpec(
                    block_size=1024, num_kv_heads=1, head_size=129, dtype=torch.uint8
                )
                specs[f"index.{slot}"] = (
                    VllmTPUDeepseekV32IndexerBackend.customize_spec(index)
                )
            mla = dict(
                block_size=1024,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.float8_e4m3fn,
                cache_dtype_str="fp8",
            )
            specs[f"mla.{slot}"] = (
                SlidingWindowMLASpec(**mla, sliding_window=128)
                if swa and slot in window
                else MLAAttentionSpec(**mla)
            )
    return specs


def _vllm_config(
    *,
    swa: bool = True,
    layout: KVCacheLayout = KVCacheLayout.BLNHC,
    disable_hybrid: bool = False,
):
    return SimpleNamespace(
        additional_config={"loop_kv_cache_swa": swa},
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=disable_hybrid,
            max_model_len=1048576,
            max_num_batched_tokens=1024,
            max_num_seqs=8,
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=None,
            kv_sharing_fast_prefill=False,
            prefix_cache_retention_interval=None,
        ),
        model_config=SimpleNamespace(max_model_len=1048576),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=4,
        ),
        speculative_config=None,
        num_prefill_lookahead_tokens=0,
    )


def _manager(
    folded: bool,
    swa: bool,
    *,
    layout: KVCacheLayout = KVCacheLayout.BLNHC,
):
    del folded
    return KVCacheManager(
        SimpleNamespace(
            vllm_config=_vllm_config(swa=swa, layout=layout),
            _pipeline_driver=None,
        )
    )


@pytest.mark.parametrize(
    ("count", "window"), [(18, range(10, 16)), (106, range(54, 82))]
)
def test_pp4_blnhc_grouping_avoids_outer_stage_inflation(
    count: int, window: range
) -> None:
    """Default SWA-128 keeps Full MLA + Indexer paired and isolates SWA.

    Outer stages (PP0/PP3) must match --retain-full-kv bytes_per_block with zero
    1.93x inflation, while PP1/PP2 shrink by ~2x and overlay SWA offsets cleanly
    onto Full MLA slots (never Indexer slots).
    """
    swa_cfg = _vllm_config(swa=True, layout=KVCacheLayout.BLNHC)
    full_cfg = _vllm_config(swa=False, layout=KVCacheLayout.LBNHC)
    manager = _manager(folded=True, swa=True, layout=KVCacheLayout.BLNHC)

    stage_swa = [
        manager._pad_native_attention_regions(
            _stage_specs(rank, count, swa=True), PallasMLAttentionBackend
        )
        for rank in range(4)
    ]
    stage_full = [_stage_specs(rank, count, swa=False) for rank in range(4)]

    # Native page sizes are preserved under BLNHC (no 772 KiB smear).
    mla_bytes = 1024 * 576
    idx_bytes = VllmTPUDeepseekV32IndexerBackend.get_kv_cache_page_size_bytes(
        1024, 1, 129, torch.uint8
    )
    merged_swa = {}
    for stage in stage_swa:
        merged_swa.update(stage)
    assert {spec.page_size_bytes for spec in merged_swa.values()} == {
        mla_bytes,
        idx_bytes,
    }

    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        groups = GlmLoopForCausalLM.get_kv_cache_groups(swa_cfg, merged_swa)
        assert len(groups) == 2
        full_group, swa_group = groups
        assert isinstance(full_group.kv_cache_spec, UniformTypeKVCacheSpecs)
        assert isinstance(swa_group.kv_cache_spec, SlidingWindowMLASpec)
        assert set(swa_group.layer_names) == {f"mla.{i}" for i in window}

        # Group 0 places all Full MLA layers before Indexer layers.
        group0_sizes = [
            merged_swa[name].page_size_bytes for name in full_group.layer_names
        ]
        assert group0_sizes == sorted(group0_sizes, reverse=True)

        # Compare per-stage block byte budgets against --retain-full-kv.
        merged_full = {}
        for stage in stage_full:
            merged_full.update(stage)
        full_groups = get_kv_cache_groups(full_cfg, merged_full)

        # Provide generous HBM budget so get_kv_cache_config_from_groups computes
        # exact per-stage layouts and block sizes.
        def _project_groups(global_groups, stage_map):
            projected = []
            for g in global_groups:
                local_names = [n for n in g.layer_names if n in stage_map]
                if not local_names:
                    continue
                if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs):
                    local_spec = UniformTypeKVCacheSpecs.from_specs(
                        {n: stage_map[n] for n in local_names}
                    )
                    assert local_spec is not None
                else:
                    local_spec = g.kv_cache_spec
                projected.append(type(g)(local_names, local_spec))
            return projected

        avail = 64 * 1024**3
        for rank in range(4):
            local_swa_groups = _project_groups(groups, stage_swa[rank])
            local_full_groups = _project_groups(full_groups, stage_full[rank])
            cfg_swa = get_kv_cache_config_from_groups(swa_cfg, local_swa_groups, avail)
            cfg_full = get_kv_cache_config_from_groups(
                full_cfg, local_full_groups, avail
            )
            swa_bpb = avail // cfg_swa.num_blocks
            full_bpb = avail // cfg_full.num_blocks
            if rank in (0, 3):
                # Outer stages must not inflate above --retain-full-kv.
                assert swa_bpb == full_bpb
            else:
                # Middle stages reclaim Cycle-1 SWA blocks -> ~2x smaller stride.
                assert swa_bpb < full_bpb * 0.55

            # Verify every SWA layer's (offset, block_stride) region overlays
            # only a matching Full MLA geometry (never colliding with Indexer
            # offsets), and deduplicated physical HBM stays within `avail`.
            region_pages: dict[tuple[int, int], int] = {}
            for t in cfg_swa.kv_cache_tensors:
                for i, name in enumerate(t.layers):
                    region = (t.offset + i * t.layer_stride, t.block_stride)
                    page_bytes = stage_swa[rank][name].page_size_bytes
                    if region in region_pages:
                        assert region_pages[region] == page_bytes
                    else:
                        region_pages[region] = page_bytes
            assert cfg_swa.num_blocks * sum(region_pages.values()) <= avail


@pytest.mark.parametrize(("folded", "swa"), [(False, True), (True, False)])
def test_non_folded_or_full_kv_keeps_native_pages(folded: bool, swa: bool) -> None:
    manager = _manager(folded, swa, layout=KVCacheLayout.BLNHC)
    specs = _stage_specs(0, swa=swa)
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups", return_value=None
    ):
        assert (
            manager._pad_native_attention_regions(specs, PallasMLAttentionBackend)
            == specs
        )


def test_pad_native_attention_regions_skips_block_outermost() -> None:
    manager = _manager(folded=True, swa=True, layout=KVCacheLayout.BLNHC)
    specs = _stage_specs(1, count=18, swa=True)
    result = manager._pad_native_attention_regions(specs, PallasMLAttentionBackend)
    assert result == specs


@pytest.mark.parametrize(
    ("swa", "expected_layout"), [(True, "BLNHC"), (False, "LBNHC")]
)
def test_glm_loop_platform_layout_selection(swa: bool, expected_layout: str) -> None:
    """Default SWA-128 selects BLNHC; --retain-full-kv keeps LBNHC."""
    from vllm_torchtpu.models.glm_loop.kv_config import GlmLoopKVCacheOptions

    opts = GlmLoopKVCacheOptions.from_vllm_config(
        SimpleNamespace(additional_config={"loop_kv_cache_swa": swa})
    )
    assert opts.swa is swa
    # Both MLA and Indexer backends advertise BLNHC alongside default LBNHC.
    assert KVCacheLayout.BLNHC in PallasMLAttentionBackend.supported_kv_cache_layouts()
    assert (
        KVCacheLayout.BLNHC
        in VllmTPUDeepseekV32IndexerBackend.supported_kv_cache_layouts()
    )
    assert PallasMLAttentionBackend.supported_kv_cache_layouts()[0] == (
        KVCacheLayout.LBNHC
    )
    assert (
        KVCacheLayout.BLNHC if opts.swa else KVCacheLayout.LBNHC
    ).name == expected_layout


def _build_loop_kv_config(
    prelude: int,
    loop: int,
    coda: int,
    *,
    mtp: int,
    block_size: int = 1024,
    num_blocks: int = 4,
    vllm_config=None,
):
    """Build specs, forward context, groups, and KVCacheConfig for a Loop model."""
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
    ctx: dict[str, SimpleNamespace] = {}
    anchors = (
        {0, 1, 2, 4, 8, 16}
        if (prelude, loop, coda) == (4, 6, 2)
        else {0, 1, *range(2, first, 4), *range(end, eff, 4)}
    )
    for slot in range(eff):
        if slot in anchors:
            k_name = f"model.layers.{slot}.self_attn.indexer.k_cache"
            specs[k_name], ctx[k_name] = idx_spec, SimpleNamespace(use_sparse=False)
        name = f"model.layers.{slot}.self_attn.mla_attn"
        if first <= slot < end:
            specs[name] = SlidingWindowMLASpec(
                **mla_kw, sliding_window=128, dcp_sharded=False
            )
            ctx[name] = SimpleNamespace(
                use_sparse=True,
                loop_source_layer_name=f"model.layers.{slot - loop}.self_attn.mla_attn",
            )
        else:
            specs[name] = MLAAttentionSpec(**mla_kw)
            ctx[name] = SimpleNamespace(use_sparse=True, loop_source_layer_name=None)
    for d in range(mtp):
        k_name = f"draft_model.layers.{d}.self_attn.indexer.k_cache"
        specs[k_name], ctx[k_name] = idx_spec, SimpleNamespace(use_sparse=False)
        d_name = f"draft_model.layers.{d}.self_attn.mla_attn"
        specs[d_name] = MLAAttentionSpec(**mla_kw)
        ctx[d_name] = SimpleNamespace(use_sparse=True, loop_source_layer_name=None)

    cfg = vllm_config or SimpleNamespace(
        additional_config={"loop_kv_cache_swa": True},
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
            num_gpu_blocks_override=num_blocks,
            prefix_cache_retention_interval=None,
        ),
    )
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups", return_value=None
    ):
        groups = get_kv_cache_groups(cfg, specs)
    max_group = max(len(g.layer_names) for g in groups)
    kv_config = get_kv_cache_config_from_groups(
        cfg, groups, max_group * num_blocks * specs[next(iter(specs))].page_size_bytes
    )
    return specs, ctx, groups, kv_config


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
    """Dual-bank SWA layers never alias their Cycle 0 prefix source region."""
    specs, ctx, _, kv_config = _build_loop_kv_config(prelude, loop, coda, mtp=mtp)
    defaults = {
        name: (t.offset + i * t.layer_stride, t.block_stride)
        for t in kv_config.kv_cache_tensors
        for i, name in enumerate(t.layers)
    }
    default_collisions = [
        name
        for name, mod in ctx.items()
        if (src := getattr(mod, "loop_source_layer_name", None)) is not None
        and defaults[name] == defaults[src]
    ]
    assert len(default_collisions) == expected_default_collisions

    resolved = _resolve_attention_regions(
        kv_config.kv_cache_tensors, ctx, specs.__getitem__, {}
    )
    for name, mod in ctx.items():
        if (src := getattr(mod, "loop_source_layer_name", None)) is not None:
            assert resolved[name] != resolved[src]
    for tensor in kv_config.kv_cache_tensors:
        assert len({resolved[n] for n in tensor.layers}) == len(tensor.layers)
    assert {resolved[n] for n, m in ctx.items() if m.use_sparse} == {
        defaults[n] for n, m in ctx.items() if m.use_sparse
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
    _, ctx, groups, kv_config = _build_loop_kv_config(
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
        if (src := getattr(mod, "loop_source_layer_name", None)) is not None:
            assert bound[name][0] is not bound[src][0]
    assert len({id(bound[n][0]) for n, m in ctx.items() if m.use_sparse}) == 6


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
        f"swa.{i}": SimpleNamespace(use_sparse=True, loop_source_layer_name=f"full.{i}")
        for i in range(3)
    }
    resolved = _resolve_attention_regions(tensors, ctx, specs.__getitem__, {})
    assert len({resolved[f"swa.{i}"] for i in range(3)}) == 3
    assert all(resolved[f"swa.{i}"] != resolved[f"full.{i}"] for i in range(3))

    single = [
        KVCacheTensor(stride, ["full.0"], stride, 16 * 576, 0),
        KVCacheTensor(stride, ["swa.0"], stride, 16 * 576, 0),
    ]
    assert (
        _resolve_attention_regions(single, ctx, specs.__getitem__, {})["swa.0"]
        == _resolve_attention_regions(single, ctx, specs.__getitem__, {})["full.0"]
    )
    noop = _resolve_attention_regions([tensors[0]], ctx, specs.__getitem__, {})
    assert [noop[f"full.{i}"][0] // stride for i in range(3)] == [0, 1, 2]


@pytest.mark.parametrize(
    ("retention_interval", "expected_hit"),
    [(0, 0), (2048, 1_036_288)],
)
def test_glm_loop_swa128_1m_extend_prefix_cache_retention(
    retention_interval: int, expected_hit: int
) -> None:
    """SWA-128 1M extend prefix reuse requires non-zero retention_interval.

    Under vLLM's default ``prefix_cache_retention_interval=0``, SWA retains
    only the cold prompt's replay boundary so a 1,036,288-token shared prefix
    inside a 1,048,544-token cold prompt hits 0 tokens. Periodic 2048-token
    retention fits within PP4's 1,661-block pool (1,024 full + 513 SWA) and
    restores the exact 1,036,288-token prefix cache hit.
    """
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_manager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.request import Request

    cfg = _vllm_config(swa=True, layout=KVCacheLayout.BLNHC)
    cfg.cache_config.num_gpu_blocks_override = 1661
    cfg.cache_config.prefix_cache_retention_interval = retention_interval
    merged_swa = {}
    for rank in range(4):
        merged_swa.update(_stage_specs(rank, count=106, swa=True))
    register_all_kvcache_specs(cfg)
    with patch(
        "vllm.v1.core.kv_cache_planning.get_hisparse_kv_cache_groups",
        return_value=None,
    ):
        groups = GlmLoopForCausalLM.get_kv_cache_groups(cfg, merged_swa)
    sched_groups = [
        KVCacheGroupSpec(
            g.layer_names,
            next(iter(g.kv_cache_spec.kv_cache_specs.values()))
            if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
            else g.kv_cache_spec,
        )
        for g in groups
    ]
    kv_config = KVCacheConfig(
        num_blocks=1661,
        kv_cache_tensors=[],
        kv_cache_groups=sched_groups,
        prefix_cache_retention_interval=retention_interval,
    )
    kvm = kv_cache_manager.KVCacheManager(
        kv_cache_config=kv_config,
        max_model_len=1_048_576,
        enable_caching=True,
        log_stats=False,
        enable_kv_cache_events=False,
        scheduler_block_size=1024,
        hash_block_size=1024,
    )
    length, shared = 1_048_544, 1_036_288
    cold_tokens = [((i * 131) % 30000) + 32 for i in range(length)]
    hot_tokens = list(cold_tokens)
    hot_tokens[shared] = cold_tokens[shared] + 1
    init_none_hash(sha256)
    hasher = get_request_block_hasher(1024, sha256)
    req_cold = Request(
        request_id="cold",
        prompt_token_ids=cold_tokens,
        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt="s1",
    )
    comp, computed, _ = kvm.get_computed_blocks(req_cold)
    step = 0
    while computed < length:
        kvm.new_step_starts()
        n_new = min(1024, length - computed)
        assert (
            kvm.allocate_slots(
                req_cold, n_new, new_computed_blocks=comp if step == 0 else None
            )
            is not None
        )
        computed += n_new
        req_cold.num_computed_tokens = computed
        kvm.coordinator.remove_skipped_blocks(
            req_cold.request_id, computed, num_prompt_tokens=length
        )
        step += 1
    kvm.free(req_cold)
    kvm.new_step_starts()
    req_hot = Request(
        request_id="extend",
        prompt_token_ids=hot_tokens,
        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt="s1",
    )
    _, hit_tokens, _ = kvm.get_computed_blocks(req_hot)
    assert hit_tokens == expected_hit
