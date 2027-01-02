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
"""KV cache group size rule (vllm_torchtpu.runner.kv_group_size)."""

import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu import model_features
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import kv_group_size
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager, _CompactMambaSizing

size = kv_group_size.kv_cache_group_size


@pytest.fixture(autouse=True)
def _reset_model_features():
    model_features.reset()
    yield
    model_features.reset()


def _set_rule(monkeypatch, rule: str) -> None:
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(kv_cache_group_size_rule=rule),
    )


def test_gcd_group_size_ignores_singleton_buckets():
    assert size([36, 1, 12, 12, 12]) == 12
    assert size([36, 1, 12, 12, 12], "min") == 1


def test_gcd_coprime_multi_layer_buckets_fall_back_to_one():
    assert size([36, 1, 12, 2, 13, 1]) == 1


def test_uniform_and_divisible_cases_match_upstream():
    assert size([45, 15]) == 15 == size([45, 15], "min")
    assert size([12, 13], "min") == 13
    assert size([7]) == 7
    assert size([1, 1]) == 1


def test_rule_validation():
    with pytest.raises(ValueError):
        size([], "gcd")
    with pytest.raises(ValueError):
        size([4], "max")
    with pytest.raises(ValueError, match="kv_cache_group_size_rule"):
        model_features.SharedFeatures(kv_cache_group_size_rule="max")


def test_platform_builder_cls_selects_tpu_builder_only_for_gcd(monkeypatch):
    cfg = SimpleNamespace()
    assert (
        TpuPlatform.get_kv_cache_config_builder_cls(cfg)
        == "vllm.v1.core.kv_cache_planning.DefaultKVCacheConfigBuilder"
    )
    _set_rule(monkeypatch, "gcd")
    assert (
        TpuPlatform.get_kv_cache_config_builder_cls(cfg)
        == "vllm_torchtpu.runner.kv_group_size.TpuKVCacheConfigBuilder"
    )


def _make_builder_vllm_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(supports_kv_cache_grouping=False),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            mamba_page_size_padded=None,
            enable_prefix_caching=False,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
    )


def test_tpu_builder_builds_gcd_strided_groups_and_warns_on_padding(
    monkeypatch, caplog
):
    _set_rule(monkeypatch, "gcd")
    builder = kv_group_size.TpuKVCacheConfigBuilder()
    vllm_config = _make_builder_vllm_config()

    attn = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=attn.spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    attn_names = [f"attn.{i}" for i in range(8)]
    mamba_names = [f"mamba.{i}" for i in range(12)]
    spec = {
        **{n: attn for n in attn_names},
        **{n: mamba for n in mamba_names},
    }
    groups = builder.get_kv_cache_groups(vllm_config, spec)
    assert [g.layer_names for g in groups] == [
        attn_names[0::2],
        attn_names[1::2],
        mamba_names[0::3],
        mamba_names[1::3],
        mamba_names[2::3],
    ]

    # Adding a 1-layer bucket with gcd=4 pads it by 3 layers and logs a warning.
    lone = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((2, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=attn.spec.page_size_bytes,
            tp_replicated=True,
        ),
        enable_prefix_caching=True,
    )
    with caplog.at_level(logging.WARNING, logger=kv_group_size.__name__):
        padded_groups = builder.get_kv_cache_groups(vllm_config, {**spec, "lone": lone})
    assert sorted(len(g.layer_names) for g in padded_groups) == [1, 4, 4, 4, 4, 4]
    assert any("padding layers" in rec.message for rec in caplog.records)


def test_tpu_builder_excludes_windowed_draft_bucket_from_gcd_group_size(monkeypatch):
    """Windowed draft buckets do not shrink the GCD group size, matching vLLM."""
    _set_rule(monkeypatch, "gcd")
    builder = kv_group_size.TpuKVCacheConfigBuilder()
    vllm_config = _make_builder_vllm_config()
    attn = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=attn.spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    sw_non_draft = SlidingWindowManager.layer_config(attn.spec, sliding_window=64)
    sw_draft = replace(sw_non_draft, is_draft=True)
    base = {
        **{f"attn.{i}": attn for i in range(4)},
        **{f"mamba.{i}": mamba for i in range(4)},
    }

    # Draft sliding-window bucket is excluded from sizing: group_size=4 -> 3 groups.
    draft_groups = builder.get_kv_cache_groups(
        vllm_config, {**base, "draft.0": sw_draft, "draft.1": sw_draft}
    )
    assert sorted(len(g.layer_names) for g in draft_groups) == [2, 4, 4]

    # Non-draft sliding-window bucket participates: gcd(4, 4, 2) = 2 -> 5 groups.
    target_groups = builder.get_kv_cache_groups(
        vllm_config, {**base, "sw.0": sw_non_draft, "sw.1": sw_non_draft}
    )
    assert sorted(len(g.layer_names) for g in target_groups) == [2, 2, 2, 2, 2]

    # Full-attention draft bucket stays in sizing: gcd(4, 2) = 2 -> 3 groups.
    full_draft = replace(attn, is_draft=True)
    full_draft_groups = builder.get_kv_cache_groups(
        vllm_config,
        {
            **{f"mamba.{i}": mamba for i in range(4)},
            "draft.0": full_draft,
            "draft.1": full_draft,
        },
    )
    assert sorted(len(g.layer_names) for g in full_draft_groups) == [2, 2, 2]


def test_tpu_builder_aligns_hidden_state_spec_alongside_gcd_groups(monkeypatch):
    """HiddenStateCacheSpec layers stay in their own page-aligned group."""
    _set_rule(monkeypatch, "gcd")
    builder = kv_group_size.TpuKVCacheConfigBuilder()
    vllm_config = _make_builder_vllm_config()
    attn = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=attn.spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    # 1 * 384 * 2B = 768 B/token -> max 10 tokens in 8192 B -> gcd divisor 8.
    hidden = FullAttentionManager.layer_config(
        HiddenStateCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=384,
            dtype=torch.bfloat16,
            page_size_padded=4096,
        )
    )
    spec = {
        **{f"attn.{i}": attn for i in range(4)},
        **{f"mamba.{i}": mamba for i in range(6)},
        "hidden_state": hidden,
    }
    groups = builder.get_kv_cache_groups(vllm_config, spec)
    assert [g.layer_names for g in groups[:-1]] == [
        ["attn.0", "attn.2"],
        ["attn.1", "attn.3"],
        ["mamba.0", "mamba.3"],
        ["mamba.1", "mamba.4"],
        ["mamba.2", "mamba.5"],
    ]
    assert groups[-1].layer_names == ["hidden_state"]
    assert groups[-1].block_size == 8
    assert (
        groups[-1].kv_cache_specs["hidden_state"].page_size_padded
        == attn.spec.page_size_bytes
    )


class _FakeAttn(Attention):
    def __init__(
        self,
        spec,
        *,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
        is_draft_layer: bool = False,
    ):
        self._spec = spec
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.is_draft_layer = is_draft_layer

    def get_kv_cache_config(self, vllm_config):
        return self._spec


class _FakeMamba(MambaBase):
    def __init__(self, spec):
        self._spec = spec

    def get_kv_cache_config(self, vllm_config):
        return self._spec

    def get_state_dtype(self):
        return self._spec.spec.dtypes

    def get_state_shape(self):
        return self._spec.spec.shapes

    @property
    def mamba_type(self):
        return "dummy"


def _make_manager(monkeypatch, attn_page_bytes: int):
    cache_config = SimpleNamespace(
        block_size=16,
        mamba_page_size_padded=None,
        num_gpu_blocks_override=None,
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            cache_config=cache_config,
            model_config=SimpleNamespace(architecture="HybridTestModel"),
        ),
        cache_config=cache_config,
        block_size=16,
        _hybrid_uniform_page_size_bytes=None,
        _mamba_num_blocks=None,
    )
    mgr = KVCacheManager.__new__(KVCacheManager)
    mgr.runner = runner
    monkeypatch.setattr(
        mgr, "_attention_page_sizes", lambda _layers, _bs: [attn_page_bytes]
    )
    recorded: dict = {}
    monkeypatch.setattr(
        mgr,
        "_maybe_select_compact_mamba_layout",
        lambda attn_p, mamba_p, n_ag, n_mg, gs, **kw: recorded.update(
            num_attn_groups=n_ag,
            num_mamba_groups=n_mg,
            group_size=gs,
            mamba_slot_bytes=kw.get("mamba_slot_bytes"),
            num_attn_layers=kw.get("num_attn_layers"),
        ),
    )
    monkeypatch.setattr(mgr, "_maybe_set_num_blocks_override", lambda *a, **kw: None)
    return mgr, runner, recorded


@pytest.mark.parametrize(
    "rule,expected_group_size,expected_attn_groups,expected_mamba_groups",
    [
        ("min", 1, 1, 3),
        ("gcd", 3, 1, 1),
    ],
)
def test_update_mamba_page_size_padded_matches_planner_groups_on_cpu(
    monkeypatch,
    rule,
    expected_group_size,
    expected_attn_groups,
    expected_mamba_groups,
):
    _set_rule(monkeypatch, rule)

    attn_spec = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    mamba_spec = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    layers = {
        "attn_0": _FakeAttn(attn_spec),
        "mamba_0": _FakeMamba(mamba_spec),
        "mamba_1": _FakeMamba(mamba_spec),
        "mamba_2": _FakeMamba(mamba_spec),
    }

    mgr, runner, recorded = _make_manager(monkeypatch, attn_spec.spec.page_size_bytes)
    mgr._update_mamba_page_size_padded(layers)

    expected_uniform = (
        expected_attn_groups * attn_spec.spec.page_size_bytes
        + expected_mamba_groups * mamba_spec.spec.real_page_size_bytes
    )
    assert runner._hybrid_uniform_page_size_bytes == expected_uniform
    assert recorded == {
        "num_attn_groups": expected_attn_groups,
        "num_mamba_groups": expected_mamba_groups,
        "group_size": expected_group_size,
        "mamba_slot_bytes": 3 * mamba_spec.spec.real_page_size_bytes,
        "num_attn_layers": 1,
    }

    planner_specs = {
        "attn_0": attn_spec,
        **{
            f"mamba_{i}": MambaManager.layer_config(
                MambaSpec(
                    block_size=16,
                    shapes=((4, 64),),
                    dtypes=(torch.bfloat16,),
                    page_size_padded=expected_uniform,
                ),
                enable_prefix_caching=True,
            )
            for i in range(3)
        },
    }
    planner_groups = kv_group_size.get_kv_cache_groups_uniform_page_size(
        planner_specs, rule
    )
    assert len(planner_groups) == expected_attn_groups + expected_mamba_groups


def test_update_mamba_page_size_padded_two_attn_buckets_matches_planner(monkeypatch):
    """Two distinct attention buckets (full + sliding window) match planner groups."""
    _set_rule(monkeypatch, "gcd")

    base_attn = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    full_spec = FullAttentionManager.layer_config(base_attn)
    sw_spec = SlidingWindowManager.layer_config(base_attn, sliding_window=64)
    assert full_spec.spec.page_size_bytes == sw_spec.spec.page_size_bytes
    mamba_spec = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    # 1 full + 1 sliding + 4 mamba -> buckets [1, 1, 4], gcd=4 ->
    # per-bucket attn groups = cdiv(1, 4) + cdiv(1, 4) = 2, whereas the
    # totals formula cdiv(2, 4) would return 1.
    layers = {
        "full_0": _FakeAttn(full_spec),
        "sw_0": _FakeAttn(sw_spec),
        **{f"mamba_{i}": _FakeMamba(mamba_spec) for i in range(4)},
    }
    mgr, runner, recorded = _make_manager(monkeypatch, full_spec.spec.page_size_bytes)
    mgr._update_mamba_page_size_padded(layers)

    assert recorded["group_size"] == 4
    assert recorded["num_attn_groups"] == 2
    assert recorded["num_mamba_groups"] == 1
    assert recorded["num_attn_layers"] == 2

    padded_mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=runner._hybrid_uniform_page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    planner_specs = {
        "full_0": full_spec,
        "sw_0": sw_spec,
        **{f"mamba_{i}": padded_mamba for i in range(4)},
    }
    planner_groups = kv_group_size.get_kv_cache_groups_uniform_page_size(
        planner_specs, "gcd"
    )
    assert len(planner_groups) == (
        recorded["num_attn_groups"] + recorded["num_mamba_groups"]
    )


def test_update_mamba_page_size_padded_charges_each_mamba_bucket_real_page(monkeypatch):
    """Multi-bucket Mamba layers with distinct page sizes use per-bucket bytes."""
    _set_rule(monkeypatch, "gcd")

    attn_spec = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    small_mamba = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    large_mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((16, 64),),
            dtypes=(torch.bfloat16,),
            tp_replicated=True,
        ),
        enable_prefix_caching=True,
    )
    layers = {
        "attn_0": _FakeAttn(attn_spec),
        "attn_1": _FakeAttn(attn_spec),
        "small_0": _FakeMamba(small_mamba),
        "small_1": _FakeMamba(small_mamba),
        "large_0": _FakeMamba(large_mamba),
        "large_1": _FakeMamba(large_mamba),
    }
    mgr, runner, recorded = _make_manager(monkeypatch, attn_spec.spec.page_size_bytes)
    mgr._update_mamba_page_size_padded(layers)

    assert recorded["group_size"] == 2
    assert recorded["num_attn_groups"] == 1
    assert recorded["num_mamba_groups"] == 2
    assert runner._hybrid_uniform_page_size_bytes == (
        attn_spec.spec.page_size_bytes
        + small_mamba.spec.real_page_size_bytes
        + large_mamba.spec.real_page_size_bytes
    )
    assert recorded["mamba_slot_bytes"] == (
        2 * small_mamba.spec.real_page_size_bytes
        + 2 * large_mamba.spec.real_page_size_bytes
    )


def test_update_mamba_page_size_padded_skips_shared_kv_and_encoder_layers(monkeypatch):
    """Shared-KV and non-decoder attention layers are excluded from bucketing."""
    _set_rule(monkeypatch, "gcd")

    attn_spec = FullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    )
    mamba_spec = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    layers = {
        "attn_0": _FakeAttn(attn_spec),
        "attn_1": _FakeAttn(attn_spec),
        "shared_attn": _FakeAttn(attn_spec, kv_sharing_target_layer_name="attn_0"),
        "encoder_attn": _FakeAttn(None, attn_type=AttentionType.ENCODER_ONLY),
        "mamba_0": _FakeMamba(mamba_spec),
        "mamba_1": _FakeMamba(mamba_spec),
        "mamba_2": _FakeMamba(mamba_spec),
        "mamba_3": _FakeMamba(mamba_spec),
    }
    mgr, _, recorded = _make_manager(monkeypatch, attn_spec.spec.page_size_bytes)
    mgr._update_mamba_page_size_padded(layers)

    # Only the 2 decoder non-shared attention layers + 4 mamba layers count.
    assert recorded["group_size"] == 2
    assert recorded["num_attn_groups"] == 1
    assert recorded["num_mamba_groups"] == 2
    assert recorded["num_attn_layers"] == 2


def test_compact_mamba_sizing_budgets_real_attn_layer_count_under_gcd():
    """With gcd=3 on 1 attn + 3 mamba, compact sizing charges 1 attn layer, not 3."""
    attn_page = 1000
    mamba_page = 100
    mamba_blocks = 10
    avail = 30_000 + mamba_blocks * 3 * mamba_page

    sizing = _CompactMambaSizing(
        attn_page_size_bytes=attn_page,
        unpadded_mamba_page_size_bytes=mamba_page,
        num_attn_groups=1,
        num_mamba_groups=1,
        group_size=3,
        mamba_num_blocks=mamba_blocks,
        mamba_slot_bytes=3 * mamba_page,
        num_attn_layers=1,
    )
    assert sizing.attn_blocks_that_fit(avail) == 30


def test_compact_mamba_attn_num_blocks_with_padded_mamba_bucket_under_gcd():
    """_compact_mamba_attn_num_blocks checks avail against total mamba bytes,
    not avail // group_size against per-tensor bytes."""
    sizing = _CompactMambaSizing(
        attn_page_size_bytes=500,
        unpadded_mamba_page_size_bytes=100,
        num_attn_groups=1,
        num_mamba_groups=1,
        group_size=3,
        mamba_num_blocks=10,
        mamba_slot_bytes=100,
        num_attn_layers=3,
    )
    # avail // group_size == 833 <= 1000 == mamba_total < avail == 2500:
    # 1 attention block fits ((2500 - 1000) // (3 * 500) == 1).
    assert KVCacheManager._compact_mamba_attn_num_blocks(sizing, 2500) == 1
    with pytest.raises(ValueError, match="mamba slots alone need"):
        KVCacheManager._compact_mamba_attn_num_blocks(sizing, 1000)


def test_maybe_select_and_size_compact_mamba_layout_forwards_num_attn_layers():
    """_maybe_select_compact_mamba_layout forwards num_attn_layers into
    _CompactMambaSizing and size_compact_mamba_kv_cache applies it."""
    attn_page = 1000
    mamba_page = 100
    mamba_slot_bytes = 3 * mamba_page
    avail = 30_000 + 10 * mamba_slot_bytes

    mgr = KVCacheManager.__new__(KVCacheManager)
    mgr.runner = SimpleNamespace(
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
        max_num_reqs=9,
        _mamba_slot_stride=1,
        _mamba_num_blocks=None,
        _uniform_mamba_layout=False,
    )
    mgr._compact_mamba_sizing = None
    mgr._available_kv_cache_hbm = lambda: avail

    mgr._maybe_select_compact_mamba_layout(
        attn_page_size_bytes=attn_page,
        unpadded_mamba_page_size_bytes=mamba_page,
        num_attn_groups=1,
        num_mamba_groups=1,
        group_size=3,
        mamba_slot_bytes=mamba_slot_bytes,
        num_attn_layers=1,
    )
    assert mgr._compact_mamba_sizing is not None
    assert mgr._compact_mamba_sizing.num_attn_layers == 1
    assert mgr.runner._mamba_num_blocks == 10

    mgr.size_compact_mamba_kv_cache(avail)
    assert mgr.runner.cache_config.num_gpu_blocks_override == 30


def test_select_attention_free_compact_mamba_layout_uses_gcd_builder(monkeypatch):
    """Attention-free compact mamba layout routes grouping through the platform
    builder so "gcd" yields 5 groups (not 3) for 8 small + 12 large Mamba layers."""
    _set_rule(monkeypatch, "gcd")

    small_mamba = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    large_mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((16, 64),),
            dtypes=(torch.bfloat16,),
            tp_replicated=True,
        ),
        enable_prefix_caching=True,
    )
    layers = {
        **{f"small_{i}": _FakeMamba(small_mamba) for i in range(8)},
        **{f"large_{i}": _FakeMamba(large_mamba) for i in range(12)},
    }

    mgr = KVCacheManager.__new__(KVCacheManager)
    mgr.runner = SimpleNamespace(vllm_config=_make_builder_vllm_config())
    recorded: dict = {}
    monkeypatch.setattr(
        mgr,
        "_maybe_select_compact_mamba_layout",
        lambda **kw: recorded.update(kw),
    )

    mgr._select_attention_free_compact_mamba_layout(layers)

    assert recorded["num_attn_groups"] == 0
    assert recorded["num_mamba_groups"] == 5
    assert recorded["group_size"] == 20
    assert recorded["mamba_slot_bytes"] == (
        8 * small_mamba.spec.real_page_size_bytes
        + 12 * large_mamba.spec.real_page_size_bytes
    )


@pytest.mark.parametrize("rule", ["min", "gcd"])
@pytest.mark.parametrize(
    "is_draft_layer,expected_group_size,expected_attn_groups,expected_mamba_groups",
    [
        (True, 4, 2, 1),
        (False, 2, 3, 2),
    ],
)
def test_update_mamba_page_size_padded_windowed_draft_vs_target_bucket(
    monkeypatch,
    rule,
    is_draft_layer,
    expected_group_size,
    expected_attn_groups,
    expected_mamba_groups,
):
    """Only draft-only windowed buckets are excluded from uniform-page sizing."""
    _set_rule(monkeypatch, rule)

    base_attn = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    full_spec = FullAttentionManager.layer_config(base_attn)
    sw_spec = SlidingWindowManager.layer_config(base_attn, sliding_window=64)
    planner_sw_spec = replace(sw_spec, is_draft=True) if is_draft_layer else sw_spec
    mamba_spec = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4, 64),), dtypes=(torch.bfloat16,)),
        enable_prefix_caching=True,
    )
    # 4 full + 2 sliding-window + 4 mamba: a draft-only windowed bucket is
    # excluded from sizing (group_size=4 -> 2 attn + 1 mamba), whereas a
    # target windowed bucket participates (group_size=2 -> 3 attn + 2 mamba).
    layers = {
        **{f"full_{i}": _FakeAttn(full_spec) for i in range(4)},
        **{
            f"sw_{i}": _FakeAttn(sw_spec, is_draft_layer=is_draft_layer)
            for i in range(2)
        },
        **{f"mamba_{i}": _FakeMamba(mamba_spec) for i in range(4)},
    }
    mgr, runner, recorded = _make_manager(monkeypatch, full_spec.spec.page_size_bytes)
    mgr._update_mamba_page_size_padded(layers)

    expected_uniform = (
        expected_attn_groups * full_spec.spec.page_size_bytes
        + expected_mamba_groups * mamba_spec.spec.real_page_size_bytes
    )
    assert recorded["group_size"] == expected_group_size
    assert recorded["num_attn_groups"] == expected_attn_groups
    assert recorded["num_mamba_groups"] == expected_mamba_groups
    assert runner._hybrid_uniform_page_size_bytes == expected_uniform

    padded_mamba = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            page_size_padded=expected_uniform,
        ),
        enable_prefix_caching=True,
    )
    planner_specs = {
        **{f"full_{i}": full_spec for i in range(4)},
        **{f"sw_{i}": planner_sw_spec for i in range(2)},
        **{f"mamba_{i}": padded_mamba for i in range(4)},
    }
    planner_groups = kv_group_size.get_kv_cache_groups_uniform_page_size(
        planner_specs, rule
    )
    assert len(planner_groups) == (
        recorded["num_attn_groups"] + recorded["num_mamba_groups"]
    )
