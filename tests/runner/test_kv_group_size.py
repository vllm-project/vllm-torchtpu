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
"""KV cache group size rule (vllm_torchtpu.kv_group_size)."""

import importlib.util
import pathlib

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "src/vllm_torchtpu/kv_group_size.py"
)
_spec = importlib.util.spec_from_file_location("kv_group_size", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
size = _mod.kv_cache_group_size


def test_qwen38_pipeline_prefill_groups_by_twelve():
    # 36 GDN, 1 PLE, 12 main KV, 12 compressed keys, 12 raw rings.
    assert size([36, 1, 12, 12, 12]) == 12
    assert size([36, 1, 12, 12, 12], "min") == 1


def test_qwen38_mtp_packed_decode_stays_one_group_per_layer():
    # 36 GDN, 1 PLE, 12 main KV, 2 packed compressed owners, 13 rings, 1 draft main KV.
    assert size([36, 1, 12, 2, 13, 1]) == 1


def test_qwen35_and_uniform_cases_match_upstream():
    assert size([45, 15]) == 15 == size([45, 15], "min")
    assert size([12, 13], "min") == 13
    assert size([7]) == 7
    assert size([1, 1]) == 1


def test_rule_validation():
    with pytest.raises(ValueError):
        size([], "gcd")
    with pytest.raises(ValueError):
        size([4], "max")


buckets = _mod.kv_cache_layer_buckets


class _Spec:
    """Stand-in KV spec whose equal fields compare/hash equal within a class.

    ``merge`` accepts any list whose fields agree, subclasses included (as
    vLLM's merge did for the F2 draft).
    """

    def __init__(self, kind):
        self.kind = kind

    def __eq__(self, other):
        return type(other) is type(self) and other.kind == self.kind

    def __hash__(self):
        return hash(self.kind)

    @classmethod
    def merge(cls, specs):
        if len({s.kind for s in specs}) != 1:
            raise AssertionError("different kinds")
        return specs[0]


class _DraftSpec(_Spec):
    kv_cache_bucket = "producer-draft"


def _producer_plan(draft_cls):
    plan = {f"model.layers.{i}.linear_attn": _Spec("gdn") for i in range(36)}
    for i in range(12):
        plan[f"model.layers.{i}.self_attn"] = _Spec("main")
        plan[f"model.layers.{i}.self_attn.raw_ring"] = _Spec("ring")
    plan["model.layers.0.ple"] = _Spec("ple")
    plan["mtp.layers.48.self_attn"] = draft_cls("main")
    plan["mtp.layers.48.self_attn.raw_ring"] = draft_cls("ring")
    return plan


def test_the_producer_draft_never_joins_the_target_buckets():
    """Draft specs (a subclass with equal fields) otherwise merge into the target's
    buckets (13 against 36), causing the GCD rule to fall from 12 to 1. Marked with
    kv_cache_bucket they keep buckets of their own and the target keeps groups of 12."""
    got = buckets(_producer_plan(_DraftSpec))
    sizes = sorted(len(b) for b in got)
    assert sizes == [1, 1, 1, 12, 12, 36]
    assert all(len(b) == 1 for b in got if any(n.startswith("mtp.") for n in b))
    assert size([len(b) for b in got]) == 12


def test_an_unmarked_subclass_still_merges_as_vllm_does():
    """Without the marker the subclass merges (13-layer buckets, groups of 1)."""
    got = buckets(_producer_plan(type("Plain", (_Spec,), {})))
    assert sorted(len(b) for b in got) == [1, 13, 13, 36]
    assert size([len(b) for b in got]) == 1


def test_patch_is_inert_for_min_default_and_active_for_gcd(monkeypatch):
    import vllm.v1.core.kv_cache_planning as kcp
    from vllm.v1.engine.core import EngineCore

    import vllm_torchtpu

    orig = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    monkeypatch.delitem(kcp.__dict__, "_tpu_group_size_rule", raising=False)
    monkeypatch.setattr(
        EngineCore, "_initialize_kv_caches", EngineCore._initialize_kv_caches
    )

    monkeypatch.delenv("TPU_KV_CACHE_GROUP_SIZE_RULE", raising=False)
    vllm_torchtpu._patch_vllm_kv_cache_group_size()
    assert kcp._get_kv_cache_groups_uniform_page_size is orig

    monkeypatch.setenv("TPU_KV_CACHE_GROUP_SIZE_RULE", "gcd")
    vllm_torchtpu._patch_vllm_kv_cache_group_size()
    assert kcp._get_kv_cache_groups_uniform_page_size is not orig
    assert getattr(kcp, "_tpu_group_size_patch", False) is True


def test_patched_grouper_builds_gcd_strided_groups_on_real_specs(monkeypatch):
    import torch
    import vllm.v1.core.kv_cache_planning as kcp
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    import vllm_torchtpu

    orig = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    monkeypatch.delitem(kcp.__dict__, "_tpu_group_size_rule", raising=False)
    monkeypatch.setattr(
        EngineCore, "_initialize_kv_caches", EngineCore._initialize_kv_caches
    )
    monkeypatch.setenv("TPU_KV_CACHE_GROUP_SIZE_RULE", "gcd")
    vllm_torchtpu._patch_vllm_kv_cache_group_size()

    attn = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((4, 64),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
    )
    # 8 attention + 12 mamba: min rule -> group size 8; gcd rule -> group size 4
    # (2 strided attention groups of 4, 3 strided mamba groups of 4).
    attn_names = [f"attn.{i}" for i in range(8)]
    mamba_names = [f"mamba.{i}" for i in range(12)]
    spec = {
        **{n: attn for n in attn_names},
        **{n: mamba for n in mamba_names},
    }
    groups = kcp._get_kv_cache_groups_uniform_page_size(spec)
    assert [g.layer_names for g in groups] == [
        attn_names[0::2],
        attn_names[1::2],
        mamba_names[0::3],
        mamba_names[1::3],
        mamba_names[2::3],
    ]


def test_register_and_apply_model_kv_group_size_hook(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import vllm_torchtpu.models as models_pkg
    from vllm_torchtpu import kv_group_size

    monkeypatch.setattr(kv_group_size, "_KV_GROUP_SIZE_HOOKS", {})
    monkeypatch.setattr(kv_group_size, "_AUTO_REGISTERED", False)
    monkeypatch.setattr(models_pkg, "MODEL_DIRECTORIES", ())

    seen = []
    kv_group_size.register_kv_group_size_hook(
        ("CallableArch",), lambda cfg: seen.append(("callable", cfg))
    )

    lazy_mod = ModuleType("_test_lazy_kv_group_hook")
    lazy_mod.apply_rule = lambda cfg: seen.append(("lazy", cfg))
    monkeypatch.setitem(sys.modules, lazy_mod.__name__, lazy_mod)
    kv_group_size.register_kv_group_size_hook(
        ["LazyArch"], f"{lazy_mod.__name__}:apply_rule"
    )

    # None config, missing architecture, and unrelated architecture are no-ops.
    kv_group_size.apply_model_kv_group_size_rule(None)
    kv_group_size.apply_model_kv_group_size_rule(SimpleNamespace())
    kv_group_size.apply_model_kv_group_size_rule(
        SimpleNamespace(model_config=SimpleNamespace(architecture="UnrelatedArch"))
    )
    assert seen == []

    # Callable target via model_config.architecture.
    cfg_callable = SimpleNamespace(
        model_config=SimpleNamespace(architecture="CallableArch")
    )
    kv_group_size.apply_model_kv_group_size_rule(cfg_callable)

    # Lazy "module:attr" target.
    cfg_lazy = SimpleNamespace(model_config=SimpleNamespace(architecture="LazyArch"))
    kv_group_size.apply_model_kv_group_size_rule(cfg_lazy)
    assert seen == [
        ("callable", cfg_callable),
        ("lazy", cfg_lazy),
    ]

    # Invalid string targets raise ValueError.
    for bad_target in ("missing_colon", ":attr", "mod:"):
        kv_group_size.register_kv_group_size_hook(("BadArch",), bad_target)
        with pytest.raises(ValueError, match="Expected 'module:attr' target"):
            kv_group_size.apply_model_kv_group_size_rule(
                SimpleNamespace(model_config=SimpleNamespace(architecture="BadArch"))
            )


def test_apply_model_kv_group_size_rule_auto_discovers_via_model_directories(
    monkeypatch,
):
    import sys
    from types import ModuleType, SimpleNamespace

    import vllm_torchtpu.models as models_pkg
    from vllm_torchtpu import kv_group_size

    monkeypatch.setattr(kv_group_size, "_KV_GROUP_SIZE_HOOKS", {})
    monkeypatch.setattr(kv_group_size, "_AUTO_REGISTERED", False)

    seen = []
    # Registering one model manually must not prevent auto-discovery of others.
    kv_group_size.register_kv_group_size_hook(
        ("ManualArch",), lambda cfg: seen.append(("manual", cfg))
    )

    discover_calls = []
    fake_pkg = ModuleType("vllm_torchtpu.models._fake_kv_group_model")

    def _register():
        discover_calls.append(1)
        kv_group_size.register_kv_group_size_hook(
            ("AutoArch",), lambda cfg: seen.append(("auto", cfg))
        )

    fake_pkg.register_kv_group_size_hook = _register
    monkeypatch.setitem(sys.modules, fake_pkg.__name__, fake_pkg)
    monkeypatch.setattr(models_pkg, "MODEL_DIRECTORIES", ("_fake_kv_group_model",))

    auto_cfg = SimpleNamespace(model_config=SimpleNamespace(architecture="AutoArch"))
    manual_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="ManualArch")
    )
    kv_group_size.apply_model_kv_group_size_rule(auto_cfg)
    kv_group_size.apply_model_kv_group_size_rule(auto_cfg)
    kv_group_size.apply_model_kv_group_size_rule(manual_cfg)

    assert len(discover_calls) == 1
    assert seen == [("auto", auto_cfg), ("auto", auto_cfg), ("manual", manual_cfg)]


def test_patch_kv_cache_group_size_hooks_engine_core_initialize_kv_caches(monkeypatch):
    from types import SimpleNamespace

    import vllm.v1.core.kv_cache_planning as kcp
    from vllm.v1.engine.core import EngineCore

    from vllm_torchtpu import kv_group_size

    orig_grouper = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig_grouper)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)

    events = []
    monkeypatch.setattr(
        kv_group_size,
        "apply_model_kv_group_size_rule",
        lambda cfg: events.append(("hook", cfg)),
    )

    def fake_init(self, vllm_config):
        events.append(("orig", vllm_config))
        return "ok"

    monkeypatch.setattr(EngineCore, "_initialize_kv_caches", fake_init)
    monkeypatch.delenv("TPU_KV_CACHE_GROUP_SIZE_RULE", raising=False)

    kv_group_size.patch_kv_cache_group_size()
    wrapped = EngineCore._initialize_kv_caches
    # Repeated calls are idempotent and do not double-wrap.
    kv_group_size.patch_kv_cache_group_size()
    assert EngineCore._initialize_kv_caches is wrapped
    assert kcp._get_kv_cache_groups_uniform_page_size is orig_grouper

    cfg = SimpleNamespace(model_config=SimpleNamespace(architecture="HybridTestModel"))
    assert EngineCore._initialize_kv_caches(object(), cfg) == "ok"
    assert events == [("hook", cfg), ("orig", cfg)]


def test_run_engine_core_with_tpu_patches_does_not_apply_model_kv_group_size_rule(
    monkeypatch,
):
    from types import SimpleNamespace

    from vllm.v1.engine.core import EngineCoreProc

    import vllm_torchtpu
    from vllm_torchtpu import kv_group_size, patch_registry
    from vllm_torchtpu.core import pp_chunk_scheduler
    from vllm_torchtpu.distributed import pp_engine

    events = []
    monkeypatch.setattr(
        patch_registry, "apply", lambda stage: events.append(("stage", stage))
    )
    monkeypatch.setattr(
        kv_group_size,
        "apply_model_kv_group_size_rule",
        lambda cfg: events.append(("kv_group", cfg)),
    )
    monkeypatch.setattr(pp_engine, "patch_executor_for_pp_buffered", lambda cfg: None)
    monkeypatch.setattr(
        pp_chunk_scheduler, "patch_engine_core_for_pp_chunks", lambda cfg: None
    )
    monkeypatch.setattr(
        EngineCoreProc,
        "_tpu_original_run_engine_core",
        lambda *args, **kwargs: events.append(("run", kwargs.get("vllm_config"))),
        raising=False,
    )

    cfg = SimpleNamespace(model_config=SimpleNamespace(architecture="HybridTestModel"))
    vllm_torchtpu._run_engine_core_with_tpu_patches(vllm_config=cfg)
    assert events == [
        ("stage", "engine_core"),
        ("run", cfg),
    ]


def test_registered_hook_switches_uniform_page_grouper_gcd_vs_min(monkeypatch):
    from types import SimpleNamespace

    import torch
    import vllm.v1.core.kv_cache_planning as kcp
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    import vllm_torchtpu.models as models_pkg
    from vllm_torchtpu import kv_group_size

    orig = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    monkeypatch.delitem(kcp.__dict__, "_tpu_group_size_rule", raising=False)
    monkeypatch.setattr(kv_group_size, "_KV_GROUP_SIZE_HOOKS", {})
    monkeypatch.setattr(kv_group_size, "_AUTO_REGISTERED", False)
    monkeypatch.setattr(models_pkg, "MODEL_DIRECTORIES", ())
    monkeypatch.delenv("TPU_KV_CACHE_GROUP_SIZE_RULE", raising=False)

    def _model_hook(cfg):
        rule = "gcd" if cfg.use_gcd else "min"

        def _grouper(kv_cache_spec):
            return kv_group_size.get_kv_cache_groups_uniform_page_size(
                kv_cache_spec, rule
            )

        kcp._get_kv_cache_groups_uniform_page_size = _grouper

    kv_group_size.register_kv_group_size_hook(("HybridTestForCausalLM",), _model_hook)

    # Unrelated architecture is a no-op and leaves upstream grouper intact.
    other_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="OtherForCausalLM"),
        use_gcd=True,
    )
    kv_group_size.apply_model_kv_group_size_rule(other_cfg)
    assert kcp._get_kv_cache_groups_uniform_page_size is orig

    attn = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((4, 64),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
    )
    lone = MambaSpec(
        block_size=16,
        shapes=((2, 64),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
    )
    spec = {
        **{f"attn.{i}": attn for i in range(12)},
        **{f"mamba.{i}": mamba for i in range(36)},
        "lone.0": lone,
    }

    gcd_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="HybridTestForCausalLM"),
        use_gcd=True,
    )
    kv_group_size.apply_model_kv_group_size_rule(gcd_cfg)
    assert kcp._get_kv_cache_groups_uniform_page_size is not orig
    gcd_groups = kcp._get_kv_cache_groups_uniform_page_size(spec)
    assert sorted(len(g.layer_names) for g in gcd_groups) == [1, 12, 12, 12, 12]

    min_cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="HybridTestForCausalLM"),
        use_gcd=False,
    )
    kv_group_size.apply_model_kv_group_size_rule(min_cfg)
    min_groups = kcp._get_kv_cache_groups_uniform_page_size(spec)
    assert len(min_groups) == 49
    assert all(len(g.layer_names) == 1 for g in min_groups)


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
    from types import SimpleNamespace

    import torch
    import vllm.v1.core.kv_cache_planning as kcp
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    from vllm_torchtpu import kv_group_size
    from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager

    monkeypatch.setattr(kcp, "_tpu_group_size_rule", None, raising=False)
    monkeypatch.setenv("TPU_KV_CACHE_GROUP_SIZE_RULE", rule)

    attn_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(
        block_size=16,
        shapes=((4, 64),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
    )

    class _FakeAttn(Attention):
        def __init__(self):
            pass

        def get_kv_cache_spec(self, vllm_config):
            return attn_spec

    class _FakeMamba(MambaBase):
        def __init__(self):
            pass

        def get_kv_cache_spec(self, vllm_config):
            return mamba_spec

        def get_state_dtype(self):
            return (torch.bfloat16,)

        def get_state_shape(self):
            return ((4, 64),)

        @property
        def mamba_type(self):
            return "dummy"

    layers = {
        "attn_0": _FakeAttn(),
        "mamba_0": _FakeMamba(),
        "mamba_1": _FakeMamba(),
        "mamba_2": _FakeMamba(),
    }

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
        mgr, "_attention_page_sizes", lambda _layers, _bs: [attn_spec.page_size_bytes]
    )
    recorded = {}
    monkeypatch.setattr(
        mgr,
        "_maybe_select_compact_mamba_layout",
        lambda attn_p, mamba_p, n_ag, n_mg, gs: recorded.update(
            num_attn_groups=n_ag, num_mamba_groups=n_mg, group_size=gs
        ),
    )
    monkeypatch.setattr(mgr, "_maybe_set_num_blocks_override", lambda *a, **kw: None)

    mgr._update_mamba_page_size_padded(layers)

    expected_uniform = (
        expected_attn_groups * attn_spec.page_size_bytes
        + expected_mamba_groups * mamba_spec.page_size_bytes
    )
    assert runner._hybrid_uniform_page_size_bytes == expected_uniform
    assert recorded == {
        "num_attn_groups": expected_attn_groups,
        "num_mamba_groups": expected_mamba_groups,
        "group_size": expected_group_size,
    }

    planner_specs = {
        "attn_0": attn_spec,
        "mamba_0": MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
            page_size_padded=expected_uniform,
        ),
        "mamba_1": MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
            page_size_padded=expected_uniform,
        ),
        "mamba_2": MambaSpec(
            block_size=16,
            shapes=((4, 64),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
            page_size_padded=expected_uniform,
        ),
    }
    planner_groups = kv_group_size.get_kv_cache_groups_uniform_page_size(
        planner_specs, rule
    )
    assert len(planner_groups) == expected_attn_groups + expected_mamba_groups


def test_kv_cache_layer_buckets_keeps_equal_same_class_specs_apart_by_instance_tag():
    """Equal frozen specs with distinct non-comparing tags stay separate."""
    from dataclasses import dataclass, field

    from vllm_torchtpu import kv_group_size

    @dataclass(frozen=True)
    class TaggedSpec:
        block_size: int
        kv_cache_bucket: str | None = field(default=None, compare=False)

        @classmethod
        def merge(cls, specs):
            return specs[0]

    target = TaggedSpec(block_size=16, kv_cache_bucket=None)
    draft = TaggedSpec(block_size=16, kv_cache_bucket="draft")
    assert target == draft
    buckets = kv_group_size.kv_cache_layer_buckets(
        {"t0": target, "t1": target, "d0": draft}
    )
    assert buckets == [["t0", "t1"], ["d0"]]
