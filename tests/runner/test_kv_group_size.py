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

    import vllm_torchtpu

    orig = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)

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
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    import vllm_torchtpu

    orig = kcp._get_kv_cache_groups_uniform_page_size
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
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
