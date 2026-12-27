# SPDX-License-Identifier: Apache-2.0
"""int32 page-table SMEM budget by plan (page_table_smem_kib): 768 KiB by
default, 640 KiB with the -pt32-b640 profiles."""

import pytest

from tests.distributed.test_raiden_minimax_pipeline import _plan_config
from vllm_torchtpu.layers.adapter.attention import page_table_smem_budget
from vllm_torchtpu.models.minimax_m3.experimental.profiles import PROFILES
from vllm_torchtpu.page_table_entries import page_table_smem_bytes

SF = "agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-dw-ac-sf"


@pytest.mark.parametrize(
    ("profile", "kib"),
    (
        (SF + "-pt32", 768),
        (SF + "-pt32-b640", 640),
        (SF + "-mlr2-pt32-b640", 640),
        (SF, 768),
    ),
)
def test_budget_by_profile(profile, kib):
    cfg = _plan_config(profile=profile, pp=8)
    assert page_table_smem_bytes(cfg) == kib * 1024
    assert page_table_smem_budget(cfg, 4) == kib * 1024
    assert page_table_smem_budget(cfg, 2) == 512 * 1024  # packed: generic half


def test_b640_profiles_differ_only_in_the_budget():
    for base in (SF, SF + "-mlr2"):
        a, b = PROFILES[base + "-pt32"], PROFILES[base + "-pt32-b640"]
        assert {k for k in b if b[k] != a[k]} == {"page_table_smem_kib"}
        assert b["pt16"] == ("off",)
