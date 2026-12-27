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
"""The R1 PD profiles: each is its base PD profile plus exactly the listed
mixed-mode levers, resolves at the PD geometry (TP 8, EP, DSpark, DCP 8 / 4),
and every lever value parses where the model reads it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.models.minimax_m3.experimental.test_plan import _config
from vllm_torchtpu.models.minimax_m3.experimental import plan, profiles, variants

_R1 = {
    "agentx-disagg-decode-r1": ("agentx-disagg-decode", profiles.R1_DECODE),
    "agentx-disagg-decode-r1-dcp4": (
        "agentx-disagg-decode",
        {**profiles.R1_DECODE, **profiles.R1_DECODE_DCP4},
    ),
    "agentx-disagg-decode-r1-dcp4-fused": (
        "agentx-disagg-decode",
        {
            **profiles.R1_DECODE,
            **profiles.R1_DECODE_DCP4,
            "dcp4_fused_decode_max_tokens": "256",
        },
    ),
    "agentx-disagg-prefill-r1": ("agentx-disagg-prefill", profiles.R1_PREFILL),
    "agentx-disagg-prefill-r1-c": (
        "agentx-disagg-prefill",
        {**profiles.R1_PREFILL, **profiles.COMPLIANT},
    ),
    "agentx-disagg-decode-r1-wide-c": (
        "agentx-disagg-decode",
        {**profiles.R1_DECODE, **profiles.WIDE_DECODE, **profiles.COMPLIANT},
    ),
    "agentx-disagg-decode-r1-c": (
        "agentx-disagg-decode",
        {**profiles.R1_DECODE, **profiles.COMPLIANT},
    ),
}


def _pd_config(name, dcp=8):
    return _config(
        tp=8, dcp=dcp, kv_cache_dtype="int4_per_token_head",
        additional={"model_plan": {"profile": name}},
    )  # fmt: skip


@pytest.mark.parametrize("name", sorted(_R1))
@pytest.mark.parametrize("dcp", [8, 4])
def test_r1_is_base_plus_listed_levers(name, dcp):
    base, pins = _R1[name]
    got = plan.knob_values(_pd_config(name, dcp))
    want = plan.knob_values(_pd_config(base, dcp))
    for slot, text in pins.items():
        # Variant names: "none" is the empty string.
        want[slot] = variants.KNOBS[slot].parse("" if text == "none" else text)
    assert got == want
    changed = {s for s in got if got[s] != plan.knob_values(_pd_config(base, dcp))[s]}
    assert changed == set(pins)  # every listed lever moves its knob
    assert set(plan.resolve_plan(_pd_config(name, dcp))) == set(variants.VARIANTS)


def test_existing_profiles_unchanged_by_r1():
    for base in ("agentx-disagg-decode", "agentx-disagg-prefill"):
        assert profiles.PROFILES[base] is not profiles.PROFILES[base + "-r1"]
    assert profiles.PROFILES["agentx-disagg-decode"]["decode_glue_k25"] == ("fold",)
    assert profiles.PROFILES["agentx-disagg-prefill"]["msa_prefill_block_q"] == ("32",)
    assert profiles.PROFILES["agentx-disagg-prefill"]["dcp_hp_prefill_config"] == (
        "8:64::1024",
    )


@pytest.mark.parametrize(
    "name",
    [
        "agentx-disagg-prefill-r1-c",
        "agentx-disagg-decode-r1-wide-c",
        "agentx-disagg-decode-r1-c",
    ],
)
def test_compliant_profiles_drop_int8_reduce_scatter_and_index_reuse(name):
    vals = plan.knob_values(_pd_config(name))
    assert vals["sp_qrs"] is False
    assert vals["msa_index_reuse_decode"] == ""
    resolved = plan.resolve_plan(_pd_config(name))
    assert set(resolved) == set(variants.VARIANTS)


def test_r1_decode_leaves_out_dcp2_only_levers():
    for name in ("agentx-disagg-decode-r1", "agentx-disagg-decode-r1-dcp4"):
        vals = plan.knob_values(_pd_config(name))
        assert vals["dcp_fused_decode_max_tokens"] == 0
        assert vals["dcp_fused_decode_opt"] == ""
    assert plan.knob_values(_pd_config("agentx-disagg-decode-r1"))[
        "msa_index_split_max_tokens"
    ] == 0


def test_r1_decode_values_parse(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental import quant
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa, msa_indexer

    for slot, text in profiles.R1_DECODE.items():
        plan.pin_value(slot, text, monkeypatch)
    o = msa_indexer.decode_opt()
    assert (o.noclamp, o.defer, o.lanes, o.dyn_slot, o.spread) == (True,) * 5
    assert (o.pages, o.even_counts) == (256, True)
    assert msa.decode_glue_k25() == {"merge", "fold"}
    assert "heads" in msa.index_fold_opt() and "gather" in msa.index_fold_opt()
    ranges = quant._linear_ranges(profiles.R1_DECODE["fp8_split_vmem_linears"])
    assert ranges == [
        ("qkv_proj", 48, 96),
        ("o_proj", 48, 48),
        ("gate_up_proj", 48, 48),
        ("down_proj", 48, 48),
    ]


def test_r1_prefill_values_parse(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        msa_attention_lse,
        msa_dcp_heads,
        msa_fp4,
    )

    for slot, text in profiles.R1_PREFILL.items():
        plan.pin_value(slot, text, monkeypatch)
    tiers = msa_attention_lse.adaptive_tiers()
    assert [(t, s) for t, _, s in tiers] == [(28, "mean"), (94, "max")]
    assert tiers[1][1]["step_widths"] == (8, 16, 24, 32, 40, 48, 56, 64)
    kw = msa_dcp_heads.hp_prefill_kernel_kwargs()
    assert (kw["block_q"], kw["pages_per_step"]) == (8, 64)
    assert kw.get("page_cache_tile_pages") == 192
    assert msa_fp4.write_rot_min_tokens() == 2048


_IMPORT_PROBE = """
import json, sys
from tests.models.minimax_m3.experimental.test_plan import _config
from vllm_torchtpu.models.minimax_m3.experimental import plan
plan.activate(_config(tp=8, dcp=8, kv_cache_dtype="int4_per_token_head",
                      additional={"model_plan": {"profile": sys.argv[1]}}))
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_attention_lse as m
print(json.dumps(dict(block_q=m.PREFILL_BLOCK_Q, pps=m.PREFILL_PAGES_PER_STEP,
                      widths=list(m.PREFILL_STEP_WIDTHS), tile=m.PAGE_CACHE_TILE_PAGES)))
"""


@pytest.mark.parametrize(
    "name,want",
    [
        ("agentx-disagg-prefill", dict(block_q=32, pps=16, widths=[2, 4, 6, 8, 12], tile=192)),
        (
            "agentx-disagg-prefill-r1",
            dict(block_q=16, pps=32, widths=[2, 4, 6, 8, 12, 16, 20, 24], tile=64),
        ),
    ],
)
def test_prefill_tiles_read_at_import(name, want):
    """The MSA prefill tile constants are read when the kernel module loads:
    an activated R1 prefill plan reaches them (fresh interpreter)."""
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTHONPATH=f"{root / 'src'}{os.pathsep}{root}", JAX_PLATFORMS="cpu")
    out = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, name],
        cwd=root, env=env, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == want


def test_fp8ar_profile_is_dt3_plus_e4m3_wire():
    """agentx-disagg-decode-r1-wide-c-dt3-fp8ar = -dt3 with only
    tp_ar_rh_wire=e4m3; every other profile keeps the bf16 wire."""
    dt3 = profiles.PROFILES["agentx-disagg-decode-r1-wide-c-dt3"]
    fp8 = profiles.PROFILES["agentx-disagg-decode-r1-wide-c-dt3-fp8ar"]
    assert fp8["tp_ar_rh_wire"] == ("e4m3",)
    assert {k: v for k, v in fp8.items() if k != "tp_ar_rh_wire"} == {
        k: v for k, v in dt3.items() if k != "tp_ar_rh_wire"
    }
    e4m3 = {
        "agentx-disagg-decode-r1-wide-c-dt3-fp8ar",
        "agentx-disagg-decode-r1-wide-c-dt3-r5-fp8",
        "agentx-disagg-decode-r1-wide-c-dt3-r5-psum-fp8",
        "agentx-disagg-decode-s18c2-v12-w3",
    }
    for name, prof in profiles.PROFILES.items():
        assert prof["tp_ar_rh_wire"] == (("e4m3",) if name in e4m3 else ("bf16",)), name
    r5 = profiles.PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5"]
    psum = profiles.PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5-psum"]
    for name, base, extra in (
        ("-psum", r5, {"tp_ar_rh_bf16_rows": ("0",)}),
        ("-fp8", r5, {"tp_ar_rh_wire": ("e4m3",)}),
        ("-psum-fp8", psum, {"tp_ar_rh_wire": ("e4m3",)}),
    ):
        prof = profiles.PROFILES["agentx-disagg-decode-r1-wide-c-dt3-r5" + name]
        assert prof == {**base, **extra}, name
    knob = variants.KNOBS["tp_ar_rh_wire"]
    assert knob.default == "bf16"
    with pytest.raises(ValueError):
        knob.parse("i8")


def test_eq_profiles_are_base_plus_early_q_gather():
    """-dt3-eq / -dt3-r5-eq = -dt3 / -dt3-r5 with only dcp_early_q_gather=1
    (S1); every other profile keeps it off."""
    eq = {"agentx-disagg-decode-r1-wide-c-dt3-eq", "agentx-disagg-decode-r1-wide-c-dt3-r5-eq"}
    for name in eq:
        base = profiles.PROFILES[name[: -len("-eq")]]
        assert profiles.PROFILES[name] == {**base, "dcp_early_q_gather": ("1",)}, name
    for name, prof in profiles.PROFILES.items():
        if name not in eq:
            assert prof["dcp_early_q_gather"] == ("0",), name


def test_rsfp8_profiles_are_base_plus_e4m3_rs():
    """S2's e4m3 SP row reduce-scatter only in the -s2rs / -s2 / -r5-rsfp8
    profiles (sp_qrs on with the e4m3 payload); no other profile changes
    its payload from int8."""
    rs = {"sp_qrs": ("on",), "sp_qrs_payload": ("e4m3",)}
    oproj = {"sp_a2a_oproj": ("replicate",)}
    c = profiles.PROFILES["agentx-disagg-prefill-r1-c"]
    r5 = profiles.PROFILES["agentx-disagg-prefill-r1-c-r5"]
    want = {
        "agentx-disagg-prefill-r1-c-s2rs": {**c, **rs},
        "agentx-disagg-prefill-r1-c-s2or": {**c, **oproj},
        "agentx-disagg-prefill-r1-c-s2": {**c, **rs, **oproj},
        "agentx-disagg-prefill-r1-c-r5-rsfp8": {**r5, **rs},
    }
    for name, prof in want.items():
        assert profiles.PROFILES[name] == prof, name
    for name, prof in profiles.PROFILES.items():
        if prof["sp_qrs_payload"] == ("e4m3",):
            assert name in want, name
