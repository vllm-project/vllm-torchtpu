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
"""The compliance knobs: sp_qrs (default off) and its payload (e4m3 in the
decode profiles), and dcp_fused_comms (default off)."""

import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental import profiles
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp_heads
from vllm_torchtpu.models.minimax_m3.experimental.variants import KNOBS


def test_sp_qrs_off_by_default():
    assert KNOBS["sp_qrs"].default is False
    for name in ("agentx-disagg-decode-ddp3", "agentx-disagg-decode-s18c2"):
        if name in profiles.PROFILES:
            assert profiles.PROFILES[name]["sp_qrs_payload"] == ("e4m3",), name


@pytest.mark.parametrize("payload", ["bf16", "e5m2", ""])
def test_payload_rejects_other_values(payload):
    with pytest.raises(ValueError):
        KNOBS["sp_qrs_payload"].parse(payload)


def test_payload_e4m3():
    assert KNOBS["sp_qrs_payload"].parse("e4m3") == "e4m3"


@pytest.mark.parametrize("spec", [None, "", "none", " None "])
def test_dcp_fused_comms_off(monkeypatch, spec):
    model_plan.pin_value(msa_dcp_heads.FUSED_COMMS_SLOT, spec, monkeypatch)
    assert not msa_dcp_heads.fused_comms_enabled()
    assert msa_dcp_heads.fused_comms_spans(spec or "") == []


def test_dcp_fused_comms_spans(monkeypatch):
    spec = " 1-512 , 600-700"
    model_plan.pin_value(msa_dcp_heads.FUSED_COMMS_SLOT, spec, monkeypatch)
    assert msa_dcp_heads.fused_comms_enabled()
    assert msa_dcp_heads.fused_comms_spans(spec) == [(1, 512), (600, 700)]


@pytest.mark.parametrize(
    "spec",
    [
        "1",
        "512-1",
        "0-512",
        "a-b",
        pytest.param(
            "1-512,",
            marks=pytest.mark.xfail(
                strict=True,
                reason="the shared token-interval parser takes a trailing comma "
                "(the removed env reader refused it)",
            ),
        ),
        "true",
    ],
)
def test_dcp_fused_comms_rejects_malformed(spec):
    with pytest.raises(ValueError, match="dcp_fused_comms"):
        msa_dcp_heads.fused_comms_spans(spec)
