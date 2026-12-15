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
"""TPU_MINIMAX_M3_SP_QRS_PAYLOAD (fail-closed) and
TPU_MINIMAX_M3_DCP_FUSED_COMMS (default off)."""

import pytest

from vllm_torchtpu import envs

QRS = "TPU_MINIMAX_M3_SP_QRS"
PAYLOAD = "TPU_MINIMAX_M3_SP_QRS_PAYLOAD"
FUSED = "TPU_MINIMAX_M3_DCP_FUSED_COMMS"


def _read(name):
    return envs.environment_variables[name]()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (QRS, PAYLOAD, FUSED):
        monkeypatch.delenv(name, raising=False)


def test_sp_qrs_off_by_default():
    assert _read(QRS) is False
    assert _read(PAYLOAD) is None


@pytest.mark.parametrize("payload", [None, ""])
def test_sp_qrs_without_payload_raises(monkeypatch, payload):
    monkeypatch.setenv(QRS, "1")
    if payload is not None:
        monkeypatch.setenv(PAYLOAD, payload)
    with pytest.raises(ValueError, match="needs TPU_MINIMAX_M3_SP_QRS_PAYLOAD"):
        _read(QRS)


@pytest.mark.parametrize("payload", ["int8", "bf16", "e5m2"])
def test_payload_rejects_other_values(monkeypatch, payload):
    monkeypatch.setenv(PAYLOAD, payload)
    with pytest.raises(ValueError, match="Invalid value"):
        _read(PAYLOAD)


def test_sp_qrs_e4m3_needs_the_kernel(monkeypatch):
    monkeypatch.setenv(QRS, "1")
    monkeypatch.setenv(PAYLOAD, "E4M3")
    assert _read(PAYLOAD) == "e4m3"
    monkeypatch.setattr(envs, "SP_QRS_PAYLOADS_IMPLEMENTED", ())
    with pytest.raises(ValueError, match="not implemented"):
        _read(QRS)
    monkeypatch.setattr(envs, "SP_QRS_PAYLOADS_IMPLEMENTED", ("e4m3",))
    assert _read(QRS) is True


def test_sp_qrs_explicit_off_ignores_payload(monkeypatch):
    monkeypatch.setenv(QRS, "0")
    assert _read(QRS) is False


@pytest.mark.parametrize("spec", [None, "", "none", " None "])
def test_dcp_fused_comms_off(monkeypatch, spec):
    if spec is not None:
        monkeypatch.setenv(FUSED, spec)
    assert _read(FUSED) == ""
    assert envs.dcp_fused_comms_spans(spec or "") == []


def test_dcp_fused_comms_spans(monkeypatch):
    monkeypatch.setenv(FUSED, " 1-512 , 600-700")
    assert _read(FUSED) == "1-512,600-700"
    assert envs.dcp_fused_comms_spans(_read(FUSED)) == [(1, 512), (600, 700)]


@pytest.mark.parametrize("spec", ["1", "512-1", "0-512", "a-b", "1-512,", "true"])
def test_dcp_fused_comms_rejects_malformed(monkeypatch, spec):
    monkeypatch.setenv(FUSED, spec)
    with pytest.raises(ValueError, match="TPU_MINIMAX_M3_DCP_FUSED_COMMS"):
        _read(FUSED)
