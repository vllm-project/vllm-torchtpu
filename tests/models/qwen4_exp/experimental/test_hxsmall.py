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
"""CPU tests for the HXSMALL switch module (strict keys, engagement lines)."""

from __future__ import annotations

import logging

import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import hxsmall
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs as mk_envs


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    for key in hxsmall.KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(hxsmall, "_ENGAGED", set())


@pytest.mark.parametrize("key", hxsmall.KEYS)
def test_keys_default_off_and_hashed(key: str) -> None:
    assert not hxsmall.on(key)
    assert key in mk_envs.compile_key_factors()["mk_env"]


@pytest.mark.parametrize("key", hxsmall.KEYS)
def test_key_on_and_strict(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(key, "1")
    assert hxsmall.on(key)
    monkeypatch.setenv(key, "yes")
    with pytest.raises(ValueError):
        hxsmall.on(key)


def test_unknown_key_rejected() -> None:
    with pytest.raises(AssertionError):
        hxsmall.on("VLLM_TPU_HXS_NOT_A_KEY")


def test_engage_logs_once(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("vllm.vllm_torchtpu.hxsmall")
    logger.propagate = True
    with caplog.at_level(logging.INFO, logger="vllm.vllm_torchtpu.hxsmall"):
        hxsmall.engage("VLLM_TPU_HXS_LEAN_DRAFT", "detail a")
        hxsmall.engage("VLLM_TPU_HXS_LEAN_DRAFT", "detail b")
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["q38 HXSMALL VLLM_TPU_HXS_LEAN_DRAFT engaged: detail a"]


def test_armed_line_reports_every_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_TPU_HXS_AR0ST", "1")
    monkeypatch.setenv("VLLM_TPU_HXS_VERIFY_FUSE", "bad")
    msg = hxsmall.armed_line("whole")
    assert msg.startswith("q38 HXSMALL armed (whole step whole): ")
    assert "VLLM_TPU_HXS_AR0ST=1" in msg
    assert "VLLM_TPU_HXS_GLUE_TRIM=0" in msg
    assert "VLLM_TPU_HXS_VERIFY_FUSE=error(ValueError)" in msg
