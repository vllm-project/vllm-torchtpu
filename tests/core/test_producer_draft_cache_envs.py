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
"""QWEN4_EXP_PD_DRAFT_CACHE keeps the parsing it had before it moved to envs.py:
the value is stripped; unset, "" and "0" are off; "1" is on; anything else
raises."""

import pytest

from vllm_torchtpu import envs

KEY = "QWEN4_EXP_PD_DRAFT_CACHE"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        (" 0 ", False),
        ("1", True),
        (" 1 ", True),
    ],
)
def test_pd_draft_cache_accepts_unset_0_1(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(KEY, raising=False)
    else:
        monkeypatch.setenv(KEY, value)
    assert envs.QWEN4_EXP_PD_DRAFT_CACHE is expected


@pytest.mark.parametrize("value", ["2", "true", "on", "yes", "-1"])
def test_pd_draft_cache_rejects_other_values(monkeypatch, value):
    monkeypatch.setenv(KEY, value)
    with pytest.raises(ValueError, match=KEY):
        _ = envs.QWEN4_EXP_PD_DRAFT_CACHE


def test_pd_draft_kv_uses_env_bool(monkeypatch):
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "maybe")
    with pytest.raises(ValueError):
        _ = envs.QWEN4_EXP_PD_DRAFT_KV
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    assert envs.QWEN4_EXP_PD_DRAFT_KV is True
