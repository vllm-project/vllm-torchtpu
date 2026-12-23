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
"""VLLM_TPU_FP4_DECODE_EXPERTS and FUSED_MOE_DECODE_KERNEL_PRIME_EARLY key the
TPU compile cache only when set to a non-empty value, under their own names
and with the stripped value, as they did before they moved into
_TPU_COMPILE_ENV_KEYED_WHEN_ON. Unset or empty leaves the factors unchanged."""

import pytest

from vllm_torchtpu.compilation import tpu_compiler

KEYS = ("VLLM_TPU_FP4_DECODE_EXPERTS", "FUSED_MOE_DECODE_KERNEL_PRIME_EARLY")


@pytest.mark.parametrize("key", KEYS)
def test_registered_keyed_when_on(key):
    assert tpu_compiler._TPU_COMPILE_ENV_KEYED_WHEN_ON[key] == ("",)


@pytest.mark.parametrize("key", KEYS)
def test_unset_or_empty_leaves_factors_unchanged(monkeypatch, key):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    base = tpu_compiler._tpu_compile_env_factors()
    assert key not in base
    monkeypatch.setenv(key, "")
    assert tpu_compiler._tpu_compile_env_factors() == base
    monkeypatch.setenv(key, "   ")
    assert tpu_compiler._tpu_compile_env_factors() == base


@pytest.mark.parametrize("key", KEYS)
def test_set_value_is_keyed_stripped(monkeypatch, key):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    base = tpu_compiler._tpu_compile_env_factors()
    monkeypatch.setenv(key, " on ")
    factors = tpu_compiler._tpu_compile_env_factors()
    assert factors[key] == "on"
    assert {k: v for k, v in factors.items() if k != key} == base
