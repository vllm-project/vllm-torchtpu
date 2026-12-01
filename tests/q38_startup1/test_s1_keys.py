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
"""q38 STARTUP-1: the five startup keys are registered, default off, strict,
and outside the compile key (set or unset, the env factors are the same).

Run under Q38_FORM=<living form>; skipped on a form without the port."""

import importlib.util

import pytest

if importlib.util.find_spec("vllm_torchtpu.executors.worker_spawn") is None:
    pytest.skip("q38 STARTUP-1 port absent from this form", allow_module_level=True)

KEYS = (
    "TPU_ARTIFACT_STORE",
    "TPU_HELPER_COMPILE_CACHE",
    "VLLM_TPU_Q38_STARTUP_SKIP_PROFILE",
    "VLLM_TPU_Q38_STARTUP_PARALLEL_SPAWN",
    "VLLM_TPU_Q38_STARTUP_RELOAD_SAVED",
)


def test_keys_are_registered_and_default_off(monkeypatch):
    from vllm_torchtpu import envs

    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
        assert key in envs.environment_variables
        assert getattr(envs, key) is False


@pytest.mark.parametrize("key", KEYS)
def test_keys_accept_one_and_reject_garbage(monkeypatch, key):
    from vllm_torchtpu import envs

    monkeypatch.setenv(key, "1")
    assert getattr(envs, key) is True
    monkeypatch.setenv(key, "0")
    assert getattr(envs, key) is False
    monkeypatch.setenv(key, "maybe")
    with pytest.raises(ValueError):
        getattr(envs, key)


def test_keys_stay_out_of_the_compile_key(monkeypatch):
    from vllm_torchtpu.compilation import tpu_compiler

    for key in KEYS:
        assert key in tpu_compiler._TPU_COMPILE_ENV_IGNORED
        monkeypatch.delenv(key, raising=False)
    off = tpu_compiler._tpu_compile_env_factors()
    for key in KEYS:
        monkeypatch.setenv(key, "1")
    on = tpu_compiler._tpu_compile_env_factors()

    assert on == off
    assert not set(KEYS) & set(off)
