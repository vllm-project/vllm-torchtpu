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
"""VLLM_TPU_QSA_DECODE_FUSED_UNION_THREADS: parsing, the QSAF compile factors
(the threads key only when the lever is on and the value is 2), the compile
cache key (keyed only when set to 2), the kernel name suffix and the threads
check of ``fused_union_attention``."""

import pytest

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    qsa_fused_union as fu,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    qsa_fused_union_keys as keys,
)


@pytest.fixture
def env(monkeypatch):
    for name in (keys.ENV, keys.ISSUE_ENV, keys.THREADS_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_threads_parse(env):
    assert keys.threads() == 1
    for value, want in (("", 1), ("1", 1), ("2", 2)):
        env.setenv(keys.THREADS_ENV, value)
        assert keys.threads() == want
    env.setenv(keys.THREADS_ENV, "3")
    with pytest.raises(ValueError):
        keys.threads()
    env.setenv(keys.THREADS_ENV, "2")
    env.setenv(keys.ISSUE_ENV, "overlap")
    with pytest.raises(ValueError):
        keys.threads()


def test_compile_factors(env):
    env.setenv(keys.THREADS_ENV, "2")
    assert keys.compile_factors() == {}  # lever off: no factors
    env.setenv(keys.ENV, "1")
    assert keys.compile_factors() == {
        keys.ENV: "1",
        keys.ISSUE_ENV: "serial",
        keys.THREADS_ENV: "2",
    }
    env.setenv(keys.THREADS_ENV, "1")
    assert keys.compile_factors() == {keys.ENV: "1", keys.ISSUE_ENV: "serial"}
    env.delenv(keys.THREADS_ENV)
    assert keys.compile_factors() == {keys.ENV: "1", keys.ISSUE_ENV: "serial"}
    env.setenv(keys.ENV, "0")
    env.setenv(keys.THREADS_ENV, "x")
    with pytest.raises(ValueError):
        keys.compile_factors()  # validated even when off


def test_compile_cache_key_only_when_two(env):
    assert keys.THREADS_ENV not in tpu_compiler._tpu_compile_env_factors()
    for off in ("", "1"):
        env.setenv(keys.THREADS_ENV, off)
        assert keys.THREADS_ENV not in tpu_compiler._tpu_compile_env_factors()
    env.setenv(keys.THREADS_ENV, "2")
    assert tpu_compiler._tpu_compile_env_factors()[keys.THREADS_ENV] == "2"


def test_kernel_name():
    name = "QSAF-p4-q4-t640-l4-serial"
    assert fu.kernel_name(4, 640, 4, "serial", "full") == name
    assert fu.kernel_name(4, 640, 4, "serial", "full", 1) == name
    assert fu.kernel_name(4, 640, 4, "serial", "full", 2) == name + "-th2"


@pytest.mark.parametrize("issue,threads", [("overlap", 2), ("serial", 3)])
def test_fused_union_attention_rejects_threads(issue, threads):
    with pytest.raises(ValueError, match="threads"):
        fu.fused_union_attention(
            None,
            None,
            (None,) * 5,
            ratio=fu.RATIO,
            k_scale=1.0,
            v_scale=1.0,
            kv_head_offset=0,
            max_query_len=4,
            issue=issue,
            threads=threads,
        )
