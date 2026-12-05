# SPDX-License-Identifier: Apache-2.0
"""q38 QSAF two-thread issue: VLLM_TPU_QSA_DECODE_FUSED_UNION_THREADS parsing, its
compile factors (keyed only when the lever is on and the value is 2), the kernel name
suffix and the threads check of ``fused_union_attention``."""

import pytest

pytest.importorskip("jax")

from vllm_torchtpu.kernels.qwen4_exp import qsa_fused_union as fu  # noqa: E402
from vllm_torchtpu.kernels.qwen4_exp import qsa_fused_union_keys as keys  # noqa: E402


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
