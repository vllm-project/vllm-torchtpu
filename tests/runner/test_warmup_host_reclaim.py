# SPDX-License-Identifier: Apache-2.0
"""TPU_WARMUP_HOST_RECLAIM_EVERY: host-heap reclaim during warmup."""

import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def test_flag_is_off_by_default_and_compile_ignored():
    assert envs.TPU_WARMUP_HOST_RECLAIM_EVERY == 0
    assert "TPU_WARMUP_HOST_RECLAIM_EVERY" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


@pytest.mark.parametrize(
    ("every", "expected"),
    [("0", []), ("4", [4, 8]), ("1", list(range(1, 10)))],
)
def test_sweep_reclaims_every_n_shapes_after_the_first(monkeypatch, every, expected):
    monkeypatch.setenv("TPU_WARMUP_HOST_RECLAIM_EVERY", every)
    calls = []
    monkeypatch.setattr(
        TPUModelRunner,
        "_reclaim_warmup_host_memory",
        staticmethod(lambda: calls.append(current[0])),
    )
    current = [0]
    for i in range(10):
        current[0] = i
        TPUModelRunner._maybe_reclaim_in_sweep(i)
    assert calls == expected
