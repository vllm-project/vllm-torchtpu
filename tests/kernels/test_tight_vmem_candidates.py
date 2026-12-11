# SPDX-License-Identifier: Apache-2.0
"""TPU_TIGHT_VMEM_CANDIDATES_MIB takes ',', ':' or '/' as separators."""

import importlib

import pytest


@pytest.mark.parametrize(
    "val", ["32,36,40,52", "32:36:40:52", "32/36/40/52", "32:36,40/52"]
)
def test_candidates_separators(monkeypatch, val):
    monkeypatch.setenv("TPU_TIGHT_VMEM_CANDIDATES_MIB", val)
    from vllm_torchtpu.kernels import tight_vmem

    mod = importlib.reload(tight_vmem)
    assert mod._CANDIDATES == tuple(m << 20 for m in (32, 36, 40, 52))


def test_candidates_default(monkeypatch):
    monkeypatch.delenv("TPU_TIGHT_VMEM_CANDIDATES_MIB", raising=False)
    from vllm_torchtpu.kernels import tight_vmem

    mod = importlib.reload(tight_vmem)
    assert mod._CANDIDATES == tuple(m << 20 for m in (32, 40, 48, 52))
