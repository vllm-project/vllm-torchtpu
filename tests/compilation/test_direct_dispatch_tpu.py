# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_DIRECT_DISPATCH on the real "tpu" backend: direct calls of a glue
region return what plain torch.compile returns, bit for bit, input mutation
included, and the region does take the direct path."""

import pytest
import torch

from vllm_torchtpu.compilation.direct_dispatch import DirectDispatch

pytestmark = pytest.mark.tpu_test


def _tpu():
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pytest.skip("torch_tpu not available")
    try:
        torch.zeros(1).to("tpu")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no TPU device: {exc}")
    return torch.device("tpu")


def _glue(offsets, tokens, num_rejected, rows: int):
    """Shaped like the runner's read-offset / spec-tail regions: an in-place
    update of an input, a padded concat and a count."""
    offsets[:rows].sub_(num_rejected[:rows])
    src = torch.cat([tokens[:rows], offsets[:rows, None]], dim=1).reshape(-1)
    return src, (tokens[:rows] < 0).sum(dim=1).to(torch.int32)


def test_direct_calls_match_torch_compile_on_tpu():
    dev = _tpu()
    plain = torch.compile(_glue, backend="tpu", fullgraph=True, dynamic=False)
    region = DirectDispatch(_glue)
    g = torch.Generator().manual_seed(0)
    off_p = torch.randint(100, 1000, (8,), generator=g, dtype=torch.int32)
    off_d = off_p.clone()
    off_p, off_d = off_p.to(dev), off_d.to(dev)
    for step in range(6):
        tokens = torch.randint(-3, 50, (8, 3), generator=g, dtype=torch.int32).to(dev)
        rej = torch.randint(0, 3, (8,), generator=g, dtype=torch.int32).to(dev)
        want = plain(off_p, tokens, rej, 5)
        got = region(off_d, tokens, rej, 5)
        for a, b in zip(got, want):
            assert torch.equal(a.cpu(), b.cpu()), step
        assert torch.equal(off_d.cpu(), off_p.cpu()), step
    assert any(e is not None for e in region._entries.values()), region._notes
