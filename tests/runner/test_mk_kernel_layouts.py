# SPDX-License-Identifier: Apache-2.0
"""The layouts the cut op's bind lays operands in (`kernel_layouts`, `_laid`);
the TPU branch runs on the meta device against recorded stand-ins for
torch_tpu's LayoutContext and the entry-pin registry."""

import sys
import types

import pytest
import torch

import vllm_torchtpu.runner
from vllm_torchtpu.runner import mk_program as MP

LAYS = {"nrm:run:in": [[2, 1, 0], [[2, 128], [2, 1]]]}


def test_a_builder_without_declared_layouts_gives_none():
    assert MP.kernel_layouts(types.SimpleNamespace()) == {}
    sv = types.SimpleNamespace(kernel_layouts=lambda: dict(LAYS))
    assert MP.kernel_layouts(sv) == LAYS


def test_a_cpu_bind_lays_the_tensor_as_it_is():
    t = torch.arange(12, dtype=torch.float32).reshape(3, 1, 4).to(torch.bfloat16)
    got = MP._laid(t, torch.device("cpu"), LAYS["nrm:run:in"])
    assert torch.equal(got, t) and got.shape == t.shape
    assert torch.equal(MP._laid(t, torch.device("cpu"), None), t)


def _fake_tpu(monkeypatch):
    """LayoutContext, TpuLayout and the entry-pin registry as records, so the
    TPU branch of `_laid` runs on the CPU (on the meta device)."""
    seen = {"ctx": [], "installs": 0}

    class TpuLayout:
        def __init__(self, minor_to_major, tiles):
            self.m2m, self.tiles = minor_to_major, tiles

    class LayoutContext:
        def __init__(self, lay):
            self.lay = lay

        def __enter__(self):
            seen["ctx"].append((self.lay.m2m, self.lay.tiles))

        def __exit__(self, *exc):
            return False

    def install():
        seen["installs"] += 1

    ann = types.SimpleNamespace(LayoutContext=LayoutContext, TpuLayout=TpuLayout)
    ru = types.SimpleNamespace(
        _PINNED_ENTRY_LAYOUTS={}, _install_entry_layout_pin=install
    )
    monkeypatch.setitem(
        sys.modules, "torch_tpu._internal.device_utils.annotations", ann
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.utils", ru)
    monkeypatch.setattr(vllm_torchtpu.runner, "utils", ru, raising=False)
    return seen, ru


def test_a_device_bind_lays_in_the_declared_layout_and_pins_it(monkeypatch):
    seen, ru = _fake_tpu(monkeypatch)
    t = torch.zeros(3, 1, 128, dtype=torch.bfloat16)
    got = MP._laid(t, torch.device("meta"), LAYS["nrm:run:in"])
    assert got.device.type == "meta" and got.shape == t.shape
    assert seen["ctx"] == [([2, 1, 0], [[2, 128], [2, 1]])]
    assert {(torch.bfloat16, (3, 1, 128)): [2, 1, 0]} == ru._PINNED_ENTRY_LAYOUTS
    assert seen["installs"] == 1
    # (undeclared: a plain transfer, no context and no pin)
    MP._laid(torch.zeros(4, 128), torch.device("meta"), None)
    assert len(seen["ctx"]) == 1 and len(ru._PINNED_ENTRY_LAYOUTS) == 1


def test_a_conflicting_entry_pin_refuses_the_bind(monkeypatch):
    # The control: an operand of the same dtype and shape pinned in another
    # order (the registry is keyed by dtype and shape) is refused, not
    # silently re-pinned.
    seen, ru = _fake_tpu(monkeypatch)
    ru._PINNED_ENTRY_LAYOUTS[(torch.bfloat16, (3, 1, 128))] = [1, 0, 2]
    t = torch.zeros(3, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="pinned as"):
        MP._laid(t, torch.device("meta"), LAYS["nrm:run:in"])
    assert seen["ctx"] == [] and seen["installs"] == 0
    # (the same order pinned already is taken as it is)
    ru._PINNED_ENTRY_LAYOUTS[(torch.bfloat16, (3, 1, 128))] = [2, 1, 0]
    MP._laid(t, torch.device("meta"), LAYS["nrm:run:in"])
    assert len(seen["ctx"]) == 1
