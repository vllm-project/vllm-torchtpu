# SPDX-License-Identifier: Apache-2.0
"""Decode megakernel adapter: the export's manifest of row-mixing sites.

A lowered cut step stores its builder's manifest (``CutServe.mixsites``) in the
export's sidecar under "mixsites", and rank 0 logs the builder's lines for
it (``bottomup.core.mixsites``: the manifest, its inactive sites, its swallow
sites where the builder has them, the served gate); a stored step logs its
sidecar's, or the UNRECORDED line where the sidecar holds none. A builder
without the module logs nothing. CPU only, with a fake of the builder's module
and of the adapter's logger.
"""

import sys
import types

from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner.mk_program import CutOp


def _fake(monkeypatch):
    """The builder's module faked; returns the lines the adapter logs."""
    got = []
    monkeypatch.setattr(
        MP, "logger", types.SimpleNamespace(info=lambda fmt, *a: got.append(fmt % a))
    )
    mx = types.ModuleType("bottomup.core.mixsites")
    mx.line = lambda key, rec: (
        f"MIXSITES {key} UNRECORDED" if rec is None else f"MIXSITES {key} A=onehot"
    )
    mx.why_line = lambda key, rec: f"MIXSITES_INACTIVE {key} G: sliced"
    mx.swallow_line = lambda key, rec: f"MIXSITES_SWALLOW {key} Q=keepsnan"
    mx.served_gate = lambda rec, key: ("PASS", f"MIXSITES_GATE {key} PASS")
    monkeypatch.setitem(sys.modules, "bottomup.core.mixsites", mx)
    return got


def _op(rank):
    op = CutOp.__new__(CutOp)
    op.rank = rank
    return op


def test_rank0_logs_the_manifest_lines(monkeypatch):
    got = _fake(monkeypatch)
    _op(0)._mixsites_lines("k1", {"A": {"onehot": []}, "traced": True})
    assert got == [
        "MIXSITES k1 A=onehot",
        "MIXSITES_INACTIVE k1 G: sliced",
        "MIXSITES_SWALLOW k1 Q=keepsnan",
        "MIXSITES_GATE k1 PASS",
    ]
    del got[:]
    _op(0)._mixsites_lines("k2", None)
    assert got == ["MIXSITES k2 UNRECORDED"]
    # (a builder without swallow sites: no swallow line)
    del got[:]
    delattr(sys.modules["bottomup.core.mixsites"], "swallow_line")
    _op(0)._mixsites_lines("k1", {"traced": True})
    assert [g.split()[0] for g in got] == [
        "MIXSITES",
        "MIXSITES_INACTIVE",
        "MIXSITES_GATE",
    ]


def test_other_ranks_and_older_builders_log_nothing(monkeypatch):
    got = _fake(monkeypatch)
    _op(3)._mixsites_lines("k1", {"traced": True})
    monkeypatch.setitem(sys.modules, "bottomup.core.mixsites", None)
    _op(0)._mixsites_lines("k1", {"traced": True})
    assert got == []
