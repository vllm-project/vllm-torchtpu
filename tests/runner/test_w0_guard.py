# SPDX-License-Identifier: Apache-2.0
"""q38 W0's operand guard (runner/w0_guard.py, ``VLLM_TPU_W0_OPERAND_GUARD``):
before a low-live 32-slot served step every rank checks the device block-table
entries the fill reads against its host rows and agrees a digest with the
other ranks; a mismatch leaves the step to stock on every rank, counted, with
W0 kept on by the core. Each check carries a planted control."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm_torchtpu.runner.w0_check import Schedule

from tests.runner.test_w0_dual import DUAL, _dual, _step
from tests.runner.test_w0_ring import _Table
from vllm_torchtpu.core import w0_core
from vllm_torchtpu.runner import w0_check, w0_step

OWNERS = ("pair0", "grp0", "ring0")


def _rows(live):
    """Each owner's host rows: request i uses i % 3 + 1 blocks."""
    return {
        n: [[100 * k + 10 * i + j for j in range(i % 3 + 1)] for i in range(live)]
        for k, n in enumerate(OWNERS)
    }


def _md(rows, slots=32, width=16, plant=None):
    """The forward context's metadata: each owner's table laid flat at the
    request slots and width, as the metadata builder uploads it."""
    md = {}
    for n, rr in rows.items():
        t = np.zeros((slots, width), np.int32)
        for i, r in enumerate(rr):
            t[i, : len(r)] = r
        if plant is not None and plant[0] == n:
            t[plant[1], plant[2]] += 1
        md[n] = SimpleNamespace(
            block_tables=torch.from_numpy(t.reshape(-1)),
            seq_lens=torch.ones(slots, dtype=torch.int32),
        )
    return md


@pytest.fixture
def guarded(monkeypatch):
    """A dual-program process with the guard at 11 live: its runner holds the
    owners' host tables in KV cache groups 0-2 and the forward context the
    device tables (``state["plant"]``: (owner, request, entry) one off)."""
    import vllm.forward_context as fc

    monkeypatch.setenv("VLLM_TPU_W0_OPERAND_GUARD", "11")
    state = {"plant": None}
    d = _dual()
    for w in d.programs:
        w.owners = SimpleNamespace(names=OWNERS)
    orig = w0_step.DualW0.decide

    def decide(self, runner, so, n):
        live = len(so.num_scheduled_tokens)
        rows = _rows(live)
        runner.input_batch.block_table = [_Table(rows[o]) for o in OWNERS]
        runner.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=[o]) for o in OWNERS]
        )
        md = _md(rows, plant=state["plant"])
        monkeypatch.setattr(
            fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
        )
        for w in self.programs:
            w._runner = runner
        return orig(self, runner, so, n)

    monkeypatch.setattr(w0_step.DualW0, "decide", decide)
    return d, state


def _kw(live):
    return {
        "context_lens": torch.full((32,), 100, dtype=torch.int32),
        "valid_tokens": torch.tensor([1] * (4 * live) + [0] * (128 - 4 * live)),
    }


def _guarded_step(d, live, seq, monkeypatch):
    kw = _kw(live)
    orig = w0_step.W0.try_forward

    def try_forward(self, runner, i, p, e, it, model_kwargs=None):
        return orig(self, runner, i, p, e, it, kw)

    monkeypatch.setattr(w0_step.W0, "try_forward", try_forward)
    return _step(d, live, ("serve", seq, 32))


def test_guard_serves_equal_operands_and_declines_a_planted_entry(
    guarded, monkeypatch, caplog
):
    """Equal device and host rows: the 10-live step is served and the guard
    counted. A device entry one off on this rank: every rank leaves the step
    to stock (stock:operands), the line names the owner, request and entry,
    and the report reads declined: the core counts it and stays armed.
    Control: the same plant at 12 live (over the knob) is served unguarded."""
    d, state = guarded
    hit, _, rep = _guarded_step(d, 10, 1, monkeypatch)
    assert hit and rep.declined is None and d.small.guard.steps == 1
    state["plant"] = ("grp0", 4, 1)
    with caplog.at_level(logging.WARNING):
        hit, _, rep = _guarded_step(d, 10, 2, monkeypatch)
    assert not hit and not rep.ran and rep.declined == "operands"
    assert d.small.counts["serving"] == {"served": 1, "stock:operands": 1}
    assert (
        "grp0 (group 1): 1 entries, first request 4 entry 1 device 142 host 141"
        in caplog.text
    )
    assert "W0 stays on" in caplog.text
    core = w0_core.Core(Schedule(first=0, every=0, readback=0), programs=DUAL)
    core.armed, core.capacity = True, {32: lambda c: "", 64: lambda c: ""}
    so = SimpleNamespace(w0=("serve", 2, 32))
    assert core.before(None, so, SimpleNamespace(w0=rep.finish())) is None
    assert core.off is None and core.decisions == {"declined:operands:32": 1}
    hit, _, rep = _guarded_step(d, 12, 3, monkeypatch)
    assert hit and d.small.guard.steps == 2


def test_guard_declines_when_ranks_digests_differ(guarded, monkeypatch, caplog):
    """Every rank's rows equal its host rows but another rank's digest
    differs (its device contexts): the step goes to stock with the digests
    named by rank. Control: equal digests serve."""
    d, _ = guarded
    d.small.tp = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=None)

    def gather(value, group, world, other="ffffffffffffffff"):
        import json

        theirs = dict(json.loads(value), digest=other)
        return [value, json.dumps(theirs)]

    monkeypatch.setattr(w0_check, "gather_strings", gather)
    with caplog.at_level(logging.WARNING):
        hit, _, rep = _guarded_step(d, 9, 1, monkeypatch)
    assert not hit and rep is not None and rep.declined == "operands"
    assert "device rows equal the host rows on every rank; digests by rank {" in (
        caplog.text
    )
    monkeypatch.setattr(
        w0_check, "gather_strings", lambda value, group, world: [value, value]
    )
    hit, _, _ = _guarded_step(d, 9, 2, monkeypatch)
    assert hit
