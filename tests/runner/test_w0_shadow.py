# SPDX-License-Identifier: Apache-2.0
"""q38 W0: one shadow step end to end on CPU (runner/w0_step.py
``_shadow_step`` with the save and swap bodies, the pool kernels in interpret
mode, and a fake program and stock program writing a small int32 pool)."""

import contextlib
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm_torchtpu.runner.w0_check import Schedule

from vllm_torchtpu.kernels import q38_w0_pool as kp
from vllm_torchtpu.runner import w0_step

PAGES, ROWS, WIDTH = 40, 16, 128
REGIONS = ((0, 8), (8, 10), (10, 16))
REQS, K = 4, 3
W = K + 1
T = REQS * W
LAYERS = ("g1", "g2")


def _j(t):
    return jnp.asarray(t.numpy())


def _t(a):
    return torch.from_numpy(np.array(a))


def fake_gather(pool, buf, pages, rows):
    return _t(
        kp.gather_spans_local(
            _j(pool), _j(buf), _j(pages), _j(rows), span_rows=ROWS, interpret=True
        )
    )


def fake_swap(pool, buf, pages, rows):
    p, b = kp.swap_spans_local(
        _j(pool), _j(buf), _j(pages), _j(rows), span_rows=ROWS, interpret=True
    )
    return _t(p), _t(b)


def fake_compare(pool, buf, pages):
    return _t(
        kp.compare_spans_local(
            _j(pool),
            _j(buf),
            _j(pages),
            _j(torch.zeros_like(pages)),
            span_rows=ROWS,
            regions=REGIONS,
            interpret=True,
        )
    )


def _page_state(page, plant=False):
    rng = np.random.default_rng(1000 + page)
    v = rng.standard_normal((ROWS, WIDTH)).astype(np.float32)
    if plant:
        v[1, 2] += 0.5
    return torch.from_numpy(v.view(np.int32))


def _rows(x):
    mixed = x.reshape(T, 4, -1).mean(1)
    return mixed, x.clone()


class Fixture:
    def __init__(self, pages, live=3):
        rng = np.random.default_rng(0)
        self.pool0 = torch.from_numpy(
            rng.standard_normal((PAGES, ROWS, WIDTH)).astype(np.float32).view(np.int32)
        )
        self.pool = self.pool0.clone()
        self.pages = pages  # [layers][requests]
        self.live = live
        self.x = torch.from_numpy(rng.standard_normal((T, 32)).astype(np.float32))
        self.md = {
            name: SimpleNamespace(
                mamba_state_indices=torch.tensor(pages[i], dtype=torch.int32),
                mamba_slot_read_offsets=torch.zeros(PAGES, dtype=torch.int32),
            )
            for i, name in enumerate(LAYERS)
        }
        self.live_pages = [p for layer in pages for p in layer[:live]]  # the write set

    def step(self, input_ids, positions, kw, plant, om, ost, sink):
        """The program: writes every live (layer, request) page, the rows and
        the sink through the buffers it is given."""
        planted = int(plant[0]) >= 0
        x = self.x.clone()
        if planted:
            x[0] = -x[0]
        for i, p in enumerate(self.live_pages):
            self.pool[p] = _page_state(p, plant=planted and i == 0)
        mixed, streams = _rows(x)
        om.copy_(mixed)
        ost.copy_(streams)
        sink.fill_(7)
        return om, ost, self.x.clone(), torch.ones(1)

    def stock(self, x, input_ids, positions, **kw):
        for p in self.live_pages:
            self.pool[p] = _page_state(p)
        self.sink.fill_(7)
        return _rows(x)


def _w0(f: Fixture, schedule):
    w = object.__new__(w0_step.W0)
    w.mode = "shadow"
    w.schedule = schedule
    w.k = K
    w.shadows = 0
    w.verdicts = []
    w.tp = None
    w.pool = f.pool
    w.save_buf = torch.zeros((len(LAYERS) * REQS, ROWS, WIDTH), dtype=torch.int32)
    w.gdn_prefixes = list(LAYERS)
    w.rows_bufs = {"shadow": (torch.zeros(T, 32 // 4), torch.zeros(T, 32))}
    w.shadow_sink = torch.zeros(T + 1, 5, dtype=torch.int32)
    w.sink = torch.zeros(T + 1, 5, dtype=torch.int32)
    f.sink = w.sink
    w.plant_on = torch.tensor([0], dtype=torch.int32)
    w.plant_off = torch.tensor([-1], dtype=torch.int32)
    kw = dict(window=W, requests=REQS)
    w.save_program = lambda pool, buf, *a: w0_step.save_body(
        fake_gather, pool, buf, *a, **kw
    )
    w.swap_program = lambda pool, buf, pages: w0_step.swap_body(
        fake_swap, pool, buf, pages
    )
    w.compare_program = fake_compare
    w.top1_program = lambda a, b: (a.argmax(-1), b.argmax(-1))
    w.clone_rows_program = lambda a, b, c: (a.clone(), b.clone(), c.clone())
    w.clone_sink_program = lambda s: s.clone()
    w._step = f.step
    w.stock_model = f.stock
    w._contexts = lambda runner, tag: contextlib.nullcontext()
    return w


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(w0_step.w0_check, "GDN_REGION_BOUNDS", (1e-6, 1e-6, 1e-6))
    yield fc


def _run(f, w, monkeypatch, fc):
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=f.md)
    )
    layer1 = SimpleNamespace(ple="ple")
    runner = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(layers=[None, layer1]))
    )
    valid = torch.zeros(T, dtype=torch.bool)
    valid[: f.live * W] = True
    kw = {"context_lens": torch.full((REQS,), 50), "valid_tokens": valid}
    d = w0_step.Pending("E", None, f.live, "serving", [50] * f.live)
    out = w._shadow_step(runner, torch.zeros(T), torch.arange(T), kw, d)
    assert layer1.ple == "ple"  # held off only while the stock program ran
    return out


PAGES_OK = [[3, 5, 7, 30], [9, 11, 13, 31]]


def test_shadow_step_passes_restores_and_serves_stock(monkeypatch, _cpu):
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    out = _run(f, w, monkeypatch, _cpu)
    mixed_s, streams_s = out
    assert torch.equal(mixed_s, _rows(f.x)[0])
    assert w.verdicts == [(1, True, False)]
    # Written pages hold stock's bytes; every other page is as it was,
    # including the pad requests' pages (30, 31) and page 0.
    want = f.pool0.clone()
    for p in f.live_pages:
        want[p] = _page_state(p)
    assert torch.equal(f.pool, want)


def test_planted_shadow_step_fails_and_leaves_the_pool_stock(monkeypatch, _cpu):
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule(plant=1))
    _run(f, w, monkeypatch, _cpu)
    assert w.verdicts == [(1, False, True)]  # PLANT CAUGHT
    want = f.pool0.clone()
    for p in f.live_pages:
        want[p] = _page_state(p)
    assert torch.equal(f.pool, want)


def test_shadow_step_refuses_duplicate_pages(monkeypatch, _cpu):
    f = Fixture([[3, 5, 3, 30], [9, 11, 13, 31]])
    w = _w0(f, Schedule())
    assert _run(f, w, monkeypatch, _cpu) is None
    assert torch.equal(f.pool, f.pool0)
