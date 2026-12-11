# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_DIRECT_DISPATCH: a direct call returns and writes what the
torch.compile call does, and every input dynamo's guards reject goes back
through torch.compile."""

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

from vllm_torchtpu.runner import direct_dispatch

SCALE = 2


def _backend():
    """AOT autograd with input mutations left to the runtime epilogue, as the
    TPU backend builds it."""
    return aot_autograd(
        fw_compiler=lambda gm, _: make_boxed_func(gm.forward),
        keep_inference_input_mutations=False,
    )


@pytest.fixture(autouse=True)
def fresh():
    torch._dynamo.reset()
    direct_dispatch.STATS.clear()
    with torch.no_grad():
        yield
    torch._dynamo.reset()


def _step(x, buf, counter):
    buf.add_(x)
    counter.add_(1)
    return buf * SCALE + x


def _scaled(x):
    return x * SCALE


def _compiled(fn):
    return torch.compile(fn, backend=_backend(), fullgraph=True, dynamic=False)


def _run(fn, steps, width=8):
    buf = torch.zeros(4, width)
    counter = torch.zeros(1, dtype=torch.int64)
    outs = [fn(torch.full((4, width), float(k + 1)), buf, counter) for k in range(steps)]
    return outs, buf, counter


def test_direct_calls_equal_compiled_calls():
    direct = direct_dispatch.site("step", mode="1")(_compiled(_step))
    outs_d, buf_d, cnt_d = _run(direct, 12)
    stats = direct_dispatch.STATS["step"]
    assert stats[0] == 11 and stats[1] == 1
    torch._dynamo.reset()
    outs_c, buf_c, cnt_c = _run(_compiled(_step), 12)
    for a, b in zip(outs_d, outs_c):
        assert torch.equal(a, b)
    assert torch.equal(buf_d, buf_c) and torch.equal(cnt_d, cnt_c)
    assert int(cnt_d) == 12


def test_shape_change_goes_through_dynamo():
    direct = direct_dispatch.site("step", mode="1")(_compiled(_step))
    _run(direct, 3)
    outs, buf, _ = _run(direct, 3, width=16)
    stats = direct_dispatch.STATS["step"]
    assert stats[1] == 2 and stats[0] == 4
    assert torch.equal(outs[-1], buf * SCALE + 3)


def test_dtype_change_at_same_shape_goes_through_dynamo():
    direct = direct_dispatch.site("scaled", mode="1")(_compiled(_scaled))
    x = torch.arange(8, dtype=torch.float32)
    direct(x)
    direct(x)
    y = direct(torch.arange(8, dtype=torch.int64))
    assert direct_dispatch.STATS["scaled"] == [1, 2, 0]
    assert y.dtype == torch.int64 and torch.equal(y, torch.arange(8) * SCALE)


def test_grad_mode_change_goes_through_dynamo():
    direct = direct_dispatch.site("scaled", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    direct(x)
    with torch.enable_grad():
        direct(x)
    assert direct_dispatch.STATS["scaled"][1] == 2


def test_guarded_global_change_is_refused(monkeypatch):
    """A Python value the graph read (a guarded global) changes while every
    tensor stays the same: the direct path must not run the stale graph."""
    direct = direct_dispatch.site("scaled", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    assert torch.equal(direct(x), x * 2)
    assert torch.equal(direct(x), x * 2)
    monkeypatch.setattr(__import__(__name__), "SCALE", 5)
    assert torch.equal(direct(x), x * 5)
    assert direct_dispatch.STATS["scaled"] == [1, 2, 0]


def test_planted_unguarded_dispatch_runs_the_stale_graph(monkeypatch):
    """Positive control: with the guard check dropped (``fault``) the same
    change returns the old graph's result, so the test above can fail."""
    direct = direct_dispatch.site("scaled", mode="fault")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    monkeypatch.setattr(__import__(__name__), "SCALE", 5)
    assert torch.equal(direct(x), x * 2)


def test_module_method_reads_parameters_at_call_time():
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = torch.nn.Linear(8, 16)

        @direct_dispatch.site("head", mode="1")
        @torch.compile(backend=_backend(), fullgraph=True, dynamic=False)
        def propose(self, hidden):
            return self.lm(hidden).argmax(dim=-1).to(torch.int32)

    m = Head()
    h = torch.randn(4, 8)
    m.propose(h)
    first = m.propose(h)
    m.lm.weight.mul_(-1)
    m.lm.bias.zero_()
    flipped = m.propose(h)
    assert torch.equal(flipped, (h @ m.lm.weight.T).argmax(dim=-1).to(torch.int32))
    assert not torch.equal(first, flipped)
    assert direct_dispatch.STATS["head"][0] == 2


def test_keyword_arguments_go_through_dynamo():
    direct = direct_dispatch.site("scaled", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    direct(x=x)
    assert direct_dispatch.STATS["scaled"] == [0, 2, 0]


def test_check_mode_counts_no_ambiguity():
    direct = direct_dispatch.site("step", mode="check")(_compiled(_step))
    _run(direct, 4)
    _run(direct, 4, width=16)
    _run(direct, 4)
    assert direct_dispatch.STATS["step"][2] == 0


def test_off_returns_the_compiled_callable(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_DIRECT_DISPATCH", raising=False)
    compiled = _compiled(_scaled)
    assert direct_dispatch.site("scaled")(compiled) is compiled
