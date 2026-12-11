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
    direct = direct_dispatch.site("glue_assemble", mode="1")(_compiled(_step))
    outs_d, buf_d, cnt_d = _run(direct, 12)
    stats = direct_dispatch.STATS["glue_assemble"]
    assert stats[0] == 11 and stats[1] == 1
    torch._dynamo.reset()
    outs_c, buf_c, cnt_c = _run(_compiled(_step), 12)
    for a, b in zip(outs_d, outs_c):
        assert torch.equal(a, b)
    assert torch.equal(buf_d, buf_c) and torch.equal(cnt_d, cnt_c)
    assert int(cnt_d) == 12


def test_shape_change_goes_through_dynamo():
    direct = direct_dispatch.site("glue_assemble", mode="1")(_compiled(_step))
    _run(direct, 3)
    outs, buf, _ = _run(direct, 3, width=16)
    stats = direct_dispatch.STATS["glue_assemble"]
    assert stats[1] == 2 and stats[0] == 4
    assert torch.equal(outs[-1], buf * SCALE + 3)


def test_dtype_change_at_same_shape_goes_through_dynamo():
    direct = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.arange(8, dtype=torch.float32)
    direct(x)
    direct(x)
    y = direct(torch.arange(8, dtype=torch.int64))
    assert direct_dispatch.STATS["glue_pre"] == [1, 2, 0, 0, 0, 0, 0, 0]
    assert y.dtype == torch.int64 and torch.equal(y, torch.arange(8) * SCALE)


def test_grad_mode_change_goes_through_dynamo():
    direct = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    direct(x)
    with torch.enable_grad():
        direct(x)
    assert direct_dispatch.STATS["glue_pre"][1] == 2


def test_guarded_global_change_is_refused(monkeypatch):
    """A Python value the graph read (a guarded global) changes while every
    tensor stays the same: the direct path must not run the stale graph."""
    direct = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    assert torch.equal(direct(x), x * 2)
    assert torch.equal(direct(x), x * 2)
    monkeypatch.setattr(__import__(__name__), "SCALE", 5)
    assert torch.equal(direct(x), x * 5)
    assert direct_dispatch.STATS["glue_pre"] == [1, 2, 0, 0, 0, 0, 0, 0]


def test_planted_unguarded_dispatch_runs_the_stale_graph(monkeypatch):
    """Positive control: with the guard check dropped (``fault``) the same
    change returns the old graph's result, so the test above can fail."""
    direct = direct_dispatch.site("glue_pre", mode="fault")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    monkeypatch.setattr(__import__(__name__), "SCALE", 5)
    assert torch.equal(direct(x), x * 2)


def test_module_method_reads_parameters_at_call_time():
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = torch.nn.Linear(8, 16)

        @direct_dispatch.site("draft_propose_token", mode="1")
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
    assert direct_dispatch.STATS["draft_propose_token"][0] == 2


def _mixed(a, b, scale=2, *, shift, bias=1):
    return a * scale + b + shift + bias


def test_keyword_only_and_default_arguments_bind():
    direct = direct_dispatch.site("fused_step_inputs", mode="1")(_compiled(_mixed))
    a, b = torch.ones(4), torch.arange(4.0)
    want = a * 2 + b + 5 + 1
    assert torch.equal(direct(a, b, shift=5), want)
    assert torch.equal(direct(a, b, shift=5), want)
    assert torch.equal(direct(a, b=b, shift=5), want)
    assert torch.equal(direct(a, b, 2, shift=5, bias=1), want)
    assert direct_dispatch.STATS["fused_step_inputs"][:2] == [3, 1]
    # A different value for a Python int argument the graph read: guards refuse.
    assert torch.equal(direct(a, b, shift=7), a * 2 + b + 7 + 1)
    assert direct_dispatch.STATS["fused_step_inputs"][1] == 2


def test_unbindable_call_goes_through_torch_compile():
    direct = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    direct(x)
    with pytest.raises(TypeError):
        direct(x, y=x)
    assert direct_dispatch.STATS["glue_pre"][0] == 0


def _alternate(direct, rounds):
    """Steps that switch between two compiled shapes, as row buckets do."""
    outs = []
    for k in range(rounds):
        outs += _run(direct, 3, width=8 if k % 2 == 0 else 16)[0]
    return outs


def test_check_mode_agrees_with_dynamo():
    direct = direct_dispatch.site("glue_assemble", mode="check")(_compiled(_step))
    outs = _alternate(direct, 6)
    stats = direct_dispatch.STATS["glue_assemble"]
    assert stats[3] > 10 and stats[4] == 0 and stats[0] == 0 and stats[2] == 0
    torch._dynamo.reset()
    plain = _alternate(_compiled(_step), 6)
    assert all(torch.equal(a, b) for a, b in zip(outs, plain))


def test_check_mode_planted_control_fires():
    """The planted control (the most recent entry, no guard check) differs from
    dynamo's entry at every switch of shapes, on the same calls."""
    direct = direct_dispatch.site("glue_assemble", mode="check")(_compiled(_step))
    _alternate(direct, 6)
    stats = direct_dispatch.STATS["glue_assemble"]
    assert stats[5] >= 4 and stats[4] == 0


def test_direct_mode_alternating_shapes():
    direct = direct_dispatch.site("glue_assemble", mode="1")(_compiled(_step))
    outs = _alternate(direct, 6)
    stats = direct_dispatch.STATS["glue_assemble"]
    assert stats[1] == 2 and stats[0] == 16 and stats[2] == 0
    torch._dynamo.reset()
    plain = _alternate(_compiled(_step), 6)
    assert all(torch.equal(a, b) for a, b in zip(outs, plain))


def test_unlisted_site_is_rejected():
    with pytest.raises(ValueError):
        direct_dispatch.site("prefill_forward", mode="1")(_compiled(_scaled))


def _registered_under_grad(label, mode):
    """A site registered under enable_grad on a requires_grad=False input, with
    one direct hit when the mode checks guards."""
    direct = direct_dispatch.site(label, mode=mode)(_compiled(_scaled))
    x = torch.ones(8)
    with torch.enable_grad():
        direct(x)
        y = direct(x)
    assert direct_dispatch.STATS[label][:2] == [1, 1]
    assert y.grad_fn is None
    return direct, x


def test_planted_grad_mode_flip_is_refused():
    direct, x = _registered_under_grad("verify_candidates", "1")
    direct(x)
    assert direct_dispatch.STATS["verify_candidates"][:2] == [1, 2]
    direct(x)
    assert direct_dispatch.STATS["verify_candidates"][:2] == [2, 2]


def test_planted_requires_grad_input_is_refused():
    direct, _ = _registered_under_grad("draft_propose_token", "1")
    w = torch.ones(8, requires_grad=True)
    with torch.enable_grad():
        y = direct(w)
        assert direct_dispatch.STATS["draft_propose_token"][:2] == [1, 2]
        assert y.grad_fn is not None
        y.sum().backward()
    assert torch.equal(w.grad, torch.full((8,), float(SCALE)))


def test_fault_mode_misdispatches_both_planted_cases():
    """With the guard check dropped, the grad-enabled entry runs under no_grad
    and on a requires_grad=True input, which loses its autograd graph."""
    direct, x = _registered_under_grad("async_seed_inputs", "fault")
    direct(x)
    assert direct_dispatch.STATS["async_seed_inputs"][:2] == [2, 1]
    w = torch.ones(8, requires_grad=True)
    with torch.enable_grad():
        y = direct(w)
    assert direct_dispatch.STATS["async_seed_inputs"][:2] == [3, 1]
    assert y.grad_fn is None


def test_grad_enabled_and_no_grad_entries_both_dispatch_direct():
    direct = direct_dispatch.site("glue_pre", mode="1")(_compiled(_scaled))
    x = torch.ones(8)
    for _ in range(3):
        with torch.enable_grad():
            direct(x)
        direct(x)
    assert direct_dispatch.STATS["glue_pre"][:2] == [4, 2]


def test_check_mode_grad_flip_control_is_refused():
    """Calls alternate grad modes: dynamo's entry and the chosen one agree, and
    the chosen entry's guards refuse it under the opposite grad mode on every
    checked call that chose an entry."""
    direct = direct_dispatch.site("draft_propose_token", mode="check")(_compiled(_step))
    buf = torch.zeros(4, 8)
    counter = torch.zeros(1, dtype=torch.int64)
    for k in range(12):
        with torch.set_grad_enabled(k % 2 == 0):
            direct(torch.full((4, 8), float(k)), buf, counter)
    stats = direct_dispatch.STATS["draft_propose_token"]
    assert stats[3] == 11 and stats[4] == 0
    assert stats[6] == 10 and stats[7] == 0
    assert stats[5] == 11


def test_off_returns_the_compiled_callable(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_DIRECT_DISPATCH", raising=False)
    compiled = _compiled(_scaled)
    assert direct_dispatch.site("glue_pre")(compiled) is compiled
