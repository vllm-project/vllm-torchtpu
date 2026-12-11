# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_AOT_TIMING: the timed AOT runtime wrapper and mutation epilogue
return what the untimed ones return, write what they write, and charge each
call to its host phase and call site."""

import logging

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

from vllm_torchtpu.runner import aot_timing, host_phases


def _backend():
    """AOT autograd with input mutations left to the runtime epilogue, as the
    TPU backend builds it (keep_inference_input_mutations=False)."""
    return aot_autograd(
        fw_compiler=lambda gm, _: make_boxed_func(gm.forward),
        keep_inference_input_mutations=False,
    )


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_HOST_PHASES", "2")
    monkeypatch.setattr(host_phases, "_EVERY", 2)
    monkeypatch.setattr(host_phases, "_last", None)
    monkeypatch.setattr(host_phases, "_steps", 0)
    torch._dynamo.reset()
    aot_timing.install(0)
    assert aot_timing._installed
    yield
    aot_timing.uninstall_for_test()
    torch._dynamo.reset()


def _step_fn(x, buf, counter):
    buf.add_(x)
    counter.add_(1)
    return buf * 2 + x


def _run(fn, steps):
    """Calls fn over steps, each between two host phase marks; returns the
    outputs and the final buffers."""
    buf = torch.zeros(4, 8)
    counter = torch.zeros(1, dtype=torch.int64)
    outs = []
    for k in range(steps):
        host_phases.begin_step()
        host_phases.mark("prep")
        x = torch.full((4, 8), float(k + 1))
        outs.append(fn(x, buf, counter))
        host_phases.mark("fwd")
    return outs, buf, counter


def test_timed_calls_equal_untimed(timing):
    timed = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    outs_t, buf_t, cnt_t = _run(timed, 5)
    aot_timing.uninstall_for_test()
    torch._dynamo.reset()
    plain = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    outs_p, buf_p, cnt_p = _run(plain, 5)
    for a, b in zip(outs_t, outs_p):
        assert torch.equal(a, b)
    assert torch.equal(buf_t, buf_p) and torch.equal(cnt_t, cnt_p)
    assert int(cnt_t) == 5


def test_calls_charged_to_phase_and_site(timing, caplog):
    fn = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    with caplog.at_level(logging.INFO):
        _run(fn, 5)
    sites = [s for s in aot_timing._sites if s[0]]
    assert len(sites) == 1
    site = sites[0]
    assert site[0] == 5 and site[1] > 0 and 0 < site[2] <= site[1]
    assert "_step_fn@test_aot_timing.py" in aot_timing._label(site[3])
    info = site[5]
    assert info[1] == 2
    shapes = sorted(m[0] for m in info[2])
    assert shapes == [(1,), (4, 8)]
    assert [m[4] for m in info[2]] == [m[4] for m in info[3]]
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "AOTTIME rank=0 steps=2" in text and "fwd=1.00/" in text
    assert "prep=" not in text.split("AOTTIME")[1].split("||")[0]
    assert "AOTSITE rank=0 site=_step_fn@test_aot_timing.py" in text
    assert "muts=2 [" in text and ":same" in text


def test_whole_call_timer(timing, caplog):
    import time

    assert aot_timing.CALLS_ON
    with caplog.at_level(logging.INFO):
        host_phases.begin_step()
        aot_timing.call_done("w0_step_model_8-slot", time.perf_counter_ns() - 5000)
        host_phases.begin_step()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "(whole call=calls a step/us a call) w0_step_model_8-slot=0.50/" in text
    aot_timing.uninstall_for_test()
    assert not aot_timing.CALLS_ON


def test_planted_mutation_drop_is_seen(timing):
    """Control: a wrapper that skipped the epilogue would leave the buffers
    unwritten; the timed one writes them on every call."""
    fn = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    _, buf, counter = _run(fn, 3)
    assert int(counter) == 3
    assert torch.equal(buf, torch.full((4, 8), 6.0))


def test_timed_decorator_counts_whole_calls(timing, monkeypatch, caplog):
    monkeypatch.setenv("VLLM_TPU_AOT_TIMING", "1")
    compiled = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    fn = aot_timing.timed("step_fn")(compiled)
    assert fn is not compiled and fn.__name__ == compiled.__name__
    with caplog.at_level(logging.INFO):
        outs, buf, counter = _run(fn, 4)
        host_phases.begin_step()
    assert int(counter) == 4 and torch.equal(buf, torch.full((4, 8), 10.0))
    assert torch.equal(outs[-1], buf * 2 + 4)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "(whole call=calls a step/us a call) step_fn=1.00/" in text


def test_timed_is_identity_without_the_knob(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_AOT_TIMING", raising=False)
    compiled = torch.compile(_step_fn, backend=_backend(), fullgraph=True)
    assert aot_timing.timed("step_fn")(compiled) is compiled


def test_other_thread_whole_calls_not_counted(timing):
    import threading
    import time

    t = threading.Thread(target=aot_timing.call_done, args=("x", time.perf_counter_ns()))
    t.start()
    t.join()
    assert "x" not in aot_timing._calls


def test_cpu_time_by_phase(timing, caplog):
    def spin(us):
        import time

        end = time.perf_counter_ns() + us * 1000
        while time.perf_counter_ns() < end:
            pass

    with caplog.at_level(logging.INFO):
        for _ in range(4):
            host_phases.begin_step()
            spin(200)
            host_phases.mark("busy")
            host_phases.mark("empty")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("AOTCPU")]
    assert lines and lines[-1].startswith("AOTCPU rank=0 steps=4 cpu_us=")
    fields = dict(f.split("=") for f in lines[-1].split(") ")[1].split())
    assert int(fields["busy"]) >= 150 and int(fields["busy"]) > int(fields["empty"])
