# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise the folded pipeline using four workers and rendezvous sends."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed import glm_loop_pp as pp


@pytest.fixture
def column(monkeypatch):
    local = threading.local()
    # Nonconsecutive engine peers make sending to a stage number fail.
    peers = [1, 3, 5, 7]
    monkeypatch.setattr(
        pp,
        "in_slice_pipeline_group",
        lambda: SimpleNamespace(rank_in_group=local.stage, ranks=peers),
    )
    monkeypatch.setattr(pp, "synchronize_tensors", lambda xs, wait=True: None)
    monkeypatch.setattr(
        torch,
        "tpu",
        SimpleNamespace(
            Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None)
        ),
        raising=False,
    )
    return local, peers


@pytest.mark.parametrize("depth", [1, 2])
def test_folded_round_trip(monkeypatch, column, depth):
    local, peers = column
    inboxes = {(s, d): queue.Queue() for s in peers for d in peers}
    senders = {}

    def send(link, tag, tensors):
        ack = threading.Event()
        src = senders[link]
        inboxes[src, link.peer].put((src, tag, tensors, ack))
        assert ack.wait(5)

    def receive(link, tag, rows):
        peer, sent_tag, packet, ack = inboxes[link.peer, peers[local.stage]].get(
            timeout=5
        )
        assert (peer, sent_tag) == (link.peer, tag)
        assert all(t.shape[0] == rows for t in packet)
        ack.set()
        return packet

    monkeypatch.setattr(pp.IciLink, "send", send)
    monkeypatch.setattr(pp.IciLink, "receive", receive)

    def run(stage):
        local.stage = stage
        link = pp.GlmLoopHandoff(torch.device("cpu"), 1024, 8, 4, torch.bfloat16, depth)
        for hop in link.links.values():
            senders[hop] = peers[stage]
        for n, rows in enumerate((16, 1024, 16, 1024)):
            # Warmup, then two different steps with an idle gap.
            if stage and n == 1:
                link.begin_step([1024, 16])
            if n == 3:
                link.drain()
                if stage:
                    link.begin_step([])
                    link.begin_step([1024])

            def value(x, width=8, n=n, rows=rows):
                return torch.full((rows, width), n * 10 + x, dtype=torch.bfloat16)

            zeros = torch.zeros_like(value(0))
            inp = link.start_forward(rows)
            with pytest.raises(RuntimeError):
                link.start_forward(rows)
            if stage == 0:
                assert inp is None
                link.end_forward(dict(hidden_states=value(0), residual=zeros), rows)
            elif stage in (1, 2):
                assert torch.equal(inp["hidden_states"], value(stage - 1))
                topk = torch.full((rows, 4), 26 + n, dtype=torch.int32)
                if stage == 2:
                    assert torch.equal(inp["topk_indices"], topk)
                first = IntermediateTensors(
                    dict(
                        hidden_states=value(stage),
                        residual=zeros,
                        cycle_input=value(5),
                        beta=value(6, 1),
                        boundary_topk=topk,
                    )
                )
                second = link.exchange(first)
                assert torch.equal(second["hidden_states"], value(stage + 1))
                assert torch.equal(second["cycle_input"], value(4 + stage))
                beta = value(5 + stage, 1)
                assert torch.equal(second["beta"], beta if stage == 1 else beta[:, 0])
                link.end_forward(
                    dict(
                        hidden_states=second["hidden_states"],
                        residual=torch.ones_like(zeros),
                        cycle_input=value(6),
                        beta=value(7, 1),
                    ),
                    rows,
                )
            else:
                assert torch.equal(inp["hidden_states"], value(4))
                link.end_forward(None, rows, output=inp["hidden_states"])
            assert link.rows == 0
        link.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert all(q.empty() for q in inboxes.values())


def test_next_step_posts_before_previous_tail_releases_topk(monkeypatch, column):
    local, _ = column
    local.stage = 2
    held, release, started = (threading.Event() for _ in range(3))
    received, sent = [], []

    def receive(link, tag, rows):
        received.append((len(link.specs), rows))
        return tuple(
            torch.full((rows, *shape), rows, dtype=dtype) for shape, dtype in link.specs
        )

    def wait_device():
        held.set()
        assert release.wait(5)

    event = SimpleNamespace(record=lambda: None, synchronize=wait_device)
    monkeypatch.setattr(torch.tpu, "Event", lambda: event)
    monkeypatch.setattr(pp.IciLink, "receive", receive)
    monkeypatch.setattr(pp.IciLink, "send", lambda link, *args: sent.append(link.peer))
    link = pp.GlmLoopHandoff(torch.device("cpu"), 1024, 8, 4, torch.float32, depth=2)

    def start_next():
        started.set()
        return link.start_forward(1024)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            link.begin_step([16])
            first = link.start_forward(16)
            assert first is not None
            second = link.exchange(first)
            link.end_forward(second.tensors, 16)
            assert held.wait(5)
            link.begin_step([1024])
            assert received == [(2, 16), (3, 16), (2, 1024)]
            assert sent == [3]
            future = pool.submit(start_next)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.05)
        finally:
            release.set()
        inputs = future.result(timeout=5)
        assert sent == [3, 7]
        assert inputs is not None
        assert torch.all(inputs["topk_indices"] == 1024)
    with pytest.raises(RuntimeError, match="unfinished step"):
        link.close()


def test_last_stage_needs_output_and_waits_for_fence(monkeypatch, column):
    local, _ = column
    local.stage = 3
    fences = []
    event = SimpleNamespace(
        record=lambda: fences.append("record"),
        synchronize=lambda: fences.append("wait"),
    )
    monkeypatch.setattr(torch.tpu, "Event", lambda: event)
    x = torch.zeros(16, 8)
    monkeypatch.setattr(pp.IciLink, "receive", lambda *args: (x,))
    link = pp.GlmLoopHandoff(torch.device("cpu"), 16, 8, 4, torch.float32, depth=2)
    link.begin_step([16])
    link.start_forward(16)
    with pytest.raises(RuntimeError, match="final output"):
        link.end_forward(None, 16)
    link.end_forward(None, 16, output=x)
    link.drain()
    assert fences == ["record", "wait"]
    with pytest.raises(RuntimeError, match="plan"):
        link.start_forward(16)
    link.close()


def test_step_guards_and_async_send_failure(monkeypatch, column):
    local, _ = column
    local.stage = 0

    def fail(*args):
        raise RuntimeError("send failed")

    monkeypatch.setattr(pp.IciLink, "send", fail)
    with pytest.raises(ValueError, match="depth"):
        pp.GlmLoopHandoff(torch.device("cpu"), 16, 8, 4, torch.float32, depth=3)
    link = pp.GlmLoopHandoff(torch.device("cpu"), 16, 8, 4, torch.float32, depth=2)
    link.begin_step([16])
    with pytest.raises(RuntimeError, match="unfinished"):
        link.begin_step([16])
    with pytest.raises(RuntimeError, match="plan"):
        link.start_forward(8)
    link.start_forward(16)
    x = torch.ones(16, 8)
    link.end_forward({"hidden_states": x, "residual": x}, 16)
    with pytest.raises(RuntimeError, match="send failed"):
        link.drain()
    with pytest.raises(RuntimeError, match="send failed"):
        link.close()
    link.close()
    with pytest.raises(RuntimeError):
        link.start_forward(16)


def test_folded_pingpong_interleaved_round_trip(monkeypatch, column):
    """Stages 1 and 2 interleave microbatches in strict per-peer FIFO ICI order."""
    local, peers = column
    # Strict per-(src, dst) FIFO queues mirror TPU ICI ordering across hops 1 & 3.
    inboxes = {(s, d): queue.Queue() for s in peers for d in peers}
    senders = {}
    observed_max_recvs = {}

    def send(link, tag, tensors):
        ack = threading.Event()
        src = senders[link]
        inboxes[src, link.peer].put((src, tag, tensors, ack))
        assert ack.wait(5)

    def receive(link, tag, rows):
        peer, sent_tag, packet, ack = inboxes[link.peer, peers[local.stage]].get(
            timeout=5
        )
        assert (peer, sent_tag) == (link.peer, tag)
        assert all(t.shape[0] == rows for t in packet)
        ack.set()
        return packet

    monkeypatch.setattr(pp.IciLink, "send", send)
    monkeypatch.setattr(pp.IciLink, "receive", receive)

    schedule = (1024, 16, 1024, 1024, 16)

    def run(stage):
        local.stage = stage
        link = pp.GlmLoopHandoff(torch.device("cpu"), 1024, 8, 4, torch.bfloat16, 2)
        for hop in link.links.values():
            senders[hop] = peers[stage]
        if stage:
            link.begin_step(list(schedule))

        def value(n, x, rows, width=8):
            return torch.full((rows, width), n * 10 + x, dtype=torch.bfloat16)

        pending = None
        for n, rows in enumerate(schedule):
            zeros = torch.zeros((rows, 8), dtype=torch.bfloat16)
            if stage == 0:
                assert link.start_forward(rows) is None
                link.end_forward(
                    dict(hidden_states=value(n, 0, rows), residual=zeros), rows
                )
            elif stage == 3:
                inp = link.start_forward(rows)
                assert inp is not None
                assert torch.equal(inp["hidden_states"], value(n, 4, rows))
                link.end_forward(None, rows, output=inp["hidden_states"])
            else:
                gen, inp = link.start_phase0(rows)
                assert torch.equal(inp["hidden_states"], value(n, stage - 1, rows))
                topk = torch.full((rows, 4), 26 + n, dtype=torch.int32)
                if stage == 2:
                    assert torch.equal(inp["topk_indices"], topk)
                cycle_in = value(n, 5, rows)
                beta = value(n, 6, rows, width=1)
                link.finish_phase0(
                    gen,
                    rows,
                    dict(
                        hidden_states=value(n, stage, rows),
                        residual=zeros,
                        cycle_input=cycle_in,
                        beta=beta,
                        boundary_topk=topk,
                    ),
                )
                cur = (n, gen, rows, cycle_in, beta)
                if pending is not None:
                    pn, pgen, prows, pci, pbeta = pending
                    sec = link.start_phase1(
                        pgen,
                        prows,
                        cycle_input=pci if stage == 1 else None,
                        beta=pbeta if stage == 1 else None,
                    )
                    assert torch.equal(
                        sec["hidden_states"], value(pn, stage + 1, prows)
                    )
                    assert torch.equal(sec["cycle_input"], value(pn, 4 + stage, prows))
                    expected_beta = value(pn, 5 + stage, prows, width=1)
                    assert torch.equal(
                        sec["beta"],
                        expected_beta if stage == 1 else expected_beta[:, 0],
                    )
                    pzeros = torch.zeros((prows, 8), dtype=torch.bfloat16)
                    link.finish_phase1(
                        pgen,
                        prows,
                        dict(
                            hidden_states=sec["hidden_states"],
                            residual=torch.ones_like(pzeros),
                            cycle_input=value(pn, 6, prows),
                            beta=value(pn, 7, prows, width=1),
                        ),
                    )
                pending = cur
                link.post_next()
        if pending is not None:
            pn, pgen, prows, pci, pbeta = pending
            sec = link.start_phase1(
                pgen,
                prows,
                cycle_input=pci if stage == 1 else None,
                beta=pbeta if stage == 1 else None,
            )
            assert torch.equal(sec["hidden_states"], value(pn, stage + 1, prows))
            pzeros = torch.zeros((prows, 8), dtype=torch.bfloat16)
            link.finish_phase1(
                pgen,
                prows,
                dict(
                    hidden_states=sec["hidden_states"],
                    residual=torch.ones_like(pzeros),
                    cycle_input=value(pn, 6, prows),
                    beta=value(pn, 7, prows, width=1),
                ),
            )
            link.post_next()
        link.drain()
        observed_max_recvs[stage] = link._max_observed_recvs
        link.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert all(q.empty() for q in inboxes.values())
    assert all(m <= pp._MAX_RECEIVES for m in observed_max_recvs.values())


def test_pingpong_defer_propagation_keeps_strict_fifo_order(monkeypatch, column):
    """Mixed defer/drain transitions propagated PP1->PP2 stay FIFO-ordered."""
    local, peers = column
    inboxes = {(s, d): queue.Queue() for s in peers for d in peers}
    defer_q: queue.Queue[tuple[int, int]] = queue.Queue()
    senders = {}

    monkeypatch.setattr(
        pp,
        "in_slice_pipeline_group",
        lambda: SimpleNamespace(
            rank_in_group=local.stage, ranks=peers, cpu_group="fake-pp-cpu"
        ),
    )

    def fake_isend(buf, dst, group, tag):
        assert dst == peers[2] and group == "fake-pp-cpu"
        defer_q.put((tag, int(buf[0].item())))
        return SimpleNamespace(is_completed=lambda: True, wait=lambda: None)

    def fake_recv(buf, src, group, tag):
        assert src == peers[1] and group == "fake-pp-cpu"
        sent_tag, val = defer_q.get(timeout=5)
        assert sent_tag == tag
        buf[0] = val
        return src

    def send(link, tag, tensors):
        ack = threading.Event()
        src = senders[link]
        inboxes[src, link.peer].put((src, tag, tensors, ack))
        assert ack.wait(5)

    def receive(link, tag, rows):
        peer, sent_tag, packet, ack = inboxes[link.peer, peers[local.stage]].get(
            timeout=5
        )
        assert (peer, sent_tag) == (link.peer, tag)
        ack.set()
        return packet

    monkeypatch.setattr(pp.dist, "isend", fake_isend)
    monkeypatch.setattr(pp.dist, "recv", fake_recv)
    monkeypatch.setattr(pp.IciLink, "send", send)
    monkeypatch.setattr(pp.IciLink, "receive", receive)

    decisions = [True, False, True, True, False]

    def run(stage):
        local.stage = stage
        link = pp.GlmLoopHandoff(torch.device("cpu"), 32, 8, 4, torch.bfloat16, 2)
        for hop in link.links.values():
            senders[hop] = peers[stage]
        pending = None
        for n, decision in enumerate(decisions):
            if stage:
                link.begin_step([16])
            x = torch.full((16, 8), float(n + 1), dtype=torch.bfloat16)
            zeros = torch.zeros_like(x)
            if stage == 0:
                link.start_forward(16)
                link.end_forward(dict(hidden_states=x, residual=zeros), 16)
            elif stage == 3:
                inp = link.start_forward(16)
                assert inp is not None
                link.end_forward(None, 16, output=inp["hidden_states"])
            else:
                gen, _ = link.start_phase0(16)
                ci, beta = x, torch.ones((16, 1), dtype=torch.bfloat16)
                link.finish_phase0(
                    gen,
                    16,
                    dict(
                        hidden_states=x,
                        residual=zeros,
                        cycle_input=ci,
                        beta=beta,
                        boundary_topk=torch.zeros((16, 4), dtype=torch.int32),
                    ),
                )
                cur = (gen, ci, beta)
                if pending is not None:
                    pgen, pci, pbeta = pending
                    link.start_phase1(pgen, 16, cycle_input=pci, beta=pbeta)
                    link.finish_phase1(
                        pgen,
                        16,
                        dict(
                            hidden_states=x,
                            residual=zeros,
                            cycle_input=pci,
                            beta=pbeta,
                        ),
                    )
                    pending = None
                if stage == 1:
                    link.send_defer_decision(decision)
                    defer = decision
                else:
                    defer = link.recv_defer_decision()
                if defer:
                    pending = cur
                else:
                    link.start_phase1(gen, 16, cycle_input=ci, beta=beta)
                    link.finish_phase1(
                        gen,
                        16,
                        dict(
                            hidden_states=x, residual=zeros, cycle_input=ci, beta=beta
                        ),
                    )
                link.post_next()
        assert pending is None
        link.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert all(q.empty() for q in inboxes.values())
    assert defer_q.empty()


def test_ici_receive_credit_cap_blocks_above_seven(monkeypatch, column):
    """Stage 2 never exceeds 7 posted irecv tensors and unblocks once fences clear."""
    local, _ = column
    local.stage = 2
    fences_started = []
    release = threading.Event()

    def make_event():
        started = threading.Event()
        fences_started.append(started)

        def sync():
            started.set()
            assert release.wait(5)

        return SimpleNamespace(record=lambda: None, synchronize=sync)

    monkeypatch.setattr(torch.tpu, "Event", make_event)
    monkeypatch.setattr(
        pp.IciLink,
        "receive",
        lambda link, tag, rows: tuple(
            torch.zeros((rows, *shape), dtype=dtype) for shape, dtype in link.specs
        ),
    )
    monkeypatch.setattr(pp.IciLink, "send", lambda *args: None)

    link = pp.GlmLoopHandoff(torch.device("cpu"), 32, 8, 4, torch.float32, depth=2)
    link.begin_step([16, 16, 16])
    # gen 1 phase0 (2 recvs) + explicit post_next for gen 2 (2 recvs) = 4
    g1, _ = link.start_phase0(16)
    x = torch.zeros(16, 8)
    link.finish_phase0(g1, 16, dict(hidden_states=x, residual=x))
    link.post_next()
    assert fences_started[0].wait(5)
    # gen 2 phase0 consumes pre-posted (2), start_phase1(g1) adds 3 -> total 7
    g2, _ = link.start_phase0(16)
    link.finish_phase0(g2, 16, dict(hidden_states=x, residual=x))
    link.start_phase1(g1, 16)
    link.finish_phase1(g1, 16, dict(hidden_states=x, residual=x))
    assert link._max_observed_recvs == pp._MAX_RECEIVES
    # post_next for gen 3 skips silently while at 7/7; start_phase0(g3) needs
    # 2 more (7 + 2 = 9 > 7), so it must block until fences release credits.
    link.post_next()
    started = threading.Event()

    def call_phase0():
        started.set()
        return link.start_phase0(16)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(call_phase0)
        assert started.wait(5)
        with pytest.raises(TimeoutError):
            fut.result(timeout=0.05)
        assert link._max_observed_recvs <= pp._MAX_RECEIVES
        release.set()
        g3, _ = fut.result(timeout=5)
    link.finish_phase0(g3, 16, dict(hidden_states=x, residual=x))
    link.start_phase1(g2, 16)
    link.finish_phase1(g2, 16, dict(hidden_states=x, residual=x))
    link.start_phase1(g3, 16)
    link.finish_phase1(g3, 16, dict(hidden_states=x, residual=x))
    assert link._max_observed_recvs <= pp._MAX_RECEIVES
    link.close()
