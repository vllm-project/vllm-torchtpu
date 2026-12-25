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
