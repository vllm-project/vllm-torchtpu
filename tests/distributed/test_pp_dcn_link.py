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
"""The TCP hand-off between two TPU slices, both ends in one process over
loopback.

Most tests use the CPU as the device, where an upload copies at once; a test
that makes the upload return its host buffer itself shows which buffer each
received tensor reads until its forward has completed. One test runs both
ends on a TPU device, in a process of its own.
"""

import socket
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
from torch.distributed import HashStore

from vllm_torchtpu.distributed import pp_dcn_link

from .tpu_test_utils import run_in_isolated_process

TIMEOUT = 20

# Odd, so the bytes of a row split unevenly across four streams.
HIDDEN = 7
SIDE_WIDTH = 3
SRC, DST = 3, 4
CPU = torch.device("cpu")


def _store():
    """An in-process rendezvous store whose waits give up after TIMEOUT, so a
    key nobody sets fails the test instead of hanging it."""
    store = HashStore()
    store.set_timeout(timedelta(seconds=TIMEOUT))
    return store


def _link(store, rank, specs, device=CPU, **kwargs):
    kwargs.setdefault("timeout", timedelta(seconds=TIMEOUT))
    return pp_dcn_link.DcnLink(store, SRC, DST, rank, specs, device, **kwargs)


@pytest.fixture
def links(monkeypatch):
    """Builds the two ends of links over loopback and closes them after the
    test."""
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "127.0.0.1")
    built = []

    def pair(specs, streams, store=None, **kwargs):
        store = _store() if store is None else store
        receiver = _link(store, DST, specs, **kwargs)
        sender = _link(store, SRC, specs, streams=streams, **kwargs)
        built.extend((sender, receiver))
        return sender, receiver

    yield SimpleNamespace(pair=pair)
    for link in built:
        link.close()


def _in_thread(target, *args):
    """Starts ``target`` in a thread; ``outcome`` gets its result or error."""
    outcome = {}

    def run():
        try:
            outcome["result"] = target(*args)
        except BaseException as exc:  # reported by the test thread
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def _finished(thread, outcome):
    thread.join(TIMEOUT)
    assert not thread.is_alive(), "the other end never finished"
    assert "error" not in outcome, outcome
    return outcome.get("result")


def _specs(dtype):
    """Activations of ``dtype`` and an int32 side tensor."""
    return (((HIDDEN,), dtype), ((SIDE_WIDTH,), torch.int32))


def _transfer(generator, rows, dtype):
    return (
        torch.randn(rows, HIDDEN, generator=generator).to(dtype),
        torch.randint(
            -1, 1 << 20, (rows, SIDE_WIDTH), dtype=torch.int32, generator=generator
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("streams", [1, 4])
def test_transfers_arrive_whole_and_in_order(links, streams, dtype):
    sender, receiver = links.pair(_specs(dtype), streams)
    generator = torch.Generator().manual_seed(streams)
    rows = [8, 64, 8, 1, 3, 64]
    sent = [_transfer(generator, n, dtype) for n in rows]
    thread, outcome = _in_thread(
        lambda: [
            sender.send(t, sender.stage(tensors)) for t, tensors in enumerate(sent, 1)
        ]
    )
    received = [receiver.receive(t, n) for t, n in enumerate(rows, 1)]
    _finished(thread, outcome)
    for got, want in zip(received, sent):
        assert [(x.dtype, x.shape) for x in got] == [(x.dtype, x.shape) for x in want]
        assert all(torch.equal(g, w) for g, w in zip(got, want))
    # Every transfer lands in tensors of its own.
    assert received[0][0].data_ptr() != received[2][0].data_ptr()


def _aliased_uploads(monkeypatch):
    """Makes an upload return its host buffer itself, so a received tensor
    reads the buffer as an upload in progress does."""
    monkeypatch.setattr(pp_dcn_link, "_start_to_device", lambda host, device: host)


def test_receives_ahead_of_their_forwards_hold_their_own_buffers(links, monkeypatch):
    _aliased_uploads(monkeypatch)
    sender, receiver = links.pair(_specs(torch.float32), streams=2)
    generator = torch.Generator().manual_seed(0)
    sent = [_transfer(generator, 8, torch.float32) for _ in range(3)]
    thread, outcome = _in_thread(
        lambda: [
            sender.send(t, sender.stage(tensors)) for t, tensors in enumerate(sent, 1)
        ]
    )
    first = receiver.receive(1, 8)
    second = receiver.receive(2, 8)
    # Two receives before either forward has completed: each fills buffers
    # of its own, and both keep their data.
    assert {x.data_ptr() for x in first}.isdisjoint(x.data_ptr() for x in second)
    for got, want in zip((first, second), sent):
        assert all(torch.equal(g, w) for g, w in zip(got, want))
    # Once transfer 1's forward has completed, the next receive takes its
    # buffers.
    receiver.landed(1)
    third = receiver.receive(3, 8)
    _finished(thread, outcome)
    assert all(x is y for x, y in zip(third, first))
    assert all(torch.equal(g, w) for g, w in zip(third, sent[2]))
    assert all(torch.equal(g, w) for g, w in zip(second, sent[1]))


def test_landed_gives_back_only_the_transfers_it_covers(links, monkeypatch):
    _aliased_uploads(monkeypatch)
    sender, receiver = links.pair(_specs(torch.float32), streams=1)
    # Nothing received yet: nothing to give back.
    receiver.landed(3)
    generator = torch.Generator().manual_seed(0)
    sent = [_transfer(generator, 8, torch.float32) for _ in range(2)]
    thread, outcome = _in_thread(
        lambda: [
            sender.send(t, sender.stage(tensors)) for t, tensors in enumerate(sent, 1)
        ]
    )
    first = receiver.receive(1, 8)
    receiver.landed(0)
    second = receiver.receive(2, 8)
    _finished(thread, outcome)
    assert not any(x is y for x, y in zip(second, first))
    assert all(torch.equal(g, w) for g, w in zip(first, sent[0]))


def test_a_send_returns_only_once_the_receiver_has_read(links):
    width = 1 << 16
    sender, receiver = links.pair((((width,), torch.float32),), streams=2)
    # The first transfer opens the connections; capping their socket buffers
    # then leaves the kernel no room for most of the next one.
    thread, outcome = _in_thread(sender.send, 1, sender.stage((torch.ones(1, width),)))
    receiver.receive(1, 1)
    _finished(thread, outcome)
    for link, option in ((sender, socket.SO_SNDBUF), (receiver, socket.SO_RCVBUF)):
        for connection in link._connections:
            connection.sock.setsockopt(socket.SOL_SOCKET, option, 1 << 16)
    large = torch.arange(128 * width, dtype=torch.float32).reshape(128, width)
    thread, outcome = _in_thread(sender.send, 2, sender.stage((large,)))
    thread.join(0.5)
    assert thread.is_alive(), "a 32 MiB send returned before anything read it"
    (got,) = receiver.receive(2, 128)
    _finished(thread, outcome)
    assert torch.equal(got, large)


@pytest.mark.parametrize(
    ("transfer", "rows", "message"),
    [
        (2, 8, "expects transfer 2, .*sending end sent transfer 1,"),
        (1, 16, "expects transfer 1, tensor 0 of 16 rows.*sent transfer 1, tensor 0 "),
    ],
    ids=["transfer", "rows"],
)
def test_a_receive_the_sender_does_not_match_fails_naming_both(
    links, transfer, rows, message
):
    sender, receiver = links.pair(_specs(torch.float32), streams=4)
    generator = torch.Generator().manual_seed(0)
    staged = sender.stage(_transfer(generator, 8, torch.float32))
    thread, _ = _in_thread(sender.send, 1, staged)
    with pytest.raises(RuntimeError, match=message):
        receiver.receive(transfer, rows)
    # A failed link stays failed: nothing after it would be in step.
    with pytest.raises(RuntimeError, match="has failed"):
        receiver.receive(1, 8)
    thread.join(TIMEOUT)
    assert not thread.is_alive()


def test_a_closed_sender_fails_the_receiver(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=4)
    generator = torch.Generator().manual_seed(0)
    staged = sender.stage(_transfer(generator, 8, torch.float32))
    thread, outcome = _in_thread(sender.send, 1, staged)
    receiver.receive(1, 8)
    _finished(thread, outcome)
    sender.close()
    with pytest.raises(RuntimeError, match="closed the connection"):
        receiver.receive(2, 8)


def test_a_closed_receiver_fails_the_sender(links):
    width = 1 << 16
    sender, receiver = links.pair((((width,), torch.float32),), streams=2)
    thread, outcome = _in_thread(sender.send, 1, sender.stage((torch.ones(1, width),)))
    receiver.receive(1, 1)
    _finished(thread, outcome)
    receiver.close()
    # More than the socket buffers hold, so the writes reach the closed end.
    with pytest.raises(RuntimeError, match="PP DCN link 3 -> 4, stream"):
        sender.send(2, sender.stage((torch.ones(128, width),)))
    with pytest.raises(RuntimeError, match="has failed"):
        sender.stage((torch.ones(1, width),))


@pytest.mark.parametrize(
    ("wrong", "index"),
    [
        (
            (torch.zeros(8, HIDDEN + 1), torch.zeros(8, SIDE_WIDTH, dtype=torch.int32)),
            0,
        ),
        ((torch.zeros(8, HIDDEN), torch.zeros(8, SIDE_WIDTH)), 1),
    ],
    ids=["trailing_shape", "dtype"],
)
def test_staging_a_forward_of_another_shape_is_refused(links, wrong, index):
    sender, receiver = links.pair(_specs(torch.float32), streams=1)
    with pytest.raises(RuntimeError, match=f"tensor {index} is .*the link carries"):
        sender.stage(wrong)
    with pytest.raises(RuntimeError, match="hands on 1 tensors; the link carries 2"):
        links.pair(_specs(torch.float32), streams=1)[0].stage(wrong[:1])


def test_staged_transfers_hold_their_own_buffers_until_written(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=2)
    generator = torch.Generator().manual_seed(0)
    first, second = (_transfer(generator, 8, torch.float32) for _ in range(2))
    # Two forwards staged before either is written, as end_forward does when
    # the send thread is behind.
    staged = [sender.stage(first), sender.stage(second)]
    buffers = [{host.data_ptr() for host in hosts} for hosts in staged]
    assert buffers[0].isdisjoint(buffers[1])
    # The copies to the host were started into the staged buffers.
    for hosts, tensors in zip(staged, (first, second)):
        assert all(torch.equal(h, x) for h, x in zip(hosts, tensors))
    # The link holds each forward's tensors while their copies are pending.
    held = {id(x) for x in sender._sources.values()}
    assert held == {id(x) for x in (*first, *second)}
    thread, outcome = _in_thread(
        lambda: [sender.send(t, hosts) for t, hosts in enumerate(staged, 1)]
    )
    received = [receiver.receive(1, 8), receiver.receive(2, 8)]
    _finished(thread, outcome)
    assert not sender._sources
    for got, want in zip(received, (first, second)):
        assert all(torch.equal(g, w) for g, w in zip(got, want))
    # Written buffers are free again, so a later transfer takes one of them.
    third = sender.stage(_transfer(generator, 8, torch.float32))
    assert {host.data_ptr() for host in third} <= buffers[0] | buffers[1]


def test_only_the_receiving_end_publishes_an_address_under_its_rank(links):
    store = _store()
    links.pair(_specs(torch.float32), streams=1, store=store)
    assert store.num_keys() == 1
    address, token = store.get(f"tpu_pp_dcn_link_{DST}").decode().split()
    host, port = address.split(":")
    assert host == "127.0.0.1" and int(port) > 0
    assert len(bytes.fromhex(token)) == 16


def test_only_a_link_to_a_device_pins_its_host_buffers(monkeypatch):
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "127.0.0.1")
    specs = _specs(torch.float32)
    on_cpu = _link(_store(), SRC, specs)
    on_device = _link(_store(), SRC, specs, device=SimpleNamespace(type="tpu"))
    assert not on_cpu._pinned
    assert on_device._pinned
    made = {}
    monkeypatch.setattr(
        torch, "empty", lambda *args, **kwargs: made.update(kwargs) or "host"
    )
    assert on_device._new_host(0, 8) == "host"
    assert made["pin_memory"] is True


def test_a_link_needs_a_stream_and_must_be_one_of_its_ends(monkeypatch):
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "127.0.0.1")
    with pytest.raises(ValueError, match="at least 1 stream, got 0"):
        _link(_store(), SRC, _specs(torch.float32), streams=0)
    with pytest.raises(ValueError, match="neither end of the link 3 -> 4"):
        _link(_store(), 5, _specs(torch.float32))


def _failed(thread, outcome):
    thread.join(TIMEOUT)
    assert not thread.is_alive(), "the receive never returned"
    assert "error" in outcome, outcome


def test_closing_wakes_a_receive_that_waits_for_the_sending_end(links):
    # A link timeout past _failed's wait, so only the close can end the accept.
    sender, receiver = links.pair(
        _specs(torch.float32), streams=2, timeout=timedelta(seconds=10 * TIMEOUT)
    )
    thread, outcome = _in_thread(receiver.receive, 1, 8)
    thread.join(0.3)
    # waiting in accept: the sending end has not connected
    assert thread.is_alive()
    receiver.close()
    _failed(thread, outcome)


def test_closing_wakes_a_receive_that_waits_for_data(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=2)
    generator = torch.Generator().manual_seed(0)
    staged = sender.stage(_transfer(generator, 8, torch.float32))
    thread, outcome = _in_thread(sender.send, 1, staged)
    receiver.receive(1, 8)
    _finished(thread, outcome)
    thread, outcome = _in_thread(receiver.receive, 2, 8)
    thread.join(0.3)
    # connected, and nothing has been sent for transfer 2
    assert thread.is_alive()
    receiver.close()
    _failed(thread, outcome)


def test_a_closed_stream_fails_a_job_instead_of_queueing_it():
    ours, theirs = socket.socketpair()
    stream = pp_dcn_link._Stream(ours, "pp-dcn-test")
    stream.close()
    ran = []
    future = stream.submit(lambda: ran.append(True))
    with pytest.raises(ConnectionError, match="closed"):
        future.result(TIMEOUT)
    assert not ran
    stream.close()
    theirs.close()


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int8, torch.int64, torch.float64], ids=str
)
def test_one_and_eight_byte_dtypes_travel_whole(links, dtype):
    specs = (((HIDDEN,), dtype),)
    sender, receiver = links.pair(specs, streams=3)
    sent = (torch.arange(5 * HIDDEN).reshape(5, HIDDEN).to(dtype),)
    thread, outcome = _in_thread(lambda: sender.send(1, sender.stage(sent)))
    (got,) = receiver.receive(1, 5)
    _finished(thread, outcome)
    assert got.dtype == dtype and torch.equal(got, sent[0])


def test_a_link_over_ipv6_loopback(monkeypatch):
    try:
        with socket.create_server(("::1", 0), family=socket.AF_INET6):
            pass
    except OSError:
        pytest.skip("this host has no IPv6 loopback")
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "::1")
    store = _store()
    receiver = _link(store, DST, _specs(torch.float32))
    sender = _link(store, SRC, _specs(torch.float32), streams=2)
    try:
        assert store.get(f"tpu_pp_dcn_link_{DST}").decode().startswith("[::1]:")
        generator = torch.Generator().manual_seed(0)
        sent = _transfer(generator, 8, torch.float32)
        thread, outcome = _in_thread(lambda: sender.send(1, sender.stage(sent)))
        got = receiver.receive(1, 8)
        _finished(thread, outcome)
        assert all(torch.equal(g, w) for g, w in zip(got, sent))
    finally:
        sender.close()
        receiver.close()


def test_the_receiving_end_takes_the_stream_count_the_sender_announces(links):
    # The receiving end is built with another count, which it ignores.
    store = _store()
    receiver = _link(store, DST, _specs(torch.float32), streams=4)
    sender = _link(store, SRC, _specs(torch.float32), streams=2)
    try:
        generator = torch.Generator().manual_seed(0)
        sent = _transfer(generator, 8, torch.float32)
        thread, outcome = _in_thread(lambda: sender.send(1, sender.stage(sent)))
        got = receiver.receive(1, 8)
        _finished(thread, outcome)
        assert receiver.streams == 2 and len(receiver._connections) == 2
        assert all(torch.equal(g, w) for g, w in zip(got, sent))
    finally:
        sender.close()
        receiver.close()


def _address(store):
    address, _ = store.get(f"tpu_pp_dcn_link_{DST}").decode().split()
    host, port = address.rsplit(":", 1)
    return host, int(port)


@pytest.mark.parametrize("hello", [b"", b"x" * 32], ids=["silent", "no_token"])
def test_a_connection_without_the_links_hello_is_skipped(links, monkeypatch, hello):
    monkeypatch.setattr(pp_dcn_link, "_HELLO_TIMEOUT_S", 0.5)
    store = _store()
    sender, receiver = links.pair(_specs(torch.float32), streams=2, store=store)
    stranger = socket.create_connection(_address(store))
    stranger.sendall(hello)
    try:
        # The receive takes the stranger first, drops it, then the sender's.
        thread, outcome = _in_thread(receiver.receive, 1, 8)
        thread.join(0.2)
        generator = torch.Generator().manual_seed(0)
        sent = _transfer(generator, 8, torch.float32)
        sender.send(1, sender.stage(sent))
        got = _finished(thread, outcome)
        assert all(torch.equal(g, w) for g, w in zip(got, sent))
    finally:
        stranger.close()


@pytest.mark.parametrize(
    "hellos",
    [[(0, 2), (0, 2)], [(2, 2)], [(-1, 2)], [(0, 2), (1, 3)]],
    ids=["repeated", "past_the_count", "negative", "count_changes"],
)
def test_a_hello_with_a_wrong_stream_fails_the_receive(links, hellos):
    store = _store()
    _, receiver = links.pair(_specs(torch.float32), streams=2, store=store)
    _, token = store.get(f"tpu_pp_dcn_link_{DST}").decode().split()
    thread, outcome = _in_thread(receiver.receive, 1, 8)
    connections = [socket.create_connection(_address(store)) for _ in hellos]
    try:
        for connection, (stream, streams) in zip(connections, hellos):
            connection.sendall(
                pp_dcn_link._HELLO.pack(bytes.fromhex(token), stream, streams)
            )
        _failed(thread, outcome)
        assert "once each" in str(outcome["error"])
        # The receiving end closed every connection it took.
        for connection in connections:
            connection.settimeout(TIMEOUT)
            assert connection.recv(1) == b""
    finally:
        for connection in connections:
            connection.close()


def _warnings(monkeypatch):
    """The warnings the link logs from now on."""
    logged = []
    monkeypatch.setattr(
        pp_dcn_link.logger, "warning", lambda message, *args: logged.append(message)
    )
    return logged


def test_closing_wakes_a_receive_that_waits_for_a_hello(links, monkeypatch):
    store = _store()
    sender, receiver = links.pair(_specs(torch.float32), streams=2, store=store)
    warnings = _warnings(monkeypatch)
    silent = socket.create_connection(_address(store))
    try:
        thread, outcome = _in_thread(receiver.receive, 1, 8)
        thread.join(0.3)
        # waiting for the silent connection's hello
        assert thread.is_alive()
        receiver.close()
        _failed(thread, outcome)
        # The close ended the read; the connection is not reported as a stranger.
        assert warnings == []
    finally:
        silent.close()


class _ClosingListener:
    """A listener whose accept has the link closed before it returns the
    connection: the window before the receiving end records it."""

    def __init__(self, listener, link):
        self.listener, self.link = listener, link

    def settimeout(self, seconds):
        self.listener.settimeout(seconds)

    def accept(self):
        accepted = self.listener.accept()
        self.link.close()
        return accepted

    def shutdown(self, how):
        self.listener.shutdown(how)

    def close(self):
        self.listener.close()


def test_a_close_right_after_an_accept_fails_the_receive_at_once(links, monkeypatch):
    store = _store()
    sender, receiver = links.pair(_specs(torch.float32), streams=1, store=store)
    warnings = _warnings(monkeypatch)
    hellos = []
    monkeypatch.setattr(receiver, "_hello", hellos.append)
    receiver._listener = _ClosingListener(receiver._listener, receiver)
    silent = socket.create_connection(_address(store))
    try:
        with pytest.raises(RuntimeError, match="has failed"):
            receiver.receive(1, 8)
        # Failed before it read the connection's hello.
        assert hellos == []
        assert warnings == []
    finally:
        silent.close()


def test_a_receiving_end_that_no_sender_reaches_times_out(links):
    sender, receiver = links.pair(
        _specs(torch.float32), streams=1, timeout=timedelta(seconds=0.5)
    )
    with pytest.raises(TimeoutError, match="opened 0 of its connections within 0.5 s"):
        receiver.receive(1, 8)


class _RecordingStore(HashStore):
    """A HashStore that records the timeout each wait is given."""

    def __init__(self):
        super().__init__()
        self.set_timeout(timedelta(seconds=TIMEOUT))
        self.waits = []

    def wait(self, keys, *timeout):
        self.waits.append(timeout)
        return super().wait(keys, *timeout)


def test_a_sending_end_without_a_receiver_times_out(monkeypatch):
    monkeypatch.setattr(pp_dcn_link, "get_ip", lambda: "127.0.0.1")
    store, timeout = _RecordingStore(), timedelta(seconds=0.5)
    sender = _link(store, SRC, _specs(torch.float32), timeout=timeout)
    staged = sender.stage(_transfer(torch.Generator(), 8, torch.float32))
    with pytest.raises(RuntimeError):
        sender.send(1, staged)
    # The wait for the receiving end's address takes the link's timeout.
    assert store.waits == [(timeout,)]
    sender.close()


def test_a_connect_that_fails_part_way_closes_what_it_opened(links, monkeypatch):
    sender, receiver = links.pair(_specs(torch.float32), streams=3)
    opened = []
    create = socket.create_connection

    def create_two(*args, **kwargs):
        if len(opened) == 2:
            raise ConnectionRefusedError("the third connection is refused")
        opened.append(create(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(pp_dcn_link.socket, "create_connection", create_two)
    staged = sender.stage(_transfer(torch.Generator(), 8, torch.float32))
    with pytest.raises(ConnectionRefusedError):
        sender.send(1, staged)
    assert len(opened) == 2
    assert all(sock.fileno() == -1 for sock in opened)


def test_both_ends_keep_their_connections_alive_and_bounded(links):
    sender, receiver = links.pair(
        _specs(torch.float32), streams=2, timeout=timedelta(seconds=7)
    )
    staged = sender.stage(_transfer(torch.Generator(), 8, torch.float32))
    thread, outcome = _in_thread(sender.send, 1, staged)
    receiver.receive(1, 8)
    _finished(thread, outcome)
    for link in (sender, receiver):
        for connection in link._connections:
            sock = connection.sock
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 60
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == 10
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 7000
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            assert sock.gettimeout() is None


def test_a_link_timeout_past_what_the_kernel_takes_is_capped(links):
    # About 34.7 days, more milliseconds than a C int holds.
    sender, receiver = links.pair(
        _specs(torch.float32), streams=1, timeout=timedelta(seconds=3_000_000)
    )
    staged = sender.stage(_transfer(torch.Generator(), 8, torch.float32))
    sending = _in_thread(sender.send, 1, staged)
    receiving = _in_thread(receiver.receive, 1, 8)
    # The sender first: an option the kernel refuses fails it at once, and the
    # fixture's close then wakes the receive.
    _finished(*sending)
    _finished(*receiving)
    for link in (sender, receiver):
        (connection,) = link._connections
        assert (
            connection.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT)
            == 2**31 - 1
        )


def test_calls_of_the_other_end_are_refused(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=1)
    tensors = _transfer(torch.Generator(), 8, torch.float32)
    with pytest.raises(RuntimeError, match="receive is not a call of the sending end"):
        sender.receive(1, 8)
    with pytest.raises(RuntimeError, match="landed is not a call of the sending end"):
        sender.landed(1)
    with pytest.raises(RuntimeError, match="stage is not a call of the receiving end"):
        receiver.stage(tensors)
    with pytest.raises(RuntimeError, match="send is not a call of the receiving end"):
        receiver.send(1, tensors)


def test_a_failed_send_drops_the_device_tensors_it_staged(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=1)
    staged = sender.stage(_transfer(torch.Generator(), 8, torch.float32))
    assert len(sender._sources) == 2
    receiver.close()
    sender.close()
    with pytest.raises(RuntimeError, match="has failed"):
        sender.send(1, staged)
    assert not sender._sources


def test_a_failed_receive_keeps_every_buffer_it_took_with_its_transfer(links):
    sender, receiver = links.pair(_specs(torch.float32), streams=2)
    hidden = torch.zeros(8, HIDDEN)
    # The side tensor has fewer rows than the receive names.
    side = torch.zeros(4, SIDE_WIDTH, dtype=torch.int32)
    thread, _ = _in_thread(lambda: sender.send(1, sender.stage((hidden, side))))
    with pytest.raises(RuntimeError, match="tensor 1 of 8 rows"):
        receiver.receive(1, 8)
    thread.join(TIMEOUT)
    assert not thread.is_alive()
    ((transfer, hosts),) = receiver._landing
    assert transfer == 1
    assert [tuple(host.shape) for host in hosts] == [(8, HIDDEN), (8, SIDE_WIDTH)]


def test_the_link_keeps_at_most_eight_transfers_of_buffers_free(links, monkeypatch):
    _aliased_uploads(monkeypatch)
    sender, receiver = links.pair(_specs(torch.float32), streams=1)
    rows = list(range(1, 13))
    generator = torch.Generator().manual_seed(0)
    sent = [_transfer(generator, n, torch.float32) for n in rows]
    thread, outcome = _in_thread(
        lambda: [
            sender.send(t, sender.stage(tensors)) for t, tensors in enumerate(sent, 1)
        ]
    )
    for transfer, n in enumerate(rows, 1):
        receiver.receive(transfer, n)
    _finished(thread, outcome)
    receiver.landed(len(rows))
    # Twelve transfers of other row counts came back; the eight given back
    # last stay free.
    assert receiver._pool.free == 8 * 2
    assert sender._pool.free == 8 * 2


@pytest.mark.tpu_test
def test_a_device_transfer_lands_after_its_fence_and_reuses_landed_buffers():
    # A spawned process holds the device, so later tests that start an
    # engine can open it.
    run_in_isolated_process(_device_transfer_lands_after_its_fence, timeout=300)


def _device_transfer_lands_after_its_fence():
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.utils import record_fence_event

    device = torch.device("tpu")
    pp_dcn_link.get_ip = lambda: "127.0.0.1"
    store = _store()
    specs = _specs(torch.bfloat16)
    receiver = _link(store, DST, specs, device=device)
    sender = _link(store, SRC, specs, device=device, streams=2)
    rows = 16
    base = torch.arange(rows * HIDDEN, dtype=torch.float32).reshape(rows, HIDDEN)
    side = torch.arange(rows * SIDE_WIDTH, dtype=torch.int32).reshape(rows, SIDE_WIDTH)

    def forward(transfer):
        # A program on the device produces what is handed on.
        hidden = (base.to(device) * transfer).to(torch.bfloat16)
        return hidden, side.to(device) + transfer

    def expected(transfer):
        return (base * transfer).to(torch.bfloat16), side + transfer

    try:
        received = {}
        for transfer in (1, 2):
            staged = sender.stage(forward(transfer))
            # The fence recorded after stage shows the copies to the host done.
            record_fence_event().synchronize()
            assert all(
                torch.equal(host, want)
                for host, want in zip(staged, expected(transfer))
            )
            thread, outcome = _in_thread(sender.send, transfer, staged)
            # Received before either forward reads it: each upload keeps a
            # host buffer of its own.
            received[transfer] = receiver.receive(transfer, rows)
            _finished(thread, outcome)
        first_buffers = [host.data_ptr() for host in receiver._landing[0][1]]
        for transfer in (1, 2):
            got = [x.cpu() for x in received[transfer]]
            assert all(torch.equal(g, w) for g, w in zip(got, expected(transfer)))
        # The forward that read transfer 1 has completed: its buffers take
        # transfer 3.
        record_fence_event().synchronize()
        receiver.landed(1)
        staged = sender.stage(forward(3))
        record_fence_event().synchronize()
        thread, outcome = _in_thread(sender.send, 3, staged)
        third = receiver.receive(3, rows)
        _finished(thread, outcome)
        assert [host.data_ptr() for host in receiver._landing[-1][1]] == first_buffers
        got = [x.cpu() for x in third]
        assert all(torch.equal(g, w) for g, w in zip(got, expected(3)))
    finally:
        sender.close()
        receiver.close()
