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
"""Tests for the HTTP server of published encoder-cache files."""

import http.client
import os
import socket
import threading
import urllib.error
import urllib.request

import pytest

from vllm_torchtpu.distributed.ec_transfer import ec_file_server


@pytest.fixture
def served_root(tmp_path):
    """Yields a folder and the address of a server for its embeddings."""
    server = ec_file_server.make_server(str(tmp_path), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield tmp_path, server.server_address
    server.shutdown()
    server.server_close()


def _publish(root, mm_hash, content, name=ec_file_server.EC_FILE_NAME, age_s=0.0):
    folder = root / mm_hash
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    if age_s:
        stamp = path.stat().st_mtime - age_s
        os.utime(path, (stamp, stamp))
        os.utime(folder, (stamp, stamp))
    return path


def _get(address, route):
    with urllib.request.urlopen(f"http://{address[0]}:{address[1]}{route}") as reply:
        return reply.status, reply.read()


def test_serves_the_bytes_of_a_published_embedding(served_root):
    root, address = served_root
    content = os.urandom(3 * 1024 * 1024 + 17)
    _publish(root, "image-1", content)

    assert _get(address, "/ec/image-1") == (200, content)


def test_one_connection_serves_several_embeddings(served_root):
    """The body length is exact, so a consumer can keep its connection."""
    root, address = served_root
    _publish(root, "a", b"first")
    _publish(root, "b", b"")
    connection = http.client.HTTPConnection(*address)

    replies = []
    for route in ("/ec/a", "/ec/b", "/ec/a", "/health"):
        connection.request("GET", route)
        reply = connection.getresponse()
        replies.append((reply.status, reply.read()))
    connection.close()

    assert replies == [(200, b"first"), (200, b""), (200, b"first"), (200, b"ok\n")]


def test_burst_of_connections_waits_in_the_listen_queue(tmp_path):
    """The fetch threads of all consumer hosts can connect at one time.

    With a short listen queue, the kernel drops the connection requests of
    such a burst, and each consumer then waits 1 s before it tries again.
    """
    # The server does not accept: each connection must wait in the queue.
    server = ec_file_server.make_server(str(tmp_path), "127.0.0.1", 0)
    consumers = []
    try:
        for _ in range(64):
            consumer = socket.socket()
            consumer.settimeout(0.5)
            consumers.append(consumer)
            consumer.connect(server.server_address)
    finally:
        for consumer in consumers:
            consumer.close()
        server.server_close()


def test_server_sends_each_part_of_a_reply_at_once(tmp_path):
    """The header and the body of a reply are two writes.

    With Nagle's algorithm, the second write of a reply on a kept connection
    can wait for the acknowledgment of the first one.
    """
    server = ec_file_server.make_server(str(tmp_path), "127.0.0.1", 0)
    accepted = []
    get_request = server.get_request

    def record_request():
        connection, address = get_request()
        accepted.append(connection)
        return connection, address

    server.get_request = record_request
    threading.Thread(target=server.serve_forever, daemon=True).start()
    consumer = http.client.HTTPConnection(*server.server_address)
    try:
        consumer.request("GET", "/health")
        assert consumer.getresponse().read() == b"ok\n"

        (connection,) = accepted
        assert connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
    finally:
        consumer.close()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "route",
    [
        "/ec/unknown",
        # Names that would leave the folder of the embeddings.
        "/ec/..",
        "/ec/.hidden",
        "/ec/a%2F..%2Fsecret",
        "/ec/image-1/encoder_cache.safetensors",
        "/secret",
    ],
)
def test_other_routes_are_not_found(served_root, route):
    root, address = served_root
    _publish(root, "image-1", b"embedding")
    (root / "secret").write_bytes(b"secret")
    _publish(root, ".hidden", b"hidden")

    with pytest.raises(urllib.error.HTTPError) as error:
        _get(address, route)

    assert error.value.code == 404


def test_sweep_deletes_only_what_is_older_than_the_retention(tmp_path):
    old = _publish(tmp_path, "old", b"x", age_s=120)
    new = _publish(tmp_path, "new", b"x", age_s=10)
    # A producer died in the middle of a write a long time ago.
    stale_part = _publish(tmp_path, "died", b"x", name="x.safetensors.7.tmp", age_s=120)
    # A producer writes at this moment: its folder is new, its file is not
    # there yet.
    (tmp_path / "in-flight").mkdir()

    deleted = ec_file_server.delete_expired(
        str(tmp_path), 60.0, now=new.stat().st_mtime + 10
    )

    assert deleted == 1
    assert not old.parent.exists()
    assert not stale_part.parent.exists()
    assert new.read_bytes() == b"x"
    assert (tmp_path / "in-flight").is_dir()


def test_sweep_keeps_the_folder_of_an_embedding_that_was_published_again(tmp_path):
    """A producer publishes again into the folder of an expired file."""
    old_part = _publish(tmp_path, "image", b"x", name="x.safetensors.7.tmp", age_s=120)
    fresh = old_part.parent / ec_file_server.EC_FILE_NAME
    fresh.write_bytes(b"new")

    deleted = ec_file_server.delete_expired(
        str(tmp_path), 60.0, now=fresh.stat().st_mtime
    )

    assert deleted == 0
    assert not old_part.exists()
    assert fresh.read_bytes() == b"new"


def test_main_rejects_a_negative_retention(tmp_path):
    with pytest.raises(SystemExit):
        ec_file_server.main(["--root", str(tmp_path), "--retention-s", "-1"])
