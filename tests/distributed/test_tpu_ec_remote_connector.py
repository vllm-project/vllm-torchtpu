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
"""Tests for the encoder-cache connector that fetches from other hosts."""

import http.server
import os
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.v1.outputs import ECConnectorOutput

from vllm_torchtpu.distributed.ec_transfer import (
    ec_file_server,
    tpu_example_connector,
    tpu_remote_connector,
)
from vllm_torchtpu.distributed.ec_transfer.tpu_example_connector import (
    TPUECExampleConnector,
)
from vllm_torchtpu.distributed.ec_transfer.tpu_remote_connector import (
    TPUECRemoteConnector,
)

_WAIT_S = 20.0


def _vllm_config(ec_role, storage_path, connector=TPUECRemoteConnector, **extra):
    config = Mock(spec=VllmConfig)
    config.model_config = Mock(dtype=torch.bfloat16)
    config.ec_transfer_config = ECTransferConfig(
        ec_connector=connector.__name__,
        ec_connector_module_path=connector.__module__,
        ec_role=ec_role,
        ec_connector_extra_config={"shared_storage_path": str(storage_path), **extra},
    )
    return config


def _publish(root, mm_hash, embedding, **extra):
    """Publishes an embedding into `root`, as a producer instance does."""
    producer = TPUECExampleConnector(
        _vllm_config("ec_producer", root, connector=TPUECExampleConnector, **extra),
        ECConnectorRole.WORKER,
    )
    producer.save_caches({mm_hash: embedding}, mm_hash)
    return root / mm_hash / ec_file_server.EC_FILE_NAME


def _consumer(folder, urls, role=ECConnectorRole.SCHEDULER, **extra):
    """A consumer that gives up at once on an embedding that no host has."""
    extra.setdefault("publish_wait_s", 0)
    return TPUECRemoteConnector(
        _vllm_config("ec_consumer", folder, remote_urls=urls, **extra), role
    )


def _request(request_id, *mm_hashes):
    """A request whose images follow 4 text tokens, 8 tokens for each image."""
    return SimpleNamespace(
        request_id=request_id,
        mm_features=[
            SimpleNamespace(
                identifier=mm_hash,
                mm_position=SimpleNamespace(offset=4 + 8 * index, length=8),
            )
            for index, mm_hash in enumerate(mm_hashes)
        ],
        get_num_encoder_embeds=lambda index: 8,
    )


def _wait_until(condition):
    deadline = time.monotonic() + _WAIT_S
    while not condition():
        assert time.monotonic() < deadline, "timeout"
        time.sleep(0.005)


def _closed_port_url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


@pytest.fixture
def producer_host(tmp_path):
    """Yields the folder of a producer host and the URL of its file server."""
    root = tmp_path / "producer"
    root.mkdir()
    server = ec_file_server.make_server(str(root), "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def counted_host(tmp_path):
    """Yields the folder of a producer host, the URL of its file server, and
    the list of the connections that the server accepted."""
    root = tmp_path / "producer"
    root.mkdir()
    server = ec_file_server.make_server(str(root), "127.0.0.1", 0)
    accepted = []
    get_request = server.get_request

    def record_request():
        connection, address = get_request()
        accepted.append(address)
        return connection, address

    server.get_request = record_request
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}", accepted
    server.shutdown()
    server.server_close()


class _ClosingServer:
    """A producer host that ends each connection after one reply.

    It does not announce the end, so a consumer keeps the dead connection.
    """

    def __init__(self, root):
        self.connections = 0
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                owner.connections += 1

            def do_GET(self):
                name = self.path.removeprefix("/ec/")
                body = (root / name / ec_file_server.EC_FILE_NAME).read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def log_message(self, format, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


class _ScriptedServer:
    """A producer host that counts its requests and can stop in a body."""

    def __init__(self, body, truncate=False):
        self.routes: list[str] = []
        self.half_sent = threading.Event()
        self.release = threading.Event()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                owner.routes.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[: len(body) // 2])
                owner.half_sent.set()
                if truncate:
                    self.close_connection = True
                    return
                owner.release.wait(_WAIT_S)
                self.wfile.write(body[len(body) // 2 :])

            def log_message(self, format, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self.release.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def scripted_host(tmp_path, request):
    """A host that sends half of an embedding, then waits for `release`.

    With the parameter "truncate", it closes the connection instead.
    """
    path = _publish(tmp_path / "source", "image", torch.randn(8, 16))
    server = _ScriptedServer(
        path.read_bytes(), truncate=getattr(request, "param", "") == "truncate"
    )
    yield server
    server.close()


def test_consumer_fetches_an_embedding_and_defers_the_request_until_then(
    tmp_path, producer_host
):
    """The fetched file gives the ranks the embedding the producer published."""
    root, url = producer_host
    embedding = torch.randn(72, 64).to(torch.bfloat16)
    _publish(root, "image", embedding)
    local = tmp_path / "consumer"
    scheduler_side = _consumer(local, [url])
    request = _request("r1", "image")

    assert not scheduler_side.has_cache_item("image")
    assert not scheduler_side.ensure_cache_available(request, 0)
    _wait_until(lambda: scheduler_side.ensure_cache_available(request, 0))

    assert scheduler_side.has_cache_item("image")
    assert scheduler_side.take_unavailable_requests() == set()
    worker_side = _consumer(local, [url], role=ECConnectorRole.WORKER)
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta("image", 72))
    worker_side.bind_connector_metadata(metadata)
    encoder_cache: dict[str, torch.Tensor] = {}
    with patch.object(tpu_example_connector.current_platform, "device_type", "cpu"):
        worker_side.start_load_caches(encoder_cache)
    assert torch.equal(encoder_cache["image"], embedding)
    # The workers confirm the load, so that the scheduler side can delete.
    assert worker_side.get_finished(set()) == (None, {"image"})
    assert worker_side.get_finished(set()) == (None, None)


def test_fetch_converts_a_float8_file_to_the_dtype_of_the_model(
    tmp_path, producer_host
):
    """float8 is the format in transit; the ranks load the dtype of the model.

    The conversion then runs one time for a host, not in the step of each rank.
    """
    root, url = producer_host
    embedding = torch.randn(72, 64).to(torch.bfloat16)
    published = _publish(root, "image", embedding, embedding_dtype="fp8")
    local = tmp_path / "consumer"
    consumer = _consumer(local, [url])
    request = _request("r1", "image")

    _wait_until(lambda: consumer.ensure_cache_available(request, 0))

    in_transit = tpu_example_connector.safetensors.torch.load_file(str(published))
    fetched = tpu_example_connector.safetensors.torch.load_file(
        str(local / "image" / ec_file_server.EC_FILE_NAME)
    )
    assert in_transit["ec_cache"].dtype == torch.float8_e4m3fn
    assert set(fetched) == {"ec_cache"}
    assert fetched["ec_cache"].dtype == torch.bfloat16
    error = (fetched["ec_cache"].float() - embedding.float()).abs()
    assert (error <= embedding.float().abs() / 8 + 1e-3).all()
    assert os.listdir(local / "image") == [ec_file_server.EC_FILE_NAME]


def test_one_fetch_serves_all_requests_of_one_embedding(tmp_path, scripted_host):
    consumer = _consumer(tmp_path / "consumer", [scripted_host.url])
    first, second = _request("r1", "image"), _request("r2", "image")

    assert not consumer.ensure_cache_available(first, 0)
    assert not consumer.ensure_cache_available(second, 0)
    scripted_host.release.set()
    _wait_until(lambda: consumer.ensure_cache_available(first, 0))

    assert consumer.ensure_cache_available(second, 0)
    assert scripted_host.routes == ["/ec/image"]


def test_no_part_of_a_download_is_visible(tmp_path, scripted_host):
    """A rank must never load a file that is still in transit."""
    consumer = _consumer(tmp_path / "consumer", [scripted_host.url])
    request = _request("r1", "image")

    assert not consumer.ensure_cache_available(request, 0)
    assert scripted_host.half_sent.wait(_WAIT_S)

    assert not consumer.has_cache_item("image")
    assert not consumer.ensure_cache_available(request, 0)
    scripted_host.release.set()
    _wait_until(lambda: consumer.ensure_cache_available(request, 0))
    assert consumer.has_cache_item("image")


def _wait_unavailable(consumer, request):
    """Polls as the scheduler does, and returns the requests that failed."""
    unavailable: set[str] = set()

    def failed():
        assert not consumer.ensure_cache_available(request, 0)
        unavailable.update(consumer.take_unavailable_requests())
        return bool(unavailable)

    _wait_until(failed)
    return unavailable


def test_request_fails_when_no_host_has_the_embedding(tmp_path, producer_host):
    _, url = producer_host
    local = tmp_path / "consumer"
    consumer = _consumer(local, [_closed_port_url(), url])

    assert _wait_unavailable(consumer, _request("r1", "image")) == {"r1"}

    assert consumer.take_unavailable_requests() == set()
    assert not consumer.has_cache_item("image")
    assert not (local / "image").exists()


def test_fetch_waits_for_an_embedding_that_the_producer_publishes_late(
    tmp_path, producer_host
):
    """An encode-only instance can answer before it publishes.

    With two steps in flight, it finishes a request whose prompt it scheduled
    in two steps when the first step returns; the second step encodes.
    """
    root, url = producer_host
    consumer = _consumer(tmp_path / "consumer", [url], publish_wait_s=_WAIT_S)
    request = _request("r1", "image")

    assert not consumer.ensure_cache_available(request, 0)
    time.sleep(0.3)
    assert not consumer.ensure_cache_available(request, 0)
    assert consumer.take_unavailable_requests() == set()
    _publish(root, "image", torch.zeros(4, 8))

    _wait_until(lambda: consumer.ensure_cache_available(request, 0))
    assert consumer.take_unavailable_requests() == set()


def test_fetch_gives_up_after_the_publish_wait(tmp_path, producer_host):
    _, url = producer_host
    consumer = _consumer(tmp_path / "consumer", [url], publish_wait_s=0.3)
    start = time.monotonic()

    assert _wait_unavailable(consumer, _request("r1", "image")) == {"r1"}

    assert 0.3 <= time.monotonic() - start < _WAIT_S


def test_fetch_thread_keeps_its_connection_to_a_host(tmp_path, counted_host):
    """A new connection for each fetch costs time, and a burst of them can
    overflow the listen queue of the file server."""
    root, url, accepted = counted_host
    consumer = _consumer(tmp_path / "consumer", [url], fetch_workers=1)

    for name in ("a", "b", "c"):
        _publish(root, name, torch.zeros(4, 8))
        request = _request(f"r-{name}", name)
        _wait_until(lambda request=request: consumer.ensure_cache_available(request, 0))

    assert len(accepted) == 1
    assert consumer.take_unavailable_requests() == set()


def test_missing_embedding_does_not_end_the_connection(tmp_path, counted_host):
    """A fetch asks many times for an embedding that a producer publishes late."""
    root, url, accepted = counted_host
    consumer = _consumer(
        tmp_path / "consumer", [url], fetch_workers=1, publish_wait_s=0.1
    )
    assert _wait_unavailable(consumer, _request("r1", "missing")) == {"r1"}
    _publish(root, "image", torch.zeros(4, 8))
    request = _request("r2", "image")

    _wait_until(lambda: consumer.ensure_cache_available(request, 0))

    assert len(accepted) == 1


def test_fetch_uses_a_new_connection_when_the_kept_one_is_dead(tmp_path):
    """A file server that started again has none of the old connections."""
    root = tmp_path / "producer"
    host = _ClosingServer(root)
    try:
        consumer = _consumer(tmp_path / "consumer", [host.url], fetch_workers=1)
        for name in ("a", "b"):
            _publish(root, name, torch.zeros(4, 8))
            request = _request(f"r-{name}", name)
            _wait_until(
                lambda request=request: consumer.ensure_cache_available(request, 0)
            )

        assert consumer.take_unavailable_requests() == set()
        assert consumer.has_cache_item("a") and consumer.has_cache_item("b")
        assert host.connections == 2
    finally:
        host.close()


def test_fetch_does_not_use_a_connection_that_was_idle_for_long(tmp_path, counted_host):
    """A network can drop an idle connection without notice."""
    root, url, accepted = counted_host
    consumer = _consumer(tmp_path / "consumer", [url], fetch_workers=1)

    with patch.object(tpu_remote_connector, "_MAX_IDLE_S", -1.0):
        for name in ("a", "b"):
            _publish(root, name, torch.zeros(4, 8))
            request = _request(f"r-{name}", name)
            _wait_until(
                lambda request=request: consumer.ensure_cache_available(request, 0)
            )

    assert len(accepted) == 2


def test_shutdown_closes_the_kept_connections(tmp_path, counted_host):
    root, url, _ = counted_host
    _publish(root, "image", torch.zeros(4, 8))
    consumer = _consumer(tmp_path / "consumer", [url])
    request = _request("r1", "image")
    _wait_until(lambda: consumer.ensure_cache_available(request, 0))
    (connection,) = consumer._all_connections

    consumer.shutdown()

    assert connection.sock is None
    assert consumer._all_connections == set()


def test_consumer_tries_each_host(tmp_path, producer_host):
    root, url = producer_host
    _publish(root, "image", torch.zeros(4, 8))
    consumer = _consumer(tmp_path / "consumer", [_closed_port_url(), url])
    request = _request("r1", "image")

    _wait_until(lambda: consumer.ensure_cache_available(request, 0))

    assert consumer.take_unavailable_requests() == set()


@pytest.mark.parametrize("scripted_host", ["truncate"], indirect=True)
def test_request_fails_when_a_download_ends_early(tmp_path, scripted_host):
    """http.client reports no error for a body that is shorter than announced."""
    local = tmp_path / "consumer"
    consumer = _consumer(local, [scripted_host.url])

    assert _wait_unavailable(consumer, _request("r1", "image")) == {"r1"}

    assert not consumer.has_cache_item("image")
    assert not (local / "image").exists()


def test_all_requests_of_a_failed_fetch_fail(tmp_path):
    consumer = _consumer(tmp_path / "consumer", [_closed_port_url()])
    first, second = _request("r1", "image"), _request("r2", "image")
    assert not consumer.ensure_cache_available(second, 0)

    assert _wait_unavailable(consumer, first) == {"r1", "r2"}


@pytest.mark.parametrize("mm_hash", ["../image", ".", "a/b", ""])
def test_item_name_that_is_not_a_file_name_fails_without_a_fetch(
    tmp_path, scripted_host, mm_hash
):
    """A client can set the name of an item; it must not leave the folder."""
    local = tmp_path / "consumer"
    consumer = _consumer(local, [scripted_host.url])

    assert not consumer.ensure_cache_available(_request("r1", mm_hash), 0)

    assert consumer.take_unavailable_requests() == {"r1"}
    assert scripted_host.routes == []
    assert not local.exists() or not any(local.iterdir())


def test_embedding_that_the_model_consumed_needs_no_fetch(tmp_path, scripted_host):
    consumer = _consumer(tmp_path / "consumer", [scripted_host.url])

    # The image covers the tokens 4 to 11.
    assert consumer.ensure_cache_available(_request("r1", "image"), 12)

    assert scripted_host.routes == []


def _fetch(consumer, request):
    _wait_until(lambda: consumer.ensure_cache_available(request, 0))


def test_fetched_file_stays_until_the_workers_confirm_the_load(tmp_path, producer_host):
    """A scheduled step can run after the scheduler freed its encoder input.

    With two steps in flight, the scheduler processes the output of step k
    after it scheduled step k+1, and frees the inputs of both.
    """
    root, url = producer_host
    _publish(root, "image", torch.zeros(4, 8))
    local = tmp_path / "consumer"
    consumer = _consumer(local, [url])
    request = _request("r1", "image")
    _fetch(consumer, request)

    consumer.update_state_after_alloc(request, 0)
    assert [m.mm_hash for m in consumer.build_connector_meta(Mock()).mm_datas] == [
        "image"
    ]
    consumer.update_state_after_free(request, 0)
    assert consumer.has_cache_item("image")

    consumer.update_connector_output(ECConnectorOutput(finished_recving={"image"}))
    assert not (local / "image").exists()


def test_fetched_file_stays_while_another_request_waits_for_it(tmp_path, producer_host):
    root, url = producer_host
    _publish(root, "image", torch.zeros(4, 8))
    local = tmp_path / "consumer"
    consumer = _consumer(local, [url])
    first, second = _request("r1", "image"), _request("r2", "image")
    _fetch(consumer, first)
    assert consumer.ensure_cache_available(second, 0)

    consumer.update_state_after_alloc(first, 0)
    consumer.update_connector_output(ECConnectorOutput(finished_recving={"image"}))
    assert consumer.has_cache_item("image")

    # The second request found the embedding in the encoder cache.
    consumer.request_finished(second)
    assert not (local / "image").exists()


def test_fetch_that_ends_after_its_request_finished_leaves_no_file(
    tmp_path, scripted_host
):
    local = tmp_path / "consumer"
    consumer = _consumer(local, [scripted_host.url])
    request = _request("r1", "image")
    assert not consumer.ensure_cache_available(request, 0)
    assert scripted_host.half_sent.wait(_WAIT_S)
    _wait_until(lambda: (local / "image").exists())

    consumer.request_finished(request)
    scripted_host.release.set()

    def file_is_gone():
        # The scheduler side settles its fetches once for each step.
        consumer.build_connector_meta(Mock())
        return not (local / "image").exists()

    _wait_until(file_is_gone)
    assert not consumer.has_cache_item("image")


def test_consumer_keeps_an_embedding_that_a_producer_of_its_host_published(
    tmp_path,
):
    """Only fetched files are deleted; no fetch starts for a local file."""
    local = tmp_path / "shared"
    path = _publish(local, "image", torch.zeros(4, 8))
    consumer = _consumer(local, [_closed_port_url()])
    request = _request("r1", "image")

    assert consumer.ensure_cache_available(request, 0)
    consumer.update_state_after_alloc(request, 0)
    consumer.update_connector_output(ECConnectorOutput(finished_recving={"image"}))
    consumer.request_finished(request)

    assert path.exists()


def test_only_the_scheduler_side_of_a_consumer_fetches(tmp_path, scripted_host):
    request = _request("r1", "image")
    worker_side = _consumer(
        tmp_path / "consumer", [scripted_host.url], role=ECConnectorRole.WORKER
    )
    producer = TPUECRemoteConnector(
        _vllm_config("ec_producer", tmp_path / "producer"), ECConnectorRole.SCHEDULER
    )

    assert worker_side.ensure_cache_available(request, 0)
    assert producer.ensure_cache_available(request, 0)
    assert scripted_host.routes == []


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({}, "remote_urls"),
        ({"remote_urls": ["http://host:1"], "fetch_timeout_s": 0}, "positive"),
        ({"remote_urls": ["http://host:1"], "fetch_workers": 0}, "positive"),
        ({"remote_urls": ["http://host:1"], "publish_wait_s": -1}, "negative"),
    ],
)
def test_consumer_rejects_a_config_that_cannot_fetch(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        TPUECRemoteConnector(
            _vllm_config("ec_consumer", tmp_path, **extra), ECConnectorRole.SCHEDULER
        )


def test_factory_resolves_the_connector_from_its_module_path(tmp_path):
    connector = ECConnectorFactory.create_connector(
        _vllm_config("ec_consumer", tmp_path, remote_urls="http://host:1/"),
        ECConnectorRole.WORKER,
    )

    assert type(connector) is TPUECRemoteConnector
    assert connector._remote_urls == ("http://host:1",)
