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
"""Encoder-cache (EC) connector for TPU whose consumer fetches from other hosts.

`TPUECExampleConnector` needs one folder that the producer and the consumer
both see. With this connector, a consumer on another host fetches each missing
embedding one time over HTTP into its own folder. The scheduler defers the
request until the file is local, and all TP ranks of the host then load it.

Producer host: an instance with `TPUECExampleConnector`, and `ec_file_server`
on the same folder. Consumer host:

    --ec-transfer-config '{"ec_connector": "TPUECRemoteConnector",
        "ec_connector_module_path":
            "vllm_torchtpu.distributed.ec_transfer.tpu_remote_connector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "shared_storage_path": "/dev/shm/ec",
            "remote_urls": ["http://<producer host>:8300"]}}'

Optional keys of `ec_connector_extra_config`:
    fetch_timeout_s   Socket timeout of a fetch in seconds. Default: 30.
    fetch_workers     Fetches that run at one time. Each fetch thread keeps
                      one connection to each producer host. Default: 8.
    publish_wait_s    Seconds that a fetch waits for an embedding that no
                      producer host has yet. Default: 10.
"""

import contextlib
import dataclasses
import http.client
import os
import shutil
import socket
import threading
import time
import urllib.parse
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import safetensors.torch  # pyrefly: ignore[missing-import]
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput

from vllm_torchtpu.distributed.ec_transfer.ec_file_server import SAFE_ITEM_NAME
from vllm_torchtpu.distributed.ec_transfer.tpu_example_connector import (
    TPUECExampleConnector,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

_COPY_CHUNK_BYTES = 4 << 20
_RETRY_INTERVAL_S = 0.005
# A fetch thread does not use a connection that was idle for longer. A network
# can drop an idle connection without notice, and a request on it would then
# wait for the timeout.
_MAX_IDLE_S = 60.0


class _StatusError(Exception):
    """A producer host replied with a status other than 200."""


@dataclasses.dataclass
class _KeptConnection:
    """The connection of one fetch thread to one producer host."""

    connection: http.client.HTTPConnection
    used_at: float


class TPUECRemoteConnector(TPUECExampleConnector):
    """`TPUECExampleConnector` that fetches embeddings from producer hosts.

    Only the scheduler-side connector of a consumer fetches. A fetched file
    stays in the local folder until no request waits for it and the workers
    have loaded it. A request whose embedding no producer host has fails, and
    the client can send it again.

    A fetch converts a float8 file (see `TPUECExampleConnector`) back to the
    dtype of the model, so that float8 is the format in transit and on the
    producer host only.

    A fetch waits `publish_wait_s` for an embedding that is not there yet: an
    encode-only instance with two steps in flight answers a request whose
    prompt it scheduled in two steps before the second step, which encodes and
    publishes, has run.

    The local folder belongs to one engine: two consumer engines that share
    it would delete the files of each other.
    """

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        transfer_config = vllm_config.ec_transfer_config
        assert transfer_config is not None
        remote_urls = transfer_config.get_from_extra_config("remote_urls", [])
        if isinstance(remote_urls, str):
            remote_urls = [remote_urls]
        self._remote_urls = tuple(str(url).rstrip("/") for url in remote_urls)
        if self.is_consumer and not self._remote_urls:
            raise ValueError(
                "TPUECRemoteConnector needs remote_urls in "
                "ec_connector_extra_config for an EC consumer. Use "
                "TPUECExampleConnector when the producer shares the folder."
            )
        self._fetch_timeout_s = float(
            transfer_config.get_from_extra_config("fetch_timeout_s", 30.0)
        )
        fetch_workers = int(transfer_config.get_from_extra_config("fetch_workers", 8))
        if self._fetch_timeout_s <= 0 or fetch_workers <= 0:
            raise ValueError("fetch_timeout_s and fetch_workers must be positive")
        self._publish_wait_s = float(
            transfer_config.get_from_extra_config("publish_wait_s", 10.0)
        )
        if self._publish_wait_s < 0:
            raise ValueError("publish_wait_s must not be negative")
        self._executor: ThreadPoolExecutor | None = None
        if self.is_consumer and role == ECConnectorRole.SCHEDULER:
            self._executor = ThreadPoolExecutor(
                max_workers=fetch_workers, thread_name_prefix="ec-fetch"
            )
        # Fetch threads. `connections` of a thread maps the URL of a producer
        # host to the connection that the thread keeps.
        self._thread_state = threading.local()
        self._connections_lock = threading.Lock()
        self._all_connections: set[http.client.HTTPConnection] = set()
        # Scheduler side. This state belongs to the scheduler thread; a fetch
        # thread only writes its file.
        self._fetches: dict[str, Future[None]] = {}
        # mm_hash -> ids of the requests that wait for the local file.
        self._waiting: dict[str, set[str]] = {}
        # Local files that this connector fetched, and therefore deletes.
        self._fetched: set[str] = set()
        # Items with a load in a scheduled step that the workers did not
        # confirm yet. A scheduled step can run after the scheduler freed the
        # encoder input, so the file must stay until the confirmation.
        self._loading: set[str] = set()
        self._unavailable: set[str] = set()
        # Worker side: items of the load list of the current step.
        self._loaded: set[str] = set()

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        with self._connections_lock:
            connections, self._all_connections = self._all_connections, set()
        for connection in connections:
            connection.close()
        super().shutdown()

    # ==============================
    # Worker-side methods
    # ==============================

    def start_load_caches(self, encoder_cache: dict[str, Any], **kwargs) -> None:
        super().start_load_caches(encoder_cache, **kwargs)
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECExampleConnectorMetadata)
        self._loaded.update(mm_data.mm_hash for mm_data in metadata.mm_datas)

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        # Confirm the loads of this step to the scheduler-side connector.
        loaded, self._loaded = self._loaded, set()
        return None, loaded or None

    # ==============================
    # Scheduler-side methods
    # ==============================

    def ensure_cache_available(
        self, request: "Request", num_computed_tokens: int
    ) -> bool:
        if self._executor is None:
            return super().ensure_cache_available(request, num_computed_tokens)
        if request.request_id in self._unavailable:
            return False
        ready = True
        for feature in request.mm_features:
            position = feature.mm_position
            if position.offset + position.length <= num_computed_tokens:
                # The language model has consumed this embedding.
                continue
            if not self._ensure_local(feature.identifier, request.request_id):
                ready = False
        return ready

    def take_unavailable_requests(self) -> set[str]:
        unavailable, self._unavailable = self._unavailable, set()
        return unavailable

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        super().update_state_after_alloc(request, index)
        mm_hash = request.mm_features[index].identifier
        if self._executor is not None and mm_hash in self._mm_datas_need_loads:
            # This step loads the file: the request does not wait for it now.
            self._loading.add(mm_hash)
            self._release(mm_hash, request.request_id)

    def update_state_after_free(self, request: "Request", index: int) -> None:
        self._release(request.mm_features[index].identifier, request.request_id)
        super().update_state_after_free(request, index)

    def request_finished(
        self, request: "Request"
    ) -> tuple[bool, dict[str, Any] | None]:
        for feature in request.mm_features:
            self._release(feature.identifier, request.request_id)
        return super().request_finished(request)

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        for mm_hash in connector_output.finished_recving or ():
            self._loading.discard(mm_hash)
            self._delete_if_unused(mm_hash)
        super().update_connector_output(connector_output)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> ECConnectorMetadata:
        # Once for each step: settle the fetches that ended after their last
        # request finished, so that their files do not stay.
        for mm_hash in [h for h, f in self._fetches.items() if f.done()]:
            if mm_hash not in self._waiting:
                self._settle_fetch(mm_hash)
        return super().build_connector_meta(scheduler_output)

    # ==============================
    # Helper functions
    # ==============================

    def _ensure_local(self, mm_hash: str, request_id: str) -> bool:
        """Returns True if the file of `mm_hash` is local; else starts a fetch."""
        assert self._executor is not None
        if SAFE_ITEM_NAME.fullmatch(mm_hash) is None:
            logger.warning(
                "EC item of request %s has a name that is not a file name: %r",
                request_id,
                mm_hash,
            )
            self._unavailable.add(request_id)
            return False
        self._waiting.setdefault(mm_hash, set()).add(request_id)
        fetch = self._fetches.get(mm_hash)
        if fetch is None:
            if self._found_match_for_mm_data(mm_hash):
                return True
            self._fetches[mm_hash] = self._executor.submit(self._fetch, mm_hash)
            return False
        if not fetch.done():
            return False
        error = self._settle_fetch(mm_hash)
        if error is None:
            return True
        logger.warning(
            "EC fetch of %s failed: %s (%r)", mm_hash, error, error.__cause__
        )
        self._unavailable.update(self._waiting.pop(mm_hash))
        return False

    def _settle_fetch(self, mm_hash: str) -> BaseException | None:
        """Forgets a finished fetch and returns its error, if any."""
        error = self._fetches.pop(mm_hash).exception()
        if error is None:
            self._fetched.add(mm_hash)
            self._delete_if_unused(mm_hash)
        return error

    def _release(self, mm_hash: str, request_id: str) -> None:
        """Records that a request does not wait for the file of `mm_hash`."""
        waiting = self._waiting.get(mm_hash)
        if waiting is None:
            return
        waiting.discard(request_id)
        if not waiting:
            del self._waiting[mm_hash]
            self._delete_if_unused(mm_hash)

    def _delete_if_unused(self, mm_hash: str) -> None:
        """Deletes a fetched file that no request and no scheduled step needs."""
        if (
            mm_hash in self._fetched
            and mm_hash not in self._waiting
            and mm_hash not in self._loading
        ):
            self._fetched.discard(mm_hash)
            filename = self._generate_filename_debug(mm_hash, create_folder=False)
            _remove_file_and_empty_folder(filename)

    def _fetch(self, mm_hash: str) -> None:
        """Downloads one embedding into the local folder. Runs in a thread."""
        filename = self._generate_filename_debug(mm_hash)
        partial = f"{filename}.partial"
        deadline = time.monotonic() + self._publish_wait_s
        while True:
            error = self._fetch_once(mm_hash, partial)
            if error is None:
                self._convert_float8(partial)
                # Publish with a rename, so that no rank loads a part of the
                # file.
                os.replace(partial, filename)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(_RETRY_INTERVAL_S)
        _remove_file_and_empty_folder(partial)
        raise LookupError(
            f"no host of {list(self._remote_urls)} has the embedding"
        ) from error

    def _convert_float8(self, path: str) -> None:
        """Rewrites a float8 file in the dtype of the model.

        The conversion runs one time, in the fetch thread. Each TP rank then
        uploads the file as it is, with no conversion in its step.
        """
        tensors = safetensors.torch.load_file(path)
        restored = self._in_model_dtype(tensors)
        if restored is tensors:
            return
        converted = f"{path}.converted"
        safetensors.torch.save_file(restored, converted)
        os.replace(converted, path)

    def _fetch_once(self, mm_hash: str, partial: str) -> Exception | None:
        """Tries each producer host one time. Returns the last error, or None
        when `partial` holds the embedding."""
        error: Exception | None = None
        for base_url in self._remote_urls:
            start = time.perf_counter()
            try:
                num_bytes = self._download(base_url, mm_hash, partial)
            except (OSError, http.client.HTTPException, _StatusError) as e:
                error = e
                continue
            logger.debug(
                "Fetched encoder cache for hash %s: %d bytes in %.1f ms from %s",
                mm_hash,
                num_bytes,
                (time.perf_counter() - start) * 1e3,
                base_url,
            )
            return None
        return error

    def _download(self, base_url: str, mm_hash: str, partial: str) -> int:
        """Copies one embedding from a producer host to `partial`.

        The fetch thread keeps its connection to the host for the next fetch.
        A kept connection can be dead, for example after a restart of the
        file server, so a request that fails on a kept connection runs one
        more time on a new connection.

        Returns the number of bytes. Raises `_StatusError` if the host does
        not have the embedding.
        """
        connections: dict[str, _KeptConnection] | None
        connections = getattr(self._thread_state, "connections", None)
        if connections is None:
            connections = self._thread_state.connections = {}
        kept = connections.get(base_url)
        if kept is not None and time.monotonic() - kept.used_at > _MAX_IDLE_S:
            self._close(connections.pop(base_url).connection)
            kept = None
        while True:
            reused = kept is not None
            if kept is None:
                kept = _KeptConnection(self._connect(base_url), time.monotonic())
                connections[base_url] = kept
            try:
                num_bytes = _get_to_file(kept.connection, f"/ec/{mm_hash}", partial)
            except _StatusError:
                kept.used_at = time.monotonic()
                raise
            except (OSError, http.client.HTTPException):
                # A part of a reply can be in the connection: do not keep it.
                self._close(connections.pop(base_url).connection)
                kept = None
                if not reused:
                    raise
                continue
            kept.used_at = time.monotonic()
            return num_bytes

    def _close(self, connection: http.client.HTTPConnection) -> None:
        connection.close()
        with self._connections_lock:
            self._all_connections.discard(connection)

    def _connect(self, base_url: str) -> http.client.HTTPConnection:
        """Returns a new connection to the file server of a producer host."""
        url = urllib.parse.urlsplit(base_url)
        if url.hostname is None:
            raise ValueError(f"remote_urls has a URL without a host: {base_url!r}")
        connection_class = (
            http.client.HTTPSConnection
            if url.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_class(
            url.hostname, url.port, timeout=self._fetch_timeout_s
        )
        connection.connect()
        # A request is one small packet: send it at once.
        connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self._connections_lock:
            self._all_connections.add(connection)
        return connection


def _get_to_file(connection: http.client.HTTPConnection, route: str, path: str) -> int:
    """Writes the body of `GET route` to `path` and returns its length.

    Raises `_StatusError` for a status other than 200. The connection can then
    serve the next request. After any other error, its state is not known.
    """
    connection.request("GET", route)
    response = connection.getresponse()
    if response.status != 200:
        response.read()
        raise _StatusError(f"{connection.host} replied {response.status} for {route}")
    with open(path, "wb") as out:
        shutil.copyfileobj(response, out, _COPY_CHUNK_BYTES)
        num_bytes = out.tell()
    expected = response.headers.get("Content-Length")
    if expected is None or int(expected) != num_bytes:
        # http.client does not report a body that ends early.
        raise OSError(f"{connection.host} sent {num_bytes} of {expected} bytes")
    return num_bytes


def _remove_file_and_empty_folder(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    # The folder stays if a producer of this host published into it.
    with contextlib.suppress(OSError):
        os.rmdir(os.path.dirname(path))
