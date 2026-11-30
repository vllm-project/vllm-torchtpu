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
"""HTTP server for the encoder-cache (EC) files of a producer host.

A producer instance with `TPUECExampleConnector` publishes each embedding as
`<root>/<mm_hash>/encoder_cache.safetensors`. This server lets consumers on
other hosts fetch those files (see `tpu_remote_connector`), and deletes each
file `--retention-s` seconds after its last use, so that the folder stays
bounded. The producer renews the time of a file for each request that uses
it, and publishes a deleted file again when a request needs it. Run the server
next to the producer instance:

    python -m vllm_torchtpu.distributed.ec_transfer.ec_file_server \
        --root /dev/shm/ec --port 8300

Routes:
    GET /ec/<mm_hash>   The file of one embedding, or 404.
    GET /health         200 when the server runs.

The server has no authentication: bind it to a network that only the consumer
hosts can reach.
"""

import argparse
import contextlib
import http.server
import os
import re
import threading
import time

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

EC_FILE_NAME = "encoder_cache.safetensors"
# A name that is one path component: no separator and no leading dot. vLLM
# joins a LoRA name and the hash of an item with ":".
SAFE_ITEM_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.:-]{0,254}")
_ITEM_ROUTE = re.compile(r"/ec/([^/?#]+)")
_SEND_CHUNK_BYTES = 16 << 20


def item_path(root: str, mm_hash: str) -> str:
    """Returns the file of one embedding under `root`."""
    return os.path.join(root, mm_hash, EC_FILE_NAME)


def delete_expired(root: str, retention_s: float, now: float) -> int:
    """Deletes the embeddings whose file time is older than `retention_s`.

    Also deletes files that a producer left behind in the middle of a write.
    Returns the number of deleted embeddings.
    """
    deleted = 0
    with os.scandir(root) as entries:
        folders = [entry.path for entry in entries if entry.is_dir()]
    for folder in folders:
        try:
            # A new folder is still empty: its producer is about to write.
            folder_expired = now - os.stat(folder).st_mtime > retention_s
            with os.scandir(folder) as entries:
                files = [entry.path for entry in entries if entry.is_file()]
        except FileNotFoundError:
            continue
        for path in files:
            try:
                if now - os.stat(path).st_mtime <= retention_s:
                    continue
                os.unlink(path)
            except FileNotFoundError:
                # The producer renamed the file, or another sweep deleted it.
                continue
            deleted += path.endswith(EC_FILE_NAME)
        if folder_expired:
            # The folder stays if it holds a file that is in retention.
            with contextlib.suppress(OSError):
                os.rmdir(folder)
    return deleted


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # A consumer keeps its connection. With Nagle's algorithm, the header of
    # a reply on a kept connection can wait for the acknowledgment of the
    # consumer.
    disable_nagle_algorithm = True
    # Set by `make_server`.
    root = ""

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_bytes(200, b"ok\n")
            return
        match = _ITEM_ROUTE.fullmatch(self.path)
        if match is None or SAFE_ITEM_NAME.fullmatch(match.group(1)) is None:
            self._send_bytes(404, b"not found\n")
            return
        try:
            with open(item_path(self.root, match.group(1)), "rb") as file:
                self._send_file(file.fileno())
        except (FileNotFoundError, NotADirectoryError):
            self._send_bytes(404, b"not found\n")
        except (BrokenPipeError, ConnectionResetError):
            # The consumer closed the connection; it repeats the fetch.
            self.close_connection = True

    def _send_file(self, fd: int) -> None:
        size = os.fstat(fd).st_size
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        offset = 0
        while offset < size:
            # Kernel copy: the embedding does not pass through Python.
            sent = os.sendfile(
                self.connection.fileno(),
                fd,
                offset,
                min(size - offset, _SEND_CHUNK_BYTES),
            )
            if sent == 0:
                # The file became shorter. The consumer detects the missing
                # bytes from Content-Length.
                self.close_connection = True
                return
            offset += sent

    def _send_bytes(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        logger.debug("%s %s", self.address_string(), format % args)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # The fetch threads of all consumer hosts can connect at one time. The
    # default queue of 5 drops connection requests of such a burst, and a
    # consumer then waits 1 s before it sends the next one.
    request_queue_size = 256


def make_server(root: str, host: str, port: int) -> http.server.ThreadingHTTPServer:
    """Returns a server for the embeddings under `root`; port 0 picks a port."""
    handler = type("ECFileHandler", (_Handler,), {"root": root})
    return _Server((host, port), handler)


def _sweep_forever(root: str, retention_s: float, interval_s: float) -> None:
    while True:
        time.sleep(interval_s)
        try:
            deleted = delete_expired(root, retention_s, time.time())
        except OSError:
            logger.exception("EC file sweep failed for %s", root)
            continue
        if deleted:
            logger.info("Deleted %d expired encoder-cache files", deleted)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", required=True, help="shared_storage_path of the producer instance."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument(
        "--retention-s",
        type=float,
        default=600.0,
        help="Delete an embedding this many seconds after its last use by "
        "the producer. 0 keeps every file.",
    )
    args = parser.parse_args(argv)
    if args.retention_s < 0:
        parser.error("--retention-s must not be negative")

    os.makedirs(args.root, exist_ok=True)
    if args.retention_s > 0:
        interval_s = min(30.0, max(1.0, args.retention_s / 4))
        threading.Thread(
            target=_sweep_forever,
            args=(args.root, args.retention_s, interval_s),
            name="ec-file-sweep",
            daemon=True,
        ).start()
    server = make_server(args.root, args.host, args.port)
    logger.info(
        "Serving encoder-cache files of %s on %s:%d (retention %.0f s)",
        args.root,
        args.host,
        server.server_address[1],
        args.retention_s,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
