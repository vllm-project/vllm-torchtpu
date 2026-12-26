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
"""Non-blocking UDP MRU touch hints between disagg offload peers.

In shared-DRAM P/D setups (for example ``split=48`` where Decode owns prefix
chunks ``[0, 48)`` and Prefill owns ``[48, inf)``), a queued multi-turn request
waiting on Prefill loses its entire suffix if Decode evicts even one head block
before Prefill admits it.

This module carries lightweight, best-effort UDP ``TOUCH`` hints from Prefill
to Decode (and auto-discovers Decode peers via periodic ``HELLO`` beacons to
the shared ``global_registry_address`` host) without transferring KV bytes,
blocking the scheduler, or adding Raiden C++ RPCs. Name resolution and ``HELLO``
beacons run on a dedicated daemon thread so neither the scheduler caller nor the
receive thread ever blocks on DNS. Decode's EngineCore main thread drains the
bounded inbox inside ``RaidenOffloadingManager.poll_finished_jobs()``.
"""

from __future__ import annotations

import collections
import contextlib
import secrets
import socket
import struct
import threading
import time
from collections.abc import Sequence

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MAGIC = b"RMTU"
_VERSION = 1
_OP_HELLO = 1
_OP_TOUCH = 2
_HEADER_FMT = "!4sBBHQ16s"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MAX_PACKET_BYTES = 1380
_MAX_KEYS_PER_PACKET = 64
_MAX_KEY_LEN = 64
_DEFAULT_INBOX_MAXLEN = 256
_HELLO_INTERVAL_S = 10.0
_PEER_TTL_S = 90.0
_LOG_INTERVAL_S = 60.0


def parse_host_port(addr: str) -> tuple[str, int] | None:
    """Parse ``host:port`` or ``[ipv6]:port`` into ``(host, port)``."""
    text = addr.strip()
    if not text:
        return None
    if text.startswith("["):
        end = text.find("]")
        if end < 0 or end + 2 > len(text) or text[end + 1] != ":":
            return None
        host = text[1:end].strip()
        port_s = text[end + 2 :].strip()
    else:
        if text.count(":") != 1:
            return None
        host, port_s = text.split(":", 1)
        host = host.strip()
        port_s = port_s.strip()
    if not host:
        return None
    try:
        port = int(port_s)
    except ValueError:
        return None
    if not (1 <= port <= 65535):
        return None
    return host, port


def parse_peer_list(raw: str) -> list[tuple[str, int]]:
    """Parse comma-separated ``host:port`` peers; raise ValueError if malformed."""
    out: list[tuple[str, int]] = []
    if not raw.strip():
        return out
    for item in raw.split(","):
        stripped = item.strip()
        if not stripped:
            raise ValueError(f"Malformed remote-touch peer list {raw!r}: empty entry")
        parsed = parse_host_port(stripped)
        if parsed is None:
            raise ValueError(
                f"Malformed remote-touch peer {stripped!r}; "
                "expected host:port or [ipv6]:port"
            )
        out.append(parsed)
    return out


def _is_numeric_ip(host: str, family: int) -> bool:
    try:
        socket.inet_pton(family, host)
        return True
    except OSError:
        return False


def encode_hello(instance_id: int, key_namespace: bytes) -> bytes:
    """Encode a 32-byte peer discovery ``HELLO`` datagram."""
    return struct.pack(
        _HEADER_FMT, _MAGIC, _VERSION, _OP_HELLO, 0, instance_id, key_namespace[:16]
    )


def encode_touch_packets(
    keys: Sequence[bytes],
    *,
    instance_id: int,
    key_namespace: bytes,
    max_packet_bytes: int = _MAX_PACKET_BYTES,
) -> list[bytes]:
    """Pack ``keys`` into MTU-safe ``TOUCH`` datagrams in reverse chunk order.

    Reverse chunk order preserves head-newest MRU semantics across multi-packet
    batches when the receiver calls tail-first release on each batch in order.
    """
    valid_keys = [
        k for k in keys if isinstance(k, bytes) and 1 <= len(k) <= _MAX_KEY_LEN
    ]
    if not valid_keys:
        return []
    chunks: list[list[bytes]] = []
    cur: list[bytes] = []
    cur_bytes = _HEADER_SIZE
    for key in valid_keys:
        entry_bytes = 2 + len(key)
        if cur and (
            cur_bytes + entry_bytes > max_packet_bytes
            or len(cur) >= _MAX_KEYS_PER_PACKET
        ):
            chunks.append(cur)
            cur = []
            cur_bytes = _HEADER_SIZE
        cur.append(key)
        cur_bytes += entry_bytes
    if cur:
        chunks.append(cur)

    ns = key_namespace[:16]
    packets: list[bytes] = []
    for chunk in reversed(chunks):
        parts = [
            struct.pack(
                _HEADER_FMT,
                _MAGIC,
                _VERSION,
                _OP_TOUCH,
                len(chunk),
                instance_id,
                ns,
            )
        ]
        for key in chunk:
            parts.append(struct.pack("!H", len(key)))
            parts.append(key)
        packets.append(b"".join(parts))
    return packets


def decode_packet(
    data: bytes, expected_namespace: bytes
) -> tuple[int, int, list[bytes]] | None:
    """Decode and validate a ``HELLO`` or ``TOUCH`` datagram.

    Returns ``(op, instance_id, keys)`` or ``None`` if invalid/mismatched.
    """
    if len(data) < _HEADER_SIZE:
        return None
    magic, version, op, count, instance_id, ns = struct.unpack(
        _HEADER_FMT, data[:_HEADER_SIZE]
    )
    if magic != _MAGIC or version != _VERSION or ns != expected_namespace[:16]:
        return None
    if op == _OP_HELLO:
        if count != 0 or len(data) != _HEADER_SIZE:
            return None
        return op, instance_id, []
    if op != _OP_TOUCH or count == 0 or count > _MAX_KEYS_PER_PACKET:
        return None
    offset = _HEADER_SIZE
    keys: list[bytes] = []
    for _ in range(count):
        if offset + 2 > len(data):
            return None
        (klen,) = struct.unpack("!H", data[offset : offset + 2])
        offset += 2
        if klen == 0 or klen > _MAX_KEY_LEN or offset + klen > len(data):
            return None
        keys.append(data[offset : offset + klen])
        offset += klen
    if offset != len(data):
        return None
    return op, instance_id, keys


class RemoteTouchTransport:
    """Best-effort, non-blocking UDP peer discovery and MRU touch channel."""

    def __init__(
        self,
        *,
        port: int,
        key_namespace: bytes,
        bind_host: str = "0.0.0.0",
        registry_host: str = "",
        hello_port: int | None = None,
        store_server_ip: str = "",
        static_peers: Sequence[tuple[str, int]] = (),
        inbox_maxlen: int = _DEFAULT_INBOX_MAXLEN,
        hello_interval_s: float = _HELLO_INTERVAL_S,
        peer_ttl_s: float = _PEER_TTL_S,
    ) -> None:
        if len(key_namespace) < 16:
            raise ValueError(
                f"key_namespace must be >= 16 bytes, got {len(key_namespace)}"
            )
        self._port = int(port)
        self._hello_port = int(hello_port) if hello_port is not None else self._port
        self._namespace = bytes(key_namespace[:16])
        self._instance_id = secrets.randbits(64)
        self._hello_interval_s = max(float(hello_interval_s), 0.1)
        self._peer_ttl_s = max(float(peer_ttl_s), 1.0)
        self._registry_host = registry_host.strip()
        self._store_server_ip = store_server_ip.strip()
        self._send_hello = bool(
            self._registry_host
            and self._hello_port > 0
            and self._registry_host != self._store_server_ip
        )

        self._family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
        self._recv_sock = socket.socket(self._family, socket.SOCK_DGRAM)
        try:
            self._recv_sock.bind((bind_host, self._port))
            self._recv_sock.settimeout(0.5)
            self._bound_port = int(self._recv_sock.getsockname()[1])
        except OSError:
            self._recv_sock.close()
            raise

        self._send_sock = socket.socket(self._family, socket.SOCK_DGRAM)
        self._send_sock.setblocking(False)

        self._lock = threading.Lock()
        self._static_peers_raw: list[tuple[str, int]] = list(static_peers)
        self._resolved_static: dict[tuple[str, int], tuple[str, int]] = {
            (host, p): (host, p)
            for host, p in self._static_peers_raw
            if _is_numeric_ip(host, self._family)
        }
        self._need_static_dns = any(
            not _is_numeric_ip(host, self._family) for host, _ in self._static_peers_raw
        )
        self._unresolved: set[str] = set()  # beacon thread only
        self._discovered_peers: dict[tuple[str, int], float] = {}
        self._inbox: collections.deque[list[bytes]] = collections.deque(
            maxlen=max(int(inbox_maxlen), 1)
        )
        self._stats: dict[str, int] = {
            "hello_sent": 0,
            "hello_recv": 0,
            "sent_packets": 0,
            "sent_keys": 0,
            "send_errors": 0,
            "recv_batches": 0,
            "recv_keys": 0,
            "refreshed_keys": 0,
            "dropped_overflow": 0,
            "invalid_packets": 0,
        }
        self._last_log = time.monotonic()
        self._stop = threading.Event()
        self._recv_thread = threading.Thread(
            target=self._recv_loop,
            name=f"raiden-remote-touch-rx-{self._bound_port}",
            daemon=True,
        )
        self._recv_thread.start()
        self._beacon_thread: threading.Thread | None = None
        if self._send_hello or self._need_static_dns:
            self._beacon_thread = threading.Thread(
                target=self._beacon_loop,
                name=f"raiden-remote-touch-tx-{self._bound_port}",
                daemon=True,
            )
            self._beacon_thread.start()
        logger.info(
            "TPURaidenOffloadingConnector: remote-touch UDP active on %s:%d "
            "(hello_target=%s, static_peers=%d)",
            bind_host,
            self._bound_port,
            f"{self._registry_host}:{self._hello_port}" if self._send_hello else "off",
            len(self._static_peers_raw),
        )

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def _resolve_numeric(self, host: str, port: int) -> tuple[str, int] | None:
        if _is_numeric_ip(host, self._family):
            return host, port
        try:
            infos = socket.getaddrinfo(host, port, self._family, socket.SOCK_DGRAM)
        except (OSError, UnicodeError) as exc:
            if host not in self._unresolved:
                self._unresolved.add(host)
                logger.warning(
                    "TPURaidenOffloadingConnector: remote-touch cannot resolve "
                    "%r (%s); touch hints through it stay off until it does",
                    host,
                    exc,
                )
            return None
        self._unresolved.discard(host)
        sockaddr = infos[0][4]
        return str(sockaddr[0]), int(sockaddr[1])

    def _beacon_loop(self) -> None:
        """Background thread for DNS resolution and periodic HELLO beacons."""
        hello_pkt = encode_hello(self._instance_id, self._namespace)
        while not self._stop.is_set():
            if self._need_static_dns:
                resolved_updates: dict[tuple[str, int], tuple[str, int]] = {}
                for raw_peer in self._static_peers_raw:
                    if self._stop.is_set():
                        return
                    if _is_numeric_ip(raw_peer[0], self._family):
                        continue
                    addr = self._resolve_numeric(raw_peer[0], raw_peer[1])
                    if addr is not None:
                        resolved_updates[raw_peer] = addr
                if resolved_updates:
                    with self._lock:
                        self._resolved_static.update(resolved_updates)
            if self._send_hello and not self._stop.is_set():
                target = self._resolve_numeric(self._registry_host, self._hello_port)
                if target is not None and not self._stop.is_set():
                    try:
                        self._recv_sock.sendto(hello_pkt, target)
                        with self._lock:
                            self._stats["hello_sent"] += 1
                    except OSError:
                        pass
            self._stop.wait(self._hello_interval_s)

    def _recv_loop(self) -> None:
        """Receive-only thread: never performs DNS or KVCacheStore access."""
        while not self._stop.is_set():
            try:
                data, src = self._recv_sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                continue
            decoded = decode_packet(data, self._namespace)
            if decoded is None:
                with self._lock:
                    self._stats["invalid_packets"] += 1
                continue
            op, sender_id, keys = decoded
            if sender_id == self._instance_id:
                continue
            peer_addr = (str(src[0]), int(src[1]))
            if op == _OP_HELLO:
                now = time.monotonic()
                with self._lock:
                    is_new = peer_addr not in self._discovered_peers
                    self._discovered_peers[peer_addr] = now
                    self._stats["hello_recv"] += 1
                if is_new:
                    logger.info(
                        "TPURaidenOffloadingConnector: remote-touch discovered "
                        "peer %s:%d",
                        peer_addr[0],
                        peer_addr[1],
                    )
            elif op == _OP_TOUCH and keys:
                with self._lock:
                    if len(self._inbox) >= (self._inbox.maxlen or 1):
                        self._stats["dropped_overflow"] += 1
                    self._inbox.append(keys)
                    self._stats["recv_batches"] += 1
                    self._stats["recv_keys"] += len(keys)

    def _active_peers(self) -> list[tuple[str, int]]:
        """Return pre-resolved numeric ``(ip, port)`` targets only."""
        now = time.monotonic()
        with self._lock:
            expired = [
                addr
                for addr, seen in self._discovered_peers.items()
                if now - seen > self._peer_ttl_s
            ]
            for addr in expired:
                del self._discovered_peers[addr]
            peers: list[tuple[str, int]] = []
            seen_set: set[tuple[str, int]] = set()
            for raw_peer in self._static_peers_raw:
                resolved = self._resolved_static.get(raw_peer)
                if resolved is not None and resolved not in seen_set:
                    peers.append(resolved)
                    seen_set.add(resolved)
            for addr in self._discovered_peers:
                if addr not in seen_set:
                    peers.append(addr)
                    seen_set.add(addr)
        return peers

    def send_keys(self, keys: Sequence[bytes]) -> int:
        """Non-blocking dispatch of ``keys`` to pre-resolved numeric peers."""
        if self._stop.is_set() or not keys:
            return 0
        peers = self._active_peers()
        if not peers:
            return 0
        packets = encode_touch_packets(
            keys, instance_id=self._instance_id, key_namespace=self._namespace
        )
        if not packets:
            return 0
        sent_pkts = 0
        errors = 0
        any_peer_ok = False
        for peer in peers:
            peer_ok = True
            for pkt in packets:
                try:
                    self._send_sock.sendto(pkt, peer)
                    sent_pkts += 1
                except OSError:
                    errors += 1
                    peer_ok = False
                    break
            if peer_ok:
                any_peer_ok = True
        sent_keys = len(keys) if any_peer_ok else 0
        with self._lock:
            self._stats["sent_packets"] += sent_pkts
            self._stats["sent_keys"] += sent_keys
            self._stats["send_errors"] += errors
        self._maybe_log_stats()
        return sent_keys

    def drain_inbox(self, max_batches: int = 4) -> list[list[bytes]]:
        """Pop up to ``max_batches`` validated touch batches (main thread)."""
        limit = max(int(max_batches), 0)
        if limit == 0:
            return []
        out: list[list[bytes]] = []
        with self._lock:
            while self._inbox and len(out) < limit:
                out.append(self._inbox.popleft())
        self._maybe_log_stats()
        return out

    def record_refreshed(self, count: int) -> None:
        """Record local host DRAM keys refreshed from drained remote hints."""
        if count <= 0:
            return
        with self._lock:
            self._stats["refreshed_keys"] += int(count)
        self._maybe_log_stats()

    def snapshot_stats(self) -> dict[str, int]:
        with self._lock:
            snap = dict(self._stats)
            snap["active_peers"] = len(self._discovered_peers) + len(
                self._resolved_static
            )
            snap["inbox_depth"] = len(self._inbox)
            return snap

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        if now - self._last_log < _LOG_INTERVAL_S:
            return
        self._last_log = now
        s = self.snapshot_stats()
        if not (
            s["sent_packets"]
            or s["recv_batches"]
            or s["send_errors"]
            or s["invalid_packets"]
            or s["refreshed_keys"]
        ):
            return
        logger.info(
            "remote-touch stats: peers=%d sent_pkts=%d sent_keys=%d "
            "send_err=%d recv_batches=%d recv_keys=%d refreshed_keys=%d "
            "overflow=%d invalid=%d inbox=%d",
            s["active_peers"],
            s["sent_packets"],
            s["sent_keys"],
            s["send_errors"],
            s["recv_batches"],
            s["recv_keys"],
            s["refreshed_keys"],
            s["dropped_overflow"],
            s["invalid_packets"],
            s["inbox_depth"],
        )

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        with contextlib.suppress(OSError):
            self._recv_sock.close()
        with contextlib.suppress(OSError):
            self._send_sock.close()
        self._recv_thread.join(timeout=2.0)
        if self._beacon_thread is not None:
            self._beacon_thread.join(timeout=0.5)
