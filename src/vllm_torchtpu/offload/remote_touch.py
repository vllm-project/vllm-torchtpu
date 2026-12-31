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
"""Non-blocking UDP MRU touch hints and peer discovery between disagg offload peers.

In shared-DRAM P/D setups (for example ``split=48`` where Decode owns prefix
chunks ``[0, 48)`` and Prefill owns ``[48, inf)``), a queued multi-turn request
waiting on Prefill loses its entire suffix if Decode evicts even one head block
before Prefill admits it.

This module carries lightweight, best-effort UDP ``TOUCH`` hints from Prefill
to Decode (and auto-discovers Decode peers across single- and multi-Prefill
topologies via periodic ``HEARTBEAT``/``HELLO`` beacons to the shared
``global_registry_address`` hub and target-bound ``PEER_LIST`` replies)
without transferring KV bytes, blocking the scheduler, or adding Raiden C++
RPCs. Name resolution and beacons run on a dedicated daemon thread so neither
the scheduler caller nor the receive thread ever blocks on DNS. Decode's
EngineCore main thread drains the bounded inbox inside
``RaidenOffloadingManager.poll_finished_jobs()``.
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
_OP_HEARTBEAT = 3
_OP_PEER_LIST = 4
_HEADER_FMT = "!4sBBHQ16s"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_HEARTBEAT_FMT = "!B3x"
_HEARTBEAT_SIZE = struct.calcsize(_HEARTBEAT_FMT)
_PEER_LIST_TARGET_FMT = "!Q"
_PEER_LIST_TARGET_SIZE = struct.calcsize(_PEER_LIST_TARGET_FMT)
_PEER_ENTRY_HDR_FMT = "!BBH"
_PEER_ENTRY_HDR_SIZE = struct.calcsize(_PEER_ENTRY_HDR_FMT)
_MAX_PACKET_BYTES = 1380
_MAX_KEYS_PER_PACKET = 64
_MAX_PEERS_PER_PACKET = 64
_MAX_KEY_LEN = 64
_DEFAULT_INBOX_MAXLEN = 256
_HELLO_INTERVAL_S = 10.0
_PEER_TTL_S = 90.0
_LOG_INTERVAL_S = 60.0

ROLE_UNKNOWN = 0
ROLE_PREFILL = 1
ROLE_DECODE = 2
_VALID_ROLES = frozenset((ROLE_UNKNOWN, ROLE_PREFILL, ROLE_DECODE))


def infer_touch_role(store_chunk_min: int, store_chunk_max: int | None) -> int:
    """Infer peer role strictly from a half-open chunk-range partition.

    Unpartitioned ``(0, None)`` and bounded middle slices return
    ``ROLE_UNKNOWN`` so non-partitioned deployments keep legacy discovery.
    """
    if store_chunk_min > 0 and store_chunk_max is None:
        return ROLE_PREFILL
    if store_chunk_min == 0 and store_chunk_max is not None:
        return ROLE_DECODE
    return ROLE_UNKNOWN


def _is_touch_target(local_role: int, peer_role: int) -> bool:
    """Whether ``local_role`` should dispatch MRU touch hints to ``peer_role``.

    Decode only receives hints; Prefill targets Decode (and legacy untagged
    peers), never sibling Prefill replicas.
    """
    if local_role == ROLE_DECODE:
        return False
    if local_role == ROLE_PREFILL:
        return peer_role in (ROLE_DECODE, ROLE_UNKNOWN)
    return True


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


def _canonical_ip(host: str, family: int) -> str:
    try:
        return socket.inet_ntop(family, socket.inet_pton(family, host))
    except OSError:
        return host


def encode_hello(instance_id: int, key_namespace: bytes) -> bytes:
    """Encode a 32-byte peer discovery ``HELLO`` datagram."""
    return struct.pack(
        _HEADER_FMT, _MAGIC, _VERSION, _OP_HELLO, 0, instance_id, key_namespace[:16]
    )


def encode_heartbeat(
    instance_id: int,
    key_namespace: bytes,
    *,
    role: int,
) -> bytes:
    """Encode a 36-byte role-tagged ``HEARTBEAT`` datagram."""
    if role not in _VALID_ROLES:
        raise ValueError(f"Invalid remote-touch role: {role!r}")
    return struct.pack(
        _HEADER_FMT,
        _MAGIC,
        _VERSION,
        _OP_HEARTBEAT,
        0,
        instance_id,
        key_namespace[:16],
    ) + struct.pack(_HEARTBEAT_FMT, role)


def encode_peer_list(
    peers: Sequence[tuple[str, int, int]],
    *,
    instance_id: int,
    target_instance_id: int,
    key_namespace: bytes,
    max_packet_bytes: int = _MAX_PACKET_BYTES,
) -> bytes:
    """Encode a target-bound hub ``PEER_LIST`` snapshot of ``(ip, port, role)``."""
    encoded_entries: list[bytes] = []
    cur_bytes = _HEADER_SIZE + _PEER_LIST_TARGET_SIZE
    for ip, port, role in peers:
        if len(encoded_entries) >= _MAX_PEERS_PER_PACKET:
            break
        if role not in _VALID_ROLES or not (1 <= port <= 65535):
            continue
        if ":" in ip:
            af_tag = 6
            family = socket.AF_INET6
        else:
            af_tag = 4
            family = socket.AF_INET
        try:
            ip_bytes = socket.inet_pton(family, ip)
        except OSError:
            continue
        entry = struct.pack(_PEER_ENTRY_HDR_FMT, af_tag, role, port) + ip_bytes
        if cur_bytes + len(entry) > max_packet_bytes:
            break
        encoded_entries.append(entry)
        cur_bytes += len(entry)
    return (
        struct.pack(
            _HEADER_FMT,
            _MAGIC,
            _VERSION,
            _OP_PEER_LIST,
            len(encoded_entries),
            instance_id,
            key_namespace[:16],
        )
        + struct.pack(_PEER_LIST_TARGET_FMT, target_instance_id)
        + b"".join(encoded_entries)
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


def _decode_control_packet(
    data: bytes, expected_namespace: bytes
) -> tuple[int, int, object] | None:
    """Decode any validated remote-touch datagram (hello/touch/heartbeat/peers)."""
    if len(data) < _HEADER_SIZE:
        return None
    magic, version, op, count, instance_id, ns = struct.unpack(
        _HEADER_FMT, data[:_HEADER_SIZE]
    )
    if magic != _MAGIC or version != _VERSION or ns != expected_namespace[:16]:
        return None
    if op in (_OP_HELLO, _OP_TOUCH):
        parsed = decode_packet(data, expected_namespace)
        if parsed is None:
            return None
        return parsed[0], parsed[1], parsed[2]
    if op == _OP_HEARTBEAT:
        if count != 0 or len(data) != _HEADER_SIZE + _HEARTBEAT_SIZE:
            return None
        (role,) = struct.unpack(_HEARTBEAT_FMT, data[_HEADER_SIZE:])
        if role not in _VALID_ROLES:
            return None
        return op, instance_id, (role,)
    if op == _OP_PEER_LIST:
        if (
            count > _MAX_PEERS_PER_PACKET
            or len(data) < _HEADER_SIZE + _PEER_LIST_TARGET_SIZE
        ):
            return None
        offset = _HEADER_SIZE
        (target_instance_id,) = struct.unpack(
            _PEER_LIST_TARGET_FMT, data[offset : offset + _PEER_LIST_TARGET_SIZE]
        )
        offset += _PEER_LIST_TARGET_SIZE
        peers: list[tuple[int, str, int, int]] = []
        for _ in range(count):
            if offset + _PEER_ENTRY_HDR_SIZE > len(data):
                return None
            af_tag, role, port = struct.unpack(
                _PEER_ENTRY_HDR_FMT, data[offset : offset + _PEER_ENTRY_HDR_SIZE]
            )
            offset += _PEER_ENTRY_HDR_SIZE
            if role not in _VALID_ROLES or port == 0:
                return None
            if af_tag == 4:
                ip_len = 4
                family = socket.AF_INET
            elif af_tag == 6:
                ip_len = 16
                family = socket.AF_INET6
            else:
                return None
            if offset + ip_len > len(data):
                return None
            ip_str = socket.inet_ntop(family, data[offset : offset + ip_len])
            offset += ip_len
            peers.append((int(family), ip_str, port, role))
        if offset != len(data):
            return None
        return op, instance_id, (target_instance_id, peers)
    return None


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
        role: int = ROLE_UNKNOWN,
        inbox_maxlen: int = _DEFAULT_INBOX_MAXLEN,
        hello_interval_s: float = _HELLO_INTERVAL_S,
        peer_ttl_s: float = _PEER_TTL_S,
    ) -> None:
        if len(key_namespace) < 16:
            raise ValueError(
                f"key_namespace must be >= 16 bytes, got {len(key_namespace)}"
            )
        if role not in _VALID_ROLES:
            raise ValueError(f"Invalid remote-touch role: {role!r}")
        self._port = int(port)
        self._hello_port = int(hello_port) if hello_port is not None else self._port
        self._namespace = bytes(key_namespace[:16])
        self._instance_id = secrets.randbits(64)
        self._role = int(role)
        self._hello_interval_s = max(float(hello_interval_s), 0.1)
        self._peer_ttl_s = max(float(peer_ttl_s), 1.0)
        self._registry_host = registry_host.strip()
        self._store_server_ip = store_server_ip.strip()
        self._bind_host = bind_host.strip()

        self._family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
        self._registry_host = _canonical_ip(self._registry_host, self._family)
        self._store_server_ip = _canonical_ip(self._store_server_ip, self._family)
        self._bind_host = _canonical_ip(self._bind_host, self._family)
        self._recv_sock = socket.socket(self._family, socket.SOCK_DGRAM)
        try:
            self._recv_sock.bind((bind_host, self._port))
            self._recv_sock.settimeout(0.5)
            self._bound_port = int(self._recv_sock.getsockname()[1])
        except OSError:
            self._recv_sock.close()
            raise

        self._static_peers_raw: list[tuple[str, int]] = list(static_peers)
        has_static = bool(self._static_peers_raw)
        same_host = bool(
            not has_static
            and self._registry_host
            and self._store_server_ip
            and self._registry_host == self._store_server_ip
        )
        same_port = hello_port is None or self._hello_port == self._bound_port
        self._is_hub = same_host and same_port
        self._send_hello = bool(
            not has_static
            and self._registry_host
            and self._hello_port > 0
            and not self._is_hub
        )

        self._send_sock = socket.socket(self._family, socket.SOCK_DGRAM)
        self._send_sock.setblocking(False)

        self._lock = threading.Lock()
        self._resolved_static: dict[tuple[str, int], tuple[str, int]] = {
            (host, p): (_canonical_ip(host, self._family), p)
            for host, p in self._static_peers_raw
            if _is_numeric_ip(host, self._family)
        }
        self._need_static_dns = any(
            not _is_numeric_ip(host, self._family) for host, _ in self._static_peers_raw
        )
        self._unresolved: set[str] = set()  # beacon thread only
        self._discovered_peers: dict[tuple[str, int], float] = {}
        self._peer_roles: dict[tuple[str, int], int] = {}
        self._peer_ids: dict[tuple[str, int], int] = {}
        self._relayed_peers: list[tuple[tuple[str, int], int]] = []
        self._relayed_peers_ts: float = 0.0
        self._inbox: collections.deque[list[bytes]] = collections.deque(
            maxlen=max(int(inbox_maxlen), 1)
        )
        self._stats: dict[str, int] = {
            "hello_sent": 0,
            "hello_recv": 0,
            "peer_lists_sent": 0,
            "peer_lists_recv": 0,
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
            "(role=%d, hub=%s, hello_target=%s, static_peers=%d)",
            bind_host,
            self._bound_port,
            self._role,
            self._is_hub,
            f"{self._registry_host}:{self._hello_port}" if self._send_hello else "off",
            len(self._static_peers_raw),
        )

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def _is_self_endpoint(self, ip: str, port: int) -> bool:
        if port != self._bound_port:
            return False
        canon = _canonical_ip(ip, self._family)
        if self._store_server_ip and canon == self._store_server_ip:
            return True
        return bool(
            self._bind_host
            and self._bind_host not in ("0.0.0.0", "::")
            and canon == self._bind_host
        )

    def _hub_advertise_ip(self) -> str:
        for cand in (self._store_server_ip, self._bind_host):
            if not cand or not _is_numeric_ip(cand, self._family):
                continue
            canon = _canonical_ip(cand, self._family)
            if canon not in ("0.0.0.0", "::"):
                return canon
        return ""

    def _is_active_spoke_locked(self, now: float) -> bool:
        return (
            not self._is_hub
            and self._relayed_peers_ts > 0.0
            and (now - self._relayed_peers_ts) <= self._peer_ttl_s
        )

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
        return _canonical_ip(str(sockaddr[0]), self._family), int(sockaddr[1])

    def _build_beacon_packet(self) -> bytes:
        if self._role == ROLE_UNKNOWN:
            return encode_hello(self._instance_id, self._namespace)
        return encode_heartbeat(
            self._instance_id,
            self._namespace,
            role=self._role,
        )

    def _beacon_loop(self) -> None:
        """Background thread for DNS resolution and periodic discovery beacons."""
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
            with self._lock:
                do_hello = self._send_hello and not self._is_hub
            if do_hello and not self._stop.is_set():
                target = self._resolve_numeric(self._registry_host, self._hello_port)
                if target is not None and not self._stop.is_set():
                    if self._is_self_endpoint(target[0], target[1]):
                        with self._lock:
                            self._is_hub = True
                            self._send_hello = False
                    else:
                        pkt = self._build_beacon_packet()
                        try:
                            self._recv_sock.sendto(pkt, target)
                            with self._lock:
                                self._stats["hello_sent"] += 1
                        except OSError:
                            pass
            self._stop.wait(self._hello_interval_s)

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            addr
            for addr, seen in self._discovered_peers.items()
            if now - seen > self._peer_ttl_s
        ]
        for addr in expired:
            del self._discovered_peers[addr]
            self._peer_roles.pop(addr, None)
            self._peer_ids.pop(addr, None)

    def _peer_list_for_target_locked(
        self,
        target_addr: tuple[str, int],
        target_role: int,
    ) -> list[tuple[str, int, int]]:
        """Build complementary peer list from already-pruned ``_discovered_peers``."""
        peers: list[tuple[str, int, int]] = []
        seen_addrs: set[tuple[str, int]] = set()
        hub_ip = self._hub_advertise_ip()
        if (
            hub_ip
            and (hub_ip, self._bound_port) != target_addr
            and _is_touch_target(target_role, self._role)
        ):
            # A Decode-hosted hub never beacons to itself, so list it here.
            peers.append((hub_ip, self._bound_port, self._role))
            seen_addrs.add((hub_ip, self._bound_port))
        for addr in self._discovered_peers:
            if addr == target_addr or addr in seen_addrs:
                continue
            peer_role = self._peer_roles.get(addr, ROLE_UNKNOWN)
            if _is_touch_target(target_role, peer_role):
                peers.append((addr[0], addr[1], peer_role))
                seen_addrs.add(addr)
        return peers

    def _send_peer_list(
        self,
        target_addr: tuple[str, int],
        target_instance_id: int,
        peers: Sequence[tuple[str, int, int]],
    ) -> None:
        pkt = encode_peer_list(
            peers,
            instance_id=self._instance_id,
            target_instance_id=target_instance_id,
            key_namespace=self._namespace,
        )
        try:
            self._recv_sock.sendto(pkt, target_addr)
            with self._lock:
                self._stats["peer_lists_sent"] += 1
        except OSError:
            pass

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
            decoded = _decode_control_packet(data, self._namespace)
            if decoded is None:
                with self._lock:
                    self._stats["invalid_packets"] += 1
                continue
            op, sender_id, payload = decoded
            if sender_id == self._instance_id:
                # Receiving our own discovery beacon proves registry_host routes
                # back to this process (e.g., via DNS or a Service VIP).
                if op in (_OP_HELLO, _OP_HEARTBEAT):
                    with self._lock:
                        self._is_hub = True
                        self._send_hello = False
                continue
            peer_addr = (_canonical_ip(str(src[0]), self._family), int(src[1]))
            if op in (_OP_HELLO, _OP_HEARTBEAT):
                now = time.monotonic()
                peer_role = (
                    ROLE_UNKNOWN if op == _OP_HELLO else int(payload[0])  # type: ignore[index]
                )
                fanout: list[
                    tuple[tuple[str, int], int, list[tuple[str, int, int]]]
                ] = []
                is_new = False
                with self._lock:
                    if self._static_peers_raw or self._is_active_spoke_locked(now):
                        continue
                    self._prune_expired_locked(now)
                    is_new = peer_addr not in self._discovered_peers
                    prev_role = self._peer_roles.get(peer_addr)
                    self._discovered_peers[peer_addr] = now
                    self._peer_roles[peer_addr] = peer_role
                    self._peer_ids[peer_addr] = sender_id
                    self._stats["hello_recv"] += 1
                    if peer_role != ROLE_DECODE:
                        reply_peers = self._peer_list_for_target_locked(
                            peer_addr, peer_role
                        )
                        fanout.append((peer_addr, sender_id, reply_peers))
                    if is_new or prev_role != peer_role:
                        for other_addr in list(self._discovered_peers):
                            if other_addr == peer_addr:
                                continue
                            other_role = self._peer_roles.get(other_addr, ROLE_UNKNOWN)
                            other_id = self._peer_ids.get(other_addr)
                            if (
                                other_id is not None
                                and other_role != ROLE_DECODE
                                and (
                                    _is_touch_target(other_role, peer_role)
                                    or (
                                        prev_role is not None
                                        and _is_touch_target(other_role, prev_role)
                                    )
                                )
                            ):
                                fanout.append(
                                    (
                                        other_addr,
                                        other_id,
                                        self._peer_list_for_target_locked(
                                            other_addr, other_role
                                        ),
                                    )
                                )
                for target_addr, target_id, peer_entries in fanout:
                    self._send_peer_list(target_addr, target_id, peer_entries)
                if is_new:
                    logger.info(
                        "TPURaidenOffloadingConnector: remote-touch discovered "
                        "peer %s:%d (role=%d)",
                        peer_addr[0],
                        peer_addr[1],
                        peer_role,
                    )
            elif op == _OP_PEER_LIST:
                now = time.monotonic()
                target_id, raw_peers = payload  # type: ignore[misc]
                if target_id != self._instance_id:
                    with self._lock:
                        self._stats["invalid_packets"] += 1
                    continue
                relayed: list[tuple[tuple[str, int], int]] = []
                for family, ip, port, peer_role in raw_peers:
                    if family != int(self._family):
                        continue
                    if self._is_self_endpoint(ip, port):
                        continue
                    relayed.append(((ip, port), peer_role))
                with self._lock:
                    if self._is_hub or self._static_peers_raw:
                        continue
                    self._relayed_peers = relayed
                    self._relayed_peers_ts = now
                    self._discovered_peers.clear()
                    self._peer_roles.clear()
                    self._peer_ids.clear()
                    self._stats["peer_lists_recv"] += 1
            elif op == _OP_TOUCH and payload:
                keys: list[bytes] = payload  # type: ignore[assignment]
                with self._lock:
                    if len(self._inbox) >= (self._inbox.maxlen or 1):
                        self._stats["dropped_overflow"] += 1
                    self._inbox.append(keys)
                    self._stats["recv_batches"] += 1
                    self._stats["recv_keys"] += len(keys)

    def _active_peers_locked(self, now: float) -> list[tuple[str, int]]:
        if self._role == ROLE_DECODE:
            return []
        if self._static_peers_raw:
            peers: list[tuple[str, int]] = []
            seen_set: set[tuple[str, int]] = set()
            for raw_peer in self._static_peers_raw:
                resolved = self._resolved_static.get(raw_peer)
                if (
                    resolved is not None
                    and resolved not in seen_set
                    and not self._is_self_endpoint(resolved[0], resolved[1])
                ):
                    peers.append(resolved)
                    seen_set.add(resolved)
            return peers
        self._prune_expired_locked(now)
        peers = []
        seen_set = set()
        for addr in self._discovered_peers:
            peer_role = self._peer_roles.get(addr, ROLE_UNKNOWN)
            if addr not in seen_set and _is_touch_target(self._role, peer_role):
                peers.append(addr)
                seen_set.add(addr)
        if self._relayed_peers and (now - self._relayed_peers_ts) <= self._peer_ttl_s:
            for addr, peer_role in self._relayed_peers:
                if addr not in seen_set and _is_touch_target(self._role, peer_role):
                    peers.append(addr)
                    seen_set.add(addr)
        return peers

    def _active_peers(self) -> list[tuple[str, int]]:
        """Return pre-resolved numeric ``(ip, port)`` touch targets only."""
        now = time.monotonic()
        with self._lock:
            return self._active_peers_locked(now)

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
        now = time.monotonic()
        with self._lock:
            snap = dict(self._stats)
            snap["active_peers"] = len(self._active_peers_locked(now))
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
