# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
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
"""HBM block eviction age tracking and hardware wastage attribute helpers."""

import time
from collections.abc import Iterable, Mapping
from typing import Any

from vllm_torchtpu.telemetry.lru import BoundedLRU


class BlockEvictionTracker:
    """Tracks HBM block evictions, LRU horizon, and session eviction timestamps."""

    def __init__(self, maxsize: int = 131072, session_maxsize: int = 65536) -> None:
        self._evicted_at: BoundedLRU[Any, float] = BoundedLRU(maxsize)
        self._block_owner: BoundedLRU[Any, str] = BoundedLRU(maxsize)
        self._session_evicted_ts: BoundedLRU[str, float] = BoundedLRU(session_maxsize)
        self._session_evicted_wall_ms: BoundedLRU[str, int] = BoundedLRU(
            session_maxsize
        )
        self._session_cleared_ts: BoundedLRU[str, float] = BoundedLRU(session_maxsize)
        self._dirty_sessions: set[str] = set()
        self._last_evicted_ts: float | None = None
        self._last_evicted_wall_ms: int | None = None

    def register_session_blocks(
        self, session_id: str | None, block_hashes: Iterable[Any]
    ) -> None:
        """Associate `block_hashes` with `session_id` for eviction tracking."""
        if not session_id:
            return
        for blk_hash in block_hashes:
            if blk_hash is not None:
                self._block_owner.put(blk_hash, session_id)

    def record_eviction(
        self,
        block_hash: Any,
        now: float | None = None,
        wall_time_ms: int | None = None,
        *,
        session_id: str | None = None,
    ) -> None:
        if block_hash is None and not session_id:
            return
        ts = time.monotonic() if now is None else now
        evict_wall = (
            int(time.time() * 1000) if wall_time_ms is None else int(wall_time_ms)
        )
        if block_hash is not None:
            self._evicted_at.put(block_hash, ts)
        self._last_evicted_ts = ts
        self._last_evicted_wall_ms = evict_wall

        owner = session_id or (
            self._block_owner.peek(block_hash) if block_hash is not None else None
        )
        if owner is not None:
            self._session_cleared_ts.pop(owner)
            evicted = self._session_evicted_ts.put(owner, ts)
            if evicted is not None:
                self._dirty_sessions.discard(evicted[0])
            self._session_evicted_wall_ms.put(owner, evict_wall)
            self._dirty_sessions.add(owner)

    def last_evicted_pair(self) -> list[float | int | None]:
        """Return `[last_evicted_monotonic_ts, last_evicted_wall_ms]`."""
        return [self._last_evicted_ts, self._last_evicted_wall_ms]

    def merge_last_evicted(self, ts: float, wall_ms: int) -> None:
        """Advance pool-wide last eviction watermark if `ts` is newer."""
        if self._last_evicted_ts is None or ts > self._last_evicted_ts:
            self._last_evicted_ts = ts
            self._last_evicted_wall_ms = wall_ms

    def session_evicted_ts(self, session_id: str | None) -> float | None:
        """Return monotonic timestamp when `session_id` blocks were evicted."""
        if not session_id:
            return None
        return self._session_evicted_ts.peek(session_id)

    def session_evicted_at_ms(self, session_id: str | None) -> int | None:
        """Return epoch-ms timestamp when `session_id` blocks were evicted."""
        if not session_id:
            return None
        return self._session_evicted_wall_ms.peek(session_id)

    def clear_session_eviction(
        self,
        session_id: str | None,
        *,
        up_to_ts: float | None = None,
    ) -> None:
        """Clear per-session eviction state and record watermark up to `up_to_ts`."""
        if not session_id:
            return
        cur_ts = self._session_evicted_ts.peek(session_id)
        if cur_ts is not None and up_to_ts is not None and cur_ts > up_to_ts:
            return
        if cur_ts is not None:
            self._session_evicted_ts.pop(session_id)
            self._session_evicted_wall_ms.pop(session_id)
            self._dirty_sessions.discard(session_id)
        watermark = (
            max(cur_ts, up_to_ts)
            if (cur_ts is not None and up_to_ts is not None)
            else (cur_ts if cur_ts is not None else up_to_ts)
        )
        if watermark is not None:
            prev_cleared = self._session_cleared_ts.peek(session_id)
            if prev_cleared is None or watermark > prev_cleared:
                self._session_cleared_ts.put(session_id, watermark)

    def time_since_eviction_ms(
        self,
        missed_block_hashes: Iterable[Any],
        now: float | None = None,
        *,
        session_id: str | None = None,
    ) -> float | None:
        """Return ms since latest eviction in `missed_block_hashes` or session."""
        ts_now = time.monotonic() if now is None else now
        latest_evict: float | None = None
        for blk_hash in missed_block_hashes:
            evict_ts = self._evicted_at.peek(blk_hash)
            if evict_ts is not None and (
                latest_evict is None or evict_ts > latest_evict
            ):
                latest_evict = evict_ts
        if latest_evict is None and session_id:
            latest_evict = self._session_evicted_ts.peek(session_id)
        if latest_evict is None:
            return None
        return max(0.0, (ts_now - latest_evict) * 1000.0)

    def pop_dirty_session_state(self) -> dict[str, list[float | int]]:
        """Pop and return sessions whose eviction timestamp changed since flush."""
        if not self._dirty_sessions:
            return {}
        dirty = tuple(self._dirty_sessions)
        self._dirty_sessions.clear()
        out: dict[str, list[float | int]] = {}
        for sid in dirty:
            ts = self._session_evicted_ts.peek(sid)
            wall_ms = self._session_evicted_wall_ms.peek(sid)
            if ts is not None and wall_ms is not None:
                out[sid] = [float(ts), int(wall_ms)]
        return out

    def export_recent_session_state(
        self, limit: int = 1024
    ) -> dict[str, list[float | int]]:
        """Export up to `limit` most recent evicted sessions (`0` exports all)."""
        items = self._session_evicted_ts.recent_items(limit)
        out: dict[str, list[float | int]] = {}
        for sid, ts in items:
            wall_ms = self._session_evicted_wall_ms.peek(sid)
            if wall_ms is not None:
                out[sid] = [float(ts), int(wall_ms)]
        return out

    def import_session_state(self, data: Mapping[str, Any]) -> None:
        """Merge same-host per-session eviction state synced from EngineCore."""
        for sid, pair in data.items():
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            ts = float(pair[0])
            wall_ms = int(pair[1])
            cleared_ts = self._session_cleared_ts.peek(sid)
            cur_ts = self._session_evicted_ts.peek(sid)
            if (cleared_ts is None or ts > cleared_ts) and (
                cur_ts is None or ts > cur_ts
            ):
                self._session_evicted_ts.put(sid, ts)
                self._session_evicted_wall_ms.put(sid, wall_ms)
            self.merge_last_evicted(ts, wall_ms)

    def clear(self) -> None:
        self._evicted_at.clear()
        self._block_owner.clear()
        self._session_evicted_ts.clear()
        self._session_evicted_wall_ms.clear()
        self._session_cleared_ts.clear()
        self._dirty_sessions.clear()
        self._last_evicted_ts = None
        self._last_evicted_wall_ms = None

    def __len__(self) -> int:
        return len(self._evicted_at)


def extract_hardware_span_attributes(
    *,
    kv_transfer_params: Mapping[str, Any] | None = None,
    num_external_computed_tokens: int = 0,
    time_since_eviction_ms: float | None = None,
    lru_horizon_ms: float | None = None,
    session_evicted_at_ms: int | None = None,
    tpu_shape_padding_tokens: int | None = None,
) -> dict[str, Any]:
    """Build hardware-level OTel span attributes from EngineCore outputs."""
    attrs: dict[str, Any] = {}
    if time_since_eviction_ms is not None:
        attrs["vllm.kv_cache.time_since_eviction_ms"] = round(
            float(time_since_eviction_ms), 3
        )
    if lru_horizon_ms is not None:
        attrs["vllm.kv_cache.lru_horizon_ms"] = round(float(lru_horizon_ms), 3)
    if session_evicted_at_ms is not None:
        attrs["vllm.kv_cache.session_evicted_at_ms"] = int(session_evicted_at_ms)
    if tpu_shape_padding_tokens is not None and tpu_shape_padding_tokens >= 0:
        attrs["vllm.tpu.shape_padding_tokens"] = int(tpu_shape_padding_tokens)
    if num_external_computed_tokens > 0:
        attrs["vllm.kv_cache.external_computed_tokens"] = int(
            num_external_computed_tokens
        )
        has_non_dram_source = bool(
            kv_transfer_params
            and (
                kv_transfer_params.get("remote_tokens") is not None
                or kv_transfer_params.get("ssd_tokens") is not None
            )
        )
        if not has_non_dram_source:
            attrs.setdefault(
                "vllm.kv_cache.dram_tokens", int(num_external_computed_tokens)
            )
    if kv_transfer_params:
        for src_key, attr_key in (
            ("dram_tokens", "vllm.kv_cache.dram_tokens"),
            ("dram_bytes", "vllm.kv_cache.dram_bytes"),
            ("dram_ms", "vllm.kv_cache.dram_ms"),
            ("ssd_tokens", "vllm.kv_cache.ssd_tokens"),
            ("ssd_bytes", "vllm.kv_cache.ssd_bytes"),
            ("ssd_ms", "vllm.kv_cache.ssd_ms"),
            ("remote_tokens", "vllm.kv_cache.remote_tokens"),
            ("kv_transfer_ms", "vllm.kv_cache.transfer_ms"),
            ("tpu_shape_padding_tokens", "vllm.tpu.shape_padding_tokens"),
            ("time_since_eviction_ms", "vllm.kv_cache.time_since_eviction_ms"),
            ("lru_horizon_ms", "vllm.kv_cache.lru_horizon_ms"),
            ("session_evicted_at_ms", "vllm.kv_cache.session_evicted_at_ms"),
        ):
            val = kv_transfer_params.get(src_key)
            if val is not None:
                attrs[attr_key] = val
    return attrs
