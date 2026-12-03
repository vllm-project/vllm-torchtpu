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
"""Engine-core request ingest: prefix block-hash reuse and a stage log.

TPU_INGEST_HASH_REUSE_PROMPTS=N (N > 0) keeps the prompt-block hashes of the
N most recent prompts in the engine core. A new request whose prompt starts
with one of those prompts (multi-turn agentic traffic: each turn appends to
the previous turn's prompt) copies the hashes of the shared full blocks and
hashes only the new tail. Upstream hashes every block of every prompt from
scratch in `Request.__init__`: SHA-256 over a pickled 128-token tuple is
~7.5 us/block on the engine core's input thread, ~9 ms for a 155K-token
prompt and ~20 ms for 300K, all under the GIL the busy loop also needs.

The block hash chain depends only on the token ids of the prefix (plus extra
keys, which are empty for the requests this applies to), so a copied hash is
the hash upstream would compute: same prefix-cache hits, same scheduling,
same tokens. Prefix match is verified on the token ids themselves (int32
arrays, one vectorised compare), never on hashes. Requests with multimodal
features, a LoRA adapter, a cache salt or prompt embeddings take the upstream
path.

The prompt's int32 copy made here is the one `TPU_COMPACT_NEW_REQ_TOKENS`
ships to the workers, so with that flag on the conversion is not paid twice.

TPU_INGEST_STAGE_LOG=1 logs one line per request when the busy loop adds it
to the scheduler: time from the frontend's arrival stamp (render start) to
the input thread's preprocess, preprocess and hashing time, reused blocks,
and time until the busy loop picked the request up. Host-only.

Both off: nothing is patched.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Shared with core/compact_prompt_tokens.py: the int32 prompt copy.
NP_ATTR = "_tpu_prompt_token_ids_np"
_STAGE_ATTR = "_tpu_ingest_stage"


def prompt_array(token_ids) -> np.ndarray | None:
    """Read-only int32 copy of a token-id list, or None if not representable."""
    try:
        arr = np.fromiter(token_ids, dtype=np.int32, count=len(token_ids))
    except (OverflowError, TypeError, ValueError):
        return None
    arr.flags.writeable = False
    return arr


def shared_prefix(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two 1-D arrays."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if len(diff) else n


class _Entry:
    __slots__ = ("arr", "hashes")

    def __init__(self, arr: np.ndarray, hashes: list):
        self.arr = arr
        self.hashes = hashes


class PrefixHashReuse:
    """Wraps a vLLM request block hasher; see the module docstring.

    `hasher(request)` hashes the full blocks after `len(request.block_hashes)`,
    chained from `request.block_hashes[-1]`. Only the first call per request
    (no hashes yet) is changed.
    """

    # Recent entries checked by full compare when no stored prompt ends on a
    # block boundary of the new prompt.
    FALLBACK_CANDIDATES = 4

    def __init__(
        self, hasher, block_size: int, max_prompts: int, max_tokens: int
    ) -> None:
        self._hasher = hasher
        self.block_size = block_size
        self._max_prompts = max_prompts
        self._max_tokens = max_tokens
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        # (num_blocks, last full block bytes) -> entry key
        self._by_end: dict[tuple[int, bytes], int] = {}
        self._tokens = 0
        self._next_key = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.reused_blocks = 0
        self.hashed_blocks = 0

    def __call__(self, request) -> list:
        if request.block_hashes or not self._eligible(request):
            return self._hasher(request)
        bs = self.block_size
        ids = request.prompt_token_ids
        if len(ids) < 2 * bs:
            return self._hasher(request)
        arr = getattr(request, NP_ATTR, None)
        if arr is None or len(arr) != len(ids):
            arr = prompt_array(ids)
            if arr is None:
                return self._hasher(request)
            setattr(request, NP_ATTR, arr)
        with self._lock:
            reused = self._lookup(arr)
        if reused:
            self.hits += 1
            saved = request.block_hashes
            request.block_hashes = list(reused)
            try:
                new = self._hasher(request)
            finally:
                request.block_hashes = saved
            hashes = list(reused)
            hashes.extend(new)
        else:
            self.misses += 1
            new = self._hasher(request)
            hashes = list(new)
        self.reused_blocks += len(reused)
        self.hashed_blocks += len(new)
        stage = getattr(request, _STAGE_ATTR, None)
        if stage is not None:
            stage["reused"] = len(reused)
            stage["hashed"] = len(new)
        # Only prompt blocks: the request is created with no output tokens.
        prompt_blocks = len(ids) // bs
        with self._lock:
            self._insert(arr, hashes[:prompt_blocks])
        return hashes

    @staticmethod
    def _eligible(request) -> bool:
        return (
            not request.mm_features
            and request.lora_request is None
            and not request.cache_salt
            and getattr(request, "prompt_embeds", None) is None
            and isinstance(request.prompt_token_ids, list)
        )

    def _lookup(self, arr: np.ndarray) -> list:
        bs = self.block_size
        n_blocks = len(arr) // bs
        best_key, best_blocks = None, 0
        # Stored prompts whose last full block is a block of the new prompt.
        for m in {k[0] for k in self._by_end}:
            if m > n_blocks or m <= best_blocks:
                continue
            key = self._by_end.get((m, arr[(m - 1) * bs : m * bs].tobytes()))
            if key is None:
                continue
            entry = self._entries[key]
            if np.array_equal(entry.arr[: m * bs], arr[: m * bs]):
                best_key, best_blocks = key, m
        if best_key is None:
            # Partial overlap (edited history): compare a few recent prompts.
            first = arr[:bs]
            checked = 0
            for key in reversed(self._entries):
                if checked >= self.FALLBACK_CANDIDATES:
                    break
                entry = self._entries[key]
                if not np.array_equal(entry.arr[:bs], first):
                    continue
                checked += 1
                blocks = min(shared_prefix(entry.arr, arr) // bs, len(entry.hashes))
                if blocks > best_blocks:
                    best_key, best_blocks = key, blocks
        if best_key is None:
            return []
        self._entries.move_to_end(best_key)
        return self._entries[best_key].hashes[:best_blocks]

    def _insert(self, arr: np.ndarray, hashes: list) -> None:
        if not hashes or self._max_prompts <= 0:
            return
        bs = self.block_size
        m = len(hashes)
        end = (m, arr[(m - 1) * bs : m * bs].tobytes())
        old = self._by_end.get(end)
        if old is not None:
            # Same blocks through the same end: keep one (the newer) entry.
            if np.array_equal(self._entries[old].arr[: m * bs], arr[: m * bs]):
                self._evict(old)
        key = self._next_key
        self._next_key += 1
        self._entries[key] = _Entry(arr, hashes)
        self._by_end[end] = key
        self._tokens += len(arr)
        while self._entries and (
            len(self._entries) > self._max_prompts or self._tokens > self._max_tokens
        ):
            self._evict(next(iter(self._entries)))

    def _evict(self, key: int) -> None:
        entry = self._entries.pop(key)
        self._tokens -= len(entry.arr)
        bs = self.block_size
        m = len(entry.hashes)
        end = (m, entry.arr[(m - 1) * bs : m * bs].tobytes())
        if self._by_end.get(end) == key:
            del self._by_end[end]


def _hash_block_size(hasher, engine_core) -> int | None:
    code = getattr(hasher, "__code__", None)
    closure = getattr(hasher, "__closure__", None)
    if code is not None and closure:
        for name, cell in zip(code.co_freevars, closure):
            if name == "hash_block_size":
                try:
                    value = cell.cell_contents
                except ValueError:
                    break
                if isinstance(value, int) and value > 0:
                    return value
    kv_cfg = getattr(getattr(engine_core, "scheduler", None), "kv_cache_config", None)
    value = getattr(kv_cfg, "hash_block_size", None)
    return value if isinstance(value, int) and value > 0 else None


def _wrap_hasher(engine_core, max_prompts: int, max_tokens: int) -> None:
    hasher = getattr(engine_core, "request_block_hasher", None)
    if hasher is None or isinstance(hasher, PrefixHashReuse):
        return
    bs = _hash_block_size(hasher, engine_core)
    if bs is None:
        logger.warning(
            "TPU_INGEST_HASH_REUSE_PROMPTS: hash block size not found; "
            "block hashing stays upstream."
        )
        engine_core.request_block_hasher = _Unwrappable(hasher)
        return
    engine_core.request_block_hasher = PrefixHashReuse(
        hasher, bs, max_prompts, max_tokens
    )
    logger.info(
        "TPU_INGEST_HASH_REUSE_PROMPTS: engine core reuses prompt block hashes "
        "of %d recent prompts (<= %d tokens, hash block %d tokens).",
        max_prompts,
        max_tokens,
        bs,
    )


class _Unwrappable:
    """Marks a hasher the reuse could not wrap, so it is not retried."""

    def __init__(self, hasher):
        self._hasher = hasher

    def __call__(self, request):
        return self._hasher(request)


def install_ingest_fast() -> None:
    max_prompts = envs.TPU_INGEST_HASH_REUSE_PROMPTS
    stage_log = envs.TPU_INGEST_STAGE_LOG
    if max_prompts <= 0 and not stage_log:
        return
    max_tokens = envs.TPU_INGEST_HASH_REUSE_MAX_TOKENS

    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_ingest_fast", False):
        return
    orig_preprocess = EngineCore.preprocess_add_request
    orig_add = EngineCore.add_request

    def preprocess_add_request(self, request):
        if max_prompts > 0 and not isinstance(
            self.request_block_hasher, (PrefixHashReuse, _Unwrappable)
        ):
            _wrap_hasher(self, max_prompts, max_tokens)
        if not stage_log:
            return orig_preprocess(self, request)
        t0 = time.time()
        req, wave = orig_preprocess(self, request)
        t1 = time.time()
        stage = getattr(req, _STAGE_ATTR, None) or {}
        stage["pre_start"] = t0
        stage["pre_end"] = t1
        setattr(req, _STAGE_ATTR, stage)
        return req, wave

    def add_request(self, request, request_wave: int = 0):
        out = orig_add(self, request, request_wave)
        stage = getattr(request, _STAGE_ATTR, None)
        if stage_log and stage is not None:
            now = time.time()
            arrival = request.arrival_time
            logger.info(
                "INGEST_STAGE id=%s n=%d arrival_to_pre=%.1f pre=%.1f "
                "pre_to_add=%.1f arrival_to_add=%.1f reused=%s hashed=%s",
                request.request_id,
                request.num_prompt_tokens,
                1e3 * (stage["pre_start"] - arrival),
                1e3 * (stage["pre_end"] - stage["pre_start"]),
                1e3 * (now - stage["pre_end"]),
                1e3 * (now - arrival),
                stage.get("reused", "-"),
                stage.get("hashed", "-"),
            )
        return out

    if stage_log:
        # The hasher fills in reused/hashed when it sees the stage dict, so
        # set it before the Request is built: wrap from_engine_core_request.
        from vllm.v1.request import Request

        orig_from = Request.from_engine_core_request.__func__

        def from_engine_core_request(cls, request, block_hasher):
            if block_hasher is None:
                return orig_from(cls, request, block_hasher)

            def staged(req):
                if not req.block_hashes and getattr(req, _STAGE_ATTR, None) is None:
                    setattr(req, _STAGE_ATTR, {})
                return block_hasher(req)

            return orig_from(cls, request, staged)

        Request.from_engine_core_request = classmethod(from_engine_core_request)

    EngineCore.preprocess_add_request = preprocess_add_request
    EngineCore.add_request = add_request
    EngineCore._tpu_ingest_fast = True
    logger.info(
        "TPU_INGEST: hash reuse %s, stage log %s.",
        f"on ({max_prompts} prompts)" if max_prompts > 0 else "off",
        "on" if stage_log else "off",
    )
