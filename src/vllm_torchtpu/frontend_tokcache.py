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
"""Prefix tokenization cache for chat prompts in OpenAI-compatible serving.

Caches whole tokenized prompts, each addressable by the prefixes that end at a
``<|im_start|>`` boundary, so a multi-turn conversation reuses the token ids of
its earlier turns and encodes only the new suffix. Installed by
``additional_config["tpu_frontend"]["tokenize_prefix_cache"]`` (off by
default; see ``frontend_options``).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)
_LOG_PREFIX = "tpu_frontend.tokenize_prefix_cache:"

BOUNDARY = "<|im_start|>"
_BOUNDARY_B = BOUNDARY.encode("utf-8")


# Size limits of the installed cache: at most 2048 prompts and, by default,
# 256M cached token ids per API server (tpu_frontend.
# tokenize_prefix_cache_max_tokens sets the latter); the least recently used
# entries are evicted first.
MAX_ENTRIES = 2048
MAX_TOKENS = 256_000_000
# Prompts shorter than this are encoded directly.
MIN_TOKENS = 2048
# The first VERIFY_FIRST cached encodes are checked against a full encode, and
# any mismatch disables the cache.
VERIFY_FIRST = 8
LOG_PERIOD_S = 60.0


class _Entry:
    __slots__ = (
        "ids",
        "bounds",
        "bpos",
        "keys",
        "ntok",
        "prefix_str",
        "prefix_hash",
        "refs",
    )

    def __init__(
        self,
        ids: list[int],
        bounds: list[tuple[int, int]],
        keys: list[bytes],
        bpos: list[int] | None = None,
        prefix_str: str = "",
        prefix_hash=None,
    ):
        self.ids = ids  # list[int] of token ids for the full prompt
        self.bounds = bounds  # [(byte_pos, tok_idx)] for each boundary (pos>0)
        self.bpos = bpos if bpos is not None else [bp for bp, _ in bounds]
        self.keys = keys  # prefix keys registered for this entry
        self.ntok = len(ids)
        self.prefix_str = prefix_str
        self.prefix_hash = prefix_hash
        self.refs = 0  # index keys that point at this entry


class PrefixTokenCache:
    """Thread-safe LRU of tokenized prompts addressable by boundary prefixes.

    A prompt's entry takes over every prefix key it shares with older
    entries, and an entry left with no key is dropped at once: the next turn
    of a conversation replaces the entry of the turn before it.
    """

    def __init__(
        self,
        encode_fn,
        boundary_id: int,
        *,
        max_entries: int = MAX_ENTRIES,
        max_tokens: int = MAX_TOKENS,
        min_tokens: int = MIN_TOKENS,
        verify_first: int = VERIFY_FIRST,
        verify_every: int = 0,
        log_period_s: float = LOG_PERIOD_S,
    ):
        self._encode = encode_fn  # str -> list[int] (full, no truncation)
        self._bid = boundary_id
        self._max_entries = max_entries
        self._max_tokens = max_tokens
        self._min_tokens = min_tokens
        self._verify_first = verify_first
        self._verify_every = verify_every
        self._log_period = log_period_s
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._index: dict[bytes, tuple[int, int]] = {}  # key -> (eid, tok_idx)
        self._next_eid = 0
        self._total_tokens = 0
        self.disabled = False
        # stats
        self.calls = self.hits = self.misses = self.verified = 0
        self.tokens_reused = self.tokens_encoded = 0
        self.time_hit_s = self.time_miss_s = 0.0
        self.miss_tokens = 0
        self._last_log = time.monotonic()

    # ------------------------------------------------------------------ keys
    @staticmethod
    def _boundaries(b: bytes) -> list[int]:
        out = []
        find = b.find
        p = find(_BOUNDARY_B, 1)
        while p != -1:
            out.append(p)
            p = find(_BOUNDARY_B, p + len(_BOUNDARY_B))
        return out

    @staticmethod
    def _prefix_keys_with_state(
        b: bytes,
        bpos: list[int],
        h=None,
        prev: int = 0,
        offset: int = 0,
    ) -> tuple[list[bytes], hashlib.blake2b]:
        if h is None:
            h = hashlib.blake2b(digest_size=16)
        mv = memoryview(b)
        keys = []
        for p in bpos:
            h.update(mv[prev:p])
            prev = p
            keys.append((p + offset).to_bytes(6, "little") + h.copy().digest())
        return keys, h

    # --------------------------------------------------------------- encode
    def encode(self, text: str) -> list[int]:
        with self._lock:
            if self.disabled:
                entries = None
            else:
                self.calls += 1
                # The prefix scan below reads this snapshot without the lock,
                # so other threads can look up and insert while it runs.
                entries = tuple(self._entries.values())
        if entries is None:
            return self._encode(text)
        t0 = time.perf_counter()

        # Incremental multi-turn fast path: if `text` starts with a cached
        # entry's prefix up to its last `<|im_start|>` boundary, reuse its
        # UTF-8 boundary offsets and blake2b prefix keys and only encode/hash
        # the new suffix turns.
        matched_entry: _Entry | None = None
        for e in reversed(entries):
            cpos0 = len(e.prefix_str)
            if (
                cpos0 > 0
                and e.prefix_hash is not None
                and len(text) > cpos0
                and text.startswith(BOUNDARY, cpos0)
                and text.startswith(e.prefix_str)
            ):
                matched_entry = e
                break

        b: bytes | None = None
        # Read below only when matched_entry is set, which also sets them.
        p0 = 0
        suf_text = ""
        suf_b = b""
        if matched_entry is not None:
            # The match loop above takes only entries that have a hash.
            assert matched_entry.prefix_hash is not None
            cpos0 = len(matched_entry.prefix_str)
            p0 = matched_entry.bpos[-1]
            suf_text = text[cpos0:]
            suf_b = suf_text.encode("utf-8", "surrogatepass")
            suf_bpos_rel = self._boundaries(suf_b)
            if suf_bpos_rel:
                bpos = matched_entry.bpos + [p0 + sp for sp in suf_bpos_rel]
                suf_keys, prefix_hash = self._prefix_keys_with_state(
                    suf_b, suf_bpos_rel, matched_entry.prefix_hash.copy(), 0, p0
                )
                keys = matched_entry.keys + suf_keys
                last_cpos = text.rfind(BOUNDARY)
                prefix_str = (
                    text[:last_cpos] if last_cpos > 0 else matched_entry.prefix_str
                )
            else:
                bpos = matched_entry.bpos
                keys = matched_entry.keys
                prefix_hash = matched_entry.prefix_hash.copy()
                prefix_str = matched_entry.prefix_str
        else:
            b = text.encode("utf-8", "surrogatepass")
            bpos = self._boundaries(b)
            if not bpos:
                return self._encode(text)
            keys, prefix_hash = self._prefix_keys_with_state(b, bpos)
            last_cpos = text.rfind(BOUNDARY)
            prefix_str = text[:last_cpos] if last_cpos > 0 else ""

        hit = None
        with self._lock:
            for i in range(len(keys) - 1, -1, -1):
                v = self._index.get(keys[i])
                if v is not None:
                    e = self._entries.get(v[0])
                    if e is not None:
                        self._entries.move_to_end(v[0])
                        hit = (i, v[1], e)
                        break
        ids: list[int]
        if hit is not None:
            bi, tok_idx, e = hit
            p = bpos[bi]
            if matched_entry is not None and p == p0:
                suffix = suf_text
            elif matched_entry is not None and p > p0:
                suffix = suf_b[p - p0 :].decode("utf-8", "surrogatepass")
            else:
                if b is None:
                    b = text.encode("utf-8", "surrogatepass")
                suffix = b[p:].decode("utf-8", "surrogatepass")
            suf_ids = self._encode(suffix)
            # Boundary <-> token correspondence check on the suffix.
            nb_suffix = len(bpos) - bi
            bt = []
            idx = -1
            bid = self._bid
            try:
                for _ in range(nb_suffix):
                    idx = suf_ids.index(bid, idx + 1)
                    bt.append(idx)
                ok = suf_ids[0] == bid if suf_ids else False
                try:
                    suf_ids.index(bid, idx + 1)
                    ok = False  # more boundary tokens than boundary substrings
                except ValueError:
                    pass
            except ValueError:
                ok = False
            if not ok:
                logger.warning_once(
                    "%s boundary/token mismatch; full encode", _LOG_PREFIX
                )
                return self._encode(text)
            ids = e.ids[:tok_idx]
            ids.extend(suf_ids)
            # boundary token offsets: reuse the entry's slice for the shared prefix
            bounds = e.bounds[:bi]
            bounds.extend((bpos[bi + j], tok_idx + bt[j]) for j in range(nb_suffix))
            with self._lock:
                self.hits += 1
                self.tokens_reused += tok_idx
                self.tokens_encoded += len(suf_ids)
                # The slot is taken under the lock, so each of the first
                # verify_first hits is checked once, whatever the threads do.
                verify = self.verified < self._verify_first or bool(
                    self._verify_every and self.hits % self._verify_every == 0
                )
                if verify:
                    self.verified += 1
            if verify:
                full = self._encode(text)
                if full != ids:
                    self._disable()
                    logger.error(
                        "%s verify mismatch (len %d vs %d); disabling "
                        "the tokenize prefix cache permanently",
                        _LOG_PREFIX,
                        len(full),
                        len(ids),
                    )
                    return full
            with self._lock:
                self.time_hit_s += time.perf_counter() - t0
        else:
            if b is None:
                b = text.encode("utf-8", "surrogatepass")
            ids = self._encode(text)
            # boundary token offsets via C-level list.index scans; the k-th
            # boundary substring (pos > 0) must be the k-th boundary token
            # after an optional leading one, and there must be no extras.
            bid = self._bid
            idx = 0 if (ids and ids[0] == bid and b.startswith(_BOUNDARY_B)) else -1
            bounds = []
            try:
                for p in bpos:
                    idx = ids.index(bid, idx + 1)
                    bounds.append((p, idx))
                try:
                    ids.index(bid, idx + 1)
                    bounds = None
                except ValueError:
                    pass
            except ValueError:
                bounds = None
            with self._lock:
                self.misses += 1
                self.miss_tokens += len(ids)
                self.tokens_encoded += len(ids)
                self.time_miss_s += time.perf_counter() - t0
            if bounds is None:
                return ids

        if len(ids) >= self._min_tokens:
            self._insert(
                ids,
                bounds,
                keys,
                bpos=bpos,
                prefix_str=prefix_str,
                prefix_hash=prefix_hash,
            )
        self._maybe_log()
        return ids

    def _insert(
        self,
        ids: list[int],
        bounds: list[tuple[int, int]],
        keys: list[bytes],
        *,
        bpos: list[int] | None = None,
        prefix_str: str = "",
        prefix_hash=None,
    ):
        if len(ids) > self._max_tokens or self._max_entries <= 0:
            # It cannot fit: inserting it first would evict every cached
            # prompt and then the prompt itself.
            return
        with self._lock:
            if self.disabled:
                return
            eid = self._next_eid
            self._next_eid += 1
            e = _Entry(
                ids,
                bounds,
                keys,
                bpos=bpos,
                prefix_str=prefix_str,
                prefix_hash=prefix_hash,
            )
            self._entries[eid] = e
            self._total_tokens += e.ntok
            idx = self._index
            for j, k in enumerate(keys):
                prev = idx.get(k)
                idx[k] = (eid, bounds[j][1])
                e.refs += 1
                if prev is not None:
                    owner = self._entries[prev[0]]
                    owner.refs -= 1
                    if owner.refs == 0:
                        # Its token ids can no longer be served: every hit
                        # is found through the index.
                        del self._entries[prev[0]]
                        self._total_tokens -= owner.ntok
            while self._entries and (
                len(self._entries) > self._max_entries
                or self._total_tokens > self._max_tokens
            ):
                old_eid, old = self._entries.popitem(last=False)
                self._total_tokens -= old.ntok
                for k in old.keys:
                    v = idx.get(k)
                    if v is not None and v[0] == old_eid:
                        del idx[k]

    def _disable(self) -> None:
        """Turn the cache off for good and free its entries at once."""
        with self._lock:
            self.disabled = True
            self._entries.clear()
            self._index.clear()
            self._total_tokens = 0

    def stats(self) -> dict:
        with self._lock:
            return self._stats_locked()

    def _stats_locked(self) -> dict:
        ns_per_tok = (
            (self.time_miss_s / self.miss_tokens * 1e9) if self.miss_tokens else 0.0
        )
        saved = self.tokens_reused * ns_per_tok / 1e9
        return dict(
            calls=self.calls,
            hits=self.hits,
            misses=self.misses,
            hit_rate=round(self.hits / max(1, self.hits + self.misses), 3),
            tokens_reused=self.tokens_reused,
            tokens_encoded=self.tokens_encoded,
            est_time_saved_s=round(saved, 2),
            miss_ms_per_1k_tok=round(ns_per_tok / 1e3, 3),
            hit_time_s=round(self.time_hit_s, 2),
            entries=len(self._entries),
            cached_tokens=self._total_tokens,
            verified=self.verified,
            disabled=self.disabled,
        )

    def _maybe_log(self):
        now = time.monotonic()
        with self._lock:
            if now - self._last_log < self._log_period:
                return
            self._last_log = now
            stats = self._stats_locked()
        logger.debug("%s stats %s", _LOG_PREFIX, stats)


_INSTALLED = False


def _build_cache_for(
    tokenizer, max_tokens: int = MAX_TOKENS
) -> PrefixTokenCache | None:
    """Create the cache around a private copy of the Rust tokenizer."""
    # Both are in the pinned environment. If either import fails, the error
    # reaches _tokenize_prompt's handler, which logs it and turns the cache off.
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        logger.warning(
            "%s tokenizer %s is not a Hugging Face fast tokenizer, so it has no "
            "Rust backend to copy; not enabled",
            _LOG_PREFIX,
            type(tokenizer).__name__,
        )
        return None
    backend: Tokenizer = tokenizer.backend_tokenizer
    boundary_id = tokenizer.convert_tokens_to_ids(BOUNDARY)
    if not isinstance(boundary_id, int) or boundary_id < 0:
        logger.warning("%s %s not in vocab; not enabled", _LOG_PREFIX, BOUNDARY)
        return None
    # Per-thread private copies: no truncation/padding state, no RefCell
    # borrow conflicts with the vLLM tokenizer pool.
    blob = backend.to_str()
    local = threading.local()

    def get_tok():
        t = getattr(local, "tok", None)
        if t is None:
            t = Tokenizer.from_str(blob)
            t.no_truncation()
            t.no_padding()
            local.tok = t
        return t

    def encode(s: str) -> list[int]:
        # NB: Tokenizer.encode() holds the GIL for the whole call (measured:
        # a spinning event-loop thread drops to ~1% throughput), whereas
        # encode_batch() runs inside py.allow_threads like vLLM's stock path.
        return get_tok().encode_batch([s], add_special_tokens=False)[0].ids

    # Safety checks: the boundary token is atomic, and neither the copy's
    # post-processor nor the tokenizer itself adds a token, with
    # add_special_tokens on or off (the cached path serves both).
    probe = "x<|im_start|>user\nhi<|im_end|>\n"
    t = get_tok()
    probe_ids = encode(probe)
    if (
        t.encode("a", add_special_tokens=True).ids
        != t.encode("a", add_special_tokens=False).ids
        or probe_ids != tokenizer(probe, add_special_tokens=False)["input_ids"]
        or probe_ids != tokenizer(probe, add_special_tokens=True)["input_ids"]
        or probe_ids.count(boundary_id) != 1
    ):
        logger.warning("%s tokenizer safety probe failed; not enabled", _LOG_PREFIX)
        return None
    return PrefixTokenCache(encode, boundary_id, max_tokens=max_tokens)


class _RendererCaches:
    """The installed wrapper's caches, one per renderer, and its off switch.

    Each renderer gets a cache of its own tokenizer, built on its first
    eligible prompt (``None`` when that tokenizer cannot have one) and freed
    with the renderer. Every read and write takes one lock, and a cache is
    built under it, so a renderer's cache is built at most once.
    """

    def __init__(self, max_tokens: int):
        self._max_tokens = max_tokens
        self._lock = threading.Lock()
        self._caches: weakref.WeakKeyDictionary[Any, PrefixTokenCache | None] = (
            weakref.WeakKeyDictionary()
        )
        self._off = False

    def is_off(self) -> bool:
        with self._lock:
            return self._off

    def turn_off(self) -> None:
        """For good: every later prompt takes vLLM's tokenization, and every
        cache is dropped, which frees its entries."""
        with self._lock:
            self._off = True
            self._caches.clear()

    def get(self, renderer) -> PrefixTokenCache | None:
        with self._lock:
            if self._off:
                return None
            if renderer in self._caches:
                return self._caches[renderer]
            try:
                cache = _build_cache_for(renderer.get_tokenizer(), self._max_tokens)
            except Exception:
                # Off before the lock is released, so a thread waiting for it
                # does not build again; the wrapper's handler logs the error.
                self._off = True
                self._caches.clear()
                raise
            self._caches[renderer] = cache
        if cache is not None:
            logger.info(
                "%s active: incremental prompt tokenization at %s boundaries (pid %d)",
                _LOG_PREFIX,
                BOUNDARY,
                os.getpid(),
            )
        return cache


def maybe_install_tokenize_prefix_cache(max_tokens: int = MAX_TOKENS) -> bool:
    """Monkeypatch BaseRenderer._tokenize_prompt (API server). Idempotent.

    ``max_tokens`` bounds the token ids each renderer's cache keeps.
    """
    global _INSTALLED
    if _INSTALLED:
        return False
    try:
        from vllm.renderers import base as rbase
        from vllm.renderers.hf import HfRenderer
    except Exception as e:  # pragma: no cover
        logger.warning(
            "%s cannot import vLLM renderer (%r); not enabled", _LOG_PREFIX, e
        )
        return False

    orig = rbase.BaseRenderer._tokenize_prompt
    # Turned off by the first unexpected error or a verify mismatch.
    caches = _RendererCaches(max_tokens)

    def _tokenize_prompt(self, prompt, params):
        if caches.is_off():
            return orig(self, prompt, params)
        try:
            if (
                isinstance(self, HfRenderer)
                and not self._wants_offsets(prompt, params)
                and not prompt.get("multi_modal_data")
                and isinstance(prompt.get("prompt"), str)
            ):
                kw = params.get_encode_kwargs()
                plain = set(kw) <= {"truncation", "max_length", "add_special_tokens"}
                max_len = kw.get("max_length")
                # Truncation without a max_length truncates to the tokenizer's
                # model_max_length, which only vLLM's path applies.
                if plain and not (kw.get("truncation") and max_len is None):
                    cache = caches.get(self)
                    if cache is not None:
                        ids = cache.encode(prompt["prompt"])
                        if cache.disabled:
                            # A verify mismatch turned it off for good and
                            # freed its entries: drop it at once.
                            caches.turn_off()
                        if not (
                            kw.get("truncation")
                            and max_len is not None
                            and len(ids) > max_len
                        ):
                            return self._build_tokens_prompt(ids, prompt)
        except Exception as e:  # never break serving
            # The first unexpected error turns the cache off for good: a vLLM
            # change that breaks this wrapper would otherwise fail, and log, on
            # every request. Dropping the caches frees their entries.
            caches.turn_off()
            logger.warning(
                "%s %s in the cached tokenization (%s); the cache is off and "
                "every prompt now uses vLLM's tokenization",
                _LOG_PREFIX,
                type(e).__name__,
                e,
            )
        return orig(self, prompt, params)

    rbase.BaseRenderer._tokenize_prompt = _tokenize_prompt
    _INSTALLED = True
    logger.info(
        "%s installed BaseRenderer._tokenize_prompt patch (pid %d)",
        _LOG_PREFIX,
        os.getpid(),
    )
    return True
