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
"""Segment-cached prompt tokenization (model_features ``segment_tokenize``).

Off by default: it replaces vLLM's renderer tokenization and its per-field A/B
is pending. Exact only for tokenizers that `SegmentTokenizer.eligible` accepts;
the others keep vLLM's path. Design, fallbacks and host RAM:
docs/reference/segment_tokenize.md.
"""

from __future__ import annotations

import copy
import json
import re
import sys
import threading
import weakref
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from tokenizers import Tokenizer  # pyrefly: ignore[missing-import]

logger = init_logger(__name__)

# Host RAM budget of one tokenizer's segment cache, in bytes.
CACHE_BYTES = 384 << 20

# Pieces shorter than this are re-encoded every time (cheap) rather than
# cached, so the cache holds message bodies, not template glue.
_MIN_CACHED_CHARS = 64

# Cache entry: (charged bytes, token ids).
_Entry = tuple[int, list[int]]


def _entry_bytes(entry: _Entry) -> int:
    return entry[0]


def _has_metaspace_first(node: Any) -> bool:
    """True if a serialized pre-tokenizer contains Metaspace with
    ``prepend_scheme="first"``."""
    if isinstance(node, dict):
        if node.get("type") == "Metaspace" and node.get("prepend_scheme") == "first":
            return True
        return any(_has_metaspace_first(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_metaspace_first(v) for v in node)
    return False


class SegmentTokenizer:
    """Encodes text exactly as ``backend.encode(text, add_special_tokens=False)``."""

    def __init__(self, backend: Tokenizer, max_cached_bytes: int):
        from vllm.utils.cache import LRUCache

        # Private copy: transformers mutates truncation/padding on the shared
        # backend per call, which must not leak into these encodes.
        self._backend = copy.deepcopy(backend)
        self._backend.no_truncation()
        self._backend.no_padding()
        added = self._backend.get_added_tokens_decoder()
        self._added_id = {tok.content: tid for tid, tok in added.items()}
        alts: list[str] = sorted(self._added_id, key=len, reverse=True)
        # Longest-first alternation is leftmost-longest, the rule of the
        # tokenizers added-token matcher.
        self._split = re.compile("|".join(re.escape(a) for a in alts))
        # One shared int object per id: cached lists hold pointers to them.
        largest_id = max(self._backend.get_vocab(with_added_tokens=True).values())
        self._ints = list(range(largest_id + 1))
        self._cache: LRUCache[str, _Entry] = LRUCache(
            max_cached_bytes, getsizeof=_entry_bytes
        )
        # Guards `_cache` only; encode_batch runs without it.
        self._lock = threading.Lock()

    @staticmethod
    def eligible(backend: Tokenizer) -> str | None:
        """Return why ``backend`` cannot use the piecewise path, or None."""
        if backend.encode_special_tokens:
            return "encode_special_tokens is set"
        added = backend.get_added_tokens_decoder()
        if not added:
            # Nothing to split at: the whole prompt would be one piece.
            return "no added tokens"
        for tok in added.values():
            if tok.normalized or tok.lstrip or tok.rstrip or tok.single_word:
                return f"added token {tok.content!r} is not a hard split point"
        if _has_metaspace_first(json.loads(backend.to_str()).get("pre_tokenizer")):
            # It prepends only at offset 0 of the full text, not per piece.
            return "Metaspace pre-tokenizer with prepend_scheme='first'"
        return None

    def encode(self, text: str) -> list[int]:
        pieces: list[tuple[bool, str]] = []  # (is_added_token, text)
        pos = 0
        for m in self._split.finditer(text):
            if m.start() > pos:
                pieces.append((False, text[pos : m.start()]))
            pieces.append((True, m.group()))
            pos = m.end()
        if pos < len(text):
            pieces.append((False, text[pos:]))

        found: dict[str, list[int]] = {}
        todo: dict[str, None] = {}  # new pieces, in order, once each
        with self._lock:
            for is_added, piece in pieces:
                if is_added or piece in found or piece in todo:
                    continue
                entry = self._cache.get(piece)
                if entry is None:
                    todo[piece] = None
                else:
                    found[piece] = entry[1]
        if todo:
            encs = self._backend.encode_batch(list(todo), add_special_tokens=False)
            for piece, enc in zip(todo, encs):
                found[piece] = list(map(self._ints.__getitem__, enc.ids))
            with self._lock:
                for piece in todo:
                    if len(piece) >= _MIN_CACHED_CHARS and piece not in self._cache:
                        ids = found[piece]
                        # Key text (1, 2 or 4 B/char) plus one pointer per id.
                        size = sys.getsizeof(piece) + 8 * len(ids)
                        self._cache.put_if_fits(piece, (size, ids))

        out: list[int] = []
        for is_added, piece in pieces:
            if is_added:
                out.append(self._added_id[piece])
            else:
                out.extend(found[piece])
        return out


def _backend_of(tokenizer: Any) -> Tokenizer | None:
    from transformers import TokenizersBackend

    if not isinstance(tokenizer, TokenizersBackend):
        return None
    return tokenizer.backend_tokenizer


# id(tokenizer) -> (weak reference to it, its SegmentTokenizer or None). The
# entry (and its cache) goes when the tokenizer is collected; the reference
# check keeps a new tokenizer at a reused address from getting a stale entry.
_INSTANCES: dict[int, tuple[weakref.ref, SegmentTokenizer | None]] = {}
_INSTANCES_LOCK = threading.Lock()


def _forget(key: int, ref: weakref.ref) -> None:
    # Runs from garbage collection, maybe while this thread holds the lock: no
    # lock here (dict operations are atomic).
    entry = _INSTANCES.get(key)
    if entry is not None and entry[0] is ref:
        del _INSTANCES[key]


def get_segment_tokenizer(tokenizer: Any, max_cached_bytes: int):
    """One ``SegmentTokenizer`` per vLLM tokenizer object, or None if ineligible."""
    key = id(tokenizer)
    with _INSTANCES_LOCK:
        entry = _INSTANCES.get(key)
        if entry is not None and entry[0]() is tokenizer:
            return entry[1]
        seg = None
        backend = _backend_of(tokenizer)
        if backend is None:
            reason = "no HF tokenizers backend"
        elif tokenizer.split_special_tokens:
            reason = "split_special_tokens is set"
        else:
            reason = SegmentTokenizer.eligible(backend)
        if reason is None:
            seg = SegmentTokenizer(backend, max_cached_bytes)
            logger.info(
                "segment tokenize: piecewise prompt tokenization on "
                "(%d added tokens, cache %d bytes).",
                len(seg._added_id),
                max_cached_bytes,
            )
        else:
            logger.warning(
                "segment tokenize: falling back to full tokenization: %s",
                reason,
            )
        ref = weakref.ref(tokenizer, lambda ref, key=key: _forget(key, ref))
        _INSTANCES[key] = (ref, seg)
        return seg


# vLLM's BaseRenderer._tokenize_prompt, saved when the patch replaces it.
_original: Any = None


def _segment_tokenize_prompt(self, prompt, params):
    kwargs = params.get_encode_kwargs()
    if kwargs.get("add_special_tokens") or self._wants_offsets(prompt, params):
        return _original(self, prompt, params)
    seg = get_segment_tokenizer(self.get_tokenizer(), CACHE_BYTES)
    if seg is None:
        return _original(self, prompt, params)
    ids = seg.encode(prompt["prompt"])
    max_length = kwargs.get("max_length")
    if kwargs.get("truncation") and max_length is not None and len(ids) > max_length:
        # Over-long prompt: keep the tokenizer's own truncation semantics.
        return _original(self, prompt, params)
    return self._build_tokens_prompt(ids, prompt, offset_mapping=None)


def patch_renderer_segment_tokenize() -> bool | None:
    """Route eligible ``BaseRenderer._tokenize_prompt`` calls through the cache.

    Runs before the renderer is built (``BaseRenderer.__init__`` binds the
    method). Returns False while the feature is off, so the registry retries at
    the next lifecycle boundary.
    """
    global _original
    from vllm_torchtpu import model_features

    if not model_features.current().segment_tokenize:
        return False
    from vllm.renderers import base as renderer_base

    cls = renderer_base.BaseRenderer
    if cls._tokenize_prompt is _segment_tokenize_prompt:
        return None
    _original = cls._tokenize_prompt
    cls._tokenize_prompt = _segment_tokenize_prompt
    logger.info("segment tokenize: patched BaseRenderer._tokenize_prompt")
    return None
