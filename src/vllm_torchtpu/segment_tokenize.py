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
"""Exact segment-cached prompt tokenization for long multi-turn chat prompts.

Opt-in with ``VLLM_TPU_SEGMENT_TOKENIZE=1``.

Why: the API server tokenizes the whole chat-templated prompt on every turn.
HF fast tokenizers run ~1.5-2.5 us/token on one core, so a 500k-token agent
turn spends ~0.75-1.25 s in ``tokenizer(prompt)`` before the request reaches
the engine -- directly on TTFT, with the device idle. Consecutive turns of a
conversation share almost all of that text.

How (and why it is exact): an HF ``tokenizers`` pipeline first splits the
input on added-token occurrences (leftmost-longest), then normalizes,
pre-tokenizes and BPE-encodes each remaining piece independently. When every
added token is ``lstrip=False``, ``rstrip=False`` and
``single_word=False``, and the tokenizer does not encode special tokens as
text, that first split is a pure function of the raw string, so

    encode(text) == concat(encode(piece) for piece in split(text))

holds piece by piece. Added tokens with ``normalized=True`` are matched in a
second pass on the pieces the first leaves; they are accepted when the
normalizer keeps the text and none of them can overlap a ``normalized=False``
token, since the two passes then split as one. Chat templates put added tokens
(``<|user|>``, ``<|assistant|>``, ``<tool_response>``, ...) around every
message, so each message body is one piece. This module performs the same split, serves
pieces already seen from an LRU cache keyed by the piece text, and encodes
only new pieces -- in one ``encode_batch_fast`` call (``encode_batch``
without character offsets, which nothing here reads), so a cold long prompt is
also encoded across cores. Tokenizers that do not satisfy the conditions
above, or requests that need offsets, special-token insertion or tokenizer
truncation, take vLLM's original path unchanged.

A new piece longer than ``2 * _CUT_CHARS`` is cut, after a newline that a
non-whitespace character follows, into parts of about ``_CUT_CHARS``, and the
parts are encoded in the same ``encode_batch_fast`` call, so one long message (a
new conversation, a large tool result) is encoded across cores too. That is
exact when no pre-token can span such a newline: the normalizer keeps the
text and every pre-tokenizer step is a ``ByteLevel`` step without its own
regex or an isolating ``Split`` by a pattern in ``_NEWLINE_BOUNDARY_SPLITS``
(DeepSeek V3/V4's); other tokenizers encode each piece whole.

Prefix reuse (``VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS=N``): the split, the
piece slicing, hashing and lookup and the id copy above still run over the
whole prompt in Python, ~0.05 ms per 1,000 tokens the previous turn already
had. With N > 0 the tokenizer keeps the ids of the N most recent prompts and
where each added token ends in them. A new prompt takes the ids of the longest
recent prompt it shares text with, up to the last added token inside the
shared text, and splits and encodes only the rest. The split up to the end
``e`` of an added token that starts at ``s`` is the same in both texts unless
an added token could match across ``e``: that needs ``text[p:e]`` to be a
proper prefix of an added token for some ``p <= s``, which is checked, and
such an end is not reused. The ids before ``e`` are then those of the same
pieces, and the rest is split from ``e`` as the full scan would.
"""

from __future__ import annotations

import bisect
import copy
import json
import re
import threading
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from vllm_torchtpu.core import packed_prompt_ids
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Pieces shorter than this are re-encoded every time (cheap) rather than
# cached, so the cache holds message bodies, not template glue.
_MIN_CACHED_CHARS = 64

# A new piece longer than twice this is cut into parts of about this many
# characters, encoded across cores in one encode_batch_fast call.
_CUT_CHARS = 1024

# Isolating pre-tokenizer Split patterns none of whose matches spans a newline
# that a non-whitespace character follows (DeepSeek V3/V4's). The last one
# also ends every pre-token at such a newline: the newline ends any letter,
# punctuation or whitespace match, and no alternative starts with a newline
# and goes on to a non-whitespace character.
_NEWLINE_SPLIT = (
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+"
    "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
    "| ?[\\p{P}\\p{S}]+[\r\n]*"
    "|\\s*[\r\n]+"
    "|\\s+(?!\\S)"
    "|\\s+"
)
_NEWLINE_BOUNDARY_SPLITS = frozenset(
    {
        "\\p{N}{1,3}",
        "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
        _NEWLINE_SPLIT,
    }
)

_FIRST_COMPARED_CHARS = 4096
# A recent prompt that shares fewer leading characters than this with a new one
# is not compared further: the ids of so short a prefix are cheaper to encode
# than comparing every recent prompt of every other conversation.
_MIN_SHARED_CHARS = 4096
# Texts that differ in the last chars before a position cannot share a prefix
# up to it; comparing this many first skips most prompts of other conversations.
_AGREEING_CHARS = 64


@dataclass
class TokenizedPrompt:
    """A prompt's ids and, per added token, where it starts and ends and the ids up
    to its end."""

    text: str
    # A list for the caller; a tuple in RecentPrompts: the cyclic collector
    # walks every element of a list it tracks on each collection, and stops
    # tracking a tuple of ints, so held prompts cost it nothing.
    ids: list[int] | tuple[int, ...]
    token_starts: list[int]
    token_ends: list[int]
    ids_through_token: list[int]
    # The ids as int32 when prompts cross to the engine core packed
    # (core/packed_prompt_ids.py), else None.
    packed: array | None = None

    def id_list(self) -> list[int]:
        """The ids of a prompt ``encode_prompt`` returned (not a held one)."""
        assert isinstance(self.ids, list)
        return self.ids


@dataclass
class SharedPrefix:
    prompt: TokenizedPrompt
    tokens: int

    @property
    def end(self) -> int:
        return self.prompt.token_ends[self.tokens - 1]

    @property
    def ids(self) -> int:
        return self.prompt.ids_through_token[self.tokens - 1]

    @property
    def whole(self) -> bool:
        """Whether the new prompt extends this prompt through its last added token,
        so it replaces it."""
        return self.tokens == len(self.prompt.token_ends)

    def join(self, rest: TokenizedPrompt, text: str) -> TokenizedPrompt:
        end, ids, tokens = self.end, self.ids, self.tokens
        prompt = self.prompt
        if 2 * ids >= len(prompt.ids):
            # One pass over the ids; slicing the tuple first would be two.
            joined = list(prompt.ids)
            del joined[ids:]
        else:
            joined = list(prompt.ids[:ids])
        joined.extend(rest.ids)
        packed = None
        if prompt.packed is not None and rest.packed is not None:
            packed = prompt.packed[:ids]
            packed.extend(rest.packed)
        return TokenizedPrompt(
            text=text,
            ids=joined,
            token_starts=prompt.token_starts[:tokens]
            + [s + end for s in rest.token_starts],
            token_ends=prompt.token_ends[:tokens] + [e + end for e in rest.token_ends],
            ids_through_token=prompt.ids_through_token[:tokens]
            + [n + ids for n in rest.ids_through_token],
            packed=packed,
        )


def _normalizer_keeps_text(backend: Any) -> bool:
    """Whether the backend's normalizer is absent or an empty sequence, so
    normalizing changes no text."""

    def keeps(normalizer: dict | None) -> bool:
        if normalizer is None:
            return True
        if normalizer.get("type") != "Sequence":
            return False
        return all(keeps(n) for n in normalizer.get("normalizers", []))

    return keeps(json.loads(backend.to_str()).get("normalizer"))


def _newline_cuts_are_exact(backend: Any) -> bool:
    """Whether the ids of a text are those of its parts cut after a newline that
    a non-whitespace character follows: the normalizer keeps the text, the
    model is BPE (one pre-token at a time), and the pre-tokenizer is isolating
    Splits by ``_NEWLINE_BOUNDARY_SPLITS``, ``_NEWLINE_SPLIT`` among them, then
    only ``ByteLevel`` steps without their own regex. After a ByteLevel step a
    newline is a letter ('Ċ'), so no Split may follow one."""
    config = json.loads(backend.to_str())
    if (config.get("model") or {}).get("type") != "BPE":
        return False
    pre = config.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", []) if pre.get("type") == "Sequence" else [pre]
    splits = 0
    while splits < len(steps) and steps[splits].get("type") == "Split":
        splits += 1
    patterns = []
    for step in steps[:splits]:
        if step.get("behavior") != "Isolated" or step.get("invert", False):
            return False
        patterns.append((step.get("pattern") or {}).get("Regex"))
    byte_level = all(
        step.get("type") == "ByteLevel" and not step.get("use_regex", True)
        for step in steps[splits:]
    )
    return (
        _NEWLINE_SPLIT in patterns
        and all(p in _NEWLINE_BOUNDARY_SPLITS for p in patterns)
        and byte_level
        and _normalizer_keeps_text(backend)
    )


def _cut(piece: str) -> list[str]:
    """``piece`` in parts of at least ``_CUT_CHARS`` characters, each but the
    last ending with a newline that a non-whitespace character follows."""
    n = len(piece)
    if n <= 2 * _CUT_CHARS:
        return [piece]
    parts = []
    start = 0
    while n - start > 2 * _CUT_CHARS:
        nl = piece.find("\n", start + _CUT_CHARS, n - _CUT_CHARS)
        while nl != -1 and piece[nl + 1].isspace():
            nl = piece.find("\n", nl + 1, n - _CUT_CHARS)
        if nl == -1:
            break
        parts.append(piece[start : nl + 1])
        start = nl + 1
    parts.append(piece[start:])
    return parts


def _overlapping_pair(first: list[str], second: list[str]) -> tuple[str, str] | None:
    """A token of ``first`` and one of ``second`` that can share characters in some
    text, or None.

    The tokenizer matches added tokens in two passes: those with ``normalized=False``
    on the raw text, then those with ``normalized=True`` on the pieces left between
    them. Under a normalizer that keeps the text, two passes split every text as one
    leftmost-longest pass over all added tokens does when no token of one pass can
    overlap a token of the other.
    """

    def proper_prefixes(tokens: list[str]) -> dict[str, str]:
        return {t[:i]: t for t in tokens for i in range(1, len(t))}

    def suffixes(token: str) -> list[str]:
        return [token[i:] for i in range(1, len(token))]

    for a, b in ((first, second), (second, first)):
        starts = proper_prefixes(b)
        for token in a:
            shared = next((s for s in suffixes(token) if s in starts), None)
            if shared is not None:
                return (
                    (token, starts[shared]) if a is first else (starts[shared], token)
                )
    for a in first:
        for b in second:
            if a in b or b in a:
                return a, b
    return None


def _agree_before(a: str, b: str, end: int) -> bool:
    start = max(0, end - _AGREEING_CHARS)
    return a[start:end] == b[start:end]


def shared_prefix_length(a: str, b: str) -> int:
    if len(b) <= len(a) and a.startswith(b):
        return len(b)
    if len(a) < len(b) and b.startswith(a):
        return len(a)
    n = min(len(a), len(b))
    lo, step = 0, _FIRST_COMPARED_CHARS
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if a[lo:mid] == b[lo:mid]:
                    lo = mid
                else:
                    hi = mid
            return lo
        lo, step = hi, step * 2
    return n


class RecentPrompts:
    """The most recent tokenized prompts, searched for the longest prefix a new
    prompt can reuse."""

    def __init__(self, added_tokens: list[str], max_prompts: int):
        self._max_prompts = max_prompts
        self._prompts: OrderedDict[int, TokenizedPrompt] = OrderedDict()
        self._longest_token = max((len(t) for t in added_tokens), default=0)
        self._token_prefixes = {t[:i] for t in added_tokens for i in range(1, len(t))}

    def longest_prefix(self, text: str) -> SharedPrefix | None:
        best: SharedPrefix | None = None
        for prompt in reversed(self._prompts.values()):
            if self._may_start(text, prompt):
                best = self._longer(best, prompt, len(prompt.text))
        head = text[:_MIN_SHARED_CHARS]
        for prompt in reversed(self._prompts.values()):
            if len(head) < _MIN_SHARED_CHARS or not prompt.text.startswith(head):
                continue
            if best is None or (
                prompt.token_ends
                and prompt.token_ends[-1] > best.end
                and _agree_before(text, prompt.text, best.end)
            ):
                best = self._longer(
                    best, prompt, shared_prefix_length(text, prompt.text)
                )
        return best

    @staticmethod
    def _may_start(text: str, prompt: TokenizedPrompt) -> bool:
        n = len(prompt.text)
        return (
            n <= len(text)
            and _agree_before(text, prompt.text, n)
            and text.startswith(prompt.text)
        )

    def _longer(
        self, best: SharedPrefix | None, prompt: TokenizedPrompt, shared: int
    ) -> SharedPrefix | None:
        if best is not None and shared <= best.end:
            return best
        tokens = bisect.bisect_right(prompt.token_ends, shared)
        while tokens > 0 and not self._split_ends_at(prompt, tokens - 1):
            tokens -= 1
        if tokens > 0 and (best is None or prompt.token_ends[tokens - 1] > best.end):
            return SharedPrefix(prompt, tokens)
        return best

    def _split_ends_at(self, prompt: TokenizedPrompt, token: int) -> bool:
        start, end = prompt.token_starts[token], prompt.token_ends[token]
        first = max(0, end - self._longest_token + 1)
        text = prompt.text
        return not any(
            text[p:end] in self._token_prefixes for p in range(first, start + 1)
        )

    def add(self, prompt: TokenizedPrompt, replaces: TokenizedPrompt | None) -> None:
        if replaces is not None:
            self._prompts.pop(id(replaces), None)
        self._prompts[id(prompt)] = prompt
        while len(self._prompts) > self._max_prompts:
            self._prompts.popitem(last=False)


def _trie_pattern(tokens: list[str]) -> str:
    """A regex that matches the same leftmost-longest token as the longest-first
    alternation of ``tokens``, after one character compare per trie level instead
    of one attempt per token at every position that can start a token."""
    trie: dict[str, dict] = {}
    for tok in tokens:
        node = trie
        for ch in tok:
            node = node.setdefault(ch, {})
        node[""] = {}  # a token ends here
    return _node_pattern(trie)


def _node_pattern(node: dict[str, dict]) -> str:
    # Children start with distinct characters, so at most one branch matches the
    # text; the greedy ``?`` tries the longer token first, then the one ending here.
    branches = [re.escape(ch) + _node_pattern(kid) for ch, kid in node.items() if ch]
    if not branches:
        return ""
    if "" not in node and len(branches) == 1:
        return branches[0]
    return "(?:" + "|".join(branches) + ")" + ("?" if "" in node else "")


class SegmentTokenizer:
    """Encodes text exactly as ``backend.encode(text, add_special_tokens=False)``."""

    def __init__(
        self,
        backend: Any,
        max_cached_tokens: int,
        max_prompts: int = 0,
        pack: bool = False,
    ):
        # Private copy: transformers mutates truncation/padding on the shared
        # backend per call, which must not leak into these encodes.
        self._backend = copy.deepcopy(backend)
        self._backend.no_truncation()
        self._backend.no_padding()
        added = self._backend.get_added_tokens_decoder()
        self._added_id = {tok.content: tid for tid, tok in added.items()}
        alts: list[str] = sorted(self._added_id, key=len, reverse=True)
        # Leftmost-longest, the rule of tokenizers' Aho-Corasick added-token
        # matcher, from a prefix tree: nearly all of DeepSeek V4's ~1,300 added
        # tokens start with "<", and a longest-first alternation tries each of
        # them at every "<" of the text.
        try:
            self._split = re.compile(_trie_pattern(alts))
        except RecursionError:
            # Building or compiling the trie recurses once per level: a token of
            # ~1,000 chars or ~500 nested prefixes passes Python's limit.
            logger.warning(
                "VLLM_TPU_SEGMENT_TOKENIZE: added tokens nest too deep for a "
                "prefix-tree regex; splitting with a longest-first alternation."
            )
            self._split = re.compile("|".join(re.escape(a) for a in alts))
        # Cached pieces are tuples over one shared table of int objects: 8 B
        # per cached token, and ``list.extend`` copies pointers instead of
        # boxing a fresh int per token. A tuple of ints leaves the cyclic
        # collector's lists after its first collection, so a full collection
        # of the API server does not walk the cache (up to tens of millions of
        # pointers) each time.
        vocab = max(
            self._backend.get_vocab_size(with_added_tokens=True),
            max(added, default=0) + 1,
        )
        self._ints = list(range(vocab))
        self._cache: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._cached_tokens = 0
        self._max_cached_tokens = max_cached_tokens
        self._lock = threading.Lock()
        self._recent = RecentPrompts(alts, max_prompts) if max_prompts > 0 else None
        self._cut = _cut if _newline_cuts_are_exact(self._backend) else None
        # Keep each prompt's ids as int32 too (4 B/token per recent prompt), so
        # a prompt that extends a recent one packs only its new ids.
        self._pack = pack
        self.hits = 0
        self.misses = 0

    @staticmethod
    def eligible(backend: Any) -> str | None:
        """Return why ``backend`` cannot use the piecewise path, or None."""
        if getattr(backend, "encode_special_tokens", False):
            return "encode_special_tokens is set"
        added = list(backend.get_added_tokens_decoder().values())
        for tok in added:
            if tok.lstrip or tok.rstrip or tok.single_word:
                return f"added token {tok.content!r} is not a hard split point"
        normalized = [tok.content for tok in added if tok.normalized]
        if not normalized:
            return None
        if not _normalizer_keeps_text(backend):
            return f"added token {normalized[0]!r} is matched on normalized text"
        raw = [tok.content for tok in added if not tok.normalized]
        clash = _overlapping_pair(normalized, raw)
        if clash is not None:
            return f"normalized added token {clash[0]!r} can overlap {clash[1]!r}"
        return None

    def encode(self, text: str) -> list[int]:
        return self.encode_reusing(text)[0]

    def encode_reusing(self, text: str) -> tuple[list[int], int]:
        """The ids of ``text`` and how many of them came from a recent prompt."""
        prompt, reused = self.encode_prompt(text)
        return prompt.id_list(), reused

    def encode_prompt(self, text: str) -> tuple[TokenizedPrompt, int]:
        """``text`` tokenized and how many of its ids came from a recent prompt.
        The prompt's id list is the caller's: the tokenizer keeps none of it."""
        if self._recent is None:
            return self.encode_pieces(text), 0
        with self._lock:
            prefix = self._recent.longest_prefix(text)
        if prefix is None:
            prompt = self.encode_pieces(text)
            reused = 0
        else:
            prompt = prefix.join(self.encode_pieces(text[prefix.end :]), text)
            reused = prefix.ids
        held = replace(prompt, ids=tuple(prompt.ids))
        with self._lock:
            self._recent.add(
                held, replaces=prefix.prompt if prefix and prefix.whole else None
            )
        return prompt, reused

    def encode_pieces(self, text: str) -> TokenizedPrompt:
        pieces: list[tuple[bool, str]] = []  # (is_added_token, text)
        token_starts: list[int] = []
        token_ends: list[int] = []
        pos = 0
        for m in self._split.finditer(text):
            start, end = m.span()
            if start > pos:
                pieces.append((False, text[pos:start]))
            pieces.append((True, m.group()))
            token_starts.append(start)
            token_ends.append(end)
            pos = end
        if pos < len(text):
            pieces.append((False, text[pos:]))

        with self._lock:
            found: dict[str, Sequence[int]] = {}
            todo: list[str] = []
            for is_added, piece in pieces:
                if is_added or piece in found:
                    continue
                ids = self._cache.get(piece)
                if ids is not None:
                    self._cache.move_to_end(piece)
                    found[piece] = ids
                    self.hits += 1
                else:
                    found[piece] = None  # type: ignore[assignment]
                    todo.append(piece)
            self.misses += len(todo)
        if todo:
            parts = [self._cut(piece) if self._cut else [piece] for piece in todo]
            encs = iter(
                self._backend.encode_batch_fast(
                    [part for cut in parts for part in cut], add_special_tokens=False
                )
            )
            for piece, cut in zip(todo, parts):
                piece_ids: list[int] = []
                for _ in cut:
                    piece_ids.extend(map(self._ints.__getitem__, next(encs).ids))
                found[piece] = piece_ids
            with self._lock:
                for piece in todo:
                    if len(piece) >= _MIN_CACHED_CHARS:
                        self._insert(piece, found[piece])

        out: list[int] = []
        ids_through_token: list[int] = []
        for is_added, piece in pieces:
            if is_added:
                out.append(self._added_id[piece])
                ids_through_token.append(len(out))
            else:
                out.extend(found[piece])
        packed = None
        if self._pack:
            packed = array("i")
            packed.fromlist(out)
        return TokenizedPrompt(
            text, out, token_starts, token_ends, ids_through_token, packed
        )

    def _insert(self, piece: str, ids: Sequence[int]) -> None:
        if len(ids) > self._max_cached_tokens:
            return
        if piece in self._cache:
            return
        self._cache[piece] = tuple(ids)
        self._cached_tokens += len(ids)
        while self._cached_tokens > self._max_cached_tokens:
            _, old = self._cache.popitem(last=False)
            self._cached_tokens -= len(old)


def _backend_of(tokenizer: Any) -> Any:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch_fast"):
        return None
    return backend


# Keyed by id(tokenizer); each entry holds the tokenizer, so its id is never
# reused by another object while the entry exists.
_INSTANCES: dict[int, tuple[Any, SegmentTokenizer | None]] = {}
_INSTANCES_LOCK = threading.Lock()


def get_segment_tokenizer(
    tokenizer: Any, max_cached_tokens: int, max_prompts: int = 0, pack: bool = False
):
    """One ``SegmentTokenizer`` per vLLM tokenizer object, or None if ineligible."""
    with _INSTANCES_LOCK:
        if id(tokenizer) in _INSTANCES:
            return _INSTANCES[id(tokenizer)][1]
        seg = None
        backend = _backend_of(tokenizer)
        if backend is None:
            reason = "no HF tokenizers backend"
        elif getattr(tokenizer, "split_special_tokens", False):
            reason = "split_special_tokens is set"
        else:
            reason = SegmentTokenizer.eligible(backend)
        if reason is None:
            seg = SegmentTokenizer(backend, max_cached_tokens, max_prompts, pack)
            logger.info(
                "VLLM_TPU_SEGMENT_TOKENIZE: piecewise prompt tokenization on "
                "(%d added tokens, cache %d tokens, ~12 B/token, prefix reuse "
                "over %d recent prompts).",
                len(seg._added_id),
                max_cached_tokens,
                max_prompts,
            )
        else:
            logger.warning(
                "VLLM_TPU_SEGMENT_TOKENIZE: falling back to full tokenization: %s",
                reason,
            )
        _INSTANCES[id(tokenizer)] = (tokenizer, seg)
        return seg


class TokenizedIds:
    """The id lists the segment tokenizer handed out that vLLM has not
    validated yet, by identity: a list another stage copied, truncated or
    extended is not one of them and is validated as usual. A list that never
    reaches validation (a request rejected before it) is let go once newer
    lists exceed the bounds."""

    MAX_LISTS = 256
    MAX_IDS = 1 << 24

    def __init__(self):
        self._lists: OrderedDict[int, tuple[list[int], int]] = OrderedDict()
        self._ids = 0
        self._lock = threading.Lock()

    def add(self, ids: list[int]) -> None:
        with self._lock:
            self._forget(id(ids))
            self._lists[id(ids)] = (ids, len(ids))
            self._ids += len(ids)
            while len(self._lists) > 1 and (
                len(self._lists) > self.MAX_LISTS or self._ids > self.MAX_IDS
            ):
                self._forget(next(iter(self._lists)))

    def take(self, ids) -> bool:
        """Whether ``ids`` is a list handed out here and unchanged in length;
        it is forgotten either way."""
        with self._lock:
            entry = self._forget(id(ids))
        return entry is not None and entry[0] is ids and entry[1] == len(ids)

    def _forget(self, key: int) -> tuple[list[int], int] | None:
        entry = self._lists.pop(key, None)
        if entry is not None:
            self._ids -= entry[1]
        return entry


def _tokenized_ids(renderer) -> TokenizedIds:
    ids = renderer.__dict__.get("_tpu_tokenized_ids")
    if ids is None:
        with _INSTANCES_LOCK:
            ids = renderer.__dict__.setdefault("_tpu_tokenized_ids", TokenizedIds())
    return ids


def patch_renderer_segment_tokenize() -> None:
    """Route eligible ``BaseRenderer._tokenize_prompt`` calls through the cache,
    and skip ``BaseRenderer.validate_token_ids`` for the id lists it produced.

    Must run before the renderer is constructed: ``BaseRenderer.__init__``
    binds ``self._tokenize_prompt`` into its async wrapper.
    """
    from vllm_torchtpu import envs

    if not envs.VLLM_TPU_SEGMENT_TOKENIZE:
        return
    from vllm.inputs import TokensPrompt
    from vllm.renderers import base as renderer_base

    cls = renderer_base.BaseRenderer
    if getattr(cls, "_tpu_segment_tokenize", False):
        return
    orig = cls._tokenize_prompt
    max_cached = envs.VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS
    max_prompts = envs.VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS
    pack = envs.VLLM_TPU_PACKED_PROMPT_IDS

    def _tokenize_prompt(self, prompt, params):
        kwargs = params.get_encode_kwargs()
        if kwargs.get("add_special_tokens") or self._wants_offsets(prompt, params):
            return orig(self, prompt, params)
        seg = get_segment_tokenizer(self.get_tokenizer(), max_cached, max_prompts, pack)
        if seg is None:
            return orig(self, prompt, params)
        tokenized, _ = seg.encode_prompt(prompt["prompt"])
        ids = tokenized.id_list()
        max_length = kwargs.get("max_length")
        if (
            kwargs.get("truncation")
            and max_length is not None
            and len(ids) > max_length
        ):
            # Over-long prompt: keep the tokenizer's own truncation semantics.
            return orig(self, prompt, params)
        # vLLM v0.31.1rc0's _build_tokens_prompt without offsets, less its copy
        # of a list no one else holds (encode_prompt).
        tokens_prompt = TokensPrompt(prompt_token_ids=ids, **prompt)
        _tokenized_ids(self).add(tokens_prompt["prompt_token_ids"])
        if tokenized.packed is not None:
            packed_prompt_ids.remember(
                tokens_prompt["prompt_token_ids"], tokenized.packed
            )
        return tokens_prompt

    validate = cls.validate_token_ids

    def validate_token_ids(self, token_ids, *, parameter=None):
        # Ids this tokenizer produced are in its vocabulary; checking that
        # costs two passes over a prompt of up to a million ids.
        if _tokenized_ids(self).take(token_ids):
            return
        validate(self, token_ids, parameter=parameter)

    cls._tokenize_prompt = _tokenize_prompt
    cls.validate_token_ids = validate_token_ids
    cls._tpu_segment_tokenize = True
    logger.info(
        "VLLM_TPU_SEGMENT_TOKENIZE: patched BaseRenderer._tokenize_prompt "
        "(prefix reuse over %d recent prompts) and validate_token_ids (its own "
        "id lists skip the vocabulary check)",
        max_prompts,
    )
