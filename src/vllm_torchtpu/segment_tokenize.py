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
only new pieces -- in one ``encode_batch`` call, so a cold long prompt is
also encoded across cores. Tokenizers that do not satisfy the conditions
above, or requests that need offsets, special-token insertion or tokenizer
truncation, take vLLM's original path unchanged.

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

Long pieces (``VLLM_TPU_SEGMENT_TOKENIZE_CHUNK_CHARS=N``): ``encode_batch``
spreads pieces over cores, but one piece runs on one core, and agent prompts
open with one message of tens of thousands of tokens. With N > 0 a new piece
longer than 2N characters is cut about every N characters, only at a space
between two ASCII letters, and its cuts are encoded in the same batch. In a
pre-tokenizer whose word pattern takes an optional leading space and a letter
run, that space always starts a new pre-token, and pre-tokens are encoded
independently, so the cuts' ids concatenate to the piece's ids. Only a
tokenizer whose pre-tokenizer splits by regex qualifies, and the rule is also
probed against a whole-text encode when the segment tokenizer is built; a
tokenizer that fails either is refused.

Pieces shared across API servers (``VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR``):
the cache above is per process, and with ``--api-server-count N`` the turns of
one conversation land on any of the N servers, so a long message is encoded
again on every server it reaches. With a directory set (a tmpfs such as
``/dev/shm``), the ids of every new piece of at least
``_SHARED_MIN_CHARS`` characters are also written there, one file per piece
named by a hash of its text, under a subdirectory named by a hash of the
tokenizer, and a server whose own cache misses reads them from there before
encoding. The files are kept to about ``VLLM_TPU_SEGMENT_TOKENIZE_SHARED_BYTES``
per tokenizer, least recently read first.

Prompt prefixes shared across API servers
(``VLLM_TPU_SEGMENT_TOKENIZE_SHARED_PREFIXES=1``, with the directory and prefix
reuse on): every tokenized prompt is also published there at its last added
tokens, so a turn reuses the previous turn's ids whichever server tokenized it
(``SharedPrompts``).
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import fcntl
import hashlib
import json
import os
import re
import stat
import struct
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Pieces shorter than this are re-encoded every time (cheap) rather than
# cached, so the cache holds message bodies, not template glue.
_MIN_CACHED_CHARS = 64

_FIRST_COMPARED_CHARS = 4096
# Pieces at least this long go to the shared directory: reading their ids back
# costs a small fraction of encoding them, and short pieces would only add files.
_SHARED_MIN_CHARS = 4096
# A shared piece's temporary file this old was left by a writer that died.
_STALE_TMP_S = 600
# Where a long piece may be cut (see the module docstring).
_SAFE_CUT = re.compile(r"(?<=[A-Za-z]) (?=[A-Za-z])")
# Text the cut rule is checked on: words, numbers, punctuation, code, CJK,
# newlines and runs of spaces around every cut.
_CUT_PROBE = (
    "The quick brown fox jumps over 12345 lazy dogs; it's 3.14 o'clock. "
    "def f(x):\n    return x  +  y  # done\n\n\t\tTab and  double  spaces "
    "\u6c49\u5b57 mixed with words, URLs like https://a.b/c?d=e and CamelCase. "
) * 8
# Texts that differ in the last chars before a position cannot share a prefix
# up to it; comparing this many first skips most prompts of other conversations.
_AGREEING_CHARS = 64
# A new prompt looks for a shared prompt prefix among the added tokens of its
# last 2**15 characters, then of its last 2**18; a turn that appends more is
# encoded without one.
_PREFIX_LOOKBACK_CHARS = (1 << 15, 1 << 18)
# Prompt prefixes published per prompt, at its last added tokens: the next
# turn replaces a chat template's generation prompt, up to two added tokens.
_PUBLISHED_PREFIXES = 2
_PREFIX_ENTRY = struct.Struct("<4sII16s")
_PREFIX_MAGIC = b"SPP1"
_SHARED_PREFIXES_NEEDS = (
    "VLLM_TPU_SEGMENT_TOKENIZE_SHARED_PREFIXES needs "
    "VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR and "
    "VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS > 0"
)


@dataclass
class TokenizedPrompt:
    """A prompt's ids and, per added token, where it starts and ends and the ids up
    to its end."""

    text: str
    ids: list[int]
    token_starts: list[int]
    token_ends: list[int]
    ids_through_token: list[int]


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
        joined = prompt.ids[:ids]
        joined.extend(rest.ids)
        return TokenizedPrompt(
            text=text,
            ids=joined,
            token_starts=prompt.token_starts[:tokens]
            + [s + end for s in rest.token_starts],
            token_ends=prompt.token_ends[:tokens] + [e + end for e in rest.token_ends],
            ids_through_token=prompt.ids_through_token[:tokens]
            + [n + ids for n in rest.ids_through_token],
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


def _prepends_on_first_split_only(backend: Any) -> bool:
    """Whether the pre-tokenizer marks only the text's first split, as
    Metaspace with ``prepend_scheme="first"`` does.

    The full encode gives every piece between added tokens its offset in the
    whole text and prepends the marker only to the piece at offset 0; a piece
    encoded alone is at offset 0 and gets the marker too.
    """

    def first_only(pre_tokenizer: dict | None) -> bool:
        if pre_tokenizer is None:
            return False
        if pre_tokenizer.get("type") == "Sequence":
            return any(first_only(p) for p in pre_tokenizer.get("pretokenizers", []))
        return (
            pre_tokenizer.get("type") == "Metaspace"
            and pre_tokenizer.get("prepend_scheme") == "first"
        )

    return first_only(json.loads(backend.to_str()).get("pre_tokenizer"))


def _splits_by_regex(pre_tokenizer: dict | None) -> bool:
    """Whether a tokenizers pre-tokenizer config contains a regex word split."""
    if not pre_tokenizer:
        return False
    kind = pre_tokenizer.get("type")
    if kind == "Sequence":
        return any(_splits_by_regex(p) for p in pre_tokenizer.get("pretokenizers", ()))
    if kind == "Split":
        return "Regex" in (pre_tokenizer.get("pattern") or {})
    return kind == "ByteLevel" and bool(pre_tokenizer.get("use_regex", True))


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
        for prompt in reversed(self._prompts.values()):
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
        while tokens > 0 and not self.split_ends_at(prompt, tokens - 1):
            tokens -= 1
        if tokens > 0 and (best is None or prompt.token_ends[tokens - 1] > best.end):
            return SharedPrefix(prompt, tokens)
        return best

    def split_ends_at(self, prompt: TokenizedPrompt, token: int) -> bool:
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


class SharedPieces:
    """Piece ids that every process using the same directory and tokenizer
    shares: one file per piece, uint32 ids (a damaged id is out of the
    vocabulary and raises), named by a hash of the piece text, under a
    subdirectory named by ``fingerprint``. A file appears only
    complete (written aside, then renamed), so a reader sees a whole file or
    none. Reading a file marks it used; once a process has written an eighth
    of ``max_bytes`` since its last sweep, it deletes the least recently used
    files until the subdirectory holds three quarters of ``max_bytes``. The
    bound is approximate: with N writers the subdirectory can exceed it by up
    to N eighths of ``max_bytes`` between sweeps.
    """

    def __init__(self, root: str, fingerprint: str, max_bytes: int):
        self._dir = os.path.join(root, fingerprint)
        os.makedirs(root, 0o700, exist_ok=True)
        with contextlib.suppress(FileExistsError):  # another server made it
            os.mkdir(self._dir, 0o700)
        # In-vocabulary ids read from here are trusted, so only this user may
        # write them: neither directory may let anyone else replace its entries.
        for path in (root, self._dir):
            st = os.lstat(path)
            if (
                not stat.S_ISDIR(st.st_mode)
                or st.st_uid != os.geteuid()
                or st.st_mode & 0o022
            ):
                raise PermissionError(
                    f"VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR: {path} must be a "
                    f"directory owned by uid {os.geteuid()}, not group- or "
                    f"world-writable (owner {st.st_uid}, mode "
                    f"{st.st_mode & 0o777:o})"
                )
        self._max_bytes = max_bytes
        self._written = 0
        self._lock = threading.Lock()
        self._warned = 0.0

    def _path(self, piece: str) -> str:
        digest = hashlib.blake2b(
            piece.encode("utf-8", "surrogatepass"), digest_size=16
        ).hexdigest()
        return os.path.join(self._dir, digest[:2], digest[2:])

    def get(self, piece: str) -> array | None:
        data = self.read(self._path(piece))
        if data is None:
            return None
        ids = array("I")
        ids.frombytes(data)
        return ids

    def put(self, piece: str, ids: list[int]) -> None:
        self.write(self._path(piece), array("I", ids).tobytes())

    def digest_path(self, digest: str, suffix: str) -> str:
        return os.path.join(self._dir, digest[:2], digest[2:] + suffix)

    def read(self, path: str, size: int = -1) -> bytes | None:
        """The file's first ``size`` bytes (all with -1), or None if it is not
        there; marks it used."""
        try:
            with open(path, "rb") as f:
                data = f.read(size)
        except FileNotFoundError:
            return None
        # A sweep may delete the file after the read; the data is already read.
        with contextlib.suppress(FileNotFoundError):
            os.utime(path)
        return data

    def write(self, path: str, data: bytes) -> None:
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            os.makedirs(os.path.dirname(path), 0o700, exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except OSError as e:
            # The ids are already computed: a full or unwritable directory
            # costs sharing, not the request. Warned at most once a minute.
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            if time.monotonic() - self._warned > 60:
                self._warned = time.monotonic()
                logger.warning(
                    "VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR: write failed: %s", e
                )
            return
        with self._lock:
            self._written += len(data)
            if self._written < self._max_bytes // 8:
                return
            self._written = 0
        threading.Thread(target=self._sweep, daemon=True).start()

    def _sweep(self) -> None:
        with open(os.path.join(self._dir, ".sweep.lock"), "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return  # another process is sweeping
            files, total = [], 0
            with os.scandir(self._dir) as subs:
                dirs = [sub.path for sub in subs if sub.is_dir()]
            for sub in dirs:
                with os.scandir(sub) as entries:
                    for entry in entries:
                        # Another process may rename or delete it meanwhile.
                        with contextlib.suppress(FileNotFoundError):
                            st = entry.stat()
                            if entry.name.endswith(".tmp"):
                                # Being written, unless its writer died long ago.
                                if st.st_mtime < time.time() - _STALE_TMP_S:
                                    os.unlink(entry.path)
                                continue
                            files.append((st.st_mtime, st.st_size, entry.path))
                            total += st.st_size
            files.sort()
            for _, size, path in files:
                if total <= self._max_bytes * 3 // 4:
                    break
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
                total -= size


def _prefix_keys(text: str, ends: list[int]) -> list[str]:
    """A digest of ``text[:end]`` for each of the increasing ``ends``, in one pass."""
    h = hashlib.blake2b(digest_size=16, person=b"vllm-tpu-prefix")
    keys, pos = [], 0
    for end in ends:
        h.update(text[pos:end].encode("utf-8", "surrogatepass"))
        pos = end
        keys.append(h.copy().hexdigest())
    return keys


@dataclass
class SharedPromptPrefix:
    prefix: SharedPrefix | None
    data: bytes  # the prefix's ids, uint32
    keys: dict[int, str]  # digests of the new prompt's text up to added-token ends


class SharedPrompts:
    """Prompt prefixes that the API servers sharing ``store`` reuse across processes.

    With ``--api-server-count N`` consecutive turns of a conversation reach
    different servers, so a server's own recent prompts rarely hold the
    previous turn. Each tokenized prompt is published at its last
    ``_PUBLISHED_PREFIXES`` added tokens whose split ends there (RecentPrompts'
    rule): an index entry named by a digest of the text up to that token's end,
    with the token positions and id counts up to it, pointing to one file of
    the prompt's ids. A new prompt digests its text up to each added token of
    its last characters (``_PREFIX_LOOKBACK_CHARS``) and takes the latest entry
    it finds. Equal text before such an end gives the same split, so the
    entry's ids are those of the new prompt's text up to it; entries are
    trusted by digest, as the store's pieces are.
    """

    def __init__(
        self, store: SharedPieces, split: re.Pattern, recent: RecentPrompts, vocab: int
    ):
        self._store = store
        self._split = split
        self._recent = recent
        self._vocab = vocab

    def longest(self, text: str, beyond: int) -> SharedPromptPrefix:
        """The latest published prefix of ``text`` that ends past ``beyond``
        (``prefix`` None if there is none), and the digests computed on the way."""
        keys: dict[int, str] = {}
        searched = len(text)
        for lookback in _PREFIX_LOOKBACK_CHARS:
            lo = max(beyond, len(text) - lookback)
            if lo >= searched:
                break
            ends = [m.end() for m in self._split.finditer(text, lo, searched)]
            searched = lo
            keys.update(zip(ends, _prefix_keys(text, ends)))
            for end in reversed(ends):
                found = self._read(text, end, keys[end])
                if found is not None:
                    return SharedPromptPrefix(found[0], found[1], keys)
        return SharedPromptPrefix(None, b"", keys)

    def _read(self, text: str, end: int, key: str) -> tuple[SharedPrefix, bytes] | None:
        entry_path = self._store.digest_path(key, ".idx")
        entry = self._store.read(entry_path)
        if entry is None:
            return None
        if len(entry) < _PREFIX_ENTRY.size or (len(entry) - _PREFIX_ENTRY.size) % 4:
            self._damaged(entry_path)
        magic, n_tokens, n_ids, data_key = _PREFIX_ENTRY.unpack_from(entry)
        positions = array("I")
        positions.frombytes(entry[_PREFIX_ENTRY.size :])
        if (
            magic != _PREFIX_MAGIC
            or not n_tokens
            or len(positions) != 3 * n_tokens
            or positions[2 * n_tokens - 1] != end
            or positions[3 * n_tokens - 1] != n_ids
        ):
            self._damaged(entry_path)
        data_path = self._store.digest_path(data_key.hex(), ".ids")
        data = self._store.read(data_path, 4 * n_ids)
        if data is None or len(data) != 4 * n_ids:
            return None  # swept since the entry was read
        # In-vocabulary ids from here are trusted (validate_token_ids skips them).
        if n_ids and int(np.frombuffer(data, np.uint32).max()) >= self._vocab:
            self._damaged(data_path)
        ids = array("I")
        ids.frombytes(data)
        prompt = TokenizedPrompt(
            text=text[:end],
            ids=ids.tolist(),
            token_starts=positions[:n_tokens].tolist(),
            token_ends=positions[n_tokens : 2 * n_tokens].tolist(),
            ids_through_token=positions[2 * n_tokens :].tolist(),
        )
        return SharedPrefix(prompt, n_tokens), data

    @staticmethod
    def _damaged(path: str) -> NoReturn:
        """Removes a damaged file, so only the request that found it fails."""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        raise ValueError(f"damaged shared prompt prefix file {path}")

    def publish(self, prompt: TokenizedPrompt, found: SharedPromptPrefix) -> None:
        tokens: list[int] = []
        for t in range(len(prompt.token_ends) - 1, -1, -1):
            if len(tokens) == _PUBLISHED_PREFIXES:
                break
            if self._recent.split_ends_at(prompt, t):
                tokens.insert(0, t)
        if not tokens:
            return
        ends = [prompt.token_ends[t] for t in tokens]
        if all(end in found.keys for end in ends):
            keys = [found.keys[end] for end in ends]
        else:
            keys = _prefix_keys(prompt.text, ends)
        n_ids = prompt.ids_through_token[tokens[-1]]
        if found.prefix is not None:
            done = len(found.data) // 4
            data = found.data + array("I", prompt.ids[done:n_ids]).tobytes()
        else:
            data = array("I", prompt.ids[:n_ids]).tobytes()
        self._store.write(self._store.digest_path(keys[-1], ".ids"), data)
        data_key = bytes.fromhex(keys[-1])
        for t, key in zip(tokens, keys):
            n = t + 1
            positions = array(
                "I",
                prompt.token_starts[:n]
                + prompt.token_ends[:n]
                + prompt.ids_through_token[:n],
            )
            header = _PREFIX_ENTRY.pack(
                _PREFIX_MAGIC, n, prompt.ids_through_token[t], data_key
            )
            self._store.write(
                self._store.digest_path(key, ".idx"), header + positions.tobytes()
            )


class SegmentTokenizer:
    """Encodes text exactly as ``backend.encode(text, add_special_tokens=False)``."""

    def __init__(
        self,
        backend: Any,
        max_cached_tokens: int,
        max_prompts: int = 0,
        chunk_chars: int = 0,
        shared_dir: str = "",
        shared_bytes: int = 0,
        shared_prefixes: bool = False,
    ):
        # Private copy: transformers mutates truncation/padding on the shared
        # backend per call, which must not leak into these encodes.
        self._backend = copy.deepcopy(backend)
        self._backend.no_truncation()
        self._backend.no_padding()
        added = self._backend.get_added_tokens_decoder()
        self._added_id = {tok.content: tid for tid, tok in added.items()}
        alts: list[str] = sorted(self._added_id, key=len, reverse=True)
        # Python's alternation takes the first alternative matching at the
        # leftmost position; longest-first order makes that leftmost-longest,
        # the same rule as tokenizers' Aho-Corasick added-token matcher.
        self._split = re.compile("|".join(re.escape(a) for a in alts))
        # Cached pieces are lists over one shared table of int objects: 8 B
        # per cached token, and ``list.extend`` copies pointers instead of
        # boxing a fresh int per token.
        vocab = max(
            self._backend.get_vocab_size(with_added_tokens=True),
            max(added, default=0) + 1,
        )
        self._ints = list(range(vocab))
        self._cache: OrderedDict[str, list[int]] = OrderedDict()
        self._cached_tokens = 0
        self._max_cached_tokens = max_cached_tokens
        self._lock = threading.Lock()
        self._recent = RecentPrompts(alts, max_prompts) if max_prompts > 0 else None
        self.hits = 0
        self.misses = 0
        self._chunk_chars = chunk_chars
        if chunk_chars:
            self._check_cut_rule()
        self._shared = None
        if shared_dir:
            fingerprint = hashlib.sha256(self._backend.to_str().encode()).hexdigest()
            self._shared = SharedPieces(shared_dir, fingerprint[:16], shared_bytes)
        self.shared_hits = 0
        self._shared_prompts = None
        if shared_prefixes:
            if self._shared is None or self._recent is None:
                raise ValueError(_SHARED_PREFIXES_NEEDS)
            self._shared_prompts = SharedPrompts(
                self._shared, self._split, self._recent, len(self._ints)
            )
        self.shared_prefix_hits = 0

    @staticmethod
    def _cuts(piece: str, chunk_chars: int) -> list[str]:
        """``piece`` cut about every ``chunk_chars`` characters at safe cuts."""
        if len(piece) <= 2 * chunk_chars:
            return [piece]
        parts, start = [], 0
        while len(piece) - start > 2 * chunk_chars:
            m = _SAFE_CUT.search(piece, start + chunk_chars)
            if m is None:
                break
            parts.append(piece[start : m.start()])
            start = m.start()
        parts.append(piece[start:])
        return parts

    def _encode(self, pieces: list[str]) -> list[list[int]]:
        """Ids of each piece, long pieces encoded as their cuts in one batch."""
        if not self._chunk_chars:
            encs = self._backend.encode_batch(pieces, add_special_tokens=False)
            return [list(map(self._ints.__getitem__, enc.ids)) for enc in encs]
        cuts = [self._cuts(piece, self._chunk_chars) for piece in pieces]
        encs = iter(
            self._backend.encode_batch(
                [part for parts in cuts for part in parts], add_special_tokens=False
            )
        )
        out = []
        for parts in cuts:
            ids: list[int] = []
            for _ in parts:
                ids.extend(map(self._ints.__getitem__, next(encs).ids))
            out.append(ids)
        return out

    def _check_cut_rule(self) -> None:
        """Refuse a tokenizer whose cuts would not concatenate exactly."""
        if not _splits_by_regex(
            json.loads(self._backend.to_str()).get("pre_tokenizer")
        ):
            raise ValueError(
                "VLLM_TPU_SEGMENT_TOKENIZE_CHUNK_CHARS needs a pre-tokenizer that "
                "splits by regex (Split, or ByteLevel with use_regex); unset it"
            )
        whole = self._backend.encode(_CUT_PROBE, add_special_tokens=False).ids
        parts = self._cuts(_CUT_PROBE, 16)
        cut = [
            tid
            for enc in self._backend.encode_batch(parts, add_special_tokens=False)
            for tid in enc.ids
        ]
        if len(parts) < 2 or cut != whole:
            raise ValueError(
                "VLLM_TPU_SEGMENT_TOKENIZE_CHUNK_CHARS: this tokenizer does not "
                "start a pre-token at a space between two letters; unset it"
            )

    @staticmethod
    def eligible(backend: Any) -> str | None:
        """Return why ``backend`` cannot use the piecewise path, or None."""
        if getattr(backend, "encode_special_tokens", False):
            return "encode_special_tokens is set"
        added = list(backend.get_added_tokens_decoder().values())
        if not added:
            return "no added tokens to split at"
        if _prepends_on_first_split_only(backend):
            return "the pre-tokenizer prepends its marker to the first split only"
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
        if self._recent is None:
            return self.encode_pieces(text).ids, 0
        with self._lock:
            prefix = local = self._recent.longest_prefix(text)
        shared = None
        if self._shared_prompts is not None:
            shared = self._shared_prompts.longest(text, prefix.end if prefix else 0)
            if shared.prefix is not None:
                with self._lock:
                    self.shared_prefix_hits += 1
                prefix = shared.prefix
        if prefix is None:
            prompt = self.encode_pieces(text)
            reused = 0
        else:
            prompt = prefix.join(self.encode_pieces(text[prefix.end :]), text)
            reused = prefix.ids
        with self._lock:
            self._recent.add(
                prompt, replaces=local.prompt if local and local.whole else None
            )
        if shared is not None:
            self._shared_prompts.publish(prompt, shared)
        return prompt.ids, reused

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
            found: dict[str, list[int]] = {}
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
        if self._shared is not None and todo:
            todo = self._read_shared(todo, found)
        if todo:
            for piece, ids in zip(todo, self._encode(todo)):
                found[piece] = ids
                if self._shared is not None and len(piece) >= _SHARED_MIN_CHARS:
                    self._shared.put(piece, ids)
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
        return TokenizedPrompt(text, out, token_starts, token_ends, ids_through_token)

    def _read_shared(self, todo: list[str], found: dict[str, list[int]]) -> list[str]:
        """Fill ``found`` with the pieces of ``todo`` the shared directory has;
        return the pieces still to encode."""
        left = []
        for piece in todo:
            shared = (
                self._shared.get(piece) if len(piece) >= _SHARED_MIN_CHARS else None
            )
            if shared is None:
                left.append(piece)
                continue
            ids = list(map(self._ints.__getitem__, shared))
            found[piece] = ids
            with self._lock:
                self.shared_hits += 1
                self._insert(piece, ids)
        return left

    def _insert(self, piece: str, ids: list[int]) -> None:
        if len(ids) > self._max_cached_tokens:
            return
        if piece in self._cache:
            return
        self._cache[piece] = ids
        self._cached_tokens += len(ids)
        while self._cached_tokens > self._max_cached_tokens:
            _, old = self._cache.popitem(last=False)
            self._cached_tokens -= len(old)


def _backend_of(tokenizer: Any) -> Any:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch"):
        return None
    return backend


# Keyed by id(tokenizer); each entry holds the tokenizer, so its id is never
# reused by another object while the entry exists.
_INSTANCES: dict[int, tuple[Any, SegmentTokenizer | None]] = {}
_INSTANCES_LOCK = threading.Lock()


def get_segment_tokenizer(
    tokenizer: Any,
    max_cached_tokens: int,
    max_prompts: int = 0,
    chunk_chars: int = 0,
    shared_dir: str = "",
    shared_bytes: int = 0,
    shared_prefixes: bool = False,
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
            seg = SegmentTokenizer(
                backend,
                max_cached_tokens,
                max_prompts,
                chunk_chars,
                shared_dir,
                shared_bytes,
                shared_prefixes,
            )
            logger.info(
                "VLLM_TPU_SEGMENT_TOKENIZE: piecewise prompt tokenization on "
                "(%d added tokens, cache %d tokens, ~12 B/token, prefix reuse "
                "over %d recent prompts, long pieces cut every %d chars, "
                "shared pieces in %r up to %d bytes, shared prompt prefixes %s).",
                len(seg._added_id),
                max_cached_tokens,
                max_prompts,
                chunk_chars,
                shared_dir,
                shared_bytes,
                "on" if shared_prefixes else "off",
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
    from vllm.renderers import base as renderer_base

    cls = renderer_base.BaseRenderer
    if getattr(cls, "_tpu_segment_tokenize", False):
        return
    orig = cls._tokenize_prompt
    max_cached = envs.VLLM_TPU_SEGMENT_TOKENIZE_CACHE_TOKENS
    max_prompts = envs.VLLM_TPU_SEGMENT_TOKENIZE_PREFIX_PROMPTS
    chunk_chars = envs.VLLM_TPU_SEGMENT_TOKENIZE_CHUNK_CHARS
    shared_dir = envs.VLLM_TPU_SEGMENT_TOKENIZE_SHARED_DIR
    shared_bytes = envs.VLLM_TPU_SEGMENT_TOKENIZE_SHARED_BYTES
    shared_prefixes = envs.VLLM_TPU_SEGMENT_TOKENIZE_SHARED_PREFIXES
    if shared_prefixes and not (shared_dir and max_prompts):
        # Refuse at startup rather than on every request.
        raise ValueError(_SHARED_PREFIXES_NEEDS)

    def _tokenize_prompt(self, prompt, params):
        kwargs = params.get_encode_kwargs()
        if kwargs.get("add_special_tokens") or self._wants_offsets(prompt, params):
            return orig(self, prompt, params)
        seg = get_segment_tokenizer(
            self.get_tokenizer(),
            max_cached,
            max_prompts,
            chunk_chars,
            shared_dir,
            shared_bytes,
            shared_prefixes,
        )
        if seg is None:
            return orig(self, prompt, params)
        ids = seg.encode(prompt["prompt"])
        max_length = kwargs.get("max_length")
        if (
            kwargs.get("truncation")
            and max_length is not None
            and len(ids) > max_length
        ):
            # Over-long prompt: keep the tokenizer's own truncation semantics.
            return orig(self, prompt, params)
        tokens_prompt = self._build_tokens_prompt(ids, prompt, offset_mapping=None)
        _tokenized_ids(self).add(tokens_prompt["prompt_token_ids"])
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
