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
"""Grammar-driven speculative draft proposer for structured outputs.

Drafts tokens from xgrammar's ``find_jump_forward_string()`` (text the grammar
forces next) and, optionally, from an online n-gram suffix cache over recently
completed responses. Drafts are only proposals: the target model verifies them,
so greedy (temperature=0.0) outputs are unchanged. Also provides a depth-batched
speculative bitmask fill for the scheduler's grammar bitmask.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OnlineSuffixTrie:
    """Bounded online n-gram suffix cache over recently completed responses."""

    max_ngram: int = 6
    max_spec_tokens: int = 6
    max_cached_responses: int = 64
    min_prob: float = 0.65
    min_count: int = 2
    expected_dp: bool = False
    _ring: collections.deque[list[int]] = field(default_factory=collections.deque)
    _counts: dict[tuple[int, ...], collections.Counter[tuple[int, ...]]] = field(
        default_factory=lambda: collections.defaultdict(collections.Counter)
    )
    _totals: dict[tuple[int, ...], int] = field(
        default_factory=lambda: collections.defaultdict(int)
    )
    _dp_cache: dict[tuple[int, ...], dict[int, tuple[list[int], int]]] = field(
        default_factory=dict
    )

    def _update_response(self, token_ids: Sequence[int], delta: int) -> None:
        n = len(token_ids)
        k = self.max_spec_tokens
        dp_cache = self._dp_cache
        for t in range(1, n):
            fut = tuple(token_ids[t : min(n, t + k)])
            for nlen in range(1, min(self.max_ngram, t) + 1):
                key = tuple(token_ids[t - nlen : t])
                self._counts[key][fut] += delta
                self._totals[key] += delta
                if dp_cache:
                    dp_cache.pop(key, None)
                if delta < 0:
                    if self._counts[key][fut] <= 0:
                        del self._counts[key][fut]
                    if self._totals[key] <= 0:
                        del self._counts[key]
                        del self._totals[key]

    def record_completed(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        if len(self._ring) >= self.max_cached_responses:
            c = getattr(self, "_seen_after_full", 0) + 1
            self._seen_after_full = c
            if (c & 15) != 0:
                return
            self._update_response(self._ring.popleft(), -1)
        seq = list(token_ids)
        self._ring.append(seq)
        self._update_response(seq, +1)

    def _best_expected_dp(
        self, key: tuple[int, ...], budget: int
    ) -> tuple[list[int], int]:
        by_budget = self._dp_cache.get(key)
        if by_budget is not None:
            cached = by_budget.get(budget)
            if cached is not None:
                return cached
        cnts = self._counts[key]
        if len(cnts) == 1:
            seq, cnt = next(iter(cnts.items()))
            res = (list(seq[:budget]), cnt)
        else:
            pref: dict[tuple[int, ...], int] = {}
            for seq, c in cnts.items():
                lim = min(len(seq), budget)
                for i in range(1, lim + 1):
                    p = seq[:i]
                    pref[p] = pref.get(p, 0) + c
            best_seq: tuple[int, ...] = ()
            best_score = -1
            best_p0 = 0
            for seq in cnts:
                lim = min(len(seq), budget)
                if lim <= 0:
                    continue
                score = 0
                for i in range(1, lim + 1):
                    score += pref[seq[:i]]
                p0 = pref[seq[:1]]
                if score > best_score or (score == best_score and p0 > best_p0):
                    best_score = score
                    best_p0 = p0
                    best_seq = seq[:lim]
            res = (list(best_seq), best_p0)
        if by_budget is None:
            by_budget = {}
            self._dp_cache[key] = by_budget
        by_budget[budget] = res
        return res

    def propose(self, context_ids: Sequence[int], budget: int) -> list[int]:
        if budget <= 0 or not context_ids:
            return []
        for nlen in range(min(self.max_ngram, len(context_ids)), 0, -1):
            key = tuple(context_ids[-nlen:])
            tot = self._totals.get(key, 0)
            if tot < self.min_count:
                continue
            if self.expected_dp:
                cand, p0_cnt = self._best_expected_dp(key, budget)
                if (
                    cand
                    and p0_cnt >= self.min_count
                    and (p0_cnt / tot) >= self.min_prob
                ):
                    return list(cand)
            else:
                top_seq, cnt = self._counts[key].most_common(1)[0]
                if cnt >= self.min_count and (cnt / tot) >= self.min_prob:
                    return list(top_seq[:budget])
        return []


class XgrammarJumpSpecProposer:
    """Drafts tokens from xgrammar jump-forward strings plus a suffix cache."""

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        decode_token_fn: Callable[[int], str],
        eos_token_id: int | None = None,
        *,
        max_spec_tokens: int = 6,
        enable_suffix_fallback: bool = False,
        suffix_expected_dp: bool = False,
        suffix_per_schema: bool = False,
        suffix_max_ngram: int = 6,
        suffix_min_prob: float = 0.65,
        suffix_min_count: int = 2,
        max_jump_cache_entries: int = 4096,
        suffix_max_cached_responses: int = 64,
        max_schema_tries: int = 32,
    ) -> None:
        self._encode = encode_fn
        self._decode_tok = decode_token_fn
        self._eos_id = eos_token_id
        self.max_spec_tokens = max_spec_tokens
        self.enable_suffix_fallback = enable_suffix_fallback
        self.suffix_expected_dp = bool(suffix_expected_dp)
        self.suffix_per_schema = bool(suffix_per_schema)
        self._max_schema_tries = max(1, int(max_schema_tries))
        self._max_jump_cache = max_jump_cache_entries
        self._jump_cache: dict[tuple[int | None, str], list[int]] = {}
        self._max_ng = max(1, int(suffix_max_ngram))
        self._max_cache = max(1, int(suffix_max_cached_responses))
        self._suffix_min_prob = suffix_min_prob
        self._suffix_min_count = max(1, suffix_min_count)
        self.suffix_trie: OnlineSuffixTrie = self._make_trie()
        self._schema_tries: dict[Any, OnlineSuffixTrie] = {}

    def _make_trie(self) -> OnlineSuffixTrie:
        return OnlineSuffixTrie(
            max_ngram=self._max_ng,
            max_spec_tokens=self.max_spec_tokens,
            max_cached_responses=self._max_cache,
            min_prob=self._suffix_min_prob,
            min_count=self._suffix_min_count,
            expected_dp=self.suffix_expected_dp,
        )

    def get_trie(self, schema_key: Any = None) -> OnlineSuffixTrie:
        if not self.suffix_per_schema or schema_key is None:
            return self.suffix_trie
        trie = self._schema_tries.get(schema_key)
        if trie is None:
            if len(self._schema_tries) >= self._max_schema_tries:
                self._schema_tries.pop(next(iter(self._schema_tries)))
            trie = self._make_trie()
            self._schema_tries[schema_key] = trie
        return trie

    def record_completed(
        self, token_ids: Sequence[int], *, schema_key: Any = None
    ) -> None:
        self.get_trie(schema_key).record_completed(token_ids)

    def _tokenize_jump(self, prev_token_id: int | None, jump_str: str) -> list[int]:
        key = (prev_token_id, jump_str)
        cached = self._jump_cache.get(key)
        if cached is not None:
            return cached
        if prev_token_id is not None:
            merged = self._encode(self._decode_tok(prev_token_id) + jump_str)
            toks = (
                merged[1 : 1 + self.max_spec_tokens]
                if (merged and merged[0] == prev_token_id)
                else self._encode(jump_str)[: self.max_spec_tokens]
            )
        else:
            toks = self._encode(jump_str)[: self.max_spec_tokens]
        if len(self._jump_cache) >= self._max_jump_cache:
            self._jump_cache.clear()
        self._jump_cache[key] = toks
        return toks

    def propose_for_request(
        self,
        matcher,
        validate_tokens_fn: Callable[[list[int]], list[int]],
        output_token_ids: Sequence[int],
        *,
        budget: int | None = None,
        schema_key: Any = None,
    ) -> list[int]:
        k = (
            self.max_spec_tokens
            if budget is None
            else min(budget, self.max_spec_tokens)
        )
        if k <= 0 or matcher.is_terminated():
            return []
        active_trie = self.get_trie(schema_key)
        draft: list[int] = []
        if matcher.is_completed():
            if self._eos_id is not None:
                draft = [self._eos_id]
        else:
            jump_str = matcher.find_jump_forward_string()
            if jump_str:
                prev_id = output_token_ids[-1] if output_token_ids else None
                draft = list(self._tokenize_jump(prev_id, jump_str)[:k])
        if self.enable_suffix_fallback and len(draft) < k:
            max_ng = active_trie.max_ngram
            virt_ctx = list(output_token_ids[-max_ng:]) + draft
            extra = active_trie.propose(virt_ctx, k - len(draft))
            if extra:
                draft.extend(extra)
        return validate_tokens_fn(draft[:k]) if draft else []


def _fill_full_mask_row(bitmask: Any, row: int) -> None:
    """Fill row with -1 (all tokens allowed), matching vLLM _full_mask semantics."""
    cell = bitmask[row]
    if hasattr(cell, "fill_"):
        cell.fill_(-1)
    elif hasattr(cell, "fill"):
        cell.fill(-1)
    elif isinstance(cell, list):
        bitmask[row] = [-1] * len(cell)
    else:
        bitmask[row] = -1


def _copy_mask_row(bitmask: Any, src_row: int, dst_row: int) -> None:
    """Copy the last valid bitmask row into dst_row on draft rejection.

    Matches vLLM's StructuredOutputManager.grammar_bitmask behavior.
    """
    dst = bitmask[dst_row]
    src = bitmask[src_row]
    if hasattr(dst, "copy_"):
        dst.copy_(src)
    elif hasattr(src, "copy"):
        bitmask[dst_row] = src.copy()
    elif isinstance(src, list):
        bitmask[dst_row] = list(src)
    else:
        bitmask[dst_row] = src


def fill_spec_bitmasks_batched(
    matchers: Sequence[Any],
    draft_tokens_list: Sequence[Sequence[int]],
    bitmask: Any,
    row_offsets: Sequence[int],
    batch_matcher: Any | None = None,
    batch_threshold: int = 64,
) -> None:
    """Depth-batched speculative bitmask fill with exact matcher rollback.

    Preserves vLLM `StructuredOutputManager` semantics:
      1. Matchers already terminated at position 0 are skipped (xgrammar asserts
         `!IsStopTokenAccepted()` otherwise); all `1 + len(draft)` rows are set
         to -1 (all tokens allowed).
      2. Position 0 of all live requests is filled with one C++
         `BatchGrammarMatcher` call when `count >= batch_threshold`.
      3. Live requests with non-empty drafts advance depth by depth. Every
         remaining row of the reused bitmask buffer is overwritten on grammar
         termination (-1, e.g. a drafted EOS) and on draft rejection (copy of
         the last valid row). All advanced matchers are rolled back exactly.
    """
    n = len(matchers)
    if n == 0:
        return

    live_pos0_matchers = []
    live_pos0_rows = []
    active = []
    for i, m in enumerate(matchers):
        row0 = row_offsets[i]
        draft_len = len(draft_tokens_list[i])
        if m.is_terminated():
            for off in range(1 + draft_len):
                _fill_full_mask_row(bitmask, row0 + off)
        else:
            live_pos0_matchers.append(m)
            live_pos0_rows.append(row0)
            if draft_len > 0:
                active.append(i)

    if live_pos0_matchers:
        if batch_matcher is not None and len(live_pos0_matchers) >= batch_threshold:
            batch_matcher.batch_fill_next_token_bitmask(
                live_pos0_matchers, bitmask, live_pos0_rows
            )
        else:
            for m, row in zip(live_pos0_matchers, live_pos0_rows):
                m.fill_next_token_bitmask(bitmask, row)

    if not active:
        return
    accepted = [0] * n
    max_depth = max(len(draft_tokens_list[i]) for i in active)
    try:
        for depth in range(max_depth):
            depth_matchers = []
            depth_rows = []
            next_active = []
            for i in active:
                draft = draft_tokens_list[i]
                if depth >= len(draft):
                    continue
                m = matchers[i]
                row0 = row_offsets[i]
                if m.is_terminated():
                    for rem in range(depth + 1, len(draft) + 1):
                        _fill_full_mask_row(bitmask, row0 + rem)
                    continue
                if m.accept_token(draft[depth]):
                    accepted[i] += 1
                    if m.is_terminated():
                        # E.g. a drafted EOS: remaining rows allow all tokens.
                        for rem in range(depth + 1, len(draft) + 1):
                            _fill_full_mask_row(bitmask, row0 + rem)
                    else:
                        depth_matchers.append(m)
                        depth_rows.append(row0 + depth + 1)
                        if depth + 1 < len(draft):
                            next_active.append(i)
                else:
                    # Draft rejected: copy the last valid row into the rest.
                    src_row = row0 + depth
                    for rem in range(depth + 1, len(draft) + 1):
                        _copy_mask_row(bitmask, src_row, row0 + rem)
            if depth_matchers:
                if batch_matcher is not None and len(depth_matchers) >= batch_threshold:
                    batch_matcher.batch_fill_next_token_bitmask(
                        depth_matchers, bitmask, depth_rows
                    )
                else:
                    for m, row in zip(depth_matchers, depth_rows):
                        m.fill_next_token_bitmask(bitmask, row)
            active = next_active
            if not active:
                break
    finally:
        if batch_matcher is not None:
            rb_m = [matchers[i] for i, cnt in enumerate(accepted) if cnt > 0]
            rb_c = [cnt for cnt in accepted if cnt > 0]
            if rb_m:
                if len(rb_m) >= batch_threshold:
                    batch_matcher.batch_rollback(rb_m, rb_c)
                else:
                    for m, cnt in zip(rb_m, rb_c):
                        m.rollback(cnt)
        else:
            for i, cnt in enumerate(accepted):
                if cnt > 0:
                    matchers[i].rollback(cnt)
