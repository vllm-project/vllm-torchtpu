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
"""3P hash-only multi-turn prefill token attribution tracker.

Retains zero raw customer prompt or reply tokens in memory. Every session
stores only keyed chained BLAKE2b block digests (plus keyed partial-block tail
digests), comparing incoming prompts from block 0 and separating prior prompts
from prior assistant replies using recorded token lengths rather than chat
template markers.
"""

from __future__ import annotations

import hashlib
import secrets
from array import array
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from vllm_torchtpu.telemetry.lru import BoundedLRU

CATEGORIES: tuple[str, ...] = (
    "cache_hit",
    "new_input",
    "prefix_mutation_loss",
    "unreused_reply_loss",
    "affinity_honored_eviction",
    "routing_loss",
)

SPAN_ATTRIBUTE_KEYS: dict[str, str] = {
    "cache_hit": "gen_ai.usage.cache_read_input_tokens",
    "new_input": "vllm.usage.new_input_tokens",
    "prefix_mutation_loss": "vllm.usage.prefix_mutation_loss_tokens",
    "unreused_reply_loss": "vllm.usage.unreused_reply_loss_tokens",
    "affinity_honored_eviction": "vllm.usage.affinity_honored_eviction_tokens",
    "routing_loss": "vllm.usage.routing_loss_tokens",
}

_DIGEST_SIZE = 8
_SEED_DIGEST = b"\x00" * _DIGEST_SIZE
_DOMAIN_BLOCK = b"B"
_DOMAIN_TAIL = b"T"
_DOMAIN_PROMPT_TAIL = b"P"
_DOMAIN_SESSION_ID = b"S"


def _hash_block(
    prev_digest: bytes,
    block_tokens: Sequence[int],
    hash_key: bytes,
) -> bytes:
    """Compute one keyed chained BLAKE2b block digest over a full block."""
    h = hashlib.blake2b(digest_size=_DIGEST_SIZE, key=hash_key)
    h.update(_DOMAIN_BLOCK)
    h.update(prev_digest)
    h.update(array("q", block_tokens).tobytes())
    return h.digest()


def _hash_tail(
    prev_digest: bytes,
    tail_tokens: Sequence[int],
    hash_key: bytes,
    *,
    domain: bytes = _DOMAIN_TAIL,
) -> bytes:
    """Compute a keyed BLAKE2b digest over a partial trailing token slice."""
    h = hashlib.blake2b(digest_size=_DIGEST_SIZE, key=hash_key)
    h.update(domain)
    h.update(prev_digest)
    h.update(len(tail_tokens).to_bytes(4, "little"))
    h.update(array("q", tail_tokens).tobytes())
    return h.digest()


def _u64_to_bytes(val: int) -> bytes:
    return val.to_bytes(_DIGEST_SIZE, "little")


def compute_chained_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    hash_key: bytes,
    *,
    prefix_hashes: Sequence[int] = (),
) -> tuple[array, bytes | None]:
    """Compute keyed chained full-block digests plus optional trailing tail digest.

    Block digests are packed as unsigned 64-bit integers in an ``array('Q')``
    (8 bytes per block, ~15.3 MiB at the 2M-block ceiling). When
    ``prefix_hashes`` is supplied, hashing resumes cleanly from block
    ``len(prefix_hashes)`` without recomputing already-verified prefix blocks.
    """
    n_full = len(token_ids) // block_size
    reuse = min(len(prefix_hashes), n_full)
    hashes = array("Q", prefix_hashes[:reuse])
    prev = _u64_to_bytes(hashes[-1]) if hashes else _SEED_DIGEST

    for block_idx in range(reuse, n_full):
        start = block_idx * block_size
        prev = _hash_block(prev, token_ids[start : start + block_size], hash_key)
        hashes.append(int.from_bytes(prev, "little"))

    rem_start = n_full * block_size
    tail_digest = (
        _hash_tail(prev, token_ids[rem_start:], hash_key)
        if rem_start < len(token_ids)
        else None
    )
    return hashes, tail_digest


@dataclass(slots=True)
class TokenBreakdown:
    """Mutually exclusive prefill token counts for one LLM turn."""

    cache_hit: int = 0
    new_input: int = 0
    prefix_mutation_loss: int = 0
    unreused_reply_loss: int = 0
    affinity_honored_eviction: int = 0
    routing_loss: int = 0
    uncached_tokens: int = 0
    session_attribution_available: bool = True
    mutation_offset_token_idx: int | None = None
    parent_session_id: str | None = None
    attribution_degraded: bool = False

    @property
    def total_tokens(self) -> int:
        if not self.session_attribution_available:
            return self.cache_hit + self.uncached_tokens
        return (
            self.cache_hit
            + self.new_input
            + self.prefix_mutation_loss
            + self.unreused_reply_loss
            + self.affinity_honored_eviction
            + self.routing_loss
        )

    def to_span_attributes(self) -> dict[str, int | bool]:
        """Serialize token breakdown attributes for OpenTelemetry spans."""
        attrs: dict[str, int | bool] = {
            SPAN_ATTRIBUTE_KEYS["cache_hit"]: self.cache_hit,
            "vllm.usage.session_attribution_available": (
                self.session_attribution_available
            ),
        }
        if not self.session_attribution_available:
            attrs["vllm.usage.uncached_input_tokens"] = self.uncached_tokens
            return attrs

        attrs[SPAN_ATTRIBUTE_KEYS["new_input"]] = self.new_input
        attrs[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] = self.prefix_mutation_loss
        attrs[SPAN_ATTRIBUTE_KEYS["unreused_reply_loss"]] = self.unreused_reply_loss
        attrs[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] = (
            self.affinity_honored_eviction
        )
        attrs[SPAN_ATTRIBUTE_KEYS["routing_loss"]] = self.routing_loss
        if self.mutation_offset_token_idx is not None:
            attrs["gen_ai.usage.mutation_offset_token_idx"] = (
                self.mutation_offset_token_idx
            )
        if self.attribution_degraded:
            attrs["vllm.usage.attribution_degraded"] = True
        return attrs


@dataclass(slots=True)
class _SessionHashState:
    """Hash-only state retained per session (zero raw token storage).

    ``block_hashes`` packs 8-byte BLAKE2b digests into ``array('Q')`` (8 bytes
    per block, ~15.3 MiB at the default 2M-block cap).
    """

    block_hashes: array
    prompt_len: int
    total_len: int
    tail_len: int
    tail_hash: bytes | None
    prompt_tail_len: int
    prompt_tail_hash: bytes | None
    turn_id: int | None
    cache_key: Hashable | None
    version: int


@dataclass(slots=True)
class _VerifiedPrefix:
    """Verified block count from ``classify_prefill`` for in-place reuse."""

    turn_id: int | None
    prior_version: int
    cache_key: Hashable | None
    matched_blocks: int


class SessionTurnTracker:
    """Hash-only multi-turn prefill classifier with bounded memory and keyed digests."""

    def __init__(
        self,
        *,
        block_size: int,
        max_sessions: int = 16_384,
        max_total_blocks: int = 2_000_000,
        hash_key: bytes | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        if max_sessions <= 0:
            raise ValueError(f"max_sessions must be > 0, got {max_sessions}")
        if max_total_blocks <= 0:
            raise ValueError(f"max_total_blocks must be > 0, got {max_total_blocks}")
        if hash_key is not None and not (1 <= len(hash_key) <= 64):
            raise ValueError("hash_key length must be between 1 and 64 bytes")

        self.block_size: int = block_size
        self._max_total_blocks: int = max_total_blocks
        self._hash_key: bytes = (
            hash_key if hash_key is not None else secrets.token_bytes(32)
        )
        self._sessions: BoundedLRU[str, _SessionHashState] = BoundedLRU(max_sessions)
        self._verified_prefix: BoundedLRU[str, _VerifiedPrefix] = BoundedLRU(
            max_sessions
        )
        self._dropped_turn_ids: BoundedLRU[str, set[int]] = BoundedLRU(max_sessions)
        self._total_blocks: int = 0
        self._version_seq: int = 0

    def hash_identifier(self, value: str) -> str:
        """Return a keyed non-reversible digest of a customer session ID."""
        h = hashlib.blake2b(digest_size=12, key=self._hash_key)
        h.update(_DOMAIN_SESSION_ID)
        h.update(value.encode("utf-8"))
        return h.hexdigest()

    def set_block_size(self, block_size: int) -> None:
        """Update the KV block size, clearing stored block digests if it changed."""
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        if block_size == self.block_size:
            return
        self.block_size = block_size
        self._sessions.clear()
        self._verified_prefix.clear()
        self._total_blocks = 0

    def mark_turn_dropped(self, session_id: str, turn_id: int | None = None) -> None:
        """Record that an async telemetry event for ``(session_id, turn_id)`` dropped.

        Only turns strictly after a dropped ``turn_id`` (or the next turn when
        ``turn_id`` is unset) skip the revisit-hop check and mark
        ``attribution_degraded``. Multiple pending dropped turn IDs are retained
        so consecutive drops do not overwrite an earlier unconsumed drop marker.
        """
        if not session_id:
            return
        self._verified_prefix.pop(session_id)
        recorded = -1 if turn_id is None else int(turn_id)
        drops = self._dropped_turn_ids.get(session_id)
        if drops is None:
            self._dropped_turn_ids.put(session_id, {recorded})
            return
        drops.add(recorded)
        if len(drops) > 256:
            non_neg = [d for d in drops if d >= 0]
            if non_neg:
                drops.discard(min(non_neg))

    def discard_inflight(self, session_id: str | None) -> None:
        """Drop any cached prefill verification state for an aborted request."""
        if session_id:
            self._verified_prefix.pop(session_id)

    def _lookup_prior(
        self,
        session_id: str | None,
        parent_session_id: str | None,
    ) -> tuple[_SessionHashState | None, str | None]:
        if session_id:
            own = self._sessions.get(session_id)
            if own is not None:
                return own, None
        if parent_session_id:
            parent = self._sessions.get(parent_session_id)
            if parent is not None:
                return parent, parent_session_id
        return None, None

    def _consume_applicable_drop(
        self, session_id: str | None, turn_id: int | None
    ) -> bool:
        """Return True iff a prior drop applies to this turn and consume it."""
        if not session_id:
            return False
        drops = self._dropped_turn_ids.peek(session_id)
        if not drops:
            return False
        if turn_id is None:
            self._dropped_turn_ids.pop(session_id)
            return True
        applicable = {d for d in drops if d == -1 or 0 <= d < turn_id}
        if not applicable:
            return False
        drops.difference_update(applicable)
        if not drops:
            self._dropped_turn_ids.pop(session_id)
        return True

    def classify_prefill(
        self,
        prompt_token_ids: Sequence[int],
        num_cached_tokens: int,
        *,
        session_id: str | None = None,
        turn_id: int | None = None,
        parent_session_id: str | None = None,
        cache_key: Hashable | None = None,
    ) -> TokenBreakdown:
        """Classify ``prompt_token_ids`` using keyed chained block digests only."""
        total = len(prompt_token_ids)
        hit = min(max(int(num_cached_tokens), 0), total)
        if total == 0:
            return TokenBreakdown(
                session_attribution_available=bool(session_id or parent_session_id),
                parent_session_id=parent_session_id,
            )

        # Requests with no session handle emit per-request counts only.
        if not session_id and not parent_session_id:
            return TokenBreakdown(
                cache_hit=hit,
                uncached_tokens=total - hit,
                session_attribution_available=False,
            )

        degraded = self._consume_applicable_drop(session_id, turn_id)
        prior, used_parent = self._lookup_prior(session_id, parent_session_id)

        is_revisit_hop = (
            not degraded
            and used_parent is None
            and session_id is not None
            and turn_id is not None
            and prior is not None
            and prior.turn_id is not None
            and turn_id > prior.turn_id + 1
        )
        if is_revisit_hop and session_id is not None:
            self._verified_prefix.pop(session_id)
            prior = None

        if prior is not None:
            return self._classify_against_prior(
                prompt_token_ids,
                hit,
                prior,
                parent_session_id=used_parent or parent_session_id,
                used_parent=used_parent is not None,
                session_id=session_id if used_parent is None else None,
                turn_id=turn_id,
                cache_key=cache_key,
                attribution_degraded=degraded,
            )

        # No prior state on this replica: degraded turns or Turn 1 count as
        # new_input; known multi-turn server hops (turn_id > 1) count as
        # routing_loss.
        if not degraded and session_id and turn_id is not None and turn_id > 1:
            return TokenBreakdown(
                cache_hit=hit,
                routing_loss=total - hit,
                parent_session_id=parent_session_id,
            )
        return TokenBreakdown(
            cache_hit=hit,
            new_input=total - hit,
            parent_session_id=parent_session_id,
            attribution_degraded=degraded,
        )

    def _classify_against_prior(
        self,
        prompt_token_ids: Sequence[int],
        hit: int,
        prior: _SessionHashState,
        *,
        parent_session_id: str | None,
        used_parent: bool,
        session_id: str | None,
        turn_id: int | None,
        cache_key: Hashable | None,
        attribution_degraded: bool,
    ) -> TokenBreakdown:
        bs = self.block_size
        total = len(prompt_token_ids)

        diverge_block: int | None = None
        diverge_idx: int | None = None
        matched_blocks = 0

        cache_key_changed = prior.cache_key != cache_key
        if cache_key_changed:
            diverge_block = 0
            diverge_idx = 0
        else:
            common_full = min(len(prior.block_hashes), total // bs)
            prev = _SEED_DIGEST
            for block_idx in range(common_full):
                start = block_idx * bs
                digest = _hash_block(
                    prev, prompt_token_ids[start : start + bs], self._hash_key
                )
                if int.from_bytes(digest, "little") != prior.block_hashes[block_idx]:
                    diverge_block = block_idx
                    diverge_idx = start
                    break
                prev = digest
                matched_blocks = block_idx + 1

            if diverge_idx is None:
                if total < prior.total_len:
                    # Any trailing partial block past `common_full * bs` cannot be
                    # verified against prior's full block (or longer tail), so
                    # treat it as divergence at `common_full * bs` in every branch.
                    if total > common_full * bs:
                        diverge_block = common_full
                        diverge_idx = common_full * bs
                elif prior.tail_len > 0:
                    full_end = len(prior.block_hashes) * bs
                    cand_tail = _hash_tail(
                        prev,
                        prompt_token_ids[full_end : prior.total_len],
                        self._hash_key,
                    )
                    if cand_tail != prior.tail_hash:
                        diverge_block = len(prior.block_hashes)
                        diverge_idx = full_end

        if session_id is not None:
            if matched_blocks > 0:
                self._verified_prefix.put(
                    session_id,
                    _VerifiedPrefix(
                        turn_id=turn_id,
                        prior_version=prior.version,
                        cache_key=cache_key,
                        matched_blocks=matched_blocks,
                    ),
                )
            else:
                self._verified_prefix.pop(session_id)

        if diverge_idx is None:
            # vLLM V1 APC only seals complete `block_size`-token blocks whose
            # KV vectors were computed on the prior turn; when the prior turn
            # generated >= 1 output token, the final sampled token never ran a
            # forward pass. Any unchanged tokens in the trailing unsealed
            # partial block were never cached in HBM, so only full sealed blocks
            # below `sealed_prefix` count as affinity_honored_eviction.
            computed_prior_len = (
                prior.total_len - 1
                if prior.total_len > prior.prompt_len
                else prior.total_len
            )
            sealed_prefix = (max(0, computed_prior_len) // bs) * bs
            cacheable_prefix = max(hit, min(sealed_prefix, total))
            return TokenBreakdown(
                cache_hit=hit,
                affinity_honored_eviction=max(0, cacheable_prefix - hit),
                new_input=total - cacheable_prefix,
                parent_session_id=parent_session_id,
                attribution_degraded=attribution_degraded,
            )

        if used_parent:
            # A forked child diverging from its parent's prior history is
            # introducing child-specific prompt tokens, not mutating its own
            # history. Only unchanged blocks before `diverge_idx` can be
            # eviction; everything after `max(hit, diverge_idx)` is `new_input`.
            clamped_diverge = min(diverge_idx, total)
            evict_before_diverge = max(0, clamped_diverge - hit)
            return TokenBreakdown(
                cache_hit=hit,
                affinity_honored_eviction=evict_before_diverge,
                new_input=total - max(hit, clamped_diverge),
                parent_session_id=parent_session_id,
                attribution_degraded=attribution_degraded,
            )

        # Determine whether divergence occurred inside the prior prompt
        # [0, prior.prompt_len) or inside the prior assistant reply
        # [prior.prompt_len, prior.total_len).
        in_prior_prompt = self._divergence_is_in_prior_prompt(
            prompt_token_ids,
            prior,
            diverge_block=diverge_block,
            diverge_idx=diverge_idx,
            matched_blocks=matched_blocks,
            cache_key_changed=cache_key_changed,
        )

        # Diverged path: `evict_before_diverge` stays bounded by the prior's
        # last sealed full block, while `loss_after_diverge` measures all
        # client-invalidated prior tokens up to `prior.total_len` so stripped
        # replies shorter than `block_size` still surface in
        # `unreused_reply_loss`.
        expected_prefix = max(hit, min(prior.total_len, total))
        new_input = total - expected_prefix
        clamped_diverge = min(diverge_idx, expected_prefix)
        evict_before_diverge = max(0, clamped_diverge - hit)
        loss_after_diverge = max(0, expected_prefix - max(hit, clamped_diverge))

        if in_prior_prompt:
            return TokenBreakdown(
                cache_hit=hit,
                affinity_honored_eviction=evict_before_diverge,
                prefix_mutation_loss=loss_after_diverge,
                new_input=new_input,
                mutation_offset_token_idx=(
                    diverge_idx if loss_after_diverge > 0 else None
                ),
                parent_session_id=parent_session_id,
                attribution_degraded=attribution_degraded,
            )

        return TokenBreakdown(
            cache_hit=hit,
            affinity_honored_eviction=evict_before_diverge,
            unreused_reply_loss=loss_after_diverge,
            new_input=new_input,
            parent_session_id=parent_session_id,
            attribution_degraded=attribution_degraded,
        )

    def _divergence_is_in_prior_prompt(
        self,
        prompt_token_ids: Sequence[int],
        prior: _SessionHashState,
        *,
        diverge_block: int | None,
        diverge_idx: int,
        matched_blocks: int,
        cache_key_changed: bool,
    ) -> bool:
        """Distinguish prior-prompt edits from prior-reply edits without markers."""
        if cache_key_changed:
            return True
        if diverge_idx >= prior.prompt_len:
            return False
        prompt_boundary_block = prior.prompt_len // self.block_size
        if (
            diverge_block == prompt_boundary_block
            and prior.prompt_tail_len > 0
            and len(prompt_token_ids) >= prior.prompt_len
        ):
            # Divergence occurred in the straddling block containing reply_start.
            # Check the keyed digest over [prompt_full, prior.prompt_len) to see
            # whether the prior prompt itself changed or only the reply changed.
            prev = (
                _u64_to_bytes(prior.block_hashes[matched_blocks - 1])
                if matched_blocks > 0
                else _SEED_DIGEST
            )
            prompt_full = prompt_boundary_block * self.block_size
            cand_ptail = _hash_tail(
                prev,
                prompt_token_ids[prompt_full : prior.prompt_len],
                self._hash_key,
                domain=_DOMAIN_PROMPT_TAIL,
            )
            return cand_ptail != prior.prompt_tail_hash
        return True

    def record_turn_completion(
        self,
        session_id: str | None,
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int] = (),
        *,
        turn_id: int | None = None,
        cache_key: Hashable | None = None,
    ) -> None:
        """Persist keyed chained digests for ``prompt + output`` (no raw tokens)."""
        if not session_id:
            return

        bs = self.block_size
        prompt_len = len(prompt_token_ids)
        output_len = len(output_token_ids)
        total_len = prompt_len + output_len
        if total_len == 0:
            return

        if turn_id is not None:
            drops = self._dropped_turn_ids.peek(session_id)
            if drops:
                drops.difference_update({d for d in drops if 0 <= d <= turn_id})
                if not drops:
                    self._dropped_turn_ids.pop(session_id)

        prior = self._sessions.peek(session_id)
        verified = self._verified_prefix.pop(session_id)
        verified_blocks = 0
        if (
            prior is not None
            and verified is not None
            and verified.prior_version == prior.version
            and verified.turn_id == turn_id
            and verified.cache_key == cache_key
            and verified.matched_blocks > 0
        ):
            # Reuse verified block digests in place; hash only new trailing blocks.
            verified_blocks = verified.matched_blocks

        full_blocks = total_len // bs
        prompt_full_blocks = prompt_len // bs
        prompt_tail_len = prompt_len % bs

        reuse = min(verified_blocks, full_blocks)
        if prior is not None and reuse == len(prior.block_hashes) and reuse > 0:
            # Mutate prior's packed array('Q') in place when extending unchanged prefix.
            block_hashes = prior.block_hashes
            old_block_count = len(block_hashes)
        elif prior is not None and reuse > 0:
            block_hashes = prior.block_hashes[:reuse]
            old_block_count = len(prior.block_hashes)
        else:
            block_hashes = array("Q")
            old_block_count = len(prior.block_hashes) if prior is not None else 0

        prev = _u64_to_bytes(block_hashes[-1]) if block_hashes else _SEED_DIGEST

        def _slice_combined(start: int, end: int) -> Sequence[int]:
            if end <= prompt_len:
                return prompt_token_ids[start:end]
            if start >= prompt_len:
                return output_token_ids[start - prompt_len : end - prompt_len]
            return list(prompt_token_ids[start:prompt_len]) + list(
                output_token_ids[: end - prompt_len]
            )

        for block_idx in range(reuse, full_blocks):
            start = block_idx * bs
            prev = _hash_block(prev, _slice_combined(start, start + bs), self._hash_key)
            block_hashes.append(int.from_bytes(prev, "little"))

        tail_len = total_len % bs
        tail_hash = (
            _hash_tail(
                prev,
                _slice_combined(full_blocks * bs, total_len),
                self._hash_key,
            )
            if tail_len > 0
            else None
        )

        prompt_tail_hash: bytes | None = None
        if prompt_tail_len > 0:
            p_prev = (
                _u64_to_bytes(block_hashes[prompt_full_blocks - 1])
                if prompt_full_blocks > 0
                else _SEED_DIGEST
            )
            prompt_tail_hash = _hash_tail(
                p_prev,
                prompt_token_ids[prompt_full_blocks * bs : prompt_len],
                self._hash_key,
                domain=_DOMAIN_PROMPT_TAIL,
            )

        self._version_seq += 1
        new_state = _SessionHashState(
            block_hashes=block_hashes,
            prompt_len=prompt_len,
            total_len=total_len,
            tail_len=tail_len,
            tail_hash=tail_hash,
            prompt_tail_len=prompt_tail_len,
            prompt_tail_hash=prompt_tail_hash,
            turn_id=turn_id,
            cache_key=cache_key,
            version=self._version_seq,
        )

        evicted = self._sessions.put(session_id, new_state)
        self._total_blocks += len(block_hashes) - old_block_count
        for ev_key, ev_state in evicted:
            if ev_key != session_id:
                self._total_blocks -= len(ev_state.block_hashes)
                self._verified_prefix.pop(ev_key)
                self._dropped_turn_ids.pop(ev_key)

        self._enforce_block_budget(keep_session_id=session_id)

    def _enforce_block_budget(self, *, keep_session_id: str) -> None:
        while self._total_blocks > self._max_total_blocks and len(self._sessions) > 1:
            oldest = self._sessions.pop_oldest()
            if oldest is None:
                break
            ev_key, ev_state = oldest
            if ev_key == keep_session_id:
                self._sessions.put(ev_key, ev_state)
                break
            self._total_blocks -= len(ev_state.block_hashes)
            self._verified_prefix.pop(ev_key)
            self._dropped_turn_ids.pop(ev_key)
        if self._total_blocks < 0:
            self._total_blocks = 0

    def __len__(self) -> int:
        return len(self._sessions)
