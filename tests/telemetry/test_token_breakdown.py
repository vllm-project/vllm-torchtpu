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
"""Unit tests for the 3P hash-only SessionTurnTracker and BoundedLRU."""

from __future__ import annotations

import pytest

from vllm_torchtpu.telemetry import token_breakdown as tb_mod
from vllm_torchtpu.telemetry.lru import BoundedLRU
from vllm_torchtpu.telemetry.token_breakdown import (
    CATEGORIES,
    SPAN_ATTRIBUTE_KEYS,
    SessionTurnTracker,
    compute_chained_block_hashes,
)


def test_bounded_lru_returns_evicted_entries_and_enforces_capacity() -> None:
    lru: BoundedLRU[str, int] = BoundedLRU(2)
    assert lru.put("a", 1) == []
    assert lru.put("b", 2) == []
    assert lru.get("a") == 1  # refreshes "a"
    assert lru.put("c", 3) == [("b", 2)]
    assert lru.peek("b") is None
    assert len(lru) == 2
    assert lru.pop_oldest() == ("a", 1)
    assert lru.pop("c") == 3
    assert lru.pop_oldest() is None
    with pytest.raises(ValueError, match="maxsize"):
        BoundedLRU(0)


def test_session_state_stores_no_raw_tokens_and_uses_keyed_digests() -> None:
    key_a = b"A" * 32
    key_b = b"B" * 32
    tokens = list(range(100, 120))  # 1 full block (16) + 4-token tail

    hashes_a, tail_a = compute_chained_block_hashes(tokens, 16, key_a)
    hashes_b, tail_b = compute_chained_block_hashes(tokens, 16, key_b)
    assert len(hashes_a) == 1
    assert tail_a is not None and tail_b is not None
    # Keyed digests must differ across keys even for a short 4-token tail.
    assert hashes_a != hashes_b
    assert tail_a != tail_b

    tracker = SessionTurnTracker(block_size=16, hash_key=key_a)
    tracker.record_turn_completion("cust-secret-sess", tokens, [999, 998], turn_id=1)
    state = tracker._sessions.peek("cust-secret-sess")
    assert state is not None
    assert not hasattr(state, "tokens")
    assert len(state.block_hashes) == 1
    assert state.block_hashes.typecode == "Q"
    assert state.block_hashes.itemsize == 8
    assert state.tail_len == 6
    assert state.tail_hash is not None

    # Customer session ID hashing is deterministic within tracker, non-raw, and keyed.
    hashed_a = tracker.hash_identifier("cust-secret-sess")
    tracker_b = SessionTurnTracker(block_size=16, hash_key=key_b)
    hashed_b = tracker_b.hash_identifier("cust-secret-sess")
    assert hashed_a == tracker.hash_identifier("cust-secret-sess")
    assert hashed_a != "cust-secret-sess"
    assert hashed_a != hashed_b


def test_no_session_id_emits_per_request_counts_without_session_categories() -> None:
    tracker = SessionTurnTracker(block_size=16)
    bd = tracker.classify_prefill(
        list(range(40)), num_cached_tokens=16, session_id=None
    )
    assert bd.session_attribution_available is False
    assert bd.cache_hit == 16
    assert bd.uncached_tokens == 24
    assert bd.total_tokens == 40
    assert bd.new_input == 0
    attrs = bd.to_span_attributes()
    assert attrs == {
        "gen_ai.usage.cache_read_input_tokens": 16,
        "vllm.usage.uncached_input_tokens": 24,
        "vllm.usage.session_attribution_available": False,
    }
    assert "vllm.usage.new_input_tokens" not in attrs
    assert "vllm.usage.cross_session_opportunity_tokens" not in attrs


def test_multi_turn_hit_eviction_and_inplace_hash_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = SessionTurnTracker(block_size=16)
    p1 = list(range(32))
    o1 = list(range(32, 48))
    b1 = tracker.classify_prefill(p1, num_cached_tokens=0, session_id="s1", turn_id=1)
    assert b1.new_input == 32 and b1.total_tokens == 32
    tracker.record_turn_completion("s1", p1, o1, turn_id=1)
    state1 = tracker._sessions.peek("s1")
    assert state1 is not None
    original_hash_list = state1.block_hashes
    assert len(original_hash_list) == 3

    # Turn 2 appends 32 new tokens and suffers HBM eviction of 16 cached tokens
    # (prior_total=48 with 16 output tokens -> 47 computed KV slots -> 32 sealed).
    p2 = p1 + o1 + list(range(100, 132))
    o2 = list(range(200, 216))
    b2 = tracker.classify_prefill(p2, num_cached_tokens=16, session_id="s1", turn_id=2)
    assert b2.cache_hit == 16
    assert b2.affinity_honored_eviction == 16
    assert b2.new_input == 48
    assert b2.prefix_mutation_loss == 0
    assert b2.unreused_reply_loss == 0
    assert b2.total_tokens == len(p2)

    # Spy on _hash_block during record_turn_completion to prove in-place reuse:
    # total_len = 80 + 16 = 96 (6 blocks); blocks 0..2 reused, only 3..5 hashed!
    hash_calls = 0
    orig_hash_block = tb_mod._hash_block

    def _counting_hash_block(*args, **kwargs):
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash_block(*args, **kwargs)

    monkeypatch.setattr(tb_mod, "_hash_block", _counting_hash_block)
    tracker.record_turn_completion("s1", p2, o2, turn_id=2)
    state2 = tracker._sessions.peek("s1")
    assert state2 is not None
    assert state2.block_hashes is original_hash_list
    assert len(state2.block_hashes) == 6
    assert hash_calls == 3
    expected_digests, _ = compute_chained_block_hashes(p2 + o2, 16, tracker._hash_key)
    assert state2.block_hashes == expected_digests

    # Verify stash-reuse guard rejects mismatched turn_id, cache_key, and prior_version.
    p3 = p2 + o2 + list(range(300, 316))
    o3 = list(range(400, 416))
    # 1) turn_id mismatch -> cache_key matches (both None), so only turn_id rejects.
    tracker.classify_prefill(p3, num_cached_tokens=96, session_id="s1", turn_id=3)
    stashed_t = tracker._verified_prefix.peek("s1")
    assert stashed_t is not None and stashed_t.cache_key is None
    hash_calls = 0
    tracker.record_turn_completion("s1", p3, o3, turn_id=99)
    assert hash_calls == 8
    # 2) cache_key mismatch -> populate stash with matching key None, then
    #    complete with "k2" so only the cache_key guard rejects reuse.
    p4 = p3 + o3 + list(range(500, 516))
    o4 = list(range(600, 616))
    tracker.classify_prefill(p4, num_cached_tokens=128, session_id="s1", turn_id=100)
    stashed_k = tracker._verified_prefix.peek("s1")
    assert stashed_k is not None and stashed_k.cache_key is None
    hash_calls = 0
    tracker.record_turn_completion("s1", p4, o4, turn_id=100, cache_key="k2")
    assert hash_calls == 10
    # 3) prior_version mismatch -> populate stash with matching key "k2", then
    #    bump prior.version so only the prior_version guard rejects reuse.
    p5 = p4 + o4 + list(range(700, 716))
    o5 = list(range(800, 816))
    tracker.classify_prefill(
        p5, num_cached_tokens=160, session_id="s1", turn_id=101, cache_key="k2"
    )
    stashed_v = tracker._verified_prefix.peek("s1")
    assert stashed_v is not None and stashed_v.cache_key == "k2"
    prior_s1 = tracker._sessions.peek("s1")
    assert prior_s1 is not None
    prior_s1.version += 1
    hash_calls = 0
    tracker.record_turn_completion("s1", p5, o5, turn_id=101, cache_key="k2")
    assert hash_calls == 12


def test_divergence_past_first_chunk_and_block_aligned_mutation_offset() -> None:
    """Detect prefix mutation far past 4096 tokens without raw token storage."""
    bs = 16
    tracker = SessionTurnTracker(block_size=bs)
    p1 = list(range(5000))  # 312 full blocks + 8-token tail
    o1 = list(range(5000, 5024))
    tracker.record_turn_completion("s-long", p1, o1, turn_id=1)

    # Mutate token 4500 (block 281, offset 281 * 16 = 4496) well past first 4096 tokens.
    p2 = list(p1) + list(o1) + [99999] * 32
    p2[4500] = 777777
    bd = tracker.classify_prefill(
        p2, num_cached_tokens=4496, session_id="s-long", turn_id=2
    )
    assert bd.cache_hit == 4496
    assert bd.prefix_mutation_loss == len(p1) + len(o1) - 4496
    assert bd.new_input == 32
    assert bd.mutation_offset_token_idx == 4496
    assert bd.total_tokens == len(p2)


@pytest.mark.parametrize("prompt_len", [32, 20, 6])
def test_reply_divergence_vs_prompt_mutation_without_chat_markers(
    prompt_len: int,
) -> None:
    """Separate unreused_reply_loss from prefix_mutation_loss using recorded
    prompt_len / total_len for both block-aligned (32) and straddling (20) prompts."""
    bs = 16
    tracker = SessionTurnTracker(block_size=bs)
    p1 = list(range(prompt_len))
    o1 = list(range(1000, 1032))  # 32-token reply (e.g. thinking + answer)
    tracker.record_turn_completion("s-reply", p1, o1, turn_id=1)

    # Case 1: Prior prompt untouched, reply stripped/rewritten -> unreused_reply_loss.
    rewritten_reply = list(range(2000, 2032))
    p2_reply_changed = p1 + rewritten_reply + list(range(3000, 3016))
    hit_blocks = (prompt_len // bs) * bs
    bd_reply = tracker.classify_prefill(
        p2_reply_changed,
        num_cached_tokens=hit_blocks,
        session_id="s-reply",
        turn_id=2,
    )
    assert bd_reply.prefix_mutation_loss == 0
    assert bd_reply.mutation_offset_token_idx is None
    assert bd_reply.unreused_reply_loss == (prompt_len + len(o1)) - hit_blocks
    assert bd_reply.new_input == 16
    assert bd_reply.total_tokens == len(p2_reply_changed)

    # Case 2: Prior prompt mutated inside straddling/earlier block -> mutation loss.
    p2_prompt_changed = list(p1) + list(o1) + list(range(3000, 3016))
    p2_prompt_changed[prompt_len - 1] = 888888
    mut_block_start = ((prompt_len - 1) // bs) * bs
    bd_prompt = tracker.classify_prefill(
        p2_prompt_changed,
        num_cached_tokens=mut_block_start,
        session_id="s-reply",
        turn_id=2,
    )
    assert bd_prompt.prefix_mutation_loss == (prompt_len + len(o1)) - mut_block_start
    assert bd_prompt.unreused_reply_loss == 0
    assert bd_prompt.mutation_offset_token_idx == mut_block_start
    assert bd_prompt.total_tokens == len(p2_prompt_changed)


@pytest.mark.parametrize("prompt_len", [32, 6])
def test_existing_session_switching_cache_key_reports_prefix_mutation(
    prompt_len: int,
) -> None:
    """Switching LoRA / cache_key on an existing session invalidates at offset 0."""
    tracker = SessionTurnTracker(block_size=16)
    p1 = list(range(prompt_len))
    o1 = list(range(100, 116))
    tracker.record_turn_completion("s-lora", p1, o1, turn_id=1, cache_key=None)

    p2 = p1 + o1 + list(range(200, 208))
    bd = tracker.classify_prefill(
        p2,
        num_cached_tokens=0,
        session_id="s-lora",
        turn_id=2,
        cache_key="lora-adapter-v2",
    )
    assert bd.prefix_mutation_loss == prompt_len + len(o1)
    assert bd.unreused_reply_loss == 0
    assert bd.new_input == 8
    assert bd.mutation_offset_token_idx == 0
    assert bd.total_tokens == len(p2)


def test_dropped_turn_degrades_next_turn_only_and_keeps_eviction_loss() -> None:
    """Dropped turn_id must not degrade its own prefill and must keep evicted
    history classified as eviction rather than new_input on the next turn."""
    tracker = SessionTurnTracker(block_size=16)
    p1 = list(range(32))
    o1 = list(range(32, 48))
    tracker.record_turn_completion("s-drop", p1, o1, turn_id=1)

    # Simulate Turn 2's finish being dropped BEFORE worker processes Turn 2's prefill.
    tracker.mark_turn_dropped("s-drop", turn_id=2)

    # Turn 2 prefill runs: must NOT be degraded (turn_id == dropped_turn_id).
    p2 = p1 + o1 + list(range(100, 116))
    b2 = tracker.classify_prefill(
        p2, num_cached_tokens=48, session_id="s-drop", turn_id=2
    )
    assert b2.attribution_degraded is False
    assert b2.cache_hit == 48
    assert b2.new_input == 16

    # Turn 2 finish was dropped (record_turn_completion never ran for Turn 2).
    # Turn 3 arrives with Turn 1's prefix intact (partially evicted: hit=16 out of 48)
    # plus Turn 2's content and Turn 3's new tokens.
    p3 = p2 + list(range(200, 232))
    b3 = tracker.classify_prefill(
        p3, num_cached_tokens=16, session_id="s-drop", turn_id=3
    )
    assert b3.attribution_degraded is True
    # Skipped revisit-hop rule: classified against Turn 1's sealed prefix (32 tokens),
    # so the 16 evicted full-block tokens stay affinity_honored_eviction.
    assert b3.cache_hit == 16
    assert b3.affinity_honored_eviction == 16
    assert b3.routing_loss == 0
    assert b3.new_input == len(p3) - 32
    assert b3.total_tokens == len(p3)
    assert b3.to_span_attributes()["vllm.usage.attribution_degraded"] is True

    # Once Turn 3 completes, Turn 4 is no longer degraded.
    tracker.record_turn_completion("s-drop", p3, list(range(300, 316)), turn_id=3)
    p4 = p3 + list(range(300, 316)) + list(range(400, 416))
    b4 = tracker.classify_prefill(
        p4, num_cached_tokens=len(p3) + 16, session_id="s-drop", turn_id=4
    )
    assert b4.attribution_degraded is False
    assert b4.new_input == 16
    assert "vllm.usage.attribution_degraded" not in b4.to_span_attributes()


def test_revisit_hop_and_cold_hop_report_routing_loss() -> None:
    tracker = SessionTurnTracker(block_size=16)
    p1 = list(range(32))
    o1 = list(range(32, 48))
    tracker.record_turn_completion("s-hop", p1, o1, turn_id=1)

    # Revisit hop (Turn 3 without any local drop) -> routing_loss.
    p3 = p1 + o1 + list(range(100, 148))
    b3 = tracker.classify_prefill(
        p3, num_cached_tokens=16, session_id="s-hop", turn_id=3
    )
    assert b3.attribution_degraded is False
    assert b3.cache_hit == 16
    assert b3.routing_loss == len(p3) - 16
    assert b3.total_tokens == len(p3)

    # Cold hop for unknown session with turn_id > 1 -> routing_loss.
    b_cold = tracker.classify_prefill(
        p3, num_cached_tokens=0, session_id="s-new", turn_id=4
    )
    assert b_cold.routing_loss == len(p3)
    assert b_cold.total_tokens == len(p3)


def test_parent_session_inheritance_block_budget_and_block_size_change() -> None:
    tracker = SessionTurnTracker(block_size=16, max_sessions=10, max_total_blocks=5)
    p_parent = list(range(48))  # 3 blocks
    tracker.record_turn_completion("parent", p_parent, (), turn_id=1)

    # Child sub-agent inherits parent's hashed prefix.
    p_child = p_parent + list(range(100, 116))
    bc = tracker.classify_prefill(
        p_child,
        num_cached_tokens=32,
        session_id="child",
        parent_session_id="parent",
        turn_id=1,
    )
    assert bc.cache_hit == 32
    assert bc.affinity_honored_eviction == 16
    assert bc.new_input == 16
    assert bc.parent_session_id == "parent"
    assert bc.total_tokens == len(p_child)

    # Recording a 4-block session evicts "parent" (3 blocks) under budget 5.
    tracker.record_turn_completion("child", p_child, (), turn_id=1)
    assert tracker._sessions.peek("parent") is None
    assert tracker._sessions.peek("child") is not None
    assert tracker._total_blocks == 4

    # Changing block_size clears incompatible digests.
    tracker.set_block_size(32)
    assert tracker.block_size == 32
    assert len(tracker) == 0
    assert tracker._total_blocks == 0
    assert "cross_session_opportunity" not in CATEGORIES
    assert "cross_session_opportunity" not in SPAN_ATTRIBUTE_KEYS


@pytest.mark.parametrize(("block_size", "n_new"), [(16, 8), (128, 127)])
def test_shorter_prompt_unverified_trailing_partial_block_is_not_eviction(
    block_size: int, n_new: int
) -> None:
    """Trailing partial block past common_full*bs must not be labeled eviction."""
    tracker = SessionTurnTracker(block_size=block_size, hash_key=b"k" * 32)
    p1 = list(range(2 * block_size))
    o1 = list(range(2 * block_size, 4 * block_size))
    tracker.record_turn_completion("s", p1, o1, turn_id=1)

    p2 = p1 + o1[:block_size] + [1_000_000 + i for i in range(n_new)]
    b2 = tracker.classify_prefill(
        p2, num_cached_tokens=3 * block_size, session_id="s", turn_id=2
    )
    assert b2.cache_hit == 3 * block_size
    assert b2.unreused_reply_loss == n_new
    assert b2.affinity_honored_eviction == 0
    assert b2.prefix_mutation_loss == 0
    assert b2.total_tokens == len(p2)


def test_stale_drop_marker_cleared_when_turn_completes() -> None:
    """Completing turn 2 clears a stale turn-2 drop marker so turn 3 is clean."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"k" * 32)
    p1 = list(range(32))
    o1 = list(range(32, 48))
    tracker.record_turn_completion("s", p1, o1, turn_id=1)

    tracker.mark_turn_dropped("s", turn_id=2)
    p2 = p1 + o1 + list(range(100, 116))
    o2 = list(range(200, 216))
    tracker.record_turn_completion("s", p2, o2, turn_id=2)

    p3 = p2 + o2 + list(range(300, 316))
    b3 = tracker.classify_prefill(p3, num_cached_tokens=48, session_id="s", turn_id=3)
    assert b3.attribution_degraded is False
    assert b3.cache_hit == 48
    assert b3.affinity_honored_eviction == 16
    assert b3.new_input == 32
    assert b3.total_tokens == len(p3)


def test_tail_digest_match_and_mismatch_branches() -> None:
    """Exercises prior.tail_len > 0 when total >= prior.total_len."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"t" * 32)
    # Prompt=32 (2 full blocks), output=6 -> total_len=38 (tail_len=6 in reply).
    p1 = list(range(32))
    o1 = [500, 501, 502, 503, 504, 505]
    tracker.record_turn_completion("s-tail", p1, o1, turn_id=1)

    # Exact tail match + 10 new tokens -> zero reply loss, zero false eviction
    # (the 6-token partial tail was never sealed into a full block in HBM).
    p2_match = p1 + o1 + list(range(700, 710))
    b_match = tracker.classify_prefill(
        p2_match, num_cached_tokens=32, session_id="s-tail", turn_id=2
    )
    assert b_match.cache_hit == 32
    assert b_match.affinity_honored_eviction == 0
    assert b_match.unreused_reply_loss == 0
    assert b_match.new_input == 16
    assert b_match.total_tokens == len(p2_match)

    # Mutated tail tokens -> unreused_reply_loss=6, affinity_honored_eviction=0.
    p2_diff = p1 + [900, 901, 902, 903, 904, 905] + list(range(700, 710))
    b_diff = tracker.classify_prefill(
        p2_diff, num_cached_tokens=32, session_id="s-tail", turn_id=2
    )
    assert b_diff.cache_hit == 32
    assert b_diff.unreused_reply_loss == 6
    assert b_diff.affinity_honored_eviction == 0
    assert b_diff.new_input == 10
    assert b_diff.total_tokens == len(p2_diff)


def test_divergence_with_hit_below_and_above_diverge_offset() -> None:
    """Covers num_cached_tokens != diverge_idx, including mutation below cache hit."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"d" * 32)
    p1 = list(range(64))
    o1 = list(range(64, 80))
    tracker.record_turn_completion("s-off", p1, o1, turn_id=1)

    # Mutate block 2 (offset 32) while only block 0 (16 tokens) hit HBM:
    # [0..16) cache_hit, [16..32) affinity_honored_eviction, [32..80) mutation_loss.
    p2 = list(p1) + list(o1) + list(range(200, 216))
    p2[35] = 999999
    b_below = tracker.classify_prefill(
        p2, num_cached_tokens=16, session_id="s-off", turn_id=2
    )
    assert b_below.cache_hit == 16
    assert b_below.affinity_honored_eviction == 16
    assert b_below.prefix_mutation_loss == 48
    assert b_below.new_input == 16
    assert b_below.mutation_offset_token_idx == 32
    assert b_below.total_tokens == len(p2)
    assert b_below.to_span_attributes() == {
        SPAN_ATTRIBUTE_KEYS["cache_hit"]: 16,
        SPAN_ATTRIBUTE_KEYS["new_input"]: 16,
        SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]: 16,
        SPAN_ATTRIBUTE_KEYS["routing_loss"]: 0,
        SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]: 48,
        SPAN_ATTRIBUTE_KEYS["unreused_reply_loss"]: 0,
        "vllm.usage.session_attribution_available": True,
        "gen_ai.usage.mutation_offset_token_idx": 32,
    }

    # Unmutated turn omits mutation_offset_token_idx from span attributes.
    # Prior total=80 (64 prompt + 16 output -> 79 computed KV -> 64 sealed);
    # hit=48 means 16 sealed tokens evicted, 16 unsealed tail + 16 new = 32 new.
    b_clean = tracker.classify_prefill(
        p1 + o1 + list(range(200, 216)),
        num_cached_tokens=48,
        session_id="s-off",
        turn_id=2,
    )
    clean_attrs = b_clean.to_span_attributes()
    assert "gen_ai.usage.mutation_offset_token_idx" not in clean_attrs
    assert clean_attrs == {
        SPAN_ATTRIBUTE_KEYS["cache_hit"]: 48,
        SPAN_ATTRIBUTE_KEYS["new_input"]: 32,
        SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]: 16,
        SPAN_ATTRIBUTE_KEYS["routing_loss"]: 0,
        SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]: 0,
        SPAN_ATTRIBUTE_KEYS["unreused_reply_loss"]: 0,
        "vllm.usage.session_attribution_available": True,
    }

    # Regression: mutation at block 1 (offset 16) while reported hit=48 > diverge_idx.
    # Conservation must hold with eviction=0 and mutation_loss = expected_prefix - hit.
    p2_mut_early = list(p1) + list(o1) + list(range(200, 216))
    p2_mut_early[20] = 888888
    b_above = tracker.classify_prefill(
        p2_mut_early, num_cached_tokens=48, session_id="s-off", turn_id=2
    )
    assert b_above.cache_hit == 48
    assert b_above.affinity_honored_eviction == 0
    assert b_above.prefix_mutation_loss == 32
    assert b_above.new_input == 16
    assert b_above.mutation_offset_token_idx == 16
    assert b_above.total_tokens == len(p2_mut_early)
    # Completing after num_cached_tokens > diverge_idx must still store exact digests.
    o2 = list(range(300, 316))
    tracker.record_turn_completion("s-off", p2_mut_early, o2, turn_id=2)
    state_after = tracker._sessions.peek("s-off")
    assert state_after is not None
    expected_digests, _ = compute_chained_block_hashes(
        p2_mut_early + o2, 16, tracker._hash_key
    )
    assert state_after.block_hashes == expected_digests


def test_consecutive_dropped_turns_preserve_earlier_drop_for_intermediate_turn() -> (
    None
):
    """Two consecutive drops (turns 2 and 3) before turn 3 prefill must degrade
    both turn 3 and turn 4 without misattributing turn 3 as a revisit hop."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"c" * 32)
    p1 = list(range(32))
    o1 = list(range(32, 48))
    tracker.record_turn_completion("s-consec", p1, o1, turn_id=1)

    tracker.mark_turn_dropped("s-consec", turn_id=2)
    tracker.mark_turn_dropped("s-consec", turn_id=3)

    # Turn 3 consumes drop=2, keeps drop=3, and avoids false revisit_hop.
    p3 = p1 + o1 + list(range(100, 148))
    b3 = tracker.classify_prefill(
        p3, num_cached_tokens=16, session_id="s-consec", turn_id=3
    )
    assert b3.attribution_degraded is True
    assert b3.routing_loss == 0
    assert b3.affinity_honored_eviction == 16
    assert b3.new_input == len(p3) - 32
    assert b3.total_tokens == len(p3)

    # Turn 4 consumes drop=3 and also avoids false revisit_hop.
    p4 = p3 + list(range(200, 232))
    b4 = tracker.classify_prefill(
        p4, num_cached_tokens=16, session_id="s-consec", turn_id=4
    )
    assert b4.attribution_degraded is True
    assert b4.routing_loss == 0
    assert b4.affinity_honored_eviction == 16
    assert b4.total_tokens == len(p4)

    # Turn 4 completes -> Turn 5 is clean.
    o4 = list(range(300, 316))
    tracker.record_turn_completion("s-consec", p4, o4, turn_id=4)
    p5 = p4 + o4 + list(range(400, 416))
    b5 = tracker.classify_prefill(
        p5, num_cached_tokens=len(p4) + 16, session_id="s-consec", turn_id=5
    )
    assert b5.attribution_degraded is False
    assert b5.new_input == 16


def test_max_sessions_eviction_cleans_total_blocks_and_auxiliary_state() -> None:
    """Evicting the oldest session on max_sessions cleans _total_blocks and maps."""
    tracker = SessionTurnTracker(
        block_size=16, max_sessions=2, max_total_blocks=1000, hash_key=b"e" * 32
    )
    p_a = list(range(48))  # 3 blocks
    p_b = list(range(100, 164))  # 4 blocks
    p_c = list(range(200, 232))  # 2 blocks

    tracker.record_turn_completion("s-a", p_a, (), turn_id=1)
    # Populate both auxiliary maps for "s-a".
    tracker.classify_prefill(
        p_a + list(range(500, 516)), num_cached_tokens=48, session_id="s-a", turn_id=2
    )
    assert tracker._verified_prefix.peek("s-a") is not None
    tracker.mark_turn_dropped("s-a", turn_id=2)
    tracker.classify_prefill(
        p_a + list(range(500, 516)), num_cached_tokens=48, session_id="s-a", turn_id=2
    )
    assert tracker._verified_prefix.peek("s-a") is not None
    assert tracker._dropped_turn_ids.peek("s-a") is not None

    tracker.record_turn_completion("s-b", p_b, (), turn_id=1)
    assert tracker._total_blocks == 7

    # Inserting "s-c" evicts oldest "s-a" (3 blocks); surviving blocks = 4 + 2 = 6.
    tracker.record_turn_completion("s-c", p_c, (), turn_id=1)
    assert tracker._sessions.peek("s-a") is None
    assert tracker._verified_prefix.peek("s-a") is None
    assert tracker._dropped_turn_ids.peek("s-a") is None
    assert tracker._total_blocks == 6


def test_discard_inflight_clears_verified_prefix_stash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """discard_inflight() removes the stashed prefix so later completion rehashes."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"i" * 32)
    p1 = list(range(48))
    o1 = list(range(48, 64))
    tracker.record_turn_completion("s-abort", p1, o1, turn_id=1)

    p2 = p1 + o1 + list(range(100, 116))
    tracker.classify_prefill(p2, num_cached_tokens=64, session_id="s-abort", turn_id=2)
    assert tracker._verified_prefix.peek("s-abort") is not None

    tracker.discard_inflight("s-abort")
    assert tracker._verified_prefix.peek("s-abort") is None

    hash_calls = 0
    orig_hash_block = tb_mod._hash_block

    def _counting_hash_block(*args, **kwargs):
        nonlocal hash_calls
        hash_calls += 1
        return orig_hash_block(*args, **kwargs)

    monkeypatch.setattr(tb_mod, "_hash_block", _counting_hash_block)
    tracker.record_turn_completion("s-abort", p2, (), turn_id=2)
    # All 5 blocks of p2 must be hashed because the stash was discarded.
    assert hash_calls == 5


@pytest.mark.parametrize(
    ("prompt_len", "output_len", "hit", "exp_evict", "exp_new"),
    [
        # 2016 + 32 = 2048 -> 2047 computed KV slots -> 7*256=1792 sealed blocks.
        # Full sealed hit (1792) has 0 eviction; 256 unsealed tail + 256 new = 512.
        (2016, 32, 1792, 0, 512),
        # Partial eviction (hit=1024 out of 1792 sealed) -> 768 evicted.
        (2016, 32, 1024, 768, 512),
        # Full eviction (hit=0 out of 1792 sealed) -> 1792 evicted.
        (2016, 32, 0, 1792, 512),
        # 2017 + 32 = 2049 -> 2048 computed KV slots -> 8*256=2048 sealed blocks.
        (2017, 32, 2048, 0, 257),
        (2017, 32, 0, 2048, 257),
        # Unaligned tail: 2304 + 32 = 2336 -> 2335 computed -> 9*256=2304 sealed.
        (2304, 32, 2304, 0, 288),
        # Zero output tokens: all full blocks in prompt_len=2048 are sealed.
        (2048, 0, 2048, 0, 256),
        (2048, 0, 1536, 512, 256),
        # Short prompt (< 1 block): 0 sealed blocks -> 0 eviction even at hit=0.
        (100, 20, 0, 0, 376),
    ],
)
def test_unsealed_trailing_block_not_counted_as_eviction(
    prompt_len: int,
    output_len: int,
    hit: int,
    exp_evict: int,
    exp_new: int,
) -> None:
    """Unsealed trailing partial blocks must not report false eviction."""
    tracker = SessionTurnTracker(block_size=256, hash_key=b"u" * 32)
    p1 = list(range(prompt_len))
    o1 = list(range(100_000, 100_000 + output_len))
    tracker.record_turn_completion("s-seal", p1, o1, turn_id=1)

    p2 = p1 + o1 + list(range(200_000, 200_256))
    b2 = tracker.classify_prefill(
        p2, num_cached_tokens=hit, session_id="s-seal", turn_id=2
    )
    assert b2.cache_hit == hit
    assert b2.affinity_honored_eviction == exp_evict
    assert b2.new_input == exp_new
    assert b2.prefix_mutation_loss == 0
    assert b2.unreused_reply_loss == 0
    assert b2.routing_loss == 0
    assert b2.total_tokens == len(p2)


def test_short_clean_prompt_clamps_sealed_prefix_to_total() -> None:
    """Block-aligned prompt shorter than sealed_prefix clamps eviction to total."""
    tracker = SessionTurnTracker(block_size=256, hash_key=b"c" * 32)
    p1 = list(range(2016))
    o1 = list(range(100_000, 100_032))  # sealed_prefix = 1792
    tracker.record_turn_completion("s-short", p1, o1, turn_id=1)

    # New prompt is an unchanged 1024-token prefix (< 1792 sealed), hit=512.
    p2 = p1[:1024]
    b2 = tracker.classify_prefill(
        p2, num_cached_tokens=512, session_id="s-short", turn_id=2
    )
    assert b2.cache_hit == 512
    assert b2.affinity_honored_eviction == 512
    assert b2.new_input == 0
    assert b2.prefix_mutation_loss == 0
    assert b2.unreused_reply_loss == 0
    assert b2.total_tokens == 1024


def test_parent_fork_divergence_is_new_input_while_own_prior_edit_is_mutation() -> None:
    """Parent-fork divergence is new_input; own-prior edits still count as mutation."""
    tracker = SessionTurnTracker(block_size=16, hash_key=b"p" * 32)
    p_parent = list(range(64))  # 4 blocks
    o_parent = list(range(64, 96))  # 2 blocks (total 96)
    tracker.record_turn_completion("parent", p_parent, o_parent, turn_id=1)

    # 1) Child forks before the parent's end (shares first 2 blocks = 32 tokens,
    #    then adds 48 child-specific tokens; total = 80 < parent total 96).
    #    With hit=16, block 1 (16 tokens) is eviction and the 48 diverged tokens
    #    are new_input (NOT prefix_mutation_loss or unreused_reply_loss).
    p_child_t1 = p_parent[:32] + list(range(500, 548))
    b_fork = tracker.classify_prefill(
        p_child_t1,
        num_cached_tokens=16,
        session_id="child",
        parent_session_id="parent",
        turn_id=1,
    )
    assert b_fork.cache_hit == 16
    assert b_fork.affinity_honored_eviction == 16
    assert b_fork.new_input == 48
    assert b_fork.prefix_mutation_loss == 0
    assert b_fork.unreused_reply_loss == 0
    assert b_fork.mutation_offset_token_idx is None
    assert b_fork.parent_session_id == "parent"
    assert b_fork.total_tokens == len(p_child_t1)

    # Child forks with a different cache_key -> all uncached tokens are new_input.
    b_fork_salt = tracker.classify_prefill(
        p_child_t1,
        num_cached_tokens=0,
        session_id="child",
        parent_session_id="parent",
        turn_id=1,
        cache_key="lora-b",
    )
    assert b_fork_salt.cache_hit == 0
    assert b_fork_salt.affinity_honored_eviction == 0
    assert b_fork_salt.new_input == len(p_child_t1)
    assert b_fork_salt.prefix_mutation_loss == 0
    assert b_fork_salt.mutation_offset_token_idx is None

    # 2) Once the child completes turn 1, subsequent turns resolve against the
    #    child's OWN prior (used_parent is None) even when parent_session_id is
    #    still sent in headers. Editing or compacting its own history must still
    #    surface as prefix_mutation_loss.
    o_child_t1 = list(range(600, 616))  # total child prior = 96
    tracker.record_turn_completion("child", p_child_t1, o_child_t1, turn_id=1)

    # 2a) Child mutates token 16 of its own prior prompt while keeping parent header.
    p_child_t2_edit = list(p_child_t1) + list(o_child_t1) + list(range(700, 716))
    p_child_t2_edit[16] = 999999
    b_own_edit = tracker.classify_prefill(
        p_child_t2_edit,
        num_cached_tokens=16,
        session_id="child",
        parent_session_id="parent",
        turn_id=2,
    )
    assert b_own_edit.cache_hit == 16
    assert b_own_edit.affinity_honored_eviction == 0
    assert b_own_edit.prefix_mutation_loss == 80
    assert b_own_edit.new_input == 16
    assert b_own_edit.mutation_offset_token_idx == 16
    assert b_own_edit.parent_session_id == "parent"
    assert b_own_edit.total_tokens == len(p_child_t2_edit)

    # 2b) Child compacts its own history (shorter than prior total) while keeping
    #     parent header -> still counted as prefix_mutation_loss, not parent fork.
    p_child_t2_compact = p_child_t1[:16] + list(range(800, 848))  # len 64 < 96
    b_own_compact = tracker.classify_prefill(
        p_child_t2_compact,
        num_cached_tokens=16,
        session_id="child",
        parent_session_id="parent",
        turn_id=2,
    )
    assert b_own_compact.cache_hit == 16
    assert b_own_compact.prefix_mutation_loss == 48
    assert b_own_compact.new_input == 0
    assert b_own_compact.mutation_offset_token_idx == 16
    assert b_own_compact.parent_session_id == "parent"
    assert b_own_compact.total_tokens == len(p_child_t2_compact)
