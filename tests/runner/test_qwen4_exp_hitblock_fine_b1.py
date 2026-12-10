# SPDX-License-Identifier: Apache-2.0
"""Prefix hits finer than the 3,200-token page on the served prefill (b1 form, CPU).

The served prefill hashes in 3,200-token blocks (one GDN state fills a page of
3,200 main-KV rows) and resumes only at block boundaries, so a multi-turn
request recomputes ``P mod 3200`` tokens of the previous prompt. vLLM's
``--prefix-match-unit U`` hashes every ``U`` tokens: the prompt's tail is
cached as a partial block at ``floor(P / U) * U`` (main KV, compressed keys
and every GDN / PLE state group), and a later request that shares it resumes
there, copy-on-writing the shared tail blocks.

Pinned here, on the served PP8 group structure (gcd rule: GDN x3, PLE, main
KV, compressed keys, raw ring) with the TPU Mamba retention patch applied, at
U = 640 (a divisor of 3,200 that keeps 128-row kernel pages):

- a turn-2 request resumes at the turn-1 prompt's last 640-token boundary,
  with a copy-on-write pair for the shared tail block of every token and
  state group, where U = 3,200 resumes at the last block boundary;
- planted control: a request that shares the prompt except one token inside
  the last unit before that boundary resumes at the block boundary, not on
  the tail it does not share;
- the victim host-tier policy counts a partial block and does not store it
  (the tier keys whole chunks).
"""

import os
from dataclasses import replace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("Q38_FORM", "").strip() != "b1",
    reason="needs Q38_FORM=b1",
)

BLOCK = 3200
UNIT = 640


@pytest.fixture(autouse=True)
def pooled(monkeypatch):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.delenv("QWEN4_EXP_PACK_COMPRESSED_K", raising=False)
    monkeypatch.delenv("QWEN4_EXP_PACK_MAIN_KV", raising=False)
    monkeypatch.delenv("QWEN4_EXP_MERGE_COMPRESSED_K", raising=False)
    monkeypatch.delenv("QWEN4_EXP_PP_LOGICAL_BLOCKS_FACTOR", raising=False)
    monkeypatch.setenv("VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT", "1")


def _manager(monkeypatch, unit):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from tests.runner.test_qwen4_exp_host_tier import pp8_pool
    from vllm_torchtpu.core.mamba_checkpoint_retention import (
        patch_mamba_checkpoint_retention,
    )

    patch_mamba_checkpoint_retention()
    _, layout, _, kvc = pp8_pool(monkeypatch, num_blocks=200)
    assert layout.block_size == BLOCK
    # The served engine's default (vLLM 0.31): keep the replay boundary only.
    kvc = replace(kvc, prefix_cache_retention_interval=0)
    manager = KVCacheManager(
        kvc,
        max_model_len=65536,
        scheduler_block_size=BLOCK,
        hash_block_size=unit,
        enable_caching=True,
    )
    return manager, kvc


def _request(req_id, tokens, unit):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=1)
    return Request(
        req_id, prompt_token_ids=tokens, sampling_params=params, pooling_params=None,
        block_hasher=get_request_block_hasher(unit, sha256),
    )


def _prefill(manager, request, chunks):
    """Allocate and 'compute' the prompt in the given chunk ends, as the
    scheduler's Mamba split cuts them, then free the request."""
    blocks, hit, _ = manager.get_computed_blocks(request)
    assert hit == 0
    start = 0
    for end in chunks:
        assert manager.allocate_slots(request, end - start, 0 if start else hit, blocks) is not None
        blocks = None
        request.num_computed_tokens = end
        manager.take_kv_cache_block_copies()
        manager.new_step_starts()
        start = end
    manager.free(request)
    manager.new_step_starts()


def _turn_one(monkeypatch, unit):
    manager, kvc = _manager(monkeypatch, unit)
    prompt = 3 * BLOCK + 1300
    tail = prompt // unit * unit
    first = _request("r1", [(i * 7 + 3) % 30000 for i in range(prompt)], unit)
    # Block boundaries, then the prompt's last hash boundary (the partial-tail
    # stop the scheduler adds under a finer unit), then the prompt end.
    chunks = [3 * BLOCK] + ([tail] if tail % BLOCK else []) + [prompt]
    _prefill(manager, first, chunks)
    return manager, kvc, first, tail


def test_turn_two_resumes_at_the_prompts_last_unit_and_copies_every_shared_tail(
    monkeypatch,
):
    from vllm.v1.kv_cache_interface import CircularBufferSpec

    manager, kvc, first, tail = _turn_one(monkeypatch, UNIT)
    assert tail == 3 * BLOCK + 1280
    second = _request("r2", first.prompt_token_ids + list(range(500, 2500)), UNIT)
    blocks, hit, _ = manager.get_computed_blocks(second)
    assert hit == tail
    cacheable = [
        gid for gid, g in enumerate(kvc.kv_cache_groups)
        if not isinstance(g.kv_cache_spec, CircularBufferSpec)
        and g.kv_cache_spec.prefix_cacheable
    ]
    assert len(cacheable) == 6  # GDN x3, PLE, main KV, compressed keys
    shared = {gid: blocks.blocks[gid][-1].block_id for gid in cacheable}
    assert manager.allocate_slots(second, 2000, hit, blocks) is not None
    copies, _ = manager.take_kv_cache_block_copies()
    sources = {c.src_block_id for c in copies}
    # Every token and state group copies its shared tail block into a private
    # one before the request writes past the hit.
    assert set(shared.values()) <= sources
    table = manager.get_blocks("r2").get_block_ids()
    for gid, src in shared.items():
        dst = next(c.dst_block_id for c in copies if c.src_block_id == src)
        assert table[gid][tail // BLOCK] == dst != src


def test_a_block_unit_resumes_at_the_block_boundary(monkeypatch):
    manager, _, first, tail = _turn_one(monkeypatch, BLOCK)
    assert tail == 3 * BLOCK
    second = _request("r2", first.prompt_token_ids + list(range(500, 2500)), BLOCK)
    _, hit, _ = manager.get_computed_blocks(second)
    assert hit == 3 * BLOCK


def test_a_request_that_diverges_inside_the_last_unit_does_not_take_the_tail(
    monkeypatch,
):
    """Planted control: one token changed at tail - 10 (inside the unit that
    ends at the cached tail). Resuming on the tail would reuse KV and state of
    tokens this request does not have."""
    manager, _, first, tail = _turn_one(monkeypatch, UNIT)
    tokens = list(first.prompt_token_ids)
    tokens[tail - 10] = (tokens[tail - 10] + 1) % 30000
    other = _request("r3", tokens + list(range(500, 2500)), UNIT)
    _, hit, _ = manager.get_computed_blocks(other)
    assert hit == 3 * BLOCK


def test_victims_skip_partial_blocks():
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.offload import victim

    def entry(block_id, n):
        key = make_block_hash_with_group_id(bytes([block_id]) * 32, 4)
        return victim.Victim(block_id, key, freed_step=0, num_tokens=n)

    keep, counts = victim.select_victims(
        [entry(1, 3 * BLOCK), entry(2, 3 * BLOCK + 1280)], 10, 2, {4}, {4: BLOCK}
    )
    assert [b for _, b in keep] == [1]
    assert counts["victim_partial"] == 1
    # Without chunk sizes every primary hash is stored, as before.
    keep, counts = victim.select_victims(
        [entry(1, 3 * BLOCK), entry(2, 3 * BLOCK + 1280)], 10, 2, {4}
    )
    assert [b for _, b in keep] == [1, 2] and "victim_partial" not in counts


def test_merged_keys_refuse_a_finer_hit_unit():
    from types import SimpleNamespace

    from vllm_torchtpu.models.vllm.qwen4_exp.config import check_merged_hit_unit

    merged = SimpleNamespace(merged_compressed=True, block_size=BLOCK)
    with pytest.raises(ValueError, match="refuses --prefix-match-unit=640"):
        check_merged_hit_unit(merged, UNIT)
    check_merged_hit_unit(merged, None)
    check_merged_hit_unit(merged, BLOCK)
    check_merged_hit_unit(SimpleNamespace(merged_compressed=False, block_size=BLOCK), UNIT)
