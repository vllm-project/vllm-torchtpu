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
"""Hash-unit prefix hits with a group block D times the hash block and vLLM
DCP size 1 (`core/internal_dcp_fine_prefix.py`): the main-KV group's block is
D*B tokens and the Mamba "align" group's is B. These tests resolve the hit
alignment the way the engine core does and drive the scheduler-side KV cache
manager the way the scheduler does.
"""

from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu import _patch_vllm_mamba_split_scheduler_block_size
from vllm_torchtpu.core import internal_dcp_fine_prefix
from vllm_torchtpu.core.internal_dcp_fine_prefix import (
    patch_internal_dcp_fine_prefix_hits,
)

B = 16


@pytest.fixture
def patched(monkeypatch):
    """Install the patch on fresh copies of the patched vLLM attributes."""
    from vllm.v1.engine import core as engine_core

    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(KVCacheManager, "free", KVCacheManager.free)
    monkeypatch.setattr(
        kv_cache_utils,
        "resolve_cache_hit_alignment_tokens",
        kv_cache_utils.resolve_cache_hit_alignment_tokens,
    )
    monkeypatch.setattr(
        engine_core,
        "resolve_cache_hit_alignment_tokens",
        engine_core.resolve_cache_hit_alignment_tokens,
    )
    monkeypatch.setattr(internal_dcp_fine_prefix, "_installed", False)
    patch_internal_dcp_fine_prefix_hits()


def _flags(monkeypatch, *, fine: bool, seq_tail: bool = False) -> None:
    turn_on(
        monkeypatch,
        internal_dcp_fine_prefix=fine,
        internal_dcp_fine_prefix_seq_tail=seq_tail,
    )


def _vllm_config(kv_transfer_config=None, pcp: int = 1, dcp: int = 1):
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp
        ),
        kv_transfer_config=kv_transfer_config,
    )


def _manager(
    dcp: int,
    lookahead: int = 0,
    layout: str = "internal_dcp",
    retention_interval: int | None = 0,
    vllm_config=None,
    vllm_dcp: int = 1,
) -> KVCacheManager:
    """Mamba state group at B, main-KV group at dcp*B (same page), and with
    ``lookahead`` > 0 an MTP-draft main-KV group at B. ``retention_interval``
    is the Mamba checkpoint retention (0, vLLM's default: only reachable
    boundaries; None: every block, so decode leaves a checkpoint at each
    boundary it crosses). ``vllm_dcp`` > 1 is vLLM's own DCP: the main-KV spec
    keeps B per rank and vLLM scales it to dcp*B. The hit alignment is resolved
    as the engine core does."""
    init_none_hash(sha256)
    if vllm_dcp > 1:
        assert dcp == vllm_dcp and vllm_config is None
        vllm_config = _vllm_config(dcp=vllm_dcp)
    attention_spec = AttentionSpec(
        block_size=dcp * B // vllm_dcp,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        dcp_sharded=vllm_dcp > 1,
    )
    attention = FullAttentionManager.layer_config(attention_spec)
    state = MambaManager.layer_config(
        MambaSpec(
            block_size=B,
            shapes=((1, 64),),
            dtypes=(torch.float32,),
            page_size_padded=attention_spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    groups = [
        KVCacheGroup.from_layers({"state": state}),
        KVCacheGroup.from_layers({"attention": attention}),
    ]
    if layout == "no_align_group":
        # A B-token full-attention group in place of the Mamba align group.
        groups[0] = KVCacheGroup.from_layers(
            {
                "local": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=B,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float32,
                        page_size_padded=attention_spec.page_size_bytes,
                        dcp_sharded=False,
                    )
                )
            }
        )
    elif layout == "sliding_window":
        # Prefix-cacheable, no fine-grained lookup, block != B.
        groups.append(
            KVCacheGroup.from_layers(
                {
                    "window": SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=dcp * B,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float32,
                            dcp_sharded=False,
                        ),
                        sliding_window=4 * dcp * B,
                    )
                }
            )
        )
    if lookahead > 0:
        draft = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=B,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.float32,
                page_size_padded=attention_spec.page_size_bytes,
                dcp_sharded=False,
            )
        )
        groups.append(KVCacheGroup.from_layers({"draft": draft}))
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )
    config.hash_block_size = B
    config.cache_hit_alignment_tokens = (
        kv_cache_utils.resolve_cache_hit_alignment_tokens(
            config, vllm_config or _vllm_config(), dcp * B, B
        )
    )
    return KVCacheManager(
        config,
        max_model_len=1024,
        scheduler_block_size=dcp * B,
        hash_block_size=B,
        enable_caching=True,
        num_hash_lookahead_tokens=lookahead,
        dcp_world_size=vllm_dcp,
    )


def _request(request_id: str, tokens: list[int], lookahead: int = 0) -> Request:
    return Request(
        request_id,
        tokens,
        SamplingParams(max_tokens=200),
        None,
        block_hasher=get_request_block_hasher(B, sha256, lookahead),
    )


def _run(
    manager: KVCacheManager, request: Request, decode: int = 1
) -> tuple[int, list]:
    """Admit, prefill in B-token chunks (one Mamba checkpoint per block),
    then decode. Returns the hit and the CoW pairs."""
    manager.new_step_starts()
    blocks, hit = manager.get_computed_blocks(request)[:2]
    prompt = request.num_tokens
    # Mamba align: state is materialized at every block (B) boundary a chunk
    # ends on; stop at each so every boundary has a checkpoint.
    stops = sorted(set(range(B, prompt, B)) | {prompt})
    start, first = hit, True
    copies = []
    for end in stops:
        if end <= start:
            continue
        manager.new_step_starts()
        assert (
            manager.allocate_slots(
                request,
                end - start,
                hit if first else 0,
                blocks if first else None,
            )
            is not None
        )
        pairs, _retained = manager.take_kv_cache_block_copies()
        copies += pairs
        first = False
        request.num_computed_tokens = start = end
    for i in range(decode):
        request.append_output_token_ids(10_000 + i)
        manager.new_step_starts()
        assert manager.allocate_slots(request, 1) is not None
        request.num_computed_tokens += 1
    return hit, copies


def _shared_then_diverge(shared: int, total: int) -> list[int]:
    return list(range(shared)) + [50_000 + i for i in range(total - shared)]


@pytest.mark.parametrize("dcp", [2, 4])
def test_flag_off_rounds_hits_to_dcp_block(patched, monkeypatch, dcp):
    _flags(monkeypatch, fine=False)
    manager = _manager(dcp)
    assert manager.coordinator.kv_cache_config.cache_hit_alignment_tokens == dcp * B
    assert not manager.coordinator.enable_partial_hash_hits
    prompt_a = list(range(dcp * B + 3 * B + 8))
    _run(manager, _request("a", prompt_a))
    hit, copies = _run(
        manager, _request("b", prompt_a[: dcp * B + 3 * B + 2] + [9] * 20)
    )
    # Five shared hash units; the hit rounds down to a D*B multiple (4B at
    # both D=2 and D=4), never the odd 5B the flag would allow.
    assert hit == (5 * B) // (dcp * B) * (dcp * B)
    assert copies == []


@pytest.mark.parametrize("dcp", [2, 4])
def test_prompt_tail_hit_inside_dcp_block_with_cow(patched, monkeypatch, dcp):
    _flags(monkeypatch, fine=True)
    manager = _manager(dcp)
    # One alignment for the scheduler's managers and the workers' config.
    assert manager.coordinator.kv_cache_config.cache_hit_alignment_tokens == B
    assert manager.coordinator.enable_partial_hash_hits
    assert {
        m.cache_hit_alignment_tokens for m in manager.coordinator.single_type_managers
    } == {B}
    # A's prompt ends inside its second D*B block; its last hash boundary,
    # (D + D - 1) * B, is the prompt-tail partial entry (an odd B multiple).
    boundary = (2 * dcp - 1) * B
    prompt_a = list(range(boundary + 8))
    _run(manager, _request("a", prompt_a))
    attention_a = manager.coordinator.single_type_managers[1].req_to_blocks["a"]
    # B shares A past that boundary, then diverges.
    hit, copies = _run(
        manager, _request("b", _shared_then_diverge(boundary + 4, boundary + 40))
    )
    assert hit == boundary
    assert hit % (dcp * B) != 0
    # Exactly one CoW: A's partially hit main-KV block into a private block.
    assert len(copies) == 1
    assert copies[0].src_block_id == attention_a[1].block_id
    attention_b = manager.coordinator.single_type_managers[1].req_to_blocks["b"]
    assert copies[0].dst_block_id == attention_b[1].block_id
    assert attention_b[0].block_id == attention_a[0].block_id
    assert attention_b[1].block_id != attention_a[1].block_id


@pytest.mark.parametrize("fine", [True, False])
def test_shared_prefix_hit_with_the_mtp_draft_group(patched, monkeypatch, fine):
    # The MTP draft main-KV group is at B and uses 1-token hash lookahead, so
    # a shared prefix past the prompt-tail boundary hits that boundary with the
    # feature and rounds down to a D*B block without it.
    dcp = 4
    _flags(monkeypatch, fine=fine)
    manager = _manager(dcp, lookahead=1)
    coordinator = manager.coordinator
    assert coordinator.enable_partial_hash_hits == fine
    boundary = (2 * dcp - 1) * B
    _run(manager, _request("a", list(range(boundary + 8)), lookahead=1))
    attention_a = coordinator.single_type_managers[1].req_to_blocks["a"]
    hit, copies = _run(
        manager,
        _request("b", _shared_then_diverge(boundary + 4, boundary + 40), lookahead=1),
    )
    if not fine:
        assert hit == dcp * B
        assert copies == []
        return
    assert hit == boundary
    assert hit % (dcp * B) != 0
    # One CoW: A's partially hit main-KV block into B's private block.
    attention_b = coordinator.single_type_managers[1].req_to_blocks["b"]
    assert [(c.src_block_id, c.dst_block_id) for c in copies] == [
        (attention_a[1].block_id, attention_b[1].block_id)
    ]


def _seq_tail_turn(manager, prompt_len: int, computed: int):
    """Turn A: prompt, decode to `computed` tokens, free. Returns A."""
    a = _request("a", list(range(prompt_len)))
    _run(manager, a, decode=computed - prompt_len)
    assert a.num_computed_tokens == computed
    manager.free(a)
    # Hashes from this step stay hidden until the next one when the platform's
    # same-step prefix-hit patch is installed (as in serving).
    manager.new_step_starts()
    return a


@pytest.mark.parametrize("seq_tail", [True, False])
def test_sequence_tail_entry_after_free(patched, monkeypatch, seq_tail):
    # A: prompt 2B+8, then decode to 3B+5 computed tokens. The next turn
    # shares A's whole sequence; only the sequence-tail entry (at 3B, inside
    # A's second 2B block) lets it hit past 2B.
    dcp = 2
    _flags(monkeypatch, fine=True, seq_tail=seq_tail)
    # Dense Mamba retention keeps the checkpoint decode leaves at 3B.
    manager = _manager(dcp, retention_interval=None)
    a = _seq_tail_turn(manager, 2 * B + 8, 3 * B + 5)
    # The main-KV entry at 3B exists only with the sequence-tail registration.
    entry = manager.block_pool.get_cached_block(a.block_hashes[2], [1])
    assert (entry is not None) == seq_tail
    shared = a.all_token_ids[: 3 * B + 5]
    hit, copies = _run(manager, _request("b", list(shared) + [7] * 30))
    # Decode crossed 3B, so the Mamba checkpoint there is cached either way;
    # only the main-KV sequence-tail entry decides whether the hit passes 2B.
    assert manager.block_pool.get_cached_block(a.block_hashes[2], [0]) is not None
    if seq_tail:
        assert hit == 3 * B
        assert len(copies) == 1
    else:
        assert hit == 2 * B


@pytest.mark.parametrize("seq_tail", [True, False])
def test_sequence_tail_needs_mamba_retention(patched, monkeypatch, seq_tail):
    # Under sparse retention (retention_interval=0), vLLM v0.35's MambaManager
    # retains the latest decode-crossed boundary on free (7B here), while
    # intermediate decode boundaries (5B, 6B) still have no Mamba checkpoint.
    # A next turn sharing 5B+5 tokens therefore hits only 4B in both arms; one
    # sharing 7B+5 hits 7B only with sequence-tail registration.
    _flags(monkeypatch, fine=True, seq_tail=seq_tail)
    manager = _manager(4, retention_interval=0)
    a = _seq_tail_turn(manager, 4 * B + 8, 7 * B + 5)
    assert manager.block_pool.get_cached_block(a.block_hashes[4], [0]) is None
    assert manager.block_pool.get_cached_block(a.block_hashes[6], [0]) is not None
    hit_mid, _ = _run(
        manager, _request("b", list(a.all_token_ids[: 5 * B + 5]) + [7] * 30)
    )
    assert hit_mid == 4 * B
    hit_tip, copies = _run(
        manager, _request("c", list(a.all_token_ids[: 7 * B + 5]) + [8] * 30)
    )
    if seq_tail:
        assert hit_tip == 7 * B
        assert len(copies) == 1
    else:
        assert hit_tip == 4 * B


def test_sequence_tail_keeps_every_boundary_at_dcp_4(patched, monkeypatch):
    # D=4: A's prompt (5B+8) leaves the prompt-tail entry at 5B inside its
    # second 4B block; decode reaches 7B+5. Every boundary inside that block
    # (5B, 6B, 7B) must stay reachable after free.
    _flags(monkeypatch, fine=True, seq_tail=True)
    manager = _manager(4, retention_interval=None)
    a = _seq_tail_turn(manager, 5 * B + 8, 7 * B + 5)
    for units in (5, 6, 7):
        entry = manager.block_pool.get_cached_block(a.block_hashes[units - 1], [1])
        assert entry is not None, units
    shared = list(a.all_token_ids[: 6 * B + 3])
    hit, copies = _run(manager, _request("b", shared + [7] * 30))
    assert hit == 6 * B
    assert len(copies) == 1


def test_sequence_tail_needs_the_fine_prefix_coordinator(patched, monkeypatch):
    # seq_tail alone registers nothing: the coordinator did not get partial
    # hits from this patch.
    _flags(monkeypatch, fine=False, seq_tail=True)
    manager = _manager(2, retention_interval=None)
    a = _seq_tail_turn(manager, 2 * B + 8, 3 * B + 5)
    assert manager.block_pool.get_cached_block(a.block_hashes[2], [1]) is None


def test_sequence_tail_skips_upstream_partial_hits(patched, monkeypatch):
    # vLLM's own DCP (size 2) turns partial hash hits on without this patch;
    # free() registers sequence-tail entries only for coordinators the patch
    # enabled (`_enabled_coordinators`), not for every partial-hit coordinator.
    _flags(monkeypatch, fine=True, seq_tail=True)
    manager = _manager(2, retention_interval=None, vllm_dcp=2)
    coordinator = manager.coordinator
    assert coordinator.enable_partial_hash_hits
    assert coordinator not in internal_dcp_fine_prefix._enabled_coordinators
    assert coordinator.single_type_managers[1].block_size == 2 * B
    a = _seq_tail_turn(manager, 2 * B + 8, 3 * B + 5)
    assert manager.block_pool.get_cached_block(a.block_hashes[2], [1]) is None


@pytest.mark.parametrize(("decode", "expect_seventh"), [(0, False), (1, True)])
def test_sequence_tail_with_lookahead_skips_uncomputed_boundary(
    patched, monkeypatch, decode, expect_seventh
):
    # With 1-token hash lookahead (MTP), block_hashes[6] depends on token 7B:
    # - decode=0 (7B computed + 1 uncomputed sampled token): 7B is uncomputed,
    #   so sequence-tail registration must subtract lookahead=1 and stop at 6B.
    # - decode=1 (7B + 1 computed): token 7B is computed, so subtracting
    #   lookahead=1 still registers 7B (block_hashes[6]).
    _flags(monkeypatch, fine=True, seq_tail=True)
    manager = _manager(4, lookahead=1, retention_interval=None)
    a = _request("a", list(range(7 * B)), lookahead=1)
    _run(manager, a, decode=decode)
    assert a.num_computed_tokens == 7 * B + decode
    if decode == 0:
        a.append_output_token_ids(10_000)
    assert len(a.block_hashes) == 7
    manager.free(a)
    manager.new_step_starts()
    assert manager.block_pool.get_cached_block(a.block_hashes[5], [1]) is not None
    cached_seventh = manager.block_pool.get_cached_block(a.block_hashes[6], [1])
    assert (cached_seventh is not None) is expect_seventh


@pytest.mark.parametrize("allow", [True, False])
def test_allow_partial_hash_hits_false_keeps_hits_off(patched, monkeypatch, allow):
    # A caller that passes allow_partial_hash_hits=False (vLLM's simple KV
    # offload with lazy offload) keeps partial hits off with the feature on and
    # the resolved alignment at the hash block.
    _flags(monkeypatch, fine=True)
    config = _manager(2).coordinator.kv_cache_config
    assert config.cache_hit_alignment_tokens == B
    coordinator = kv_cache_coordinator.get_kv_cache_coordinator(
        kv_cache_config=config,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=2 * B,
        hash_block_size=B,
        num_hash_lookahead_tokens=0,
        allow_partial_hash_hits=allow,
    )
    assert isinstance(coordinator, kv_cache_coordinator.HybridKVCacheCoordinator)
    assert coordinator.enable_partial_hash_hits == allow
    assert (coordinator in internal_dcp_fine_prefix._enabled_coordinators) == allow


def test_engine_core_calls_the_patched_resolver(patched):
    # EngineCore imports resolve_cache_hit_alignment_tokens by name, so the
    # patch must rebind it there too.
    from vllm.v1.engine import core as engine_core

    resolver = kv_cache_utils.resolve_cache_hit_alignment_tokens
    assert resolver.__wrapped__ is not None
    assert engine_core.resolve_cache_hit_alignment_tokens is resolver


def test_patch_is_idempotent(patched):
    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    init = cls.__init__
    patch_internal_dcp_fine_prefix_hits()
    assert cls.__init__ is init


@pytest.mark.parametrize(
    "vllm_config",
    [
        _vllm_config(
            kv_transfer_config=SimpleNamespace(
                kv_connector="TPURaidenOffloadingConnector"
            )
        ),
        _vllm_config(pcp=2),
    ],
    ids=["kv_connector", "pcp"],
)
def test_vllm_config_turns_fine_hits_off(patched, monkeypatch, vllm_config):
    # A KV connector or PCP in the vllm_config the engine core passes keeps
    # the hits at D*B, for the scheduler and the workers.
    _flags(monkeypatch, fine=True)
    manager = _manager(2, vllm_config=vllm_config)
    assert manager.coordinator.kv_cache_config.cache_hit_alignment_tokens == 2 * B
    assert not manager.coordinator.enable_partial_hash_hits


@pytest.mark.parametrize("layout", ["no_align_group", "sliding_window"])
def test_unsupported_layouts_keep_hits_block_aligned(patched, monkeypatch, layout):
    """Partial hits stay off where a partially hit block cannot be copied on
    write: no Mamba align group at B, or a prefix-cacheable manager without
    fine-grained lookup at a block other than B."""
    dcp = 2
    _flags(monkeypatch, fine=True)
    manager = _manager(dcp, layout=layout)
    assert not manager.coordinator.enable_partial_hash_hits
    prompt_a = list(range(dcp * B + 3 * B + 8))
    _run(manager, _request("a", prompt_a))
    hit, copies = _run(
        manager, _request("b", prompt_a[: dcp * B + 3 * B + 2] + [9] * 20)
    )
    assert hit % (dcp * B) == 0
    assert copies == []


@pytest.mark.parametrize("fine", [True, False])
def test_scheduler_split_after_a_mid_block_hit(patched, monkeypatch, fine):
    # A hit at 3B (an odd multiple of B, D=2) resumes mid D*B block. With the
    # feature the split keeps the Mamba block; without it the chunk ends at the
    # next D*B boundary (4B), one more prefill step for B tokens.
    monkeypatch.setattr(
        Scheduler, "_mamba_block_aligned_split", Scheduler._mamba_block_aligned_split
    )
    _patch_vllm_mamba_split_scheduler_block_size()
    _flags(monkeypatch, fine=fine)
    dcp = 2
    manager = _manager(dcp)
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=B),
        block_size=dcp * B,
        hash_block_size=B,
        kv_cache_manager=manager,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=1024,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=manager.coordinator.enable_partial_hash_hits,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_shared_prefix_checkpoint=False,
    )
    prompt = 10 * B + 5
    request = SimpleNamespace(
        num_computed_tokens=0,
        num_prompt_tokens=prompt,
        num_tokens=prompt,
        shared_prefix_boundary=0,
    )
    chunk = Scheduler._mamba_block_aligned_split(
        scheduler, request, prompt - 3 * B, 3 * B
    )
    # With the feature: one chunk to the last Mamba boundary of the prompt (10B).
    assert chunk == (7 * B if fine else B)
    assert scheduler.cache_config.block_size == B
