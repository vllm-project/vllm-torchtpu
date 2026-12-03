# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""A prefix hit at the last block boundary of its writer's prompt adopts the
writer's sliding-window pages and skips the replay; every other hit takes vLLM's
bounded replay."""

import inspect
import json
import random
import time
from types import SimpleNamespace

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
    register_all_kvcache_specs,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import _patch_vllm_same_step_prefix_hits, patch_registry
from vllm_torchtpu.core import prefix_swa_tail as tail

pytestmark = pytest.mark.cpu_test

BLOCK = 256
PAGE = 64
WINDOW = 128
CHUNK = 2044
DRAFTS = 5
PATCHED = {
    KVCacheManager: ("__init__", "get_computed_blocks"),
    SlidingWindowManager: ("cache_blocks", "free"),
    Scheduler: ("_mark_prefix_replay",),
}


@pytest.fixture(autouse=True)
def none_hash(monkeypatch):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    kv_cache_utils.init_none_hash(sha256)


@pytest.fixture
def switch():
    """switch(True) installs the patch, switch(False) restores vLLM as served."""
    # SlidingWindowManager inherits cache_blocks and free: restore by removal.
    originals = {
        (c, n): c.__dict__.get(n) for c, names in PATCHED.items() for n in names
    }

    def restore():
        for (cls, name), value in originals.items():
            if value is None:
                cls.__dict__.get(name) and delattr(cls, name)
            else:
                setattr(cls, name, value)

    def set_patch(on):
        restore()
        if on:
            tail._patch_window_manager(SlidingWindowManager)
            tail._patch_kv_cache_manager(KVCacheManager)
            tail._patch_scheduler(Scheduler)

    yield set_patch
    restore()


def window(head_size, sliding_window=WINDOW):
    return SlidingWindowMLASpec(
        block_size=PAGE,
        num_kv_heads=1,
        head_size=head_size,
        dtype=torch.float32,
        sliding_window=sliding_window,
        bounded_replay=True,
    )


# DeepSeek-V4.1 with dspark as served: compressed caches in full-attention
# groups, the target's sliding-window layers dealt into 2 groups, and the
# drafter's sliding-window group last.
SERVED = [
    FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=64, dtype=torch.float32
    ),
    window(64),
    window(64),
    window(32),
]
REPLAYING = (1, 2, 3)


def served_config(num_blocks=900, specs=SERVED):
    groups = [
        KVCacheGroupSpec([f"layer{i}"], spec, is_eagle_group=(i == len(specs) - 1))
        for i, spec in enumerate(specs)
    ]
    return KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


def make_manager(num_blocks=900, specs=SERVED):
    return KVCacheManager(
        served_config(num_blocks, specs),
        max_model_len=1 << 20,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
        use_eagle=True,
        num_prefill_lookahead=1,
    )


def tokens(seed, count):
    rng = random.Random(seed)
    return [rng.randrange(150_000) for _ in range(count)]


class Served(SimpleNamespace):
    """What one request's admission and run looked like to the cache."""


def make_request(request_id, prompt, array_prompt=False):
    """``array_prompt`` builds the request as the engine serves it with
    VLLM_TPU_ENGINE_ARRAY_PROMPT and VLLM_TPU_BLOCK_HASH_BYTES."""
    params = SamplingParams(max_tokens=16)
    params.update_from_generation_config({}, 2)
    if array_prompt:
        block_hash_bytes = pytest.importorskip("vllm_torchtpu.core.block_hash_bytes")
        packed_prompt_ids = pytest.importorskip("vllm_torchtpu.core.packed_prompt_ids")
        return packed_prompt_ids._array_prompt_request(Request)(
            request_id,
            packed_prompt_ids.PromptIds(packed_prompt_ids.TYPECODE, prompt),
            params,
            None,
            block_hasher=block_hash_bytes.get_request_block_hasher(BLOCK, sha256),
        )
    return Request(
        request_id,
        list(prompt),
        params,
        None,
        block_hasher=kv_cache_utils.get_request_block_hasher(BLOCK, sha256),
    )


def serve(
    manager,
    request_id,
    prompt,
    outputs=(),
    free=True,
    same_step=False,
    array_prompt=False,
):
    """Admit a request as the scheduler does (replaying the hit's last window
    unless the hit adopted it), prefill it in chunks, decode the outputs as
    accepted drafts, and record every sliding-window page it held by position.
    Each allocation is its own scheduler step, and so is the admission unless
    ``same_step``."""
    request = make_request(request_id, prompt, array_prompt)
    if not same_step:
        manager.new_step_starts()
    blocks, hit, _ = manager.get_computed_blocks(request)
    adopted = hit > 0 and getattr(request, tail._HIT, 0) == hit
    lists = [list(group) for group in blocks.blocks]
    replay = 0 if adopted or hit == 0 else min(WINDOW, hit)
    managers = manager.coordinator.single_type_managers
    held = {g: {} for g in REPLAYING}

    def snapshot():
        for g in REPLAYING:
            for index, block in enumerate(managers[g].req_to_blocks[request_id]):
                if not block.is_null:
                    held[g].setdefault(index, block)

    step = min(CHUNK, request.num_tokens - hit)
    assert manager.allocate_slots(request, step, hit, blocks) is not None
    admitted = {g: list(managers[g].req_to_blocks[request_id]) for g in REPLAYING}
    request.num_computed_tokens = hit + step
    snapshot()
    while request.num_computed_tokens < request.num_tokens:
        manager.new_step_starts()
        step = min(CHUNK, request.num_tokens - request.num_computed_tokens)
        assert manager.allocate_slots(request, step) is not None
        request.num_computed_tokens += step
        snapshot()
    for start in range(0, len(outputs), 1 + DRAFTS):
        accepted = list(outputs[start : start + 1 + DRAFTS])
        manager.new_step_starts()
        request.append_output_token_ids(accepted)
        assert manager.allocate_slots(request, len(accepted)) is not None
        request.num_computed_tokens += len(accepted)
        snapshot()
    if free:
        manager.free(request)
    return Served(
        request=request,
        hit=hit,
        adopted=adopted,
        replay=replay,
        lists=lists,
        admitted=admitted,
        held=held,
    )


# The writer's prompt ends 221 tokens past a block. The next turn renders the
# writer's 300 output tokens as other tokens, so its hit ends at the writer's
# last prompt boundary, as in the served workload.
PROMPT = tokens(1, 5 * BLOCK + 221)
OUTPUT = tokens(2, 300)
ALIGNED = len(PROMPT) // BLOCK * BLOCK
NEXT = PROMPT + tokens(3, 700)


def test_extending_turn_adopts_the_writers_window(switch):
    switch(True)
    manager = make_manager()
    writer = serve(manager, "r0", PROMPT, OUTPUT)
    turn = serve(manager, "r1", NEXT)
    assert (turn.hit, turn.adopted, turn.replay) == (ALIGNED, True, 0)
    first = (ALIGNED - WINDOW) // PAGE
    for g in REPLAYING:
        pages = turn.lists[g][first:]
        # The window pages the writer held at those positions, nulls below.
        assert [p.block_id for p in pages] == [
            writer.held[g][first].block_id,
            writer.held[g][first + 1].block_id,
        ]
        assert all(p.is_null for p in turn.lists[g][:first])
        assert turn.admitted[g][first : first + 2] == pages
        # Pages from the hit on are the turn's own new pages.
        own = turn.admitted[g][first + 2 :]
        assert own and not {p.block_id for p in own} & {p.block_id for p in pages}
    # vLLM as served replays the window and adopts nothing.
    switch(False)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    head = serve(manager, "r1", NEXT)
    assert (head.hit, head.adopted, head.replay) == (ALIGNED, False, WINDOW)
    assert all(not head.lists[g] for g in REPLAYING)


def test_engine_prompt_array_adopts_the_same_window(switch):
    """With the prompt kept as the received array and hashed as bytes, the
    turn hits, adopts and skips the replay as with vLLM's list prompt."""
    # Skip until block_hash_bytes and packed_prompt_ids land on this branch.
    block_hash_bytes = pytest.importorskip("vllm_torchtpu.core.block_hash_bytes")
    packed_prompt_ids = pytest.importorskip("vllm_torchtpu.core.packed_prompt_ids")
    switch(True)
    manager = make_manager()
    writer = serve(manager, "r0", PROMPT, OUTPUT, array_prompt=True)
    turn = serve(manager, "r1", NEXT, array_prompt=True)
    assert type(turn.request.prompt_token_ids) is packed_prompt_ids.PromptIds
    # The tail keys derive from these hashes: the array's equal the list's.
    listed = Request(
        "r2",
        list(NEXT),
        SamplingParams(max_tokens=16),
        None,
        block_hasher=block_hash_bytes.get_request_block_hasher(BLOCK, sha256),
    )
    assert turn.request.block_hashes == listed.block_hashes
    assert (turn.hit, turn.adopted, turn.replay) == (ALIGNED, True, 0)
    first = (ALIGNED - WINDOW) // PAGE
    for g in REPLAYING:
        assert [p.block_id for p in turn.lists[g][first:]] == [
            writer.held[g][first].block_id,
            writer.held[g][first + 1].block_id,
        ]


def test_adopted_pages_stay_cached_and_counted(switch):
    """A running reader holds a reference; after it ends, the pages go back to
    the free queue still cached, and the next turn adopts them again."""
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    reader = serve(manager, "r1", NEXT, free=False)
    pages = [reader.lists[g][-1] for g in REPLAYING]
    assert all(p.ref_cnt == 1 for p in pages)
    manager.free(reader.request)
    assert all(p.ref_cnt == 0 and p.block_hash is not None for p in pages)
    again = serve(manager, "r2", PROMPT + tokens(4, 500))
    assert again.adopted and [again.lists[g][-1] for g in REPLAYING] == pages


@pytest.mark.parametrize(
    "new, why",
    [
        # The new prompt extends the hit by less than a window: the CED
        # decoder's window would start below the hit.
        (PROMPT[:ALIGNED] + tokens(3, WINDOW - 1), "short suffix"),
        # The hit ends at an inner boundary of the writer's prompt.
        (PROMPT[: 4 * BLOCK] + tokens(3, 700), "no tail"),
        # The hit ends in the writer's decoded tokens, where no tail is kept.
        (PROMPT + OUTPUT + tokens(3, 700), "no tail"),
    ],
    ids=["short-suffix", "inner-boundary", "decoded-boundary"],
)
def test_other_hits_replay(switch, new, why):
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    turn = serve(manager, "r1", new)
    assert turn.hit > 0
    assert (turn.adopted, turn.replay) == (False, WINDOW)
    assert all(not turn.lists[g] for g in REPLAYING)
    assert tail._state(manager).replayed == {why: 1}


def test_chunk_starting_inside_the_window(switch):
    """The prompt's last boundary lies 4 tokens past the first chunk: the
    second chunk still holds the window pages the first chunk wrote."""
    switch(True)
    manager = make_manager()
    prompt = tokens(5, CHUNK + 4 + 100)
    aligned = len(prompt) // BLOCK * BLOCK
    assert aligned - WINDOW < CHUNK < aligned
    writer = serve(manager, "r0", prompt, OUTPUT)
    turn = serve(manager, "r1", prompt + tokens(6, 400))
    assert (turn.hit, turn.adopted, turn.replay) == (aligned, True, 0)
    first = (aligned - WINDOW) // PAGE
    for g in REPLAYING:
        assert turn.lists[g][first:] == [
            writer.held[g][first],
            writer.held[g][first + 1],
        ]


def test_evicted_page_replays(switch):
    """A tail one of whose pages left the cache in any group is not adopted."""
    switch(True)
    manager = make_manager()
    writer = serve(manager, "r0", PROMPT, OUTPUT)
    page = writer.held[3][(ALIGNED - PAGE) // PAGE]
    pool = manager.coordinator.block_pool
    assert page.block_hash is not None
    pool._maybe_evict_cached_block(page)
    turn = serve(manager, "r1", NEXT)
    assert (turn.hit, turn.adopted, turn.replay) == (ALIGNED, False, WINDOW)


def test_reused_pages_lose_their_tail(switch):
    """Pages evicted and reused by other requests are no longer found."""
    switch(True)
    manager = make_manager(num_blocks=120)
    serve(manager, "r0", PROMPT, OUTPUT)
    for i in range(6):
        serve(manager, f"f{i}", tokens(10 + i, 9 * BLOCK))
    turn = serve(manager, "r1", NEXT)
    assert not turn.adopted


def test_writer_stores_its_prompts_last_boundary_only(switch):
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    state = tail._state(manager)
    # 1280 is the prompt's last boundary; 1024 lies inside it and 1536 and
    # 1792 in the decoded tokens.
    assert state.stored == len(REPLAYING)
    assert all(
        not m._tpu_swa_tail_done for m in manager.coordinator.single_type_managers[1:]
    )


def test_scheduler_skips_the_replay_only_for_the_adopted_hit(switch):
    switch(True)
    scheduler = SimpleNamespace(prefix_replay_tokens=WINDOW)
    request = SimpleNamespace(replay_start=7)
    setattr(request, tail._HIT, ALIGNED)
    assert Scheduler._mark_prefix_replay(scheduler, request, ALIGNED) == 0
    assert request.replay_start == 0
    # Any other hit length (a reset hit, another lookup) replays.
    assert Scheduler._mark_prefix_replay(scheduler, request, ALIGNED - BLOCK) == WINDOW
    assert request.replay_start == ALIGNED - BLOCK - WINDOW
    setattr(request, tail._HIT, 0)
    assert Scheduler._mark_prefix_replay(scheduler, request, ALIGNED) == WINDOW


@pytest.mark.parametrize(
    "specs, reason",
    [
        (SERVED[:1], None),
        # A window wider than the scheduler block.
        (
            [SERVED[0], window(64, sliding_window=2 * BLOCK)],
            "window 512, page 64, boundary 256, hash block 256",
        ),
    ],
    ids=["no-replaying-group", "window-past-boundary"],
)
def test_off_for_unsupported_layouts(switch, monkeypatch, specs, reason):
    switch(True)
    warnings = []
    monkeypatch.setattr(
        tail.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    assert tail._state(make_manager(num_blocks=100, specs=specs)) is None
    assert warnings == ([f"SWA tails stay off: {reason}."] if reason else [])


def test_install_follows_the_switch(switch, monkeypatch):
    switch(False)
    monkeypatch.setattr(
        KVCacheManager, "_tpu_prefix_swa_tail_patch", False, raising=False
    )
    upstream = KVCacheManager.get_computed_blocks
    monkeypatch.delenv("VLLM_TPU_PREFIX_KEEP_SWA_TAIL", raising=False)
    tail.install()
    assert KVCacheManager.get_computed_blocks is upstream
    assert tail._state(make_manager()) is None
    monkeypatch.setenv("VLLM_TPU_PREFIX_KEEP_SWA_TAIL", "1")
    tail.install()
    patched = KVCacheManager.get_computed_blocks
    assert patched is not upstream
    tail.install()
    assert KVCacheManager.get_computed_blocks is patched
    assert tail._state(make_manager()) is not None


def test_reader_ending_inside_the_next_block_stores_nothing(switch):
    """A reader whose prompt ends less than a block past its adopted hit has
    that hit as its own last boundary: its pages keep their one key."""
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    reader = serve(manager, "r1", PROMPT[:ALIGNED] + tokens(3, WINDOW + 22))
    assert reader.adopted
    assert tail._state(manager).stored == len(REPLAYING)
    pool = manager.coordinator.block_pool
    for g in REPLAYING:
        assert reader.lists[g][-1].block_id not in pool.cached_block_hashes_by_block
    assert serve(manager, "r2", NEXT).adopted


@pytest.fixture
def same_step(monkeypatch):
    """The engine's same-step prefix-hit patch, applied to upstream's methods."""
    for cls, name in (
        (BlockPool, "_insert_block_hash"),
        (BlockPool, "get_cached_block"),
        (KVCacheManager, "new_step_starts"),
    ):
        monkeypatch.setattr(cls, name, inspect.unwrap(getattr(cls, name)))
    _patch_vllm_same_step_prefix_hits()


def test_tail_stored_this_step_is_adopted_from_the_next(switch, same_step):
    """A tail stored in step N holds pages step N's forward fills: a reader
    admitted later in step N replays, and one admitted in step N + 1 adopts."""
    switch(True)
    manager = make_manager()
    # An earlier step cached the full-attention prefix past ALIGNED, but no
    # tail at ALIGNED.
    serve(manager, "r0", PROMPT + OUTPUT)
    writer = serve(manager, "r1", PROMPT[:ALIGNED] + tokens(7, WINDOW + 50))
    assert (writer.hit, writer.adopted) == (ALIGNED, False)
    same = serve(manager, "r2", NEXT, same_step=True)
    assert (same.hit, same.adopted, same.replay) == (ALIGNED, False, WINDOW)
    later = serve(manager, "r3", PROMPT[:ALIGNED] + tokens(8, 700))
    assert later.adopted
    first = (ALIGNED - WINDOW) // PAGE
    for g in REPLAYING:
        assert later.lists[g][first:] == [
            writer.held[g][first],
            writer.held[g][first + 1],
        ]


def make_scheduler(tmp_path, monkeypatch, budget):
    """A real Scheduler over the served cache layout; the model is a config
    only, so nothing is downloaded or loaded."""
    # VllmConfig's platform hook would apply every TPU patch process-wide and
    # leak them into later tests; this test runs vLLM's Scheduler as is.
    monkeypatch.setattr(patch_registry, "apply", lambda *args, **kwargs: None)
    model = {
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "hidden_size": 64,
        "ffn_dim": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 150_000,
        "word_embed_proj_dim": 64,
        "max_position_embeddings": 8192,
    }
    (tmp_path / "config.json").write_text(json.dumps(model))
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=budget,
            max_model_len=8192,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="float16",
            seed=0,
            max_model_len=8192,
            skip_tokenizer_init=True,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    kv_cache_config = served_config()
    vllm_config.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
    register_all_kvcache_specs(vllm_config)
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        hash_block_size=BLOCK,
        log_stats=False,
    )


def step(scheduler):
    """One engine step whose forward samples nothing (mid-prefill chunks)."""
    out = scheduler.schedule()
    ids = list(out.num_scheduled_tokens)
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=[[] for _ in ids],
        ),
    )
    return out


def test_preempted_reader_resumes_with_a_replay(switch, tmp_path, monkeypatch):
    """A preempted reader goes through the prefix lookup again and reaches the
    runner as a resumed request, whose replay start the runner takes to be its
    computed-token count: it replays instead of adopting again."""
    switch(True)
    scheduler = make_scheduler(tmp_path, monkeypatch, budget=WINDOW)
    writer = make_request("w", PROMPT)
    scheduler.add_request(writer)
    while writer.num_computed_tokens < writer.num_tokens:
        step(scheduler)
    scheduler.finish_requests("w", RequestStatus.FINISHED_ABORTED)
    turn = make_request("t", NEXT)
    scheduler.add_request(turn)
    (new,) = step(scheduler).scheduled_new_reqs
    assert (new.num_computed_tokens, new.replay_start) == (ALIGNED, 0)
    # Preempted after one short chunk, before its own blocks pass ALIGNED.
    scheduler.running.remove(turn)
    scheduler._preempt_request(turn, time.monotonic())
    cached = step(scheduler).scheduled_cached_reqs
    assert cached.resumed_req_ids == {"t"}
    resumed_at = cached.num_computed_tokens[cached.req_ids.index("t")]
    assert resumed_at == turn.replay_start == ALIGNED - WINDOW
    assert tail._state(scheduler.kv_cache_manager).replayed == {"resumed": 1}


def test_external_tokens_replay_past_the_adopted_pages(switch):
    """KV connector tokens move the hit past the adopted one, so the request
    replays; the adopted pages lie below every replaying group's window, and
    allocate_slots neither keeps nor touches them."""
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    request = make_request("r1", NEXT)
    manager.new_step_starts()
    blocks, hit, _ = manager.get_computed_blocks(request)
    assert getattr(request, tail._HIT) == hit == ALIGNED
    adopted = [p for g in REPLAYING for p in blocks.blocks[g] if not p.is_null]
    # The scheduler block-aligns external tokens under bounded replay.
    external = BLOCK
    scheduler = SimpleNamespace(prefix_replay_tokens=WINDOW)
    assert Scheduler._mark_prefix_replay(scheduler, request, hit + external) == WINDOW
    assert (
        manager.allocate_slots(
            request, 500, hit, blocks, num_external_computed_tokens=external
        )
        is not None
    )
    managers = manager.coordinator.single_type_managers
    held = {b.block_id for g in REPLAYING for b in managers[g].req_to_blocks["r1"]}
    assert len(adopted) == 2 * len(REPLAYING)
    assert not held & {p.block_id for p in adopted}
    assert all(p.ref_cnt == 0 for p in adopted)


def test_async_load_stores_the_tail_once_its_replay_is_scheduled(switch):
    """vLLM caches an async KV load's blocks before rewinding it to replay the
    window, so the tail is stored in the step that schedules the replay, whose
    forward writes those pages."""
    switch(True)
    manager = make_manager()
    request = make_request("r0", PROMPT)
    manager.new_step_starts()
    blocks, hit, _ = manager.get_computed_blocks(request)
    assert hit == 0
    # The scheduler's admission of an async load of the first ALIGNED tokens.
    assert (
        manager.allocate_slots(
            request,
            0,
            hit,
            blocks,
            num_external_computed_tokens=ALIGNED,
            delay_cache_blocks=True,
        )
        is not None
    )
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.num_computed_tokens = ALIGNED
    scheduler = SimpleNamespace(
        connector=object(),
        failed_recving_kv_req_ids=set(),
        finished_recving_kv_req_ids={"r0"},
        kv_cache_manager=manager,
        prefix_replay_tokens=WINDOW,
    )
    scheduler._mark_prefix_replay = lambda *args: Scheduler._mark_prefix_replay(
        scheduler, *args
    )
    Scheduler._update_waiting_for_remote_kv(scheduler, request)
    state = tail._state(manager)
    assert (request.num_computed_tokens, state.stored) == (ALIGNED - WINDOW, 0)
    request.status = RequestStatus.WAITING
    manager.new_step_starts()
    rest = request.num_tokens - request.num_computed_tokens
    assert manager.allocate_slots(request, rest) is not None
    assert state.stored == len(REPLAYING)


def test_admission_counts_adopted_pages_in_the_free_queue(switch):
    """Adopted pages that sit in the free queue (ref_cnt 0) count against the
    free blocks at admission, as other prefix hits do."""
    switch(True)
    manager = make_manager()
    serve(manager, "r0", PROMPT, OUTPUT)
    request = make_request("r1", NEXT)
    manager.new_step_starts()
    blocks, hit, _ = manager.get_computed_blocks(request)
    null = manager.coordinator.block_pool.null_block
    args = dict(
        request_id="r1",
        num_tokens=len(NEXT),
        total_computed_tokens=hit,
        num_local_computed_tokens=hit,
        num_tokens_main_model=len(NEXT),
    )
    for g in REPLAYING:
        group_manager = manager.coordinator.single_type_managers[g]
        pages = blocks.blocks[g]
        assert [p.ref_cnt for p in pages if not p.is_null] == [0, 0]
        counted = group_manager.get_num_blocks_to_allocate(
            new_computed_blocks=pages, **args
        )
        assert counted == 2 + group_manager.get_num_blocks_to_allocate(
            new_computed_blocks=[null] * len(pages), **args
        )
