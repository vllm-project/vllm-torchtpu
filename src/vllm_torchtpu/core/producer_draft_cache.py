# SPDX-License-Identifier: Apache-2.0
"""Producer draft-KV prefix caching (``QWEN4_EXP_PD_DRAFT_CACHE``).

In a disaggregated prefill/decode (PD) deployment, the **producer** (the
prefill engine) can prefix-cache its Multi-Token Prediction (MTP) draft KV
alongside target KV. When enabled, the producer's draft main KV and compressed
keys use prefix-cacheable KV specs carrying the producer draft bucket tag
(``_BUCKET``), so vLLM hashes their blocks per scheduled chunk and frees them
into the LRU queue.

Notation used throughout this module:
- ``Hp``: target cached prefix length (local HBM hits + external host-tier hits).
- ``Dl``: draft HBM cached prefix length at lookup time.
- ``Dx``: draft host-tier cached prefix length at lookup time.
- ``Dp``: effective draft cached prefix length for the request (``<= Hp``).

Design invariants:
- Target-only hits: draft KV groups are removed from the coordinator's
  ``attention_groups`` so every target prefix hit is computed identically to
  when draft caching is off. Draft runs ``Dl`` are computed separately
  (``draft_runs``) and merged into ``get_computed_blocks``.
- Hole guard (never hash unwritten draft rows): on a request's first
  allocation (new or resumed), adopted draft blocks are trimmed to ``Hp``, and
  ``Dp = min(Hp, adopted draft run)`` is recorded on the request
  (``REQUEST_ATTR``). Whenever ``Dp < Hp`` (draft rows ``[Dp, Hp)`` were never
  written), the draft managers' ``cache_blocks`` is clipped to ``Dp`` for the
  life of the request so no unwritten draft block is ever hashed. ``free`` and
  ``pop_blocks_for_free`` clear the clip.
- Host-tier stage (``patch_draft_tier``): draft groups are offloaded in their
  own tier classes (``SERVED_CLASSES_DRAFT_CACHE``) and excluded from the
  connector's target lookup. The draft's own tier run ``Dx`` is looked up from
  ``min(Dl, Hp)`` and capped at ``Hp``; a load with target external tokens also
  loads the draft window ``[min(Dl, Hp), Dx)``, setting ``Dp = Dx``. Draft
  pin-race or draft-only load failures drop the draft window and lower ``Dp``
  without failing the target load.
- Fail-closed startup: when enabled on a producer config, a KV cache manager
  without cached draft groups or an incompatible host tier raises
  ``ValueError``; a manager created before patching initializes lazily on first
  use.

Off (the default) installs nothing.
"""

import time
from functools import wraps

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_producer_draft_cache_patch"
_STATE = "_q38_draft_cache"
_BUCKET = "q38-f2-producer-draft"
REQUEST_ATTR = "_q38_producer_draft_hit"
# Host-tier draft state: draft HBM run Dl at the latest lookup
# (fill_draft_blocks), and the draft tier window (start, Dx) of the latest
# connector lookup, rewritten by the first allocation to (start, Dp).
LOCAL_ATTR = "_q38_draft_local"
TIER_ATTR = "_q38_draft_tier"
# Draft end cap after a dropped draft window (pin race or draft-only load
# failure): draft managers hash no block at or above this token count
# (_clip_cache_blocks). Cleared on the next first allocation (a resume).
CAP_ATTR = "_q38_draft_load_cap"
_TIER = "_q38_draft_tier_cfg"
_TIER_TEL = "_q38_draft_tier_tel"


def _enabled() -> bool:
    import os

    value = os.environ.get("QWEN4_EXP_PD_DRAFT_CACHE", "").strip()
    if value in ("", "0"):
        return False
    if value != "1":
        raise ValueError(
            f"QWEN4_EXP_PD_DRAFT_CACHE must be unset, 0 or 1, got {value!r}"
        )
    kv = os.environ.get("QWEN4_EXP_PD_DRAFT_KV", "").strip().lower()
    if kv not in ("1", "true", "yes", "on"):
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1 caches the producer's draft KV and requires "
            "QWEN4_EXP_PD_DRAFT_KV=1 on this engine"
        )
    return True


def draft_group_ids(kv_cache_config) -> tuple[int, ...]:
    """Return KV cache group IDs for the producer's cached draft groups:
    prefix-cacheable specs carrying the producer draft bucket tag, with draft
    layers only wherever the group names a layer.

    The spec decides rather than layer names: under pipeline parallelism the
    engine core's scheduler config is copied from worker 0, which may not host
    MTP layers and therefore has empty ``layer_names`` on draft groups while
    retaining their spec."""
    out = []
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        names = list(getattr(group, "layer_names", ()) or ())
        if (
            spec.prefix_cacheable
            and getattr(spec, "q38_kv_bucket", None) == _BUCKET
            and all(n.startswith("mtp.") for n in names)
        ):
            out.append(gid)
    return tuple(out)


def producer_config(kv_cache_config) -> bool:
    """Return whether ``kv_cache_config`` belongs to a producer engine (i.e. at
    least one group spec carries the producer draft bucket tag).

    Decode engines do not carry this bucket tag on their MTP specs, so the
    producer hooks install nothing there even when ``QWEN4_EXP_PD_DRAFT_CACHE=1``
    is set on both legs. The spec survives PP projection of the engine core's
    config (only layer names are filtered)."""
    return any(
        getattr(group.kv_cache_spec, "q38_kv_bucket", None) == _BUCKET
        for group in kv_cache_config.kv_cache_groups
    )


def _offloaded_draft_ids(kv_cache_config) -> set[int]:
    """Draft groups by layer names only (worker configs may wrap specs)."""
    out = set()
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        names = list(getattr(group, "layer_names", ()) or ())
        if names and all(n.startswith("mtp.") for n in names):
            out.add(gid)
    return out


class _State:
    def __init__(self, gids, spec_groups):
        self.gids = tuple(gids)
        self.spec_groups = list(spec_groups)  # SpecGroups taken out of attention_groups
        self.limits: dict[str, int] = {}  # request id -> Dp (hole guard)
        self.counters = dict(
            allocs=0,
            draft_hits=0,
            holes=0,
            hp_minus_dp=0,
            draft_tokens=0,
            resumes=0,
            resume_holes=0,
            resume_hp_minus_dp=0,
            tier_loads=0,
            tier_draft_tokens=0,
        )
        self.logged = -1e9


def state_of(manager):
    return manager.__dict__.get(_STATE)


def draft_runs(manager, request, max_length: int) -> tuple[dict[int, list], int]:
    """Each draft group's own cached run (blocks), all cut to their common
    end Dl, and Dl. Empty with no state or nothing cached."""
    state = state_of(manager)
    if state is None or max_length <= 0 or not state.spec_groups:
        return {}, 0
    coordinator = manager.coordinator
    blocks: dict[int, list] = {}
    hits = []
    for spec, gids, manager_cls, use_eagle in state.spec_groups:
        first = coordinator.single_type_managers[gids[0]]
        found, hit = manager_cls.find_longest_cache_hit(
            block_hashes=request.block_hashes,
            max_length=max_length,
            kv_cache_group_ids=gids,
            block_pool=first.block_pool,
            kv_cache_spec=spec,
            drop_eagle_block=use_eagle,
            alignment_tokens=coordinator._cache_hit_alignment_tokens,
            dcp_world_size=first.dcp_world_size,
            pcp_world_size=first.pcp_world_size,
        )
        hits.append(int(hit))
        for gid, group_blocks in zip(gids, found):
            blocks[gid] = list(group_blocks)
    dl = min(hits) if hits else 0
    for gid in blocks:
        size = coordinator.single_type_managers[gid].block_size
        del blocks[gid][dl // size :]
    return blocks, dl


def fill_draft_blocks(manager, request, computed, max_length: int):
    """``computed`` (KVCacheBlocks of a target-only lookup) with the draft
    groups' own runs filled in."""
    state = state_of(manager)
    if state is None:
        return computed
    runs, dl = draft_runs(manager, request, max_length)
    setattr(request, LOCAL_ATTR, int(dl))
    if not runs:
        return computed
    lists = [list(b) for b in computed.blocks]
    for gid, group_blocks in runs.items():
        lists[gid] = group_blocks
    return manager.create_kv_cache_blocks(tuple(lists))


def _install_state(manager) -> None:
    if not producer_config(manager.kv_cache_config):
        # Decode leg (no producer draft bucket): no producer state needed.
        manager.__dict__["_q38_dkve_install_tried"] = True
        logger.info(
            "Producer draft cache: no draft bucket on this KV cache config "
            "(%d groups); treating as decode leg, producer draft state not installed",
            len(manager.kv_cache_config.kv_cache_groups),
        )
        return
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

    gids = draft_group_ids(manager.kv_cache_config)
    coordinator = manager.coordinator
    groups = (
        coordinator.attention_groups
        if isinstance(coordinator, HybridKVCacheCoordinator)
        else None
    )
    named = sorted(_offloaded_draft_ids(manager.kv_cache_config))
    if not gids or groups is None:
        # Fail closed: a producer whose KV cache manager cannot carry draft
        # state must not silently run without it (would publish Dp = 0).
        kinds = {
            g: type(manager.kv_cache_config.kv_cache_groups[g].kv_cache_spec).__name__
            for g in named
        }
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1: producer KV cache manager has no cached "
            f"draft groups: bucketed cacheable gids {list(gids)}, "
            f"mtp.* gids by name {named} {kinds}, "
            f"coordinator {type(coordinator).__name__}, attention_groups "
            f"{'none' if groups is None else len(groups)}"
        )
    draft = [g for g in groups if all(gid in gids for gid in g.group_ids)]
    mixed = [
        g for g in groups if g not in draft and any(gid in gids for gid in g.group_ids)
    ]
    if mixed:
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE: draft groups share a hit group with "
            f"target groups: {mixed}"
        )
    coordinator.attention_groups = [g for g in groups if g not in draft]
    state = _State(gids, draft)
    manager.__dict__[_STATE] = state
    for gid in gids:
        _clip_cache_blocks(coordinator.single_type_managers[gid], state.limits)
    logger.info(
        "Producer draft cache: draft groups by bucket %s, by name %s",
        list(gids),
        named,
    )
    # 0 names = a stage-projected engine-core config (draft_group_ids).
    logger.info(
        "Producer draft cache: draft group layer-name counts on this config %s",
        {
            gid: len(manager.kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in gids
        },
    )
    logger.info(
        "Producer draft cache: producer draft KV cached in groups %s "
        "(hit lookup target-only; hole guard on)",
        list(gids),
    )


def _ensure_state(manager) -> None:
    """Install draft state lazily on first use if the manager was built before
    patching (``__init__`` hook is the normal path). Attempted once per manager;
    ``_install_state`` raises if a producer cannot install."""
    if state_of(manager) is None and not manager.__dict__.get(
        "_q38_dkve_install_tried"
    ):
        manager.__dict__["_q38_dkve_install_tried"] = True
        _install_state(manager)


def _clip_cache_blocks(single, limits) -> None:
    original = single.cache_blocks

    def cache_blocks(request, num_tokens, *args, **kwargs):
        limit = limits.get(request.request_id)
        cap = getattr(request, CAP_ATTR, None)  # set by drop_draft_window
        if cap is not None and (limit is None or cap < limit):
            limit = cap
        if limit is not None and num_tokens > limit:
            num_tokens = limit
        return original(request, num_tokens, *args, **kwargs)

    single.cache_blocks = cache_blocks


def _first_allocation(
    manager,
    state,
    request,
    num_new_computed_tokens,
    new_computed_blocks,
    num_external_computed_tokens,
):
    """Trim the draft groups to Hp, measure Dp, set the hole guard. Returns
    the (possibly trimmed) new_computed_blocks."""
    hp = int(num_new_computed_tokens or 0) + int(num_external_computed_tokens or 0)
    singles = manager.coordinator.single_type_managers
    lists = (
        list(new_computed_blocks.blocks) if new_computed_blocks is not None else None
    )
    dp = hp
    for gid in state.gids:
        size = singles[gid].block_size
        have = list(lists[gid]) if lists is not None else []
        del have[hp // size :]
        if lists is not None:
            lists[gid] = have
        dp = min(dp, len(have) * size)
    if lists is not None:
        new_computed_blocks = manager.create_kv_cache_blocks(tuple(lists))
    # Stage 2: with target external tokens the connector loads the draft
    # window [dp, Dx) from the tier, so the draft is written up to Dx. Only a
    # window looked up from this allocation's own local draft end counts (a
    # stale or missing lookup loads nothing). update_state_after_alloc reads
    # the window back from TIER_ATTR.
    if getattr(request, CAP_ATTR, None) is not None:
        setattr(request, CAP_ATTR, None)  # clear cap for fresh measurement
    tier = getattr(request, TIER_ATTR, None)
    window = (dp, dp)
    if (
        int(num_external_computed_tokens or 0) > 0
        and tier is not None
        and int(tier[0]) == dp
    ):
        window = (dp, max(dp, min(int(tier[1]), hp)))
    setattr(request, TIER_ATTR, window)
    dp = window[1]
    rid = request.request_id
    if dp < hp:
        state.limits[rid] = dp
    else:
        state.limits.pop(rid, None)
    setattr(request, REQUEST_ATTR, dp)
    c = state.counters
    c["allocs"] += 1
    c["draft_tokens"] += dp
    if window[1] > window[0]:
        c["tier_loads"] += 1
        c["tier_draft_tokens"] += window[1] - window[0]
    if dp > 0:
        c["draft_hits"] += 1
    if dp < hp:
        c["holes"] += 1
        c["hp_minus_dp"] += hp - dp
    if int(request.num_preemptions or 0) > 0:
        c["resumes"] += 1
        if dp < hp:
            c["resume_holes"] += 1
            c["resume_hp_minus_dp"] += hp - dp
    now = time.monotonic()
    if now - state.logged >= 60.0:
        state.logged = now
        logger.info(
            "Producer draft cache: last Hp=%d Dp=%d | cumulative %s",
            hp,
            dp,
            c,
        )
    return new_computed_blocks


def _decode_fast_path_leg() -> bool:
    """Return True when VLLM_TPU_KV_DECODE_FAST_PATH is enabled on a decode leg."""
    from vllm_torchtpu import envs as tpu_envs

    return bool(tpu_envs.VLLM_TPU_KV_DECODE_FAST_PATH)


def patch_producer_draft_cache() -> None:
    if not _enabled():
        return
    if _decode_fast_path_leg():
        # The KV decode fast path installs only over an unwrapped
        # KVCacheManager (kv_decode_fast_path.patch_kv_decode_fast_path, applied
        # after this patch), so wrapping it here would turn the decode fast path
        # off; the decode leg needs none of these hooks (_install_state installs
        # nothing there).
        logger.info(
            "Producer draft cache: VLLM_TPU_KV_DECODE_FAST_PATH=1 (a decode leg): "
            "producer draft-KV caching patch not installed"
        )
        return
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(KVCacheManager.allocate_slots, _PATCH_FLAG, False):
        return
    original_init = KVCacheManager.__init__
    original_lookup = KVCacheManager.get_computed_blocks
    original_allocate = KVCacheManager.allocate_slots
    original_free = KVCacheManager.free
    original_pop = KVCacheManager.pop_blocks_for_free

    @wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        _install_state(self)

    @wraps(original_lookup)
    def get_computed_blocks(self, request, *args, **kwargs):
        _ensure_state(self)
        result = original_lookup(self, request, *args, **kwargs)
        # Filled even on a target miss: with draft-last eviction the draft can
        # be resident where the target comes back from the tier (allocate_slots
        # trims it to Hp, which is 0 without external tokens).
        if state_of(self) is None or not self.prefix_cache_lookup_enabled(request):
            return result
        blocks, num_local, *rest = result
        max_hit = kwargs.get(
            "max_cache_hit_length", args[0] if args else None
        )
        cap = (
            min(request.num_tokens - 1, int(max_hit))
            if max_hit is not None
            else request.num_tokens - 1
        )
        filled = fill_draft_blocks(self, request, blocks, cap)
        return (filled, num_local, *rest)

    @wraps(original_allocate)
    def allocate_slots(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        *args,
        **kwargs,
    ):
        _ensure_state(self)
        state = state_of(self)
        first = (
            state is not None
            and int(getattr(request, "num_computed_tokens", 0) or 0) == 0
            and not self.coordinator.single_type_managers[
                state.gids[0]
            ].req_to_blocks.get(request.request_id)
        )
        if first:
            external = kwargs.get("num_external_computed_tokens")
            if external is None and len(args) >= 2:
                external = args[
                    1
                ]  # (num_lookahead_tokens, num_external_computed_tokens, ...)
            new_computed_blocks = _first_allocation(
                self,
                state,
                request,
                num_new_computed_tokens,
                new_computed_blocks,
                external or 0,
            )
        result = original_allocate(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens,
            new_computed_blocks,
            *args,
            **kwargs,
        )
        if first and result is None:  # not scheduled: the next attempt measures again
            state.limits.pop(request.request_id, None)
        return result

    @wraps(original_free)
    def free(self, request, *args, **kwargs):
        state = state_of(self)
        if state is not None:
            state.limits.pop(request.request_id, None)
        return original_free(self, request, *args, **kwargs)

    @wraps(original_pop)
    def pop_blocks_for_free(self, request, *args, **kwargs):
        state = state_of(self)
        if state is not None:
            state.limits.pop(request.request_id, None)
        return original_pop(self, request, *args, **kwargs)

    for fn in (
        __init__,
        get_computed_blocks,
        allocate_slots,
        free,
        pop_blocks_for_free,
    ):
        setattr(fn, _PATCH_FLAG, True)
    KVCacheManager.__init__ = __init__
    KVCacheManager.get_computed_blocks = get_computed_blocks
    KVCacheManager.allocate_slots = allocate_slots
    KVCacheManager.free = free
    KVCacheManager.pop_blocks_for_free = pop_blocks_for_free
    logger.info(
        "Applied TPU patch: producer draft-KV prefix caching "
        "(hole guard, target-only hits)."
    )


def draft_tier_config_indices(sched) -> tuple[int, ...]:
    """Offloading-config indices of the cached draft groups (empty when draft
    caching is off or the scheduler was built without them)."""
    return tuple(sched.__dict__.get(_TIER, ()) or ())


def _install_tier(sched, kv_cache_config) -> None:
    """Remove draft groups from the host-tier scheduler's target lookup and
    refuse unsupported configurations."""
    if not producer_config(kv_cache_config):
        # Decode leg (no producer draft bucket): leave its host tier unchanged.
        logger.info(
            "Producer draft cache (host tier): no draft bucket on this KV cache "
            "config; treating as decode leg, draft tier not installed"
        )
        return
    gids = set(draft_group_ids(kv_cache_config))
    configs = sched.config.kv_group_configs
    draft = tuple(i for i, g in enumerate(configs) if g.group_idx in gids)
    if not draft:
        # Fail closed: a host tier without the draft groups would silently
        # leave draft KV out of the tier.
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1 host tier refused: no draft group in "
            f"the offloading plan (draft gids {sorted(gids)}, "
            f"config groups {[g.group_idx for g in configs]})"
        )
    problems = []
    if sched.config.supports_partial_tail:
        problems.append(
            "the partial-tail lookup is on (its boundary covers every group)"
        )
    if sched.__dict__.get("_staged") is not None:
        problems.append("staged offload is enabled")
    for i in draft:
        if (
            configs[i].sliding_window_size_in_chunks is not None
            or configs[i].is_eagle_group
        ):
            problems.append(
                f"draft group {configs[i].group_idx} is windowed or an EAGLE group"
            )
    if not sched.__dict__.get("_victim", False):
        # Only hashed (written) blocks are ever stored under the victim policy;
        # a request-level store would also store the draft hole [Dp, Hp).
        problems.append("the host-tier policy is not victim")
    if problems:
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1 host tier refused: " + "; ".join(problems)
        )
    sched._lookup_groups = tuple(i for i in sched._lookup_groups if i not in draft)
    sched.__dict__[_TIER] = draft
    sched.__dict__[_TIER_TEL] = dict(
        lookups=0,
        deferred=0,
        windows=0,
        window_tokens=0,
        loads=0,
        load_tokens=0,
        inflight_cuts=0,
        pin_drops=0,
    )
    sched.__dict__["_q38_draft_failure_hook"] = divert_draft_load_failure
    logger.info(
        "Producer draft cache (host tier): draft groups %s in the host tier "
        "(target lookup groups %s; draft run looked up from min(Dl, Hp))",
        [configs[i].group_idx for i in draft],
        list(sched._lookup_groups),
    )


def _inflight_cut(sched, keys, n: int, tel) -> int:
    """Stop the draft run at its first chunk another request's load has in
    flight. vLLM's own check (``_lookup_complete_chunks`` over
    ``_chunks_being_loaded``) covers only ``[Hl, Hp)``, whereas the draft window
    starts at ``min(Dl, Hp)``, below ``Hl`` when the draft HBM run is shorter
    than the target's."""
    loading = sched._chunks_being_loaded
    if not loading or n <= 0:
        return n
    for j, key in enumerate(keys[:n]):
        if key in loading:
            tel["inflight_cuts"] = tel.get("inflight_cuts", 0) + 1
            return j
    return n


def draft_tier_lookup(sched, req_status, ext: int) -> tuple[int, int]:
    """(start, Dx) for a target external run of ``ext`` tokens: each draft
    group's resident run from start = min(Dl, Hp), common end capped at Hp.
    A deferred draft lookup counts as no run (the target is never delayed by
    the draft)."""
    from vllm.utils.math_utils import cdiv

    req = req_status.req
    hp = int(req_status.num_locally_computed_tokens) + int(ext)
    start = min(int(getattr(req, LOCAL_ATTR, 0) or 0), hp)
    tel = sched.__dict__[_TIER_TEL]
    tel["lookups"] += 1
    if ext <= 0 or start >= hp:
        return start, start
    dx = hp
    for i in draft_tier_config_indices(sched):
        group = sched.config.kv_group_configs[i]
        keys = req_status.group_states[i].offload_keys
        tpc = group.tokens_per_chunk
        first = start // tpc
        stop = min(cdiv(hp, tpc), len(keys))
        n = 0
        if stop > first:
            n = sched._maximal_prefix_lookup(
                keys[first:stop], req_status.req_context, req, group, first
            )
            if n is None:
                tel["deferred"] += 1
                n = 0
            n = _inflight_cut(sched, keys[first:stop], n, tel)
        dx = min(dx, max(start, min(hp, (first + n) * tpc)))
    if dx > start:
        tel["windows"] += 1
        tel["window_tokens"] += dx - start
    return start, dx


def update_state_after_alloc_e(
    sched, request, blocks, num_external_tokens: int
) -> None:
    """vLLM's ``OffloadingConnectorScheduler.update_state_after_alloc`` (pinned
    v0.34.0, ``scheduler.py:1504-1653``) with one change: each draft group loads
    its own window ``[start, Dp)`` (``TIER_ATTR``, set by the first allocation)
    instead of ``[num_locally_computed_tokens, Hp)``. Target groups are
    unchanged."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
        scheduler as osched,
    )

    from vllm_torchtpu.offload.tier_classes import TieredOffloadingManager

    cdiv = osched.cdiv
    for group_blocks in blocks.blocks:
        sched._current_batch_allocated_block_ids.update(
            block.block_id for block in group_blocks if block.block_id != 0
        )

    sched._acquire_step()

    req_status = sched._req_status[request.request_id]
    req_status.loaded_from_offload = True
    sync_load = request.request_id in sched._current_batch_sync_loads

    num_locally_computed_tokens = req_status.num_locally_computed_tokens
    num_cached_tokens = num_locally_computed_tokens + num_external_tokens
    partial_tail_boundary = req_status.partial_tail_boundary
    tail = sched.__dict__.get("_tail")
    assert partial_tail_boundary is None or tail is not None
    draft = set(draft_tier_config_indices(sched))
    d_start, d_end = getattr(request, TIER_ATTR, None) or (
        num_cached_tokens,
        num_cached_tokens,
    )
    d_start, d_end = int(d_start), min(int(d_end), num_cached_tokens)

    keys_to_load = []
    req_status.load_key_ranges.clear()
    dst_block_ids: list[int] = []
    group_sizes: list[int] = []
    block_indices: list[int] = []
    # Track where draft groups' keys, blocks, and group entries sit in the
    # job's lists so _prepare_load_e can prepare target keys first and drop
    # draft keys cleanly on a draft pin race.
    draft_key_pos: list[int] = []
    draft_block_pos: list[int] = []
    draft_group_pos: list[tuple[int, int]] = []
    for config_idx, (group_config, group_state) in enumerate(
        zip(sched.config.kv_group_configs, req_status.group_states)
    ):
        group_blocks = blocks.blocks[group_config.group_idx]
        k0, b0 = len(keys_to_load), len(dst_block_ids)
        tokens_per_block = group_config.tokens_per_block
        tokens_per_chunk = group_config.tokens_per_chunk
        offload_keys = group_state.offload_keys
        if config_idx in draft:
            lo, hi = d_start, max(d_start, d_end)
        else:
            lo, hi = num_locally_computed_tokens, num_cached_tokens
        num_gpu_blocks = cdiv(hi, tokens_per_block)
        assert len(group_blocks) >= num_gpu_blocks
        first_fresh_gpu_block_idx = cdiv(lo, tokens_per_block)
        load_start_gpu_block_idx = num_gpu_blocks
        for i in range(first_fresh_gpu_block_idx, num_gpu_blocks):
            block = group_blocks[i]
            if not block.is_null and (sync_load or block.block_hash is None):
                load_start_gpu_block_idx = i
                break
        assert lo % tokens_per_block == 0
        num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx
        num_chunks = cdiv(hi, tokens_per_chunk)
        if num_pending_gpu_blocks:
            start_chunk_idx = load_start_gpu_block_idx // sched.config.blocks_per_chunk
            end_chunk_idx = num_chunks
            tail_key = None
            if partial_tail_boundary is not None and hi % tokens_per_chunk:
                tail_key = tail.boundary_key(
                    request.request_id, group_config.group_idx, partial_tail_boundary
                )
                assert tail_key is not None and hi <= partial_tail_boundary, (
                    hi,
                    partial_tail_boundary,
                )
                end_chunk_idx -= 1
            assert len(offload_keys) >= end_chunk_idx
            group_keys_to_load = list(offload_keys[start_chunk_idx:end_chunk_idx])
            if tail_key is not None:
                req_status.req_context.set_offload_key_position(
                    tail_key, partial_tail_boundary
                )
                group_keys_to_load.append(tail_key)
            keys_to_load.extend(group_keys_to_load)
            if isinstance(group_config.kv_cache_spec, osched.MambaSpec):
                req_status.load_key_ranges.extend(
                    (lo, hi, key) for key in group_keys_to_load
                )
            else:
                for chunk_idx, key in enumerate(group_keys_to_load, start_chunk_idx):
                    range_start = max(
                        load_start_gpu_block_idx * tokens_per_block,
                        chunk_idx * tokens_per_chunk,
                    )
                    range_end = min(hi, (chunk_idx + 1) * tokens_per_chunk)
                    req_status.load_key_ranges.append((range_start, range_end, key))
        dst_block_ids.extend(
            block.block_id
            for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]
        )
        group_sizes.append(num_pending_gpu_blocks)
        block_indices.append(load_start_gpu_block_idx)
        if config_idx in draft:
            draft_key_pos.extend(range(k0, len(keys_to_load)))
            draft_block_pos.extend(range(b0, len(dst_block_ids)))
            draft_group_pos.append((len(group_sizes) - 1, first_fresh_gpu_block_idx))
        if req_status.offloading_context.policy == osched.OffloadPolicy.CHUNK_LEVEL:
            # Every group (the draft too) skips storing below Hp: the draft
            # hole [Dp, Hp) is never stored.
            group_state.next_stored_chunk_idx = cdiv(
                num_cached_tokens, tokens_per_chunk
            )

    tel = sched.__dict__[_TIER_TEL]
    if d_end > d_start:
        tel["loads"] += 1
        tel["load_tokens"] += d_end - d_start
    orig_num_keys = len(keys_to_load)
    src_spec, keys_to_load, dst_block_ids = _prepare_load_e(
        sched,
        request,
        req_status,
        keys_to_load,
        dst_block_ids,
        group_sizes,
        block_indices,
        draft_key_pos,
        draft_block_pos,
        draft_group_pos,
        d_start,
        d_end,
    )
    if len(keys_to_load) < orig_num_keys:
        kept_keys = set(keys_to_load)
        req_status.load_key_ranges = [
            entry for entry in req_status.load_key_ranges if entry[2] in kept_keys
        ]
    dst_spec = osched.GPULoadStoreSpec(
        dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
    )
    load_job_id = sched._generate_job_id()
    sched._current_batch_load_jobs[load_job_id] = osched.TransferJob(
        req_id=request.request_id,
        src_spec=src_spec,
        dst_spec=dst_spec,
        sync=sync_load,
    )
    assert not req_status.transfer_jobs
    req_status.transfer_jobs.add(load_job_id)
    sched._jobs[load_job_id] = osched.TransferJobStatus(
        req_id=request.request_id,
        pending_count=sched.config.num_workers,
        keys=tuple(dict.fromkeys(keys_to_load)),
        is_store=False,
        is_sync_load=sync_load,
    )
    if sched._chunks_being_loaded is not None and not sync_load:
        sched._chunks_being_loaded.update(keys_to_load)
    if (
        draft_key_pos
        and src_spec.pinned
        and getattr(request, CAP_ATTR, None) is None
        and isinstance(sched.__dict__.get("_raiden_manager"), TieredOffloadingManager)
    ):
        # Track jobs loading a draft window for divert_draft_load_failure.
        sched.__dict__.setdefault(_DRAFT_JOBS, {})[load_job_id] = (
            request,
            d_start,
            d_end,
        )
    req_status.partial_tail_boundary = None


def drop_draft_window(sched, request, d_start: int, d_end: int, why: str) -> None:
    """Drop the draft window ``[d_start, d_end)`` of ``request`` while letting
    the target load proceed. Lowers ``Dp`` to ``d_start`` so no draft block at
    or above it is hashed (``CAP_ATTR``, read by ``_clip_cache_blocks``) or
    published."""
    setattr(request, TIER_ATTR, (d_start, d_start))
    dp = getattr(request, REQUEST_ATTR, None)
    setattr(request, REQUEST_ATTR, d_start if dp is None else min(int(dp), d_start))
    setattr(request, CAP_ATTR, d_start)
    tel = sched.__dict__.get(_TIER_TEL)
    if tel is None:
        return
    key = why + "_drops"
    tel[key] = tel.get(key, 0) + 1
    if tel[key] <= 20 or tel[key] % 100 == 0:
        logger.warning(
            "Producer draft cache: draft window [%d, %d) of request %s dropped "
            "(%s): Dp -> %d, target load kept | host-tier %s",
            d_start,
            d_end,
            request.request_id,
            why,
            d_start,
            tel,
        )


# load job id -> (request, d_start, d_end) for active draft-window loads.
_DRAFT_JOBS = "_q38_draft_jobs"


def divert_draft_load_failure(sched, finished_job) -> bool:
    """Hook called on every finished load job by
    ``TPURaidenOffloadingScheduler._q38_is_failed_load``. Returns True when a
    failure is confined to draft tier classes
    (``TieredOffloadingManager.take_failed_load_groups``), dropping the draft
    window (``Dp -> d_start``) so the target load succeeds. Returns False for
    any target failure or non-tiered manager."""
    from vllm_torchtpu.offload.tier_classes import TieredOffloadingManager

    rec = sched.__dict__.get(_DRAFT_JOBS, {}).pop(finished_job.job_id, None)
    if rec is None or finished_job.success:
        return False
    manager = sched.__dict__.get("_raiden_manager")
    groups = (
        manager.take_failed_load_groups(finished_job.job_id)
        if isinstance(manager, TieredOffloadingManager)
        else None
    )
    draft = {
        sched.config.kv_group_configs[i].group_idx
        for i in draft_tier_config_indices(sched)
    }
    if not groups or not draft or not groups <= draft:
        return False
    request, d_start, d_end = rec
    drop_draft_window(sched, request, d_start, d_end, "fail")
    return True


def _prepare_load_e(
    sched,
    request,
    req_status,
    keys,
    dst,
    group_sizes,
    block_indices,
    draft_key_pos,
    draft_block_pos,
    draft_group_pos,
    d_start,
    d_end,
):
    """Prepare a load job in two parts: target keys first, then draft-window
    keys. Returns ``(spec, keys, dst)``.

    A target pin race fails the whole job as before (nothing of the draft is
    pinned yet). A draft pin race drops only the draft window: its keys and
    blocks leave the job, its group sizes become 0, and ``drop_draft_window``
    lowers ``Dp`` while returning ``target_spec`` intact."""
    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    ctx = req_status.req_context
    if not draft_key_pos:
        return sched.manager.prepare_load(keys, ctx), keys, dst
    in_draft = set(draft_key_pos)
    target_keys = [k for i, k in enumerate(keys) if i not in in_draft]
    target_spec = sched.manager.prepare_load(target_keys, ctx)
    if not target_spec.pinned:
        return RaidenLoadStoreSpec(keys, pinned=False), keys, dst
    draft_keys = [keys[i] for i in draft_key_pos]
    draft_spec = sched.manager.prepare_load(draft_keys, ctx)
    if draft_spec.pinned:
        key_sources = {**target_spec.key_sources, **draft_spec.key_sources}
        return (
            RaidenLoadStoreSpec(keys, key_sources=key_sources),
            keys,
            dst,
        )
    in_draft_blocks = set(draft_block_pos)
    dst = [b for i, b in enumerate(dst) if i not in in_draft_blocks]
    for pos, empty_idx in draft_group_pos:
        group_sizes[pos] = 0
        block_indices[pos] = empty_idx
    drop_draft_window(sched, request, d_start, d_end, "pin")
    return target_spec, target_keys, dst


def patch_draft_tier() -> None:
    """Install host-tier draft-KV lookup and load-window hooks on
    ``TPURaidenOffloadingScheduler``."""
    if not _enabled():
        return
    from vllm_torchtpu.offload.raiden_connector import (
        TPURaidenOffloadingScheduler as cls,
    )

    if getattr(cls.__init__, _PATCH_FLAG, False):
        return
    original_init = cls.__init__
    original_update = cls.update_state_after_alloc

    @wraps(original_init)
    def __init__(self, spec, vllm_config, kv_cache_config, *args, **kwargs):
        original_init(self, spec, vllm_config, kv_cache_config, *args, **kwargs)
        _install_tier(self, kv_cache_config)

    def _lookup(self, req_status, *args, **kwargs):
        out = super(cls, self)._lookup(req_status, *args, **kwargs)
        if draft_tier_config_indices(self):
            req = req_status.req
            if out is None:
                setattr(req, TIER_ATTR, None)
            else:
                setattr(req, TIER_ATTR, draft_tier_lookup(self, req_status, int(out)))
        return out

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if not draft_tier_config_indices(self) or num_external_tokens == 0:
            return original_update(self, request, blocks, num_external_tokens)
        return update_state_after_alloc_e(self, request, blocks, num_external_tokens)

    for fn in (__init__, _lookup, update_state_after_alloc):
        setattr(fn, _PATCH_FLAG, True)
    cls.__init__ = __init__
    cls._lookup = _lookup
    cls.update_state_after_alloc = update_state_after_alloc
    logger.info(
        "Applied TPU patch: producer draft groups in the host tier "
        "(own lookup + load window)."
    )
