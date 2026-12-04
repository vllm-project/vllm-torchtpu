# SPDX-License-Identifier: Apache-2.0
"""q38 DKV-E (QWEN4_EXP_PD_DRAFT_CACHE): the F2 producer prefix-caches its MTP
draft KV (engine core; design scratch/dkve/design_v1.md s2-s3, s13).

With the flag on, the producer's draft main KV and compressed keys are
bucketed prefix-cacheable specs (config.draft_cacheable_bucketed): vLLM hashes
their blocks per scheduled chunk like the target's and frees them into the
LRU queue (draft after target at each position, mamba_checkpoint_retention).
This module keeps the target unaffected and never caches unwritten draft rows:

- The draft groups leave the coordinator's hit lookup (``attention_groups``),
  so every target hit (divergent or upstream, incl. the scheduler's reconcile
  fallback) is the target-only hit of today (Invariant 1). Their own run Dl is
  computed separately (``draft_runs``) and their blocks are filled into the
  lookup's result (``get_computed_blocks``; the divergent patch does the same).
- ``allocate_slots``: on a request's first allocation (new or resumed), the
  draft groups' adopted blocks are trimmed to the target hit Hp (the producer
  never writes into an adopted block) and the draft end Dp = min(Hp, the
  adopted draft run) is measured from those blocks and stashed on the request
  (``request._q38_producer_draft_hit``; the PD connector records it in
  update_state_after_alloc, so a resumed request overwrites its first value).
  When Dp < Hp (a hole: draft rows [Dp, Hp) were never written), the draft
  managers' ``cache_blocks`` is clipped to Dp for the life of the request, so
  no draft block at or above Dp is ever hashed (Invariant 2).
- ``free`` / ``pop_blocks_for_free`` (finish and preemption) drop the clip.
- Stage 2 (host tier, ``patch_draft_tier``): the draft groups are offloaded
  like the target's (their own tier classes, tier_classes
  SERVED_CLASSES_DRAFT_CACHE) and stay out of the connector's target lookup,
  so the target external run is today's. The draft's own tier run Dx is then
  looked up from min(Dl, Hp) (Dl = the draft's HBM run at this lookup) and
  capped at Hp; a load with target external tokens also loads the draft
  window [min(Dl, Hp), Dx), and Dp = Dx. Zero target external tokens never
  load the draft (vLLM loads nothing then).
- Fail closed (b1, scratch/dkve/fix_b1_v1.md): with the flag on, a KV cache
  manager without cached draft groups and a host tier without draft groups
  refuse (ValueError naming the facts); a manager built before the patch gets
  its state at first use; the PD connector refuses to publish a request that
  was never measured.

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
# Stage 2: the draft's HBM run Dl at the latest lookup (fill_draft_blocks), and
# the draft tier window (start, Dx) of the latest connector lookup, rewritten by
# the first allocation to the window the load uses (start, Dp).
LOCAL_ATTR = "_q38_draft_local"
TIER_ATTR = "_q38_draft_tier"
# q38 FIX-H: the draft end of a request whose draft window was dropped (its
# pins lost at prepare): its draft managers hash no block at or above it
# (_clip_cache_blocks). Cleared by the next first allocation (a resume).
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
            "QWEN4_EXP_PD_DRAFT_CACHE=1 caches the F2 producer's draft KV: it needs "
            "QWEN4_EXP_PD_DRAFT_KV=1 on this engine"
        )
    return True


def draft_group_ids(kv_cache_config) -> tuple[int, ...]:
    """The producer's cached draft groups: prefix-cacheable specs with the F2
    draft bucket (only config.draft_cacheable_bucketed makes them), and draft
    layers only wherever the group names a layer.

    The spec decides, not the layer names: under pipeline parallelism the
    engine core's scheduler config is worker 0's (vLLM
    generate_scheduler_kv_cache_config deep-copies kv_cache_configs[0]), and
    worker 0 is a stage without the MTP layers, so there the draft groups keep
    their spec but name no layer (_project_kv_cache_groups_to_worker). A names
    requirement found no draft group on the engine core, and E never engaged
    (T36r; DKVE-2 P-E1)."""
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
    """q38 P-E1b (B1-CLIMB-2's b1 role gate, on b3): whether this KV cache
    config is the F2 producer's, i.e. some group's spec carries the F2 draft
    bucket. Only the producer's draft owners are made with it
    (config.native_cache_specs: draft_cacheable_bucketed, and
    non_prefix_cacheable for the raw ring); a decode's own MTP specs never
    carry it. The spec survives vLLM's PP projection of the engine core's
    config (only layer names are filtered), so this holds there too.

    With QWEN4_EXP_PD_DRAFT_CACHE=1 the b3 decode runs the flag as well (it
    lands the producer's draft rows below Dp), so the producer patches below
    install nothing on a config without the bucket. A producer always has it
    with the flag on, so the fail-closed refusals (H1 / H4) still bind there;
    an engine that is neither is refused by the PD connector."""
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
        # q38 P-E1b: the b3 decode leg (no F2 draft bucket): no producer state.
        manager.__dict__["_q38_dkve_install_tried"] = True
        logger.info(
            "q38 DKV-E: no F2 draft bucket on this KV cache config (%d groups): "
            "a decode leg, producer draft state not installed",
            len(manager.kv_cache_config.kv_cache_groups),
        )
        return
    gids = draft_group_ids(manager.kv_cache_config)
    coordinator = manager.coordinator
    groups = getattr(coordinator, "attention_groups", None)
    named = sorted(_offloaded_draft_ids(manager.kv_cache_config))
    if not gids or groups is None:
        # q38 DKV-E b1 (fix_b1_v1 H1): with the flag on, a producer whose KV cache
        # manager cannot carry the draft state must not run without it (it would
        # publish Dp = 0 for every request with no other symptom, T36r). The
        # message names the facts that split the cause.
        kinds = {
            g: type(manager.kv_cache_config.kv_cache_groups[g].kv_cache_spec).__name__
            for g in named
        }
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1 (q38 DKV-E): the producer KV cache manager "
            f"has no cached draft groups: bucketed cacheable gids {list(gids)}, "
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
        "q38 DKV-E: producer draft groups by bucket %s, by name %s", list(gids), named
    )
    # 0 names = a stage-projected engine-core config (draft_group_ids).
    logger.info(
        "q38 DKV-E: draft group layer-name counts on this config %s",
        {
            gid: len(manager.kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in gids
        },
    )
    logger.info(
        "q38 DKV-E: producer draft KV cached in groups %s "
        "(hit lookup target-only; hole guard on)",
        list(gids),
    )


def _ensure_state(manager) -> None:
    """q38 DKV-E b1 (fix_b1_v1 H2): install the state at first use when the
    manager was built before the patch (the ``__init__`` hook stays the normal
    path), so the patch order cannot leave a producer without it. One attempt
    per manager: ``_install_state`` raises if it cannot install."""
    if state_of(manager) is None and not manager.__dict__.get(
        "_q38_dkve_install_tried"
    ):
        manager.__dict__["_q38_dkve_install_tried"] = True
        _install_state(manager)


def _clip_cache_blocks(single, limits) -> None:
    original = single.cache_blocks

    def cache_blocks(request, num_tokens, *args, **kwargs):
        limit = limits.get(request.request_id)
        cap = getattr(request, CAP_ATTR, None)  # q38 FIX-H (drop_draft_window)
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
        setattr(request, CAP_ATTR, None)  # q38 FIX-H: a fresh measurement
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
    if int(getattr(request, "num_preemptions", 0) or 0) > 0:
        c["resumes"] += 1
        if dp < hp:
            c["resume_holes"] += 1
            c["resume_hp_minus_dp"] += hp - dp
    now = time.monotonic()
    if now - state.logged >= 60.0:
        state.logged = now
        logger.info(
            "Qwen PD F2 producer draft cache: last Hp=%d Dp=%d | cumulative %s",
            hp,
            dp,
            c,
        )
    return new_computed_blocks


def _decode_fast_path_leg() -> bool:
    """q38 P-E1b: VLLM_TPU_KV_DECODE_FAST_PATH is on, which with the flag only a
    decode leg runs (the F2 producer refuses it with the flag,
    config.check_draft_cache_config)."""
    from vllm_torchtpu import envs as tpu_envs

    return bool(tpu_envs.VLLM_TPU_KV_DECODE_FAST_PATH)


def patch_producer_draft_cache() -> None:
    if not _enabled():
        return
    if _decode_fast_path_leg():
        # q38 P-E1b: the KV decode fast path installs only over an unwrapped
        # KVCacheManager (kv_decode_fast_path.patch_kv_decode_fast_path, applied
        # after this patch), so wrapping it here would turn the decode's fast path
        # off; the decode needs none of these hooks (_install_state installs
        # nothing there).
        logger.info(
            "q38 DKV-E: VLLM_TPU_KV_DECODE_FAST_PATH=1 (a decode leg): "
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
    def get_computed_blocks(self, request):
        _ensure_state(self)
        result = original_lookup(self, request)
        # Filled even on a target miss: with draft-last eviction the draft can
        # be resident where the target comes back from the tier (allocate_slots
        # trims it to Hp, which is 0 without external tokens).
        if state_of(self) is None or not self.prefix_cache_lookup_enabled(request):
            return result
        blocks, num_local, *rest = result
        filled = fill_draft_blocks(self, request, blocks, request.num_tokens - 1)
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
    def free(self, request):
        state = state_of(self)
        if state is not None:
            state.limits.pop(request.request_id, None)
        return original_free(self, request)

    @wraps(original_pop)
    def pop_blocks_for_free(self, request):
        state = state_of(self)
        if state is not None:
            state.limits.pop(request.request_id, None)
        return original_pop(self, request)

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
        "Applied TPU patch: q38 DKV-E producer draft-KV prefix caching "
        "(hole guard, target-only hits)."
    )


def draft_tier_config_indices(sched) -> tuple[int, ...]:
    """Offloading-config indices of the cached draft groups (empty with E off
    or when the scheduler was built without them)."""
    return tuple(sched.__dict__.get(_TIER, ()) or ())


def _install_tier(sched, kv_cache_config) -> None:
    """Stage 2: the draft groups leave the target lookup of a host-tier
    scheduler; refuses the forms this window logic was not built for."""
    if not producer_config(kv_cache_config):
        # q38 P-E1b: the b3 decode leg (no F2 draft bucket): its host tier, if
        # any, stays today's (draft_tier_config_indices is empty).
        logger.info(
            "q38 DKV-E stage 2: no F2 draft bucket on this KV cache config: "
            "a decode leg, draft tier not installed"
        )
        return
    gids = set(draft_group_ids(kv_cache_config))
    configs = sched.config.kv_group_configs
    draft = tuple(i for i, g in enumerate(configs) if g.group_idx in gids)
    if not draft:
        # q38 DKV-E b1 (fix_b1_v1 H4): with the flag on, a host tier without the
        # draft groups would leave the draft out of the tier silently.
        raise ValueError(
            "QWEN4_EXP_PD_DRAFT_CACHE=1 host tier refused: no draft group in "
            f"the offloading plan (draft gids {sorted(gids)}, "
            f"config groups {[g.group_idx for g in configs]})"
        )
    problems = []
    if getattr(sched.config, "supports_partial_tail", False):
        problems.append(
            "the partial-tail lookup is on (its boundary covers every group)"
        )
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
        pin_drops=0,  # q38 FIX-H
    )
    sched.__dict__["_q38_draft_failure_hook"] = divert_draft_load_failure  # q38 FIX-H2
    logger.info(
        "q38 DKV-E stage 2: draft groups %s in the host tier "
        "(target lookup groups %s; draft run looked up from min(Dl, Hp))",
        [configs[i].group_idx for i in draft],
        list(sched._lookup_groups),
    )


def _inflight_cut(sched, keys, n: int, tel) -> int:
    """q38 FIX-H: the draft run ends at its first chunk another request's
    load has in flight. vLLM's own check (OffloadingConnectorScheduler.
    _lookup_complete_chunks over _chunks_being_loaded) covers only each
    group's [Hl, Hp), and this window starts at min(Dl, Hp), below Hl when the
    draft's HBM run is shorter than the target's; uncut, two requests could
    load the same draft chunks at once."""
    loading = getattr(sched, "_chunks_being_loaded", None)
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
    """vLLM's OffloadingConnectorScheduler.update_state_after_alloc (pinned
    v0.31.0, scheduler.py:1096-1210) with one change: each draft group loads
    its own window [start, Dp) (TIER_ATTR, set by the first allocation)
    instead of [num_locally_computed_tokens, Hp). Target groups are unchanged
    line for line."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
        scheduler as osched,
    )

    cdiv = osched.cdiv
    req_status = sched._req_status[request.request_id]
    num_locally_computed_tokens = req_status.num_locally_computed_tokens
    num_cached_tokens = num_locally_computed_tokens + num_external_tokens
    partial_tail_boundary = req_status.partial_tail_boundary
    # L3-b (VLLM_TPU_OFFLOAD_PROMPT_TAIL_UNIT, offload/prompt_tail.py): a matched tail
    # record is the only per-request partial boundary (native one refused at install).
    tail = sched.__dict__.get("_tail")
    assert partial_tail_boundary is None or tail is not None
    draft = set(draft_tier_config_indices(sched))
    d_start, d_end = getattr(request, TIER_ATTR, None) or (
        num_cached_tokens,
        num_cached_tokens,
    )
    d_start, d_end = int(d_start), min(int(d_end), num_cached_tokens)

    keys_to_load = []
    dst_block_ids: list[int] = []
    group_sizes: list[int] = []
    block_indices: list[int] = []
    # q38 FIX-H: where the draft groups' keys, blocks and group entries sit
    # in the job's lists (prepared after the target's: _prepare_load_e).
    draft_key_pos: list[int] = []
    draft_block_pos: list[int] = []
    draft_group_pos: list[tuple[int, int]] = []
    for config_idx, (group_config, group_state) in enumerate(
        zip(sched.config.kv_group_configs, req_status.group_states)
    ):
        group_blocks = blocks.blocks[group_config.group_idx]
        k0, b0 = len(keys_to_load), len(dst_block_ids)  # q38 FIX-H
        sched._current_batch_allocated_block_ids.update(
            block.block_id for block in group_blocks if block.block_id != 0
        )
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
            if not block.is_null and block.block_hash is None:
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
                # The window ends inside the tail block: its last block reads the
                # record (R4: the draft's window there ends at t - 1).
                tail_key = tail.boundary_key(
                    request.request_id, group_config.group_idx, partial_tail_boundary
                )
                assert tail_key is not None and hi <= partial_tail_boundary, (
                    hi,
                    partial_tail_boundary,
                )
                end_chunk_idx -= 1
            assert len(offload_keys) >= end_chunk_idx
            keys_to_load.extend(offload_keys[start_chunk_idx:end_chunk_idx])
            if tail_key is not None:
                req_status.req_context.set_offload_key_position(
                    tail_key, partial_tail_boundary
                )
                keys_to_load.append(tail_key)
        dst_block_ids.extend(
            block.block_id
            for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]
        )
        group_sizes.append(num_pending_gpu_blocks)
        block_indices.append(load_start_gpu_block_idx)
        if config_idx in draft:  # q38 FIX-H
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
    dst_spec = osched.GPULoadStoreSpec(
        dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
    )
    load_job_id = sched._generate_job_id()
    sched._current_batch_load_jobs[load_job_id] = osched.TransferJob(
        req_id=request.request_id, src_spec=src_spec, dst_spec=dst_spec
    )
    assert not req_status.transfer_jobs
    req_status.transfer_jobs.add(load_job_id)
    sched._jobs[load_job_id] = osched.TransferJobStatus(
        req_id=request.request_id,
        pending_count=sched.config.num_workers,
        keys=set(keys_to_load),
        is_store=False,
    )
    if sched._chunks_being_loaded is not None:
        sched._chunks_being_loaded.update(keys_to_load)
    if draft_key_pos and src_spec.pinned and getattr(request, CAP_ATTR, None) is None:
        # q38 FIX-H2: this job loads a draft window (divert_draft_load_failure).
        sched.__dict__.setdefault(_DRAFT_JOBS, {})[load_job_id] = (
            request,
            d_start,
            d_end,
        )
    req_status.partial_tail_boundary = None


def drop_draft_window(sched, request, d_start: int, d_end: int, why: str) -> None:
    """q38 FIX-H: the draft window [d_start, d_end) of ``request`` is not
    loaded; the target's load goes ahead. The request's draft end Dp falls to
    d_start, as if the tier had held no draft run there: no draft block at or
    above it is hashed (CAP_ATTR, read by _clip_cache_blocks) or published (the
    PD connector publishes min(recorded Dp, REQUEST_ATTR))."""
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
            "q38 FIX-H: draft window [%d, %d) of request %s dropped (%s): Dp -> %d, "
            "target load kept | stage-2 %s",
            d_start,
            d_end,
            request.request_id,
            why,
            d_start,
            tel,
        )


# q38 FIX-H2: load job id -> (request, d_start, d_end) for fix-E draft-window loads.
_DRAFT_JOBS = "_q38_draft_jobs"


def divert_draft_load_failure(sched, finished_job) -> bool:
    """q38 FIX-H2: the offload scheduler's hook for every finished load job
    (TPURaidenOffloadingScheduler._q38_failed_load_blocks). True = a failure
    confined to the draft window: every failed child belongs to a draft tier
    class (TieredOffloadingManager.take_failed_load_groups), so the target's
    children landed. The window is dropped (drop_draft_window, Dp -> d_start)
    and nothing is reported: the request goes on with its target load. Any
    other failure, or a manager that cannot name the failed groups, is False
    (reported for the request)."""
    rec = sched.__dict__.get(_DRAFT_JOBS, {}).pop(finished_job.job_id, None)
    if rec is None or finished_job.success:
        return False
    take = getattr(
        sched.__dict__.get("_raiden_manager"), "take_failed_load_groups", None
    )
    groups = take(finished_job.job_id) if take is not None else None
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
    """q38 FIX-H: prepare_load of one fix-E load job, the target's keys first
    and the draft window's on their own after them. Returns (spec, keys, dst).

    A target that loses its pin race fails the whole job as before (the
    manager gave back every pin it took; nothing of the draft is pinned yet).
    A draft window that loses its own (each manager gives back its partial
    pins) is dropped: its keys and blocks leave the job, its groups load
    nothing (group size 0 at the index an empty window has), and
    drop_draft_window lowers Dp. One prepare per part pins what one prepare of
    the whole job pins: pins and peer slices are per sub-hash, and the draft
    groups' keys are disjoint from the target's."""
    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    ctx = req_status.req_context
    if not draft_key_pos:
        return sched.manager.prepare_load(keys, ctx), keys, dst
    in_draft = set(draft_key_pos)
    target_keys = [k for i, k in enumerate(keys) if i not in in_draft]
    target_spec = sched.manager.prepare_load(target_keys, ctx)
    if not target_spec.pinned:
        return RaidenLoadStoreSpec(keys, pinned=False), keys, dst
    draft_spec = sched.manager.prepare_load([keys[i] for i in draft_key_pos], ctx)
    if draft_spec.pinned:
        return RaidenLoadStoreSpec(keys), keys, dst
    in_draft_blocks = set(draft_block_pos)
    dst = [b for i, b in enumerate(dst) if i not in in_draft_blocks]
    for pos, empty_idx in draft_group_pos:
        group_sizes[pos] = 0
        block_indices[pos] = empty_idx
    drop_draft_window(sched, request, d_start, d_end, "pin")
    return RaidenLoadStoreSpec(target_keys), target_keys, dst


def patch_draft_tier() -> None:
    """Stage 2 of DKV-E: the cached draft groups in the host tier (engine
    core scheduler; the workers need nothing: the load spec carries every
    group's window)."""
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
        "Applied TPU patch: q38 DKV-E stage 2 draft groups in the host tier "
        "(own lookup + load window)."
    )
