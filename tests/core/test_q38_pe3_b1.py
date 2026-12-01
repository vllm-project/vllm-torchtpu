# SPDX-License-Identifier: Apache-2.0
"""P-E3 (B1-CLIMB-2, fix E on b1): E engages on b1's PP producer AND b1's own staged decode lands the producer's
draft rows (Q38_FORM=b1, CPU). b1 is both legs of its 1P1D form (the posted h0 point j-c275c999).

Producer rows E1-E4 / OFF are DKVE-2's P-E1 rows (tests/core/test_q38_dkve_pe1_engage.py at f3541203bb, credited),
run on _forms/b1 with the posted h0 car's own prefill parameters (q38-dstk-b1c2-c212-h0, params block
params_sf_w_DSTKB1Ch0 md5 4bce8fd4: PP8 TP1, partition 6,6,6,6,6,6,7,5, prefix caching, MTP draft KV, Raiden host
tier with the victim policy, tier classes ratio 8, divergent hits, EAGLE drop off). P-E1's cause holds on b1 too: the
engine core's scheduler config is PP stage 0's projection, where the draft groups keep their bucketed spec but name
no layer (b1 commit e2637ab4a2 = DKVE-2's f3541203bb hunk).

Decode rows (P-E3 step 2, 94e2cd83ed), on b1's StagedConsumer at the routed geometry h0's decode runs
(QWEN4_EXP_PD_ROUTED_DST + QWEN4_EXP_PD_FAST_ADMIT, so _routed_indices_shared_rows, and the reference
_routed_indices):
- D1 _DraftGap: start 0 is the one-bound split byte for byte; start in (skip, end) zero-fills only [start, end).
- D2 indices with (Hp, Dp): both variants equal; Dp <= skip gives the one-bound arrays; Dp >= Hp gives the no-gap
  arrays; skip < Dp < Hp zero-fills exactly the one-bound rows of Hp minus those of Dp, and counts the rest cached.
- D3 reserve(draft_cached_until) / draft_cached_start / release, and the worker's two reserve calls and the
  batched admission snapshot carry the producer's draft end.
- D4 plan_repack and plan_repack_ahead -> repack_planned pass draft_cached_start (draft cache counters move).
- D5 the scheduler half publishes meta.src_draft_tokens = min(Dp, Hp) from the transfer params.
Gate rows:
- G1 the producer patches install nothing on a decode-leg KV cache config (no F2 bucket: no raise, no state, no
  tier window) and still refuse a producer config that cannot cache its draft (H1, the bucketed non-cacheable type).
- G2 the PD connector admits the flag on the F2 producer and on the staged MTP decode, and refuses it elsewhere.

PE3_PARAMS = path of the h0 params file (required). PE3_FORCE_FLAG_OFF=1 is the kit's FLAGOFF mutant (the flag-on
rows run with the flag off and must fail). PE3_MUT=onebound (draft_cached_start -> 0) and PE3_MUT=nogate
(producer_config -> True) are the kit's code mutants: D2 / D4 and G1 must fail under them.
"""

import hashlib
import inspect
import os
from types import SimpleNamespace as NS

import pytest

PARAMS_MD5 = "4bce8fd49eef2123bde46881147677ad"
STAGES = 8
NUM_BLOCKS = 40
GiB = 1024**3
ARCH = "Qwen4ExpForConditionalGeneration"
BUCKET = "q38-f2-producer-draft"
# Engine-level keys the served producer runs with that the params file sets through the recipe, not
# PREFILL_EXTRA_SERVER_ENV (pd_prefill_mtp_producer needs TPU_RAIDEN_POOL_TAGS_PER_LAYER; T36r's producer passed it).
BASE_ENV = {
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1", "QWEN4_EXP_PACK_COMPRESSED_K": "0", "QWEN4_EXP_PACK_MAIN_KV": "0",
    "TPU_KV_RESHARD_TRANSPORT": "raiden", "TPU_RAIDEN_POOL_TAGS_PER_LAYER": "1", "TPU_RAIDEN_QWEN35_ADMISSION": "0",
    "TPU_RAIDEN_KIMIK3_ADMISSION": "0", "TPU_RAIDEN_GLM_ADMISSION": "0", "TPU_RAIDEN_DSV4_ADMISSION": "0",
    "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION": "1", "VLLM_TPU_MAMBA_DECODE_CHECKPOINT": "1",
}
ENV_DEL = ("QWEN4_EXP_PD_ZERO_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", "VLLM_TPU_KV_DECODE_FAST_PATH",
           "VLLM_TPU_QSA_MAIN_KV_DCP", "VLLM_TPU_QSA_MTP_KV_DCP", "QWEN4_EXP_PD_SYNC_REPACK",
           "QWEN4_EXP_PD_DIVERGENT_HITS", "QWEN4_EXP_PD_SHARED_COMPRESSED", "QWEN4_EXP_PD_DRAFT_HOLD",
           "QWEN4_EXP_PD_DRAFT_CACHE", "VLLM_TPU_OFFLOAD_TIER_X2")
# PREFILL_EXTRA_SERVER_ENV keys not applied in a CPU test process (device / cache / log plumbing).
SKIP_KEYS = ("LIBTPU_INIT_ARGS", "JAX_ENABLE_COMPILATION_CACHE", "CDK_CC_STAGE_DIR", "TPU_STDERR_LOG_LEVEL", "Q38_FORM")
# Host-tier class and restore modes: the E3 scheduler is built on the test store without them (the class plan is
# checked on its own, INFO); the victim policy, which E's tier window needs, stays on.
TIER_PLAN_KEYS = ("VLLM_TPU_OFFLOAD_TIER_CLASSES", "VLLM_TPU_OFFLOAD_TIER_KEY_ROWS", "VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO",
                  "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED", "VLLM_TPU_OFFLOAD_TIER_CHECK",
                  "VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE")
KVM = ("__init__", "get_computed_blocks", "get_computed_blocks_for_connector", "allocate_slots", "free",
       "pop_blocks_for_free")
TIERM = ("__init__", "_lookup", "update_state_after_alloc")
REQ_ATTR = "_q38_producer_draft_hit"
FLAG_ON = os.environ.get("PE3_FORCE_FLAG_OFF", "") != "1"


def out(msg):
    print(f"PE3B1 {msg}")


def fp4a_params():
    """KEY -> VALUE of the h0 params file, md5-pinned."""
    path = os.environ.get("PE3_PARAMS", "")
    assert path and os.path.isfile(path), f"PE3_PARAMS not a file: {path!r}"
    raw = open(path, "rb").read()
    assert hashlib.md5(raw).hexdigest() == PARAMS_MD5, "h0 params file md5 mismatch"
    params = {}
    for line in raw.decode().split("\n"):
        if "=" in line and line[:1].isupper():
            key, value = line.split("=", 1)
            params[key] = value
    return params


def producer_env():
    """The h0 prefill engine's environment (applied keys) and the facts the config takes from the params."""
    p = fp4a_params()
    assert p["PIPELINE_PARALLEL_SIZE_PREFILL"] == "8" and p["PREFILL_ENABLE_PREFIX_CACHING"] == "true"
    assert p["PREFILL_MTP_DRAFT_KV"] == "true"
    env = {}
    for item in p["PREFILL_EXTRA_SERVER_ENV"].split(","):
        key, value = item.split("=", 1)
        if key not in SKIP_KEYS:
            env[key] = value
    env["QWEN4_EXP_MAX_POOL_BYTES"] = p["PREFILL_QWEN4_EXP_MAX_POOL_BYTES"]
    env["VLLM_PP_LAYER_PARTITION"] = p["PREFILL_VLLM_PP_LAYER_PARTITION"]
    env["QWEN4_EXP_PD_DRAFT_KV"] = "1"  # PREFILL_MTP_DRAFT_KV=true
    return env


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in ENV_DEL:
        monkeypatch.delenv(k, raising=False)
    for k, v in BASE_ENV.items():
        monkeypatch.setenv(k, v)
    applied = producer_env()
    for k, v in applied.items():
        monkeypatch.setenv(k, v)
    return applied


@pytest.fixture
def flag(monkeypatch):
    if FLAG_ON:
        monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    else:
        monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    out(f"flag QWEN4_EXP_PD_DRAFT_CACHE={'1' if FLAG_ON else 'unset (FLAGOFF mutant)'}")


@pytest.fixture
def tier_guard(monkeypatch):
    """Restore TPURaidenOffloadingScheduler's own methods after a test (patch_draft_tier sets them on the class) and
    clear the process-wide victim-async slot raiden_connector._VASYNC before and after it. h0's producer runs
    VLLM_TPU_OFFLOAD_VICTIM_ASYNC=256 (b1 only), so each scheduler a row builds takes that one-per-process slot; left
    set, the next row's scheduler raises 'a VLLM_TPU_OFFLOAD_VICTIM_ASYNC scheduler is already active' (P-E3 v1
    j-b8cc62d3: row OFF after E3, head and base). Test-only: the served engine builds one scheduler per process."""
    from vllm_torchtpu.offload import raiden_connector as rc
    from vllm_torchtpu.offload import victim
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler as tcls

    saved = {n: tcls.__dict__.get(n) for n in TIERM}
    victim.deactivate()
    rc._VASYNC = None
    yield tcls
    victim.deactivate()
    rc._VASYNC = None
    for n, fn in saved.items():
        if fn is None:
            if n in tcls.__dict__:
                delattr(tcls, n)
        else:
            setattr(tcls, n, fn)


def _unwrap_kvm(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from tests.platforms.test_mamba_checkpoint_retention import _unpatch

    _unpatch(monkeypatch)
    for name in KVM:
        if hasattr(KVCacheManager, name):
            monkeypatch.setattr(KVCacheManager, name, inspect.unwrap(getattr(KVCacheManager, name)))


def _patched_kvm(monkeypatch):
    """The served producer's KVCacheManager patches: checkpoint retention, divergent hits, then E (stage 1)."""
    from vllm_torchtpu.core import divergent_hybrid_hits as dh
    from vllm_torchtpu.core import mamba_checkpoint_retention as mcr
    from vllm_torchtpu.core import producer_draft_cache as pdc

    _unwrap_kvm(monkeypatch)
    mcr.patch_mamba_checkpoint_retention()
    dh.patch_divergent_hybrid_hits()
    pdc.patch_producer_draft_cache()
    return pdc


def _lines(monkeypatch, pdc):
    got = []

    def info(fmt, *args, **kwargs):
        got.append(str(fmt) % args if args else str(fmt))

    monkeypatch.setattr(pdc.logger, "info", info)
    return got


# -- the served producer's per-stage plans and the engine core's scheduler config ---------------------------------


def producer_plan(monkeypatch):
    """(cfg, layout, model_specs, model_groups, stages, scheduler config): the planner path of vLLM's
    get_kv_cache_configs (merge -> groups -> per-worker projection -> per-worker config) on the served PP8
    producer, then generate_scheduler_kv_cache_config as the engine core calls it."""
    from vllm.distributed.utils import get_pp_indices
    from vllm.v1.core.kv_cache_utils import (
        _get_kv_cache_bytes_per_block,
        _project_kv_cache_groups_to_worker,
        generate_scheduler_kv_cache_config,
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )

    from tests.models.vllm.test_qwen4_exp_mtp import spec_config
    from tests.runner.test_qwen4_exp_host_tier import _gcd_rule, multi_transfer
    from tests.runner.test_qwen4_exp_pool import pool_config
    from vllm_torchtpu.models.vllm.qwen4_exp import config as qconfig
    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import pooled_cache_specs
    from vllm_torchtpu.models.vllm.qwen4_exp.pp import owns_cache

    _gcd_rule(monkeypatch)
    # pp8_pool's served PP8 TP1 FP8-KV align shape (tests/runner/test_qwen4_exp_host_tier), plus the F2 producer:
    # the checkpoint's one MTP layer (as tests/models/vllm/test_qwen4_exp_mtp mtp_config), MTP K=1, PP8, and the
    # served TPUMultiConnector producer (Qwen PD child + Raiden offload child).
    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    text = cfg.model_config.hf_text_config
    text.mtp_num_hidden_layers = 1
    text.mtp_use_dedicated_embeddings = False
    text.mtp = {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1}
    cfg.parallel_config.pipeline_parallel_size = STAGES
    cfg.speculative_config = spec_config(1)
    transfer = multi_transfer()
    transfer.is_kv_producer = True
    cfg.kv_transfer_config = transfer
    assert qconfig.pd_prefill_mtp_producer(cfg), "the served producer shape is not the F2 MTP producer"
    layout, model_specs = pooled_cache_specs(cfg)
    block = layout.block_size
    cfg.cache_config.block_size = block
    cfg.cache_config.mamba_block_size = block
    model_groups = get_kv_cache_groups(cfg, dict(model_specs))
    if qconfig.pd_prefill_mtp_producer(cfg):
        qconfig.check_producer_draft_grouping(cfg, model_specs, model_groups)
    num_layers = cfg.model_config.hf_text_config.num_hidden_layers
    stages = []
    for stage in range(STAGES):
        start, end = get_pp_indices(num_layers, stage, STAGES)
        specs = {n: s for n, s in model_specs.items() if owns_cache(n, range(start, end), stage == STAGES - 1)}
        groups = _project_kv_cache_groups_to_worker(model_groups, specs)
        stages.append(get_kv_cache_config_from_groups(cfg, groups, NUM_BLOCKS * _get_kv_cache_bytes_per_block(groups)))
    # As get_kv_cache_configs: every worker re-planned to the smallest num_blocks.
    low = min(st.num_blocks for st in stages)
    stages = [
        st if st.num_blocks == low else get_kv_cache_config_from_groups(
            cfg, st.kv_cache_groups, low * _get_kv_cache_bytes_per_block(st.kv_cache_groups))
        for st in stages
    ]
    scheduler = generate_scheduler_kv_cache_config(stages)
    out(f"plan: block {block} max_model_len {cfg.model_config.max_model_len} layers {num_layers} partition "
        f"{os.environ.get('VLLM_PP_LAYER_PARTITION')} stage ranges "
        f"{[get_pp_indices(num_layers, s, STAGES) for s in range(STAGES)]} groups {len(model_groups)}")
    return cfg, layout, model_specs, model_groups, stages, scheduler


def _mtp_gids(config):
    return [g for g, grp in enumerate(config.kv_cache_groups)
            if grp.layer_names and all(n.startswith("mtp.") for n in grp.layer_names)]


def _describe(tag, config):
    rows = []
    for g, grp in enumerate(config.kv_cache_groups):
        spec = grp.kv_cache_spec
        rows.append(f"{g}:{type(spec).__name__}/n{len(grp.layer_names)}/"
                    f"{(grp.layer_names[0] if grp.layer_names else '-')}/pc{int(bool(spec.prefix_cacheable))}/"
                    f"{getattr(spec, 'q38_kv_bucket', None) or '-'}")
    out(f"{tag}: " + " ".join(rows))


def _expected_draft(stages):
    """The cached draft gids by the last stage's own names: mtp-only groups whose spec is prefix-cacheable."""
    last = stages[-1]
    return tuple(g for g in _mtp_gids(last) if last.kv_cache_groups[g].kv_cache_spec.prefix_cacheable)


def _manager(cfg, scheduler):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash, resolve_kv_cache_block_sizes

    init_none_hash(sha256)
    sched_block, hash_block = resolve_kv_cache_block_sizes(scheduler, cfg)
    context = cfg.model_config.max_model_len
    m = KVCacheManager(scheduler, max_model_len=context, scheduler_block_size=sched_block,
                       hash_block_size=hash_block, max_in_flight_tokens=context, enable_caching=True)
    return m, sched_block, hash_block


def _req(rid, tokens, hash_block):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    return Request(rid, list(tokens), SamplingParams(max_tokens=1), None,
                   block_hasher=get_request_block_hasher(hash_block, sha256))


def _prefill(m, req, block):
    """Admit ``req`` (connector-path lookup as the served producer, first allocation with the hit) and prefill
    in block-aligned chunks. Returns the local hit."""
    m.new_step_starts()
    lookup = getattr(m, "get_computed_blocks_for_connector", None) or m.get_computed_blocks
    blocks, hit = lookup(req)[:2]
    prompt = req.num_tokens
    start, first = hit, True
    while start < prompt:
        end = prompt if prompt // block * block <= start else prompt // block * block
        m.new_step_starts()
        got = m.allocate_slots(req, end - start, hit if first else 0, blocks if first else None,
                               num_external_computed_tokens=0)
        assert got is not None, "allocate_slots refused"
        first = False
        req.num_computed_tokens = start = end
    return hit


def _offloading_config(scheduler, hash_block, cpu_bytes):
    """The offloading config of the scheduler's prefix-cacheable groups (tests/runner/test_qwen4_exp_host_tier
    _pp8_offloading_config, with this plan's hash block)."""
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )

    groups = tuple(
        OffloadingGroupConfig(
            tokens_per_block=scheduler.kv_cache_groups[gid].kv_cache_spec.block_size,
            layer_names=tuple(scheduler.kv_cache_groups[gid].layer_names),
            group_id=gid,
        )
        for gid in scheduler.prefix_cacheable_group_ids
    )
    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=scheduler.kv_cache_tensors[0].size // scheduler.num_blocks,
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": cpu_bytes},
        engine_id="engine",
        model=OffloadingModelConfig(name="Qwen/Qwen3.8-Flash-Next-FP8", dtype="fp8"),
        cache=OffloadingCacheConfig(tokens_per_hash=hash_block, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=0, world_size=STAGES, tp_size=1, pp_size=STAGES, pcp_size=1, dcp_size=1,
            data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )


def _scheduler(monkeypatch, scheduler_kvc, stages, hash_block, cpu_bytes=64 * GiB):
    """A real TPURaidenOffloadingScheduler on the engine core's config (test_qwen4_exp_host_tier _pp8_scheduler)."""
    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    monkeypatch.setattr(raiden_store, "_all_ranks_kv_bytes_per_block", None)
    per_key = raiden_store.record_all_ranks_kv_bytes_per_block(stages)
    vllm_config = NS(
        model_config=NS(is_hybrid=True, architecture=ARCH, model="Qwen/Qwen3.8-Flash-Next-FP8", revision=None,
                        quantization="fp8"),
        cache_config=NS(enable_prefix_caching=True, prefix_caching_hash_algo="sha256",
                        prefix_cache_retention_interval=None),
        parallel_config=NS(world_size=STAGES, decode_context_parallel_size=1, data_parallel_rank=0,
                           data_parallel_rank_local=0, cp_kv_cache_interleave_size=1,
                           pipeline_parallel_size=STAGES),
        speculative_config=None,
        kv_events_config=None,
    )
    spec = raiden_store.TPURaidenStoreOffloadingSpec(
        _offloading_config(scheduler_kvc, hash_block, cpu_bytes), vllm_config, scheduler_kvc
    )
    out(f"tier spec: per_key {per_key} capacity {spec.offload_logical_blocks_capacity} "
        f"device_block_size_factor {spec.device_block_size_factor}")
    spec._manager = make_manager(
        FakeKVCacheStore(), device_block_size_factor=spec.device_block_size_factor,
        num_blocks=spec.offload_logical_blocks_capacity, world_size=STAGES, key_namespace=spec.key_namespace,
    )
    return TPURaidenOffloadingScheduler(spec, vllm_config, scheduler_kvc)


# -- E1 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1_e1_scheduler_config_carries_the_draft_groups(monkeypatch):
    from vllm_torchtpu.core import producer_draft_cache as pdc

    cfg, layout, model_specs, model_groups, stages, scheduler = producer_plan(monkeypatch)
    for s, stage in enumerate(stages):
        _describe(f"E1 stage{s}", stage)
    _describe("E1 scheduler", scheduler)
    mtp_last = _mtp_gids(stages[-1])
    want = _expected_draft(stages)
    out(f"E1 mtp gids by name: last stage {mtp_last}, stage0 {_mtp_gids(stages[0])}, scheduler "
        f"{_mtp_gids(scheduler)}; cached draft gids (last stage) {list(want)}")
    out(f"E1 draft_group_ids: per stage {[list(pdc.draft_group_ids(st)) for st in stages]}, scheduler "
        f"{list(pdc.draft_group_ids(scheduler))}")
    # The engine core's view is stage 0's projection: every mtp group is there, with no layer name.
    assert len(mtp_last) == 3, mtp_last  # draft main KV, compressed keys, raw ring
    assert all(not scheduler.kv_cache_groups[g].layer_names for g in mtp_last)
    assert [len(g.layer_names) for g in scheduler.kv_cache_groups] == [len(g.layer_names) for g in
                                                                       stages[0].kv_cache_groups]
    assert len(want) == 2, want  # main KV + compressed keys cached; the ring is not prefix-cacheable
    for g in want:
        spec = scheduler.kv_cache_groups[g].kv_cache_spec
        assert spec.prefix_cacheable and getattr(spec, "q38_kv_bucket", None) == BUCKET, (g, type(spec).__name__)
    assert pdc.draft_group_ids(stages[-1]) == want
    assert pdc.draft_group_ids(scheduler) == want, "the engine core's config shows no cached draft group (T36r)"


# -- E2 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1_e2_kv_cache_manager_installs_the_e_state(monkeypatch):
    cfg, layout, model_specs, model_groups, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    want = _expected_draft(stages)
    try:
        m, sb, hb = _manager(cfg, scheduler)
    except ValueError as exc:
        out(f"E2 KVCacheManager refused: {str(exc)[:600]}")
        raise
    st = pdc.state_of(m)
    out(f"E2 manager: scheduler block {sb} hash block {hb} state {None if st is None else list(st.gids)} "
        f"attention groups left {len(getattr(m.coordinator, 'attention_groups', []) or [])} lines {lines}")
    assert st is not None and st.gids == want
    assert any("producer draft KV cached in groups" in x for x in lines), lines
    assert any("by bucket" in x for x in lines), lines
    left = {gid for g in m.coordinator.attention_groups for gid in g.group_ids}
    assert not left & set(want), "a draft group is still in the target hit lookup"


# -- E4 (functional, on the E2 manager) ------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1_e4_warm_request_measures_the_draft_hit(monkeypatch):
    import torch

    cfg, layout, model_specs, model_groups, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    m, sb, hb = _manager(cfg, scheduler)
    st = pdc.state_of(m)
    assert st is not None, "no E state"
    max_len = cfg.model_config.max_model_len
    shared = 2 if 3 * sb < max_len else 1
    gen = torch.Generator().manual_seed(1201)
    base = torch.randint(0, 200000, (shared * sb + 1,), generator=gen).tolist()
    extra = torch.randint(0, 200000, (min(1000, max_len - shared * sb - 2),), generator=gen).tolist()
    a = _req("a", base, hb)
    hit_a = _prefill(m, a, sb)
    out(f"E4 cold A: len {a.num_tokens} hit {hit_a} Dp {getattr(a, REQ_ATTR, None)} counters {st.counters}")
    assert hit_a == 0 and getattr(a, REQ_ATTR, None) == 0
    m.free(a)
    b = _req("b", base[: shared * sb] + extra, hb)
    hit_b = _prefill(m, b, sb)
    dl = getattr(b, pdc.LOCAL_ATTR, None)
    dp = getattr(b, REQ_ATTR, None)
    out(f"E4 warm B: len {b.num_tokens} hit {hit_b} Dl {dl} Dp {dp} counters {st.counters}")
    assert hit_b > 0, "no target hit on the warm request (harness)"
    assert dl is not None and dl >= hit_b and dp == hit_b, (hit_b, dl, dp)
    assert st.counters["holes"] == 0
    m.free(b)


# -- E3 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe1_e3_host_tier_installs_the_draft_window(monkeypatch, tier_guard, env):
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.offload import victim

    cfg, layout, model_specs, model_groups, stages, scheduler = producer_plan(monkeypatch)
    _, hb = resolve_kv_cache_block_sizes(scheduler, cfg)
    want = _expected_draft(stages)
    _tier_plan_info(stages, scheduler, env)
    for k in TIER_PLAN_KEYS:
        monkeypatch.delenv(k, raising=False)
    assert victim.host_tier_policy() == "victim"
    pdc.patch_draft_tier()
    lines = _lines(monkeypatch, pdc)
    try:
        s = _scheduler(monkeypatch, scheduler, stages, hb)
    except ValueError as exc:
        out(f"E3 scheduler refused: {str(exc)[:600]}")
        raise
    cfgs = s.config.kv_group_configs
    draft = pdc.draft_tier_config_indices(s)
    out(f"E3 scheduler: config groups {[g.group_idx for g in cfgs]} draft cfg indices {list(draft)} -> gids "
        f"{[cfgs[i].group_idx for i in draft]} lookup groups {list(s._lookup_groups)} victim "
        f"{s.__dict__.get('_victim')} lines {lines}")
    assert s.__dict__.get("_victim") is True
    assert len(want) == 2 and tuple(cfgs[i].group_idx for i in draft) == want
    assert not set(draft) & set(s._lookup_groups)
    assert any("q38 DKV-E stage 2: draft groups" in x for x in lines), lines


def _tier_plan_info(stages, scheduler, env):
    """INFO (not gating): the host tier classes of the recorded worker configs, as the connector builds them."""
    try:
        from vllm_torchtpu.models.vllm.qwen4_exp.offload import tier_group_kind
        from vllm_torchtpu.offload.tier_classes import build_tier_plan, check_served_plan

        budget = 530_000_000_000
        ratio = int(env.get("VLLM_TPU_OFFLOAD_TIER_CLASS_RATIO", "12"))
        plan = build_tier_plan(stages, list(scheduler.prefix_cacheable_group_ids), tier_group_kind, budget, ratio,
                               key_row_bytes=409_600)
        got = {c.name: (c.num_regions, c.num_workers) for c in plan.classes}
        try:
            check_served_plan(plan)
            verdict = "check_served_plan OK"
        except ValueError as exc:
            verdict = f"check_served_plan refused: {str(exc)[:300]}"
        out(f"E3 INFO tier plan classes {got} groups "
            f"{ {c.name: list(getattr(c, 'groups', ())) for c in plan.classes} } {verdict}")
    except Exception as exc:  # INFO only
        out(f"E3 INFO tier plan not built: {type(exc).__name__}: {str(exc)[:300]}")


# -- OFF -----------------------------------------------------------------------------------------------------------


def test_pe1_off_is_inert(monkeypatch, tier_guard):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    from vllm_torchtpu.core import producer_draft_cache as pdc

    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    cfg, layout, model_specs, model_groups, stages, scheduler = producer_plan(monkeypatch)
    mtp = _mtp_gids(stages[-1])
    out(f"OFF mtp gids {mtp} prefix_cacheable "
        f"{[bool(stages[-1].kv_cache_groups[g].kv_cache_spec.prefix_cacheable) for g in mtp]} draft_group_ids "
        f"scheduler {list(pdc.draft_group_ids(scheduler))} last stage {list(pdc.draft_group_ids(stages[-1]))}")
    assert len(mtp) == 3 and not any(stages[-1].kv_cache_groups[g].kv_cache_spec.prefix_cacheable for g in mtp)
    assert pdc.draft_group_ids(scheduler) == () and pdc.draft_group_ids(stages[-1]) == ()
    _unwrap_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    before = {n: getattr(KVCacheManager, n, None) for n in KVM}
    tier_before = {n: tier_guard.__dict__.get(n) for n in TIERM}
    pdc.patch_producer_draft_cache()
    pdc.patch_draft_tier()
    assert {n: getattr(KVCacheManager, n, None) for n in KVM} == before, "a flag-off engine got the E patch"
    assert {n: tier_guard.__dict__.get(n) for n in TIERM} == tier_before, "a flag-off engine got the tier patch"
    m, sb, hb = _manager(cfg, scheduler)
    assert pdc.state_of(m) is None
    for k in TIER_PLAN_KEYS:
        monkeypatch.delenv(k, raising=False)
    _, hb = resolve_kv_cache_block_sizes(scheduler, cfg)
    s = _scheduler(monkeypatch, scheduler, stages, hb)
    assert pdc.draft_tier_config_indices(s) == ()
    assert not any("DKV-E" in x for x in lines), lines
    out(f"OFF inert: no state, no tier draft, lines {lines}")


# == P-E3 (B1-CLIMB-2): b1's own decode lands the producer's draft rows; the decode-leg gate ======================

MUT = os.environ.get("PE3_MUT", "")


@pytest.fixture(autouse=True)
def mutant(monkeypatch):
    """The kit's code mutants (PE3_MUT); none by default."""
    if not MUT:
        return
    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

    if MUT == "onebound":  # the decode ignores the producer's draft end inside the gap split
        orig = st._DraftGap.__init__

        def init(self, end, start=0):
            orig(self, end, 0)

        monkeypatch.setattr(st._DraftGap, "__init__", init)
    elif MUT == "nostart":  # the reservation's draft end never reaches the repack
        monkeypatch.setattr(st.StagedConsumer, "draft_cached_start", lambda self, uuid: 0)
    elif MUT == "nogate":  # the producer patches install on every engine with the flag
        monkeypatch.setattr(pdc, "producer_config", lambda kv_cache_config: True)
    else:
        raise AssertionError(f"unknown PE3_MUT {MUT!r}")
    out(f"mutant PE3_MUT={MUT}")


def _st():
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as st

    return st


def _geo(name):
    """The fast-admit test's SMALL and SERVED routed geometries (tests/runner/test_qwen4_exp_pd_fast_admit)."""
    rt = _st().pd_route
    if name == "small":
        return dict(geo=rt.RouteGeometry(tp=4, dcp=2, dst_block=128, src_block=320, ratio=4, ssm_rows_src=8,
                                         conv_rows_src=8, ssm_rows_dst=2, stage_rows=2),
                    fa=[1, 3], layers=5, kv_heads=2, slots=2, pages=1 << 15, shape=(256, 256, 4), state_entries=2,
                    big=2049)
    return dict(geo=rt.RouteGeometry(tp=8, dcp=4, dst_block=512, src_block=3200, ratio=4, ssm_rows_src=3072,
                                     conv_rows_src=128, ssm_rows_dst=384),
                fa=[3 + 4 * i for i in range(12)], layers=48, kv_heads=2, slots=4, pages=65536,
                shape=(16384, 16384, 36), state_entries=4, big=95_000)


def _owners(spec):
    names = []
    for i in range(spec["layers"]):
        if i in spec["fa"]:
            p = f"model.layers.{i}.self_attn"
            names += [p, p + ".compressed_k", p + ".raw_ring"]
        else:
            names.append(f"model.layers.{i}.linear_attn")
    names.append("model.ple")
    p = "mtp.layers.0.self_attn"
    return names + [p, p + ".compressed_k", p + ".raw_ring"]


def _consumer(spec, fast, rank=0):
    """b1's StagedConsumer at a routed geometry with the MTP draft's owners: the fast-admit test's assembly
    (tests/runner/test_qwen4_exp_pd_fast_admit.consumer, mtp=True), on the b1 module, draft KV on."""
    import torch

    st = _st()
    g = spec["geo"]
    c = object.__new__(st.StagedConsumer)
    c._fast_admit = fast
    c.route, c.ratio, c.dst_block, c.src_block = g, g.ratio, g.dst_block, g.src_block
    c.rank = st.RankSlice(tp_size=g.tp, tp_rank=rank, num_kv_heads=spec["kv_heads"], main_dcp=g.dcp)
    names = _owners(spec)
    c.src_groups = [
        NS(page_count=lambda n, k=st.owner_kind(name): (
            0 if n == 0 else -(-n // g.src_block) if k in ("main", "compressed") else 1))
        for name in names
    ]
    c._src_owner = {n: i for i, n in enumerate(names)}
    c.manifest = NS(pools=[NS(layer_name=n, tag=f"t{i}") for i, n in enumerate(names)])
    c.shared = None
    c.landing = None
    free = torch.ones(spec["pages"], dtype=torch.int32)
    free[0] = 0
    c.free = free
    c.reservations, c.skips, c.tokens = {}, {}, {}
    dst_owner, dst_compressed, gi = {}, {}, 0
    for n in names:
        if st.owner_kind(n) != "compressed":
            dst_owner[n] = gi
            gi += 1
    owner_gi = 0
    for j, n in enumerate(x for x in names if st.owner_kind(x) == "compressed"):
        if j % spec["slots"] == 0:
            owner_gi = gi
            gi += 1
        dst_compressed[n] = (owner_gi, (j % spec["slots"]) * (g.dst_block // (2 * g.ratio)))
    c._dst_owner, c._dst_compressed = dst_owner, dst_compressed
    c._gdn_names = [n for n in dst_owner if st.owner_kind(n) == "gdn"]
    c._state_entry = 0
    c._repack_shape = spec["shape"]
    c._split_gdn = 0 < len(c._gdn_names) <= c._repack_shape[2]
    c._zero_draft = {}
    c.n_dst_groups = gi
    c.draft_kv = True
    return c


def _dst_tables(c, spec, num_tokens, seed=0):
    import numpy as np

    st = _st()
    g = spec["geo"]
    kinds = {gi: st.owner_kind(n) for n, gi in c._dst_owner.items()}
    ids = np.random.default_rng(seed).permutation(np.arange(1, 1_000_000))
    out_, cur = [], 0
    for gi in range(c.n_dst_groups):
        kind = kinds.get(gi, "compressed")
        if kind == "compressed":
            k = -(-num_tokens // g.dst_block)
        elif kind == "main":
            k = -(-num_tokens // (g.dcp * g.dst_block))
        else:
            k = spec["state_entries"]
        out_.append([int(x) for x in ids[cur:cur + k]])
        cur += k
    return out_


def _loads(spec):
    """(tokens, prefix) cases (the fast-admit test's loads): full, prefix-aware, short."""
    import numpy as np

    g = spec["geo"]
    q = int(np.lcm.reduce([g.dcp * g.dst_block, 2 * g.ratio * g.stage_rows, g.dcp * g.stage_rows]))
    big = spec["big"]
    return [(big, 0), (big, (big // q - 1) * q), (big // 2 + 1, q), (3 * q + 7, 2 * q)]


def _zero_set(arrs):
    """Destination rows the plan zero-fills: copy rows from staging row 0 (the never-reserved null page)."""
    import numpy as np

    cs, cd = np.asarray(arrs[2]), np.asarray(arrs[3])
    return set(cd[cs == 0].tolist())


# -- D1 ------------------------------------------------------------------------------------------------------------


def test_pe3_d1_draft_gap_two_bound_split():
    import numpy as np

    st = _st()
    t = np.arange(0, 64, dtype=np.int64)
    s = np.arange(1000, 1064, dtype=np.int64)
    d = np.arange(5000, 5064, dtype=np.int64)
    name = "mtp.layers.0.self_attn"
    for end, start in ((40, 0), (40, 16), (40, 40), (40, 60), (0, 16)):
        one, two = st._DraftGap(end), st._DraftGap(end, start)
        s1, d1 = one.split(name, s, d, lambda: t)
        s2, d2 = two.split(name, s, d, lambda: t)
        zero = (t >= start) & (t < end) if end > 0 else np.zeros(len(t), bool)
        z2 = np.concatenate(two.zero_rows) if two.zero_rows else np.zeros(0, np.int64)
        out(f"D1 end {end} start {start}: zeroed {two.zeroed} cached {two.cached} landed {two.landed}")
        assert np.array_equal(z2, d[zero]) and np.array_equal(d2, d[~zero]) and np.array_equal(s2, s[~zero])
        assert two.zeroed == int(zero.sum()) and two.landed == len(d) - int(zero.sum())
        assert two.cached == (int((t < min(start, end)).sum()) if end > 0 else 0)
        if start == 0:
            z1 = np.concatenate(one.zero_rows) if one.zero_rows else np.zeros(0, np.int64)
            assert np.array_equal(z1, z2) and np.array_equal(d1, d2) and np.array_equal(s1, s2)
            assert (one.landed, one.zeroed, two.cached) == (two.landed, two.zeroed, 0)
    target = st._DraftGap(40, 16)
    s3, d3 = target.split("model.layers.3.self_attn", s, d, lambda: t)
    assert s3 is s and d3 is d and (target.zeroed, target.cached, target.landed) == (0, 0, 0)


# -- D2 ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("geo", ["small", "served"])
def test_pe3_d2_routed_indices_two_bound(geo, monkeypatch):
    import numpy as np

    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo(geo)
    g = spec["geo"]
    span = 2 * g.ratio
    checked = 0
    for rank in (0, g.tp - 1):
        ref, fast = _consumer(spec, False, rank), _consumer(spec, True, rank)
        for k, (n, skip) in enumerate(_loads(spec)):
            tables = _dst_tables(ref, spec, n, seed=k)
            assert ref.reserve(7, n, skip_tokens=skip) and fast.reserve(7, n, skip_tokens=skip)
            assert ref.reservations[7] == fast.reservations[7]
            pages = ref.reservations[7]

            def plan(hp, dp):
                got = []
                for c in (ref, fast):
                    arrs = c.indices(pages, tables, n, skip, draft_zero_until=hp, draft_cached_until=dp)
                    got.append((arrs, c.last_draft_rows, int(getattr(c, "last_draft_cached", 0))))
                (ra, rr, rc), (fa, fr, fc) = got
                for a, b in zip(ra, fa):
                    np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
                assert rr == fr and rc == fc, (rr, fr, rc, fc)
                return ra, rr, rc

            for hp in (n, skip + max(span, (n - skip) // 2 // span * span)):
                if hp <= skip + 2 * span or hp > n:
                    continue
                base, (l1, z1), c1 = plan(hp, 0)
                zset1 = _zero_set(base)
                assert c1 == 0 and z1 > 0 and 0 < len(zset1) <= z1
                # Dp <= skip: the one-bound split byte for byte.
                for dp in sorted({max(0, skip - span), skip}):
                    arrs, rows, cached = plan(hp, dp)
                    for a, b in zip(base, arrs):
                        np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
                    assert rows == (l1, z1) and cached == 0
                # Dp >= Hp: nothing zero-filled; every draft row of [skip, Hp) lands as cached.
                for dp in (hp, n):
                    arrs, rows, cached = plan(hp, dp)
                    assert not _zero_set(arrs) and rows == (l1 + z1, 0) and cached == z1, (rows, cached)
                # skip < Dp < Hp: zero-fills exactly one-bound(Hp) minus one-bound(Dp).
                dp = skip + max(span, (hp - skip) // 2 // span * span)
                if skip < dp < hp:
                    dbase, (ld, zd), _ = plan(dp, 0)
                    arrs, rows, cached = plan(hp, dp)
                    zset = _zero_set(arrs)
                    out(f"D2 {geo} rank {rank} n {n} skip {skip} Hp {hp} Dp {dp}: one-bound zeroed {z1} "
                        f"two-bound zeroed {rows[1]} cached {cached} (one-bound to Dp {zd})")
                    assert zset == zset1 - _zero_set(dbase)
                    assert rows == (l1 + zd, z1 - zd) and cached == zd and 0 < zd < z1
                    checked += 1
            ref.release(7)
            fast.release(7)
    assert checked >= 2, checked


# -- D3 ------------------------------------------------------------------------------------------------------------


def test_pe3_d3_reservation_and_worker_carry_the_draft_end(monkeypatch):
    import torch

    from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import Qwen4ExpRaidenWorker

    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    c = _consumer(_geo("small"), True)
    assert c.reserve(5, 2049, draft_zero_until=1600, draft_cached_until=800)
    assert (c.draft_zero_end(5, 2049), c.draft_cached_start(5)) == (1600, 800)
    c.draft_kv = False
    assert c.draft_cached_start(5) == 0  # QWEN4_EXP_PD_DRAFT_KV off: no draft rows at all
    c.draft_kv = True
    c.release(5)
    assert c.draft_cached_start(5) == 0 and 5 not in c.__dict__.get("draft_cached", {})
    assert c.reserve(6, 2049, draft_zero_until=1600) and c.draft_cached_start(6) == 0
    calls = []

    class Staging:
        pages = 4
        free = None
        reservations, skips, tokens = {}, {}, {}

        def reserve(self, uuid, num_tokens, tp_group=None, **kwargs):
            calls.append((uuid, kwargs.get("draft_zero_until"), kwargs.get("draft_cached_until")))
            return True

    worker = object.__new__(Qwen4ExpRaidenWorker)
    worker._staging = staging = Staging()
    meta = NS(uuid=7, num_tokens=20000, skip_tokens=2048, src_cached_tokens=9600, src_draft_tokens=6400)
    assert worker._stage3_reserve_destination("d7", meta, None)
    assert worker._stage3_reserve_destination_reduced(meta, reduced_free=None)
    out(f"D3 worker reserve calls {calls}")
    assert calls == [(7, 9600, 6400), (7, 9600, 6400)]
    staging.free = torch.ones(4, dtype=torch.int32)
    staging.draft_zero, staging.draft_cached = {7: 9600}, {7: 6400}
    saved = worker._stage3_admission_snapshot()
    staging.draft_zero[8], staging.draft_cached[8] = 3200, 1600
    worker._stage3_admission_restore(saved)
    assert staging.draft_zero == {7: 9600} and staging.draft_cached == {7: 6400}


# -- D4 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe3_d4_plan_repack_and_ahead_pass_the_draft_end(monkeypatch):
    st = _st()
    monkeypatch.setattr(st, "quarantine_steps", lambda: 0)
    spec = _geo("small")
    n, skip, hp, dp = 2049, 0, 1600, 800
    tables = _dst_tables(_consumer(spec, True), spec, n, seed=3)
    one = _consumer(spec, True)
    assert one.reserve(9, n, skip_tokens=skip)
    one.indices(one.reservations[9], tables, n, skip, draft_zero_until=dp)
    want = one.last_draft_rows[1]  # the draft rows of [skip, Dp): they land from the producer now
    assert want > 0
    c = _consumer(spec, True)
    assert c.reserve(9, n, skip_tokens=skip, draft_zero_until=hp, draft_cached_until=dp)
    c.plan_repack(9, tables, n)
    stats = c.draft_cache_stats()
    out(f"D4 plan_repack: last_draft_rows {c.last_draft_rows} cached {getattr(c, 'last_draft_cached', None)} "
        f"want {want} draft cache stats {stats} draft stats {c.draft_stats()}")
    assert c.last_draft_cached == want
    assert stats == dict(loads=1, cached_loads=1, rows_cached=want, dp_minus_hd=dp - skip)
    a = _consumer(spec, True)
    assert a.reserve(9, n, skip_tokens=skip, draft_zero_until=hp, draft_cached_until=dp)
    a.last_draft_cached = -1
    planned = a.plan_repack_ahead(9, tables, n)
    assert a.last_draft_cached == -1 and planned.draft_cached == want  # left as it was; carried in the plan
    a.run_repack = lambda plan: None  # no device work on CPU
    a._verify_due = lambda skip: False
    a.repack_planned(9, tables, n, planned)
    out(f"D4 ahead: planned.draft_cached {planned.draft_cached} stats {a.draft_cache_stats()}")
    assert a.last_draft_cached == want and a.draft_cache_stats()["rows_cached"] == want


# -- D5 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe3_d5_scheduler_publishes_the_draft_end():
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pc

    st = _st()
    params = {st.PRODUCER_HIT_PARAM: 9600, st.PRODUCER_DRAFT_HIT_PARAM: 6400}
    assert st.published_draft_tokens(params) == 6400
    assert st.published_draft_tokens({st.PRODUCER_HIT_PARAM: 3000, st.PRODUCER_DRAFT_HIT_PARAM: 6400}) == 3000
    assert st.published_draft_tokens({st.PRODUCER_HIT_PARAM: 9600}) == 0
    meta = NS(src_cached_tokens=0, src_draft_tokens=0)
    conn = object.__new__(pc.Qwen4ExpRaidenConnector)
    conn.connector_scheduler = NS(reqs_to_load={"r1": meta})
    conn._carry_producer_hit(NS(request_id="r1", kv_transfer_params=params))
    out(f"D5 meta: src_cached_tokens {meta.src_cached_tokens} src_draft_tokens {meta.src_draft_tokens}")
    assert (meta.src_cached_tokens, meta.src_draft_tokens) == (9600, 6400)


# -- G1 / G2 -------------------------------------------------------------------------------------------------------


def _small_manager(draft):
    """The DKV-E fail-closed suite's producer-shaped hybrid manager (tests/core/test_q38_dkve_b1_failclosed._manager):
    ``draft`` = the mtp groups' spec: 'plain' (a decode's own MTP specs: no F2 bucket) or 'noncache' (the bucketed
    non-prefix-cacheable type: a producer whose draft cannot be cached)."""
    import torch
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

    from vllm_torchtpu.models.vllm.qwen4_exp import config as qc

    init_none_hash(sha256)
    b = 16
    main = FullAttentionSpec(block_size=b, num_kv_heads=1, head_size=64, dtype=torch.float32)
    keys = FullAttentionSpec(block_size=b, num_kv_heads=1, head_size=32, dtype=torch.float32)
    state = MambaSpec(block_size=b, shapes=((1, 64),), dtypes=(torch.float32,), mamba_cache_mode="align",
                      page_size_padded=main.page_size_bytes)
    wrap = {"noncache": qc.non_prefix_cacheable, "plain": lambda s: s}[draft]
    groups = [
        KVCacheGroupSpec(["model.layers.0.linear_attn"], state),
        KVCacheGroupSpec(["model.layers.3.self_attn"], main),
        KVCacheGroupSpec(["model.layers.3.self_attn.compressed_k"], keys),
        KVCacheGroupSpec(["mtp.layers.48.self_attn"], wrap(main)),
        KVCacheGroupSpec(["mtp.layers.48.self_attn.compressed_k"], wrap(keys)),
    ]
    config = KVCacheConfig(num_blocks=96, kv_cache_tensors=[], kv_cache_groups=groups, prefix_cache_retention_interval=0)
    return KVCacheManager(config, max_model_len=4096, scheduler_block_size=b, hash_block_size=b, enable_caching=True)


@pytest.mark.usefixtures("flag")
def test_pe3_g1_decode_leg_installs_nothing_producer_still_refuses(monkeypatch):
    pdc = _patched_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    m = _small_manager("plain")
    stub = NS(config=NS(kv_group_configs=()), _lookup_groups=(0, 1))
    pdc._install_tier(stub, m.kv_cache_config)
    out(f"G1 decode leg: state {pdc.state_of(m)} tier {pdc.draft_tier_config_indices(stub)} lines {lines}")
    assert pdc.state_of(m) is None and pdc.draft_tier_config_indices(stub) == ()
    assert stub._lookup_groups == (0, 1)
    assert any("no F2 draft bucket" in x and "decode leg" in x for x in lines), lines
    assert any("stage 2: no F2 draft bucket" in x for x in lines), lines
    with pytest.raises(ValueError, match="no cached draft groups") as ei:
        _small_manager("noncache")
    out(f"G1 producer without a cacheable draft: {str(ei.value)[:300]}")


@pytest.mark.usefixtures("flag")
def test_pe3_g2_connector_admits_the_producer_and_the_staged_decode_only(monkeypatch, env):
    from tests.distributed.test_qwen4_exp_pd_draft_kv import build_connector, connector_config

    for k in env:  # the h0 producer env is not the connector test's engine; keep only the F2 flag
        if k != "QWEN4_EXP_PD_DRAFT_KV":
            monkeypatch.delenv(k, raising=False)
    build_connector(connector_config())  # the F2 producer: PP8 TP1, MTP K=1
    build_connector(connector_config(k=3, tp=8, pp=1, producer=False))  # b1's staged MTP decode leg
    cfg = connector_config()
    cfg.speculative_config = None  # a PP producer without MTP: neither leg
    with pytest.raises(ValueError, match="neither the F2 producer") as ei:
        build_connector(cfg)
    out(f"G2 neither: {str(ei.value)[:200]}")
