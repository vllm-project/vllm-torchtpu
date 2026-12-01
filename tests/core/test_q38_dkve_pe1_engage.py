# SPDX-License-Identifier: Apache-2.0
"""P-E1 (DKVE-2, fix E): E engages on the served b3 producer's ENGINE-CORE config (Q38_FORM=b3, CPU).

T36r (E ON, 64e2d2a8d1) published Dp = 0 on every load, and no prefix lookup carried a draft key: the E state and
the draft tier were never installed in the engine core. Cause (code read, vLLM v0.31.0): the engine core plans the
scheduler from ``generate_scheduler_kv_cache_config``, a deep copy of ``kv_cache_configs[0]``, worker 0's config.
Under PP that worker is stage 0, and ``_project_kv_cache_groups_to_worker`` keeps every group but filters its
layer names to the worker's own layers. The MTP draft lives on the last stage, so on the engine core the draft
groups keep their bucketed spec but name no layer, and a names-based ``draft_group_ids`` finds none.

These rows build that config the way the engine does, from the served producer's parameters (FP4-A prefill,
params file md5 b015c90e: PP8 TP1, partition 6,6,6,6,6,6,7,5, prefix caching, MTP draft KV, Raiden host tier
with the victim policy, divergent hits, EAGLE drop off; every PREFILL_EXTRA_SERVER_ENV key is applied), with
QWEN4_EXP_PD_DRAFT_CACHE=1:

- E1: per-stage worker configs + the scheduler config; the draft groups are prefix-cacheable, carry the F2 bucket,
  and ``draft_group_ids`` finds them on the scheduler config (the engine core's view).
- E2: a real KVCacheManager on the scheduler config installs the E state (H1 silent).
- E3: a real TPURaidenOffloadingScheduler on the scheduler config installs the draft tier (H4 silent, victim).
  The tier plan of the recorded worker configs is printed (INFO, not gating).
- E4: a cold request then a warm one on the E2 manager: the warm one measures Dl > 0 and Dp == Hp > 0.
- OFF: with the flag off the draft is non-prefix-cacheable everywhere, no patch installs, nothing changes.

DKVE2_PARAMS = path of the FP4-A params file (required). DKVE2_FORCE_FLAG_OFF=1 is the kit's FLAGOFF mutant: the
flag-on rows run with the flag off and must fail.
"""

import hashlib
import inspect
import os
from types import SimpleNamespace as NS

import pytest

PARAMS_MD5 = "b015c90e0ab692af87d7d9c61020fe38"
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
FLAG_ON = os.environ.get("DKVE2_FORCE_FLAG_OFF", "") != "1"


def out(msg):
    print(f"DKVE2 {msg}")


def fp4a_params():
    """KEY -> VALUE of the FP4-A params file, md5-pinned."""
    path = os.environ.get("DKVE2_PARAMS", "")
    assert path and os.path.isfile(path), f"DKVE2_PARAMS not a file: {path!r}"
    raw = open(path, "rb").read()
    assert hashlib.md5(raw).hexdigest() == PARAMS_MD5, "FP4-A params file md5 mismatch"
    params = {}
    for line in raw.decode().split("\n"):
        if "=" in line and line[:1].isupper():
            key, value = line.split("=", 1)
            params[key] = value
    return params


def producer_env():
    """The FP4-A prefill engine's environment (applied keys) and the facts the config takes from the params."""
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
    """Restore TPURaidenOffloadingScheduler's own methods after a test (patch_draft_tier sets them on the class)."""
    from vllm_torchtpu.offload import victim
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler as tcls

    saved = {n: tcls.__dict__.get(n) for n in TIERM}
    victim.deactivate()
    yield tcls
    victim.deactivate()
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
