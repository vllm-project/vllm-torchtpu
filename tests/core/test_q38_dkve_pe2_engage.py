# SPDX-License-Identifier: Apache-2.0
"""P-E2 (DKVE-3, fix E): the q38f F2 producer caches its MTP draft KV (Q38_FORM=q38f, CPU).

Fix E (QWEN4_EXP_PD_DRAFT_CACHE) was built on the b3 producer; P-E1 (j-d61cde54) proved it engages on the b3
engine core's PP-projected config. P-E2 ports the producer half to the q38f form (the X curve's producer, F12 / F16):
config.draft_cacheable_bucketed + check_draft_cache_config (no divergent-hits requirement, main ruling 12-01),
core/producer_draft_cache.py (b3 copy with P-E1's spec-based draft_group_ids and a role gate: nothing installs on a
q38f decode, whose draft specs carry no F2 bucket), the draft exclusion in the unconditional q38f divergent patch,
patch_registry stage 1 / stage 2, and the pd_connector producer side (records Dp, publishes it beside Hp).

These rows build the served X producer's plan the way the engine does, from F12's prefill parameters (params file
x_c48fp4.txt md5 304b5c2c: PP8 TP1, partition 4,5,7,7,7,7,7,4, prefix caching, MTP draft KV, Raiden host tier with
the victim policy, EAGLE drop off; every PREFILL_EXTRA_SERVER_ENV key is applied except QWEN4_EXP_PD_DRAFT_HOLD,
which E refuses: v1 runs E with F2-HOLD off on both legs, main ruling 12-01), with QWEN4_EXP_PD_DRAFT_CACHE=1:

- E1: per-stage worker configs + the scheduler config (stage 0's projection); the draft groups are prefix-cacheable,
  carry the F2 bucket, and draft_group_ids finds them on the scheduler config.
- E2: a real KVCacheManager on the scheduler config installs the E state (H1 silent); the draft leaves the hit lookup.
- E3: a real TPURaidenOffloadingScheduler (victim) on the scheduler config installs the draft tier (H4 silent).
- E4: cold then warm request on the served lookup path (get_computed_blocks): the warm one measures Dl > 0, Dp == Hp.
- OFF: flag off: the draft is non-prefix-cacheable, no patch installs, nothing changes.
- HOLD: flag on with QWEN4_EXP_PD_DRAFT_HOLD=1 is refused at parse and at plan.
- INV1: the target hit is today's (E off) on both lookup paths (get_computed_blocks, the X producer's: its connector
  reports divergent hits only on a consumer; get_computed_blocks_for_connector, the unconditional divergent patch),
  with a draft shorter than the target (a forced hole); the draft run is filled and measured (Dp == Dl < Hp).
- ROLE: a decode leg's view (the plan with every F2-bucketed spec replaced by its plain base type, as a q38f decode
  builds its draft specs) with the flag on: no E state, no draft tier, no raise (the role gate).
- EVICT: the q38f retention patch frees the draft block after the target blocks at every position (draft-last
  eviction, design s2.3).
- PUB: the q38f producer connector refuses an unmeasured request (H3), records a measured Dp and publishes
  PRODUCER_DRAFT_HIT_PARAM = min(Dp, Hp, num_tokens) beside Hp.

DKVE3_PARAMS = path of the F12 params file (required). DKVE3_FORCE_FLAG_OFF=1 is the kit's FLAGOFF mutant.
"""

import hashlib
import inspect
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

PARAMS_MD5 = "304b5c2c15400a383b53eebfda5ee7a2"
STAGES = 8
NUM_BLOCKS = 64
GiB = 1024**3
ARCH = "Qwen4ExpForConditionalGeneration"
BUCKET = "q38-f2-producer-draft"
BASE_ENV = {
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1", "QWEN4_EXP_PACK_COMPRESSED_K": "0", "QWEN4_EXP_PACK_MAIN_KV": "0",
    "TPU_KV_RESHARD_TRANSPORT": "raiden", "TPU_RAIDEN_POOL_TAGS_PER_LAYER": "1", "TPU_RAIDEN_QWEN35_ADMISSION": "0",
    "TPU_RAIDEN_KIMIK3_ADMISSION": "0", "TPU_RAIDEN_GLM_ADMISSION": "0", "TPU_RAIDEN_DSV4_ADMISSION": "0",
    "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION": "1", "VLLM_TPU_MAMBA_DECODE_CHECKPOINT": "1",
}
ENV_DEL = ("QWEN4_EXP_PD_ZERO_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", "VLLM_TPU_KV_DECODE_FAST_PATH",
           "VLLM_TPU_QSA_MAIN_KV_DCP", "VLLM_TPU_QSA_MTP_KV_DCP", "QWEN4_EXP_PD_SYNC_REPACK",
           "QWEN4_EXP_PD_DIVERGENT_HITS", "QWEN4_EXP_PD_SHARED_COMPRESSED", "QWEN4_EXP_PD_DRAFT_HOLD",
           "QWEN4_EXP_PD_DRAFT_CACHE", "VLLM_TPU_OFFLOAD_TIER_X2", "VLLM_TPU_OFFLOAD_DIVERGENT_HITS")
SKIP_KEYS = ("LIBTPU_INIT_ARGS", "JAX_ENABLE_COMPILATION_CACHE", "CDK_CC_STAGE_DIR", "TPU_STDERR_LOG_LEVEL", "Q38_FORM",
             "QWEN4_EXP_PD_DRAFT_HOLD")
KVM = ("__init__", "get_computed_blocks", "get_computed_blocks_for_connector", "allocate_slots", "free",
       "pop_blocks_for_free")
TIERM = ("__init__", "_lookup", "update_state_after_alloc")
REQ_ATTR = "_q38_producer_draft_hit"
FLAG_ON = os.environ.get("DKVE3_FORCE_FLAG_OFF", "") != "1"


def out(msg):
    print(f"DKVE3 {msg}")


def f12_params():
    path = os.environ.get("DKVE3_PARAMS", "")
    assert path and os.path.isfile(path), f"DKVE3_PARAMS not a file: {path!r}"
    raw = open(path, "rb").read()
    assert hashlib.md5(raw).hexdigest() == PARAMS_MD5, "F12 params file md5 mismatch"
    params = {}
    for line in raw.decode().split("\n"):
        if "=" in line and line[:1].isupper():
            key, value = line.split("=", 1)
            params[key] = value
    return params


def producer_env():
    p = f12_params()
    assert p["PIPELINE_PARALLEL_SIZE_PREFILL"] == "8" and p["PREFILL_ENABLE_PREFIX_CACHING"] == "true"
    assert p["PREFILL_MTP_DRAFT_KV"] == "true"
    env, held = {}, None
    for item in p["PREFILL_EXTRA_SERVER_ENV"].split(","):
        key, value = item.split("=", 1)
        if key == "QWEN4_EXP_PD_DRAFT_HOLD":
            held = value
        if key not in SKIP_KEYS:
            env[key] = value
    assert held == "1", "F12's producer runs F2-HOLD (the posted form); E v1 runs it off"
    assert env.get("QWEN4_EXP_HOST_TIER_POLICY") == "victim"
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


def _flag_on(monkeypatch):
    if FLAG_ON:
        monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    else:
        monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)


@pytest.fixture
def flag(monkeypatch):
    _flag_on(monkeypatch)
    out(f"flag QWEN4_EXP_PD_DRAFT_CACHE={'1' if FLAG_ON else 'unset (FLAGOFF mutant)'}")


@pytest.fixture
def tier_guard(monkeypatch):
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


def _patched_kvm(monkeypatch, e=True):
    """The served X producer's KVCacheManager patches (q38f registry order): retention, divergent hits, then E."""
    from vllm_torchtpu.core import divergent_hybrid_hits as dh
    from vllm_torchtpu.core import mamba_checkpoint_retention as mcr

    _unwrap_kvm(monkeypatch)
    mcr.patch_mamba_checkpoint_retention()
    dh.patch_divergent_hybrid_hits()
    if not e:
        return None
    from vllm_torchtpu.core import producer_draft_cache as pdc

    pdc.patch_producer_draft_cache()
    return pdc


def _lines(monkeypatch, pdc):
    got = []

    def info(fmt, *args, **kwargs):
        got.append(str(fmt) % args if args else str(fmt))

    monkeypatch.setattr(pdc.logger, "info", info)
    return got


# -- the served X producer's per-stage plans and the engine core's scheduler config --------------------------------


def producer_plan(monkeypatch):
    """(cfg, stages, scheduler config): vLLM's planner path (merge -> groups -> per-worker projection -> per-worker
    config -> generate_scheduler_kv_cache_config) on the PP8 producer (P-E1 harness, credited)."""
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
    low = min(st.num_blocks for st in stages)
    stages = [
        st if st.num_blocks == low else get_kv_cache_config_from_groups(
            cfg, st.kv_cache_groups, low * _get_kv_cache_bytes_per_block(st.kv_cache_groups))
        for st in stages
    ]
    scheduler = generate_scheduler_kv_cache_config(stages)
    out(f"plan: block {block} layers {num_layers} partition "
        f"{os.environ.get('VLLM_PP_LAYER_PARTITION')} stage ranges "
        f"{[get_pp_indices(num_layers, s, STAGES) for s in range(STAGES)]} groups {len(model_groups)}")
    return cfg, stages, scheduler


def _mtp_gids(config):
    return [g for g, grp in enumerate(config.kv_cache_groups)
            if grp.layer_names and all(n.startswith("mtp.") for n in grp.layer_names)]


def _describe(tag, config):
    rows = []
    for g, grp in enumerate(config.kv_cache_groups):
        spec = grp.kv_cache_spec
        rows.append(f"{g}:{type(spec).__name__}/n{len(grp.layer_names)}/pc{int(bool(spec.prefix_cacheable))}/"
                    f"{getattr(spec, 'q38_kv_bucket', None) or '-'}")
    out(f"{tag}: " + " ".join(rows))


def _expected_draft(stages):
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


def _lookup(m, req, path):
    if path == "connector":
        return m.get_computed_blocks_for_connector(req)
    return m.get_computed_blocks(req)


def _prefill(m, req, block, path="served", after_first=None):
    """Admit ``req`` (lookup on ``path``; the first allocation carries the hit) and prefill in chunks of ONE block
    (the last chunk takes the remainder). after_first(req) runs after the first chunk. Returns (hit, blocks)."""
    m.new_step_starts()
    blocks, hit = _lookup(m, req, path)[:2]
    prompt = req.num_tokens
    start, first = hit, True
    while start < prompt:
        end = min(prompt, (start // block + 1) * block)
        m.new_step_starts()
        got = m.allocate_slots(req, end - start, hit if first else 0, blocks if first else None,
                               num_external_computed_tokens=0)
        assert got is not None, "allocate_slots refused"
        if first and after_first is not None:
            after_first(req)
        first = False
        req.num_computed_tokens = start = end
    return hit, blocks


def _tokens(cfg, sb, seed):
    import torch

    max_len = cfg.model_config.max_model_len
    shared = 2 if 3 * sb < max_len else 1
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 200000, (shared * sb + 1,), generator=gen).tolist()
    extra = torch.randint(0, 200000, (min(1000, max_len - shared * sb - 2),), generator=gen).tolist()
    return shared, base, base[: shared * sb] + extra


def _long(cfg, scheduler):
    """cfg with max_model_len raised to 4 scheduler blocks (after planning; the manager and the token builder read
    it), so a request can share two whole blocks."""
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    sb, _ = resolve_kv_cache_block_sizes(scheduler, cfg)
    cfg.model_config.max_model_len = max(int(cfg.model_config.max_model_len), 4 * sb)
    return cfg


def _strip_bucket(config):
    """A decode leg's view of the plan: every F2-bucketed spec type replaced by its plain base type (a q38f decode
    builds plain draft specs: native_cache_specs makes them cacheable, no bucket)."""
    import copy
    import dataclasses

    new = copy.deepcopy(config)
    groups = []
    for grp in new.kv_cache_groups:
        spec = grp.kv_cache_spec
        if getattr(type(spec), "q38_kv_bucket", None):
            base = next(c for c in type(spec).__mro__[1:] if "q38_kv_bucket" not in c.__dict__)
            spec = base(**{f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.init})
        groups.append(dataclasses.replace(grp, kv_cache_spec=spec))
    try:
        new.kv_cache_groups = groups
    except dataclasses.FrozenInstanceError:
        new = dataclasses.replace(new, kv_cache_groups=groups)
    return new


def _offloading_config(scheduler, hash_block, cpu_bytes):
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


def _scheduler(monkeypatch, scheduler_kvc, stages, hash_block, cpu_bytes=224_000_000_000):
    """A real q38f TPURaidenOffloadingScheduler on the engine core's config (F12's cpu_bytes_to_use 224e9)."""
    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager
    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    monkeypatch.setattr(raiden_store, "_all_ranks_kv_bytes_per_block", None)
    raiden_store.record_all_ranks_kv_bytes_per_block(stages)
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
    out(f"tier spec: capacity {spec.offload_logical_blocks_capacity} factor {spec.device_block_size_factor}")
    spec._manager = make_manager(
        FakeKVCacheStore(), device_block_size_factor=spec.device_block_size_factor,
        num_blocks=spec.offload_logical_blocks_capacity, world_size=STAGES, key_namespace=spec.key_namespace,
    )
    return TPURaidenOffloadingScheduler(spec, vllm_config, scheduler_kvc)


# -- E1 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_e1_scheduler_config_carries_the_draft_groups(monkeypatch):
    from vllm_torchtpu.core import producer_draft_cache as pdc

    cfg, stages, scheduler = producer_plan(monkeypatch)
    _describe("E1 last stage", stages[-1])
    _describe("E1 scheduler", scheduler)
    mtp_last = _mtp_gids(stages[-1])
    want = _expected_draft(stages)
    out(f"E1 mtp gids last {mtp_last} scheduler {_mtp_gids(scheduler)}; cached draft gids {list(want)}; "
        f"draft_group_ids scheduler {list(pdc.draft_group_ids(scheduler))}")
    assert len(mtp_last) == 3, mtp_last  # draft main KV, compressed keys, raw ring
    assert all(not scheduler.kv_cache_groups[g].layer_names for g in mtp_last)
    assert len(want) == 2, want
    for g in want:
        spec = scheduler.kv_cache_groups[g].kv_cache_spec
        assert spec.prefix_cacheable and getattr(spec, "q38_kv_bucket", None) == BUCKET, (g, type(spec).__name__)
    assert pdc.draft_group_ids(stages[-1]) == want
    assert pdc.draft_group_ids(scheduler) == want, "the engine core's config shows no cached draft group (T36r)"


# -- E2 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_e2_kv_cache_manager_installs_the_e_state(monkeypatch):
    cfg, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    want = _expected_draft(stages)
    try:
        m, sb, hb = _manager(cfg, scheduler)
    except ValueError as exc:
        out(f"E2 KVCacheManager refused: {str(exc)[:600]}")
        raise
    st = pdc.state_of(m)
    out(f"E2 manager: block {sb} hash {hb} state {None if st is None else list(st.gids)} lines {lines}")
    assert st is not None and st.gids == want
    assert any("producer draft KV cached in groups" in x for x in lines), lines
    assert any("by bucket" in x for x in lines), lines
    left = {gid for g in m.coordinator.attention_groups for gid in g.group_ids}
    assert not left & set(want), "a draft group is still in the target hit lookup"


# -- E3 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_e3_host_tier_installs_the_draft_window(monkeypatch, tier_guard):
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.offload import victim

    cfg, stages, scheduler = producer_plan(monkeypatch)
    _, hb = resolve_kv_cache_block_sizes(scheduler, cfg)
    want = _expected_draft(stages)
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
    out(f"E3 scheduler: config groups {[g.group_idx for g in cfgs]} draft {[cfgs[i].group_idx for i in draft]} "
        f"lookup {list(s._lookup_groups)} victim {s.__dict__.get('_victim')} lines {lines}")
    assert s.__dict__.get("_victim") is True
    assert len(want) == 2 and tuple(cfgs[i].group_idx for i in draft) == want
    assert not set(draft) & set(s._lookup_groups)
    assert any("q38 DKV-E stage 2: draft groups" in x for x in lines), lines


# -- E4 ------------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_e4_warm_request_measures_the_draft_hit(monkeypatch):
    cfg, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    m, sb, hb = _manager(cfg, scheduler)
    st = pdc.state_of(m)
    assert st is not None, "no E state"
    shared, ta, tb = _tokens(cfg, sb, 1201)
    a = _req("a", ta, hb)
    hit_a, _ = _prefill(m, a, sb)
    out(f"E4 cold A: len {a.num_tokens} hit {hit_a} Dp {getattr(a, REQ_ATTR, None)} counters {st.counters}")
    assert hit_a == 0 and getattr(a, REQ_ATTR, None) == 0
    m.free(a)
    b = _req("b", tb, hb)
    hit_b, _ = _prefill(m, b, sb)
    dl, dp = getattr(b, pdc.LOCAL_ATTR, None), getattr(b, REQ_ATTR, None)
    out(f"E4 warm B: len {b.num_tokens} hit {hit_b} Dl {dl} Dp {dp} counters {st.counters}")
    assert hit_b == shared * sb, "no target hit on the warm request (harness)"
    assert dl is not None and dl >= hit_b and dp == hit_b, (hit_b, dl, dp)
    assert st.counters["holes"] == 0
    m.free(b)


# -- OFF -----------------------------------------------------------------------------------------------------------


def test_pe2_off_is_inert(monkeypatch, tier_guard):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    from vllm_torchtpu.core import producer_draft_cache as pdc

    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    cfg, stages, scheduler = producer_plan(monkeypatch)
    mtp = _mtp_gids(stages[-1])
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
    _, hb = resolve_kv_cache_block_sizes(scheduler, cfg)
    s = _scheduler(monkeypatch, scheduler, stages, hb)
    assert pdc.draft_tier_config_indices(s) == ()
    assert not any("DKV-E" in x for x in lines), lines
    out(f"OFF inert: no state, no tier draft, lines {lines}")


# -- HOLD ----------------------------------------------------------------------------------------------------------


def test_pe2_hold_is_refused(monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_staging import draft_cache_enabled

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_HOLD", "1")
    with pytest.raises(ValueError, match="F2-HOLD") as ei:
        draft_cache_enabled()
    out(f"HOLD parse: {str(ei.value)[:200]}")
    with pytest.raises(ValueError, match="F2-HOLD") as ei:
        producer_plan(monkeypatch)
    out(f"HOLD plan: {str(ei.value)[:200]}")


# -- INV1 ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["served", "connector"])
def test_pe2_inv1_target_hit_is_todays(monkeypatch, path):
    """E off first (no E patch), then E on with a draft shorter than the target (the draft managers' cache_blocks
    clipped to one block from request A's second chunk on, as the hole guard does). B's target hit must equal E
    off's; its draft run is filled and measured (Dl == one block < Hp, Dp == Dl, one hole)."""
    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE", raising=False)
    cfg0, stages0, sched0 = producer_plan(monkeypatch)
    _patched_kvm(monkeypatch, e=False)
    m0, sb0, hb0 = _manager(_long(cfg0, sched0), sched0)
    shared, ta, tb = _tokens(cfg0, sb0, 1202)
    assert shared == 2, "INV1 needs a two-block target hit (harness)"
    a0 = _req("a", ta, hb0)
    _prefill(m0, a0, sb0, path)
    m0.free(a0)
    b0 = _req("b", tb, hb0)
    hit_off = _lookup(m0, b0, path)[1]
    out(f"INV1 {path} E off: B hit {hit_off}")
    assert hit_off == shared * sb0, "no target hit with E off (harness)"

    _flag_on(monkeypatch)
    cfg, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    m, sb, hb = _manager(_long(cfg, scheduler), scheduler)
    st = pdc.state_of(m)
    assert st is not None, "no E state"
    assert sb == sb0 and hb == hb0
    want = set(_expected_draft(stages))
    left = {gid for g in m.coordinator.attention_groups for gid in g.group_ids}
    assert not left & want, "a draft group is still in the target hit lookup"
    a = _req("a", ta, hb)
    _prefill(m, a, sb, path, after_first=lambda r: st.limits.__setitem__(r.request_id, sb))
    st.limits.pop("a", None)
    m.free(a)
    b = _req("b", tb, hb)
    blocks, hit_on = _lookup(m, b, path)[:2]
    dl = getattr(b, pdc.LOCAL_ATTR, None)
    filled = {g: len(blocks.blocks[g]) for g in sorted(want)}
    out(f"INV1 {path} E on: B hit {hit_on} (E off {hit_off}) Dl {dl} draft blocks filled {filled}")
    assert hit_on == hit_off, "E changed the target hit (Invariant 1)"
    assert dl == sb and all(n == 1 for n in filled.values()), (dl, filled)
    m.new_step_starts()
    got = m.allocate_slots(b, b.num_tokens - hit_on, hit_on, blocks, num_external_computed_tokens=0)
    assert got is not None
    out(f"INV1 {path} E on: B Dp {getattr(b, REQ_ATTR, None)} counters {st.counters}")
    assert getattr(b, REQ_ATTR, None) == sb and st.counters["holes"] == 1


# -- ROLE ----------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_role_decode_installs_nothing(monkeypatch, tier_guard):
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

    cfg, stages, producer_sched = producer_plan(monkeypatch)
    stages = [_strip_bucket(st) for st in stages]
    scheduler = _strip_bucket(producer_sched)
    _describe("ROLE scheduler", scheduler)
    mtp = _mtp_gids(stages[-1])
    assert mtp and not any(getattr(type(g.kv_cache_spec), "q38_kv_bucket", None) for g in scheduler.kv_cache_groups)
    pdc = _patched_kvm(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    assert pdc.draft_group_ids(scheduler) == ()
    m, sb, hb = _manager(cfg, scheduler)
    assert pdc.state_of(m) is None
    pdc.patch_draft_tier()
    _, hb = resolve_kv_cache_block_sizes(scheduler, cfg)
    s = _scheduler(monkeypatch, scheduler, stages, hb)
    assert pdc.draft_tier_config_indices(s) == ()
    assert not any("DKV-E:" in x or "stage 2: draft groups" in x for x in lines), lines
    out(f"ROLE decode-shaped: no state, no tier, no raise; lines {lines}")


# -- EVICT ---------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_evict_frees_the_draft_after_the_target(monkeypatch):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    cfg, stages, scheduler = producer_plan(monkeypatch)
    pdc = _patched_kvm(monkeypatch)
    m, sb, hb = _manager(cfg, scheduler)
    want = set(_expected_draft(stages))
    shared, ta, tb = _tokens(cfg, sb, 1203)
    a = _req("a", ta, hb)
    _prefill(m, a, sb)
    managers = m.coordinator.single_type_managers
    attn = [g for g, mg in enumerate(managers) if not isinstance(mg, MambaManager)]
    where = {}
    for g in attn:
        for pos, blk in enumerate(managers[g].req_to_blocks.get("a", [])):
            if not blk.is_null:
                where[id(blk)] = (g, pos)
    freed = []
    pool = managers[0].block_pool
    orig = pool.free_blocks

    def capture(blocks):
        blocks = list(blocks)
        freed.extend(where.get(id(b)) for b in blocks)
        return orig(blocks)

    monkeypatch.setattr(pool, "free_blocks", capture)
    m.free(a)
    order = [x for x in freed if x is not None]
    target = [g for g in attn if g not in want and g not in _mtp_gids(stages[-1])
              and scheduler.kv_cache_groups[g].kv_cache_spec.prefix_cacheable]
    order = [(g, p) for g, p in order if g in want or g in target]
    out(f"EVICT attention gids {attn} draft {sorted(want)} freed (gid, pos) {order[:24]}")
    assert want and max(target) < min(want), "a draft gid sorts before a target gid"
    for pos in sorted({p for _, p in order}):
        idx_t = [i for i, (g, p) in enumerate(order) if p == pos and g in target]
        idx_d = [i for i, (g, p) in enumerate(order) if p == pos and g in want]
        assert idx_t and idx_d, (pos, idx_t, idx_d)
        assert max(idx_t) < min(idx_d), f"position {pos}: a draft block is freed before a target block"


# -- PUB -----------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("flag")
def test_pe2_pub_connector_records_and_publishes_dp(monkeypatch):
    from tests.distributed.test_qwen4_exp_pd_draft_kv import build_connector, connector_config
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnector
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_staging import PRODUCER_DRAFT_HIT_PARAM, PRODUCER_HIT_PARAM

    for k in ("QWEN4_EXP_PD_ROUTED_DST", "QWEN4_EXP_PD_STAGING_LEASES"):
        monkeypatch.delenv(k, raising=False)  # connector unit (the b1 harness's env)
    conn = build_connector(connector_config())
    assert conn._producer_draft_hits == {}, "the q38f producer connector keeps no draft measurements"

    def alloc(request):
        with patch.object(TPURaidenConnector, "update_state_after_alloc", lambda self, r, b, n: None), \
                patch.object(type(conn), "_carry_producer_hit", lambda self, r: None):
            conn.update_state_after_alloc(request, None, 0)

    with pytest.raises(RuntimeError, match="scheduled without a draft measurement"):
        alloc(NS(request_id="r1", kv_transfer_params=None))
    assert "r1" not in conn._producer_draft_hits
    alloc(NS(request_id="r2", kv_transfer_params=None, **{REQ_ATTR: 6400}))
    assert conn._producer_draft_hits == {"r2": 6400}
    conn._producer_hits["r2"] = 9600
    with patch.object(TPURaidenConnector, "request_finished_all_groups",
                      lambda self, r, b: (False, {"num_tokens": 12000})), \
            patch.object(type(conn), "_held_draft_skip", lambda self, b: None):
        _, params = conn.request_finished_all_groups(NS(request_id="r2", num_cached_tokens=0), ())
    out(f"PUB params {params}")
    assert params[PRODUCER_HIT_PARAM] == 9600 and params[PRODUCER_DRAFT_HIT_PARAM] == 6400
    assert "r2" not in conn._producer_draft_hits
