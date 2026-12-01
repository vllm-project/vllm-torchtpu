# SPDX-License-Identifier: Apache-2.0
"""q38 DKV-E9 (fix_b1_v1, scratch/dkve/fix_b1_v1.md c4b19f33): fix E fails closed on the b3 F2 producer. Run with
Q38_FORM=b3 (the producer form) and PYTHONPATH=<tree>/src from the tree root, as one CDK CPU job (never on a Mac / VM).

T36r (fix E DEV pair, note f133d965) published Dp = 0 on every load: the producer's E state was most likely never
installed (b1), and two silent early returns plus a ``getattr(..., 0)`` let it run without E and without a symptom.
The fix (q38-dkve-b1-1130 on q38-dkve-1129 64e2d2a8d1):
  H1 core/producer_draft_cache._install_state refuses (ValueError naming the facts) when the KV cache manager has no
     cached draft groups; + one INFO line 'producer draft groups by bucket [...], by name [...]' on success.
  H2 _ensure_state: a manager built before the patch gets its state at first use (get_computed_blocks / allocate_slots).
  H3 qwen4_exp/pd_connector.update_state_after_alloc refuses (RuntimeError) a request with no draft measurement.
  H4 _install_tier refuses ('host tier refused: no draft group in the offloading plan') when the plan has no draft group.
Rows (a row PASSes iff >= 1 of its tests ran and all passed):
  T1 b1 detect: (a) flag on + mtp groups that are not bucketed-cacheable (plain FullAttentionSpec, and the
     non-prefix-cacheable type) -> the manager refuses at build, naming 'by name [3, 4]'; (b) a host-tier scheduler
     whose offloading plan has no draft group refuses.
  T2 patch order: a manager built BEFORE patch_producer_draft_cache gets its state (a) at the first get_computed_blocks,
     (b) at the first allocate_slots after a connector lookup; the cold request measures Dp == Hp == 0 and a later
     request on the same prefix Dp == Hp > 0.
  T3 unmeasured publish: the producer connector refuses a request without the measurement; a measured 0 is recorded.
  T4 positive (no over-firing): normal order, state + lines, cold A then B on the same prefix Dl > 0 and Dp == Hp, the
     host tier with draft groups installs, a measured request publishes. The new INFO line is asserted only on the
     fixed tree (DKVB1_TREE=head): it does not exist on 64e2d2a8d1.
  T5 flag off: no patch, no state, no line, no raise.
On 64e2d2a8d1 (base) T1-T3 FAIL and T4-T5 PASS; on the fix all five PASS (the mutation check of the job).
fix_b1 v2 (DKV-E11, q38-dkve-b1v2-1130 on 32ac5267cb): b3 core/producer_draft_cache.py (H5) and core/eagle_block_drop.py,
divergent_hybrid_hits.py, mamba_checkpoint_retention.py (H6) logged through vllm.logger.init_logger(__name__): a
'vllm_torchtpu.*' logger outside the 'vllm' tree (vLLM's dictConfig puts its handler on 'vllm' with propagate=False),
so their INFO lines never printed (T36r eon prefill: 0 'Applied TPU patch: q38 DKV-E' lines, dkver8 j-633ce716). They
now use the vllm_torchtpu.logger shim ('vllm.' + name), as the q38f copies already do.
  T6 (H5) the producer_draft_cache logger is named 'vllm.*' and an INFO record reaches a handler on the 'vllm' logger.
  T7 (H6) the same for the eagle / divergent / mamba modules (one case each).
On 32ac5267cb (the v2 proof base) T6 and T7 FAIL and T1-T5 PASS.
Harness (credited): the DKV-E6 stage-2 kit (scratch/dkve/kit_s2/test_dkve_prod.py, j-f25b8c94 PASS): the real vLLM
KVCacheManager with the b3 retention / divergent-hit / E patches on a producer-shaped hybrid config (g0 GDN align,
g1 / g2 target main / keys, g3 / g4 draft main / keys), a TPURaidenOffloadingScheduler built without __init__, and
the Qwen connector built by tests/distributed/test_qwen4_exp_pd_draft_kv.build_connector.
"""

import inspect
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

B = 16
REQ_ATTR = "_q38_producer_draft_hit"
ENV_SET = {
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "1", "QWEN4_EXP_PACK_COMPRESSED_K": "0", "QWEN4_EXP_PACK_MAIN_KV": "0",
    "TPU_KV_RESHARD_TRANSPORT": "raiden", "TPU_RAIDEN_POOL_TAGS_PER_LAYER": "1", "TPU_RAIDEN_QWEN35_ADMISSION": "0",
    "TPU_RAIDEN_KIMIK3_ADMISSION": "0", "TPU_RAIDEN_GLM_ADMISSION": "0", "TPU_RAIDEN_DSV4_ADMISSION": "0",
    "QWEN4_EXP_PD_DRAFT_KV": "1", "QWEN4_EXP_PD_DRAFT_CACHE": "1", "VLLM_TPU_OFFLOAD_DIVERGENT_HITS": "1",
    "VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP": "1", "VLLM_TPU_MAMBA_CHECKPOINT_RETENTION": "1",
    "VLLM_TPU_MAMBA_DECODE_CHECKPOINT": "1",
}
ENV_DEL = ("QWEN4_EXP_PD_ZERO_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP", "VLLM_TPU_KV_DECODE_FAST_PATH",
           "VLLM_TPU_QSA_MAIN_KV_DCP", "VLLM_TPU_QSA_MTP_KV_DCP", "QWEN4_EXP_PD_SYNC_REPACK", "QWEN4_EXP_PD_ROUTED_DST",
           "QWEN4_EXP_PD_DIVERGENT_HITS", "QWEN4_EXP_PD_SHARED_COMPRESSED", "QWEN4_EXP_PD_DRAFT_HOLD")
KVM = ("__init__", "get_computed_blocks", "get_computed_blocks_for_connector", "allocate_slots", "free",
       "pop_blocks_for_free")
TIERM = ("__init__", "_lookup", "update_state_after_alloc")
ON_HEAD = os.environ.get("DKVB1_TREE") == "head"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k, v in ENV_SET.items():
        monkeypatch.setenv(k, v)
    for k in ENV_DEL:
        monkeypatch.delenv(k, raising=False)


def _unwrap_all(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from tests.platforms.test_mamba_checkpoint_retention import _unpatch

    _unpatch(monkeypatch)
    for name in KVM:
        monkeypatch.setattr(KVCacheManager, name, inspect.unwrap(getattr(KVCacheManager, name)))


def _base_patches(monkeypatch):
    from vllm_torchtpu.core import divergent_hybrid_hits as dh
    from vllm_torchtpu.core import mamba_checkpoint_retention as mcr

    _unwrap_all(monkeypatch)
    mcr.patch_mamba_checkpoint_retention()
    dh.patch_divergent_hybrid_hits()


@pytest.fixture
def patched(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from vllm_torchtpu.core import producer_draft_cache as pdc

    _base_patches(monkeypatch)
    pdc.patch_producer_draft_cache()
    assert getattr(KVCacheManager.allocate_slots, pdc._PATCH_FLAG, False)
    return pdc


def _lines(monkeypatch, pdc):
    """Every pdc.logger.info line from now on (the vLLM logger may not propagate to caplog)."""
    got = []

    def info(fmt, *args, **kwargs):
        got.append(str(fmt) % args if args else str(fmt))

    monkeypatch.setattr(pdc.logger, "info", info)
    return got


# -- harness (kit v3 shapes) ---------------------------------------------------------------------------------------


def _manager(draft="bucketed", num_blocks=96):
    """The producer-shaped hybrid manager; ``draft`` = the mtp groups' spec: 'bucketed' (E's own type),
    'noncache' (today's E-off type) or 'plain' (a plain FullAttentionSpec: the bucket lost on the way)."""
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec

    from vllm_torchtpu.models.vllm.qwen4_exp import config as qc

    init_none_hash(sha256)
    main = FullAttentionSpec(block_size=B, num_kv_heads=1, head_size=64, dtype=torch.float32)
    keys = FullAttentionSpec(block_size=B, num_kv_heads=1, head_size=32, dtype=torch.float32)
    state = MambaSpec(block_size=B, shapes=((1, 64),), dtypes=(torch.float32,), mamba_cache_mode="align",
                      page_size_padded=main.page_size_bytes)
    wrap = {"bucketed": qc.draft_cacheable_bucketed, "noncache": qc.non_prefix_cacheable,
            "plain": lambda s: s}[draft]
    groups = [
        KVCacheGroupSpec(["model.layers.0.linear_attn"], state),
        KVCacheGroupSpec(["model.layers.3.self_attn"], main),
        KVCacheGroupSpec(["model.layers.3.self_attn.compressed_k"], keys),
        KVCacheGroupSpec(["mtp.layers.48.self_attn"], wrap(main)),
        KVCacheGroupSpec(["mtp.layers.48.self_attn.compressed_k"], wrap(keys)),
    ]
    config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups,
                           prefix_cache_retention_interval=0)
    return KVCacheManager(config, max_model_len=4096, scheduler_block_size=B, hash_block_size=B, enable_caching=True)


def _req(rid, tokens):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    return Request(rid, list(tokens), SamplingParams(max_tokens=200), None,
                   block_hasher=get_request_block_hasher(B, sha256))


def toks(n, base=1000):
    return list(range(base, base + n))


def prefill(m, req, upto=None, ext=0, connector=True):
    """Admit ``req`` (local lookup, first allocation with ``ext`` external tokens) and prefill in block-aligned
    chunks up to ``upto`` (default: the prompt). Returns (local hit, lookup blocks)."""
    m.new_step_starts()
    if connector:
        blocks, hit = m.get_computed_blocks_for_connector(req)[:2]
    else:
        blocks, hit = m.get_computed_blocks(req)[:2]
    prompt = req.num_tokens if upto is None else upto
    start, first = hit + ext, True
    while start < prompt:
        end = prompt if prompt // B * B <= start else prompt // B * B
        m.new_step_starts()
        out = m.allocate_slots(req, end - start, hit if first else 0, blocks if first else None,
                               num_external_computed_tokens=ext if first else 0)
        assert out is not None, "allocate_slots refused"
        first = False
        req.num_computed_tokens = start = end
    return hit, blocks


class FakeTier:
    """The host tier as the connector scheduler sees it (kit v3): no resident keys; records loads."""

    def __init__(self):
        self.resident, self.loads = set(), []

    def lookup(self, key, ctx):
        from vllm.v1.kv_offload.base import LookupResult

        return LookupResult.HIT if key in self.resident else LookupResult.MISS

    def prepare_load(self, keys, ctx):
        self.loads.append(list(keys))
        return ("fake-src", len(self.loads))


def _sched(m, fake, groups=(1, 2, 3, 4), install=True):
    """A TPURaidenOffloadingScheduler built without __init__ over ``m`` (kit v3 _sched, victim policy); the stage-2
    install runs on it as the patched __init__ would."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        GroupOffloadConfig,
        SchedulerOffloadConfig,
    )

    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler as cls

    specs = m.kv_cache_config.kv_cache_groups
    cfgs = tuple(GroupOffloadConfig(group_idx=g, tokens_per_block=B, tokens_per_chunk=B, hashes_per_chunk=1,
                                    kv_event_group_spec=None, sliding_window_size_in_chunks=None,
                                    kv_cache_spec=specs[g].kv_cache_spec, manager_cls=None) for g in groups)
    s = object.__new__(cls)
    s.config = SchedulerOffloadConfig(kv_group_configs=cfgs, blocks_per_chunk=1, tokens_per_hash=B, num_workers=1,
                                      offload_prompt_only=False, supports_partial_tail=False)
    s.manager = fake
    s._lookup_groups = tuple(range(len(cfgs)))
    s._sliding_window_groups = ()
    s._mamba_align_size = None
    s._partial_tail_block_size = 0
    s._cow_source_groups = frozenset()
    s._req_status, s._current_batch_load_jobs, s._jobs, s._block_id_to_pending_jobs = {}, {}, {}, {}
    s._current_batch_jobs_to_flush, s._current_batch_allocated_block_ids, s._chunks_being_loaded = set(), set(), set()
    s._job_counter = s._stale_job_threshold = 0
    s._events_tracker = NS(record_lookup=lambda *a, **k: None, record_partial_lookup=lambda *a, **k: None)
    s._connector_stats = NS(observe_histogram=lambda *a, **k: None)
    s._victim = True
    if install:
        pdc._install_tier(s, m.kv_cache_config)
    return s


def _conn():
    from tests.distributed.test_qwen4_exp_pd_draft_kv import build_connector, connector_config

    return build_connector(connector_config())


def _alloc_hook(conn, request):
    """The Qwen child's update_state_after_alloc with the shared halves stubbed (kit v3 _record)."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnector

    with patch.object(TPURaidenConnector, "update_state_after_alloc", lambda self, r, b, n: None), \
            patch.object(type(conn), "_carry_producer_hit", lambda self, r: None):
        conn.update_state_after_alloc(request, None, 0)


# -- T1: b1 detect (H1 manager, H4 host tier) ----------------------------------------------------------------------


def test_t1a_manager_without_cached_draft_groups_refuses(patched):
    for draft in ("plain", "noncache"):
        with pytest.raises(ValueError) as ei:
            m = _manager(draft)
            print(f"DKVB1 T1a {draft}: built with no refusal; state {patched.state_of(m)}")
        msg = str(ei.value)
        print(f"DKVB1 T1a {draft}: {msg[:400]}")
        assert "no cached draft groups" in msg, msg
        assert "bucketed cacheable gids []" in msg, msg
        assert "mtp.* gids by name [3, 4]" in msg, msg
        assert "attention_groups" in msg, msg


def test_t1b_host_tier_without_draft_group_refuses(patched):
    m = _manager()
    assert patched.state_of(m) is not None
    with pytest.raises(ValueError, match="host tier refused: no draft group in the offloading plan") as ei:
        s = _sched(m, FakeTier(), groups=(1, 2))
        print(f"DKVB1 T1b: installed with no refusal; draft cfgs {patched.draft_tier_config_indices(s)}")
    print(f"DKVB1 T1b: {str(ei.value)[:300]}")
    assert "draft gids [3, 4]" in str(ei.value) and "config groups [1, 2]" in str(ei.value)


# -- T2: patch order (H2) -----------------------------------------------------------------------------------------


def test_t2a_built_before_patch_installs_at_first_lookup(monkeypatch):
    from vllm_torchtpu.core import producer_draft_cache as pdc

    _base_patches(monkeypatch)
    m = _manager()  # built BEFORE the E patch: its __init__ hook never ran
    assert pdc.state_of(m) is None
    pdc.patch_producer_draft_cache()
    a = _req("a", toks(2 * B + 1, base=200_000))
    m.new_step_starts()
    m.get_computed_blocks(a)
    st = pdc.state_of(m)
    print(f"DKVB1 T2a: state after the first get_computed_blocks: {None if st is None else st.gids}")
    assert st is not None and st.gids == (3, 4), "no E state after the first lookup"


def test_t2b_built_before_patch_installs_at_first_allocation(monkeypatch):
    from vllm_torchtpu.core import producer_draft_cache as pdc

    _base_patches(monkeypatch)
    m = _manager()
    assert pdc.state_of(m) is None
    pdc.patch_producer_draft_cache()
    a = _req("a", toks(2 * B + 1, base=210_000))
    hit, _ = prefill(m, a)  # the connector lookup (divergent path) has no E hook: the allocation installs
    st = pdc.state_of(m)
    print(f"DKVB1 T2b cold: hit {hit} Dp {getattr(a, REQ_ATTR, None)} state {None if st is None else st.gids}")
    assert st is not None and st.gids == (3, 4), "no E state after the first allocation"
    assert hit == 0 and getattr(a, REQ_ATTR, None) == 0, (hit, getattr(a, REQ_ATTR, None))
    m.free(a)
    b = _req("b", toks(2 * B, base=210_000) + toks(4 * B + 1, base=260_000))
    hit_b, _ = prefill(m, b, upto=4 * B)
    print(f"DKVB1 T2b warm: hit {hit_b} Dl {getattr(b, pdc.LOCAL_ATTR, None)} Dp {getattr(b, REQ_ATTR, None)}")
    assert hit_b == 2 * B and getattr(b, REQ_ATTR, None) == 2 * B, (hit_b, getattr(b, REQ_ATTR, None))
    assert st.counters["holes"] == 0


# -- T3: unmeasured publish (H3) ---------------------------------------------------------------------------------


def test_t3_unmeasured_request_is_refused():
    conn = _conn()
    assert conn._producer_draft_hits == {}
    with pytest.raises(RuntimeError, match="scheduled without a draft measurement") as ei:
        _alloc_hook(conn, NS(request_id="r1", kv_transfer_params=None))
        print(f"DKVB1 T3: unmeasured r1 recorded as {conn._producer_draft_hits.get('r1')!r} with no refusal")
    print(f"DKVB1 T3: {str(ei.value)[:200]}")
    assert "r1" not in conn._producer_draft_hits
    _alloc_hook(conn, NS(request_id="r0", kv_transfer_params=None, **{REQ_ATTR: 0}))  # a measured 0 is real
    assert conn._producer_draft_hits == {"r0": 0}


# -- T4: positive (no over-firing) --------------------------------------------------------------------------------


def test_t4_normal_order_installs_and_measures(patched, monkeypatch):
    pdc = patched
    lines = _lines(monkeypatch, pdc)
    m = _manager()
    st = pdc.state_of(m)
    assert st is not None and st.gids == (3, 4)
    assert any("producer draft KV cached in groups [3, 4]" in x for x in lines), lines
    info = [x for x in lines if "by bucket" in x]
    print(f"DKVB1 T4 lines: {lines} (DKVB1_TREE {os.environ.get('DKVB1_TREE')})")
    if ON_HEAD:
        assert info == ["q38 DKV-E: producer draft groups by bucket [3, 4], by name [3, 4]"], info
    a = _req("a", toks(2 * B + 1, base=300_000))
    hit_a, _ = prefill(m, a)
    assert hit_a == 0 and getattr(a, REQ_ATTR) == 0
    m.free(a)
    b = _req("b", toks(2 * B, base=300_000) + toks(4 * B + 1, base=350_000))
    hit_b, _ = prefill(m, b, upto=4 * B)
    dl = int(getattr(b, pdc.LOCAL_ATTR))
    print(f"DKVB1 T4: B hit {hit_b} Dl {dl} Dp {getattr(b, REQ_ATTR)} counters {st.counters}")
    assert dl > 0 and hit_b == 2 * B and getattr(b, REQ_ATTR) == hit_b
    s = _sched(m, FakeTier())
    assert pdc.draft_tier_config_indices(s) == (2, 3)
    assert any("q38 DKV-E stage 2: draft groups [3, 4]" in x for x in lines), lines
    conn = _conn()
    _alloc_hook(conn, b)
    assert conn._producer_draft_hits == {"b": 2 * B}
    m.free(b)


# -- T5: flag off (inert) -----------------------------------------------------------------------------------------


def test_t5_flag_off_is_inert(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from vllm_torchtpu.core import producer_draft_cache as pdc
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler as tcls

    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_CACHE")
    _base_patches(monkeypatch)
    lines = _lines(monkeypatch, pdc)
    before = {n: getattr(KVCacheManager, n) for n in KVM}
    tier_before = {n: tcls.__dict__.get(n) for n in TIERM}
    pdc.patch_producer_draft_cache()
    pdc.patch_draft_tier()
    assert {n: getattr(KVCacheManager, n) for n in KVM} == before, "a flag-off engine got the E patch"
    assert {n: tcls.__dict__.get(n) for n in TIERM} == tier_before, "a flag-off engine got the tier patch"
    m = _manager("noncache")
    assert pdc.state_of(m) is None
    r1 = _req("r1", toks(2 * B + 1, base=400_000))
    prefill(m, r1)
    m.free(r1)
    r2 = _req("r2", toks(2 * B, base=400_000) + toks(4 * B + 1, base=450_000))
    hit, _ = prefill(m, r2, upto=4 * B)
    print(f"DKVB1 T5: flag off hit {hit}, Dp attr {hasattr(r2, REQ_ATTR)}, lines {lines}")
    assert not hasattr(r2, REQ_ATTR)
    conn = _conn()
    assert conn._producer_draft_hits is None
    _alloc_hook(conn, NS(request_id="r9", kv_transfer_params=None))  # no measurement needed with E off
    assert not any("DKV-E" in x for x in lines), lines


# -- T6 / T7: the b3 loggers reach vLLM's handlers (fix_b1 v2, H5 / H6) -------------------------------------------


def _reaches_vllm(module):
    """(logger name, messages a handler on the 'vllm' logger received) for one INFO record of ``module.logger``.
    Deliberately not caplog (tests/platforms/test_patch_registry.captured_records): vLLM's dictConfig sets
    propagate=False on 'vllm', and a logger outside the 'vllm' tree never reaches a handler there."""
    import logging

    vllm_root = logging.getLogger("vllm")
    records = []
    handler = logging.Handler(logging.INFO)
    handler.emit = records.append
    old_level, old_disable = vllm_root.level, logging.root.manager.disable
    vllm_root.addHandler(handler)
    vllm_root.setLevel(logging.INFO)
    logging.disable(logging.NOTSET)
    try:
        name = module.logger.name
        module.logger.info("q38 DKV-E11 logger probe %s", module.__name__)
    finally:
        vllm_root.removeHandler(handler)
        vllm_root.setLevel(old_level)
        logging.disable(old_disable)
    others = [type(h).__name__ for h in vllm_root.handlers]
    print(f"DKVB1 T6/T7 {module.__name__}: logger {name!r}, vllm handlers {others}, got {len(records)} "
          f"(DKVB1_TREE {os.environ.get('DKVB1_TREE')})")
    return name, [r.getMessage() for r in records]


def test_t6_producer_draft_cache_logger_reaches_vllm():
    from vllm_torchtpu.core import producer_draft_cache as pdc

    name, got = _reaches_vllm(pdc)
    assert name.startswith("vllm."), f"producer_draft_cache logs on {name!r}, outside the 'vllm' logger tree"
    assert got == [f"q38 DKV-E11 logger probe {pdc.__name__}"], got


@pytest.mark.parametrize("mod", ["eagle_block_drop", "divergent_hybrid_hits", "mamba_checkpoint_retention"])
def test_t7_other_b3_core_loggers_reach_vllm(mod):
    import importlib

    module = importlib.import_module(f"vllm_torchtpu.core.{mod}")
    name, got = _reaches_vllm(module)
    assert name.startswith("vllm."), f"{mod} logs on {name!r}, outside the 'vllm' logger tree"
    assert got == [f"q38 DKV-E11 logger probe {module.__name__}"], got
