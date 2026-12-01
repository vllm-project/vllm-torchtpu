# SPDX-License-Identifier: Apache-2.0
"""P-E3f (B1-CLIMB-3, fix E on b1): with QWEN4_EXP_PD_DRAFT_CACHE=1 on both legs of b1's 1P1D form, the decode leg keeps
its KV decode fast path (h0's decode runs VLLM_TPU_KV_DECODE_FAST_PATH=1, params 4bce8fd4).

Before the gate (1b6b0c88c5), patch_producer_draft_cache (patch_registry.py:114) wrapped KVCacheManager on every engine with
the flag, the decode leg included, and patch_kv_decode_fast_path (:125) refuses a wrapped manager, so an E-on h0 decode lost
its fast path. The gate (a9a3d51a4e): the producer patch installs nothing when VLLM_TPU_KV_DECODE_FAST_PATH is on; an engine
with the fast path is never the F2 producer (config.check_draft_cache_config refuses the flag there on its own).

The served engine-core KV patches are applied as tests/platforms/test_kv_decode_fast_path.served_patches does (LIFO free,
same-step prefix hits, mamba checkpoint retention, then the fast path), with E's producer patch at its registry place
(after retention, before the fast path).
- F0 control: flag off -> the fast path installs here (else this environment cannot judge F1: F0 fails, not skips).
- F1 decode leg: flag on + FAST_PATH=1 -> E's producer patch wraps no KVCacheManager method (same function objects, no E
  patch flag) and the fast path installs. On the ungated base this row must FAIL (BASECHECK).
- F2 producer: flag on, FAST_PATH unset -> E's producer patch installs (KVCacheManager.allocate_slots carries its flag).
- F3 the producer refusal still binds: config.check_draft_cache_config with the flag on and FAST_PATH=1 raises
  'VLLM_TPU_KV_DECODE_FAST_PATH must be off on the producer'.
PE3F_MUT (environment mutants of the one key the gate reads): nogate = F1's producer patch runs with FAST_PATH unset (the
ungated install at a decode) -> F1 must fail; alwaysgate = F2's producer patch runs with FAST_PATH set -> F2 must fail.
"""

import os
from types import SimpleNamespace as NS

import pytest

MUT = os.environ.get("PE3F_MUT", "")
E_KVM = ("__init__", "get_computed_blocks", "allocate_slots", "free", "pop_blocks_for_free")


def out(msg):
    print(f"PE3F {msg}")


@pytest.fixture
def restore(monkeypatch):
    """Every class attribute the patches below replace, restored after the test (the fast-path test's list + E's)."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    patched = [
        (BlockPool, "free_blocks"), (BlockPool, "_tpu_lifo_free_patch"), (BlockPool, "_insert_block_hash"),
        (BlockPool, "get_cached_block"), (Scheduler, "schedule"), (MambaManager, "cache_blocks"),
        (MambaManager, "_remove_blocks_in_range"), (MambaManager, "remove_skipped_blocks"),
        (MambaManager, "pop_blocks_for_free"), (KVCacheCoordinator, "free"), (KVCacheCoordinator, "pop_blocks_for_free"),
        (KVCacheManager, "cache_blocks"), (KVCacheManager, "remove_skipped_blocks"),
    ] + [(KVCacheManager, n) for n in E_KVM]
    for owner, name in patched:
        monkeypatch.setattr(owner, name, getattr(owner, name, False), raising=False)
    for k in ("QWEN4_EXP_PD_DRAFT_CACHE", "QWEN4_EXP_PD_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP",
              "VLLM_TPU_KV_DECODE_FAST_PATH", "QWEN4_EXP_PD_ZERO_DRAFT_KV"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_TPU_MAMBA_CHECKPOINT_RETENTION", "1")
    return KVCacheManager


def _served_before_e():
    import vllm_torchtpu
    from vllm_torchtpu.core import mamba_checkpoint_retention

    vllm_torchtpu._patch_vllm_block_pool_lifo_free()
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    mamba_checkpoint_retention.patch_mamba_checkpoint_retention()


def _flags(kvm):
    from vllm_torchtpu.core import kv_decode_fast_path as fast
    from vllm_torchtpu.core import producer_draft_cache as pdc

    return (bool(getattr(kvm.allocate_slots, pdc._PATCH_FLAG, False)),
            bool(getattr(kvm.allocate_slots, fast._PATCH_FLAG, False)))


def test_pe3f_f0_fast_path_installs_without_e(restore, monkeypatch):
    from vllm_torchtpu.core import kv_decode_fast_path as fast
    from vllm_torchtpu.core import producer_draft_cache as pdc

    kvm = restore
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    _served_before_e()
    pdc.patch_producer_draft_cache()  # flag off: inert
    fast.patch_kv_decode_fast_path()
    e, f = _flags(kvm)
    out(f"F0 flag off: E patch {e} fast path {f}")
    assert not e and f, "the KV decode fast path does not install in this environment (check_fingerprints / wraps)"


def test_pe3f_f1_decode_leg_keeps_the_fast_path_with_e(restore, monkeypatch):
    from vllm_torchtpu.core import kv_decode_fast_path as fast
    from vllm_torchtpu.core import producer_draft_cache as pdc

    kvm = restore
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    _served_before_e()
    before = {n: kvm.__dict__.get(n) for n in E_KVM}
    if MUT == "nogate":
        monkeypatch.delenv("VLLM_TPU_KV_DECODE_FAST_PATH")
        out("mutant PE3F_MUT=nogate")
    pdc.patch_producer_draft_cache()
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    wrapped = [n for n in E_KVM if kvm.__dict__.get(n) is not before[n]]
    e0, _ = _flags(kvm)
    fast.patch_kv_decode_fast_path()
    e, f = _flags(kvm)
    out(f"F1 flag on + FAST_PATH=1: E-wrapped methods {wrapped} E patch {e0} fast path {f}")
    assert not wrapped and not e0, f"E's producer patch wrapped KVCacheManager on a decode leg: {wrapped}"
    assert f, "the KV decode fast path did not install on the E-on decode leg"


def test_pe3f_f2_producer_still_installs(restore, monkeypatch):
    from vllm_torchtpu.core import producer_draft_cache as pdc

    kvm = restore
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_CACHE", "1")
    _served_before_e()
    if MUT == "alwaysgate":
        monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
        out("mutant PE3F_MUT=alwaysgate")
    pdc.patch_producer_draft_cache()
    e, f = _flags(kvm)
    out(f"F2 producer (FAST_PATH unset): E patch {e} fast path {f}")
    assert e and not f, "E's producer patch did not install on the producer"


def test_pe3f_f3_producer_refuses_the_fast_path(monkeypatch):
    from vllm_torchtpu.models.vllm.qwen4_exp import config as qc

    for k, v in (("QWEN4_EXP_PD_DRAFT_KV", "1"), ("QWEN4_EXP_PD_DRAFT_CACHE", "1"), ("VLLM_TPU_KV_DECODE_FAST_PATH", "1"),
                 ("VLLM_TPU_OFFLOAD_DIVERGENT_HITS", "1"), ("VLLM_TPU_DISABLE_EAGLE_BLOCK_DROP", "1")):
        monkeypatch.setenv(k, v)
    for k in ("QWEN4_EXP_PD_ZERO_DRAFT_KV", "QWEN4_EXP_PD_DRAFT_KV_FORCE_GAP"):
        monkeypatch.delenv(k, raising=False)
    cfg = NS(cache_config=NS(enable_prefix_caching=True))
    with pytest.raises(ValueError, match="VLLM_TPU_KV_DECODE_FAST_PATH must be off on the producer") as exc:
        qc.check_draft_cache_config(cfg)
    out(f"F3 producer refusal: {str(exc.value)[:200]}")
