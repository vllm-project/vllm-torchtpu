"""Unit tests for dw1024v37:
1. PackedDraftOnlyShadowGather bit-exact parity with PackedDraftShadowGather
   (including draft_window slot_pools remapping) while allocating ZERO dead
   unpacked per-layer draft shadow buffers.
2. Producer _admit_owned_shadow_slots with stage3_target_packed + stage3_draft_packed
   + owned_shadow_flat skips dead unpacked per-layer draft shadows (leaving only
   TAG_MM3_OWN_PACKED + TAG_MM3_DRAFT_PACKED), preserving _stage3_target_fp_manifest.
3. TPU_RAIDEN_STAGE3_REGISTER_WORKERS env override in _stage3_register_workers.
4. Out-of-order done-future draining in _complete_stage3_async_registrations so
   one slow RPC does not head-of-line block already-completed registrations.
"""

from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import (
    draft_packed as rdp,
    owned_shadow,
    pool_manifest as rpm,
)


def _make_cpu_pack_program(pieces: int):
    def _cpu_pack_program(packed, lives, srcs, dst):
        """Exact CPU reference matching _draft_pack_program semantics."""
        pages = [live[src] for live, src in zip(lives, srcs, strict=True)]
        layout = rdp.packed_draft_layout(
            tuple(int(d) for d in pages[0].shape[1:]),
            layers=len(pages),
            pieces=pieces,
        )
        rows = rdp.pack_pages(
            pages,
            layout,
            stack=lambda xs: torch.stack(xs, dim=2),
        )
        packed[dst] = rows
        return dst[0]

    return _cpu_pack_program


def test_packed_draft_only_shadow_gather_matches_wrapped_bit_exact():
    rng = np.random.default_rng(42)
    num_blocks = 16
    num_layers = 5
    # MiniMax M3.1 draft page shape: [num_blocks, 32, 1, 4, 128] int8 (tiny head/dim scaled)
    lives = [
        torch.from_numpy(
            rng.integers(-120, 120, size=(num_blocks, 8, 1, 4, 16), dtype=np.int8)
        )
        for _ in range(num_layers)
    ]
    pieces = 2
    slot_rows = 4
    slots = 3
    total_rows = slot_rows * slots

    # Reference: PackedDraftShadowGather wrapping ShadowGather
    shadows = owned_shadow.allocate_shadow_storages(lives, rows=total_rows, slots=1)

    def _ref_inner_prog(shads, lvs, src, dst):
        for sh, lv in zip(shads, lvs):
            sh[dst] = lv[src]
        return dst[0]

    inner = owned_shadow.ShadowGather(
        lives, shadows, slot_rows=slot_rows, program=_ref_inner_prog
    )
    packed_ref = rdp.allocate_packed_draft_shadow(
        lives, list(range(num_layers)), rows=total_rows, pieces=pieces
    )
    ref_gather = rdp.PackedDraftShadowGather(
        inner,
        packed_ref,
        list(range(num_layers)),
        pieces,
        program=_make_cpu_pack_program(pieces),
    )

    # Candidate: PackedDraftOnlyShadowGather (zero unpacked shadows)
    packed_only = rdp.allocate_packed_draft_shadow(
        lives, list(range(num_layers)), rows=total_rows, pieces=pieces
    )
    only_gather = rdp.PackedDraftOnlyShadowGather(
        lives,
        packed_only,
        list(range(num_layers)),
        pieces,
        slot_rows=slot_rows,
        program=_make_cpu_pack_program(pieces),
    )

    for slot, blocks in [(0, [3, 7, 1]), (2, [15, 0, 9, 4]), (1, [])]:
        ref_out = ref_gather.copy(slot, blocks)
        only_out = only_gather.copy(slot, blocks)
        assert len(ref_out) == num_layers + 1
        assert len(only_out) == 1
        assert only_out[0] is packed_only

    assert torch.equal(packed_only, packed_ref)


def test_packed_draft_only_shadow_gather_with_draft_window():
    rng = np.random.default_rng(7)
    lives = [
        torch.from_numpy(
            rng.integers(-100, 100, size=(8, 4, 1, 4, 16), dtype=np.int8)
        )
        for _ in range(2)
    ]
    # Simulate pp_draft_kv_window remapping block b -> (b + 1) % 8
    win = SimpleNamespace(
        is_draft_tensor=lambda t: True,
        pack_slots=lambda src: [(int(b) + 1) % 8 for b in src],
    )
    packed = rdp.allocate_packed_draft_shadow(lives, [0, 1], rows=8, pieces=2)
    seen_srcs = []

    def _capture(p, lvs, srcs, dst):
        seen_srcs.append([s.tolist() for s in srcs])
        return _make_cpu_pack_program(2)(p, lvs, srcs, dst)

    g = rdp.PackedDraftOnlyShadowGather(
        lives,
        packed,
        [0, 1],
        pieces=2,
        slot_rows=4,
        draft_window=win,
        slot_pools=[0, 1],
        program=_capture,
    )
    out = g.copy(1, [2, 5])
    assert out == [packed]
    # pad_pairs pads [2, 5] -> len 2 -> pack_slots shifts +1 -> [3, 6]
    assert seen_srcs[-1][0][:2] == [3, 6]
    assert seen_srcs[-1][1][:2] == [3, 6]


def test_stage3_register_workers_env_override(monkeypatch):
    cfg = SimpleNamespace(additional_config={}, model_config=SimpleNamespace(hf_config=None))
    monkeypatch.setattr(
        "vllm_torchtpu.platforms.pp_validation.pp_stage3_register_workers",
        lambda _cfg: 8,
    )
    monkeypatch.delenv("TPU_RAIDEN_STAGE3_REGISTER_WORKERS", raising=False)
    assert tc._stage3_register_workers(cfg) == 8

    monkeypatch.setenv("TPU_RAIDEN_STAGE3_REGISTER_WORKERS", "32")
    assert tc._stage3_register_workers(cfg) == 32

    monkeypatch.setenv("TPU_RAIDEN_STAGE3_REGISTER_WORKERS", "0")
    assert tc._stage3_register_workers(cfg) == 8

    monkeypatch.setenv("TPU_RAIDEN_STAGE3_REGISTER_WORKERS", "bad")
    with pytest.raises(ValueError, match="TPU_RAIDEN_STAGE3_REGISTER_WORKERS"):
        tc._stage3_register_workers(cfg)


def test_complete_stage3_async_registrations_drains_done_out_of_order():
    """When future #1 is still running but futures #2 and #3 are done,
    non-blocking _complete_stage3_async_registrations() must complete #2 and #3
    immediately instead of head-of-line blocking behind #1."""
    worker = object.__new__(tc.TPURaidenConnectorWorker)
    completed = []
    lag_noted = []

    f1: Future = Future()
    f2: Future = Future()
    f3: Future = Future()
    f2.set_result("ok2")
    f3.set_result("ok3")

    worker._stage3_register_inflight = {
        "req1": (f1, lambda f: completed.append(("req1", f.result()))),
        "req2": (f2, lambda f: completed.append(("req2", f.result()))),
        "req3": (f3, lambda f: completed.append(("req3", f.result()))),
    }
    worker._note_stage3_register_lag = lambda rid: lag_noted.append(rid)

    # Non-blocking poll must drain req2 and req3 while req1 stays inflight.
    worker._complete_stage3_async_registrations()
    assert completed == [("req2", "ok2"), ("req3", "ok3")]
    assert lag_noted == ["req2", "req3"]
    assert list(worker._stage3_register_inflight.keys()) == ["req1"]

    # Once req1 finishes, wait_for=("req1",) completes it cleanly.
    f1.set_result("ok1")
    worker._complete_stage3_async_registrations(wait_for=("req1",))
    assert completed == [("req2", "ok2"), ("req3", "ok3"), ("req1", "ok1")]
    assert not worker._stage3_register_inflight


def test_admit_owned_shadow_slots_pp7_draft_packed_only_skips_unpacked_shadows(
    monkeypatch,
):
    """End-to-end check on TPURaidenConnectorWorker._admit_owned_shadow_slots
    for PP7 (target + 5 draft layers) with flat=True, stage3_target_packed=True,
    stage3_draft_packed=True:
    - allocates ZERO dead unpacked per-layer draft shadow buffers
    - returned manifest has ONLY TAG_MM3_OWN_PACKED (storage 0) and
      TAG_MM3_DRAFT_PACKED (storage 1)
    - _stage3_shadow_gather is PackedDraftOnlyShadowGather
    - _stage3_target_fp_manifest preserves the full original manifest (target + draft)
    """
    from vllm_torchtpu.distributed.kv_transfer.raiden import owned_packed
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

    monkeypatch.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    monkeypatch.setattr(tc, "_use_raiden_minimax_admission", lambda: True)
    monkeypatch.setattr(rdp.PackedDraftOnlyShadowGather, "precompile", lambda self: None)
    monkeypatch.setattr(tc, "synchronize_tensors", lambda *a, **k: None)

    # Build realistic PP7 manifest: 1 target KV pool + 2 draft layer pools.
    num_blocks = 16
    target_t = torch.zeros((num_blocks, 4, 4, 128), dtype=torch.int8)
    draft0 = torch.zeros((num_blocks, 8, 1, 4, 128), dtype=torch.int8)
    draft1 = torch.zeros((num_blocks, 8, 1, 4, 128), dtype=torch.int8)
    storages = [target_t, draft0, draft1]

    def _entry(tag: str, lname: str, idx: int, t: torch.Tensor) -> rpm.PoolEntry:
        stride = t.element_size() * t.numel() // num_blocks
        return rpm.PoolEntry(
            tag=tag,
            layer_name=lname,
            storage_index=idx,
            base_offset_bytes=0,
            block_stride_bytes=stride,
            num_blocks=num_blocks,
            regions=(
                rpm.RegionSpec(
                    name="page",
                    offset_bytes=0,
                    stride_bytes=stride,
                    unit_bytes=stride,
                    num_units=1,
                    units_per_stride=1,
                ),
            ),
            dtype_tag="int8",
        )

    manifest = rpm.PoolManifest(
        binding="minimax_m3",
        storages=storages,
        pools=[
            _entry("mm3.kv.l59", "layers.59", 0, target_t),
            _entry("mm3.draft.l60", "draft.0", 1, draft0),
            _entry("mm3.draft.l61", "draft.1", 2, draft1),
        ],
    )

    slots = 4
    rows = 5  # chunk=512 / page=128 + 1
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="TPURaidenConnector",
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_connector_extra_config={
                "owned_shadow_slots": slots,
                "owned_shadow_flat": True,
                "stage3_target_packed": True,
                "stage3_draft_packed": True,
                "stage3_owned_chunk_tokens": 512,
                "destination_kv_rank_partitions": 8,
            },
        ),
        cache_config=SimpleNamespace(block_size=128),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dspark"),
        additional_config={},
    )
    worker = object.__new__(tc.TPURaidenConnectorWorker)
    worker.vllm_config = cfg
    worker.is_producer = True
    worker._stage3_packed = None
    worker._stage3_owned_register_async = True
    worker._stage3_pull_chunk_tokens = 512
    worker._stage3_owned_draft = SimpleNamespace(head_ranks=2, split=2)

    fake_target_staging = SimpleNamespace(
        tensor=torch.zeros((slots * rows, 32, 128), dtype=torch.int8),
        row_bytes=4096,
        pools=[target_t],
    )

    def _fake_target_bytes_rows(self, m, num_rows):
        assert num_rows == slots * rows
        self._stage3_target_row = ([("mm3.kv.l59", "int8", 4096)], 4096, 4096)
        self._stage3_target_segments = [(0, 0, 4096)]
        return fake_target_staging

    monkeypatch.setattr(
        tc.TPURaidenConnectorWorker, "_stage3_target_bytes_rows", _fake_target_bytes_rows
    )

    out, wrapped = worker._admit_owned_shadow_slots(manifest, storages)

    # Zero dead unpacked per-layer draft shadows! Only 2 storages total:
    # storage 0 = TAG_MM3_OWN_PACKED, storage 1 = TAG_MM3_DRAFT_PACKED.
    assert len(out.storages) == 2
    assert len(wrapped) == 2
    assert [class_tag(p.tag) for p in out.pools] == [
        owned_packed.TAG_MM3_OWN_PACKED,
        rpm.TAG_MM3_DRAFT_PACKED,
    ]
    assert out.pools[0].storage_index == 0
    assert out.pools[1].storage_index == 1
    assert isinstance(worker._stage3_shadow_gather, rdp.PackedDraftOnlyShadowGather)
    assert worker._stage3_draft_packed_layers == [(60, "draft.0", 0), (61, "draft.1", 1)]
    # Original manifest preserved intact for layout fingerprint!
    assert worker._stage3_target_fp_manifest is manifest
    assert len(worker._stage3_target_fp_manifest.pools) == 3

