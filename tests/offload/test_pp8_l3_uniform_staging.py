"""Unit tests for uniform PP>1 staged offload row sizing under global registry (L3)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload import raiden_store as rstore


def _make_vllm_cfg(pp_size: int, global_reg: str, staging_blocks: int = 8192):
    extra = {
        "staging_blocks": staging_blocks,
        "skip_draft_kv": True,
    }
    if global_reg:
        extra["global_registry_address"] = global_reg
    kv_tc = SimpleNamespace(
        kv_connector="TPUMultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "TPURaidenOffloadingConnector",
                    "kv_connector_extra_config": extra,
                }
            ]
        },
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        kv_transfer_config=kv_tc,
    )


def test_pipeline_offload_row_bytes_noop_without_pp_or_registry():
    cfg_no_pp = _make_vllm_cfg(pp_size=1, global_reg="10.0.0.1:48500")
    assert rs.pipeline_offload_row_bytes(cfg_no_pp, 313344) == 313344

    cfg_no_reg = _make_vllm_cfg(pp_size=8, global_reg="")
    assert rs.pipeline_offload_row_bytes(cfg_no_reg, 313344) == 313344


def test_pipeline_offload_row_bytes_gathers_max_across_pp_stages():
    cfg = _make_vllm_cfg(pp_size=8, global_reg="10.0.0.1:48500")
    rs._PIPELINE_OFFLOAD_ROW_BYTES.pop(id(cfg), None)

    stage_rows = [626688] * 7 + [313344]

    def fake_all_gather(out_list, val, group=None):
        for i, r in enumerate(stage_rows):
            out_list[i] = r

    import torch.distributed as torch_dist

    fake_pp = SimpleNamespace(world_size=8, cpu_group="cpu_grp")

    with (
        mock.patch.object(torch_dist, "is_available", return_value=True),
        mock.patch.object(torch_dist, "is_initialized", return_value=True),
        mock.patch.object(torch_dist, "all_gather_object", side_effect=fake_all_gather),
        mock.patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=fake_pp,
            create=True,
        ),
    ):
        # PP7 (313344 B) must pad up to max across stages (626688 B)
        got = rs.pipeline_offload_row_bytes(cfg, 313344)
        assert got == 626688
        # Cached on subsequent calls without re-invoking collective
        assert rs.pipeline_offload_row_bytes(cfg, 313344) == 626688
        # PP0..6 (626688 B) stay 626688 B
        assert rs.pipeline_offload_row_bytes(cfg, 626688) == 626688

    rs._PIPELINE_OFFLOAD_ROW_BYTES.pop(id(cfg), None)


def test_draft_window_cap_host_protects_4k_window_when_skip_draft_kv():
    from vllm_torchtpu.core.draft_window import DraftWindowGeometry, DraftWindowPool
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    geom = DraftWindowGeometry(
        window_tokens=4096,
        block_tokens=128,
        align_tokens=1024,
        max_live=20,
        finished=128,
    )
    pool = DraftWindowPool(geom)
    # Build a minimal scheduler stub with _skip_draft_kv=True
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._skip_draft_kv = True
    sched._block_pool = SimpleNamespace(blocks=[SimpleNamespace(block_hash=f"h{i}") for i in range(600)])
    fake_job = SimpleNamespace(src_spec=SimpleNamespace(block_ids=np.arange(500)))
    fake_meta = SimpleNamespace(store_jobs={1: fake_job})

    with mock.patch("vllm_torchtpu.core.draft_window.pool", return_value=pool):
        sched._draft_window_note_stores(fake_meta)

    # Because skip_draft_kv=True, NO block hashes are marked host_valid!
    assert len(pool.host_valid) == 0
    # For a 64,000-token (500-block) prompt with 0 local hit, cap_host MUST cap
    # the host load strictly before the 4k sliding window (59,392 tokens),
    # guaranteeing 100% real draft KV on the last 4k tokens (AL=4.04 safe!).
    hashes = [f"h{i}" for i in range(500)]
    cap = pool.cap_host(64000, 0, hashes)
    assert cap is not None
    assert cap == geom.window_start_block(64000) * 128
    assert 64000 - cap >= 4096


def test_padded_pp7_dma_and_xla_pack_unpack_roundtrip():
    # Simulate PP7 (4 main layers) padded to PP0..6's 626688 B row_bytes
    num_blocks = 16
    rows = 8
    # 4 x (16, 4, 1024) uint8 = 4 * 65536 = 262144
    # 4 x (17, 4, 128) uint8  = 4 * 8704  = 34816
    # 4 x (8, 128) float32    = 4 * 4096  = 16384
    # Total payload = 313344 B (153 DMA units); padded target = 626688 B (306 DMA units)
    pools = tuple(
        [rs.PoolGeometry((num_blocks, 16, 4, 1024), "uint8", 1)] * 4
        + [rs.PoolGeometry((num_blocks, 17, 4, 128), "uint8", 1)] * 4
        + [rs.PoolGeometry((num_blocks, 8, 128), "float32", 4)] * 4
    )
    layout_dma = rs.StagingLayout(
        num_blocks=num_blocks,
        rows=rows,
        pools=pools,
        dma=True,
        wide_pages=True,
        min_row_bytes=626688,
    )
    assert layout_dma.payload_bytes == 313344
    assert layout_dma.row_bytes == 626688
    assert layout_dma.staging_shape == (rows, 306, 4, 512)
    plan = layout_dma.dma_plan
    assert plan is not None
    assert max(c.unit + c.units for c in plan) <= 306

    # Also test XLA pack/unpack round-trip preserves every byte identically
    layout_xla = dataclasses.replace(layout_dma, dma=False)
    assert layout_xla.row_bytes == 626688
    assert layout_xla.staging_shape == (rows, 626688 // 128, 128)
    pack_fn = rs.make_pack_fn(layout_xla)
    unpack_fn = rs.make_unpack_fn(layout_xla)
    rng = np.random.default_rng(42)
    arrs = [
        jnp.array(
            rng.integers(0, 255, size=g.shape, dtype=np.uint8)
            if g.dtype == "uint8"
            else rng.standard_normal(g.shape).astype(np.float32)
        )
        for g in pools
    ]
    staging = jnp.zeros(layout_xla.staging_shape, dtype=jnp.int8)
    src_blocks = jnp.array([1, 5, 9], dtype=jnp.int32)
    stg_rows = jnp.array([0, 2, 4], dtype=jnp.int32)
    dst_blocks = jnp.array([2, 6, 10], dtype=jnp.int32)
    packed = pack_fn(staging, arrs, src_blocks, stg_rows)
    unpacked = unpack_fn(arrs, packed, stg_rows, dst_blocks)
    for a, u in zip(arrs, unpacked):
        np.testing.assert_array_equal(np.asarray(u[dst_blocks]), np.asarray(a[src_blocks]))


def test_record_all_ranks_tracks_max_rank_non_draft():
    old = (
        rstore._all_ranks_kv_bytes_per_block,
        rstore._all_ranks_draft_kv_bytes_per_block,
        rstore._max_rank_kv_bytes_per_block,
        rstore._max_rank_non_draft_kv_bytes_per_block,
    )
    try:
        cfgs = [SimpleNamespace(id=i) for i in range(8)]
        all_vals = [626688] * 7 + [313344 + 655360]
        draft_vals = [0] * 7 + [655360]
        with (
            mock.patch.object(
                rstore, "_worker_kv_bytes_per_block", side_effect=lambda c: all_vals[c.id]
            ),
            mock.patch.object(
                rstore, "_worker_draft_kv_bytes_per_block", side_effect=lambda c: draft_vals[c.id]
            ),
        ):
            tot = rstore.record_all_ranks_kv_bytes_per_block(cfgs)
        assert tot == sum(all_vals)
        assert rstore._max_rank_kv_bytes_per_block == 313344 + 655360
        assert rstore._max_rank_non_draft_kv_bytes_per_block == 626688
        # Under skip_draft_kv=True + uniform PP8 L3, 8 * padded_row_bytes(626688) = 5,013,504 B
        assert 8 * rs.padded_row_bytes(rstore._max_rank_non_draft_kv_bytes_per_block) == 5013504
        # Regression test for j-14ce7c88 host OOM: ParallelismConfig exposes `.pp_size`,
        # NOT `.pipeline_parallel_size`! Verify uniform_pp_l3 uses `.pp_size` -> 5,013,504 B!
        parallel_cfg = SimpleNamespace(pp_size=8, tp_size=1, pcp_size=1, dcp_size=1)
        assert not hasattr(parallel_cfg, "pipeline_parallel_size")
        uniform_pp_l3 = int(getattr(parallel_cfg, "pp_size", 1) or 1) > 1
        assert uniform_pp_l3 is True
        # Also verify source of raiden_store.py checks `pp_size` (not `pipeline_parallel_size`)
        import inspect

        spec_src = inspect.getsource(rstore.TPURaidenStoreOffloadingSpec.__init__)
        assert 'getattr(parallel, "pp_size"' in spec_src
        assert 'getattr(parallel, "pipeline_parallel_size"' not in spec_src
    finally:
        (
            rstore._all_ranks_kv_bytes_per_block,
            rstore._all_ranks_draft_kv_bytes_per_block,
            rstore._max_rank_kv_bytes_per_block,
            rstore._max_rank_non_draft_kv_bytes_per_block,
        ) = old
