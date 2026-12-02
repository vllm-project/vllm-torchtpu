# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Wave-10 S3a/S3b Raiden Stage-3 NHD P/D optimizations."""

from __future__ import annotations

import dataclasses
import os
import threading
import types
from unittest.mock import MagicMock

import pytest

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.block_major_pool import flat_manager_ids, manager_ids_from_flat
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import byte_spans as rbs
from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import TAG_GDN_STATE
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    raiden_qwen35_admission_topology,
)


class _FakeStorage:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    def __init__(
        self, shape: tuple[int, ...], itemsize: int, dtype: str, ptr: int
    ) -> None:
        self.shape = shape
        self._itemsize = itemsize
        self.dtype = dtype
        self._storage = _FakeStorage(ptr)
        n = 1
        for d in shape:
            n *= d
        self.nbytes = n * itemsize

    def element_size(self) -> int:
        return self._itemsize

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def storage_offset(self) -> int:
        return 0


def _qwen36_geometry() -> rpm.GdnHeadGeometry:
    # Qwen3.6-27B TP=2 per-rank GDN geometry: 8 key heads, 24 value heads, d=128.
    return rpm.GdnHeadGeometry(
        local_key_heads=8,
        local_value_heads=24,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_size=4,
    )


def _qwen36_fixture(
    *, block_major: bool, include_mtp: bool = True, num_blocks: int = 8
):
    page_tokens = 1664
    token_bytes = 1024
    region_bytes = page_tokens * token_bytes  # 1,703,936 B
    num_fa_target = 16
    num_regions = num_fa_target + (1 if include_mtp else 0)
    fa_layers = [
        f"model.layers.{i * 4 + 3}.self_attn.attn" for i in range(num_fa_target)
    ]
    layer_index_by_name: dict[str, int] = {}
    if include_mtp:
        mtp_name = "mtp.layers.0.self_attn.attn"
        fa_layers.append(mtp_name)
        layer_index_by_name[mtp_name] = 64

    gdn_groups_layers: list[list[str]] = [[], [], []]
    for blk in range(num_fa_target):
        for g in range(3):
            gdn_groups_layers[g].append(f"model.layers.{blk * 4 + g}.linear_attn")

    if block_major:
        raw = _FakeTensor(
            (num_blocks, num_regions, page_tokens, 1, 4, 256),
            1,
            "torch.float8_e4m3fn",
            ptr=0x100000,
        )
        raw_tensors = (raw,)
        pool_index_by_layer: dict[str, int] = {}
        named: dict[str, object] = {}
        for r, name in enumerate(fa_layers):
            named[name] = raw
            pool_index_by_layer[name] = r
        for g in range(3):
            for blk, name in enumerate(gdn_groups_layers[g]):
                named[name] = [raw]
                pool_index_by_layer[name] = blk
        bm_layout = types.SimpleNamespace(
            num_blocks=num_blocks,
            num_pools=num_regions,
            split=1,
            pool_index_by_layer=pool_index_by_layer,
        )
    else:
        raw_tensors = tuple(
            _FakeTensor(
                (num_blocks, page_tokens, 1, 4, 256),
                1,
                "torch.float8_e4m3fn",
                ptr=0x200000 + r * 0x10000,
            )
            for r in range(num_regions)
        )
        named = {}
        for r, name in enumerate(fa_layers):
            named[name] = raw_tensors[r]
        for g in range(3):
            for blk, name in enumerate(gdn_groups_layers[g]):
                named[name] = [raw_tensors[blk]]
        bm_layout = None

    fa_group = types.SimpleNamespace(
        layer_names=tuple(fa_layers),
        kv_cache_spec=types.SimpleNamespace(
            block_size=page_tokens,
            num_kv_heads=2,
            head_size=256,
            page_size_bytes=region_bytes,
        ),
    )
    mamba_groups = tuple(
        types.SimpleNamespace(
            layer_names=tuple(gdn_groups_layers[g]),
            kv_cache_spec=types.SimpleNamespace(
                shapes=((3, 5120), (24, 128, 128)),
                dtypes=("torch.float32", "torch.float32"),
                page_size_bytes=region_bytes,
            ),
        )
        for g in range(3)
    )
    ordinals = {name: g for g in range(3) for name in gdn_groups_layers[g]}
    return (
        named,
        (fa_group, *mamba_groups),
        raw_tensors,
        ordinals,
        bm_layout,
        layer_index_by_name,
    )


def _make_vllm_config(*, tp: int, pcp: int = 1, dp: int = 1, pp: int = 1, dcp: int = 1):
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
        ),
        cache_config=types.SimpleNamespace(block_size=1664),
        kv_transfer_config=types.SimpleNamespace(kv_connector_extra_config={}),
    )


# --- S3a tests ---------------------------------------------------------------


@pytest.mark.parametrize(
    "is_producer,tp,expected",
    [
        (True, 2, "tp2_prefill"),
        (False, 2, "tp2_decode"),
        (True, 4, "tp4_prefill"),
        (False, 4, "tp4_decode"),
    ],
)
def test_s3a_nhd_identity_tp_topology_admitted(is_producer, tp, expected):
    cfg = _make_vllm_config(tp=tp)
    assert (
        raiden_qwen35_admission_topology(
            cfg, is_producer=is_producer, seq_on_lane=False
        )
        == expected
    )


@pytest.mark.parametrize(
    "is_producer,tp,pcp,dp,dcp",
    [
        (True, 8, 1, 1, 1),
        (False, 8, 1, 1, 8),
        (True, 2, 2, 1, 1),
        (False, 2, 1, 1, 2),
        (True, 1, 1, 1, 1),
    ],
)
def test_s3a_nhd_non_identity_topologies_still_rejected(is_producer, tp, pcp, dp, dcp):
    cfg = _make_vllm_config(tp=tp, pcp=pcp, dp=dp, dcp=dcp)
    with pytest.raises(ValueError):
        raiden_qwen35_admission_topology(
            cfg, is_producer=is_producer, seq_on_lane=False
        )


def test_s3a_manager_ids_from_flat_round_trip():
    for num_pools in (1, 4, 17):
        for pool_idx in range(num_pools):
            for mgr_id in (0, 1, 7, 2372):
                flat = flat_manager_ids(mgr_id, pool_idx, num_pools)
                assert manager_ids_from_flat(flat, num_pools) == mgr_id


def test_s3a_block_major_spec_gate_opt_in_and_rejects_kimi(monkeypatch):
    from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager

    def _mgr(arch: str | None):
        vcfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(architecture=arch)
        )
        runner = types.SimpleNamespace(
            speculative_config=object(),
            parallel_config=types.SimpleNamespace(
                decode_context_parallel_size=1, pipeline_parallel_size=1
            ),
            use_spmd=False,
            vllm_config=vcfg,
        )
        return KVCacheManager(runner)

    monkeypatch.setattr(tpu_envs, "VLLM_TPU_BLOCK_MAJOR_KV_SPEC", False)
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _mgr("Qwen3_5ForConditionalGeneration")._check_block_major_pool_supported()

    monkeypatch.setattr(tpu_envs, "VLLM_TPU_BLOCK_MAJOR_KV_SPEC", True)
    _mgr("Qwen3_5ForConditionalGeneration")._check_block_major_pool_supported()
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        _mgr("KimiK3ForConditionalGeneration")._check_block_major_pool_supported()


# --- S3b pool coalescing tests -----------------------------------------------


@pytest.mark.parametrize("include_mtp,expected_regions", [(True, 17), (False, 16)])
def test_s3b_block_major_coalesces_to_4_pools_with_pr106_abi(
    include_mtp, expected_regions
):
    named, groups, raws, ordinals, bm_layout, layer_idx = _qwen36_fixture(
        block_major=True, include_mtp=include_mtp
    )
    geom = _qwen36_geometry()
    uncoalesced = rpm.build_qwen35_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raws,
        gdn_geometry=geom,
        mamba_group_ordinal_by_layer=ordinals,
        block_major=bm_layout,
        layer_index_by_name=layer_idx,
        coalesce_pools=False,
    )
    assert len(uncoalesced.storages) == 1
    assert len(uncoalesced.pools) == expected_regions + 96

    coalesced = rpm.build_qwen35_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raws,
        gdn_geometry=geom,
        mamba_group_ordinal_by_layer=ordinals,
        block_major=bm_layout,
        layer_index_by_name=layer_idx,
        coalesce_pools=True,
    )
    assert coalesced.binding == rpm.BINDING_ALIASED_RAW
    assert len(coalesced.storages) == 1
    assert len(coalesced.pools) == 4
    assert coalesced.tag_counts() == {
        "fa": 1,
        "gdn.state.g0": 1,
        "gdn.state.g1": 1,
        "gdn.state.g2": 1,
    }
    assert rpm.verify_storage_binding(coalesced, named, raws) == 1

    region_bytes = 1664 * 1024
    row_bytes = expected_regions * region_bytes
    fa_pool = coalesced.pools[0]
    assert fa_pool.tag == "fa"
    assert fa_pool.base_offset_bytes == 0
    assert fa_pool.block_stride_bytes == row_bytes
    assert fa_pool.live_bytes_per_block == row_bytes
    assert rlf.fa_page_tokens(coalesced) == 1664
    (fa_reg,) = fa_pool.regions
    assert fa_reg.name == rpm.FA_BLOCK_ROW_REGION_NAME
    assert (fa_reg.num_units, fa_reg.units_per_stride, fa_reg.unit_bytes) == (
        expected_regions,
        1664,
        1024,
    )

    ssm_bytes = 24 * 128 * 128 * 4  # 1,572,864 B
    conv_bytes = 3 * 5120 * 4  # 61,440 B
    state_bytes = ssm_bytes + conv_bytes  # 1,634,304 B = 1,596 * 1,024 B
    assert state_bytes == 1_634_304
    for g in range(3):
        pool = coalesced.pools[1 + g]
        assert pool.tag == f"{TAG_GDN_STATE}.g{g}"
        assert pool.base_offset_bytes == 0
        assert pool.block_stride_bytes == row_bytes
        assert pool.live_bytes_per_block == 16 * state_bytes
        (reg,) = pool.regions
        assert (reg.offset_bytes, reg.stride_bytes, reg.unit_bytes, reg.num_units) == (
            0,
            region_bytes,
            state_bytes,
            16,
        )

    # Fingerprints distinguish coalesced from uncoalesced while keeping
    # uncoalesced payloads free of coalesced_pools metadata.
    getter = lambda _t: ((5, 4, 3, 2, 1, 0), rlf.EXPECTED_FA_TILES, 8)  # noqa: E731
    pkg = lambda _name: "test-1.0"  # noqa: E731
    fp_u, pay_u = rlf.measured_fa_layout_fingerprint(
        uncoalesced, block_major=True, layout_getter=getter, package_version=pkg
    )
    fp_c, pay_c = rlf.measured_fa_layout_fingerprint(
        coalesced, block_major=True, layout_getter=getter, package_version=pkg
    )
    assert fp_u != fp_c
    assert "coalesced_pools" not in pay_u
    assert pay_c["coalesced_pools"] is True
    assert pay_c["coalesced_pool_geometry"]["fa"]["count"] == 1


def test_s3b_layer_major_coalesces_113_to_65_pools():
    named, groups, raws, ordinals, _, layer_idx = _qwen36_fixture(
        block_major=False, include_mtp=True
    )
    manifest = rpm.build_qwen35_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raws,
        gdn_geometry=_qwen36_geometry(),
        mamba_group_ordinal_by_layer=ordinals,
        block_major=None,
        layer_index_by_name=layer_idx,
        coalesce_pools=True,
    )
    assert len(manifest.storages) == 17
    assert len(manifest.pools) == 65
    assert manifest.tag_counts() == {
        "fa": 17,
        "gdn.state.g0": 16,
        "gdn.state.g1": 16,
        "gdn.state.g2": 16,
    }
    for pool in manifest.pools:
        if pool.tag.startswith("gdn.state."):
            assert pool.base_offset_bytes == 0
            assert pool.live_bytes_per_block == 1_634_304


def test_s3b_coalesce_rejects_broken_ssm_conv_abi():
    named, groups, raws, ordinals, bm_layout, layer_idx = _qwen36_fixture(
        block_major=True, include_mtp=True
    )
    manifest = rpm.build_qwen35_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raws,
        gdn_geometry=_qwen36_geometry(),
        mamba_group_ordinal_by_layer=ordinals,
        block_major=bm_layout,
        layer_index_by_name=layer_idx,
        coalesce_pools=False,
    )
    # Shift one conv pool offset away from ssm_base + ssm_live.
    for i, pool in enumerate(manifest.pools):
        if pool.tag.startswith("gdn.conv."):
            manifest.pools[i] = dataclasses.replace(
                pool, base_offset_bytes=pool.base_offset_bytes + 1024
            )
            break
    with pytest.raises(rpm.ManifestError, match="SSM-then-conv"):
        rpm.coalesce_qwen35_pool_manifest(manifest, block_major=bm_layout)


def test_s3b_lower_block_major_fa_and_coalesced_gdn_spans():
    reg = rbs.lower_block_major_fa_spans(
        num_tokens=8000,
        page_tokens=1664,
        token_bytes=1024,
        num_regions=17,
        block_ids=[10, 11, 12, 13, 14],
        dst_unit_ordinal=1,
    )
    region_bytes = 1664 * 1024
    row_bytes = 17 * region_bytes
    assert reg.tag == "fa"
    assert reg.dst_space_version == 1
    assert reg.declared_bytes == 5 * row_bytes
    assert len(reg.spans) == 5
    for p in range(5):
        s = reg.spans[p]
        assert (s.src_block_ordinal, s.dst_offset_bytes, s.size_bytes, s.count) == (
            p,
            p * row_bytes,
            row_bytes,
            1,
        )
        assert s.dst_unit_ordinal == 1

    gdn_reg = rbs.lower_coalesced_gdn_state_spans(
        tag="gdn.state.g0",
        block_id=42,
        live_bytes_per_block=16 * 1_634_304,
        dst_unit_ordinal=1,
    )
    assert gdn_reg.block_ids == (42,)
    assert gdn_reg.declared_bytes == 16 * 1_634_304
    assert gdn_reg.dst_space_version == 0
    assert gdn_reg.spans == (
        rbs.PoolByteSpan(0, 0, 0, 0, 16 * 1_634_304, dst_unit_ordinal=1),
    )


def test_s3b_staging_hints_count_coalesced_gdn_state():
    named, groups, raws, ordinals, bm_layout, layer_idx = _qwen36_fixture(
        block_major=True, include_mtp=True
    )
    manifest = rpm.build_qwen35_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=raws,
        gdn_geometry=_qwen36_geometry(),
        mamba_group_ordinal_by_layer=ordinals,
        block_major=bm_layout,
        layer_index_by_name=layer_idx,
        coalesce_pools=True,
    )
    worker = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    worker.is_producer = True
    worker.vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        cache_config=types.SimpleNamespace(block_size=1664),
        model_config=types.SimpleNamespace(max_model_len=106496),
    )
    hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
    # 64 FA pages + 3 Mamba group state blocks = 67 on single storage 0.
    assert hints == [67, 67, 67, 67]


# --- S3b shm submit-state sync tests -----------------------------------------


def test_s3b_shm_submit_sync_ring_wrap_and_overflow_fallback(tmp_path):
    shm_dir = str(tmp_path)
    path, fd0, mm0 = tc._Stage3ShmSubmitSync._create_backing(2, shm_dir=shm_dir)
    r0 = tc._Stage3ShmSubmitSync(fd0, mm0, tp_rank=0, tp_size=2)
    r1 = tc._Stage3ShmSubmitSync.from_path(path, tp_rank=1, tp_size=2)
    os.unlink(path)
    assert list(tmp_path.iterdir()) == []

    # Shared rendezvous only used when payload overflows 4,080 B slot.
    bcast_calls = 0
    bcast_box: list[dict[str, str]] = []
    barrier = threading.Barrier(2)

    class _FakeGroup:
        def broadcast_object(self, obj, src=0):
            nonlocal bcast_calls
            if obj:
                bcast_box.clear()
                bcast_box.append(dict(obj))
            bcast_calls += 1
            barrier.wait()
            res = dict(bcast_box[0])
            barrier.wait()
            return res

    grp = _FakeGroup()
    steps: list[dict[str, str]] = [
        {} if i % 3 == 0 else {f"req-{i}-a": "accepted", f"req-{i}-b": "failed"}
        for i in range(40)  # > 2.5x the 16-slot ring depth
    ]
    steps[20] = {"req-u": "uncertain"}
    oversized = {f"req-big-{j:04d}": "accepted" for j in range(400)}
    steps.append(oversized)

    got_r1: list[dict[str, str]] = []

    def _follower():
        for _ in steps:
            got_r1.append(r1.broadcast_states({}, grp))

    t = threading.Thread(target=_follower)
    t.start()
    for st in steps:
        out0 = r0.broadcast_states(st, grp)
        assert out0 == st
    t.join(timeout=10.0)
    assert not t.is_alive()
    assert got_r1 == steps
    # Only the single oversized step touched broadcast_object (once per rank).
    assert bcast_calls == 2
    r0.close()
    r1.close()
    assert list(tmp_path.iterdir()) == []


def test_s3b_shm_submit_sync_try_init_unlinks_and_multihost_falls_back(
    monkeypatch, tmp_path
):
    barrier = threading.Barrier(2)
    bcast_val: list[object] = [None]
    gather_vals: list[object] = [None, None]

    def _make_group(rank: int):
        def _bcast(obj, src=0):
            if rank == src:
                bcast_val[0] = obj
            barrier.wait()
            out = bcast_val[0]
            barrier.wait()
            return out

        return types.SimpleNamespace(cpu_group=object(), broadcast_object=_bcast)

    def _fake_all_gather(out_list, val, group=None):
        idx = 0 if threading.current_thread().name == "r0" else 1
        gather_vals[idx] = val
        barrier.wait()
        out_list[0], out_list[1] = gather_vals[0], gather_vals[1]
        barrier.wait()

    monkeypatch.setattr(tc.torch.distributed, "all_gather_object", _fake_all_gather)

    results: list[object] = [None, None]

    def _run(rank: int):
        results[rank] = tc._Stage3ShmSubmitSync.try_init(
            tp_rank=rank, tp_size=2, tp_group=_make_group(rank), shm_dir=str(tmp_path)
        )

    t0 = threading.Thread(target=_run, args=(0,), name="r0")
    t1 = threading.Thread(target=_run, args=(1,), name="r1")
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert isinstance(results[0], tc._Stage3ShmSubmitSync)
    assert isinstance(results[1], tc._Stage3ShmSubmitSync)
    # Unlinked immediately after handshake (zero leaked files even on SIGKILL).
    assert list(tmp_path.iterdir()) == []
    results[0].close()
    results[1].close()

    # Multi-host mismatch: rank 1 sees different hostname -> both fall back cleanly.
    real_gethostname = tc.socket.gethostname
    monkeypatch.setattr(
        tc.socket,
        "gethostname",
        lambda: "host-a" if threading.current_thread().name == "r0" else "host-b",
    )
    results = [None, None]
    t0 = threading.Thread(target=_run, args=(0,), name="r0")
    t1 = threading.Thread(target=_run, args=(1,), name="r1")
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    monkeypatch.setattr(tc.socket, "gethostname", real_gethostname)
    assert results == [None, None]
    assert list(tmp_path.iterdir()) == []


def test_s3b_connector_sync_respects_flag_default_off(monkeypatch):
    worker = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
    worker.tp_rank = 1
    worker.tp_size = 2
    worker._stage3_tp_submits = {"req-1"}
    worker._stage3_inflight_submits = {"req-1"}
    worker._stage3_controller_accepted = set()
    worker._stage3_terminal_loads = set()
    worker._stage3_pending_controller_failures = {}
    worker._load_block_ids = {"req-1": [1]}
    grp = MagicMock()
    grp.broadcast_object.return_value = {"req-1": "accepted"}
    monkeypatch.setattr(tc, "get_tp_group", lambda: grp)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STAGE3_SHM_SYNC", False)
    worker._sync_stage3_tp_submit_states()
    grp.broadcast_object.assert_called_once_with({}, src=0)
    assert "req-1" in worker._stage3_controller_accepted
    assert not worker._stage3_tp_submits
