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
"""Unit tests for Gemma 4 pure-attention HMA Raiden Stage-3 admission."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_tp_identity_row_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    GEMMA4_LAYOUT_FINGERPRINT_SCHEMA,
    measured_gemma4_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    raiden_gemma4_admission_topology,
    validate_raiden_pd_config,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    _STAGE3_NULL_BLOCK_ID,
    TPURaidenConnector,
    TPURaidenConnectorWorker,
    _prefix_aware_load_enabled,
    _raiden_dp_rank,
    _stage3_skipped_window_pages,
    _Stage3Dsv4Pool,
    _Stage3TransferGroup,
)


class _FakeStorage:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        ptr: int,
        dtype: str = "torch.float8_e4m3fn",
        itemsize: int = 1,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self._itemsize = itemsize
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


def _make_gemma4_tp2_caches(
    num_blocks: int = 16, num_regions: int = 2, fa_block_size: int = 256
):
    """Build a 2-region miniature of Gemma 4 31B TP=2 HMA (5 SWA + 1 FA)."""
    storages = [
        _FakeTensor((num_blocks, 256, 4, 1024), ptr=1000 + i)
        for i in range(num_regions)
    ]
    named: dict[str, _FakeTensor] = {}
    groups = []
    # 5 SWA groups (local n_kv=8, head_dim=256, window=1024)
    for g in range(5):
        names = []
        for r in range(num_regions):
            layer_idx = r * 6 + g
            name = f"model.layers.{layer_idx}.self_attn.attn"
            named[name] = storages[r]
            names.append(name)
        groups.append(
            SimpleNamespace(
                layer_names=names,
                kv_cache_spec=SimpleNamespace(
                    block_size=256,
                    num_kv_heads=8,
                    head_size=256,
                    sliding_window=1024,
                ),
            )
        )
    # 1 FA group (local n_kv=2, head_dim=512, k_eq_v still stores K and V)
    fa_names = []
    for r in range(num_regions):
        layer_idx = r * 6 + 5
        name = f"model.layers.{layer_idx}.self_attn.attn"
        named[name] = storages[r]
        fa_names.append(name)
    groups.append(
        SimpleNamespace(
            layer_names=fa_names,
            kv_cache_spec=SimpleNamespace(
                block_size=fa_block_size,
                num_kv_heads=2,
                head_size=512,
                sliding_window=None,
            ),
        )
    )
    return named, groups, storages


def test_gemma4_manifest_tp2_padded_and_subpage():
    named, groups, _ = _make_gemma4_tp2_caches(num_blocks=16, fa_block_size=256)
    manifest = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
    )
    assert manifest.binding == rpm.BINDING_PRIVATE_TYPED
    assert len(manifest.storages) == 2
    assert len(manifest.pools) == 12
    assert rpm.verify_storage_binding(manifest, named, ()) == 2
    geo = manifest.geometry_by_tag()
    assert geo["fa.swa.g0"] == {
        "num_blocks": 16,
        "block_stride_bytes": 1048576,
        "live_bytes_per_block": 1048576,
    }
    # Global attention at TP=2 occupies only the first 128 of 256 rows (512 KiB).
    assert geo["fa.g5"] == {
        "num_blocks": 16,
        "block_stride_bytes": 1048576,
        "live_bytes_per_block": 524288,
    }

    # With sub-page packing (fa_block_size=512), both halves of the page are live.
    named2, groups2, _ = _make_gemma4_tp2_caches(num_blocks=16, fa_block_size=512)
    manifest2 = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named2, kv_cache_groups=groups2, raw_tensors=()
    )
    assert manifest2.geometry_by_tag()["fa.g5"]["live_bytes_per_block"] == 1048576


def test_gemma4_manifest_rejects_same_group_alias_and_rank5():
    named, groups, storages = _make_gemma4_tp2_caches(num_blocks=4, num_regions=2)
    named["model.layers.6.self_attn.attn"] = storages[0]
    with pytest.raises(rpm.ManifestError, match="share an array"):
        rpm.build_gemma4_pool_manifest(
            named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
        )

    named5, groups5, _ = _make_gemma4_tp2_caches(num_blocks=4, num_regions=1)
    named5["model.layers.0.self_attn.attn"] = _FakeTensor((4, 256, 4, 4, 256), ptr=9)
    with pytest.raises(rpm.ManifestError, match="rank-4"):
        rpm.build_gemma4_pool_manifest(
            named_kv_caches=named5, kv_cache_groups=groups5, raw_tensors=()
        )


def test_gemma4_layout_fingerprint_distinguishes_tp_and_live_bytes():
    named_a, groups_a, _ = _make_gemma4_tp2_caches(num_blocks=8, fa_block_size=256)
    named_b, groups_b, _ = _make_gemma4_tp2_caches(num_blocks=32, fa_block_size=256)
    named_c, groups_c, _ = _make_gemma4_tp2_caches(num_blocks=8, fa_block_size=512)
    m_a = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named_a, kv_cache_groups=groups_a, raw_tensors=()
    )
    m_b = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named_b, kv_cache_groups=groups_b, raw_tensors=()
    )
    m_c = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named_c, kv_cache_groups=groups_c, raw_tensors=()
    )
    getter = lambda _t: ((3, 2, 1, 0), ((4, 128), (4, 1)), 0)  # noqa: E731
    ver = lambda _p: "1.0"  # noqa: E731
    fp_a, payload_a = measured_gemma4_layout_fingerprint(
        m_a, tp_size=2, rope_in_graph=False, layout_getter=getter, package_version=ver
    )
    fp_b, _ = measured_gemma4_layout_fingerprint(
        m_b, tp_size=2, rope_in_graph=False, layout_getter=getter, package_version=ver
    )
    fp_c, _ = measured_gemma4_layout_fingerprint(
        m_c, tp_size=2, rope_in_graph=False, layout_getter=getter, package_version=ver
    )
    fp_tp4, _ = measured_gemma4_layout_fingerprint(
        m_a, tp_size=4, rope_in_graph=False, layout_getter=getter, package_version=ver
    )
    assert payload_a["schema"] == GEMMA4_LAYOUT_FINGERPRINT_SCHEMA
    assert fp_a == fp_b  # independent of num_blocks
    assert fp_a != fp_c  # catches subpage_split mismatch
    assert fp_a != fp_tp4  # catches TP mismatch


def test_lower_tp_identity_row_spans_routes_each_rank_and_trims_tail():
    # Global layer at TP=2: 256 tokens/page, 128 live rows of 4096 B (2 tok/row).
    # 259 tokens -> 1 full page (524288 B) + 3 tail tokens -> ceil(3/2)=2 rows (8192 B).
    reg1 = lower_tp_identity_row_spans(
        tag="fa.g5",
        num_tokens=259,
        tp_rank=1,
        tp_size=2,
        page_tokens=256,
        live_bytes_per_block=524288,
        row_bytes=4096,
        block_ids=[7, 19],
    )
    assert reg1.dst_space_version == 1
    assert reg1.block_ids == (7, 19)
    assert len(reg1.spans) == 2
    assert reg1.spans[0].size_bytes == 524288
    assert reg1.spans[0].dst_offset_bytes == 0
    assert reg1.spans[0].dst_unit_ordinal == 1
    assert reg1.spans[1].size_bytes == 8192
    assert reg1.spans[1].dst_offset_bytes == 524288
    assert reg1.spans[1].dst_unit_ordinal == 1
    assert reg1.declared_bytes == 524288 + 8192

    reg_tp1 = lower_tp_identity_row_spans(
        tag="fa.g5",
        num_tokens=1,
        tp_rank=0,
        tp_size=1,
        page_tokens=256,
        live_bytes_per_block=524288,
        row_bytes=4096,
        block_ids=[3],
    )
    assert reg_tp1.spans[0].dst_unit_ordinal is None
    assert reg_tp1.spans[0].size_bytes == 4096


def test_gemma4_staging_hints_cap_swa_groups():
    named, groups, _ = _make_gemma4_tp2_caches(num_blocks=200, num_regions=2)
    manifest = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
    )
    worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
    worker.is_producer = False
    worker._stage3_fa_window_blocks = 0
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=9216),
        cache_config=SimpleNamespace(block_size=256),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
    )
    hints = worker._raiden_staging_blocks_per_pool(manifest, groups)
    # 9216 / 256 = 36 FA pages + 5 SWA groups * 5 max live pages = 61 per storage.
    assert set(hints) == {61}
    # With sub-page packing (fa_block_size=512), 9216 / 512 = 18 FA pages -> 43.
    named_sp2, groups_sp2, _ = _make_gemma4_tp2_caches(
        num_blocks=200, num_regions=2, fa_block_size=512
    )
    manifest_sp2 = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named_sp2, kv_cache_groups=groups_sp2, raw_tensors=()
    )
    assert set(worker._raiden_staging_blocks_per_pool(manifest_sp2, groups_sp2)) == {43}
    # Confirm 5 is a true upper bound across every token count up to 9216.
    max_kept = max(
        ((n + 255) // 256)
        - _stage3_skipped_window_pages(
            num_tokens=n, page_tokens=256, window_tokens=1024
        )
        for n in range(1, 9217)
    )
    assert max_kept == 5


def test_gemma4_validation_and_dense_dp_rank(monkeypatch, raiden_pd_env):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architecture="Gemma4ForCausalLM"),
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=True, kv_connector_extra_config={}
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=4,
            data_parallel_rank=0,
            data_parallel_index=3,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
    )
    assert _raiden_dp_rank(cfg.parallel_config) == 3

    raiden_pd_env(TPU_RAIDEN_GEMMA4_ADMISSION="1")
    monkeypatch.delenv("TPU_RAIDEN_DST_SHARDS", raising=False)
    with pytest.raises(ValueError, match="TPU_RAIDEN_DST_SHARDS=2"):
        validate_raiden_pd_config(cfg, seq_on_lane=False)

    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "2")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    with pytest.raises(ValueError, match="TPU_RAIDEN_TRANSFER_PARALLELISM=2"):
        validate_raiden_pd_config(cfg, seq_on_lane=False)

    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "2")
    assert validate_raiden_pd_config(cfg, seq_on_lane=False) == (
        "TPU_RAIDEN_GEMMA4_ADMISSION"
    )
    assert (
        raiden_gemma4_admission_topology(cfg, is_producer=False, seq_on_lane=False)
        == "dp4tp2_decode"
    )
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    assert validate_raiden_pd_config(cfg, seq_on_lane=False) == (
        "TPU_RAIDEN_GEMMA4_ADMISSION"
    )
    monkeypatch.delenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", raising=False)

    assert validate_raiden_pd_config(cfg, seq_on_lane=True) == (
        "TPU_RAIDEN_GEMMA4_ADMISSION"
    )

    # MagicMock without integer data_parallel_index falls back to data_parallel_rank.
    mock_pc = MagicMock()
    mock_pc.data_parallel_rank = 2
    assert _raiden_dp_rank(mock_pc) == 2


_CONN_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"


class _IdleRaidenEngine:
    def poll_stats(self):
        return [], [], []


def _make_consumer_worker(
    *, load_failure_policy: str = "fail", tp_rank: int = 0, tp_size: int = 2
) -> TPURaidenConnectorWorker:
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {"raiden_pd_send_completion": False}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_role = "kv_consumer"
    cfg.kv_transfer_config.is_kv_producer = False
    cfg.kv_transfer_config.kv_load_failure_policy = load_failure_policy
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = 256
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.max_model_len = 2304
    cfg.model_config.architecture = "Gemma4ForCausalLM"
    cfg.model_config.hf_config = SimpleNamespace(num_key_value_heads=4)
    cfg.model_config.hf_text_config = SimpleNamespace()
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.data_parallel_index = 0
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    with (
        patch(f"{_CONN_MOD}.get_tensor_model_parallel_rank", return_value=tp_rank),
        patch(
            f"{_CONN_MOD}.get_tensor_model_parallel_world_size", return_value=tp_size
        ),
        patch(f"{_CONN_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
    ):
        worker = TPURaidenConnectorWorker(cfg)
    worker._raiden_transfer_engine = _IdleRaidenEngine()
    return worker


def test_gemma4_disables_early_uncertain_load_failure(monkeypatch, raiden_pd_env):
    monkeypatch.setattr(f"{_CONN_MOD}.dist_utils.get_raiden_inline_load", lambda: False)
    # Default GLM admission enables early block-level invalidation under fail policy.
    glm_worker = _make_consumer_worker(load_failure_policy="fail")
    assert glm_worker._stage3_fail_uncertain_loads_early is True

    # Gemma 4 HMA disables it so vLLM 0.34+ does not crash in _handle_invalid_blocks.
    raiden_pd_env(TPU_RAIDEN_GEMMA4_ADMISSION="1")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "2")
    g4_worker = _make_consumer_worker(load_failure_policy="fail")
    assert g4_worker._stage3_fail_uncertain_loads_early is False

    # Once an uncertain load expires, it resolves via failed_recving without leaking 0.
    g4_worker._stage3_source_req_ids["req-uncertain"] = "src-uncertain"
    g4_worker._load_block_ids["req-uncertain"] = [_STAGE3_NULL_BLOCK_ID, 17, 19]
    g4_worker._stage3_pending_controller_failures["req-uncertain"] = 0.0
    results = g4_worker.get_transfer_results(set())
    assert results.finished_recving == {"req-uncertain"}
    assert results.failed_recving == {"req-uncertain"}
    assert g4_worker.get_block_ids_with_load_errors() == set()


@pytest.mark.parametrize(
    "block_ids",
    [[_STAGE3_NULL_BLOCK_ID, _STAGE3_NULL_BLOCK_ID, 41, 43], [_STAGE3_NULL_BLOCK_ID]],
)
@pytest.mark.parametrize("inline_load", [False, True])
def test_gemma4_record_load_failure_filters_null_block_id(
    block_ids, inline_load, monkeypatch, raiden_pd_env
):
    monkeypatch.setattr(
        f"{_CONN_MOD}.dist_utils.get_raiden_inline_load", lambda: inline_load
    )
    raiden_pd_env(TPU_RAIDEN_GEMMA4_ADMISSION="1")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "2")
    worker = _make_consumer_worker(load_failure_policy="fail")
    worker._record_stage3_load_failure("req-fail", block_ids)
    assert _STAGE3_NULL_BLOCK_ID not in worker._failed_block_ids

    results = worker.get_transfer_results(set())
    assert results.finished_recving == {"req-fail"}
    expected_non_null = {b for b in block_ids if b != _STAGE3_NULL_BLOCK_ID}
    if inline_load:
        assert results.failed_recving == set()
        assert worker.get_block_ids_with_load_errors() == expected_non_null
    else:
        assert results.failed_recving == {"req-fail"}
        assert worker.get_block_ids_with_load_errors() == set()


def test_non_gemma4_record_load_failure_preserves_block_zero(
    monkeypatch, raiden_pd_env
):
    monkeypatch.setattr(f"{_CONN_MOD}.dist_utils.get_raiden_inline_load", lambda: True)
    worker = _make_consumer_worker(load_failure_policy="fail")
    worker._record_stage3_load_failure("req-glm", [0, 41])
    assert worker.get_block_ids_with_load_errors() == {0, 41}


def _make_gemma4_wire_worker(
    *, fa_page_tokens: int = 512, fa_live_bytes: int = 1048576
) -> TPURaidenConnectorWorker:
    worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
    worker._stage3_state_group_count = 0
    worker._stage3_fa_window_blocks = 0
    worker._stage3_dsv4_transfer_groups = tuple(
        _Stage3TransferGroup(cache_group_index=g, page_tokens=256, window_tokens=1024)
        for g in range(5)
    ) + (
        _Stage3TransferGroup(
            cache_group_index=5, page_tokens=fa_page_tokens, window_tokens=None
        ),
    )
    worker._stage3_dsv4_plan = tuple(
        _Stage3Dsv4Pool(
            tag=f"fa.swa.g{g}",
            plan_position=g,
            page_tokens=256,
            live_bytes_per_block=1048576,
            row_bytes=4096,
        )
        for g in range(5)
    ) + (
        _Stage3Dsv4Pool(
            tag="fa.g5",
            plan_position=5,
            page_tokens=fa_page_tokens,
            live_bytes_per_block=fa_live_bytes,
            row_bytes=4096,
        ),
    )
    return worker


def test_gemma4_prefix_aware_load_wire_args_and_divergent_flag(
    monkeypatch, raiden_pd_env
):
    monkeypatch.setattr(f"{_CONN_MOD}._prefix_aware_load_supported", lambda: True)
    raiden_pd_env(TPU_RAIDEN_GLM_ADMISSION="1")
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    conn = TPURaidenConnector.__new__(TPURaidenConnector)
    conn._kv_transfer_config = SimpleNamespace(is_kv_producer=False)
    assert _prefix_aware_load_enabled() is True
    assert conn.supports_divergent_local_hybrid_hits is True

    raiden_pd_env(TPU_RAIDEN_GEMMA4_ADMISSION="1")
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    assert _prefix_aware_load_enabled() is True
    # Gemma 4 clips SWA pages at the shared skip_tokens boundary, so it requires
    # a common local hit across all SWA and FA groups.
    assert conn.supports_divergent_local_hybrid_hits is True

    mib = 1048576
    worker = _make_gemma4_wire_worker(fa_page_tokens=512, fa_live_bytes=mib)

    # Case 1: num_tokens=2000, skip_tokens=1536 (suffix=464 < window=1024).
    # SWA (256): 8 pages, win_skip=3, kept=[3..7], prefix=6 -> skip 3.
    # FA  (512): 4 pages, win_skip=0, kept=[0..3], prefix=3 -> skip 3.
    swa_2k = [[0, 0, 0, 10 + g, 20 + g, 30 + g, 40 + g, 50 + g] for g in range(5)]
    fa_2k = [100, 101, 102, 103]
    meta = SimpleNamespace(
        group_block_ids=swa_2k + [fa_2k],
        mamba_state_block_ids=None,
        skip_tokens=1536,
    )
    tags, dst_blocks, dst_counts, clip, skip_t, skip_b = worker._stage3_load_wire_args(
        meta, [40, 50], 2000
    )
    assert len(tags) == 6 and skip_t == 1536
    assert dst_counts == [2, 2, 2, 2, 2, 1]
    assert dst_blocks == [b for g in range(5) for b in (40 + g, 50 + g)] + [103]
    assert clip["dst_skip_bytes"] == [3 * mib] * 6
    assert skip_b == 18 * mib

    # Case 2: skip_tokens=0 omits dst_skip_bytes (byte-identical wire call).
    meta0 = SimpleNamespace(
        group_block_ids=swa_2k + [fa_2k], mamba_state_block_ids=None, skip_tokens=0
    )
    _, _, counts0, clip0, _, skip_b0 = worker._stage3_load_wire_args(meta0, [], 2000)
    assert counts0 == [5, 5, 5, 5, 5, 4]
    assert "dst_skip_bytes" not in clip0 and skip_b0 == 0

    # Case 3: num_tokens=4000, skip_tokens=1536 (suffix=2464 > window=1024).
    # SWA (256): 16 pages, win_skip=(4000-1024+1)//256=11 > prefix=6 -> skip_kept=0.
    # FA  (512): 8 pages, prefix=3 -> skip_kept=3, pull 5 pages.
    swa_4k = [[0] * 11 + [200 + 10 * g + k for k in range(5)] for g in range(5)]
    fa_4k = [300 + k for k in range(8)]
    meta_big = SimpleNamespace(
        group_block_ids=swa_4k + [fa_4k], mamba_state_block_ids=None, skip_tokens=1536
    )
    _, dst_big, counts_big, clip_big, _, _ = worker._stage3_load_wire_args(
        meta_big, [], 4000
    )
    assert counts_big == [5, 5, 5, 5, 5, 5]
    assert clip_big["dst_skip_bytes"] == [0, 0, 0, 0, 0, 3 * mib]
    assert dst_big[-5:] == [303, 304, 305, 306, 307]

    # Case 4: subpage_split=1 (fa.g5 page_tokens=256, live=512 KiB).
    w_sp1 = _make_gemma4_wire_worker(fa_page_tokens=256, fa_live_bytes=524288)
    meta_sp1 = SimpleNamespace(
        group_block_ids=swa_2k + [[100 + k for k in range(8)]],
        mamba_state_block_ids=None,
        skip_tokens=1536,
    )
    _, _, counts_sp1, clip_sp1, _, _ = w_sp1._stage3_load_wire_args(meta_sp1, [], 2000)
    assert counts_sp1 == [2, 2, 2, 2, 2, 2]
    assert clip_sp1["dst_skip_bytes"] == [3 * mib] * 5 + [6 * 524288]

    # Case 5: misaligned skip_tokens=256 with fa_page_tokens=512 fails closed.
    meta_bad = SimpleNamespace(
        group_block_ids=swa_2k + [fa_2k], mamba_state_block_ids=None, skip_tokens=256
    )
    with pytest.raises(ValueError, match="not aligned"):
        worker._stage3_load_wire_args(meta_bad, [], 2000)


def test_gemma4_hnd_manifest_fingerprint_and_whole_tail_page():
    """HND (SEQ_ALONG_LANE) TP=4 (sp=1/2) and TP=8 manifest + tail page."""
    # TP=8 HND bs=128: SWA (n_kv=2, hd=256) == GLB (n_kv=1, hd=512) == 128 KiB.
    st8 = _FakeTensor((8, 256, 4, 128), ptr=2000)
    named8 = {"swa.0": st8, "fa.0": st8}
    groups8 = [
        SimpleNamespace(
            layer_names=["swa.0"],
            kv_cache_spec=SimpleNamespace(
                block_size=128, num_kv_heads=2, head_size=256, sliding_window=1024
            ),
        ),
        SimpleNamespace(
            layer_names=["fa.0"],
            kv_cache_spec=SimpleNamespace(
                block_size=128, num_kv_heads=1, head_size=512, sliding_window=None
            ),
        ),
    ]
    with pytest.raises(rpm.ManifestError, match="native block bytes"):
        rpm.build_gemma4_pool_manifest(
            named_kv_caches=named8, kv_cache_groups=groups8, raw_tensors=()
        )
    m8 = rpm.build_gemma4_pool_manifest(
        named_kv_caches=named8,
        kv_cache_groups=groups8,
        raw_tensors=(),
        seq_on_lane=True,
    )
    g8 = m8.geometry_by_tag()
    assert g8["fa.swa.g0"]["live_bytes_per_block"] == 131072
    assert g8["fa.g1"]["live_bytes_per_block"] == 131072

    # TP=4 HND bs=128: SWA=256 KiB; GLB sp=1 is 128 KiB, sp=2 (bs=256) is 256 KiB.
    st4 = _FakeTensor((8, 512, 4, 128), ptr=3000)
    for fa_bs, exp_live in ((128, 131072), (256, 262144)):
        groups4 = [
            SimpleNamespace(
                layer_names=["swa.0"],
                kv_cache_spec=SimpleNamespace(
                    block_size=128, num_kv_heads=4, head_size=256, sliding_window=1024
                ),
            ),
            SimpleNamespace(
                layer_names=["fa.0"],
                kv_cache_spec=SimpleNamespace(
                    block_size=fa_bs, num_kv_heads=1, head_size=512, sliding_window=None
                ),
            ),
        ]
        m4 = rpm.build_gemma4_pool_manifest(
            named_kv_caches={"swa.0": st4, "fa.0": st4},
            kv_cache_groups=groups4,
            raw_tensors=(),
            seq_on_lane=True,
        )
        assert m4.geometry_by_tag()["fa.g1"]["live_bytes_per_block"] == exp_live

    # Fingerprint distinguishes HND from NHD even with identical tensor shape.
    def _layout(_t):
        return ((3, 2, 1, 0), ((4, 128), (4, 1)), 8)

    fp_nhd, p_nhd = measured_gemma4_layout_fingerprint(
        m8,
        tp_size=8,
        rope_in_graph=False,
        layout_getter=_layout,
        package_version=lambda _n: "0.0",
    )
    fp_hnd, p_hnd = measured_gemma4_layout_fingerprint(
        m8,
        tp_size=8,
        rope_in_graph=False,
        seq_on_lane=True,
        layout_getter=_layout,
        package_version=lambda _n: "0.0",
    )
    assert fp_nhd != fp_hnd
    assert "kv_layout" not in p_nhd
    assert p_hnd["kv_layout"] == "SEQ_ALONG_LANE"

    # Partial tail page (130 tokens = 1 full + 2 tail) ships the full 128 KiB
    # page under whole_tail_page=True so no head/head-dim rows are truncated.
    reg = lower_tp_identity_row_spans(
        tag="fa.g1",
        num_tokens=130,
        tp_rank=3,
        tp_size=8,
        page_tokens=128,
        live_bytes_per_block=131072,
        row_bytes=512,
        block_ids=[5, 9],
        whole_tail_page=True,
    )
    assert [s.size_bytes for s in reg.spans] == [131072, 131072]
    assert all(s.dst_unit_ordinal == 3 for s in reg.spans)

    # Decode-only MTP: KV-sharing draft layers are skipped cleanly.
    groups_mtp = [
        SimpleNamespace(
            layer_names=["swa.0", "mtp.layers.0"],
            kv_cache_spec=groups8[0].kv_cache_spec,
        ),
        SimpleNamespace(
            layer_names=["fa.0", "mtp.layers.3"],
            kv_cache_spec=groups8[1].kv_cache_spec,
        ),
    ]
    m_mtp = rpm.build_gemma4_pool_manifest(
        named_kv_caches={**named8, "mtp.layers.0": st8, "mtp.layers.3": st8},
        kv_cache_groups=groups_mtp,
        raw_tensors=(),
        seq_on_lane=True,
        skip_layers=("mtp.layers.0", "mtp.layers.3"),
    )
    assert len(m_mtp.pools) == 2
    assert m_mtp.geometry_by_tag() == g8


def test_gemma4_divergent_fa_swa_group_skip_pages(monkeypatch: pytest.MonkeyPatch):
    """Divergent FA hit (SWA=0, FA=3) skips only FA pages and pulls fresh SWA."""
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPURaidenConnectorScheduler,
    )

    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_GEMMA4_ADMISSION", "1")
    mib = 1048576
    worker = _make_gemma4_wire_worker(fa_page_tokens=512, fa_live_bytes=mib)
    swa_2k = [[0, 0, 0, 10 + g, 20 + g, 30 + g, 40 + g, 50 + g] for g in range(5)]
    fa_2k = [100, 101, 102, 103]
    meta = SimpleNamespace(
        group_block_ids=swa_2k + [fa_2k],
        mamba_state_block_ids=None,
        skip_tokens=1536,
        group_skip_pages=[0, 0, 0, 0, 0, 3],
    )
    _, dst, counts, clip, _, fa_skip = worker._stage3_load_wire_args(meta, [], 2000)
    assert counts == [5, 5, 5, 5, 5, 1]
    assert clip["dst_skip_bytes"] == [0, 0, 0, 0, 0, 3 * mib]
    assert fa_skip == 3 * mib
    assert dst[-1:] == [103]

    # bind_kv_cache_manager: divergent hit + exact-remote-len 1-block backoff.
    sched = object.__new__(TPURaidenConnectorScheduler)
    sched._stage3_prefix_aware_load_enabled = True
    sched._stage3_transfer_groups = (
        _Stage3TransferGroup(0, 256, 1024),
        _Stage3TransferGroup(1, 512, None),
    )
    sched._admit_kv_transfer_params = lambda _r: True  # type: ignore[method-assign]
    hits = {"val": (([], [1, 2, 3]), (0, 1536))}
    coord = SimpleNamespace(
        full_attention_group_id=1,
        single_type_managers=[
            SimpleNamespace(block_size=256),
            SimpleNamespace(block_size=512),
        ],
        find_longest_cache_hit_per_group=lambda _bh, _ml: hits["val"],
    )
    kcm = SimpleNamespace(
        coordinator=coord,
        kv_cache_config=SimpleNamespace(has_mamba_layers=False),
        prefix_cache_lookup_enabled=lambda _r: True,
        create_kv_cache_blocks=lambda c: c,
        get_computed_blocks=lambda _r, _ml: (([], []), 0, 0),
        get_computed_blocks_for_connector=lambda _r, _ml=None: (([], []), 0, 0, False),
    )
    sched.bind_kv_cache_manager(kcm)
    req_partial = SimpleNamespace(
        num_tokens=2001, block_hashes=[], kv_transfer_params={"num_tokens": 2000}
    )
    blks, nloc, _, div = kcm.get_computed_blocks_for_connector(req_partial)
    assert (blks, nloc, div) == (([], [1, 2, 3]), 1536, True)
    # Exact 1536 == remote_len with SWA=0 backs off to 1024 so ext_tokens=512 > 0.
    req_exact = SimpleNamespace(
        num_tokens=1537, block_hashes=[], kv_transfer_params={"num_tokens": 1536}
    )
    blks2, nloc2, _, div2 = kcm.get_computed_blocks_for_connector(req_exact)
    assert (blks2, nloc2, div2) == (([], [1, 2]), 1024, True)
