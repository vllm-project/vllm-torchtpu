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
"""CPU unit tests for QSA companion-array Raiden offload and scoped Qwen4Exp guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput

from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.models.qwen4_exp.config import (
    _is_supported_qwen4_raiden_offload,
    _verify_mtp_runtime,
    _verify_sparse_qsa_index_pool,
)
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    RaidenOffloadingWorkerMetadata,
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
    _ParkedStore,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    CompanionPoolSpec,
    RaidenStoreOffloadingWorker,
    TPURaidenStoreOffloadingSpec,
    derive_offload_namespace,
    resolve_companion_pool_specs,
)


def _qwen4_vllm_config(
    *,
    num_qsa_layers: int = 12,
    num_gdn_layers: int = 36,
    with_mtp: bool = True,
    max_model_len: int = 262144,
    indexer_budget: int = 2048,
    compress_ratio: int = 4,
    index_head_dim: int = 128,
    kv_connector: str | None = "TPURaidenOffloadingConnector",
    kv_role: str = "kv_both",
    extra_config: dict[str, object] | None = None,
    kv_offloading_size: float | None = None,
    block_major: bool = False,
) -> SimpleNamespace:
    layer_types = ["indexed_attention"] * num_qsa_layers + [
        "linear_attention"
    ] * num_gdn_layers
    hf_text_config = SimpleNamespace(
        model_type="qwen4_exp_text",
        layer_types=layer_types,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=compress_ratio,
        indexer_head_dim=index_head_dim,
        mtp_num_hidden_layers=1 if with_mtp else 0,
        ple_layer_ids=[],
        to_dict=lambda: {"mtp_num_hidden_layers": 1 if with_mtp else 0},
    )
    model_config = SimpleNamespace(
        model="Qwen/Qwen3.8-Flash-Next-FP8",
        model_weights="Qwen/Qwen3.8-Flash-Next-FP8",
        revision="rev0",
        quantization="compressed-tensors",
        architecture="Qwen4ExpForCausalLM",
        hf_text_config=hf_text_config,
        max_model_len=max_model_len,
        is_hybrid=True,
        use_mla=False,
        dtype=torch.bfloat16,
        get_head_size=lambda: 256,
    )
    spec_config = (
        SimpleNamespace(
            method="mtp",
            model="Qwen/Qwen3.8-Flash-Next-FP8",
            revision="rev0",
            draft_tensor_parallel_size=2,
            draft_model_config=SimpleNamespace(
                architecture="Qwen4ExpMTP",
                model="Qwen/Qwen3.8-Flash-Next-FP8",
                model_weights="Qwen/Qwen3.8-Flash-Next-FP8",
                quantization="compressed-tensors",
                hf_config=SimpleNamespace(to_dict=lambda: {}),
            ),
        )
        if with_mtp
        else None
    )
    kv_transfer_config = (
        SimpleNamespace(
            kv_connector=kv_connector,
            kv_role=kv_role,
            kv_connector_extra_config=(
                {"cpu_bytes_to_use": 1 << 34} if extra_config is None else extra_config
            ),
        )
        if kv_connector is not None
        else None
    )
    return SimpleNamespace(
        model_config=model_config,
        speculative_config=spec_config,
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(
            kv_offloading_size=kv_offloading_size,
            prefix_caching_hash_algo="sha256",
            cache_dtype="fp8",
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
            data_parallel_index=0,
            enable_hc_sp=False,
            use_sequence_parallel_moe=False,
            cp_kv_cache_interleave_size=1,
        ),
        additional_config={"vllm_tpu_block_major_kv": block_major},
    )


def test_resolve_companion_pool_specs_folded_sfs_k3_exact_bytes():
    cfg = _qwen4_vllm_config(num_qsa_layers=12, with_mtp=True)
    specs = resolve_companion_pool_specs(
        cfg,
        SimpleNamespace(),
        kernel_block_size=256,
        device_block_size=1792,
        skip_draft_kv=False,
    )
    assert len(specs) == 1
    spec = specs[0]
    assert spec.name == "qsa_index_pool"
    assert spec.count == 13
    assert spec.owner_names == (
        *(f"model.layers.{i}.self_attn.attn" for i in range(12)),
        "mtp.layers.0.self_attn.attn",
    )
    assert spec.per_kernel_page_shape == (32, 2, 128)
    assert spec.dtype == torch.bfloat16
    assert spec.bytes_per_kernel_page == 16384
    factor = 1792 // 256
    assert factor == 7
    assert spec.bytes_per_scheduler_block_per_companion(factor) == 114688
    assert spec.total_bytes_per_scheduler_block(factor) == 1490944


def test_resolve_companion_pool_specs_runtime_derived_other_mode():
    # Verifies no hardcoded 7 or 13: K=0 (12 layers), kernel page 512,
    # scheduler block 1024 (factor=2), compress_ratio=8, index_head_dim=64.
    cfg = _qwen4_vllm_config(
        num_qsa_layers=12,
        with_mtp=False,
        compress_ratio=8,
        index_head_dim=64,
    )
    specs = resolve_companion_pool_specs(
        cfg,
        SimpleNamespace(),
        kernel_block_size=512,
        device_block_size=1024,
        skip_draft_kv=False,
    )
    assert len(specs) == 1
    spec = specs[0]
    assert spec.count == 12
    assert spec.per_kernel_page_shape == (32, 2, 64)
    assert spec.bytes_per_kernel_page == 8192
    factor = 1024 // 512
    assert spec.bytes_per_scheduler_block_per_companion(factor) == 16384
    assert spec.total_bytes_per_scheduler_block(factor) == 12 * 16384


def test_resolve_companion_pool_specs_dense_returns_empty():
    cfg = _qwen4_vllm_config(max_model_len=2048, indexer_budget=2048)
    assert (
        resolve_companion_pool_specs(
            cfg, SimpleNamespace(), kernel_block_size=256, device_block_size=1792
        )
        == ()
    )


def test_derive_offload_namespace_salts_companion_geometry():
    cfg = _qwen4_vllm_config()
    common = dict(
        vllm_config=cfg,
        kernel_block_size=256,
        per_block_shape=(256, 1, 4, 128),
        kv_dtype=torch.float8_e4m3fn,
        device_block_size=1792,
        world_size=2,
        num_kv_cache_groups=4,
        num_kv_cache_tensors=13,
        rope_in_graph=False,
    )
    ns_none = derive_offload_namespace(**common, companion_specs=())
    owners_k3 = tuple(f"model.layers.{i}.self_attn.attn" for i in range(12)) + (
        "mtp.layers.0.self_attn.attn",
    )
    owners_k0 = owners_k3[:12]
    owners_reordered = ("mtp.layers.0.self_attn.attn",) + owners_k3[:12]
    ns_k3 = derive_offload_namespace(
        **common,
        companion_specs=(
            CompanionPoolSpec("qsa_index_pool", owners_k3, (32, 2, 128), "bfloat16"),
        ),
    )
    ns_k0 = derive_offload_namespace(
        **common,
        companion_specs=(
            CompanionPoolSpec("qsa_index_pool", owners_k0, (32, 2, 128), "bfloat16"),
        ),
    )
    ns_reordered = derive_offload_namespace(
        **common,
        companion_specs=(
            CompanionPoolSpec(
                "qsa_index_pool", owners_reordered, (32, 2, 128), "bfloat16"
            ),
        ),
    )
    ns_shape = derive_offload_namespace(
        **common,
        companion_specs=(
            CompanionPoolSpec("qsa_index_pool", owners_k3, (64, 2, 128), "bfloat16"),
        ),
    )
    ns_factor = derive_offload_namespace(
        **{**common, "device_block_size": 1024},
        companion_specs=(
            CompanionPoolSpec("qsa_index_pool", owners_k3, (32, 2, 128), "bfloat16"),
        ),
    )
    assert len({ns_none, ns_k3, ns_k0, ns_reordered, ns_shape, ns_factor}) == 6


def test_register_kv_caches_and_worker_companion_views_and_fence():
    num_blocks = 4
    factor = 7
    num_kernel_blocks = num_blocks * factor  # 28
    # Small synthetic main shape (4, 1, 4, 4) uint8 = 64 B/kernel page
    # -> 448 B/sched block.
    main_shape = (4, 1, 4, 4)
    main_dtype = torch.uint8
    main_pools = [
        torch.zeros((num_kernel_blocks, *main_shape), dtype=main_dtype)
        for _ in range(2)
    ]
    # Companion shape (2, 2, 4) bfloat16 = 32 B/kernel page -> 224 B/sched block
    comp_shape = (2, 2, 4)
    comp_dtype = torch.bfloat16
    comp_pools = [
        torch.zeros((num_kernel_blocks, *comp_shape), dtype=comp_dtype)
        for _ in range(3)
    ]
    comp_owners = (
        "model.layers.0.self_attn.attn",
        "model.layers.1.self_attn.attn",
        "mtp.layers.0.self_attn.attn",
    )
    comp_spec = CompanionPoolSpec("qsa_index_pool", comp_owners, comp_shape, "bfloat16")

    captured: list = []
    worker_stub = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[
                SimpleNamespace(layer_names=[], kv_cache_spec=None) for _ in range(2)
            ],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0, 1),
        ),
        spec=SimpleNamespace(
            skip_draft_kv=False,
            companion_pool_specs=(comp_spec,),
            device_block_size_factor=factor,
        ),
        _init_worker=captured.append,
    )
    connector = SimpleNamespace(
        connector_worker=worker_stub,
        _vllm_config=None,
        _companion_kv_caches=[],
        _pool_sync_tensors=[],
    )
    TPURaidenOffloadingConnector.set_companion_kv_caches(
        connector, comp_pools, owner_names=comp_owners
    )
    TPURaidenOffloadingConnector.register_kv_caches(
        connector,
        {
            "model.layers.0.attn": main_pools[0],
            "model.layers.1.attn": main_pools[1],
        },
    )

    assert len(captured) == 1
    canonical = captured[0]
    assert len(canonical.tensors) == 2 + 3
    # Save fence covers BOTH main KV and every companion index pool.
    assert len(connector._pool_sync_tensors) == 5
    # Companion views are zero-copy aliases of the live index pools.
    comp_pools[2].view(torch.int8)[0, 0] = 77
    assert canonical.tensors[4].tensor[0, 0].item() == 77

    # Worker rebuilds typed kernel-block views for both main KV and companions
    # using the same device_block_size_factor expansion.
    recorded: list[list[torch.Tensor]] = []
    with (
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
            return_value=(256, main_shape, main_dtype, 256 * factor),
        ),
        patch.object(
            RaidenStoreOffloadingWorker,
            "_init_registration",
            side_effect=lambda dev_tensors, *a, **kw: recorded.append(dev_tensors),
        ),
    ):
        RaidenStoreOffloadingWorker(
            canonical,
            vllm_config=SimpleNamespace(),
            kv_cache_config=worker_stub.kv_cache_config,
            host_blocks_to_allocate=num_kernel_blocks,
            controller_address="127.0.0.1:0",
            rank=0,
            companion_pool_specs=(comp_spec,),
        )

    assert len(recorded) == 1
    dev_tensors = recorded[0]
    assert len(dev_tensors) == 5
    assert [tuple(t.shape) for t in dev_tensors[:2]] == [
        (num_kernel_blocks, *main_shape)
    ] * 2
    assert [t.dtype for t in dev_tensors[:2]] == [main_dtype] * 2
    assert [tuple(t.shape) for t in dev_tensors[2:]] == [
        (num_kernel_blocks, *comp_shape)
    ] * 3
    assert [t.dtype for t in dev_tensors[2:]] == [comp_dtype] * 3
    assert (
        dev_tensors[4].untyped_storage().data_ptr()
        == comp_pools[2].untyped_storage().data_ptr()
    )


def test_register_kv_caches_rejects_missing_or_mismatched_companion():
    num_blocks = 4
    factor = 7
    comp_owners = (
        "model.layers.0.self_attn.attn",
        "mtp.layers.0.self_attn.attn",
    )
    comp_spec = CompanionPoolSpec("qsa_index_pool", comp_owners, (2, 2, 4), "bfloat16")
    main_pool = torch.zeros((num_blocks * factor, 4, 1, 4, 4), dtype=torch.uint8)
    worker_stub = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[SimpleNamespace(layer_names=[], kv_cache_spec=None)],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0,),
        ),
        spec=SimpleNamespace(
            skip_draft_kv=False,
            companion_pool_specs=(comp_spec,),
            device_block_size_factor=factor,
        ),
        _init_worker=lambda _: None,
    )
    connector = SimpleNamespace(
        connector_worker=worker_stub,
        _vllm_config=None,
        _companion_kv_caches=[],
        _companion_owner_names=None,
        _pool_sync_tensors=[],
    )
    # Missing one companion fails loudly instead of silently dropping it.
    TPURaidenOffloadingConnector.set_companion_kv_caches(
        connector, [torch.zeros((num_blocks * factor, 2, 2, 4), dtype=torch.bfloat16)]
    )
    with pytest.raises(ValueError, match="expected 2 companion"):
        TPURaidenOffloadingConnector.register_kv_caches(connector, {"l0": main_pool})

    # Reordered owner names fail loudly instead of silently aliasing layers.
    TPURaidenOffloadingConnector.set_companion_kv_caches(
        connector,
        [
            torch.zeros((num_blocks * factor, 2, 2, 4), dtype=torch.bfloat16)
            for _ in range(2)
        ],
        owner_names=(comp_owners[1], comp_owners[0]),
    )
    with pytest.raises(ValueError, match="owner order mismatch"):
        TPURaidenOffloadingConnector.register_kv_caches(connector, {"l0": main_pool})

    # Wrong dtype fails loudly.
    TPURaidenOffloadingConnector.set_companion_kv_caches(
        connector,
        [torch.zeros((num_blocks * factor, 2, 2, 4), dtype=torch.float32)] * 2,
        owner_names=comp_owners,
    )
    with pytest.raises(ValueError, match="expected dtype"):
        TPURaidenOffloadingConnector.register_kv_caches(connector, {"l0": main_pool})


def test_spec_adds_companion_bytes_to_all_ranks_capacity():
    cfg = _qwen4_vllm_config(num_qsa_layers=12, with_mtp=True)
    main_bytes_per_rank = 11_927_552  # 13 slabs * 7 pages * 128 KiB
    comp_bytes_per_rank = 1_490_944  # 13 index pools * 7 pages * 16 KiB
    world_size = 2
    total_per_block = (main_bytes_per_rank + comp_bytes_per_rank) * world_size
    cpu_bytes = total_per_block * 10

    offload_cfg = SimpleNamespace(
        cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=1792),
        parallel=SimpleNamespace(
            world_size=world_size, tp_size=2, pcp_size=1, dcp_size=1, pp_size=1
        ),
        groups=[SimpleNamespace(group_id=0, tokens_per_block=1792)],
        worker_kv_bytes_per_block=main_bytes_per_rank,
        engine_id="eng0",
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": cpu_bytes},
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(is_mamba=True))],
        kv_cache_tensors=[SimpleNamespace()] * 13,
    )

    with (
        patch(
            "vllm_torchtpu.offload.raiden_store.is_mamba_entry",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.group_representative_entry",
            side_effect=lambda g: g.kv_cache_spec,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
            return_value=(256, (256, 1, 4, 128), torch.float8_e4m3fn, 1792),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_block_major_contract",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.all_ranks_kv_bytes_per_block",
            return_value=main_bytes_per_rank * world_size,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.rope_in_graph_flag.in_graph_enabled",
            return_value=False,
        ),
        patch("vllm_torchtpu.offload.raiden_store.envs.RAIDEN_SHM_KEY", ""),
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_storage_config",
            return_value=None,
        ),
    ):
        spec = TPURaidenStoreOffloadingSpec(offload_cfg, cfg, kv_cache_config)

    assert len(spec.companion_pool_specs) == 1
    assert spec.companion_pool_specs[0].count == 13
    assert spec.offload_logical_blocks_capacity == 10
    assert spec.kernel_physical_blocks_capacity == 70


def test_fake_store_atomic_bundle_hit_and_full_miss_on_partial_loss():
    store = FakeKVCacheStore()
    ns = b"0123456789abcdef"
    mgr = make_manager(
        store,
        device_block_size_factor=7,
        num_blocks=8,
        world_size=2,
        key_namespace=ns,
    )
    key = b"block_4681"
    ctx = ReqContext(req_id="req1")

    # Store logical block 4681 -> expands to 7 sub-hashes (4681*7 + 0..6)
    # atomically.
    prep = mgr.prepare_store([key], ctx)
    assert prep.keys_to_store == [key]
    mgr.submit_store_job(1, [key], [4681])
    insert_call = store.calls_named("insert")[-1]
    assert [s.device_block_id for s in insert_call.args[1]] == [
        32767,
        32768,
        32769,
        32770,
        32771,
        32772,
        32773,
    ]
    sh = sub_hashes(key, device_block_size_factor=7, key_namespace=ns)
    store.complete_save(sh, success=True)
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1 and finished[0].success

    # Full bundle present -> HIT, and forced restore to a DIFFERENT physical
    # block ID (5357) works.
    assert mgr.lookup(key, ctx) == LookupResult.HIT
    mgr.prepare_load([key], ctx)
    mgr.submit_load_job(2, [key], [5357], "req1")
    load_call = store.calls_named("load")[-1]
    assert load_call.args[0] == sh
    assert load_call.args[1] == [37499, 37500, 37501, 37502, 37503, 37504, 37505]
    store.complete_load(sh, success=True)
    finished_load = mgr.poll_finished_jobs()
    assert len(finished_load) == 1 and finished_load[0].success

    # Drop ONE sub-hash (simulating missing companion/sub-block) -> MUST be full MISS.
    store.entries.pop(sh[3])
    store.simulate_evict([sh[3]])
    assert mgr.lookup(key, ctx) == LookupResult.MISS
    evicted_events = mgr.take_events()
    assert len(evicted_events) >= 1


@pytest.mark.parametrize(
    ("kwargs", "allowed"),
    [
        # Valid explicit local layer-major TPURaidenOffloadingConnector
        # (K=3 + sparse QSA).
        ({}, True),
        # Valid K=0 + sparse QSA
        ({"with_mtp": False}, True),
        # Bare --kv-offloading-size rejected
        ({"kv_connector": None, "kv_offloading_size": 16.0}, False),
        # Combined --kv-offloading-size + explicit connector rejected
        ({"kv_offloading_size": 16.0}, False),
        # P/D disaggregation connector rejected
        ({"kv_connector": "TPURaidenConnector"}, False),
        # MultiConnector rejected
        ({"kv_connector": "MultiConnector"}, False),
        # Non-kv_both role rejected
        ({"kv_role": "kv_producer"}, False),
        ({"kv_role": "kv_consumer"}, False),
        # Missing/zero/bool/NaN/inf cpu_bytes_to_use rejected
        ({"extra_config": {}}, False),
        ({"extra_config": {"cpu_bytes_to_use": 0}}, False),
        ({"extra_config": {"cpu_bytes_to_use": True}}, False),
        ({"extra_config": {"cpu_bytes_to_use": False}}, False),
        ({"extra_config": {"cpu_bytes_to_use": float("nan")}}, False),
        ({"extra_config": {"cpu_bytes_to_use": float("inf")}}, False),
        ({"extra_config": {"cpu_bytes_to_use": float("-inf")}}, False),
        ({"extra_config": {"cpu_bytes_to_use": "true"}}, False),
        # Global registry and storage tiers rejected
        (
            {
                "extra_config": {
                    "cpu_bytes_to_use": 1 << 34,
                    "global_registry_address": "10.0.0.1:5000",
                }
            },
            False,
        ),
        (
            {
                "extra_config": {
                    "cpu_bytes_to_use": 1 << 34,
                    "raiden_storage_path": "/tmp/raiden_kv",
                }
            },
            False,
        ),
        # skip_draft_kv rejected
        ({"extra_config": {"cpu_bytes_to_use": 1 << 34, "skip_draft_kv": True}}, False),
        # blocks_per_chunk != 1 (including bool True == 1) rejected
        ({"extra_config": {"cpu_bytes_to_use": 1 << 34, "blocks_per_chunk": 2}}, False),
        (
            {"extra_config": {"cpu_bytes_to_use": 1 << 34, "blocks_per_chunk": True}},
            False,
        ),
        # Block-major pool rejected
        ({"block_major": True}, False),
    ],
)
def test_qwen4_scoped_raiden_offload_guards(
    kwargs: dict[str, object], allowed: bool
) -> None:
    cfg = _qwen4_vllm_config(**kwargs)
    with (
        patch(
            "vllm_torchtpu.models.qwen4_exp.config."
            "unified_kv_layout_enabled_for_architecture",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.models.qwen4_exp.config.unified_block_major_enabled",
            return_value=bool(kwargs.get("block_major", False)),
        ),
        patch("vllm_torchtpu.offload.raiden_store.envs.RAIDEN_STORAGE_PATH", ""),
    ):
        assert _is_supported_qwen4_raiden_offload(cfg) is allowed
        if allowed:
            _verify_sparse_qsa_index_pool(cfg)
            if cfg.speculative_config is not None:
                _verify_mtp_runtime(cfg, cfg.speculative_config)
        else:
            with pytest.raises(NotImplementedError):
                _verify_sparse_qsa_index_pool(cfg)
            if cfg.speculative_config is not None:
                with pytest.raises(NotImplementedError):
                    _verify_mtp_runtime(cfg, cfg.speculative_config)


def test_qwen4_raiden_offload_guard_respects_storage_env_precedence() -> None:
    cfg_env_only = _qwen4_vllm_config(extra_config={"cpu_bytes_to_use": 1 << 34})
    cfg_explicit_empty = _qwen4_vllm_config(
        extra_config={"cpu_bytes_to_use": 1 << 34, "raiden_storage_path": ""}
    )
    with (
        patch(
            "vllm_torchtpu.models.qwen4_exp.config."
            "unified_kv_layout_enabled_for_architecture",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.models.qwen4_exp.config.unified_block_major_enabled",
            return_value=False,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.envs.RAIDEN_STORAGE_PATH",
            "/tmp/raiden_kv",
        ),
    ):
        assert _is_supported_qwen4_raiden_offload(cfg_env_only) is False
        with pytest.raises(NotImplementedError):
            _verify_sparse_qsa_index_pool(cfg_env_only)
        # Matches resolve_storage_config (_storage_setting): an empty extra
        # string falls back to RAIDEN_STORAGE_PATH, so storage is still active.
        assert _is_supported_qwen4_raiden_offload(cfg_explicit_empty) is False
    with (
        patch(
            "vllm_torchtpu.models.qwen4_exp.config."
            "unified_kv_layout_enabled_for_architecture",
            return_value=True,
        ),
        patch(
            "vllm_torchtpu.models.qwen4_exp.config.unified_block_major_enabled",
            return_value=False,
        ),
        patch("vllm_torchtpu.offload.raiden_store.envs.RAIDEN_STORAGE_PATH", ""),
    ):
        assert _is_supported_qwen4_raiden_offload(cfg_explicit_empty) is True


def test_companion_spec_rejects_empty_or_duplicate_owners() -> None:
    with pytest.raises(ValueError, match="at least one owner"):
        CompanionPoolSpec("qsa_index_pool", (), (32, 2, 128), "bfloat16")
    with pytest.raises(ValueError, match="duplicate owner"):
        CompanionPoolSpec(
            "qsa_index_pool",
            ("model.layers.0.self_attn.attn", "model.layers.0.self_attn.attn"),
            (32, 2, 128),
            "bfloat16",
        )


def test_spec_rejects_global_registry_and_storage_with_companions() -> None:
    cfg = _qwen4_vllm_config(num_qsa_layers=12, with_mtp=True)
    main_bytes_per_rank = 11_927_552
    comp_bytes_per_rank = 1_490_944
    world_size = 2
    cpu_bytes = (main_bytes_per_rank + comp_bytes_per_rank) * world_size * 4
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(is_mamba=True))],
        kv_cache_tensors=[SimpleNamespace()] * 13,
    )

    def _make_offload_cfg(extra: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(
            cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=1792),
            parallel=SimpleNamespace(
                world_size=world_size, tp_size=2, pcp_size=1, dcp_size=1, pp_size=1
            ),
            groups=[SimpleNamespace(group_id=0, tokens_per_block=1792)],
            worker_kv_bytes_per_block=main_bytes_per_rank,
            engine_id="eng0",
            enable_kv_cache_events=False,
            extra_config=extra,
        )

    patches = (
        patch("vllm_torchtpu.offload.raiden_store.is_mamba_entry", return_value=True),
        patch(
            "vllm_torchtpu.offload.raiden_store.group_representative_entry",
            side_effect=lambda g: g.kv_cache_spec,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
            return_value=(256, (256, 1, 4, 128), torch.float8_e4m3fn, 1792),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_block_major_contract",
            return_value=None,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.all_ranks_kv_bytes_per_block",
            return_value=main_bytes_per_rank * world_size,
        ),
        patch(
            "vllm_torchtpu.offload.raiden_store.rope_in_graph_flag.in_graph_enabled",
            return_value=False,
        ),
        patch("vllm_torchtpu.offload.raiden_store.envs.RAIDEN_SHM_KEY", ""),
    )
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
        patches[6],
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_storage_config",
            return_value=None,
        ),
        pytest.raises(ValueError, match="global_registry_address"),
    ):
        TPURaidenStoreOffloadingSpec(
            _make_offload_cfg(
                {
                    "cpu_bytes_to_use": cpu_bytes,
                    "global_registry_address": "10.0.0.1:5000",
                }
            ),
            cfg,
            kv_cache_config,
        )

    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
        patches[6],
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_storage_config",
            return_value=SimpleNamespace(root_dir="/tmp/kv"),
        ),
        pytest.raises(ValueError, match="storage tier"),
    ):
        TPURaidenStoreOffloadingSpec(
            _make_offload_cfg({"cpu_bytes_to_use": cpu_bytes}),
            cfg,
            kv_cache_config,
        )


def _store_intact_block(
    store: FakeKVCacheStore,
    mgr,
    *,
    job_id: int,
    key,
    device_block_id: int,
    factor: int,
    ns: bytes,
    req_id: str = "seed",
) -> list[bytes]:
    ctx = ReqContext(req_id=req_id)
    prep = mgr.prepare_store([key], ctx)
    assert prep is not None and prep.keys_to_store == [key]
    mgr.submit_store_job(job_id, [key], [device_block_id])
    sh = sub_hashes(key, device_block_size_factor=factor, key_namespace=ns)
    store.complete_save(sh, success=True)
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1 and finished[0].success
    return sh


@pytest.mark.parametrize("completion_order", ["forward", "reversed"])
def test_intra_block_partial_store_failure_no_hit_and_no_leaked_pins(
    completion_order: str,
) -> None:
    store = FakeKVCacheStore()
    ns = b"0123456789abcdef"
    factor = 7
    mgr = make_manager(
        store,
        device_block_size_factor=factor,
        num_blocks=8,
        world_size=2,
        key_namespace=ns,
    )
    k_intact = make_offload_key(b"intact_prefix_0", 0)
    k_fail = make_offload_key(b"fresh_prefix_0", 0)
    _store_intact_block(
        store,
        mgr,
        job_id=1,
        key=k_intact,
        device_block_id=10,
        factor=factor,
        ns=ns,
    )

    reader = ReqContext(req_id="concurrent_reader")
    mgr.on_new_request(reader)
    prep = mgr.prepare_store([k_fail], ReqContext(req_id="writer"))
    assert prep is not None and prep.keys_to_store == [k_fail]
    mgr.submit_store_job(2, [k_fail], [20])
    sh = sub_hashes(k_fail, device_block_size_factor=factor, key_namespace=ns)
    if completion_order == "forward":
        good_part, bad_part = sh[:3], sh[3:]
    else:
        good_part, bad_part = sh[4:], sh[:4]

    # One subset lands while the rest stays in flight: concurrent lookup must
    # never see a usable HIT before all sub-blocks (main + companion) complete.
    store.complete_save(good_part, success=True)
    assert mgr.poll_finished_jobs() == []
    assert mgr.lookup(k_fail, reader) == LookupResult.HIT_PENDING

    # First attempt fails on the remaining sub-blocks; manager retries only the
    # failed subset and concurrent lookup still refuses to report HIT.
    store.complete_save(bad_part, success=False)
    assert mgr.poll_finished_jobs() == []
    assert store.calls_named("save")[-1].args[0] == bad_part
    assert mgr.lookup(k_fail, reader) == LookupResult.HIT_PENDING

    # Retry also fails: job finalizes as failure with zero leaked pins and
    # lookup reports MISS, while the separate intact prefix still hits.
    store.complete_save(bad_part, success=False)
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1
    assert finished[0].op == AdmissionOp.STORE
    assert finished[0].success is False
    assert store.pinned_hashes() == {}
    assert mgr.lookup(k_fail, reader) == LookupResult.MISS
    assert mgr.lookup(k_intact, reader) == LookupResult.HIT


@pytest.mark.parametrize("completion_order", ["forward", "reversed"])
def test_intra_block_partial_reload_failure_reports_failed_recving_and_keeps_host(
    completion_order: str,
) -> None:
    store = FakeKVCacheStore()
    ns = b"0123456789abcdef"
    factor = 7
    mgr = make_manager(
        store,
        device_block_size_factor=factor,
        num_blocks=8,
        world_size=2,
        key_namespace=ns,
    )
    k0 = make_offload_key(b"prefix_a_blk0", 0)
    k1 = make_offload_key(b"prefix_a_blk1", 0)
    k_other = make_offload_key(b"prefix_b_blk0", 0)
    sh0 = _store_intact_block(
        store, mgr, job_id=1, key=k0, device_block_id=1, factor=factor, ns=ns
    )
    sh1 = _store_intact_block(
        store, mgr, job_id=2, key=k1, device_block_id=2, factor=factor, ns=ns
    )
    _store_intact_block(
        store, mgr, job_id=3, key=k_other, device_block_id=3, factor=factor, ns=ns
    )

    req_a = ReqContext(req_id="req_a")
    req_b = ReqContext(req_id="req_b")
    mgr.on_new_request(req_a)
    mgr.on_new_request(req_b)

    spec = mgr.prepare_load([k0, k1], req_a)
    assert spec.pinned is True
    mgr.submit_load_job(10, [k0, k1], [100, 101], "req_a", pinned=True)

    # Inject an intra-block failure inside k1 (both completion orders).
    if completion_order == "forward":
        store.complete_load(sh0 + sh1[:4], success=True)
        assert mgr.poll_finished_jobs() == []
        store.complete_load(sh1[4:], success=False)
    else:
        store.complete_load(sh1[3:], success=True)
        assert mgr.poll_finished_jobs() == []
        store.complete_load(sh1[:3], success=False)
        store.complete_load(sh0, success=True)

    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1
    assert finished[0].op == AdmissionOp.LOAD
    assert finished[0].success is False
    assert finished[0].req_id == "req_a"
    assert finished[0].failed_device_block_ids == [100, 101]
    assert store.pinned_hashes() == {}

    # Worker echo surface must carry req_a in failed_recving alongside
    # finished_recving, and get_finished() must refuse to hide the failure.
    meta = RaidenOffloadingConnectorMetadata(
        load_jobs={},  # pyrefly: ignore[unexpected-keyword]
        store_jobs={},  # pyrefly: ignore[unexpected-keyword]
        finished_load_jobs={finished[0].job_id: "req_a"},
        failed_load_req_ids={"req_a"},
    )
    worker_conn = SimpleNamespace(
        connector_worker=object(),
        _get_connector_metadata=lambda: meta,
        _pool_sync_tensors=[],
        _pending_fences=[],
        _fenced_jobs={},
        _completed_jobs={},
    )
    results = TPURaidenOffloadingConnector.get_transfer_results(worker_conn, set())
    assert results.finished_recving == {"req_a"}
    assert results.failed_recving == {"req_a"}
    worker_conn.get_transfer_results = (
        lambda finished_req_ids: TPURaidenOffloadingConnector.get_transfer_results(
            worker_conn, finished_req_ids
        )
    )
    with pytest.raises(RuntimeError, match="get_transfer_results"):
        TPURaidenOffloadingConnector.get_finished(worker_conn, set())

    # Valid host copies remain intact: req_a reloads k0 and recomputes from k1,
    # while another request still hits k1 and the separate intact prefix hits.
    assert mgr.lookup(k0, req_a) == LookupResult.HIT
    assert mgr.lookup(k1, req_a) == LookupResult.MISS
    assert mgr.lookup(k1, req_b) == LookupResult.HIT
    assert mgr.lookup(k_other, req_b) == LookupResult.HIT


def test_lagging_rank_fence_holds_save_and_flush_protects_source_blocks() -> None:
    store = FakeKVCacheStore()
    ns = b"0123456789abcdef"
    factor = 7
    mgr = make_manager(
        store,
        device_block_size_factor=factor,
        num_blocks=8,
        world_size=2,
        key_namespace=ns,
    )
    scheduler = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    scheduler._raiden_manager = mgr
    scheduler.config = SimpleNamespace(num_workers=2)
    scheduler._fence_pending = {}

    # Case 1: Rank 0 acks the fence while rank 1 lags; source block is reused
    # (cancelled) before rank 1 arrives, so save() never fires even on late ack.
    k_cancel = make_offload_key(b"lag_cancel_blk", 0)
    prep = mgr.prepare_store([k_cancel], ReqContext(req_id="r1"))
    assert prep is not None and prep.keys_to_store == [k_cancel]
    scheduler._fence_pending[1] = _ParkedStore(keys=[k_cancel], device_block_ids=[11])

    def _deliver_ack(job_id: int) -> None:
        stats = SimpleNamespace(aggregate=lambda other: other)
        output = KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                completed_jobs={},  # pyrefly: ignore[unexpected-keyword]
                transfer_stats=stats,  # pyrefly: ignore[unexpected-keyword]
                fenced_jobs={job_id: 1},
            )
        )
        with patch(
            "vllm_torchtpu.offload.raiden_connector."
            "OffloadingConnectorScheduler.update_connector_output"
        ):
            scheduler.update_connector_output(output)

    _deliver_ack(1)
    assert store.calls_named("save") == []
    assert 1 in scheduler._fence_pending

    # Flush cancels parked store before DMA launches.
    parked = scheduler._fence_pending.pop(1)
    mgr.on_store_job_cancelled(parked.keys)
    _deliver_ack(1)  # Late ack from lagging rank 1 must be ignored.
    assert store.calls_named("save") == []
    assert store.pinned_hashes() == {}
    assert mgr.lookup(k_cancel, ReqContext(req_id="r2")) == LookupResult.MISS

    # Case 2: Both ranks ack (rank 1 lags one step), save launches, and a
    # timed-out drain while half the sub-blocks are in flight poisons the job
    # so torn bytes never commit as a usable hit.
    k_poison = make_offload_key(b"lag_poison_blk", 0)
    prep2 = mgr.prepare_store([k_poison], ReqContext(req_id="r3"))
    assert prep2 is not None and prep2.keys_to_store == [k_poison]
    scheduler._fence_pending[2] = _ParkedStore(keys=[k_poison], device_block_ids=[12])
    _deliver_ack(2)
    assert store.calls_named("save") == []
    _deliver_ack(2)
    assert len(store.calls_named("save")) == 1

    sh_poison = sub_hashes(k_poison, device_block_size_factor=factor, key_namespace=ns)
    store.complete_save(sh_poison[:3], success=True)
    with patch("vllm_torchtpu.offload.raiden_store._DRAIN_TIMEOUT_S", 0.0):
        drained = mgr.drain_jobs({2})
    assert drained == []
    # Even if remaining sub-blocks later complete, the poisoned job fails.
    store.complete_save(sh_poison[3:], success=True)
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 1 and finished[0].success is False
    assert store.pinned_hashes() == {}


def test_distinct_main_and_companion_arrays_overwrite_reload_and_atomic_eviction() -> (
    None
):
    num_blocks = 4
    factor = 7
    num_kernel_blocks = num_blocks * factor
    main_shape = (4, 1, 4, 4)
    comp_shape = (2, 2, 4)
    comp_owners = (
        "model.layers.0.self_attn.attn",
        "mtp.layers.0.self_attn.attn",
    )
    comp_spec = CompanionPoolSpec("qsa_index_pool", comp_owners, comp_shape, "bfloat16")

    main_pool = torch.zeros((num_kernel_blocks, *main_shape), dtype=torch.uint8)
    comp_pools = [
        torch.zeros((num_kernel_blocks, *comp_shape), dtype=torch.bfloat16)
        for _ in range(2)
    ]

    captured: list = []
    worker_stub = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[SimpleNamespace(layer_names=[], kv_cache_spec=None)],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0,),
        ),
        spec=SimpleNamespace(
            skip_draft_kv=False,
            companion_pool_specs=(comp_spec,),
            device_block_size_factor=factor,
        ),
        _init_worker=captured.append,
    )
    connector = SimpleNamespace(
        connector_worker=worker_stub,
        _vllm_config=None,
        _companion_kv_caches=[],
        _companion_owner_names=None,
        _pool_sync_tensors=[],
    )
    TPURaidenOffloadingConnector.set_companion_kv_caches(
        connector, comp_pools, owner_names=comp_owners
    )
    TPURaidenOffloadingConnector.register_kv_caches(
        connector, {"model.layers.0.attn": main_pool}
    )

    registered_dev_tensors: list[torch.Tensor] = []
    with (
        patch(
            "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
            return_value=(256, main_shape, torch.uint8, 256 * factor),
        ),
        patch.object(
            RaidenStoreOffloadingWorker,
            "_init_registration",
            side_effect=lambda dev_tensors, *a, **kw: registered_dev_tensors.extend(
                dev_tensors
            ),
        ),
    ):
        RaidenStoreOffloadingWorker(
            captured[0],
            vllm_config=SimpleNamespace(),
            kv_cache_config=worker_stub.kv_cache_config,
            host_blocks_to_allocate=num_kernel_blocks,
            controller_address="127.0.0.1:0",
            rank=0,
            companion_pool_specs=(comp_spec,),
        )
    assert len(registered_dev_tensors) == 3

    # Distinct patterns in main KV vs companion BF16 index pools for two
    # separate logical blocks (block 1 = prefix A, block 2 = intact prefix B).
    for blk, base in ((1, 10), (2, 120)):
        lo, hi = blk * factor, (blk + 1) * factor
        main_pool[lo:hi].copy_(
            torch.arange(base, base + main_pool[lo:hi].numel(), dtype=torch.int64)
            .remainder(251)
            .to(torch.uint8)
            .reshape(main_pool[lo:hi].shape)
        )
        for c_idx, comp in enumerate(comp_pools):
            vals = (
                torch.arange(comp[lo:hi].numel(), dtype=torch.float32)
                * (0.25 if c_idx == 0 else -0.5)
                + float(base + c_idx * 7)
            ).to(torch.bfloat16)
            comp[lo:hi].copy_(vals.reshape(comp[lo:hi].shape))

    orig_main_1 = main_pool[factor : 2 * factor].clone()
    orig_comp_1 = [c[factor : 2 * factor].clone() for c in comp_pools]
    orig_main_2 = main_pool[2 * factor : 3 * factor].clone()
    orig_comp_2 = [c[2 * factor : 3 * factor].clone() for c in comp_pools]

    # Host-DRAM byte store keyed by sub-hash: each single entry stores main KV
    # and all companion tensors together as one eviction unit.
    host_slabs: dict[bytes, list[torch.Tensor]] = {}
    store = FakeKVCacheStore()
    ns = b"fedcba9876543210"
    mgr = make_manager(
        store,
        device_block_size_factor=factor,
        num_blocks=8,
        world_size=1,
        key_namespace=ns,
    )
    k_a = make_offload_key(b"distinct_prefix_a", 0)
    k_b = make_offload_key(b"distinct_prefix_b", 0)

    def _save_to_host(job_id: int, key, dev_blk: int) -> list[bytes]:
        prep = mgr.prepare_store([key], ReqContext(req_id="save"))
        assert prep is not None and prep.keys_to_store == [key]
        mgr.submit_store_job(job_id, [key], [dev_blk])
        sh = sub_hashes(key, device_block_size_factor=factor, key_namespace=ns)
        for sub_idx, h in enumerate(sh):
            kblk = dev_blk * factor + sub_idx
            host_slabs[h] = [t[kblk].clone() for t in registered_dev_tensors]
        store.complete_save(sh, success=True)
        assert mgr.poll_finished_jobs()[0].success is True
        return sh

    sh_a = _save_to_host(1, k_a, 1)
    sh_b = _save_to_host(2, k_b, 2)

    # Simulate HBM eviction and destination reuse with a different prefix.
    main_pool[factor : 2 * factor].fill_(0xFE)
    for c in comp_pools:
        c[factor : 2 * factor].fill_(-99.5)

    # Successful reload into the overwritten block restores BOTH main KV and
    # companion BF16 index pools byte-for-byte.
    req1 = ReqContext(req_id="reload_ok")
    mgr.on_new_request(req1)
    assert mgr.lookup(k_a, req1) == LookupResult.HIT
    mgr.prepare_load([k_a], req1)
    mgr.submit_load_job(3, [k_a], [1], "reload_ok", pinned=True)
    for sub_idx, h in enumerate(sh_a):
        kblk = 1 * factor + sub_idx
        for dev_t, host_t in zip(registered_dev_tensors, host_slabs[h], strict=True):
            dev_t[kblk].copy_(host_t)
    store.complete_load(sh_a, success=True)
    assert mgr.poll_finished_jobs()[0].success is True
    assert torch.equal(main_pool[factor : 2 * factor], orig_main_1)
    for c, expected in zip(comp_pools, orig_comp_1, strict=True):
        assert torch.equal(c[factor : 2 * factor], expected)

    # Evicting prefix A's single host entry reclaims BOTH main and companion
    # host copies atomically, while separate prefix B still hits and restores.
    for h in sh_a:
        store.entries.pop(h)
        host_slabs.pop(h)
    store.simulate_evict(sh_a)
    assert not any(h in host_slabs for h in sh_a)
    assert mgr.lookup(k_a, req1) == LookupResult.MISS
    assert len(mgr.take_events()) == 1

    main_pool[3 * factor : 4 * factor].fill_(0xAB)
    for c in comp_pools:
        c[3 * factor : 4 * factor].fill_(42.0)
    req2 = ReqContext(req_id="reload_b")
    mgr.on_new_request(req2)
    assert mgr.lookup(k_b, req2) == LookupResult.HIT
    mgr.prepare_load([k_b], req2)
    mgr.submit_load_job(4, [k_b], [3], "reload_b", pinned=True)
    for sub_idx, h in enumerate(sh_b):
        kblk = 3 * factor + sub_idx
        for dev_t, host_t in zip(registered_dev_tensors, host_slabs[h], strict=True):
            dev_t[kblk].copy_(host_t)
    store.complete_load(sh_b, success=True)
    assert mgr.poll_finished_jobs()[0].success is True
    assert torch.equal(main_pool[3 * factor : 4 * factor], orig_main_2)
    for c, expected in zip(comp_pools, orig_comp_2, strict=True):
        assert torch.equal(c[3 * factor : 4 * factor], expected)
