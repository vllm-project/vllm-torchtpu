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
"""CPU unit tests for Qwen3.8-Flash DCP-2 unified-pool export."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.experimental.export import api, qwen4_exp_adapter
from vllm_torchtpu.experimental.export.qwen4_exp_pool import (
    KB,
    MANAGER_BLOCKS,
    ROW_SHAPE,
    Qwen4ExpPoolLayout,
)


class _FakeAttn(torch.nn.Module):
    def __init__(self, prefix: str, tp_rank: int = 3) -> None:
        super().__init__()
        self.prefix = prefix
        self.main_cache_name = prefix
        self.compressed_cache_name = f"{prefix}.compressed_k"
        self.tp_rank = tp_rank
        self.main_kv_dcp = 1
        self.register_buffer("rope_cache", torch.zeros((4, 128), dtype=torch.bfloat16))


class _FakeGdn:
    def __init__(self, idx: int) -> None:
        self.prefix = f"model.layers.{idx}.linear_attn"
        self.kv_cache: tuple[torch.Tensor, ...] = ()


class _FakePle:
    def __init__(self, idx: int) -> None:
        self.prefix = f"model.layers.{idx}.ple"
        self._finalized = True


class _FakeLayer(torch.nn.Module):
    def __init__(
        self, idx: int, layer_type: str, *, has_ple: bool = False, tp_rank: int = 3
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "full_attention":
            self.self_attn = _FakeAttn(f"model.layers.{idx}.self_attn", tp_rank=tp_rank)
        else:
            self.linear_attn = _FakeGdn(idx)
        self.ple = _FakePle(idx) if has_ple else None


class _FakeQwen4ExpModel(torch.nn.Module):
    """Minimal 48-layer Qwen4Exp model with MTP draft layer for DCP-2 tests."""

    def __init__(self, *, tp_rank: int = 3) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.hc_count = 4
        layers: list[torch.nn.Module] = []
        for g in range(12):
            for j in range(3):
                idx = g * 4 + j
                layers.append(
                    _FakeLayer(
                        idx,
                        "linear_attention",
                        has_ple=(idx == 1),
                        tp_rank=tp_rank,
                    )
                )
            layers.append(_FakeLayer(g * 4 + 3, "full_attention", tp_rank=tp_rank))
        self.model.layers = torch.nn.ModuleList(layers)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)

        mtp_draft = torch.nn.Module()
        mtp_draft.model = torch.nn.Module()
        mtp_layer = torch.nn.Module()
        mtp_layer.self_attn = _FakeAttn("mtp.layers.0.self_attn", tp_rank=tp_rank)
        mtp_draft.model.layers = torch.nn.ModuleList([mtp_layer])
        mtp_draft.fc = torch.nn.Linear(32, 8, bias=False)
        object.__setattr__(self, "_export_mtp_draft", mtp_draft)


def _make_cfg(
    *, num_partitions: int = 8, block_size: int = 512
) -> api.TextOnlyLLMExportConfig:
    return api.TextOnlyLLMExportConfig(
        model_name="qwen4-exp-dcp2",
        num_partitions=num_partitions,
        hidden_size=8,
        vocab_size=16,
        num_layers=48,
        block_size=block_size,
        num_blocks=128,
        max_num_seqs=4,
        max_model_len=4096,
        token_buckets=(4, 8),
        req_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )


def test_default_mk_env_enables_dcp2_and_xreq_prefetch() -> None:
    env = qwen4_exp_adapter._DEFAULT_MK_ENV
    assert env["VLLM_TPU_QSA_MAIN_KV_DCP"] == "2"
    assert env["VLLM_TPU_QSA_COMPRESSED_DCP"] == "1"
    assert env["VLLM_TPU_QSA_MTP_KV_DCP"] == "1"
    assert env["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] == "2"


def test_default_mk_env_enables_c32_decode_and_dcp_kernel_knobs() -> None:
    env = qwen4_exp_adapter._DEFAULT_MK_ENV
    for key, expected in (
        ("VLLM_TPU_QSA_DECODE_COMPACT_SCHEDULE", "1"),
        ("VLLM_TPU_QSA_DECODE_SHARED_SCHEDULE", "1"),
        ("VLLM_TPU_QSA_DECODE_FAST_FETCH", "1"),
        ("VLLM_TPU_QSA_DECODE_RPA_BKV", "512"),
        ("VLLM_TPU_QSA_DECODE_SINGLE_KV_BLOCK", "1024"),
        ("VLLM_TPU_QSA_DCP_HEAD_EXCHANGE", "1"),
        ("VLLM_TPU_QSA_DCP_FINE_PREFIX", "1"),
        ("VLLM_TPU_MAMBA_TAIL_FOLD_DCP", "1"),
        ("VLLM_TPU_GDN_V3_SINGLE_LAUNCH", "1"),
        ("VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS", "128"),
        ("VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD", "1"),
    ):
        assert env[key] == expected, f"{key} mismatch: {env.get(key)!r}"


def test_sync_env_to_qwen4_plan_coerces_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_FAST_FETCH", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_RPA_BKV", "512")
    monkeypatch.setenv("VLLM_TPU_QSA_PREFILL_VPU", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_DCP_HEAD_EXCHANGE", "0")
    fake_plan = types.SimpleNamespace(
        _features={
            "VLLM_TPU_QSA_DECODE_FAST_FETCH": False,
            "VLLM_TPU_QSA_DECODE_RPA_BKV": 256,
            "VLLM_TPU_QSA_PREFILL_VPU": "1",
            "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": True,
        }
    )
    qwen4_exp_adapter._sync_env_to_qwen4_plan(fake_plan)
    assert fake_plan._features == {
        "VLLM_TPU_QSA_DECODE_FAST_FETCH": True,
        "VLLM_TPU_QSA_DECODE_RPA_BKV": 512,
        "VLLM_TPU_QSA_PREFILL_VPU": "2",
        "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE": False,
    }


def test_pool_layout_dcp2_preserves_physical_bytes_and_unified_mtp_tables() -> None:
    lay = Qwen4ExpPoolLayout(block_tokens=512, n_qsa=12, n_gdn=36, main_kv_dcp=2)
    assert lay.logical_block_tokens == 1024
    assert lay.nb == 4
    assert lay.kpb == 32
    assert lay.mb_per_page == 8
    assert lay.pages_per_slot == 7
    assert lay.qsa_shape(100) == (100, 32, KB, *ROW_SHAPE)
    assert lay.mtp_shape(100) == (100, 12, KB, *ROW_SHAPE)

    mtp_pool = torch.empty(lay.mtp_shape(16), dtype=torch.float8_e4m3fn)
    mtp_view = lay.manager_view(mtp_pool)
    assert mtp_view.shape == (16 * 3, KB * MANAGER_BLOCKS, *ROW_SHAPE)

    bt = torch.tensor([[1, 2, 4, 5], [7, 8, 9, 10]], dtype=torch.int32)
    state_idx = torch.tensor([11, 13], dtype=torch.int32)
    ring, main, comp = lay.unified_mtp_tables(bt, state_indices=state_idx)
    assert ring.shape == (2, 1)
    assert main.shape == (2, 4)
    assert comp.shape == (2, 4)
    assert main.tolist() == [[3, 6, 12, 15], [21, 24, 27, 30]]
    assert comp.tolist() == [[4, 7, 13, 16], [22, 25, 28, 31]]
    assert ring.tolist() == [[35], [41]]
    assert set(main.flatten().tolist()).isdisjoint(comp.flatten().tolist())
    assert set(ring.flatten().tolist()).isdisjoint(main.flatten().tolist())
    assert set(ring.flatten().tolist()).isdisjoint(comp.flatten().tolist())

    with pytest.raises(ValueError, match="main_kv_dcp"):
        Qwen4ExpPoolLayout(block_tokens=512, main_kv_dcp=4)
    with pytest.raises(ValueError, match="nb =="):
        Qwen4ExpPoolLayout(block_tokens=128, main_kv_dcp=2).unified_mtp_tables(bt)


def test_adapter_dcp2_scales_block_size_configures_plan_and_registers_dcp_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan

    monkeypatch.delenv("VLLM_TPU_QSA_MAIN_KV_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_COMPRESSED_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_MTP_KV_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_MK_QSA_XREQ_PREFETCH", raising=False)

    model = _FakeQwen4ExpModel(tp_rank=3)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )

    assert adapter.export_config.block_size == 1024
    assert adapter.export_config.recurrent_pages_per_slot == 7
    assert adapter.export_config.max_num_pages == 4 * (4096 // 1024)  # 16

    # Physical state shapes are unchanged from DCP-1 -> 2x token capacity per GiB.
    states = adapter.abstract_states()
    assert len(states) == 2
    assert states[0].shape == (128, 32, KB, *ROW_SHAPE)
    assert adapter.mtp_abstract_states()[0].shape == (128, 12, KB, *ROW_SHAPE)

    # Plan features and all target + MTP QSA layers are consistent.
    assert qwen4_plan._features["VLLM_TPU_QSA_MAIN_KV_DCP"] == 2
    assert qwen4_plan._features["VLLM_TPU_QSA_COMPRESSED_DCP"] is True
    assert qwen4_plan._features["VLLM_TPU_QSA_MTP_KV_DCP"] is True
    assert qwen4_plan._features["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] == 2
    assert qwen4_plan._features["VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"] is True

    for idx in adapter._qsa_layer_ids:
        attn = model.model.layers[idx].self_attn
        assert attn.main_kv_dcp == 2
        assert int(attn.dcp_rank.item()) == 1  # tp_rank=3 -> 3 % 2 = 1
        assert attn.dcp_rank.shape == (1,)
        assert attn.dcp_rank.dtype == torch.int32

    mtp_attn = model._export_mtp_draft.model.layers[0].self_attn
    assert mtp_attn.main_kv_dcp == 2
    assert int(mtp_attn.dcp_rank.item()) == 1

    # dcp_rank buffers are exposed in abstract_params with TP axis-0 sharding.
    params = adapter.abstract_params()
    assert "model.layers.3.self_attn.dcp_rank" in params
    assert params["model.layers.3.self_attn.dcp_rank"].sharding == ["model"]
    assert "mtp.layers.0.self_attn.dcp_rank" in params
    assert params["mtp.layers.0.self_attn.dcp_rank"].sharding == ["model"]

    # _build_attn_metadata reshapes block_tables using logical block_size=1024 (P=4).
    positions = torch.arange(4, dtype=torch.int32)
    block_tables = torch.arange(4 * 4, dtype=torch.int32)
    kv_lens = torch.tensor([10, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    req_dist = torch.tensor([0, 1, 1, 0, 1, 1], dtype=torch.int32)
    slot_blocks = torch.zeros((4, 7), dtype=torch.int32)
    slot_blocks[0] = torch.tensor([20, 21, 22, 23, 24, 25, 26], dtype=torch.int32)

    md = adapter._build_attn_metadata(
        positions=positions,
        block_tables=block_tables,
        kv_lens=kv_lens,
        query_start_loc=qsl,
        req_dist=req_dist,
        mamba_state_blocks=slot_blocks,
    )
    main0 = md["model.layers.3.self_attn"].block_tables
    comp0 = md["model.layers.3.self_attn.compressed_k"].block_tables
    assert main0 is not None and main0.shape == (16,)
    assert comp0 is not None and comp0.shape == (16,)
    assert main0[:4].tolist() == [0, 8, 16, 24]
    assert comp0[:4].tolist() == [6, 14, 22, 30]


def test_adapter_dcp1_override_and_invalid_env_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan

    # Explicit VLLM_TPU_QSA_MAIN_KV_DCP=0 falls back cleanly to DCP-1 (block_size=512).
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "0")
    model = _FakeQwen4ExpModel(tp_rank=0)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    assert adapter.export_config.block_size == 512
    assert adapter.export_config.recurrent_pages_per_slot == 7
    assert qwen4_plan._features["VLLM_TPU_QSA_MAIN_KV_DCP"] == 0
    assert qwen4_plan._features["VLLM_TPU_QSA_COMPRESSED_DCP"] is False
    assert qwen4_plan._features["VLLM_TPU_QSA_MTP_KV_DCP"] is False
    assert qwen4_plan._features["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] == 0
    for idx in adapter._qsa_layer_ids:
        assert model.model.layers[idx].self_attn.main_kv_dcp == 1
    assert model._export_mtp_draft.model.layers[0].self_attn.main_kv_dcp == 1

    # DCP-2 with compressed or MTP DCP disabled fails fast.
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "0")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_COMPRESSED_DCP=1"):
        qwen4_exp_adapter.Qwen4ExpExportableLLM(
            _FakeQwen4ExpModel(),
            _make_cfg(num_partitions=8, block_size=512),
            SimpleNamespace(),
            enable_megakernel=False,
            unified_hybrid_pool=True,
        )

    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "0")
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_MTP_KV_DCP=1"):
        qwen4_exp_adapter.Qwen4ExpExportableLLM(
            _FakeQwen4ExpModel(),
            _make_cfg(num_partitions=8, block_size=512),
            SimpleNamespace(),
            enable_megakernel=False,
            unified_hybrid_pool=True,
        )

    # Legacy 3-pool mode (unified_hybrid_pool=False) keeps DCP off even at TP=8.
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
    legacy_adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        _FakeQwen4ExpModel(),
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=False,
    )
    assert legacy_adapter.export_config.block_size == 512
    assert legacy_adapter._main_kv_dcp == 1


def test_fit_num_blocks_same_physical_hbm_gives_2x_tokens_under_dcp2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    per_block = (32 + 12) * KB * 1024 + 8
    reserve = 2 * 1024**3
    budget_bytes = reserve + 25 * per_block

    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "0")
    a_dcp1 = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        _FakeQwen4ExpModel(),
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    n1 = a_dcp1.fit_num_blocks_to_hbm(
        0.9, kv_cache_memory_bytes=budget_bytes, rvllm_runtime_reserve_bytes=reserve
    )

    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
    a_dcp2 = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        _FakeQwen4ExpModel(),
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    n2 = a_dcp2.fit_num_blocks_to_hbm(
        0.9, kv_cache_memory_bytes=budget_bytes, rvllm_runtime_reserve_bytes=reserve
    )

    assert n1 == n2 == 25
    assert a_dcp2.export_config.block_size == 1024
    assert a_dcp2.export_config.block_size == 2 * a_dcp1.export_config.block_size
    assert (
        n2 * a_dcp2.export_config.block_size == 2 * n1 * a_dcp1.export_config.block_size
    )
