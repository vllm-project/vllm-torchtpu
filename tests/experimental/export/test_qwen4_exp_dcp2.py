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

import contextlib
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
        self.token_topk = 2048
        self.compress_ratio = 4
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
    assert env["VLLM_TPU_QSA_COMPRESSED_DCP"] == "0"
    assert env["VLLM_TPU_QSA_MTP_KV_DCP"] == "0"
    assert env["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] == "2"
    assert "wholekeyslots=auto" in env["VLLM_TPU_MEGAKERNEL"].split(",")
    assert "mkdraft=1" not in env["VLLM_TPU_MEGAKERNEL"].split(",")
    assert "VLLM_TPU_QSA_PREFILL_VPU" not in env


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
        ("VLLM_TPU_GDN_CONV_WEIGHT_KMAJOR", "1"),
        ("VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS", "128"),
        ("VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD", "1"),
    ):
        assert env[key] == expected, f"{key} mismatch: {env.get(key)!r}"


def test_pool_layout_dcp2_unsplit_and_compact_tables() -> None:
    lay = Qwen4ExpPoolLayout(block_tokens=512, n_qsa=12, n_gdn=36, main_kv_dcp=2)
    assert lay.logical_block_tokens == 1024
    assert lay.nb == 4
    # Default main_kv_dcp=2 leaves compressed K and MTP KV unsplit (c32 layout):
    # 6 main pairs + 2*2 comp subpages = 10 MB/page, ceil(49/10) = 5 pages/slot.
    assert lay.kpb == 40
    assert lay.mb_per_page == 10
    assert lay.pages_per_slot == 5
    assert lay.qsa_shape(100) == (100, 40, KB, *ROW_SHAPE)
    assert lay.mtp_shape(100) == (100, 20, KB, *ROW_SHAPE)

    mtp_pool = torch.empty(lay.mtp_shape(16), dtype=torch.float8_e4m3fn)
    mtp_view = lay.manager_view(mtp_pool)
    assert mtp_view.shape == (16 * 5, KB * MANAGER_BLOCKS, *ROW_SHAPE)

    bt = torch.tensor([[1, 2, 4, 5], [7, 8, 9, 10]], dtype=torch.int32)
    state_idx = torch.tensor([11, 13], dtype=torch.int32)
    ring, main, comp = lay.unified_mtp_tables(bt, state_indices=state_idx)
    assert ring.shape == (2, 1)
    assert main.shape == (2, 8)
    assert comp.shape == (2, 8)
    assert main[0].tolist() == [5, 6, 10, 11, 20, 21, 25, 26]
    assert comp[0].tolist() == [7, 8, 12, 13, 22, 23, 27, 28]
    assert ring.tolist() == [[59], [69]]
    assert set(main.flatten().tolist()).isdisjoint(comp.flatten().tolist())
    assert set(ring.flatten().tolist()).isdisjoint(main.flatten().tolist())
    assert set(ring.flatten().tolist()).isdisjoint(comp.flatten().tolist())

    with pytest.raises(ValueError, match="main_kv_dcp"):
        Qwen4ExpPoolLayout(block_tokens=512, main_kv_dcp=4)
    with pytest.raises(ValueError, match="nb =="):
        Qwen4ExpPoolLayout(block_tokens=128, main_kv_dcp=2).unified_mtp_tables(bt)


def test_adapter_dcp2_defaults_to_c32_unsplit_compressed_and_mtp(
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
    # Unsplit compressed keys use 2 subpages per 1024-token page -> 10 MB/page,
    # so 49 recurrent manager blocks pack into ceil(49 / 10) = 5 pages/slot.
    assert adapter.export_config.recurrent_pages_per_slot == 5
    assert adapter.export_config.max_num_pages == 4 * (4096 // 1024)  # 16

    states = adapter.abstract_states()
    assert len(states) == 2
    assert states[0].shape == (128, 40, KB, *ROW_SHAPE)
    # Default c32 mode uses shared selection + main-KV-only MTP (2 MB/page = 8 KB/page).
    assert adapter.mtp_abstract_states()[0].shape == (128, 8, KB, *ROW_SHAPE)

    # Plan features match agentx-c32: main KV DCP-2 only, compressed & MTP unsplit.
    assert qwen4_plan._features["VLLM_TPU_QSA_MAIN_KV_DCP"] == 2
    assert qwen4_plan._features["VLLM_TPU_QSA_COMPRESSED_DCP"] is False
    assert qwen4_plan._features["VLLM_TPU_QSA_MTP_KV_DCP"] is False
    assert qwen4_plan._features["VLLM_TPU_MK_QSA_XREQ_PREFETCH"] == 2

    for idx in adapter._qsa_layer_ids:
        attn = model.model.layers[idx].self_attn
        assert attn.main_kv_dcp == 2
        assert int(attn.dcp_rank.item()) == 1  # tp_rank=3 -> 3 % 2 = 1

    # MTP draft stays whole-page (main_kv_dcp == 1) when VLLM_TPU_QSA_MTP_KV_DCP=0.
    mtp_attn = model._export_mtp_draft.model.layers[0].self_attn
    assert mtp_attn.main_kv_dcp == 1
    assert getattr(mtp_attn, "dcp_rank", None) is None

    params = adapter.abstract_params()
    assert "model.layers.3.self_attn.dcp_rank" in params
    assert "mtp.layers.0.self_attn.dcp_rank" not in params

    # _build_attn_metadata: main KV has 4 cols/seq (1024 tok/col),
    # compressed K expands to 8 cols/seq (512 tok/col) with zero collisions.
    positions = torch.arange(4, dtype=torch.int32)
    block_tables = torch.arange(4 * 4, dtype=torch.int32)
    kv_lens = torch.tensor([10, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    req_dist = torch.tensor([0, 1, 1, 0, 1, 1], dtype=torch.int32)
    slot_blocks = torch.zeros((4, 5), dtype=torch.int32)
    slot_blocks[0] = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int32)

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
    comp8 = md["model.layers.35.self_attn.compressed_k"].block_tables
    assert main0 is not None and main0.shape == (16,)
    assert comp0 is not None and comp0.shape == (32,)
    assert comp8 is not None and comp8.shape == (32,)
    assert main0[:4].tolist() == [0, 10, 20, 30]
    assert comp0[:8].tolist() == [6, 7, 16, 17, 26, 27, 36, 37]
    assert comp8[:8].tolist() == [8, 9, 18, 19, 28, 29, 38, 39]


def test_adapter_dcp2_compact_opt_in_scales_block_size_and_registers_dcp_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.models.qwen4_exp.experimental import plan as qwen4_plan

    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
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

    # DCP-2 with compressed DCP enabled but MTP DCP disabled fails fast
    # (mirrors pool_layout.pooled_cache_specs).
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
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

    # DCP-2 with compressed DCP disabled and MTP DCP enabled is valid.
    monkeypatch.setenv("VLLM_TPU_QSA_COMPRESSED_DCP", "0")
    monkeypatch.setenv("VLLM_TPU_QSA_MTP_KV_DCP", "1")
    mixed_adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        _FakeQwen4ExpModel(),
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    assert mixed_adapter.export_config.block_size == 1024
    assert mixed_adapter.mtp_abstract_states()[0].shape == (128, 16, KB, *ROW_SHAPE)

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

    # Compare full-MTP layouts (mkdraft=1 keeps compressed K + ring in mtp_pool
    # for both DCP-1 and compact DCP-2).
    monkeypatch.setenv("VLLM_TPU_MEGAKERNEL", "mkdraft=1")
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


def test_mtp_draft_layers_updates_all_cache_metadata_and_uses_draft_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    import vllm.forward_context as fc_mod

    monkeypatch.delenv("VLLM_TPU_QSA_MAIN_KV_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_COMPRESSED_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_MTP_KV_DCP", raising=False)

    model = _FakeQwen4ExpModel(tp_rank=0)
    mtp_attn = model._export_mtp_draft.model.layers[0].self_attn
    mtp_attn.bind_pool = lambda *_a, **_kw: None

    active_md: list[dict] = []
    recorded_steps: list[dict] = []

    @contextlib.contextmanager
    def _fake_set_fc(attn_md, _cfg):
        active_md.append(attn_md)
        try:
            yield
        finally:
            active_md.pop()

    monkeypatch.setattr(fc_mod, "set_forward_context", _fake_set_fc)

    class _FakeMtp(torch.nn.Module):
        supports_draft_rows = True

        def __init__(self, inner_model: torch.nn.Module) -> None:
            super().__init__()
            self.model = inner_model
            self.fc = torch.nn.Linear(32, 8, bias=False)

        def has_mk_tail_greedy(self) -> bool:
            return True

        def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            # Deterministic argmax: token id = 7 + row index.
            rows = hidden.shape[0]
            logits = torch.full((rows, 16), -1.0, dtype=torch.float32)
            for r in range(rows):
                logits[r, (7 + r) % 16] = 10.0
            return logits

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            *,
            spec_step_idx: int = 0,
            draft_rows: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            md = active_md[-1]
            recorded_steps.append(
                {
                    "kind": "forward",
                    "step": spec_step_idx,
                    "input_len": int(input_ids.shape[0]),
                    "draft_rows": (
                        draft_rows.tolist() if draft_rows is not None else None
                    ),
                    "main_pos": md[mtp_attn.prefix].input_positions.tolist(),
                    "ring_pos": (
                        md[mtp_attn.prefix + ".raw_ring"].input_positions.tolist()
                    ),
                    "comp_pos": (
                        md[mtp_attn.compressed_cache_name].input_positions.tolist()
                    ),
                }
            )
            out_rows = (
                int(draft_rows.shape[0])
                if draft_rows is not None
                else int(input_ids.shape[0])
            )
            return (
                torch.zeros((out_rows, 8), dtype=torch.bfloat16),
                torch.zeros((out_rows, 32), dtype=torch.bfloat16),
            )

        def mk_tail_greedy_step(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            step: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            md = active_md[-1]
            recorded_steps.append(
                {
                    "kind": "greedy_tail",
                    "step": step,
                    "input_len": int(input_ids.shape[0]),
                    "main_pos": md[mtp_attn.prefix].input_positions.tolist(),
                    "ring_pos": (
                        md[mtp_attn.prefix + ".raw_ring"].input_positions.tolist()
                    ),
                    "comp_pos": (
                        md[mtp_attn.compressed_cache_name].input_positions.tolist()
                    ),
                }
            )
            rows = int(input_ids.shape[0])
            return (
                torch.zeros((rows, 32), dtype=torch.bfloat16),
                torch.full((rows,), 10 + step, dtype=torch.int32),
            )

    object.__setattr__(
        model, "_export_mtp_draft", _FakeMtp(model._export_mtp_draft.model)
    )
    cfg = _make_cfg(num_partitions=8, block_size=512)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )

    bucket_size = 8
    mtp_pool = torch.zeros(
        adapter.mtp_abstract_states()[0].shape, dtype=torch.float8_e4m3fn
    )
    input_ids = torch.arange(bucket_size, dtype=torch.int32)
    positions = torch.tensor([10, 11, 12, 13, 20, 21, 0, 0], dtype=torch.int32)
    kv_lens = torch.tensor([14, 22, 0, 0], dtype=torch.int32)
    block_tables = torch.zeros((4 * 4,), dtype=torch.int32)
    qsl = torch.tensor([0, 4, 6, 6, 6], dtype=torch.int32)
    req_dist = torch.tensor([0, 2, 2, 0, 2, 2], dtype=torch.int32)
    last_idx = torch.tensor([2, 5, 5, 5], dtype=torch.int32)
    aux_hidden = torch.zeros((bucket_size, 32), dtype=torch.bfloat16)
    slot_blocks = torch.zeros((4, 5), dtype=torch.int32)

    _, draft_tokens = adapter._mtp_draft_impl(
        {},
        [mtp_pool],
        input_ids=input_ids,
        positions=positions,
        kv_lens=kv_lens,
        block_tables=block_tables,
        query_start_loc=qsl,
        req_dist=req_dist,
        last_token_indices=last_idx,
        aux_hidden_states=aux_hidden,
        mamba_state_blocks=slot_blocks,
        use_mk=False,
    )

    assert draft_tokens.shape == (4, 3)
    assert len(recorded_steps) == 3
    # Step 0 passes draft_rows with -1 for idle slots.
    assert recorded_steps[0]["kind"] == "forward"
    assert recorded_steps[0]["draft_rows"] == [2, 5, -1, -1]
    # Steps 1 & 2 update ALL THREE cache metadata entries with cur_pos [4].
    for step_i, expected_pos in [(1, [13, 22, 0, 0]), (2, [14, 23, 0, 0])]:
        rec = recorded_steps[step_i]
        assert rec["kind"] == "greedy_tail"
        assert rec["step"] == step_i
        assert rec["main_pos"] == expected_pos
        assert rec["ring_pos"] == expected_pos
        assert rec["comp_pos"] == expected_pos


def test_mtp_draft_megakernel_slices_loop_steps_to_active_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    import vllm.forward_context as fc_mod

    monkeypatch.delenv("VLLM_TPU_QSA_MAIN_KV_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_COMPRESSED_DCP", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_MTP_KV_DCP", raising=False)

    model = _FakeQwen4ExpModel(tp_rank=0)
    mtp_attn = model._export_mtp_draft.model.layers[0].self_attn
    mtp_attn.bind_pool = lambda *_a, **_kw: None

    active_md: list[dict] = []
    mk_calls: list[dict] = []

    @contextlib.contextmanager
    def _fake_set_fc(attn_md, _cfg):
        active_md.append(attn_md)
        try:
            yield
        finally:
            active_md.pop()

    monkeypatch.setattr(fc_mod, "set_forward_context", _fake_set_fc)

    def _fake_mk_draft_step(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        rows_per_request: int,
        *,
        starts: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        md = active_md[-1]
        mk_calls.append(
            {
                "rows": int(input_ids.shape[0]),
                "pos_len": int(positions.shape[0]),
                "rows_per_request": rows_per_request,
                "starts": starts.tolist(),
                "seq_lens": seq_lens.tolist(),
                "ring_len": int(md[mtp_attn.prefix + ".raw_ring"].block_tables.numel()),
                "main_len": int(md[mtp_attn.prefix].block_tables.numel()),
                "comp_len": int(
                    md[mtp_attn.compressed_cache_name].block_tables.numel()
                ),
            }
        )
        rows = int(input_ids.shape[0])
        return (
            torch.zeros((rows, 32), dtype=torch.bfloat16),
            torch.full((rows,), 42, dtype=torch.int32),
        )

    object.__setattr__(model._export_mtp_draft, "mk_draft_step", _fake_mk_draft_step)
    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen4-exp-dcp2",
        num_partitions=8,
        hidden_size=8,
        vocab_size=16,
        num_layers=48,
        block_size=512,
        num_blocks=64,
        max_num_seqs=8,
        max_model_len=4096,
        token_buckets=(4, 8),
        req_buckets=(8,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    adapter._mk_draft = SimpleNamespace(pool=None)

    bucket_size = 4
    mtp_pool = torch.zeros(
        adapter.mtp_abstract_states()[0].shape, dtype=torch.float8_e4m3fn
    )
    input_ids = torch.arange(bucket_size, dtype=torch.int32)
    positions = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
    kv_lens = torch.tensor([104, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    block_tables = torch.zeros((8 * 4,), dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int32)
    req_dist = torch.tensor([0, 1, 1, 0, 1, 1], dtype=torch.int32)
    last_idx = torch.tensor([3, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int32)
    aux_hidden = torch.zeros((bucket_size, 32), dtype=torch.bfloat16)
    slot_blocks = torch.zeros((8, 5), dtype=torch.int32)

    _, draft_tokens = adapter._mtp_draft_impl(
        {},
        [mtp_pool],
        input_ids=input_ids,
        positions=positions,
        kv_lens=kv_lens,
        block_tables=block_tables,
        query_start_loc=qsl,
        req_dist=req_dist,
        last_token_indices=last_idx,
        aux_hidden_states=aux_hidden,
        mamba_state_blocks=slot_blocks,
        use_mk=True,
    )

    assert draft_tokens.shape == (8, 3)
    assert draft_tokens[0].tolist() == [42, 42, 42]
    assert draft_tokens[1:].sum().item() == 0
    assert len(mk_calls) == 3
    # Step 0 runs at bucket_size=4, T=4.
    assert mk_calls[0]["rows"] == 4
    assert mk_calls[0]["rows_per_request"] == 4
    # Loop steps 1 & 2 slice to active_reqs = bucket_size // 4 = 1 (not max_num_seqs=8).
    for step_i, expected_seq in [(1, [105]), (2, [106])]:
        c = mk_calls[step_i]
        assert c["rows"] == 1
        assert c["pos_len"] == 1
        assert c["rows_per_request"] == 1
        assert c["starts"] == [0, 1]
        assert c["seq_lens"] == expected_seq
        assert c["ring_len"] == 1
        assert c["main_len"] == 8  # 1 req * 4 logical blocks * 2 subpages
        assert c["comp_len"] == 8  # 1 req * 4 logical blocks * 2 subpages


def test_attach_megakernel_passes_group_budget_and_aligned_max_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whole-step and MK-draft budgets are compressed groups (token_topk // ratio)."""
    from torch_tpu._internal import pallas as tpu_pallas

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_driver,
        qwen38_wholestep,
    )

    captured_whole: dict[str, object] = {}

    class _FakeSegments(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()

    class _FakeWholeStep(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            captured_whole.update(kwargs)

    monkeypatch.setattr(
        tpu_pallas,
        "get_pallas_mesh",
        lambda axis_names=("tp",): SimpleNamespace(devices=SimpleNamespace(size=8)),
    )
    monkeypatch.setattr(qwen38_driver, "Qwen38Segments", _FakeSegments)
    monkeypatch.setattr(qwen38_wholestep, "Qwen38WholeStep", _FakeWholeStep)

    model = _FakeQwen4ExpModel(tp_rank=0)
    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen4-exp-dcp2",
        num_partitions=8,
        hidden_size=8,
        vocab_size=16,
        num_layers=48,
        block_size=512,
        num_blocks=64,
        max_num_seqs=4,
        max_model_len=10000,
        token_buckets=(4, 16),
        req_buckets=(4,),
        speculative_config=None,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                indexer_budget=2048,
                indexer_compress_ratio=4,
            )
        )
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        vllm_cfg,
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    monkeypatch.setattr(adapter, "_bind_pools_for_layers", lambda *a, **kw: None)
    adapter._maybe_attach_megakernel()

    # 2048 tokens / 4 compress_ratio == 512 compressed groups (not 2048).
    assert captured_whole["budget"] == 512
    # max_groups rounds up to 1024-group blocks matching qwen38_driver:
    # -(-10000 // 4 // 1024) * 1024 == 3072.
    assert captured_whole["max_groups"] == 3072


def test_forward_layers_routes_to_model_sp_and_model_rp_with_spmd_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_forward_layers routes eligible buckets to model_sp / model_rp and uses
    the per-rank _export_sp_tp_rank buffer for sp.chunk_rows (no rank-0 bake)."""
    from vllm_torchtpu.compilation import bucket_filter
    from vllm_torchtpu.models.qwen4_exp.experimental import sequence_parallel as sp

    model = _FakeQwen4ExpModel(tp_rank=5)
    model.model_sp = torch.nn.Module()
    model.model_rp = torch.nn.Module()

    # Route: 16 -> model_sp, 8 -> model_rp, 4 -> model.
    def _route(n: int) -> torch.nn.Module:
        if n == 16:
            return model.model_sp
        if n == 8:
            return model.model_rp
        return model.model

    for mod in (model.model, model.model_sp, model.model_rp):
        object.__setattr__(mod, bucket_filter._ROUTE_ATTR, _route)

    recorded: list[tuple[int, bool, bool, torch.Tensor | None]] = []

    def _fake_forward_impl(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        *,
        sequence_parallel: bool,
        replicated_token_shard: bool = False,
        **kwargs: object,
    ) -> torch.Tensor:
        chunked = None
        if sequence_parallel:
            # Verify sp.chunk_rows slices by the bound per-rank buffer, NOT
            # vllm's rank-0-baked sequence_parallel_chunk custom op.
            x = torch.arange(input_ids.shape[0], dtype=torch.float32).unsqueeze(-1)
            chunked = sp.chunk_rows(x)
        recorded.append(
            (
                int(input_ids.shape[0]),
                bool(sequence_parallel),
                bool(replicated_token_shard),
                chunked,
            )
        )
        return torch.zeros((input_ids.shape[0], 8), dtype=torch.bfloat16)

    def _fake_plain_forward(
        input_ids: torch.Tensor, positions: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        recorded.append((int(input_ids.shape[0]), False, False, None))
        return torch.zeros((input_ids.shape[0], 8), dtype=torch.bfloat16)

    model.model._forward_impl = _fake_forward_impl  # type: ignore[attr-defined]
    model.model.forward = _fake_plain_forward  # type: ignore[method-assign]

    cfg = _make_cfg(num_partitions=8, block_size=512)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    monkeypatch.setattr(adapter, "_bind_pools_for_layers", lambda *a, **kw: None)
    monkeypatch.setattr(
        adapter,
        "_build_attn_metadata",
        lambda **kw: {},
    )
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *a, **kw: contextlib.nullcontext(),
    )

    # Confirm _export_sp_tp_rank is registered and sharded across TP axis.
    params = adapter.abstract_params()
    assert qwen4_exp_adapter._EXPORT_SP_TP_RANK_BUFFER in params
    assert params[qwen4_exp_adapter._EXPORT_SP_TP_RANK_BUFFER].shape == (1,)
    assert params[qwen4_exp_adapter._EXPORT_SP_TP_RANK_BUFFER].sharding == ["model"]

    qsa_pool = torch.zeros(adapter._layout.qsa_shape(cfg.num_blocks), dtype=torch.uint8)
    ngram_pool = torch.zeros(
        adapter._layout.ngram_shape(cfg.num_blocks), dtype=torch.int32
    )
    bt = torch.zeros((cfg.max_num_seqs, 4), dtype=torch.int32)
    m_sb = torch.zeros(
        (cfg.max_num_seqs, adapter._layout.pages_per_slot), dtype=torch.int32
    )
    m_ck = torch.zeros(
        (cfg.max_num_seqs, cfg.recurrent_window, adapter._layout.pages_per_slot),
        dtype=torch.int32,
    )
    m_ro = torch.zeros((cfg.num_blocks,), dtype=torch.int32)
    kv_lens = torch.tensor([4, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    rd = torch.tensor([0, 0, 1], dtype=torch.int32)

    # Bind rank=5 explicitly as the traced weight input for _export_sp_tp_rank.
    weights = {
        qwen4_exp_adapter._EXPORT_SP_TP_RANK_BUFFER: torch.tensor(
            [5], dtype=torch.int32
        )
    }
    for bucket in (4, 8, 16):
        adapter._forward_layers(
            weights,
            [qsa_pool, ngram_pool],
            input_ids=torch.zeros((bucket,), dtype=torch.int32),
            positions=torch.zeros((bucket,), dtype=torch.int32),
            kv_lens=kv_lens,
            block_tables=bt,
            query_start_loc=qsl,
            req_dist=rd,
            mamba_state_blocks=m_sb,
            mamba_ckpt_blocks=m_ck,
            mamba_slot_read_offsets=m_ro,
        )

    assert [(b, sp_on, rp_on) for b, sp_on, rp_on, _ in recorded] == [
        (4, False, False),
        (8, False, True),
        (16, True, False),
    ]
    # Bucket 16 at TP=8, rank=5 must select rows [10, 11] (not rank 0's [0, 1]).
    chunked = recorded[2][3]
    assert chunked is not None
    assert torch.equal(chunked, torch.tensor([[10.0], [11.0]]))


def test_init_finalizes_ple_without_megakernel() -> None:
    """Export finalizes unfinalized PLE storage during __init__ even when
    megakernel attachment is skipped (no buckets <= 64)."""
    model = _FakeQwen4ExpModel(tp_rank=3)
    ple = model.model.layers[1].ple
    finalized_calls: list[str] = []

    class _FakePleStorage:
        def __init__(self) -> None:
            self._finalized = False
            self._owned_ranges: list[tuple[int, int]] = []
            self.shard_indices = SimpleNamespace(num_org_elements=16)

        def finalize_weights(self) -> None:
            finalized_calls.append("finalized")
            self._finalized = True

    ple._finalized = False
    ple.storage = _FakePleStorage()

    qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )

    assert finalized_calls == ["finalized"]
    assert ple._finalized is True


def test_quantize_tensor_avoids_eager_torch_tensor_scalar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """quantize_tensor must use traced torch.full (not eager torch.tensor) for its
    fp32 reciprocal scalar so torch_tpu AOT tracing does not capture a device buffer."""
    from vllm_torchtpu.layers.core.quantization import quantize_tensor

    orig_tensor = torch.tensor

    def _forbid_device_scalar(*args: object, **kwargs: object) -> torch.Tensor:
        if "device" in kwargs and kwargs.get("dtype") == torch.float32:
            raise AssertionError(
                "eager torch.tensor(..., dtype=float32, device=...) forbidden"
            )
        return orig_tensor(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "tensor", _forbid_device_scalar)
    x = torch.randn((4, 16), dtype=torch.bfloat16)
    q, scale = quantize_tensor(x, torch.float8_e4m3fn, axis=-1)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32
    assert torch.isfinite(scale).all()


def test_default_mk_env_enables_draft_and_moe_decode_knobs() -> None:
    env = qwen4_exp_adapter._DEFAULT_MK_ENV
    for key, expected in (
        ("VLLM_TPU_MTP_DRAFT_ROWS", "1"),
        ("VLLM_TPU_DRAFT_CARRY_FUSED", "1"),
        ("VLLM_TPU_DRAFT_SHARD_ARGMAX", "1"),
        ("VLLM_TPU_MTP_DRAFT_PADDING_MASK", "1"),
        ("VLLM_TPU_PAW_SKIP_FULL", "1"),
        ("TPU_MOE_DENSE_EXPERT_THRESHOLD", "0"),
        ("VLLM_TPU_QSA_MAIN_RUN_WRITE", "1"),
        ("VLLM_TPU_QSA_COMPRESSED_RUN_WRITE", "1"),
        ("VLLM_TPU_QSA_DCP_PREFILL_QUERY_BLOCK", "0"),
    ):
        assert env.get(key) == expected, f"{key} mismatch: {env.get(key)!r}"


def test_module_rank_buffer_includes_qwen4_exp_moe_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """qwen4_exp's moe_decode._RANK_BUFFER must be registered and rebound per rank."""
    import sys

    mod_name = "vllm_torchtpu.models.qwen4_exp.experimental.moe_decode"
    assert mod_name in qwen4_exp_adapter._MODULE_RANK_BUFFER_MODULES

    fake_mod = SimpleNamespace(_RANK_BUFFER=torch.tensor([[3, 96]], dtype=torch.int32))
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    model = _FakeQwen4ExpModel(tp_rank=3)
    qwen4_exp_adapter._register_module_rank_buffers(model)

    idx = qwen4_exp_adapter._MODULE_RANK_BUFFER_MODULES.index(mod_name)
    buf_name = f"_export_rank_buf_{idx}"
    assert buf_name in dict(model.named_buffers())

    replacement = torch.tensor([[7, 224]], dtype=torch.int32)
    with qwen4_exp_adapter._bind_all_weights(model, {buf_name: replacement}):
        assert torch.equal(fake_mod._RANK_BUFFER, replacement)
    assert torch.equal(
        fake_mod._RANK_BUFFER, torch.tensor([[3, 96]], dtype=torch.int32)
    )


def test_token_padding_local_valid_count_and_traced_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """token_padding.local_valid_count and _forward_layers' traced padding state."""
    from vllm_torchtpu.layers.adapter import token_padding

    assert hasattr(token_padding, "local_valid_count")
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.tensor(
            [False, False, False, False, True, True, True, True], dtype=torch.bool
        ),
        local_valid_tokens=torch.tensor([4], dtype=torch.int32),
    )
    prev = token_padding._padding_state
    token_padding.set_padding_state(state)
    try:
        cnt = token_padding.local_valid_count(8)
        assert cnt.shape == (1,)
        assert cnt.dtype == torch.int32
        assert cnt.item() == 4
    finally:
        token_padding.set_padding_state(prev)

    # Also verify _forward_layers binds token_padding._padding_state in-graph
    # from query_start_loc + req_dist and restores it on exit.
    model = _FakeQwen4ExpModel(tp_rank=0)
    observed: list[tuple[int, torch.Tensor]] = []

    def _capture_forward(
        input_ids: torch.Tensor, positions: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        valid_cnt = token_padding.local_valid_count(int(input_ids.shape[0]))
        logits = torch.ones((int(input_ids.shape[0]), 4), dtype=torch.float32)
        masked = token_padding.mask_router_logits_for_padding(logits)
        observed.append((int(valid_cnt.item()), masked))
        return torch.zeros((int(input_ids.shape[0]), 8), dtype=torch.bfloat16)

    model.model.forward = _capture_forward  # type: ignore[method-assign]
    cfg = _make_cfg(num_partitions=8, block_size=512)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    monkeypatch.setattr(adapter, "_bind_pools_for_layers", lambda *a, **kw: None)
    monkeypatch.setattr(adapter, "_build_attn_metadata", lambda **kw: {})
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *a, **kw: contextlib.nullcontext(),
    )

    qsa_pool = torch.zeros(adapter._layout.qsa_shape(cfg.num_blocks), dtype=torch.uint8)
    ngram_pool = torch.zeros(
        adapter._layout.ngram_shape(cfg.num_blocks), dtype=torch.int32
    )
    bt = torch.zeros((cfg.max_num_seqs, 4), dtype=torch.int32)
    m_sb = torch.zeros(
        (cfg.max_num_seqs, adapter._layout.pages_per_slot), dtype=torch.int32
    )
    m_ck = torch.zeros(
        (cfg.max_num_seqs, cfg.recurrent_window, adapter._layout.pages_per_slot),
        dtype=torch.int32,
    )
    m_ro = torch.zeros((cfg.num_blocks,), dtype=torch.int32)
    kv_lens = torch.tensor([5, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 5, 5, 5, 5], dtype=torch.int32)
    rd = torch.tensor([1, 1, 1], dtype=torch.int32)

    assert token_padding._padding_state is None
    adapter._forward_layers(
        {},
        [qsa_pool, ngram_pool],
        input_ids=torch.zeros((8,), dtype=torch.int32),
        positions=torch.zeros((8,), dtype=torch.int32),
        kv_lens=kv_lens,
        block_tables=bt,
        query_start_loc=qsl,
        req_dist=rd,
        mamba_state_blocks=m_sb,
        mamba_ckpt_blocks=m_ck,
        mamba_slot_read_offsets=m_ro,
    )
    assert token_padding._padding_state is None
    assert len(observed) == 1
    assert observed[0][0] == 5
    assert torch.isfinite(observed[0][1][:5]).all()
    assert torch.isnan(observed[0][1][5:]).all()


def test_init_arms_moe_decode_oneshot_ar_and_fp8_draft_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen4ExpExportableLLM.__init__ must arm fused_moe_decode (target + draft),
    install model oneshot TP all-reduce, and attach FP8 draft lm_head."""
    from vllm_torchtpu.distributed import tpu_communicator
    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import shard_argmax

    arm_calls: list[tuple[object, str, bool, bool]] = []
    ar_calls: list[object] = []
    fp8_calls: list[object] = []

    def _spy_arm_model(
        mod: torch.nn.Module, what: str = "model", padding_mask: bool = False
    ) -> int:
        arm_calls.append(
            (mod, what, bool(padding_mask), token_padding._padding_state is not None)
        )
        return 1

    def _spy_install_ar(
        mod: torch.nn.Module, vllm_config: object, device: object
    ) -> bool:
        ar_calls.append(mod)
        return True

    def _spy_attach_fp8(mod: object) -> bool:
        fp8_calls.append(mod)
        return True

    monkeypatch.setattr(moe_decode, "arm_model", _spy_arm_model)
    monkeypatch.setattr(tpu_communicator, "install_model_all_reduce", _spy_install_ar)
    monkeypatch.setattr(shard_argmax, "attach_fp8_head", _spy_attach_fp8)
    monkeypatch.setattr("vllm.distributed.model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_rank", lambda: 2)

    model = _FakeQwen4ExpModel(tp_rank=2)
    qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        _make_cfg(num_partitions=8, block_size=512),
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )

    assert len(arm_calls) == 2
    assert arm_calls[0][0] is model
    assert arm_calls[0][1] == "target model"
    assert arm_calls[0][2] is True
    assert arm_calls[0][3] is True  # token_padding._padding_state set during arming
    assert arm_calls[1][0] is model._export_mtp_draft
    assert arm_calls[1][1] == "draft model"
    assert token_padding._padding_state is None  # cleaned up after __init__
    assert ar_calls == [model]
    assert fp8_calls == [model._export_mtp_draft]


def test_spmd_shard_argmax_uses_per_rank_buffer_not_rank0_int() -> None:
    """_spmd_shard_argmax_rank must offset local vocab ids by the per-rank
    sharded buffer instead of baking rank 0's Python int head.tp_rank."""
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import shard_argmax

    model = _FakeQwen4ExpModel(tp_rank=5)
    qwen4_exp_adapter._register_sp_tp_rank_buffer(model, tp_size=8)

    # Local logits of width 16; max is at local index 7.
    local_logits = torch.full((2, 16), -1.0, dtype=torch.bfloat16)
    local_logits[0, 7] = 5.0
    local_logits[1, 3] = 4.0

    # Even when caller passes rank 0's Python int (as traced on rank 0), the
    # SPMD wrapper must add rank=5 * 16 = 80 -> global ids 87 and 83.
    with qwen4_exp_adapter._spmd_shard_argmax_rank(model, tp_size=8):
        cand = shard_argmax.local_candidates(local_logits, 0, org_vocab_size=128)
    assert cand.shape == (2, 2)
    assert cand[:, 1].to(torch.int32).tolist() == [87, 83]


def test_exporter_extra_outputs_supports_explicit_dtype() -> None:
    """_forward_intermediates and _draft_intermediates must preserve explicit
    dtypes on 3-tuple (name, width, dtype) entries while defaulting 2-tuples to
    the activation dtype."""
    from vllm_torchtpu.experimental.export import exporter

    cfg = _make_cfg(num_partitions=8, block_size=512)

    class _StubModel:
        export_config = cfg

        def forward_extra_outputs(self):
            return [
                ("aux_hidden_states", 32),
                ("qsa_last_selection", 512, "i32"),
            ]

        def drafter_intermediates(self):
            return ("aux_hidden_states", "qsa_last_selection")

    stub = _StubModel()
    fwd = exporter._forward_intermediates(stub, bucket_size=16)  # type: ignore[arg-type]
    assert list(fwd.keys()) == [
        "hidden_states",
        "aux_hidden_states",
        "qsa_last_selection",
    ]
    assert fwd["aux_hidden_states"] == api.ShapeDtypeStruct((16, 32), "bf16")
    assert fwd["qsa_last_selection"] == api.ShapeDtypeStruct((16, 512), "i32")

    drafter = exporter._DRAFTERS["mtp"]
    draft_ins = exporter._draft_intermediates(stub, drafter, bucket_size=16)  # type: ignore[arg-type]
    assert draft_ins == [
        ("aux_hidden_states", api.ShapeDtypeStruct((16, 32), "bf16")),
        ("qsa_last_selection", api.ShapeDtypeStruct((16, 512), "i32")),
    ]


def test_shared_blocks_accepts_compact_group_ids() -> None:
    """pooled_qsa.shared_blocks must accept compact [rows, block_topk] int32
    group IDs and match the legacy [rows, token_topk + ratio - 1] token-ID
    layout identically."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pooled_qsa import (
        shared_blocks,
    )

    compress_ratio = 4
    token_topk = 16  # block_topk = 4
    # Row 0: long context (lengths=40 -> 10 groups > 4): uses shared selection.
    # Row 1: short context (lengths=12 -> 3 groups <= 4): falls back to visible_blocks.
    compact = jnp.array([[2, 5, 8, -1], [0, 1, -1, -1]], dtype=jnp.int32)
    expanded_cols = []
    for g in [2, 5, 8, -1]:
        expanded_cols.extend([g * 4 + j if g >= 0 else -1 for j in range(4)])
    expanded_row0 = expanded_cols + [-1, -1, -1]
    expanded_row1 = [0, 1, 2, 3, 4, 5, 6, 7] + [-1] * (
        token_topk + compress_ratio - 1 - 8
    )
    expanded = jnp.array([expanded_row0, expanded_row1], dtype=jnp.int32)
    lengths = jnp.array([40, 12], dtype=jnp.int32)

    got_compact = shared_blocks(compact, lengths, compress_ratio, token_topk)
    got_expanded = shared_blocks(expanded, lengths, compress_ratio, token_topk)
    assert got_compact.tolist() == got_expanded.tolist()
    assert got_compact.tolist() == [[2, 5, 8, 0], [0, 1, 2, -1]]


def test_unpack_union_selection_matches_per_row_with_ga_and_idle() -> None:
    """unpack_union_selection must reconstruct ascending per-row group IDs from
    two-half DCP unions plus the recent-tile g_a flag, masking idle slots."""
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
        qwen38_wholestep_call,
    )

    # 2 requests (nreq=2), T=4, budget=4, W=8 (2 halves of 4).
    # Req 0: live, context=40 (ga=10).
    #   even half groups: [0 (rows 0,1 -> 0b0011), 4 (rows 0,2 -> 0b0101), 0, 0]
    #   odd  half groups: [3 (rows 1,3 -> 0b1010), 7 (rows 0,1,2,3 -> 0b1111), 0, 0]
    #   sga_row[0..3] = [0, 1, 0, 1] -> rows 1 and 3 also select ga=10!
    # Req 1: idle (starts[1] == starts[2]), has stale union entries that must be masked.
    qu_id = jnp.array(
        [
            [[0, 4, 0, 0, 3, 7, 0, 0]],
            [[1, 2, 0, 0, 5, 6, 0, 0]],
        ],
        dtype=jnp.int32,
    )
    qu_cd = jnp.array(
        [
            [[0b0011, 0b0101, 0, 0, 0b1010, 0b1111, 0, 0]],
            [[0b1111, 0b1111, 0, 0, 0b1111, 0b1111, 0, 0]],
        ],
        dtype=jnp.int32,
    )
    sga_row = (
        jnp.zeros((1, 128), dtype=jnp.int32)
        .at[0, :8]
        .set(jnp.array([0, 1, 0, 1, 1, 1, 1, 1], dtype=jnp.int32))
    )
    context = jnp.array([40, 0], dtype=jnp.int32)
    starts = jnp.array([0, 4, 4], dtype=jnp.int32)

    got = qwen38_wholestep_call.unpack_union_selection(
        qu_id, qu_cd, sga_row, context, starts, budget=4, T=4, B=8
    )
    assert got.shape == (8, 4)
    assert got.dtype == jnp.int32
    assert got.tolist() == [
        [0, 4, 7, -1],  # req 0, t=0: {0, 4, 7}
        [0, 3, 7, 10],  # req 0, t=1: {0, 3, 7} + ga=10
        [4, 7, -1, -1],  # req 0, t=2: {4, 7}
        [3, 7, 10, -1],  # req 0, t=3: {3, 7} + ga=10
        [-1, -1, -1, -1],  # req 1 (idle)
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
        [-1, -1, -1, -1],
    ]


def test_pool_layout_mtp_main_kv_only_shrinks_pool_by_60_pct() -> None:
    """mtp_main_kv_only drops compressed K and raw ring from mtp_pool (5 -> 2
    manager blocks/page under DCP-2 unsplit, a 60% HBM reduction)."""
    lay = Qwen4ExpPoolLayout(
        block_tokens=512,
        n_qsa=12,
        n_gdn=36,
        main_kv_dcp=2,
        mtp_main_kv_only=True,
    )
    assert lay.mtp_mb_per_page == 2
    assert lay.mtp_shape(100) == (100, 8, KB, *ROW_SHAPE)

    bt = torch.tensor([[1, 2, 4], [7, 8, 9]], dtype=torch.int32)
    ring, main, comp = lay.unified_mtp_tables(bt)
    assert main.shape == (2, 6)
    assert main[0].tolist() == [2, 3, 4, 5, 8, 9]
    assert main[1].tolist() == [14, 15, 16, 17, 18, 19]
    assert ring.shape == (2, 1)
    assert comp.shape == main.shape


def test_default_mk_env_matches_c32_mtp_tail_and_zero_expert_copies() -> None:
    """Default export env matches agentx-c32: MtpTail + shared selection +
    main-KV-only MTP instead of MkDraft, and 0 expert copies to maximize KV HBM."""
    env = qwen4_exp_adapter._DEFAULT_MK_ENV
    assert env["VLLM_TPU_MK_DRAFT"] == "0"
    assert env["VLLM_TPU_MK_DRAFT_FUSED_LOOP"] == "0"
    assert env["VLLM_TPU_MK_EXPERT_COPIES"] == "0"
    assert "mkdraft=1" not in env["VLLM_TPU_MEGAKERNEL"].split(",")
    assert "mtp=1" in env["VLLM_TPU_MEGAKERNEL"].split(",")
    assert "mtpgreedy=1" in env["VLLM_TPU_MEGAKERNEL"].split(",")
    assert env["VLLM_TPU_QSA_DRAFT_SHARED_SELECTION"] == "1"
    assert env["VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY"] == "1"


def test_adapter_c32_emits_qsa_last_selection_and_main_kv_only_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In default c32 mode, Qwen4ExpExportableLLM emits qsa_last_selection
    (i32 [B, 512]) from target forward, consumes it in drafter_intermediates,
    shrinks mtp_pool to main-KV-only (8 kb/page), and captures write_selection_sink
    purely functionally during _forward_layers."""
    for var in (
        "VLLM_TPU_MK_DRAFT",
        "VLLM_TPU_MEGAKERNEL",
        "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION",
        "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY",
        "VLLM_TPU_QSA_MAIN_KV_DCP",
        "VLLM_TPU_QSA_COMPRESSED_DCP",
        "VLLM_TPU_QSA_MTP_KV_DCP",
    ):
        monkeypatch.delenv(var, raising=False)

    model = _FakeQwen4ExpModel(tp_rank=0)
    last_attn = model.model.layers[47].self_attn
    last_attn.write_selection_sink = lambda sel: None  # type: ignore[attr-defined]

    def _stub_forward(
        input_ids: torch.Tensor, positions: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = int(input_ids.shape[0])
        assert getattr(last_attn, "_selection_sink", None) is not None
        # Token indices [4*g, 4*g+1, 4*g+2, 4*g+3] for groups g=0..511 (row 0),
        # and -1 padding on trailing groups for row 1.
        sel = torch.full((b, 2051), -1, dtype=torch.int32)
        for g in range(512):
            for j in range(4):
                sel[0, g * 4 + j] = g * 4 + j
        sel[1, :12] = torch.arange(12, dtype=torch.int32)
        last_attn.write_selection_sink(sel)
        return (
            torch.zeros((b, 8), dtype=torch.bfloat16),
            torch.zeros((b, 32), dtype=torch.bfloat16),
        )

    model.model.forward = _stub_forward  # type: ignore[method-assign]
    cfg = _make_cfg(num_partitions=8, block_size=512)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    assert adapter.forward_extra_outputs() == [
        ("aux_hidden_states", 32),
        ("qsa_last_selection", 512, "i32"),
    ]
    assert adapter.drafter_intermediates() == (
        "aux_hidden_states",
        "qsa_last_selection",
    )
    assert adapter.mtp_abstract_states()[0].shape == (128, 8, KB, *ROW_SHAPE)

    monkeypatch.setattr(adapter, "_bind_pools_for_layers", lambda *a, **kw: None)
    monkeypatch.setattr(adapter, "_build_attn_metadata", lambda **kw: {})
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *a, **kw: contextlib.nullcontext(),
    )

    qsa_pool = torch.zeros(adapter._layout.qsa_shape(cfg.num_blocks), dtype=torch.uint8)
    ngram_pool = torch.zeros(
        adapter._layout.ngram_shape(cfg.num_blocks), dtype=torch.int32
    )
    bt = torch.zeros((cfg.max_num_seqs, 4), dtype=torch.int32)
    m_sb = torch.zeros(
        (cfg.max_num_seqs, adapter._layout.pages_per_slot), dtype=torch.int32
    )
    m_ck = torch.zeros(
        (cfg.max_num_seqs, cfg.recurrent_window, adapter._layout.pages_per_slot),
        dtype=torch.int32,
    )
    m_ro = torch.zeros((cfg.num_blocks,), dtype=torch.int32)
    kv_lens = torch.tensor([4, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    rd = torch.tensor([0, 1, 1], dtype=torch.int32)

    out = adapter._forward_layers(
        {},
        [qsa_pool, ngram_pool],
        input_ids=torch.zeros((4,), dtype=torch.int32),
        positions=torch.zeros((4,), dtype=torch.int32),
        kv_lens=kv_lens,
        block_tables=bt,
        query_start_loc=qsl,
        req_dist=rd,
        mamba_state_blocks=m_sb,
        mamba_ckpt_blocks=m_ck,
        mamba_slot_read_offsets=m_ro,
    )
    assert len(out) == 4
    last_sel = out[3]
    assert last_sel.shape == (4, 512)
    assert last_sel.dtype == torch.int32
    assert last_sel[0].tolist() == list(range(512))
    assert last_sel[1, :5].tolist() == [0, 1, 2, -1, -1]
    assert getattr(last_attn, "_selection_sink", None) is None


def test_forward_megakernel_reads_whole_last_selection_before_bind_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_forward_megakernel must read self._whole.last_selection inside
    _bind_all_weights before the context manager restores submodule __dict__
    attributes (including _export_mk_whole.last_selection) back to None."""
    for var in (
        "VLLM_TPU_MK_DRAFT",
        "VLLM_TPU_MEGAKERNEL",
        "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION",
        "VLLM_TPU_MTP_LOOP_MAIN_KV_ONLY",
        "VLLM_TPU_QSA_MAIN_KV_DCP",
        "VLLM_TPU_QSA_COMPRESSED_DCP",
        "VLLM_TPU_QSA_MTP_KV_DCP",
    ):
        monkeypatch.delenv(var, raising=False)

    model = _FakeQwen4ExpModel(tp_rank=0)

    class _FakeWhole(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tail = True
            self.emit_last_selection = True
            self.last_selection: torch.Tensor | None = None

        def bind_pool(self, *args: object, **kwargs: object) -> None:
            return None

    class _FakeSegments(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layout = None
            self.kinds: dict[object, object] = {}
            self.head_groups: list[list[int]] = []
            self.pool = None

    whole = _FakeWhole()
    segments = _FakeSegments()
    model._export_mk_whole = whole  # type: ignore[attr-defined]
    model._export_mk_segments = segments  # type: ignore[attr-defined]

    expected_sel = torch.full((4, 512), -1, dtype=torch.int32)
    expected_sel[0, :3] = torch.tensor([1, 5, 9], dtype=torch.int32)

    def _stub_forward_wholestep(
        self_backbone: object,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seg: object,
        w: _FakeWhole,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w.last_selection = expected_sel
        b = int(input_ids.shape[0])
        return (
            torch.zeros((b, 8), dtype=torch.bfloat16),
            torch.zeros((b, 32), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(
        type(model.model),
        "forward_wholestep",
        _stub_forward_wholestep,
        raising=False,
    )

    cfg = _make_cfg(num_partitions=8, block_size=512)
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    adapter._whole = whole
    adapter._segments = segments
    monkeypatch.setattr(adapter, "_bind_pools_for_layers", lambda *a, **kw: None)
    monkeypatch.setattr(adapter, "_build_attn_metadata", lambda **kw: {})
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *a, **kw: contextlib.nullcontext(),
    )

    qsa_pool = torch.zeros(adapter._layout.qsa_shape(cfg.num_blocks), dtype=torch.uint8)
    ngram_pool = torch.zeros(
        adapter._layout.ngram_shape(cfg.num_blocks), dtype=torch.int32
    )
    bt = torch.zeros((cfg.max_num_seqs, 4), dtype=torch.int32)
    m_sb = torch.zeros(
        (cfg.max_num_seqs, adapter._layout.pages_per_slot), dtype=torch.int32
    )
    m_ck = torch.zeros(
        (cfg.max_num_seqs, cfg.recurrent_window, adapter._layout.pages_per_slot),
        dtype=torch.int32,
    )
    m_ro = torch.zeros((cfg.num_blocks,), dtype=torch.int32)
    kv_lens = torch.tensor([4, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    rd = torch.tensor([0, 1, 1], dtype=torch.int32)

    out = adapter._forward_megakernel(
        {},
        [qsa_pool, ngram_pool],
        input_ids=torch.zeros((4,), dtype=torch.int32),
        positions=torch.zeros((4,), dtype=torch.int32),
        kv_lens=kv_lens,
        block_tables=bt,
        query_start_loc=qsl,
        req_dist=rd,
        mamba_state_blocks=m_sb,
        mamba_ckpt_blocks=m_ck,
        mamba_slot_read_offsets=m_ro,
    )
    assert len(out) == 4
    assert torch.equal(out[3], expected_sel)
    # _bind_all_weights restores the module attribute so traced tensors do not leak.
    assert whole.last_selection is None


def test_qsa_attend_skips_unused_indexer_weights_under_shared_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Qwen4ExpQSA.attend runs a shared-selection op, it must not read
    indexer weights that the kernel dead-code-eliminates (q_layernorm for any
    shared op; index_qk_proj and k_layernorm too for main-KV-only shared ops).
    Otherwise export's _draft_params prunes those weights and later lowering
    captures live unbound device tensors."""
    from vllm_torchtpu.models.qwen4_exp.experimental.attention import (
        QSAMetadata,
        Qwen4ExpQSA,
    )

    captured_args: list[tuple[object, ...]] = []

    def _make_op() -> object:
        def _fake_op(
            *args: object, **kwargs: object
        ) -> tuple[torch.Tensor, torch.Tensor]:
            captured_args.append(args)
            q = args[0]
            assert isinstance(q, torch.Tensor)
            return (
                torch.zeros((q.shape[0], 16), dtype=q.dtype),
                torch.full((q.shape[0], 512), -1, dtype=torch.int32),
            )

        return _fake_op

    q_ln_w = torch.ones((128,), dtype=torch.bfloat16)
    k_ln_w = torch.full((128,), 2.0, dtype=torch.bfloat16)
    idx_calls: list[int] = []

    def _index_qk_proj(x: torch.Tensor) -> torch.Tensor:
        idx_calls.append(int(x.shape[0]))
        return torch.full((x.shape[0], 640), 3.0, dtype=x.dtype)

    bt_md = SimpleNamespace(block_tables=torch.zeros((1, 1), dtype=torch.int32))
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen4_exp.experimental.attention.get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                "mtp.attn.raw_ring": bt_md,
                "mtp.attn": bt_md,
                "mtp.attn.compressed_k": bt_md,
            }
        ),
    )

    fake_self = SimpleNamespace(
        pooled=True,
        prefix="mtp.attn",
        main_cache_name="mtp.attn",
        compressed_cache_name="mtp.attn.compressed_k",
        cache_owners=(torch.zeros((1,)),),
        _op=_make_op(),
        _rows_op=_make_op(),
        _shared_ops=(_make_op(), _make_op()),
        _shared_main_kv_op=_make_op(),
        _shared_rows_main_kv_op=_make_op(),
        _selection_source=torch.zeros((4, 512), dtype=torch.int32),
        _functional_selection=True,
        _functional_selection_rows=None,
        _main_kv_only_all=True,
        fp8_kv=False,
        index_n_heads=4,
        index_head_dim=128,
        q_proj=lambda x: torch.zeros((x.shape[0], 16), dtype=x.dtype),
        k_proj=lambda x: torch.zeros((x.shape[0], 16), dtype=x.dtype),
        v_proj=lambda x: torch.zeros((x.shape[0], 16), dtype=x.dtype),
        q_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
        k_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
        indexer=SimpleNamespace(
            index_qk_proj=_index_qk_proj,
            q_layernorm=SimpleNamespace(weight=q_ln_w),
            k_layernorm=SimpleNamespace(weight=k_ln_w),
        ),
        rope_cache=torch.zeros((1,)),
        write_selection_sink=lambda _sel: None,
    )
    hidden = torch.zeros((4, 2560), dtype=torch.bfloat16)
    positions = torch.zeros((4,), dtype=torch.int32)
    md = QSAMetadata(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        context_lens=torch.tensor([4], dtype=torch.int32),
        state_slots=torch.zeros((1,), dtype=torch.int32),
        main_block_table=torch.zeros((1, 1), dtype=torch.int32),
        compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
    )

    # 1. Main-KV-only step 0 (rows!=None): must skip index_qk_proj, q_ln, k_ln.
    Qwen4ExpQSA.attend_with_indices(
        fake_self,  # type: ignore[arg-type]
        hidden,
        positions,
        md,
        rows=torch.tensor([3], dtype=torch.int32),
    )
    assert idx_calls == [], (
        f"index_qk_proj must not run under main_kv_only: {idx_calls}"
    )
    args0 = captured_args[-1]
    assert isinstance(args0[3], torch.Tensor) and args0[3].shape == (4, 640)
    assert args0[6] is not q_ln_w and args0[6].shape == (128,)
    assert args0[7] is not k_ln_w and args0[7].shape == (128,)

    # 2. Main-KV-only loop step (rows=None, main_kv_only=True): must also skip all 3.
    Qwen4ExpQSA.attend_with_indices(
        fake_self,  # type: ignore[arg-type]
        hidden[:1],
        positions[:1],
        md,
        main_kv_only=True,
    )
    assert idx_calls == []
    args1 = captured_args[-1]
    assert isinstance(args1[3], torch.Tensor) and args1[3].shape == (1, 640)
    assert args1[6] is not q_ln_w
    assert args1[7] is not k_ln_w

    # 3. Non-main-KV-only shared step: still needs index_qk_proj & k_ln, skips q_ln.
    fake_self._main_kv_only_all = False
    Qwen4ExpQSA.attend_with_indices(
        fake_self,  # type: ignore[arg-type]
        hidden,
        positions,
        md,
        rows=torch.tensor([3], dtype=torch.int32),
    )
    assert idx_calls == [4]
    args2 = captured_args[-1]
    assert args2[6] is not q_ln_w
    assert args2[7] is k_ln_w


def test_write_main_cache_single_row_uses_in_place_pallas_writer(monkeypatch):
    """Single-row main-KV writes must route through the in-place ``write_main_rows``
    Pallas kernel rather than ``pool.at[...].set(...)``.

    In ``draft_bucket4`` (``active_reqs == 1``), XLA lowers a 1-row scatter to
    ``dynamic-update-slice`` with a transposed size-1 dimension layout, which
    prevents aliasing across ``stablehlo.case`` branches and forces a full
    10+ GiB HBM copy of the MTP KV pool.
    """
    import jax.numpy as jnp

    from vllm_torchtpu.models.qwen4_exp.experimental.kernels import pooled_qsa

    calls: list[tuple[jnp.ndarray, jnp.ndarray]] = []

    def _fake_write_main_rows(pool, rows, page, offsets):
        calls.append((page, offsets))
        return pool

    monkeypatch.setattr(pooled_qsa, "write_main_rows", _fake_write_main_rows)

    pool = jnp.zeros((8, 512, 1, 4, 256), dtype=jnp.float8_e4m3fn)
    row = jnp.zeros((1, 1, 4, 256), dtype=jnp.float8_e4m3fn)
    page = jnp.array([3], dtype=jnp.int32)
    logical = jnp.array([519], dtype=jnp.int32)

    # Valid row: passes page=3, offset=519 % 512 = 7.
    pooled_qsa._write_main_cache_universal(pool, row, page, logical, jnp.array([True]))
    assert len(calls) == 1, "single-row write must call write_main_rows"
    assert int(calls[0][0][0]) == 3
    assert int(calls[0][1][0]) == 7

    # Invalid row: masks page to len(pool) so write_main_rows skips the DMA.
    pooled_qsa._write_main_cache_universal(pool, row, page, logical, jnp.array([False]))
    assert len(calls) == 2
    assert int(calls[1][0][0]) == 8
