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
    assert "mkdraft=1" in env["VLLM_TPU_MEGAKERNEL"].split(",")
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
    assert adapter.mtp_abstract_states()[0].shape == (128, 20, KB, *ROW_SHAPE)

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
