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
"""CPU unit tests for Unified Hybrid Page Pool & Export HBM Auto-Sizing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.experimental.export import (
    api,
    cli,
    exporter,
    qwen4_exp_adapter,
    universal_adapter,
)
from vllm_torchtpu.experimental.export.qwen4_exp_pool import (
    KB,
    MANAGER_BLOCKS,
    ROW_SHAPE,
    Qwen4ExpPoolLayout,
    read_ngram_context_unified,
    write_ngram_context_unified,
)


class _FakeAttn:
    def __init__(self, idx: int) -> None:
        self.prefix = f"model.layers.{idx}.self_attn"
        self.main_cache_name = self.prefix
        self.compressed_cache_name = f"{self.prefix}.compressed_k"
        self.main_kv_dcp = 1


class _FakeGdn:
    def __init__(self, idx: int) -> None:
        self.prefix = f"model.layers.{idx}.linear_attn"
        self.kv_cache: tuple[torch.Tensor, ...] = ()


class _FakePle:
    def __init__(self, idx: int) -> None:
        self.prefix = f"model.layers.{idx}.ple"
        self._finalized = True


class _FakeLayer(torch.nn.Module):
    def __init__(self, idx: int, layer_type: str, has_ple: bool = False) -> None:
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "full_attention":
            self.self_attn = _FakeAttn(idx)
        else:
            self.linear_attn = _FakeGdn(idx)
        self.ple = _FakePle(idx) if has_ple else None


class _FakeQwen4ExpModel(torch.nn.Module):
    """Minimal Qwen4Exp model with 36 GDN + 12 QSA layers (48 total)."""

    def __init__(self, *, with_mtp: bool = False) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.hc_count = 4
        layers: list[torch.nn.Module] = []
        # 12 groups of (3 GDN + 1 QSA) = 36 GDN + 12 QSA = 48 layers.
        for g in range(12):
            for j in range(3):
                idx = g * 4 + j
                layers.append(_FakeLayer(idx, "linear_attention", has_ple=(idx == 1)))
            layers.append(_FakeLayer(g * 4 + 3, "full_attention"))
        self.model.layers = torch.nn.ModuleList(layers)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)
        if with_mtp:
            mtp_draft = torch.nn.Module()
            mtp_draft.fc = torch.nn.Linear(32, 8, bias=False)
            object.__setattr__(self, "_export_mtp_draft", mtp_draft)


def test_unified_layout_geometry_and_non_contiguous_zero_collision() -> None:
    lay = Qwen4ExpPoolLayout(block_tokens=512, n_qsa=12, n_gdn=36)
    assert lay.kpb == 32
    assert lay.slot_kb == 160
    assert lay.pages_per_slot == 5
    assert lay.mb_per_page == 8

    lay_128 = Qwen4ExpPoolLayout(block_tokens=128, n_qsa=12, n_gdn=36)
    assert lay_128.kpb == 8
    assert lay_128.pages_per_slot == 20
    assert lay_128.mb_per_page == 2

    # Two sequences with non-contiguous, scrambled physical page IDs.
    slot_blocks = torch.tensor(
        [
            [17, 3, 42, 9, 25],
            [8, 31, 12, 50, 6],
        ],
        dtype=torch.int32,
    )
    # Disjoint attention KV pages.
    kv_bt = torch.tensor([[1, 2, 4], [5, 7, 10]], dtype=torch.int32)

    gdn_kbs: set[int] = set()
    for l_idx in range(lay.n_gdn):
        mbs = lay.unified_gdn_state_blocks(slot_blocks, l_idx)
        assert mbs.shape == (2,)
        for r in range(2):
            mb = int(mbs[r].item())
            for k in range(MANAGER_BLOCKS):
                kb = mb * MANAGER_BLOCKS + k
                assert kb not in gdn_kbs, f"GDN collision at kb={kb}"
                gdn_kbs.add(kb)

    ring_kbs: set[int] = set()
    for o in range(lay.n_qsa):
        rids = lay.unified_ring_ids(slot_blocks, o)
        assert rids.shape == (2, 1)
        for r in range(2):
            kb = int(rids[r, 0].item())
            assert kb not in ring_kbs, f"Ring collision at kb={kb}"
            ring_kbs.add(kb)

    ple_mbs = lay.unified_ple_block_ids(slot_blocks)
    assert ple_mbs.shape == (2,)
    ple_kbs: set[int] = set()
    for r in range(2):
        mb = int(ple_mbs[r].item())
        for k in range(MANAGER_BLOCKS):
            kb = mb * MANAGER_BLOCKS + k
            assert kb not in ple_kbs, f"PLE collision at kb={kb}"
            ple_kbs.add(kb)

    assert len(gdn_kbs) == 2 * 36 * MANAGER_BLOCKS
    assert len(ring_kbs) == 2 * 12
    assert len(ple_kbs) == 2 * MANAGER_BLOCKS
    assert gdn_kbs.isdisjoint(ring_kbs)
    assert gdn_kbs.isdisjoint(ple_kbs)
    assert ring_kbs.isdisjoint(ple_kbs)

    # Every recurrent kernel block falls strictly inside the slot's 5 assigned pages.
    all_recurrent_kbs = gdn_kbs | ring_kbs | ple_kbs
    expected_kbs = {
        int(p) * lay.kpb + k
        for p in slot_blocks.flatten().tolist()
        for k in range(lay.kpb)
    }
    assert all_recurrent_kbs == expected_kbs

    # Attention KV pages (on distinct physical blocks) are completely disjoint.
    kv_kbs: set[int] = set()
    for o in range(lay.n_qsa):
        kv_kbs.update(lay.main_table(kv_bt, o).flatten().tolist())
        kv_kbs.update(lay.comp_table(kv_bt, o).flatten().tolist())
    assert all_recurrent_kbs.isdisjoint(kv_kbs)

    # 3D checkpoint tensor [S, W, P] addressing preserves [S, W] shape.
    ckpt_blocks = torch.tensor(
        [
            [[17, 3, 42, 9, 25], [20, 21, 22, 23, 24]],
            [[8, 31, 12, 50, 6], [60, 61, 62, 63, 64]],
        ],
        dtype=torch.int32,
    )
    assert lay.unified_gdn_state_blocks(ckpt_blocks, 35).shape == (2, 2)
    assert lay.unified_ple_block_ids(ckpt_blocks).shape == (2, 2)


def test_ngram_context_unified_read_write_and_speculative_rollback() -> None:
    num_blocks = 64
    ngram_pool = torch.zeros(
        Qwen4ExpPoolLayout.ngram_shape(num_blocks), dtype=torch.int32
    )

    # Seq 0 owns non-contiguous pages [11, 23, 7, 40, 19]; seq 1 is inactive (all 0).
    slot_blocks = torch.tensor(
        [[11, 23, 7, 40, 19], [0, 0, 0, 0, 0]], dtype=torch.int32
    )
    kv_lens = torch.tensor([0, 0], dtype=torch.int32)
    prev = read_ngram_context_unified(ngram_pool, slot_blocks, kv_lens)
    assert prev.tolist() == [[0, 0], [0, 0]]

    # Prefill 5 tokens [10, 20, 30, 40, 50] for seq 0.
    input_ids = torch.tensor([10, 20, 30, 40, 50, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 5, 5], dtype=torch.int32)
    ngram_pool = write_ngram_context_unified(
        ngram_pool, input_ids, qsl, prev, slot_blocks
    )
    assert ngram_pool[11].tolist() == [40, 50]
    assert ngram_pool[0].tolist() == [0, 0]

    # Speculative verify 4 tokens [60, 70, 80, 90] across 4 checkpoint slots.
    kv_lens = torch.tensor([5, 0], dtype=torch.int32)
    ckpt_blocks = torch.tensor(
        [
            [
                [11, 23, 7, 40, 19],
                [12, 24, 8, 41, 20],
                [13, 25, 9, 42, 21],
                [14, 26, 10, 43, 22],
            ],
            [[0] * 5 for _ in range(4)],
        ],
        dtype=torch.int32,
    )
    ro = torch.zeros(num_blocks, dtype=torch.int32)
    prev2 = read_ngram_context_unified(
        ngram_pool, slot_blocks, kv_lens, ckpt_blocks, ro
    )
    assert prev2.tolist() == [[40, 50], [0, 0]]

    verify_ids = torch.tensor([60, 70, 80, 90, 0, 0, 0, 0], dtype=torch.int32)
    qsl2 = torch.tensor([0, 4, 4], dtype=torch.int32)
    ngram_pool = write_ngram_context_unified(
        ngram_pool, verify_ids, qsl2, prev2, slot_blocks, ckpt_blocks
    )

    # Runtime sets mamba_slot_read_offsets[p_i] = accepted for all p_i in primary slot.
    for accepted, expected in [(0, [50, 60]), (1, [60, 70]), (3, [80, 90])]:
        ro.zero_()
        for p in slot_blocks[0].tolist():
            ro[p] = accepted
        got = read_ngram_context_unified(
            ngram_pool, slot_blocks, kv_lens, ckpt_blocks, ro
        )
        assert got[0].tolist() == expected
    assert ngram_pool[0].tolist() == [0, 0]


def test_fit_num_blocks_subtracts_runtime_reserve_and_records_config() -> None:
    from vllm_torchtpu import utils

    # 1. UniversalVllmExportableLLM with default 4 GiB reserve.
    cfg = api.TextOnlyLLMExportConfig(
        model_name="tiny",
        num_layers=2,
        num_kv_heads=4,
        head_dim=128,
        block_size=128,
        num_blocks=64,
    )
    adapter = universal_adapter.UniversalVllmExportableLLM.__new__(
        universal_adapter.UniversalVllmExportableLLM
    )
    adapter._export_config = cfg
    adapter._vllm_config = None
    adapter._model = torch.nn.Module()
    adapter._mtp_draft = None
    adapter._draft_model = None
    adapter._attn_layers = []
    adapter._mamba_layers = []
    adapter._kv_cache_groups = []
    block_bytes = 2 * 128 * 4 * 2 * 128 * 2
    reserve = 4 * 1024**3
    budget = utils.HbmBudget(
        total_limit=reserve + 100 * block_bytes,
        total_used=10 * block_bytes,
        cap=reserve + 90 * block_bytes,
        available=reserve + 25 * block_bytes + 123,
    )
    with mock.patch.object(utils, "compute_hbm_budget", return_value=budget):
        fitted = adapter.fit_num_blocks_to_hbm(0.9, devices=["tpu:0"])
    assert fitted == 25
    assert adapter.export_config.num_blocks == 25
    assert adapter.export_config.hbm_reserve_bytes_per_device == reserve

    # 2. Qwen4ExpExportableLLM in unified mode: zero fixed_bytes, records reserve.
    qwen_model = _FakeQwen4ExpModel(with_mtp=True)
    qwen_cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen4-exp-unified",
        hidden_size=8,
        vocab_size=16,
        num_layers=48,
        block_size=512,
        num_blocks=64,
        max_num_seqs=8,
        max_model_len=2048,
        token_buckets=(4, 8),
        req_buckets=(8,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    qwen_adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        qwen_model,
        qwen_cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )
    # Per block: unified_pool (32*128*1024 B) + ngram (8 B) + mtp_pool (12*128*1024 B).
    per_block = (32 + 12) * KB * 1024 + 8
    custom_reserve = 2 * 1024**3
    fitted_q = qwen_adapter.fit_num_blocks_to_hbm(
        0.9,
        kv_cache_memory_bytes=custom_reserve + 19 * per_block + 5,
        rvllm_runtime_reserve_bytes=custom_reserve,
    )
    assert fitted_q == 19
    assert qwen_adapter.export_config.num_blocks == 19
    assert qwen_adapter.export_config.hbm_reserve_bytes_per_device == custom_reserve

    # 3. Exhausting budget after reserve raises ValueError.
    with pytest.raises(ValueError, match="runtime reserve"):
        qwen_adapter.fit_num_blocks_to_hbm(
            0.9,
            kv_cache_memory_bytes=custom_reserve + per_block - 1,
            rvllm_runtime_reserve_bytes=custom_reserve,
        )


def test_serving_config_mutual_exclusion_and_reserve() -> None:
    # Config validation rejects recurrent_pages_per_slot <= 0.
    with pytest.raises(ValueError, match="recurrent_pages_per_slot"):
        api.TextOnlyLLMExportConfig(model_name="bad", recurrent_pages_per_slot=0)

    # Unified model: emits recurrent_pages_per_slot and omits num_state_slots.
    class _UnifiedStub:
        def __init__(self, pages: int = 5) -> None:
            self.export_config = api.TextOnlyLLMExportConfig(
                model_name="unified",
                num_blocks=64,
                max_num_seqs=8,
                recurrent_pages_per_slot=pages,
                hbm_reserve_bytes_per_device=4 * 1024**3,
                speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            )

        def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
            return [
                ("mamba_state_blocks", (8, 5)),
                ("mamba_ckpt_blocks", (8, 4, 5)),
                ("mamba_slot_read_offsets", (64,)),
            ]

        def mtp_draft(self, *args, mamba_state_blocks=None, **kwargs):
            del args, mamba_state_blocks, kwargs

    unified_stub = _UnifiedStub()
    rec_cfg = exporter._recurrent_serving_config(unified_stub)  # type: ignore[arg-type]
    assert rec_cfg == {"recurrent_pages_per_slot": 5}
    assert "num_state_slots" not in rec_cfg
    assert exporter._req_dist_len(unified_stub) == 6  # type: ignore[arg-type]
    draft_names = [n for n, _ in exporter._draft_user_inputs(unified_stub, 4)]  # type: ignore[arg-type]
    assert "mamba_state_blocks" in draft_names

    # Mutual exclusion: recurrent_pages_per_slot + legacy mamba_state_indices -> error.
    class _ConflictingStub:
        export_config = api.TextOnlyLLMExportConfig(
            model_name="conflict",
            num_blocks=64,
            max_num_seqs=8,
            recurrent_pages_per_slot=5,
        )

        def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
            return [("mamba_state_indices", (8,))]

    with pytest.raises(ValueError, match="cannot declare both"):
        exporter._recurrent_serving_config(_ConflictingStub())  # type: ignore[arg-type]

    # mamba_state_blocks without recurrent_pages_per_slot -> ValueError.
    class _MissingPagesStub:
        export_config = api.TextOnlyLLMExportConfig(
            model_name="missing",
            num_blocks=64,
            max_num_seqs=8,
            recurrent_pages_per_slot=None,
        )

        def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
            return [("mamba_state_blocks", (8, 5))]

    with pytest.raises(ValueError, match="recurrent_pages_per_slot"):
        exporter._recurrent_serving_config(_MissingPagesStub())  # type: ignore[arg-type]

    # Legacy model still emits num_state_slots and omits recurrent_pages_per_slot.
    class _LegacyStub:
        export_config = api.TextOnlyLLMExportConfig(
            model_name="legacy",
            num_blocks=64,
            max_num_seqs=8,
        )

        def extra_user_inputs(self) -> list[tuple[str, tuple[int, ...]]]:
            return [("mamba_state_indices", (8,))]

    legacy_cfg = exporter._recurrent_serving_config(_LegacyStub())  # type: ignore[arg-type]
    assert legacy_cfg == {"num_state_slots": 9}
    assert "recurrent_pages_per_slot" not in legacy_cfg


def test_qwen4_exp_unified_abstract_states_extra_inputs_and_metadata() -> None:
    model = _FakeQwen4ExpModel(with_mtp=True)
    cfg = api.TextOnlyLLMExportConfig(
        model_name="qwen4-exp-unified",
        hidden_size=8,
        vocab_size=16,
        num_layers=48,
        block_size=512,
        num_blocks=128,
        max_num_seqs=4,
        max_model_len=2048,
        token_buckets=(4, 8),
        req_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    adapter = qwen4_exp_adapter.Qwen4ExpExportableLLM(
        model,
        cfg,
        SimpleNamespace(),
        enable_megakernel=False,
        unified_hybrid_pool=True,
    )

    assert adapter.export_config.recurrent_pages_per_slot == 5
    states = adapter.abstract_states()
    assert len(states) == 2
    assert states[0].shape == (128, 32, KB, *ROW_SHAPE)
    assert states[0].dtype == "f8E4M3FN"
    assert states[1].shape == (128, 2)
    assert states[1].dtype == "i32"

    extras = adapter.extra_user_inputs()
    assert extras == [
        ("mamba_state_blocks", (4, 5)),
        ("mamba_ckpt_blocks", (4, 4, 5)),
        ("mamba_slot_read_offsets", (128,)),
    ]

    # Verify _build_attn_metadata expands read offsets by mb_per_page=8.
    positions = torch.arange(4, dtype=torch.int32)
    block_tables = torch.zeros(4 * 4, dtype=torch.int32)
    kv_lens = torch.tensor([10, 0, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32)
    req_dist = torch.tensor([0, 1, 1, 0, 1, 1], dtype=torch.int32)
    slot_blocks = torch.tensor(
        [[10, 20, 30, 40, 50], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        dtype=torch.int32,
    )
    ckpt_blocks = torch.zeros((4, 4, 5), dtype=torch.int32)
    ckpt_blocks[0, 0] = slot_blocks[0]
    read_offsets = torch.zeros(128, dtype=torch.int32)
    for p in slot_blocks[0].tolist():
        read_offsets[p] = 2

    md = adapter._build_attn_metadata(
        positions=positions,
        block_tables=block_tables,
        kv_lens=kv_lens,
        query_start_loc=qsl,
        req_dist=req_dist,
        mamba_state_blocks=slot_blocks,
        mamba_ckpt_blocks=ckpt_blocks,
        mamba_slot_read_offsets=read_offsets,
    )

    gdn0_md = md["model.layers.0.linear_attn"]
    assert gdn0_md.mamba_slot_read_offsets is not None
    assert gdn0_md.mamba_slot_read_offsets.shape == (128 * 8,)
    # GDN layer 0 -> page 0 (10), local_mb 0 -> physical mb 80 -> offset 2.
    assert int(gdn0_md.mamba_state_indices[0].item()) == 10 * 8 + 0
    assert int(gdn0_md.mamba_slot_read_offsets[10 * 8 + 0].item()) == 2
    # GDN layer 35 -> page 4 (50), local_mb 3 -> physical mb 403 -> offset 2.
    gdn35_md = md["model.layers.46.linear_attn"]
    assert int(gdn35_md.mamba_state_indices[0].item()) == 50 * 8 + 3
    assert int(gdn35_md.mamba_slot_read_offsets[50 * 8 + 3].item()) == 2
    # PLE -> page 4 (50), local_mb 7 -> physical mb 407 -> offset 2.
    ple_md = md["model.layers.1.ple"]
    assert int(ple_md.mamba_state_indices[0].item()) == 50 * 8 + 7
    assert int(ple_md.mamba_slot_read_offsets[50 * 8 + 7].item()) == 2
    # QSA ring 0 -> page 4 (50), kb_off 144 % 32 = 16 -> physical kb 50 * 32 + 16.
    ring0_md = md["model.layers.3.self_attn.raw_ring"]
    assert int(ring0_md.block_tables[0].item()) == 50 * 32 + 16


def test_cli_flags_parsed_and_not_ignored() -> None:
    parser = cli.build_arg_parser()
    args = cli.parse_args(
        [
            "--output-dir",
            "/tmp/out",
            "--rvllm-runtime-reserve-gib",
            "6.5",
            "--unified-hybrid-pool",
        ]
    )
    assert args.rvllm_runtime_reserve_gib == pytest.approx(6.5)
    assert args.unified_hybrid_pool is True
    ignored = cli.ignored_frontend_args(parser, args)
    assert "--rvllm-runtime-reserve-gib" not in ignored
    assert "--unified-hybrid-pool" not in ignored
