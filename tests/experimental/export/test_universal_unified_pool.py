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
"""Unit tests for UniversalVllmExportableLLM unified hybrid page pool."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.experimental.export import (
    api,
    cli,
    exporter,
    tpu_lowering,
    unified_pool,
    universal_adapter,
)

# ---------------------------------------------------------------------------
# Helpers: fake hybrid model (attention + recurrent layers)
# ---------------------------------------------------------------------------


class _FakeAttnLayer(nn.Module):
    """Minimal paged-KV attention layer writing a marker into active KV blocks."""

    def __init__(self, kv_spec: api.ShapeDtypeStruct) -> None:
        super().__init__()
        self.kv_spec = kv_spec
        self.kv_cache: Any = None
        self.last_metadata: Any = None

    def forward(self, x: torch.Tensor, attn_metadata: Any) -> torch.Tensor:
        self.last_metadata = attn_metadata
        # Simulate attention writing to block_tables[0] (first active KV block).
        kv = self.kv_cache
        bt = attn_metadata.block_tables
        if bt is not None and bt.numel() > 0:
            blk = int(bt[0].item())
            if blk > 0:
                kv[blk] = kv[blk] + 1
        return x


class _FakeRecurrentLayer(nn.Module):
    """Minimal GDN-like recurrent layer updating [conv_state, ssm_state] in place."""

    def __init__(
        self,
        conv_spec: api.ShapeDtypeStruct,
        ssm_spec: api.ShapeDtypeStruct,
        *,
        conv_delta: float = 1.0,
        ssm_delta: float = 2.0,
    ) -> None:
        super().__init__()
        self.conv_spec = conv_spec
        self.ssm_spec = ssm_spec
        self.conv_delta = conv_delta
        self.ssm_delta = ssm_delta
        self.kv_cache: Any = None
        self.last_metadata: Any = None

    def forward(self, x: torch.Tensor, attn_metadata: Any) -> torch.Tensor:
        self.last_metadata = attn_metadata
        conv_state, ssm_state = self.kv_cache
        state_indices = attn_metadata.mamba_state_indices
        read_offsets = attn_metadata.mamba_slot_read_offsets
        ckpt_indices = attn_metadata.mamba_ckpt_indices
        if ckpt_indices is not None and read_offsets is not None:
            # Verify window semantics: read from base + read_offsets[base],
            # write checkpoints w=0..W-1 as read_val + (w + 1) * delta.
            num_seqs, window = ckpt_indices.shape
            for s in range(num_seqs):
                base = int(state_indices[s].item())
                off = int(read_offsets[base].item())
                src = base + off
                src_conv = conv_state[src].clone()
                src_ssm = ssm_state[src].clone()
                for w in range(window):
                    dst = int(ckpt_indices[s, w].item())
                    conv_state[dst].copy_(src_conv + (w + 1) * self.conv_delta)
                    ssm_state[dst].copy_(src_ssm + (w + 1) * self.ssm_delta)
        else:
            for s in range(int(state_indices.shape[0])):
                slot = int(state_indices[s].item())
                conv_state[slot].add_(self.conv_delta)
                ssm_state[slot].add_(self.ssm_delta)
        return x


class _FakeHybridModel(nn.Module):
    """Tiny hybrid model with interleaved attention and recurrent layers."""

    def __init__(
        self,
        kv_specs: list[api.ShapeDtypeStruct],
        rec_specs: list[tuple[api.ShapeDtypeStruct, api.ShapeDtypeStruct]],
        hidden_size: int = 8,
        vocab_size: int = 16,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(
            hidden_size, vocab_size, bias=False, dtype=torch.bfloat16
        )
        self.attn_layers = nn.ModuleList([_FakeAttnLayer(s) for s in kv_specs])
        self.rec_layers = nn.ModuleList(
            [
                _FakeRecurrentLayer(
                    c, s, conv_delta=float(i + 1), ssm_delta=float(10 * (i + 1))
                )
                for i, (c, s) in enumerate(rec_specs)
            ]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        del positions, kv_caches
        h = self.embed_tokens(input_ids.to(torch.int64))
        for i, layer in enumerate(self.attn_layers):
            md = (
                attn_metadata[f"attn_{i}"]
                if isinstance(attn_metadata, dict)
                else attn_metadata
            )
            h = layer(h, md)
        for i, layer in enumerate(self.rec_layers):
            md = (
                attn_metadata[f"rec_{i}"]
                if isinstance(attn_metadata, dict)
                else attn_metadata
            )
            h = layer(h, md)
        return h


def _make_hybrid_adapter(
    cfg: api.TextOnlyLLMExportConfig,
    kv_specs: list[api.ShapeDtypeStruct],
    rec_specs: list[tuple[api.ShapeDtypeStruct, api.ShapeDtypeStruct]],
    *,
    unified_hybrid_pool: bool = True,
) -> tuple[universal_adapter.UniversalVllmExportableLLM, _FakeHybridModel]:
    """Constructs a UniversalVllmExportableLLM backed by _FakeHybridModel."""
    model = _FakeHybridModel(
        kv_specs, rec_specs, hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size
    )
    adapter = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    adapter._vllm_config = None
    adapter._export_config = cfg
    adapter._model = model
    adapter._mtp_draft = None
    adapter._draft_model = None
    adapter._kv_cache_groups = []
    adapter._unified_hybrid_pool = False
    adapter._unified_pool_layout = None

    named: list[tuple[str, Any]] = [
        *((f"attn_{i}", layer) for i, layer in enumerate(model.attn_layers)),
        *((f"rec_{i}", layer) for i, layer in enumerate(model.rec_layers)),
    ]

    def _named_attention_layers() -> list[tuple[str, Any]]:
        return named

    def _layer_state_specs(
        layers: Any = None,
    ) -> list[list[api.ShapeDtypeStruct]]:
        target = [m for _, m in named] if layers is None else list(layers)
        cur = adapter._export_config
        out: list[list[api.ShapeDtypeStruct]] = []
        for layer in target:
            if isinstance(layer, _FakeAttnLayer):
                out.append(
                    [
                        api.ShapeDtypeStruct(
                            (cur.num_blocks, *layer.kv_spec.shape[1:]),
                            layer.kv_spec.dtype,
                        )
                    ]
                )
            else:
                out.append(
                    [
                        api.ShapeDtypeStruct(
                            (cur.num_state_slots, *layer.conv_spec.shape[1:]),
                            layer.conv_spec.dtype,
                        ),
                        api.ShapeDtypeStruct(
                            (cur.num_state_slots, *layer.ssm_spec.shape[1:]),
                            layer.ssm_spec.dtype,
                        ),
                    ]
                )
        return out

    adapter._named_attention_layers = _named_attention_layers  # type: ignore[method-assign]
    adapter._layer_state_specs = _layer_state_specs  # type: ignore[method-assign]

    if unified_hybrid_pool:
        with mock.patch.object(
            universal_adapter,
            "_is_recurrent_layer",
            side_effect=lambda m: isinstance(m, _FakeRecurrentLayer),
        ):
            layout = adapter._build_unified_pool_layout()
        adapter._unified_hybrid_pool = True
        adapter._unified_pool_layout = layout
        adapter._export_config = dataclasses.replace(
            cfg, recurrent_pages_per_slot=layout.pages_per_slot
        )
    return adapter, model


# ---------------------------------------------------------------------------
# 1. Config & Layout tests
# ---------------------------------------------------------------------------


def test_export_config_validation() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="hybrid",
        recurrent_pages_per_slot=2,
        hbm_reserve_bytes_per_device=4 * 1024**3,
    )
    assert cfg.recurrent_pages_per_slot == 2
    assert cfg.hbm_reserve_bytes_per_device == 4 * 1024**3

    with pytest.raises(ValueError, match="recurrent_pages_per_slot"):
        api.TextOnlyLLMExportConfig(model_name="hybrid", recurrent_pages_per_slot=0)
    with pytest.raises(ValueError, match="recurrent_pages_per_slot"):
        api.TextOnlyLLMExportConfig(model_name="hybrid", recurrent_pages_per_slot=-1)
    with pytest.raises(ValueError, match="hbm_reserve_bytes_per_device"):
        api.TextOnlyLLMExportConfig(
            model_name="hybrid", hbm_reserve_bytes_per_device=-1
        )


def test_exporter_recurrent_serving_config_mutual_exclusion() -> None:
    # Unified mode emits recurrent_pages_per_slot and NOT num_state_slots.
    unified_model = types.SimpleNamespace(
        export_config=api.TextOnlyLLMExportConfig(
            model_name="hybrid", recurrent_pages_per_slot=3
        ),
        extra_user_inputs=lambda: [("mamba_state_blocks", (4, 3))],
    )
    assert exporter._recurrent_serving_config(unified_model) == {  # type: ignore[arg-type]
        "recurrent_pages_per_slot": 3
    }

    # Declaring both recurrent_pages_per_slot and legacy mamba_state_indices fails.
    conflicting = types.SimpleNamespace(
        export_config=api.TextOnlyLLMExportConfig(
            model_name="hybrid", recurrent_pages_per_slot=2
        ),
        extra_user_inputs=lambda: [("mamba_state_indices", (4,))],
    )
    with pytest.raises(ValueError, match="cannot declare both"):
        exporter._recurrent_serving_config(conflicting)  # type: ignore[arg-type]

    # Declaring mamba_state_blocks without recurrent_pages_per_slot fails.
    missing_pages = types.SimpleNamespace(
        export_config=api.TextOnlyLLMExportConfig(model_name="hybrid"),
        extra_user_inputs=lambda: [("mamba_state_blocks", (4, 2))],
    )
    with pytest.raises(ValueError, match="requires export_config.recurrent_pages"):
        exporter._recurrent_serving_config(missing_pages)  # type: ignore[arg-type]

    # Declaring recurrent_pages_per_slot without mamba_state_blocks fails.
    no_blocks = types.SimpleNamespace(
        export_config=api.TextOnlyLLMExportConfig(
            model_name="hybrid", recurrent_pages_per_slot=2
        ),
        extra_user_inputs=lambda: [],
    )
    with pytest.raises(ValueError, match="requires a mamba_state_blocks"):
        exporter._recurrent_serving_config(no_blocks)  # type: ignore[arg-type]


def test_layout_pages_per_slot_math_and_alignment() -> None:
    # 2 KV layers: 64 bytes (bf16 [4, 8]) + 32 bytes (f8E4M3FN [4, 8]) = 96 B/page.
    kv_specs = [
        api.ShapeDtypeStruct((16, 4, 8), "bf16"),
        api.ShapeDtypeStruct((16, 4, 8), "f8E4M3FN"),
    ]
    # 2 recurrent layers:
    # layer 0: conv f32 [3, 4] = 48 B, ssm bf16 [2, 8] = 32 B -> 80 B
    # layer 1: conv f32 [3, 4] = 48 B, ssm f32 [2, 4] = 32 B -> 80 B
    # Total = 160 B -> ceil(160 / 96) = 2 pages/slot.
    rec_specs = [
        [
            api.ShapeDtypeStruct((5, 3, 4), "f32"),
            api.ShapeDtypeStruct((5, 2, 8), "bf16"),
        ],
        [
            api.ShapeDtypeStruct((5, 3, 4), "f32"),
            api.ShapeDtypeStruct((5, 2, 4), "f32"),
        ],
    ]
    layout = unified_pool.UnifiedHybridPoolLayout.from_specs(kv_specs, rec_specs)
    assert layout.kv_layer_block_bytes == (64, 32)
    assert layout.kv_block_bytes == 96
    assert layout.rec_slot_bytes == 160
    assert layout.pages_per_slot == 2
    assert layout.slot_capacity_bytes == 192

    # Tiny recurrent state fits in 1 page (minimum 1).
    tiny_layout = unified_pool.UnifiedHybridPoolLayout.from_specs(
        kv_specs,
        [[api.ShapeDtypeStruct((5, 1, 2), "bf16")]],
    )
    assert tiny_layout.pages_per_slot == 1

    # Invalid empty KV or recurrent lists raise.
    with pytest.raises(ValueError, match="at least one paged KV"):
        unified_pool.UnifiedHybridPoolLayout.from_specs([], rec_specs)
    with pytest.raises(ValueError, match="at least one recurrent"):
        unified_pool.UnifiedHybridPoolLayout.from_specs(kv_specs, [])


# ---------------------------------------------------------------------------
# 2. Byte-exact pack -> scatter -> gather roundtrip across mixed dtypes
# ---------------------------------------------------------------------------


def test_mixed_dtype_multi_kv_layer_pack_scatter_gather_roundtrip() -> None:
    num_blocks = 12
    num_slots = 3
    kv_specs = [
        api.ShapeDtypeStruct((num_blocks, 4, 8), "f8E4M3FN"),  # 32 B/block
        api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16"),  # 64 B/block
    ]
    # 96 B/page total; 2 recurrent layers totaling 160 B -> P = 2 pages/slot.
    rec_specs = [
        [
            api.ShapeDtypeStruct((num_slots, 3, 4), "f32"),  # 48 B
            api.ShapeDtypeStruct((num_slots, 2, 8), "bf16"),  # 32 B
        ],
        [
            api.ShapeDtypeStruct((num_slots, 3, 4), "bf16"),  # 24 B
            api.ShapeDtypeStruct((num_slots, 4, 4), "f32"),  # 64 B
        ],
    ]
    layout = unified_pool.UnifiedHybridPoolLayout.from_specs(kv_specs, rec_specs)
    assert layout.pages_per_slot == 2

    gen = torch.Generator().manual_seed(42)
    kv0 = torch.randint(0, 120, (num_blocks, 4, 8), dtype=torch.uint8, generator=gen)
    kv0 = kv0.view(torch.float8_e4m3fn)
    kv1 = torch.randn((num_blocks, 4, 8), dtype=torch.bfloat16, generator=gen)
    orig_kv0_bytes = kv0.view(torch.uint8).clone()
    orig_kv1_bytes = kv1.view(torch.uint8).clone()

    # Construct distinct recurrent tensors per layer & slot.
    rec_in = [
        [
            torch.randn((num_slots, 3, 4), dtype=torch.float32, generator=gen),
            torch.randn((num_slots, 2, 8), dtype=torch.bfloat16, generator=gen),
        ],
        [
            torch.randn((num_slots, 3, 4), dtype=torch.bfloat16, generator=gen),
            torch.randn((num_slots, 4, 4), dtype=torch.float32, generator=gen),
        ],
    ]
    # Slot 0 -> blocks [2, 5], slot 1 -> blocks [7, 9], slot 2 -> null [0, 0].
    slot_blocks = torch.tensor([[2, 5], [7, 9], [0, 0]], dtype=torch.int32)

    updated_kvs = layout.scatter_recurrent_states([kv0, kv1], slot_blocks, rec_in)
    assert updated_kvs[0].dtype == torch.float8_e4m3fn
    assert updated_kvs[1].dtype == torch.bfloat16

    # Verify non-recurrent blocks AND null block 0 are bitwise untouched!
    untouched = [0, 1, 3, 4, 6, 8, 10, 11]
    assert torch.equal(
        updated_kvs[0][untouched].view(torch.uint8), orig_kv0_bytes[untouched]
    )
    assert torch.equal(
        updated_kvs[1][untouched].view(torch.uint8), orig_kv1_bytes[untouched]
    )

    # Gather back and verify bitwise identity on active slots 0 and 1!
    rec_out = layout.gather_recurrent_states(updated_kvs, slot_blocks)
    for layer_idx in range(2):
        for tensor_idx in range(2):
            expected = rec_in[layer_idx][tensor_idx][:2]
            actual = rec_out[layer_idx][tensor_idx][:2]
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert torch.equal(
                actual.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            )


# ---------------------------------------------------------------------------
# 3. HBM budget auto-sizing with rvllm_runtime_reserve_bytes & CLI flags
# ---------------------------------------------------------------------------


def test_fit_num_blocks_to_hbm_budget_subtracts_runtime_reserve() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="hybrid",
        num_layers=2,
        num_kv_heads=4,
        head_dim=128,
        block_size=128,
        num_blocks=64,
        recurrent_pages_per_slot=2,
    )
    block_bytes = 1024 * 1024  # 1 MiB per block
    reserve = 4 * 1024**3  # 4 GiB

    def _fake_budget(available: int):
        return types.SimpleNamespace(
            available=available,
            total_used=1024**3,
            cap=available + 1024**3,
            total_limit=available + 2 * 1024**3,
        )

    with mock.patch(
        "vllm_torchtpu.utils.compute_hbm_budget",
        return_value=_fake_budget(reserve + 25 * block_bytes + 512),
    ):
        fitted, updated = universal_adapter.fit_num_blocks_to_hbm_budget(
            cfg,
            state_bytes_fn=lambda n: n * block_bytes,
            gpu_memory_utilization=0.9,
            devices=[torch.device("cpu")],
            rvllm_runtime_reserve_bytes=reserve,
        )
    assert fitted == 25
    assert updated.num_blocks == 25
    assert updated.hbm_reserve_bytes_per_device == reserve

    with pytest.raises(ValueError, match="rvllm_runtime_reserve_bytes must be >= 0"):
        universal_adapter.fit_num_blocks_to_hbm_budget(
            cfg,
            state_bytes_fn=lambda n: n * block_bytes,
            gpu_memory_utilization=0.9,
            kv_cache_memory_bytes=10 * block_bytes,
            rvllm_runtime_reserve_bytes=-1,
        )

    with (
        mock.patch(
            "vllm_torchtpu.utils.compute_hbm_budget",
            return_value=_fake_budget(reserve),
        ),
        pytest.raises(ValueError, match="runtime reserve"),
    ):
        universal_adapter.fit_num_blocks_to_hbm_budget(
            cfg,
            state_bytes_fn=lambda n: n * block_bytes,
            gpu_memory_utilization=0.9,
            devices=[torch.device("cpu")],
            rvllm_runtime_reserve_bytes=reserve,
        )


def test_cli_parses_unified_pool_and_reserve_flags() -> None:
    args = cli.parse_args(
        [
            "--model",
            "dummy/model",
            "--output-dir",
            "/tmp/out",
            "--unified-hybrid-pool",
            "--runtime-reserve-gib",
            "6.5",
        ]
    )
    assert args.unified_hybrid_pool is True
    assert args.runtime_reserve_gib == pytest.approx(6.5)

    defaults = cli.parse_args(["--model", "dummy/model", "--output-dir", "/tmp/out"])
    assert defaults.unified_hybrid_pool is False
    assert defaults.runtime_reserve_gib == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 4. End-to-end mocked UniversalVllmExportableLLM forward (W=1 and W>1)
# ---------------------------------------------------------------------------


def test_universal_adapter_unified_pool_forward_step_w1() -> None:
    num_blocks = 12
    max_num_seqs = 3
    cfg = api.TextOnlyLLMExportConfig(
        model_name="hybrid_w1",
        vocab_size=16,
        hidden_size=8,
        num_layers=4,
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_model_len=64,
        block_size=4,
        token_buckets=(4,),
        req_buckets=(4,),
    )
    kv_specs = [
        api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16"),  # 64 B/block
        api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16"),  # 64 B/block
    ]
    rec_specs = [
        (
            api.ShapeDtypeStruct((cfg.num_state_slots, 3, 4), "f32"),  # 48 B
            api.ShapeDtypeStruct((cfg.num_state_slots, 4, 4), "bf16"),  # 32 B
        ),
        (
            api.ShapeDtypeStruct((cfg.num_state_slots, 3, 4), "f32"),  # 48 B
            api.ShapeDtypeStruct((cfg.num_state_slots, 4, 4), "bf16"),  # 32 B
        ),
    ]
    adapter, model = _make_hybrid_adapter(cfg, kv_specs, rec_specs)

    assert adapter.export_config.recurrent_pages_per_slot == 2
    with mock.patch.object(
        universal_adapter,
        "_is_recurrent_layer",
        side_effect=lambda m: isinstance(m, _FakeRecurrentLayer),
    ):
        # Only the 2 attention KV tensors are exported, no separate conv/ssm states!
        states = adapter.abstract_states()
        assert len(states) == 2
        assert all(s.shape == (num_blocks, 4, 8) for s in states)
        assert adapter.extra_user_inputs() == [
            ("mamba_state_blocks", (max_num_seqs, 2))
        ]

        # Seed KV pool: block 0 = sentinel -7, block 1 = KV sentinel 3,
        # [4, 5] = seq 0 recurrent, [6, 7] = seq 1 recurrent, [0, 0] = padded seq 2.
        kv0 = torch.zeros((num_blocks, 4, 8), dtype=torch.bfloat16)
        kv1 = torch.zeros((num_blocks, 4, 8), dtype=torch.bfloat16)
        kv0[0].fill_(-7.0)
        kv1[0].fill_(-7.0)
        kv0[1].fill_(3.0)
        kv1[1].fill_(5.0)
        kv0[2].fill_(9.0)
        kv1[2].fill_(11.0)

        mamba_state_blocks = torch.tensor([[4, 5], [6, 7], [0, 0]], dtype=torch.int32)
        block_tables = torch.zeros((cfg.max_num_pages,), dtype=torch.int32)
        block_tables[0] = 1  # attention writes to block 1

        weights = dict(model.named_parameters())
        updated_kvs, hidden = adapter.forward(
            weights,
            [kv0, kv1],
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            kv_lens=torch.tensor([1, 1, 0], dtype=torch.int32),
            block_tables=block_tables,
            query_start_loc=torch.tensor([0, 1, 2, 2], dtype=torch.int32),
            req_dist=torch.tensor([2, 2, 2], dtype=torch.int32),
            mamba_state_blocks=mamba_state_blocks,
        )

        assert len(updated_kvs) == 2
        assert hidden.shape == (4, 8)
        # Block 0 (null) and untouched KV block 2 must remain exact!
        assert torch.all(updated_kvs[0][0] == -7.0)
        assert torch.all(updated_kvs[1][0] == -7.0)
        assert torch.all(updated_kvs[0][2] == 9.0)
        assert torch.all(updated_kvs[1][2] == 11.0)
        # Attention's update to block 1 must be preserved after recurrent scatter!
        assert torch.all(updated_kvs[0][1] == 4.0)
        assert torch.all(updated_kvs[1][1] == 6.0)

        # Unpack recurrent states from updated_kvs and check exact deltas.
        assert adapter._unified_pool_layout is not None
        rec_after = adapter._unified_pool_layout.gather_recurrent_states(
            updated_kvs, mamba_state_blocks
        )
        # Layer 0 deltas: conv +1, ssm +10; Layer 1 deltas: conv +2, ssm +20.
        assert torch.all(rec_after[0][0][:2] == 1.0)
        assert torch.all(rec_after[0][1][:2] == 10.0)
        assert torch.all(rec_after[1][0][:2] == 2.0)
        assert torch.all(rec_after[1][1][:2] == 20.0)


def test_universal_adapter_unified_pool_forward_mtp_checkpoints() -> None:
    """Verifies MTP checkpoints (W=3) with mamba_ckpt_blocks & read_offsets."""
    num_blocks = 20
    max_num_seqs = 2
    cfg = api.TextOnlyLLMExportConfig(
        model_name="hybrid_mtp",
        vocab_size=16,
        hidden_size=8,
        num_layers=2,
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_model_len=64,
        block_size=4,
        token_buckets=(4,),
        req_buckets=(4,),
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )
    assert cfg.recurrent_window == 3
    kv_specs = [api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16")]  # 64 B/block
    rec_specs = [
        (
            api.ShapeDtypeStruct((cfg.num_state_slots, 2, 4), "f32"),  # 32 B
            api.ShapeDtypeStruct((cfg.num_state_slots, 2, 8), "bf16"),  # 32 B
        ),
    ]
    adapter, model = _make_hybrid_adapter(cfg, kv_specs, rec_specs)
    assert adapter.export_config.recurrent_pages_per_slot == 1

    with mock.patch.object(
        universal_adapter,
        "_is_recurrent_layer",
        side_effect=lambda m: isinstance(m, _FakeRecurrentLayer),
    ):
        assert adapter.extra_user_inputs() == [
            ("mamba_state_blocks", (max_num_seqs, 1)),
            ("mamba_slot_read_offsets", (num_blocks,)),
            ("mamba_ckpt_blocks", (max_num_seqs, 3, 1)),
        ]

        # Pre-populate checkpoint 1 of seq 0 (block 4) with conv=100, ssm=200.
        layout = adapter._unified_pool_layout
        assert layout is not None
        kv = torch.zeros((num_blocks, 4, 8), dtype=torch.bfloat16)
        kv[0].fill_(-3.0)
        seed_conv = torch.full((1, 2, 4), 100.0, dtype=torch.float32)
        seed_ssm = torch.full((1, 2, 8), 200.0, dtype=torch.bfloat16)
        kv = layout.scatter_recurrent_states(
            [kv], torch.tensor([[4]], dtype=torch.int32), [[seed_conv, seed_ssm]]
        )[0]

        # Seq 0 has checkpoints at blocks [3, 4, 5], read_offset=1 (reads block 4).
        # Seq 1 is padded at [0, 0, 0], read_offset=0.
        mamba_state_blocks = torch.tensor([[3], [0]], dtype=torch.int32)
        mamba_ckpt_blocks = torch.tensor(
            [[[3], [4], [5]], [[0], [0], [0]]], dtype=torch.int32
        )
        mamba_slot_read_offsets = torch.zeros((num_blocks,), dtype=torch.int32)
        mamba_slot_read_offsets[3] = 1  # indexed by primary block 3!

        weights = dict(model.named_parameters())
        updated_kvs, _ = adapter.forward(
            weights,
            [kv],
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            kv_lens=torch.tensor([3, 0], dtype=torch.int32),
            block_tables=torch.zeros((cfg.max_num_pages,), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int32),
            req_dist=torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.int32),
            mamba_state_blocks=mamba_state_blocks,
            mamba_ckpt_blocks=mamba_ckpt_blocks,
            mamba_slot_read_offsets=mamba_slot_read_offsets,
        )

        # Null block 0 untouched.
        assert torch.all(updated_kvs[0][0] == -3.0)
        # Checkpoints [3, 4, 5] hold (100 + w + 1, 200 + 10*(w + 1)) for w=0..2.
        ckpts = layout.gather_recurrent_states(
            updated_kvs, torch.tensor([[3], [4], [5]], dtype=torch.int32)
        )[0]
        for w in range(3):
            assert torch.all(ckpts[0][w] == 100.0 + (w + 1) * 1.0)
            assert torch.all(ckpts[1][w] == 200.0 + (w + 1) * 10.0)


# ---------------------------------------------------------------------------
# 5. End-to-end metadata.json contract verification
# ---------------------------------------------------------------------------


def _mock_lower_torch_callable_to_mlir(
    fn: Any,
    arg_specs: Any,
    *,
    donate_argnums: Any = (),
    module_name: str | None = None,
) -> str:
    """Executes `fn` on zero CPU tensors and emits matching StableHLO MLIR."""
    from vllm_torchtpu.experimental.export import validator

    del module_name
    donated_set = {int(i) for i in donate_argnums}
    cpu_args = [
        torch.zeros(
            [int(d) for d in s.shape],
            dtype=tpu_lowering.torch_dtype(s.dtype),
            device="cpu",
        )
        for s in arg_specs
    ]
    with torch.no_grad():
        raw_out = fn(*[t.clone() for t in cpu_args])
    out_tensors = (
        [raw_out]
        if isinstance(raw_out, torch.Tensor)
        else [t for t in raw_out if isinstance(t, torch.Tensor)]
    )

    def _fmt(shape: Any, dt: Any) -> str:
        c = validator.canonical_dtype(tpu_lowering.dtype_name(dt))
        dims = "x".join(str(int(d)) for d in shape)
        return f"tensor<{dims}x{c}>" if dims else f"tensor<{c}>"

    arg_strs = [
        f"%arg{i}: {_fmt(s.shape, s.dtype)}"
        + (" {jax.buffer_donor = true}" if i in donated_set else "")
        for i, s in enumerate(arg_specs)
    ]
    out_strs = [_fmt(tuple(int(d) for d in t.shape), t.dtype) for t in out_tensors]
    ret_sig = f"({', '.join(out_strs)})" if len(out_strs) != 1 else out_strs[0]
    body_lines = [
        f'    %r{i} = "stablehlo.optimization_barrier"(%arg{i}) : ({t}) -> {t}'
        for i, t in enumerate(_fmt(s.shape, s.dtype) for s in arg_specs)
    ]
    ret_vals = []
    for i, t_str in enumerate(out_strs):
        body_lines.append(f"    %c{i} = stablehlo.constant dense<0> : {t_str}")
        ret_vals.append(f"%c{i}")
    ret_stmt = (
        f"    return {', '.join(ret_vals)} : {', '.join(out_strs)}"
        if out_strs
        else "    return"
    )
    return "\n".join(
        [
            "module {",
            f"  func.func public @main({', '.join(arg_strs)}) -> {ret_sig} {{",
            *body_lines,
            ret_stmt,
            "  }",
            "}",
            "",
        ]
    )


def test_exporter_metadata_contract_for_unified_hybrid_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-8")
    num_blocks = 16
    max_num_seqs = 4
    reserve = 2 * 1024**3
    cfg = api.TextOnlyLLMExportConfig(
        model_name="hybrid_meta",
        vocab_size=16,
        hidden_size=8,
        num_layers=4,
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_model_len=32,
        block_size=4,
        token_buckets=(4,),
        req_buckets=(4,),
        emit_byte_tokenizer=True,
        hbm_reserve_bytes_per_device=reserve,
    )
    kv_specs = [
        api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16"),
        api.ShapeDtypeStruct((num_blocks, 4, 8), "bf16"),
    ]
    rec_specs = [
        (
            api.ShapeDtypeStruct((cfg.num_state_slots, 3, 4), "f32"),
            api.ShapeDtypeStruct((cfg.num_state_slots, 4, 4), "bf16"),
        ),
        (
            api.ShapeDtypeStruct((cfg.num_state_slots, 3, 4), "f32"),
            api.ShapeDtypeStruct((cfg.num_state_slots, 4, 4), "bf16"),
        ),
    ]
    adapter, _ = _make_hybrid_adapter(cfg, kv_specs, rec_specs)

    out_dir = tmp_path / "artifact"
    with (
        mock.patch.object(
            universal_adapter,
            "_is_recurrent_layer",
            side_effect=lambda m: isinstance(m, _FakeRecurrentLayer),
        ),
        mock.patch(
            "vllm.distributed.tensor_model_parallel_all_gather",
            side_effect=lambda t, dim=-1: t,
        ),
        mock.patch.object(
            tpu_lowering,
            "lower_torch_callable_to_mlir",
            side_effect=_mock_lower_torch_callable_to_mlir,
        ),
    ):
        exporter.export(adapter, str(out_dir))

    meta = json.loads((out_dir / "metadata.json").read_text())
    sc = meta["serving_config"]
    assert sc["recurrent_pages_per_slot"] == 2
    assert "num_state_slots" not in sc
    assert sc["hbm_reserve_bytes_per_device"] == reserve

    fwd = meta["functions"]["forward"]["4"]
    state_ins = [e for e in fwd["inputs"] if e["argument_type"] == "state"]
    assert [e["name"] for e in state_ins] == ["kv_cache_layer_0", "kv_cache_layer_1"]
    assert all(e["shape"] == [num_blocks, 4, 8] for e in state_ins)
    user_ins = {e["name"]: e for e in fwd["inputs"] if e["argument_type"] == "user_io"}
    assert "mamba_state_blocks" in user_ins
    assert user_ins["mamba_state_blocks"]["shape"] == [max_num_seqs, 2]
    assert "mamba_state_indices" not in user_ins


def test_fit_num_blocks_explicit_kv_memory_skips_default_reserve() -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="fake-hybrid",
        target_tpu="tpu7x",
        vocab_size=32,
        hidden_size=8,
        num_layers=2,
        num_blocks=16,
        max_num_seqs=4,
        max_model_len=32,
        block_size=4,
        token_buckets=(4,),
        req_buckets=(4,),
    )
    block_bytes = 64 * 1024 * 1024  # 64 MiB per block
    # 2 GiB explicit budget < 4 GiB default reserve; must NOT subtract reserve.
    fitted, updated = universal_adapter.fit_num_blocks_to_hbm_budget(
        cfg,
        state_bytes_fn=lambda n: n * block_bytes,
        gpu_memory_utilization=0.9,
        kv_cache_memory_bytes=2 * 1024**3,
    )
    assert fitted == 32
    assert updated.num_blocks == 32
    assert updated.hbm_reserve_bytes_per_device == 0


@pytest.mark.parametrize(
    "has_recurrent,flag,explicit_pages,expect_error",
    [
        (True, True, None, None),
        (True, True, 99, "layout.pages_per_slot"),
        (False, False, 2, "no recurrent layers"),
    ],
)
def test_init_unified_hybrid_pool_branch(
    has_recurrent: bool,
    flag: bool,
    explicit_pages: int | None,
    expect_error: str | None,
) -> None:
    cfg = api.TextOnlyLLMExportConfig(
        model_name="fake",
        target_tpu="tpu7x",
        vocab_size=32,
        hidden_size=8,
        num_layers=2,
        num_blocks=8,
        max_num_seqs=2,
        max_model_len=16,
        block_size=4,
        token_buckets=(4,),
        req_buckets=(2,),
        recurrent_pages_per_slot=explicit_pages,
    )
    adapter = object.__new__(universal_adapter.UniversalVllmExportableLLM)
    adapter._export_config = cfg
    adapter._unified_hybrid_pool = False
    adapter._unified_pool_layout = None
    fake_layout = unified_pool.UnifiedHybridPoolLayout.from_specs(
        kv_specs=[api.ShapeDtypeStruct((8, 4, 8), "bf16")],
        recurrent_layer_specs=[[api.ShapeDtypeStruct((3, 3, 4), "f32")]],
    )
    with (
        mock.patch.object(adapter, "_has_recurrent_layers", return_value=has_recurrent),
        mock.patch.object(
            adapter, "_build_unified_pool_layout", return_value=fake_layout
        ),
    ):
        if expect_error is not None:
            with pytest.raises(ValueError, match=expect_error):
                adapter._init_unified_hybrid_pool(flag)
        else:
            adapter._init_unified_hybrid_pool(flag)
            assert adapter._unified_hybrid_pool is True
            assert adapter._unified_pool_layout is fake_layout
            assert adapter._export_config.recurrent_pages_per_slot == (
                fake_layout.pages_per_slot
            )
