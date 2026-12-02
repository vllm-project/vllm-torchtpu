# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PCP-aware DeepSeek-V4.1 DSpark prefill handoff."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm_torchtpu.layers.core.pcp_sequence_layout import (
    PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import dspark as v2_dspark
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import pcp
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

pytestmark = pytest.mark.cpu_test


@dataclass
class _FakeAttnMetadata:
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    block_tables: torch.Tensor
    request_distribution: torch.Tensor
    input_positions: torch.Tensor | None = None


class _FakeDraftAttn(nn.Module):
    """Minimal token-wise SWA draft attention for context-KV tests."""

    def __init__(
        self,
        hidden_size: int,
        kv_dim: int,
        *,
        window_size: int,
        num_blocks: int,
        page_size: int,
        prefix: str,
        seed: int,
    ) -> None:
        super().__init__()
        self._fused_preprocess = False
        self.window_size = window_size
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(hidden_size, kv_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(
                torch.randn(kv_dim, hidden_size, generator=gen, dtype=torch.bfloat16)
                * 0.1
            )
        self.proj = self.proj.to(torch.bfloat16)
        self.swa_cache_layer = SimpleNamespace(
            prefix=prefix,
            kv_cache=torch.full(
                (num_blocks, page_size, kv_dim), -9.0, dtype=torch.bfloat16
            ),
        )

    def _fused_wqa_wkv_gemm(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def _split_qkv_and_norm(
        self, qr_kv: torch.Tensor
    ) -> tuple[None, None, torch.Tensor]:
        rms = torch.rsqrt(qr_kv.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return None, None, (qr_kv.float() * rms).to(qr_kv.dtype)

    def _rotate(self, kv: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # Position-dependent deterministic rotation so wrong positions fail parity.
        angle = positions.to(torch.float32).unsqueeze(-1) * 0.03125
        cos = torch.cos(angle)
        sin = torch.sin(angle)
        half = kv.shape[-1] // 2
        x0 = kv[:, :half].float()
        x1 = kv[:, half:].float()
        return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).to(
            kv.dtype
        )


class _FakeDraftLayer(nn.Module):
    def __init__(self, attn: _FakeDraftAttn) -> None:
        super().__init__()
        self.attn = attn


def _make_fake_dspark_model(
    *,
    pcp_size: int,
    hidden_size: int = 16,
    kv_dim: int = 8,
    num_layers: int = 3,
    window_size: int = 12,
    num_blocks: int = 16,
    page_size: int = 4,
) -> v2_dspark.DSparkDeepseekV41Model:
    model = v2_dspark.DSparkDeepseekV41Model.__new__(v2_dspark.DSparkDeepseekV41Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size)
    model._pcp_size = pcp_size
    gen = torch.Generator().manual_seed(101)
    main_proj = nn.Linear(hidden_size * 3, hidden_size, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        main_proj.weight.copy_(
            torch.randn(
                hidden_size, hidden_size * 3, generator=gen, dtype=torch.bfloat16
            )
            * 0.1
        )
    model.main_proj = main_proj
    model.main_norm = lambda x: (
        x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ).to(x.dtype)
    model.layers = nn.ModuleList(
        [
            _FakeDraftLayer(
                _FakeDraftAttn(
                    hidden_size,
                    kv_dim,
                    window_size=window_size,
                    num_blocks=num_blocks,
                    page_size=page_size,
                    prefix=f"model.layers.{40 + i}.attn.swa_cache",
                    seed=200 + i,
                )
            )
            for i in range(num_layers)
        ]
    )
    return model


def _pack_contiguous_pcp_slices(
    global_tensor: torch.Tensor,
    total_tokens: int,
    pcp_size: int,
    local_bucket: int,
) -> list[torch.Tensor]:
    interleave = max(1, (total_tokens + pcp_size - 1) // pcp_size)
    slices: list[torch.Tensor] = []
    for rank in range(pcp_size):
        start = min(rank * interleave, total_tokens)
        end = min(start + interleave, total_tokens)
        pad = local_bucket - (end - start)
        assert pad >= 0
        chunk = global_tensor[start:end]
        if pad > 0:
            zeros = torch.zeros(
                (pad, *global_tensor.shape[1:]),
                dtype=global_tensor.dtype,
                device=global_tensor.device,
            )
            chunk = torch.cat((chunk, zeros), dim=0)
        slices.append(chunk)
    return slices


@pytest.mark.parametrize(
    ("pcp_size", "req_lens", "start_positions", "local_bucket", "window_size"),
    [
        # Multi-request uneven prefill across PCP=4.
        (4, [5, 2, 7], [0, 0, 0], 4, 16),
        # Short prompt with total_tokens < pcp_size (ranks 3..7 hold only padding).
        (8, [3], [0], 4, 16),
        # Sliding-window truncation: prompt longer than window_size=8.
        (4, [15], [0], 4, 8),
        # Chunked prefill second chunk: start_positions > 0, mixed window cutoff.
        (8, [10, 6], [6, 10], 4, 8),
    ],
)
def test_pcp_dspark_context_kv_matches_cp1_bit_for_bit(
    monkeypatch,
    pcp_size: int,
    req_lens: list[int],
    start_positions: list[int],
    local_bucket: int,
    window_size: int,
):
    """Every PCP rank writes bit-for-bit identical draft SWA caches vs CP=1."""
    hidden_size = 16
    kv_dim = 8
    page_size = 4
    num_blocks = 32
    max_reqs = 4
    blocks_per_req = 8

    total_tokens = sum(req_lens)
    gen = torch.Generator().manual_seed(777)
    aux_global = torch.randn(
        total_tokens, hidden_size * 3, generator=gen, dtype=torch.bfloat16
    )
    pos_parts = [
        torch.arange(s, s + length, dtype=torch.int32)
        for s, length in zip(start_positions, req_lens, strict=True)
    ]
    positions_global = torch.cat(pos_parts, dim=0)

    qsl = [0]
    for length in req_lens:
        qsl.append(qsl[-1] + length)
    while len(qsl) < max_reqs + 1:
        qsl.append(qsl[-1])
    seq_lens = [s + length for s, length in zip(start_positions, req_lens, strict=True)]
    while len(seq_lens) < max_reqs:
        seq_lens.append(0)
    block_tables = torch.zeros((max_reqs, blocks_per_req), dtype=torch.int32)
    next_blk = 1
    for r in range(len(req_lens)):
        for c in range(blocks_per_req):
            block_tables[r, c] = next_blk
            next_blk += 1
            if next_blk >= num_blocks:
                next_blk = 1

    meta = _FakeAttnMetadata(
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        block_tables=block_tables.reshape(-1),
        request_distribution=torch.tensor([0, 0, len(req_lens)], dtype=torch.int32),
    )
    md_tuple = (meta, meta, meta)

    # CP=1 reference.
    ref_model = _make_fake_dspark_model(
        pcp_size=1,
        hidden_size=hidden_size,
        kv_dim=kv_dim,
        window_size=window_size,
        num_blocks=num_blocks,
        page_size=page_size,
    )
    ref_model.precompute_and_store_context_kv(aux_global, positions_global, md_tuple)

    # PCP=pcp_size simulation across all P ranks.
    aux_slices = _pack_contiguous_pcp_slices(
        aux_global, total_tokens, pcp_size, local_bucket
    )
    pos_slices = _pack_contiguous_pcp_slices(
        positions_global, total_tokens, pcp_size, local_bucket
    )
    pcp_models = [
        _make_fake_dspark_model(
            pcp_size=pcp_size,
            hidden_size=hidden_size,
            kv_dim=kv_dim,
            window_size=window_size,
            num_blocks=num_blocks,
            page_size=page_size,
        )
        for _ in range(pcp_size)
    ]

    # Precompute each rank's local rotated KVs so our mocked collective returns
    # the exact stacked outputs of all P ranks.
    per_rank_packed_kv = []
    for r in range(pcp_size):
        main_x_r = pcp_models[r].combine_hidden_states(aux_slices[r])
        kvs_r = [
            v2_dspark._context_kv(layer.attn, main_x_r, pos_slices[r])
            for layer in pcp_models[r].layers
        ]
        per_rank_packed_kv.append(torch.cat(kvs_r, dim=-1))
    all_positions = torch.cat(pos_slices, dim=0)
    all_packed_kv = torch.cat(per_rank_packed_kv, dim=0)

    def _fake_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        if tensor.ndim == 1:
            return all_positions
        return all_packed_kv

    monkeypatch.setattr(pcp, "all_gather_equal_tokens", _fake_all_gather)

    for r in range(pcp_size):
        pcp_models[r].precompute_and_store_context_kv(
            aux_slices[r], pos_slices[r], md_tuple
        )

    for r in range(pcp_size):
        for layer_idx in range(3):
            ref_cache = ref_model.layers[layer_idx].attn.swa_cache_layer.kv_cache
            got_cache = pcp_models[r].layers[layer_idx].attn.swa_cache_layer.kv_cache
            assert torch.equal(got_cache, ref_cache), (
                f"Rank {r} layer {layer_idx} draft SWA cache diverged from CP=1"
            )


def test_pcp_dspark_dummy_zero_batch_writes_nothing(monkeypatch):
    """Dummy batch (total_tokens=0) issues PCP collectives with zero writes."""
    pcp_size = 8
    local_bucket = 16
    model = _make_fake_dspark_model(pcp_size=pcp_size)
    sentinel = [layer.attn.swa_cache_layer.kv_cache.clone() for layer in model.layers]

    gather_shapes: list[tuple[int, ...]] = []

    def _fake_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        gather_shapes.append(tuple(tensor.shape))
        return tensor.repeat(pcp_size, *([1] * (tensor.ndim - 1)))

    monkeypatch.setattr(pcp, "all_gather_equal_tokens", _fake_all_gather)

    dummy_hidden = torch.zeros((local_bucket, 16 * 3), dtype=torch.bfloat16)
    dummy_positions = torch.zeros((local_bucket,), dtype=torch.int32)
    dummy_md = _FakeAttnMetadata(
        seq_lens=torch.zeros((4,), dtype=torch.int32),
        query_start_loc=torch.zeros((5,), dtype=torch.int32),
        block_tables=torch.zeros((4 * 8,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
    )
    model.precompute_and_store_context_kv(
        dummy_hidden, dummy_positions, (dummy_md, dummy_md, dummy_md)
    )

    assert gather_shapes == [(local_bucket,), (local_bucket, 24)]
    for i, layer in enumerate(model.layers):
        assert torch.equal(layer.attn.swa_cache_layer.kv_cache, sentinel[i])


def test_dflash_proposer_pcp_producer_precompile_and_propose_guards():
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False
        ),
    )
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=5)
    proposer.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[1, 2, 3]))
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        most_model_len=None,
        max_num_blocks_per_req=16,
        num_tokens_paddings=[16, 128, 512, 1024],
        num_reqs_paddings=[1, 2, 4, 8],
        _precompile_timed=mock.MagicMock(
            return_value=mock.MagicMock(
                __enter__=mock.MagicMock(return_value=None),
                __exit__=mock.MagicMock(return_value=False),
            )
        ),
    )
    proposer._dummy_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._dummy_draft_forward = mock.MagicMock()

    proposer.precompile()

    assert [
        call.kwargs["num_tokens"]
        for call in proposer._dummy_precompute_and_update_kv_cache.call_args_list
    ] == [16, 128, 512, 1024]
    proposer._dummy_draft_forward.assert_not_called()

    with pytest.raises(RuntimeError, match="prepare_prefill_handoff"):
        proposer.propose(None, [], None, None)


def test_tpu_runner_pcp_dspark_producer_never_proposes_even_with_async_scheduling():
    runner = SimpleNamespace(
        drafter=DFlashProposer.__new__(DFlashProposer),
        _pcp_enabled=True,
        _mtp_enabled=False,
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=5),
        input_batch=SimpleNamespace(
            req_id_to_index={"r0": 0},
            num_computed_tokens_cpu=np.array([2048]),
            num_prompt_tokens=np.array([4096]),
        ),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            speculative_config=SimpleNamespace(
                method="dspark", num_speculative_tokens=5
            ),
        ),
    )
    output = SimpleNamespace(num_scheduled_tokens={"r0": 2048})
    assert tpu_runner.TPUModelRunner._needs_draft_proposals(runner, output) is False
    assert tpu_runner.TPUModelRunner._is_pcp_dspark_producer.fget(runner) is True
    runner._is_pcp_dspark_producer = True
    assert tpu_runner.TPUModelRunner._verify_logits_paddings(runner) == []


def test_dflash_prepare_prefill_handoff_routes_local_aux_and_global_draft_md():
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer", is_kv_producer=True, is_kv_consumer=False
        ),
    )
    proposer.runner = SimpleNamespace(
        mesh=None,
        _dp_lockstep_enabled=lambda: False,
    )
    draft_names = [f"model.layers.{40 + i}.attn.swa_cache" for i in range(3)]
    proposer.draft_model = SimpleNamespace(
        get_draft_kv_cache_layer_names=lambda: draft_names
    )
    global_md = _FakeAttnMetadata(
        seq_lens=torch.tensor([32, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 32, 32], dtype=torch.int32),
        block_tables=torch.zeros((2 * 8,), dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    local_aux = [torch.randn(16, 8) for _ in range(3)]
    local_pos = torch.arange(16, dtype=torch.int32)
    proposer.draft_chunks = [
        SimpleNamespace(
            aux_hidden_states=local_aux,
            position_ids=local_pos,
            attn_metadata={name: global_md for name in draft_names},
        )
    ]
    recorded: list[tuple] = []
    proposer._tpu_precompute_and_update_kv_cache = mock.MagicMock(
        side_effect=lambda h, p, md: recorded.append((h, p, md))
    )

    proposer.prepare_prefill_handoff()

    assert len(recorded) == 1
    got_h, got_p, got_md = recorded[0]
    assert got_h is local_aux
    assert torch.equal(got_p, local_pos)
    assert got_md == (global_md, global_md, global_md)


def test_dummy_kv_update_metadata_uses_draft_group_geometry_when_available():
    proposer = DFlashProposer.__new__(DFlashProposer)
    draft_names = [f"model.layers.{40 + i}.attn.swa_cache" for i in range(3)]
    proposer._draft_attn_layer_names = set(draft_names)
    proposer._dummy_kv_md_cache = {}
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(layers=[1, 2, 3]),
        get_draft_kv_cache_layer_names=lambda: draft_names,
    )
    swa_md = _FakeAttnMetadata(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.zeros((9,), dtype=torch.int32),
        block_tables=torch.zeros((8 * 64,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
    )
    proposer.runner = SimpleNamespace(
        attn_groups=[SimpleNamespace()],
        num_reqs_max_model_len=8,
        _attn_metadata_builder_ctx=None,
        build_attention_metadata_for_layers=mock.MagicMock(
            return_value={name: swa_md for name in draft_names}
        ),
    )
    dummy_md = _FakeAttnMetadata(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.zeros((9,), dtype=torch.int32),
        block_tables=torch.zeros((8 * 16,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
        input_positions=torch.zeros((16,), dtype=torch.int32),
    )

    result1 = proposer._dummy_kv_update_metadata(16, 8, 16, dummy_md)
    result2 = proposer._dummy_kv_update_metadata(16, 8, 16, dummy_md)

    assert result1 == (swa_md, swa_md, swa_md)
    assert result2 is result1
    proposer.runner.build_attention_metadata_for_layers.assert_called_once_with(
        set(draft_names), 8
    )


def test_dummy_kv_update_metadata_propagates_most_model_len_and_pcp_descriptor():
    """Verify max/most_model_len detection and PCP descriptor propagation."""
    proposer = DFlashProposer.__new__(DFlashProposer)
    draft_names = [f"model.layers.{40 + i}.attn.swa_cache" for i in range(3)]
    proposer._draft_attn_layer_names = set(draft_names)
    proposer._dummy_kv_md_cache = {}
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(layers=[1, 2, 3]),
        get_draft_kv_cache_layer_names=lambda: draft_names,
    )
    captured_ctxs: list = []

    def _build_for_layers(layer_names, padded_num_reqs):
        ctx = proposer.runner._attn_metadata_builder_ctx
        captured_ctxs.append((ctx.use_max_model_len, ctx.sequence_layout_descriptor))
        md = _FakeAttnMetadata(
            seq_lens=ctx.seq_lens,
            query_start_loc=ctx.query_start_loc,
            block_tables=torch.zeros(
                (padded_num_reqs * (64 if ctx.use_max_model_len else 16),),
                dtype=torch.int32,
            ),
            request_distribution=ctx.request_distribution,
        )
        return {name: md for name in layer_names}

    # DSv4.1 v2 has num_reqs_most_model_len == num_reqs_max_model_len while
    # num_blocks_per_most_len_req < max_num_blocks_per_req.
    proposer.runner = SimpleNamespace(
        attn_groups=[SimpleNamespace()],
        num_reqs_max_model_len=8,
        max_num_blocks_per_req=1024,
        sequence_layout_planner=SimpleNamespace(
            descriptor=PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR
        ),
        _attn_metadata_builder_ctx=None,
        build_attention_metadata_for_layers=_build_for_layers,
    )
    dummy_max = _FakeAttnMetadata(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.zeros((9,), dtype=torch.int32),
        block_tables=torch.zeros((8 * 1024,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
        input_positions=torch.zeros((16,), dtype=torch.int32),
    )
    dummy_most = _FakeAttnMetadata(
        seq_lens=torch.zeros((8,), dtype=torch.int32),
        query_start_loc=torch.zeros((9,), dtype=torch.int32),
        block_tables=torch.zeros((8 * 128,), dtype=torch.int32),
        request_distribution=torch.zeros((3,), dtype=torch.int32),
        input_positions=torch.zeros((16,), dtype=torch.int32),
    )

    md_max = proposer._dummy_kv_update_metadata(16, 8, 1024, dummy_max)
    md_most = proposer._dummy_kv_update_metadata(16, 8, 128, dummy_most)

    assert captured_ctxs == [
        (True, PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR),
        (False, PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR),
    ]
    assert md_max[0].block_tables.numel() == 8 * 64
    assert md_most[0].block_tables.numel() == 8 * 16
