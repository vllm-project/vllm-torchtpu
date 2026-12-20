# SPDX-License-Identifier: Apache-2.0
"""Coverage specification tests for DeepSeek V4.1 Attention module.

Covers all modified lines and branches in
`vllm_torchtpu.models.vllm.deepseek_v41.v2.attention`:
- CSA2 selection for FP8 KV at any TP size; fused preprocessing only at TP1
- Cache index selection (`_all_indices_fit`, tiled, untiled, non-source)
- BF16 `paged_attention` dispatch
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_torchtpu.models.vllm.deepseek_v41.v2 import attention as v2_attn
from vllm_torchtpu.models.vllm.deepseek_v41.v2.cache import PagedCacheRows
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_cache import (
    PackedFP8IndexCacheRows,
)


def _make_dummy_vllm_config(max_num_seqs=4, max_model_len=4096):
    """Builds a minimal mock vllm_config for DeepseekV41Attention."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(to_dict=lambda: {"model_type": "deepseek_v41"}),
            max_model_len=max_model_len,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=None,
    )


@pytest.mark.parametrize(
    "tp,heads,fused", [(1, 64, True), (2, 32, False), (8, 8, False)]
)
def test_dsv41_attention_init_fp8_selects_csa2_at_every_tp(
    monkeypatch, tp, heads, fused
):
    """FP8 KV always uses CSA2 records; only TP1 64-head layers fuse preprocessing."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float8_e4m3fn
        self.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(128, 64, dtype=torch.float32)
        )
        self.attn_sink = torch.zeros(heads, dtype=torch.float32)
        self.swa_cache_layer = SimpleNamespace()
        self.indexer = None
        self.compress_ratio = 0
        self.head_dim = 512
        self.window_size = 128
        self.n_local_heads = heads

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_rank", lambda: tp - 1)
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: tp)

    attn = v2_attn.DeepseekV41Attention(_make_dummy_vllm_config(max_num_seqs=4))
    assert attn._fp8_kv is True
    assert attn._csa2 is True
    assert attn.swa_cache_layer._tpu_swa_words is True
    assert attn._fused_preprocess is fused
    assert attn._tp_rank.item() == tp - 1


def test_dsv41_attention_init_fp8_rejects_unsupported_heads(monkeypatch):
    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float8_e4m3fn
        self.swa_cache_layer = SimpleNamespace()
        self.head_dim = 512
        self.window_size = 128
        self.n_local_heads = 4

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: 16)
    with pytest.raises(NotImplementedError, match="CSA2"):
        v2_attn.DeepseekV41Attention(_make_dummy_vllm_config())


@pytest.mark.parametrize("speculative_tokens", [None, 0, 3, 5])
def test_dsv41_attention_init_buffers_and_flags_bfloat16(
    monkeypatch, speculative_tokens
):
    """Test __init__ buffer registration and flag setting when BF16 KV cache is used."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.bfloat16
        self.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.zeros(64, 64, dtype=torch.float32)
        )
        self.attn_sink = torch.tensor([0.5, 1.5], dtype=torch.float32)
        self.swa_cache_layer = SimpleNamespace()
        self.indexer = None
        self.compress_ratio = 0

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: 1)

    cfg = _make_dummy_vllm_config(max_num_seqs=8)
    if speculative_tokens is not None:
        cfg.speculative_config = SimpleNamespace(
            num_speculative_tokens=speculative_tokens
        )
    attn = v2_attn.DeepseekV41Attention(cfg)
    assert attn._swa_query_group_size == (speculative_tokens or 0) + 1

    # BF16 KV keeps the plain paged path.
    assert attn._fp8_kv is False
    assert attn._csa2 is False
    assert attn._fused_preprocess is False


def test_dsv41_attention_init_unsupported_dtype(monkeypatch):
    """Test __init__ rejects unsupported KV cache data types."""

    def fake_upstream_init(self, vllm_config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.kv_cache_torch_dtype = torch.float32

    monkeypatch.setattr(
        v2_attn.upstream.DeepseekV4Attention, "__init__", fake_upstream_init
    )

    cfg = _make_dummy_vllm_config()
    with pytest.raises(
        NotImplementedError,
        match="TPU V4.1 supports --kv-cache-dtype auto, bfloat16 or fp8",
    ):
        v2_attn.DeepseekV41Attention(cfg)


@pytest.mark.parametrize("query_group_size", [1, 4, 6])
def test_prepare_tpu_tiled_paged_attention_dispatch_bfloat16(
    monkeypatch, query_group_size
):
    """Test BF16 tiled path dispatches to paged_attention."""
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)

    count = 2
    capacity = 4
    attn.compress_ratio = 1
    attn._max_model_len = capacity
    attn.indexer = None
    attn._fp8_kv = False  # BF16!
    attn._swa_query_group_size = query_group_size
    attn.window_size = 64
    attn.n_local_heads = 2
    attn.head_dim = 16
    attn.scale = 0.25
    attn._ced_decoder = False
    attn._ced_global_from_encoder = True
    attn.compressor = None
    attn.compressed_cache_prefix = "comp_kv"

    attn.topk_indices_buffer = torch.full((count, 4), 0, dtype=torch.int32)
    attn.attn_sink = torch.zeros(4, dtype=torch.float32)

    positions = torch.tensor([10, 20], dtype=torch.int32)
    swa_slots = torch.tensor([0, 1], dtype=torch.int32)

    fake_swa_cache = MagicMock(spec=PagedCacheRows)
    fake_swa_cache.numel.return_value = 100
    fake_swa_cache.row_indices = lambda slots: slots.int()
    attn.swa_cache_layer = SimpleNamespace(prefix="swa_kv", kv_cache=fake_swa_cache)

    fake_comp_cache = MagicMock(spec=PagedCacheRows)
    fake_comp_cache.row_indices = lambda slots: slots.int()
    attn._static_forward_context = {
        "comp_kv": SimpleNamespace(kv_cache=fake_comp_cache)
    }

    metadata = {
        "swa_kv": SimpleNamespace(block_table=torch.zeros((2, 4), dtype=torch.int32)),
        "comp_kv": SimpleNamespace(block_table=torch.zeros((2, 4), dtype=torch.int32)),
    }

    forward_ctx = SimpleNamespace(attn_metadata=metadata, additional_kwargs={})
    monkeypatch.setattr(v2_attn, "get_forward_context", lambda: forward_ctx)
    monkeypatch.setattr(v2_attn, "_block_table", lambda meta: meta.block_table)
    monkeypatch.setattr(v2_attn, "_cache_slots", lambda cache, meta, pos: swa_slots)
    monkeypatch.setattr(
        v2_attn,
        "_token_requests",
        lambda meta, pos: torch.zeros(count, dtype=torch.int32),
    )
    monkeypatch.setattr(
        v2_attn,
        "_row_slots",
        lambda cache, table, reqs, log: torch.zeros_like(log, dtype=torch.int64),
    )
    monkeypatch.setattr(v2_attn, "_insert", lambda cache, slots, val, mask: None)
    attn.wq_b = lambda qr: qr
    attn._rotate = lambda x, pos: x

    paged_attn_called = []

    def fake_paged_attn(
        q, swa_cache, main_cache, records, main_records, sink, scale, group_size
    ):
        paged_attn_called.append(group_size)
        return torch.zeros(
            count, attn.n_local_heads, attn.head_dim, dtype=torch.bfloat16
        )

    monkeypatch.setattr(v2_attn, "paged_attention", fake_paged_attn)

    qr = torch.randn(count, attn.n_local_heads * attn.head_dim)
    kv = torch.randn(count, attn.n_local_heads * attn.head_dim)
    output = torch.zeros(count, attn.n_local_heads, attn.head_dim, dtype=torch.bfloat16)

    v2_attn.DeepseekV41Attention._prepare_tpu(
        attn, None, qr, kv, None, None, None, positions, output
    )

    assert paged_attn_called == [query_group_size]


def test_prepare_tpu_untiled_fp8_kv_raises_not_implemented(monkeypatch):
    """Test untiled path with FP8 KV raises NotImplementedError."""
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)

    count = 1
    attn.compress_ratio = 2
    attn._max_model_len = 16
    attn.indexer = None
    attn._fp8_kv = True
    # window_size not a multiple of 64 makes tiled == False
    attn.window_size = 32
    attn.n_local_heads = 2
    attn.head_dim = 16
    attn.scale = 0.25
    attn._ced_decoder = False
    attn._ced_global_from_encoder = True
    attn.compressor = None
    attn.compressed_cache_prefix = "comp_kv"
    attn.topk_indices_buffer = torch.zeros((1, 8), dtype=torch.int32)
    attn.attn_sink = torch.zeros(4, dtype=torch.float32)

    positions = torch.tensor([2], dtype=torch.int32)
    swa_slots = torch.tensor([0], dtype=torch.int32)

    # swa_cache not PagedCacheRows also ensures tiled == False
    fake_swa_cache = torch.zeros((10, 32))
    attn.swa_cache_layer = SimpleNamespace(prefix="swa_kv", kv_cache=fake_swa_cache)

    fake_comp_cache = torch.zeros((10, 32))
    attn._static_forward_context = {
        "comp_kv": SimpleNamespace(kv_cache=fake_comp_cache)
    }

    metadata = {
        "swa_kv": SimpleNamespace(block_table=torch.zeros((1, 4), dtype=torch.int32)),
        "comp_kv": SimpleNamespace(block_table=torch.zeros((1, 4), dtype=torch.int32)),
    }

    forward_ctx = SimpleNamespace(attn_metadata=metadata, additional_kwargs={})
    monkeypatch.setattr(v2_attn, "get_forward_context", lambda: forward_ctx)
    monkeypatch.setattr(v2_attn, "_block_table", lambda meta: meta.block_table)
    monkeypatch.setattr(v2_attn, "_cache_slots", lambda cache, meta, pos: swa_slots)
    monkeypatch.setattr(
        v2_attn,
        "_token_requests",
        lambda meta, pos: torch.zeros(count, dtype=torch.int32),
    )
    monkeypatch.setattr(
        v2_attn,
        "_read_rows",
        lambda cache, table, reqs, log: torch.zeros((count, log.shape[1], 16)),
    )
    monkeypatch.setattr(v2_attn, "_insert", lambda cache, slots, val, mask: None)
    attn.wq_b = lambda qr: qr
    attn._rotate = lambda x, pos: x

    qr = torch.randn(count, attn.n_local_heads * attn.head_dim)
    kv = torch.randn(count, attn.n_local_heads * attn.head_dim)
    output = torch.zeros(count, attn.n_local_heads, attn.head_dim, dtype=torch.bfloat16)

    with pytest.raises(
        NotImplementedError, match="FP8 V4.1 KV cache requires the tiled path"
    ):
        v2_attn.DeepseekV41Attention._prepare_tpu(
            attn, None, qr, kv, None, None, None, positions, output
        )


def test_prepare_tpu_indexer_not_all_indices_fit_both_branches(monkeypatch):
    """_prepare_tpu routes both tiled and untiled windows to the paged indexer."""
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)

    count = 2
    capacity = 4
    attn.compress_ratio = 1
    attn._max_model_len = capacity
    monkeypatch.setattr(
        v2_attn.DeepseekV41Attention,
        "_all_indices_fit",
        property(lambda self: False),
    )
    attn._fp8_kv = False  # BF16
    attn.n_local_heads = 2
    attn.head_dim = 16
    attn.scale = 0.25
    attn._ced_decoder = False
    attn._ced_global_from_encoder = True
    attn.compressor = None
    attn.compressed_cache_prefix = "comp_kv"
    attn.topk_indices_buffer = torch.zeros((count, 8), dtype=torch.int32)
    attn.attn_sink = torch.zeros(4, dtype=torch.float32)

    indexer_mock = SimpleNamespace(
        wq_b=lambda qr: qr,
        n_head=2,
        head_dim=16,
        softmax_scale=16**-0.5,
        k_cache=SimpleNamespace(
            prefix="idx_k", kv_cache=MagicMock(spec=PackedFP8IndexCacheRows)
        ),
    )
    indexer_mock.k_cache.kv_cache.row_indices = lambda slots: slots.int()
    attn.indexer = indexer_mock

    positions = torch.tensor([1, 2], dtype=torch.int32)
    swa_slots = torch.tensor([0, 1], dtype=torch.int32)

    # 1. Test tiled branch
    attn.window_size = 64
    fake_swa_cache = MagicMock(spec=PagedCacheRows)
    fake_swa_cache.numel.return_value = 100
    fake_swa_cache.row_indices = lambda slots: slots.int()
    attn.swa_cache_layer = SimpleNamespace(prefix="swa_kv", kv_cache=fake_swa_cache)

    fake_comp_cache = MagicMock(spec=PagedCacheRows)
    fake_comp_cache.row_indices = lambda slots: slots.int()
    attn._static_forward_context = {
        "comp_kv": SimpleNamespace(kv_cache=fake_comp_cache)
    }

    metadata = {
        "swa_kv": SimpleNamespace(block_table=torch.zeros((2, 4), dtype=torch.int32)),
        "comp_kv": SimpleNamespace(block_table=torch.zeros((2, 4), dtype=torch.int32)),
        "idx_k": SimpleNamespace(
            block_table=torch.zeros((2, 4), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        ),
    }

    forward_ctx = SimpleNamespace(attn_metadata=metadata, additional_kwargs={})
    monkeypatch.setattr(v2_attn, "get_forward_context", lambda: forward_ctx)
    monkeypatch.setattr(v2_attn, "_block_table", lambda meta: meta.block_table)
    monkeypatch.setattr(v2_attn, "_cache_slots", lambda cache, meta, pos: swa_slots)
    monkeypatch.setattr(
        v2_attn,
        "_token_requests",
        lambda meta, pos: torch.zeros(count, dtype=torch.int32),
    )
    monkeypatch.setattr(
        v2_attn,
        "_row_slots",
        lambda cache, table, reqs, log: torch.zeros_like(log, dtype=torch.int64),
    )
    monkeypatch.setattr(v2_attn, "_insert", lambda cache, slots, val, mask: None)
    attn.wq_b = lambda qr: qr
    attn._rotate = lambda x, pos: x

    select_paged_called = []

    def fake_select_paged(*args, **kwargs):
        select_paged_called.append(True)
        return torch.zeros((count, 2), dtype=torch.int32)

    monkeypatch.setattr(attn, "_select_paged_indices", fake_select_paged)
    monkeypatch.setattr(
        v2_attn,
        "paged_attention",
        lambda *args, **kwargs: torch.zeros(count, attn.n_local_heads, attn.head_dim),
    )

    qr = torch.randn(count, attn.n_local_heads * attn.head_dim)
    kv = torch.randn(count, attn.n_local_heads * attn.head_dim)
    idx_weights = torch.ones(count, indexer_mock.n_head)
    output = torch.zeros(count, attn.n_local_heads, attn.head_dim, dtype=torch.bfloat16)

    v2_attn.DeepseekV41Attention._prepare_tpu(
        attn, None, qr, kv, None, None, idx_weights, positions, output
    )
    assert len(select_paged_called) == 1

    # 2. Test untiled branch (window_size not multiple of 64 and plain tensor cache)
    attn.window_size = 30
    fake_swa_untiled = torch.zeros((10, 30))
    attn.swa_cache_layer = SimpleNamespace(prefix="swa_kv", kv_cache=fake_swa_untiled)
    attn.indexer.k_cache = SimpleNamespace(
        prefix="idx_k", kv_cache=torch.zeros((10, 30))
    )
    attn._static_forward_context = {
        "comp_kv": SimpleNamespace(kv_cache=torch.zeros((10, 30)))
    }

    monkeypatch.setattr(
        v2_attn,
        "_read_rows",
        lambda cache, table, reqs, log: torch.zeros(
            (count, log.shape[1], indexer_mock.head_dim)
        ),
    )
    monkeypatch.setattr(
        v2_attn,
        "sparse_attention",
        lambda *args, **kwargs: torch.zeros(
            count, 1, attn.n_local_heads, attn.head_dim
        ),
    )

    v2_attn.DeepseekV41Attention._prepare_tpu(
        attn, None, qr, kv, None, None, idx_weights, positions, output
    )
    assert len(select_paged_called) == 2


def test_write_encoder_global_kv_empty_metadata(monkeypatch):
    """Test write_encoder_global_kv early return when kv_cache is empty."""
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    attn.kv_cache = torch.empty(0)
    monkeypatch.setattr(
        v2_attn, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )

    # With empty kv_cache or None metadata, does nothing
    attn.write_encoder_global_kv(torch.randn(2, 10), torch.tensor([0, 1]))


def test_indexer_adapter_maps_upstream_attn_cls_arguments(monkeypatch):
    """Upstream builds the scorer through `attn_cls` with its own argument order."""
    config = SimpleNamespace(candidate_source_layer_id=3)
    monkeypatch.setattr(
        v2_attn,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(hf_config=config)),
    )
    k_cache = SimpleNamespace(prefix="model.layers.3.self_attn.indexer.k_cache")
    blocks = torch.zeros(4, 8, dtype=torch.int32)

    def build(candidate_blocks, candidate_write):
        # As upstream `DeepseekV4Indexer.__init__` calls `self.attn_cls`.
        return v2_attn.DeepseekV41Indexer.attn_cls(
            k_cache,
            128,
            "ue8m0",
            512,
            128,
            4096,
            8192,
            None,
            skip_k_cache_insert=True,
            use_fp4_cache=False,
            compress_ratio=4,
            candidate_blocks=candidate_blocks,
            candidate_block_size=64,
            candidate_write=candidate_write,
        )

    source = build(blocks, True)
    assert source.topk_tokens == 512
    assert source.candidate_blocks is blocks
    assert source.candidate_block_size == 64
    assert source.candidate_write
    assert source.candidate_source_layer == 3
    dense = build(None, False)
    assert dense.candidate_source_layer is None
    assert not dense.candidate_write


def test_indexer_forward_q_projects_then_runs_the_query_op(monkeypatch):
    indexer = v2_attn.DeepseekV41Indexer.__new__(v2_attn.DeepseekV41Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_head, indexer.head_dim = 2, 4
    indexer.wq_b = lambda qr: (qr.repeat(1, 2), None)
    calls = []

    def query_op(q, positions, table, weights):
        calls.append((q.shape, positions, table, weights))
        return q + 1, weights * 2

    monkeypatch.setattr(v2_attn.indexer_fp8, "_query_op", query_op)
    qr = torch.arange(12.0).reshape(3, 4)
    positions = torch.tensor([0, 1, 2])
    table = torch.ones(8, 4)
    weights = torch.ones(3, 2)
    q, scale, out = indexer.forward_q(qr, None, weights, positions, table)
    assert calls[0][0] == (3, 2, 4) and calls[0][2] is table
    torch.testing.assert_close(q, qr.repeat(1, 2).reshape(3, 2, 4) + 1)
    assert scale is None
    torch.testing.assert_close(out, weights * 2)


@pytest.mark.parametrize("hbm_outputs", [False, True])
def test_indexer_forward_q_with_rope_rows_runs_the_rows_op(monkeypatch, hbm_outputs):
    indexer = v2_attn.DeepseekV41Indexer.__new__(v2_attn.DeepseekV41Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_head, indexer.head_dim = 2, 4
    indexer.wq_b = lambda qr: (qr.repeat(1, 2), None)
    calls = []

    def rows_op(q, rows, weights):
        calls.append((q.shape, rows, weights))
        return q + 1, weights * 2

    def other_op(*args):
        raise AssertionError("only the op that hbm_outputs selects may run")

    chosen, other = (
        ("_query_rows_hbm_op", "_query_rows_op")
        if hbm_outputs
        else ("_query_rows_op", "_query_rows_hbm_op")
    )
    monkeypatch.setattr(v2_attn.indexer_fp8, chosen, rows_op)
    monkeypatch.setattr(v2_attn.indexer_fp8, other, other_op)
    monkeypatch.setattr(v2_attn.indexer_fp8, "_query_op", other_op)
    qr = torch.arange(12.0).reshape(3, 4)
    rows = torch.ones(3, 4)
    weights = torch.ones(3, 2)
    q, scale, out = indexer.forward_q(
        qr,
        None,
        weights,
        torch.tensor([0, 1, 2]),
        torch.ones(8, 4),
        rope_rows=rows,
        hbm_outputs=hbm_outputs,
    )
    assert calls[0][0] == (3, 2, 4) and calls[0][1] is rows
    torch.testing.assert_close(q, qr.repeat(1, 2).reshape(3, 2, 4) + 1)
    assert scale is None
    torch.testing.assert_close(out, weights * 2)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("ratio", [1, 4, 128])
@pytest.mark.parametrize("two_d", [False, True])
@pytest.mark.parametrize("tokens", [37, 100])
def test_cache_slots_read_the_table_as_its_two_d_view(wide, ring, ratio, two_d, tokens):
    """`_compute_cache_slots` reads the block a [request, column] index of the
    2-D table view reads, for flat and 2-D block tables, on the flat-lookup
    (decode-sized) and 2-D (larger) paths."""
    g = torch.Generator().manual_seed(ratio + 2 * ring + 4 * wide)
    requests, columns, rows_per_page = 4, 32, 64
    tables = torch.randint(0, 1 << 20, (requests * columns,), generator=g)
    tables = tables.int()
    if two_d:
        tables = tables.reshape(requests, columns)
    lens = torch.tensor([9, 0, 13, 6]) * (tokens // 37)
    starts = torch.cat((torch.zeros(1, dtype=torch.long), lens.cumsum(0))).int()
    metadata = SimpleNamespace(
        block_tables=tables, seq_lens=torch.zeros(requests), query_start_loc=starts
    )
    positions = torch.randint(
        0, columns * rows_per_page * ratio, (tokens,), generator=g
    )
    positions[::5] = 0
    cache = torch.empty(1, rows_per_page)
    got = v2_attn._compute_cache_slots(
        cache, metadata, positions, compress_ratio=ratio, ring=ring, wide=wide
    )
    view = tables.reshape(requests, -1)
    owner = torch.bucketize(torch.arange(tokens), starts[1:], right=True)
    logical = positions // ratio
    column = torch.zeros_like(logical) if ring else logical // rows_per_page
    blocks = view[owner.clamp(max=requests - 1), column.clamp(max=columns - 1)]
    want = blocks.long() * rows_per_page + logical % rows_per_page
    want[torch.arange(tokens) >= starts[-1]] = -1
    assert torch.equal(got.long(), want)
