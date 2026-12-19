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
"""CPU checks for TPU V4.1 Engram sequence-parallel row selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.common import engram as v2_engram


@pytest.mark.parametrize("num_tokens", [16, 13, 3])
@pytest.mark.parametrize("tp", [1, 2, 8])
def test_sp_embed_matches_head_gather(monkeypatch, num_tokens, tp):
    local_heads, dim = 3, 4
    cols = tp * local_heads - 1  # trailing padded head is dropped
    table = torch.randn(num_tokens, tp * local_heads, dim)
    expected_full = table[:, :cols]  # non-SP: dim=1 head gather
    chunk = -(-num_tokens // tp)

    def rank_rows(r):
        return table[:, r * local_heads : (r + 1) * local_heads]

    def padded(r):
        rows = rank_rows(r)
        return torch.cat(
            [rows, rows.new_zeros(chunk * tp - num_tokens, *rows.shape[1:])]
        )

    for rank in range(tp):
        monkeypatch.setattr(
            v2_engram.upstream, "get_tensor_model_parallel_rank", lambda r=rank: r
        )

        def fake_gather(rows, dim, rank=rank):
            assert dim == 0
            torch.testing.assert_close(rows, padded(rank), rtol=0, atol=0)
            return torch.cat([padded(r) for r in range(tp)])

        monkeypatch.setattr(v2_engram, "_gather_engram_rows", fake_gather)
        fake = SimpleNamespace(
            _rows_for=lambda h, rank=rank: rank_rows(rank)[: h.shape[0]],
            embed_tokens=SimpleNamespace(n_hash_cols=cols, tp_size=tp),
        )
        hash_ids = torch.zeros(num_tokens, cols, dtype=torch.int32)
        out = v2_engram.Engram._sp_embed(fake, hash_ids)
        start = rank * chunk
        want = expected_full[start : start + chunk]
        if tp == 1:
            torch.testing.assert_close(out, want, rtol=0, atol=0)
            continue
        assert out.shape == (chunk, cols, dim)
        valid = max(0, min(chunk, num_tokens - start))
        torch.testing.assert_close(out[:valid], want[:valid], rtol=0, atol=0)
        assert torch.count_nonzero(out[valid:]) == 0


def test_ced_decoder_layer_disables_sequence_parallel_past_boundary(monkeypatch):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import model as v2_model

    observed_sp: list[tuple[int, bool]] = []

    def fake_super_init(self, vllm_config, prefix="", **kwargs):
        del kwargs
        torch.nn.Module.__init__(self)
        observed_sp.append(
            (
                v2_model.upstream.extract_layer_index(prefix),
                bool(v2_model.upstream._use_sequence_parallel(vllm_config)),
            )
        )

    monkeypatch.setattr(
        v2_model.upstream.DeepseekV4DecoderLayer, "__init__", fake_super_init
    )
    monkeypatch.setattr(v2_model.upstream, "_use_sequence_parallel", lambda _: True)

    vllm_config = SimpleNamespace(
        additional_config={"deepseek_v41": {"execution": "ced"}},
        engram_config=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=4)),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    for idx in range(4):
        v2_model.DeepseekV41DecoderLayer(vllm_config, prefix=f"model.layers.{idx}")
    assert observed_sp == [(0, True), (1, True), (2, False), (3, False)]

    observed_sp.clear()
    vllm_config.cache_config.enable_prefix_caching = True
    for idx in range(4):
        v2_model.DeepseekV41DecoderLayer(vllm_config, prefix=f"model.layers.{idx}")
    assert observed_sp == [(0, True), (1, True), (2, True), (3, True)]


def test_mhc_pre_tpu_default_pre_mix_avoids_new_zeros_symint(monkeypatch):
    from vllm_torchtpu.models.deepseek_v41.experimental.common import mhc as v2_mhc

    captured_pre_mix: list[torch.Tensor] = []

    def fake_delayed_pre(
        residual,
        x,
        fn,
        hc_scale,
        hc_base,
        pre_mix,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    ):
        del x, fn, hc_scale, hc_base, rms_eps
        del hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat
        captured_pre_mix.append(pre_mix)
        return (
            torch.zeros_like(pre_mix),
            torch.zeros((residual.shape[0], residual.shape[1], residual.shape[1])),
            residual[:, 0],
            pre_mix,
        )

    class _FakeTpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return SimpleNamespace(type="tpu")

        def new_zeros(self, *args, **kwargs):
            raise AssertionError("new_zeros must not be called for pre_mix=None")

    monkeypatch.setattr(v2_mhc, "delayed_pre", fake_delayed_pre)
    monkeypatch.setattr(
        torch,
        "arange",
        lambda end, device=None, **kw: torch.tensor(list(range(int(end))), **kw),
    )

    raw = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    residual = raw.as_subclass(_FakeTpuTensor)
    hc_scale = torch.ones(3, dtype=torch.float32)
    v2_mhc.pre(
        residual,
        torch.ones((24, 32), dtype=torch.float32),
        hc_scale,
        torch.zeros(24, dtype=torch.float32),
        1e-6,
        1e-5,
        1e-5,
        2.0,
        4,
        pre_mix=None,
    )
    assert len(captured_pre_mix) == 1
    expected = torch.zeros((5, 4), dtype=torch.float32)
    expected[:, 0] = 1.0
    torch.testing.assert_close(
        captured_pre_mix[0].as_subclass(torch.Tensor), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("has_source", [False, True])
def test_sp_sharded_attention_input_projections_match_tp(monkeypatch, has_source):
    from typing import Any

    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import attention as v2_attn

    tp = 4
    num_tokens = 12
    chunk = num_tokens // tp
    d_in, q_lora, head_dim, n_idx_heads = 32, 16, 8, 4
    w_qkv = torch.randint(-8, 9, (d_in, q_lora + head_dim), dtype=torch.bfloat16) / 8.0
    w_comp = torch.randint(-8, 9, (d_in, head_dim + 1), dtype=torch.float32) / 8.0
    w_idx = torch.randint(-8, 9, (d_in, n_idx_heads), dtype=torch.bfloat16) / 8.0
    hidden_full = torch.randint(-8, 9, (num_tokens, d_in), dtype=torch.bfloat16) / 8.0
    positions = torch.arange(num_tokens, dtype=torch.int64)

    def _make_attn(sp_sharded: bool) -> Any:
        captured: dict[str, Any] = {}

        def fake_prepare(
            hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_weights,
            pos,
            o_padded,
        ):
            del hidden_states, qr_scale, pos
            captured["qr"] = qr
            captured["kv"] = kv
            captured["kv_score"] = kv_score
            captured["indexer_weights"] = indexer_weights
            o_padded.fill_(1.0)

        attn: Any = SimpleNamespace(
            padded_heads=2,
            n_local_heads=2,
            head_dim=head_dim,
            q_lora_rank=q_lora,
            _sp_sharded_input=sp_sharded,
            _fused_preprocess=False,
            _ced_global_from_encoder=False,
            _all_indices_fit=False,
            compressor=(
                SimpleNamespace(project=lambda h: h.float() @ w_comp)
                if has_source
                else None
            ),
            indexer=(
                SimpleNamespace(
                    n_head=n_idx_heads,
                    weights_proj=lambda h: (h @ w_idx, None),
                )
                if has_source
                else None
            ),
            _fused_wqa_wkv_gemm=lambda h: h @ w_qkv,
            q_norm=lambda x: x * 2.0,
            kv_norm=lambda x: x * 3.0,
            _prepare_and_attn_fn=fake_prepare,
            _o_proj=lambda o, pos: o.reshape(pos.shape[0], -1),
            captured=captured,
        )
        attn._run_parallel_input_projections = (
            v2_attn.DeepseekV41Attention._run_parallel_input_projections.__get__(attn)
        )
        attn._split_qkv_and_norm = (
            v2_attn.DeepseekV41Attention._split_qkv_and_norm.__get__(attn)
        )
        return attn

    tp_attn = _make_attn(sp_sharded=False)
    out_tp = v2_attn.DeepseekV41Attention.forward(tp_attn, positions, hidden_full)

    # Simulate TP ranks running SP-local projections on their chunk, then all-gathering.
    rank_Valid_shards = [hidden_full[r * chunk : (r + 1) * chunk] for r in range(tp)]
    gather_widths: list[int] = []

    def fake_sp_all_gather(local_tensor: torch.Tensor) -> torch.Tensor:
        gather_widths.append(local_tensor.shape[-1])
        # Replay the same local projection across all ranks to form the gathered tensor.
        if local_tensor.dtype == torch.float32:
            return torch.cat([s.float() @ w_comp for s in rank_Valid_shards], dim=0)
        pieces = []
        for s in rank_Valid_shards:
            qr_kv_r = s @ w_qkv
            qr_r = qr_kv_r[:, :q_lora] * 2.0
            kv_r = qr_kv_r[:, q_lora:] * 3.0
            if has_source:
                idx_r = s @ w_idx
                pieces.append(torch.cat((qr_r, kv_r, idx_r), dim=-1))
            else:
                pieces.append(torch.cat((qr_r, kv_r), dim=-1))
        return torch.cat(pieces, dim=0)

    monkeypatch.setattr(v2_attn, "sp_all_gather", fake_sp_all_gather)
    sp_attn = _make_attn(sp_sharded=True)
    out_sp = v2_attn.DeepseekV41Attention.forward(
        sp_attn, positions, rank_Valid_shards[0]
    )

    torch.testing.assert_close(out_sp, out_tp, rtol=0, atol=0)
    torch.testing.assert_close(
        sp_attn.captured["qr"], tp_attn.captured["qr"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        sp_attn.captured["kv"], tp_attn.captured["kv"], rtol=0, atol=0
    )
    if has_source:
        assert gather_widths == [q_lora + head_dim + n_idx_heads, head_dim + 1]
        torch.testing.assert_close(
            sp_attn.captured["indexer_weights"],
            tp_attn.captured["indexer_weights"],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            sp_attn.captured["kv_score"],
            tp_attn.captured["kv_score"],
            rtol=0,
            atol=0,
        )
    else:
        assert gather_widths == [q_lora + head_dim]
        assert sp_attn.captured["indexer_weights"] is None
        assert sp_attn.captured["kv_score"] is None


def test_write_encoder_global_kv_sp_sharded_matches_tp(monkeypatch):
    from typing import Any

    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import attention as v2_attn

    tp = 4
    num_tokens = 12
    chunk = num_tokens // tp
    d_in, head_dim = 32, 8
    w_comp = torch.randint(-8, 9, (d_in, head_dim), dtype=torch.float32) / 8.0
    hidden_full = torch.randint(-8, 9, (num_tokens, d_in), dtype=torch.bfloat16) / 8.0
    positions = torch.arange(num_tokens, dtype=torch.int64)
    recorded_kv_scores: list[torch.Tensor] = []
    projected_rows: list[int] = []

    monkeypatch.setattr(
        v2_attn,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"l0": object()}),
    )
    monkeypatch.setattr(
        v2_attn,
        "sp_all_gather",
        lambda local_score: torch.cat(
            [
                hidden_full[r * chunk : (r + 1) * chunk].float() @ w_comp
                for r in range(tp)
            ],
            dim=0,
        ),
    )

    def fake_project(h: torch.Tensor) -> torch.Tensor:
        projected_rows.append(h.shape[0])
        return h.float() @ w_comp

    attn: Any = SimpleNamespace(
        _fused_preprocess=False,
        kv_cache=torch.ones(1),
        compressor=SimpleNamespace(project=fake_project),
        _write_global_kv=lambda kv_score, pos: (recorded_kv_scores.append(kv_score)),
    )
    v2_attn.DeepseekV41Attention.write_encoder_global_kv(
        attn, hidden_full, positions, sp_sharded=False
    )
    v2_attn.DeepseekV41Attention.write_encoder_global_kv(
        attn, hidden_full[:chunk], positions, sp_sharded=True
    )
    assert projected_rows == [num_tokens, chunk]
    assert len(recorded_kv_scores) == 2
    torch.testing.assert_close(
        recorded_kv_scores[1], recorded_kv_scores[0], rtol=0, atol=0
    )


def test_select_paged_indices_projects_index_q_on_local_query_shard(monkeypatch):
    from typing import Any

    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import attention as v2_attn

    tp = 2
    count = 20
    q_lora, n_head, head_dim, topk = 16, 4, 8, 4
    qr = torch.randn(count, q_lora, dtype=torch.bfloat16)
    positions = torch.arange(count, dtype=torch.int64)
    weights = torch.randn(count, n_head, dtype=torch.float32)
    lengths = torch.full((count, 1), 8, dtype=torch.int64)
    swa_slots = torch.ones(count, dtype=torch.bool)
    swa_slots[-2:] = False
    records = torch.zeros((1, 8), dtype=torch.int32)
    requests = torch.zeros(count, dtype=torch.int64)
    w_idx_q = torch.randn(q_lora, n_head * head_dim, dtype=torch.bfloat16)

    def _project_fn(q_in: torch.Tensor, pos_in: torch.Tensor) -> torch.Tensor:
        proj = (q_in @ w_idx_q).reshape(-1, n_head, head_dim)
        return proj + pos_in[:, None, None].to(proj.dtype) * 0.01

    full_index_q, _ = v2_attn.quantize_fp8_activation(
        _project_fn(qr, positions), head_dim
    )
    part, _ = v2_attn._query_split(count, tp)
    projected_shapes: list[torch.Size] = []
    captured_q_parts: list[torch.Tensor] = []

    monkeypatch.setattr(v2_attn, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(
        v2_attn,
        "_gather_query_rows",
        lambda x: x.repeat(tp, 1),
    )

    def fake_indexer(
        q_part,
        weights_part,
        index_cache,
        recs,
        lengths_part,
        requests_part,
        *,
        candidates,
        **kwargs,
    ):
        del recs, weights_part, lengths_part, candidates
        del requests_part, kwargs
        captured_q_parts.append(q_part)
        sel = torch.zeros((q_part.shape[0], topk), dtype=torch.int32)
        pub = torch.zeros((q_part.shape[0], 0), dtype=torch.int32)
        return sel, pub

    fake_indexer.candidate_blocks = None
    fake_indexer.candidate_write = False

    for rank in range(tp):
        attn: Any = SimpleNamespace(
            indexer=SimpleNamespace(
                n_head=n_head,
                head_dim=head_dim,
                softmax_scale=head_dim**-0.5,
                indexer_op=fake_indexer,
            ),
            candidate_block_buffer=torch.zeros((count, 0), dtype=torch.int32),
            _tp_rank=torch.tensor(rank, dtype=torch.int32),
            _config={"index_topk": topk},
            _max_model_len=16,
            compress_ratio=2,
            candidate_block_size=16,
            _fp8_kv=True,
            _project_index_q_unquantized=lambda q_in, pos_in: (
                projected_shapes.append(q_in.shape) or _project_fn(q_in, pos_in)
            ),
        )
        index_cache = SimpleNamespace(raw=torch.zeros((4, 8), dtype=torch.int32))
        selected = v2_attn.DeepseekV41Attention._select_paged_indices(
            attn,
            qr,
            positions,
            index_cache,
            records,
            requests,
            weights,
            lengths,
            swa_slots,
        )
        assert selected.shape == (count, topk)

    # The index Q projection must run ONLY on the local [part, q_lora] shard.
    assert projected_shapes == [torch.Size([part, q_lora])] * tp
    valid_rank0 = min(part, count)
    torch.testing.assert_close(
        captured_q_parts[0][:valid_rank0].float(),
        full_index_q[:valid_rank0].float(),
        rtol=0,
        atol=0,
    )
    valid_rank1 = max(0, count - part)
    torch.testing.assert_close(
        captured_q_parts[1][:valid_rank1].float(),
        full_index_q[part : part + valid_rank1].float(),
        rtol=0,
        atol=0,
    )
