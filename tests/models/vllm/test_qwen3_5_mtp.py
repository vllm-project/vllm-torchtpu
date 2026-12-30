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

import pytest
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.interfaces import supports_pp

from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.models.vllm.qwen3_5_mtp import Qwen3_5MoeMTP, Qwen3_5MTP


def test_qwen35_mtp_drafts_declare_pipeline_support():
    assert supports_pp(Qwen3_5MTP)
    assert supports_pp(Qwen3_5MoeMTP)


def test_qwen35_mtp_drafts_accept_the_upstream_constructor_assignment():
    """Upstream's `__init__` sets `make_empty_intermediate_tensors` on the
    instance; a read-only property on the subclass would make every Qwen3.5
    MTP draft fail to construct ("property ... has no setter")."""
    import torch

    for cls in (Qwen3_5MTP, Qwen3_5MoeMTP):
        draft = cls.__new__(cls)
        torch.nn.Module.__init__(draft)
        draft.make_empty_intermediate_tensors = lambda *args: None
        assert callable(draft.make_empty_intermediate_tensors)


def test_qwen35_mtp_drafts_are_registered_over_upstream():
    register_models()
    for arch, cls in (("Qwen3_5MTP", Qwen3_5MTP), ("Qwen3_5MoeMTP", Qwen3_5MoeMTP)):
        assert ModelRegistry.models[arch].load_model_cls() is cls


def test_predictor_forward_embeds_on_a_non_first_pipeline_rank(monkeypatch):
    """The embedding branch runs whenever no intermediate tensors are given,
    on a stage whose PP group says it is not the first rank."""
    from types import SimpleNamespace

    import torch
    from vllm.model_executor.models import qwen3_5_mtp as upstream

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours

    monkeypatch.setattr(
        ours,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    calls = []

    class Layer:
        use_attn_reduce_scatter_for_moe = False

        def __call__(self, *, positions, hidden_states, residual):
            calls.append(("layer", residual))
            return hidden_states, hidden_states

    predictor = SimpleNamespace(
        embed_input_ids=lambda ids: torch.ones(ids.shape[0], 2),
        pre_fc_norm_embedding=lambda x: x,
        pre_fc_norm_hidden=lambda x: x,
        fc=lambda x: x[:, :2] + x[:, 2:],
        num_mtp_layers=1,
        layers=[Layer()],
        norm=lambda h, r: (h + r, None),
    )
    out = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(3, dtype=torch.long),
        positions=torch.arange(3),
        hidden_states=torch.full((3, 2), 2.0),
    )
    assert calls == [("layer", None)]
    # fc adds embedding (1) and hidden (2); norm adds the residual again.
    assert torch.equal(out, torch.full((3, 2), 6.0))


def _run_tp_threads(tp_size: int, fn, mock):
    """Execute ``fn(rank)`` concurrently across ``tp_size`` simulated TP ranks."""
    import threading

    results = {}
    errors: list[BaseException | None] = [None] * tp_size

    def worker(rank: int) -> None:
        try:
            mock.rank.value = rank
            results[rank] = fn(rank)
        except BaseException as exc:
            errors[rank] = exc
            mock.barrier.abort()
            raise

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive()
    for exc in errors:
        if exc is not None:
            raise exc
    return [results[r] for r in range(tp_size)]


def test_mtp_sharded_collectives_parity_and_guards(monkeypatch):
    """TPU_MTP_SHARDED_COLLECTIVES keeps [T//tp, H] end-to-end with parity."""
    from types import SimpleNamespace

    import pytest
    import torch
    from vllm.model_executor.models import qwen3_5_mtp as upstream

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from tests.tp_collective_test_utils import TPCollectiveMock
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", False)
    with pytest.raises(ValueError, match="TPU_ATTN_MOE_OVERLAP=1"):
        ours._maybe_configure_mtp_sharded_layers(
            SimpleNamespace(
                model=SimpleNamespace(layers=[]),
                config=SimpleNamespace(hidden_size=4),
            ),
            SimpleNamespace(),
        )

    tp = 2
    t = 8
    h = 4
    torch.manual_seed(0)
    full_embed = torch.randn(t, h)
    embed_parts = [torch.randn(t, h)]
    embed_parts.append(full_embed - embed_parts[0])
    hidden = torch.randn(t, h)
    w_fc_f32 = torch.randn(2 * h, h)  # [2H, H]
    w_fc_fp8 = w_fc_f32.to(torch.float8_e4m3fn)
    s_fc = torch.linspace(0.5, 1.5, h, dtype=torch.float32)
    w_fc_eff = w_fc_fp8.float() * s_fc[None, :]
    mock = TPCollectiveMock(tp)
    events: list[tuple] = []

    class FakeEmbed:
        tp_size = tp
        parallel_group = None
        reduce_results = True

        def __call__(self, ids):
            if not self.reduce_results:
                rank = mock.rank.value
                if rank == 0:
                    events.append(("embed_partial",))
                return embed_parts[rank][: ids.shape[0]]
            return full_embed[: ids.shape[0]]

    class FakeFC:
        tp_size = tp
        gather_output = True
        skip_bias_add = False
        bias = None
        quant_method = SimpleNamespace(
            w8a16_max_rows=32,
            apply=lambda _mod, x, _bias: (x @ w_fc_eff)[:, : h // tp],
        )

        def __init__(self, rank: int, *, use_fp8: bool = True):
            if use_fp8:
                sl = slice(rank * (h // tp), (rank + 1) * (h // tp))
                self.weight = w_fc_fp8[:, sl]
                self.weight_scale = s_fc[sl]

        def __call__(self, x):
            return x @ w_fc_eff

    class FakeLayer:
        use_attn_reduce_scatter_for_moe = False
        uses_sharded_residual = True
        fp8_overlap_min_tokens = 4
        mlp = SimpleNamespace(tp_size=tp)

        def __call__(self, *, positions, hidden_states, residual, **kwargs):
            if mock.rank.value == 0:
                events.append(
                    (
                        "layer",
                        tuple(hidden_states.shape),
                        bool(kwargs.get("_tpu_sharded_input")),
                    )
                )
            return hidden_states * 2.0, hidden_states

    def _mock_rs(x, dim=0):
        if mock.rank.value == 0:
            events.append(("rs_dim0", tuple(x.shape), dim))
        return mock.reduce_scatter(x, dim=dim)

    def _mock_ag(x, dim=-1):
        if mock.rank.value == 0:
            events.append(("ag", dim, tuple(x.shape)))
        return mock.all_gather(x, dim=dim)

    def _mock_exit_ag(x, _aux, n):
        if mock.rank.value == 0:
            events.append(("exit_ag", tuple(x.shape), n))
        return mock.all_gather(x, dim=0)[:n], []

    monkeypatch.setattr(
        ours,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    monkeypatch.setattr(ours, "tensor_model_parallel_reduce_scatter", _mock_rs)
    monkeypatch.setattr(ours, "tensor_model_parallel_all_gather", _mock_ag)

    def _fake_qmm(x, w_q, w_s, w8a16_max_rows=0):
        if mock.rank.value == 0:
            events.append(
                (
                    "qmm",
                    tuple(x.shape),
                    tuple(w_q.shape),
                    tuple(w_s.shape),
                    w8a16_max_rows,
                )
            )
        return x @ (w_q.float() * w_s[None, :])

    import vllm_torchtpu.layers.adapter.linear_common as linear_common

    monkeypatch.setattr(linear_common, "quantized_matmul", _fake_qmm)
    monkeypatch.setattr(ours, "all_gather_sharded_stream", _mock_exit_ag)
    monkeypatch.setattr(
        ours,
        "sequence_parallel_chunk",
        lambda x: x.chunk(tp, dim=0)[mock.rank.value],
    )
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)

    def _make_predictor(rank: int, *, use_fp8: bool):
        embed_mod = FakeEmbed()
        return SimpleNamespace(
            embed_tokens=embed_mod,
            embed_input_ids=embed_mod,
            pre_fc_norm_embedding=lambda x: x,
            pre_fc_norm_hidden=lambda x: x,
            fc=FakeFC(rank, use_fp8=use_fp8),
            num_mtp_layers=1,
            layers=[FakeLayer()],
            norm=lambda h_, r_: (h_ + r_, None),
        )

    # Below min_tokens: stays on unsharded baseline path.
    events.clear()
    preds_small = [_make_predictor(r, use_fp8=True) for r in range(tp)]
    outs_small = _run_tp_threads(
        tp,
        lambda r: upstream.Qwen3_5MultiTokenPredictor.forward(
            preds_small[r],
            input_ids=torch.zeros(2, dtype=torch.long),
            positions=torch.arange(2),
            hidden_states=hidden[:2],
        ),
        mock,
    )
    assert events == [("layer", (2, h), False)]
    assert outs_small[0].shape == (2, h)

    # At/above min_tokens: FP8 weight+scale AG + local qmm + exact full-tensor parity.
    events.clear()
    preds_sharded = [_make_predictor(r, use_fp8=True) for r in range(tp)]
    outs_sharded = _run_tp_threads(
        tp,
        lambda r: upstream.Qwen3_5MultiTokenPredictor.forward(
            preds_sharded[r],
            input_ids=torch.zeros(t, dtype=torch.long),
            positions=torch.arange(t),
            hidden_states=hidden,
        ),
        mock,
    )
    assert events == [
        ("embed_partial",),
        ("rs_dim0", (t, h), 0),
        ("ag", -1, (2 * h, h // tp)),
        ("ag", 0, (h // tp,)),
        ("qmm", (t // tp, 2 * h), (2 * h, h), (h,), 32),
        ("layer", (t // tp, h), True),
        ("exit_ag", (t // tp, h), t),
    ]
    assert all(p.embed_tokens.reduce_results is True for p in preds_sharded)

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", False)
    mock.rank.value = 0
    out_base = upstream.Qwen3_5MultiTokenPredictor.forward(
        preds_sharded[0],
        input_ids=torch.zeros(t, dtype=torch.long),
        positions=torch.arange(t),
        hidden_states=hidden,
    )
    for out_rank in outs_sharded:
        assert torch.allclose(out_rank, out_base, atol=1e-5, rtol=1e-5)

    # Non-FP8 fallback: gather embeds_loc, run self.fc, sequence_parallel_chunk.
    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    preds_fallback = [_make_predictor(r, use_fp8=False) for r in range(tp)]
    events.clear()
    outs_fallback = _run_tp_threads(
        tp,
        lambda r: upstream.Qwen3_5MultiTokenPredictor.forward(
            preds_fallback[r],
            input_ids=torch.zeros(t, dtype=torch.long),
            positions=torch.arange(t),
            hidden_states=hidden,
        ),
        mock,
    )
    assert events == [
        ("embed_partial",),
        ("rs_dim0", (t, h), 0),
        ("exit_ag", (t // tp, h), t),
        ("layer", (t // tp, h), True),
        ("exit_ag", (t // tp, h), t),
    ]
    for out_rank in outs_fallback:
        assert torch.allclose(out_rank, out_base, atol=1e-5, rtol=1e-5)


def test_mtp_sharded_collectives_allows_tp32_and_warns_on_sparsecore_offload(
    monkeypatch, caplog
):
    """TP=32 is configured normally; LIBTPU_INIT_ARGS SparseCore offload warns."""
    import logging
    from types import SimpleNamespace

    import torch

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm import qwen3_5_patch
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert "TPU_ATTN_MOE_OVERLAP" in TpuPlatform.additional_env_vars
    assert "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER" in TpuPlatform.additional_env_vars
    assert "TPU_MTP_SHARDED_COLLECTIVES" in TpuPlatform.additional_env_vars

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)
    monkeypatch.setattr(
        qwen3_5_patch.Qwen3_5DecoderLayer, "forward", qwen3_5_patch._overlap_forward
    )

    layer = SimpleNamespace(
        uses_sharded_residual=False,
        fp8_overlap_min_tokens=None,
        mlp=SimpleNamespace(tp_size=32),
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(layers=[layer], embed_tokens=SimpleNamespace(tp_size=32)),
        config=SimpleNamespace(hidden_size=4096),
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(tensor_parallel_size=32),
    )

    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
    )
    with caplog.at_level(logging.WARNING, logger=ours.logger.name):
        assert ours._maybe_configure_mtp_sharded_layers(draft, vllm_cfg) is True
    assert not any("SparseCore" in r.message for r in caplog.records)
    assert draft._mtp_sharded_collectives_enabled is True
    assert layer.uses_sharded_residual is True

    caplog.clear()
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_sparse_core_collective_offload_all_gather=true",
    )
    with caplog.at_level(logging.WARNING, logger=ours.logger.name):
        assert ours._maybe_configure_mtp_sharded_layers(draft, vllm_cfg) is True
    assert any("SparseCore collective offload" in r.message for r in caplog.records)


def test_dense_qwen35_mtp_and_unpatched_layer_rejected(monkeypatch):
    """Dense Qwen3_5MTP and unpatched Qwen3_5DecoderLayer raise clearly."""
    from types import SimpleNamespace

    import pytest

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm import qwen3_5_patch

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)

    with pytest.raises(ValueError, match="Qwen3_5MoeMTP"):
        Qwen3_5MTP(vllm_config=SimpleNamespace())

    dense_stub = Qwen3_5MTP.__new__(Qwen3_5MTP)
    with pytest.raises(ValueError, match="Qwen3_5MoeMTP"):
        ours._maybe_configure_mtp_sharded_layers(dense_stub, SimpleNamespace())

    monkeypatch.setattr(
        qwen3_5_patch.Qwen3_5DecoderLayer, "forward", lambda self, *a, **kw: None
    )
    moe_stub = Qwen3_5MoeMTP.__new__(Qwen3_5MoeMTP)
    with pytest.raises(RuntimeError, match="_overlap_forward"):
        ours._maybe_configure_mtp_sharded_layers(moe_stub, SimpleNamespace())


def test_vocab_parallel_embedding_dense_embed_and_reduce_results(monkeypatch):
    """VocabParallelEmbedding honors reduce_results=False, isinstance, and zeroing."""
    import torch
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    import vllm_torchtpu
    from vllm_torchtpu.layers.adapter.custom_ops import dense_vocab_embed_op

    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()

    calls = []

    def fake_dense_op(weight, flat_ids):
        calls.append((weight.shape, tuple(flat_ids.shape), flat_ids.dtype))
        return weight[flat_ids]

    monkeypatch.setattr(dense_vocab_embed_op, "_DENSE_VOCAB_EMBED_OP", fake_dense_op)

    class SubclassedUnquantizedMethod(UnquantizedEmbeddingMethod):
        pass

    class FakeUnrelatedMethod:
        def __init__(self):
            self.fallback_calls = 0

        def embedding(self, mod, ids):
            self.fallback_calls += 1
            return mod.weight[ids]

    FakeUnrelatedMethod.__name__ = "UnquantizedEmbeddingMethod"

    w = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4) + 1.0

    class FakeTPUDevice:
        type = "tpu"

    class FakeTensorProxy:
        def __init__(self, inner):
            self._t = inner
            self.device = FakeTPUDevice()
            self.ndim = inner.ndim
            self.dtype = inner.dtype
            self.shape = inner.shape

        def __getitem__(self, idx):
            return self._t[idx]

    class FakeEmbed:
        tp_size = 2
        reduce_results = False
        quant_method = SubclassedUnquantizedMethod()
        weight = FakeTensorProxy(w)
        shard_indices = type(
            "Idx",
            (),
            dict(
                org_vocab_start_index=4,
                org_vocab_end_index=8,
                num_org_vocab_padding=0,
                added_vocab_start_index=8,
                added_vocab_end_index=8,
            ),
        )()

    emb = FakeEmbed()
    ids = torch.tensor([1, 5, 9, 6])  # 1 and 9 are out-of-shard; 5->1, 6->2.
    out = vpe.VocabParallelEmbedding.forward(emb, ids)
    assert calls == [((4, 4), (4,), torch.int32)]
    expected = torch.zeros(4, 4, dtype=torch.bfloat16)
    expected[1] = w[1]
    expected[3] = w[2]
    assert torch.equal(out, expected)

    # Same __name__ but not an UnquantizedEmbeddingMethod subclass falls back.
    calls.clear()
    emb.quant_method = FakeUnrelatedMethod()
    out_fb = vpe.VocabParallelEmbedding.forward(emb, ids)
    assert calls == []
    assert emb.quant_method.fallback_calls == 1
    assert torch.equal(out_fb, expected)


@pytest.mark.tpu_test
def test_dense_vocab_embed_op_and_out_of_shard_zeroing_on_tpu():
    """pallas::dense_vocab_embed matches w[ids] and zeros out-of-shard IDs."""
    import torch
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    import vllm_torchtpu
    from vllm_torchtpu.layers.adapter.custom_ops.dense_vocab_embed_op import (
        get_dense_vocab_embed_op,
    )

    device = torch.device("tpu")
    op = get_dense_vocab_embed_op()
    w = torch.randn(16, 8, dtype=torch.bfloat16, device=device)
    ids = torch.tensor([0, 3, 7, 15], dtype=torch.int32, device=device)
    assert torch.equal(op(w, ids).cpu(), w[ids.long()].cpu())

    vllm_torchtpu._patch_vllm_vocab_parallel_embedding()
    emb = vpe.VocabParallelEmbedding.__new__(vpe.VocabParallelEmbedding)
    torch.nn.Module.__init__(emb)
    emb.tp_size = 2
    emb.reduce_results = False
    emb.quant_method = vpe.UnquantizedEmbeddingMethod()
    emb.weight = torch.nn.Parameter(w, requires_grad=False)
    from types import SimpleNamespace

    emb.shard_indices = SimpleNamespace(
        org_vocab_start_index=16,
        org_vocab_end_index=32,
        num_org_vocab_padding=0,
        added_vocab_start_index=32,
        added_vocab_end_index=32,
    )
    emb.org_vocab_start_index = torch.tensor(16, device=device)
    emb.org_vocab_end_index = torch.tensor(32, device=device)
    emb.num_org_vocab_padding = torch.tensor(0, device=device)
    emb.added_vocab_start_index = torch.tensor(32, device=device)
    emb.added_vocab_end_index = torch.tensor(32, device=device)

    all_ids = torch.tensor([2, 17, 35, 31], dtype=torch.int64, device=device)
    out = vpe.VocabParallelEmbedding.forward(emb, all_ids).cpu()
    expected = torch.zeros(4, 8, dtype=torch.bfloat16)
    expected[1] = w[1].cpu()
    expected[3] = w[15].cpu()
    assert torch.equal(out, expected)


def test_shape_variants_use_session_isolated():
    from vllm_torchtpu.compilation import shape_variants

    sess = shape_variants.BucketExecutables()
    assert not shape_variants.in_warmup()
    assert shape_variants.aot_cache_tag() is None
    with shape_variants.use_session(sess):
        assert shape_variants.in_warmup()
        assert shape_variants.aot_cache_tag() == "trace0"
        sess.traces += 1
        assert shape_variants.aot_cache_tag() == "trace1"
    assert not shape_variants.in_warmup()
    assert shape_variants.aot_cache_tag() is None


def test_eagle3_proposer_draft_sv_session_gating_and_dispatch(monkeypatch):
    """load_model gates _draft_sv_session and _run_draft_model retraces/calls it."""
    import contextlib
    from types import SimpleNamespace

    import pytest
    import torch

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.spec_decode import eagle3 as eagle3_mod

    # 1. load_model session gating.
    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(
        eagle3_mod, "get_layers_from_vllm_config", lambda *_a, **_kw: {}
    )
    monkeypatch.setattr(eagle3_mod, "maybe_share_embeddings", lambda *_a, **_kw: None)
    monkeypatch.setattr(eagle3_mod, "maybe_share_lm_head", lambda *_a, **_kw: None)

    def _make_load_proposer(draft_obj):
        proposer = eagle3_mod.Eagle3Proposer.__new__(eagle3_mod.Eagle3Proposer)
        proposer.vllm_config = SimpleNamespace()
        proposer.runner = SimpleNamespace(_mtp_prefill_only=False)
        proposer.speculative_config = SimpleNamespace(method="mtp")
        proposer._draft_tp_matches_target = True
        proposer._draft_replicated = False
        proposer._draft_sv_session = None
        proposer.draft_model = None
        proposer.draft_vllm_config = SimpleNamespace()
        proposer._load_draft_model = lambda _t: setattr(
            proposer, "draft_model", draft_obj
        )
        proposer._validate_dsa_draft = lambda *_a: None
        proposer._resolve_draft_greedy_owner = lambda: None
        proposer._setup_gemma4_kv_sharing = lambda *_a: None
        proposer._validate_mtp_layer_count = lambda: None
        proposer._init_mtp_index_sharing = lambda: None
        proposer._build_mtp_fused_loop = lambda: None
        proposer._share_mtp_indices = False
        proposer._draft_kv_shared = False
        return proposer

    enabled_draft = SimpleNamespace(_mtp_sharded_collectives_enabled=True)
    p_enabled = _make_load_proposer(enabled_draft)
    p_enabled.load_model(target_model=SimpleNamespace())
    assert isinstance(p_enabled._draft_sv_session, shape_variants.BucketExecutables)

    skipped_moe_draft = Qwen3_5MoeMTP.__new__(Qwen3_5MoeMTP)
    skipped_moe_draft._mtp_sharded_collectives_enabled = False
    p_skipped = _make_load_proposer(skipped_moe_draft)
    p_skipped.load_model(target_model=SimpleNamespace())
    assert p_skipped._draft_sv_session is None

    other_draft = SimpleNamespace(_mtp_sharded_collectives_enabled=False)
    p_other = _make_load_proposer(other_draft)
    with pytest.raises(ValueError, match="Qwen3_5MoeMTP"):
        p_other.load_model(target_model=SimpleNamespace())

    # 2. _run_draft_model session dispatch & refused-bucket retrace.
    num_tokens = 8
    sess = shape_variants.BucketExecutables()
    sess.refused = {num_tokens}

    observed_tags: list[str | None] = []
    retrace_calls: list[tuple[object, object, int | None]] = []

    def fake_draft_model(**kwargs):
        observed_tags.append(shape_variants.aot_cache_tag())
        return kwargs["hidden_states"], kwargs["hidden_states"]

    def fake_retrace(model, vllm_config, size=None):
        retrace_calls.append((model, vllm_config, size))
        sess.traces += 1
        sess.refused.clear()

    monkeypatch.setattr(shape_variants, "retrace", fake_retrace)
    monkeypatch.setattr(
        eagle3_mod, "set_model_tag", lambda *_a: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        eagle3_mod,
        "set_forward_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        eagle3_mod,
        "set_vllm_model_wrapper_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )

    proposer = eagle3_mod.Eagle3Proposer.__new__(eagle3_mod.Eagle3Proposer)
    proposer.speculative_config = SimpleNamespace(method="mtp")
    proposer.draft_model = fake_draft_model
    proposer.draft_vllm_config = SimpleNamespace()
    proposer.runner = SimpleNamespace(
        mesh=None, _dp_num_tokens_across_dp=lambda n: None
    )
    proposer._mtp_loop_model = None
    proposer._mtp_loop_model_warm = True
    proposer._draft_sv_session = sess
    proposer._draft_model_for_step = lambda _step: fake_draft_model
    proposer._draft_moe_ctx = lambda: contextlib.nullcontext()
    proposer._unwrap_model_out = lambda out: out

    h = torch.randn(num_tokens, 4)
    out = proposer._run_draft_model(
        torch.zeros(num_tokens, dtype=torch.long),
        torch.arange(num_tokens),
        h,
        step_idx=0,
        attn_metadata={},
    )
    assert retrace_calls == [(fake_draft_model, proposer.draft_vllm_config, num_tokens)]
    assert observed_tags == ["trace1"]
    assert torch.equal(out[0], h)

    # Inside shape_variants.warmup(), the plain call path runs without retrace.
    retrace_calls.clear()
    observed_tags.clear()
    sess.refused = {num_tokens}
    with shape_variants.warmup():
        proposer._run_draft_model(
            torch.zeros(num_tokens, dtype=torch.long),
            torch.arange(num_tokens),
            h,
            step_idx=0,
            attn_metadata={},
        )
    assert retrace_calls == []
    assert observed_tags == ["trace0"]


def test_maybe_configure_mtp_sharded_layers_reads_text_config_hidden_size(
    monkeypatch,
):
    """MoE wrapper configs expose hidden_size via get_text_config(), not top level."""
    from types import SimpleNamespace

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm import qwen3_5_patch

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)
    monkeypatch.setattr(
        qwen3_5_patch.Qwen3_5DecoderLayer, "forward", qwen3_5_patch._overlap_forward
    )

    recorded: list[int | None] = []
    monkeypatch.setattr(
        ours.qwen3_5_patch,
        "configure_sharded_residual_layers",
        lambda layers, vllm_config, *, hidden_size=None: recorded.append(hidden_size),
    )

    moe_cfg = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=4096),
        get_text_config=lambda: SimpleNamespace(hidden_size=4096),
    )
    ours._maybe_configure_mtp_sharded_layers(
        SimpleNamespace(
            model=SimpleNamespace(layers=[], embed_tokens=SimpleNamespace(tp_size=8)),
            config=moe_cfg,
        ),
        SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=8)),
    )
    assert recorded == [4096]


def test_mtp_inputs_embeds_fallback_allgathers_sharded_residual(monkeypatch):
    """inputs_embeds fallback still all-gathers sharded layer outputs."""
    from types import SimpleNamespace

    import torch
    from vllm.model_executor.models import qwen3_5_mtp as upstream

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from tests.tp_collective_test_utils import TPCollectiveMock
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)
    monkeypatch.setattr(
        ours,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )

    tp, t, h = 2, 8, 4
    mock = TPCollectiveMock(tp)
    gathered: list[tuple[tuple[int, ...], int]] = []
    monkeypatch.setattr(
        ours,
        "all_gather_sharded_stream",
        lambda x, _aux, n: (
            gathered.append((tuple(x.shape), n)) if mock.rank.value == 0 else None,
            (mock.all_gather(x, dim=0)[:n], []),
        )[1],
    )

    class Layer:
        use_attn_reduce_scatter_for_moe = False
        uses_sharded_residual = True
        fp8_overlap_min_tokens = 4
        mlp = SimpleNamespace(tp_size=tp)

        def __call__(self, *, positions, hidden_states, residual, **kwargs):
            assert not kwargs.get("_tpu_sharded_input")
            assert residual is None
            sl = slice(mock.rank.value * (t // tp), (mock.rank.value + 1) * (t // tp))
            return hidden_states[sl] * 2.0, hidden_states[sl]

    inputs_embeds = torch.arange(t * h, dtype=torch.float32).reshape(t, h) + 1.0
    hidden_states = torch.arange(t * h, dtype=torch.float32).reshape(t, h) * 0.5
    predictor = SimpleNamespace(
        embed_tokens=SimpleNamespace(tp_size=tp, parallel_group=object()),
        embed_input_ids=lambda ids: None,
        pre_fc_norm_embedding=lambda x: x,
        pre_fc_norm_hidden=lambda x: x,
        fc=lambda x: x[:, :h] + x[:, h:],
        num_mtp_layers=1,
        layers=[Layer()],
        norm=lambda h_, r_: (h_ + r_, None),
    )
    outs = _run_tp_threads(
        tp,
        lambda _r: upstream.Qwen3_5MultiTokenPredictor.forward(
            predictor,
            input_ids=None,
            positions=torch.arange(t),
            hidden_states=hidden_states,
            inputs_embeds=inputs_embeds,
        ),
        mock,
    )
    expected = (inputs_embeds + hidden_states) * 3.0
    assert gathered == [((t // tp, h), t)]
    for out in outs:
        assert torch.equal(out, expected)
