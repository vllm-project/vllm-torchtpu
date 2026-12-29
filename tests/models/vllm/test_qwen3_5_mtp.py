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


def test_mtp_sharded_collectives_parity_and_guards(monkeypatch):
    """TPU_MTP_SHARDED_COLLECTIVES keeps [T//tp, H] end-to-end with parity."""
    from types import SimpleNamespace

    import pytest
    import torch
    from vllm.model_executor.models import qwen3_5_mtp as upstream

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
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
    events = []

    class FakeEmbed:
        tp_size = tp
        parallel_group = None
        reduce_results = True

        def __call__(self, ids):
            if not self.reduce_results:
                events.append(("embed_partial",))
                return embed_parts[0][: ids.shape[0]]
            return full_embed[: ids.shape[0]]

    class FakeFC:
        tp_size = tp
        gather_output = True
        skip_bias_add = False
        bias = None
        quant_method = SimpleNamespace(
            w8a16_max_rows=32,
            apply=lambda _mod, x, _bias: (
                events.append(("fc_local", tuple(x.shape))),
                (x @ w_fc_eff)[:, : h // tp],
            )[1],
        )

        def __init__(self, *, use_fp8: bool = True):
            if use_fp8:
                self.weight = w_fc_fp8[:, : h // tp]
                self.weight_scale = s_fc[: h // tp]

        def __call__(self, x):
            return x @ w_fc_eff

    class FakeLayer:
        use_attn_reduce_scatter_for_moe = False
        uses_sharded_residual = True
        fp8_overlap_min_tokens = 4
        mlp = SimpleNamespace(tp_size=tp)

        def __call__(self, *, positions, hidden_states, residual, **kwargs):
            events.append(
                (
                    "layer",
                    tuple(hidden_states.shape),
                    bool(kwargs.get("_tpu_sharded_input")),
                )
            )
            return hidden_states * 2.0, hidden_states

    embed_mod = FakeEmbed()
    monkeypatch.setattr(
        ours,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    monkeypatch.setattr(
        ours,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim=0: (
            events.append(("rs_dim0", tuple(x.shape), dim)),
            full_embed[: x.shape[0] // tp]
            if x.shape[0] == t
            else x[: x.shape[0] // tp],
        )[1],
    )

    def _fake_tp_ag(x, dim=-1):
        events.append(("ag", dim, tuple(x.shape)))
        if x.ndim == 2 and x.dtype == torch.int8 and x.shape == (2 * h, h // tp):
            # Multi-rank weight shard gather: rank 0 has [:h//tp], rank 1 has [h//tp:].
            return torch.cat([x, w_fc_fp8[:, h // tp :].view(torch.int8)], dim=dim)
        if x.ndim == 1 and x.dtype == torch.float32 and x.shape == (h // tp,):
            assert dim == 0
            return torch.cat([x, s_fc[h // tp :]], dim=0)
        raise AssertionError(
            f"Unexpected all_gather: shape={tuple(x.shape)} dtype={x.dtype} dim={dim}"
        )

    monkeypatch.setattr(ours, "tensor_model_parallel_all_gather", _fake_tp_ag)

    def _fake_qmm(x, w_q, w_s, w8a16_max_rows=0):
        events.append(
            ("qmm", tuple(x.shape), tuple(w_q.shape), tuple(w_s.shape), w8a16_max_rows)
        )
        return x @ (w_q.float() * w_s[None, :])

    import vllm_torchtpu.layers.adapter.linear_common as linear_common

    monkeypatch.setattr(linear_common, "quantized_matmul", _fake_qmm)
    monkeypatch.setattr(
        ours,
        "all_gather_sharded_stream",
        lambda x, aux, n: (
            events.append(("exit_ag", tuple(x.shape), n)),
            (
                torch.cat([x, full_embed[t // tp :]], dim=0)[:n]
                if x.shape == (t // tp, h) and events[-1][0] == "exit_ag"
                else torch.cat([x, x], dim=0)[:n],
                [],
            ),
        )[1],
    )
    monkeypatch.setattr(
        ours,
        "sequence_parallel_chunk",
        lambda x: x[: x.shape[0] // tp],
    )
    monkeypatch.setattr(shape_variants, "can_branch_on_token_count", lambda: True)

    predictor = SimpleNamespace(
        embed_tokens=embed_mod,
        embed_input_ids=embed_mod,
        pre_fc_norm_embedding=lambda x: x,
        pre_fc_norm_hidden=lambda x: x,
        fc=FakeFC(use_fp8=True),
        num_mtp_layers=1,
        layers=[FakeLayer()],
        norm=lambda h_, r_: (h_ + r_, None),
    )

    # Below min_tokens: stays on unsharded baseline path.
    events.clear()
    out_small = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        hidden_states=hidden[:2],
    )
    assert events == [("layer", (2, h), False)]
    assert out_small.shape == (2, h)

    # At/above min_tokens: FP8 weight+scale AG + local qmm + exact rank-0 slice parity.
    events.clear()
    out_sharded = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(t, dtype=torch.long),
        positions=torch.arange(t),
        hidden_states=hidden,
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
    assert embed_mod.reduce_results is True

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", False)
    out_base = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(t, dtype=torch.long),
        positions=torch.arange(t),
        hidden_states=hidden,
    )
    assert torch.allclose(
        out_sharded[: t // tp], out_base[: t // tp], atol=1e-5, rtol=1e-5
    )

    # Non-FP8 fallback: gather embeds_loc, run self.fc, sequence_parallel_chunk.
    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    predictor.fc = FakeFC(use_fp8=False)
    events.clear()
    out_fallback = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(t, dtype=torch.long),
        positions=torch.arange(t),
        hidden_states=hidden,
    )
    assert events == [
        ("embed_partial",),
        ("rs_dim0", (t, h), 0),
        ("exit_ag", (t // tp, h), t),
        ("layer", (t // tp, h), True),
        ("exit_ag", (t // tp, h), t),
    ]
    assert torch.allclose(
        out_fallback[: t // tp], out_base[: t // tp], atol=1e-5, rtol=1e-5
    )


def test_mtp_sharded_collectives_skipped_at_tp32(monkeypatch):
    """At TP >= 32, sharded MTP setup and forward skip to avoid trace mismatch."""
    from types import SimpleNamespace

    import torch
    from vllm.model_executor.models import qwen3_5_mtp as upstream

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)

    called_config = []
    monkeypatch.setattr(
        ours.qwen3_5_patch,
        "configure_sharded_residual_layers",
        lambda *args, **kwargs: called_config.append(True),
    )
    ours._maybe_configure_mtp_sharded_layers(
        SimpleNamespace(
            model=SimpleNamespace(layers=[], embed_tokens=SimpleNamespace(tp_size=32)),
            config=SimpleNamespace(hidden_size=4),
        ),
        SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=32)),
    )
    assert called_config == []

    monkeypatch.setattr(
        ours,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    events = []

    class Layer:
        use_attn_reduce_scatter_for_moe = False
        uses_sharded_residual = True
        mlp = SimpleNamespace(tp_size=32)

        def __call__(self, *, positions, hidden_states, residual, **kwargs):
            events.append(bool(kwargs.get("_tpu_sharded_input", False)))
            return hidden_states, residual

    predictor = SimpleNamespace(
        embed_tokens=SimpleNamespace(tp_size=32, parallel_group=None),
        embed_input_ids=lambda ids: torch.ones(ids.shape[0], 4),
        pre_fc_norm_embedding=lambda x: x,
        pre_fc_norm_hidden=lambda x: x,
        fc=SimpleNamespace(
            tp_size=32,
            gather_output=True,
            quant_method=object(),
            __call__=lambda self, x: x[:, :4],
        ),
        num_mtp_layers=1,
        layers=[Layer()],
        norm=lambda h_, r_: (h_, None),
    )
    predictor.fc = lambda x: x[:, :4]
    predictor.fc.tp_size = 32
    predictor.fc.gather_output = True
    predictor.fc.quant_method = object()
    out = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=torch.zeros(4, dtype=torch.long),
        positions=torch.arange(4),
        hidden_states=torch.ones(4, 4),
    )
    assert events == [False]
    assert out.shape == (4, 4)


def test_vocab_parallel_embedding_dense_embed_and_reduce_results(monkeypatch):
    """VocabParallelEmbedding honors reduce_results=False and dispatches dense op."""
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

    class FakeTPUWeight(torch.Tensor):
        pass

    w = torch.randn(8, 4, dtype=torch.bfloat16)

    class FakeEmbed:
        tp_size = 2
        reduce_results = False
        quant_method = UnquantizedEmbeddingMethod()
        weight = w
        shard_indices = type(
            "Idx",
            (),
            dict(
                org_vocab_start_index=0,
                org_vocab_end_index=8,
                num_org_vocab_padding=0,
                added_vocab_start_index=8,
                added_vocab_end_index=8,
            ),
        )()

    # Override weight.device property cleanly with a lightweight proxy object.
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

    emb = FakeEmbed()
    emb.weight = FakeTensorProxy(w)
    out = vpe.VocabParallelEmbedding.forward(emb, torch.tensor([1, 3]))
    assert calls == [((8, 4), (2,), torch.int32)]
    assert torch.equal(out, w[torch.tensor([1, 3])])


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


def test_maybe_configure_mtp_sharded_layers_reads_text_config_hidden_size(
    monkeypatch,
):
    """MoE wrapper configs expose hidden_size via get_text_config(), not top level."""
    from types import SimpleNamespace

    import vllm_torchtpu.models.vllm.qwen3_5_mtp as ours
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_MTP_SHARDED_COLLECTIVES", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP", True)
    monkeypatch.setattr(envs, "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER", True)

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
    gathered: list[tuple[tuple[int, ...], int]] = []
    monkeypatch.setattr(
        ours,
        "all_gather_sharded_stream",
        lambda x, aux, n: (
            gathered.append((tuple(x.shape), n)),
            (torch.cat([x, x], dim=0)[:n], []),
        )[1],
    )

    class Layer:
        use_attn_reduce_scatter_for_moe = False
        uses_sharded_residual = True
        fp8_overlap_min_tokens = 4
        mlp = SimpleNamespace(tp_size=tp)

        def __call__(self, *, positions, hidden_states, residual, **kwargs):
            return hidden_states[: t // tp], hidden_states[: t // tp]

    predictor = SimpleNamespace(
        embed_tokens=SimpleNamespace(tp_size=tp, parallel_group=object()),
        embed_input_ids=lambda ids: None,
        pre_fc_norm_embedding=lambda x: x,
        pre_fc_norm_hidden=lambda x: x,
        fc=lambda x: x[:, :h],
        num_mtp_layers=1,
        layers=[Layer()],
        norm=lambda h_, r_: (h_, None),
    )
    out = upstream.Qwen3_5MultiTokenPredictor.forward(
        predictor,
        input_ids=None,
        positions=torch.arange(t),
        hidden_states=torch.ones(t, h),
        inputs_embeds=torch.ones(t, h),
    )
    assert gathered == [((t // tp, h), t)]
    assert out.shape == (t, h)
