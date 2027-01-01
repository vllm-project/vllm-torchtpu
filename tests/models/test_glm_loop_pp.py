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
"""GLM Loop PP4 admission, stage placement and CPU forward parity."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.compilation import CompilationMode
from vllm.sequence import IntermediateTensors

from scripts.glm54_bench.prepare import build_config
from vllm_torchtpu.models.glm_loop.config import GlmLoopTextConfig
from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig
from vllm_torchtpu.models.vllm.glm_loop import model
from vllm_torchtpu.models.vllm.glm_loop.layout import expand_glm_loop_config


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4,8,2")
    monkeypatch.setenv("TPU_PP_HANDOFF_DEPTH", "2")
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "0")
    monkeypatch.setenv("TPU_PRECOMPILE_PEER_REPLAY", "0")
    monkeypatch.setenv("TPU_MOE_SEQUENCE_PARALLEL", "0")
    hf = GlmLoopTextConfig(**build_config())
    expand_glm_loop_config(hf)
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(hf_text_config=hf),
        load_config=SimpleNamespace(load_format="dummy"),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=4,
            tensor_parallel_size=1,
            data_parallel_size=2,
            data_parallel_size_local=2,
            enable_expert_parallel=True,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            nnodes=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=1024,
            enable_chunked_prefill=True,
            async_scheduling=False,
        ),
        speculative_config=None,
        kv_transfer_config=None,
    )


def test_folded_pp4_and_unrestricted_single_stage(config) -> None:
    TPUGlmLoopConfig.verify_and_update_config(config)
    config.parallel_config.pipeline_parallel_size = 1
    config.speculative_config = SimpleNamespace(method="mtp")
    config.load_config.load_format = "auto"
    TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("parallel_config.pipeline_parallel_size", 2),
        ("parallel_config.data_parallel_size", 4),
        ("parallel_config.data_parallel_size_local", 1),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.enable_expert_parallel", False),
        ("parallel_config.decode_context_parallel_size", 2),
        ("parallel_config.prefill_context_parallel_size", 2),
        ("parallel_config.nnodes", 2),
        ("model_config.hf_text_config.loop_cycles", 3),
        ("model_config.hf_text_config.index_topk_pattern", "F" * 18),
        ("model_config.hf_text_config.num_hidden_layers", 12),
        ("model_config.hf_text_config.index_topk", 1024),
        ("model_config.hf_text_config.loop_swa_window", 256),
        ("load_config.load_format", "auto"),
        ("scheduler_config.async_scheduling", True),
        ("scheduler_config.enable_chunked_prefill", False),
        ("scheduler_config.max_num_batched_tokens", 2048),
        ("speculative_config", SimpleNamespace(method="mtp")),
        ("kv_transfer_config", object()),
    ],
)
def test_refuse_other_pipelines(config, key: str, value: object) -> None:
    *path, field = key.split(".")
    target = config
    for part in path:
        target = getattr(target, part)
    setattr(target, field, value)
    with pytest.raises(NotImplementedError, match="GLM Loop"):
        TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    "name,value",
    [("TPU_PP_HANDOFF_DEPTH", "3"), ("VLLM_PP_LAYER_PARTITION", "4,5,5,4")],
)
def test_refuse_invalid_handoff(config, name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        TPUGlmLoopConfig.verify_and_update_config(config)


@pytest.mark.parametrize(
    "name", ["TPU_PRECOMPILE_PEER_REPLAY", "TPU_PARALLEL_PRECOMPILE"]
)
def test_refuse_out_of_order_precompile(
    config, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "1")
    with pytest.raises(NotImplementedError, match="matching forward order"):
        TPUGlmLoopConfig.verify_and_update_config(config)


def test_full_pp4(config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "26,28,28,24")
    hf = GlmLoopTextConfig(**build_config(full=True))
    expand_glm_loop_config(hf)
    config.model_config.hf_text_config = hf
    config.load_config.load_format = "auto"
    config.parallel_config.data_parallel_size = 4
    TPUGlmLoopConfig.verify_and_update_config(config)
    pattern = hf.index_topk_pattern
    for i in (0, 26, 82):
        hf.index_topk_pattern = pattern[:i] + "S" + pattern[i + 1 :]
        with pytest.raises(NotImplementedError, match="full indexers"):
            TPUGlmLoopConfig.verify_and_update_config(config)


class _Norm(nn.Module):
    def forward(self, x, residual=None):
        if residual is None:
            return x
        return x + residual, x + residual


class _Attention(nn.Module):
    def __init__(self, *, topk_indices_buffer, anchor=False, **kwargs):
        super().__init__()
        self.table = topk_indices_buffer
        self.anchor = anchor

    def forward(self, positions, hidden, *args):
        rows = self.table[: hidden.shape[0]]
        if self.anchor:
            rows.copy_(positions[:, None] + self.anchor)
        return rows[:, :1].float() / 100


class _Source(model.GlmLoopLaterCycleDecoderLayer):
    def __init__(self, *, config, prefix, topk_indices_buffer, **kwargs):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.routed_scaling_factor = 1.0
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.self_attn = _Attention(
            topk_indices_buffer=topk_indices_buffer,
            anchor=self.layer_idx + 1
            if config.index_topk_pattern[self.layer_idx] == "F"
            else 0,
        )
        self.input_layernorm = _Norm()
        self.post_attention_layernorm = _Norm()
        self.mlp = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.constant_(self.mlp.weight, 0.01)


@pytest.fixture
def stage(monkeypatch, request):
    full = getattr(request, "param", False)
    pp = SimpleNamespace()
    monkeypatch.setattr(model, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(model, "DeepseekV2DecoderLayer", _Source)
    monkeypatch.setattr(model, "DeepseekV2MLAAttention", _Attention)
    monkeypatch.setattr(model, "GlmLoopLaterCycleMLAAttention", _Attention)
    monkeypatch.setattr(model, "RMSNorm", lambda *a, **k: _Norm())
    for name in ("VocabParallelEmbedding", "ParallelLMHead", "LogitsProcessor"):
        monkeypatch.setattr(model, name, nn.Identity)

    def make_layers(count, layer_fn, prefix):
        bounds = (0, 26, 54, 82, 106) if full else (0, 4, 8, 16, 18)
        if pp.world_size == 1:
            bounds = (0, count)
        start, end = bounds[pp.rank_in_group : pp.rank_in_group + 2]
        return (
            start,
            end,
            nn.ModuleList(
                layer_fn(prefix=f"{prefix}.{i}")
                if start <= i < end
                else model.PPMissingLayer()
                for i in range(count)
            ),
        )

    monkeypatch.setattr(model, "make_layers", make_layers)

    def build(rank, size=4, *, max_tokens=16):
        pp.rank_in_group, pp.world_size = rank, size
        pp.is_first_rank, pp.is_last_rank = rank == 0, rank == size - 1
        cfg = SimpleNamespace(**build_config(full=full))
        cfg.hidden_size, cfg.rms_norm_eps = 4, 1e-6
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=cfg),
            quant_config=None,
            parallel_config=SimpleNamespace(
                eplb_config=SimpleNamespace(num_redundant_experts=0)
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
            compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        )
        lm = model.GlmLoopForCausalLM(vllm_config=config)
        for i, gate in enumerate(lm.model.loop_damp_gates):
            nn.init.constant_(gate.weight, 0.1)
            nn.init.constant_(gate.bias, i - 0.5)
        return lm

    return build


def test_pp4_local_layers_and_topk(stage):
    for rank, slots in enumerate(
        ((0, 1, 2, 3), (4, 5, 10, 11), (6, 7, 8, 9, 12, 13, 14, 15), (16, 17))
    ):
        lm = stage(rank)
        layers = lm.model.layers
        assert len(layers) == 18
        assert (
            tuple(
                i
                for i, layer in enumerate(layers)
                if not isinstance(layer, model.PPMissingLayer)
            )
            == slots
        )
        assert tuple(layers[i].layer_idx for i in slots) == slots
        if rank in (1, 2):
            assert lm.model.prefix != lm.second_phase.prefix
            assert not list(lm.second_phase.parameters())
            for slot in slots[len(slots) // 2 :]:
                assert layers[slot].mlp is layers[slot - 6].mlp
                assert layers[slot].self_attn.table is layers[slot - 6].self_attn.table
        if rank == 2:
            for i in (6, 7, 12, 13):
                assert layers[i].self_attn.table is lm.model.topk_indices_buffer
            assert layers[8].self_attn.table is not lm.model.topk_indices_buffer


def _pack(x, gate=None):
    data = dict(hidden_states=x, residual=torch.zeros_like(x))
    if gate is not None:
        data.update(cycle_input=gate["cycle_input"], beta=gate["beta"])
    return IntermediateTensors(data)


def _sum(out):
    return out["hidden_states"] + out["residual"]


@pytest.mark.parametrize(
    ("stage", "anchor"), [(False, 4), (True, 38)], indirect=["stage"]
)
@torch.no_grad()
def test_pp4_folded_forward_matches_pp1(stage, anchor):
    pos = torch.arange(7)
    x = torch.arange(28).reshape(7, 4).float() / 10
    expected = stage(0, 1)(None, pos, inputs_embeds=x)
    inputs = stage(0)(None, pos, inputs_embeds=x)
    first, second = stage(1), stage(2)
    # Profile runs compile both phases without a remote peer.
    first(None, pos, inputs)
    second.model.topk_indices_buffer.fill_(-1)
    second(None, pos, inputs)
    sent = {}

    def exchange1(out):
        top = out["boundary_topk"]
        assert top.shape == (7, 2048)
        torch.testing.assert_close(top[:, 0], (pos + anchor + 1).int())
        assert top.data_ptr() != first.model.pp4_boundary_topk.data_ptr()
        second.model.topk_indices_buffer[:7].copy_(top)
        sent["inputs"] = _pack(_sum(out))
        sent["return"] = second.model(None, pos, sent["inputs"])
        return _pack(_sum(sent["return"]), out)

    repeat = first(None, pos, inputs, loop_exchange=exchange1)

    def exchange2(out):
        # Replay this visit to exercise the outer stage-2 exchange callback.
        torch.testing.assert_close(_sum(out), _sum(sent["return"]))
        return _pack(_sum(repeat), repeat)

    final = second(None, pos, sent["inputs"], loop_exchange=exchange2)
    assert set(final.tensors) == {"hidden_states", "residual"}
    assert torch.count_nonzero(final["residual"]) == 0
    torch.testing.assert_close(stage(3)(None, pos, final), expected)


def test_nested_gate_checkpoint(stage):
    gate = torch.ones(1)
    weights = list(
        stage(1)._remap_checkpoint_weights(
            [
                ("model.language_model.loop_region_gate_1_0.weight", gate),
                ("model.language_model.loop_region_gate_1_1.bias", gate),
            ]
        )
    )
    assert weights == [
        ("model.loop_damp_gates.0.weight", gate),
        ("model.loop_damp_gates.1.bias", gate),
    ]


@pytest.mark.parametrize("stage", [False, True], indirect=["stage"])
@torch.no_grad()
def test_pp4_pingpong_interleaved_matches_pp1(stage):
    """Two interleaved microbatches with different row counts match PP1 exactly."""
    pos_a = torch.arange(7)
    x_a = torch.arange(28).reshape(7, 4).float() / 10
    pos_b = torch.arange(10, 15)
    x_b = (torch.arange(20).reshape(5, 4).float() + 3.0) / 10

    pp1 = stage(0, 1)
    expected_a = pp1(None, pos_a, inputs_embeds=x_a)
    expected_b = pp1(None, pos_b, inputs_embeds=x_b)

    s0 = stage(0)
    in_a = s0(None, pos_a, inputs_embeds=x_a)
    in_b = s0(None, pos_b, inputs_embeds=x_b)
    s1, s2 = stage(1), stage(2)

    # Beat 0: 1a(A)
    out_1a_a, saved_1a_a = s1.forward_pp4_phase0(None, pos_a, in_a)
    assert out_1a_a["boundary_topk"].data_ptr() != saved_1a_a[-1].data_ptr()

    # Beat 1: 2a(A) || 1a(B) (overwrites s1 anchor buffers with B!)
    btopk_a = out_1a_a["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:7].copy_(btopk_a)
    out_2a_a, saved_2a_a = s2.forward_pp4_phase0(None, pos_a, _pack(_sum(out_1a_a)))

    out_1a_b, saved_1a_b = s1.forward_pp4_phase0(None, pos_b, in_b)

    # Beat 2: 1b(A) || 2a(B) (overwrites s2 boundary & anchor buffers with B!)
    s1.model.restore_pp4_topk(saved_1a_a, 7)
    out_1b_a = s1.forward_pp4_phase1(pos_a, _pack(_sum(out_2a_a), out_1a_a))

    btopk_b = out_1a_b["boundary_topk"].clone()
    s2.model.topk_indices_buffer[:5].copy_(btopk_b)
    out_2a_b, saved_2a_b = s2.forward_pp4_phase0(None, pos_b, _pack(_sum(out_1a_b)))

    # Beat 3: 2b(A) || 1b(B)
    s2.model.restore_pp4_topk(saved_2a_a, 7, boundary_topk=btopk_a)
    out_2b_a = s2.forward_pp4_phase1(pos_a, _pack(_sum(out_1b_a), out_1b_a))

    s1.model.restore_pp4_topk(saved_1a_b, 5)
    out_1b_b = s1.forward_pp4_phase1(pos_b, _pack(_sum(out_2a_b), out_1a_b))

    # Drain: 2b(B)
    s2.model.restore_pp4_topk(saved_2a_b, 5, boundary_topk=btopk_b)
    out_2b_b = s2.forward_pp4_phase1(pos_b, _pack(_sum(out_1b_b), out_1b_b))

    s3 = stage(3)
    torch.testing.assert_close(s3(None, pos_a, out_2b_a), expected_a)
    torch.testing.assert_close(s3(None, pos_b, out_2b_b), expected_b)


@pytest.fixture
def gathered_kv_log(stage, monkeypatch):
    """Record the Cycle-0 buffers visible to each Cycle-1 attention layer."""
    consumed_log: list[tuple[int, torch.Tensor | None]] = []

    class _MockMlaLeaf:
        def __init__(self, slot: int, source_leaf: "_MockMlaLeaf | None" = None):
            self.slot = slot
            self.is_loop_source_mla_attn = False
            self.source_leaf = source_leaf

    class _MockAttn(nn.Module):
        def __init__(
            self,
            slot: int,
            table: torch.Tensor,
            *,
            anchor: int = 0,
            source_attn: "_MockAttn | None" = None,
        ):
            super().__init__()
            self.table = table
            self.anchor = anchor
            src_leaf = None if source_attn is None else source_attn.mla_attn.mla_attn
            leaf = _MockMlaLeaf(slot, src_leaf)
            if src_leaf is not None:
                src_leaf.is_loop_source_mla_attn = True
            self.mla_attn = SimpleNamespace(mla_attn=leaf)

        def forward(self, positions: torch.Tensor, hidden: torch.Tensor, *_args):
            rows = self.table[: hidden.shape[0]]
            if self.anchor:
                rows.copy_(positions[:, None] + self.anchor)
            leaf = self.mla_attn.mla_attn
            if leaf.source_leaf is None:
                if leaf.__dict__.get("_capture_loop_gathered_kv"):
                    # Encode microbatch-specific hidden/positions in gathered KV.
                    g_nope = (
                        (positions[:, None, None].int() * 100 + leaf.slot)
                        .expand(positions.shape[0], 4, 2)
                        .clone()
                    )
                    g_rope = g_nope[:, :1, :].clone()
                    g_lens = torch.full(
                        (positions.shape[0],), positions.shape[0], dtype=torch.int32
                    )
                    leaf.__dict__["_captured_loop_gathered_kv"] = (
                        *(g_nope.clone() for _ in range(8)),
                        *(g_rope.clone() for _ in range(8)),
                        g_lens,
                    )
                return rows[:, :1].float() / 100
            captured = leaf.source_leaf.__dict__.get("_captured_loop_gathered_kv")
            consumed_log.append(
                (leaf.slot, None if captured is None else captured[0].clone())
            )
            if captured is not None:
                return captured[0][:, 0, :1].float() / 1000
            return rows[:, :1].float() / 100

    class _MockSourceLayer(_Source):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.self_attn = _MockAttn(
                self.layer_idx, self.self_attn.table, anchor=self.self_attn.anchor
            )

        def forward(self, positions, hidden_states, residual):
            if residual is None:
                residual = hidden_states
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            hidden_states = self.self_attn(positions, hidden_states)
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)
            return hidden_states, residual

    class _MockLaterAttn(_MockAttn):
        def __init__(self, *, source, prefix, topk_indices_buffer, **_kwargs):
            slot = int(prefix.split(".")[2])
            super().__init__(slot, topk_indices_buffer, source_attn=source)

    monkeypatch.setattr(model, "DeepseekV2DecoderLayer", _MockSourceLayer)
    monkeypatch.setattr(model, "DeepseekV2MLAAttention", _MockAttn)
    monkeypatch.setattr(model, "GlmLoopLaterCycleMLAAttention", _MockLaterAttn)
    return consumed_log


@torch.no_grad()
def test_pp4_pingpong_gathered_kv_isolated(stage, gathered_kv_log):
    """Interleaved PP4 Phase 0 visits must not clobber mb0's gathered KV."""
    consumed_log = gathered_kv_log

    s1 = stage(1, max_tokens=1024)
    assert len(s1.model._local_loop_source_mlas) == 2
    pos_a = torch.arange(1, 1025)  # PP4 also shares above the PP=1 limit.
    pos_b = torch.arange(20, 28)  # 8 rows (8-aligned)
    in_a = _pack(torch.ones((len(pos_a), 4)))
    in_b = _pack(torch.ones((8, 4)) * 2)

    out_0a, saved_topk_a = s1.forward_pp4_phase0(None, pos_a, in_a)
    saved_gkv_a = s1.model.pop_pp4_gathered_kv(out_0a)
    assert len(saved_gkv_a) == 34  # 2 layers x (8 nope + 8 rope + 1 lens)

    out_0b, saved_topk_b = s1.forward_pp4_phase0(None, pos_b, in_b)
    saved_gkv_b = s1.model.pop_pp4_gathered_kv(out_0b)
    assert len(saved_gkv_b) == 34

    # Non-8-aligned rows cleanly skip 8-slot gathered-KV export without error.
    out_odd, _ = s1.forward_pp4_phase0(None, torch.arange(7), _pack(torch.ones((7, 4))))
    assert s1.model.pop_pp4_gathered_kv(out_odd) == {}

    # Ephemeral state must be clean between visits.
    for mla in s1.model._local_loop_source_mlas:
        assert "_captured_loop_gathered_kv" not in mla.__dict__

    consumed_log.clear()
    s1.model.restore_pp4_topk(saved_topk_a, len(pos_a))
    p1_in_a = _pack(_sum(out_0a), out_0a)
    p1_in_a.tensors.update(saved_gkv_a)
    s1.forward_pp4_phase1(pos_a, p1_in_a)

    s1.model.restore_pp4_topk(saved_topk_b, 8)
    p1_in_b = _pack(_sum(out_0b), out_0b)
    p1_in_b.tensors.update(saved_gkv_b)
    s1.forward_pp4_phase1(pos_b, p1_in_b)

    assert [slot for slot, _ in consumed_log] == [10, 11, 10, 11]
    assert consumed_log[0][1] is not None and consumed_log[0][1].shape[0] == len(pos_a)
    assert int(consumed_log[0][1][0, 0, 0]) == 1 * 100 + 4
    assert consumed_log[2][1] is not None and consumed_log[2][1].shape[0] == 8
    assert int(consumed_log[2][1][0, 0, 0]) == 20 * 100 + 4


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("tokens", [48, 160, 161, 168, 1024])
@torch.no_grad()
def test_pp1_gathered_kv_token_gate(
    stage, gathered_kv_log, monkeypatch, tokens, enabled
):
    monkeypatch.setattr(model.envs, "TPU_GLM_LOOP_SHARE_GATHER_KV", enabled)
    pp1 = stage(0, 1, max_tokens=tokens)
    pp1(None, torch.arange(tokens), inputs_embeds=torch.ones((tokens, 4)))
    assert len(gathered_kv_log) == 6
    expected = enabled and tokens <= 160
    assert all((kv is not None) == expected for _, kv in gathered_kv_log)
    for mla in pp1.model._local_loop_source_mlas:
        assert "_capture_loop_gathered_kv" not in mla.__dict__
        assert "_captured_loop_gathered_kv" not in mla.__dict__


@torch.no_grad()
def test_pp4_persistent_gkv_slots_allocate_and_cycle_without_interm_keys(
    stage, monkeypatch
):
    """Persistent PP4 gathered-KV slots match reserve math, alternate cleanly
    between slot 0 and slot 1, and emit zero `_loop_gkv_*` IntermediateTensors."""
    from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType

    built_ops: list[tuple[str, int, int, int, int]] = []

    class _MockImpl:
        def _build_sparse_mla_export_gathered_into_slot_op(
            self, layer, *, num_slot_chunks, layer_idx, chunk_cap
        ):
            built_ops.append(
                ("export", layer.slot, num_slot_chunks, layer_idx, chunk_cap)
            )
            return ("export", layer.slot, num_slot_chunks, layer_idx, chunk_cap)

        def _build_sparse_mla_gathered_slot_prefix_lse_op(
            self, layer, *, num_slot_chunks, layer_idx, chunk_cap
        ):
            built_ops.append(
                ("prefix", layer.slot, num_slot_chunks, layer_idx, chunk_cap)
            )
            return ("prefix", layer.slot, num_slot_chunks, layer_idx, chunk_cap)

    mock_impl = _MockImpl()

    class _MockMlaLeaf:
        def __init__(self, slot: int, source_leaf: "_MockMlaLeaf | None" = None):
            self.slot = slot
            self.is_loop_source_mla_attn = False
            self.source_leaf = source_leaf
            self.impl = mock_impl
            if source_leaf is not None:
                self.__dict__["loop_source_mla_attn"] = source_leaf
            self.mla_kv_spec = (
                SimpleNamespace(
                    cache_type=KVCacheType.UNIFIED, torch_dtype=torch.int32
                ),
            )

    seen_reads: list[tuple[int, int]] = []

    class _MockSlotAttn(nn.Module):
        def __init__(
            self,
            slot: int,
            table: torch.Tensor,
            *,
            anchor: int = 0,
            source_attn: "_MockSlotAttn | None" = None,
        ):
            super().__init__()
            self.table = table
            self.anchor = anchor
            src_leaf = None if source_attn is None else source_attn.mla_attn.mla_attn
            leaf = _MockMlaLeaf(slot, src_leaf)
            if src_leaf is not None:
                src_leaf.is_loop_source_mla_attn = True
            self.mla_attn = SimpleNamespace(mla_attn=leaf)

        def forward(self, positions: torch.Tensor, hidden: torch.Tensor, *_args):
            rows = self.table[: hidden.shape[0]]
            if self.anchor:
                rows.copy_(positions[:, None] + self.anchor)
            leaf = self.mla_attn.mla_attn
            if leaf.source_leaf is None:
                ctx = leaf.__dict__.get("_loop_gkv_slot_ctx")
                if ctx is not None:
                    slot_nope, _slot_rope, slot_lens, layer_idx, chunk_cap = ctx
                    base = layer_idx * chunk_cap
                    slot_nope[0][base : base + positions.shape[0]].fill_(
                        int(positions[0].item()) * 10 + leaf.slot
                    )
                    slot_lens[layer_idx, : positions.shape[0]].fill_(positions.shape[0])
                return rows[:, :1].float() / 100
            ctx = leaf.source_leaf.__dict__.get("_loop_gkv_slot_ctx")
            assert ctx is not None
            slot_nope, _slot_rope, slot_lens, layer_idx, chunk_cap = ctx
            base = layer_idx * chunk_cap
            marker = int(slot_nope[0][base, 0, 0].item())
            seen_reads.append((leaf.slot, marker))
            assert int(slot_lens[layer_idx, 0].item()) == positions.shape[0]
            return rows[:, :1].float() / 100

    class _MockSlotSourceLayer(_Source):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.self_attn = _MockSlotAttn(
                self.layer_idx, self.self_attn.table, anchor=self.self_attn.anchor
            )

        def forward(self, positions, hidden_states, residual):
            if residual is None:
                residual = hidden_states
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            hidden_states = self.self_attn(positions, hidden_states)
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)
            return hidden_states, residual

    class _MockSlotLaterAttn(_MockSlotAttn):
        def __init__(self, *, source, prefix, topk_indices_buffer, **_kwargs):
            slot = int(prefix.split(".")[2])
            super().__init__(slot, topk_indices_buffer, source_attn=source)

    monkeypatch.setattr(model, "DeepseekV2DecoderLayer", _MockSlotSourceLayer)
    monkeypatch.setattr(model, "DeepseekV2MLAAttention", _MockSlotAttn)
    monkeypatch.setattr(model, "GlmLoopLaterCycleMLAAttention", _MockSlotLaterAttn)

    s1 = stage(1, max_tokens=16)
    s1.model.config.index_topk = 32
    alloc_bytes = s1.model.allocate_pp4_gathered_kv_slots(16, 2, torch.device("cpu"))
    # 2 slots x 2 layers x 16 tokens x (32 * 640B + 4B)
    expected_bytes = 2 * 2 * 16 * (32 * 640 + 4)
    assert alloc_bytes == expected_bytes
    assert built_ops == [
        ("export", 4, 1, 0, 16),
        ("export", 5, 1, 1, 16),
        ("prefix", 10, 1, 0, 16),
        ("prefix", 11, 1, 1, 16),
    ]
    slot0 = s1.model.get_pp4_gathered_kv_slot(0)
    slot1 = s1.model.get_pp4_gathered_kv_slot(1)
    assert slot0 is not None and slot1 is not None and slot0 is not slot1

    pos_a = torch.arange(1, 17)
    pos_b = torch.arange(20, 28)
    out_0a, topk_a = s1.forward_pp4_phase0(
        None, pos_a, _pack(torch.ones((16, 4))), gathered_kv_slot=slot0
    )
    out_0b, topk_b = s1.forward_pp4_phase0(
        None, pos_b, _pack(torch.ones((8, 4))), gathered_kv_slot=slot1
    )
    assert s1.model.pop_pp4_gathered_kv(out_0a) == {}
    assert s1.model.pop_pp4_gathered_kv(out_0b) == {}

    s1.model.restore_pp4_topk(topk_a, 16)
    s1.forward_pp4_phase1(pos_a, _pack(_sum(out_0a), out_0a), gathered_kv_slot=slot0)
    s1.model.restore_pp4_topk(topk_b, 8)
    s1.forward_pp4_phase1(pos_b, _pack(_sum(out_0b), out_0b), gathered_kv_slot=slot1)
    assert seen_reads == [(10, 14), (11, 15), (10, 204), (11, 205)]
    s1.model.release_pp4_gathered_kv_slots()
    assert s1.model.get_pp4_gathered_kv_slot(0) is None
