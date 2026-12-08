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
"""Pipeline parallelism (PP) unit tests for experimental Qwen4Exp on CPU."""

from types import SimpleNamespace as NS

import pytest
import torch
from tests.models.qwen4_exp.experimental.qwen38_test_utils import (
    pin_plan,
    q4exp_text_config,
)
from tests.models.qwen4_exp.experimental.runner.test_pool import pool_config
from tests.models.qwen4_exp.experimental.test_mtp import (
    CHECKPOINT_MTP_TENSORS,
    cpu_vllm_config,  # noqa: F401
    spec_config,
)
from tests.models.qwen4_exp.experimental.test_parallel import config as base_config
from torch import nn
from vllm.config import CacheConfig, CompilationMode
from vllm.model_executor.models.interfaces import supports_pp
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.sequence import IntermediateTensors


@pytest.fixture(autouse=True)
def _pin_plan(monkeypatch):
    pin_plan(monkeypatch)


def _patch_pp_group(monkeypatch, rank: int, world_size: int) -> None:
    group = NS(
        rank_in_group=rank,
        world_size=world_size,
        is_first_rank=(rank == 0),
        is_last_rank=(rank == world_size - 1),
    )
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: group, raising=False)


# -- experimental/pp.py ------------------------------------------------------


def test_pp_helpers_pp1_and_missing_parallel_config():
    from vllm_torchtpu.models.qwen4_exp.experimental import pp

    text = NS(num_hidden_layers=12)
    assert pp.pipeline_size(NS()) == 1
    assert pp.pipeline_size(NS(parallel_config=NS(pipeline_parallel_size=None))) == 1
    cfg = NS(
        model_config=NS(hf_text_config=text),
        parallel_config=NS(pipeline_parallel_size=1),
    )
    assert pp.pipeline_size(cfg) == 1
    assert pp.stage_layers(cfg) == range(0, 12)
    assert pp.is_first_stage(cfg) is True
    assert pp.is_last_stage(cfg) is True


@pytest.mark.parametrize(
    "rank,expected_range,first,last",
    [
        (0, range(0, 4), True, False),
        (1, range(4, 8), False, False),
        (2, range(8, 12), False, True),
    ],
)
def test_pp_helpers_uniform_split(monkeypatch, rank, expected_range, first, last):
    from vllm_torchtpu.models.qwen4_exp.experimental import pp

    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    _patch_pp_group(monkeypatch, rank, 3)
    cfg = NS(
        model_config=NS(hf_text_config=NS(num_hidden_layers=12)),
        parallel_config=NS(pipeline_parallel_size=3),
    )
    assert pp.pipeline_size(cfg) == 3
    assert pp.stage_layers(cfg) == expected_range
    assert pp.is_first_stage(cfg) is first
    assert pp.is_last_stage(cfg) is last


def test_pp_stage_layers_honors_custom_layer_partition(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import pp

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,5,3")
    cfg = NS(
        model_config=NS(hf_text_config=NS(num_hidden_layers=10)),
        parallel_config=NS(pipeline_parallel_size=3),
    )
    got = []
    for rank in range(3):
        _patch_pp_group(monkeypatch, rank, 3)
        got.append(pp.stage_layers(cfg))
    assert got == [range(0, 2), range(2, 7), range(7, 10)]


def test_pp_layer_index_and_owns_cache():
    from vllm_torchtpu.models.qwen4_exp.experimental import pp

    assert pp.layer_index("model.layers.7.self_attn") == 7
    assert pp.layer_index("model.layers.12.linear_attn") == 12
    assert pp.layer_index("mtp.layers.48.self_attn") is None
    assert pp.layer_index("model.embed_tokens.weight") is None

    stage = range(4, 8)
    assert pp.owns_cache("model.layers.4.linear_attn", stage, last_stage=False) is True
    assert pp.owns_cache("model.layers.7.self_attn", stage, last_stage=False) is True
    assert pp.owns_cache("model.layers.3.self_attn", stage, last_stage=False) is False
    assert pp.owns_cache("model.layers.8.linear_attn", stage, last_stage=True) is False
    # Draft cache owners (no model.layers.<i> prefix) sit on the last stage only.
    assert pp.owns_cache("mtp.layers.48.self_attn", stage, last_stage=False) is False
    assert pp.owns_cache("mtp.layers.48.self_attn", stage, last_stage=True) is True


# -- MTP draft embedding ownership across pipeline stages --------------------


def _tiny_draft(monkeypatch, *, pp: int, first_rank: bool):
    from vllm_torchtpu.models.qwen4_exp.experimental import model, mtp

    text = q4exp_text_config(
        hidden_size=16,
        hc_count=4,
        hc_lowrank=4,
        vocab_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        indexer_n_heads=1,
        indexer_head_dim=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        mtp_num_hidden_layers=1,
    )

    class MoE(nn.Module):
        def __init__(self, vllm_config, prefix):
            super().__init__()
            self.prefix = prefix

    class Loader:
        def __init__(self, module):
            self.module = module

        def load_weights(self, weights, mapper):
            list(weights)
            return set()

    monkeypatch.setattr(model, "Qwen3NextSparseMoeBlock", MoE)
    monkeypatch.setattr(
        model, "get_tp_group", lambda: NS(rank_in_group=0, world_size=1)
    )
    monkeypatch.setattr(mtp, "AutoWeightsLoader", Loader)
    monkeypatch.setattr(mtp, "verify_moe_checkpoint", lambda *args: None)
    monkeypatch.setattr(mtp, "VocabParallelEmbedding", nn.Embedding)
    monkeypatch.setattr(mtp, "ParallelLMHead", lambda v, h, prefix: nn.Embedding(v, h))
    monkeypatch.setattr(mtp, "LogitsProcessor", lambda vocab: nn.Identity())
    for module in ("parameter", "layers.linear"):
        for name, value in (
            ("get_tensor_model_parallel_rank", 0),
            ("get_tensor_model_parallel_world_size", 1),
        ):
            monkeypatch.setattr(
                f"vllm.model_executor.{module}.{name}",
                lambda value=value: value,
                raising=False,
            )
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group",
        lambda: NS(is_first_rank=first_rank),
        raising=False,
    )
    cfg = NS(
        model_config=NS(hf_text_config=text, max_model_len=256),
        cache_config=NS(cache_dtype="auto"),
        device_config=NS(device="cpu"),
        compilation_config=NS(mode=CompilationMode.NONE, static_forward_context={}),
        parallel_config=NS(pipeline_parallel_size=pp),
        scheduler_config=NS(max_num_seqs=8),
        additional_config={},
        quant_config=NS(ignored_layers=["mtp.layers.0.mlp.gate"]),
        speculative_config=spec_config(1),
    )
    monkeypatch.setattr(model, "use_unified_pool", lambda: True)
    with torch.device("cpu"):
        draft = mtp.Qwen4ExpMTP(vllm_config=cfg, prefix="")
    parameters = dict(draft.named_parameters())
    qsa_shapes = {
        "q_proj.weight": (2 * 4 * 32, 16),
        "k_proj.weight": (32, 16),
        "v_proj.weight": (32, 16),
        "o_proj.weight": (16, 4 * 32),
        "q_norm.weight": (32,),
        "k_norm.weight": (32,),
        "indexer.index_qk_proj.weight": (2 * 16, 16),
        "indexer.q_layernorm.weight": (16,),
        "indexer.k_layernorm.weight": (16,),
    }

    def tensor(name):
        relative = name.removeprefix("mtp.layers.0.self_attn.")
        if relative in qsa_shapes:
            shape = qsa_shapes[relative]
        elif ".mlp." in name:
            shape = (1,)
        else:
            shape = parameters[mtp.mtp_checkpoint_name(name)].shape
        return torch.randn(shape).to(torch.bfloat16)

    return draft, [(name, tensor(name)) for name in CHECKPOINT_MTP_TENSORS]


@pytest.mark.usefixtures("cpu_vllm_config")
def test_draft_on_a_later_pipeline_stage_loads_its_own_embedding(monkeypatch):
    """On a pipeline producer's last stage the target's embed_tokens is a
    PPMissingLayer, so the draft loads the shared checkpoint embedding itself,
    bit-exactly, and refuses a checkpoint without it."""
    draft, mtp_tensors = _tiny_draft(monkeypatch, pp=8, first_rank=False)
    assert draft.has_own_embed_tokens is True
    embed = torch.randn(32, 16)
    draft.load_weights(
        iter(
            [
                ("model.language_model.embed_tokens.weight", embed),
                ("lm_head.weight", torch.zeros(32, 16)),
            ]
            + mtp_tensors
        )
    )
    assert torch.equal(draft.model.embed_tokens.weight.detach(), embed)
    with pytest.raises(ValueError, match="shared checkpoint embedding"):
        draft.load_weights(iter(mtp_tensors))


@pytest.mark.parametrize("pp,first_rank", [(1, True), (8, True)])
@pytest.mark.usefixtures("cpu_vllm_config")
def test_draft_on_a_stage_with_the_target_embedding_borrows_it(
    monkeypatch, pp, first_rank
):
    """A PP1 engine or a pipeline's first stage keeps borrowing the target's
    embedding: the checkpoint embedding is not loaded into the draft."""
    draft, mtp_tensors = _tiny_draft(monkeypatch, pp=pp, first_rank=first_rank)
    assert draft.has_own_embed_tokens is False
    before = draft.model.embed_tokens.weight.detach().clone()
    draft.load_weights(
        iter(
            [("model.language_model.embed_tokens.weight", torch.randn(32, 16))]
            + mtp_tensors
        )
    )
    assert torch.equal(draft.model.embed_tokens.weight.detach(), before)


def test_sharing_keeps_the_drafts_own_embedding_off_the_first_stage():
    """maybe_share_embeddings on a target whose embed_tokens is a PPMissingLayer:
    a draft that owns its embedding keeps it; one that borrows it refuses."""
    from vllm_torchtpu.spec_decode.utils import maybe_share_embeddings

    target = NS(model=NS(embed_tokens=PPMissingLayer()))
    own = nn.Embedding(4, 2)
    draft = NS(model=NS(embed_tokens=own), has_own_embed_tokens=True)
    maybe_share_embeddings(draft, target, True)
    assert draft.model.embed_tokens is own
    draft.has_own_embed_tokens = False
    with pytest.raises(RuntimeError, match="is not on this pipeline stage"):
        maybe_share_embeddings(draft, target, True)


def test_prefill_only_validation_accepts_the_qwen_drafts_ring():
    """Qwen4ExpMTP declares CircularBufferSpec in prefill_only_kv_spec_types so
    prefill-only draft validation admits its QSA raw ring."""
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        MLAAttentionSpec,
    )

    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import Qwen4ExpMTP
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        Eagle3Proposer,
    )

    assert Qwen4ExpMTP.prefill_only_kv_spec_types == (
        FullAttentionSpec,
        CircularBufferSpec,
    )
    p = "mtp.layers.48.self_attn"
    specs = {
        p: object.__new__(FullAttentionSpec),
        p + ".compressed_k": object.__new__(MLAAttentionSpec),
        p + ".raw_ring": object.__new__(CircularBufferSpec),
    }
    proposer = Eagle3Proposer.__new__(Eagle3Proposer)
    proposer.runner = NS(get_kv_cache_spec=lambda: specs)
    proposer.draft_model = NS(
        prefill_only_kv_spec_types=Qwen4ExpMTP.prefill_only_kv_spec_types
    )
    proposer._validate_prefill_only_draft_model(set(specs))
    proposer.draft_model = NS()
    with pytest.raises(NotImplementedError, match="raw_ring, got CircularBufferSpec"):
        proposer._validate_prefill_only_draft_model(set(specs))


# -- Qwen4ExpBackbone & Qwen4ExpForCausalLM PP stage construction / forward --


def _build_stubbed_stage(monkeypatch, *, pp: int, rank: int, pd_enabled: bool = False):
    from vllm_torchtpu.models.qwen4_exp.experimental import model, plan

    text = q4exp_text_config(
        hidden_size=8,
        hc_count=4,
        hc_lowrank=4,
        vocab_size=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        indexer_n_heads=1,
        indexer_head_dim=16,
        num_hidden_layers=6,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        ple_layer_ids=[2],
    )

    class StubLayer(nn.Module):
        def __init__(self, cfg, index, prefix):
            super().__init__()
            self.index = index
            self.prefix = prefix
            self.layer_type = text.layer_types[index]
            self.stub_norm = nn.Module()
            self.stub_norm.weight = nn.Parameter(torch.full((1,), float(index + 1)))
            self.mlp = nn.Module()
            self.ple = None
            if self.layer_type == "full_attention":
                self.self_attn = NS(
                    rope_cache=torch.zeros(4, 4),
                    load_weights=lambda items: None,
                    finalize_weights=lambda: None,
                )
            else:
                self.linear_attn = nn.Module()
                self.linear_attn.in_proj_qkvz = nn.Module()
                self.linear_attn.in_proj_qkvz.weight = nn.Parameter(torch.zeros(1))
                self.linear_attn.in_proj_qkvz.weight.weight_loader = (
                    lambda p, w, shard: p.data.copy_(w)
                )
                self.linear_attn.in_proj_ba = nn.Module()
                self.linear_attn.in_proj_ba.weight = nn.Parameter(torch.zeros(1))
                self.linear_attn.in_proj_ba.weight.weight_loader = (
                    lambda p, w, shard: p.data.copy_(w)
                )

        def forward(self, hidden, *args, **kwargs):
            return hidden + self.stub_norm.weight

    class StubMixer(nn.Module):
        use_mix = False

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(text.hidden_size))

        def mix(self, hidden, **_kwargs):
            return (hidden[:, : text.hidden_size] * self.weight, hidden)

    monkeypatch.setattr(model, "Qwen4ExpDecoderLayer", StubLayer)
    monkeypatch.setattr(model, "VocabParallelEmbedding", nn.Embedding)
    monkeypatch.setattr(
        model, "ParallelLMHead", lambda v, h, prefix: nn.Embedding(v, h)
    )
    monkeypatch.setattr(model, "LogitsProcessor", lambda vocab: nn.Identity())
    monkeypatch.setattr(model, "GatedResidual", StubMixer)
    monkeypatch.setattr(model.sp, "tp_world_size", lambda: 1)
    monkeypatch.setattr(plan, "bind", lambda cfg: {})
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    _patch_pp_group(monkeypatch, rank, pp)

    transfer = (
        NS(kv_connector="Qwen4ExpRaidenConnector", kv_role="kv_producer")
        if pd_enabled
        else None
    )
    cfg = NS(
        model_config=NS(hf_text_config=text, max_model_len=256),
        parallel_config=NS(
            pipeline_parallel_size=pp,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        scheduler_config=NS(max_num_seqs=4),
        additional_config={},
        speculative_config=None,
        kv_transfer_config=transfer,
    )
    return model.Qwen4ExpForCausalLM(vllm_config=cfg), cfg, text


@pytest.mark.usefixtures("cpu_vllm_config")
def test_pp_model_stage_construction_supports_pp_and_intermediates(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.model import Qwen4ExpForCausalLM

    assert supports_pp(Qwen4ExpForCausalLM) is True

    stages = [_build_stubbed_stage(monkeypatch, pp=3, rank=r)[0] for r in range(3)]
    # Stage 0: embed_tokens + layers 0..1; no mixer or lm_head.
    assert not isinstance(stages[0].model.embed_tokens, PPMissingLayer)
    assert isinstance(stages[0].model.hyper_connection_mixer, PPMissingLayer)
    assert isinstance(stages[0].lm_head, PPMissingLayer)
    assert [
        i
        for i, ly in enumerate(stages[0].model.layers)
        if not isinstance(ly, PPMissingLayer)
    ] == [0, 1]

    # Stage 1: layers 2..3 only.
    assert isinstance(stages[1].model.embed_tokens, PPMissingLayer)
    assert isinstance(stages[1].model.hyper_connection_mixer, PPMissingLayer)
    assert isinstance(stages[1].lm_head, PPMissingLayer)
    assert [
        i
        for i, ly in enumerate(stages[1].model.layers)
        if not isinstance(ly, PPMissingLayer)
    ] == [2, 3]

    # Stage 2: layers 4..5 + mixer + lm_head; no embed_tokens.
    assert isinstance(stages[2].model.embed_tokens, PPMissingLayer)
    assert not isinstance(stages[2].model.hyper_connection_mixer, PPMissingLayer)
    assert not isinstance(stages[2].lm_head, PPMissingLayer)
    assert [
        i
        for i, ly in enumerate(stages[2].model.layers)
        if not isinstance(ly, PPMissingLayer)
    ] == [4, 5]

    # make_empty_intermediate_tensors shape is [T, hc_count * hidden_size].
    empty = stages[1].make_empty_intermediate_tensors(
        batch_size=5, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    assert isinstance(empty, IntermediateTensors)
    assert set(empty.tensors) == {"hidden_states", "residual"}
    for tensor in empty.tensors.values():
        assert tensor.shape == (5, 4 * 8) and tensor.dtype == torch.bfloat16


@pytest.mark.usefixtures("cpu_vllm_config")
def test_pp_forward_chains_intermediate_tensors_matching_pp1(monkeypatch):
    # Share identical embedding weights across PP=1 reference and PP=3 stage 0.
    ref, _, _ = _build_stubbed_stage(monkeypatch, pp=1, rank=0)
    stages = [_build_stubbed_stage(monkeypatch, pp=3, rank=r)[0] for r in range(3)]
    stages[0].model.embed_tokens.weight.data.copy_(ref.model.embed_tokens.weight.data)

    ids = torch.tensor([1, 3, 5], dtype=torch.int64)
    pos = torch.tensor([0, 1, 2], dtype=torch.int64)
    kw = dict(
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        ngram_context=torch.zeros((1, 2), dtype=torch.int64),
        state_slots=torch.tensor([0], dtype=torch.int32),
        context_lens=torch.tensor([0], dtype=torch.int64),
        valid_tokens=torch.ones(3, dtype=torch.bool),
        main_block_table=torch.zeros((1, 1), dtype=torch.int32),
        compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
    )

    out_ref = ref.model._forward_impl(ids, pos, None, sequence_parallel=False, **kw)
    inter0 = stages[0].model._forward_impl(
        ids, pos, None, sequence_parallel=False, **kw
    )
    assert isinstance(inter0, IntermediateTensors)
    assert inter0["hidden_states"].shape == (3, 32)
    assert torch.equal(inter0["residual"], torch.zeros_like(inter0["hidden_states"]))

    inter1 = stages[1].model._forward_impl(
        ids, pos, None, sequence_parallel=False, intermediate_tensors=inter0, **kw
    )
    assert isinstance(inter1, IntermediateTensors)

    out_pp = stages[2].model._forward_impl(
        ids, pos, None, sequence_parallel=False, intermediate_tensors=inter1, **kw
    )
    assert isinstance(out_pp, torch.Tensor)
    torch.testing.assert_close(out_pp, out_ref, rtol=0, atol=0)


@pytest.mark.usefixtures("cpu_vllm_config")
def test_pp_load_weights_skips_missing_stage_params_and_tracks_pd_identity(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import model

    class NoopLoader:
        def __init__(self, module):
            self.module = module

        def load_weights(self, weights, mapper):
            list(weights)
            return set()

    monkeypatch.setattr(model, "AutoWeightsLoader", NoopLoader)
    monkeypatch.setattr(model, "local_expert_ids", lambda mlp: None)
    monkeypatch.setattr(model, "verify_moe_checkpoint", lambda *args: None)

    stage1, _, _ = _build_stubbed_stage(monkeypatch, pp=3, rank=1, pd_enabled=True)
    # Feed tensors for ALL stages (including embed_tokens, lm_head, mixer, and
    # layers 0..5 + PLE tensor on another stage): stage 1 owns only layers 2..3,
    # skips all other stages' parameters via is_pp_missing_parameter, yet
    # observes the full checkpoint stream for PD weight & PLE identity.
    weights = [
        ("model.language_model.embed_tokens.weight", torch.randn(16, 8)),
        ("lm_head.weight", torch.randn(16, 8)),
        ("model.hyper_connection_mixer.weight", torch.ones(8)),
        ("model.layers.0.stub_norm.weight", torch.tensor([10.0])),
        ("model.layers.1.ple.table.weight", torch.randn(4, 4)),
        ("model.layers.2.stub_norm.weight", torch.tensor([22.0])),
        ("model.layers.2.linear_attn.in_proj_qkv.weight", torch.tensor([1.0])),
        ("model.layers.2.linear_attn.in_proj_z.weight", torch.tensor([2.0])),
        ("model.layers.2.linear_attn.in_proj_b.weight", torch.tensor([3.0])),
        ("model.layers.2.linear_attn.in_proj_a.weight", torch.tensor([4.0])),
        ("model.layers.3.stub_norm.weight", torch.tensor([33.0])),
        ("model.layers.5.stub_norm.weight", torch.tensor([55.0])),
    ]
    stage1.load_weights(iter(weights))
    assert float(stage1.model.layers[2].stub_norm.weight.item()) == 22.0
    assert float(stage1.model.layers[3].stub_norm.weight.item()) == 33.0
    if hasattr(stage1, "pd_loaded_weight_identity"):
        assert isinstance(stage1.pd_loaded_weight_identity, str)
        assert len(stage1.pd_loaded_weight_identity) == 64
        assert isinstance(stage1.pd_loaded_ple_identity, str)
        assert len(stage1.pd_loaded_ple_identity) == 64
        assert stage1.pd_loaded_weight_identity != stage1.pd_loaded_ple_identity


# -- Qwen4ExpCache & Qwen4ExpPooledCache under PP ----------------------------


def test_non_pooled_cache_rejects_pipeline_parallelism():
    from vllm_torchtpu.models.qwen4_exp.experimental.cache import Qwen4ExpCache

    runner = NS(parallel_config=NS(pipeline_parallel_size=2))
    with pytest.raises(NotImplementedError, match="unified pool"):
        Qwen4ExpCache(runner, model=NS())


def test_pooled_cache_projects_whole_model_groups_onto_stage_owners(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig
    from vllm_torchtpu.models.qwen4_exp.experimental.pooled_cache import (
        Qwen4ExpPooledCache,
    )

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    cfg.parallel_config.pipeline_parallel_size = 4
    cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1

    all_stage_specs = []
    for rank in range(4):
        _patch_pp_group(monkeypatch, rank, 4)
        runner = NS(vllm_config=cfg, max_model_len=cfg.model_config.max_model_len)
        cache = Qwen4ExpPooledCache(runner, model=NS())
        all_stage_specs.append(set(cache.get_specs()))
        # Projected groups never reference a layer outside this stage's specs.
        for group in cache.groups:
            assert set(group.layer_names) <= set(cache.specs)

    # Stages partition all target cache owners without overlap.
    from vllm_torchtpu.models.qwen4_exp.experimental import pool_layout

    for i in range(4):
        for j in range(i + 1, 4):
            assert all_stage_specs[i].isdisjoint(all_stage_specs[j])
    expected_specs = (
        qconfig.native_cache_specs(cfg)
        if hasattr(pool_layout, "pack_compressed_k_enabled")
        else pool_layout.pooled_cache_specs(cfg)[1]
    )
    assert set().union(*all_stage_specs) == set(expected_specs)


def test_pooled_cache_producer_checks_draft_grouping_and_non_prefix_bucket(monkeypatch):
    from vllm.v1.kv_cache_interface import CircularBufferSpec, FullAttentionSpec

    from vllm_torchtpu.models.qwen4_exp.experimental import (
        config as qconfig,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental import (
        pooled_cache,
    )

    if not hasattr(qconfig, "non_prefix_cacheable"):
        pytest.skip("requires PR-6d P/D non_prefix_cacheable / producer draft grouping")

    # non_prefix_cacheable gives distinct kv_cache_bucket even on specs already
    # non-prefix-cacheable (raw ring CircularBufferSpec).
    full = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn
    )
    ring = CircularBufferSpec(
        block_size=4, num_kv_heads=1, head_size=132, dtype=torch.bfloat16
    )
    nc_full = qconfig.non_prefix_cacheable(full)
    nc_ring = qconfig.non_prefix_cacheable(ring)
    assert nc_full.prefix_cacheable is False
    assert nc_ring.prefix_cacheable is False
    assert getattr(nc_full, "kv_cache_bucket", None) == "q38-f2-producer-draft"
    assert getattr(nc_ring, "kv_cache_bucket", None) == "q38-f2-producer-draft"
    assert getattr(full, "kv_cache_bucket", None) is None
    assert getattr(ring, "kv_cache_bucket", None) is None

    # On a PD prefill MTP producer stage, Qwen4ExpPooledCache invokes
    # check_producer_draft_grouping and only the last stage owns mtp.* specs.
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    monkeypatch.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    monkeypatch.setenv("TPU_KV_CACHE_GROUP_SIZE_RULE", "gcd")
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    cfg.parallel_config.pipeline_parallel_size = 4
    cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1
    cfg.speculative_config = spec_config(1)
    cfg.kv_transfer_config = NS(
        kv_connector="Qwen4ExpRaidenConnector",
        kv_role="kv_producer",
        is_kv_producer=True,
    )
    assert qconfig.pd_prefill_mtp_producer(cfg) is True

    called = []
    real_check = pooled_cache.check_producer_draft_grouping

    def spy_check(c, specs, groups):
        called.append(len(groups))
        return real_check(c, specs, groups)

    monkeypatch.setattr(pooled_cache, "check_producer_draft_grouping", spy_check)

    _patch_pp_group(monkeypatch, rank=0, world_size=4)
    first_cache = pooled_cache.Qwen4ExpPooledCache(
        NS(vllm_config=cfg, max_model_len=cfg.model_config.max_model_len), model=NS()
    )
    assert not any(n.startswith("mtp.") for n in first_cache.specs)

    _patch_pp_group(monkeypatch, rank=3, world_size=4)
    last_cache = pooled_cache.Qwen4ExpPooledCache(
        NS(vllm_config=cfg, max_model_len=cfg.model_config.max_model_len), model=NS()
    )
    assert any(n.startswith("mtp.") for n in last_cache.specs)
    assert len(called) == 2


# -- Qwen4ExpAdapter PP support & _dummy_forward handoff ---------------------


def test_adapter_supports_pp_and_picks_stage_first_qsa_layer(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental.inputs import Qwen4ExpAdapter

    assert Qwen4ExpAdapter.supports_pipeline_parallel is True

    text = q4exp_text_config(
        num_hidden_layers=8,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    _patch_pp_group(monkeypatch, rank=1, world_size=2)  # layers 4..7 -> first QSA is 5
    cfg = NS(
        model_config=NS(hf_text_config=text),
        cache_config=NS(block_size=128),
        parallel_config=NS(pipeline_parallel_size=2),
        speculative_config=None,
    )
    runner = NS(
        vllm_config=cfg,
        model_config=cfg.model_config,
        cache_config=cfg.cache_config,
    )
    adapter = Qwen4ExpAdapter(runner)
    assert adapter.attention_prefix == "model.layers.5"


@pytest.mark.parametrize("last_stage", [False, True])
def test_adapter_dummy_forward_through_handoff(monkeypatch, last_stage):
    from contextlib import nullcontext

    from vllm_torchtpu.models.qwen4_exp.experimental import inputs

    monkeypatch.setattr(inputs, "set_forward_context", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        inputs, "set_vllm_model_wrapper_context", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(inputs, "synchronize_tensors", lambda *a, **kw: None)

    events = []
    incoming = IntermediateTensors({"hidden_states": torch.ones(4, 16)})

    class FakeHandoff:
        def start_forward(self, num_tokens):
            events.append(("start", num_tokens))
            return incoming

        def end_forward(self, outgoing, num_tokens):
            events.append(("end", outgoing, num_tokens))

    def fake_forward_model(**kw):
        events.append(("forward", kw.get("intermediate_tensors") is incoming))
        if last_stage:
            return torch.zeros(4, 8), None
        return IntermediateTensors({"hidden_states": torch.full((4, 16), 2.0)}), None

    runner = NS(
        vllm_config=NS(),
        mesh=None,
        parallel_config=NS(tensor_parallel_size=1),
        _pp_handoff=FakeHandoff(),
        _pp_is_first=False,
        _pp_take_topk_indices=lambda inter, n: events.append(("topk", n)),
        _pp_outgoing_tensors=lambda tensors, n: ("packed", len(tensors), n),
        _dp_num_tokens_across_dp=lambda n: None,
        forward_model=fake_forward_model,
    )
    adapter = object.__new__(inputs.Qwen4ExpAdapter)
    adapter.runner = runner
    adapter.pooled = False
    adapter.cache = NS(specs={"model.layers.4.self_attn": None})

    result = adapter._dummy_forward(
        ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.arange(4, dtype=torch.int32),
        kwargs={"state_slots": torch.zeros(1, dtype=torch.int32)},
        metadata=NS(),
        num_tokens=4,
        profile_prefix=None,
        through_handoff=True,
    )
    assert result is None
    if last_stage:
        assert events == [
            ("start", 4),
            ("topk", 4),
            ("forward", True),
            ("end", None, 4),
        ]
    else:
        assert events == [
            ("start", 4),
            ("topk", 4),
            ("forward", True),
            ("end", ("packed", 1, 4), 4),
        ]


def test_adapter_dummy_forward_later_stage_without_handoff_uses_standin_tensors(
    monkeypatch,
):
    from contextlib import nullcontext

    from vllm_torchtpu.models.qwen4_exp.experimental import inputs

    monkeypatch.setattr(inputs, "set_forward_context", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        inputs, "set_vllm_model_wrapper_context", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(inputs, "synchronize_tensors", lambda *a, **kw: None)

    seen = {}
    standin = IntermediateTensors({"hidden_states": torch.zeros(4, 16)})

    def fake_intermediates(num_tokens, *, zeros, random):
        seen["standin_args"] = (num_tokens, zeros, random)
        return standin

    def fake_forward_model(**kw):
        seen["received"] = kw.get("intermediate_tensors")
        return IntermediateTensors({"hidden_states": torch.ones(4, 16)}), None

    runner = NS(
        vllm_config=NS(),
        mesh=None,
        parallel_config=NS(tensor_parallel_size=1),
        _pp_handoff=None,
        _pp_is_first=False,
        _pp_intermediate_tensors=fake_intermediates,
        _dp_num_tokens_across_dp=lambda n: None,
        forward_model=fake_forward_model,
    )
    adapter = object.__new__(inputs.Qwen4ExpAdapter)
    adapter.runner = runner
    adapter.pooled = False
    adapter.cache = NS(specs={"model.layers.4.self_attn": None})

    adapter._dummy_forward(
        ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.arange(4, dtype=torch.int32),
        kwargs={"state_slots": torch.zeros(1, dtype=torch.int32)},
        metadata=NS(),
        num_tokens=4,
        profile_prefix=None,
        through_handoff=False,
    )
    assert seen["standin_args"] == (4, True, False)
    assert seen["received"] is standin
    assert runner._hidden_states_dtype == torch.float32


# -- TPUQwen4ExpConfig.verify_and_update_config & validate_config under PP ---


def _pp_vllm_config(pp: int = 4, tp: int = 1, dp: int = 1):
    cfg = base_config(tp=tp, dp=dp)
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.parallel_config.ubatch_size = 1
    cfg.model_config.multimodal_config = None
    cfg.cache_config = CacheConfig(
        block_size=128,
        cache_dtype="fp8_e4m3",
        enable_prefix_caching=False,
        mamba_cache_mode="none",
        mamba_ssm_cache_dtype="float32",
    )
    return cfg


def test_config_admits_pp_with_tp1_unified_pool_and_restores_pp(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.delenv("QWEN4_EXP_PACK_COMPRESSED_K", raising=False)
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")

    cfg = _pp_vllm_config(pp=4, tp=1, dp=1)
    qconfig.validate_config(cfg)
    qconfig.TPUQwen4ExpConfig.verify_and_update_config(cfg)
    assert cfg.parallel_config.pipeline_parallel_size == 4
    assert cfg.cache_config.kv_cache_layout == "BLHNC"


@pytest.mark.parametrize(
    "case,mutate,env,match",
    [
        (
            "tp_gt_1",
            lambda c: setattr(c.parallel_config, "tensor_parallel_size", 2),
            {},
            "TP1 stages",
        ),
        (
            "dp_gt_1",
            lambda c: setattr(c.parallel_config, "data_parallel_size", 2),
            {},
            "DP1",
        ),
        (
            "non_unified_pool",
            lambda c: None,
            {"TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0"},
            "unified pool",
        ),
        (
            "packed_compressed_k",
            lambda c: None,
            {"QWEN4_EXP_PACK_COMPRESSED_K": "1"},
            "QWEN4_EXP_PACK_COMPRESSED_K=0",
        ),
        (
            "non_producer_mtp",
            lambda c: setattr(c, "speculative_config", spec_config(1)),
            {},
            "MTP off",
        ),
    ],
)
def test_config_rejects_unsupported_pp_combinations(
    monkeypatch, case, mutate, env, match
):
    from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig
    from vllm_torchtpu.models.qwen4_exp.experimental import pool_layout

    if case == "packed_compressed_k" and not hasattr(
        pool_layout, "pack_compressed_k_enabled"
    ):
        pytest.skip("requires PR-6d QWEN4_EXP_PACK_COMPRESSED_K")

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.delenv("QWEN4_EXP_PACK_COMPRESSED_K", raising=False)
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.delenv("QWEN4_EXP_PD_DRAFT_KV", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    cfg = _pp_vllm_config(pp=4, tp=1, dp=1)
    mutate(cfg)
    with pytest.raises(ValueError, match=match):
        qconfig.validate_config(cfg)


def test_qwen38_runner_wires_pp_wave_and_ring_handoff():
    """Qwen38Runner brackets execute_model/sample_tokens with _pp_step and
    posts receives on PPRing just like TPUModelRunner."""
    from unittest.mock import MagicMock, patch

    from vllm_torchtpu.distributed.pp_ring import PPRing
    from vllm_torchtpu.distributed.pp_wave import PPWave
    from vllm_torchtpu.models.qwen4_exp.experimental.runner import runner as qrunner_mod
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner

    class _Stop(Exception):
        pass

    def _run(wave, *, first=False):
        def stop():
            raise _Stop

        runner = NS(
            execute_model_state=None,
            input_batch=NS(num_reqs=1),
            _update_states=lambda _so: None,
            scheduler_config=NS(async_scheduling=False),
            _mtp_prefill_only=False,
            _reorder_batch_for_rpa=lambda _so: (0, 0),
            _count_input_chunks=lambda _so: (2, 1),
            _gdn_batched_only=lambda: False,
            _any_decode=lambda _so: False,
            _dp_local_prompt_logprob_rows=lambda _so: 0,
            _dp_coordinated_step=lambda *_a, **_kw: (None, 2),
            _adaptive_verification=None,
            _routed_experts=None,
            _readmit_trimmed_drafts=lambda *_a: None,
            _pp_handoff=None,
            _pp_wave=wave,
            _pp_is_first=first,
            _pp_forward_rows=lambda _so: [32, 16],
            supports_mm_inputs=False,
            phase_based_profiler=None,
            _is_async_drafter=False,
            model_adapter=NS(begin_step=stop),
        )
        so = NS(total_num_scheduled_tokens=37, scheduled_encoder_inputs={})
        with (
            patch.object(qrunner_mod, "has_kv_transfer_group", return_value=False),
            pytest.raises(_Stop),
        ):
            Qwen38Runner.execute_model(runner, so)

    ring = MagicMock(spec=PPRing)
    _run(ring)
    ring.begin_step.assert_called_once_with([32, 16])
    assert ring.step.call_count == 1

    wave = MagicMock(spec=PPWave)
    _run(wave)
    assert wave.step.call_count == 1

    # sample_tokens also runs inside wave.step()
    wave_s = MagicMock(spec=PPWave)
    runner_s = NS(
        execute_model_state=None,
        _pp_is_last=False,
        _pp_wave=wave_s,
        _sample_tokens_pp_intermediate_stage=lambda: "ok",
    )
    assert Qwen38Runner.sample_tokens(runner_s, None) == "ok"
    assert wave_s.step.call_count == 1


def test_qwen38_runner_sample_tokens_traces_inside_the_wave_step():
    """Qwen38Runner.sample_tokens runs inside PPWave.step(), so the wave's
    hand-off helper thread issues no launch while it traces device ops."""
    import threading

    from vllm_torchtpu.distributed.pp_wave import PPWave
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner

    # The state PPWave.step() reads and writes (PPWave.__init__).
    wave = PPWave.__new__(PPWave)
    wave._async_cv = threading.Condition()
    wave._async_issuing = False
    wave._in_step = 0
    runner = NS(
        execute_model_state=None,
        _pp_is_last=False,
        _pp_wave=wave,
        _sample_tokens_pp_intermediate_stage=lambda: wave._in_step,
    )
    assert Qwen38Runner.sample_tokens(runner, None) == 1
    assert wave._in_step == 0


def test_adapter_dummy_forward_uses_pp_forward_handoff(monkeypatch):
    """Qwen4ExpAdapter._dummy_forward uses _pp_forward_handoff (supporting
    PPRing/PPWave when _pp_handoff is None)."""
    from contextlib import nullcontext

    from vllm_torchtpu.models.qwen4_exp.experimental import inputs

    monkeypatch.setattr(inputs, "set_forward_context", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        inputs, "set_vllm_model_wrapper_context", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(inputs, "synchronize_tensors", lambda *a, **kw: None)

    events = []

    class FakeWave:
        def start_forward(self, n):
            events.append(("start", n))
            return IntermediateTensors({"hidden_states": torch.zeros(n, 8)})

        def end_forward(self, tensors, n):
            events.append(("end", tensors is not None, n))

    runner = NS(
        vllm_config=NS(),
        mesh=None,
        parallel_config=NS(tensor_parallel_size=1),
        _pp_handoff=None,
        _pp_forward_handoff=FakeWave(),
        _pp_is_first=False,
        _dp_num_tokens_across_dp=lambda n: None,
        forward_model=lambda **kw: (torch.ones(4, 8), None),
    )
    adapter = object.__new__(inputs.Qwen4ExpAdapter)
    adapter.runner = runner
    adapter.pooled = False
    adapter.cache = NS(specs={"model.layers.4.self_attn": None})
    adapter._dummy_forward(
        ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.arange(4, dtype=torch.int32),
        kwargs={"state_slots": torch.zeros(1, dtype=torch.int32)},
        metadata=NS(),
        num_tokens=4,
        profile_prefix=None,
        through_handoff=True,
    )
    assert events == [("start", 4), ("end", False, 4)]


def test_ensure_kv_group_size_rule_defaults_pp_to_gcd_and_respects_override(
    monkeypatch,
):
    """ensure_kv_group_size_rule defaults unset TPU_KV_CACHE_GROUP_SIZE_RULE to
    'gcd' for unpacked PP > 1, honors explicit overrides, and leaves PP=1 alone."""
    import os

    import vllm.v1.core.kv_cache_planning as kcp

    from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig

    orig_fn = kcp._get_kv_cache_groups_uniform_page_size
    unpacked_layout = NS(compressed_owners=(), main_owners=())
    pp_cfg = NS(parallel_config=NS(pipeline_parallel_size=8))
    pp1_cfg = NS(parallel_config=NS(pipeline_parallel_size=1))

    # PP=1 leaves unset env untouched (stays "min", patch stays inert).
    monkeypatch.delenv("TPU_KV_CACHE_GROUP_SIZE_RULE", raising=False)
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig_fn)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    qconfig.ensure_kv_group_size_rule(pp1_cfg, unpacked_layout)
    assert "TPU_KV_CACHE_GROUP_SIZE_RULE" not in os.environ
    assert kcp._get_kv_cache_groups_uniform_page_size is orig_fn

    # Explicit "min" override is respected even under PP > 1.
    monkeypatch.setenv("TPU_KV_CACHE_GROUP_SIZE_RULE", "min")
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig_fn)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    qconfig.ensure_kv_group_size_rule(pp_cfg, unpacked_layout)
    assert os.environ["TPU_KV_CACHE_GROUP_SIZE_RULE"] == "min"
    assert kcp._get_kv_cache_groups_uniform_page_size is orig_fn

    # Unset under unpacked PP > 1 defaults to "gcd" and installs the patch.
    monkeypatch.delenv("TPU_KV_CACHE_GROUP_SIZE_RULE", raising=False)
    monkeypatch.setattr(kcp, "_get_kv_cache_groups_uniform_page_size", orig_fn)
    monkeypatch.setattr(kcp, "_tpu_group_size_patch", False, raising=False)
    qconfig.ensure_kv_group_size_rule(pp_cfg, unpacked_layout)
    assert os.environ["TPU_KV_CACHE_GROUP_SIZE_RULE"] == "gcd"
    assert kcp._get_kv_cache_groups_uniform_page_size is not orig_fn
    assert getattr(kcp, "_tpu_group_size_patch", False) is True


def test_stage_bytes_per_block_uses_largest_pp_stage_not_whole_model(monkeypatch):
    """_stage_bytes_per_block returns the max per-stage bytes for PP > 1."""
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    from vllm_torchtpu.models.qwen4_exp.experimental import config as qconfig
    from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import (
        pooled_cache_specs,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.pooled_cache import (
        Qwen4ExpPooledCache,
    )

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,12")

    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    cfg.model_config.hf_text_config.num_hidden_layers = 16
    cfg.model_config.hf_text_config.layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(16)
    ]
    cfg.parallel_config.pipeline_parallel_size = 2

    layout, specs = pooled_cache_specs(cfg)
    qconfig.ensure_kv_group_size_rule(cfg, layout)
    groups = get_kv_cache_groups(cfg, specs)

    whole_bytes = qconfig.get_qsa_kv_cache_bytes_per_block(groups, cfg)
    stage_bytes = qconfig._stage_bytes_per_block(cfg, groups, specs)
    per_stage = []
    for rank in range(2):
        _patch_pp_group(monkeypatch, rank, 2)
        runner = NS(vllm_config=cfg, max_model_len=cfg.model_config.max_model_len)
        per_stage.append(Qwen4ExpPooledCache(runner, model=NS()).block_bytes)

    assert stage_bytes == max(per_stage)
    assert per_stage[1] > per_stage[0]
    assert stage_bytes < whole_bytes


def test_pooled_cache_pp_disables_cross_stage_compressed_k_and_rejects_pack_main_kv(
    monkeypatch,
):
    """PP > 1 keeps compressed_k unpacked per stage (no KeyError on stage 1)
    and rejects QWEN4_EXP_PACK_MAIN_KV=1."""
    from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import (
        pooled_cache_specs,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.pooled_cache import (
        Qwen4ExpPooledCache,
    )

    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "0")
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)

    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    cfg.parallel_config.pipeline_parallel_size = 4

    layout, _ = pooled_cache_specs(cfg)
    assert layout.compressed_slots == 1
    assert layout.compressed_owners == ()

    # Non-first stage owns every QSA layer's compressed_k on that stage.
    _patch_pp_group(monkeypatch, 1, 4)
    runner = NS(vllm_config=cfg, max_model_len=cfg.model_config.max_model_len)
    cache = Qwen4ExpPooledCache(runner, model=NS())
    stage1_qsa = [
        name.removesuffix(".self_attn")
        for name in cache.specs
        if name.endswith(".self_attn")
    ]
    assert stage1_qsa
    for prefix in stage1_qsa:
        assert f"{prefix}.self_attn.compressed_k" in cache.specs

    # QWEN4_EXP_PACK_MAIN_KV=1 is rejected under PP > 1.
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "1")
    with pytest.raises(ValueError, match="QWEN4_EXP_PACK_MAIN_KV=1"):
        pooled_cache_specs(cfg)
