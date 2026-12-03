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
"""Qwen4Exp MTP admission, cache ownership, checkpoint names and rollback."""

from types import SimpleNamespace as NS

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from tests.models.qwen4_exp.experimental.test_parallel import config

from vllm_torchtpu.models.qwen4_exp.experimental.config import (
    max_qsa_speculative_tokens,
    mtp_layer_prefixes,
    native_cache_specs,
    validate_config,
)

# Distinct non-expert MTP tensors of Qwen/Qwen3.8-Flash-Next-FP8
# (model.safetensors.index.json); routed experts follow
# mtp.layers.0.mlp.experts.<e>.{gate,up,down}_proj.{weight,weight_scale_inv}.
CHECKPOINT_MTP_TENSORS = [
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
]


def mtp_config(k=3, tp=8):
    cfg = config(tp=tp, dp=1)
    text = cfg.model_config.hf_text_config
    text.mtp_num_hidden_layers = 1
    text.mtp_use_dedicated_embeddings = False
    text.mtp = {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "num_hidden_layers": 1,
    }
    cfg.cache_config.mamba_cache_mode = "align"
    cfg.speculative_config = spec_config(k)
    return cfg


def spec_config(k):
    return NS(
        method="mtp",
        num_speculative_tokens=k,
        draft_tensor_parallel_size=None,
        use_eagle=lambda: True,
        use_eagle_block_drop=lambda: False,
    )


@pytest.fixture
def pooled(monkeypatch):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")


@pytest.mark.usefixtures("pooled")
@pytest.mark.parametrize("k", [1, 3, 5])
def test_admits_native_mtp_on_unified_pool(k):
    validate_config(mtp_config(k))


@pytest.mark.usefixtures("pooled")
@pytest.mark.parametrize(
    "mutate,error",
    [
        (lambda c: setattr(c.speculative_config, "method", "eagle3"), "method='mtp'"),
        (lambda c: setattr(c.speculative_config, "num_speculative_tokens", 6), "QSA"),
        (
            lambda c: setattr(c.speculative_config, "draft_tensor_parallel_size", 1),
            "draft_tensor_parallel_size",
        ),
        (lambda c: setattr(c.parallel_config, "data_parallel_size", 2), "data_par"),
        (
            lambda c: setattr(
                c.model_config.hf_text_config, "mtp_use_dedicated_embeddings", True
            ),
            "shares the target embeddings",
        ),
        (
            lambda c: setattr(
                c.model_config.hf_text_config, "mtp_num_hidden_layers", 2
            ),
            "exactly one",
        ),
        (lambda c: setattr(c.cache_config, "mamba_cache_mode", "all"), "mamba_cache"),
    ],
)
def test_rejects_unsupported_mtp(mutate, error):
    cfg = mtp_config()
    mutate(cfg)
    with pytest.raises(ValueError, match=error):
        validate_config(cfg)


def test_rejects_mtp_without_unified_pool(monkeypatch):
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    cfg = mtp_config()
    cfg.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="unified block pool"):
        validate_config(cfg)


def test_ring_bound_matches_compression_geometry():
    cfg = mtp_config()
    # Eight ring rows, compression ratio four: windows of up to six tokens.
    assert max_qsa_speculative_tokens(cfg.model_config.hf_text_config) == 5


def test_specs_add_mtp_qsa_owner_and_state_checkpoints():
    from tests.models.qwen4_exp.experimental.runner.test_pool import pool_config

    cfg = pool_config(tp=8)
    cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1
    plain_specs = native_cache_specs(cfg)
    cfg.speculative_config = spec_config(3)
    specs = native_cache_specs(cfg)
    assert mtp_layer_prefixes(cfg) == ["mtp.layers.48"]
    base = "mtp.layers.48.self_attn"
    assert {base, base + ".compressed_k", base + ".raw_ring"} <= specs.keys()
    assert specs[base] == specs["model.layers.3.self_attn"]
    assert specs[base + ".raw_ring"] == specs["model.layers.3.self_attn.raw_ring"]
    assert specs["model.layers.0.linear_attn"].num_speculative_blocks == 3
    assert specs["model.layers.1.ple"].num_speculative_blocks == 3

    assert not any(name.startswith("mtp.") for name in plain_specs)
    assert plain_specs["model.layers.0.linear_attn"].num_speculative_blocks == 0
    assert plain_specs["model.layers.1.ple"].num_speculative_blocks == 0


@pytest.mark.parametrize("prefix", [False, True])
def test_pool_plan_covers_mtp_layers_with_uniform_pages(prefix):
    from tests.models.qwen4_exp.experimental.runner.test_pool import pool_config
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import (
        pooled_cache_specs,
    )

    cfg = pool_config(tp=8)
    cfg.cache_config.enable_prefix_caching = prefix
    cfg.cache_config.mamba_cache_mode = "align" if prefix else "none"
    cfg.model_config.hf_text_config.mtp_num_hidden_layers = 1
    cfg.speculative_config = spec_config(3)
    layout, specs = pooled_cache_specs(cfg)
    assert {spec.page_size_bytes for spec in specs.values()} == {layout.page_bytes}
    groups = get_kv_cache_groups(cfg, specs)
    names = {name for group in groups for name in group.layer_names}
    assert names == specs.keys()
    for group in groups:
        if isinstance(group.kv_cache_spec, MambaSpec):
            assert group.kv_cache_spec.num_speculative_blocks == 3


def test_checkpoint_names_map_onto_draft_modules():
    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import mtp_checkpoint_name

    assert mtp_checkpoint_name("model.language_model.embed_tokens.weight") is None
    assert mtp_checkpoint_name("lm_head.weight") is None
    assert mtp_checkpoint_name("model.language_model.layers.3.mlp.gate.weight") is None
    mapped = [mtp_checkpoint_name(name) for name in CHECKPOINT_MTP_TENSORS]
    assert all(name.startswith("model.") for name in mapped)
    assert mapped[0] == "model.fc_embedding.weight"
    assert (
        mtp_checkpoint_name("mtp.layers.0.mlp.experts.7.up_proj.weight_scale_inv")
        == "model.layers.0.mlp.experts.7.up_proj.weight_scale_inv"
    )


def test_draft_quant_config_renames_only_mtp_layers():
    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import draft_quant_config

    ignored = [
        "lm_head",
        "model.layers.3.mlp.gate",
        "mtp.fc_embedding",
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.self_attn.q_proj",
    ]
    target = NS(ignored_layers=ignored, weight_block_size=[128, 128])
    draft = draft_quant_config(target, 48)
    assert target.ignored_layers is ignored and ignored[3].startswith("mtp.layers.0.")
    assert draft.ignored_layers == [
        "lm_head",
        "model.layers.3.mlp.gate",
        "mtp.fc_embedding",
        "mtp.layers.48.mlp.shared_expert.gate_proj",
        "mtp.layers.48.self_attn.q_proj",
    ]
    assert draft.weight_block_size == [128, 128]
    assert draft_quant_config(None, 48) is None


@pytest.fixture
def cpu_vllm_config():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


@pytest.mark.usefixtures("cpu_vllm_config")
def test_predictor_fuses_upstream_inputs_and_returns_both_streams(monkeypatch):
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import (
        q4exp_text_config,
    )
    from torch import nn

    from vllm_torchtpu.models.qwen4_exp.experimental import mtp

    text = q4exp_text_config(
        hidden_size=8, hc_count=4, hc_lowrank=4, vocab_size=16, num_hidden_layers=2
    )
    seen = {}

    class Layer(nn.Module):
        def __init__(self, cfg, index, prefix, *, layer_type):
            super().__init__()
            assert (index, prefix, layer_type) == (2, "mtp.layers.2", "full_attention")
            self.self_attn = NS(prefix=prefix + ".self_attn")

        def forward(
            self,
            hidden,
            positions,
            input_ids,
            starts,
            ngram,
            slots,
            context,
            valid,
            main,
            compressed,
        ):
            seen.update(context=context, valid=valid, positions=positions)
            return hidden * 2

    monkeypatch.setattr(mtp, "Qwen4ExpDecoderLayer", Layer)
    monkeypatch.setattr(mtp, "VocabParallelEmbedding", nn.Embedding)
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
    cfg = NS(model_config=NS(hf_text_config=text), additional_config={})
    with torch.device("cpu"):
        predictor = mtp.Qwen4ExpMultiTokenPredictor(cfg, ["mtp.layers.2"])
    # The draft serves every token bucket from one graph.
    assert predictor.layers[0].self_attn.single_graph
    predictor = predictor.to(torch.bfloat16)
    for p in predictor.parameters():
        p.data.normal_(0, 0.2)
    ids = torch.tensor([3, 5, 7])
    target = torch.randn(3, 32).to(torch.bfloat16)

    def rms(x, w):
        x = x.float()
        normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return normed * (1 + w.float())

    emb = rms(predictor.embed_tokens(ids), predictor.pre_fc_norm_embedding.weight)
    emb = emb @ predictor.fc_embedding.weight.float().T
    # One RMSNorm over all hc*H elements, then the shared per-stream fc.
    hid = rms(target, predictor.pre_fc_norm_hidden.weight).reshape(3, 4, 8)
    hid = hid @ predictor.fc_hidden.weight.float().T
    expected = (hid + emb[:, None]).reshape(3, 32)
    fused = predictor.fuse_inputs(ids, target)
    torch.testing.assert_close(fused.float(), expected, rtol=3e-2, atol=3e-2)
    expected = fused

    metadata = NS(
        query_start_loc=torch.tensor([0, 2, 2, 2]),
        seq_lens=torch.tensor([9, 5, 0]),
        block_tables=torch.zeros(3, dtype=torch.int32),
    )
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: NS(attn_metadata={"mtp.layers.2.self_attn": metadata}),
    )
    sample, multi = predictor(ids, torch.tensor([7, 8, 0]), target, None, 0)
    torch.testing.assert_close(multi, expected * 2)
    assert sample.shape == (3, 8)
    torch.testing.assert_close(
        sample, predictor.hyper_connection_mixer.mix(expected * 2)[0]
    )
    assert seen["context"].tolist() == [7, 5, 0]
    assert seen["valid"].tolist() == [True, True, False]
    assert seen["positions"].dtype == torch.int64


def test_ple_checkpoint_addressing_follows_read_offsets():
    from vllm_torchtpu.models.qwen4_exp.experimental.model import (
        ple_speculative_state,
    )

    assert ple_speculative_state(NS(mamba_ckpt_indices=None)) is None
    offsets = torch.zeros(32, dtype=torch.int32)
    offsets[10], offsets[20] = 2, 3
    read, ckpt, windowed = ple_speculative_state(
        NS(
            mamba_ckpt_indices=torch.tensor(
                [[10, 11, 12, 13], [20, 21, 22, 23], [5, 6, 7, 8], [0, 0, 0, 0]]
            ),
            mamba_state_indices=torch.tensor([10, 20, 5, 0]),
            mamba_slot_read_offsets=offsets,
            mamba_request_distribution=torch.tensor([2, 2, 3]),
        )
    )
    assert read.tolist() == [12, 23, 5, 0]
    assert ckpt.dtype == torch.int32
    assert windowed.tolist() == [True, True, False, False]


def _short_conv_reference(history, x, state_len):
    """Window carried after appending ``x`` to ``history`` (oldest first)."""
    return np.concatenate([history, x])[-state_len:]


@pytest.mark.parametrize("length", [1, 2, 4])
def test_per_position_ple_windows_match_truncated_chunks(length):
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pool import (
        speculative_history_windows,
    )

    rng = np.random.default_rng(length)
    state_len, channels, window = 9, 3, 4
    history = rng.normal(size=(2, state_len, channels)).astype(np.float32)
    x = rng.normal(size=(length + 3, channels)).astype(np.float32)
    starts = jnp.asarray([0, length, length + 3], jnp.int32)
    windows = np.asarray(
        speculative_history_windows(
            jnp.asarray(x),
            jnp.asarray(history),
            starts,
            jnp.asarray([True, False]),
            window,
        )
    )
    for t in range(min(length, window)):
        np.testing.assert_array_equal(
            windows[0, t], _short_conv_reference(history[0], x[: t + 1], state_len)
        )
    # Without initial state the pre-chunk history reads as zeros.
    for t in range(3):
        expected = _short_conv_reference(
            np.zeros_like(history[1]), x[length : length + t + 1], state_len
        )
        np.testing.assert_array_equal(windows[1, t], expected)


def test_ple_rollback_selects_last_accepted_window():
    """Selecting checkpoint ``accepted`` equals never seeing rejected drafts."""
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pool import (
        speculative_history_windows,
    )

    rng = np.random.default_rng(7)
    state_len, channels, k = 9, 2, 3
    truth = rng.normal(size=(64, channels)).astype(np.float32)
    history = np.zeros((state_len, channels), np.float32)
    clean = np.zeros((state_len, channels), np.float32)
    context, initial = 0, False
    while context + k + 1 < len(truth):
        accepted = int(rng.integers(0, k + 1))
        chunk = truth[context : context + k + 1].copy()
        chunk[accepted + 1 :] += 100.0  # rejected drafts
        windows = np.asarray(
            speculative_history_windows(
                jnp.asarray(chunk),
                jnp.asarray(history[None]),
                jnp.asarray([0, k + 1], jnp.int32),
                jnp.asarray([initial]),
                k + 1,
            )
        )
        history = windows[0, accepted]
        clean = _short_conv_reference(
            clean, truth[context : context + accepted + 1], state_len
        )
        np.testing.assert_array_equal(history, clean)
        context += accepted + 1
        initial = True


def test_ngram_context_reads_device_verified_tokens():
    from vllm_torchtpu.models.qwen4_exp.experimental.inputs import (
        merge_recent_ngram_context,
        pack_recent_record,
    )

    # Previous step: request at row 1 had context 10 (tokens 8, 9 before it)
    # and verified [b, d1, d2, d3] = [50, 51, 52, 53] at positions 10..13.
    tokens = torch.zeros((3, 6), dtype=torch.int64)
    tokens[1] = torch.tensor([8, 9, 50, 51, 52, 53])
    recent_context = torch.tensor([0, 10, 0])
    lengths = torch.tensor([0, 4, 0])
    recent = pack_recent_record(tokens, recent_context, lengths)
    # The host store still holds placeholders (-1) past position 10.
    for accepted, expected in [(0, [9, 50]), (1, [50, 51]), (2, [51, 52])]:
        context = torch.tensor([10 + accepted + 1, 4])
        host = torch.tensor([[-1, -1], [2, 3]])
        if accepted == 0:
            host[0] = torch.tensor([9, -1])
        merged = merge_recent_ngram_context(
            host, recent, torch.tensor([1, -1]), context
        )
        assert merged[0].tolist() == expected
        assert merged[1].tolist() == [2, 3]  # no previous record: host value


@pytest.mark.usefixtures("cpu_vllm_config")
def test_draft_loads_every_checkpoint_mtp_tensor(monkeypatch):
    """Real decoder layer/QSA/HC modules; only the MoE block is stubbed."""
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import (
        q4exp_text_config,
    )
    from torch import nn
    from vllm.config import CompilationMode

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

    loaded_moe = []

    class Loader:
        def __init__(self, module):
            self.module = module

        def load_weights(self, weights, mapper):
            names = [name for name, _ in weights]
            loaded_moe.extend(f"{self.module.prefix}.{name}" for name in names)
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
    context = {}
    cfg = NS(
        model_config=NS(hf_text_config=text, max_model_len=256),
        cache_config=NS(cache_dtype="auto"),
        device_config=NS(device="cpu"),
        compilation_config=NS(
            mode=CompilationMode.NONE, static_forward_context=context
        ),
        additional_config={},
        quant_config=NS(ignored_layers=["mtp.layers.0.mlp.gate"]),
        speculative_config=spec_config(3),
    )
    monkeypatch.setattr(model, "use_unified_pool", lambda: True)
    with torch.device("cpu"):
        draft = mtp.Qwen4ExpMTP(vllm_config=cfg, prefix="")
    attention = draft.model.layers[0].self_attn
    assert context["mtp.layers.2.self_attn"] is attention
    assert attention.prefix == "mtp.layers.2.self_attn"
    assert draft.model.layers[0].ple is None
    assert draft.model.layers[0].layer_type == "full_attention"
    # The draft serves every token bucket from one graph: its HCs take no
    # token-count dependent prefill tile.
    from vllm_torchtpu.models.qwen4_exp.experimental.hyperconnection import (
        GatedResidual,
    )

    hcs = [m for m in draft.modules() if isinstance(m, GatedResidual)]
    assert hcs
    for hc in hcs:
        assert (hc.prefill_up_tile, hc.prefill_norm_tile, hc.prefill_full_tile) == (
            0,
            0,
            0,
        )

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

    checkpoint = [
        ("model.language_model.embed_tokens.weight", torch.zeros(32, 16)),
        ("lm_head.weight", torch.zeros(32, 16)),
        ("model.language_model.layers.1.mlp.gate.weight", torch.zeros(1)),
    ] + [(name, tensor(name)) for name in CHECKPOINT_MTP_TENSORS]
    draft.load_weights(iter(checkpoint))
    assert sorted(loaded_moe) == sorted(
        "mtp.layers.2.mlp." + name.removeprefix("mtp.layers.0.mlp.")
        for name in CHECKPOINT_MTP_TENSORS
        if ".mlp." in name
    )
    torch.testing.assert_close(
        draft.model.fc_hidden.weight,
        dict(checkpoint)["mtp.fc_hidden.weight"],
    )
    with pytest.raises(ValueError, match="Incomplete Qwen4Exp MTP checkpoint"):
        draft.load_weights(
            iter(
                (name, tensor(name))
                for name in CHECKPOINT_MTP_TENSORS
                if name != "mtp.pre_fc_norm_hidden.weight"
            )
        )


@pytest.mark.usefixtures("cpu_vllm_config")
def test_draft_rows_match_all_token_step_at_those_rows(monkeypatch):
    """Row-selected step 0 equals the all-token step at the selected rows.

    Real decoder layer and hyper-connections; the MoE and the QSA attention
    are row-wise stand-ins. The stand-in attention also checks that the
    rows step still hands every token to QSA (its cache writes).
    """
    from tests.models.qwen4_exp.experimental.qwen38_test_utils import (
        q4exp_text_config,
    )
    from torch import nn
    from vllm.config import CompilationMode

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

        def forward(self, x):
            return torch.tanh(x.float() * 1.5).to(x.dtype)

    monkeypatch.setattr(model, "Qwen3NextSparseMoeBlock", MoE)
    monkeypatch.setattr(
        model, "get_tp_group", lambda: NS(rank_in_group=0, world_size=1)
    )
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
    cfg = NS(
        model_config=NS(hf_text_config=text, max_model_len=256),
        cache_config=NS(cache_dtype="auto"),
        device_config=NS(device="cpu"),
        compilation_config=NS(mode=CompilationMode.NONE, static_forward_context={}),
        additional_config={},
        quant_config=None,
        speculative_config=spec_config(3),
    )
    monkeypatch.setattr(model, "use_unified_pool", lambda: True)
    torch.manual_seed(0)
    with torch.device("cpu"):
        draft = mtp.Qwen4ExpMTP(vllm_config=cfg, prefix="")
    draft = draft.to(torch.bfloat16)
    for p in draft.parameters():
        p.data.normal_(0, 0.2)
    attention = draft.model.layers[0].self_attn
    attended = []

    def forward_with_indices(
        hidden,
        positions,
        metadata,
        rows=None,
        reduce=True,
        replicated_indexer=False,
        token_shard=False,
        decode_token_shard=False,
    ):
        attended.append((len(hidden), None if rows is None else rows.tolist()))
        output = torch.sin(hidden.float() * 3 + positions[:, None].float() / 7)
        output = output.to(hidden.dtype)
        if rows is not None:
            keep = (rows >= 0)[:, None]
            output = torch.where(keep, output[rows.clamp_min(0)], 0)
        return output, None

    monkeypatch.setattr(attention, "forward_with_indices", forward_with_indices)
    metadata = NS(
        query_start_loc=torch.tensor([0, 3, 7, 7]),
        seq_lens=torch.tensor([12, 9, 0]),
        block_tables=torch.zeros(3, dtype=torch.int32),
    )
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: NS(attn_metadata={"mtp.layers.2.self_attn": metadata}),
    )
    ids = torch.tensor([3, 5, 7, 1, 2, 9, 4, 0])
    positions = torch.tensor([9, 10, 11, 5, 6, 7, 8, 0])
    target = torch.randn(8, 64).to(torch.bfloat16)
    sample, multi = draft(ids, positions, target)
    rows = torch.tensor([2, 6, 6, -1])
    row_sample, row_multi = draft(ids, positions, target, draft_rows=rows)
    assert attended == [(8, None), (8, [2, 6, 6, -1])]
    assert row_sample.shape == (4, 16) and row_multi.shape == (4, 64)
    picked = rows.clamp_min(0)[:3]
    torch.testing.assert_close(row_multi[:3], multi[picked], rtol=0, atol=0)
    torch.testing.assert_close(row_sample[:3], sample[picked], rtol=0, atol=0)
    assert torch.isfinite(row_multi[3].float()).all()


def _draft_rows_trace_inputs(dims, *, tokens, rows, buckets):
    """Trace a draft-step-0-shaped forward as support_torch_compile does
    (dims marked dynamic, dynamic=False, guards dropped) and return each
    bucket's concrete placeholder shapes, built the way vLLM's piecewise
    backend builds them (create_concrete_args)."""
    import torch._dynamo
    from vllm.compilation.piecewise_backend import create_concrete_args

    def step0(input_ids, positions, hidden_states, draft_rows):
        hidden = hidden_states + (input_ids + positions)[:, None].to(hidden_states)
        picked = hidden[draft_rows.clamp_min(0)]
        return torch.where((draft_rows >= 0)[:, None], picked, 0)

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    args = {
        "input_ids": torch.zeros(tokens, dtype=torch.int64),
        "positions": torch.zeros(tokens, dtype=torch.int64),
        "hidden_states": torch.zeros(tokens, 8),
        "draft_rows": torch.full((rows,), -1, dtype=torch.int64),
    }
    for name, dim in dims.items():
        torch._dynamo.mark_dynamic(args[name], dim)
    torch._dynamo.reset()
    torch.compile(step0, backend=backend, fullgraph=True, dynamic=False)(**args)
    (graph,) = graphs
    shapes = {}
    for size in buckets:
        concrete = [
            tuple(a.shape)
            for a in create_concrete_args(graph, size)
            if isinstance(a, torch.Tensor)
        ]
        shapes[size] = concrete
    return shapes


def test_draft_rows_static_across_token_buckets():
    """vLLM compiles the draft once per token bucket by setting every trace
    symbol to the bucket size. draft_rows must therefore not be dynamic, or
    bucket 256's program expects s64[256] rows while a step passes the
    request-sized ones (RuntimeProgramInputMismatch on TPU)."""
    from vllm_torchtpu.models.qwen4_exp.experimental import mtp

    assert "draft_rows" not in mtp.QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS
    # Trace at tokens == rows: the worst case, duck sizing would share a
    # symbol between the two if draft_rows were dynamic.
    shapes = _draft_rows_trace_inputs(
        mtp.QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS, tokens=32, rows=32, buckets=(64, 256)
    )
    for size, concrete in shapes.items():
        assert (size,) in concrete  # input_ids / positions follow the bucket
        assert (size, 8) in concrete
        assert concrete[-1] == (32,)  # draft_rows stays at its fixed length
    # The pre-fix dims reproduce the failure: draft_rows takes the bucket size.
    broken = _draft_rows_trace_inputs(
        {**mtp.QWEN4_EXP_MTP_DYNAMIC_ARG_DIMS, "draft_rows": 0},
        tokens=64,
        rows=32,
        buckets=(256,),
    )
    assert broken[256][-1] == (256,)


@pytest.mark.parametrize(
    "name, local_ids, unused",
    [
        ("model.language_model.embed_tokens.weight", {0, 1}, True),
        ("mtp.layers.0.mlp.experts.5.gate_proj.weight_scale_inv", {0, 1}, True),
        ("mtp.layers.0.mlp.experts.1.gate_proj.weight_scale_inv", {0, 1}, False),
        ("mtp.layers.0.mlp.experts.5.gate_proj.weight_scale_inv", None, False),
        ("mtp.layers.0.mlp.experts.5.gate_proj.weight", {0, 1}, False),
    ],
)
def test_mtp_skips_target_tensors_and_remote_expert_block_scales(
    name, local_ids, unused
):
    from vllm_torchtpu.models.qwen4_exp.experimental.mtp import Qwen4ExpMTP

    draft = NS(_unused_check_local_ids=local_ids)
    assert Qwen4ExpMTP.is_unused_checkpoint_weight(draft, name) is unused


def test_replicated_lookup_matches_vocab_parallel_bounds():
    from vllm_torchtpu.models.qwen4_exp.experimental.model import replicated_lookup

    table = torch.arange(1, 25, dtype=torch.bfloat16).reshape(6, 4)
    ids = torch.tensor([0, 5, -1, 6, 100, 2], dtype=torch.int32)
    got = replicated_lookup(table, ids)
    assert got.shape == (6, 4) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got[0], table[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], table[5], rtol=0, atol=0)
    torch.testing.assert_close(got[5], table[2], rtol=0, atol=0)
    assert (got[2] == 0).all()
    assert (got[3] == 0).all()
    assert (got[4] == 0).all()


def test_draft_embed_h8_routes_through_h8_and_falls_back(monkeypatch):
    import vllm.distributed as vllm_dist

    from vllm_torchtpu.models.qwen4_exp.experimental import mtp

    class _FakeEmb(torch.nn.Module):
        tp_size = 8

        def __init__(self):
            super().__init__()
            self.table = torch.arange(1, 33, dtype=torch.bfloat16).reshape(8, 4)

        def _tpu_partial(self, input_ids):
            return self.table[input_ids.long()]

        def forward(self, input_ids):
            raise AssertionError("stock forward should not run when embed_h8 is active")

    pred = object.__new__(mtp.Qwen4ExpMultiTokenPredictor)
    torch.nn.Module.__init__(pred)
    pred.embed_tokens = _FakeEmb()
    pred.embed_h8 = True
    pred.embed_repl = False

    ids = torch.tensor([1, 3, 5], dtype=torch.int32)
    h8_calls = []
    ar_calls = []

    fake_tp_ar = NS(
        use_kernel=lambda x: True,
        kernel_all_reduce=lambda x: (h8_calls.append(tuple(x.shape)) or x * 2),
    )
    monkeypatch.setattr(mtp, "_load_tp_ar_decode", lambda: fake_tp_ar)
    monkeypatch.setattr(
        vllm_dist,
        "tensor_model_parallel_all_reduce",
        lambda x: (ar_calls.append(tuple(x.shape)) or x * 3),
    )

    out_h8 = pred.embed(ids)
    assert h8_calls == [(3, 4)] and not ar_calls
    torch.testing.assert_close(out_h8, pred.embed_tokens._tpu_partial(ids) * 2)

    # When H8 declines the tensor (or module absent), fall back to stock TP all-reduce.
    fake_tp_ar.use_kernel = lambda x: False
    out_ar = pred.embed(ids)
    assert ar_calls == [(3, 4)]
    torch.testing.assert_close(out_ar, pred.embed_tokens._tpu_partial(ids) * 3)

    monkeypatch.setattr(mtp, "_load_tp_ar_decode", lambda: None)
    out_ar2 = pred.embed(ids)
    assert len(ar_calls) == 2
    torch.testing.assert_close(out_ar2, pred.embed_tokens._tpu_partial(ids) * 3)


def test_draft_and_target_replicated_embedding_bind_and_forward(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import model as qmodel
    from vllm_torchtpu.models.qwen4_exp.experimental import mtp
    from vllm_torchtpu.spec_decode import utils as sd_utils

    full_table = torch.arange(1, 41, dtype=torch.bfloat16).reshape(10, 4)

    class _FakeSharedEmb(torch.nn.Module):
        tp_size = 4
        org_vocab_size = 10
        embedding_dim = 4

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.zeros(3, 4, dtype=torch.bfloat16), requires_grad=False
            )

        def forward(self, input_ids):
            raise AssertionError("collective forward should be bypassed")

    def _make_draft(repl: bool, tgt: bool, h8: bool = False):
        draft = object.__new__(mtp.Qwen4ExpMTP)
        torch.nn.Module.__init__(draft)
        pred = object.__new__(mtp.Qwen4ExpMultiTokenPredictor)
        torch.nn.Module.__init__(pred)
        pred.embed_tokens = _FakeSharedEmb()
        pred.embed_repl = repl
        pred.embed_repl_tgt = tgt
        pred.embed_h8 = h8
        draft.model = pred
        return draft

    # Rank disagreement must fail-stop.
    monkeypatch.setattr(mtp, "_gather_tp_agreement", lambda vec: [[1, 1], [0, 0]])
    with pytest.raises(RuntimeError, match="differ across TP ranks"):
        _make_draft(True, True).bind_replicated_embedding()

    # TARGET_EMBED_REPL without DRAFT_EMBED_REPL must fail-stop.
    monkeypatch.setattr(mtp, "_gather_tp_agreement", lambda vec: [list(vec), list(vec)])
    with pytest.raises(ValueError, match="VLLM_TPU_TARGET_EMBED_REPL=1 needs"):
        _make_draft(False, True).bind_replicated_embedding()

    # Quantized embedding must be rejected.
    qdraft = _make_draft(True, False)
    qdraft.model.embed_tokens.weight_scale = torch.ones(3)
    with pytest.raises(ValueError, match="unquantized shared embedding"):
        qdraft.bind_replicated_embedding()

    # Unbound embed_full fails-stop on embed().
    unbound = _make_draft(True, False)
    with pytest.raises(RuntimeError, match="never bound"):
        unbound.model.embed(torch.tensor([0, 1], dtype=torch.int32))

    # Full bind: DRAFT_EMBED_REPL + TARGET_EMBED_REPL takes precedence over H8 and
    # binds the same tensor onto both draft.model.embed_full and emb._q38_repl_table.
    monkeypatch.setattr(
        sd_utils,
        "gather_sharded_weight",
        lambda emb: (full_table, 10, 4, emb.weight.dtype),
    )
    draft = _make_draft(True, True, h8=True)
    assert draft.bind_replicated_embedding() is True
    assert draft.model.embed_full is full_table
    assert draft.model.embed_tokens._q38_repl_table is full_table

    ids = torch.tensor([0, 9, -1, 12], dtype=torch.int32)
    expected = qmodel.replicated_lookup(full_table, ids)
    torch.testing.assert_close(draft.embed_input_ids(ids), expected, rtol=0, atol=0)

    # Qwen4ExpBackbone._embed_tokens uses _q38_repl_table with no collective call.
    backbone = object.__new__(qmodel.Qwen4ExpBackbone)
    torch.nn.Module.__init__(backbone)
    backbone.embed_tokens = draft.model.embed_tokens
    torch.testing.assert_close(backbone._embed_tokens(ids), expected, rtol=0, atol=0)

    # _ReplicatedTargetEmbedding.forward also routes direct emb(ids) calls cleanly.
    repl_emb = object.__new__(qmodel._ReplicatedTargetEmbedding)
    torch.nn.Module.__init__(repl_emb)
    repl_emb.register_buffer("_q38_repl_table", full_table, persistent=False)
    torch.testing.assert_close(repl_emb(ids), expected, rtol=0, atol=0)


def test_draft_lm_head_hidden_major_copies_shared_head_and_preserves_logits(
    monkeypatch,
):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_torchtpu.models.qwen4_exp.experimental import envs, mtp

    def _make_head(weight: torch.Tensor, bias: torch.Tensor | None = None):
        head = object.__new__(ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        head.bias = (
            torch.nn.Parameter(bias.clone(), requires_grad=False)
            if bias is not None
            else None
        )
        head.quant_method = UnquantizedEmbeddingMethod()
        return head

    g = torch.Generator().manual_seed(7)
    w = torch.randn(32, 16, generator=g, dtype=torch.bfloat16)
    b = torch.randn(32, generator=g, dtype=torch.bfloat16)
    x = torch.randn(5, 16, generator=g, dtype=torch.bfloat16)

    shared_head = _make_head(w)
    lp = NS(head_dtype=None)
    target = NS(lm_head=shared_head, logits_processor=lp, model=NS(embed_tokens=None))
    draft = object.__new__(mtp.Qwen4ExpMTP)
    torch.nn.Module.__init__(draft)
    draft.lm_head = shared_head
    draft.logits_processor = lp
    draft.model = NS(embed_tokens=None)

    monkeypatch.setattr(envs, "VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT", True)
    census = draft.arm_hidden_major_lm_head(target)
    assert "own hidden-major copy" in census["draft"]
    assert "kept [vocab, hidden]" in census["verify"]
    # Target head stays untouched in [vocab, hidden]; draft gets hidden-major copy.
    assert target.lm_head is shared_head
    assert tuple(target.lm_head.weight.shape) == (32, 16)
    assert type(target.lm_head.quant_method) is UnquantizedEmbeddingMethod
    assert draft.lm_head is not shared_head
    assert tuple(draft.lm_head.weight.shape) == (16, 32)
    assert isinstance(draft.lm_head.quant_method, mtp.HiddenMajorLMHeadMethod)

    got = draft.lm_head.quant_method.apply(draft.lm_head, x)
    want = torch.nn.functional.linear(x, w)
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

    # Idempotent on repeat call.
    census2 = draft.arm_hidden_major_lm_head(target)
    assert "already hidden-major" in census2["draft"]

    # Bias path and embedding() refusal.
    biased = _make_head(w, b)
    biased_copy = mtp.hidden_major_head_copy(biased)
    got_b = biased_copy.quant_method.apply(biased_copy, x, bias=biased_copy.bias)
    want_b = torch.nn.functional.linear(x, w, b)
    torch.testing.assert_close(got_b, want_b, rtol=1e-2, atol=1e-2)
    with pytest.raises(RuntimeError, match="not an embedding table"):
        biased_copy.quant_method.embedding(biased_copy, torch.tensor([0]))

    # Unshared draft head relayouts in place.
    own_head = _make_head(w)
    unshared_draft = NS(
        lm_head=own_head, logits_processor=lp, model=NS(embed_tokens=None)
    )
    census_own = mtp.arm_draft_lm_head_hidden_major(target, unshared_draft)
    assert "hidden-major in place" in census_own["draft"]
    assert unshared_draft.lm_head is own_head
    assert tuple(own_head.weight.shape) == (16, 32)

    # Tied head is refused.
    tied_head = _make_head(w)
    tied_draft = NS(
        lm_head=tied_head,
        logits_processor=lp,
        model=NS(embed_tokens=NS(weight=tied_head.weight)),
    )
    with pytest.raises(ValueError, match="tied to the input embedding"):
        mtp.arm_draft_lm_head_hidden_major(None, tied_draft)


def test_draft_no_index_state_rejected_on_kv_producer(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import envs, mtp

    assert mtp.draft_kv_producer(NS(kv_transfer_config=None)) is False
    assert (
        mtp.draft_kv_producer(NS(kv_transfer_config=NS(kv_role="kv_consumer"))) is False
    )
    assert (
        mtp.draft_kv_producer(NS(kv_transfer_config=NS(kv_role="kv_producer"))) is True
    )
    assert mtp.draft_kv_producer(NS(kv_transfer_config=NS(kv_role="kv_both"))) is True

    draft = object.__new__(mtp.Qwen4ExpMTP)
    torch.nn.Module.__init__(draft)
    draft.model = NS(embed_tokens=None)
    draft.kv_producer = True
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_LMH_HIDDEN_MAJOR_DRAFT", False)
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE=1"):
        draft.bind_shared_selection(NS(), max_tokens=64)


@pytest.mark.parametrize("meta_i32", [False, True])
def test_mtp_meta_i32_keeps_ragged_metadata_int32(monkeypatch, meta_i32):
    """``Qwen4ExpMultiTokenPredictor.meta_i32`` switches ragged metadata dtypes
    between int64 (default) and int32 (for DRAFT_ASM_ONE / DRAFT_ASM_CAP)."""
    from vllm_torchtpu.models.qwen4_exp.experimental import mtp

    seen = []

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = NS(prefix="mtp.layers.2.self_attn")

        def forward(
            self,
            hidden,
            positions,
            input_ids,
            starts,
            ngram_context,
            state_slots,
            context,
            valid_tokens,
            main_tables,
            comp_tables,
        ):
            seen.append(("all", positions.dtype, input_ids.dtype, context.dtype))
            return hidden

        def forward_rows(
            self,
            hidden,
            positions,
            rows,
            starts,
            state_slots,
            context,
            main_tables,
            comp_tables,
        ):
            seen.append(("rows", positions.dtype, rows.dtype, context.dtype))
            return hidden[: rows.shape[0]]

    pred = object.__new__(mtp.Qwen4ExpMultiTokenPredictor)
    torch.nn.Module.__init__(pred)
    pred.layers = torch.nn.ModuleList([_FakeLayer()])
    pred.hyper_connection_mixer = NS(mix=lambda h: (h[:, :4], None))
    pred.mk_tail = None
    pred.meta_i32 = meta_i32
    pred.fuse_inputs = lambda ids, h, emb=None: h

    md = NS(
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
    )
    monkeypatch.setattr(
        mtp,
        "get_forward_context",
        lambda: NS(attn_metadata={"mtp.layers.2.self_attn": md}),
    )

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    pos = torch.tensor([3, 4, 4, 5], dtype=torch.int32)
    hid = torch.zeros((4, 8), dtype=torch.bfloat16)
    rows = torch.tensor([1, 3], dtype=torch.int32)

    pred(ids, pos, hid, None, step=0, rows=None)
    pred(ids, pos, hid, None, step=0, rows=rows)

    want_dtype = torch.int32 if meta_i32 else torch.int64
    assert seen == [
        ("all", want_dtype, want_dtype, want_dtype),
        ("rows", want_dtype, want_dtype, want_dtype),
    ]
