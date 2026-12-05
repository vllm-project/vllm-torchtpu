# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model structure, layer roles, Engram buckets and the TP8 layout constants."""

import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels.config import Candidates, Config

from . import oracle

pytestmark = pytest.mark.cpu_test

# Text config fields of deepseek-ai/DeepSeek-V4.1-Flash used by the kernels.
HF_TEXT_CONFIG = {
    "vocab_size": 129280,
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 65536,
    },
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "compress_rope_theta": 160000,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 99092,
    "dspark_block_size": 5,
    "dspark_target_layer_ids": [37, 38, 39],
}
QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}


def test_from_hf_is_the_default():
    parsed = Config.from_hf(
        {"quantization_config": QUANT, "text_config": HF_TEXT_CONFIG}
    )
    assert parsed == Config()


@pytest.mark.parametrize(
    "field,value", [("scoring_func", "softmax"), ("num_key_value_heads", 2)]
)
def test_from_hf_rejects_other_models(field, value):
    with pytest.raises(ValueError, match=field):
        Config.from_hf({**HF_TEXT_CONFIG, field: value})


def test_layer_roles():
    specs = Config().layer_specs
    assert [s.compress_ratio for s in specs] == [0, 0] + [2] * 18 + [1] * 20
    owners = {s.layer for s in specs if s.owns_compressor}
    assert owners == {2, 8, 14, 20}
    assert {s.layer for s in specs if s.runs_indexer} == {2, 8, 14, 20, 24, 28, 32, 36}
    assert [specs[i].kv_source for i in (3, 7, 9, 19, 21, 39)] == [2, 2, 8, 14, 20, 20]
    assert [specs[i].index_source for i in (3, 21, 25, 31, 39)] == [2, 20, 24, 28, 36]
    roles = {
        s.layer: s.candidates for s in specs if s.candidates is not Candidates.NONE
    }
    assert roles == {20: Candidates.PUBLISH} | dict.fromkeys(
        (24, 28, 32, 36), Candidates.CONSUME
    )
    assert {s.layer for s in specs if s.engram} == {1, 14}
    assert {s.layer for s in specs if s.dspark_feature} == {37, 38, 39}
    assert [s.compressed_rope for s in specs[:3]] == [False, False, True]
    assert specs[0].kv_source is None and specs[0].index_source is None


def test_reduced_keeps_every_role():
    reduced = Config.reduced()
    assert reduced.layer_specs == Config().layer_specs
    assert reduced.expert_padded > reduced.expert_hidden
    assert reduced.expert_hidden % reduced.w2_block


def test_engram_buckets_match_the_release():
    cfg = Config()
    primes = oracle.engram_primes(
        cfg.engram_layers, cfg.engram_ngram, cfg.engram_heads, cfg.engram_vocab
    )
    assert cfg.engram.primes == tuple(
        tuple(p for n in layer for p in n) for layer in primes
    )
    multipliers = oracle.hash_multipliers(
        cfg.engram_layers, cfg.engram_ngram, cfg.engram_compressed_vocab
    )
    assert cfg.engram.multipliers == tuple(tuple(m) for m in multipliers.tolist())
    assert cfg.engram.num_embeddings == (384006168, 384016682)


def test_tp8_layout():
    cfg = Config()
    layout = cfg.layout
    assert (cfg.expert_padded, cfg.w2_block) == (2560, 512)
    assert (layout.heads, layout.experts, layout.expert_columns) == (8, 48, 320)
    assert (layout.shared_columns, layout.vocab_rows, layout.engram_heads) == (
        288,
        16160,
        1,
    )
    assert [layout.device(r) for r in (0, 1, 2, 5, 7)] == [
        (0, 0, 0),
        (0, 0, 1),
        (1, 0, 0),
        (0, 1, 1),
        (1, 1, 1),
    ]
