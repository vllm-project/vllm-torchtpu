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
"""Static DCP admission: the TPU contract vLLM does not check.

A DCP group must hold one KV head. A violation would be a wrong answer at
runtime, so what is pinned here is that startup refuses it with the admissible
set named, and admits every layout that keeps it, the PCP manager's
DCP = TP x PCP included. tests/distributed/test_kv_head_spanning_dcp.py checks
that an architecture registered as spanning KV heads (distributed/dcp.py) is
exempt from the head rule where its DCP group is wider than a KV head's TP
replicas, and only there.
"""

import itertools
import json
from types import SimpleNamespace

import pytest
import torch

# Initialize vLLM's plugin registry before importing the plugin package.
import vllm  # noqa: F401
from vllm.config import ModelConfig
from vllm.transformers_utils.config import get_config, get_hf_text_config

from vllm_torchtpu.platforms.dcp_validation import (
    DcpStaticSupportValidator,
    admissible_dcp_sizes,
)


def _vllm_config(*, dcp_size=1, tp_size=8, pcp_size=1, kv_heads=2, use_mla=False):
    model_config = None
    if kv_heads is not None:
        model_config = SimpleNamespace(
            get_total_num_kv_heads=lambda: kv_heads,
            use_mla=use_mla,
            architectures=["StockAttentionForCausalLM"],
        )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
        ),
    )


def test_admissible_sizes_follow_ranks_per_head():
    # Qwen3.5-397B: 2 KV heads.
    assert admissible_dcp_sizes(8, 2) == (1, 2, 4)
    assert admissible_dcp_sizes(16, 2) == (1, 2, 4, 8)
    assert admissible_dcp_sizes(32, 2) == (1, 2, 4, 8, 16)
    # Distinct heads on every rank: no group of two ranks shares a head.
    assert admissible_dcp_sizes(1, 2) == (1,)
    assert admissible_dcp_sizes(4, 8) == (1,)
    # Unknown model geometry: no restriction beyond vLLM's own.
    assert admissible_dcp_sizes(8, 0) == (1,)
    # Over TP x PCP: the PCP ranks of one TP rank hold its heads.
    assert admissible_dcp_sizes(2, 2, pcp_size=4) == (1, 2, 4)
    assert admissible_dcp_sizes(2, 1, pcp_size=4) == (1, 2, 4, 8)
    assert admissible_dcp_sizes(4, 8, pcp_size=2) == (1, 2)


def _vllm_dcp_groups(tp, pcp, dcp):
    """The DCP groups over one TP x PCP domain, by a copy of the "Build the DCP
    model-parallel groups" block of vLLM 0.33.0's
    vllm.distributed.parallel_state.initialize_model_parallel (layout
    ExternalDP x DP x PP x PCP x TP; DCP transposes PCP and TP). That block
    builds the groups inline, so the test cannot call it."""
    all_ranks = torch.arange(tp * pcp).reshape(1, 1, 1, pcp, tp)
    dcp_ranks = all_ranks.transpose(-1, -2) if dcp > 1 else all_ranks
    return [g.tolist() for g in dcp_ranks.reshape(-1, dcp).unbind(0)]


def _heads_of(rank, tp, heads):
    """The KV heads global rank `rank` holds: vLLM's TP sharding of the heads
    (replicated when TP exceeds them), the same on every PCP rank."""
    tp_rank = rank % tp
    if tp >= heads:
        return frozenset({tp_rank // (tp // heads)})
    per_rank = heads // tp
    return frozenset(range(tp_rank * per_rank, (tp_rank + 1) * per_rank))


@pytest.mark.parametrize(
    "tp,pcp,heads",
    [
        (tp, pcp, heads)
        # TP 6 and 12 too: with powers of 2 alone, a DCP size that divides
        # TP x PCP and fits in one head's ranks always divides them, so a
        # rule that checked only TP x PCP would pass (TP6 with 2 KV heads:
        # DCP 2 divides 6 but not the 3 ranks of a head).
        for tp, pcp, heads in itertools.product(
            (1, 2, 4, 6, 8, 12, 16, 32), (1, 2, 4, 8), (1, 2, 4, 8, 16)
        )
        if tp % heads == 0 or heads % tp == 0
    ],
)
def test_admissible_sizes_are_those_whose_dcp_groups_hold_one_head(tp, pcp, heads):
    one_head = {
        dcp
        for dcp in range(1, tp * pcp + 1)
        if tp * pcp % dcp == 0
        and all(
            len({_heads_of(r, tp, heads) for r in group}) == 1
            for group in _vllm_dcp_groups(tp, pcp, dcp)
        )
    }
    assert set(admissible_dcp_sizes(tp, heads, pcp)) == one_head


@pytest.mark.parametrize(
    "tp,dcp",
    [(8, 1), (8, 2), (8, 4), (16, 8), (32, 16), (32, 4)],
)
def test_plan_layouts_are_admitted(tp, dcp):
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=tp, dcp_size=dcp)
    )
    assert config.dcp_size == dcp
    assert config.enabled is (dcp > 1)


@pytest.mark.parametrize("tp,dcp", [(8, 8), (16, 16), (32, 32), (4, 4), (6, 2)])
def test_group_crossing_kv_heads_is_rejected(tp, dcp):
    with pytest.raises(ValueError, match="must share one KV head"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=tp, dcp_size=dcp)
        )


def test_qwen3_5_397b_at_tp8_admits_exactly_dcp_1_2_4():
    admitted = set()
    for dcp in (1, 2, 4, 8):
        try:
            DcpStaticSupportValidator.validate_platform_config(
                _vllm_config(tp_size=8, dcp_size=dcp, kv_heads=2)
            )
        except ValueError:
            continue
        admitted.add(dcp)
    assert admitted == {1, 2, 4}


def test_the_head_rule_refusal_names_the_registry():
    """The refusal keeps its words and adds where a registered architecture
    is exempt."""
    with pytest.raises(ValueError) as refused:
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=8, dcp_size=8, kv_heads=2)
        )
    assert str(refused.value) == (
        "A DCP group must share one KV head: with 2 KV heads over TP 8 x PCP 1, "
        "a DCP group of 8 ranks (PCP ranks innermost, then consecutive TP ranks) "
        "holds more than one head, so --decode-context-parallel-size must be one "
        "of [1, 2, 4]. An architecture registered with "
        "register_kv_head_spanning_dcp_architectures (in "
        "vllm_torchtpu.distributed.dcp) is exempt where its DCP group is wider "
        "than a KV head's TP replicas: its own attention kernel serves such a "
        "group."
    )


@pytest.mark.parametrize("tp,pcp,dcp", [(2, 4, 8), (1, 4, 4), (4, 2, 8)])
def test_pcp_manager_layouts_are_admitted(tp, pcp, dcp):
    # The PCP manager's DCP = TP x PCP on a sparse MLA model (the docs'
    # GLM-5.2 example is TP2 / PCP4 / DCP8). MLA checkpoints report their
    # query heads as num_key_value_heads (128 for DeepSeek-V3), but the cache
    # is one latent every rank holds.
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=tp, pcp_size=pcp, dcp_size=dcp, kv_heads=128, use_mla=True)
    )
    assert config.dcp_size == dcp and config.num_kv_heads == 1


# Kimi K3's checkpoint config (moonshotai/Kimi-K3 at 9f62e4e9, the revision its
# recipes pin) with four layers: a kimi_linear text config whose MLA layers
# keep a kv_lora_rank latent, and 96 KV heads.
_KIMI_K3 = {
    "architectures": ["KimiK3ForConditionalGeneration"],
    "model_type": "kimi_k3",
    "text_config": {
        "architectures": ["KimiLinearForCausalLM"],
        "model_type": "kimi_linear",
        "hidden_size": 7168,
        "num_attention_heads": 96,
        "num_key_value_heads": 96,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "num_hidden_layers": 4,
        "vocab_size": 163840,
        "max_position_embeddings": 4096,
        "linear_attn_config": {
            "full_attn_layers": [4],
            "kda_layers": [1, 2, 3],
            "head_dim": 128,
            "num_heads": 96,
            "short_conv_kernel_size": 4,
        },
    },
}


def _kimi_k3_model_config(tmp_path):
    """What the DCP admission reads from Kimi K3's ModelConfig, computed by
    vLLM's own code: the config read as ModelConfig reads it, its
    get_model_arch_config and its use_mla property. A whole ModelConfig needs
    the model class inspected, which needs a GPU or TPU."""
    (tmp_path / "config.json").write_text(json.dumps(_KIMI_K3))
    hf_config = get_config(str(tmp_path), trust_remote_code=False)
    model = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=get_hf_text_config(hf_config),
        revision=None,
        _supports_multimodal_for_mm_prefix=lambda: False,
        # Kimi K3 runs vLLM's (and this plugin's) KimiK3ForConditionalGeneration.
        using_transformers_backend=lambda: False,
    )
    arch = ModelConfig.get_model_arch_config(model)
    model.is_deepseek_mla = arch.is_deepseek_mla
    return SimpleNamespace(
        use_mla=ModelConfig.use_mla.fget(model),
        get_total_num_kv_heads=lambda: arch.total_num_kv_heads,
    )


@pytest.mark.parametrize("dcp", [16, 32])
def test_kimi_k3_decode_layouts_are_admitted_with_vllms_mla_rule(tmp_path, dcp):
    """The Kimi K3 decode recipes run TP32 with DCP 16 or 32. vLLM reports
    Kimi K3's cache as MLA, so the head rule counts one KV head, not the 96
    the checkpoint lists."""
    model_config = _kimi_k3_model_config(tmp_path)
    assert model_config.use_mla
    assert model_config.get_total_num_kv_heads() == 96
    config = DcpStaticSupportValidator.validate_platform_config(
        SimpleNamespace(
            model_config=model_config,
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=dcp,
                tensor_parallel_size=32,
                prefill_context_parallel_size=1,
            ),
        )
    )
    assert config.num_kv_heads == 1


def test_mla_without_pcp_admits_every_divisor_of_tp():
    for dcp in (2, 4, 8):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=8, dcp_size=dcp, kv_heads=128, use_mla=True)
        )


def test_gqa_group_over_tp_x_pcp_crossing_heads_is_rejected():
    # 2 KV heads at TP2 x PCP4: a DCP group of 8 spans both TP ranks.
    DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=2, pcp_size=4, dcp_size=4, kv_heads=2)
    )
    with pytest.raises(ValueError, match="must share one KV head"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=2, pcp_size=4, dcp_size=8, kv_heads=2)
        )


def test_dcp_must_divide_tp_x_pcp_before_the_head_rule():
    with pytest.raises(ValueError, match="divisible"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=8, dcp_size=3)
        )
    with pytest.raises(ValueError, match="divisible"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=2, pcp_size=4, dcp_size=16, use_mla=True)
        )


def test_no_model_config_keeps_only_the_vllm_rule():
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=8, dcp_size=8, kv_heads=None)
    )
    assert config.total_num_kv_heads == 0
