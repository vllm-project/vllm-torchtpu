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
"""Static DCP admission: the two TPU contracts vLLM does not check.

A DCP group must hold one KV head, and the Raiden connector has no
dp x tp x dcp consumer layout. Each violation would be a wrong answer at
runtime, so what is pinned here is that startup refuses it with the admissible
set named, and admits every layout that keeps them, the PCP manager's
DCP = TP x PCP included. An architecture registered as spanning KV heads
(distributed/dcp.py) is exempt from the head rule where its DCP group is wider
than a KV head's TP replicas, and only there.
"""

import itertools
import json
from types import SimpleNamespace

import pytest
import torch

# Initialize vLLM's plugin registry before importing the plugin package.
import vllm  # noqa: F401
from vllm.config import KVTransferConfig, ModelConfig, ParallelConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.transformers_utils.config import get_config, get_hf_text_config

from vllm_torchtpu.distributed import dcp as distributed_dcp
from vllm_torchtpu.platforms.dcp_validation import (
    DcpStaticSupportValidator,
    _child_configs,
    admissible_dcp_sizes,
)

_TPU_CONNECTOR = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"


def _connector(name, module, role, extra=None):
    return {
        "kv_connector": name,
        "kv_connector_module_path": module,
        "kv_role": role,
        "kv_connector_extra_config": extra or {},
    }


def _multi(role, *children):
    return _connector(
        "TPUMultiConnector",
        "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
        role,
        {"connectors": list(children)},
    )


_RAIDEN = _connector("TPURaidenConnector", _TPU_CONNECTOR, "kv_consumer")
_OFFLOAD = _connector(
    "TPURaidenOffloadingConnector", "vllm_torchtpu.offload.raiden_connector", "kv_both"
)
# TPUConnector is the deprecated alias of TPURaidenConnector.
_TPU_ALIAS = _connector("TPUConnector", _TPU_CONNECTOR, "kv_consumer")


def _vllm_config(
    *,
    dcp_size=1,
    tp_size=8,
    pcp_size=1,
    dp_size=1,
    kv_heads=2,
    use_mla=False,
    connector=None,
    architectures=("StockAttentionForCausalLM",),
):
    model_config = None
    if kv_heads is not None:
        model_config = SimpleNamespace(
            get_total_num_kv_heads=lambda: kv_heads,
            use_mla=use_mla,
            architectures=list(architectures),
        )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            data_parallel_size=dp_size,
        ),
        kv_transfer_config=(
            None if connector is None else KVTransferConfig(**connector)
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
        _vllm_config(tp_size=tp, dcp_size=dcp, connector=_RAIDEN)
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


_SPANNING = "KvHeadSpanningForCausalLM"


@pytest.fixture
def registered(monkeypatch):
    """The KV-head-spanning DCP registry of distributed/dcp.py holding only
    _SPANNING, with its patch of vLLM's GQA check installed; both are undone
    after the test."""
    monkeypatch.setattr(
        ModelConfig,
        "verify_with_parallel_config",
        ModelConfig.verify_with_parallel_config,
    )
    monkeypatch.setattr(distributed_dcp, "_KV_HEAD_SPANNING_DCP_ARCHITECTURES", set())
    distributed_dcp._patch_vllm_gqa_dcp_limit()
    distributed_dcp.register_kv_head_spanning_dcp_architectures(_SPANNING)


def _vllm_admits(arch, tp, dcp_size, kv_heads, q_heads):
    """Whether vLLM's GQA check, with the registry's patch, admits the
    layout. The model stand-in carries the fields that check reads."""
    model = SimpleNamespace(
        architectures=[arch],
        use_mla=False,
        model_arch_config=SimpleNamespace(
            total_num_attention_heads=q_heads, total_num_kv_heads=kv_heads
        ),
        get_total_num_kv_heads=lambda: kv_heads,
        multimodal_config=None,
    )
    parallel = ParallelConfig(
        tensor_parallel_size=tp, decode_context_parallel_size=dcp_size
    )
    try:
        ModelConfig.verify_with_parallel_config(model, parallel)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    "tp,kv_heads,dcp_size,q_heads",
    [
        # Qwen3.5-397B's shape (2 KV heads) at TP8 and DCP8, refused above.
        (8, 2, 8, 32),
        (16, 2, 16, 32),
        # 3 TP replicas per KV head: a group of 6 holds 2 whole heads.
        (12, 4, 6, 48),
        # TP equal to the KV heads: every rank holds its own head.
        (4, 4, 4, 32),
    ],
)
def test_registered_architecture_may_span_kv_heads(
    registered, tp, kv_heads, dcp_size, q_heads
):
    """A registered architecture runs a DCP group wider than a KV head's TP
    replicas with its own kernel, so the head rule leaves to the registry
    every such layout the registry's check admits. The same layout is still
    refused for an architecture that is not registered."""
    assert _vllm_admits(_SPANNING, tp, dcp_size, kv_heads, q_heads)
    spanning = _vllm_config(
        tp_size=tp, dcp_size=dcp_size, kv_heads=kv_heads, architectures=[_SPANNING]
    )
    assert distributed_dcp.dcp_group_spans_kv_heads(spanning)
    config = DcpStaticSupportValidator.validate_platform_config(spanning)
    assert config.dcp_size == dcp_size
    assert dcp_size not in admissible_dcp_sizes(tp, kv_heads)
    with pytest.raises(ValueError, match="must share one KV head"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=tp, dcp_size=dcp_size, kv_heads=kv_heads)
        )


@pytest.mark.parametrize(
    "tp,kv_heads,dcp_size,q_heads",
    [
        # Within one KV head's TP replicas, yet across two heads' ranks.
        (6, 2, 2, 12),
        (12, 4, 2, 48),
        (12, 2, 4, 48),
    ],
)
def test_registered_architecture_keeps_the_head_rule_within_a_heads_replicas(
    registered, tp, kv_heads, dcp_size, q_heads
):
    """A DCP group no wider than a KV head's TP replicas runs the stock
    kernels even for a registered architecture, and vLLM's check admits it,
    so the head rule still refuses one that holds two heads."""
    assert _vllm_admits(_SPANNING, tp, dcp_size, kv_heads, q_heads)
    config = _vllm_config(
        tp_size=tp, dcp_size=dcp_size, kv_heads=kv_heads, architectures=[_SPANNING]
    )
    assert not distributed_dcp.dcp_group_spans_kv_heads(config)
    with pytest.raises(ValueError, match="register_kv_head_spanning_dcp_architectures"):
        DcpStaticSupportValidator.validate_platform_config(config)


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
                data_parallel_size=1,
            ),
            kv_transfer_config=None,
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


@pytest.mark.parametrize(
    "connector,name",
    [
        (_RAIDEN, "TPURaidenConnector"),
        (_multi("kv_producer", _RAIDEN, _OFFLOAD), "TPURaidenConnector"),
        (_TPU_ALIAS, "TPURaidenConnector"),
        (_multi("kv_consumer", _OFFLOAD, _TPU_ALIAS), "TPURaidenConnector"),
    ],
    ids=[
        "raiden",
        "raiden_in_a_multi_connector",
        "tpu_connector_alias",
        "tpu_connector_alias_in_a_multi_connector",
    ],
)
def test_attention_dp_with_dcp_is_refused_where_a_connector_runs_raiden(
    connector, name
):
    with pytest.raises(NotImplementedError, match=f"{name} runs the Raiden"):
        DcpStaticSupportValidator.validate_platform_config(
            _vllm_config(tp_size=4, dcp_size=2, dp_size=2, connector=connector)
        )


@pytest.mark.parametrize(
    "connector",
    [None, _OFFLOAD, _multi("kv_both", _OFFLOAD)],
    ids=["no_kv_transfer", "offload", "offload_in_a_multi_connector"],
)
def test_attention_dp_with_dcp_is_admitted_without_a_raiden_connector(connector):
    """None of these connectors runs the Raiden layout naming."""
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=4, dcp_size=2, dp_size=2, connector=connector)
    )
    assert config.enabled and config.dp_size == 2


def _vllm_multi(role, *children):
    """vLLM's own MultiConnector, by its registry name."""
    return {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_connector_extra_config": {"connectors": list(children)},
    }


_OFFLOAD_SIZED = {
    **_OFFLOAD,
    "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
}


@pytest.mark.parametrize(
    "connector",
    [
        _multi("kv_producer", _RAIDEN, _OFFLOAD_SIZED),
        _multi("kv_consumer", _TPU_ALIAS, _OFFLOAD_SIZED),
        _multi("kv_producer", _multi("kv_producer", _RAIDEN, _OFFLOAD), _OFFLOAD),
        _vllm_multi("kv_consumer", _TPU_ALIAS, _OFFLOAD_SIZED),
    ],
    ids=[
        "raiden_and_sized_offload",
        "tpu_connector_alias_and_sized_offload",
        "nested_multi",
        "vllm_multi_connector",
    ],
)
def test_multiconnector_children_are_the_configs_vllm_builds_them_from(connector):
    """The check reads a MultiConnector's children from the public KV transfer
    config fields. vLLM's MultiConnector builds the same child configs (in its
    private _get_connector_classes_and_configs, compared here so that a change
    in vLLM fails this test rather than the check), each with its entry's own
    extra config."""
    config = _vllm_config(connector=connector)
    ours = [child.kv_transfer_config for child in _child_configs(config)]
    vllms = [
        child.kv_transfer_config
        for _, child in MultiConnector._get_connector_classes_and_configs(config)
    ]
    assert ours == vllms
    entries = connector["kv_connector_extra_config"]["connectors"]
    assert [c.kv_connector_extra_config for c in ours] == [
        e["kv_connector_extra_config"] for e in entries
    ]
    assert {c.engine_id for c in ours} == {config.kv_transfer_config.engine_id}


def test_multiconnector_children_cannot_set_their_own_engine_id():
    """vLLM's MultiConnector refuses an entry with its own engine_id, and so
    does the check's reading of it."""
    own_id = {**_OFFLOAD, "engine_id": "offload-0"}
    config = _vllm_config(connector=_multi("kv_producer", _RAIDEN, own_id))
    with pytest.raises(TypeError, match="engine_id"):
        _child_configs(config)
    with pytest.raises(TypeError, match="engine_id"):
        MultiConnector._get_connector_classes_and_configs(config)


def test_pcp_engines_leave_attention_dp_with_dcp_to_the_pcp_checks():
    """pcp_validation refuses DCP with PCP on the default path, and every
    Raiden admission topology refuses PCP > 1 under DP > 1, so this check
    does not."""
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=4, pcp_size=2, dcp_size=2, dp_size=2, connector=_RAIDEN)
    )
    assert config.enabled


def test_dcp_one_is_a_no_op():
    config = DcpStaticSupportValidator.validate_platform_config(
        _vllm_config(tp_size=8, dcp_size=1, dp_size=2, connector=_RAIDEN)
    )
    assert not config.enabled
