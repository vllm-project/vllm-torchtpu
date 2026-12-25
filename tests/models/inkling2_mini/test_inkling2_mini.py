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
"""Unit tests for the TPU Inkling-2-Mini model on CPU: registration, the
released config through vLLM's config path, the config hook, checkpoint
coverage, the per-visit KV-cache layout, and the looped decoder against
transformers (hf_reference.pt), with the paged attention and short-conv ops
carrying their caches over prefill and decode steps."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.model_executor.layers import quantization as vllm_quantization
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, SlidingWindowSpec

import vllm_torchtpu.models.inkling2_mini.conv_state as conv_state_mod
import vllm_torchtpu.models.inkling2_mini.model as model_mod
import vllm_torchtpu.models.inkling2_mini.quant as quant_mod
from tests.models.inkling2_mini import reference_checkpoint as ref
from tests.runner import test_hma_subpage_packing as hma
from tests.runner.runner_input_test_utils import attention_layer_mock
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.inkling2_mini.config import TPUInkling2LoopConfig
from vllm_torchtpu.models.inkling2_mini.hf_config import (
    Inkling2LoopMMConfig,
    Inkling2LoopTextConfig,
)
from vllm_torchtpu.models.inkling2_mini.kernels import attn_res_norm
from vllm_torchtpu.models.inkling2_mini.kernels import q_rel_sink as q_rel_sink_kernel
from vllm_torchtpu.models.inkling2_mini.ops import (
    attention,
    attn_res,
    q_rel_sink,
    sconv,
)
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.tpu_info import get_chip_version

BF16, FP32 = torch.bfloat16, torch.float32
HERE = Path(__file__).parent
# The checkpoint's config.json (thinkingmachines/Inkling-2-Mini @fcd43a4241eb).
RELEASED_CONFIG = json.loads((HERE / "released_config.json").read_text())
RELEASED_TEXT_CONFIG = RELEASED_CONFIG["text_config"]
RELEASED_MXFP8_LAYERS = tuple(range(20, 24))
ARCH = "Inkling2LoopForConditionalGeneration"


def test_inkling2_mini_is_registered():
    """The checkpoint's arch resolves to the text model with its config hook,
    the loop model types to the ported configs, and the checkpoint format to
    the TPU quant config."""
    register_models()
    register_model_directories()
    entry = ModelRegistry.models[ARCH]
    assert entry.load_model_cls() is model_mod.Inkling2LoopForConditionalGeneration
    assert MODELS_CONFIG_MAP[ARCH] is TPUInkling2LoopConfig
    assert _CONFIG_REGISTRY["inkling2_loop"] is Inkling2LoopMMConfig
    assert _CONFIG_REGISTRY["inkling2_loop_text"] is Inkling2LoopTextConfig
    for name in ("inkling2_loop", "tpu-inkling2_loop"):
        config_cls = vllm_quantization.get_quantization_config(name)
        assert config_cls is quant_mod.TPUInkling2LoopQuantConfig


def test_released_config_loads_through_vllm(tmp_path):
    """vLLM's get_config parses the checkpoint's config.json into the loop
    config: 48 layer visits, 40 sliding-window and 8 full."""
    register_models()
    (tmp_path / "config.json").write_text(json.dumps(RELEASED_CONFIG))
    config = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, Inkling2LoopMMConfig)
    text = config.get_text_config()
    assert isinstance(text, Inkling2LoopTextConfig)
    assert (text.vocab_size, text.padded_vocab_size) == (200058, 201024)
    assert (text.hidden_size, text.num_hidden_layers, text.n_routed_experts) == (
        2304,
        24,
        128,
    )
    assert text.log_scaling_n_floor == 8192
    assert text.loop_core_layers == range(6, 18)
    assert (text.num_loop_passes, text.loop_gate_rank) == (3, 64)
    visits = text.visit_layer_ids
    assert visits == [*range(18), *range(6, 18), *range(6, 24)]
    full = [v for v, i in enumerate(visits) if i not in text.local_layer_ids]
    assert [visits[v] for v in full] == [5, 11, 17, 11, 17, 11, 17, 23]
    assert len(visits) - len(full) == 40


@pytest.mark.parametrize(
    "loop_config,match",
    [
        ({"core_start": 6, "core_end": 18, "num_passes": 3}, "integer fields"),
        ({**RELEASED_TEXT_CONFIG["loop_config"], "core_start": 5}, "invalid"),
        ({**RELEASED_TEXT_CONFIG["loop_config"], "num_passes": 1}, "num_passes"),
        ({**RELEASED_TEXT_CONFIG["loop_config"], "is_varloop": True}, "Variable"),
    ],
)
def test_text_config_rejects_unsupported_loops(loop_config, match):
    with pytest.raises(ValueError, match=match):
        Inkling2LoopTextConfig(**{**RELEASED_TEXT_CONFIG, "loop_config": loop_config})


@pytest.mark.parametrize(
    "field", ["swa_num_attention_heads", "swa_num_key_value_heads", "swa_head_dim"]
)
def test_text_config_rejects_other_sliding_window_heads(field):
    with pytest.raises(ValueError, match="swa_"):
        Inkling2LoopTextConfig(**{**RELEASED_TEXT_CONFIG, field: 64})


def test_mm_config_checks_architecture():
    with pytest.raises(ValueError, match="architectures"):
        Inkling2LoopMMConfig(**{**RELEASED_CONFIG, "architectures": ["Other"]})


def _plain_stack(text_config: dict, num_layers: int) -> dict:
    """``text_config`` cut to its first layers, without the loop."""
    return {
        **text_config,
        "num_hidden_layers": num_layers,
        "local_layer_ids": [
            i for i in text_config["local_layer_ids"] if i < num_layers
        ],
        "loop_config": None,
    }


def test_plain_stack_visits_each_layer_once():
    """Without a loop_config (the prelude-only and one-layer models) every
    layer is one visit."""
    text = _plain_stack(RELEASED_TEXT_CONFIG, 6)
    config = Inkling2LoopMMConfig(**{**RELEASED_CONFIG, "text_config": text})
    text_config = config.get_text_config()
    assert text_config.visit_layer_ids == list(range(6))
    assert text_config.loop_core_layers == range(0)
    assert text_config.num_loop_passes == 1


# --- Config hook -------------------------------------------------------------


def _hook_config(tmp_path, *, tp=8, quantization="modelopt_fp4", **overrides):
    hf_config = Inkling2LoopMMConfig(**RELEASED_CONFIG)
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps(ref.hf_quant_config(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS))
    )
    values = dict(
        model_config=SimpleNamespace(
            dtype=BF16,
            enable_prompt_embeds=False,
            architecture=ARCH,
            quantization=quantization,
            hf_config=hf_config,
            hf_text_config=hf_config.get_text_config(),
            model=str(tmp_path),
            revision=None,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=True, sliding_window=1024),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("quantization", ["modelopt_fp4", "inkling2_loop"])
def test_hook_loads_the_checkpoint_format_and_turns_off_prefix_caching(
    tmp_path, quantization
):
    """The config.json stub resolves to modelopt_fp4 or (by architecture) to
    inkling2_loop; the hook serves hf_quant_config.json either way."""
    vllm_config = _hook_config(tmp_path, quantization=quantization)
    TPUInkling2LoopConfig.verify_and_update_config(vllm_config)
    model_config = vllm_config.model_config
    assert model_config.quantization == "inkling2_loop"
    quant_config = quant_mod.TPUInkling2LoopQuantConfig.from_config(
        model_config.hf_config.quantization_config
    )
    assert quant_config.mxfp8_layers == frozenset(RELEASED_MXFP8_LAYERS)
    assert vllm_config.cache_config.enable_prefix_caching is False
    assert vllm_config.cache_config.sliding_window is None


def test_quant_config_refuses_the_modelopt_stub():
    with pytest.raises(ValueError, match="hf_quant_config.json"):
        quant_mod.TPUInkling2LoopQuantConfig.from_config(
            RELEASED_CONFIG["quantization_config"]
        )


def test_override_claims_only_the_loop_architecture():
    stub = RELEASED_CONFIG["quantization_config"]
    claim = quant_mod.TPUInkling2LoopQuantConfig.override_quantization_method
    hf_config = Inkling2LoopMMConfig(**RELEASED_CONFIG)
    assert claim(stub, None, hf_config=hf_config) == "inkling2_loop"
    non_loop = SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"])
    assert claim(stub, None, hf_config=non_loop) is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"tp": 16}, "tensor_parallel_size"),
        ({"tp": 5}, "tensor_parallel_size"),
        ({"quantization": "fp8"}, "quantization"),
        ({"speculative_config": object()}, "speculative"),
        ({"lora_config": object()}, "LoRA"),
    ],
)
def test_hook_rejects_unsupported_configs(tmp_path, overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUInkling2LoopConfig.verify_and_update_config(
            _hook_config(tmp_path, **overrides)
        )


def test_conv_state_shape_at_tp8(tmp_path):
    """One KV head per rank: 3 rows of [k 128 | v 128 | attn 2304 | mlp 2304]."""
    vllm_config = _hook_config(tmp_path)
    cls = model_mod.Inkling2LoopForConditionalGeneration
    assert cls.get_mamba_state_shape_from_config(vllm_config) == (
        (3, 2 * 128 + 2 * 2304),
    )


# --- Checkpoint layout and loading ----------------------------------------------


_SAFETENSORS_DTYPES = {
    BF16: "BF16",
    FP32: "F32",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
}


def test_reference_layout_is_the_released_checkpoint():
    """`checkpoint_layout` names exactly the released text tensors, with their
    dtypes and shapes. The digests are of the released
    model.safetensors.index.json (minus model.visual.*) and of the shard
    header, so the loading tests below cover the real checkpoint."""
    layout = ref.checkpoint_layout(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS)
    names = sorted(name for name, *_ in layout)
    lines = sorted(
        f"{name} {_SAFETENSORS_DTYPES[dtype]} {list(shape)}"
        for name, shape, dtype, _ in layout
    )
    assert len(names) == 822
    assert (
        hashlib.sha256("\n".join(names).encode()).hexdigest()
        == "a8f6cf8ae2705b3d718229359778ae8401e06c1f3882f36f4f3262a92b2a7316"
    )
    assert (
        hashlib.sha256("\n".join(lines).encode()).hexdigest()
        == "7ce46fe87769697df156cddf5b0827c2830045cc396217157fde2eed31fc9c69"
    )


def _kv_cache_owner(num_heads, head_size, *, num_kv_heads, prefix, **kwargs):
    """Stands in for vLLM's Attention (which needs a TPU attention backend):
    registers itself under ``prefix`` with what the KV-cache spec reads."""
    layer = attention_layer_mock(
        hma.BACKEND,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        sliding_window=kwargs["per_layer_sliding_window"],
        layer_name=prefix,
        num_heads=num_heads,
    )
    layer.kv_cache = torch.empty(0)
    context = get_current_vllm_config().compilation_config.static_forward_context
    assert prefix not in context, prefix
    context[prefix] = layer
    return layer


@pytest.fixture
def build_model(monkeypatch, request):
    """Builds the model on the host (TP 1, or ``tp`` for the per-rank head
    counts of the caches) for a text config dict."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(model_mod, "Attention", _kv_cache_owner)

    def build(text_config: dict, mxfp8_layers, *, device="cpu", tp=1):
        hf_config = Inkling2LoopMMConfig(architectures=[ARCH], text_config=text_config)
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config.get_text_config(),
            max_model_len=4096,
            dtype=BF16,
            head_dtype=None,
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        quant_config = quant_mod.TPUInkling2LoopQuantConfig(frozenset(mxfp8_layers))
        vllm_config.quant_config = quant_config
        monkeypatch.setattr(
            quant_mod.TPUInkling2LoopQuantConfig,
            "vllm_config",
            vllm_config,
            raising=False,
        )
        monkeypatch.setattr(
            model_mod, "get_tensor_model_parallel_world_size", lambda: tp
        )
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            model = model_mod.Inkling2LoopForConditionalGeneration(
                vllm_config=vllm_config
            )
        return model, vllm_config

    return build


def test_released_checkpoint_loads_into_every_parameter(build_model):
    """Every released text tensor loads into the full-size (meta) model, and
    fills it; vision and MTP tensors are skipped."""
    model, _ = build_model(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS, device="meta")
    layout = ref.checkpoint_layout(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS)
    tensors = [
        (name, torch.empty(shape, dtype=dtype, device="meta"))
        for name, shape, dtype, _ in layout
    ]
    tensors += [
        ("model.visual.blocks.0.attn.qkv.weight", torch.empty(1)),
        ("layers.0.mlp.down_proj.weight", torch.empty(1)),  # mtp.safetensors
    ]
    loaded = model.load_weights(tensors)
    assert loaded == dict(model.named_parameters()).keys()
    for i, layer in enumerate(model.model.layers):
        experts = layer.mlp.experts.routed_experts
        expected = (
            quant_mod.Inkling2Mxfp8MoEMethod
            if i in RELEASED_MXFP8_LAYERS
            else quant_mod.Inkling2Nvfp4MoEMethod
        )
        assert type(experts.quant_method) is expected
        assert (layer.message_gates is not None) == (6 <= i < 18)


@pytest.mark.parametrize("num_layers", [1, 6])
def test_released_checkpoint_loads_into_a_plain_stack(build_model, num_layers):
    """A plain stack of the first layers loads from the released checkpoint,
    skipping later layers and the loop's message queries and gates."""
    text_config = _plain_stack(RELEASED_TEXT_CONFIG, num_layers)
    model, _ = build_model(text_config, RELEASED_MXFP8_LAYERS, device="meta")
    assert model.model.message_queries is None
    assert len(model.model.visits) == num_layers
    layout = ref.checkpoint_layout(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS)
    loaded = model.load_weights(
        (name, torch.empty(shape, dtype=dtype, device="meta"))
        for name, shape, dtype, _ in layout
    )
    assert loaded == dict(model.named_parameters()).keys()


def test_every_layer_visit_gets_its_own_kv_cache_and_conv_state(
    build_model, monkeypatch
):
    """At TP8 the runner's KV-cache spec (on a tpu7x runner, as in
    tests/runner/test_hma_subpage_packing.py) has 48 attention caches (40
    with a 1024-token window, 8 full; one KV head each) and 48 conv-state
    slots, one per layer visit, each under its own layer index."""
    _, vllm_config = build_model(
        RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS, device="meta", tp=8
    )
    layers = dict(vllm_config.compilation_config.static_forward_context)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v7x-8")
    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "0")
    get_chip_version.cache_clear()
    try:
        manager = hma._make_manager(max_model_len=8192)
        cache_config = manager.runner.vllm_config.cache_config
        cache_config.mamba_block_size = 256
        cache_config.kv_cache_memory_bytes = 64 << 30  # no HBM to measure
        manager.runner._mamba_slot_stride = 1  # no speculative decoding
        with set_current_vllm_config(manager.runner.vllm_config):
            specs = hma._kv_cache_spec(manager, layers)
    finally:
        get_chip_version.cache_clear()

    attn = {n: s for n, s in specs.items() if isinstance(s, AttentionSpec)}
    conv = {n: s for n, s in specs.items() if isinstance(s, MambaSpec)}
    assert len(specs) == len(attn) + len(conv) == 96
    windows = [getattr(s, "sliding_window", None) for s in attn.values()]
    assert windows.count(1024) == 40 and windows.count(None) == 8
    assert {s.num_kv_heads for s in attn.values()} == {1}
    assert {s.shapes for s in conv.values()} == {((3, 2 * 128 + 2 * 2304),)}
    # vLLM binds caches by layer index: one attention cache per visit index.
    assert sorted(extract_layer_index(n) for n in attn) == list(range(48))
    assert sorted(extract_layer_index(n) for n in conv) == list(range(48))
    full = [
        extract_layer_index(n)
        for n, spec in attn.items()
        if not isinstance(spec, SlidingWindowSpec)
    ]
    assert sorted(full) == [5, 11, 17, 23, 29, 35, 41, 47]


def test_unknown_checkpoint_tensor_is_rejected(build_model):
    model, _ = build_model(ref.TINY_TEXT_CONFIG, ref.MXFP8_LAYERS, device="meta")
    with pytest.raises(ValueError, match="Unexpected"):
        model.load_weights([("model.llm.layers.0.attn.wx.weight", torch.empty(1))])


def test_half_loaded_message_parameters_are_missing(build_model):
    """message_queries and forget_gain each take two checkpoint tensors."""
    model, _ = build_model(ref.TINY_TEXT_CONFIG, ref.MXFP8_LAYERS)
    tensors = ref.make_checkpoint()
    del tensors["model.llm.middle_cycle_cross_pass_kv_queries"]
    del tensors["model.llm.layers.3.controllers.v.gain_weight"]
    with pytest.raises(ValueError, match="Missing") as error:
        model.load_weights(tensors.items())
    assert "model.message_queries" in str(error.value)
    assert "model.layers.3.message_gates.v.forget_gain" in str(error.value)


def test_message_queries_and_gates_load_in_message_order(build_model):
    """Rows 2l, 2l + 1 of the two query tensors are (q, mlp) and (k, v) of
    core layer l; forget and gain stack into forget_gain."""
    model, _ = build_model(ref.TINY_TEXT_CONFIG, ref.MXFP8_LAYERS)
    tensors = ref.make_checkpoint()
    model.load_weights(tensors.items())
    queries = tensors["model.llm.middle_cycle_cross_pass_queries"]
    kv_queries = tensors["model.llm.middle_cycle_cross_pass_kv_queries"]
    loaded = model.model.message_queries
    for layer in range(4):
        for kind, row in (
            ("q", queries[2 * layer]),
            ("k", kv_queries[2 * layer]),
            ("v", kv_queries[2 * layer + 1]),
            ("mlp", queries[2 * layer + 1]),
        ):
            torch.testing.assert_close(
                loaded[layer, model_mod.MESSAGE_KINDS.index(kind)], row
            )
    gate = model.model.layers[2].message_gates["q"]
    prefix = "model.llm.layers.2.controllers.attn."
    torch.testing.assert_close(
        gate.forget_gain,
        torch.cat([tensors[prefix + "forget_weight"], tensors[prefix + "gain_weight"]]),
    )
    torch.testing.assert_close(gate.down_weight, tensors[prefix + "down_weight"])


@pytest.mark.parametrize(("rank", "first_head"), [(0, 0), (1, 1), (7, 7)])
def test_kv_heads_shard_one_per_rank_at_tp8(monkeypatch, rank, first_head):
    """At TP8 each rank holds one of the 8 KV heads and 3 of the 24 q heads."""
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_rank", lambda: rank)
    full = torch.arange(8 * 4 * 3, dtype=FP32).reshape(8 * 4, 3)
    param = torch.empty(4, 3)
    model_mod.head_shard_loader(8)(param, full)
    torch.testing.assert_close(param, full[first_head * 4 : (first_head + 1) * 4])
    q = torch.arange(24 * 2, dtype=FP32).reshape(24, 2)
    q_param = torch.empty(3, 2)
    model_mod.head_shard_loader(24)(q_param, q)
    torch.testing.assert_close(q_param, q[3 * rank : 3 * rank + 3])


@pytest.mark.parametrize(("tp", "kv_heads"), [(16, 8), (4, 2), (2, 8)])
def test_row_projections_send_each_rank_its_kv_heads(monkeypatch, tp, kv_heads):
    """A sequence-parallel step's all-to-all sends block d of a KV projection
    to rank d: the KV heads head_shard_loader gives rank d (each replicated
    over tp // kv_heads ranks when there are fewer heads than ranks)."""
    width, rows = 4, 3
    weight = torch.arange(kv_heads * width, dtype=FP32).reshape(-1, 1)
    projected = weight.t().repeat(rows, 1)  # column j: weight row j
    layout = SimpleNamespace(size=tp, total_kv_heads=kv_heads)
    blocks = model_mod._RowProjections.per_rank_kv(layout, projected)
    assert blocks.shape == (rows, tp, max(1, kv_heads // tp) * width)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: tp)
    for rank in range(tp):
        monkeypatch.setattr(
            model_mod, "get_tensor_model_parallel_rank", lambda rank=rank: rank
        )
        shard = torch.empty(blocks.shape[2], 1)
        model_mod.head_shard_loader(kv_heads)(shard, weight)
        torch.testing.assert_close(blocks[:, rank], shard.t().repeat(rows, 1))


@pytest.mark.parametrize(
    ("tp", "heads", "kv_heads"), [(16, 48, 8), (4, 8, 2), (2, 4, 8)]
)
def test_stacked_send_matches_the_separate_projections(heads, kv_heads, tp):
    """A local layer's one send matmul gives, in rank d's block, what the
    separate projections send there: rank d's rel and sink heads, then its KV
    heads' k and v (as per_rank_kv places them), in that order."""
    torch.manual_seed(0)
    hidden, rows, d_rel, head_dim = 8, 5, 2, 3
    pieces = (
        ("wr_du", heads, d_rel),
        ("attn_sink_proj", heads, 1),
        ("wk_dv", kv_heads, head_dim),
        ("wv_dv", kv_heads, head_dim),
    )
    layout = SimpleNamespace(
        size=tp,
        total_kv_heads=kv_heads,
        loaders={},
        sources={},
        send_widths=[],
        proj={name: None for name, _, _ in pieces},
    )
    layout._send_loader = model_mod._RowProjections._send_loader.__get__(layout)
    model_mod._RowProjections._stack_send(
        layout,
        tuple((name, n) for name, n, _ in pieces),
        {name: n * w for name, n, w in pieces},
        hidden,
        FP32,
    )
    assert not layout.proj
    weights = {name: torch.randn(n * w, hidden) for name, n, w in pieces}
    for name, weight in weights.items():
        layout.loaders[f"{name}.weight"](layout.send, weight)
        assert layout.sources[f"{name}.weight"] == "send"
    x = torch.randn(rows, hidden)
    send = (x @ layout.send).view(rows, tp, -1)
    expected = [
        (x @ weights["wr_du"].t()).reshape(rows, tp, -1),
        (x @ weights["attn_sink_proj"].t()).reshape(rows, tp, -1),
        model_mod._RowProjections.per_rank_kv(layout, x @ weights["wk_dv"].t()),
        model_mod._RowProjections.per_rank_kv(layout, x @ weights["wv_dv"].t()),
    ]
    assert layout.send_widths == [e.shape[-1] for e in expected]
    torch.testing.assert_close(send, torch.cat(expected, dim=-1))


def test_conv_taps_are_indexed_by_lag():
    """Conv1d's last tap weights the current token; taps[0] must."""
    weight = torch.arange(2 * 4, dtype=FP32).reshape(2, 1, 4)
    taps = torch.empty(4, 2)
    model_mod._load_conv_taps(taps, weight)
    torch.testing.assert_close(taps[0], weight[:, 0, 3])
    torch.testing.assert_close(taps[3], weight[:, 0, 0])


@pytest.mark.parametrize("dtype", [FP32, BF16])
def test_token_shard_gathers_routes_exactly(monkeypatch, dtype):
    """One int32 all-gather carries the routes; ids and weight bits arrive
    unchanged, signed zeros and subnormals included."""
    sent = []

    def gather(self, x):
        sent.append(x)
        return torch.cat([x, x])  # two ranks

    monkeypatch.setattr(model_mod.TokenShard, "gather", gather)
    weights = torch.tensor([[0.5, -0.0, 1e-39, 7.25]] * 3, dtype=FP32).to(dtype)
    ids = torch.randint(0, 384, (3, 4), dtype=torch.int32)
    shard = model_mod.TokenShard(6, torch.zeros(1, dtype=torch.int32), 2)
    got_weights, got_ids = shard.gather_routes(weights, ids)
    assert [x.dtype for x in sent] == [torch.int32]
    bits = torch.int16 if dtype == BF16 else torch.int32
    assert got_weights.dtype == dtype
    assert torch.equal(got_weights.view(bits), torch.cat([weights] * 2).view(bits))
    assert torch.equal(got_ids, torch.cat([ids] * 2))


def test_moe_routes_the_token_shard_and_runs_the_gathered_rows(monkeypatch):
    """The gate and top-k see this rank's rows only; the experts see every
    rank's rows with every rank's routes."""
    calls = {}

    class Method(model_mod.VllmFp8MoEMethodTPU):
        def __init__(self):
            pass

        def takes_routes(self):
            return True

        def route(self, layer, x, logits):
            calls["route"] = (x, logits)
            return logits[:, :2].float(), logits[:, 2:4].to(torch.int32)

        def apply_routed(self, layer, x, topk_weights, topk_ids, rows_packed=False):
            assert not rows_packed
            calls["apply"] = (x, topk_weights, topk_ids)
            return x

    def gather(self, x):
        return torch.cat([x, x + 1])  # rank 1's rows differ

    monkeypatch.setattr(model_mod.TokenShard, "gather", gather)
    moe = model_mod.Inkling2MoE.__new__(model_mod.Inkling2MoE)
    nn.Module.__init__(moe)
    moe.gate = lambda x: (x[:, :4] * 2, None)
    moe.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(capture_fn=None, quant_method=Method()),
        do_naive_dispatch_combine=False,
    )
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    shard = model_mod.TokenShard(6, torch.zeros(1, dtype=torch.int32), 2)
    out, sorted_rows = moe.forward_token_shard(x, shard)
    assert sorted_rows is None
    assert torch.equal(calls["route"][0], x)
    rows, topk_weights, topk_ids = calls["apply"]
    assert torch.equal(rows, torch.cat([x, x + 1])) and torch.equal(out, rows)
    # gather_routes packs (ids, weight bits) and the stub gather adds 1 to rank
    # 1's int32 payload: ids + 1, weight bits + 1.
    want_ids = (x[:, 2:4] * 2).to(torch.int32)
    assert torch.equal(topk_ids, torch.cat([want_ids, want_ids + 1]))
    want_bits = (x[:, :2] * 2).view(torch.int32)
    assert torch.equal(
        topk_weights.view(torch.int32), torch.cat([want_bits, want_bits + 1])
    )


def test_moe_gathers_rows_and_routes_over_the_sorted_group(monkeypatch):
    """With a device-sorted group the routes and the rows both come from its
    gather (so they line up), and the rows' order goes with the output; the
    runner path keeps the rank-ordered gather."""
    gathered = []

    class Sorted(conv_state_mod.SortedRows):
        def gather(self, x):
            gathered.append(x.dtype)
            return torch.cat([x + 1, x])  # rank 1's block first

    class Method(model_mod.VllmFp8MoEMethodTPU):
        def __init__(self):
            pass

        def takes_routes(self):
            return True

        def route(self, layer, x, logits):
            return logits[:, :2].float(), logits[:, 2:4].to(torch.int32)

        def apply_routed(self, layer, x, topk_weights, topk_ids, rows_packed=False):
            assert not rows_packed
            return x

    def rank_order_gather(self, x):
        raise AssertionError("the routed path must not use the rank-ordered gather")

    monkeypatch.setattr(model_mod.TokenShard, "gather", rank_order_gather)
    moe = model_mod.Inkling2MoE.__new__(model_mod.Inkling2MoE)
    nn.Module.__init__(moe)
    moe.gate = lambda x: (x[:, :4] * 2, None)
    moe.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(capture_fn=None, quant_method=Method()),
        do_naive_dispatch_combine=False,
    )
    rows = Sorted(None, torch.tensor([1, 0], dtype=torch.int32))
    shard = model_mod.TokenShard(6, torch.zeros(1, dtype=torch.int32), 2, rows)
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    out, sorted_rows = moe.forward_token_shard(x, shard)
    assert sorted_rows is rows and gathered == [torch.int32, FP32]
    assert torch.equal(out, torch.cat([x + 1, x]))

    moe.experts.routed_experts.capture_fn = lambda *a: None  # the runner path
    moe.forward = lambda hidden: hidden
    monkeypatch.setattr(
        model_mod.TokenShard, "gather", lambda self, x: torch.cat([x, x])
    )
    out, sorted_rows = moe.forward_token_shard(x, shard)
    assert sorted_rows is None and torch.equal(out, torch.cat([x, x]))


@pytest.mark.parametrize("sorted_group", [False, True])
@pytest.mark.parametrize("takes_packed", [False, True])
def test_moe_gathers_bf16_rows_packed_as_halves(
    monkeypatch, sorted_group, takes_packed
):
    """bf16 rows go to experts that take them as int32 column halves (column c
    in the low, c + h/2 in the high half), every bit pattern intact, over the
    group that gathers the routes; to other experts as they are."""
    calls = {}

    class Method(model_mod.VllmFp8MoEMethodTPU):
        def __init__(self):
            pass

        def takes_routes(self):
            return True

        def route(self, layer, x, logits):
            return logits[:, :2].float(), logits[:, 2:4].to(torch.int32)

        def takes_packed_rows(self, layer):
            return takes_packed

        def apply_routed(self, layer, x, topk_weights, topk_ids, rows_packed=False):
            calls["apply"] = (x, rows_packed)
            return x

    class Sorted(conv_state_mod.SortedRows):
        def gather(self, x):
            return torch.cat([x, x])

    def gather_tokens(x, num_tokens):
        return torch.cat([x, x]).narrow(0, 0, num_tokens)

    monkeypatch.setattr(
        model_mod.dense_sequence_parallel, "all_gather_tokens", gather_tokens
    )
    monkeypatch.setattr(
        model_mod.TokenShard, "gather", lambda self, x: torch.cat([x, x])
    )
    moe = model_mod.Inkling2MoE.__new__(model_mod.Inkling2MoE)
    nn.Module.__init__(moe)
    moe.gate = lambda x: (x[:, :4].float(), None)
    moe.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(capture_fn=None, quant_method=Method()),
        do_naive_dispatch_combine=False,
    )
    bits = torch.randint(-(1 << 15), 1 << 15, (4, 8), dtype=torch.int16)
    bits[0, 0], bits[1, 0], bits[2, 1] = -(1 << 15), -1, 0x7FC1  # -0.0, NaNs
    x = bits.view(BF16)
    rows = Sorted(None, torch.tensor([0, 1], dtype=torch.int32))
    shard = model_mod.TokenShard(
        8, torch.zeros(1, dtype=torch.int32), 2, rows if sorted_group else None
    )
    moe.forward_token_shard(x, shard)
    packed, rows_packed = calls["apply"]
    if not takes_packed:
        assert not rows_packed and torch.equal(
            packed.view(torch.int16), torch.cat([bits, bits])
        )
        return
    assert rows_packed and packed.dtype == torch.int32 and packed.shape == (8, 4)
    rows = torch.cat([bits, bits]).numpy().view(np.uint16)
    words = packed.numpy().view(np.uint32)
    np.testing.assert_array_equal(words & 0xFFFF, rows[:, :4])
    np.testing.assert_array_equal(words >> 16, rows[:, 4:])


def test_moe_leaves_padded_rows_out_of_ring_replicated_experts():
    """With the step's valid-row count, a ring-replicated layer routes its
    rows here and hands the count to the GMMs as ``row_info``; a layer
    without replicas keeps the runner path."""
    calls = {}

    class Method(model_mod.VllmFp8MoEMethodTPU):
        def __init__(self):
            self.ring_replicas = (8, 24, 0)

        def takes_routes(self):
            return True

        def route(self, layer, x, logits):
            calls["route"] = (x, logits)
            return logits[:, :2].float(), logits[:, 2:4].to(torch.int32)

        def apply_routed(self, layer, x, topk_weights, topk_ids, row_info=None):
            calls["apply"] = (x, topk_weights, topk_ids, row_info)
            return x + 1

    class Runner(SimpleNamespace):
        def __call__(self, hidden_states, router_logits):
            calls["runner"] = hidden_states
            return hidden_states - 1

    moe = model_mod.Inkling2MoE.__new__(model_mod.Inkling2MoE)
    nn.Module.__init__(moe)
    moe.gate = lambda x: (x[:, :4] * 2, None)
    method = Method()
    moe.experts = Runner(
        routed_experts=SimpleNamespace(capture_fn=None, quant_method=method),
        do_naive_dispatch_combine=False,
    )
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    valid = torch.tensor([2], dtype=torch.int32)
    assert torch.equal(moe(x, valid), x + 1)
    rows, topk_weights, topk_ids, row_info = calls.pop("apply")
    assert torch.equal(rows, x) and row_info is valid
    assert torch.equal(topk_ids, (x[:, 2:4] * 2).to(torch.int32))
    assert "runner" not in calls

    assert torch.equal(moe(x), x - 1)  # no count: the runner
    method.ring_replicas = None
    assert torch.equal(moe(x, valid), x - 1)  # no replicas: the runner
    assert "apply" not in calls


def test_uncombined_router_logits_fall_back_to_the_combined_output(monkeypatch):
    """Asked for the combine's operands on a bucket the routing kernel would
    route but whose router keeps its own top-k (``select_gather_scores``
    declines), ``apply_router_logits`` returns the combined output of
    ``route`` + ``apply_routed``, which the decoder layer all-reduces as
    before."""
    method = quant_mod.Inkling2Mxfp8MoEMethod.__new__(quant_mod.Inkling2Mxfp8MoEMethod)
    method.routes_in_kernel = lambda layer, x: True
    monkeypatch.setattr(
        quant_mod.moe_routing, "select_gather_scores", lambda layer, logits: None
    )
    method.takes_routes = lambda: True
    method.route = lambda layer, x, logits: (logits[:, :2], logits[:, 2:4].int())
    method._apply_gmm = lambda layer, x, w, ids, rows_packed=False, row_info=None: x
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    valid = torch.tensor([2], dtype=torch.int32)
    got = method.apply_router_logits(None, x, x, valid, combined=False)
    assert isinstance(got, torch.Tensor) and torch.equal(got, x)


def test_router_logits_fallback_hands_the_count_to_the_gmms_as_row_info():
    """A bucket the routing kernel does not take goes through ``route`` and
    the FP8 ``apply_routed``, which hands the count to the GMMs as
    ``row_info`` (not as packed rows)."""
    calls = {}
    method = quant_mod.Inkling2Mxfp8MoEMethod.__new__(quant_mod.Inkling2Mxfp8MoEMethod)
    method.routes_in_kernel = lambda layer, x: False
    method.takes_routes = lambda: True
    method.route = lambda layer, x, logits: (logits[:, :2], logits[:, 2:4].int())

    def apply_gmm(layer, x, topk_weights, topk_ids, rows_packed=False, row_info=None):
        calls["gmm"] = (rows_packed, row_info)
        return x

    method._apply_gmm = apply_gmm
    x = torch.arange(12, dtype=FP32).reshape(3, 4)
    valid = torch.tensor([2], dtype=torch.int32)
    assert torch.equal(method.apply_router_logits(None, x, x, valid), x)
    rows_packed, row_info = calls["gmm"]
    assert rows_packed is False and row_info is valid


def test_valid_tokens_is_the_query_start_of_the_first_padding_request():
    qsl = torch.tensor([0, 1, 2, 3, 3, 3], dtype=torch.int32)
    distribution = torch.tensor([3, 3, 3], dtype=torch.int32)
    got = model_mod._valid_tokens((None, qsl, distribution, None))
    assert got.dtype == torch.int32 and got.tolist() == [3]


# --- Expert formats ------------------------------------------------------------


def _expert_layer(*, experts, inter, hidden, ep_rank=0, ep_size=1, tp=(0, 1)):
    """A RoutedExperts stand-in with what the loaders and methods read."""
    layer = quant_mod.RoutedExperts.__new__(quant_mod.RoutedExperts)
    nn.Module.__init__(layer)
    parallel = SimpleNamespace(
        use_ep=ep_size > 1, tp_rank=tp[0], tp_size=tp[1], ep_rank=ep_rank
    )
    layer.moe_config = SimpleNamespace(
        num_experts=experts,
        num_local_experts=experts // ep_size,
        intermediate_size_per_partition=inter // tp[1],
        moe_parallel_config=parallel,
        ep_size=ep_size,
        ep_rank=ep_rank,
        experts_per_token=2,
        has_bias=False,
        is_act_and_mul=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    layer.global_num_experts = experts
    layer.activation = "situ"
    return layer


def _create(method_cls, layer, hidden):
    method = method_cls(layer.moe_config)
    method.create_weights(
        layer,
        layer.moe_config.num_local_experts,
        hidden,
        layer.moe_config.intermediate_size_per_partition,
        BF16,
    )
    return method


def _load(layer, tensors, prefix):
    for name, param in layer.named_parameters():
        param.weight_loader(param, tensors[f"{prefix}{name}"])


def _gate_up(decoded_w13):
    """Interleaved [E, 2I, K] -> ([E, I, K] gate, [E, I, K] up)."""
    return decoded_w13[:, 0::2], decoded_w13[:, 1::2]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "ep_rank,ep_size,tp",
    [(0, 1, (0, 1)), (3, 4, (0, 1)), (0, 1, (1, 2)), (1, 2, (1, 2))],
)
def test_loaders_keep_this_ranks_experts_as_gate_then_up(fmt, ep_rank, ep_size, tp):
    """The rank's experts (EP) and intermediate shard (TP) of the stacked
    tensors, with w13 de-interleaved; decoded against the float64 decode of
    the checkpoint codes."""
    experts, hidden, inter = 8, 128, 256
    config = {
        **ref.TINY_TEXT_CONFIG,
        "n_routed_experts": experts,
        "intermediate_size": inter,
    }
    mxfp8 = (0,) if fmt == "mxfp8" else ()
    tensors = {
        name: t
        for name, t in ref.make_checkpoint(config, mxfp8).items()
        if name.startswith("model.llm.layers.0.mlp.experts.")
    }
    prefix = "model.llm.layers.0.mlp.experts."
    layer = _expert_layer(
        experts=experts,
        inter=inter,
        hidden=hidden,
        ep_rank=ep_rank,
        ep_size=ep_size,
        tp=tp,
    )
    method_cls = (
        quant_mod.Inkling2Mxfp8MoEMethod if mxfp8 else quant_mod.Inkling2Nvfp4MoEMethod
    )
    _create(method_cls, layer, hidden)
    _load(layer, tensors, prefix)

    full = ref.dequantized_experts(tensors)
    local = slice(ep_rank * experts // ep_size, (ep_rank + 1) * experts // ep_size)
    shard = slice(tp[0] * inter // tp[1], (tp[0] + 1) * inter // tp[1])
    gate, up = _gate_up(full[f"{prefix}w13_weight"].double()[local])
    expected_w13 = torch.cat([gate[:, shard], up[:, shard]], dim=1)
    expected_w2 = full[f"{prefix}w2_weight"].double()[local][:, :, shard]
    if mxfp8:
        w13 = ref.decode_mxfp8(layer.w13_weight, layer.w13_weight_scale)
        w2 = ref.decode_mxfp8(layer.w2_weight, layer.w2_weight_scale)
    else:
        w13 = ref.decode_nvfp4(
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w13_weight_amax,
            layer.w13_weight_outer_scale_denominator,
        )
        w2 = ref.decode_nvfp4(
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.w2_weight_amax,
            layer.w2_weight_outer_scale_denominator,
        )
    torch.testing.assert_close(w13, expected_w13, rtol=0, atol=0)
    torch.testing.assert_close(w2, expected_w2, rtol=0, atol=0)


@pytest.mark.parametrize("partner", [False, True])
@pytest.mark.parametrize("ep_rank", [0, 2])
def test_ring_replicated_loaders_append_the_previous_groups_last_experts(
    ep_rank, partner
):
    """Under ``ring_replicated_experts(0.5)`` an EP group holds its experts and
    then the previous group's last half (group 0 wraps to the last group),
    then with ``partner`` the last expert of the group half the ring away."""
    experts, hidden, inter, ep_size = 16, 128, 256, 4
    config = {
        **ref.TINY_TEXT_CONFIG,
        "n_routed_experts": experts,
        "intermediate_size": inter,
    }
    prefix = "model.llm.layers.0.mlp.experts."
    tensors = {
        name: t
        for name, t in ref.make_checkpoint(config, (0,)).items()
        if name.startswith(prefix)
    }
    layer = _expert_layer(
        experts=experts, inter=inter, hidden=hidden, ep_rank=ep_rank, ep_size=ep_size
    )
    with quant_mod.ring_replicated_experts(0.5, partner):
        method = _create(quant_mod.Inkling2Mxfp8MoEMethod, layer, hidden)
    assert method.ring_replicas == (ep_size, 2, int(partner))
    _load(layer, tensors, prefix)

    per_group = experts // ep_size
    previous = (ep_rank - 1) % ep_size
    own = list(range(ep_rank * per_group, (ep_rank + 1) * per_group))
    replicated = list(range((previous + 1) * per_group - 2, (previous + 1) * per_group))
    mate = (ep_rank + ep_size // 2) % ep_size
    replicated += [(mate + 1) * per_group - 1] * partner
    full = ref.dequantized_experts(tensors)
    gate, up = _gate_up(full[f"{prefix}w13_weight"].double()[own + replicated])
    w13 = ref.decode_mxfp8(layer.w13_weight, layer.w13_weight_scale)
    w2 = ref.decode_mxfp8(layer.w2_weight, layer.w2_weight_scale)
    torch.testing.assert_close(w13, torch.cat([gate, up], 1), rtol=0, atol=0)
    torch.testing.assert_close(
        w2, full[f"{prefix}w2_weight"].double()[own + replicated], rtol=0, atol=0
    )


def test_ring_replicas_need_expert_parallelism():
    layer = _expert_layer(experts=8, inter=256, hidden=128)
    with quant_mod.ring_replicated_experts(0.5):
        method = _create(quant_mod.Inkling2Mxfp8MoEMethod, layer, 128)
    assert method.ring_replicas is None
    assert layer.w13_weight.shape[0] == 8


def test_ring_replicas_refuse_nvfp4_experts():
    layer = _expert_layer(experts=8, inter=256, hidden=128, ep_rank=1, ep_size=2)
    with (
        quant_mod.ring_replicated_experts(0.5),
        pytest.raises(NotImplementedError, match="NVFP4"),
    ):
        quant_mod.Inkling2Nvfp4MoEMethod(layer.moe_config)


def _kmajor_dequant(weight_kn: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Kernel layout ``[E, K, N]`` values with ``[E, K/b, 1, N]`` scales ->
    float64 ``[E, N, K]``."""
    block = weight_kn.shape[1] // scale.shape[1]
    values = weight_kn.double() * scale[:, :, 0].double().repeat_interleave(block, 1)
    return values.transpose(1, 2)


def _loaded_expert_layer(fmt):
    experts, hidden, inter = 4, 128, 128
    config = {**ref.TINY_TEXT_CONFIG, "n_routed_experts": experts}
    mxfp8 = (0,) if fmt == "mxfp8" else ()
    prefix = "model.llm.layers.0.mlp.experts."
    tensors = {
        n: t
        for n, t in ref.make_checkpoint(config, mxfp8).items()
        if n.startswith(prefix)
    }
    layer = _expert_layer(experts=experts, inter=inter, hidden=hidden)
    method_cls = (
        quant_mod.Inkling2Mxfp8MoEMethod if mxfp8 else quant_mod.Inkling2Nvfp4MoEMethod
    )
    method = _create(method_cls, layer, hidden)
    _load(layer, tensors, prefix)
    full = ref.dequantized_experts(tensors)
    gate, up = _gate_up(full[f"{prefix}w13_weight"].double())
    return layer, method, torch.cat([gate, up], 1), full[f"{prefix}w2_weight"].double()


def test_nvfp4_global_scale_reaches_the_kernel_scales():
    """The TPU NVFP4 method's fused block scale times the e2m1 values gives
    the checkpoint's values: the global scale is amax / denominator."""
    layer, method, w13, w2 = _loaded_expert_layer("nvfp4")
    codes = {"w13": layer.w13_weight.data.clone(), "w2": layer.w2_weight.data.clone()}
    nvfp4 = "vllm_torchtpu.layers.adapter.quantization.nvfp4"
    with (
        patch(f"{nvfp4}.load_kmajor_fp4", side_effect=lambda t: t),
        patch(f"{nvfp4}.moe_routing.register_experts_start_buffer"),
        patch(f"{nvfp4}.prebuild_fused_moe_kernel") as prebuild,
    ):
        method.process_weights_after_loading(layer)
    assert prebuild.call_args.kwargs["activation"] == "situ:4.0:25.0"
    lut = torch.tensor(ref.E2M1_VALUES, dtype=torch.float64)
    for name, expected in (("w13", w13), ("w2", w2)):
        c = codes[name].long()
        values = torch.stack((lut[c & 0xF], lut[c >> 4]), -1).flatten(-2)  # [E, N, K]
        scale = getattr(layer, f"{name}_weight_scale")  # [E, K/16, 1, N]
        decoded = _kmajor_dequant(values.transpose(1, 2), scale)
        torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_mxfp8_experts_reach_the_kernel_per_channel():
    """K-major e4m3 weights with one fp32 scale per output channel reproduce
    the checkpoint's MXFP8 values: exactly where the rescaled value is an e4m3
    normal, within half an e4m3 subnormal step of the channel scale where it
    is not. The GMMs keep bf16 activations (W8A16)."""
    layer, method, w13, w2 = _loaded_expert_layer("mxfp8")
    with (
        patch.object(quant_mod.moe_routing, "register_experts_start_buffer"),
        patch.object(quant_mod, "prebuild_fused_moe_kernel") as prebuild,
    ):
        method.process_weights_after_loading(layer)
    assert prebuild.call_args.kwargs["activation"] == "situ:4.0:25.0"
    assert prebuild.call_args.kwargs["ring_replicas"] is None
    assert prebuild.call_args.kwargs["quantize_activations"] is False
    assert layer.w13_weight.dtype == torch.float8_e4m3fn
    assert layer.w13_weight_scale_inv.shape == (4, 1, 1, 256)
    for name, expected in (("w13", w13), ("w2", w2)):
        scale = getattr(layer, f"{name}_weight_scale_inv")
        decoded = _kmajor_dequant(getattr(layer, f"{name}_weight"), scale)
        channel = scale[:, 0, 0].double()[:, :, None]  # [E, N, 1]
        normal = expected.abs() >= channel * 2.0**-6
        torch.testing.assert_close(decoded[normal], expected[normal], rtol=0, atol=0)
        assert ((decoded - expected).abs() <= channel * 2.0**-10).all()


def test_mxfp8_per_channel_rescale_rounds_only_subnormals():
    """Values of a block two binades below its channel's largest scale keep
    their bits unless they fall among the e4m3 subnormals; those round to the
    nearest subnormal step."""
    values = torch.tensor([448.0, 1.0, 0.125, 2.0**-6, 2.0**-7 * 1.5])
    weight = torch.zeros(1, 2, 64)
    weight[0, 0, :5] = values  # block 0 of channel 0: scale 2**-12
    weight[0, 0, 32] = 1.0  # block 1 of channel 0: scale 2**-10 (the top)
    weight = weight.to(torch.float8_e4m3fn)
    scale = torch.tensor([[[115, 117], [117, 117]]], dtype=torch.uint8)
    kernel_weight, kernel_scale = quant_mod.mxfp8_to_kernel_layout(weight, scale)
    assert kernel_weight.shape == (1, 64, 2) and kernel_scale.shape == (1, 1, 1, 2)
    assert kernel_scale.flatten().tolist() == [2.0**-10, 2.0**-10]
    rescaled = kernel_weight[0, :5, 0].float()
    # 2**-6 / 4 is the e4m3 subnormal 2**-8; 1.5 * 2**-9 rounds to even 2**-8.
    expected = torch.tensor([112.0, 0.25, 2.0**-5, 2.0**-8, 2.0**-8])
    torch.testing.assert_close(rescaled, expected, rtol=0, atol=0)
    assert kernel_weight[0, 32, 0].float() == 1.0


def test_experts_refuse_an_unaligned_shard():
    layer = _expert_layer(experts=4, inter=256, hidden=128, tp=(0, 4))
    with pytest.raises(NotImplementedError, match="enable-expert-parallel"):
        _create(quant_mod.Inkling2Nvfp4MoEMethod, layer, 128)


# --- Looped decoder against transformers --------------------------------------
#
# The model runs on the host with the real paged attention and short-conv ops
# (their JAX functions, bridged from torch) over per-visit KV caches and conv
# pools, so prefill and decode steps carry state as on TPU. The MoE kernel is
# replaced by a dense one on the decoded experts that combines the experts
# transformers picked (bf16 noise can flip a near-tie; checked apart).
#
# The random tiny model amplifies bf16 rounding with depth (transformers'
# own bf16 and fp32 runs disagree), so each layer visit is compared and the
# tight bounds hold through the first message pass (visits < _TIGHT_VISITS).
# A wiring error there (e.g. swapped k / v message queries, or q / mlp) drops
# the visit's cosine below 0.85; a 1% change of the message gates does not
# move it.
_TIGHT_VISITS = 10

_PAGE_SIZE = 4
_PAGES_PER_SEQ = 8
_MAX_NUM_SEQS = 2
_SLOT = 1  # the request's conv-state slot


def _to_jax(t: torch.Tensor) -> jax.Array:
    if t.dtype == BF16:
        return jnp.asarray(t.float().numpy(), jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _to_torch(a: jax.Array, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.asarray(a.astype(jnp.float32))).to(dtype)


_JIT_CACHE: dict = {}


def _jitted(fn, **static):
    key = (fn, tuple(sorted(static.items())))
    if key not in _JIT_CACHE:
        _JIT_CACHE[key] = jax.jit(lambda *a: fn(*a, **static))
    return _JIT_CACHE[key]


_ATTENTION_METADATA = (
    "block_tables",
    "seq_lens",
    "query_start_loc",
    "request_distribution",
)


def _host_attention(*args, sm_scale, sliding_window, **meta):
    """``attention.inkling2_attention`` on the host; ``args`` = (q, k, v,
    rel, rel_proj_reversed, sink, kv_cache)."""
    q, k, v, rel, rel_proj_reversed, sink, kv_cache = args
    if sink is None:
        # The decode q_rel_sink kernel's rel | sink rows, split as the model
        # did before the attention kernel took them whole.
        num_tokens, heads = q.shape[:2]
        rel_width = rel.shape[-1] - heads
        sink = rel[:, 0, rel_width:]
        rel = (
            rel[:, 0, :rel_width]
            .view(num_tokens, heads, -1)
            .to(rel_proj_reversed.dtype)
        )
    args = (q, k, v, rel, rel_proj_reversed.flip(-1), sink, kv_cache)
    fn = _jitted(
        attention.rel_sink_paged_attention,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
    )
    metadata = [meta[name] for name in _ATTENTION_METADATA]
    out, new_cache = fn(*map(_to_jax, (*args, *metadata)))
    kv_cache.copy_(_to_torch(new_cache, kv_cache.dtype))
    return _to_torch(out, args[0].dtype)


def _host_short_conv(x, pool, taps, *, dyn_taps=None, chan_offset, **meta):
    fn = _jitted(sconv.ragged_short_conv, chan_offset=chan_offset)
    dyn = None if dyn_taps is None else _to_jax(dyn_taps)
    y, new_pool = fn(
        _to_jax(x), _to_jax(pool), _to_jax(taps), dyn,
        *(_to_jax(meta[name]) for name in (
            "state_indices", "query_start_loc", "request_distribution", "seq_lens"
        )),
    )  # fmt: skip
    pool.copy_(_to_torch(new_pool, pool.dtype))
    return _to_torch(y, x.dtype)


def _host_short_conv_chain(
    x, pool, taps, *, dyn_taps=None, rows=None, flush=None, prefetch=None, **kw
):
    """A chain whose calls each write their own rows: what the kernel's calls
    do at a token count without its decode path (the rows passed are unused)."""
    del rows, flush
    y = _host_short_conv(x, pool, taps, dyn_taps=dyn_taps, **kw)
    if prefetch is None:
        return y, None, None
    slot_rows = lambda channels: pool.new_zeros(  # noqa: E731
        pool.shape[1], pool.shape[0], channels
    )
    return y, slot_rows(x.shape[1]), slot_rows(prefetch[1])


def _step_metadata(context: int, num_tokens: int) -> SimpleNamespace:
    """One request of ``num_tokens`` new tokens after ``context`` cached ones,
    as the TPU runner pads it; pages 1.. of every visit's cache are its own."""
    tables = torch.zeros(_MAX_NUM_SEQS, _PAGES_PER_SEQ, dtype=torch.int32)
    tables[0] = torch.arange(1, _PAGES_PER_SEQ + 1)
    return SimpleNamespace(
        block_tables=tables.reshape(-1),
        seq_lens=torch.tensor([context + num_tokens, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens, num_tokens], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        mamba_state_indices=torch.tensor([_SLOT, 0], dtype=torch.int32),
    )


def _allocate_caches(model) -> None:
    config = model.config
    hidden, kv_heads, head_dim = (
        config.hidden_size,
        config.num_key_value_heads,
        config.head_dim,
    )
    for visit in model.model.visits:
        # [pages, page_size, 2 * kv_heads / packing, packing (2 for bf16),
        # head_dim padded to 128 lanes].
        visit.attn.kv_cache = torch.zeros(
            _PAGES_PER_SEQ + 1, _PAGE_SIZE, kv_heads, 2, 128, dtype=BF16
        )
        visit.conv_state.kv_cache = (
            torch.zeros(
                _MAX_NUM_SEQS, 3, 2 * kv_heads * head_dim + 2 * hidden, dtype=BF16
            ),
        )


def _decoded_experts(experts):
    if experts.w13_weight.dtype == torch.uint8:
        decode = lambda w: ref.decode_nvfp4(  # noqa: E731
            getattr(experts, f"{w}_weight"),
            getattr(experts, f"{w}_weight_scale"),
            getattr(experts, f"{w}_weight_amax"),
            getattr(experts, f"{w}_weight_outer_scale_denominator"),
        )
    else:
        decode = lambda w: ref.decode_mxfp8(  # noqa: E731
            getattr(experts, f"{w}_weight"), getattr(experts, f"{w}_weight_scale")
        )
    return decode("w13").to(BF16), decode("w2").to(BF16)


def _dense_moe(self, x, routes, picked):
    """transformers' routing and experts on the decoded expert tensors,
    combining the experts of ``routes.pop(0)``; appends its own picks."""
    config = ref.TINY_TEXT_CONFIG
    w13, w2 = _decoded_experts(self.experts.routed_experts)
    scores = torch.sigmoid(x.float() @ self.gate.weight.float().t())
    top = torch.topk(
        scores + self.gate.e_score_correction_bias, config["num_experts_per_tok"], -1
    ).indices
    picked.append(top.sort(-1).values)
    top = routes.pop(0)
    weights = scores.gather(1, top)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * config["route_scale"]
    out = torch.zeros_like(x, dtype=FP32)
    for slot in range(top.shape[1]):
        for e in range(w13.shape[0]):
            rows = top[:, slot] == e
            if not rows.any():
                continue
            gate, up = (x[rows] @ w13[e].t()).float().chunk(2, -1)
            act = (
                4
                * torch.tanh(gate / 4)
                * torch.sigmoid(gate)
                * 25
                * torch.tanh(up / 25)
            )
            y = act.to(BF16) @ w2[e].t()
            out[rows] += weights[rows, slot, None] * y.float()
    return out.to(BF16)


@pytest.fixture
def build_tiny(build_model, monkeypatch):
    """``build(text_config)``: the tiny checkpoint loaded through
    load_weights into a model of ``text_config`` with host ops, and a
    ``run(chunks)`` that feeds the reference prompt in steps of the given
    sizes and returns the hidden states, logits, expert picks and visit
    outputs."""
    return lambda text_config: _build_tiny(build_model, monkeypatch, text_config)


@pytest.fixture
def tiny_model(build_tiny):
    return build_tiny(ref.TINY_TEXT_CONFIG)


def _build_tiny(build_model, monkeypatch, text_config):
    reference = torch.load(HERE / "hf_reference.pt")
    tensors = ref.make_checkpoint()
    assert ref.digest(tensors) == reference["checkpoint_digest"]
    model, _ = build_model(text_config, ref.MXFP8_LAYERS)
    model.load_weights(tensors.items())
    for module in model.modules():
        if isinstance(module, LinearBase) and not isinstance(
            module, model_mod.GateLinear
        ):
            module.quant_method.process_weights_after_loading(module)
    monkeypatch.setattr(attention, "inkling2_attention", _host_attention)
    monkeypatch.setattr(sconv, "inkling2_short_conv", _host_short_conv)
    monkeypatch.setattr(sconv, "inkling2_short_conv_chain", _host_short_conv_chain)
    routes: list[torch.Tensor] = []
    picked: list[torch.Tensor] = []
    monkeypatch.setattr(
        model_mod.Inkling2MoE,
        "forward",
        lambda self, x, valid_tokens=None: _dense_moe(self, x, routes, picked),
    )
    num_visits = len(model.config.visit_layer_ids)
    visit_outputs: list[torch.Tensor] = []
    for layer in model.model.layers:
        # A layer returns its output and the piece rows it leaves pending.
        layer.register_forward_hook(lambda _, args, out: visit_outputs.append(out[0]))

    def run(chunks: list[int]):
        _allocate_caches(model)
        input_ids = reference["input_ids"]
        assert sum(chunks) == len(input_ids)
        hidden, start = [], 0
        picked.clear()
        visit_outputs.clear()
        for size in chunks:
            positions = torch.arange(start, start + size)
            metadata = _step_metadata(start, size)
            for module in (model_mod, conv_state_mod):
                monkeypatch.setattr(module, "runtime_metadata", lambda _, m=metadata: m)
            routes[:] = [reference["routes"][v][positions] for v in range(num_visits)]
            with torch.no_grad():
                hidden.append(model(input_ids[positions], positions))
            assert not routes
            start += size
        hidden = torch.cat(hidden)

        # Per visit, the picks and outputs of every step, in token order.
        def per_visit(steps: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(
                [torch.cat(steps[v::num_visits]) for v in range(num_visits)]
            )

        with torch.no_grad():
            logits = model.compute_logits(hidden)
        return SimpleNamespace(
            hidden=hidden,
            logits=logits,
            picks=per_visit(picked),
            visit_outputs=per_visit(visit_outputs),
        )

    return model, reference, run


def _visit_cosines(out: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Per layer visit, the smallest cosine over the tokens."""
    return F.cosine_similarity(out.float(), expected.float(), dim=-1).min(-1).values


def _assert_matches_transformers(reference, result) -> None:
    tight = slice(0, _TIGHT_VISITS)
    decisive = reference["route_margins"][tight] > 1e-2
    assert decisive.float().mean() > 0.8
    assert torch.equal(
        result.picks[tight][decisive], reference["routes"][tight][decisive]
    )
    cos = _visit_cosines(result.visit_outputs, reference["visit_outputs"])
    assert cos[tight].min() > 0.99, cos
    assert cos.min() > 0.9, cos
    final = F.cosine_similarity(
        result.hidden.float(), reference["hidden_states"].float(), dim=-1
    )
    assert final.min() > 0.9, final
    assert result.logits.dtype == FP32
    assert result.logits.shape == reference["logits"].shape
    assert F.cosine_similarity(result.logits, reference["logits"], dim=-1).min() > 0.9


def test_prefill_matches_transformers(tiny_model):
    """One prefill step over the whole prompt: every pass's caches start empty."""
    _, reference, run = tiny_model
    _assert_matches_transformers(reference, run([24]))


def test_chunked_prefill_and_decode_carry_every_visits_caches(tiny_model):
    """A prefill chunk, a second chunk and single-token decode steps read the
    KV caches and conv states each layer visit (pass) wrote before, and match
    transformers and the one-step prefill."""
    _, reference, run = tiny_model
    one_step = run([24])
    stepped = run([11, 6, 1, 1, 1, 1, 1, 1, 1])
    _assert_matches_transformers(reference, stepped)
    cos = _visit_cosines(stepped.visit_outputs, one_step.visit_outputs)
    # Same model and numerics, only chunked: no chaos to amplify.
    assert cos.min() > 0.999, cos


def _host_attn_res_norm(
    blocks, last, queries, norm_weights, eps, block_inv_rms=(), last_inv_rms=False
):
    """``attn_res.attn_res_norm_kernel`` on the host: the kernel interpreted,
    its rows padded (with zeros) to whole 16-row groups."""
    rows = last[0].shape[0]

    def padded(t: torch.Tensor) -> jax.Array:
        return jnp.pad(_to_jax(t), ((0, -rows % 16), (0, 0)))

    outs, inv_rms = attn_res_norm.attn_res_norm(
        [padded(b) for b in blocks],
        [padded(x) for x in last],
        _to_jax(queries),
        [_to_jax(w) for w in norm_weights],
        eps=eps,
        block_inv_rms=[padded(r) for r in block_inv_rms],
        last_inv_rms=last_inv_rms,
        interpret=True,
    )
    return [_to_torch(o[:rows], last[0].dtype) for o in outs], [
        _to_torch(r[:rows], FP32) for r in inv_rms
    ]


def test_decode_kernel_layer_inputs_match_the_torch_path(tiny_model, monkeypatch):
    """The decode kernel (interpreted) on every ungated mix -- each layer and
    MoE input and the final mix, prefill and decode steps alike -- matches
    transformers and the torch path it replaces."""
    _, reference, run = tiny_model
    steps = ([24], [11, 6, 1, 1, 1, 1, 1, 1, 1])
    torch_path = [run(chunks) for chunks in steps]
    calls: list[tuple[int, int]] = []

    def kernel(*args, **kwargs):
        blocks, block_inv_rms = args[0], args[5] if len(args) > 5 else ()
        calls.append((len(blocks), len(block_inv_rms)))
        return _host_attn_res_norm(*args, **kwargs)

    monkeypatch.setattr(attn_res, "kernel_applies", lambda x: True)
    monkeypatch.setattr(attn_res, "attn_res_norm_kernel", kernel)
    for chunks, expected in zip(steps, torch_path, strict=True):
        calls.clear()
        fused = run(chunks)
        assert calls, "no mix ran the kernel"
        # Mixes take the inverse RMS of blocks an earlier mix computed.
        assert any(0 < cached == n for n, cached in calls), calls
        _assert_matches_transformers(reference, fused)
        cos = _visit_cosines(fused.visit_outputs, expected.visit_outputs)
        assert cos[:_TIGHT_VISITS].min() > 0.999, cos


def _host_q_rel_sink(x, weight, scale, tau, **dims):
    """``q_rel_sink.q_rel_sink`` on the host: the kernel interpreted, its rows
    padded (with zeros) to whole 16-row groups."""
    rows = x.shape[0]
    pad = -rows % 16
    taus = [] if tau is None else [jnp.pad(_to_jax(tau), (0, pad))[None]]
    outs = q_rel_sink_kernel.q_rel_sink(
        jnp.pad(_to_jax(x), ((0, pad), (0, 0))),
        _to_jax(weight),
        _to_jax(scale).reshape(1, -1),
        *taus,
        **dims,
        interpret=True,
    )
    return tuple(_to_torch(o[:rows], FP32) for o in outs)


def test_decode_q_rel_sink_kernel_matches_the_torch_path(tiny_model, monkeypatch):
    """The q / rel / sink kernel (interpreted) on its copies of the loaded
    weights, in every replicated step, matches transformers and the torch path
    it replaces."""
    model, reference, run = tiny_model
    for layer in model.model.layers:
        attn = layer.attn
        q_start, rel_start, sink_start, _ = q_rel_sink.stacked_columns(
            attn.num_heads, attn.head_dim, attn.d_rel
        )
        # Stacked by load_weights from [out, in]; again from the processed
        # [in, out] weights, as after an in-place weight update.
        for restack in (False, True):
            if restack:
                attn.stack_q_rel_sink()
            for start, proj in (
                (q_start, attn.wq_du),
                (rel_start, attn.wr_du),
                (sink_start, attn.attn_sink_proj),
            ):
                weight = proj.weight
                if not getattr(proj, WEIGHT_FLIPPED_ATTR, False):
                    weight = weight.t()  # kept [out, in] (the local q weight)
                stacked = attn.qrs_weight[:, start : start + weight.shape[1]]
                assert torch.equal(stacked, weight)
            scale = attn.qrs_scale
            q_scale = attn.q_scale.flatten().float()
            assert torch.equal(scale[q_start : q_start + q_scale.numel()], q_scale)
            assert torch.equal(
                scale[sink_start : sink_start + attn.num_heads],
                torch.ones(attn.num_heads),
            )
    steps = ([24], [11, 6, 1, 1, 1, 1, 1, 1, 1])
    torch_path = [run(chunks) for chunks in steps]
    calls: list[int] = []

    def kernel(*args, **kwargs):
        calls.append(len(args[0]))
        return _host_q_rel_sink(*args, **kwargs)

    monkeypatch.setattr(q_rel_sink, "kernel_applies", lambda x, w: True)
    monkeypatch.setattr(q_rel_sink, "q_rel_sink", kernel)
    for chunks, expected in zip(steps, torch_path, strict=True):
        calls.clear()
        fused = run(chunks)
        assert calls, "no step ran the kernel"
        _assert_matches_transformers(reference, fused)
        # The kernel keeps the projections in fp32 and rounds q and rel once, as
        # XLA computes the torch path on TPU; on the host the torch path rounds
        # each projection to bf16 first, so the two drift apart over the visits.
        cos = _visit_cosines(fused.visit_outputs, expected.visit_outputs)
        assert cos[:_TIGHT_VISITS].min() > 0.99, cos


def test_stacked_q_rel_sink_matches_the_projections(tiny_model):
    """The XLA projection of the buckets the kernel does not take reads the
    stacked weights (so every replicated trace takes the same inputs) and
    gives what the separate projections give."""
    model, _, _ = tiny_model
    generator = torch.Generator().manual_seed(0)
    for layer in model.model.layers:
        attn = layer.attn
        x = torch.randn(
            48, attn.qrs_weight.shape[0], generator=generator, dtype=torch.bfloat16
        )
        tau = None if attn.is_local else 1 + torch.rand(48, generator=generator)
        stacked = attn._q_rel_sink_stacked(x, tau)
        separate = attn._q_rel_sink_unstacked(x, tau)
        for got, want in zip(stacked, separate, strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape
            torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=1e-2)


def test_messages_reach_the_output(tiny_model):
    """Without the message gains the first message pass leaves transformers'
    output: passes >= 1 do read the previous pass."""
    model, reference, run = tiny_model
    for layer in model.model.layers:
        if layer.message_gates is not None:
            for gate in layer.message_gates.values():
                gate.forget_gain.data.zero_()
    cos = _visit_cosines(run([24]).visit_outputs, reference["visit_outputs"])
    assert cos[5] > 0.99 and cos[6] < 0.9, cos


def test_plain_stack_matches_the_loop_models_prelude(build_tiny):
    """The first two layers without a loop_config are transformers' first
    two layer visits of the looped model."""
    _, reference, run = build_tiny(_plain_stack(ref.TINY_TEXT_CONFIG, 2))
    result = run([13, 11])
    cos = _visit_cosines(result.visit_outputs, reference["visit_outputs"][:2])
    assert cos.min() > 0.999, cos


def test_head_logits_match_transformers(tiny_model):
    """The bf16 unembedding softcapped with the padded vocabulary dropped;
    transformers rounds its logits to bf16 before the softcap, where TPU keeps
    the fp32 accumulator."""
    model, reference, _ = tiny_model
    head_logits = model.compute_logits(reference["hidden_states"])
    torch.testing.assert_close(head_logits, reference["logits"], rtol=2**-8, atol=1e-3)
