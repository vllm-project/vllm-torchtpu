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
"""Unit tests for the TPU Inkling-2-Small model on CPU: registration, the
released config through vLLM's config path, the config hook and quant claim,
checkpoint coverage, the KV-cache layout at TP16, and the plain stack against
transformers' Inkling2 (hf_reference.pt) over prefill and decode steps.

The decoder, ops and expert loaders are Inkling-2-Mini's and are tested in
tests/models/inkling2_mini; this module reuses that module's host harness.
"""

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import pytest
import torch
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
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
import vllm_torchtpu.models.inkling2_mini.model as mini_model_mod
import vllm_torchtpu.models.inkling2_mini.quant as mini_quant_mod
import vllm_torchtpu.models.inkling_2_small.model as model_mod
import vllm_torchtpu.models.inkling_2_small.quant as quant_mod
from tests.models.inkling2_mini import reference_checkpoint as ref
from tests.models.inkling2_mini import test_inkling2_mini as mini
from tests.models.inkling_2_small import tiny_checkpoint as tiny
from tests.runner import test_hma_subpage_packing as hma
from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import get_kv_cache_shape
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.inkling2_mini.ops import attention, sconv
from vllm_torchtpu.models.inkling_2_small.config import TPUInkling2Config
from vllm_torchtpu.models.inkling_2_small.hf_config import (
    Inkling2MMConfig,
    Inkling2TextConfig,
)
from vllm_torchtpu.models.vllm import register_models
from vllm_torchtpu.tpu_info import get_chip_version

BF16, FP32 = torch.bfloat16, torch.float32
HERE = Path(__file__).parent
# The checkpoint's config.json (thinkingmachines/Inkling-2-Small-MXFP8).
RELEASED_CONFIG = json.loads((HERE / "released_config.json").read_text())
RELEASED_TEXT_CONFIG = RELEASED_CONFIG["text_config"]
RELEASED_MXFP8_LAYERS = tuple(range(48))
ARCH = "Inkling2ForConditionalGeneration"


def test_inkling_2_small_is_registered():
    """The checkpoint's arch resolves to the text model with its config hook,
    the model types to the TPU configs, and the format to the quant config."""
    register_models()
    register_model_directories()
    entry = ModelRegistry.models[ARCH]
    assert entry.load_model_cls() is model_mod.Inkling2ForConditionalGeneration
    assert MODELS_CONFIG_MAP[ARCH] is TPUInkling2Config
    assert _CONFIG_REGISTRY["inkling2"] is Inkling2MMConfig
    assert _CONFIG_REGISTRY["inkling2_text"] is Inkling2TextConfig
    for name in ("inkling2", "tpu-inkling2"):
        config_cls = vllm_quantization.get_quantization_config(name)
        assert config_cls is quant_mod.TPUInkling2QuantConfig


def test_released_config_loads_through_vllm(tmp_path):
    """vLLM's get_config parses the checkpoint's config.json: 48 layers, each
    visited once, 40 with a window and the 8 global ones every sixth."""
    register_models()
    (tmp_path / "config.json").write_text(json.dumps(RELEASED_CONFIG))
    config = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, Inkling2MMConfig)
    text = config.get_text_config()
    assert isinstance(text, Inkling2TextConfig)
    assert (text.vocab_size, text.padded_vocab_size) == (200058, 201024)
    assert (text.hidden_size, text.num_hidden_layers, text.n_routed_experts) == (
        4608,
        48,
        384,
    )
    assert text.visit_layer_ids == list(range(48))
    assert text.loop_core_layers == range(0)
    full = [i for i in range(48) if i not in text.local_layer_ids]
    assert full == [5, 11, 17, 23, 29, 35, 41, 47]


def test_text_config_refuses_a_loop():
    loop = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64)
    with pytest.raises(ValueError, match="inkling2_loop"):
        Inkling2TextConfig(**{**RELEASED_TEXT_CONFIG, "loop_config": loop})


def test_mm_config_checks_architecture():
    with pytest.raises(ValueError, match="architectures"):
        Inkling2MMConfig(
            **{
                **RELEASED_CONFIG,
                "architectures": ["Inkling2LoopForConditionalGeneration"],
            }
        )


# --- Config hook and quant claim -----------------------------------------------


def _hook_config(tmp_path, *, tp=16, quantization="inkling2", **overrides):
    hf_config = Inkling2MMConfig(**RELEASED_CONFIG)
    vllm_config = mini._hook_config(tmp_path, tp=tp, quantization=quantization)
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps(ref.hf_quant_config(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS))
    )
    vllm_config.model_config.hf_config = hf_config
    vllm_config.model_config.hf_text_config = hf_config.get_text_config()
    vllm_config.model_config.architecture = ARCH
    # The served budget (README.md).
    vllm_config.model_config.max_model_len = 8192
    vllm_config.scheduler_config = SimpleNamespace(
        max_num_batched_tokens=8192, max_num_seqs=32
    )
    vllm_config.compilation_config = SimpleNamespace(compile_sizes=None)
    vllm_config.additional_config = {}
    for name, value in overrides.items():
        setattr(vllm_config, name, value)
    return vllm_config


def test_override_claims_the_fp8_stub_by_architecture():
    """config.json declares quant_method fp8; the per-tensor precisions are
    in hf_quant_config.json, so the architecture claims the checkpoint."""
    stub = RELEASED_CONFIG["quantization_config"]
    assert stub["quant_method"] == "fp8"
    claim = quant_mod.TPUInkling2QuantConfig.override_quantization_method
    assert claim(stub, None, hf_config=Inkling2MMConfig(**RELEASED_CONFIG)) == (
        "inkling2"
    )
    loop = SimpleNamespace(architectures=["Inkling2LoopForConditionalGeneration"])
    assert claim(stub, None, hf_config=loop) is None
    mini_claim = mini_quant_mod.TPUInkling2LoopQuantConfig.override_quantization_method
    assert mini_claim(stub, None, hf_config=Inkling2MMConfig(**RELEASED_CONFIG)) is None


def test_hook_loads_the_checkpoint_format_with_every_expert_mxfp8(tmp_path):
    vllm_config = _hook_config(tmp_path)
    TPUInkling2Config.verify_and_update_config(vllm_config)
    model_config = vllm_config.model_config
    assert model_config.quantization == "inkling2"
    quant_config = quant_mod.TPUInkling2QuantConfig.from_config(
        model_config.hf_config.quantization_config
    )
    assert quant_config.mxfp8_layers == frozenset(RELEASED_MXFP8_LAYERS)
    assert quant_config.get_name() == "inkling2"
    assert vllm_config.cache_config.enable_prefix_caching is False
    assert vllm_config.cache_config.sliding_window is None


def test_hook_compiles_the_linear_token_buckets(tmp_path, monkeypatch):
    """A lone 4958-token prompt beside the decodes pads to 5120, not 8192."""
    monkeypatch.delenv("TPU_TOKEN_BUCKET_EXTRA", raising=False)
    vllm_config = _hook_config(tmp_path)
    TPUInkling2Config.verify_and_update_config(vllm_config)
    ladder = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    assert vllm_config.compilation_config.compile_sizes == sorted(
        ladder + [3072, 5120, 6144, 7168]
    )


def test_hook_keeps_given_compile_sizes(tmp_path):
    vllm_config = _hook_config(
        tmp_path, compilation_config=SimpleNamespace(compile_sizes=[16, 8192])
    )
    TPUInkling2Config.verify_and_update_config(vllm_config)
    assert vllm_config.compilation_config.compile_sizes == [16, 8192]


def test_hook_samples_from_the_vocab_shards_unless_told_otherwise(tmp_path):
    vllm_config = _hook_config(tmp_path)
    TPUInkling2Config.verify_and_update_config(vllm_config)
    assert vllm_config.additional_config["tpu_vocab_parallel_sampling"] == "all"
    vllm_config = _hook_config(
        tmp_path, additional_config={"tpu_vocab_parallel_sampling": "off"}
    )
    TPUInkling2Config.verify_and_update_config(vllm_config)
    assert vllm_config.additional_config["tpu_vocab_parallel_sampling"] == "off"


def test_hook_dispatches_compiled_helpers_directly_unless_told_otherwise(tmp_path):
    vllm_config = _hook_config(tmp_path)
    TPUInkling2Config.verify_and_update_config(vllm_config)
    assert vllm_config.additional_config["tpu_compile"] == {"fast_compiled_call": True}
    vllm_config = _hook_config(tmp_path, additional_config={"tpu_compile": {}})
    TPUInkling2Config.verify_and_update_config(vllm_config)
    assert vllm_config.additional_config["tpu_compile"] == {}


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"tp": 32}, "tensor_parallel_size"),
        ({"tp": 5}, "tensor_parallel_size"),
        ({"quantization": "fp8"}, "quantization"),
        ({"speculative_config": object()}, "speculative"),
    ],
)
def test_hook_rejects_unsupported_configs(tmp_path, overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUInkling2Config.verify_and_update_config(_hook_config(tmp_path, **overrides))


def test_conv_state_shape_at_tp16(tmp_path):
    """The 8 KV heads replicated over 16 ranks: one per rank, 3 rows of
    [k 128 | v 128 | attn 4608 | mlp 4608]."""
    vllm_config = _hook_config(tmp_path)
    cls = model_mod.Inkling2ForConditionalGeneration
    assert cls.get_mamba_state_shape_from_config(vllm_config) == (
        (3, 2 * 128 + 2 * 4608),
    )


def test_experts_split_over_rank_pairs_on_whole_lane_tiles():
    """Each expert's intermediate halves onto whole 128-lane tiles and whole
    MXFP8 scale blocks, so EP x TP needs no padding."""
    split = model_mod.Inkling2ForConditionalGeneration.moe_expert_tp_size
    assert split == 2
    released = json.loads((Path(__file__).parent / "released_config.json").read_text())
    intermediate = released["text_config"]["intermediate_size"]
    mini_quant_mod._check_shard(intermediate // split, mini_quant_mod.MXFP8_BLOCK)


def test_half_of_each_expert_group_is_replicated_on_the_next():
    """At TP16 under EP: 8 groups of 48 experts, each also holding the
    previous group's last 24."""
    fraction = model_mod.Inkling2ForConditionalGeneration.moe_replicated_fraction
    assert fraction == 0.5
    released = json.loads((Path(__file__).parent / "released_config.json").read_text())
    per_group = released["text_config"]["n_routed_experts"] // 8
    assert int(per_group * fraction) == 24


def test_fp8_kv_token_takes_the_bytes_of_a_bf16_one_at_tp16():
    """One KV head per rank: K and V are 2 rows, padded to the packing (2 for
    bf16, 4 for e4m3), so an fp8 cache saves no bytes at this layout."""

    def token_bytes(dtype: jnp.dtype) -> int:
        shape = get_kv_cache_shape(1, 1, 1, 128, dtype)
        return math.prod(shape) * jnp.dtype(dtype).itemsize

    assert token_bytes(jnp.float8_e4m3fn) == token_bytes(jnp.bfloat16) == 512


# --- Checkpoint layout and loading -------------------------------------------


def test_reference_layout_is_the_released_checkpoint():
    """The tiny checkpoint's `checkpoint_layout` at the released config names
    exactly the released text tensors, with their dtypes and shapes. The
    digests are of the shard headers of Inkling-2-Small-MXFP8 (minus
    model.visual.* and mtp.safetensors)."""
    layout = ref.checkpoint_layout(RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS)
    names = sorted(name for name, *_ in layout)
    lines = sorted(
        f"{name} {mini._SAFETENSORS_DTYPES[dtype]} {list(shape)}"
        for name, shape, dtype, _ in layout
    )
    assert len(names) == 1188
    assert (
        hashlib.sha256("\n".join(names).encode()).hexdigest()
        == "fdaa7e51bc098808ffdb2b4ea42c1102f4db3079115d576ae4351908042fe499"
    )
    assert (
        hashlib.sha256("\n".join(lines).encode()).hexdigest()
        == "a73d5677c4be6accd1c0b7ed300b241e2599f0505a040cb88a7fe29ca84b29b3"
    )


@pytest.fixture
def build_model(monkeypatch, request):
    """Builds the model on the host (TP 1, or ``tp`` for the per-rank head
    counts of the caches) for a text config dict."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(mini_model_mod, "Attention", mini._kv_cache_owner)

    def build(text_config: dict, mxfp8_layers, *, device="cpu", tp=1):
        hf_config = Inkling2MMConfig(architectures=[ARCH], text_config=text_config)
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config.get_text_config(),
            max_model_len=8192,
            dtype=BF16,
            head_dtype=None,
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        quant_config = quant_mod.TPUInkling2QuantConfig(frozenset(mxfp8_layers))
        vllm_config.quant_config = quant_config
        monkeypatch.setattr(
            quant_mod.TPUInkling2QuantConfig, "vllm_config", vllm_config, raising=False
        )
        monkeypatch.setattr(
            mini_model_mod, "get_tensor_model_parallel_world_size", lambda: tp
        )
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            model = model_mod.Inkling2ForConditionalGeneration(vllm_config=vllm_config)
        return model, vllm_config

    return build


def test_released_checkpoint_loads_into_every_parameter(build_model):
    """Every released text tensor loads into the full-size (meta) model and
    fills it, every expert on the MXFP8 method; vision and MTP tensors are
    skipped."""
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
    assert model.model.message_queries is None
    for layer in model.model.layers:
        experts = layer.mlp.experts.routed_experts
        assert type(experts.quant_method) is mini_quant_mod.Inkling2Mxfp8MoEMethod
        assert layer.message_gates is None


@pytest.mark.parametrize("kv_dtype", [BF16, torch.float8_e4m3fn], ids=["auto", "fp8"])
def test_every_layer_gets_its_own_kv_cache_and_conv_state(
    build_model, monkeypatch, kv_dtype
):
    """At TP16 the runner's KV-cache spec (on a tpu7x runner) has 48 attention
    caches (40 with a 1024-token window, 8 full; one KV head each) and 48
    conv-state slots, each under its layer's index, in either cache dtype (the
    bytes per token: test_fp8_kv_token_takes_the_bytes_of_a_bf16_one_at_tp16)."""
    _, vllm_config = build_model(
        RELEASED_TEXT_CONFIG, RELEASED_MXFP8_LAYERS, device="meta", tp=16
    )
    layers = dict(vllm_config.compilation_config.static_forward_context)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v7x-8")
    monkeypatch.setenv("VLLM_TPU_BLOCK_MAJOR_KV", "0")
    get_chip_version.cache_clear()
    try:
        manager = hma._make_manager(kv_cache_dtype=kv_dtype, max_model_len=8192)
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
    assert {s.dtype for s in attn.values()} == {kv_dtype}
    assert len({s.page_size_bytes for s in attn.values()}) == 1
    assert {s.shapes for s in conv.values()} == {((3, 2 * 128 + 2 * 4608),)}
    assert sorted(extract_layer_index(n) for n in attn) == list(range(48))
    assert sorted(extract_layer_index(n) for n in conv) == list(range(48))
    full = [
        extract_layer_index(n)
        for n, spec in attn.items()
        if not isinstance(spec, SlidingWindowSpec)
    ]
    assert sorted(full) == [5, 11, 17, 23, 29, 35, 41, 47]


# --- The plain stack against transformers' Inkling2 ---------------------------
#
# Inkling-2-Mini's host harness (mini._build_tiny's pieces): the real paged
# attention and short-conv ops over per-layer caches, and a dense MoE on the
# decoded MXFP8 experts that combines the experts transformers picked.


@pytest.fixture
def tiny_model(build_model, monkeypatch):
    reference = torch.load(HERE / "hf_reference.pt")
    tensors = tiny.make_checkpoint()
    assert ref.digest(tensors) == reference["checkpoint_digest"]
    model, _ = build_model(tiny.TINY_TEXT_CONFIG, tiny.MXFP8_LAYERS)
    model.load_weights(tensors.items())
    for module in model.modules():
        if isinstance(module, LinearBase) and not isinstance(
            module, mini_model_mod.GateLinear
        ):
            module.quant_method.process_weights_after_loading(module)
    monkeypatch.setattr(attention, "inkling2_attention", mini._host_attention)
    monkeypatch.setattr(sconv, "inkling2_short_conv", mini._host_short_conv)
    monkeypatch.setattr(sconv, "inkling2_short_conv_chain", mini._host_short_conv_chain)
    routes: list[torch.Tensor] = []
    picked: list[torch.Tensor] = []
    monkeypatch.setattr(
        mini_model_mod.Inkling2MoE,
        "forward",
        lambda self, x, valid_tokens=None: mini._dense_moe(self, x, routes, picked),
    )
    num_layers = tiny.TINY_TEXT_CONFIG["num_hidden_layers"]
    layer_outputs: list[torch.Tensor] = []
    for layer in model.model.layers:
        # A layer returns its output and the piece rows it leaves pending.
        layer.register_forward_hook(lambda _, args, out: layer_outputs.append(out[0]))

    def run(chunks: list[int]):
        mini._allocate_caches(model)
        input_ids = reference["input_ids"]
        assert sum(chunks) == len(input_ids)
        hidden, start = [], 0
        picked.clear()
        layer_outputs.clear()
        for size in chunks:
            positions = torch.arange(start, start + size)
            metadata = mini._step_metadata(start, size)
            for module in (mini_model_mod, conv_state_mod):
                monkeypatch.setattr(module, "runtime_metadata", lambda _, m=metadata: m)
            routes[:] = [reference["routes"][i][positions] for i in range(num_layers)]
            with torch.no_grad():
                hidden.append(model(input_ids[positions], positions))
            assert not routes
            start += size
        hidden = torch.cat(hidden)

        def per_layer(steps: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(
                [torch.cat(steps[i::num_layers]) for i in range(num_layers)]
            )

        with torch.no_grad():
            logits = model.compute_logits(hidden)
        return SimpleNamespace(
            hidden=hidden,
            logits=logits,
            picks=per_layer(picked),
            visit_outputs=per_layer(layer_outputs),
        )

    return model, reference, run


def _assert_matches_transformers(reference, result) -> None:
    """Every layer of the 8-layer plain stack (no loop to amplify bf16 noise)
    within the tight bounds Mini holds its first visits to."""
    decisive = reference["route_margins"] > 1e-2
    assert decisive.float().mean() > 0.8
    assert torch.equal(result.picks[decisive], reference["routes"][decisive])
    cos = mini._visit_cosines(result.visit_outputs, reference["visit_outputs"])
    assert cos.min() > 0.99, cos
    final = torch.nn.functional.cosine_similarity(
        result.hidden.float(), reference["hidden_states"].float(), dim=-1
    )
    assert final.min() > 0.99, final
    assert result.logits.dtype == FP32
    assert result.logits.shape == reference["logits"].shape
    logits_cos = torch.nn.functional.cosine_similarity(
        result.logits, reference["logits"], dim=-1
    )
    assert logits_cos.min() > 0.99, logits_cos


def test_prefill_matches_transformers(tiny_model):
    _, reference, run = tiny_model
    _assert_matches_transformers(reference, run([24]))


def test_chunked_prefill_and_decode_match_transformers(tiny_model):
    """A prefill chunk, a second chunk and single-token decode steps read the
    KV caches and conv states each layer wrote before."""
    _, reference, run = tiny_model
    one_step = run([24])
    stepped = run([11, 6, 1, 1, 1, 1, 1, 1, 1])
    _assert_matches_transformers(reference, stepped)
    cos = mini._visit_cosines(stepped.visit_outputs, one_step.visit_outputs)
    assert cos.min() > 0.999, cos
