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
"""Mistral-Medium-3.5-128B is served by vLLM's Mistral3ForConditionalGeneration:
registration, the released checkpoint's tensor names (FP8 scales included), YaRN
RoPE and the TP8 plan, on CPU."""

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Ministral3Config, Mistral3Config
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers import rotary_embedding
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)
from vllm.model_executor.models import ModelRegistry, llama, mistral, mistral3
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.models import register_model_directories

# A module import, not the class: see the note in models/mistral3/model.py.
from vllm_torchtpu.models.mistral3 import model as model_module
from vllm_torchtpu.models.mistral3 import patch as patch_module
from vllm_torchtpu.models.mistral3 import plans as plans_module
from vllm_torchtpu.models.mistral3.plans import PLANS
from vllm_torchtpu.models.vllm import register_models

BF16 = torch.bfloat16

# text_config of mistralai/Mistral-Medium-3.5-128B's config.json (revision ff62230e).
RELEASED_TEXT_CONFIG = dict(
    vocab_size=131072,
    hidden_size=12288,
    intermediate_size=28672,
    num_hidden_layers=88,
    num_attention_heads=96,
    num_key_value_heads=8,
    head_dim=128,
    hidden_act="silu",
    max_position_embeddings=262144,
    rms_norm_eps=1e-05,
    rope_parameters={
        "beta_fast": 4.0, "beta_slow": 1.0, "factor": 64.0, "llama_4_scaling_beta": 0,
        "mscale": 1.0, "mscale_all_dim": 0.0, "original_max_position_embeddings": 4096,
        "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn",
    },
    sliding_window=None,
    tie_word_embeddings=False,
)  # fmt: skip
TINY = dict(
    vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256,
)  # fmt: skip
TINY_ROPE = {
    **RELEASED_TEXT_CONFIG["rope_parameters"],
    "original_max_position_embeddings": 64,
}
LINEARS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)  # fmt: skip
FP8_SUFFIXES = ("weight", "weight_scale_inv", "activation_scale")


def _text_config(**overrides) -> Ministral3Config:
    return Ministral3Config(**{**RELEASED_TEXT_CONFIG, **overrides})


def test_architecture_resolves_to_vllm_mistral3():
    """No vllm-torchtpu registration replaces vLLM's class for this checkpoint."""
    register_models()  # plugin load order
    register_model_directories()
    arch = "Mistral3ForConditionalGeneration"
    model_cls = ModelRegistry.models[arch].load_model_cls()
    assert model_cls is mistral3.Mistral3ForConditionalGeneration
    assert model_cls is model_module.Mistral3ForConditionalGeneration


def test_released_config_parses_as_ministral3_text():
    config = Mistral3Config(
        text_config={"model_type": "ministral3", **RELEASED_TEXT_CONFIG}
    )
    assert isinstance(config.text_config, Ministral3Config)
    assert config.text_config.rope_parameters["rope_type"] == "yarn"


@pytest.mark.parametrize("field", ["num_attention_heads", "num_key_value_heads",
                                   "intermediate_size", "vocab_size"])  # fmt: skip
def test_tp8_plan_divides_released_shapes(field):
    assert RELEASED_TEXT_CONFIG[field] % PLANS["tp8"]["tp"] == 0


def test_tp8_plan_matches_its_snapshot():
    snapshot = Path(plans_module.__file__).parent / "validation/plan_snapshots/tp8.json"
    assert json.loads(snapshot.read_text()) == {"plan": "tp8", **PLANS["tp8"]}


def _checkpoint_text_names(num_layers: int) -> list[str]:
    """The text tensors of the released HF checkpoint, transcribed from its
    model.safetensors.index.json: per FP8 linear the e4m3 `weight`, its scalar
    `weight_scale_inv` and the static `activation_scale`; bf16 norms,
    embedding and lm_head. 2027 of the index's 2465 tensors at 88 layers; the
    other 438 are the vision tower's and the projector's."""
    lm = "model.language_model."
    names = [f"{lm}embed_tokens.weight", f"{lm}norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        prefix = f"{lm}layers.{i}."
        names += [
            f"{prefix}{n}.weight"
            for n in ("input_layernorm", "post_attention_layernorm")
        ]
        for linear in LINEARS:
            names += [f"{prefix}{linear}.{suffix}" for suffix in FP8_SUFFIXES]
    return names


def test_fp8_scale_names_map_to_vllm_fp8_parameters():
    """The checkpoint's FP8 scale names reach the parameters vLLM's fp8 linear
    method registers (`weight_scale`, `input_scale`) on the text model."""
    mapper = mistral3.Mistral3ForConditionalGeneration.hf_to_vllm_mapper
    prefix = "model.language_model.layers.7.self_attn.q_proj."
    mapped = mapper.apply_list(
        [prefix + s for s in ("weight", "weight_scale_inv", "activation_scale")]
    )
    target = "language_model.model.layers.7.self_attn.q_proj."
    assert mapped == [target + s for s in ("weight", "weight_scale", "input_scale")]
    assert mapper.apply_list(["lm_head.weight"]) == ["language_model.lm_head.weight"]


def test_released_yarn_rope(monkeypatch):
    """The released rope_parameters build vLLM's YaRN rotary embedding with
    attention factor 0.1 * ln(64) + 1 on cos and sin (mscale_all_dim 0)."""
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rope = get_rope(
            128,
            262144,
            rope_parameters=RELEASED_TEXT_CONFIG["rope_parameters"],
            dtype=torch.float32,
        )
    assert isinstance(rope, YaRNScalingRotaryEmbedding)
    assert rope.is_neox_style and rope.base == 1e6 and rope.scaling_factor == 64.0
    assert rope.mscale == pytest.approx(0.1 * math.log(64.0) + 1.0)
    cos, sin = rope.cos_sin_cache[:1].float().chunk(2, dim=-1)
    torch.testing.assert_close(cos, torch.full_like(cos, rope.mscale))
    torch.testing.assert_close(sin, torch.zeros_like(sin))


@pytest.fixture
def tiny_text_model(monkeypatch, request):
    """vLLM's text model for the checkpoint (MistralForCausalLM) at TINY shapes
    with the released YaRN parameters, built on CPU without quantization."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(llama, "Attention", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    config = _text_config(**TINY, rope_parameters=TINY_ROPE)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(
        hf_config=config, hf_text_config=config, max_model_len=256, dtype=BF16,
        head_dtype=None,
    )  # fmt: skip
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(BF16):
        model = mistral.MistralForCausalLM(vllm_config=vllm_config)
    return model, config, vllm_config


def test_text_checkpoint_names_load_into_every_parameter(tiny_text_model):
    """Every released text tensor name (FP8 scales aside, which need the fp8
    method's parameters) maps through Mistral3's mapper onto the text model."""
    model, config, vllm_config = tiny_text_model
    mapper = mistral3.Mistral3ForConditionalGeneration.hf_to_vllm_mapper
    h, i = config.hidden_size, config.intermediate_size
    q, kv = (
        config.num_attention_heads * config.head_dim,
        config.num_key_value_heads * config.head_dim,
    )
    shapes = {"embed_tokens": (config.vocab_size, h), "lm_head": (config.vocab_size, h),
              "q_proj": (q, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, q),
              "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}  # fmt: skip
    gen = torch.Generator().manual_seed(0)
    tensors = {}
    for name in _checkpoint_text_names(config.num_hidden_layers):
        if not name.endswith(".weight"):
            continue
        shape = next((s for key, s in shapes.items() if f"{key}." in name), (h,))
        mapped = mapper.apply_list([name])[0]
        assert mapped.startswith("language_model.")
        tensors[mapped.removeprefix("language_model.")] = torch.randn(
            shape, generator=gen
        ).to(BF16)
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors.items())

    assert loaded == {name for name, _ in model.named_parameters()}
    torch.testing.assert_close(model.lm_head.weight.data, tensors["lm_head.weight"])


def test_text_model_uses_released_yarn_and_no_llama4_scaling(tiny_text_model):
    model, _, _ = tiny_text_model
    attn = model.model.layers[0].self_attn
    assert isinstance(attn.rotary_emb, YaRNScalingRotaryEmbedding)
    assert attn.rotary_emb.mscale == pytest.approx(0.1 * math.log(64.0) + 1.0)
    assert not attn.do_llama_4_scaling


class _MixTokens(torch.nn.Module):
    """Stands in for the attention kernel: every row reads the rows before it,
    so a chunked attention would change the result."""

    def forward(self, q, k, v):
        reps = q.shape[-1] // k.shape[-1]
        w = torch.tril(torch.ones(q.shape[0], q.shape[0], dtype=torch.float32))
        mixed = (w / w.sum(-1, keepdim=True)) @ (k * v).float().repeat(1, reps)
        return (q.float() + mixed).to(q.dtype)


@pytest.mark.parametrize("first_layer", [True, False])
def test_chunked_forward_matches_upstream(tiny_text_model, first_layer):
    model, config, vllm_config = tiny_text_model
    # float32 and a tolerance: CPU matmuls may round a row differently at
    # another row count (K = 96 does), which is the backend's, not the patch's.
    layer = model.model.layers[0].float()
    layer.self_attn.attn = _MixTokens()
    gen = torch.Generator().manual_seed(0)
    for param in layer.parameters():  # the fixture loads no weights
        param.data.copy_(torch.randn(param.shape, generator=gen) / 8)
    tokens, h = 8, config.hidden_size
    positions = torch.arange(tokens)
    hidden = torch.randn(tokens, h, generator=gen)
    residual = None if first_layer else torch.randn(tokens, h, generator=gen)
    with set_current_vllm_config(vllm_config), torch.no_grad():
        want = patch_module._orig_layer_forward(layer, positions, hidden, residual)
        whole = patch_module._chunked_forward(layer, positions, hidden, residual, 1)
        got = patch_module._chunked_forward(layer, positions, hidden, residual, 2)
    for w1, w in zip(whole, want, strict=True):
        assert torch.equal(w1, w)
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "libtpu_args, tokens, w8a16_max_rows, tp_size, chunked",
    [
        pytest.param(f"{patch_module._SC_ALL_REDUCE_MIN_BYTES_FLAG}=1024", 16, 0, 8,
                     True, id="chunks_above_threshold"),
        pytest.param(f"{patch_module._SC_ALL_REDUCE_MIN_BYTES_FLAG}=1024", 8, 0, 8,
                     False, id="chunk_below_threshold"),
        pytest.param("", 16, 0, 8, False, id="no_threshold"),
        pytest.param(f"{patch_module._SC_ALL_REDUCE_MIN_BYTES_FLAG}=1024", 16, 0, 1,
                     False, id="tp1"),
        pytest.param(f"{patch_module._SC_ALL_REDUCE_MIN_BYTES_FLAG}=1024", 16, 8, 8,
                     False, id="chunk_takes_w8a16"),
        pytest.param(f"{patch_module._SC_ALL_REDUCE_MIN_BYTES_FLAG}=1024", 16, 16, 8,
                     True, id="bucket_takes_w8a16_too"),
    ],
)  # fmt: skip
def test_use_chunked_overlap(
    monkeypatch, libtpu_args, tokens, w8a16_max_rows, tp_size, chunked
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", libtpu_args)
    monkeypatch.setattr(
        patch_module.envs, "TPU_FP8_LINEAR_W8A16_MAX_ROWS", w8a16_max_rows
    )
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=SimpleNamespace(tp_size=tp_size))
    )
    # 64 bf16 columns: 128 bytes a row, so a 1024-byte threshold is 8 rows.
    hidden = torch.zeros(tokens, 64, dtype=BF16)
    assert patch_module._use_chunked_overlap(layer, hidden) is chunked


@pytest.mark.parametrize("first_layer", [True, False])
def test_chunked_trace_lifts_the_one_chunk_trace_inputs(tiny_text_model, first_layer):
    """shape_variants hands a bucket between traces only when their graphs take
    the same inputs in the same order, so two chunks must lift one chunk's."""
    model, config, vllm_config = tiny_text_model
    layer = model.model.layers[0].float()
    layer.self_attn.attn = _MixTokens()
    lifted = {}

    def capture(num_chunks):
        def backend(gm, example_inputs):
            lifted[num_chunks] = shape_variants.graph_signature(gm)
            return gm.forward

        return backend

    tokens, h = 16, config.hidden_size
    for num_chunks in (1, 2):
        torch._dynamo.reset()
        positions = torch.arange(tokens)
        hidden = torch.randn(tokens, h)
        residual = None if first_layer else torch.randn(tokens, h)
        for t in (positions, hidden, residual):
            if t is not None:
                torch._dynamo.mark_dynamic(t, 0)
        compiled = torch.compile(
            lambda p, x, r, n=num_chunks: patch_module._chunked_forward(
                layer, p, x, r, n
            ),
            backend=capture(num_chunks),
            fullgraph=True,
        )
        with set_current_vllm_config(vllm_config), torch.no_grad():
            compiled(positions, hidden, residual)
    assert lifted[2] == lifted[1]


class _FakeTpGroup:
    """Reduce-scatter and all-gather over `world` threads, one per TP rank."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.slots: list[torch.Tensor | None] = [None] * world
        self.local = threading.local()

    def _exchange(self, x: torch.Tensor) -> list[torch.Tensor]:
        self.slots[self.local.rank] = x
        self.barrier.wait()
        got = [t for t in self.slots if t is not None]
        self.barrier.wait()
        return got

    def reduce_scatter(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        assert dim == 0
        total = torch.stack(self._exchange(x)).sum(0)
        return total.chunk(self.world)[self.local.rank]

    def all_gather(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        assert dim == 0
        return torch.cat(self._exchange(x))


def _shard_row_parallel(layer, world: int) -> None:
    """Every rank holds the full column-parallel weights and 1/world of each
    row-parallel one, so the partial sums add up to the unsharded layer's
    (exactly, for world 2)."""
    layer.self_attn.o_proj.tp_size = world
    with torch.no_grad():
        layer.self_attn.o_proj.weight.div_(world)
        layer.mlp.down_proj.weight.div_(world)


def _sp_rank_view(
    layer, rank: int, last: bool, nxt: SimpleNamespace | None = None
) -> SimpleNamespace:
    """What `_sequence_parallel_forward` reads of rank `rank`'s layer, whose
    next layer's view is `nxt`."""
    return SimpleNamespace(
        self_attn=layer.self_attn,
        mlp=layer.mlp,
        input_layernorm=layer.input_layernorm,
        post_attention_layernorm=layer.post_attention_layernorm,
        _tpu_sp_last=last,
        _tpu_sp_next=nxt,
        _tpu_sp_tp_rank=torch.tensor([rank], dtype=torch.int32),
        # `rope_qkv_rows` is a TPU kernel.
        _tpu_sp_rope_rows=False,
    )


def _bf16_stand_ins(monkeypatch) -> None:
    """The FP8 quantize + matmul ops are TPU-only: the gathered bf16 rows and
    the bf16 linear stand in for them."""
    monkeypatch.setattr(
        dense_sequence_parallel,
        "quantize_all_gather_linear",
        lambda linear, x, n: linear(dense_sequence_parallel.all_gather_tokens(x, n))[0],
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "quantize_all_gather",
        lambda x, n: (dense_sequence_parallel.all_gather_tokens(x, n), None),
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "apply_prequantized_fp8_linear",
        lambda linear, x, scale: linear(x)[0],
    )


def _seeded_layer(model, index: int = 0, seed: int = 0):
    layer = model.model.layers[index].float()
    layer.self_attn.attn = _MixTokens()
    gen = torch.Generator().manual_seed(seed)
    for param in layer.parameters():  # the fixture loads no weights
        param.data.copy_(torch.randn(param.shape, generator=gen) / 8)
    return layer, gen


def _sp_test_group(monkeypatch, world: int) -> "_FakeTpGroup":
    """`world` thread ranks for the collectives, and the bf16 stand-ins."""
    group = _FakeTpGroup(world)
    monkeypatch.setattr(
        patch_module, "tensor_model_parallel_reduce_scatter", group.reduce_scatter
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", group.all_gather
    )
    monkeypatch.setattr(patch_module, "ordered_after", lambda x, dep: x)
    _bf16_stand_ins(monkeypatch)
    return group


def _rank_shards(tokens: int, num_chunks: int, world: int) -> list[torch.Tensor]:
    """A rank's shard: its rows of each chunk, in chunk order."""
    piece = tokens // (num_chunks * world)
    return [
        torch.cat(
            [
                torch.arange(piece) + c * (tokens // num_chunks) + rank * piece
                for c in range(num_chunks)
            ]
        )
        for rank in range(world)
    ]


def _run_ranks(group: "_FakeTpGroup", world: int, run) -> dict:
    results: dict = {}

    def target(rank: int) -> None:
        group.local.rank = rank
        results[rank] = run(rank)

    threads = [threading.Thread(target=target, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == list(range(world))
    return results


@pytest.mark.parametrize("first_layer", [True, False])
@pytest.mark.parametrize("last_layer", [True, False])
@pytest.mark.parametrize("num_chunks", [1, 2, 4])
def test_sequence_parallel_forward_matches_upstream(
    tiny_text_model, monkeypatch, first_layer, last_layer, num_chunks
):
    model, config, vllm_config = tiny_text_model
    world = 2
    layer, gen = _seeded_layer(model)
    tokens, h = 16, config.hidden_size
    positions = torch.arange(tokens)
    hidden = torch.randn(tokens, h, generator=gen)
    residual = None if first_layer else torch.randn(tokens, h, generator=gen)
    with set_current_vllm_config(vllm_config), torch.no_grad():
        want = patch_module._orig_layer_forward(layer, positions, hidden, residual)

    group = _sp_test_group(monkeypatch, world)
    _shard_row_parallel(layer, world)
    shards = _rank_shards(tokens, num_chunks, world)

    def run(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        nxt = None if last_layer else _sp_rank_view(layer, rank, True)
        rank_layer = _sp_rank_view(layer, rank, last_layer, nxt)
        rows = shards[rank]
        h_in = hidden if first_layer else hidden[rows]
        r_in = None if first_layer else residual[rows]
        with set_current_vllm_config(vllm_config), torch.no_grad():
            h_out, r_out = patch_module._sequence_parallel_forward(
                rank_layer, positions, h_in, r_in, num_chunks
            )
        # With chunks, a layer but the last hands the next one its chunk 0
        # with the residual (test_sequence_parallel_next_chunk_matches_upstream).
        assert isinstance(r_out, tuple) == (num_chunks > 1 and not last_layer)
        return h_out, r_out[0] if isinstance(r_out, tuple) else r_out

    results = _run_ranks(group, world, run)
    for i, w in enumerate(want):
        if last_layer:
            got = [results[r][i] for r in range(world)]
            assert all(torch.equal(g, got[0]) for g in got)
            got = got[0]
        else:
            got = torch.empty_like(w)
            for r in range(world):
                got[shards[r]] = results[r][i]
        torch.testing.assert_close(got, w, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("first_layer", [True, False])
@pytest.mark.parametrize("num_chunks", [2, 4])
def test_sequence_parallel_next_chunk_matches_upstream(
    tiny_text_model, monkeypatch, first_layer, num_chunks
):
    """Chunk-0 hand-overs through a middle layer, which takes one and gives
    one, into the last layer: the upstream layers' result."""
    model, config, vllm_config = tiny_text_model
    world = 2
    first, gen = _seeded_layer(model, 0, seed=0)
    second, _ = _seeded_layer(model, 1, seed=1)
    layers = (first, second, first)
    tokens, h = 16, config.hidden_size
    positions = torch.arange(tokens)
    hidden = torch.randn(tokens, h, generator=gen)
    residual = None if first_layer else torch.randn(tokens, h, generator=gen)
    want = (hidden, residual)
    with set_current_vllm_config(vllm_config), torch.no_grad():
        for layer in layers:
            want = patch_module._orig_layer_forward(layer, positions, *want)

    group = _sp_test_group(monkeypatch, world)
    for layer in (first, second):
        _shard_row_parallel(layer, world)
    shards = _rank_shards(tokens, num_chunks, world)

    def run(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        views: list[SimpleNamespace] = []
        for k, layer in reversed(list(enumerate(layers))):
            last = k == len(layers) - 1
            views.insert(
                0, _sp_rank_view(layer, rank, last, None if last else views[0])
            )
        rows = shards[rank]
        x = (hidden, None) if first_layer else (hidden[rows], residual[rows])
        with set_current_vllm_config(vllm_config), torch.no_grad():
            for k, view in enumerate(views):
                x = patch_module._sequence_parallel_forward(
                    view, positions, *x, num_chunks
                )
                assert isinstance(x[1], tuple) == (k < len(views) - 1)
        return x

    results = _run_ranks(group, world, run)
    for i, w in enumerate(want):
        got = [results[r][i] for r in range(world)]
        assert all(torch.equal(g, got[0]) for g in got)
        torch.testing.assert_close(got[0], w, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_chunks", [1, 2, 4])
def test_sequence_parallel_trace_lifts_the_upstream_trace_inputs(
    tiny_text_model, monkeypatch, num_chunks
):
    """The sequence-parallel bucket's trace and the other buckets' traces must
    lift the same graph inputs in the same order (see shape_variants), the
    first layer's read of the second's input norm for its chunk-0 hand-over
    included."""
    model, config, vllm_config = tiny_text_model
    world = 2
    first, _ = _seeded_layer(model, 0, seed=0)
    second, _ = _seeded_layer(model, 1, seed=1)
    model_sp = patch_module._ModelSequenceParallel()
    for layer in (first, second):
        _shard_row_parallel(layer, world)
        layer._tpu_sp = model_sp
        layer._tpu_sp_last = layer is second
        layer._tpu_sp_rope_rows = False  # `rope_qkv_rows` is a TPU kernel
    first.__dict__["_tpu_sp_next"] = second
    first.register_buffer(
        "_tpu_sp_tp_rank", torch.tensor([0], dtype=torch.int32), persistent=False
    )
    monkeypatch.setattr(patch_module, "ordered_after", lambda x, dep: x)
    # Single-process stand-ins with the collectives' shapes.
    monkeypatch.setattr(
        parallel_state._TP, "all_reduce", lambda x: x * world, raising=False
    )
    monkeypatch.setattr(
        patch_module,
        "tensor_model_parallel_reduce_scatter",
        lambda x, dim: x.narrow(0, 0, x.shape[0] // world) * world,
    )
    monkeypatch.setattr(
        dense_sequence_parallel,
        "tensor_model_parallel_all_gather",
        lambda x, dim: torch.cat([x] * world),
    )
    _bf16_stand_ins(monkeypatch)
    monkeypatch.setattr(
        patch_module, "_sequence_parallel_chunks", lambda layer, n: num_chunks
    )
    lifted = {}

    def capture(sp):
        def backend(gm, example_inputs):
            lifted[sp] = shape_variants.graph_signature(gm)
            return gm.forward

        return backend

    tokens, h = 16, config.hidden_size
    for sp in (False, True):
        monkeypatch.setattr(
            dense_sequence_parallel, "use_sequence_parallel", lambda n, tp, sp=sp: sp
        )
        torch._dynamo.reset()
        positions = torch.arange(tokens)
        hidden = torch.randn(tokens, h)
        for t in (positions, hidden):
            torch._dynamo.mark_dynamic(t, 0)
        compiled = torch.compile(
            lambda p, x: patch_module._forward(
                second, p, *patch_module._forward(first, p, x, None)
            ),
            backend=capture(sp),
            fullgraph=True,
        )
        with set_current_vllm_config(vllm_config), torch.no_grad():
            compiled(positions, hidden)
    assert lifted[True] == lifted[False]


def test_unquantized_layer_does_not_run_sequence_parallel(tiny_text_model):
    model, _, vllm_config = tiny_text_model
    with set_current_vllm_config(vllm_config):
        assert not patch_module._supports_sequence_parallel(model.model.layers[0])


class _Fp8:
    pass


def _sp_candidate_layer() -> SimpleNamespace:
    def proj():
        return SimpleNamespace(
            tp_size=8, bias=None, input_is_parallel=True, quant_method=_Fp8()
        )

    return SimpleNamespace(
        ada_rms_norm_t_cond=None,
        self_attn=SimpleNamespace(o_proj=proj(), qkv_proj=proj()),
        mlp=SimpleNamespace(down_proj=proj(), gate_up_proj=proj()),
    )


@pytest.mark.parametrize(
    "refusal, o_proj_bias, supported",
    [
        pytest.param(None, None, True, id="admitted"),
        pytest.param("requant_block_size=128", None, False, id="fp8_refused"),
        pytest.param(None, torch.zeros(4), False, id="o_proj_bias"),
    ],
)
def test_supports_sequence_parallel(
    tiny_text_model, monkeypatch, refusal, o_proj_bias, supported
):
    """An FP8 setting the pre-quantized matmul refuses, or a row-parallel bias
    it would drop, keeps the all-reduce path rather than failing the load."""
    _, _, vllm_config = tiny_text_model
    monkeypatch.setattr(patch_module, "VllmFp8LinearMethodTPU", _Fp8)
    seen = []

    def validate(linear, *, min_tokens):
        seen.append(min_tokens)
        if refusal:
            raise NotImplementedError(refusal)

    monkeypatch.setattr(dense_sequence_parallel, "validate_fp8_linear_for_sp", validate)
    layer = _sp_candidate_layer()
    layer.self_attn.o_proj.bias = o_proj_bias
    with set_current_vllm_config(vllm_config):
        assert patch_module._supports_sequence_parallel(layer) is supported
    if supported:
        assert seen == [8 * dense_sequence_parallel.MIN_TOKENS_PER_RANK] * 2


@pytest.mark.parametrize("supported", [(True, True), (True, False), (False, True)])
def test_model_runs_sequence_parallel_on_every_layer_or_none(
    monkeypatch, request, supported
):
    """The first layer slices the embedding and the last gathers, so one
    layer that cannot run sequence parallel keeps every layer off it."""
    answers = iter(supported)
    monkeypatch.setattr(
        patch_module, "_supports_sequence_parallel", lambda layer: next(answers)
    )
    monkeypatch.setattr(
        mistral.MistralDecoderLayer, "__init__", patch_module._patched_layer_init
    )
    model, config, _ = request.getfixturevalue("tiny_text_model")
    layers = model.model.layers
    assert config.num_hidden_layers == len(supported) == 2
    assert all(layer._tpu_sp is layers[0]._tpu_sp for layer in layers)
    assert layers[0]._tpu_sp.enabled is all(supported)
    assert [layer._tpu_sp_last for layer in layers] == [False, True]
    assert layers[0]._tpu_sp_tp_rank.tolist() == [0]


@pytest.mark.parametrize(
    "tokens, tp_size, chunks",
    [(8192, 8, 4), (4096, 8, 1), (8192, 16, 1), (8200, 8, 1), (16384, 16, 4)],
)
def test_sequence_parallel_chunks(tokens, tp_size, chunks):
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=SimpleNamespace(tp_size=tp_size))
    )
    assert patch_module._sequence_parallel_chunks(layer, tokens) == chunks


def test_sequence_parallel_decision_starts_with_each_models_first_layer(
    tiny_text_model, monkeypatch
):
    """A pipeline stage builds from its first layer, not layer 0; a later
    model starts a decision of its own."""
    _, _, vllm_config = tiny_text_model
    monkeypatch.setattr(patch_module, "_building", None)
    monkeypatch.setattr(patch_module, "_supports_sequence_parallel", lambda layer: True)
    monkeypatch.setattr(
        patch_module, "_ropes_into_attention_inputs", lambda attn: False
    )

    def fake_init(self, layer_idx):
        self.layer_idx = layer_idx
        self.self_attn = SimpleNamespace(o_proj=SimpleNamespace(tp_rank=0))
        self.input_layernorm = SimpleNamespace(weight=torch.zeros(1))

    monkeypatch.setattr(patch_module, "_orig_layer_init", fake_init)

    def build(*indices):
        layers = []
        for i in indices:
            layer = torch.nn.Module()
            with set_current_vllm_config(vllm_config):
                patch_module._patched_layer_init(layer, i)
            layers.append(layer)
        return layers

    stage = build(1)  # the second stage of a two-layer model
    assert stage[0]._tpu_sp_last and stage[0]._tpu_sp.enabled
    first, second = build(0, 1), build(0, 1)
    assert first[0]._tpu_sp is first[1]._tpu_sp is not second[0]._tpu_sp
    assert first[0]._tpu_sp is not stage[0]._tpu_sp


def test_ordered_after_traces_on_meta_tensors():
    """The op is built before tracing; Dynamo must trace a call to it, not
    its construction (which raised in the compiled forward)."""
    from vllm_torchtpu.layers.adapter.custom_ops import optimization_barrier_op

    optimization_barrier_op.register_ordered_after_op()
    x = torch.empty((8, 4), dtype=BF16, device="meta")
    dep = torch.empty((2, 4), dtype=BF16, device="meta")
    out = optimization_barrier_op.ordered_after(x, dep)
    assert (out.shape, out.dtype, out.device.type) == (x.shape, BF16, "meta")
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(
        optimization_barrier_op.ordered_after, backend=backend, fullgraph=True
    )
    compiled(x, dep)
    assert len(graphs) == 1


def test_attention_input_views_give_back_q_k_v():
    """`rope_qkv_rows`' buffers hold q in RPA v3's packed q layout and k | v
    as `merge_kv` packs them; the views handed to the attention give back the
    rotated q, k and v."""
    tokens, heads, head_dim = 8, 6, 128
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(tokens, heads * head_dim, generator=gen).to(BF16)
    k = torch.randn(tokens, head_dim, generator=gen).to(BF16)
    v = torch.randn(tokens, head_dim, generator=gen).to(BF16)
    q_packed = q.view(1, tokens, heads // 2, 2, head_dim).clone()
    kv_packed = torch.stack([k, v], dim=1).view(tokens, 1, 2, head_dim).clone()
    got_q, got_k, got_v = patch_module._attention_input_views(q_packed, kv_packed)
    assert torch.equal(got_q, q)
    assert torch.equal(got_k.reshape(tokens, head_dim), k)
    assert torch.equal(got_v.reshape(tokens, head_dim), v)
    assert got_k.shape == got_v.shape == (tokens, 1, head_dim)


def test_rope_qkv_rows_traces_on_meta_tensors():
    """Like `ordered_after`: Dynamo traces calls to the prebuilt ops, whose
    fakes give block 0's new buffers and the later blocks' updated ones."""
    from vllm_torchtpu.layers.adapter.custom_ops import rope_qkv_op

    rope_qkv_op.register_rope_qkv_ops(2)
    qkv = torch.empty((512, 14 * 128), dtype=BF16, device="meta")
    cos_sin = torch.empty((512, 128), dtype=BF16, device="meta")

    def both_blocks(qkv, cos_sin):
        bufs = rope_qkv_op.rope_qkv_rows(qkv, cos_sin, None, 0, 2)
        return rope_qkv_op.rope_qkv_rows(qkv, cos_sin, bufs, 1, 2)

    q, kv = both_blocks(qkv, cos_sin)
    assert q.shape == (1, 1024, 6, 2, 128) and kv.shape == (1024, 1, 2, 128)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    torch.compile(both_blocks, backend=backend, fullgraph=True)(qkv, cos_sin)
    assert len(graphs) == 1


def test_released_rope_ropes_into_attention_inputs(monkeypatch):
    """The served rotary embedding (TPU YaRN at the released parameters, on
    its full-width table) takes `rope_qkv_rows`; the env switch turns it off."""
    from vllm_torchtpu.layers.adapter import rotary_embedding as tpu_rope

    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rope = get_rope(
            128,
            262144,
            rope_parameters=RELEASED_TEXT_CONFIG["rope_parameters"],
            dtype=torch.float32,
        )
    # The class CustomOp's out-of-tree dispatch builds on TPU.
    rope.__class__ = tpu_rope.TPU_ROPE_CLASSES["YaRNScalingRotaryEmbedding"]
    attn = SimpleNamespace(rotary_emb=rope, head_dim=128, do_llama_4_scaling=False)
    assert patch_module._ropes_into_attention_inputs(attn)
    monkeypatch.setenv("TPU_ROPE_INTO_ATTENTION_INPUTS", "0")
    assert not patch_module._ropes_into_attention_inputs(attn)


class _RecordAttention(torch.nn.Module):
    """Stands in for the attention layer: records its q, k and v."""

    def forward(self, q, k, v):
        self.seen = (q, k, v)
        return q.clone()


def test_decode_tail_hands_rotated_inputs_to_the_next_attention(
    tiny_text_model, monkeypatch
):
    """A decode layer whose MLP call rotates the next layer's qkv
    (`_mlp_ropes_next_qkv`) passes that call the next layer's `[cos | sin]`
    rows and returns its packed q and kv; the next layer hands their views to
    its attention, with no rotation of its own."""
    model, config, vllm_config = tiny_text_model
    layer = model.model.layers[0]
    tokens, h, d = 8, config.hidden_size, config.head_dim
    heads = layer.self_attn.num_heads
    gen = torch.Generator().manual_seed(0)
    layer.self_attn.attn = _RecordAttention()
    for proj in (layer.mlp.gate_up_proj, layer.mlp.down_proj, layer.self_attn.qkv_proj):
        proj.weight_scale = torch.ones(proj.weight.shape[0])
    layer.__dict__.update(_tpu_sp_next=layer, _tpu_sp_last=False)
    for name in ("_mlp_output_in_parts", "_mlp_runs_next_qkv", "_mlp_ropes_next_qkv"):
        monkeypatch.setattr(patch_module, name, lambda layer: True)
    monkeypatch.setattr(patch_module, "_folds_o_proj", lambda layer: False)
    cos_sin = torch.randn(tokens, d, generator=gen).to(BF16)
    monkeypatch.setattr(patch_module, "_cos_sin_rows", lambda attn, pos, x: cos_sin)
    q_packed = torch.randn(1, tokens, heads // 2, 2, d, generator=gen).to(BF16)
    kv_packed = torch.randn(tokens, 1, 2, d, generator=gen).to(BF16)
    calls = []

    def fused(x, residual, *args, parts, tail, cos_sin=None, **kwargs):
        calls.append((tail, cos_sin))
        if cos_sin is None:
            return x, residual
        return q_packed, kv_packed, residual + 1

    monkeypatch.setattr(patch_module.small_all_reduce, "all_reduce_norm_linear", fused)
    positions = torch.arange(tokens)
    qkv = torch.randn(tokens, layer.self_attn.qkv_proj.weight.shape[0], generator=gen)
    residual = torch.randn(tokens, h, generator=gen).to(BF16)
    with set_current_vllm_config(vllm_config), torch.no_grad():
        inputs, res = patch_module._norm_linear_forward(
            layer, positions, qkv.to(BF16), residual
        )
        assert isinstance(inputs, patch_module._AttentionInputs)
        assert inputs.q is q_packed and inputs.kv is kv_packed
        assert torch.equal(res, residual + 1)
        assert calls[-1][0] is not None and calls[-1][1] is cos_sin
        patch_module._norm_linear_forward(layer, positions, inputs, res)
    q, k, v = layer.self_attn.attn.seen
    want_q, want_k, want_v = patch_module._attention_input_views(q_packed, kv_packed)
    assert torch.equal(q, want_q) and torch.equal(k, want_k) and torch.equal(v, want_v)
