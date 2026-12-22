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
"""Numerical contracts of the Ergo TPU model, on CPU.

The reference for the forward pass is ``reference.py``: a hand transcription
of transformers v5.25.0 ``modeling_ergo.py``. Upstream itself is not executed
(the pinned vLLM cannot install that transformers release), so these tests
catch wiring, ordering, layout and dtype errors in the serving model, not a
misreading of the upstream source shared by both.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.models.ergo import reference
from vllm_torchtpu.models.ergo.config import ErgoConfig

pytestmark = pytest.mark.usefixtures("_cpu_platform_without_tpu_device")

_HERE = Path(__file__).parent


def _released_checkpoint_tensors(
    quantization: str | None = None,
) -> dict[str, tuple[str, list[int]]]:
    """Schema of ``Amazon-FMR/Ergo-bf16`` (rev 173c7520f36aca27fd694aeb5835c42b1a182827)
    and ``Amazon-FMR/Ergo`` (MXFP4) safetensors headers."""
    tensors: dict[str, tuple[str, list[int]]] = {
        "tok_embeddings.weight": ("F32", [262144, 8192]),
        "norm.weight": ("F32", [8192]),
        "output.weight": ("BF16", [262144, 8192]),
    }
    common_layer = {
        "attention.k_norm.weight": ("F32", [128]),
        "attention.q_norm.weight": ("F32", [128]),
        "attention.wo.weight": ("BF16", [8192, 8192]),
        "attention.wqkv.weight": ("BF16", [10240, 8192]),
        "attention_norm.weight": ("F32", [8192]),
        "ffn_norm.weight": ("F32", [8192]),
        "post_attention_norm.weight": ("F32", [8192]),
        "post_attention_residual.scale": ("F32", [8192]),
        "post_ffn_norm.weight": ("F32", [8192]),
        "post_ffn_residual.scale": ("F32", [8192]),
    }
    dense_ffn = {
        "feed_forward.down.weight": ("BF16", [8192, 32768]),
        "feed_forward.up.weight": ("BF16", [32768, 8192]),
    }
    moe_ffn: dict[str, tuple[str, list[int]]] = {
        "feed_forward.expert_output_norm.scale": ("F32", [256, 8192]),
        "feed_forward.gate_kernel": ("BF16", [8192, 256]),
        "feed_forward.router_bias": ("F32", [256]),
        "feed_forward.shared_down_proj": ("BF16", [8192, 8192]),
        "feed_forward.shared_expert_output_norm.scale": ("F32", [8192]),
        "feed_forward.shared_up_proj": ("BF16", [8192, 8192]),
    }
    if quantization == "mxfp4":
        moe_ffn |= {
            "feed_forward.up_proj": ("U8", [256, 4096, 4096]),
            "feed_forward.up_proj_scale": ("U8", [256, 4096, 256]),
            "feed_forward.down_proj": ("U8", [256, 8192, 2048]),
            "feed_forward.down_proj_scale": ("U8", [256, 8192, 128]),
        }
    else:
        moe_ffn |= {
            "feed_forward.up_proj": ("BF16", [256, 8192, 4096]),
            "feed_forward.down_proj": ("BF16", [256, 4096, 8192]),
        }
    for layer_idx in range(64):
        layer_spec = common_layer | (dense_ffn if layer_idx == 0 else moe_ffn)
        for suffix, spec in layer_spec.items():
            tensors[f"layers.{layer_idx}.{suffix}"] = spec
    return tensors


def _tiny_config(**overrides) -> ErgoConfig:
    """One dense and four MoE layers; layer 3 is global, the others slide over
    4 tokens. Every width differs from the others so that a transposed or
    swapped weight cannot load."""
    values = dict(
        vocab_size=96,
        hidden_size=32,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        global_attention_every_n_layers=4,
        local_attention_window=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
    )
    values.update(overrides)
    return ErgoConfig(**values)


def _checkpoint(config: ErgoConfig, dtype: torch.dtype, seed: int):
    """A random checkpoint in the released layout, names and dtypes
    (matching ``_released_checkpoint_tensors``), with ``dtype`` for BF16."""
    rng = torch.Generator().manual_seed(seed)
    hidden, head_dim = config.hidden_size, config.head_dim
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def matrix(*shape, fan_in):
        values = torch.randn(shape, generator=rng) / math.sqrt(fan_in)
        return values.to(dtype)

    def gain(*shape):
        return 1 + 0.2 * torch.randn(shape, generator=rng)

    ckpt = {
        "tok_embeddings.weight": torch.randn(config.vocab_size, hidden, generator=rng),
        "norm.weight": gain(hidden),
        "output.weight": matrix(config.vocab_size, hidden, fan_in=1),
    }
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"layers.{layer_idx}"
        qkv_rows = (heads + 2 * kv_heads) * head_dim
        ckpt |= {
            f"{prefix}.attention_norm.weight": gain(hidden),
            f"{prefix}.attention.wqkv.weight": matrix(qkv_rows, hidden, fan_in=1),
            f"{prefix}.attention.q_norm.weight": gain(head_dim),
            f"{prefix}.attention.k_norm.weight": gain(head_dim),
            f"{prefix}.attention.wo.weight": matrix(
                hidden, heads * head_dim, fan_in=hidden
            ),
            f"{prefix}.post_attention_norm.weight": gain(hidden),
            f"{prefix}.post_attention_residual.scale": torch.randn(
                hidden, generator=rng
            ),
            f"{prefix}.ffn_norm.weight": gain(hidden),
            f"{prefix}.post_ffn_norm.weight": gain(hidden),
            f"{prefix}.post_ffn_residual.scale": torch.randn(hidden, generator=rng),
        }
        ff = f"{prefix}.feed_forward"
        if not config.is_moe_layer(layer_idx):
            dense = config.first_dense_intermediate_size
            ckpt[f"{ff}.up.weight"] = matrix(dense, hidden, fan_in=hidden)
            ckpt[f"{ff}.down.weight"] = matrix(hidden, dense, fan_in=dense)
            continue
        experts, inter = config.num_experts, config.moe_intermediate_size
        shared = config.shared_intermediate_size
        ckpt |= {
            f"{ff}.gate_kernel": matrix(hidden, experts, fan_in=1),
            f"{ff}.router_bias": 0.3 * torch.randn(experts, generator=rng),
            f"{ff}.up_proj": matrix(experts, hidden, inter, fan_in=hidden),
            f"{ff}.down_proj": matrix(experts, inter, hidden, fan_in=inter),
            f"{ff}.expert_output_norm.scale": gain(experts, hidden),
            f"{ff}.shared_up_proj": matrix(hidden, shared, fan_in=hidden),
            f"{ff}.shared_down_proj": matrix(shared, hidden, fan_in=shared),
            f"{ff}.shared_expert_output_norm.scale": gain(hidden),
        }
    return ckpt


class _EagerAttention(nn.Module):
    """Causal single-sequence GQA attention standing in for the paged backend.

    Matmuls run in the input dtype and the softmax in FP32, as the reference's
    eager attention does, so that BF16 runs round alike.
    """

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads
        self.window = kwargs["per_layer_sliding_window"]

    def forward(self, q, k, v):
        tokens = q.shape[0]
        q = q.reshape(tokens, self.num_heads, self.head_size).transpose(0, 1)
        k = k.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        v = v.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        groups = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        position = torch.arange(tokens)
        mask = position[None, :] <= position[:, None]
        if self.window is not None:
            mask &= position[:, None] - position[None, :] < self.window
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(weights, v).transpose(0, 1).reshape(tokens, -1)


def _vllm_config(config, dtype=torch.bfloat16, parallel=None, **model):
    from vllm.config.compilation import CompilationMode

    parallel_config = dict(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        enable_expert_parallel=False,
        data_parallel_size=1,
        expert_placement_strategy="linear",
    )
    parallel_config.update(parallel or {})
    model_config = dict(
        hf_config=config, dtype=dtype, max_model_len=64, quantization=None
    )
    model_config.update(model)
    return SimpleNamespace(
        model_config=SimpleNamespace(**model_config),
        parallel_config=SimpleNamespace(**parallel_config),
        load_config=SimpleNamespace(load_format="safetensors"),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        cache_config=None,
        quant_config=None,
    )


@pytest.fixture
def ergo(dist_ctx, monkeypatch):
    """The Ergo model module on CPU, with reference attention."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_torchtpu.models.ergo import model

    monkeypatch.setattr(model, "Attention", _EagerAttention)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield model


def _build(module_cls, dtype, *args, **kwargs):
    """Builds under the model dtype as default, as the model loader does."""
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(dtype), torch.inference_mode(False):
        return module_cls(*args, **kwargs)


def _lay_out(module: nn.Module) -> None:
    for child in module.modules():
        quant_method = getattr(child, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(child)
        process_fn = getattr(child, "process_weights_after_loading", None)
        if callable(process_fn):
            process_fn()


def _load(lm: nn.Module, ckpt: dict[str, torch.Tensor]) -> None:
    loaded = lm.load_weights(ckpt.items())
    assert loaded == {name for name, _ in lm.named_parameters()}
    _lay_out(lm)


_INPUT_IDS = torch.tensor([5, 17, 3, 88, 41, 7, 60, 2, 19, 73, 11])


@pytest.mark.parametrize(
    ("dtype", "quantization", "global_attention_scale", "stream_atol", "logit_atol"),
    [
        (torch.float32, None, None, 1e-4, 1e-4),
        (torch.float32, None, 1.5, 1e-4, 1e-4),
        # The served dtype. The serving head rounds logits to BF16 where the
        # reference accumulates them in FP32: half a BF16 ulp below 32 is
        # 2**-4, plus the drift of the stream.
        (torch.bfloat16, None, None, 1e-2, 2**-4 + 2e-2),
        (torch.bfloat16, "mxfp4", None, 1e-2, 2**-4 + 2e-2),
    ],
    ids=["fp32", "fp32_global_scale", "bf16", "mxfp4"],
)
@torch.inference_mode()
def test_logits_match_transcribed_reference(
    ergo, dtype, quantization, global_attention_scale, stream_atol, logit_atol
):
    """Every block of the released config, loaded from the released layout:
    the residual stream after each layer, then the logits."""
    if quantization == "mxfp4":
        config = _tiny_config(
            hidden_size=32,
            moe_intermediate_size=32,
            global_attention_scale=global_attention_scale,
        )
        ckpt, ref_ckpt = _mxfp4_checkpoint(config, dtype, seed=81)
    else:
        config = _tiny_config(global_attention_scale=global_attention_scale)
        ckpt = ref_ckpt = _checkpoint(config, dtype, seed=31)
    lm = _build(
        ergo.ErgoForCausalLM,
        dtype,
        vllm_config=_vllm_config(config, dtype, quantization=quantization),
    )
    _load(lm, ckpt)
    positions = torch.arange(len(_INPUT_IDS))
    expected_streams = reference.reference_hidden_states(config, ref_ckpt, _INPUT_IDS)

    stream = lm.embed_input_ids(_INPUT_IDS)
    assert stream.dtype == torch.float32
    torch.testing.assert_close(stream, expected_streams[0], rtol=0, atol=0)
    for layer, expected in zip(lm.model.layers, expected_streams[1:]):
        stream = layer(positions, stream)
        assert stream.dtype == torch.float32
        torch.testing.assert_close(stream, expected, rtol=0, atol=stream_atol)

    hidden = lm(_INPUT_IDS, positions)
    logits = lm.compute_logits(hidden)

    expected_logits = reference.reference_logits(config, ref_ckpt, _INPUT_IDS)
    assert hidden.dtype == dtype and logits.dtype == torch.float32
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=logit_atol)
    assert (logits.argmax(-1) == expected_logits.argmax(-1)).all()


def test_architecture_and_config_register(monkeypatch):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models import ergo
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    previous = ModelRegistry.models.get("ErgoForCausalLM")
    try:
        ergo.register()
        registered = ModelRegistry.models["ErgoForCausalLM"].load_model_cls()
        assert registered is ErgoForCausalLM
    finally:
        if previous is None:
            ModelRegistry.models.pop("ErgoForCausalLM", None)
        else:
            ModelRegistry.models["ErgoForCausalLM"] = previous

    # Verify the pre_register lifecycle stage (which EngineArgs runs before
    # AutoConfig.from_pretrained) registers ErgoConfig without a manual call.
    target = "vllm_torchtpu.models.ergo.config:register_hf_config"
    monkeypatch.setitem(CONFIG_MAPPING._extra_content, "ergo", None)
    CONFIG_MAPPING._extra_content.pop("ergo", None)
    monkeypatch.setattr(
        patch_registry,
        "PATCHES",
        tuple(p for p in patch_registry.PATCHES if p.target == target),
    )
    monkeypatch.setattr(patch_registry, "_applied", set())
    patch_registry.apply("pre_register")
    config = AutoConfig.from_pretrained(_HERE / "ergo_bf16_config.json")
    assert type(config) is ErgoConfig
    layers = range(config.num_hidden_layers)
    assert sum(config.is_local_layer(i) for i in layers) == 48
    assert [i for i in layers if not config.is_moe_layer(i)] == [0]
    assert config.local_attention_window == 512
    assert config.moe_routed_scaling_factor == 8**0.5
    assert config.global_attention_scale is None


@pytest.mark.parametrize(
    ("quantization", "expected_count"),
    [(None, 1149), ("mxfp4", 1275)],
    ids=["bf16", "mxfp4"],
)
def test_released_checkpoint_tensors_map_onto_the_model(
    dist_ctx, quantization, expected_count
):
    """Every tensor of the released BF16 (1,149) and MXFP4 (1,275) checkpoints
    lands on one parameter of the full-size model, and no parameter is left
    over. Built on the meta device."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_torchtpu.models.ergo import model

    released = _released_checkpoint_tensors(quantization)
    config = ErgoConfig.from_json_file(_HERE / "ergo_bf16_config.json")
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        torch.device("meta"),
    ):
        lm = _build(
            model.ErgoForCausalLM,
            torch.bfloat16,
            vllm_config=_vllm_config(config, quantization=quantization),
        )
        params = dict(lm.named_parameters())
        mapped = lm.hf_to_vllm_mapper.apply(
            (name, torch.empty(shape, dtype=dtypes[dtype]))
            for name, (dtype, shape) in released.items()
        )
        seen = set()
        for (source, (_, raw_shape)), (name, tensor) in zip(released.items(), mapped):
            if source.endswith(model._IN_OUT_SUFFIXES):
                tensor = tensor.t()
            assert name in params, f"{source} -> {name} is not a parameter"
            assert tensor.shape == params[name].shape, source
            assert tensor.dtype == params[name].dtype or source.endswith(
                # The router weight is stored BF16 and read in FP32.
                ".gate_kernel"
            ), source
            assert lm.is_stacked_expert_weight(source) == (
                len(raw_shape) >= 2 and raw_shape[0] == config.num_experts
            ), source
            seen.add(name)
    assert seen == set(params)
    assert len(seen) == len(released) == expected_count


def _moe_checkpoint(config, dtype, seed):
    """The ``feed_forward`` tensors of MoE layer 1, without the prefix."""
    prefix = "layers.1.feed_forward."
    ckpt = _checkpoint(config, dtype, seed)
    return {k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)}


@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@pytest.mark.parametrize("sliced", [False, True], ids=["full_stack", "local_rows"])
def test_ep_rank_loads_and_runs_only_its_experts(quantization, sliced):
    """A rank keeps its contiguous experts whether the loader hands it the whole
    stacked tensor or only its rows, and returns zero rows for the others."""
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts, reference_expert_rows

    ep = 4
    if quantization == "mxfp4":
        config = _tiny_config(hidden_size=32, moe_intermediate_size=32)
        ckpt, ref_ckpt = _mxfp4_checkpoint(config, torch.bfloat16, seed=85)
        prefix = "layers.1.feed_forward."
        tensors = {
            k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)
        }
        ref_tensors = {
            k.removeprefix(prefix): v
            for k, v in ref_ckpt.items()
            if k.startswith(prefix)
        }
        names = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")
    else:
        config = _tiny_config()
        tensors = ref_tensors = _moe_checkpoint(config, torch.bfloat16, seed=41)
        names = ("up_proj", "down_proj")

    x = torch.randn(5, 32, generator=torch.Generator().manual_seed(42)).bfloat16()
    ids = torch.tensor([[0, 7], [3, 2], [5, 5], [6, 1], [4, 0]])
    expected = reference_expert_rows(
        x, ids, ref_tensors["up_proj"], ref_tensors["down_proj"], first_expert=0
    )
    count = config.num_experts // ep
    for rank in range(ep):
        experts = ErgoRoutedExperts(
            config,
            torch.bfloat16,
            ep_size=ep,
            ep_rank=rank,
            quantization=quantization,
        )
        start = rank * count
        assert experts.experts_start.item() == start
        assert experts.up_proj.shape == (count, 32, 16)
        if quantization == "mxfp4":
            assert experts.up_proj_scale is not None
            assert experts.up_proj_scale.shape == (count, 32, 1)
        stack = {n: tensors[n] for n in names}
        if sliced:
            stack = {k: v[start : start + count] for k, v in stack.items()}
        assert experts.load_weights(stack.items()) == set(names)
        owned = (ids >= start) & (ids < start + count)
        rows = experts(x, torch.ones(ids.shape), ids)
        torch.testing.assert_close(
            rows, expected.masked_fill(~owned[..., None], 0), rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="expected .* for this rank's experts"):
        experts.load_weights([("up_proj", tensors["up_proj"][:3])])
    with pytest.raises(ValueError, match="Unexpected Ergo expert tensor"):
        experts.load_weights([("unexpected_scale", torch.empty(1))])


def _rank_moe(moe_module, monkeypatch, config, tensors, *, tp, dp, tp_rank, dp_rank):
    """ErgoMoE of one rank of a TP x DP mesh with EP over all of it, loaded
    from the released layout. Collectives are left to the caller."""
    from vllm.distributed import parallel_state

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    dp_group = SimpleNamespace(world_size=dp, rank_in_group=dp_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    moe = _build(
        moe_module.ErgoMoE,
        torch.bfloat16,
        config,
        torch.bfloat16,
        "layers.1.feed_forward",
        use_ep=tp * dp > 1,
    )
    holder = nn.Module()
    holder.layer = nn.Module()
    holder.layer.feed_forward = moe
    _load_moe(holder, tensors)
    return moe, tp_group, dp_group


def _load_moe(holder, tensors):
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_torchtpu.models.ergo.model import _IN_OUT_SUFFIXES, ErgoForCausalLM

    named = (
        (f"layer.feed_forward.{k}", v.t() if f".{k}".endswith(_IN_OUT_SUFFIXES) else v)
        for k, v in tensors.items()
    )
    loaded = AutoWeightsLoader(holder).load_weights(
        named, mapper=ErgoForCausalLM.hf_to_vllm_mapper
    )
    assert loaded == {name for name, _ in holder.named_parameters()}
    _lay_out(holder)


@pytest.mark.parametrize(("tp", "dp"), [(2, 4), (4, 2), (8, 1), (1, 8)])
@torch.inference_mode()
def test_tp_dp_ep_ranks_sum_to_the_single_rank_moe(dist_ctx, monkeypatch, tp, dp):
    """TP-sharded shared expert x DP attention x EP over all TP * DP ranks.

    Each rank runs with the collectives replaced by what the other ranks
    contribute: DP gathers return every engine's tokens, the DP reduce-scatter
    and the TP all-reduces return the sum of all ranks' partials. The partials
    every rank hands to its collectives must add up to the single-rank result.
    """
    from vllm_torchtpu.models.ergo import moe as moe_module

    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=51)
    rng = torch.Generator().manual_seed(52)
    tokens, hidden = 6, config.hidden_size
    inputs = torch.randn(dp, tokens, hidden, generator=rng).bfloat16()
    # The runner pads engines to equal shapes; one engine is idle.
    inputs[-1] = 0

    single, _, _ = _rank_moe(
        moe_module, monkeypatch, config, tensors, tp=1, dp=1, tp_rank=0, dp_rank=0
    )
    flat = inputs.flatten(0, 1)
    weights, ids = single.route(flat)
    routes = single.expert_output_norm(single.experts(flat, weights, ids), ids)
    expected_routed = (routes.float() * weights[..., None]).sum(1)
    expected_shared_sum = single.shared_expert(flat).float()
    expected = single(flat).reshape(dp, tokens, hidden)

    routed_partials = torch.zeros(dp * tokens, hidden)
    shared_partials = torch.zeros(dp, tokens, hidden)
    outputs = {}
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            moe, tp_group, dp_group = _rank_moe(
                moe_module,
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=dp,
                tp_rank=tp_rank,
                dp_rank=dp_rank,
            )
            assert (moe.dp_group is not None) == (dp > 1)
            assert moe.shared_expert.up.weight.shape == (hidden, 24 // tp)
            assert moe.expert_output_norm.scale.shape == (
                config.num_experts // (tp * dp),
                hidden,
            )
            gathered = iter((flat, weights, ids))
            calls = []

            def gather(value, dim, gathered=gathered, dp_rank=dp_rank, calls=calls):
                full = next(gathered)
                local = full.reshape(dp, tokens, -1)[dp_rank]
                torch.testing.assert_close(value, local, rtol=0, atol=0)
                calls.append("gather")
                return full

            def scatter(value, dim, dp_rank=dp_rank, calls=calls):
                assert value.dtype == torch.float32 and dim == 0
                routed_partials.add_(value)
                calls.append("scatter")
                return expected_routed.reshape(dp, tokens, hidden)[dp_rank]

            def reduce(value, dp_rank=dp_rank, calls=calls):
                # The shared expert's TP reduction, then the routed experts'.
                if value.dtype == torch.bfloat16:
                    shared_partials[dp_rank] += value.float()
                    calls.append("reduce_shared")
                    return expected_shared_sum.reshape(dp, tokens, hidden)[
                        dp_rank
                    ].bfloat16()
                if dp == 1:
                    routed_partials.add_(value)
                calls.append("reduce_routed")
                return expected_routed.reshape(dp, tokens, hidden)[dp_rank]

            dp_group.all_gather, dp_group.reduce_scatter = gather, scatter
            tp_group.all_reduce = reduce
            monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", reduce)

            outputs[dp_rank, tp_rank] = moe(inputs[dp_rank])

            assert calls == (
                ["reduce_shared"] * (tp > 1)
                + ["gather"] * 3 * (dp > 1)
                + ["scatter"] * (dp > 1)
                + ["reduce_routed"] * (tp > 1)
            )
    # FP32 partial sums in another order than the single rank's.
    torch.testing.assert_close(routed_partials, expected_routed, rtol=1e-5, atol=1e-5)
    if tp > 1:
        # BF16 partial products, accumulated here in FP32.
        torch.testing.assert_close(
            shared_partials.flatten(0, 1), expected_shared_sum, rtol=0, atol=0.05
        )
    for (dp_rank, _), output in outputs.items():
        torch.testing.assert_close(output, expected[dp_rank], rtol=0, atol=0)
    assert outputs[dp - 1, 0].count_nonzero() == 0 or dp == 1


def test_router_bias_selects_but_does_not_weigh():
    from vllm_torchtpu.models.ergo.moe import ErgoMoE

    gate = nn.Module()
    gate.register_buffer("e_score_correction_bias", torch.tensor([-1.0, 1.0, 0.0, 0.0]))
    gate.routed_scaling_factor = 1.7
    gate.use_grouped_topk = False
    # [in, out], as the TPU dense loader stores it; row 0 holds the logits.
    gate.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
    gate.weight.data[0] = torch.tensor([2.0, -2.0, 1.0, 0.0])
    x = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)

    weights, ids = ErgoMoE.route(SimpleNamespace(gate=gate, top_k=2), x)

    assert ids.tolist() == [[1, 2]] and weights.dtype == torch.float32
    scores = [1 / (1 + math.exp(2)), 1 / (1 + math.exp(-1))]
    expected = torch.tensor([[v / sum(scores) * 1.7 for v in scores]])
    torch.testing.assert_close(weights, expected.bfloat16().float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        (
            {"parallel": {"pipeline_parallel_size": 2}},
            NotImplementedError,
            "PP, context parallelism",
        ),
        (
            {"parallel": {"prefill_context_parallel_size": 2}},
            NotImplementedError,
            "context parallelism",
        ),
        (
            {"parallel": {"decode_context_parallel_size": 2}},
            NotImplementedError,
            "context parallelism",
        ),
        ({"parallel": {"enable_eplb": True}}, NotImplementedError, "EPLB"),
        (
            {"parallel": {"data_parallel_size": 2}},
            NotImplementedError,
            "--enable-expert-parallel",
        ),
        (
            {
                "parallel": {
                    "enable_expert_parallel": True,
                    "expert_placement_strategy": "round_robin",
                }
            },
            NotImplementedError,
            "linear expert placement",
        ),
        (
            {"parallel": {"enable_expert_parallel": True, "data_parallel_size": 3}},
            ValueError,
            "divisible by TP \\* DP",
        ),
        ({"config": {"tie_word_embeddings": True}}, NotImplementedError, "untied"),
        (
            {"config": {"moe_routing_method": "softmax_topk"}},
            NotImplementedError,
            "sigmoid_topk",
        ),
        ({"config": {"moe_latent_size": 8}}, NotImplementedError, "latent MoE"),
        (
            {"model": {"quantization": "fp8"}},
            NotImplementedError,
            "BF16 and MXFP4 checkpoints only",
        ),
    ],
    ids=[
        "pipeline",
        "prefill_context",
        "decode_context",
        "eplb",
        "dp_without_ep",
        "placement",
        "experts_not_divisible",
        "tied",
        "routing",
        "latent",
        "quantized",
    ],
)
def test_causal_lm_rejects_unsupported_setups(ergo, overrides, error, message):
    config = _tiny_config(**overrides.get("config", {}))
    vllm_config = _vllm_config(
        config, parallel=overrides.get("parallel"), **overrides.get("model", {})
    )
    with pytest.raises(error, match=message):
        ergo.ErgoForCausalLM(vllm_config=vllm_config)


@pytest.mark.tpu_test
@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@pytest.mark.parametrize("use_ep", [False, True], ids=["single_rank", "ep"])
@torch.inference_mode()
def test_tpu_expert_rows_match_reference(quantization, use_ep):
    """Serving path (fused_moe_func rows -> gmm_v2 with relu2_no_mul) against
    the plain-torch expert rows, at the released per-expert widths."""
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts, reference_expert_rows

    config = _tiny_config(
        hidden_size=8192,
        moe_intermediate_size=4096,
        num_experts=8,
        num_experts_per_tok=4,
    )
    ep_size, ep_rank = (2, 1) if use_ep else (1, 0)
    experts = ErgoRoutedExperts(
        config,
        torch.bfloat16,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quantization=quantization,
    )
    rng = torch.Generator().manual_seed(61)
    if quantization == "mxfp4":
        # Match the BF16 branch's O(1) variance (1/90, 1/64) after FP4 magnitude.
        up_u8, up_s = _mxfp4_random_tensor(
            8, 4096, 8192, rng, scale_low=115, scale_high=119
        )
        down_u8, down_s = _mxfp4_random_tensor(
            8, 8192, 4096, rng, scale_low=116, scale_high=120
        )
        stack = {
            "up_proj": up_u8,
            "up_proj_scale": up_s,
            "down_proj": down_u8,
            "down_proj_scale": down_s,
        }
        assert experts.load_weights(stack.items()) == set(stack)
        ref_up = dequantize_mxfp4_packed(
            experts.up_proj, experts.up_proj_scale, axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
        ref_down = dequantize_mxfp4_packed(
            experts.down_proj,
            experts.down_proj_scale,
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2)
    else:
        stack = {
            "up_proj": (torch.randn(8, 8192, 4096, generator=rng) / 90).bfloat16(),
            "down_proj": (torch.randn(8, 4096, 8192, generator=rng) / 64).bfloat16(),
        }
        assert experts.load_weights(stack.items()) == {"up_proj", "down_proj"}
        ref_up, ref_down = experts.up_proj, experts.down_proj

    x = torch.randn(37, 8192, generator=rng).bfloat16()
    x[-1] = 0
    ids = torch.rand(37, 8, generator=rng).argsort(-1)[:, :4].int()
    weights = torch.rand(37, 4, generator=rng) + 0.1
    expected = reference_expert_rows(x, ids, ref_up, ref_down, experts.first_expert)

    experts.to("tpu")
    experts.process_weights_after_loading()
    actual = experts(x.to("tpu"), weights.to("tpu"), ids.to("tpu")).cpu()

    # Only FP32 summation order changes BF16 rows.
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=2**-5)
    assert actual[-1].count_nonzero() == 0


def _mxfp4_random_tensor(
    experts: int,
    out_dim: int,
    in_dim: int,
    rng: torch.Generator,
    scale_low: int = 118,
    scale_high: int = 124,
):
    """Random MXFP4 packed uint8 [E, out, in/2] + E8M0 uint8 [E, out, in/32]."""
    assert in_dim % 32 == 0
    packed = torch.randint(
        0, 256, (experts, out_dim, in_dim // 2), generator=rng, dtype=torch.uint8
    )
    scale = torch.randint(
        scale_low,
        scale_high,
        (experts, out_dim, in_dim // 32),
        generator=rng,
        dtype=torch.uint8,
    )
    return packed, scale


def _mxfp4_checkpoint(config: ErgoConfig, dtype: torch.dtype, seed: int):
    """MXFP4 checkpoint + its dequantized BF16 reference copy."""
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed

    rng = torch.Generator().manual_seed(seed)
    ckpt = _checkpoint(config, dtype, seed)
    ref_ckpt = dict(ckpt)
    for layer_idx in range(config.num_hidden_layers):
        if not config.is_moe_layer(layer_idx):
            continue
        ff = f"layers.{layer_idx}.feed_forward"
        experts, inter, hidden = (
            config.num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
        )
        up_u8, up_s = _mxfp4_random_tensor(experts, inter, hidden, rng)
        down_u8, down_s = _mxfp4_random_tensor(experts, hidden, inter, rng)
        ckpt.pop(f"{ff}.up_proj")
        ckpt.pop(f"{ff}.down_proj")
        ckpt[f"{ff}.up_proj"] = up_u8
        ckpt[f"{ff}.up_proj_scale"] = up_s
        ckpt[f"{ff}.down_proj"] = down_u8
        ckpt[f"{ff}.down_proj_scale"] = down_s
        ref_ckpt[f"{ff}.up_proj"] = dequantize_mxfp4_packed(
            up_u8, up_s, axis=-1, out_dtype=dtype
        ).transpose(1, 2)
        ref_ckpt[f"{ff}.down_proj"] = dequantize_mxfp4_packed(
            down_u8, down_s, axis=-1, out_dtype=dtype
        ).transpose(1, 2)
    return ckpt, ref_ckpt


def test_mxfp4_unpack_and_e8m0_scale_match_dequant():
    """K-major FP4 unpack + E8M0->FP32 kernel scales match CPU reference dequant."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.layers.adapter.fused_moe import mxfp4_e8m0_to_kernel_scale
    from vllm_torchtpu.layers.core.fused_moe_gmm import unpack_fp4_to_e2m1
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed

    rng = torch.Generator().manual_seed(83)
    packed_u8, scale_u8 = _mxfp4_random_tensor(4, 32, 64, rng)
    # Include byte 0 (subnormal 2**-127) in scale edge cases.
    scale_u8[0, 0, 0] = 0

    expected = dequantize_mxfp4_packed(
        packed_u8, scale_u8, axis=-1, out_dtype=torch.float32
    ).transpose(1, 2)
    with jax.default_device(jax.devices("cpu")[0]):
        kmajor_fp4 = jax.device_get(unpack_fp4_to_e2m1(jnp.asarray(packed_u8.numpy())))
    scale_4d = mxfp4_e8m0_to_kernel_scale(scale_u8)
    assert scale_4d.shape == (4, 64 // 32, 1, 32)
    actual = (
        torch.from_numpy(kmajor_fp4.astype("float32")).reshape(4, 2, 32, 32) * scale_4d
    ).reshape(4, 64, 32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mxfp4_process_weights_after_loading_cpu_and_dummy(monkeypatch):
    """process_weights_after_loading is a no-op on non-TPU / BF16 and neutralizes
    uninitialized 0xff E8M0 scales under --load-format dummy."""
    from vllm_torchtpu.models.ergo import moe as moe_module

    config = _tiny_config(hidden_size=32, moe_intermediate_size=32)
    bf16_experts = moe_module.ErgoRoutedExperts(
        config, torch.bfloat16, ep_size=1, ep_rank=0
    )
    orig_bf16 = bf16_experts.up_proj
    bf16_experts.process_weights_after_loading()
    assert bf16_experts.up_proj is orig_bf16

    mxfp4_experts = moe_module.ErgoRoutedExperts(
        config, torch.bfloat16, ep_size=1, ep_rank=0, quantization="mxfp4"
    )
    assert mxfp4_experts.up_proj_scale is not None
    assert mxfp4_experts.down_proj_scale is not None
    # Seed scales with 0xff (NaN/Inf in E8M0) to simulate uninitialized empty().
    mxfp4_experts.up_proj_scale.data.fill_(0xFF)
    mxfp4_experts.down_proj_scale.data.fill_(0xFF)

    # Without dummy load format on CPU, weights stay untouched uint8.
    mxfp4_experts.process_weights_after_loading()
    assert mxfp4_experts.up_proj.dtype == torch.uint8
    assert int(mxfp4_experts.up_proj_scale.data.max()) == 0xFF

    # With --load-format dummy, 0xff scales are replaced with finite E8M0 codes.
    dummy_cfg = SimpleNamespace(load_config=SimpleNamespace(load_format="dummy"))
    monkeypatch.setattr(
        moe_module, "get_current_vllm_config_or_none", lambda: dummy_cfg
    )
    mxfp4_experts.process_weights_after_loading()
    assert mxfp4_experts.up_proj.dtype == torch.uint8
    assert int(mxfp4_experts.up_proj_scale.data.max()) < 0xFF
    assert int(mxfp4_experts.down_proj_scale.data.max()) < 0xFF
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [2, 3]])
    out = mxfp4_experts(x, torch.ones(2, 2), ids)
    assert torch.isfinite(out).all()


def test_safetensors_ep_slicing_covers_mxfp4_weights_and_scales(tmp_path, monkeypatch):
    """Safetensors EP slicing trims up/down_proj, their _scale tensors, and
    per-expert output norm scales alike, leaving non-stacked tensors whole."""
    from safetensors.torch import save_file

    from vllm_torchtpu import model_loader_patches
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    rng = torch.Generator().manual_seed(87)
    up_u8, up_s = _mxfp4_random_tensor(8, 32, 64, rng)
    down_u8, down_s = _mxfp4_random_tensor(8, 64, 32, rng)
    tensors = {
        "layers.1.feed_forward.up_proj": up_u8,
        "layers.1.feed_forward.up_proj_scale": up_s,
        "layers.1.feed_forward.down_proj": down_u8,
        "layers.1.feed_forward.down_proj_scale": down_s,
        "layers.1.feed_forward.expert_output_norm.scale": torch.arange(
            8 * 64, dtype=torch.float32
        ).reshape(8, 64),
        "layers.1.feed_forward.router_bias": torch.arange(8, dtype=torch.float32),
    }
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    save_file(tensors, shard)
    monkeypatch.setattr(
        model_loader_patches,
        "_stacked_expert_predicate",
        ErgoForCausalLM.is_stacked_expert_weight,
    )
    loaded = dict(
        model_loader_patches._iter_local_expert_rows([shard], local_expert_ids={2, 3})
    )
    for k in (
        "up_proj",
        "up_proj_scale",
        "down_proj",
        "down_proj_scale",
        "expert_output_norm.scale",
    ):
        full_k = f"layers.1.feed_forward.{k}"
        assert torch.equal(loaded[full_k], tensors[full_k][2:4])
    assert torch.equal(
        loaded["layers.1.feed_forward.router_bias"],
        tensors["layers.1.feed_forward.router_bias"],
    )
