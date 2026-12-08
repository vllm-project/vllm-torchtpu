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
"""MiniMax M3 registration, config checks and checkpoint loading on CPU."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationMode,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.model_loader.utils import configure_quant_config

try:
    from vllm.transformers_utils.configs.minimax_m3 import MiniMaxM3TextConfig
except ImportError:  # vLLM >= 0.34 takes the text config from transformers.
    from transformers import MiniMaxM3VLTextConfig as MiniMaxM3TextConfig
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

import vllm_torchtpu.models.minimax_m3.experimental.attention as attention_mod
from vllm_torchtpu.models.minimax_m3.experimental.hooks import TPUMiniMaxM3Config
from vllm_torchtpu.models.minimax_m3.experimental.model import (
    MiniMaxM3SparseForCausalLM,
)
from vllm_torchtpu.models.minimax_m3.experimental.nvfp4 import VllmNvfp4MoEMethod
from vllm_torchtpu.models.minimax_m3.experimental.quant import (
    MiniMaxM3Mxfp8LinearMethod,
    MiniMaxM3Nvfp4MoEMethod,
    MiniMaxM3QuantConfig,
    dequantize_mxfp8,
)
from vllm_torchtpu.runner import kv_cache_manager

HIDDEN = 64
HEAD_DIM = 128
NUM_HEADS = 4
NUM_KV_HEADS = 4
INTER = 64
EXPERTS = 4
LAYERS = 2  # layer 0 dense MLP, layer 1 MoE
_LM = "language_model.model"


def _text_config() -> MiniMaxM3TextConfig:
    return MiniMaxM3TextConfig(
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        dense_intermediate_size=INTER,
        shared_intermediate_size=INTER,
        num_hidden_layers=LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=96,
        max_position_embeddings=1024,
        rotary_dim=64,
        partial_rotary_factor=0.5,
        rope_theta=10000000,
        hidden_act="swigluoai",
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        num_local_experts=EXPERTS,
        num_experts_per_tok=2,
        n_shared_experts=1,
        scoring_func="sigmoid",
        use_routing_bias=True,
        routed_scaling_factor=2.0,
        moe_layer_freq=[0, 1],
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_index_dim": HEAD_DIM,
            "sparse_num_index_heads": NUM_KV_HEADS,
            "sparse_topk_blocks": 16,
            "sparse_block_size": 128,
            "sparse_score_type": "max",
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_attention_freq": [1] * LAYERS,
            "sparse_disable_index_value": [1] * LAYERS,
        },
    )


def _quant_dict() -> dict:
    return {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "group_size": 16,
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "ignored_layers": [
            f"{_LM}.layers.1.block_sparse_moe.gate",
            "language_model.lm_head",
            f"{_LM}.embed_tokens",
            "vision_tower",
        ],
    }


def _hook_config(**overrides) -> SimpleNamespace:
    text_config = _text_config()
    values = dict(
        tensor_parallel_size=4,
        cache_dtype="auto",
        block_size=16,
        user_specified_block_size=False,
        speculative_config=None,
        indexer_kv_dtype="auto",
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        cp_kv_cache_interleave_size=1,
        disable_hybrid_kv_cache_manager=None,
    )
    values.update(overrides)
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_config),
        cache_config=SimpleNamespace(
            block_size=values["block_size"],
            user_specified_block_size=values["user_specified_block_size"],
            cache_dtype=values["cache_dtype"],
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=values["tensor_parallel_size"],
            pipeline_parallel_size=1,
            prefill_context_parallel_size=values["prefill_context_parallel_size"],
            decode_context_parallel_size=values["decode_context_parallel_size"],
            cp_kv_cache_interleave_size=values["cp_kv_cache_interleave_size"],
        ),
        speculative_config=values["speculative_config"],
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=values["disable_hybrid_kv_cache_manager"]
        ),
        attention_config=AttentionConfig(
            indexer_kv_dtype=values["indexer_kv_dtype"],
        ),
    )


@pytest.mark.parametrize(
    "cache_dtype,indexer_kv_dtype",
    [
        ("auto", "auto"),
        ("fp8", "auto"),
        ("fp8", "fp8"),
        ("bfloat16", "bf16"),
        ("int4_per_token_head", "auto"),
    ],
)
def test_config_pins_block_size_to_sparse_block(cache_dtype, indexer_kv_dtype) -> None:
    config = _hook_config(cache_dtype=cache_dtype, indexer_kv_dtype=indexer_kv_dtype)
    TPUMiniMaxM3Config.verify_and_update_config(config)
    assert config.cache_config.block_size == 128
    assert config.cache_config.user_specified_block_size


@pytest.mark.parametrize(
    "overrides,error",
    [
        (dict(tensor_parallel_size=2), NotImplementedError),
        (dict(cache_dtype="fp8_e5m2"), NotImplementedError),
        # 4-bit MSA caches store 4-bit index keys: indexer_kv_dtype stays unset.
        (
            dict(cache_dtype="int4_per_token_head", indexer_kv_dtype="fp8"),
            NotImplementedError,
        ),
        (dict(cache_dtype="fp8", indexer_kv_dtype="bf16"), NotImplementedError),
        (
            dict(speculative_config=SimpleNamespace(method="eagle3")),
            NotImplementedError,
        ),
        (dict(block_size=64, user_specified_block_size=True), ValueError),
        (dict(indexer_kv_dtype="fp8"), NotImplementedError),
        (dict(prefill_context_parallel_size=2), NotImplementedError),
        # DCP needs whole sparse blocks per rank, splits KV-head replicas only,
        # and runs the DSpark draft only in the unified KV cache group.
        (
            dict(
                tensor_parallel_size=8,
                decode_context_parallel_size=2,
                cp_kv_cache_interleave_size=64,
            ),
            ValueError,
        ),
        # DCP must divide TP (wider groups up to TP span several KV heads).
        (dict(tensor_parallel_size=8, decode_context_parallel_size=3), ValueError),
        (
            dict(
                tensor_parallel_size=8,
                decode_context_parallel_size=2,
                speculative_config=SimpleNamespace(method="dspark"),
                disable_hybrid_kv_cache_manager=False,
            ),
            NotImplementedError,
        ),
    ],
)
def test_config_rejects_unsupported(overrides, error) -> None:
    with pytest.raises(error):
        TPUMiniMaxM3Config.verify_and_update_config(_hook_config(**overrides))


def test_config_int4_msa_cache_dtype() -> None:
    """--kv-cache-dtype int4_per_token_head stores both MSA caches (and so the
    index keys) in 4 bits; indexer_kv_dtype must stay unset."""
    config = _hook_config(cache_dtype="int4_per_token_head")
    TPUMiniMaxM3Config.verify_and_update_config(config)
    for indexer_kv_dtype in ("fp8", "bf16"):
        config = _hook_config(
            cache_dtype="int4_per_token_head", indexer_kv_dtype=indexer_kv_dtype
        )
        with pytest.raises(NotImplementedError, match="leave indexer_kv_dtype unset"):
            TPUMiniMaxM3Config.verify_and_update_config(config)


@pytest.mark.parametrize(
    "name,want",
    [
        ("auto", torch.bfloat16),
        ("bfloat16", torch.bfloat16),
        ("fp8", torch.float8_e4m3fn),
        ("fp8_e4m3", torch.float8_e4m3fn),
        # 4-bit caches (`kernels.msa_fp4`) are stored as uint8.
        ("int4_per_token_head", torch.uint8),
    ],
)
def test_msa_cache_dtype(name, want) -> None:
    assert attention_mod.cache_dtype(SimpleNamespace(cache_dtype=name)) == want


def test_msa_cache_dtype_rejects_other_names() -> None:
    for name in ("fp8_e5m2", "int8"):
        with pytest.raises(NotImplementedError):
            attention_mod.cache_dtype(SimpleNamespace(cache_dtype=name))


@pytest.mark.parametrize("dcp", [2, 4, 8])
@pytest.mark.parametrize("interleave", [1, 128])
def test_config_dcp_keeps_whole_blocks_per_rank(interleave, dcp) -> None:
    config = _hook_config(
        tensor_parallel_size=8,
        decode_context_parallel_size=dcp,
        cp_kv_cache_interleave_size=interleave,
    )
    TPUMiniMaxM3Config.verify_and_update_config(config)
    assert config.parallel_config.cp_kv_cache_interleave_size == 128


def test_config_dcp_accepts_dspark(monkeypatch) -> None:
    import vllm_torchtpu.models.minimax_m3.experimental.dspark as dspark_mod

    seen = []
    monkeypatch.setattr(dspark_mod, "configure_dspark_draft", seen.append)
    speculative_config = SimpleNamespace(method="dspark")
    config = _hook_config(
        tensor_parallel_size=8,
        decode_context_parallel_size=2,
        speculative_config=speculative_config,
        disable_hybrid_kv_cache_manager=True,
    )
    TPUMiniMaxM3Config.verify_and_update_config(config)
    assert seen == [speculative_config]
    assert config.parallel_config.cp_kv_cache_interleave_size == 128


@pytest.mark.parametrize("dcp", [1, 2, 4])
def test_msa_cache_spec_under_dcp(dcp, monkeypatch) -> None:
    """A rank's page bytes do not change with DCP, but the spec is
    DCP-sharded: the scheduler's block (and so each page's tokens) grows
    dcp-fold, and a request needs 1 / dcp of the pages per rank."""
    from vllm.platforms import current_platform
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")

    vllm_config = VllmConfig()
    vllm_config.cache_config = CacheConfig(block_size=128)
    vllm_config.parallel_config.decode_context_parallel_size = dcp
    with set_current_vllm_config(vllm_config):
        caches = [
            attention_mod.MiniMaxM3Cache(256, torch.bfloat16, prefix=f"l.kv{dcp}"),
            attention_mod.MiniMaxM3Cache(128, torch.bfloat16, prefix=f"l.idx{dcp}"),
        ]
    for cache, width in zip(caches, (256, 128), strict=True):
        spec = cache.get_kv_cache_spec(vllm_config)
        assert spec.dcp_sharded
        assert spec.block_size == 128
        assert spec.page_size_bytes == 128 * width * 2
        assert spec.max_num_blocks_per_req(vllm_config, 128 * 1024) == 1024 // dcp
        manager = FullAttentionManager(
            spec,
            block_pool=SimpleNamespace(null_block=None),
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=128 * dcp,
            dcp_world_size=dcp,
        )
        assert manager.block_size == 128 * dcp


def _mxfp8(rows: int, cols: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    weight = torch.randn(rows, cols, generator=gen).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 130, (rows, cols // 32), generator=gen)
    return {"weight": weight, "weight_scale_inv": scale.to(torch.uint8)}


def _nvfp4(rows: int, cols: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "weight_packed": torch.randint(0, 256, (rows, cols // 2), generator=gen).to(
            torch.uint8
        ),
        "weight_scale": torch.rand(rows, cols // 16, generator=gen).to(
            torch.float8_e4m3fn
        ),
        "weight_global_scale": torch.tensor(4.0 + torch.rand(1, generator=gen).item()),
        "input_global_scale": torch.tensor(1.0),
    }


def _checkpoint() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    ckpt: dict[str, torch.Tensor] = {
        "language_model.lm_head.weight": torch.randn(96, HIDDEN),
        f"{_LM}.embed_tokens.weight": torch.randn(96, HIDDEN),
        f"{_LM}.norm.weight": torch.randn(HIDDEN),
        "vision_tower.blocks.0.attn.qkv.weight": torch.randn(4, 4),
        "multi_modal_projector.linear_1.weight": torch.randn(4, 4),
    }
    attn_shapes = {
        "q_proj": NUM_HEADS * HEAD_DIM,
        "k_proj": NUM_KV_HEADS * HEAD_DIM,
        "v_proj": NUM_KV_HEADS * HEAD_DIM,
        "index_q_proj": NUM_KV_HEADS * HEAD_DIM,
        "index_k_proj": HEAD_DIM,
    }
    for layer in range(LAYERS):
        p = f"{_LM}.layers.{layer}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            ckpt[f"{p}.{norm}.weight"] = torch.randn(HIDDEN)
        for norm in ("q_norm", "k_norm", "index_q_norm", "index_k_norm"):
            ckpt[f"{p}.self_attn.{norm}.weight"] = torch.randn(HEAD_DIM)
        for proj, rows in attn_shapes.items():
            for k, t in _mxfp8(rows, HIDDEN, gen).items():
                ckpt[f"{p}.self_attn.{proj}.{k}"] = t
        for k, t in _mxfp8(HIDDEN, NUM_HEADS * HEAD_DIM, gen).items():
            ckpt[f"{p}.self_attn.o_proj.{k}"] = t
        mlp = f"{p}.mlp" if layer == 0 else f"{p}.block_sparse_moe.shared_experts"
        for proj in ("gate_proj", "up_proj"):
            for k, t in _mxfp8(INTER, HIDDEN, gen).items():
                ckpt[f"{mlp}.{proj}.{k}"] = t
        for k, t in _mxfp8(HIDDEN, INTER, gen).items():
            ckpt[f"{mlp}.down_proj.{k}"] = t
    moe = f"{_LM}.layers.1.block_sparse_moe"
    ckpt[f"{moe}.gate.weight"] = torch.randn(EXPERTS, HIDDEN)
    ckpt[f"{moe}.e_score_correction_bias"] = torch.randn(EXPERTS)
    for e in range(EXPERTS):
        for w, (rows, cols) in {
            "w1": (INTER, HIDDEN),
            "w3": (INTER, HIDDEN),
            "w2": (HIDDEN, INTER),
        }.items():
            for k, t in _nvfp4(rows, cols, gen).items():
                ckpt[f"{moe}.experts.{e}.{w}.{k}"] = t
    return ckpt


class _ModelConfigStub(SimpleNamespace):
    """Model config for layer construction; unset optional features are off."""

    def __getattr__(self, name: str) -> None:
        if name.startswith("__"):
            raise AttributeError(name)
        return None


@pytest.fixture
def tiny_model(request, monkeypatch):
    from vllm.platforms import current_platform

    # CPU CI has no TPU device registered with PyTorch: keep the Gloo group
    # and parameter allocations on CPU.
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    # The MSA op is a Pallas op; it needs the worker's TPU runtime.
    monkeypatch.setattr(attention_mod, "get_msa_op", lambda *args, **kwargs: None)
    text_config = _text_config()
    quant_config = MiniMaxM3QuantConfig.from_config(_quant_dict())
    configure_quant_config(quant_config, MiniMaxM3SparseForCausalLM)
    vllm_config = VllmConfig()
    vllm_config.model_config = _ModelConfigStub(
        hf_config=text_config,
        hf_text_config=text_config,
        dtype=torch.bfloat16,
        head_dtype=None,
        max_model_len=1024,
    )
    vllm_config.cache_config = CacheConfig(block_size=128)
    vllm_config.scheduler_config = SchedulerConfig(
        max_model_len=1024,
        is_encoder_decoder=False,
        max_num_seqs=1,
        max_num_batched_tokens=128,
    )
    vllm_config.quant_config = quant_config
    monkeypatch.setattr(MiniMaxM3QuantConfig, "vllm_config", vllm_config)
    vllm_config.compilation_config.mode = CompilationMode.NONE
    resolve_kv_cache_layout(vllm_config, [["LBNHC", "LBHNC"]])
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vllm_config):
            model = MiniMaxM3SparseForCausalLM(vllm_config=vllm_config, prefix="")
    finally:
        torch.set_default_dtype(torch.float32)
    return model, vllm_config


def test_checkpoint_loads_and_mxfp8_dequantizes(tiny_model, monkeypatch) -> None:
    model, vllm_config = tiny_model
    ckpt = _checkpoint()
    attn = model.model.layers[0].self_attn
    assert isinstance(attn.qkv_proj.quant_method, MiniMaxM3Mxfp8LinearMethod)
    moe = model.model.layers[1].block_sparse_moe
    assert isinstance(moe.gate.quant_method, UnquantizedLinearMethod)
    experts = moe.experts.routed_experts
    assert isinstance(experts.quant_method, MiniMaxM3Nvfp4MoEMethod)

    # Both MSA caches are model-owned rows: [K | V] and index keys.
    specs = {
        name: cache.get_kv_cache_spec(vllm_config)
        for name, cache in (("kv", attn.kv_cache), ("index", attn.index_cache))
    }
    assert (specs["kv"].head_size, specs["index"].head_size) == (2 * HEAD_DIM, HEAD_DIM)
    assert {spec.dtype for spec in specs.values()} == {torch.bfloat16}
    static_forward_context = vllm_config.compilation_config.static_forward_context
    assert static_forward_context["model.layers.0.self_attn.attn"] is attn.kv_cache

    loaded = model.load_weights(ckpt.items())
    params = {name for name, _ in model.named_parameters()}
    assert loaded == params

    # Experts: compressed-tensors names land in the ModelOpt parameters, and
    # the global scale is inverted before the shared NVFP4 preparation.
    e1 = f"{_LM}.layers.1.block_sparse_moe.experts.1"
    torch.testing.assert_close(
        experts.w13_weight[1],
        torch.cat([ckpt[f"{e1}.w1.weight_packed"], ckpt[f"{e1}.w3.weight_packed"]]),
    )
    seen = {}
    monkeypatch.setattr(
        VllmNvfp4MoEMethod,
        "process_weights_after_loading",
        lambda self, layer: seen.update(scale_2=layer.w13_weight_scale_2.clone()),
    )
    experts.quant_method.process_weights_after_loading(experts)
    torch.testing.assert_close(
        seen["scale_2"][1],
        1.0
        / torch.stack(
            [ckpt[f"{e1}.w1.weight_global_scale"], ckpt[f"{e1}.w3.weight_global_scale"]]
        ),
    )

    # Served, bias-free MXFP8 linears stay e4m3 (TPU_MINIMAX_M3_FP8_LINEARS);
    # the bf16 path below is the one the others take.
    assert attn.qkv_proj.quant_method.keep_fp8
    monkeypatch.setattr(attn.qkv_proj.quant_method, "keep_fp8", False)
    # Linears: the fused qkv holds [q | k | v | index_q | index_k] dequantized.
    attn.qkv_proj.quant_method.process_weights_after_loading(attn.qkv_proj)
    p = f"{_LM}.layers.0.self_attn"
    expected = torch.cat(
        [
            dequantize_mxfp8(
                ckpt[f"{p}.{proj}.weight"], ckpt[f"{p}.{proj}.weight_scale_inv"]
            )
            for proj in ("q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj")
        ]
    )
    torch.testing.assert_close(attn.qkv_proj.weight, expected.T)
    assert not hasattr(attn.qkv_proj, "weight_scale")
    x = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
    out, _ = attn.qkv_proj(x)
    torch.testing.assert_close(out, x @ expected.T)


def test_vllm_gqa_dcp_cap_is_lifted_for_registered_models(monkeypatch) -> None:
    """vLLM caps GQA DCP at tp // num_kv_heads (2 for M3 at TP8). For a
    registered architecture the cap check sees the capped size, so DCP 8
    passes it; other checks and other models are unchanged."""
    from vllm.config.model import ModelConfig

    from vllm_torchtpu.distributed import dcp as dcp_mod

    seen = []
    monkeypatch.setattr(
        ModelConfig,
        "verify_with_parallel_config",
        lambda self, pc: seen.append(pc.decode_context_parallel_size),
    )
    monkeypatch.setattr(dcp_mod, "_KV_HEAD_SPANNING_DCP_ARCHITECTURES", set())
    dcp_mod._patch_vllm_gqa_dcp_limit()
    dcp_mod.register_kv_head_spanning_dcp_architectures("MiniMaxM3SparseForCausalLM")

    def model(arch, use_mla=False):
        return SimpleNamespace(
            architectures=[arch],
            use_mla=use_mla,
            get_total_num_kv_heads=lambda: NUM_KV_HEADS,
        )

    pc = SimpleNamespace(decode_context_parallel_size=8, tensor_parallel_size=8)
    ModelConfig.verify_with_parallel_config(model("MiniMaxM3SparseForCausalLM"), pc)
    ModelConfig.verify_with_parallel_config(model("OtherForCausalLM"), pc)
    ModelConfig.verify_with_parallel_config(
        model("MiniMaxM3SparseForCausalLM", use_mla=True), pc
    )
    assert seen == [2, 8, 8]
    assert pc.decode_context_parallel_size == 8  # the caller's config is untouched


def _served_vllm_config(dcp: int) -> SimpleNamespace:
    """The served MiniMax M3 geometry: TP8, 4 KV heads, DCP `dcp`."""
    from vllm.config import ParallelConfig

    from vllm_torchtpu.models.minimax_m3 import ARCHITECTURES

    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[ARCHITECTURES[-1]],  # the released checkpoint's arch
            use_mla=False,
            get_total_num_kv_heads=lambda: NUM_KV_HEADS,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8, decode_context_parallel_size=dcp
        ),
    )


@pytest.fixture
def kv_head_spanning_registered(monkeypatch):
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3 import ARCHITECTURES

    monkeypatch.setattr(dcp_mod, "_KV_HEAD_SPANNING_DCP_ARCHITECTURES", set())
    dcp_mod.register_kv_head_spanning_dcp_architectures(*ARCHITECTURES)
    return dcp_mod


@pytest.mark.parametrize(("dcp", "spans"), [(2, False), (4, True)])
def test_served_dcp_spans_kv_heads_only_at_dcp4(
    kv_head_spanning_registered, dcp, spans
) -> None:
    config = _served_vllm_config(dcp)
    assert kv_head_spanning_registered.dcp_group_spans_kv_heads(config) is spans


def _initialize_stock_kernel(monkeypatch, dcp: int, kv_replicated: bool) -> dict:
    """Run `PallasAttentionBackendImpl.initialize_kernel` under the served
    geometry with the kernel builders stubbed; returns which one was built."""
    from vllm_torchtpu.layers.adapter import attention
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    built = {"dcp": 0, "plain": 0}

    def build_dcp(**kwargs):
        built["dcp"] += 1
        return None, None

    def build_plain(self, *args, **kwargs):
        built["plain"] += 1

    monkeypatch.setattr(
        attention,
        "_get_dcp_group",
        lambda: SimpleNamespace(world_size=dcp, rank_in_group=0),
    )
    monkeypatch.setattr(attention, "_build_dcp_kernels", build_dcp)
    monkeypatch.setattr(
        attention.PallasAttentionBackendImpl, "_build_rpa_kernel", build_plain
    )
    impl = object.__new__(attention.PallasAttentionBackendImpl)
    impl.kv_cache_quantized_dtype = None
    impl.kv_sharing_target_layer_name = None
    impl.kv_layout = None
    impl.sliding_window = None
    impl.scale = 1.0
    impl.logits_soft_cap = None
    impl.decode_query_size = 1
    impl._bm_kernel = False
    impl.use_causal_mask = True
    impl.kv_replicated_over_dcp = kv_replicated
    with set_vllm_model_wrapper_context(
        mesh=None, vllm_config=_served_vllm_config(dcp)
    ):
        impl.initialize_kernel(SimpleNamespace())
    return built


@pytest.mark.skipif(
    not hasattr(kv_cache_manager, "dcp_replicated_page_tokens"),
    reason="needs replicated DSpark DCP KV from #3130",
)
@pytest.mark.parametrize("dcp", [2, 4])
def test_served_dspark_draft_layers_pass_the_kv_head_span_check(
    kv_head_spanning_registered, monkeypatch, dcp
) -> None:
    """The DSpark drafter's stock attention layers run with
    kv_replicated_over_dcp (set by the DFlash/DSpark proposer under DCP, both
    for the whole-per-rank and the DCP-sharded draft KV), so the stock DCP
    kernels, and the check that rejects a DCP group spanning KV heads, are
    skipped at the served DCP 2 and DCP 4."""
    built = _initialize_stock_kernel(monkeypatch, dcp, kv_replicated=True)
    assert built == {"dcp": 0, "plain": 1}


def test_served_stock_dcp_layer_still_checked(
    kv_head_spanning_registered, monkeypatch
) -> None:
    # Without kv_replicated_over_dcp the stock DCP kernel builds at DCP 2 and
    # is rejected at DCP 4 (the group holds 2 KV heads per rank).
    assert _initialize_stock_kernel(monkeypatch, 2, kv_replicated=False) == {
        "dcp": 1,
        "plain": 0,
    }
    with pytest.raises(NotImplementedError, match="spans KV heads"):
        _initialize_stock_kernel(monkeypatch, 4, kv_replicated=False)


def test_served_target_has_no_stock_attention_layer(tiny_model) -> None:
    """The target's layers own their KV caches (MSA kernels); none is a stock
    attention layer, so the KV-head span check never runs on them."""
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

    model, _ = tiny_model
    stock = [
        name
        for name, module in model.named_modules()
        if isinstance(getattr(module, "impl", None), PallasAttentionBackendImpl)
    ]
    assert stock == []


@pytest.mark.parametrize("unit,expected", [(None, 128), (64, 64)])
def test_config_dcp_defaults_prefix_match_unit_to_the_sparse_block(
    unit, expected
) -> None:
    """Under DCP the manager block is 128 * dcp tokens; the hook makes prefix
    hits land on sparse blocks unless --prefix-match-unit is given."""
    config = _hook_config(tensor_parallel_size=8, decode_context_parallel_size=8)
    config.cache_config.enable_prefix_caching = True
    config.cache_config.prefix_match_unit = unit
    TPUMiniMaxM3Config.verify_and_update_config(config)
    assert config.cache_config.prefix_match_unit == expected
