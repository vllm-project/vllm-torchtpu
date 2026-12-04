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
"""CPU tests for the GLM-5.3-Flash ``dsa`` model wiring.

Config validation, checkpoint name mapping of the indexer tensors (target
layers and MTP layer 45), the no-dense-fallback rule of the sparse MLA layer,
MTP IndexShare (skip + compact) and the donation contracts of the dsa ops.
"""

import dataclasses
import types

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import attention as tpu_attention
from vllm_torchtpu.models.vllm.glm5_next import config as glm5_next_config
from vllm_torchtpu.models.vllm.glm5_next import model as glm5_next_model
from vllm_torchtpu.models.vllm.glm5_next.dsa_indexer import (
    INDEXER_CHECKPOINT_TENSORS,
)


@dataclasses.dataclass
class _FakeArchConfig:
    is_deepseek_mla: bool = False
    head_size: int = 256
    total_num_kv_heads: int = 64


# The released checkpoint: KDA layers with an MLA layer every fourth.
GLM53_LAYER_TYPES = [
    "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(45)
]


def _fake_vllm_config(*, cache_dtype="fp8", dcp=1, pcp=1, kv_transfer=None, pp=1):
    text_cfg = types.SimpleNamespace(
        kv_lora_rank=512,
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
        num_key_value_heads=64,
        num_attention_heads=64,
        linear_num_heads=64,
        mhc=True,
        index_topk=2048,
        index_kpool=4,
        index_kpool_always_select_tail=True,
        num_hidden_layers=45,
        layer_types=GLM53_LAYER_TYPES,
    )
    model_cfg = types.SimpleNamespace(
        hf_text_config=text_cfg,
        model_arch_config=_FakeArchConfig(),
        max_model_len=200_000,
        architecture="Glm5NextForConditionalGeneration",
    )
    return types.SimpleNamespace(
        model_config=model_cfg,
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=8,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            pipeline_parallel_size=pp,
        ),
        cache_config=types.SimpleNamespace(cache_dtype=cache_dtype),
        kv_transfer_config=kv_transfer,
    )


@pytest.fixture
def dsa(monkeypatch):
    from vllm.model_executor.models.config import Glm5NextModelConfig

    monkeypatch.setattr(
        Glm5NextModelConfig,
        "verify_and_update_model_config",
        staticmethod(lambda m: None),
    )
    monkeypatch.setattr(
        Glm5NextModelConfig, "verify_and_update_config", staticmethod(lambda v: None)
    )
    monkeypatch.setattr(envs, "VLLM_TPU_GLM53_MLA_IMPL", "dsa", raising=False)
    monkeypatch.setattr(envs, "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", None, raising=False)


def test_auto_defaults_to_dsa_with_fp8_cache(monkeypatch, caplog):
    """Default `VLLM_TPU_GLM53_MLA_IMPL=auto` picks `dsa` + `fp8` KV cache."""
    from vllm.model_executor.models.config import Glm5NextModelConfig

    monkeypatch.setattr(
        Glm5NextModelConfig,
        "verify_and_update_model_config",
        staticmethod(lambda m: None),
    )
    monkeypatch.setattr(
        Glm5NextModelConfig, "verify_and_update_config", staticmethod(lambda v: None)
    )
    monkeypatch.setattr(envs, "VLLM_TPU_GLM53_MLA_IMPL", "auto", raising=False)
    monkeypatch.setattr(envs, "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", None, raising=False)

    cfg = _fake_vllm_config(cache_dtype="auto")
    assert glm5_next_config.glm53_mla_impl(cfg.model_config.hf_text_config) == "dsa"
    glm5_next_config.TPUGlm5NextConfig.verify_and_update_model_config(cfg.model_config)
    assert cfg.model_config.model_arch_config.is_deepseek_mla is True
    assert cfg.model_config.model_arch_config.head_size == 512
    with caplog.at_level("WARNING"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(cfg)
    assert cfg.cache_config.cache_dtype == "fp8"
    assert "dense attention" not in caplog.text

    # Without `index_topk`, `auto` resolves to `absorbed`.
    no_idx = types.SimpleNamespace(index_topk=None)
    assert glm5_next_config.glm53_mla_impl(no_idx) == "absorbed"


def test_dsa_config_is_latent_mla_and_validated(dsa, caplog):
    cfg = _fake_vllm_config()
    glm5_next_config.TPUGlm5NextConfig.verify_and_update_model_config(cfg.model_config)
    arch = cfg.model_config.model_arch_config
    assert arch.is_deepseek_mla is True
    # NoPE-only sparse MLA: the latent alone, no zero rope slot.
    assert arch.head_size == 512
    assert glm5_next_config.glm53_mla_rope_dim() == 0
    assert glm5_next_config.glm53_mla_rope_dim("absorbed") == (
        glm5_next_config.GLM53_MLA_ROPE_PAD
    )
    with caplog.at_level("WARNING"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(cfg)
    assert "dense attention" not in caplog.text
    auto_cfg = _fake_vllm_config(cache_dtype="auto")
    glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(auto_cfg)
    assert auto_cfg.cache_config.cache_dtype == "fp8"
    with pytest.raises(ValueError, match="kv-cache-dtype fp8"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
            _fake_vllm_config(cache_dtype="bfloat16")
        )
    for kw in ({"dcp": 2}, {"pcp": 2}):
        with pytest.raises(NotImplementedError, match="context_parallel"):
            glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
                _fake_vllm_config(**kw)
            )
    with pytest.raises(NotImplementedError, match="KV transfer"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
            _fake_vllm_config(kv_transfer=types.SimpleNamespace(kv_connector="x"))
        )


@pytest.mark.parametrize("pp", [2, 4, 8])
def test_dsa_accepts_pipeline_stages_that_all_hold_mla(dsa, pp):
    glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
        _fake_vllm_config(pp=pp)
    )


def test_dsa_rejects_a_pipeline_stage_without_mla(dsa, monkeypatch):
    # 16 stages: stage 0 holds layers 0..2, all KDA.
    with pytest.raises(NotImplementedError, match="stage 0 of 16"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
            _fake_vllm_config(pp=16)
        )
    # A custom partition that leaves the first stage KDA-only.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,42")
    with pytest.raises(NotImplementedError, match="stage 0 of 2"):
        glm5_next_config.TPUGlm5NextConfig.verify_and_update_config(
            _fake_vllm_config(pp=2)
        )


MLA_LAYERS = list(range(3, 44, 4))


@pytest.mark.parametrize("layer", MLA_LAYERS)
def test_indexer_checkpoint_names_kept_under_dsa(dsa, layer):
    norm = glm5_next_model.normalize_glm53_checkpoint_name
    for tensor in INDEXER_CHECKPOINT_TENSORS:
        ckpt = f"model.language_model.layers.{layer}.self_attn.indexer.{tensor}"
        assert norm(ckpt, 45) == f"model.layers.{layer}.self_attn.indexer.{tensor}"
        assert norm(ckpt, 45, keep_indexer=False) is None


def test_indexer_checkpoint_names_dropped_without_dsa(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_GLM53_MLA_IMPL", "absorbed", raising=False)
    norm = glm5_next_model.normalize_glm53_checkpoint_name
    assert norm("model.language_model.layers.3.self_attn.indexer.wk.weight", 45) is None


def test_missing_or_unexpected_indexer_weights_refuse_to_serve():
    check = glm5_next_model.check_glm53_indexer_weights
    check(["model.layers.0.mlp.x"], [])
    with pytest.raises(ValueError, match="indexer"):
        check(["model.layers.3.self_attn.indexer.wk.weight"], [])
    with pytest.raises(ValueError, match="indexer"):
        check([], ["model.layers.3.self_attn.indexer.wq_b.weight_scale_inv"])


class _FakeIndexer:
    def __init__(self, width=8):
        self.calls = 0
        self.width = width

    def __call__(self, hidden, q_lora, positions, aux, md):
        self.calls += 1
        rows = torch.full((q_lora.shape[0], self.width), -1, dtype=torch.int32)
        rows[:, 0] = positions
        return rows


def _fake_attention(buffer=None, aux=None, skip=False):
    mla_attn = types.SimpleNamespace(
        layer_name="model.layers.3.self_attn.attn",
        topk_indices_buffer=buffer,
    )
    if aux is not None:
        mla_attn.glm53_dsa_aux = aux
    return types.SimpleNamespace(
        indexer=_FakeIndexer(),
        mla_attn=mla_attn,
        skip_topk=skip,
        prefix="model.layers.3.self_attn",
    )


def _ctx(kv_cache):
    return lambda name: ("md", None, kv_cache, None)


def test_select_tokens_runs_the_indexer_and_never_falls_back(monkeypatch):
    select = glm5_next_model.Glm5NextMLAAttention._select_tokens
    q_lora = torch.zeros(3, 4)
    pos = torch.tensor([5, 6, 7])
    bound = (torch.zeros(1), torch.zeros(1))
    # Memory-profile run: cache not bound yet -> no rows, the op returns early.
    monkeypatch.setattr(
        glm5_next_model, "get_attention_context", _ctx(torch.tensor([]))
    )
    attn = _fake_attention(aux=torch.zeros(1))
    assert select(attn, None, q_lora, pos) is None
    assert attn.indexer.calls == 0
    # Bound cache without its Index-K owner: refuse instead of attending densely.
    monkeypatch.setattr(glm5_next_model, "get_attention_context", _ctx(bound))
    with pytest.raises(RuntimeError, match="refusing to attend densely"):
        select(_fake_attention(), None, q_lora, pos)
    # Bound cache: the indexer runs and its rows are written to the buffer.
    monkeypatch.setattr(
        glm5_next_model, "_TOPK_ROWS_UPDATE_OP", lambda buf, rows: _update(buf, rows)
    )
    buffer = torch.full((6, 8), -7, dtype=torch.int32)
    attn = _fake_attention(buffer=buffer, aux=torch.zeros(1))
    rows = select(attn, None, q_lora, pos)
    assert attn.indexer.calls == 1
    assert rows[:, 0].tolist() == [5, 6, 7]
    assert buffer[:3, 0].tolist() == [5, 6, 7] and buffer[3, 0] == -7


def _update(buf, rows):
    out = buf.clone()
    out[: rows.shape[0]] = rows
    return out


def test_dsa_ops_donate_their_owners(monkeypatch):
    """Every dsa op updates the shared pool in place: owners are donated."""
    from vllm_torchtpu.glm53_dsa_pool_layout import glm53_dsa_pool_layout
    from vllm_torchtpu.layers.adapter.custom_ops import glm53_dsa_indexer_op

    built = {}

    class _FakeOp:
        def __init__(self, name, fn, donate_argnums=()):
            built[name] = donate_argnums

        def __call__(self, *args):
            return args[0], torch.zeros((args[1].size(0), 8, 512))

        def register_fake(self, fn):
            return fn

    monkeypatch.setattr(glm53_dsa_indexer_op.pallas, "jax_op", _FakeOp)
    monkeypatch.setattr(tpu_attention.pallas, "jax_op", _FakeOp)
    monkeypatch.setattr(
        tpu_attention, "get_vllm_model_wrapper_context", lambda: types.SimpleNamespace()
    )
    layout = glm53_dsa_pool_layout(
        block_size=1024, kda_local_heads=8, kda_head_dim=128, kda_conv_kernel_size=4
    )
    spec = glm53_dsa_indexer_op.Glm53DsaIndexerSpec(layout, 32, 128, 512, 4096, 1)
    impl = glm53_dsa_indexer_op.build_glm53_dsa_indexer_op("model.layers.3", spec)
    assert built[impl.op_name] == (0,) == impl.donate_argnums
    nope_spec = tpu_attention.PallasMLAttentionBackend.get_sparse_nope_kv_cache_spec(
        4, 1024, 512, torch.float8_e4m3fn
    )
    # `process_weights_after_loading` builds `sparse_mla_op` before KV cache
    # binding sets `mla_kv_spec`; `qk_rope_head_dim=0` alone must select NoPE.
    layer = types.SimpleNamespace(
        layer_name="model.layers.3.self_attn.attn",
        kv_cache_quantized_dtype=None,
        num_heads=8,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
    )
    impl_obj = object.__new__(tpu_attention.PallasMLAttentionBackendImpl)
    nope_op = impl_obj._build_sparse_mla_op(layer)
    name = "pallas::sparse_mla_nope_attention_model_layers_3_self_attn_attn"
    # NoPE-only: the latent cache (main owner) is the only donated cache.
    assert built[name] == (0,) == nope_op.donate_argnums
    assert nope_op.op_name == name
    z = torch.zeros(1)
    q = torch.zeros(2, 8, 512)
    out = nope_op((torch.zeros(4),), q, None, z, None, z, z, z, z, z)
    assert out.shape == (2, 8, 512)
    # Models with a rope part keep the (nope, rope) op unchanged.
    layer.qk_rope_head_dim = 64
    layer.mla_kv_spec = (nope_spec, nope_spec)
    impl_obj._build_sparse_mla_op(layer)
    assert built["pallas::sparse_mla_attention_model_layers_3_self_attn_attn"] == (
        0,
        1,
    )
