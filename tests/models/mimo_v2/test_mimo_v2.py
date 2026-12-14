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
"""CPU unit tests for the MiMo-V2 model package."""

import inspect
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models import mimo_v2
from vllm_torchtpu.models.mimo_v2 import model as model_mod
from vllm_torchtpu.models.mimo_v2.kernels import ragged_paged_attention_v3 as rpa
from vllm_torchtpu.models.mimo_v2.weights import (
    NON_TEXT_PREFIXES,
    dequantize_fused_qkv_rows,
    fused_qkv_rank_rows,
)

# The MiMo-V2.6-Flash text config fields the TPU model reads.
FLASH = SimpleNamespace(
    hidden_size=4096,
    num_attention_heads=64,
    num_key_value_heads=4,
    head_dim=192,
    v_head_dim=128,
    swa_num_attention_heads=64,
    swa_num_key_value_heads=8,
    swa_head_dim=192,
    swa_v_head_dim=128,
    sliding_window_size=128,
    add_swa_attention_sink_bias=True,
    add_full_attention_sink_bias=False,
    rope_theta=10000000.0,
    swa_rope_theta=10000.0,
)
FP8_MAX = 448.0


def test_register_resolves_the_tpu_model(monkeypatch):
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu import patch_registry

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    mimo_v2.register()
    for architecture in ("MiMoV2ForCausalLM", "MiMoV2OmniForCausalLM"):
        entry = ModelRegistry.models[architecture]
        assert entry.load_model_cls() is model_mod.MiMoV2ForCausalLM


def test_attention_geometry_per_layer_type():
    swa = model_mod.attention_geometry(FLASH, is_swa=True)
    full = model_mod.attention_geometry(FLASH, is_swa=False)
    assert swa == dict(
        num_heads=64,
        num_kv_heads=8,
        head_dim=192,
        v_head_dim=128,
        sliding_window=128,
        has_sink=True,
        rope_theta=10000.0,
    )
    assert full == dict(
        num_heads=64,
        num_kv_heads=4,
        head_dim=192,
        v_head_dim=128,
        sliding_window=None,
        has_sink=False,
        rope_theta=10000000.0,
    )


def _fused_qkv_checkpoint(num_heads, num_kv_heads, head_dim, v_head_dim, ckpt_tp, seed):
    """A block-fp8 fused qkv_proj laid out like the checkpoint, and its float64
    Q, K, V per head: chunks [Q_c | K_c | V_c], each quantized on its own."""
    gen = torch.Generator().manual_seed(seed)
    hidden, block = 256, 128
    q_c, kv_c = num_heads // ckpt_tp, num_kv_heads // ckpt_tp
    chunk_rows = (q_c + kv_c) * head_dim + kv_c * v_head_dim
    scale_rows = -(-chunk_rows // block)
    fp8 = (torch.rand(ckpt_tp * chunk_rows, hidden, generator=gen) * 2 - 1) * FP8_MAX
    weight = fp8.to(torch.float8_e4m3fn)
    scale = torch.rand(ckpt_tp * scale_rows, hidden // block, generator=gen) + 0.5
    exact = weight.to(torch.float64).reshape(ckpt_tp, chunk_rows, hidden)
    chunk_scale = scale.to(torch.float64).reshape(ckpt_tp, scale_rows, -1)
    chunk_scale = chunk_scale.repeat_interleave(block, 1).repeat_interleave(block, 2)
    exact = exact * chunk_scale[:, :chunk_rows]
    q, k, v = exact.split([q_c * head_dim, kv_c * head_dim, kv_c * v_head_dim], dim=1)
    heads = (
        q.reshape(num_heads, head_dim, hidden),
        k.reshape(num_kv_heads, head_dim, hidden),
        v.reshape(num_kv_heads, v_head_dim, hidden),
    )
    return weight, scale, heads


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,ckpt_tp",
    [(64, 4, 4), (64, 8, 4), (128, 8, 8)],
    ids=["flash_full_attention", "flash_sliding_window", "pro"],
)
def test_fused_qkv_dequantizes_to_the_rank_heads(
    num_heads, num_kv_heads, ckpt_tp, tp_size
):
    head_dim, v_head_dim = 192, 128
    weight, scale, (q, k, v) = _fused_qkv_checkpoint(
        num_heads, num_kv_heads, head_dim, v_head_dim, ckpt_tp, seed=tp_size
    )
    replicas = max(1, tp_size // num_kv_heads)
    kv_per_rank = max(1, num_kv_heads // tp_size)
    for rank in range(tp_size):
        rows = fused_qkv_rank_rows(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            ckpt_tp=ckpt_tp,
            tp_rank=rank,
            tp_size=tp_size,
        )
        got = dequantize_fused_qkv_rows(
            weight, scale, rows, ckpt_tp=ckpt_tp, block=128, out_dtype=torch.float32
        )
        q_per_rank = num_heads // tp_size
        kv0 = rank // replicas * kv_per_rank
        want = torch.cat(
            [
                q[rank * q_per_rank : (rank + 1) * q_per_rank].flatten(0, 1),
                k[kv0 : kv0 + kv_per_rank].flatten(0, 1),
                v[kv0 : kv0 + kv_per_rank].flatten(0, 1),
            ]
        )
        torch.testing.assert_close(got.double(), want, rtol=1e-6, atol=0)


def test_fused_qkv_rejects_a_scale_grid_of_the_wrong_size():
    weight, scale, _ = _fused_qkv_checkpoint(64, 4, 192, 128, 4, seed=0)
    rows = torch.arange(8)
    with pytest.raises(ValueError, match="scale has"):
        dequantize_fused_qkv_rows(
            weight, scale[:-1], rows, ckpt_tp=4, block=128, out_dtype=torch.float32
        )


def test_mxfp4_experts_keep_the_checkpoint_codes_and_scales():
    """The split MXFP4 load path (K-major native fp4 + exact FP32 block scales)
    decodes a known pattern: low nibble first, one E8M0 scale per 32 values."""
    from vllm_torchtpu.layers.core.fused_moe_gmm import unpack_fp4_to_e2m1
    from vllm_torchtpu.models.mimo_v2.adapter.quantization import kmajor_e8m0_scale

    codes = torch.arange(16, dtype=torch.uint8)
    packed = (codes[0::2] | (codes[1::2] << 4)).repeat(4).reshape(1, 1, 32)
    packed = torch.cat([packed, packed.flip(-1)], dim=1)  # [E=1, N=2, K/2=32]
    scale = torch.tensor([[[127, 129], [0, 254]]], dtype=torch.uint8)  # [1, 2, 2]
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    want = dequantize_mxfp4_packed(packed, scale, axis=-1, out_dtype=torch.float32)
    one_block = torch.cat([e2m1, -e2m1]).repeat(2)
    torch.testing.assert_close(want[0, 0], torch.cat([one_block, 4 * one_block]))

    fp4 = unpack_fp4_to_e2m1(jnp.asarray(packed.numpy()))  # [1, K=64, N=2]
    kernel_scale = kmajor_e8m0_scale(scale)  # [1, K/32, 1, N]
    assert kernel_scale.shape == (1, 2, 1, 2)
    got = np.asarray(fp4.astype(jnp.float32)).reshape(1, 2, 32, 2)
    got = got * kernel_scale.numpy()
    np.testing.assert_array_equal(got.reshape(1, 64, 2), want.transpose(1, 2).numpy())


def test_register_adds_the_patch_once(monkeypatch):
    from vllm_torchtpu import patch_registry

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    mimo_v2.register()
    mimo_v2.register()

    entries = [p for p in patch_registry.PATCHES if p.target == mimo_v2._PATCH_TARGET]
    assert len(entries) == 1
    assert entries[0].stages == ("platform_activation", "model_load")
    assert entries[0].model_config is True


@pytest.fixture
def fp8_config(monkeypatch):
    """`VllmFp8Config` as on main, restored after the test."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config
    from vllm_torchtpu.models.mimo_v2.adapter import quantization

    for name in ("from_config", "_get_checkpoint_quant_method"):
        monkeypatch.setattr(VllmFp8Config, name, VllmFp8Config.__dict__[name])
    monkeypatch.setattr(VllmFp8Config, quantization._INSTALLED, False, raising=False)
    return VllmFp8Config


def test_fp8_config_takes_mxfp4_experts_with_plain_silu(fp8_config, monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_torchtpu.models.mimo_v2 import patch
    from vllm_torchtpu.models.mimo_v2.adapter.quantization import (
        VllmSplitMxfp4MoEMethod,
    )

    checkpoint = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "store_dtype": "mxfp4",
        "mxfp4_block_size": 32,
    }
    # Other architectures keep main's config, which rejects any store_dtype.
    assert patch.maybe_patch_mimo_v2(None) is False
    qwen = SimpleNamespace(architecture="Qwen3MoeForCausalLM")
    assert patch.maybe_patch_mimo_v2(qwen) is False
    with pytest.raises(NotImplementedError, match="store_dtype"):
        fp8_config.from_config(checkpoint)

    for architecture in mimo_v2.ARCHITECTURES:
        mimo = SimpleNamespace(architecture=architecture)
        assert patch.maybe_patch_mimo_v2(mimo) is None
    config = fp8_config.from_config(checkpoint)
    assert config.store_dtype == "mxfp4"
    with pytest.raises(NotImplementedError, match="store_dtype"):
        fp8_config.from_config({**checkpoint, "store_dtype": "nvfp4"})

    # The routed experts get the split MXFP4 method with the layer's MoE config.
    monkeypatch.setattr(fp8_config, "get_moe_config", lambda self, layer: "moe")
    monkeypatch.setattr(
        VllmSplitMxfp4MoEMethod, "__init__", lambda self, moe: setattr(self, "m", moe)
    )
    experts = RoutedExperts.__new__(RoutedExperts)
    method = config._get_checkpoint_quant_method(experts, "model.layers.1.mlp.experts")
    assert isinstance(method, VllmSplitMxfp4MoEMethod) and method.m == "moe"

    method = VllmSplitMxfp4MoEMethod.__new__(VllmSplitMxfp4MoEMethod)
    assert method._resolve_tpu_activation(SimpleNamespace(activation="silu")) == "silu"
    with pytest.raises(NotImplementedError, match="swigluoai"):
        method._resolve_tpu_activation(SimpleNamespace(activation="swigluoai"))


def test_attention_layers_run_the_model_rpa_kernel():
    from vllm_torchtpu.layers.adapter import attention as shared
    from vllm_torchtpu.models.mimo_v2.adapter import attention

    default = shared.PallasAttentionBackendImpl.__new__(
        shared.PallasAttentionBackendImpl
    )
    batched = shared.PallasBatchedRPAAttentionBackendImpl.__new__(
        shared.PallasBatchedRPAAttentionBackendImpl
    )
    for impl in (default, batched):
        attention.use_mimo_v2_rpa_kernel(SimpleNamespace(impl=impl))
    assert default._kernel_entry is attention.mimo_v2_rpa_kernel
    assert default._kernel_op_prefix == "pallas::rpa_kernel_mimo_v2"
    # The copied chain ends in the model's kernel, not the shared one.
    assert attention.ragged_paged_attention is rpa.ragged_paged_attention
    for fn in (attention.attention, attention.sharded_ragged_paged_attention):
        rpa_func = inspect.signature(fn).parameters["rpa_func"]
        assert rpa_func.default is rpa.ragged_paged_attention
    # The batched backend has no sinks; it and every other model's layers keep
    # their shared kernel entries.
    assert batched._kernel_entry is shared._pallas_rpa_kernel_batched
    assert shared.PallasAttentionBackendImpl._kernel_entry is (
        shared._pallas_rpa_kernel_default
    )
    # `_build_rpa_kernel` passes an entry the arguments its signature names.
    assert inspect.signature(attention.mimo_v2_rpa_kernel) == inspect.signature(
        shared._pallas_rpa_kernel_default
    )


def test_sharded_attention_passes_sinks_to_the_model_kernel(monkeypatch):
    """Sinks reach the model's RPA v3 copy at head dim 192; the shared wrapper
    accepts them at head dim 64 only."""
    from vllm_torchtpu.models.mimo_v2.adapter import attention

    seen = {}

    def kernel(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)
        return args[0], args[3]

    monkeypatch.setattr(attention, "ragged_paged_attention", kernel)
    q = jnp.zeros((4, 2, 192))
    kv = jnp.zeros((4, 1, 192))
    inputs = (
        q,
        kv,
        kv,
        jnp.zeros((2, 16, 2, 1, 192)),  # kv_cache: unused before the kernel
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((2,), jnp.int32),
        jnp.zeros((3,), jnp.int32),
        jnp.zeros((3,), jnp.int32),
    )
    sink = jnp.arange(2.0)
    attention.sharded_ragged_paged_attention(
        None,  # mesh: unused without shard_map
        *inputs,
        sink,
        sm_scale=1.0,
        attention_chunk_size=128,
        rpa_func=kernel,
        shard=False,
    )
    assert seen["args"][-1] is sink
    assert seen["kwargs"]["sliding_window"] == 128

    def other_kernel(*args, **kwargs):
        raise AssertionError("the sink check must come first")

    with pytest.raises(NotImplementedError, match="RPA v3 kernels only"):
        attention.sharded_ragged_paged_attention(
            None, *inputs, sink, sm_scale=1.0, rpa_func=other_kernel, shard=False
        )


def _reference_attention(q, k, v, sink, window, scale):
    """float64 causal attention, HF-style sink column, one sequence; q [T, H, D]."""
    t, h, _ = q.shape
    k = np.repeat(k, h // k.shape[1], axis=1)
    v = np.repeat(v, h // v.shape[1], axis=1)
    logits = np.einsum("qhd,khd->hqk", q, k) * scale
    qpos, kpos = np.arange(t)[:, None], np.arange(t)[None, :]
    allowed = (kpos <= qpos) & (qpos - kpos < window)
    logits = np.where(allowed, logits, -np.inf)
    logits = np.concatenate(
        [logits, np.broadcast_to(sink[:, None, None], (h, t, 1))], -1
    )
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", probs[..., :-1], v)


def test_zero_padded_v_and_sinks_match_the_float64_reference():
    """V padded 128 -> 192 through the RPA reference, sliced back, equals
    attention with the native V width and a sink column."""
    rng = np.random.default_rng(0)
    t, h, kv, d, dv, window, page = 12, 4, 2, 192, 128, 5, 16
    q = rng.standard_normal((t, h, d))
    k = rng.standard_normal((t, kv, d))
    v = rng.standard_normal((t, kv, dv))
    sink = rng.standard_normal(h) * 2
    want = _reference_attention(q, k, v, sink, window, d**-0.5)

    v_padded = np.pad(v, ((0, 0), (0, 0), (0, d - dv)))
    cache = jnp.zeros(rpa.get_kv_cache_shape(2, page, kv, d, jnp.float32), jnp.float32)
    got, _ = rpa.ref_ragged_paged_attention(
        jnp.asarray(q, jnp.float32),
        jnp.asarray(k, jnp.float32),
        jnp.asarray(v_padded, jnp.float32),
        cache,
        jnp.array([t], jnp.int32),
        jnp.array([0, 1], jnp.int32),
        jnp.array([0, t], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
        jnp.asarray(sink, jnp.float32),
        sm_scale=d**-0.5,
        sliding_window=window,
    )
    got = np.asarray(got)
    np.testing.assert_allclose(got[..., dv:], 0, atol=0)
    np.testing.assert_allclose(got[..., :dv], want, rtol=2e-5, atol=2e-5)


def test_attention_forward_pads_v_and_slices_the_output():
    """MiMoV2Attention.forward hands the attention a V padded to the QK head dim
    and the output projection the first v_head_dim columns of each head."""
    heads, kv_heads, d, dv, tokens = 2, 1, 6, 4, 3
    attn = model_mod.MiMoV2Attention.__new__(model_mod.MiMoV2Attention)
    nn.Module.__init__(attn)
    attn.num_heads, attn.num_kv_heads = heads, kv_heads
    attn.head_dim, attn.v_head_dim, attn.v_scale = d, dv, 0.5
    attn.q_size, attn.k_size, attn.v_size = heads * d, kv_heads * d, kv_heads * dv
    qkv = torch.randn(tokens, attn.q_size + attn.k_size + attn.v_size)
    seen = {}

    def fake_attention(q, k, v):
        seen["v"] = v
        # Each head's output: its query plus the (shared) padded V.
        return (q.view(tokens, heads, d) + v.view(tokens, 1, d)).reshape(tokens, -1)

    attn.qkv_proj = lambda x: (x, None)
    attn.rotary_emb = lambda positions, q, k: (q, k)
    attn.attn = fake_attention
    attn.o_proj = lambda x: (x, None)
    out = attn(torch.arange(tokens), qkv)

    q, _, v = qkv.split([attn.q_size, attn.k_size, attn.v_size], dim=-1)
    torch.testing.assert_close(seen["v"][:, :dv], 0.5 * v)
    assert torch.count_nonzero(seen["v"][:, dv:]) == 0
    want = q.view(tokens, heads, d)[..., :dv] + 0.5 * v.view(tokens, 1, dv)
    torch.testing.assert_close(out, want.reshape(tokens, heads * dv))


def test_load_weights_skips_non_text_tensors_only():
    lm = model_mod.MiMoV2ForCausalLM.__new__(model_mod.MiMoV2ForCausalLM)
    nn.Module.__init__(lm)
    lm.lm_head = nn.Linear(4, 4, bias=False)
    weight = torch.ones(4, 4)
    names = [f"{prefix}x.weight" for prefix in NON_TEXT_PREFIXES]
    loaded = lm.load_weights(
        [(n, weight) for n in names] + [("lm_head.weight", weight)]
    )
    assert loaded == {"lm_head.weight"}
    torch.testing.assert_close(lm.lm_head.weight.data, weight)
    with pytest.raises(ValueError):
        lm.load_weights([("vision_tower.x.weight", weight)])


def test_fp8_qkv_loads_as_bf16_rank_rows(monkeypatch):
    """The upstream loader's qkv hook gathers this rank's rows, dequantized."""
    num_heads, num_kv_heads, head_dim, v_head_dim, ckpt_tp = 64, 8, 192, 128, 4
    weight, scale, (q, k, v) = _fused_qkv_checkpoint(
        num_heads, num_kv_heads, head_dim, v_head_dim, ckpt_tp, seed=1
    )
    tp_size, tp_rank = 8, 3
    rows = num_heads // tp_size * head_dim + head_dim + v_head_dim
    model = model_mod.MiMoV2Model.__new__(model_mod.MiMoV2Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_key_value_heads=ckpt_tp)
    model.quant_config = SimpleNamespace(weight_block_size=[128, 128])
    self_attn = nn.Module()
    self_attn.total_num_heads, self_attn.total_num_kv_heads = num_heads, num_kv_heads
    self_attn.head_dim, self_attn.v_head_dim = head_dim, v_head_dim
    self_attn.qkv_proj = nn.Linear(
        weight.shape[1], rows, bias=False, dtype=torch.bfloat16
    )
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].self_attn = self_attn
    params = dict(model.named_parameters())
    pending, loaded = {}, set()
    prefix = "layers.0.self_attn.qkv_proj"
    for name, tensor in (
        (f"{prefix}.weight_scale_inv", scale),
        (f"{prefix}.weight", weight),
    ):
        assert model._try_load_fp8_qkv_proj(
            name, tensor, pending, params, loaded, tp_rank, tp_size
        )
    assert loaded == {f"{prefix}.weight"} and not pending
    want = torch.cat([q[24:32].flatten(0, 1), k[3], v[3]]).to(torch.bfloat16)
    torch.testing.assert_close(self_attn.qkv_proj.weight.data, want)
    assert not model._try_load_fp8_qkv_proj(
        "layers.0.mlp.gate.weight", weight, pending, params, loaded, tp_rank, tp_size
    )
