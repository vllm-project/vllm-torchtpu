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
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen4_exp.experimental import gdn
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.gdn_v3.input_layout import (
    Conv1DInput,
    QKVColumns,
)


@pytest.mark.parametrize("tokens", [1, 8, 127, 257])
def test_small_or_unaligned_qwen_input_is_unchanged(tokens):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    qkv = jnp.zeros((tokens, 384), jnp.bfloat16)
    assert gdn.prepare_gdn_input(qkv, 1, mesh) is qkv


@pytest.mark.parametrize(
    "tokens,capacity", [(128, 128), (256, 256), (128, 1), (2048, 9), (128, 2)]
)
def test_shape_policy_prepares_chunked_buckets_only(monkeypatch, tokens, capacity):
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    qkv = jnp.ones((tokens, 384), jnp.bfloat16)
    monkeypatch.setattr(
        gdn, "compact_qkv_input", lambda x: x.astype(jnp.float32)[:, None, :]
    )
    prepared = gdn.prepare_gdn_input(qkv, capacity, mesh)
    if tokens <= capacity:
        assert prepared is qkv
    else:
        assert isinstance(prepared, Conv1DInput)
        assert prepared.output_dtype == qkv.dtype
        assert prepared.values.shape == (tokens, 1, 384)
        np.testing.assert_array_equal(prepared.values, 1)


def test_prepare_gdn_input_bf16_qkv_2d_and_qkv_cols(monkeypatch):
    """Verify QKVColumns vs slicing branches in `prepare_gdn_input`."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    monkeypatch.setenv("VLLM_TPU_GDN_PREFILL_BF16_QKV_2D", "1")
    # Prefill-sized, 16-aligned BF16 projection -> returns QKVColumns without copy.
    proj_prefill = jnp.ones((32, 512), jnp.bfloat16)
    out_prefill = gdn.prepare_gdn_input(proj_prefill, 8, mesh, qkv_cols=384)
    assert isinstance(out_prefill, QKVColumns)
    assert out_prefill.values is proj_prefill and out_prefill.cols == 384

    # Decode-sized bucket (tokens <= request_capacity) -> sliced to qkv_cols.
    proj_decode = jnp.ones((16, 512), jnp.bfloat16)
    out_decode = gdn.prepare_gdn_input(proj_decode, 16, mesh, qkv_cols=384)
    assert not isinstance(out_decode, QKVColumns)
    assert out_decode.shape == (16, 384)

    # Unaligned token count -> sliced to qkv_cols.
    proj_unaligned = jnp.ones((18, 512), jnp.bfloat16)
    out_unaligned = gdn.prepare_gdn_input(proj_unaligned, 4, mesh, qkv_cols=384)
    assert not isinstance(out_unaligned, QKVColumns)
    assert out_unaligned.shape == (18, 384)


@pytest.mark.tpu_test
def test_qwen_prepared_input_uses_real_torch_bridge_and_preserves_state():
    from types import SimpleNamespace as NS

    import torch
    from torch_tpu._internal import compile as tpu_compile
    from torch_tpu._internal import sync

    from vllm_torchtpu.models.qwen4_exp.experimental.ops.gdn_attention_op import (
        VllmGatedDeltaNetAttention,
    )
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    config = NS(cache_config=NS(block_size=1664))
    operators = []
    with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=config):
        for cls in (VllmGatedDeltaNetAttention, gdn.Qwen4ExpGatedDeltaNetAttention):
            # The constructor and checkpoint loader are outside this bridge test.
            attn = cls.__new__(cls)
            attn.num_k_heads, attn.num_v_heads, attn.tp_size = 16, 48, 1
            attn.gqa_interleaved_layout = False
            attn.head_k_dim = attn.head_v_dim = 128
            attn.conv_kernel_size, attn.num_spec = 4, 0
            attn._pooled_conv_state_dtype = torch.float32
            attn.model_config = NS(
                dtype=torch.bfloat16, architecture="Qwen4ExpForCausalLM"
            )
            attn.cache_config = NS(
                mamba_cache_dtype="bfloat16", mamba_ssm_cache_dtype="bfloat16"
            )
            operators.append(
                torch.compile(
                    attn._build_pooled_gdn_op(),
                    backend=tpu_compile.TpuBackend(),
                    fullgraph=True,
                    dynamic=False,
                )
            )

    rng = torch.Generator(device="cpu").manual_seed(54)

    def normal(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * 0.02).to(dtype).to("tpu")

    weight, bias = normal((10240, 1, 4)), normal((10240,))
    a_log, dt_bias = normal((48,), torch.float32), normal((48,), torch.float32)
    pools = [
        torch.zeros((2, 1664, 1, 4, 256), dtype=torch.float8_e4m3fn).to("tpu")
        for _ in operators
    ]
    context = 0
    for tokens in (128, 1):
        qkv, b, a = normal((tokens, 10240)), normal((tokens, 48)), normal((tokens, 48))
        metadata = [
            torch.tensor(v, dtype=torch.int32).to("tpu")
            for v in (
                [1],
                [0, tokens],
                [0, 1, 1] if tokens > 1 else [1, 1, 1],
                [context + tokens],
            )
        ]
        outputs = [
            op(qkv, b, a, pool, weight, bias, a_log, dt_bias, *metadata)
            for op, pool in zip(operators, pools)
        ]
        sync.synchronize([*outputs, *pools], wait=True)
        actual, expected = [x.cpu() for x in outputs]
        assert actual.dtype == expected.dtype == torch.bfloat16
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            pools[0].cpu().view(torch.uint8),
            pools[1].cpu().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        context += tokens


@pytest.mark.parametrize(
    "flag,num_rows,num_seqs,num_spec,expected",
    [
        ("0", 2048, 8, 0, True),
        ("0", 128, 32, 3, True),
        ("1", 128, 32, 3, True),  # decode/verify bucket: rows == seqs * (spec + 1)
        ("1", 129, 32, 3, False),  # prefill-sized bucket: skips zero-fill
        ("1", 2048, 8, 0, False),
        ("1", 8, 8, 0, True),
    ],
)
def test_pooled_gdn_zero_initialize_out(
    monkeypatch, flag, num_rows, num_seqs, num_spec, expected
):
    from vllm_torchtpu.models.qwen4_exp.experimental.gdn_attention import (
        pooled_gdn_zero_initialize_out,
    )

    monkeypatch.setenv("VLLM_TPU_GDN_PREFILL_NO_ZERO_INIT", flag)
    assert pooled_gdn_zero_initialize_out(num_rows, num_seqs, num_spec) is expected


def test_pooled_gdn_op_window_log_and_factored_validation(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import MagicMock, patch

    import torch

    from vllm_torchtpu.models.qwen4_exp.experimental.ops import gdn_attention_op
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("model",))
    vllm_config = NS(cache_config=NS(block_size=512))

    def make_attn(cls, num_spec):
        attn = cls.__new__(cls)
        attn.prefix = "model.layers.0.linear_attn"
        attn.num_k_heads, attn.num_v_heads, attn.tp_size = 2, 6, 1
        attn.gqa_interleaved_layout = False
        attn.head_k_dim = attn.head_v_dim = 128
        attn.conv_kernel_size, attn.num_spec = 4, num_spec
        attn._pooled_conv_state_dtype = torch.float32
        attn.model_config = NS(dtype=torch.bfloat16, architecture="Qwen4ExpForCausalLM")
        attn.cache_config = NS(
            mamba_cache_dtype="float32", mamba_ssm_cache_dtype="float32"
        )
        return attn

    captured = []

    def fake_jax_op(name, fn, **kwargs):
        captured.append((name, fn))
        return MagicMock()

    with (
        patch.dict(gdn_attention_op._shared_gdn_ops, {}, clear=True),
        set_vllm_model_wrapper_context(mesh=mesh, vllm_config=vllm_config),
        patch.object(gdn_attention_op.pallas, "jax_op", side_effect=fake_jax_op),
    ):
        # Factored window without window log is refused.
        monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_LOG", "0")
        monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_FACTORED", "1")
        with pytest.raises(ValueError, match="VLLM_TPU_GDN_WINDOW_FACTORED"):
            make_attn(gdn.Qwen4ExpGatedDeltaNetAttention, 3)._build_pooled_gdn_op()

        # Window log on base op (window_log_supported=False) or num_spec=0 is refused.
        monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_LOG", "1")
        monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_FACTORED", "0")
        with pytest.raises(ValueError, match="VLLM_TPU_GDN_WINDOW_LOG"):
            make_attn(
                gdn_attention_op.VllmGatedDeltaNetAttention, 3
            )._build_pooled_gdn_op()
        with pytest.raises(ValueError, match="VLLM_TPU_GDN_WINDOW_LOG"):
            make_attn(gdn.Qwen4ExpGatedDeltaNetAttention, 0)._build_pooled_gdn_op()

        # Qwen4ExpGatedDeltaNetAttention with num_spec=3 builds distinct cached ops
        # for window_log only vs window_log + window_factored, and forwards both flags.
        make_attn(gdn.Qwen4ExpGatedDeltaNetAttention, 3)._build_pooled_gdn_op()
        monkeypatch.setenv("VLLM_TPU_GDN_WINDOW_FACTORED", "1")
        make_attn(gdn.Qwen4ExpGatedDeltaNetAttention, 3)._build_pooled_gdn_op()

    assert len(captured) == 2
    assert captured[0][0] != captured[1][0]
    operands = [jnp.zeros((1, 1)) for _ in range(12)]
    operands[5] = None
    for (_, fn), expected_factored in zip(captured, (False, True)):
        with patch.object(
            gdn_attention_op,
            "gdn_attention_pooled_core_tpu",
            return_value=(operands[3], operands[0]),
        ) as dispatch:
            fn(*operands)
        assert dispatch.call_args.kwargs["window_log"] is True
        assert dispatch.call_args.kwargs["window_factored"] is expected_factored
