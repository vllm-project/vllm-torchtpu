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
"""The jax-level pooled GDN wrappers hand the internal prefill checkpoint
operands to the kernel entries unchanged and replicated.

The kernels are replaced by stand-ins that record what they receive, so these
run on CPU with a one-device mesh.
"""

import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from vllm_torchtpu.layers.core import gdn_attention

NUM_SEQS = 4
NUM_TOKENS = 8


def _model_mesh():
    return Mesh(np.asarray(jax.devices()[:1]), ("model",))


def _pooled_inputs():
    return dict(
        j_mixed_qkv=jnp.zeros((NUM_TOKENS, 16), jnp.bfloat16),
        j_b=jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        j_a=jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        recurrent_state=jnp.zeros((6, 4, 2, 8), jnp.bfloat16),
        j_conv_weight=jnp.zeros((16, 1, 4), jnp.bfloat16),
        j_conv_bias=None,
        j_A_log=jnp.zeros((2,), jnp.float32),
        j_dt_bias=jnp.zeros((2,), jnp.float32),
        state_indices=jnp.array([1, 2, 3, 0], jnp.int32),
        query_start_loc=jnp.array([0, 1, 2, 8, 8], jnp.int32),
        distribution=jnp.array([2, 2, 3], jnp.int32),
        seq_lens=jnp.array([10, 20, 8191, 0], jnp.int32),
    )


@pytest.mark.parametrize("with_spec_operands", [False, True])
def test_pooled_wrapper_passes_checkpoint_operands_after_the_spec_ones(
    monkeypatch, with_spec_operands
):
    seen = {}

    def fake_local(*args, **_kwargs):
        # Inside the shard_map the operands are tracers: record which slots
        # are filled, and route the checkpoint pair's values to the output.
        seen["is_none"] = [arg is None for arg in args]
        tag = args[14].sum() + 1000 * args[15].sum()
        return args[3], jnp.full((NUM_TOKENS, 4), tag, jnp.float32)

    monkeypatch.setattr(gdn_attention, "run_jax_gdn_attention_pooled_local", fake_local)
    offsets = jnp.array([0, 0, 3072, 0], jnp.int32)
    ids = jnp.array([-1, -1, 5, -1], jnp.int32)
    spec_kwargs = {}
    if with_spec_operands:
        spec_kwargs = dict(
            slot_read_offsets=jnp.zeros((6,), jnp.int32),
            ckpt_indices=jnp.zeros((NUM_SEQS, 2), jnp.int32),
        )

    _, output = gdn_attention.run_jax_gdn_attention_pooled(
        **_pooled_inputs(),
        **spec_kwargs,
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
        mesh=_model_mesh(),
        prefill_ckpt_offsets=offsets,
        prefill_ckpt_indices=ids,
    )

    # 12 required operands, read_offsets, ckpt_indices, then the checkpoint pair.
    is_none = seen["is_none"]
    assert len(is_none) == 16
    assert is_none[12:14] == [not with_spec_operands] * 2
    assert is_none[14:] == [False, False]
    # Offsets sum to 3072 and ids to 2, in that order.
    assert float(output[0, 0]) == 3072 + 1000 * 2


def test_pooled_wrapper_without_checkpoints_keeps_its_operands(monkeypatch):
    seen = {}

    def fake_local(*args, **_kwargs):
        seen["num_args"] = len(args)
        return args[3], jnp.zeros((NUM_TOKENS, 4), jnp.bfloat16)

    monkeypatch.setattr(gdn_attention, "run_jax_gdn_attention_pooled_local", fake_local)

    gdn_attention.run_jax_gdn_attention_pooled(
        **_pooled_inputs(),
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
        mesh=_model_mesh(),
    )

    assert seen["num_args"] == 12


def test_pooled_local_hands_checkpoint_operands_to_the_kernel(monkeypatch):
    seen = {}

    def fake_kernel(*args, **kwargs):
        seen["kwargs"] = kwargs
        return args[3], jnp.zeros((NUM_TOKENS, 4), jnp.bfloat16)

    monkeypatch.setattr(gdn_attention.gdn_v3_wrapper, "fused_conv1d_gdn", fake_kernel)
    inputs = _pooled_inputs()
    offsets = jnp.array([0, 0, 3072, 0], jnp.int32)
    ids = jnp.array([-1, -1, 5, -1], jnp.int32)

    gdn_attention.run_jax_gdn_attention_pooled_local(
        inputs["j_mixed_qkv"],
        inputs["j_b"],
        inputs["j_a"],
        inputs["recurrent_state"],
        inputs["j_conv_weight"],
        None,
        inputs["j_A_log"],
        inputs["j_dt_bias"],
        inputs["query_start_loc"],
        inputs["state_indices"],
        inputs["distribution"],
        inputs["seq_lens"],
        None,
        None,
        offsets,
        ids,
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
    )

    assert seen["kwargs"]["prefill_ckpt_offsets"] is offsets
    assert seen["kwargs"]["prefill_ckpt_indices"] is ids


@pytest.mark.parametrize("with_checkpoints", [False, True])
def test_pcp_projection_wrapper_hands_checkpoint_operands_to_the_kernel(
    monkeypatch, with_checkpoints
):
    seen = {}

    def fake_kernel(*args, **kwargs):
        seen["offsets_is_none"] = kwargs["prefill_ckpt_offsets"] is None
        seen["ids_is_none"] = kwargs["prefill_ckpt_indices"] is None
        pool = args[5]
        out = jnp.zeros((NUM_TOKENS, 2, 4), jnp.float32)
        if not with_checkpoints:
            return pool, out, out
        tag = (
            kwargs["prefill_ckpt_offsets"].sum()
            + 1000 * kwargs["prefill_ckpt_indices"].sum()
        )
        return pool, out + tag, out

    monkeypatch.setattr(
        gdn_attention.gdn_pcp_fused_wrapper,
        "fused_qkvz_projection_pcp_gdn",
        fake_kernel,
    )
    # The ragged-exchange layout check reads the chip; present a validated one.
    monkeypatch.setattr(
        gdn_attention.pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("pcp", "tp"))
    ckpt_kwargs = {}
    if with_checkpoints:
        ckpt_kwargs = dict(
            prefill_ckpt_offsets=jnp.array([0, 0, 3072, 0], jnp.int32),
            prefill_ckpt_indices=jnp.array([-1, -1, 5, -1], jnp.int32),
        )

    _, output, _ = gdn_attention.run_jax_gdn_attention_pooled_pcp_prefill_projection(
        jnp.zeros((NUM_TOKENS, 8), jnp.bfloat16),
        jnp.zeros((32, 8), jnp.bfloat16),
        None,
        jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        jnp.zeros((6, 4, 2, 8), jnp.bfloat16),
        jnp.zeros((24, 1, 4), jnp.bfloat16),
        None,
        jnp.zeros((2,), jnp.float32),
        jnp.zeros((2,), jnp.float32),
        jnp.array([1, 2, 3, 0], jnp.int32),
        jnp.array([0, 1, 2, 8, 8], jnp.int32),
        jnp.array([0, 0, 3], jnp.int32),
        jnp.array([10, 20, 8191, 0], jnp.int32),
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
        pcp_size=1,
        interleave_size=4,
        mesh=mesh,
        **ckpt_kwargs,
    )

    assert seen["offsets_is_none"] is not with_checkpoints
    assert seen["ids_is_none"] is not with_checkpoints
    if with_checkpoints:
        assert float(output[0, 0, 0]) == 3072 + 1000 * 2


def _patch_tokamax_wrapper(monkeypatch, fake_mod):
    mod_name = "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper"
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    parent = sys.modules.get("tokamax._src.ops.causal_conv1d_gated_delta_rule")
    if parent is not None:
        monkeypatch.setattr(parent, "wrapper", fake_mod, raising=False)


def test_pooled_local_binds_tokamax_kwargs_without_aliasing(monkeypatch):
    """When VLLM_TPU_USE_TOKAMAX_GDN=1, read_offsets/ckpt_indices bind by name."""
    import types

    seen = {}

    def fake_tokamax_gdn(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_state_indices=None,
        read_offsets=None,
        ckpt_indices=None,
        *,
        decode_tile_size=None,
        recurrent_dtype=None,
        conv_dtype=None,
        num_spec_tokens=0,
        n_kq=0,
        n_v=0,
        d_k=0,
        d_v=0,
        kernel_size=0,
    ):
        del qkv, b, a, conv_weight, conv_bias, a_log, dt_bias, query_start_loc
        del state_indices, distribution, seq_lens
        del (
            recurrent_dtype,
            conv_dtype,
            num_spec_tokens,
            n_kq,
            n_v,
            d_k,
            d_v,
            kernel_size,
        )
        seen["read_state_indices"] = read_state_indices
        seen["read_offsets"] = read_offsets
        seen["ckpt_indices"] = ckpt_indices
        seen["decode_tile_size"] = decode_tile_size
        return states, jnp.zeros((NUM_TOKENS, 4), jnp.bfloat16)

    fake_mod = types.SimpleNamespace(fused_conv1d_gdn=fake_tokamax_gdn)
    _patch_tokamax_wrapper(monkeypatch, fake_mod)
    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "1")
    monkeypatch.delenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", raising=False)

    inputs = _pooled_inputs()
    ro = jnp.array([1, 0, 0, 0], jnp.int32)
    ci = jnp.zeros((NUM_SEQS, 2), jnp.int32)

    gdn_attention.run_jax_gdn_attention_pooled_local(
        inputs["j_mixed_qkv"],
        inputs["j_b"],
        inputs["j_a"],
        inputs["recurrent_state"],
        inputs["j_conv_weight"],
        None,
        inputs["j_A_log"],
        inputs["j_dt_bias"],
        inputs["query_start_loc"],
        inputs["state_indices"],
        inputs["distribution"],
        inputs["seq_lens"],
        ro,
        ci,
        None,
        None,
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
    )

    assert seen["read_state_indices"] is None
    assert seen["read_offsets"] is ro
    assert seen["ckpt_indices"] is ci
    assert seen["decode_tile_size"] == 4

    with pytest.raises(NotImplementedError, match="VLLM_TPU_USE_TOKAMAX_GDN=1"):
        gdn_attention.run_jax_gdn_attention_pooled_local(
            inputs["j_mixed_qkv"],
            inputs["j_b"],
            inputs["j_a"],
            inputs["recurrent_state"],
            inputs["j_conv_weight"],
            None,
            inputs["j_A_log"],
            inputs["j_dt_bias"],
            inputs["query_start_loc"],
            inputs["state_indices"],
            inputs["distribution"],
            inputs["seq_lens"],
            ro,
            ci,
            jnp.array([0, 0, 3072, 0], jnp.int32),
            jnp.array([-1, -1, 5, -1], jnp.int32),
            n_kq=2,
            n_v=2,
            d_k=4,
            d_v=4,
            kernel_size=4,
            pool_block_tokens=4,
        )


def test_nonpooled_binds_tokamax_read_offsets_by_keyword(monkeypatch):
    """Non-pooled GDN path avoids aliasing read_offsets onto read_state_indices."""
    import types

    seen = {}

    def fake_tokamax_gdn(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_state_indices=None,
        read_offsets=None,
        ckpt_indices=None,
        **_kwargs,
    ):
        del qkv, b, a, conv_weight, conv_bias, a_log, dt_bias
        del query_start_loc, state_indices, distribution, seq_lens
        seen["read_state_indices_is_none"] = read_state_indices is None
        seen["read_offsets_is_none"] = read_offsets is None
        seen["ckpt_indices_is_none"] = ckpt_indices is None
        seen["decode_tile_size"] = _kwargs.get("decode_tile_size")
        return states, jnp.zeros((NUM_TOKENS, 8), jnp.bfloat16)

    fake_mod = types.SimpleNamespace(fused_conv1d_gdn=fake_tokamax_gdn)
    _patch_tokamax_wrapper(monkeypatch, fake_mod)
    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "1")
    monkeypatch.delenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", raising=False)

    gdn_attention.run_jax_gdn_attention(
        jnp.zeros((NUM_TOKENS, 16), jnp.bfloat16),
        jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        jnp.zeros((NUM_TOKENS, 2), jnp.bfloat16),
        jnp.zeros((6, 3, 16), jnp.float32),
        jnp.zeros((6, 2, 4, 4), jnp.float32),
        jnp.zeros((16, 1, 4), jnp.bfloat16),
        None,
        jnp.zeros((2,), jnp.float32),
        jnp.zeros((2,), jnp.float32),
        jnp.array([1, 2, 3, 0], jnp.int32),
        jnp.array([0, 1, 2, 8, 8], jnp.int32),
        jnp.array([2, 2, 3], jnp.int32),
        jnp.array([10, 20, 8191, 0], jnp.int32),
        slot_read_offsets=jnp.zeros((6,), jnp.int32),
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        mesh=_model_mesh(),
    )

    assert seen == {
        "read_state_indices_is_none": True,
        "read_offsets_is_none": False,
        "ckpt_indices_is_none": True,
        "decode_tile_size": 4,
    }


def test_tokamax_gdn_decode_tile_size_env_override(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "1")
    monkeypatch.delenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", raising=False)
    assert gdn_attention._gdn_decode_tile_kwargs() == {"decode_tile_size": 4}

    monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", "8")
    assert gdn_attention._gdn_decode_tile_kwargs() == {"decode_tile_size": 8}
    assert (
        gdn_attention._gdn_decode_tile_kwargs(use_tokamax=True, decode_tile_size=None)
        == {}
    )

    monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", "16")
    assert gdn_attention._gdn_decode_tile_kwargs() == {"decode_tile_size": 16}

    for auto_val in ("0", "auto", " AUTO "):
        monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", auto_val)
        assert gdn_attention._gdn_decode_tile_kwargs() == {}

    for bad_val in ("-1", "abc"):
        monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", bad_val)
        with pytest.raises(ValueError, match="VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE"):
            gdn_attention._gdn_decode_tile_kwargs()

    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "0")
    assert gdn_attention._gdn_decode_tile_kwargs() == {}


def test_explicit_tokamax_and_tile_override_env(monkeypatch):
    seen = {}

    def fake_tokamax_gdn(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        **kwargs,
    ):
        del qkv, b, a, conv_weight, conv_bias, a_log, dt_bias
        del query_start_loc, state_indices, distribution, seq_lens
        seen["decode_tile_size"] = kwargs.get("decode_tile_size")
        return states, jnp.zeros((NUM_TOKENS, 4), jnp.bfloat16)

    _patch_tokamax_wrapper(
        monkeypatch, types.SimpleNamespace(fused_conv1d_gdn=fake_tokamax_gdn)
    )
    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "0")
    monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", "8")

    inputs = _pooled_inputs()
    gdn_attention.run_jax_gdn_attention_pooled_local(
        inputs["j_mixed_qkv"],
        inputs["j_b"],
        inputs["j_a"],
        inputs["recurrent_state"],
        inputs["j_conv_weight"],
        None,
        inputs["j_A_log"],
        inputs["j_dt_bias"],
        inputs["query_start_loc"],
        inputs["state_indices"],
        inputs["distribution"],
        inputs["seq_lens"],
        n_kq=2,
        n_v=2,
        d_k=4,
        d_v=4,
        kernel_size=4,
        pool_block_tokens=4,
        use_tokamax=True,
        tokamax_decode_tile=16,
    )
    assert seen["decode_tile_size"] == 16


def test_pcp_tp_prefill_routes_to_tokamax_with_decode_tile_size(monkeypatch):
    seen = {}

    def fake_tokamax_gdn(
        qkv,
        b,
        a,
        states,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        **kwargs,
    ):
        del conv_weight, conv_bias, a_log, dt_bias
        del query_start_loc, state_indices, distribution, seq_lens
        seen["decode_tile_size"] = kwargs.get("decode_tile_size")
        seen["qkv_shape"] = qkv.shape
        return states, jnp.zeros((qkv.shape[0], 2 * 4), qkv.dtype)

    _patch_tokamax_wrapper(
        monkeypatch, types.SimpleNamespace(fused_conv1d_gdn=fake_tokamax_gdn)
    )
    monkeypatch.setattr(
        gdn_attention.pltpu,
        "get_tpu_info",
        lambda: types.SimpleNamespace(chip_version=pltpu.ChipVersion.TPU_7X),
    )
    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "1")
    monkeypatch.setenv("VLLM_TPU_TOKAMAX_GDN_DECODE_TILE_SIZE", "8")

    pcp_mesh = jax.sharding.Mesh(np.array([[jax.devices()[0]]]), ("pcp", "tp"))
    jax.make_jaxpr(
        lambda qkv, b, a, cs, rs, cw, al, dt, si, qsl, dist, sl: (
            gdn_attention.run_jax_gdn_attention_pcp_tp_prefill(
                qkv,
                b,
                a,
                cs,
                rs,
                cw,
                None,
                al,
                dt,
                si,
                qsl,
                dist,
                sl,
                n_kq=2,
                n_v=2,
                d_k=4,
                d_v=4,
                kernel_size=4,
                pcp_size=1,
                interleave_size=1,
                mesh=pcp_mesh,
            )
        )
    )(
        jnp.zeros((4, 24), jnp.bfloat16),
        jnp.zeros((4, 2), jnp.bfloat16),
        jnp.zeros((4, 2), jnp.bfloat16),
        jnp.zeros((4, 3, 24), jnp.float32),
        jnp.zeros((4, 2, 4, 4), jnp.float32),
        jnp.zeros((24, 1, 4), jnp.bfloat16),
        jnp.zeros((2,), jnp.float32),
        jnp.zeros((2,), jnp.float32),
        jnp.array([1, 2], jnp.int32),
        jnp.array([0, 4], jnp.int32),
        jnp.array([0, 1, 1], jnp.int32),
        jnp.array([4, 0], jnp.int32),
    )
    assert seen == {"decode_tile_size": 8, "qkv_shape": (4, 24)}


def test_real_tokamax_wrapper_signature_and_prefill_ckpt_rejection(monkeypatch):
    import inspect

    monkeypatch.setenv("VLLM_TPU_USE_TOKAMAX_GDN", "1")
    real_wrapper = gdn_attention._get_gdn_wrapper()
    params = inspect.signature(real_wrapper.fused_conv1d_gdn).parameters
    assert "decode_tile_size" in params
    assert "read_offsets" in params
    assert "ckpt_indices" in params

    inputs = _pooled_inputs()
    with pytest.raises(NotImplementedError, match="prefill_ckpt_offsets"):
        gdn_attention.run_jax_gdn_attention_pooled_local(
            inputs["j_mixed_qkv"],
            inputs["j_b"],
            inputs["j_a"],
            inputs["recurrent_state"],
            inputs["j_conv_weight"],
            None,
            inputs["j_A_log"],
            inputs["j_dt_bias"],
            inputs["query_start_loc"],
            inputs["state_indices"],
            inputs["distribution"],
            inputs["seq_lens"],
            None,
            None,
            jnp.array([0, 0], jnp.int32),
            jnp.array([1, 2], jnp.int32),
            n_kq=2,
            n_v=2,
            d_k=4,
            d_v=4,
            kernel_size=4,
            pool_block_tokens=4,
            use_tokamax=True,
        )
