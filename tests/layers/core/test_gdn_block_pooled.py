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
"""run_jax_gdn_block_pooled splits the fused projection output, runs the
pooled GDN kernel entry and applies the gated norm (in the kernel when the
projection output is handed over raw).

The kernel entry is replaced by a stand-in, so these run on CPU with a
one-device mesh.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.model_executor.layers.layernorm import RMSNormGated

from vllm_torchtpu.layers.core import gdn_attention

T, N_KQ, N_V, D = 8, 1, 2, 4
QKV = 2 * N_KQ * D + N_V * D
WIDTH = QKV + N_V * D + 2 * N_V + 4  # q | k | v | z | b | a | zero pad
EPS = 1e-6


def _operands(seed=0):
    rng = np.random.default_rng(seed)
    return dict(
        j_mixed_qkvzba=jnp.asarray(rng.standard_normal((T, WIDTH)), jnp.bfloat16),
        recurrent_state=jnp.zeros((6, 4, 2, 8), jnp.bfloat16),
        j_conv_weight_t=jnp.zeros((4, 1, QKV), jnp.float32),
        j_conv_bias=None,
        j_A_log=jnp.zeros((N_V,), jnp.float32),
        j_dt_bias=jnp.zeros((N_V,), jnp.float32),
        j_norm_weight=jnp.asarray(1 + 0.1 * rng.standard_normal(D), jnp.bfloat16),
        state_indices=jnp.array([1, 2, 3, 0], jnp.int32),
        query_start_loc=jnp.array([0, 1, 2, 8, 8], jnp.int32),
        distribution=jnp.array([2, 2, 3], jnp.int32),
        seq_lens=jnp.array([10, 20, 8191, 0], jnp.int32),
    )


def _stub_kernel_entry(monkeypatch, core):
    """Replace the pooled kernel entry; returns what it was called with."""
    seen = {}

    def fake_local(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return args[3], core

    monkeypatch.setattr(gdn_attention, "run_jax_gdn_attention_pooled_local", fake_local)
    return seen


def _run(monkeypatch, core, **extra):
    seen = _stub_kernel_entry(monkeypatch, core)
    ops = _operands()
    _, out = gdn_attention.run_jax_gdn_block_pooled(
        **ops,
        **extra,
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=4,
        pool_block_tokens=4,
        mesh=Mesh(np.asarray(jax.devices()[:1]), ("model",)),
        norm_eps=EPS,
    )
    return ops, seen, out


def test_block_splits_the_projection_and_norms_the_kernel_output(monkeypatch):
    core = jnp.asarray(
        np.random.default_rng(1).standard_normal((T, N_V * D)), jnp.bfloat16
    )
    seen = {}

    def fake_local(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return args[3], core

    monkeypatch.setattr(gdn_attention, "run_jax_gdn_attention_pooled_local", fake_local)
    ops = _operands()
    _, out = gdn_attention.run_jax_gdn_block_pooled_local(
        ops["j_mixed_qkvzba"],
        ops["recurrent_state"],
        ops["j_conv_weight_t"],
        None,
        ops["j_A_log"],
        ops["j_dt_bias"],
        ops["j_norm_weight"],
        ops["query_start_loc"],
        ops["state_indices"],
        ops["distribution"],
        ops["seq_lens"],
        n_kq=N_KQ,
        n_v=N_V,
        d_k=D,
        d_v=D,
        kernel_size=4,
        pool_block_tokens=4,
        norm_eps=EPS,
    )

    x = np.asarray(ops["j_mixed_qkvzba"], np.float32)
    qkv, b, a = (np.asarray(v, np.float32) for v in seen["args"][:3])
    np.testing.assert_array_equal(qkv, x[:, :QKV])
    np.testing.assert_array_equal(b, x[:, QKV + N_V * D : QKV + N_V * D + N_V])
    np.testing.assert_array_equal(
        a, x[:, QKV + N_V * D + N_V : QKV + N_V * D + 2 * N_V]
    )
    assert seen["kwargs"]["conv_weight_transposed"]
    assert seen["kwargs"]["raw_ba_column"] is None
    assert not seen["kwargs"]["single_launch"]
    assert seen["kwargs"]["norm_eps"] is None
    assert out.shape == (T, N_V * D) and out.dtype == jnp.bfloat16

    ref = RMSNormGated.forward_static(
        torch.tensor(np.asarray(core, np.float32)).to(torch.bfloat16).view(T, N_V, D),
        torch.tensor(x[:, QKV : QKV + N_V * D]).to(torch.bfloat16).view(T, N_V, D),
        torch.tensor(np.asarray(ops["j_norm_weight"], np.float32)).to(torch.bfloat16),
        EPS,
        torch.bfloat16,
        norm_before_gate=True,
        activation="silu",
    )
    # Bit equality with torch_tpu's lowering is checked on TPU; XLA:CPU and
    # torch CPU round the transcendental ops differently.
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        ref.float().reshape(T, N_V * D).numpy(),
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize("with_ckpt", [False, True])
def test_block_forwards_the_optional_sequence_operands(monkeypatch, with_ckpt):
    core = jnp.zeros((T, N_V * D), jnp.bfloat16)
    extra = dict(
        slot_read_offsets=jnp.zeros((6,), jnp.int32),
        ckpt_indices=jnp.zeros((4, 2), jnp.int32),
    )
    if with_ckpt:
        extra.update(
            prefill_ckpt_offsets=jnp.array([0, 0, 3, 0], jnp.int32),
            prefill_ckpt_indices=jnp.array([-1, -1, 5, -1], jnp.int32),
        )
    _, seen, _ = _run(monkeypatch, core, **extra)
    # 12 required operands, read_offsets, ckpt_indices, then the checkpoint pair.
    is_none = [arg is None for arg in seen["args"]]
    assert len(is_none) == 16
    assert is_none[12:] == [False, False] + [not with_ckpt] * 2


def test_block_hands_a_tile_aligned_projection_output_over_raw(monkeypatch):
    n_v, d, tokens = 2, 128, 16  # 16 rows: one bfloat16 HBM row tile
    z_end = 2 * d + 2 * n_v * d  # q | k | v | z, a whole number of lane tiles
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.standard_normal((tokens, z_end + 128)), jnp.bfloat16)
    core = jnp.asarray(rng.standard_normal((tokens, n_v * d)), jnp.bfloat16)
    seen = _stub_kernel_entry(monkeypatch, core)
    ops = _operands()
    norm_weight = jnp.ones((d,), jnp.bfloat16)
    _, out = gdn_attention.run_jax_gdn_block_pooled_local(
        x,
        ops["recurrent_state"],
        jnp.zeros((4, 1, 2 * d + n_v * d), jnp.float32),
        None,
        ops["j_A_log"],
        ops["j_dt_bias"],
        norm_weight,
        ops["query_start_loc"],
        ops["state_indices"],
        ops["distribution"],
        ops["seq_lens"],
        n_kq=1,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=4,
        pool_block_tokens=4,
        norm_eps=EPS,
    )
    qkv, b, a = seen["args"][:3]
    assert qkv is x and b is x and a is x
    assert seen["kwargs"]["raw_ba_column"] == z_end
    assert seen["kwargs"]["single_launch"]
    # The kernel applies the gated norm, reading z from the raw output.
    assert seen["kwargs"]["norm_weight"] is norm_weight
    assert seen["kwargs"]["norm_eps"] == EPS
    np.testing.assert_array_equal(np.asarray(out), np.asarray(core))


def _raw_block_operands(tokens):
    """A tile-aligned projection output (raw inputs) with 2 value heads of 128."""
    n_v, d = 2, 128
    z_end = 2 * d + 2 * n_v * d
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((tokens, z_end + 128)), jnp.bfloat16)
    ops = _operands()
    args = (
        x,
        ops["recurrent_state"],
        jnp.zeros((4, 1, 2 * d + n_v * d), jnp.float32),
        None,
        ops["j_A_log"],
        ops["j_dt_bias"],
        jnp.ones((d,), jnp.bfloat16),
        ops["query_start_loc"],
        ops["state_indices"],
        ops["distribution"],
        ops["seq_lens"],
        None,
        None,
        None,
        None,
    )
    kw = dict(n_kq=1, n_v=n_v, d_k=d, d_v=d, kernel_size=4, pool_block_tokens=4)
    w_out = jnp.zeros((n_v * d, 512), jnp.float8_e4m3fn)
    s_out = jnp.ones((1, 1, 1, 512), jnp.float32)
    return args, kw, w_out, s_out


def test_block_hands_out_proj_to_a_single_launch(monkeypatch):
    args, kw, w_out, s_out = _raw_block_operands(tokens=16)
    product = jnp.ones((16, 512), jnp.bfloat16)
    seen = _stub_kernel_entry(monkeypatch, product)
    monkeypatch.setattr(
        gdn_attention, "gmm_v2", lambda **_: pytest.fail("gmm_v2 after the kernel")
    )
    # The kernel's own check reads the TPU's info (tests/kernels/gdn/v3).
    monkeypatch.setattr(
        gdn_attention.gdn_v3_wrapper,
        "out_proj_epilogue_supported",
        lambda m, k, n: True,
    )
    _, out = gdn_attention.run_jax_gdn_block_pooled_local(
        *args, w_out, s_out, **kw, norm_eps=EPS
    )
    assert seen["kwargs"]["single_launch"]
    assert seen["kwargs"]["out_proj_weight"] is w_out
    assert seen["kwargs"]["out_proj_scale"] is s_out
    assert out is product


def test_block_runs_out_proj_after_a_split_launch(monkeypatch):
    # 256 rows: past the single-launch buckets, so the kernel returns the
    # normed rows and gmm_v2 (quantized_matmul's blockwise call) applies out_proj.
    args, kw, w_out, s_out = _raw_block_operands(tokens=256)
    normed = jnp.ones((256, 2 * 128), jnp.bfloat16)
    seen = _stub_kernel_entry(monkeypatch, normed)
    calls = {}

    def fake_gmm(**kwargs):
        calls.update(kwargs)
        return jnp.zeros((256, 512), jnp.bfloat16)

    monkeypatch.setattr(gdn_attention, "gmm_v2", fake_gmm)
    _, out = gdn_attention.run_jax_gdn_block_pooled_local(
        *args, w_out, s_out, **kw, norm_eps=EPS
    )
    assert not seen["kwargs"]["single_launch"]
    assert seen["kwargs"]["out_proj_weight"] is None
    assert calls["lhs"] is normed
    assert calls["rhs"].shape == (1, *w_out.shape)
    assert calls["rhs_scale"] is s_out
    assert calls["maybe_quantize_lhs"] and calls["zero_initialize"]
    assert out.shape == (256, 512)
