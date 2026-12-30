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
"""The torch op of the fused q/k norm + RoPE kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from tests.kernels.fused_attn_proj import test_qk_norm_rope as kernel_test
from vllm_torchtpu.layers.adapter.qk_norm_rope import build_qk_norm_rope_op


def test_op_is_cached_per_shape():
    op = build_qk_norm_rope_op(2, 1, 256, 1e-6)
    assert build_qk_norm_rope_op(2, 1, 256, 1e-6) is op
    assert build_qk_norm_rope_op(2, 1, 128, 1e-6) is not op


def test_fake_binds_the_token_count_to_the_rope_rows():
    """A bucket compile traces the activations' token count as a fresh symbol
    and the cos/sin rows (gathered at concrete positions) as a number; the op
    must bind the two, or the symbol reaches a collective's buffer shape."""
    op = build_qk_norm_rope_op(2, 1, 256, 1e-6)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        tokens = shape_env.create_symintnode(
            shape_env.create_symbol(64, ConstantSource("tokens")), hint=64
        )
        qkv = torch.empty(tokens, 6 * 256, dtype=torch.bfloat16)
        norm_w = torch.empty(1, 256)
        cos_sin = torch.empty(64, 64, dtype=torch.bfloat16)
        q, k, gate = op(qkv, norm_w, norm_w, cos_sin)

    assert shape_env.replace(tokens.node.expr) == 64
    assert (q.shape, k.shape, gate.shape) == ((64, 2, 256), (64, 256), (64, 512))


def test_quantized_op_returns_fp8_k_and_v():
    op = build_qk_norm_rope_op(2, 1, 256, 1e-6, torch.float8_e4m3fn)
    assert op is not build_qk_norm_rope_op(2, 1, 256, 1e-6)
    with FakeTensorMode():
        qkv = torch.empty(64, 6 * 256, dtype=torch.bfloat16)
        norm_w = torch.empty(1, 256)
        cos_sin = torch.empty(64, 64, dtype=torch.bfloat16)
        q, k, v, gate = op(qkv, norm_w, norm_w, cos_sin, torch.ones(2))
    assert (k.dtype, v.dtype) == (torch.float8_e4m3fn, torch.float8_e4m3fn)
    assert (q.shape, k.shape, v.shape, gate.shape) == (
        (64, 2, 256),
        (64, 256),
        (64, 256),
        (64, 512),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn])
def test_op_matches_reference_eager_and_compiled_on_tpu(kv_dtype):
    """Run build_qk_norm_rope_op on real TPU tensors (eagerly and under
    torch.compile) against the unfused reference."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    num_tokens, hq, hkv, d, rot = 64, 2, 1, 256, 64
    scales = (0.37, 2.5)
    qkv, (q_w, k_w), cos_sin = kernel_test._inputs(num_tokens, hq, hkv, d, rot)
    if kv_dtype is not None:
        qkv = qkv * jnp.asarray(64.0, jnp.bfloat16)

    q_ref, k_ref, gate_ref = jax.jit(kernel_test._reference, static_argnums=(4, 5, 6))(
        qkv, q_w, k_w, cos_sin, hq, hkv, d
    )
    if kv_dtype is None:
        expected = (("q", q_ref), ("k", k_ref), ("gate", gate_ref))
    else:

        def quantize(x, scale):
            x = jnp.clip(x.astype(jnp.float32) / jnp.float32(scale), -448.0, 448.0)
            return x.astype(jnp.float8_e4m3fn)

        v = qkv[:, (2 * hq + hkv) * d :]
        expected = (
            ("q", q_ref),
            ("k", quantize(k_ref, scales[0])),
            ("v", quantize(v, scales[1])),
            ("gate", gate_ref),
        )

    def to_tpu_bf16(arr):
        return (
            torch.from_numpy(np.asarray(arr.astype(jnp.float32)))
            .to(torch.bfloat16)
            .to("tpu")
        )

    qkv_t = to_tpu_bf16(qkv)
    qw_t = (torch.from_numpy(np.asarray(q_w.astype(jnp.float32))).view(1, d) + 1.0).to(
        "tpu"
    )
    kw_t = (torch.from_numpy(np.asarray(k_w.astype(jnp.float32))).view(1, d) + 1.0).to(
        "tpu"
    )
    cs_t = to_tpu_bf16(cos_sin)

    op = build_qk_norm_rope_op(hq, hkv, d, kernel_test.EPS, kv_dtype)
    args: tuple[torch.Tensor, ...] = (qkv_t, qw_t, kw_t, cs_t)
    if kv_dtype is not None:
        args = (*args, torch.tensor(scales, dtype=torch.float32, device="tpu"))

    compiled_op = torch.compile(lambda *xs: op(*xs), backend="eager", fullgraph=True)
    with torch.no_grad():
        eager_out = op(*args)
        compiled_out = compiled_op(*args)

    for mode, got in (("eager", eager_out), ("compiled", compiled_out)):
        for g, (name, want) in zip(got, expected, strict=True):
            g_np = g.cpu().to(torch.float32).numpy()
            w_np = np.asarray(want.astype(jnp.float32))
            np.testing.assert_array_equal(g_np, w_np, err_msg=f"{mode}:{name}")
