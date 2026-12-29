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

import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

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
