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
"""TPU test of IndexPool's projections op against the unfused PyTorch math:
three `[out, in]` linears and vLLM's RMSNorm of the token keys."""

import pytest
import torch

pytestmark = pytest.mark.tpu_test

EPS = 1e-6


def _proj(x, weight):
    return (x.float() @ weight.float().T).bfloat16()


def test_indexer_projections_op_matches_the_unfused_math():
    from vllm_torchtpu.models.hy_v4_flash.ops.attention import indexer_projections_op

    gen = torch.Generator().manual_seed(0)

    def randn(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).bfloat16()

    q_c, x = randn(40, 1024), randn(40, 3072)
    w_query = randn(2048, 1024, scale=1024**-0.5)
    w_head = randn(16, 3072, scale=3072**-0.5)
    w_key = randn(128, 3072, scale=3072**-0.5)
    key_norm = randn(128, scale=0.5) + 1

    args = (q_c, x, w_query, w_head, w_key, key_norm)
    got = indexer_projections_op(EPS)(*(a.to("tpu") for a in args))

    keys = _proj(x, w_key).float()
    keys = keys * torch.rsqrt(keys.square().mean(-1, keepdim=True) + EPS)
    # vLLM's rms_norm: the f32 result rounded to the weight's dtype first.
    keys = keys.bfloat16() * key_norm
    want = (_proj(q_c, w_query), _proj(x, w_head), keys)
    for got_part, want_part in zip(got, want):
        got_part = got_part.cpu()
        assert got_part.shape == want_part.shape
        assert got_part.dtype == torch.bfloat16
        torch.testing.assert_close(
            got_part.float(), want_part.float(), rtol=2.0**-7, atol=1e-6
        )
