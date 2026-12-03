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
"""TPU_MINIMAX_M3_S1_ATTN_OPROJ under TPU_MINIMAX_M3_FUSED_RESIDUAL_AR (the
c16 path): the armed layer forward with the attention program's o_proj
partial going through op_c (all-reduce + add + norm without op_b's matmul)
keeps the compiled region's placeholder lists of the op_b forward, at buckets
inside and above the S1 cap (tests/utils/placeholder_signature.py). The
attention stand-in reads the o_proj weight and scale inside attention when it
returns the partial, as the S1 program does."""

import pytest
import torch

from tests.models.minimax_m3 import test_residual_ar_placeholders as rp
from tests.utils.placeholder_signature import compare, trace_placeholders

S1_CAP = 16


class _S1Attn(rp._Attn):
    def forward(
        self,
        positions,
        hidden_states,
        index_reuse=None,
        project=True,
        qkv=None,
        o_proj_partial=False,
    ):
        heads = super().forward(positions, hidden_states, index_reuse, project, qkv)
        if o_proj_partial and heads.shape[0] <= S1_CAP:
            w, s = self.o_proj.weight, self.o_proj.weight_scale
            return (heads @ w.to(torch.bfloat16)) * s.to(torch.bfloat16)
        return heads


def _layers():
    layers = [rp._Layer(None), rp._Layer(None)]
    for layer in layers:
        old = layer.self_attn
        layer.self_attn = _S1Attn()
        layer.self_attn.load_state_dict(old.state_dict(), assign=True)
    return layers


def test_op_c_constructs(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    op_c = residual_ar._make_partial_op(rp._armed(rp._mesh()), rp.MAX_ROWS, 1e-6)
    assert "minimax_m3_residual_ar_c" in str(op_c)


def test_s1_oproj_keeps_residual_ar_placeholders(monkeypatch):
    from vllm_torchtpu.models.minimax_m3 import residual_ar

    num_tokens = tuple(t for t in rp.NUM_TOKENS) + (S1_CAP,)
    num_tokens = tuple(sorted(set(num_tokens)))
    assert any(t <= S1_CAP for t in num_tokens) and any(t > S1_CAP for t in num_tokens)
    layers = _layers()
    ops = rp._ops(monkeypatch)
    op_c = residual_ar._make_partial_op(rp._armed(rp._mesh()), rp.MAX_ROWS, 1e-6)
    traces = []
    for label, c in (("op_b", None), ("s1+op_c", op_c)):
        for layer in layers:
            layer._residual_ar_ops = ops
            layer._residual_ar_partial_op = c
        traces += trace_placeholders(rp._forward(layers), rp._args, num_tokens, label=label)
    problems = [p for p in (compare(traces[0], t) for t in traces[1:]) if p]
    assert not problems, "placeholder lists differ:\n" + "\n".join(problems)
