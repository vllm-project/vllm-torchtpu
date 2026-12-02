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
"""TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS: the folded decode trace and the
plain trace of a bucket give the compiled region the same inputs
(tests/utils/placeholder_signature.py), as shape_variants needs to hand the
bucket between them. The fold reads o_proj's one weight (the DCP group's
blocks); a separate group-weight buffer read only by the folded trace moved
the inputs (served boot j-47046d58: ShapeSpecializationError at T 16), which
the check catches."""

import pytest
import torch
from torch import nn

pytest.importorskip("torch_tpu")

from tests.utils.placeholder_signature import compare, trace_placeholders  # noqa: E402

DCP, K, N, LIMIT = 4, 128, 256, 32


class _Layer(nn.Module):
    def __init__(self, separate_buffer: bool):
        super().__init__()
        self.o_proj = nn.Module()
        w = torch.zeros((DCP, K, N), dtype=torch.float8_e4m3fn, device="meta")
        self.o_proj.weight = nn.Parameter(w, requires_grad=False)
        self.o_proj.weight_scale = nn.Parameter(torch.ones(N, device="meta"), requires_grad=False)
        self.register_buffer("dcp_rank", torch.ones((1,), dtype=torch.int32, device="meta"))
        self.separate = separate_buffer
        if separate_buffer:  # the first version: its own [dcp, K, N] buffer
            self.o_proj.register_buffer("fold_w", w.clone(), persistent=False)

    def forward(self, attn):
        from vllm_torchtpu.models.minimax_m3 import sp_o_proj

        # The MSA op reads the DCP rank on every trace, ahead of o_proj.
        attn = attn + self.dcp_rank.to(attn.dtype) * 0
        if attn.shape[0] <= LIMIT:  # folded step: every group head's partials
            if self.separate:
                heads = attn.view(attn.shape[0], DCP, K).transpose(0, 1).contiguous()
                q, r = sp_o_proj._quantize_op(heads)
                return sp_o_proj._o_proj_e4m3_op(
                    q, r, self.o_proj.fold_w, self.o_proj.weight_scale
                )
            return sp_o_proj.fold_o_proj(self.o_proj, attn, DCP, self.dcp_rank)
        # Plain step: this rank's heads x its block (the served o_proj's reads).
        x = attn[:, :K]
        w = sp_o_proj.local_weight(self.o_proj).to(torch.bfloat16)
        return (x @ w) * self.o_proj.weight_scale.to(torch.bfloat16)


def _traces(monkeypatch, separate):
    import vllm.distributed as dist

    monkeypatch.setattr(dist, "tensor_model_parallel_all_reduce", lambda x: x)
    layer = _Layer(separate)

    def make_args(t):
        return (torch.ones((t, DCP * K), dtype=torch.bfloat16, device="meta"),)

    return trace_placeholders(layer, make_args, (16, 64))


def test_fold_keeps_the_subgraph_inputs(monkeypatch):
    folded, plain = _traces(monkeypatch, separate=False)
    assert compare(folded, plain) is None, compare(folded, plain)


def test_separate_fold_buffer_is_caught(monkeypatch):
    folded, plain = _traces(monkeypatch, separate=True)
    assert compare(folded, plain) is not None


@pytest.mark.parametrize("tp", [4, 8])
def test_fold_reads_the_group_blocks_in_member_order(tp):
    """`prepare`'s rotated weight (the group's blocks, or a replicated
    weight's TP blocks) and `fold_o_proj`'s index give members 0..dcp-1."""
    blocks = torch.arange(tp).view(tp, 1, 1).float()  # block j: TP rank j's
    for rank in range(tp):
        group, dcp_rank = divmod(rank, DCP)
        want = blocks[group * DCP : (group + 1) * DCP]
        for w in (
            torch.roll(want, -dcp_rank, dims=0),  # the fold's own weight
            torch.roll(blocks, -rank, dims=0),  # "replicate"
        ):
            order = torch.arange(DCP, dtype=torch.int32) - torch.tensor([dcp_rank])
            got = torch.index_select(w, 0, torch.remainder(order, w.shape[0]))
            assert torch.equal(got, want), (tp, rank)
