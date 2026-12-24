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
"""TPU_DSPARK_DRAFT_MLP_COL_CHUNKS: a draft MLP linear re-stored as column
blocks gives the same output as its plain ``x @ weight``, keeps the weight's
bytes (no copy left behind), refuses weights it cannot split, and traces
under Dynamo fullgraph with the same placeholder lists at every token count
(tests/utils/placeholder_signature.py)."""

import pytest
import torch
from torch import nn

from tests.utils.placeholder_signature import assert_same_placeholders
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.models.minimax_m3 import dspark


class _PlainMethod:
    def apply(self, layer, x, bias=None):
        return torch.matmul(x, layer.weight)

    def marker(self):
        return "inner"


def _linear(n_in, n_out, seed=0, dtype=torch.bfloat16):
    lin = nn.Module()
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n_in, n_out, generator=g).to(dtype)
    lin.weight = nn.Parameter(w, requires_grad=False)
    lin.bias = None
    lin.quant_method = _PlainMethod()
    setattr(lin, WEIGHT_FLIPPED_ATTR, True)
    return lin


@pytest.mark.parametrize("chunks", [2, 4])
@pytest.mark.parametrize("rows", [8, 24, 40])
def test_column_blocks_match_plain_matmul(chunks, rows):
    lin = _linear(256, 1024)
    x = torch.randn(rows, 256, generator=torch.Generator().manual_seed(1)).to(
        torch.bfloat16
    )
    ref = torch.matmul(x, lin.weight)
    plain = lin.weight.detach().clone()
    assert dspark._split_columns(lin, chunks)
    assert tuple(lin.weight.shape) == (chunks, 256, 1024 // chunks)
    for i in range(chunks):
        cols = slice(i * 1024 // chunks, (i + 1) * 1024 // chunks)
        assert torch.equal(lin.weight[i], plain[:, cols])
    out = lin.quant_method.apply(lin, x)
    assert out.dtype == ref.dtype and torch.equal(out, ref)
    # Other attributes still reach the wrapped method.
    assert lin.quant_method.marker() == "inner"


@pytest.mark.parametrize("chunks", [2, 4])
def test_separate_column_blocks_match_plain_matmul(chunks):
    """TPU_DSPARK_DRAFT_MLP_BLOCK_PARAMS: one parameter per block, the plain
    weight gone; on CPU the apply is the plain matmul's exact columns."""
    lin = _linear(256, 1024)
    x = torch.randn(24, 256, generator=torch.Generator().manual_seed(1)).to(
        torch.bfloat16
    )
    ref = torch.matmul(x, lin.weight)
    plain = lin.weight.detach().clone()
    assert dspark._split_columns(lin, chunks, separate=True)
    assert "weight" not in dict(lin.named_parameters())
    names = [n for n, _ in lin.named_parameters()]
    assert names == [f"weight_blocks.{i}" for i in range(chunks)]
    cols = 1024 // chunks
    for i, block in enumerate(lin.weight_blocks):
        assert block.is_contiguous() and not block.requires_grad
        assert torch.equal(block, plain[:, i * cols : (i + 1) * cols])
    out = lin.quant_method.apply(lin, x)
    assert torch.equal(out, ref)
    # No plain weight left for the readers of one (e.g. the draft stage's arm).
    assert dspark._flipped_weight(lin, torch.bfloat16) is None


@pytest.mark.parametrize("separate", [False, True])
def test_matrix_weight_joins_the_column_blocks(separate):
    """The draft stage's arm reads each MLP linear's whole [n_in, n_out]
    matrix back from either column-block storage."""
    lin = _linear(256, 1024)
    plain = lin.weight.detach().clone()
    assert torch.equal(dspark.matrix_weight(lin, torch.bfloat16), plain)
    assert dspark._split_columns(lin, 2, separate=separate)
    joined = dspark.matrix_weight(lin, torch.bfloat16)
    assert joined.shape == plain.shape and torch.equal(joined, plain)
    assert dspark.matrix_weight(lin, torch.float32) is None


def test_refuses_unsplittable_weights():
    odd = _linear(256, 640)  # 640 / 2 = 320, not a 128-lane block
    assert not dspark._split_columns(odd, 2)
    assert odd.weight.shape == (256, 640)
    fp32 = _linear(256, 1024, dtype=torch.float32)
    assert not dspark._split_columns(fp32, 2)
    scaled = _linear(256, 1024)
    scaled.weight_scale = nn.Parameter(torch.ones(1024), requires_grad=False)
    assert not dspark._split_columns(scaled, 2)
    unflipped = _linear(256, 1024)
    setattr(unflipped, WEIGHT_FLIPPED_ATTR, False)
    assert not dspark._split_columns(unflipped, 2)


def test_flag_off_leaves_the_proposer_model_alone(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "TPU_DSPARK_DRAFT_MLP_COL_CHUNKS", 0)
    model = nn.Module()
    model.layers = nn.ModuleList()
    assert dspark.MiniMaxM3DSparkModel.split_mlp_columns(model, 0) == 0
    assert dspark.MiniMaxM3DSparkModel.split_mlp_columns(model, 1) == 0


def test_column_blocks_keep_placeholders():
    """Dynamo fullgraph over the split apply: one placeholder list for every
    token count, as the shape-variant warmup requires. (Off vs on differ by
    design in the weight's shape: the flag re-lays the weight at load, once
    per process, so no executable is shared between the two.)"""
    lin = _linear(256, 1024)
    assert dspark._split_columns(lin, 2)
    lin_ref = _linear(256, 1024)

    def split_fn(x):
        return lin.quant_method.apply(lin, x)

    def plain_fn(x):
        return lin_ref.quant_method.apply(lin_ref, x)

    def make_args(t):
        return (torch.ones(t, 256, dtype=torch.bfloat16),)

    lin_sep = _linear(256, 1024)
    assert dspark._split_columns(lin_sep, 2, separate=True)

    def separate_fn(x):
        return lin_sep.quant_method.apply(lin_sep, x)

    assert_same_placeholders({"split": split_fn}, make_args, num_tokens=(8, 24, 40))
    assert_same_placeholders(
        {"separate": separate_fn}, make_args, num_tokens=(8, 24, 40)
    )
    assert_same_placeholders({"plain": plain_fn}, make_args, num_tokens=(8, 24, 40))
