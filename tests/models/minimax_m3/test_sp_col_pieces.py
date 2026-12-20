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
"""model.py with TPU_MINIMAX_M3_MOE_RS_COL_PIECES on CPU: the MoE output's
reduce-scattered column blocks reach the next attention norm unjoined and
give the joined chain's bits on every path. The fused norm ops run their JAX
bodies in interpret mode; gathers are the identity (one rank)."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("torch_tpu")

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import model as mm  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import sp_norm  # noqa: E402

S, H, BLOCKS = 128, 1024, 4
EPS = 1e-6
_JNP = {torch.bfloat16: jnp.bfloat16, torch.float32: jnp.float32}


def _jnp(t):
    return jnp.asarray(t.float().numpy()).astype(_JNP[t.dtype])


def _torch(a):
    if a.dtype == jnp.float8_e4m3fn:  # compared bit for bit
        return torch.from_numpy(np.asarray(a).view(np.uint8).copy())
    out = torch.from_numpy(np.asarray(a.astype(jnp.float32)).copy())
    return out.to(torch.bfloat16) if a.dtype == jnp.bfloat16 else out


def _op(blocks, **outputs):
    def op(shard, update, weight):
        update = [_jnp(u) for u in update] if blocks else _jnp(update)
        out = sp_norm.add_norm_quant(
            _jnp(shard), update, _jnp(weight), eps=EPS, interpret=True, **outputs
        )
        return tuple(_torch(o) for o in out)

    return op


def _layer():
    layer = mm.MiniMaxM3DecoderLayer.__new__(mm.MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    norm = nn.Module()
    norm.weight = nn.Parameter(
        (torch.randn(H, generator=torch.Generator().manual_seed(0)) * 0.1).to(
            torch.bfloat16
        ),
        requires_grad=False,
    )
    layer.input_layernorm = norm
    layer._add_norm_rows = _op(False, res=False)
    layer._add_res = _op(False, rows=False)
    layer._add_norm_rows_blocks = _op(True, res=False)
    layer._add_res_blocks = _op(True, rows=False)
    return layer


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_FUSED_NORM", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MOE_RS_COL_PIECES", True, raising=False)
    monkeypatch.setattr(mm, "_gather_rows_e4m3", lambda q, scale: (q, scale))
    monkeypatch.setattr(mm, "tensor_model_parallel_all_gather", lambda x, dim: x)


def _inputs(seed):
    gen = torch.Generator().manual_seed(seed)
    shard = (torch.randn(S, H, generator=gen) * 3).to(torch.bfloat16)
    update = torch.randn(S, H, generator=gen).to(torch.bfloat16)
    return shard, update, tuple(update.chunk(BLOCKS, dim=1))


@pytest.mark.parametrize("fp8", [True, False])
def test_attention_norm_reads_blocks(env, fp8):
    """The attention norm's fused rows + residual ops (fp8) read the blocks
    in place; the unfused path (no fp8) joins them first: same bits."""
    shard, update, blocks = _inputs(1)
    layer = _layer()
    norm = layer.input_layernorm
    if not fp8:  # the unfused path's norm: any row-local function
        norm = lambda x: (x.float() * 0.5).to(x.dtype)  # noqa: E731

    def flat(out):
        res, gathered = out
        return [res, *gathered] if isinstance(gathered, tuple) else [res, gathered]

    want = flat(layer._norm_gather(norm, shard, update, fp8, True))
    got = flat(layer._norm_gather(norm, shard, blocks, fp8, True))
    assert len(got) == (3 if fp8 else 2)
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=0, atol=0)


def test_blocks_reach_the_block_ops(env):
    """With blocks, the plain ops are never called (no join in HBM)."""
    shard, _, blocks = _inputs(2)
    layer = _layer()
    layer._add_norm_rows = layer._add_res = None
    layer._norm_gather(layer.input_layernorm, shard, blocks, True, True)


def test_reduce_scatter_col_blocks(env, monkeypatch):
    monkeypatch.setattr(mm, "_reduce_scatter_rows", lambda b: b * 2)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MOE_RS_PAIR_BLOCKS", 0, raising=False)
    monkeypatch.setattr(mm, "get_tp_group", lambda: types.SimpleNamespace(ranks=[0]))
    x = torch.randn(S, H).to(torch.bfloat16)
    blocks = mm._reduce_scatter_col_blocks(x, BLOCKS)
    assert isinstance(blocks, tuple) and len(blocks) == BLOCKS
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MOE_RS_COL_PIECES", False)
    joined = mm._reduce_scatter_col_blocks(x, BLOCKS)
    torch.testing.assert_close(mm._joined(blocks), joined, rtol=0, atol=0)
    assert isinstance(mm._reduce_scatter_col_blocks(x, 1), torch.Tensor)
