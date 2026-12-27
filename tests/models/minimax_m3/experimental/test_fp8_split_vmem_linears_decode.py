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
"""fp8_split_vmem_linears at the c48/c64 decode buckets (256-512
rows, TP8 shapes): the plan the decode config uses, which buckets fit the
32 MiB VMEM limit, and the VMEM-weight dot against the XLA split there."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import fp8_split
from vllm_torchtpu.models.minimax_m3.experimental.kernels import e4m3_dot
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan

# The decode config: o_proj at the 256-row bucket, the shared expert's
# down_proj at 256-384 rows (the TP8 calls that fit 32 MiB there).
SPEC = "o_proj@256-256,shared_experts.down_proj@256-384"
_ATTN, _SHARED = "model.layers.5.self_attn.", "model.layers.5.block_sparse_moe.shared_experts."
# TP8 per-rank (K, N) of MiniMax-M3.1-Flash's split-e4m3 linears.
TP8 = {"qkv_proj": (6144, 1536), "o_proj": (1024, 6144),
       "gate_up_proj": (6144, 768), "down_proj": (384, 6144)}
DECODE_BUCKETS = (256, 288, 320, 352, 384, 448, 480, 512)


class _Linear(torch.nn.Module):
    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix


def _fits(rows, k, n):
    return e4m3_dot.vmem_limit_bytes(rows, k, n) <= e4m3_dot.MAX_VMEM_LIMIT


@pytest.mark.parametrize("name,rows,want", [
    ("qkv_proj", 256, False), ("o_proj", 256, True), ("o_proj", 288, False),
    ("gate_up_proj", 256, False), ("down_proj", 384, True), ("down_proj", 448, False)])
def test_vmem_limit_at_decode_buckets(name, rows, want):
    assert _fits(rows, *TP8[name]) == want


@pytest.mark.parametrize("qkv_flag", [False, True])
@pytest.mark.parametrize("prefix,want", [
    (_ATTN + "o_proj", "256-256"),
    (_SHARED + "down_proj", "256-384"),
    (_SHARED + "gate_up_proj", ""),
    ("model.layers.1.mlp.down_proj", ""),  # the dense MLP keeps the XLA split
])
def test_decode_plan(monkeypatch, qkv_flag, prefix, want):
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    model_plan.pin_value("fp8_split_qkv_vmem", qkv_flag, monkeypatch)
    model_plan.pin_value("fp8_split_vmem_linears", SPEC, monkeypatch)
    assert quant._kernel_plan(_Linear(prefix)) == want


@pytest.mark.parametrize("rows", DECODE_BUCKETS)
@pytest.mark.parametrize("name,plan", [("o_proj", "256-256"), ("down_proj", "256-384")])
def test_decode_dispatch(monkeypatch, rows, name, plan):
    """Every decode bucket takes the VMEM dot exactly where the plan holds it
    and the call fits; the others keep the XLA split (bf16 as configured)."""
    from vllm_torchtpu.models.minimax_m3.experimental import quant

    k, n = TP8[name]
    lo, hi = map(int, plan.split("-"))
    want = "vmem" if lo <= rows <= hi and _fits(rows, k, n) else "xla"
    took = []
    monkeypatch.setattr(quant, "split_e4m3_dot_matmul",
                        lambda x, w, s, dot: took.append("vmem") or jnp.zeros((rows, n), x.dtype))
    monkeypatch.setattr(quant, "split_e4m3_matmul",
                        lambda x, w, s, bf16: took.append(("xla", bf16)) or jnp.zeros((rows, n), x.dtype))
    x = jax.ShapeDtypeStruct((rows, k), jnp.bfloat16)
    quant._planned_split_matmul(jnp.zeros(x.shape, x.dtype), jnp.zeros((k, n), jnp.float8_e4m3fn),
                                jnp.ones((n,), jnp.bfloat16), plan, True)
    assert took == (["vmem"] if want == "vmem" else [("xla", True)])


def _interpret_split_dot(x, s, w):
    rows, k = x.shape
    n = w.shape[1]
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(
        e4m3_dot._kernel, in_specs=[vmem, vmem, vmem], out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32), interpret=True,
    )(x, s.reshape(rows), w)


def _case(rows, k, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    x[:, rng.choice(k, max(1, k // 64), replace=False)] *= 40.0
    x = jnp.asarray(x, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    s = jnp.asarray(2.0 ** rng.integers(-8, -3, n), jnp.bfloat16)
    return x, w, s


@pytest.mark.parametrize("name,rows", [("o_proj", 256), ("down_proj", 256), ("down_proj", 384)])
def test_vmem_dot_matches_xla_split_at_decode_shapes(name, rows):
    """The planned calls' kernel forms the f32 split's e4m3 terms: same bits
    as the default XLA split, and within bf16 rounding of an f64 oracle."""
    k, n = TP8[name]
    x, w, s = _case(rows, k, n, rows + k)
    got = fp8_split.split_e4m3_dot_matmul(x, w, s, _interpret_split_dot)
    want = fp8_split.split_e4m3_matmul(x, w, s)
    np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(want.astype(jnp.float32)))
    ref = (np.asarray(x, np.float64) @ np.asarray(w, np.float64)) * np.asarray(s, np.float64)
    rel = np.linalg.norm(np.asarray(got, np.float64) - ref) / np.linalg.norm(ref)
    assert rel < 4e-3, rel
