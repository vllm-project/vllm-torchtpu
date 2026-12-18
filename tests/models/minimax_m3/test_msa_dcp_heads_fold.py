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
"""TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS (the DCP heads-merge folded into
o_proj's TP all-reduce):

- the DCP attention's unmerged partials, summed over a 4-rank mesh of 8 CPU
  devices (Pallas interpret, a subprocess), match the reduce-scatter merge;
  the flag's routing in `attend_and_merge` (off: the same bits); a dropped
  rank's partial is caught;
- the fold's o_proj math (`sp_o_proj._o_proj_e4m3` on each rank's partials of
  the group's heads, summed) matches o_proj of the merged heads;
- the op over several KV heads traces under Dynamo (fullgraph, meta tensors)
  with the folded output shape its fake declares."""

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp4_heads_fold_spmd.py")
FOLD_ENV = "TPU_MINIMAX_M3_DCP_HEADS_FOLD_MAX_TOKENS"


def _run(*argv, timeout=3000):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=8",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
    )
    env.pop(FOLD_ENV, None)
    res = subprocess.run(
        [sys.executable, _WORKER, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize(
    "ctx,pad,modes",
    [
        ("1500,1800,2100", "8", "route,mutate"),  # T 32: 3 requests + padding rows
        ("2600", "0", "route"),  # T 8: one request
    ],
)
def test_fold_partials_sum_to_merge(ctx, pad, modes):
    _run(ctx, pad, modes)


def test_fold_o_proj_matches_merged_o_proj():
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3 import sp_o_proj

    rng = np.random.default_rng(0)
    dcp, tokens, k_tp, n = 4, 16, 256, 384
    # Each rank's weighted partials of the group's dcp * k_tp head columns.
    parts = rng.standard_normal((dcp, tokens, dcp * k_tp)).astype(np.float32) * 0.1
    merged = parts.sum(axis=0)  # what the reduce-scatter + o_proj input sees
    w = jnp.asarray(rng.standard_normal((dcp, k_tp, n)) * 0.05, jnp.float32).astype(
        jnp.float8_e4m3fn
    )
    s = jnp.asarray(np.full((n,), 0.5, np.float32))

    def o_proj(x):  # x [T, dcp * k_tp] -> bf16 [T, n] via the fold's e4m3 path
        heads = jnp.asarray(x, jnp.bfloat16).reshape(tokens, dcp, k_tp).transpose(1, 0, 2)
        q, r = sp_o_proj._quantize_rows_pow2_xla(heads)
        return np.asarray(sp_o_proj._o_proj_e4m3(q, r, w, s).astype(jnp.float32))

    folded = sum(o_proj(parts[r]) for r in range(dcp))
    want = o_proj(merged)
    ref = np.abs(want).max()
    assert ref > 0
    # e4m3 activations quantized per rank before the sum vs once after it.
    assert np.abs(folded - want).max() <= 0.1 * ref

    # TPU_MINIMAX_M3_DCP_HEADS_FOLD_BF16: bf16 rows, no activation rounding to
    # add up over the ranks: closer to the exact product than the e4m3 fold.
    def o_proj_bf16(x):
        heads = jnp.asarray(x, jnp.bfloat16).reshape(tokens, dcp, k_tp).transpose(1, 0, 2)
        return np.asarray(sp_o_proj._o_proj_bf16(heads, w, s).astype(jnp.float32))

    exact = np.einsum(
        "tei,ein->tn", merged.reshape(tokens, dcp, k_tp), np.asarray(w.astype(jnp.float32))
    ) * 0.5
    folded_bf16 = sum(o_proj_bf16(parts[r]) for r in range(dcp))
    err_bf16 = np.abs(folded_bf16 - exact).max()
    assert err_bf16 <= 0.02 * np.abs(exact).max()
    assert err_bf16 < np.abs(folded - exact).max()


def test_fold_applies_rule(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

    monkeypatch.setitem(envs.environment_variables, FOLD_ENV, lambda: 0)
    assert not msa_dcp_heads.heads_fold_applies(64, 64, 8)
    monkeypatch.setitem(envs.environment_variables, FOLD_ENV, lambda: 512)
    assert msa_dcp_heads.heads_fold_applies(256, 64, 8)
    assert not msa_dcp_heads.heads_fold_applies(1024, 64, 8)  # above the limit
    assert not msa_dcp_heads.heads_fold_applies(
        512, 64, 8, head_parallel_min_tokens=256
    ) or msa_dcp_heads.uses_dcp_attention(512, 64, 8, 256)


def test_head_parallel_threshold_env(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads

    hp_env = "TPU_MINIMAX_M3_DCP_HEAD_PARALLEL_MIN_TOKENS"
    # max_num_seqs 32 x 8 decode rows: the decode floor (2 x 256) is below both.
    assert msa_dcp_heads.uses_dcp_attention(1024, 32, 8)  # default 2048
    assert not msa_dcp_heads.uses_dcp_attention(2048, 32, 8)
    monkeypatch.setitem(envs.environment_variables, hp_env, lambda: 1024)
    assert not msa_dcp_heads.uses_dcp_attention(1024, 32, 8)
    assert msa_dcp_heads.uses_dcp_attention(512, 32, 8)
    assert msa_dcp_heads.uses_dcp_attention(1024, 32, 8, 2048)  # explicit wins


def test_heads_op_fold_dynamo(monkeypatch):
    """Dynamo over the whole 4-bit DCP op (c64 DCP 4 layout) with the fold on:
    fullgraph, meta tensors; the folded output carries every group head."""
    pytest.importorskip("torch_tpu")
    import torch

    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_heads
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    shape = dict(ft.SERVED["c64"], dcp=4, g=2)
    monkeypatch.setitem(envs.environment_variables, FOLD_ENV, lambda: 4096)
    real = dcp_mod.get_dcp_group
    dcp_mod.get_dcp_group = lambda: ft._Group(shape["dcp"])
    try:
        op = msa_ops.get_msa_dcp_op(
            ft.SCALE * 3.25, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=4,
        )  # fmt: skip
    finally:
        dcp_mod.get_dcp_group = real
    num = ft.TOKENS
    meta_t = [t.to("meta") for t in ft._meta(shape)]
    meta = ft._Metadata(*meta_t, ft._empty((3,), ft.I32).to("meta"))
    args = [
        ft._empty((num, shape["heads"], ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, 1, ft.HEAD_DIM), ft.BF16),
        ft._empty((num, ft.HEAD_DIM), ft.BF16),
    ]
    args = [a.to("meta") for a in args]
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )
    torch._dynamo.reset()

    def fn(q, k, v, iq, ik):
        return op(q, k, v, iq, ik, *caches, meta, **extra) + 1

    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    assert msa_dcp_heads.heads_fold_applies(num, meta_t[0].shape[0], 4), "fold not exercised"
    assert out.shape == (num, shape["heads"] * shape["dcp"], ft.HEAD_DIM)
    msa_ops.get_msa_dcp_op.cache_clear()
