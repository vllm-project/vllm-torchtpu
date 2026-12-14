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
"""fused_expert_moe in TPU interpret mode on CPU, against gmm_v2 and float32.

The kernel computes both routed matmuls for rows sorted by expert at
Qwen3.8-2.4T's MoE TP32 shard (hidden 8192, 64 expert columns a rank). Its
rows are checked against gmm_v2 run twice and against a float32 reference,
with empty experts, groups that straddle row tiles, groups longer than one
32-row block, and rows past every expert; then through fused_moe_func with
TPU_MOE_FUSED_EXPERT_KERNEL off, 1 and 2, for both combines. Each kernel
case runs plain and pipelined (each expert's gate/up matmul in the step of
the previous expert's down matmul).

The TP32 cases with all 512 experts and 16, 128 and 256 tokens at top-10 take
minutes on CPU; they run only with MOE_TP32_INTERPRET=1.
"""

import functools
import os

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.kernels import test_gmm_v2_interpret as gmm_interpret
from tests.kernels.test_gmm_v2_interpret import H, _f32, _rel_l2, _silu_mul, _weights
from tests.kernels.test_moe_tp_matmul_combine_interpret import _reference, _routing
from vllm_torchtpu.kernels.megablox import fused_expert_moe as fused
from vllm_torchtpu.kernels.megablox import gmm_v2 as gmm
from vllm_torchtpu.layers.core import fused_moe_gmm

interpret_reshape = gmm_interpret.interpret_reshape
interpreted_chip = gmm_interpret.interpreted_chip


def _two_gmms(x, w, sizes):
    h = gmm.gmm_v2(
        x, w.w13, sizes, rhs_scale=w.s13, fuse_act="silu", zero_initialize=False
    )
    return gmm.gmm_v2(
        h,
        w.w2,
        sizes,
        rhs_scale=w.s2,
        zero_initialize=True,
        preferred_element_type=jnp.bfloat16,
    )


def _rows_reference(x, w, sizes):
    """Each sorted row through its expert in float32; rows past them are 0."""
    w13_f, w2_f = _f32(w)
    x_f = np.asarray(x, np.float32)
    out = np.zeros((x_f.shape[0], H), np.float32)
    row = 0
    for e, size in enumerate(np.asarray(sizes)):
        for r in range(row, row + size):
            out[r] = _silu_mul(x_f[r] @ w13_f[e]) @ w2_f[e]
        row += size
    return out


@pytest.mark.parametrize(
    ("ring", "pipeline"), [(2, False), (6, False), (3, True), (6, True)]
)
def test_rows_match_two_gmms_and_reference(interpreted_chip, ring, pipeline):
    rng = np.random.default_rng(21)
    # Empty experts, 1-row groups, groups straddling a 16-row tile, one group
    # of 40 rows (two 32-row blocks), and 7 rows past every expert.
    sizes = np.asarray([3, 0, 14, 1, 0, 40, 2, 0, 9, 17, 5, 0])
    rows = int(sizes.sum()) + 7
    w = _weights(rng, len(sizes))
    x = jnp.asarray(rng.normal(size=(rows, H)), jnp.bfloat16)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    assert fused.supports(x, w.w13, w.s13, w.w2, w.s2, "silu")

    out = np.asarray(
        fused.fused_expert_moe(
            x, w.w13, w.s13, w.w2, w.s2, group_sizes, ring=ring, pipeline=pipeline
        ),
        np.float32,
    )
    base = np.asarray(_two_gmms(x, w, group_sizes), np.float32)
    ref = _rows_reference(x, w, sizes)
    valid = int(sizes.sum())
    np.testing.assert_array_equal(out[valid:], 0.0)
    assert np.isfinite(out).all()
    assert _rel_l2(base[:valid], ref[:valid]) < 0.06
    assert _rel_l2(out[:valid], ref[:valid]) < 0.06
    # Same quantized rows; the kernel sums the 16 block products in float32
    # and scales the down matmul after it, gmm_v2 sums in bf16 and scales
    # the weights first, so the kernel is no farther from float32.
    assert _rel_l2(out[:valid], base[:valid]) < 2e-2
    assert (
        _rel_l2(out[:valid], ref[:valid]) <= _rel_l2(base[:valid], ref[:valid]) + 5e-3
    )


@pytest.mark.parametrize("pipeline", [False, True])
def test_more_rows_than_one_chunk(interpreted_chip, monkeypatch, pipeline):
    """Rows span several DMA chunks, with a group across a chunk boundary."""
    # gmm_v2 reads one sublane row past its output block when a step's rows
    # end at tile_m, then selects zeros there (it runs with bounds checks
    # off); let the interpreter return uninitialized values for that read.
    monkeypatch.setattr(
        gmm.pl,
        "pallas_call",
        functools.partial(
            gmm.pl.pallas_call.func,
            interpret=pltpu.InterpretParams(out_of_bounds_reads="uninitialized"),
        ),
    )
    rng = np.random.default_rng(22)
    sizes = np.asarray([250, 3, 0, 300, 1, 70])
    rows = int(sizes.sum())
    w = _weights(rng, len(sizes))
    x = jnp.asarray(rng.normal(size=(rows, H)), jnp.bfloat16)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    out = np.asarray(
        fused.fused_expert_moe(
            x, w.w13, w.s13, w.w2, w.s2, group_sizes, pipeline=pipeline
        ),
        np.float32,
    )
    base = np.asarray(_two_gmms(x, w, group_sizes), np.float32)
    assert _rel_l2(out, base) < 2e-2


@pytest.mark.parametrize("pipeline", [False, True])
def test_no_rows(interpreted_chip, pipeline):
    rng = np.random.default_rng(23)
    w = _weights(rng, 4)
    x = jnp.asarray(rng.normal(size=(32, H)), jnp.bfloat16)
    out = fused.fused_expert_moe(
        x, w.w13, w.s13, w.w2, w.s2, jnp.zeros((4,), jnp.int32), pipeline=pipeline
    )
    np.testing.assert_array_equal(np.asarray(out, np.float32), 0.0)


def _flags(monkeypatch, *, fused_expert: int, matmul_combine: bool):
    monkeypatch.setattr(fused_moe_gmm, "_FUSED_EXPERT", fused_expert)
    monkeypatch.setattr(fused_moe_gmm, "_TP_MATMUL_COMBINE", matmul_combine)
    fused_moe_gmm.fused_moe_func.clear_cache()


def _kernel_traces(monkeypatch) -> list[bool]:
    """Records the `pipeline` argument of each traced fused_expert_moe call."""
    calls = []
    kernel = fused.fused_expert_moe

    def traced(*args, pipeline=False, **kwargs):
        calls.append(pipeline)
        return kernel(*args, pipeline=pipeline, **kwargs)

    monkeypatch.setattr(fused, "fused_expert_moe", traced)
    return calls


def _run(x, ids, weights, w, *, topk, skip_padded_tokens=False):
    return fused_moe_gmm.fused_moe_func(
        x,
        w.w13,
        w.w2,
        w.s13,
        w.s2,
        None,
        None,
        jnp.asarray(weights, jnp.bfloat16),
        jnp.asarray(ids, jnp.int32),
        topk=topk,
        activation="silu",
        use_ep=False,
        use_sparse_core=False,
        skip_padded_tokens=skip_padded_tokens,
    )


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("matmul_combine", [False, True])
def test_fused_moe_func_flag(interpreted_chip, monkeypatch, matmul_combine, mode):
    rng = np.random.default_rng(24)
    experts, tokens, topk = 8, 16, 4
    w = _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    ids, weights = _routing(rng, tokens, experts, topk)

    calls = _kernel_traces(monkeypatch)
    _flags(monkeypatch, fused_expert=0, matmul_combine=matmul_combine)
    base = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    assert calls == []
    _flags(monkeypatch, fused_expert=mode, matmul_combine=matmul_combine)
    new = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    assert calls == [mode == 2]
    ref = _reference(x, ids, weights, w)
    assert _rel_l2(new, ref) < 0.06
    assert _rel_l2(new, base) < 2e-2
    assert _rel_l2(new, ref) <= _rel_l2(base, ref) + 5e-3


@pytest.mark.parametrize("mode", [1, 2])
def test_skipped_padding_rows_read_zero(interpreted_chip, monkeypatch, mode):
    """Padded tokens with NaN states: real outputs unchanged, padding 0."""
    rng = np.random.default_rng(25)
    experts, tokens, topk, valid = 8, 16, 4, 11
    w = _weights(rng, experts)
    x = np.asarray(rng.normal(size=(tokens, H)), np.float32)
    ids, weights = _routing(rng, tokens, experts, topk)
    x[valid:] = np.nan
    weights[valid:] = 0.0
    x = jnp.asarray(x, jnp.bfloat16)
    ref = _reference(x[:valid], ids[:valid], weights[:valid], w)
    _flags(monkeypatch, fused_expert=mode, matmul_combine=True)
    for skip in (False, True):
        out = np.asarray(
            _run(x, ids, weights, w, topk=topk, skip_padded_tokens=skip), np.float32
        )
        assert np.isfinite(out).all()
        assert _rel_l2(out[:valid], ref) < 0.06
        np.testing.assert_array_equal(out[valid:], 0.0)


@pytest.mark.skipif(
    os.environ.get("MOE_TP32_INTERPRET") != "1",
    reason="all 512 experts on CPU take minutes; set MOE_TP32_INTERPRET=1",
)
@pytest.mark.parametrize("tokens", [16, 128, 256])
def test_tp32_all_experts(interpreted_chip, monkeypatch, tokens):
    """TP32 decode shapes: 512 experts, top-10, the flag off against 1 and 2."""
    # The kernel's VMEM check at the served chip's capacity (the interpreted
    # chip's 64 MiB holds the rows of 128 tokens, not of 256).
    vmem = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1).vmem_capacity_bytes
    monkeypatch.setattr(
        fused,
        "fits",
        lambda *a, **k: fused.vmem_bytes(*a, **k) <= fused._VMEM_SHARE * vmem,
    )
    calls = _kernel_traces(monkeypatch)
    rng = np.random.default_rng(tokens)
    experts, topk = 512, 10
    w = _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    logits = rng.normal(size=(tokens, experts)) * 2.0
    ids = np.argsort(-logits, axis=1)[:, :topk].astype(np.int32)
    picked = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(picked - picked.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)

    _flags(monkeypatch, fused_expert=0, matmul_combine=True)
    base = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    ref = _reference(x, ids, weights, w)
    assert _rel_l2(base, ref) < 0.06
    for mode in (1, 2):
        _flags(monkeypatch, fused_expert=mode, matmul_combine=True)
        new = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
        assert calls[-1:] == [mode == 2]
        print(
            f"tokens={tokens} mode={mode} rel_l2 base/ref={_rel_l2(base, ref):.4g} "
            f"new/ref={_rel_l2(new, ref):.4g} new/base={_rel_l2(new, base):.4g} "
            f"max|new-base|={np.abs(new - base).max():.4g}"
        )
        assert _rel_l2(new, ref) < 0.06
        assert _rel_l2(new, base) < 2e-2
        assert _rel_l2(new, ref) <= _rel_l2(base, ref) + 5e-3
