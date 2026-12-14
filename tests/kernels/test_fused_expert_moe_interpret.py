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

The degenerate routings (every row on one to ten experts, long runs of empty
experts, the first or last expert of the grid, one expert with hundreds of
rows, real rows ending before the last row chunk as with skipped padded
tokens) run with DMAs executed when started and the race detector on, so a
copy that is never awaited leaves its semaphore signalled at kernel exit and
fails the check, as it halts the core on a TPU.

The TP32 cases with all 512 experts take minutes on CPU; they run only with
MOE_TP32_INTERPRET=1.
"""

import functools
import os
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu

from tests.kernels import test_gmm_v2_interpret as gmm_interpret
from tests.kernels.test_gmm_v2_interpret import (
    SHARD,
    H,
    _f32,
    _rel_l2,
    _silu_mul,
    _weights,
)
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
    x_f = np.asarray(x, np.float32)
    out = np.zeros((x_f.shape[0], H), np.float32)
    row = 0
    for e, size in enumerate(np.asarray(sizes)):
        if size:
            one = SimpleNamespace(
                w13=w.w13[e : e + 1],
                s13=w.s13[e : e + 1],
                w2=w.w2[e : e + 1],
                s2=w.s2[e : e + 1],
            )
            w13_f, w2_f = _f32(one)
            out[row : row + size] = (
                _silu_mul(x_f[row : row + size] @ w13_f[0]) @ w2_f[0]
            )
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


def _checked_kernel(monkeypatch, capfd, x, w, group_sizes, *, pipeline):
    """fused_expert_moe with DMAs executed when started and races detected.

    The interpreter prints each semaphore left with a nonzero count at kernel
    exit (a copy started and never awaited) and each race. With DMAs executed
    only when awaited, a copy that is never awaited leaves no count.
    """
    call = fused.pl.pallas_call
    raw = getattr(call, "func", call)
    checked = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True)
    capfd.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(
            fused.pl, "pallas_call", functools.partial(raw, interpret=checked)
        )
        fused.fused_expert_moe.clear_cache()
        out = np.asarray(
            fused.fused_expert_moe(
                x, w.w13, w.s13, w.w2, w.s2, group_sizes, pipeline=pipeline
            ),
            np.float32,
        )
    fused.fused_expert_moe.clear_cache()
    printed = capfd.readouterr().out
    assert "non-zero count" not in printed, printed
    assert "RACE DETECTED" not in printed, printed
    assert ipc.races is not None and not ipc.races.races_found
    return out


def _degenerate_sizes(routing: str, experts: int, valid: int) -> np.ndarray:
    """Rows per expert for `valid` sorted rows under a degenerate routing."""
    sizes = np.zeros(experts, np.int64)
    if routing == "one_first":
        sizes[0] = valid
    elif routing == "one_last":
        sizes[-1] = valid
    elif routing == "one_middle":
        sizes[experts // 2 + 3] = valid
    elif routing == "first_and_last":
        sizes[0], sizes[-1] = 1, valid - 1
    elif routing == "ten_tied":
        # Ten experts with equal rows (ties), in runs split by empty experts,
        # the last one the grid's last.
        q = experts // 4
        hot = [1, 2, 3, q, q + 1, 2 * q, 2 * q + 7, 3 * q, experts - 2, experts - 1]
        share, extra = divmod(valid, len(hot))
        sizes[hot] = share
        sizes[hot[:extra]] += 1
    elif routing == "one_heavy":
        # One expert with nearly every row, then two short ones.
        sizes[5], sizes[6], sizes[-1] = valid - 3, 1, 2
    else:
        raise ValueError(routing)
    assert sizes.sum() == valid
    return sizes


def _tiled_weights(rng, experts: int, distinct: int = 16):
    """FP8 weights of `experts` experts from `distinct` ones, each its own scales."""
    base = _weights(rng, distinct)
    reps = experts // distinct
    return SimpleNamespace(
        w13=jnp.tile(base.w13, (reps, 1, 1)),
        s13=jnp.asarray(
            rng.uniform(0.01, 0.03, (experts, 1, 1, 2 * SHARD)), jnp.float32
        ),
        w2=jnp.tile(base.w2, (reps, 1, 1)),
        s2=jnp.asarray(rng.uniform(0.01, 0.03, (experts, 1, 1, H)), jnp.float32),
    )


def _check_degenerate(monkeypatch, capfd, *, rows, valid, routing, pipeline, experts):
    """Kernel rows under a degenerate routing: semaphores, races, numerics."""
    rng = np.random.default_rng(rows * 7 + valid)
    sizes = _degenerate_sizes(routing, experts, valid)
    w = _tiled_weights(rng, experts) if experts > 32 else _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(rows, H)), jnp.bfloat16)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    out = _checked_kernel(monkeypatch, capfd, x, w, group_sizes, pipeline=pipeline)
    ref = _rows_reference(x, w, sizes)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[valid:], 0.0)
    assert _rel_l2(out[:valid], ref[:valid]) < 0.06
    return x, w, group_sizes, out, ref


# (rows, rows that experts hold): one chunk of 256 rows, three, and ten; all
# rows, or real rows ending inside the first chunk, at a chunk edge, one row
# past it, mid-way, and just short of the end.
_DEGENERATE_ROWS = [
    (160, 160),
    (160, 37),
    (160, 155),
    (640, 640),
    (640, 80),
    (640, 256),
    (640, 257),
    (640, 600),
    (2560, 2560),
    (2560, 37),
    (2560, 256),
    (2560, 1290),
    (2560, 2555),
]
_DEGENERATE_ROUTINGS = [
    "one_first",
    "one_last",
    "one_middle",
    "first_and_last",
    "ten_tied",
    "one_heavy",
]
# A subset that covers every routing and row count with 32 experts; the
# engine's first faulting shape (64 tokens, 8 of them real, on ten experts)
# is (640, 80, "ten_tied").
_DEGENERATE_SMALL = [
    (640, 80, "ten_tied"),
    (640, 80, "one_last"),
    (640, 256, "one_first"),
    (640, 257, "first_and_last"),
    (160, 37, "one_heavy"),
    (2560, 37, "one_middle"),
    (2560, 1290, "one_heavy"),
    (2560, 2560, "ten_tied"),
]


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize(("rows", "valid", "routing"), _DEGENERATE_SMALL)
def test_degenerate_routing(
    interpreted_chip, monkeypatch, capfd, rows, valid, routing, pipeline
):
    """Every started copy awaited and no race; rows match gmm_v2 and float32."""
    # gmm_v2 reads one sublane row past its output block when a step's rows
    # end at tile_m (see test_more_rows_than_one_chunk).
    monkeypatch.setattr(
        gmm.pl,
        "pallas_call",
        functools.partial(
            gmm.pl.pallas_call.func,
            interpret=pltpu.InterpretParams(out_of_bounds_reads="uninitialized"),
        ),
    )
    x, w, group_sizes, out, ref = _check_degenerate(
        monkeypatch,
        capfd,
        rows=rows,
        valid=valid,
        routing=routing,
        pipeline=pipeline,
        experts=32,
    )
    base = np.asarray(_two_gmms(x, w, group_sizes), np.float32)
    assert _rel_l2(out[:valid], base[:valid]) < 2e-2
    assert (
        _rel_l2(out[:valid], ref[:valid]) <= _rel_l2(base[:valid], ref[:valid]) + 5e-3
    )


@pytest.mark.skipif(
    os.environ.get("MOE_TP32_INTERPRET") != "1",
    reason="156 interpreted kernel calls; set MOE_TP32_INTERPRET=1",
)
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("routing", _DEGENERATE_ROUTINGS)
@pytest.mark.parametrize(("rows", "valid"), _DEGENERATE_ROWS)
def test_tp32_degenerate_routing(
    interpreted_chip, monkeypatch, capfd, rows, valid, routing, pipeline
):
    """All 512 experts of the TP32 shard: semaphores, races, float32 rows."""
    _check_degenerate(
        monkeypatch,
        capfd,
        rows=rows,
        valid=valid,
        routing=routing,
        pipeline=pipeline,
        experts=512,
    )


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


_NO_EXCESS_PRECISION = "--xla_allow_excess_precision=false" in os.environ.get(
    "XLA_FLAGS", ""
)


def _folded_traces(monkeypatch) -> list[tuple[bool, bool]]:
    """Records `pipeline` and `pairs` of each traced folded kernel call."""
    calls = []
    kernel = fused.fused_expert_moe_folded

    def traced(*args, pipeline=False, pairs=False, **kwargs):
        calls.append((pipeline, pairs))
        return kernel(*args, pipeline=pipeline, pairs=pairs, **kwargs)

    traced.clear_cache = kernel.clear_cache
    monkeypatch.setattr(fused, "fused_expert_moe_folded", traced)
    return calls


def _fold_flags(monkeypatch, *, fused_expert: int, fold: int):
    monkeypatch.setattr(fused_moe_gmm, "_FUSED_EXPERT_FOLD", fold)
    _flags(monkeypatch, fused_expert=fused_expert, matmul_combine=True)


def _checked_calls(monkeypatch):
    """Every pallas_call interpreted with eager DMAs and the race detector."""
    call = fused.pl.pallas_call
    raw = getattr(call, "func", call)
    checked = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True)
    monkeypatch.setattr(
        fused.pl, "pallas_call", functools.partial(raw, interpret=checked)
    )
    fused.fused_expert_moe.clear_cache()
    fused.fused_expert_moe_folded.clear_cache()


def _assert_clean(capfd):
    printed = capfd.readouterr().out
    assert "non-zero count" not in printed, printed
    assert "RACE DETECTED" not in printed, printed
    assert ipc.races is not None and not ipc.races.races_found


def _token_routing(rng, tokens, experts, topk, routing):
    """Routing ids and weights [tokens, topk] for a named token routing."""
    logits = rng.normal(size=(tokens, experts)) * 2.0
    ids = np.argsort(-logits, axis=1)[:, :topk].astype(np.int32)
    picked = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(picked - picked.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    if routing == "first":
        # The ties of an all-equal router: every token on the first experts.
        ids[:] = np.arange(topk)
        weights[:] = 1.0 / topk
    elif routing == "last":
        ids[:] = np.arange(experts - topk, experts)
        weights[:] = 1.0 / topk
    elif routing == "hot":
        # One expert every token picks, the rest spread.
        hot = experts // 2 + 3
        ids[:, 0] = hot
        for t in range(tokens):
            others = [e for e in ids[t, 1:] if e != hot]
            fill = [e for e in range(experts) if e != hot and e not in others]
            ids[t, 1:] = (others + fill)[: topk - 1]
    elif routing != "rand":
        raise ValueError(routing)
    return ids, weights


def _check_folded(
    monkeypatch, capfd, *, experts, tokens, topk, routing, valid, mode, fold=1
):
    """Folded against unfolded kernel, gmm_v2 and float32, with padded tokens."""
    rng = np.random.default_rng(tokens * 31 + valid)
    w = _tiled_weights(rng, experts) if experts > 32 else _weights(rng, experts)
    x = np.asarray(rng.normal(size=(tokens, H)), np.float32)
    ids, weights = _token_routing(rng, tokens, experts, topk, routing)
    # Padded tokens: NaN states (as uninitialized rows may hold) and zero
    # routing weights (zero_routing_weights_for_padding).
    x[valid:] = np.nan
    weights[valid:] = 0.0
    x = jnp.asarray(x, jnp.bfloat16)
    ref = _reference(x[:valid], ids[:valid], weights[:valid], w)
    calls = _folded_traces(monkeypatch)
    _fold_flags(monkeypatch, fused_expert=0, fold=0)
    # gmm_v2 reads one sublane row past its output block when a step's rows
    # end at tile_m (see test_more_rows_than_one_chunk).
    call = gmm.pl.pallas_call
    monkeypatch.setattr(
        gmm.pl,
        "pallas_call",
        functools.partial(
            getattr(call, "func", call),
            interpret=pltpu.InterpretParams(out_of_bounds_reads="uninitialized"),
        ),
    )
    base = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    _checked_calls(monkeypatch)
    for skip in (False, True):
        _fold_flags(monkeypatch, fused_expert=mode, fold=0)
        capfd.readouterr()
        traced = len(calls)
        unfolded = np.asarray(
            _run(x, ids, weights, w, topk=topk, skip_padded_tokens=skip), np.float32
        )
        assert len(calls) == traced
        _fold_flags(monkeypatch, fused_expert=mode, fold=fold)
        folded = np.asarray(
            _run(x, ids, weights, w, topk=topk, skip_padded_tokens=skip), np.float32
        )
        _assert_clean(capfd)
        assert calls[-1:] == [(mode == 2, fold == 2 and mode == 2)]
        assert np.isfinite(folded).all()
        np.testing.assert_array_equal(folded[valid:], 0.0)
        real = slice(0, valid)
        print(
            f"experts={experts} tokens={tokens} valid={valid} {routing} mode={mode} "
            f"fold={fold} skip={skip} "
            f"rel_l2 folded/unfolded={_rel_l2(folded[real], unfolded[real]):.3g} "
            f"max|folded-unfolded|={np.abs(folded - unfolded).max():.3g} "
            f"folded/ref={_rel_l2(folded[real], ref):.4g} "
            f"base/ref={_rel_l2(base[real], ref):.4g} "
            f"folded/base={_rel_l2(folded[real], base[real]):.4g}"
        )
        # Same quantized rows, expert products and combine as the unfolded
        # kernel. XLA on CPU may keep a bf16 intermediate of the per-row
        # quantization in f32 unless --xla_allow_excess_precision=false, and
        # where it does so differently in the two programs the bf16 outputs
        # differ by a rounding step. Past one combine chunk the kernel adds
        # the chunks' f32 sums in a different order than XLA's contraction.
        if _NO_EXCESS_PRECISION and tokens * topk <= fused._COMBINE_ROWS:
            np.testing.assert_array_equal(folded[real], unfolded[real])
        elif _NO_EXCESS_PRECISION:
            assert (folded[real] != unfolded[real]).mean() < 1e-4
            assert _rel_l2(folded[real], unfolded[real]) < 2e-5
        assert _rel_l2(folded[real], unfolded[real]) < 1e-2
        assert _rel_l2(folded[real], ref) < 0.06
        assert _rel_l2(folded[real], base[real]) < 2e-2
        assert _rel_l2(folded[real], ref) <= _rel_l2(base[real], ref) + 5e-3


@pytest.mark.parametrize(("mode", "fold"), [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize(
    ("tokens", "valid", "routing"),
    [(16, 13, "rand"), (32, 32, "hot"), (64, 9, "first"), (64, 52, "last")],
)
def test_folded_matches_unfolded(
    interpreted_chip, monkeypatch, capfd, tokens, valid, routing, mode, fold
):
    """Folded kernel: copies awaited, no race, the unfolded kernel's tokens."""
    _check_folded(
        monkeypatch,
        capfd,
        experts=32,
        tokens=tokens,
        topk=4,
        routing=routing,
        valid=valid,
        mode=mode,
        fold=fold,
    )


# (tokens, real tokens, routing) at the TP32 shard: the 16-, 64- and
# 256-token decode buckets (m 160 / 640 / 2560), with the engine's padding
# (3 or 13 sequences of four tokens) and the concentrated routings of engine
# warmup (8 real tokens on the first or last ten experts).
_TP32_FOLDED = [
    (16, 12, "rand", 2, 1),
    (16, 12, "rand", 2, 2),
    (16, 16, "first", 2, 2),
    (16, 4, "last", 1, 1),
    (64, 52, "rand", 2, 1),
    (64, 52, "rand", 2, 2),
    (64, 52, "rand", 1, 1),
    (64, 8, "first", 2, 1),
    (64, 8, "first", 2, 2),
    (64, 64, "hot", 2, 2),
    (256, 200, "rand", 2, 1),
    (256, 200, "rand", 2, 2),
    (256, 8, "last", 2, 1),
    (256, 8, "last", 2, 2),
]


@pytest.mark.skipif(
    os.environ.get("MOE_TP32_INTERPRET") != "1",
    reason="all 512 experts on CPU take minutes; set MOE_TP32_INTERPRET=1",
)
@pytest.mark.parametrize(("tokens", "valid", "routing", "mode", "fold"), _TP32_FOLDED)
def test_tp32_folded(
    interpreted_chip, monkeypatch, capfd, tokens, valid, routing, mode, fold
):
    """TP32 decode buckets: the folded kernel against unfolded, gmm_v2, f32."""
    # VMEM checks at the served chip's capacity (the interpreted chip's
    # 64 MiB holds the rows of 128 tokens, not of 256).
    vmem = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1).vmem_capacity_bytes
    monkeypatch.setattr(
        fused,
        "fits",
        lambda *a, **k: fused.vmem_bytes(*a, **k) <= fused._VMEM_SHARE * vmem,
    )
    monkeypatch.setattr(
        fused,
        "folded_fits",
        lambda *a, **k: fused.folded_vmem_bytes(*a, **k) <= fused._VMEM_SHARE * vmem,
    )
    _check_folded(
        monkeypatch,
        capfd,
        experts=512,
        tokens=tokens,
        topk=10,
        routing=routing,
        valid=valid,
        mode=mode,
        fold=fold,
    )
