# SPDX-License-Identifier: Apache-2.0
"""Form b1's fused prefill HC mixes in hc_prefill_cmp.py's form
(TPU_QWEN4_HC_PREFILL_COMPARE).

Run with Q38_FORM=b1; skipped otherwise. On CPU the kernels run in Pallas TPU
interpret mode at a narrow hidden size; on a TPU device the same checks run
compiled at Flash's geometry and at the served prefill bucket (6,400 rows),
plus a partial last tile.

The served b1 mixes (hc_prefill_fused.py with TPU_QWEN4_HC_PREFILL_NORM=
bf16ep64, TPU_QWEN4_HC_PREFILL_DOWN_ASM and, for the mlp -> attn fold, the
reread prologue) round the norm twice; the cmp kernel rounds it once and takes
the mean's sigmoid as (1 + tanh(u / 2)) / 2. The gates: the combined streams
equal the served kernel's bit for bit; mixed and the injection gate lie within
bf16 rounding of a float64 reference at the cmp kernel's rounding points, are
no less accurate than the served kernel, and differ from it by no more than
its own error.
"""

import functools
import os
import sys
import types

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.gated_residual import gated_residual_fn
from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_fused import hc_prefill_mix

try:
    from vllm_torchtpu.kernels.qwen4_exp.hc_prefill_cmp import hc_prefill_mix_cmp
except ImportError:  # a form without the kernel
    hc_prefill_mix_cmp = None

pytestmark = pytest.mark.skipif(
    os.environ.get("Q38_FORM", "") != "b1"
    or hc_prefill_mix_cmp is None
    or not hasattr(envs, "TPU_QWEN4_HC_PREFILL_DOWN_ASM")
    or not hasattr(envs, "TPU_QWEN4_HC_PREFILL_COMPARE"),
    reason="needs Q38_FORM=b1 (TPU_QWEN4_HC_PREFILL_COMPARE in form b1)",
)

BRANCHES, LOWRANK, EPS, TILE = 4, 320, 1e-6, 256


@functools.cache
def _geometry():
    """(hidden, interpret, rows by case): Flash's hidden size, compiled, at the
    served 6,400-row bucket and a partial last tile on a TPU; a narrow hidden
    size in interpret mode on CPU. Read at test time, not at collection."""
    try:
        on_tpu = jax.default_backend() == "tpu"
    except RuntimeError:
        on_tpu = False
    if on_tpu:
        return 2560, False, {"whole": 6400, "partial": 4128}
    return 256, pltpu.InterpretParams(), {"whole": 2 * TILE, "partial": 2 * TILE + 48}


def _kernels():
    hidden, interpret, _ = _geometry()
    static = dict(
        branches=BRANCHES, hidden=hidden, eps=EPS, token_tile=TILE, interpret=interpret
    )
    cmp = functools.partial(hc_prefill_mix_cmp, **static)
    # Form b1's served mixes: TPU_QWEN4_HC_PREFILL_NORM=bf16ep64 with
    # TPU_QWEN4_HC_PREFILL_DOWN_ASM; the fold's combine also rereads its rows.
    served = functools.partial(
        hc_prefill_mix, **static, norm_impl="bf16ep64", down_asm=True
    )
    return cmp, served


def _inputs(seed, tokens):
    hidden = _geometry()[0]
    width = BRANCHES * hidden
    keys = jax.random.split(jax.random.key(seed), 8)
    bf16 = jnp.bfloat16
    residual = (4.0 * jax.random.normal(keys[0], (tokens, width))).astype(bf16)
    block = jax.random.normal(keys[1], (tokens, hidden)).astype(bf16)
    injection = 2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (tokens, BRANCHES)))
    weights = (
        (0.3 * jax.random.normal(keys[3], (width,))).astype(bf16),
        (0.02 * jax.random.normal(keys[4], (LOWRANK, width))).astype(bf16),
        (0.05 * jax.random.normal(keys[5], (width, LOWRANK))).astype(bf16),
        (0.02 * jax.random.normal(keys[6], (BRANCHES, width))).astype(bf16),
    )
    return residual, block, injection.astype(jnp.float32), weights


def _np(a):
    return np.asarray(jnp.asarray(a, jnp.float32), np.float64)


def _bf16(a):
    return a.astype(ml_dtypes.bfloat16).astype(np.float64)


def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def _reference(residual, block, injection, weights, prologue):
    """float64 math with the cmp kernel's bf16 rounding points."""
    hidden = _geometry()[0]
    w, down, up, inject = (_np(a) for a in weights)
    h = _np(residual)
    if prologue:
        blk, inj = _np(block), _np(injection)
        h = np.concatenate(
            [
                _bf16(h[:, b * hidden : (b + 1) * hidden] + blk * inj[:, b : b + 1])
                for b in range(BRANCHES)
            ],
            axis=1,
        )
    norm = []
    for b in range(BRANCHES):
        v = h[:, b * hidden : (b + 1) * hidden]
        r = 1.0 / np.sqrt(np.mean(v * v, axis=1, keepdims=True) + EPS)
        norm.append(_bf16(v * r * (1.0 + w[b * hidden : (b + 1) * hidden])))
    norm = np.concatenate(norm, axis=1)
    z = _bf16(_bf16(norm @ down.T) / BRANCHES)
    gate = _bf16(z * _sigmoid(z))
    acc = 0.0
    for b in range(BRANCHES):
        logits = _bf16(gate @ up[b * hidden : (b + 1) * hidden].T)
        acc = acc + _sigmoid(logits) * norm[:, b * hidden : (b + 1) * hidden]
    mixed = _bf16(acc / BRANCHES)
    inj_out = 2.0 * _sigmoid(_bf16(norm @ inject.T) / BRANCHES)
    return mixed, inj_out, h


def _metrics(actual, expected):
    d = np.abs(actual - expected)
    return dict(
        max_rel=float(d.max() / max(np.abs(expected).max(), 1e-30)),
        l2=float(np.linalg.norm(d) / max(np.linalg.norm(expected), 1e-30)),
    )


@pytest.mark.parametrize("reread", [False, True])
@pytest.mark.parametrize("case", ["whole", "partial"])
def test_cmp_against_served_b1(case, reread):
    """The combine-mix (attn -> mlp, or the fold's reread form) and, for
    ``reread`` False, the plain mix too, against form b1's served kernels."""
    cmp, served = _kernels()
    tokens = _geometry()[2][case]
    residual, block, injection, weights = _inputs(7 * tokens + int(reread), tokens)
    partial = bool(tokens % TILE)
    cases = [("combine", dict(block=block, prev_injection=injection))]
    if not reread:
        cases.append(("mix", {}))
    for label, extra in cases:
        prologue = bool(extra)
        got = cmp(residual, *weights, **extra, partial=partial)
        want = served(
            residual, *weights, **extra, partial=partial, reread=reread and prologue
        )
        ref = _reference(residual, block, injection, weights, prologue)
        assert len(got) == len(want) == (3 if prologue else 2)
        for name, g, s, r in zip(("mixed", "injection", "combined"), got, want, ref):
            g, s = _np(g), _np(s)
            assert np.isfinite(g).all(), (label, name)
            if name == "combined":
                np.testing.assert_array_equal(g, s)
                continue
            vs, cr, sr = _metrics(g, s), _metrics(g, r), _metrics(s, r)
            print(
                f"HCB1 {label} rows {tokens} reread {int(reread)} {name}: cmp-ref {cr} "
                f"served-ref {sr} cmp-served {vs}"
            )
            assert cr["max_rel"] <= 2.0**-7 and cr["l2"] <= 1e-3, (label, name, cr)
            assert cr["l2"] <= 2.0 * sr["l2"] + 1e-5, (label, name, cr, sr)
            assert cr["max_rel"] <= max(sr["max_rel"], 2.0**-7), (label, name, cr, sr)
            assert vs["l2"] <= 1e-2 and vs["max_rel"] <= sr["max_rel"] + 2.0**-7, (
                label,
                name,
                vs,
                sr,
            )


@pytest.mark.parametrize("case", ["whole", "partial"])
def test_fold_prologue_against_separate_combine(case):
    """The fold's premise under the knob: the cmp combine prologue writes the
    gated_residual combine bit for bit, and its mix matches the mix of that
    combine within the tolerance of the TPU gate (on a TPU the prologue's sum
    of squares compiles to bf16 MACs into f32, so the last bits may differ)."""
    cmp, _ = _kernels()
    hidden, interpret, rows = _geometry()
    tokens = rows[case]
    residual, block, injection, weights = _inputs(19, tokens)
    partial = bool(tokens % TILE)
    mixed, inj, combined = cmp(
        residual, *weights, block=block, prev_injection=injection, partial=partial
    )
    sep = gated_residual_fn(BRANCHES, hidden, TILE, partial, interpret)(
        residual, block, injection
    )
    np.testing.assert_array_equal(np.asarray(combined), np.asarray(sep))
    mixed2, inj2 = cmp(sep, *weights, partial=partial)
    for a, b in ((mixed, mixed2), (inj, inj2)):
        m = _metrics(_np(a), _np(b))
        assert m["max_rel"] <= 2.0**-7 and m["l2"] <= 1e-3, m


# ---- the knob's wiring in form b1's GatedResidual


@pytest.fixture
def fake_adapter(monkeypatch):
    """Stand-in for kernels/qwen4_exp/vllm_adapter (it needs torch_tpu): every
    builder records its arguments and returns a fresh named sentinel."""
    built = {}
    fake = types.ModuleType("vllm_torchtpu.kernels.qwen4_exp.vllm_adapter")

    def builder(name):
        def build(*args, **kwargs):
            built.setdefault(name, []).append((args, kwargs))
            return types.SimpleNamespace(name=name, args=args, kwargs=kwargs)

        return build

    for name in (
        "build_gated_residual_op",
        "build_full_mix_op",
        "build_norm_op",
        "build_up_epilogue_op",
        "build_decode_mix_op",
        "build_decode_combine_mix_op",
        "build_prefill_inj_mix_op",
        "build_prefill_combine_mix_op",
    ):
        setattr(fake, name, builder(name))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    for name in (
        "TPU_QWEN4_HC_PREFILL_ODD_TILES",
        "TPU_QWEN4_HC_DECODE_FUSED",
        "TPU_QWEN4_HC_DECODE_FOLD",
        "TPU_QWEN4_HC_PREFILL_COMPARE",
    ):
        monkeypatch.setattr(envs, name, False)
    for name in (
        "TPU_QWEN4_HC_PREFILL_FUSED_MIX",
        "TPU_QWEN4_HC_PREFILL_PARTIAL_TILE",
        "TPU_QWEN4_HC_PREFILL_FOLD",
        "TPU_QWEN4_HC_PREFILL_DOWN_ASM",
    ):
        monkeypatch.setattr(envs, name, True)
    monkeypatch.setattr(envs, "TPU_QWEN4_HC_PREFILL_NORM", "bf16ep64")
    return built


def _module():
    from vllm_torchtpu.models.vllm.qwen4_exp.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    config = HyperConnectionConfig(
        hc_count=BRANCHES,
        hidden_size=256,
        params_dtype=torch.bfloat16,
        hc_lowrank=LOWRANK,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    return GatedResidual(config, prefill_full_tile=TILE)


def test_knob_builds_the_cmp_ops(monkeypatch, fake_adapter):
    """Served flags (fused mix, partial tile, fold, down_asm, bf16ep64): off,
    the b1 kernels are built as before; on, both mixes are built with ``cmp``
    alone and the fold uses the same combine op."""
    off = _module()
    assert off._prefill_inj_mix_op.kwargs == {"down_asm": True}
    assert off._prefill_inj_mix_op.args[-1] == "bf16ep64"
    assert off._prefill_combine_mix_op.kwargs == {"down_asm": True}
    assert off._prefill_fold_mix_op.kwargs == {"reread": True, "down_asm": True}
    monkeypatch.setattr(envs, "TPU_QWEN4_HC_PREFILL_COMPARE", True)
    on = _module()
    assert on._prefill_inj_mix_op.kwargs == {"cmp": True}
    assert on._prefill_combine_mix_op.kwargs == {"cmp": True}
    assert on._prefill_inj_mix_op.args == on._prefill_combine_mix_op.args
    assert len(on._prefill_inj_mix_op.args) == 5  # no norm_impl
    assert on._prefill_fold_mix_op is on._prefill_combine_mix_op
    monkeypatch.setattr(envs, "TPU_QWEN4_HC_PREFILL_FOLD", False)
    assert _module()._prefill_fold_mix_op is None


def test_adapter_refuses_cmp_with_served_options():
    """The cmp combine op takes none of the served kernel's options, so the
    fold cannot build a second op under the same name."""
    try:
        from vllm_torchtpu.kernels.qwen4_exp import vllm_adapter
    except ImportError as exc:  # torch_tpu missing
        pytest.skip(f"vllm_adapter needs torch_tpu: {exc}")
    for kwargs in (dict(reread=True), dict(down_asm=True), dict(norm_impl="bf16ep64")):
        with pytest.raises(ValueError, match="cmp prefill combine"):
            vllm_adapter.build_prefill_combine_mix_op(
                BRANCHES, 256, EPS, TILE, True, cmp=True, **kwargs
            )
