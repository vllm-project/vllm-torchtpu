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
"""The sampler kernels' in-parent parts against the served calls (interpret mode), bitwise:
top_p_sample.rows_in_parent / rows_body vs top_p_rows (keyed, full=True: TPU_SPEC_FULL_VERIFY_KERNEL, 8 rows per
call as served), and topp_vmem.threshold_in_parent vs vmem_threshold (TPU_SAMPLER_TOPP_VMEM_KERNEL), each inside a
parent pallas_call with an extra operand of its own; plus negative controls."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from vllm_torchtpu.kernels import top_p_sample as tps  # noqa: E402
from vllm_torchtpu.layers.adapter.sample import topp_vmem as tv  # noqa: E402

V = 200064  # served vocab (MiniMax-M3.1)
VMEM = pl.BlockSpec(memory_space=pltpu.VMEM)
SMEM = pl.BlockSpec(memory_space=pltpu.SMEM)


def _bits(x):
    return np.asarray(x).view(np.int32)


# ---------------------------------------------------------------------------
# top_p_sample: rows_in_parent / rows_body (FVK: keyed, full=True)
# ---------------------------------------------------------------------------


def _verify_inputs(rows, groups, seed, pad_rows=()):
    rng = np.random.default_rng(seed)
    logits = (rng.standard_normal((rows, groups, 128)) * 3).astype(np.float32)
    temps = rng.choice([0.0, 0.7, 1.0, 1.3], size=rows).astype(np.float32)
    top_p = rng.choice([1.0, 0.95, 0.8, 0.5], size=rows).astype(np.float32)
    temps[1], top_p[1] = 1.0, 0.95  # row 1 always sampled (negative controls)
    for r in pad_rows:
        top_p[r] = tps.PAD_TOP_P
    draft = rng.integers(-1, groups * 128, size=rows).astype(np.int32)
    keys = rng.integers(-(2**31), 2**31 - 1, size=rows, dtype=np.int64).astype(np.int32)
    return (
        jnp.asarray(logits).astype(jnp.bfloat16),
        jnp.asarray(keys),
        jnp.asarray(np.stack([temps, top_p])),
        jnp.asarray(draft),
    )


def _served_verify(logits, keys, params, draft, skip_pad):
    """post_c16.verify_rows' split: one top_p_rows(full=True) call per 8 rows; the [8, 128] outputs stacked."""
    rows = logits.shape[0]
    outs = []
    for lo in range(0, rows, tps.ROWS):
        hi = min(lo + tps.ROWS, rows)
        outs.append(
            tps.top_p_rows(
                logits[lo:hi], keys[lo:hi], params[:, lo:hi], draft[lo:hi],
                interpret=True, skip_pad=skip_pad, full=True,
            )
        )
    return jnp.concatenate(outs)


def _parent_verify(logits, keys, params, draft, skip_pad, bias):
    """A parent kernel: its own [8, 128] output (bias + 1) next to the parts' rows."""
    rows, groups, lanes = logits.shape
    out_rows = -(-rows // tps.ROWS) * tps.ROWS
    spaces = tps.rows_operand_spaces(keyed=True)
    assert spaces == (pltpu.SMEM, pltpu.SMEM, pltpu.VMEM, pltpu.SMEM, pltpu.VMEM)
    assert tps.rows_scratch() == []

    def kernel(params_ref, draft_ref, logits_ref, keys_ref, bias_ref, out_ref, own_ref):
        own_ref[...] = bias_ref[...] + 1
        tps.rows_in_parent(
            params_ref, draft_ref, logits_ref, keys_ref, out_ref,
            rows=rows, groups=groups, lanes=lanes, keyed=True, skip_pad=skip_pad, full=True,
        )

    return pl.pallas_call(
        kernel,
        in_specs=[SMEM, SMEM, VMEM, SMEM, VMEM],
        out_specs=(VMEM, VMEM),
        out_shape=(
            jax.ShapeDtypeStruct((out_rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((8, 128), jnp.int32),
        ),
        interpret=True,
    )(params, draft, logits, keys, bias)


@pytest.mark.parametrize(
    "rows,groups,skip_pad",
    [(8, V // 128, False), (16, V // 128, True), (32, 64, False), (5, 64, True)],
)
def test_rows_in_parent_matches_top_p_rows(rows, groups, skip_pad):
    pad = (rows - 1,) if skip_pad else ()
    args = _verify_inputs(rows, groups, seed=rows + groups, pad_rows=pad)
    want = np.asarray(_served_verify(*args, skip_pad))
    bias = jnp.arange(8 * 128, dtype=jnp.int32).reshape(8, 128)
    got, own = _parent_verify(*args, skip_pad, bias)
    np.testing.assert_array_equal(np.asarray(got), want)
    np.testing.assert_array_equal(np.asarray(own), np.asarray(bias) + 1)
    assert (want[:rows, 2] != 0).any()  # p(draft) lanes carry data
    if skip_pad:
        assert (want[rows - 1] == 0).all()


def test_rows_body_row0_slice():
    """rows_body with row0 (rows 3..7 of 8) equals the standalone call on those rows."""
    logits, keys, params, draft = _verify_inputs(8, 64, seed=3)
    want = tps.top_p_rows(logits[3:], keys[3:], params[:, 3:], draft[3:], interpret=True, full=True)

    def kernel(params_ref, draft_ref, logits_ref, keys_ref, out_ref):
        tps.rows_body(params_ref, draft_ref, logits_ref, keys_ref, out_ref,
                      *tps.rows_scratch(), rows=5, groups=64, lanes=128, keyed=True, full=True, row0=3)

    got = pl.pallas_call(
        kernel, in_specs=[SMEM, SMEM, VMEM, SMEM], out_specs=VMEM,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32), interpret=True,
    )(params, draft, logits, keys)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_rows_in_parent_negative_control():
    """Row 1's draft set to its sampled token (q(draft) = 0) or its stream key changed: row 1's word changes, the
    other rows' do not."""
    rows, groups = 16, 64
    logits, keys, params, draft = _verify_inputs(rows, groups, seed=7)
    bias = jnp.zeros((8, 128), jnp.int32)
    base, _ = _parent_verify(logits, keys, params, draft, False, bias)
    base = np.asarray(base)
    token = int(base[1, 0])
    for mutant in (
        (logits, keys, params, draft.at[1].set(token)),
        (logits, keys.at[1].add(12345), params, draft),
    ):
        got = np.asarray(_parent_verify(*mutant, False, bias)[0])
        assert not np.array_equal(got[1], base[1])
        np.testing.assert_array_equal(np.delete(got, 1, 0), np.delete(base, 1, 0))


# ---------------------------------------------------------------------------
# topp_vmem: threshold_in_parent / threshold_body
# ---------------------------------------------------------------------------


def _probs(rng, rows):
    """bf16 softmax rows with a peaked head and a long tail (the served bonus probabilities' shape)."""
    x = rng.standard_normal((rows, V)).astype(np.float32) * 2.0
    x[:, rng.integers(0, V, 16)] += 8.0
    e = np.exp(x - x.max(1, keepdims=True))
    return jnp.asarray(e / e.sum(1, keepdims=True)).astype(jnp.bfloat16)


def _p(rng, rows):
    return jnp.asarray(rng.choice([0.5, 0.8, 0.9, 0.95, 1.0], size=rows).astype(np.float32))


def _parent_threshold(cfg, probs, p, *, explicit_scratch, bias):
    """A parent kernel: p lane-broadcast in-kernel from an SMEM [rows] vector, its own output (bias * 2), the parts'
    scratch either the parent's own scratch operands or run_scoped (scratch=None)."""
    rows = cfg.rows
    scratch = tv.threshold_scratch(cfg) if explicit_scratch else []

    def kernel(p_smem, x_ref, bias_ref, o_ref, own_ref, p_vmem, *scr):
        sub = jax.lax.broadcasted_iota(jnp.int32, (rows, 128), 0)
        pv = jnp.zeros((rows, 128), jnp.float32)
        for r in range(rows):
            pv = jnp.where(sub == r, p_smem[r], pv)
        p_vmem[...] = pv
        own_ref[...] = bias_ref[...] * 2.0
        tv.threshold_in_parent(cfg, p_vmem, x_ref, o_ref, scratch=list(scr) if explicit_scratch else None)

    out, own = pl.pallas_call(
        kernel,
        in_specs=[SMEM, VMEM, VMEM],
        out_specs=(VMEM, VMEM),
        out_shape=(
            jax.ShapeDtypeStruct((rows, 128), jnp.float32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        ),
        scratch_shapes=[pltpu.VMEM((rows, 128), jnp.float32), *scratch],
        interpret=True,
    )(p, tv.pack_rows(probs) if cfg.packed else probs, bias)
    return out, own


@pytest.mark.parametrize("rows", [8, 16, 32])
@pytest.mark.parametrize("variant", ["served", "f32skip"])
def test_threshold_in_parent_matches_vmem_threshold(rows, variant):
    rng = np.random.default_rng(rows)
    probs, p = _probs(rng, rows), _p(rng, rows)
    kw = {}
    if variant == "f32skip":
        kw = dict(f32=True, skip=True, depth=3, packed=False)
    cfg = tv.threshold_config(rows, V, **kw)
    if variant == "served":
        assert tv.threshold_scratch(cfg) == []
        assert cfg.block_rows == (16 if rows == 32 else rows)
    else:
        assert len(tv.threshold_scratch(cfg)) == 2
    want = np.asarray(tv.vmem_threshold(probs, p, interpret=True, **kw))
    bias = jnp.full((8, 128), 1.5, jnp.float32)
    for explicit in (True, False):
        got, own = _parent_threshold(cfg, probs, p, explicit_scratch=explicit, bias=bias)
        got = np.asarray(got)
        np.testing.assert_array_equal(_bits(got[:, 0]), _bits(want))
        np.testing.assert_array_equal(_bits(got), _bits(np.broadcast_to(got[:, :1], got.shape)))
        np.testing.assert_array_equal(np.asarray(own), 3.0)
    assert (want > 0).sum() >= rows // 2  # real thresholds, not all -inf


def test_threshold_in_parent_negative_control():
    """Row 2's top_p changed: row 2's threshold changes, the others' do not; a row count without an XLA order is
    refused."""
    rows = 16
    rng = np.random.default_rng(5)
    probs = _probs(rng, rows)
    p = jnp.full((rows,), 0.9, jnp.float32)
    cfg = tv.threshold_config(rows, V)
    bias = jnp.zeros((8, 128), jnp.float32)
    base = np.asarray(_parent_threshold(cfg, probs, p, explicit_scratch=True, bias=bias)[0])[:, 0]
    got = np.asarray(_parent_threshold(cfg, probs, p.at[2].set(0.5), explicit_scratch=True, bias=bias)[0])[:, 0]
    assert _bits(got)[2] != _bits(base)[2]
    np.testing.assert_array_equal(np.delete(_bits(got), 2), np.delete(_bits(base), 2))
    with pytest.raises(ValueError):
        tv.threshold_config(24, 4096)
