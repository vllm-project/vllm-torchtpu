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
"""Hy4-Flash fused iHC mix against the model's original per-op math."""

import re

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_off_tpu
from vllm_torchtpu.models.hy_v4_flash.kernels import hc


@pytest.fixture(autouse=True)
def _v6e_off_tpu():
    """Off a TPU, the kernels' `row_spec` asks `pltpu.get_tpu_info()` for a
    v6e's tiling."""
    with v6e_off_tpu():
        yield


HC, DIM, TOKENS = 4, 384, 40
EPS, HC_EPS, MAGNITUDE = 1e-6, 1e-6, 2.0
# The layer's entries in stacks of 21 layers' copies: its norm weight in the
# last, partial tile of 16 bf16 rows.
LAYERS, SCALE_AT, BASE_AT, NORM_AT, OUT_NORM_AT = 21, 5, 2, 18, 3


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _stack(entry, index, rng, num=LAYERS, columns=False):
    """`entry` as entry `index` of a stack of `num` others like it: rows
    `[num, d]`, or columns `[d, num]`."""
    stack = (rng.standard_normal((num, len(entry))) + entry.mean()).astype(np.float32)
    if entry.dtype == ml_dtypes.bfloat16:
        stack = stack.astype(ml_dtypes.bfloat16)
    stack[index] = entry
    return stack.T.copy() if columns else stack


def _rms_norm(x, weight):
    """The TPU RMSNorm: f32 throughout, one bf16 cast."""
    x = np.asarray(x, np.float64)
    return _bf16(x / np.sqrt((x**2).mean(-1, keepdims=True) + EPS) * weight)


def _reference(hidden, out, post, hc_fn, scale, base, weight, out_weight=None):
    """`HCLayer.post`, `HCPre` and the TPU RMSNorm, on `[T, hc, d]` streams."""
    streams = hidden.reshape(TOKENS, HC, DIM)
    if out is not None and out_weight is not None:
        out = _rms_norm(out, out_weight)
    if out is not None:
        streams = _bf16(post[:, :, None] * out[:, None, :] + streams)
    flat = streams.reshape(TOKENS, -1).astype(np.float64)
    rstd = 1.0 / np.sqrt((flat**2).mean(-1, keepdims=True) + EPS)
    mixes = flat @ hc_fn.T.astype(np.float64) * rstd
    pre = _sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + HC_EPS
    new_post = MAGNITUDE * _sigmoid(mixes[:, HC:] * scale[1] + base[HC:]) + HC_EPS
    y = _bf16((pre[:, :, None] * streams).sum(1))
    return streams.reshape(TOKENS, -1), _rms_norm(y, weight), new_post


@pytest.mark.parametrize(
    ("add", "out_norm"),
    [(False, False), (True, False), (True, True)],
    ids=["mix", "add_mix", "norm_add_mix"],
)
def test_hc_mix_matches_reference(add, out_norm):
    rng = np.random.default_rng(0)
    hidden = _bf16(rng.standard_normal((TOKENS, HC * DIM)))
    out = _bf16(rng.standard_normal((TOKENS, DIM)) * 3) if add else None
    post = rng.uniform(0.0, 2.0, (TOKENS, HC)).astype(np.float32) if add else None
    hc_fn = (rng.standard_normal((2 * HC, HC * DIM)) * 0.02).astype(np.float32)
    scale = np.asarray([0.7, 1.3], np.float32)
    base = rng.standard_normal(2 * HC).astype(np.float32)
    weight = _bf16(rng.uniform(0.5, 1.5, DIM))
    out_weight = _bf16(rng.uniform(0.5, 1.5, DIM)) if out_norm else None
    stacks = [
        jnp.asarray(_stack(scale, SCALE_AT, rng, columns=True)),
        jnp.asarray(_stack(base, BASE_AT, rng, columns=True)),
        jnp.asarray(_stack(weight.astype(ml_dtypes.bfloat16), NORM_AT, rng)),
    ]
    indices = [SCALE_AT, BASE_AT, NORM_AT]
    if out_norm:
        assert out_weight is not None
        stacks.append(
            jnp.asarray(_stack(out_weight.astype(ml_dtypes.bfloat16), OUT_NORM_AT, rng))
        )
        indices.append(OUT_NORM_AT)

    got = jax.jit(
        lambda *a: hc.hc_mix(
            *a[:8],
            hc_rms_eps=EPS,
            hc_eps=HC_EPS,
            magnitude=MAGNITUDE,
            norm_eps=EPS,
            out_norm_weight=a[8] if out_norm else None,
            out_norm_eps=EPS,
            block_tokens=16,
            interpret=jax.default_backend() != "tpu",
        )
    )(
        jnp.asarray(hidden, jnp.bfloat16),
        None if out is None else jnp.asarray(out, jnp.bfloat16),
        None if post is None else jnp.asarray(post),
        jnp.asarray(hc_fn),
        *stacks[:3],
        jnp.asarray(indices, jnp.int32),
        *stacks[3:],
    )
    want = _reference(hidden, out, post, hc_fn, scale, base, weight, out_weight)
    new_hidden, x, new_post = (np.asarray(v, np.float32) for v in got)
    # The streams round the same f32 sum; one bf16 step apart at most.
    np.testing.assert_allclose(new_hidden, want[0], rtol=1 / 128, atol=0)
    np.testing.assert_allclose(new_post, want[2], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x, want[1], rtol=2 / 128, atol=1e-2)


@pytest.mark.parametrize(
    ("add", "out_norm"),
    [(False, False), (True, False), (True, True)],
    ids=["mix", "add_mix", "norm_add_mix"],
)
def test_one_stream_matches_its_repeated_streams(add, out_norm):
    """One stream `[T, d]` stands for `hc` equal streams, bit for bit."""
    rng = np.random.default_rng(1)
    stream = jnp.asarray(rng.standard_normal((TOKENS, DIM)), jnp.bfloat16)
    out = jnp.asarray(rng.standard_normal((TOKENS, DIM)) * 3, jnp.bfloat16)
    post = jnp.asarray(rng.uniform(0.0, 2.0, (TOKENS, HC)), jnp.float32)
    hc_fn = jnp.asarray(rng.standard_normal((2 * HC, HC * DIM)) * 0.02, jnp.float32)
    # Stacks of one layer's entries.
    scale = jnp.asarray([[0.7], [1.3]], jnp.float32)
    base = jnp.asarray(rng.standard_normal((2 * HC, 1)), jnp.float32)
    weight = jnp.asarray(rng.uniform(0.5, 1.5, (1, DIM)), jnp.bfloat16)
    out_weight = jnp.asarray(rng.uniform(0.5, 1.5, (1, DIM)), jnp.bfloat16)
    indices = jnp.zeros(4 if out_norm else 3, jnp.int32)

    def mix(hidden):
        return hc.hc_mix(
            hidden,
            out if add else None,
            post if add else None,
            hc_fn,
            scale,
            base,
            weight,
            indices,
            hc_rms_eps=EPS,
            hc_eps=HC_EPS,
            magnitude=MAGNITUDE,
            norm_eps=EPS,
            out_norm_weight=out_weight if out_norm else None,
            out_norm_eps=EPS,
            block_tokens=16,
            interpret=jax.default_backend() != "tpu",
        )

    one = [np.asarray(v, np.float32) for v in jax.jit(mix)(stream)]
    repeated = jnp.tile(stream, (1, HC))
    want = [np.asarray(v, np.float32) for v in jax.jit(mix)(repeated)]
    # Without `out` the streams come back as given.
    np.testing.assert_array_equal(
        one[0], want[0] if add else np.asarray(stream, np.float32)
    )
    np.testing.assert_array_equal(one[1], want[1])
    np.testing.assert_array_equal(one[2], want[2])


@pytest.mark.parametrize("add", [False, True], ids=["mix", "add_mix"])
def test_stacks_go_straight_to_the_kernel(add):
    """The stacks of scales, biases and norm weights, and the indices,
    reach the Mosaic call as they are: no XLA op slices the layer's entries
    out of them around every call."""
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    spec = jax.ShapeDtypeStruct
    gates = (
        spec((2 * HC, HC * DIM), f32),
        spec((2, LAYERS), f32),
        spec((2 * HC, LAYERS), f32),
        spec((LAYERS, DIM), bf16),
        spec((4 if add else 3,), i32),
    )
    kw = dict(hc_rms_eps=EPS, hc_eps=HC_EPS, magnitude=MAGNITUDE, norm_eps=EPS)
    if add:
        args = (spec((TOKENS, HC * DIM), bf16), spec((TOKENS, DIM), bf16))
        args += (spec((TOKENS, HC), f32), *gates, spec((LAYERS, DIM), bf16))

        def fn(hidden, out, post, hc_fn, scale, base, weight, indices, out_weight):
            return hc.hc_mix(
                hidden,
                out,
                post,
                hc_fn,
                scale,
                base,
                weight,
                indices,
                out_norm_weight=out_weight,
                **kw,
            )

        stack_args = (4, 5, 6, 7, 8)
    else:
        args = (spec((TOKENS, HC * DIM), bf16), *gates)

        def fn(hidden, hc_fn, scale, base, weight, indices):
            return hc.hc_mix(
                hidden, None, None, hc_fn, scale, base, weight, indices, **kw
            )

        stack_args = (2, 3, 4, 5)
    mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice("TPU v6 lite", 1, "tpu")
    )
    with use_abstract_mesh(mesh):
        text = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    (operands,) = re.findall(r"@tpu_custom_call\(([^)]*)\)", text)
    for arg in stack_args:
        assert f"%arg{arg}" in operands.split(", "), (arg, operands)


@pytest.mark.tpu_test
@pytest.mark.parametrize("add", [False, True], ids=["mix", "norm_add_mix"])
def test_hc_mix_estimates_three_gate_passes_and_its_streams(add):
    f32, bf16 = jnp.float32, jnp.bfloat16
    width, gates = HC * DIM, 2 * HC
    args = [
        jnp.zeros((TOKENS, width), bf16),
        jnp.zeros((TOKENS, DIM), bf16) if add else None,
        jnp.zeros((TOKENS, HC), f32) if add else None,
        jnp.zeros((gates, width), f32),
        jnp.zeros((2, LAYERS), f32),
        jnp.zeros((gates, LAYERS), f32),
        jnp.zeros((LAYERS, DIM), bf16),
        jnp.zeros((4 if add else 3,), jnp.int32),
        jnp.zeros((LAYERS, DIM), bf16) if add else None,
    ]
    kw = dict(hc_rms_eps=EPS, hc_eps=HC_EPS, magnitude=MAGNITUDE, norm_eps=EPS)
    got = kernel_cost_estimates(
        lambda *a: hc.hc_mix(*a[:8], out_norm_weight=a[8], **kw), *args
    )["hy4_flash_hc_add_mix" if add else "hy4_flash_hc_mix"]
    # The gates (three bf16 passes) and the reduction; the add of `out`.
    assert got["flops"] == 6 * TOKENS * width * gates + (4 + 2 * add) * TOKENS * width
    assert got["transcendentals"] == TOKENS * (gates + 2 + add)
    # A norm's tile is the chip's sublane tiling of bf16 rows.
    tile = pltpu.get_tpu_info().get_sublane_tiling(bf16)
    gate_bytes = 4 * (gates * width + 2 * LAYERS + gates * LAYERS) + 2 * tile * DIM
    outputs = TOKENS * (2 * DIM + 4 * HC)  # x and post
    want = 4 * len(args[7]) + 2 * TOKENS * width + gate_bytes + outputs
    if add:  # out and post in, the streams out, the out norm's tile
        want += 2 * TOKENS * DIM + 4 * TOKENS * HC + 2 * TOKENS * width + 2 * tile * DIM
    assert got["bytes_accessed"] == want
