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
"""kernels/shared_expert_stream.py against the ops it replaces.

On a TPU the reference is the served path: gmm_v2's gate_up (equal bit for
bit), then SiLU * up, the bf16 down projection and the gate as XLA computes
them (the chunked f32 down sum rounds once: within a bf16 ulp). Off a TPU the
kernel runs in interpret mode against the same math written in jnp; XLA:CPU
keeps excess precision across bf16 roundings, so there the check is a
relative error, which still catches a dropped chunk.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import shared_expert_stream as se

QB = se.QUANT_BLOCK


def _inputs(rows, hidden, inter, seed=0):
    r = np.random.default_rng(seed)
    x = jnp.asarray(r.standard_normal((rows, hidden)) * 0.8, jnp.bfloat16)
    w = r.standard_normal((hidden, 2 * inter)) * 0.02
    scale = np.abs(w.reshape(hidden // QB, QB, -1)).max(axis=1) / 448.0
    w13 = jnp.asarray(w / np.repeat(scale, QB, axis=0), jnp.float8_e4m3fn)
    w13_scale = jnp.asarray(scale.reshape(1, hidden // QB, 1, -1), jnp.float32)
    w2 = jnp.asarray(r.standard_normal((inter, hidden)) * 0.02, jnp.bfloat16)
    gate = jax.nn.sigmoid(jnp.asarray(r.standard_normal((rows, 1)), jnp.bfloat16))
    return x, gate, w13, w13_scale, w2


def _gate_up_jnp(x, w13, w13_scale):
    """gmm_v2's quantized path (activations FP8 per 512-column block, bf16
    accumulation over the K blocks, its op order), in jnp."""
    rows = x.shape[0]
    acc = jnp.zeros((rows, w13.shape[1]), jnp.bfloat16)
    for b in range(x.shape[1] // QB):
        block = x[:, b * QB : (b + 1) * QB]
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / 448.0
        inv = jnp.where(scale == 0, 0, 1 / scale)
        q = (block * inv).astype(jnp.float8_e4m3fn)
        part = jnp.matmul(
            q, w13[b * QB : (b + 1) * QB], preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        part *= scale
        part *= w13_scale[0, b].astype(jnp.bfloat16)
        acc += part
    return acc


def _tail(gu, gate, w2):
    inter = w2.shape[0]
    g = gu[:, :inter].astype(jnp.float32)
    h = (g / (1.0 + jnp.exp(-g))).astype(jnp.bfloat16) * gu[:, inter:]
    # f32 accumulation, as the MXU does for a bf16 dot (XLA:CPU would not).
    down = jnp.dot(h, w2, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return (gate * down).astype(jnp.bfloat16)


def _rel_err(a, b):
    a = np.asarray(a.astype(jnp.float32))
    b = np.asarray(b.astype(jnp.float32))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _max_ulps(a, b):
    a = np.asarray(a.astype(jnp.float32))
    b = np.asarray(b.astype(jnp.float32))
    ulp = np.maximum(np.abs(b), 1e-3) * 2.0**-7
    return float(np.max(np.abs(a - b) / ulp))


@pytest.mark.parametrize("chunk,slots", [(256, 2), (256, 3), (512, 2)])
def test_interpret_matches_jnp(chunk, slots):
    x, gate, w13, w13_scale, w2 = _inputs(16, 2048, 1024)
    want = _tail(_gate_up_jnp(x, w13, w13_scale), gate, w2)
    with pltpu.force_tpu_interpret_mode():
        got = se.shared_expert(x, gate, w13, w13_scale, w2, chunk=chunk, slots=slots)
    assert _rel_err(got, want) < 5e-3
    # Fault: the last chunk's down rows dropped must be caught.
    with pltpu.force_tpu_interpret_mode():
        bad = se.shared_expert(
            x, gate, w13, w13_scale, w2.at[-chunk:].set(0), chunk=chunk, slots=slots
        )
    assert _rel_err(bad, want) > 5e-2


def test_spec_refuses_partial_blocks():
    with pytest.raises(ValueError):
        se.Spec(64, 8192, 2048, chunk=128)
    with pytest.raises(ValueError):
        se.Spec(64, 7168, 2048)


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [64, 128])
def test_matches_served_path(rows):
    from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2

    x, gate, w13, w13_scale, w2 = _inputs(rows, 8192, 2048, seed=rows)
    gu = gmm_v2(
        lhs=x,
        rhs=w13[None],
        group_sizes=jnp.array([rows], jnp.int32),
        rhs_scale=w13_scale,
        group_offset=jnp.array([0], jnp.int32),
        preferred_element_type=x.dtype,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    want = jax.jit(_tail)(gu, gate, w2)
    got = jax.jit(se.shared_expert)(x, gate, w13, w13_scale, w2)
    assert _max_ulps(got, want) <= 2.0
