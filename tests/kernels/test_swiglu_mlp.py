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
"""The fused SwiGLU MLP against the unfused math in XLA: on a TPU, and at a
small shape in the Pallas interpreter.

Only the matmuls' accumulation order and XLA's fusion of the elementwise
ops differ, so the output may differ from the reference by the bf16
rounding of an intermediate.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_device, v6e_interpreter
from vllm_torchtpu.kernels import swiglu_mlp

HIDDEN = 3072
# Hy4-Flash's dense layer 0 on 8 chips.
LAYER0_INTER = 1728


def _dense_inter() -> int:
    """Hy4-Flash's layer 0 intermediate where its weights fit a quarter of
    the chip's VMEM (a v6e), else the largest multiple of 16 that fits (896
    on a v7x's 64 MiB)."""
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes
    fits = vmem // 4 // (6 * HIDDEN) // 16 * 16
    return min(LAYER0_INTER, fits)


@jax.jit
def _reference(x, w_gate_up, w_down):
    inter = w_down.shape[0]
    gate_up = jnp.dot(x, w_gate_up.T, preferred_element_type=jnp.float32)
    gate_up = gate_up.astype(jnp.bfloat16)
    act = jax.nn.silu(gate_up[:, :inter].astype(jnp.float32)).astype(jnp.bfloat16)
    hidden = act.astype(jnp.float32) * gate_up[:, inter:].astype(jnp.float32)
    out = jnp.dot(hidden.astype(jnp.bfloat16), w_down)
    return out.astype(jnp.bfloat16)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens, inter",
    [
        (16, 192),  # decode, Hy4-Flash's shared expert on 8 chips
        (16, None),  # decode, the dense layer 0 (`_dense_inter`)
        (600, 192),  # a partial last token block
        (512, None),  # two whole token blocks
    ],
)
def test_swiglu_mlp_matches_unfused_math(num_tokens, inter):
    inter = _dense_inter() if inter is None else inter
    rng = np.random.default_rng(num_tokens + inter)

    def array(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    args = (
        array(num_tokens, HIDDEN),
        array(2 * inter, HIDDEN, scale=HIDDEN**-0.5),
        array(inter, HIDDEN, scale=inter**-0.5),
    )
    got = np.asarray(swiglu_mlp.swiglu_mlp(*args), np.float32)
    want = np.asarray(_reference(*args), np.float32)
    assert got.shape == want.shape
    # Two to four bf16 ulps of the largest value: an intermediate rounded the
    # other way, carried through the down projection.
    tol = 2.0**-6 * np.abs(want).max()
    np.testing.assert_allclose(got, want, rtol=0, atol=tol)
    assert np.mean(got == want) > 0.3, "too few bit-exact values"


def test_swiglu_mlp_matches_unfused_math_in_the_interpreter():
    """The same check on a host with no TPU, at a 192-wide intermediate."""
    with v6e_interpreter():
        test_swiglu_mlp_matches_unfused_math(16, 192)


def test_swiglu_mlp_rejects_a_split_inside_a_tile():
    # Raised before any query of the chip, so it runs on any host.
    args = (
        jnp.zeros((16, HIDDEN), jnp.bfloat16),
        jnp.zeros((2 * 200, HIDDEN), jnp.bfloat16),
        jnp.zeros((200, HIDDEN), jnp.bfloat16),
    )
    with pytest.raises(NotImplementedError, match="16-row tile"):
        swiglu_mlp.swiglu_mlp(*args)


@pytest.mark.tpu_test
def test_swiglu_mlp_estimates_three_matmuls_and_a_silu_per_value():
    x = jnp.zeros((16, HIDDEN), jnp.bfloat16)
    w_gate_up = jnp.zeros((2 * 192, HIDDEN), jnp.bfloat16)
    w_down = jnp.zeros((192, HIDDEN), jnp.bfloat16)
    got = kernel_cost_estimates(swiglu_mlp.swiglu_mlp, x, w_gate_up, w_down)
    assert got["swiglu_mlp"] == {
        "flops": 3 * 2 * 16 * HIDDEN * 192,
        "transcendentals": 16 * 192,
        "bytes_accessed": (16 + 384 + 192 + 16) * HIDDEN * 2,
        "remote_bytes_transferred": 0,
    }


V6E, V7X = 128 * 2**20, 64 * 2**20  # VMEM bytes per TensorCore


def test_swiglu_block_fits_the_weights_and_the_buffers():
    # Hy4-Flash's layer 0 keeps 256 tokens on a v6e: 48.4 MB of 50.3 MB.
    assert swiglu_mlp.swiglu_block(8192, HIDDEN, LAYER0_INTER, 256, V6E) == 256
    # 15.2 MiB of weights pass a v7x's quarter of VMEM; 256 tokens would
    # need 36.6 MB and 128 tokens 26.2 MB of the 24 MiB limit.
    assert swiglu_mlp.swiglu_block(512, 6144, 432, 256, V7X) == 64
    with pytest.raises(NotImplementedError, match="shard the MLP"):
        swiglu_mlp.swiglu_block(512, 6144, 432, 256, 32 * 2**20)


def test_swiglu_mlp_rejects_weights_past_a_quarter_of_vmem():
    """Traced for a v6e on any host: 3 * 2,112 * 3,072 bf16 weights are
    37.1 MiB, above a quarter of its 128 MiB."""
    shapes = [
        jax.ShapeDtypeStruct(shape, jnp.bfloat16)
        for shape in ((16, HIDDEN), (2 * 2112, HIDDEN), (2112, HIDDEN))
    ]
    with v6e_device(), pytest.raises(NotImplementedError, match="keeps its weights"):
        jax.eval_shape(swiglu_mlp.swiglu_mlp, *shapes)
