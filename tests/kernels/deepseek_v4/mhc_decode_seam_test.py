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
"""``utils.decode_seam_params``: what a gated mHC kernel call declares."""

import pytest

from vllm_torchtpu.kernels.deepseek_v4.mhc import utils

MIB = 1024 * 1024


@pytest.mark.parametrize("num_tokens", [16, 32, utils.DECODE_SEAM_TOKENS])
def test_decode_calls_declare_their_need_and_a_cost(num_tokens: int) -> None:
    declared, cost = utils.decode_seam_params(
        num_tokens, 14 * MIB, utils.DEFAULT_VMEM_LIMIT_BYTES, bytes_accessed=5 * MIB
    )
    assert declared == 14 * MIB + utils.DECODE_SEAM_VMEM_MARGIN_BYTES
    assert cost is not None
    assert cost.flops == utils.DECODE_SEAM_COST_FLOPS
    assert cost.bytes_accessed == 5 * MIB


def test_decode_declaration_never_exceeds_the_limit() -> None:
    declared, _ = utils.decode_seam_params(32, 120 * MIB, 64 * MIB, bytes_accessed=0)
    assert declared == 64 * MIB


def test_larger_calls_keep_the_limit_and_no_cost() -> None:
    declared, cost = utils.decode_seam_params(
        utils.DECODE_SEAM_TOKENS + 16,
        14 * MIB,
        utils.DEFAULT_VMEM_LIMIT_BYTES,
        bytes_accessed=5 * MIB,
    )
    assert declared == utils.DEFAULT_VMEM_LIMIT_BYTES
    assert cost is None


def test_operands_in_hbm_is_bit_exact_in_interpret_mode() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel as fpp

    tokens, hidden, hc_mult = 16, 256, 4
    rng = np.random.default_rng(0)

    def arr(shape, dtype, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    args = (
        arr((tokens, hidden), jnp.bfloat16),
        arr((tokens, hc_mult * hidden), jnp.bfloat16),
        jnp.asarray(rng.uniform(0.5, 1.5, (tokens, hc_mult)), jnp.float32),
        jnp.asarray(rng.uniform(0.0, 0.5, (tokens, hc_mult * hc_mult)), jnp.float32),
        arr((3 * 24, hc_mult * hidden), jnp.bfloat16, 0.01),
        jnp.asarray(rng.uniform(0.5, 1.5, utils.GATE_TABLE_SHAPE), jnp.float32),
        jnp.asarray(rng.uniform(0.5, 1.5, (1, hidden)), jnp.float32),
    )
    consts = (1e-6, 1e-6, 1e-6, 2.0, 20, 1e-5)
    with pltpu.force_tpu_interpret_mode():
        want = fpp.fused_post_pre_gated(*args, *consts)
        got = fpp.fused_post_pre_gated(*args, *consts, operands_in_hbm=True)
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_outputs_in_hbm_is_bit_exact_in_interpret_mode() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.deepseek_v4.mhc import fused_post_pre_kernel as fpp

    tokens, hidden, hc_mult = 16, 256, 4
    rng = np.random.default_rng(1)

    def arr(shape, dtype, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    args = (
        arr((tokens, hidden), jnp.bfloat16),
        arr((tokens, hc_mult * hidden), jnp.bfloat16),
        jnp.asarray(rng.uniform(0.5, 1.5, (tokens, hc_mult)), jnp.float32),
        jnp.asarray(rng.uniform(0.0, 0.5, (tokens, hc_mult * hc_mult)), jnp.float32),
        arr((3 * 24, hc_mult * hidden), jnp.bfloat16, 0.01),
        jnp.asarray(rng.uniform(0.5, 1.5, utils.GATE_TABLE_SHAPE), jnp.float32),
        jnp.asarray(rng.uniform(0.5, 1.5, (1, hidden)), jnp.float32),
    )
    consts = (1e-6, 1e-6, 1e-6, 2.0, 20, 1e-5)
    with pltpu.force_tpu_interpret_mode():
        want = fpp.fused_post_pre_gated(*args, *consts)
        got = fpp.fused_post_pre_gated(*args, *consts, streams_in_hbm=True)
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_tokens_on_lanes_gates_are_the_row_layout_gates_transposed() -> None:
    """``mixes_from_stack_t`` / ``mhc_gate_logits_t`` (the decode seam's
    layout) against ``mixes_from_stack`` / ``mhc_gate_logits_in_block``."""
    import jax.numpy as jnp
    import numpy as np

    tokens, k, hc_mult = 16, 512, 4
    hc_mult3 = (2 + hc_mult) * hc_mult
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((tokens, k)), jnp.bfloat16)
    fn_stack = jnp.asarray(rng.standard_normal((3 * hc_mult3, k)) * 0.01, jnp.bfloat16)
    sqrsum = jnp.asarray(rng.uniform(1.0, 2.0, (tokens, 1)), jnp.float32)
    table = jnp.asarray(rng.uniform(0.5, 1.5, utils.GATE_TABLE_SHAPE), jnp.float32)
    consts = (hc_mult, k // hc_mult, 1e-6, 1e-6, 2.0)

    mixes = utils.mixes_from_stack(x, fn_stack)
    mixes_t = utils.mixes_from_stack_t(x, fn_stack)
    np.testing.assert_array_equal(np.asarray(mixes_t), np.asarray(mixes).T)

    want = utils.mhc_gate_logits_in_block(mixes, sqrsum, table, *consts)
    got = utils.mhc_gate_logits_t(mixes_t, sqrsum, table, *consts)
    # The same ops per element (bitwise on TPU); a CPU build may contract a
    # multiply-add in one layout and not the other.
    for g, w in zip(got, (want[0], want[1], want[2].T), strict=True):
        assert g.shape == w.shape
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=2e-7, atol=0)
