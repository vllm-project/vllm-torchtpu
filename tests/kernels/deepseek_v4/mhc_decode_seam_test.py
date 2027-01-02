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


def test_decode_and_prefill_gate_layouts_agree_in_interpret_mode() -> None:
    """The decode seam's gates (``stack_products_t`` / ``mhc_gate_logits_t``,
    tokens on lanes, K split or not) against the prefill pieces' gates
    (``mixes_from_stack`` / ``mhc_gate_logits_in_block``) and a float64
    reference, inside a kernel."""
    import functools

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tokens, k, hc_mult = 16, 512, 4
    hc_mult3 = (2 + hc_mult) * hc_mult
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((tokens, k)), jnp.bfloat16)
    fn = jnp.asarray(rng.standard_normal((hc_mult3, k)) * 0.01, jnp.float32)
    sqrsum = jnp.asarray(rng.uniform(1.0, 2.0, (tokens, 1)), jnp.float32)
    table = jnp.asarray(rng.uniform(0.5, 1.5, utils.GATE_TABLE_SHAPE), jnp.float32)
    consts = (hc_mult, k // hc_mult, 1e-6, 1e-6, 2.0)

    def kernel(x_ref, fn_ref, sqr_ref, table_ref, *out_refs, split_k):
        rows = utils.mhc_gate_logits_in_block(
            utils.mixes_from_stack(x_ref[...], fn_ref[...]),
            sqr_ref[...],
            table_ref[...],
            *consts,
        )
        lanes = utils.mhc_gate_logits_t(
            utils.stack_products_t(x_ref[...], fn_ref, split_k=split_k),
            sqr_ref[...],
            table_ref[...],
            *consts,
        )
        for ref, v in zip(out_refs, (*rows, *lanes), strict=True):
            ref[...] = v

    m, n = hc_mult, hc_mult * hc_mult
    shapes = [(tokens, m), (tokens, m), (tokens, n)] * 2
    shapes[5] = (n, tokens)
    x64 = np.asarray(x, np.float64)
    mixes = x64 @ np.asarray(fn, np.float64).T
    logits = mixes / np.sqrt(np.asarray(sqrsum, np.float64) / k + 1e-6)
    logits = logits * np.asarray(table)[0, :hc_mult3] + np.asarray(table)[1, :hc_mult3]
    want = (
        1 / (1 + np.exp(-logits[:, :m])) + 1e-6,
        2 / (1 + np.exp(-logits[:, m : 2 * m])),
        logits[:, 2 * m :],
    )
    for split_k in (False, True):
        with pltpu.force_tpu_interpret_mode():
            got = pl.pallas_call(
                functools.partial(kernel, split_k=split_k),
                out_shape=[jax.ShapeDtypeStruct(s, jnp.float32) for s in shapes],
            )(x, utils.stack_fn3(fn), sqrsum, table)
        for g, w in zip(got[:3], want, strict=True):
            np.testing.assert_allclose(np.asarray(g), w, rtol=1e-4, atol=1e-5)
        # The same ops per element as the rows' layout (bitwise on tpu7x); a
        # CPU build may contract a multiply-add in one layout and not the other.
        for g, w in zip(got[3:], (got[0], got[1], got[2].T), strict=True):
            np.testing.assert_allclose(
                np.asarray(g), np.asarray(w), rtol=1e-6, atol=1e-6
            )
