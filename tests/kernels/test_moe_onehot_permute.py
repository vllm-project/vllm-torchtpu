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
"""Blockwise one-hot MoE permute: CPU trace, interpret-mode and TPU checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.utils.interpret import v6e_device, v6e_interpreter
from vllm_torchtpu.kernels.megablox import moe_onehot_permute


def _inputs(num_tokens, hidden, routes, seed=0):
    rng = np.random.default_rng(seed)
    hidden_states = jnp.asarray(
        rng.standard_normal((num_tokens, hidden)), dtype=jnp.bfloat16
    )
    token_ids = rng.integers(0, num_tokens, routes).astype(np.int32)
    return hidden_states, token_ids


def _check(out, hidden_states, token_ids, valid):
    out = np.asarray(out.astype(jnp.float32))
    want = np.asarray(hidden_states.astype(jnp.float32))[token_ids[:valid]]
    np.testing.assert_array_equal(out[:valid], want)
    # The rest of the last computed block is zero.
    block = moe_onehot_permute._ROUTE_BLOCK_SIZE
    end = -(-max(valid, 1) // block) * block
    assert not out[valid:end].any()


def test_16384_routes_of_1024_tokens_trace_on_cpu():
    with v6e_device():
        out = jax.eval_shape(
            moe_onehot_permute.blockwise_onehot_permute,
            jax.ShapeDtypeStruct((1024, 1536), jnp.bfloat16),
            jax.ShapeDtypeStruct((16384,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
    assert out.shape == (16384, 1536)
    assert out.dtype == jnp.bfloat16


@pytest.mark.parametrize("valid", [0, 1, 127, 130, 512])
def test_valid_prefix_matches_gather_in_interpret_mode(valid):
    hidden_states, token_ids = _inputs(64, 256, 512)
    with v6e_interpreter():
        out = moe_onehot_permute.blockwise_onehot_permute(
            hidden_states, jnp.asarray(token_ids), jnp.array([valid], jnp.int32)
        )
    _check(out, hidden_states, token_ids, valid)


@pytest.mark.parametrize(
    "num_tokens,hidden,routes,dtype,supported",
    [
        (64, 256, 512, jnp.bfloat16, True),
        (64, 256, 500, jnp.bfloat16, False),  # routes not block aligned
        (64, 200, 512, jnp.bfloat16, False),  # hidden not MXU aligned
        (60, 256, 512, jnp.bfloat16, False),  # tokens not sublane aligned
        (64, 256, 512, jnp.float32, False),
        (1 << 16, 1536, 512, jnp.bfloat16, False),  # hidden states over VMEM
    ],
)
def test_support_checks(num_tokens, hidden, routes, dtype, supported):
    with v6e_device():
        assert (
            moe_onehot_permute.can_use_blockwise_onehot_permute(
                jax.ShapeDtypeStruct((num_tokens, hidden), dtype),
                jax.ShapeDtypeStruct((routes,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
            )
            is supported
        )


def test_support_check_is_false_on_a_host_with_no_tpu():
    """A shape the kernel takes on a v6e (`test_support_checks`): with no TPU
    the check answers False, so `fused_moe_gmm` runs its plain gather, where
    reading the chip's sizes would raise."""
    if pltpu.is_tpu_device():
        pytest.skip("needs a host with no TPU")
    assert not moe_onehot_permute.can_use_blockwise_onehot_permute(
        jax.ShapeDtypeStruct((64, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((512,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("valid", [0, 2000, 16384])
def test_ep_prefill_shape_matches_gather_on_tpu(valid):
    # An EP-8 prefill chunk: 1024 tokens, top-16, a 1536-wide latent.
    hidden_states, token_ids = _inputs(1024, 1536, 16384)
    out = moe_onehot_permute.blockwise_onehot_permute(
        hidden_states, jnp.asarray(token_ids), jnp.array([valid], jnp.int32)
    )
    _check(out, hidden_states, token_ids, valid)
