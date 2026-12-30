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
"""`pow2_div` must agree with `//` and `%` for every int32 sign."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import pow2_div

_X = np.concatenate(
    [
        np.arange(-1100, 1100),
        np.array([np.iinfo(np.int32).min, np.iinfo(np.int32).max]),
    ]
).astype(np.int32)


@pytest.mark.parametrize("d", [1, 2, 4, 128, 256, 1024, 3, 12, 1000])
def test_matches_floor_division_and_modulo(d):
    x = jnp.asarray(_X)
    np.testing.assert_array_equal(pow2_div.floor_div(x, d), _X // d)
    np.testing.assert_array_equal(pow2_div.floor_mod(x, d), _X % d)


def _primitives(op, d):
    """The primitives `op(x, d)` traces to, inside nested jits too."""

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn.primitive.name
            for v in eqn.params.values():
                inner = getattr(v, "jaxpr", v)
                if hasattr(inner, "eqns"):
                    yield from walk(inner)

    closed = jax.make_jaxpr(lambda x: op(x, d))(jnp.zeros((8,), jnp.int32))
    return set(walk(closed.jaxpr)) - {"jit", "pjit"}


@pytest.mark.parametrize("d", [1, 2, 4, 1024])
def test_a_power_of_two_takes_a_shift_and_a_mask(d):
    assert _primitives(pow2_div.floor_div, d) == {"shift_right_arithmetic"}
    assert _primitives(pow2_div.floor_mod, d) == {"and"}


@pytest.mark.parametrize("d", [3, 12, 1000])
def test_other_divisors_keep_the_division(d):
    div = _primitives(pow2_div.floor_div, d)
    mod = _primitives(pow2_div.floor_mod, d)
    assert "div" in div and "shift_right_arithmetic" not in div
    assert "rem" in mod


@pytest.mark.parametrize("op", [pow2_div.floor_div, pow2_div.floor_mod])
@pytest.mark.parametrize("d", [0, -4])
def test_rejects_a_divisor_that_is_not_positive(op, d):
    with pytest.raises(ValueError, match="positive"):
        op(jnp.int32(5), d)
