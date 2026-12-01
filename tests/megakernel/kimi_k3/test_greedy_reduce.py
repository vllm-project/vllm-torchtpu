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
"""The greedy verify acceptance in one reduction per argmax
(``KernelConfig.verify_greedy_reduce_shapes``) decides as the argmax and
``take_along_axis`` form does."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.kimi_k3 import sampling

pytestmark = pytest.mark.cpu_test


def test_argmax_carrying_takes_the_argmax_and_its_id():
    rng = np.random.default_rng(0)
    # Few distinct values: many ties; -inf, signed zeros and one NaN row.
    values = rng.choice([-np.inf, -1.0, -0.0, 0.0, 2.0], (32, 64)).astype(np.float32)
    values[5, 17] = np.nan
    values[6] = -np.inf
    ids = rng.integers(0, 1 << 20, values.shape).astype(np.int32)
    for axis in (0, 1):
        maximum, index, carried = sampling._argmax_carrying(
            jnp.asarray(values), axis, (jnp.asarray(ids),)
        )
        want = np.asarray(jnp.argmax(jnp.asarray(values), axis=axis))
        np.testing.assert_array_equal(np.asarray(index), want)
        np.testing.assert_array_equal(
            np.asarray(carried),
            np.take_along_axis(ids, np.expand_dims(want, axis), axis).squeeze(axis),
        )
        picked = np.take_along_axis(values, np.expand_dims(want, axis), axis).squeeze(
            axis
        )
        np.testing.assert_array_equal(np.asarray(maximum), picked)  # -0.0 == 0.0


@pytest.mark.parametrize("synthetic", [False, True])
def test_one_reduce_acceptance_matches_take_along_axis(synthetic):
    rng = np.random.default_rng(int(synthetic))
    requests, rows, width = 12, 4, 256
    logits = rng.integers(-3, 3, (requests * rows, width)).astype(np.float32)
    targets = np.argmax(logits, axis=1).reshape(requests, rows)
    tokens = rng.integers(0, width, (requests, rows)).astype(np.int32)
    tokens[::2, 1:] = targets[::2, :-1]  # half the requests accept drafts
    tokens[::4, 2] = (targets[::4, 1] + 1) % width
    positions = rng.integers(0, 9000, requests).astype(np.int32)
    modes = rng.integers(0, 2, requests).astype(np.int32)
    parameters = (
        np.zeros(requests, np.float32),
        np.ones(requests, np.float32),
        np.zeros(requests, np.int32),
        rng.integers(0, 1 << 30, requests).astype(np.int32),
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("tp",))

    def decide(one_reduce):
        def body(logits, tokens, positions, modes, *parameters):
            return sampling.verify_acceptance(
                logits,
                tokens,
                positions,
                modes,
                parameters,
                synthetic_rates=(1.0, 0.87, 0.5) if synthetic else None,
                one_reduce=one_reduce,
            )

        return np.asarray(
            jax.jit(
                jax.shard_map(
                    body, mesh=mesh, in_specs=(P(),) * 8, out_specs=P(), check_vma=False
                )
            )(logits, tokens, positions, modes, *parameters)
        )

    want = decide(False)
    assert len(set(want[:, 0])) > 1  # the counts vary
    np.testing.assert_array_equal(decide(True), want)


def test_take_entries_wraps_and_fills_as_take_along_axis():
    rng = np.random.default_rng(2)
    values = jnp.asarray(rng.integers(-(1 << 30), 1 << 30, (64, 4)), jnp.int32)
    entries = jnp.asarray(rng.integers(-6, 7, 64), jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(sampling._take_entries(values, entries)),
        np.asarray(jnp.take_along_axis(values, entries[:, None], axis=1)[:, 0]),
    )
