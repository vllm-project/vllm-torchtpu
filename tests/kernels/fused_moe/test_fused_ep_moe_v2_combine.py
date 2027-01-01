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
"""The arrival combine kernel against the combine's arithmetic, bit for bit.

The combine is out[i] = bf16(sum_k f32(arrivals[pos[i, k]]) * coef[i, k]) with
the terms added in slot order k = 0..topk-1 in f32 and rounded once. The
reference spells exactly that in XLA on the same backend, so any change to the
term order, a cast point, a row or a token's place in the output shows up as a
bit difference. CPU cases run the Pallas interpreter; TPU cases compile it.
"""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2 import kernel
from vllm_torchtpu.kernels.fused_moe.v2.host import ROWBLK, align_up

TOPK = 6
E_TOTAL = 384


@pytest.fixture(
    params=[
        pytest.param(True, marks=pytest.mark.cpu_test, id="cpu"),
        pytest.param(False, id="tpu"),
    ]
)
def interpret(request: pytest.FixtureRequest, monkeypatch) -> bool:
    if request.param:
        if jax.default_backend() != "cpu":
            pytest.skip("the Pallas interpreter shares jit caches with a TPU")
        # The interpreter has no device record to read the VMEM budget from.
        monkeypatch.setattr(kernel.host, "vmem_limit", lambda info=None: 64 << 20)
    elif jax.default_backend() != "tpu":
        pytest.skip("Native Pallas lowering requires a TPU")
    return request.param


def _routing(t_local, lane_blocks, seed):
    """Arrivals, coefficients and arrival rows of a real routing's layout.

    Arrival rows are grouped by expert, each expert's run padded to ROWBLK,
    so a token's topk rows land far apart in the buffer.
    """
    rng = np.random.default_rng(seed)
    weights = rng.zipf(1.3, E_TOTAL).astype(np.float64)
    ids = np.stack(
        [
            rng.choice(E_TOTAL, TOPK, replace=False, p=weights / weights.sum())
            for _ in range(t_local)
        ]
    ).reshape(-1)
    counts = np.bincount(ids, minlength=E_TOTAL)
    starts = np.concatenate([[0], np.cumsum(-(-counts // ROWBLK) * ROWBLK)[:-1]])
    seen = np.zeros(E_TOTAL, np.int64)
    pos = np.empty_like(ids)
    for j in np.argsort(ids, kind="stable"):
        pos[j] = starts[ids[j]] + seen[ids[j]]
        seen[ids[j]] += 1
    recv_rows = align_up(t_local * TOPK + (ROWBLK - 1) * E_TOTAL, ROWBLK)
    arrivals = jnp.asarray(
        np.clip(rng.standard_normal((recv_rows, lane_blocks, 128)) * 96, -448, 448)
    ).astype(jnp.float8_e4m3fn)
    coef = rng.uniform(1e-3, 3e-2, (t_local, TOPK)) * rng.dirichlet(
        np.ones(TOPK), t_local
    )
    return (
        arrivals,
        jnp.asarray(coef, jnp.float32),
        jnp.asarray(pos.reshape(t_local, TOPK), jnp.int32),
    )


@jax.jit
def _reference(arrivals, coef, pos):
    rows = arrivals[pos].astype(jnp.float32)  # [t, topk, lane blocks, 128]
    acc = None
    for k in range(pos.shape[1]):
        term = rows[:, k] * coef[:, k, None, None]
        acc = term if acc is None else acc + term
    return acc.astype(jnp.bfloat16).reshape(pos.shape[0], -1)


def _bits(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


@pytest.mark.parametrize(
    ("t_local", "lane_blocks"),
    [(256, 40), (512, 3)],
    ids=["t256-hidden5120", "t512-hidden384"],
)
def test_combine_kernel_is_bitwise_the_slot_order_sum(t_local, lane_blocks, interpret):
    assert kernel.combine_step_tokens(t_local)
    arrivals, coef, pos = _routing(t_local, lane_blocks, seed=t_local + lane_blocks)
    want = _reference(arrivals, coef, pos)
    # Built uncached: an interpreted build must not reach a compiled caller.
    build = functools.partial(
        kernel._build_combine_kernel,
        t_local=t_local,
        topk=TOPK,
        hidden=lane_blocks * 128,
        lane_blocks=lane_blocks,
        wire_dtype=arrivals.dtype,
        out_dtype=jnp.bfloat16,
    )
    with pltpu.force_tpu_interpret_mode() if interpret else contextlib.nullcontext():
        got = jax.jit(build())(arrivals, coef, pos)
    np.testing.assert_array_equal(_bits(got), _bits(want))

    # The comparison has the power to see the faults it guards against: the
    # same terms summed in another order, a token's row from the next slot,
    # and one token's output landing in its neighbour's place.
    reordered = _reference(arrivals, coef[:, ::-1], pos[:, ::-1])
    shifted = _reference(arrivals, coef, jnp.roll(pos, 1, axis=1))
    swapped = want.at[jnp.array([0, 1])].set(want[jnp.array([1, 0])])
    for fault in (reordered, shifted, swapped):
        assert not np.array_equal(_bits(got), _bits(fault))


@pytest.mark.parametrize("t_local", [256, 512])
def test_combine_kernel_folds_the_addend_bit_for_bit(t_local, interpret):
    """addend + where(routes, out, 0) * scale, rounded per operation as XLA
    rounds it; rows that route nowhere read NaN rows and contribute zero."""
    lane_blocks, scale = 3, 1.5
    arrivals, coef, pos = _routing(t_local, lane_blocks, seed=t_local)
    rng = np.random.default_rng(t_local + 1)
    routes = rng.random((t_local, 1)) < 0.9
    poisoned = np.array(arrivals.astype(jnp.float32))
    poisoned[np.asarray(pos)[~routes[:, 0]].reshape(-1)] = np.nan
    arrivals = jnp.asarray(poisoned).astype(arrivals.dtype)
    # Addend magnitudes far from the routed output's, so the f32 sum is
    # inexact and the rounding points show.
    addend = jnp.asarray(
        rng.standard_normal((t_local, lane_blocks * 128))
        * np.exp2(rng.integers(-12, 12, (t_local, lane_blocks * 128)))
    ).astype(jnp.bfloat16)
    routes = jnp.asarray(routes)

    # As served: the combine's bf16 output lands in HBM, then one XLA pass
    # does the runner's add. Fused into one program with the combine's math,
    # XLA may keep the routed sum in f32 (excess precision): another sum.
    routed = jax.jit(_reference)(arrivals, coef, pos)

    @jax.jit
    def runner_add(routed, routes, addend):
        out = jnp.where(routes, routed, jnp.bfloat16(0))
        return addend + out * jnp.asarray(scale, out.dtype)

    want = runner_add(routed, routes, addend)
    build = functools.partial(
        kernel._build_combine_kernel,
        t_local=t_local,
        topk=TOPK,
        hidden=lane_blocks * 128,
        lane_blocks=lane_blocks,
        wire_dtype=arrivals.dtype,
        out_dtype=jnp.bfloat16,
        addend_scale=scale,
    )
    with pltpu.force_tpu_interpret_mode() if interpret else contextlib.nullcontext():
        got = jax.jit(build())(arrivals, coef, pos, routes, addend)
    assert np.isfinite(np.asarray(got.astype(jnp.float32))).all()
    np.testing.assert_array_equal(_bits(got), _bits(want))

    # One rounding fewer -- the scaled output kept in f32 -- is a different sum.
    unrounded = (
        addend.astype(jnp.float32)
        + jnp.where(routes, _reference(arrivals, coef, pos), 0).astype(jnp.float32)
        * scale
    ).astype(jnp.bfloat16)
    assert not np.array_equal(_bits(got), _bits(unrounded))
