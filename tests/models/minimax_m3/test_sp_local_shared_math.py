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
"""TPU_MINIMAX_M3_SP_LOCAL_SHARED's math on CPU: the shared expert on one
rank's rows from prepare()'s replicated layout (`shared_gate_up` over every
rank's block, interpret mode, then `shared_down.down_residual`) against the
TP-sharded shared expert summed over ranks, plus the residual."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import shared_down, shared_gate_up

FP8 = jnp.float8_e4m3fn
TP, ROWS, HIDDEN, INTER = 8, 64, 256, 128  # INTER: one rank's intermediate width
LIMIT, ALPHA, BETA = 7.0, 1.702, 1.0


@pytest.fixture(autouse=True)
def _interpret(monkeypatch):
    real = shared_gate_up.pl.pallas_call
    monkeypatch.setattr(
        shared_gate_up.pl, "pallas_call", lambda *a, **k: real(*a, interpret=True, **k)
    )


def _act(gu):
    """The kernel's SwiGLU-OAI of bf16 gate_up rows [R, 2 * INTER]."""
    g = jnp.minimum(gu[:, :INTER].astype(jnp.float32), LIMIT)
    u = jnp.clip(gu[:, INTER:].astype(jnp.float32), -LIMIT, LIMIT)
    return (g * jax.nn.sigmoid(ALPHA * g) * (u + BETA)).astype(jnp.bfloat16)


def _shards(rng):
    def e4m3(*shape):
        return jnp.asarray(rng.standard_normal(shape) * 50, jnp.float32).astype(FP8)

    def pow2(lo, hi, *shape):
        return jnp.asarray(2.0 ** rng.integers(lo, hi, shape), jnp.float32)

    gate_up = [(e4m3(HIDDEN, 2 * INTER), pow2(-14, -10, 2 * INTER)) for _ in range(TP)]
    down = [(e4m3(INTER, HIDDEN), pow2(-12, -8, HIDDEN)) for _ in range(TP)]
    return gate_up, down


def _rows(rng):
    q = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)) * 50, jnp.float32).astype(FP8)
    rs = jnp.asarray(2.0 ** rng.integers(-8, -4, (ROWS, 1)), jnp.float32)
    res = jnp.asarray(rng.standard_normal((ROWS, HIDDEN)) * 4, jnp.bfloat16)
    return q, rs, res


def _tp_reference(q, rs, res, gate_up, down):
    """Each rank's shard as the combine runs it, summed over ranks in f32,
    plus the residual."""
    out = res.astype(jnp.float32)
    for (w, s), (dw, ds) in zip(gate_up, down):
        acc = jnp.dot(q, w, preferred_element_type=jnp.float32)
        a = _act((acc * rs * s).astype(jnp.bfloat16))
        wb = (dw.astype(jnp.float32) * ds).astype(jnp.bfloat16)
        out = out + jnp.dot(a, wb, preferred_element_type=jnp.float32)
    return out


def _local(q, rs, res, gate_up, down, rank, down_order=None):
    """prepare()'s layout (blocks rotated to ``rank``; down on the common
    scale), then the local shared expert as sp_local_shared runs it."""
    order = [(rank + j) % TP for j in range(TP)]
    w = jnp.stack([gate_up[o][0] for o in order])
    s = jnp.stack([gate_up[o][1] for o in order])
    common = jnp.max(jnp.stack([ds for _, ds in down]), axis=0)
    dw = jnp.stack(
        [
            (down[o][0].astype(jnp.float32) * (down[o][1] / common)).astype(FP8)
            for o in (down_order or order)
        ]
    )
    act = shared_gate_up.gate_up_act(q, rs, w, s, limit=LIMIT, alpha=ALPHA, beta=BETA)
    assert act.shape == (ROWS, TP * INTER)
    return shared_down.down_residual(act, dw, common.astype(jnp.bfloat16), res)


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_local_shared_matches_tp_sum(rank):
    rng = np.random.default_rng(rank)
    q, rs, res = _rows(rng)
    gate_up, down = _shards(rng)
    ref = _tp_reference(q, rs, res, gate_up, down)
    got = _local(q, rs, res, gate_up, down, rank)
    assert got.shape == (ROWS, HIDDEN) and got.dtype == jnp.bfloat16
    # The summation order, the down blocks' common-scale rescale and the one
    # bf16 rounding of the sum differ.
    tol = 1e-2 * float(jnp.abs(ref).max())
    np.testing.assert_allclose(np.asarray(got, np.float32), ref, rtol=0, atol=tol)


def test_gate_up_blocks_are_each_blocks_kernel():
    """Every block of the multi-block call is bitwise the one-block call."""
    rng = np.random.default_rng(5)
    q, rs, _ = _rows(rng)
    gate_up, _ = _shards(rng)
    w = jnp.stack([g for g, _ in gate_up])
    s = jnp.stack([gs for _, gs in gate_up])
    act = shared_gate_up.gate_up_act(q, rs, w, s, limit=LIMIT, alpha=ALPHA, beta=BETA)
    for j, (wj, sj) in enumerate(gate_up):
        one = shared_gate_up.gate_up_act(
            q, rs, wj, sj, limit=LIMIT, alpha=ALPHA, beta=BETA
        )
        np.testing.assert_array_equal(
            np.asarray(act[:, j * INTER : (j + 1) * INTER], np.float32),
            np.asarray(one, np.float32),
        )


def test_local_shared_catches_misaligned_blocks():
    """Down blocks out of step with the gate_up blocks must not pass."""
    rng = np.random.default_rng(11)
    q, rs, res = _rows(rng)
    gate_up, down = _shards(rng)
    ref = _tp_reference(q, rs, res, gate_up, down)
    got = _local(q, rs, res, gate_up, down, 0, down_order=[1, 0, 2, 3, 4, 5, 6, 7])
    err = float(jnp.abs(got.astype(jnp.float32) - ref).max())
    assert err > 5e-2 * float(jnp.abs(ref).max())


def test_local_shared_catches_dropped_residual():
    rng = np.random.default_rng(13)
    q, rs, res = _rows(rng)
    gate_up, down = _shards(rng)
    ref = _tp_reference(q, rs, res, gate_up, down)
    got = _local(q, rs, jnp.zeros_like(res), gate_up, down, 0)
    err = float(jnp.abs(got.astype(jnp.float32) - ref).max())
    assert err > 0.5 * float(jnp.abs(res.astype(jnp.float32)).max())
