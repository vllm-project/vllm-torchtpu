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
"""Interpret-mode tests of the fused Mamba-2 decode-step Pallas kernel."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ssd_scan import mamba2_decode_step

N_HEADS, HEAD_DIM, D_STATE, KERNEL = 8, 64, 128, 4
NUM_SLOTS = 33


def _bf16_to_f64(x) -> np.ndarray:
    return np.asarray(jnp.asarray(x).astype(jnp.float32), np.float64)


def _reference(proj, conv, ssm, w, b, heads, n, reads, slots, *, n_groups):
    """float64 decode step of the first ``n`` rows; caches updated by slot."""
    hp = N_HEADS * HEAD_DIM
    conv_dim = conv.shape[-1]
    proj, w, b = (_bf16_to_f64(v) for v in (proj, w, b))
    conv, ssm = np.array(conv, np.float64), np.array(ssm, np.float64)
    a_h, d_h, dt_bias = np.asarray(heads, np.float64)
    y = np.zeros((proj.shape[0], hp))
    for k in range(n):
        s = slots[k]
        win = conv[s] if reads[k] else np.zeros_like(conv[0])
        h0 = ssm[s] if reads[k] else np.zeros_like(ssm[0])
        x_new = proj[k, hp : hp + conv_dim]
        acc = sum(win[j] * w[j] for j in range(KERNEL - 1)) + x_new * w[-1] + b[0]
        xc = _bf16_to_f64(jnp.asarray(acc / (1 + np.exp(-acc))).astype(jnp.bfloat16))
        dt = np.log1p(
            np.exp(proj[k, hp + conv_dim : hp + conv_dim + N_HEADS] + dt_bias)
        )
        x = xc[:hp].reshape(N_HEADS, HEAD_DIM)
        g = np.arange(N_HEADS) // (N_HEADS // n_groups)
        bmat = xc[hp : hp + n_groups * D_STATE].reshape(n_groups, D_STATE)[g]
        cmat = xc[hp + n_groups * D_STATE :].reshape(n_groups, D_STATE)[g]
        h = (
            h0 * np.exp(dt * a_h)[:, None, None]
            + (x * dt[:, None])[:, :, None] * bmat[:, None, :]
        )
        y[k] = (np.einsum("hpn,hn->hp", h, cmat) + d_h[:, None] * x).reshape(-1)
        if s >= 0:
            conv[s] = np.concatenate([win[1:], x_new[None]], axis=0)
            ssm[s] = h
    return y, conv, ssm


def _inputs(num_rows, n, n_groups, num_slots=NUM_SLOTS):
    rng = np.random.default_rng(num_rows * 10 + n)
    hp = N_HEADS * HEAD_DIM
    conv_dim = hp + 2 * n_groups * D_STATE
    proj = rng.standard_normal((num_rows, hp + conv_dim + N_HEADS)) * 0.5
    proj[n:] = np.nan  # rows past n must not leak into live rows
    conv = rng.standard_normal((num_slots, KERNEL - 1, conv_dim)).astype(np.float32)
    ssm = rng.standard_normal((num_slots, N_HEADS, HEAD_DIM, D_STATE)).astype(
        np.float32
    )
    w = jnp.asarray(rng.standard_normal((KERNEL, conv_dim)) * 0.5, jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((1, conv_dim)) * 0.1, jnp.bfloat16)
    heads = np.stack(
        [
            -np.exp(rng.standard_normal(N_HEADS) * 0.5),
            rng.standard_normal(N_HEADS),
            rng.standard_normal(N_HEADS) * 0.5,
        ]
    ).astype(np.float32)
    # Row 1 starts a new request (no carried state); row 2 has no slot.
    slots = [int(s) for s in rng.permutation(num_slots)[:num_rows]]
    slots[2] = -1
    reads = [int(k != 1 and slots[k] >= 0) for k in range(num_rows)]
    # Rows past n repeat live slots: they must not touch them.
    slots[n:] = slots[: num_rows - n]
    return proj, conv, ssm, w, b, heads, reads, slots


def _to_kernel_state(ssm):
    """(S, H, P, N) -> the kernel's transposed (S, N, H * P)."""
    return np.ascontiguousarray(ssm.transpose(0, 3, 1, 2)).reshape(
        ssm.shape[0], D_STATE, N_HEADS * HEAD_DIM
    )


def _from_kernel_state(ssm):
    return ssm.reshape(ssm.shape[0], D_STATE, N_HEADS, HEAD_DIM).transpose(0, 2, 3, 1)


def _step(proj, conv, ssm, w, b, heads, n, reads, slots, *, n_groups, state_resident):
    hp = N_HEADS * HEAD_DIM
    conv_dim = conv.shape[-1]
    y, new_conv, new_ssm = mamba2_decode_step(
        jnp.asarray(proj, jnp.bfloat16),
        jnp.swapaxes(jnp.asarray(conv), 0, 1),
        jnp.asarray(_to_kernel_state(ssm)),
        w,
        b,
        jnp.asarray(heads),
        jnp.asarray([n, *reads, *slots], jnp.int32),
        x_offset=hp,
        dt_offset=hp + conv_dim,
        n_groups=n_groups,
        state_resident=state_resident,
        interpret=True,
    )
    return (
        np.asarray(y),
        np.swapaxes(np.asarray(new_conv), 0, 1),
        _from_kernel_state(np.asarray(new_ssm)),
    )


@pytest.mark.parametrize("state_resident", [False, True])
@pytest.mark.parametrize(
    ("num_rows", "n", "n_groups"),
    [
        (48, 45, 1),  # more blocks than ring buffers
        (32, 32, 1),
        (32, 5, 1),
        (16, 16, 1),
        (16, 8, 1),
        (16, 5, 1),
        (16, 1, 1),
        (8, 8, 2),
        (32, 20, 2),  # several blocks of two groups
    ],
)
def test_decode_step_matches_reference(num_rows, n, n_groups, state_resident):
    num_slots = max(NUM_SLOTS, num_rows + 1)
    proj, conv, ssm, w, b, heads, reads, slots = _inputs(
        num_rows, n, n_groups, num_slots
    )
    y, new_conv, new_ssm = _step(
        proj,
        conv,
        ssm,
        w,
        b,
        heads,
        n,
        reads,
        slots,
        n_groups=n_groups,
        state_resident=state_resident,
    )
    proj = jnp.asarray(proj, jnp.bfloat16)
    ref_y, ref_conv, ref_ssm = _reference(
        proj, conv, ssm, w, b, heads, n, reads, slots, n_groups=n_groups
    )
    np.testing.assert_allclose(y, ref_y, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(new_conv, ref_conv, rtol=0, atol=0)
    np.testing.assert_allclose(new_ssm, ref_ssm, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("state_resident", [False, True])
def test_diverged_row_stays_in_its_slot(state_resident):
    """A live row whose dt * x overflows corrupts its own state only."""
    num_rows = n = 16
    proj, conv, ssm, w, b, heads, reads, slots = _inputs(num_rows, n, 1)
    hp = N_HEADS * HEAD_DIM
    proj[0, hp : 2 * hp] = 4.0  # x of row 0
    proj[0, -N_HEADS:] = 3e38  # its raw dt: dt * x overflows float32
    y, _, new_ssm = _step(
        proj,
        conv,
        ssm,
        w,
        b,
        heads,
        n,
        reads,
        slots,
        n_groups=1,
        state_resident=state_resident,
    )
    proj = jnp.asarray(proj, jnp.bfloat16)
    with np.errstate(over="ignore"):
        ref_y, _, ref_ssm = _reference(
            proj, conv, ssm, w, b, heads, n, reads, slots, n_groups=1
        )
    assert not np.isfinite(new_ssm[slots[0]]).all()
    others = [s for s in slots[1:n] if s >= 0]
    np.testing.assert_allclose(new_ssm[others], ref_ssm[others], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y[1:], ref_y[1:], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("state_resident", [False, True])
def test_non_finite_b_stays_in_its_slot(state_resident):
    """A live row whose B overflows corrupts its own state only, though B and C
    of a block's rows are broadcast together."""
    num_rows = n = 16
    proj, conv, ssm, w, b, heads, reads, slots = _inputs(num_rows, n, 1)
    hp = N_HEADS * HEAD_DIM
    proj[3, 2 * hp : 2 * hp + D_STATE] = 3e38  # B of row 3: the conv overflows
    y, _, new_ssm = _step(
        proj,
        conv,
        ssm,
        w,
        b,
        heads,
        n,
        reads,
        slots,
        n_groups=1,
        state_resident=state_resident,
    )
    proj = jnp.asarray(proj, jnp.bfloat16)
    with np.errstate(over="ignore", invalid="ignore"):
        ref_y, _, ref_ssm = _reference(
            proj, conv, ssm, w, b, heads, n, reads, slots, n_groups=1
        )
    assert not np.isfinite(new_ssm[slots[3]]).all()
    rows = [k for k in range(n) if k != 3]
    others = [slots[k] for k in rows if slots[k] >= 0]
    np.testing.assert_allclose(new_ssm[others], ref_ssm[others], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y[rows], ref_y[rows], rtol=1e-5, atol=1e-4)


def test_decode_step_refuses_float32_rows():
    """B and C reach the MXU broadcast as bf16: exact for bf16 rows only."""
    proj, conv, ssm, w, b, heads, reads, slots = _inputs(8, 8, 1)
    hp = N_HEADS * HEAD_DIM
    with pytest.raises(ValueError, match="bfloat16"):
        mamba2_decode_step(
            jnp.asarray(proj, jnp.float32),
            jnp.swapaxes(jnp.asarray(conv), 0, 1),
            jnp.asarray(_to_kernel_state(ssm)),
            w,
            b,
            jnp.asarray(heads),
            jnp.asarray([8, *reads, *slots], jnp.int32),
            x_offset=hp,
            dt_offset=hp + conv.shape[-1],
            n_groups=1,
            interpret=True,
        )
