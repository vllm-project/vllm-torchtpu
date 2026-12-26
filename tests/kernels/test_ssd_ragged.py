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
"""Interpret-mode correctness tests for the fused ragged Mamba-2 SSD kernel."""

from __future__ import annotations

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from vllm_torchtpu.kernels.ssd_scan import (
    RAGGED_SSD_CHUNK_SIZE,
    RaggedConvInput,
    ragged_conv1d_pallas,
    ragged_conv_ssd_supported,
    ragged_ssd_block_rows,
    ragged_ssd_fits_vmem,
    ragged_ssd_pallas,
    ragged_ssd_supported,
    ragged_ssd_vmem_bytes,
)


def _transposed(states):
    """(k, H, P, N) states as (k, N, H * P)."""
    k, h, p, n = states.shape
    return np.ascontiguousarray(states.transpose(0, 3, 1, 2)).reshape(k, n, h * p)


def _untransposed(states, n_heads):
    k, n, hp = states.shape
    return states.reshape(k, n, n_heads, hp // n_heads).transpose(0, 2, 3, 1)


def _reference(x, B, C, dt, A, D, cache, qsl, num_valid, slots, read_init):
    """Sequential float64 recurrence per sequence; returns (y, final states)."""
    T, H, P = x.shape
    G, N = B.shape[1:]
    x_dt = (x.astype(np.float32) * dt[:, :, None]).astype(ml_dtypes.bfloat16)
    x_dt = x_dt.astype(np.float64)
    decay = np.exp(dt.astype(np.float64) * A.astype(np.float64))
    heads_group = np.arange(H) // (H // G)
    y = np.zeros((T, H, P))
    finals = []
    for s in range(num_valid):
        start, end = int(qsl[s]), int(qsl[s + 1])
        if end <= start:
            continue
        if read_init[s]:
            h = cache[slots[s]].astype(np.float64).copy()
        else:
            h = np.zeros((H, P, N))
        for t in range(start, end):
            b = B[t].astype(np.float64)[heads_group]  # [H, N]
            c = C[t].astype(np.float64)[heads_group]
            h = decay[t][:, None, None] * h + x_dt[t][:, :, None] * b[:, None, :]
            y[t] = np.einsum("hpn,hn->hp", h, c)
        finals.append(h)
    y = y + x.astype(np.float64) * D.astype(np.float64)[None, :, None]
    return y, finals


def _case(
    seed,
    lens,
    num_tokens,
    *,
    n_heads=8,
    head_dim=64,
    n_groups=1,
    d_state=128,
    max_seqs=8,
    read_frac=0.7,
):
    rng = np.random.default_rng(seed)
    num_slots = max_seqs + 1
    qsl = np.zeros(max_seqs + 1, np.int32)
    qsl[1 : len(lens) + 1] = np.cumsum(lens)
    qsl[len(lens) + 1 :] = qsl[len(lens)]
    bf16 = ml_dtypes.bfloat16
    width = n_heads * head_dim + 2 * n_groups * d_state
    return dict(
        xbc=rng.standard_normal((num_tokens, width)).astype(bf16),
        dt=np.log1p(np.exp(rng.standard_normal((num_tokens, n_heads)) - 2.0)).astype(
            np.float32
        ),
        A=-np.exp(rng.uniform(-1.0, 2.0, n_heads)).astype(np.float32),
        D=rng.standard_normal(n_heads).astype(np.float32),
        cache=(
            0.5 * rng.standard_normal((num_slots, n_heads, head_dim, d_state))
        ).astype(np.float32),
        qsl=qsl,
        num_valid=len(lens),
        slots=rng.permutation(num_slots)[:max_seqs].astype(np.int32),
        read_init=rng.random(max_seqs) < read_frac,
        shape=(n_heads, head_dim, n_groups, d_state),
    )


@pytest.mark.parametrize(
    "lens,num_tokens,chunk_size,groups,block_rows",
    [
        # decode rows, a chunked prefill crossing chunks, a prefill ending mid-chunk
        ([1, 1, 1, 1, 1, 70, 100, 50], 256, 64, 1, 1024),
        # one sequence over several chunks, padding rows after the last sequence
        ([1, 200, 3], 240, 64, 1, 1024),
        # sequences aligned to chunk boundaries
        ([64, 128, 64], 256, 64, 1, 1024),
        # a small token bucket
        ([1, 1, 5], 16, 64, 1, 1024),
        # an empty sequence between non-empty ones
        ([3, 0, 90, 30], 128, 64, 1, 1024),
        ([1, 1, 150, 90], 256, 128, 1, 1024),
        ([2, 70, 60], 132, 64, 2, 1024),
        # two chunks per grid step: the carry and the state rings cross steps
        ([1, 1, 150, 90], 256, 64, 1, 128),
        # the layers' chunk: decode rows, sequences over several chunks and
        # grid steps, a ragged tail
        ([1, 1, 1, 700, 1500, 300], 2560, RAGGED_SSD_CHUNK_SIZE, 1, 1024),
        # the layers' chunk on a small token bucket
        ([1, 1, 5], 16, RAGGED_SSD_CHUNK_SIZE, 1, 1024),
    ],
)
def test_ragged_ssd_matches_sequential_reference(
    lens, num_tokens, chunk_size, groups, block_rows
):
    head_dim = 64
    n_heads = 8 if groups == 1 else 4
    c = _case(
        len(lens) + num_tokens, lens, num_tokens, n_heads=n_heads, n_groups=groups
    )
    H, P, G, N = c["shape"]
    max_seqs = c["qsl"].shape[0] - 1
    y, finals = ragged_ssd_pallas(
        jnp.asarray(c["xbc"]),
        jnp.asarray(c["dt"]),
        jnp.asarray(c["A"]),
        jnp.asarray(c["D"]),
        # The kernel's cache is transposed per slot: (S, N, H * P).
        jnp.asarray(_transposed(c["cache"])),
        jnp.asarray(c["qsl"]),
        jnp.asarray(c["num_valid"], jnp.int32),
        jnp.asarray(c["slots"]),
        jnp.asarray(c["read_init"]),
        n_heads=H,
        head_dim=head_dim,
        n_groups=G,
        d_state=N,
        num_out_states=max_seqs,
        chunk_size=chunk_size,
        block_rows=block_rows,
        interpret=True,
    )
    hp = H * P
    xbc = c["xbc"]
    ref_y, ref_finals = _reference(
        xbc[:, :hp].reshape(num_tokens, H, P),
        xbc[:, hp : hp + G * N].reshape(num_tokens, G, N),
        xbc[:, hp + G * N :].reshape(num_tokens, G, N),
        c["dt"],
        c["A"],
        c["D"],
        c["cache"],
        c["qsl"],
        c["num_valid"],
        c["slots"],
        c["read_init"],
    )
    end = int(c["qsl"][c["num_valid"]])
    ref_y = ref_y.reshape(num_tokens, hp)[:end]
    got_y = np.asarray(y.astype(jnp.float32))[:end]
    assert y.shape == (num_tokens, hp) and y.dtype == jnp.bfloat16
    # y is rounded to bf16 twice (scan output, then after the D skip).
    np.testing.assert_allclose(got_y, ref_y, atol=1e-2 * np.abs(ref_y).max(), rtol=1e-2)
    got_finals = _untransposed(np.asarray(finals), H)
    assert len(ref_finals) <= max_seqs
    for k, ref in enumerate(ref_finals):
        np.testing.assert_allclose(
            got_finals[k], ref, atol=1e-5 * np.abs(ref).max(), rtol=1e-4
        )


def test_ragged_ssd_y_transposed_is_the_transpose():
    lens, num_tokens = [1, 1, 1, 700, 1500, 300], 2560
    c = _case(len(lens) + num_tokens, lens, num_tokens, n_heads=8, n_groups=1)
    H, P, G, N = c["shape"]
    args = (
        jnp.asarray(c["xbc"]),
        jnp.asarray(c["dt"]),
        jnp.asarray(c["A"]),
        jnp.asarray(c["D"]),
        jnp.asarray(_transposed(c["cache"])),
        jnp.asarray(c["qsl"]),
        jnp.asarray(c["num_valid"], jnp.int32),
        jnp.asarray(c["slots"]),
        jnp.asarray(c["read_init"]),
    )
    kw = dict(
        n_heads=H,
        head_dim=P,
        n_groups=G,
        d_state=N,
        num_out_states=c["qsl"].shape[0] - 1,
        chunk_size=RAGGED_SSD_CHUNK_SIZE,
        interpret=True,
    )
    y, finals = ragged_ssd_pallas(*args, **kw)
    y_t, finals_t = ragged_ssd_pallas(*args, y_transposed=True, **kw)
    end = int(c["qsl"][c["num_valid"]])
    np.testing.assert_array_equal(np.asarray(y_t)[:end], np.asarray(y)[:end])
    np.testing.assert_array_equal(np.asarray(finals_t), np.asarray(finals))


def test_ragged_ssd_supported():
    bf16, f32 = jnp.bfloat16, jnp.float32
    assert ragged_ssd_supported(8, 64, 1, 128, 64, bf16, f32)
    assert ragged_ssd_supported(8, 64, 1, 128, 128, bf16, f32)
    assert ragged_ssd_supported(4, 64, 2, 128, 64, bf16, f32)
    assert not ragged_ssd_supported(8, 64, 1, 128, 64, f32, f32)
    assert not ragged_ssd_supported(8, 64, 1, 128, 64, bf16, bf16)
    assert not ragged_ssd_supported(4, 8, 2, 8, 8, bf16, f32)
    assert not ragged_ssd_supported(1, 64, 1, 128, 64, bf16, f32)
    assert not ragged_ssd_supported(8, 64, 8, 128, 64, bf16, f32)
    assert not ragged_ssd_supported(8, 64, 1, 128, 32, bf16, f32)


def test_ragged_ssd_vmem_bytes_grows_with_heads():
    small = ragged_ssd_vmem_bytes(8, 64, 1, 128, 64)
    assert ragged_ssd_fits_vmem(small, 64 << 20)
    # Per-row metadata does not grow with the heads.
    assert ragged_ssd_vmem_bytes(64, 64, 8, 128, 64) > 7 * small
    assert not ragged_ssd_fits_vmem(
        ragged_ssd_vmem_bytes(128, 64, 8, 128, 64), 64 << 20
    )


def test_ragged_ssd_block_rows_shrinks_to_fit():
    chunk = RAGGED_SSD_CHUNK_SIZE
    assert ragged_ssd_block_rows(8, 64, 1, 128, chunk, 64 << 20) == 1024
    # More heads per device take fewer rows per step before giving up the kernel.
    rows = ragged_ssd_block_rows(32, 64, 4, 128, chunk, 64 << 20)
    assert rows is not None and chunk <= rows < 1024
    assert ragged_ssd_fits_vmem(
        ragged_ssd_vmem_bytes(32, 64, 4, 128, chunk, rows), 64 << 20
    )
    assert ragged_ssd_block_rows(128, 64, 8, 128, chunk, 64 << 20) is None


@pytest.mark.parametrize(
    "lens,num_tokens,chunk_size,block_rows,groups,bias,silu",
    [
        # decode rows, sequences crossing grid steps (the conv's carried rows),
        # one shorter than the conv's window, padding rows after the last one
        ([1, 1, 2, 150, 1, 200, 60], 512, 64, 128, 1, True, True),
        # two groups' B and C, no bias, no activation
        ([1, 2, 150, 1, 200, 60], 512, 64, 128, 2, False, False),
        # the layers' chunk and steps
        ([1, 1, 1, 700, 1500, 300], 4096, RAGGED_SSD_CHUNK_SIZE, 1024, 1, True, True),
    ],
)
def test_ragged_ssd_runs_the_conv_bit_exactly(
    lens, num_tokens, chunk_size, block_rows, groups, bias, silu
):
    """The scan with the conv in its grid steps against the conv kernel's rows
    scanned: every output and the conv cache bit for bit."""
    n_heads, head_dim, d_state, kernel_size = 8, 64, 128, 4
    hp = n_heads * head_dim
    width = hp + 2 * groups * d_state
    x_offset = hp
    c = _case(
        len(lens) + num_tokens, lens, num_tokens, n_heads=n_heads, n_groups=groups
    )
    max_seqs = c["qsl"].shape[0] - 1
    num_slots = max_seqs + 1
    rng = np.random.default_rng(len(lens))
    projected_t = jnp.asarray(
        rng.standard_normal((x_offset + width + n_heads, num_tokens)), jnp.bfloat16
    )
    conv_state = jnp.asarray(
        rng.standard_normal((kernel_size - 1, num_slots, width)), jnp.float32
    )
    weight = jnp.asarray(rng.standard_normal((kernel_size, width)) * 0.5, jnp.float32)
    bias = jnp.asarray(rng.standard_normal(width) * 0.1, jnp.bfloat16) if bias else None
    qsl = jnp.asarray(c["qsl"])
    slots = jnp.asarray(c["slots"])
    read = jnp.asarray(c["read_init"])
    total = jnp.minimum(qsl[-1], num_tokens)
    write = jnp.asarray(np.arange(max_seqs) < len(lens)) & (qsl[1:] <= total)
    assert ragged_conv_ssd_supported(
        n_heads,
        head_dim,
        groups,
        d_state,
        chunk_size,
        block_rows,
        num_tokens,
        max_seqs,
        1 << 62,
    )
    # A core too small for the scan and the conv together keeps them apart.
    assert not ragged_conv_ssd_supported(
        n_heads,
        head_dim,
        groups,
        d_state,
        chunk_size,
        block_rows,
        num_tokens,
        max_seqs,
        ragged_ssd_vmem_bytes(
            n_heads, head_dim, groups, d_state, chunk_size, block_rows
        )
        + (4 << 20),
    )
    conv = RaggedConvInput(
        projected_t=projected_t,
        conv_state=conv_state,
        weight=weight,
        bias=bias,
        state_slots=slots,
        read_window=read,
        write_window=write,
        total_tokens=total,
        x_offset=x_offset,
        silu=silu,
    )
    xbc, ref_state = ragged_conv1d_pallas(
        projected_t,
        conv_state,
        weight,
        bias,
        qsl,
        slots,
        read,
        write,
        total,
        x_offset=x_offset,
        dim=width,
        silu=silu,
        # Its own blocking (the mixer's conv steps are larger than the scan's).
        block_tokens=min(2 * block_rows, num_tokens),
        interpret=True,
    )
    args = (
        jnp.asarray(c["dt"]),
        jnp.asarray(c["A"]),
        jnp.asarray(c["D"]),
        jnp.asarray(_transposed(c["cache"])),
        qsl,
        jnp.asarray(c["num_valid"], jnp.int32),
        slots,
        read,
    )
    kw = dict(
        n_heads=n_heads,
        head_dim=head_dim,
        n_groups=groups,
        d_state=d_state,
        num_out_states=max_seqs,
        chunk_size=chunk_size,
        block_rows=block_rows,
        interpret=True,
    )
    ref_y, ref_finals = ragged_ssd_pallas(xbc, *args, **kw)
    y, finals, state = ragged_ssd_pallas(None, *args, conv=conv, **kw)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(ref_y))
    k = sum(1 for n in lens if n)  # final states written
    np.testing.assert_array_equal(np.asarray(finals)[:k], np.asarray(ref_finals)[:k])
    np.testing.assert_array_equal(np.asarray(state), np.asarray(ref_state))
