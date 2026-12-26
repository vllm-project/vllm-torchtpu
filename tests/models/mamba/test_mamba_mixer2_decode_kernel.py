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
"""Pure-decode Mamba-2 mixer steps: fused decode kernel vs the XLA path."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ssd_scan import mamba2_decode_state_fits_resident
from vllm_torchtpu.models.mamba.ops import mamba_mixer2

N_HEADS, HEAD_DIM, D_STATE, KERNEL = 8, 64, 128, 4
NUM_SLOTS, MAX_REQS = 33, 32


def _decode_batch(num_tokens, n, n_groups, *, with_bias, seed):
    rng = np.random.default_rng(seed)
    hp = N_HEADS * HEAD_DIM
    conv_dim = hp + 2 * n_groups * D_STATE
    slots = rng.permutation(np.arange(1, NUM_SLOTS))[:MAX_REQS].astype(np.int32)
    slots[min(2, n - 1)] = -1  # a request with no slot
    slots[n:] = 0
    seq_lens = np.where(np.arange(MAX_REQS) < n, 100, 0).astype(np.int32)
    seq_lens[0] = 1  # a new request: no carried state
    bf16 = jnp.bfloat16
    return (
        jnp.asarray(
            rng.standard_normal((num_tokens, hp + conv_dim + N_HEADS)) * 0.5, bf16
        ),
        jnp.asarray(
            rng.standard_normal((NUM_SLOTS, KERNEL - 1, conv_dim)), jnp.float32
        ),
        jnp.asarray(
            rng.standard_normal((NUM_SLOTS, D_STATE, N_HEADS * HEAD_DIM)), jnp.float32
        ),
        jnp.asarray(rng.standard_normal((conv_dim, 1, KERNEL)) * 0.5, bf16),
        jnp.asarray(rng.standard_normal(conv_dim) * 0.1, bf16) if with_bias else None,
        jnp.asarray(-np.exp(rng.standard_normal(N_HEADS) * 0.5), bf16),
        jnp.asarray(rng.standard_normal(N_HEADS), bf16),
        jnp.asarray(rng.standard_normal(N_HEADS) * 0.5, bf16),
        jnp.asarray(np.linspace(0.5, 1.5, hp), bf16),
        jnp.asarray(slots),
        jnp.asarray(
            np.concatenate([np.arange(n + 1), np.full(MAX_REQS - n, n)]), jnp.int32
        ),
        jnp.asarray([n, n, n], jnp.int32),
        jnp.asarray(seq_lens),
    )


def _jit(n_groups, token_buckets=(), decode_only_bucket=None, decode_in_proj=False):
    hp = N_HEADS * HEAD_DIM
    statics = dict(
        tped_intermediate_size=hp,
        tped_conv_size=hp + 2 * n_groups * D_STATE,
        tped_dt_size=N_HEADS,
        num_heads=N_HEADS,
        head_dim=HEAD_DIM,
        n_groups=n_groups,
        d_state=D_STATE,
        kernel_size=KERNEL,
        chunk_size=64,
        rms_norm_eps=1e-5,
        token_buckets=token_buckets,
        decode_only_bucket=decode_only_bucket,
        interpret=True,
    )
    if decode_in_proj:
        return jax.jit(
            lambda proj, hidden, weight, *a: mamba_mixer2.run_jax_mamba_mixer_local(
                proj, *a, decode_in_proj=(hidden, weight), **statics
            )
        )
    return jax.jit(lambda *a: mamba_mixer2.run_jax_mamba_mixer_local(*a, **statics))


def _run(args, n_groups, token_buckets=(), decode_only_bucket=None, **kwargs):
    fn = _jit(n_groups, token_buckets, decode_only_bucket, **kwargs)
    return [np.asarray(out, np.float32) for out in fn(*args)]


def _sub_jaxprs(eqn):
    for param in eqn.params.values():
        for sub in param if isinstance(param, tuple) else (param,):
            sub = getattr(sub, "jaxpr", sub)
            if hasattr(sub, "eqns"):
                yield sub


def _eqns(jaxpr):
    """Every equation of a jaxpr and its sub-jaxprs, not looking into kernels."""
    for eqn in jaxpr.eqns:
        yield eqn
        if eqn.primitive.name != "pallas_call":
            for sub in _sub_jaxprs(eqn):
                yield from _eqns(sub)


def _conds(args, n_groups, decode_only_bucket):
    fn = _jit(n_groups, decode_only_bucket=decode_only_bucket)
    jaxpr = jax.make_jaxpr(fn)(*args).jaxpr
    return [e for e in _eqns(jaxpr) if e.primitive.name == "cond"]


def _runs_a_kernel(jaxpr) -> bool:
    return any(e.primitive.name == "pallas_call" for e in _eqns(jaxpr))


@pytest.mark.parametrize("state_resident", [False, True])
@pytest.mark.parametrize(
    ("num_tokens", "n", "n_groups", "with_bias"),
    [(32, 32, 1, True), (32, 21, 1, True), (16, 5, 2, False)],
)
def test_pure_decode_kernel_matches_xla_path(
    monkeypatch, num_tokens, n, n_groups, with_bias, state_resident
):
    args = _decode_batch(num_tokens, n, n_groups, with_bias=with_bias, seed=n)
    monkeypatch.setattr(
        mamba_mixer2, "_decode_state_resident", lambda **_: state_resident
    )
    conv, ssm, y = _run(args, n_groups)
    monkeypatch.setattr(mamba_mixer2, "_use_decode_kernel", lambda **_: False)
    ref_conv, ref_ssm, ref_y = _run(args, n_groups)

    np.testing.assert_array_equal(conv, ref_conv)
    # Interpret mode runs the resident kernel's f32 state update on XLA:CPU,
    # which contracts its multiply-adds differently from the XLA path's (on
    # TPU it matches the ring kernel bit for bit).
    tol = 1e-4 if state_resident else 1e-6
    np.testing.assert_allclose(ssm, ref_ssm, rtol=tol, atol=tol)
    # y is bf16 after the gated RMSNorm: allow one bf16 ulp from the readout's
    # f32 reassociation.
    np.testing.assert_allclose(y, ref_y, rtol=1e-2, atol=1e-2)
    assert not np.any(y[n:])


@pytest.mark.parametrize(
    ("kernel", "num_tokens", "n"),
    [
        ("ring", 32, 21),
        ("ring", 16, 5),
        ("resident", 32, 21),
        ("xla", 32, 21),
        ("xla", 16, 5),
    ],
)
def test_decode_only_program_matches_the_conditional_one(
    monkeypatch, kernel, num_tokens, n
):
    # The runner keeps programs of at most decode_only_bucket tokens for
    # pure-decode steps; they run the decode path without the prefill branch.
    n_groups = 1
    args = _decode_batch(num_tokens, n, n_groups, with_bias=True, seed=n)
    if kernel == "xla":
        monkeypatch.setattr(mamba_mixer2, "_use_decode_kernel", lambda **_: False)
    else:
        # Both programs run the same kernel, so they match bit for bit (on TPU
        # the resident kernel also matches the ring kernel bit for bit).
        resident = kernel == "resident"
        monkeypatch.setattr(
            mamba_mixer2, "_decode_state_resident", lambda **_: resident
        )
    ref = _run(args, n_groups)
    out = _run(args, n_groups, decode_only_bucket=32)

    for got, want in zip(out, ref, strict=True):
        if kernel == "xla":  # XLA:CPU may contract the f32 multiply-adds
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
        else:  # the same kernel call on the same operands
            np.testing.assert_array_equal(got, want)
    assert len(_conds(args, n_groups, decode_only_bucket=None)) == 1
    decode_only_conds = _conds(args, n_groups, decode_only_bucket=32)
    if kernel == "resident":
        # The kernel sits in a cond whose other branch passes the caches through.
        (cond,) = decode_only_conds
        branches = [b.jaxpr for b in cond.params["branches"]]
        assert sorted(_runs_a_kernel(b) for b in branches) == [False, True]
    else:
        assert not decode_only_conds
    # A program past the decode-only bucket keeps the conditional.
    assert len(_conds(args, n_groups, decode_only_bucket=num_tokens // 2)) == 1


@pytest.mark.parametrize(
    ("kernel", "num_tokens", "n"),
    [("resident", 32, 32), ("resident", 32, 21), ("ring", 16, 5), ("xla", 16, 5)],
)
def test_decode_in_proj_matches_the_in_proj_output(monkeypatch, kernel, num_tokens, n):
    # Decode-only programs may project the hidden states themselves with a copy
    # of the in_proj weight padded past its width: the padding columns are never
    # read and every other output element is the same matmul. Small integer
    # operands (scaled by a power of two) sum exactly in any order, so the
    # outputs match bit for bit whatever the backend's dot tiling.
    n_groups, hidden = 1, 2688  # NemotronH's hidden size
    args = _decode_batch(num_tokens, n, n_groups, with_bias=True, seed=n)
    width = args[0].shape[1]
    rng = np.random.default_rng(n)
    h = jnp.asarray(rng.integers(-2, 3, (num_tokens, hidden)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2, 3, (hidden, width)) / 128, jnp.bfloat16)
    padded = jnp.pad(w, ((0, 0), (0, -width % 128)), constant_values=jnp.nan)
    if kernel == "xla":
        monkeypatch.setattr(mamba_mixer2, "_use_decode_kernel", lambda **_: False)
    else:
        resident = kernel == "resident"
        monkeypatch.setattr(
            mamba_mixer2, "_decode_state_resident", lambda **_: resident
        )
    projected = jnp.matmul(h, w)
    ref = _run((projected, *args[1:]), n_groups, decode_only_bucket=32)
    # The in_proj output the program is handed is not read.
    unread = jnp.full_like(projected, jnp.nan)
    out = _run(
        (unread, h, padded, *args[1:]),
        n_groups,
        decode_only_bucket=32,
        decode_in_proj=True,
    )
    for got, want in zip(out, ref, strict=True):
        np.testing.assert_array_equal(got, want)
    # Programs past the decode-only bucket read the in_proj output.
    bucket = num_tokens // 2
    ref = _run((projected, *args[1:]), n_groups, decode_only_bucket=bucket)
    out = _run(
        (projected, h, padded * jnp.nan, *args[1:]),
        n_groups,
        decode_only_bucket=bucket,
        decode_in_proj=True,
    )
    for got, want in zip(out, ref, strict=True):
        np.testing.assert_array_equal(got, want)


def test_mixer_entry_points_annotate_every_argument():
    # TorchTPU's pallas.jax_op refuses a function with an unannotated argument.
    for fn in (
        mamba_mixer2.run_jax_mamba_mixer,
        mamba_mixer2.run_jax_mamba_mixer_decode_in_proj,
    ):
        params = inspect.signature(fn).parameters.values()
        assert all(p.annotation is not inspect.Parameter.empty for p in params)


@pytest.mark.parametrize(
    ("num_tokens", "decode_only_bucket", "resident"),
    [(32, None, True), (32, 32, True), (16, None, True), (16, 32, False)],
)
def test_decode_only_programs_of_at_most_half_the_slots_run_the_ring_kernel(
    monkeypatch, num_tokens, decode_only_bucket, resident
):
    seen = []
    real = mamba_mixer2.mamba2_decode_step

    def spy(*args, state_resident, **kwargs):
        seen.append(state_resident)
        return real(*args, state_resident=state_resident, **kwargs)

    monkeypatch.setattr(mamba_mixer2, "mamba2_decode_step", spy)
    _run(
        _decode_batch(num_tokens, 5, 1, with_bias=True, seed=5),
        1,
        decode_only_bucket=decode_only_bucket,
    )
    assert seen == [resident]


@pytest.mark.parametrize(
    ("num_tokens", "max_reqs", "token_buckets", "expected"),
    [
        (8192, 32, (16, 32, 8192), True),  # the mixed-step program
        (32, 32, (16, 32, 8192), False),  # a full decode batch's program
        (16, 8, (16, 32, 64), False),  # decode batches of 8 pad to 16
        (64, 33, (16, 32, 64, 128), False),  # 33 decode rows pad to 64
        (128, 33, (16, 32, 64, 128), True),
        (8192, 32, (16, 8192), False),  # decode batches of 17-32 pad to 8192
        (8192, 32, (), False),  # buckets unknown
    ],
)
def test_runs_no_pure_decode(num_tokens, max_reqs, token_buckets, expected):
    assert (
        mamba_mixer2._runs_no_pure_decode(num_tokens, max_reqs, token_buckets)
        is expected
    )


def test_decode_batch_in_a_larger_program_matches_decode_kernel():
    # A program larger than the decode bucket runs the prefill path with no
    # lax.cond; a pure-decode batch padded into it must match the decode kernel.
    n, n_groups = 21, 1
    args = _decode_batch(32, n, n_groups, with_bias=True, seed=n)
    conv, ssm, y = _run(args, n_groups, token_buckets=(16, 32, 64))
    padded = (jnp.pad(args[0], ((0, 32), (0, 0))),) + args[1:]
    big_conv, big_ssm, big_y = _run(padded, n_groups, token_buckets=(16, 32))

    np.testing.assert_array_equal(big_conv, conv)
    # The prefill scan rounds dt * x to bf16 (ragged_ssd_pallas); the decode
    # kernel keeps it in f32.
    scale = np.abs(ssm).max()
    np.testing.assert_allclose(big_ssm, ssm, rtol=0, atol=4e-3 * scale)
    np.testing.assert_allclose(big_y[:32], y, rtol=1e-2, atol=4e-3 * np.abs(y).max())
    assert not np.any(big_y[n:])


@pytest.mark.parametrize(
    ("num_tokens", "num_rows", "max_reqs", "num_slots", "expected"),
    [
        (32, 32, 32, 33, True),  # a full decode batch's program
        (16, 16, 32, 33, True),  # a smaller decode program
        (8192, 32, 32, 33, False),  # mixed-step program
        (72, 72, 72, 72, False),  # over the row cap
    ],
)
def test_decode_state_resident_selection(
    monkeypatch, num_tokens, num_rows, max_reqs, num_slots, expected
):
    monkeypatch.setattr(
        mamba_mixer2.pltpu,
        "get_tpu_info",
        lambda: type("Info", (), {"vmem_capacity_bytes": 1 << 40})(),
    )
    conv_dim = N_HEADS * HEAD_DIM + 2 * D_STATE
    chosen = mamba_mixer2._decode_state_resident(
        projected_states=jnp.zeros((num_tokens, 1288), jnp.bfloat16),
        num_rows=num_rows,
        max_reqs=max_reqs,
        conv_state=jnp.zeros((num_slots, KERNEL - 1, conv_dim), jnp.float32),
        recurrent_state=jnp.zeros(
            (num_slots, D_STATE, N_HEADS * HEAD_DIM), jnp.float32
        ),
        n_groups=1,
        interpret=False,
    )
    assert chosen == expected


def test_resident_kernel_caps_rows_and_slots():
    big = 1 << 40
    assert mamba2_decode_state_fits_resident(32, 33, 0, big)
    assert not mamba2_decode_state_fits_resident(72, 100, 0, big)  # rows
    assert not mamba2_decode_state_fits_resident(32, 129, 0, big)  # slots


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_decode_kernel_selection_needs_bf16_rows(dtype):
    conv_dim = N_HEADS * HEAD_DIM + 2 * D_STATE
    chosen = mamba_mixer2._use_decode_kernel(
        projected_states=jnp.zeros((32, 1288), dtype),
        num_rows=32,
        conv_state=jnp.zeros((NUM_SLOTS, KERNEL - 1, conv_dim), jnp.float32),
        recurrent_state=jnp.zeros(
            (NUM_SLOTS, D_STATE, N_HEADS * HEAD_DIM), jnp.float32
        ),
        n_groups=1,
        interpret=True,
    )
    assert chosen == (dtype == jnp.bfloat16)
