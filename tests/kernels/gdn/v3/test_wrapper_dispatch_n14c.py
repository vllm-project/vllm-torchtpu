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
"""CPU unit tests for N14c GDN v3 wrapper dispatch and decode_cap guards."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gdn.v3 import config, spec_deferred_replay, wrapper

_FAKE_TPU_INFO = types.SimpleNamespace(
    num_lanes=128,
    num_sublanes=8,
    vmem_capacity_bytes=128 * 1024 * 1024,
)


def _patch_fake_tpu(monkeypatch):
    monkeypatch.setenv("TPU_ENABLE_GDN_DYNAMIC_TILING", "0")
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: _FAKE_TPU_INFO)
    monkeypatch.setattr(
        spec_deferred_replay.pltpu, "get_tpu_info", lambda: _FAKE_TPU_INFO
    )
    monkeypatch.setattr(
        config.GDNConfig,
        "get_vmem_limit_bytes",
        staticmethod(lambda _window_size=1: 64 * 1024 * 1024),
    )


def _make_stub_pallas(records: list[dict]):
    def _pallas_call(_kernel, *, out_shape, name="", **_kwargs):
        def _invoke(*args):
            records.append({"name": name, "args": args, "out_shape": out_shape})
            return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), out_shape)

        return _invoke

    return _pallas_call


def _make_lower_args(
    *,
    batch_size: int,
    num_seqs: int,
    n_kq: int = 2,
    n_v: int = 4,
    d_k: int = 128,
    d_v: int = 128,
    kernel_size: int = 4,
    num_spec_tokens: int = 3,
    wide_qkvz: bool = True,
    with_deferred_meta: bool = True,
):
    dim = 2 * n_kq * d_k + n_v * d_v
    qkv_cols = dim + n_v * d_v if wide_qkvz else dim
    window_size = num_spec_tokens + 1
    num_slots = num_seqs + 4
    args = (
        jax.ShapeDtypeStruct((batch_size, qkv_cols), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch_size, n_v), jnp.bfloat16),
        jax.ShapeDtypeStruct((batch_size, n_v), jnp.bfloat16),
        (
            jax.ShapeDtypeStruct((num_slots, kernel_size - 1, dim), jnp.float32),
            jax.ShapeDtypeStruct((num_slots, n_v, d_k, d_v), jnp.float32),
        ),
        jax.ShapeDtypeStruct((dim, 1, kernel_size), jnp.bfloat16),
        None,
        jax.ShapeDtypeStruct((n_v,), jnp.float32),
        jax.ShapeDtypeStruct((n_v,), jnp.float32),
        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((num_seqs, window_size), jnp.int32),
        None,
        None,
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32) if with_deferred_meta else None,
        jax.ShapeDtypeStruct((num_seqs,), jnp.int32) if with_deferred_meta else None,
    )
    kwargs = dict(
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
        zero_initialize_out=True,
    )
    return dim, args, kwargs


@pytest.mark.parametrize("batch_size", [1024, 16384])
def test_n14c_deferred_large_m_hoists_meta_shares_3d_and_skips_nested_cond(
    monkeypatch, batch_size: int
):
    """At M > num_seqs * window_size: 1x hoisted metadata, 1x 3-D cast, 1 cond."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")

    meta_calls = 0
    orig_meta = wrapper.metadata.compute_per_seq_metadata

    def _spy_meta(*args, **kwargs):
        nonlocal meta_calls
        meta_calls += 1
        return orig_meta(*args, **kwargs)

    cond_calls = 0
    orig_cond = jax.lax.cond

    def _spy_cond(*args, **kwargs):
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    switch_calls = 0
    orig_switch = jax.lax.switch

    def _spy_switch(*args, **kwargs):
        nonlocal switch_calls
        switch_calls += 1
        return orig_switch(*args, **kwargs)

    dr_calls: list[dict] = []

    def _stub_dr(q_, b_, a_, st_in, *args, **kwargs):
        dr_calls.append(
            {
                "zero_initialize_out": kwargs["zero_initialize_out"],
                "precomputed_3d_act": kwargs["precomputed_3d_act"],
            }
        )
        out = jnp.zeros((q_.shape[0], kwargs["n_v"], kwargs["d_v"]), q_.dtype)
        return st_in, out

    pallas_calls: list[dict] = []
    monkeypatch.setattr(wrapper.metadata, "compute_per_seq_metadata", _spy_meta)
    monkeypatch.setattr(jax.lax, "cond", _spy_cond)
    monkeypatch.setattr(jax.lax, "switch", _spy_switch)
    monkeypatch.setattr(
        spec_deferred_replay, "run_spec_deferred_replay_batched", _stub_dr
    )
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))

    dim, args, kwargs = _make_lower_args(batch_size=batch_size, num_seqs=128)
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert meta_calls == 1
    assert switch_calls == 0
    # Only the outer use_2d_per_seq_rt cond; no nested cond around _exec_per_seq
    # and no cond wrapping _run_deferred_batched.
    assert cond_calls == 1
    assert len(dr_calls) == 1
    assert dr_calls[0]["zero_initialize_out"] is True
    pre = dr_calls[0]["precomputed_3d_act"]
    assert pre is not None
    q3, b3, a3 = pre
    assert q3.shape == (batch_size, 1, dim) and q3.dtype == jnp.float32
    assert b3.shape == (batch_size, 1, 128) and b3.dtype == jnp.float32
    assert a3.shape == (batch_size, 1, 128) and a3.dtype == jnp.float32

    assert len(pallas_calls) == 2
    p2d = [c for c in pallas_calls if "_2d" in c["name"]]
    p3d = [c for c in pallas_calls if "_2d" not in c["name"]]
    assert len(p2d) == 1 and len(p3d) == 1
    # 2-D pure prefill branch receives raw 2-D bfloat16 activations.
    assert p2d[0]["args"][1].ndim == 2 and p2d[0]["args"][1].dtype == jnp.bfloat16
    # 3-D PER_SEQ branch reuses the exact same float32 (q3, b3, a3) tracers.
    assert p3d[0]["args"][1] is q3
    assert p3d[0]["args"][2] is b3
    assert p3d[0]["args"][3] is a3


def test_n14c_deferred_small_m_hoists_meta_and_keeps_nested_cond(monkeypatch):
    """At M <= num_seqs * window_size: metadata still hoisted, nested cond kept."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")

    meta_calls = 0
    orig_meta = wrapper.metadata.compute_per_seq_metadata

    def _spy_meta(*args, **kwargs):
        nonlocal meta_calls
        meta_calls += 1
        return orig_meta(*args, **kwargs)

    cond_calls = 0
    orig_cond = jax.lax.cond

    def _spy_cond(*args, **kwargs):
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    dr_calls: list[dict] = []

    def _stub_dr(q_, b_, a_, st_in, *args, **kwargs):
        dr_calls.append(kwargs)
        out = jnp.zeros((q_.shape[0], kwargs["n_v"], kwargs["d_v"]), q_.dtype)
        return st_in, out

    pallas_calls: list[dict] = []
    monkeypatch.setattr(wrapper.metadata, "compute_per_seq_metadata", _spy_meta)
    monkeypatch.setattr(jax.lax, "cond", _spy_cond)
    monkeypatch.setattr(
        spec_deferred_replay, "run_spec_deferred_replay_batched", _stub_dr
    )
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))

    _, args, kwargs = _make_lower_args(batch_size=512, num_seqs=128)
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert meta_calls == 1
    assert cond_calls == 1
    assert dr_calls[0]["precomputed_3d_act"] is not None
    assert dr_calls[0]["zero_initialize_out"] is True
    assert len(pallas_calls) == 1


def test_n14c_deferred_batched_only_skips_per_seq_metadata(monkeypatch):
    """batched_only=True skips PER_SEQ metadata hoisting and 3-D precompute."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")

    meta_calls = 0

    def _spy_meta(*_args, **_kwargs):
        nonlocal meta_calls
        meta_calls += 1
        raise AssertionError("compute_per_seq_metadata must not run for batched_only")

    dr_calls: list[dict] = []

    def _stub_dr(q_, b_, a_, st_in, *args, **kwargs):
        dr_calls.append(kwargs)
        out = jnp.zeros((q_.shape[0], kwargs["n_v"], kwargs["d_v"]), q_.dtype)
        return st_in, out

    monkeypatch.setattr(wrapper.metadata, "compute_per_seq_metadata", _spy_meta)
    monkeypatch.setattr(
        spec_deferred_replay, "run_spec_deferred_replay_batched", _stub_dr
    )

    _, args, kwargs = _make_lower_args(batch_size=512, num_seqs=128)
    kwargs["batched_only"] = True
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert meta_calls == 0
    assert len(dr_calls) == 1
    assert dr_calls[0]["precomputed_3d_act"] is None


@pytest.mark.parametrize(
    ("batch_size", "d_k", "d_v", "exp_cond", "exp_switch"),
    [
        # M=1024 > 128*4: can_2d_per_seq=True, can_2d_batched=False, no nested cond.
        (1024, 128, 128, 1, 0),
        # M=1024 > 128*4: non-2D else branch skips nested cond too.
        (1024, 16, 16, 0, 0),
        # M=512 <= 128*4: can_2d_batched=True (outer cond) + nested _run_3d cond.
        (512, 128, 128, 2, 0),
    ],
)
def test_n14c_non_deferred_bounds_can_2d_batched_and_nested_cond(
    monkeypatch, batch_size: int, d_k: int, d_v: int, exp_cond: int, exp_switch: int
):
    """Non-deferred N12a/N12b-gdn guards bound dispatch to num_seqs * window_size."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "off")

    cond_calls = 0
    orig_cond = jax.lax.cond

    def _spy_cond(*args, **kwargs):
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    switch_calls = 0
    orig_switch = jax.lax.switch

    def _spy_switch(*args, **kwargs):
        nonlocal switch_calls
        switch_calls += 1
        return orig_switch(*args, **kwargs)

    pallas_calls: list[dict] = []
    monkeypatch.setattr(jax.lax, "cond", _spy_cond)
    monkeypatch.setattr(jax.lax, "switch", _spy_switch)
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))

    _, args, kwargs = _make_lower_args(
        batch_size=batch_size,
        num_seqs=128,
        d_k=d_k,
        d_v=d_v,
        with_deferred_meta=False,
    )
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert cond_calls == exp_cond
    assert switch_calls == exp_switch


def test_n14c_spec_deferred_replay_decode_cap_m16384_bit_exact(monkeypatch):
    """At M=16384, decode_cap=512 matches full-batch f32 cast bit-exact (0 diff)."""
    _patch_fake_tpu(monkeypatch)
    batch_size, num_seqs, n_kq, n_v, d_k, d_v, ksz = 16384, 128, 2, 4, 128, 128, 4
    window_size = 4
    decode_cap = num_seqs * window_size
    dim = 2 * n_kq * d_k + n_v * d_v
    qkv_cols = dim + n_v * d_v

    rng = np.random.default_rng(7)
    qkv_np = rng.standard_normal((batch_size, qkv_cols)).astype(np.float32)
    b_np = rng.standard_normal((batch_size, n_v)).astype(np.float32)
    a_np = rng.standard_normal((batch_size, n_v)).astype(np.float32)
    # Poison rows >= decode_cap with NaN to prove decode_cap slicing never casts them.
    qkv_np[decode_cap:] = np.nan
    b_np[decode_cap:] = np.nan
    a_np[decode_cap:] = np.nan

    qkv = jnp.asarray(qkv_np, dtype=jnp.bfloat16)
    b = jnp.asarray(b_np, dtype=jnp.bfloat16)
    a = jnp.asarray(a_np, dtype=jnp.bfloat16)
    states = (
        jnp.zeros((num_seqs + 4, ksz - 1, dim), jnp.float32),
        jnp.zeros((num_seqs + 4, n_v, d_k, d_v), jnp.float32),
    )
    conv_w = jnp.zeros((dim, 1, ksz), jnp.bfloat16)
    a_log = jnp.full((n_v,), -1.0, jnp.float32)
    dt_bias = jnp.zeros((n_v,), jnp.float32)
    qsl = jnp.arange(num_seqs + 1, dtype=jnp.int32) * window_size
    sidx = jnp.arange(num_seqs, dtype=jnp.int32) + 1
    ckpt = jnp.broadcast_to(sidx[:, None], (num_seqs, window_size))
    read_off = jnp.zeros((num_seqs,), jnp.int32)
    rmeta = jnp.zeros((num_seqs,), jnp.int32)
    mmat = jnp.zeros((num_seqs,), jnp.int32)
    slens = jnp.full((num_seqs,), 16, jnp.int32)
    end_seq = jnp.array(16, dtype=jnp.int32)

    captured: list[dict] = []

    def _stub_pallas(_kernel, *, out_shape, **_kwargs):
        def _invoke(tables, q3, b3, a3, st, in_act, weights):
            del tables, weights
            captured.append(
                {
                    "q3": q3,
                    "b3": b3,
                    "a3": a3,
                    "in_act": in_act,
                    "out_shape": out_shape,
                }
            )
            return jnp.zeros(out_shape[0].shape, out_shape[0].dtype), st

        return _invoke

    monkeypatch.setattr(spec_deferred_replay.pl, "pallas_call", _stub_pallas)

    spec_deferred_replay.run_spec_deferred_replay_batched(
        qkv,
        b,
        a,
        states,
        conv_w,
        None,
        a_log,
        dt_bias,
        qsl,
        sidx,
        ckpt,
        read_off,
        rmeta,
        mmat,
        slens,
        end_seq,
        mode="rec",
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=ksz,
        num_spec_tokens=3,
        is_shared=False,
        zero_initialize_out=True,
    )
    rec = captured[0]
    assert rec["q3"].shape == (decode_cap, 1, dim)
    assert rec["b3"].shape == (decode_cap, 1, 128)
    assert rec["a3"].shape == (decode_cap, 1, 128)
    assert rec["out_shape"][0].shape == (batch_size, n_v, d_v)
    assert rec["in_act"].shape == (batch_size, n_v, d_v)
    assert np.all(np.asarray(rec["in_act"]) == 0.0)

    # Full-batch reference cast/pad over rows [:decode_cap]: exact uint32 equality.
    q3_full = qkv[:, :dim].astype(jnp.float32).reshape(batch_size, 1, dim)
    b3_full = jnp.pad(b.astype(jnp.float32), ((0, 0), (0, 128 - n_v))).reshape(
        batch_size, 1, 128
    )
    a3_full = jnp.pad(a.astype(jnp.float32), ((0, 0), (0, 128 - n_v))).reshape(
        batch_size, 1, 128
    )
    for got, ref in (
        (rec["q3"], q3_full[:decode_cap]),
        (rec["b3"], b3_full[:decode_cap]),
        (rec["a3"], a3_full[:decode_cap]),
    ):
        g_np, r_np = np.asarray(got), np.asarray(ref)
        assert np.all(np.isfinite(g_np))
        np.testing.assert_array_equal(
            g_np.view(np.uint32),
            r_np.view(np.uint32),
        )

    # Passing precomputed_3d_act reuses the exact caller arrays unchanged.
    spec_deferred_replay.run_spec_deferred_replay_batched(
        qkv,
        b,
        a,
        states,
        conv_w,
        None,
        a_log,
        dt_bias,
        qsl,
        sidx,
        ckpt,
        read_off,
        rmeta,
        mmat,
        slens,
        end_seq,
        mode="rec",
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=ksz,
        num_spec_tokens=3,
        is_shared=False,
        zero_initialize_out=True,
        precomputed_3d_act=(q3_full, b3_full, a3_full),
    )
    assert captured[1]["q3"] is q3_full
    assert captured[1]["b3"] is b3_full
    assert captured[1]["a3"] is a3_full
