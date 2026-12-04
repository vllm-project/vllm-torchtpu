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
"""CPU unit tests for N14c/N15a GDN v3 wrapper dispatch and 2-D activation guards."""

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
    def _pallas_call(_kernel, *, out_shape, name="", **kwargs):
        def _invoke(*args):
            records.append(
                {
                    "name": name,
                    "args": args,
                    "out_shape": out_shape,
                    "input_output_aliases": kwargs.get("input_output_aliases"),
                }
            )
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
                "q": q_,
                "b": b_,
                "a": a_,
                "zero_initialize_out": kwargs["zero_initialize_out"],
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
    # S2a replaces the outer 2-way cond with a single flat top-level 5-way
    # switch (3-D fallback, pure 2-D, direct mixed 2-D, packed mixed 2-D,
    # packed pure 2-D) with zero nested conds around _exec_per_seq.
    assert switch_calls == 1
    assert cond_calls == 0
    assert len(dr_calls) == 3
    for dc in dr_calls:
        assert dc["zero_initialize_out"] is True
        # N15a: deferred replay receives raw 2-D bfloat16 activations directly.
        assert dc["q"].ndim == 2 and dc["q"].dtype == jnp.bfloat16
        assert dc["q"].shape[0] == batch_size
        assert dc["b"].shape == (batch_size, 4)
        assert dc["b"].dtype == jnp.bfloat16
        assert dc["a"].shape == (batch_size, 4)
        assert dc["a"].dtype == jnp.bfloat16

    pack_calls = [c for c in pallas_calls if c["name"].startswith("pack_per_seq_qba")]
    gdn_calls = [
        c for c in pallas_calls if not c["name"].startswith("pack_per_seq_qba")
    ]
    p2d = [c for c in gdn_calls if "_2d" in c["name"]]
    p3d = [c for c in gdn_calls if "_2d" not in c["name"]]
    assert len(pack_calls) == 2
    assert len(p2d) == 4 and len(p3d) == 1
    # All 2-D PER_SEQ branches (pure, direct mixed, packed mixed/pure) take 2-D bf16.
    for c in p2d:
        assert c["args"][1].ndim == 2 and c["args"][1].dtype == jnp.bfloat16
    # 3-D PER_SEQ fallback inside _exec_per_seq casts to 3-D float32 only there.
    assert p3d[0]["args"][1].shape == (batch_size, 1, dim)
    assert p3d[0]["args"][1].dtype == jnp.float32
    assert p3d[0]["args"][2].shape == (batch_size, 1, 128)
    assert p3d[0]["args"][2].dtype == jnp.float32
    assert p3d[0]["args"][3].shape == (batch_size, 1, 128)
    assert p3d[0]["args"][3].dtype == jnp.float32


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
        dr_calls.append({"q": q_, "b": b_, "a": a_, **kwargs})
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
    assert dr_calls[0]["q"].ndim == 2 and dr_calls[0]["q"].dtype == jnp.bfloat16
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
        dr_calls.append({"q": q_, "b": b_, "a": a_, **kwargs})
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
    assert dr_calls[0]["q"].ndim == 2 and dr_calls[0]["q"].dtype == jnp.bfloat16


@pytest.mark.parametrize(
    ("batch_size", "d_k", "d_v", "exp_cond", "exp_switch"),
    [
        # M=1024 > 128*4: can_2d_per_seq=True, can_pack_2d=True, can_2d_batched=False
        # -> single flat 3-way switch (3-D, pure 2-D, packed pure 2-D), no nested cond.
        (1024, 128, 128, 0, 1),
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
    """At M=16384, qkv stays zero-copy 2-D bf16 and b/a slice to decode_cap=512."""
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
    # Poison rows >= decode_cap with NaN to prove b/a decode_cap slicing never
    # reads them and qkv is passed zero-copy without an HBM cast/copy.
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
        def _invoke(tables, qkv_in, ba_in, st, in_act, weights):
            del tables, weights
            captured.append(
                {
                    "qkv_in": qkv_in,
                    "ba_in": ba_in,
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
    assert rec["qkv_in"] is qkv
    assert rec["qkv_in"].shape == (batch_size, qkv_cols)
    assert rec["qkv_in"].dtype == jnp.bfloat16
    assert (
        rec["ba_in"].shape == (decode_cap, 256) and rec["ba_in"].dtype == jnp.bfloat16
    )
    assert rec["out_shape"][0].shape == (batch_size, n_v, d_v)
    assert rec["in_act"].shape == (batch_size, n_v, d_v)
    assert np.all(np.asarray(rec["in_act"]) == 0.0)

    b2_full = jnp.pad(b, ((0, 0), (0, 128 - n_v)))
    a2_full = jnp.pad(a, ((0, 0), (0, 128 - n_v)))
    for got, ref in (
        (rec["ba_in"][:, :128], b2_full[:decode_cap]),
        (rec["ba_in"][:, 128:], a2_full[:decode_cap]),
    ):
        g_np, r_np = np.asarray(got), np.asarray(ref)
        assert np.all(np.isfinite(g_np))
        np.testing.assert_array_equal(
            g_np.view(np.uint16),
            r_np.view(np.uint16),
        )


def test_s2a_pf_starts_aligned_ignores_decode_slots_and_checks_align():
    """S2a alignment predicate inspects only PER_SEQ `[d0, d_end)` slots."""
    seq_ids = jnp.arange(9, dtype=jnp.int32)
    # 4 decode slots at 0, 4, 8, 12 (unaligned mod 16), prefill starts at 16 & 48.
    qsl = jnp.array([0, 4, 8, 12, 16, 48, 80, 80, 80], dtype=jnp.int32)
    dist = jnp.array([4, 6, 6], dtype=jnp.int32)
    # Decode slot 1 has unaligned ckpt offset 3; prefill slots have 32 and -1.
    pco = jnp.array([-1, 3, -1, -1, 32, -1, -1, -1], dtype=jnp.int32)
    assert bool(wrapper._pf_starts_aligned(qsl, dist, seq_ids, 16, pco)) is True
    assert bool(wrapper._pf_starts_aligned(qsl, dist, seq_ids, 32, pco)) is False

    # Unaligned prefill start (20 = 5 decode slots) fails mod 16.
    qsl_un = jnp.array([0, 4, 8, 12, 16, 20, 84, 84, 84], dtype=jnp.int32)
    dist_un = jnp.array([5, 6, 6], dtype=jnp.int32)
    assert bool(wrapper._pf_starts_aligned(qsl_un, dist_un, seq_ids, 16, None)) is False

    # Unaligned prefill checkpoint offset on active prefill slot fails mod 16.
    pco_un = jnp.array([-1, -1, -1, -1, 17, -1, -1, -1], dtype=jnp.int32)
    assert bool(wrapper._pf_starts_aligned(qsl, dist, seq_ids, 16, pco_un)) is False


def test_s2a_packed_metadata_preserves_out_r_base_and_ckpt_match():
    """Packed metadata aligns input offsets to 16 and keeps original ckpt rows."""
    from vllm_torchtpu.kernels.gdn.v3 import memory_ref

    shape = (1, 1)
    orig_rb = jnp.array([44, 300, 355, 0, 0, 0, 0, 0], dtype=jnp.int32)
    r_sizes = jnp.array([256, 55, 19, 99, 0, 0, 0, 0], dtype=jnp.int32)
    s_idx = jnp.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=jnp.int32)
    flags = jnp.zeros((8,), dtype=jnp.bool_)
    meta = memory_ref.MetadataRef(
        num_tiles=jnp.int32(3),
        p_id_to_s_idx=memory_ref.SmemWrapper(s_idx, shape),
        p_id_to_r_base=memory_ref.SmemWrapper(orig_rb, shape),
        p_id_to_r_size=memory_ref.SmemWrapper(r_sizes, shape),
        p_id_is_first_tile=memory_ref.SmemWrapper(flags, shape),
        p_id_is_last_tile=memory_ref.SmemWrapper(flags, shape),
        s_idx_has_initial_state=jnp.zeros((2,), dtype=jnp.bool_),
        s_idx_to_state_indices=jnp.zeros((2,), dtype=jnp.int32),
        s_idx_to_read_offset=jnp.zeros((2,), dtype=jnp.int32),
        s_idx_to_prefill_ckpt_row=jnp.array([355, -1], dtype=jnp.int32),
        s_idx_to_prefill_ckpt_index=jnp.array([7, -1], dtype=jnp.int32),
    )
    packed, total = wrapper._build_packed_2d_metadata(meta, max_tokens=8, row_align=16)
    # 256 -> 256, 55 -> 64, 19 -> 32; tile 3 (size 99) is >= num_tiles -> masked 0.
    assert int(total) == 256 + 64 + 32
    np.testing.assert_array_equal(
        np.asarray(packed.p_id_to_r_base.data[:4]), [0, 256, 320, 352]
    )
    assert packed.p_id_to_out_r_base is not None
    np.testing.assert_array_equal(
        np.asarray(packed.p_id_to_out_r_base.data[:3]), [44, 300, 355]
    )
    # Tile 1 ends at original row 300 + 55 == 355 (not packed row 256 + 55 == 311).
    assert bool(packed.is_prefill_ckpt_tile(jnp.int32(0), 0)) is False
    assert bool(packed.is_prefill_ckpt_tile(jnp.int32(1), 0)) is True
    assert bool(packed.is_prefill_ckpt_tile(jnp.int32(2), 0)) is False


def test_s2a_deferred_fp8_epi_uses_single_flat_switch(monkeypatch):
    """With G1c-epi enabled, dispatch stays one flat 5-way switch (0 nested cond)."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")
    monkeypatch.setenv("TPU_GDN_SCHUR_TRI_INV", "1")

    cond_calls = 0
    switch_calls = 0
    orig_cond = jax.lax.cond
    orig_switch = jax.lax.switch

    def _spy_cond(*args, **kwargs):
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    def _spy_switch(*args, **kwargs):
        nonlocal switch_calls
        switch_calls += 1
        return orig_switch(*args, **kwargs)

    pallas_calls: list[dict] = []
    monkeypatch.setattr(jax.lax, "cond", _spy_cond)
    monkeypatch.setattr(jax.lax, "switch", _spy_switch)
    monkeypatch.setattr(
        spec_deferred_replay,
        "run_spec_deferred_replay_batched",
        lambda q_, b_, a_, st_in, *a, **kw: (
            st_in,
            jnp.zeros((q_.shape[0], kw["n_v"], kw["d_v"]), q_.dtype),
        ),
    )
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))

    _, args, kwargs = _make_lower_args(batch_size=4096, num_seqs=128)
    kwargs["out_norm_weight"] = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
    kwargs["out_norm_eps"] = 1e-6
    kwargs["fallback_epilogue_fn"] = lambda oa, qkv, nw: (
        jnp.zeros((oa.shape[0], oa.shape[1]), jnp.float8_e4m3fn),
        jnp.ones((oa.shape[0],), jnp.float32),
    )
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert cond_calls == 0
    assert switch_calls == 1
    epi_calls = [c for c in pallas_calls if c["name"].endswith("_fp8epi")]
    assert len(epi_calls) == 1


def test_bf16_epi_dispatch_single_output_and_alias_index(monkeypatch):
    """BF16 epilogue emits _bf16epi with single y_out and state aliases at 1+."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "rec")
    monkeypatch.setenv("TPU_GDN_SCHUR_TRI_INV", "1")

    cond_calls = 0
    switch_calls = 0
    orig_cond = jax.lax.cond
    orig_switch = jax.lax.switch

    def _spy_cond(*args, **kwargs):
        nonlocal cond_calls
        cond_calls += 1
        return orig_cond(*args, **kwargs)

    def _spy_switch(*args, **kwargs):
        nonlocal switch_calls
        switch_calls += 1
        return orig_switch(*args, **kwargs)

    pallas_calls: list[dict] = []
    monkeypatch.setattr(jax.lax, "cond", _spy_cond)
    monkeypatch.setattr(jax.lax, "switch", _spy_switch)
    monkeypatch.setattr(
        spec_deferred_replay,
        "run_spec_deferred_replay_batched",
        lambda q_, b_, a_, st_in, *a, **kw: (
            st_in,
            jnp.zeros((q_.shape[0], kw["n_v"], kw["d_v"]), q_.dtype),
        ),
    )
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))

    _, args, kwargs = _make_lower_args(batch_size=4096, num_seqs=128)
    kwargs["out_norm_weight"] = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
    kwargs["out_norm_eps"] = 1e-6
    kwargs["fallback_epilogue_fn"] = lambda oa, _qkv, _nw: jnp.zeros(
        (oa.shape[0], oa.shape[1]), jnp.bfloat16
    )
    kwargs["emit_fp8_epilogue"] = False
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        lowered = wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert cond_calls == 0
    assert switch_calls == 1
    epi_calls = [c for c in pallas_calls if c["name"].endswith("_bf16epi")]
    assert len(epi_calls) == 1
    assert len(epi_calls[0]["out_shape"]) == 2
    assert epi_calls[0]["out_shape"][0].shape == (4096, 512)
    assert epi_calls[0]["out_shape"][0].dtype == jnp.bfloat16
    aliases = epi_calls[0]["input_output_aliases"]
    assert sorted(aliases.values()) == [1, 2]
    out_aval = lowered.out_info
    assert out_aval[1].shape == (4096, 512)
    assert out_aval[1].dtype == jnp.bfloat16


def test_bf16_epi_fallback_m512_returns_bf16_array(monkeypatch):
    """When M < 1024, BF16 epilogue runs fallback_epilogue_fn and returns 1 array."""
    _patch_fake_tpu(monkeypatch)
    monkeypatch.setenv("TPU_GDN_SPEC_DEFERRED_REPLAY", "off")
    monkeypatch.setenv("TPU_GDN_SCHUR_TRI_INV", "1")

    pallas_calls: list[dict] = []
    monkeypatch.setattr(wrapper.pl, "pallas_call", _make_stub_pallas(pallas_calls))
    fb_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _fb(oa, qkv, _nw):
        fb_calls.append((tuple(oa.shape), tuple(qkv.shape)))
        return jnp.zeros((oa.shape[0], oa.shape[1]), jnp.bfloat16)

    _, args, kwargs = _make_lower_args(
        batch_size=512, num_seqs=128, with_deferred_meta=False
    )
    kwargs["out_norm_weight"] = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
    kwargs["out_norm_eps"] = 1e-6
    kwargs["fallback_epilogue_fn"] = _fb
    kwargs["emit_fp8_epilogue"] = False
    wrapper.fused_conv1d_gdn.clear_cache()
    try:
        lowered = wrapper.fused_conv1d_gdn.lower(*args, **kwargs)
    finally:
        wrapper.fused_conv1d_gdn.clear_cache()

    assert not any(c["name"].endswith("_bf16epi") for c in pallas_calls)
    assert len(fb_calls) >= 1
    assert fb_calls[0] == ((512, 512), (512, 1536))
    assert lowered.out_info[1].shape == (512, 512)
    assert lowered.out_info[1].dtype == jnp.bfloat16
