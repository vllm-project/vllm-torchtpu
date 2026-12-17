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
"""CPU tests for the int32 block-32 FP8 wire used by the Ergo EP all-to-all.

Covers the XLA and Pallas (interpret mode) pack/unpack paths in ``fp8_wire``, the
fused output-norm + pack kernel, and the fused dequant + combine-reduce kernel.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops

_PALLAS_ENV = "VLLM_TPU_ERGO_FP8_WIRE_PALLAS"
_LANES = 128
# FP8 E4M3 keeps 3 mantissa bits: round-to-nearest is within 2**-4 relative for
# normals; below the smallest normal (2**-6 * scale) the step is 2**-9 * scale.
_FP8_REL_TOL = 2.0**-4
_FP8_SUBNORMAL_STEP = 2.0**-9


@pytest.fixture(autouse=True)
def _xla_wire_by_default(monkeypatch):
    monkeypatch.setenv(_PALLAS_ENV, "0")


def _uses_pallas(fn, x) -> bool:
    # A fresh lambda per call: make_jaxpr caches traces per function object, and
    # the env var is read at trace time.
    return "pallas_call" in str(jax.make_jaxpr(lambda v: fn(v))(x))


def _lane_amax(x: np.ndarray) -> np.ndarray:
    """Finite per-lane amax of ``(M, cols)``, broadcast back to ``(M, cols)``."""
    m, cols = x.shape
    finite = np.where(np.isfinite(x), np.abs(x), 0.0)
    amax = finite.reshape(m, cols // _LANES, _LANES).max(axis=1)
    return np.tile(amax, (1, cols // _LANES))


def _halves_lane_amax(x: np.ndarray) -> np.ndarray:
    half = x.shape[1] // 2
    return np.concatenate([_lane_amax(x[:, :half]), _lane_amax(x[:, half:])], axis=1)


def _assert_fp8_close(got: np.ndarray, ref: np.ndarray, lane_amax: np.ndarray):
    """``got`` is ``ref`` quantized to FP8 with a per-lane scale of amax / 448."""
    scale = lane_amax / fp8_wire.FP8_E4M3_MAX
    tol = _FP8_REL_TOL * np.abs(ref) + _FP8_SUBNORMAL_STEP * scale + 1e-30
    np.testing.assert_array_less(np.abs(got - ref), tol * 1.01)


def _test_input(m: int, cols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(m, cols)).astype(np.float32)
    x[:, 7] *= 1000.0  # outlier channel: only its lane's scale grows
    x[:, cols // 2 + 3] *= 300.0
    x[1] = 0.0  # all-zero row
    x[2, :] = 1e-35  # finite but below FP8_WIRE_MIN_AMAX: encoded as zeros
    return np.array(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))


@pytest.mark.parametrize("halves", [False, True], ids=["2d", "halves"])
def test_b32_round_trip_within_fp8_tolerance(halves: bool):
    m, cols = 8, 2048
    x = _test_input(m, cols, seed=3)
    pack = fp8_wire.b32_pack_s32_halves if halves else fp8_wire.b32_pack_s32_2d
    unpack = fp8_wire.b32_unpack_s32_halves if halves else fp8_wire.b32_unpack_s32_2d

    packed = pack(jnp.asarray(x, jnp.bfloat16))
    if halves:
        assert packed.shape == (m, 2, cols // 8 + _LANES)
    else:
        assert packed.shape == (m, cols // 4 + _LANES)
    assert packed.dtype == jnp.int32
    out = np.asarray(unpack(packed, out_dtype=jnp.float32))

    assert out.shape == (m, cols)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[1], 0.0)
    np.testing.assert_array_equal(out[2], 0.0)
    lane_amax = _halves_lane_amax(x) if halves else _lane_amax(x)
    _assert_fp8_close(out, x, lane_amax)


def test_b32_non_finite_inputs_do_not_poison_their_lane():
    m, cols = 8, 1024
    x = _test_input(m, cols, seed=5)
    x[3, 5] = np.nan
    x[3, 6] = np.inf
    x[4, 9] = -np.inf
    x[5] = 0.0
    x[5, 11] = np.inf  # the only non-zero in an otherwise all-zero lane

    out = np.asarray(
        fp8_wire.b32_unpack_s32_2d(
            fp8_wire.b32_pack_s32_2d(jnp.asarray(x, jnp.bfloat16)),
            out_dtype=jnp.float32,
        )
    )

    lane_amax = _lane_amax(x)
    # NaN passes through; inf saturates to the lane's finite amax.
    assert np.isnan(out[3, 5])
    assert out[3, 6] == pytest.approx(lane_amax[3, 6], rel=2**-8)
    assert out[4, 9] == pytest.approx(-lane_amax[4, 9], rel=2**-8)
    # A lane with no finite non-zero value has no scale: inf decodes as NaN.
    assert np.isnan(out[5, 11])
    finite = np.isfinite(x)
    expect_nan = np.zeros_like(finite)
    expect_nan[3, 5] = expect_nan[5, 11] = True
    np.testing.assert_array_equal(np.isnan(out), expect_nan)
    _assert_fp8_close(out[finite], x[finite], lane_amax[finite])


@pytest.mark.parametrize("m", [32, 64, 192])
@pytest.mark.parametrize("halves", [False, True], ids=["2d", "halves"])
def test_b32_pallas_matches_xla_bit_for_bit(monkeypatch, m: int, halves: bool):
    cols = 2048
    x = jnp.asarray(_test_input(m, cols, seed=m), jnp.bfloat16)
    pack = fp8_wire.b32_pack_s32_halves if halves else fp8_wire.b32_pack_s32_2d
    unpack = fp8_wire.b32_unpack_s32_halves if halves else fp8_wire.b32_unpack_s32_2d

    monkeypatch.setenv(_PALLAS_ENV, "0")
    assert not _uses_pallas(pack, x)
    packed_xla = np.asarray(pack(x))
    unpacked_xla = np.asarray(unpack(jnp.asarray(packed_xla)).astype(jnp.float32))

    monkeypatch.setenv(_PALLAS_ENV, "1")
    assert _uses_pallas(pack, x)
    packed_pallas = np.asarray(pack(x))
    unpacked_pallas = np.asarray(unpack(jnp.asarray(packed_xla)).astype(jnp.float32))

    np.testing.assert_array_equal(packed_pallas, packed_xla)
    np.testing.assert_array_equal(unpacked_pallas, unpacked_xla)


@pytest.mark.parametrize("m", [8, 16, 48])
def test_b32_pallas_falls_back_off_32_row_blocks(monkeypatch, m: int):
    monkeypatch.setenv(_PALLAS_ENV, "1")
    x = jnp.ones((m, 512), jnp.bfloat16)
    assert not _uses_pallas(fp8_wire.b32_pack_s32_2d, x)


def test_fused_output_norm_fp8_matches_norm_then_pack():
    m, hidden, eps = 256, 1024, 1e-6
    group_sizes_np = np.array([70, 0, 60], dtype=np.int32)  # crosses a tile
    valid = int(group_sizes_np.sum())
    rng = np.random.default_rng(11)
    gmm2 = rng.normal(0.0, 1.0, size=(m, hidden)).astype(np.float32)
    gmm2[:, 13] *= 50.0
    gmm2[valid:] = np.nan  # rows past valid_count must not matter
    scale = rng.uniform(0.5, 2.0, size=(len(group_sizes_np), hidden))

    kw = dict(
        eps=eps,
        out_dtype=jnp.dtype(jnp.bfloat16),
        combine_chunk_cols=hidden // 2,
    )
    args = (
        jnp.asarray(gmm2, jnp.bfloat16),
        jnp.asarray(group_sizes_np),
        jnp.asarray(scale, jnp.float32),
    )
    ref = a2a_ops._apply_expert_output_norm(
        *args, fuse_output_norm=False, fp8_combine=False, **kw
    )
    fused = a2a_ops._apply_expert_output_norm(
        *args, fuse_output_norm=True, fp8_combine=True, **kw
    )

    assert fused.dtype == jnp.int32
    assert fused.shape == (m, 2, hidden // 8 + _LANES)
    ref_2d = np.asarray(ref.reshape((m, hidden)).astype(jnp.float32))[:valid]
    got = np.asarray(fp8_wire.b32_unpack_s32_halves(fused, out_dtype=jnp.float32))[
        :valid
    ]
    assert np.isfinite(got).all()
    # The kernel quantizes the f32 normalized values; the reference rounds them
    # to BF16 first, so allow one BF16 ulp on top of the FP8 tolerance.
    lane_amax = _halves_lane_amax(ref_2d) * (1 + 2**-7)
    _assert_fp8_close(got, ref_2d, lane_amax + 2**-7 * np.abs(ref_2d))
    np.testing.assert_allclose(got, ref_2d, rtol=0.08, atol=1e-2)


@pytest.mark.parametrize("t_shard", [8, 40])
def test_fused_fp8_combine_reduce_matches_bf16_reference(t_shard: int):
    topk, hidden = 4, 1024
    n_routes = t_shard * topk
    rng = np.random.default_rng(t_shard)
    rows = rng.normal(0.0, 1.0, size=(n_routes, hidden)).astype(np.float32)
    rows[:, 21] *= 40.0
    combine = np.asarray(
        fp8_wire.b32_pack_s32_halves(jnp.asarray(rows, jnp.bfloat16))
    ).copy()
    perm = rng.permutation(n_routes).astype(np.int32)
    valid = rng.random((t_shard, topk)) > 0.3
    # Invalid routes carry garbage: FP8 NaN payload bytes and NaN scales.
    nan_bits = np.array([np.nan], np.float32).view(np.int32)[0]
    for idx in range(n_routes):
        tok, k = divmod(idx, topk)
        if not valid[tok, k]:
            combine[perm[idx], :, : hidden // 8] = 0x7F7F7F7F
            combine[perm[idx], :, hidden // 8 :] = nan_bits
    weights = rng.uniform(0.05, 1.0, size=(t_shard, topk)).astype(np.float32)

    kw = dict(
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden,
        topk_weights_float32=True,
        out_dtype=jnp.dtype(jnp.bfloat16),
    )
    route_args = (
        jnp.asarray(perm),
        jnp.asarray(valid),
        jnp.asarray(weights),
    )
    ref = a2a_ops._reduce_combine_outputs(
        fp8_wire.b32_unpack_s32_halves(jnp.asarray(combine)),
        *route_args,
        fuse_combine_reduce=False,
        **kw,
    )
    fused = a2a_ops._reduce_combine_outputs(
        jnp.asarray(combine), *route_args, fuse_combine_reduce=True, **kw
    )

    assert fused.shape == (t_shard, hidden)
    fused_f32 = np.asarray(fused, dtype=np.float32)
    ref_f32 = np.asarray(ref, dtype=np.float32)
    assert np.isfinite(fused_f32).all()
    np.testing.assert_allclose(fused_f32, ref_f32, rtol=2e-2, atol=2e-2)
