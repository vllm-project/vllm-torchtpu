# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A window row's result does not depend on its place in the kernel's tile
(a request gives the same bits alone and packed behind another one)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense, engram, mhc
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_boundary as pb
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_engram as pen

BF16, F32 = jnp.bfloat16, jnp.float32
TILE = 128


@pytest.fixture
def tpu():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic's add order is a TPU property")


def _bits(x):
    x = np.asarray(x)
    return x.view({2: np.uint16, 4: np.uint32}[x.dtype.itemsize])


def _swap(rows):
    """Row order with the halves of every tile exchanged (its own inverse)."""
    return np.arange(rows).reshape(-1, 2, TILE // 2)[:, ::-1].reshape(-1)


@pytest.mark.multichip
@pytest.mark.parametrize("layer", [0, 1])
def test_engram_gate(tpu, layer):
    if jax.device_count() < 8:
        pytest.skip("needs eight devices")
    mesh = Mesh(np.array(sorted(jax.devices(), key=lambda d: d.id)[:8]), ("x",))
    ranks, rows = 8, 1024
    spec = pen.PrefillEngramSpec(rows=rows, tile=TILE)
    rng = np.random.default_rng(7)

    # Packed table rows: FP8 bytes without NaN codes, scale words of exponents.
    block = spec.cols * TILE
    raw = rng.integers(
        0, 256, (ranks * ranks, spec.tiles, spec.cols, TILE, 64, 4), np.uint8
    )
    raw[(raw & 0x7F) == 0x7F] -= 1
    scales = rng.integers(100, 150, (*raw.shape[:4], 2, 4), np.uint8)
    send = np.zeros((*raw.shape[:4], 128), np.int32)
    send[..., :64] = raw.view(np.int32)[..., 0]
    send[..., 64:66] = scales.view(np.int32)[..., 0]

    residual = rng.standard_normal((ranks * rows, 20480)) * 0.02
    residual *= np.exp(1.5 * rng.standard_normal((1, 20480)))
    residual = np.asarray(jnp.asarray(residual, BF16))
    wspec = engram.EngramSpec(rows=16, requests=1).wkv
    w = jnp.asarray(rng.standard_normal((6144, 25600)) * 0.05, jnp.float8_e4m3fn)
    w = np.stack([dense.pack_weight(wspec, np.asarray(w))] * 2)
    s = (rng.uniform(0.5, 1.5, 25600) * 0.02).astype(np.float32)
    s = np.stack([dense.pack_scales(wspec, s)] * 2)
    qk = [
        np.asarray(jnp.asarray(rng.uniform(0.5, 1.5, (4, 5120)), BF16), np.float32)
        for _ in "qk"
    ]
    qk = np.stack([engram.pack_qk(*qk)] * 2)
    keep = np.ones(ranks * rows, np.int32)

    call = pen.engram_call(mesh, spec)
    rep, split = NamedSharding(mesh, P()), NamedSharding(mesh, P("x"))

    def run(order, tile_order):
        got = call(
            jnp.array([1, layer], jnp.int32),
            jax.device_put(
                send[..., tile_order, :].reshape(-1, spec.tiles * block, 128), split
            ),
            jax.device_put(residual[order], split),
            jax.device_put(keep, split),
            *(jax.device_put(v, rep) for v in (w, s, qk)),
        )
        return _bits(got)[order]

    identity = np.arange(ranks * rows)
    base = run(identity, np.arange(TILE))
    other = run(_swap(ranks * rows), _swap(TILE))
    assert int((base != other).any(1).sum()) == 0


def test_pre(tpu):
    rows, boundaries, boundary = 256, 4, 2
    call = jax.jit(pb.boundary_rows_call(rows, "pre"))
    rng = np.random.default_rng(11)
    norm = np.asarray(jnp.asarray(rng.uniform(0.5, 1.5, 5120), BF16), np.float32)
    scale = np.array([0.5, 0.7, 0.9], np.float32)
    fn, params = [], []
    for _ in range(boundaries):
        weight = (rng.standard_normal((24, 20480)) * 1e-2).astype(np.float32)
        base = (rng.standard_normal(24) * 0.1).astype(np.float32)
        fn.append(mhc.pack_mix_weight(weight))
        params.append(mhc.pack_params(norm, scale, base))
    fn, params = jnp.asarray(np.stack(fn)), jnp.asarray(np.stack(params))
    residual = rng.standard_normal((rows, 20480))
    residual *= np.exp(1.5 * rng.standard_normal((rows, 20480)))
    residual = np.asarray(jnp.asarray(residual, BF16))
    pre = rng.uniform(0, 1, (rows, 4)).astype(np.float32)

    def lanes(a):
        return jnp.asarray(np.moveaxis(a.reshape(rows // TILE, TILE, -1), 1, -1))

    def run(order):
        value, *gates = call(
            jnp.array([1, boundary], jnp.int32),
            jnp.asarray(residual[order]),
            lanes(pre[order]),
            fn,
            params,
        )
        gates = [np.moveaxis(np.asarray(g), -1, 1).reshape(rows, -1) for g in gates]
        return [_bits(v)[np.argsort(order)] for v in (value, *gates)]

    base = run(np.arange(rows))
    for roll in (16, 32, 64):
        got = run(np.roll(np.arange(rows), roll))
        assert [int((a != b).sum()) for a, b in zip(base, got)] == [0, 0, 0, 0]
