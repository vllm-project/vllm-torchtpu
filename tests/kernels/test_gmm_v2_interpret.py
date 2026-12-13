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
"""gmm_v2 in TPU interpret mode on CPU, at a 64-wide expert TP shard.

An expert intermediate of 2048 at MoE TP32 leaves each rank 64 columns: w13 is
[E, H, 128] with gate and up sharing one lane tile, and w2 is [E, 64, H]. The
checks compare that layout with the zero-padded one (each half and w2's
contracting dimension padded to 128), which must give the same output, and
with a float32 reference.

The TPU interpreter reads and writes refs through index transforms only, and
gmm_v2 also reshapes refs and loads scales with a zero stride. The
`interpret_reshape` fixture applies those transforms to the interpreter's host
buffers. These checks cover the arithmetic and the block layout, not Mosaic
lowering, VMEM limits or TPU timing.
"""

import contextlib
import functools
import importlib
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox import gmm_v2 as gmm
from vllm_torchtpu.layers.core import fused_moe_gmm

H = 8192  # Qwen3.8-2.4T hidden size.
SHARD = 64  # Its expert intermediate, 2048, over MoE TP32.
LANES = 128


def _chips() -> list[str]:
    """The chips this jax version describes in full."""
    chips = []
    for name in ("TPU_7X", "TPU_8I"):
        try:
            info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion[name], 1)
            info.get_sublane_tiling(jnp.bfloat16)
        except (KeyError, ValueError, NotImplementedError):
            continue
        chips.append(name)
    return chips


@pytest.fixture
def interpret_reshape(monkeypatch):
    """Lets the TPU interpreter access refs through reshape and zero-stride views."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax._src.state.types import ReshapeTransform

    originals = {name: getattr(ipc, name) for name in ("get", "store", "swap")}
    read = originals["get"].__wrapped__
    write = originals["store"].__wrapped__
    passthrough = ("clock", "source_info", "src_device_id", "src_local_core_id")

    def needs_view(transforms) -> bool:
        return any(
            isinstance(t, ReshapeTransform)
            or any(
                hasattr(i, "stride") and i.stride == 0
                for i in getattr(t, "indices", ())
            )
            for t in transforms
        )

    def index(array, indices):
        basic, repeats, axis = [], [], 0
        for i in indices:
            if isinstance(i, int):
                basic.append(i)
                continue
            if i.stride == 0:
                basic.append(slice(i.start, i.start + 1))
                repeats.append((axis, i.size))
            else:
                basic.append(slice(i.start, i.start + i.size * i.stride, i.stride))
            axis += 1
        array = array[tuple(basic)]
        for axis, size in repeats:
            array = np.repeat(array, size, axis=axis)
        return array

    def view(buffer, transforms):
        out = buffer
        for t in transforms:
            if isinstance(t, ReshapeTransform):
                reshaped = out.reshape(t.shape)
                # A write through a copy would be lost.
                assert np.shares_memory(reshaped, buffer)
                out = reshaped
            else:
                out = index(out, t.indices)
        return out

    def make(name):
        raw = originals[name].__wrapped__

        def impl(token, device_id, core_id, space, buffer_id, transforms, *args, **kw):
            transforms = jax.tree.map(int, transforms)
            if not needs_view(transforms):
                return raw(
                    token, device_id, core_id, space, buffer_id, transforms, *args, **kw
                )
            kept = {k: v for k, v in kw.items() if k in passthrough}
            token, full = read(token, device_id, core_id, space, buffer_id, (), **kept)
            full = np.array(full)
            region = view(full, transforms)
            if name == "get":
                return token, np.array(region)
            value, old = np.asarray(args[0]), np.array(region)
            mask = args[1] if name == "swap" else None
            if mask is None:
                region[...] = value
            else:
                mask = np.asarray(mask)
                region[mask] = value[mask]
            token = write(token, device_id, core_id, space, buffer_id, (), full, **kept)
            return token if name == "store" else (token, old)

        wrapper = functools.wraps(raw)(lambda *a, **kw: impl(*a, **kw))
        wrapper.__wrapped__ = impl
        return wrapper

    for name in originals:
        monkeypatch.setattr(ipc, name, make(name))


@pytest.fixture(params=_chips())
def interpreted_chip(request, monkeypatch, interpret_reshape):
    """Runs gmm_v2's pallas_call interpreted, with one chip's tiling and VMEM."""
    if jax.default_backend() != "cpu":
        pytest.skip("CPU Pallas interpreter; run with JAX_PLATFORMS=cpu")
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion[request.param], 1)
    monkeypatch.setattr(gmm.pltpu, "get_tpu_info", lambda: info)
    # Pallas' pipeline helpers ask jax's own copy for the tiling.
    for module in ("jax._src.tpu_info", "jax._src.pallas.mosaic.tpu_info"):
        with contextlib.suppress(ImportError, AttributeError):
            monkeypatch.setattr(
                importlib.import_module(module), "get_tpu_info", lambda: info
            )
    monkeypatch.setattr(
        gmm.pl,
        "pallas_call",
        functools.partial(gmm.pl.pallas_call, interpret=pltpu.InterpretParams()),
    )
    jitted = (gmm.gmm_v2, fused_moe_gmm.fused_moe_func)
    for fn in jitted:
        fn.clear_cache()
    yield info
    for fn in jitted:
        fn.clear_cache()


def _weights(rng, experts: int):
    """Unpadded FP8 expert weights for one rank: w13 [E, H, 128], w2 [E, 64, H]."""
    fp8 = jnp.float8_e4m3fn
    w13 = jnp.asarray(rng.integers(-8, 9, (experts, H, 2 * SHARD)) / 8, fp8)
    s13 = jnp.asarray(rng.uniform(0.01, 0.03, (experts, 1, 1, 2 * SHARD)), jnp.float32)
    w2 = jnp.asarray(rng.integers(-8, 9, (experts, SHARD, H)) / 8, fp8)
    s2 = jnp.asarray(rng.uniform(0.01, 0.03, (experts, 1, 1, H)), jnp.float32)
    return SimpleNamespace(w13=w13, s13=s13, w2=w2, s2=s2)


def _padded(w):
    """Pads each w13 half and w2's contracting dim to 128 with zeros."""
    experts, pad = w.w13.shape[0], LANES - SHARD

    def halves(t):
        zeros = jnp.zeros((*t.shape[:-1], pad), t.dtype)
        return jnp.concatenate([t[..., :SHARD], zeros, t[..., SHARD:], zeros], -1)

    w2 = jnp.concatenate([w.w2, jnp.zeros((experts, pad, H), w.w2.dtype)], axis=1)
    return SimpleNamespace(w13=halves(w.w13), s13=halves(w.s13), w2=w2, s2=w.s2)


def _f32(w):
    return (
        np.asarray(w.w13, np.float32) * np.asarray(w.s13)[:, 0],
        np.asarray(w.w2, np.float32) * np.asarray(w.s2)[:, 0],
    )


def _silu_mul(acc):
    gate, up = acc[..., :SHARD], acc[..., SHARD:]
    return gate / (1 + np.exp(-gate)) * up


def _rel_l2(actual, expected) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def test_tp_shard_64_tiling(interpreted_chip):
    """Gate and up share one 128-lane block; w2's K=64 is one whole block."""
    lhs = jnp.zeros((48, H), jnp.bfloat16)
    sizes = jnp.asarray([48], jnp.int32)
    w13 = jnp.zeros((1, H, 2 * SHARD), jnp.float8_e4m3fn)
    s13 = jnp.ones((1, 1, 1, 2 * SHARD), jnp.float32)
    configs = functools.partial(
        gmm.make_gmm_configs,
        tile_info=gmm.calculate_tiling,
        vmem_limit_bytes=int(interpreted_chip.vmem_capacity_bytes * 0.9),
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=False,
    )
    offset = jnp.zeros((1,), jnp.int32)
    up_cfgs = configs(lhs, w13, s13, None, sizes, offset, fuse_act="silu")
    assert up_cfgs.packs_gate_up
    assert (up_cfgs.tiles.tile_n, up_cfgs.rhs_tile_n) == (SHARD, LANES)

    w2 = jnp.zeros((1, SHARD, H), jnp.float8_e4m3fn)
    s2 = jnp.ones((1, 1, 1, H), jnp.float32)
    down_cfgs = configs(lhs[:, :SHARD], w2, s2, None, sizes, offset)
    assert down_cfgs.tiles.tile_k == SHARD
    assert not down_cfgs.packs_gate_up

    # Padded halves keep the lane-interleaved gate/up layout.
    padded = configs(
        lhs,
        jnp.zeros((1, H, 2 * LANES), jnp.float8_e4m3fn),
        jnp.ones((1, 1, 1, 2 * LANES), jnp.float32),
        None,
        sizes,
        offset,
        fuse_act="silu",
    )
    assert not padded.packs_gate_up
    assert padded.rhs_tile_n == padded.tiles.tile_n == LANES


def test_fused_activation_rejects_halves_wider_than_a_shared_tile(interpreted_chip):
    lhs = jnp.zeros((16, 256), jnp.bfloat16)
    rhs = jnp.zeros((1, 256, 3 * SHARD), jnp.float8_e4m3fn)
    with pytest.raises(ValueError, match="share one lane tile"):
        gmm.validate_inputs(
            lhs,
            rhs,
            None,
            None,
            jnp.asarray([16], jnp.int32),
            jnp.zeros((1,), jnp.int32),
            fuse_act="silu",
        )


def test_tp_shard_64_gmm_matches_padded_and_reference(interpreted_chip):
    """Both GMMs of the MoE at TP32 shard shapes, against the padded layout."""
    rng = np.random.default_rng(20261213)
    experts, tokens = 6, 48
    w = _weights(rng, experts)
    p = _padded(w)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    # An empty group and uneven ones, as routing produces.
    sizes = np.asarray([12, 0, 2, 7, 8, 19])
    group_sizes = jnp.asarray(sizes, jnp.int32)

    up = functools.partial(
        gmm.gmm_v2, group_sizes=group_sizes, fuse_act="silu", zero_initialize=False
    )
    h = up(x, w.w13, rhs_scale=w.s13)
    h_padded = up(x, p.w13, rhs_scale=p.s13)
    assert h.shape == (tokens, SHARD) and h_padded.shape == (tokens, LANES)
    # The padded columns hold zero weights and zero scales, so every real
    # column runs the same operations in the same order.
    np.testing.assert_array_equal(np.asarray(h), np.asarray(h_padded[:, :SHARD]))

    down = functools.partial(
        gmm.gmm_v2,
        group_sizes=group_sizes,
        zero_initialize=False,
        preferred_element_type=jnp.bfloat16,
    )
    y = down(h, w.w2, rhs_scale=w.s2)
    y_padded = down(h_padded, p.w2, rhs_scale=p.s2)
    assert y.shape == y_padded.shape == (tokens, H)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(y_padded))

    # Float32 references. The up GMM quantizes its lhs to FP8 per 512-column
    # block and accumulates in bf16, as the padded layout does.
    w13_f, w2_f = _f32(w)
    x_f, h_f = np.asarray(x, np.float32), np.asarray(h, np.float32)
    h_ref = np.zeros((tokens, SHARD), np.float32)
    y_ref = np.zeros((tokens, H), np.float32)
    start = 0
    for expert, size in enumerate(sizes):
        rows = slice(start, start + size)
        h_ref[rows] = _silu_mul(x_f[rows] @ w13_f[expert])
        y_ref[rows] = h_f[rows] @ w2_f[expert]
        start += size
    assert _rel_l2(h_f, h_ref) < 0.06
    assert _rel_l2(np.asarray(y, np.float32), y_ref) < 0.01
    np.testing.assert_allclose(np.asarray(y, np.float32), y_ref, atol=3e-2, rtol=3e-2)


def test_tp_shard_64_fused_moe_matches_padded_and_reference(interpreted_chip):
    """Routing, both GMMs and the combine, as the FP8 MoE layer calls them."""
    rng = np.random.default_rng(7)
    experts, tokens, topk = 8, 16, 4
    w = _weights(rng, experts)
    p = _padded(w)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)])
    weights = rng.dirichlet(np.ones(topk), size=tokens)
    run = functools.partial(
        fused_moe_gmm.fused_moe_func,
        topk_weights=jnp.asarray(weights, jnp.bfloat16),
        topk_ids=jnp.asarray(ids, jnp.int32),
        w1_bias=None,
        w2_bias=None,
        topk=topk,
        activation="silu",
        use_ep=False,
        use_sparse_core=False,
    )
    out = run(x, w1=w.w13, w2=w.w2, w1_scale=w.s13, w2_scale=w.s2)
    out_padded = run(x, w1=p.w13, w2=p.w2, w1_scale=p.s13, w2_scale=p.s2)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(out_padded))

    w13_f, w2_f = _f32(w)
    x_f = np.asarray(x, np.float32)
    ref = np.zeros((tokens, H), np.float32)
    for t in range(tokens):
        for e, weight in zip(ids[t], weights[t]):
            ref[t] += weight * (_silu_mul(x_f[t] @ w13_f[e]) @ w2_f[e])
    assert _rel_l2(np.asarray(out, np.float32), ref) < 0.06
