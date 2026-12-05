# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill MoE on the expert-TP blobs against the plain-JAX numerics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41.kernels import experts as routed
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_moe as pm
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_moe_tp as tp

from .helpers import interpret_params, tpu_only
from .references import prefill_moe_tp as prefill_moe_tp_ref

RANKS = 8


def _spec(window, hidden=1024, **options):
    return tp.PrefillMoETPSpec(
        window=window,
        hidden=hidden,
        experts=16,
        intermediate=2560,
        logical=2304,
        **options,
    )


def _case(rng, spec):
    e, h, i = spec.experts, spec.hidden, spec.intermediate
    codes13 = rng.integers(0, 16, (e, h, 2 * i)).astype(np.uint8)
    codes2 = rng.integers(0, 16, (e, i, h)).astype(np.uint8)
    w1s = (rng.uniform(0.5, 1, (e, h // 512, 2 * i)) * 2.0**-9).astype(np.float32)
    w2s = (rng.uniform(0.5, 1, (e, i // 512, h)) * 2.0**-9).astype(np.float32)
    es = spec.expert_spec()
    blobs = []
    for r in range(RANKS):
        s = spec.shard(r)
        part = slice(
            s // spec.split * spec.local_experts,
            (s // spec.split + 1) * spec.local_experts,
        )
        blobs.append(
            routed.pack_tp(
                es,
                s,
                codes13[part].view(jnp.float4_e2m1fn),
                w1s[part],
                codes2[part].view(jnp.float4_e2m1fn),
                w2s[part],
            )
        )
    router = (
        (rng.standard_normal((e, h)) * 0.05).astype(jnp.bfloat16),
        (rng.standard_normal(e) * 0.1).astype(np.float32),
    )
    return router, np.stack(blobs)


@pytest.mark.parametrize(
    "window,valid,shard_of_rank,same_token,options",
    [
        (256, 250, (), False, {}),
        (256, 256, (0, 1, 6, 7, 2, 3, 4, 5), False, {}),
        (256, 256, (), True, {}),
        (
            256,
            ((0, 13), (16, 26), (32, 45), (0, 0), (80, 98), (240, 249)),
            (),
            False,
            {},
        ),
        (2048, 2000, (), False, {}),
        (2048, 100, (), False, {}),
        # Several column sweeps: the default split of a wider hidden, and a
        # forced one with packed spans.
        (2048, 2000, (), False, {"hidden": 3072}),
        (
            256,
            ((0, 13), (40, 200)),
            (),
            False,
            {"hidden": 2048, "sweeps": (1024, 1024)},
        ),
    ],
)
def test_prefill_moe_tp_matches_reference(
    window, valid, shard_of_rank, same_token, options
):
    spec = _spec(window, shard_of_rank=shard_of_rank, **options)
    if options:
        assert len(spec.sweeps) == 2, spec.sweeps
    _check(spec, valid, same_token)


@pytest.mark.parametrize(
    "window,valid,tiles,options",
    [
        # The defaults: one-group sweeps, then the fewest row tiles that fit.
        (4096, 4000, 1, {"hidden": 5120}),
        (8192, 8000, 2, {"hidden": 5120}),
        (512, ((0, 13), (40, 200), (300, 301), (448, 512)), 4, {"row_tiles": 4}),
    ],
)
def test_prefill_moe_tp_large_windows(window, valid, tiles, options):
    spec = _spec(window, **options)
    tile, count = spec.kernel_tiles()
    assert count == tiles and tile.vmem_bytes() <= tp.VMEM_BUDGET, (count, tile)
    _check(spec, valid)


@pytest.mark.cpu_test
def test_tile_spans():
    rng = np.random.default_rng(0)
    own, rows = 64, 16
    window = RANKS * own
    rank, at = np.divmod(np.arange(window), own)
    for _ in range(20):
        ends = np.sort(rng.integers(0, window + 1, 12))
        valid = jnp.asarray(ends, jnp.int32)
        live = np.asarray(pm.in_spans(jnp.arange(window), valid))
        for t in range(own // rows):
            spans = pm.tile_spans(valid, own, rows, RANKS, t)
            inner = np.asarray(pm.in_spans(jnp.arange(RANKS * rows), spans))
            mine = at // rows == t
            got = inner[rank[mine] * rows + at[mine] % rows]
            np.testing.assert_array_equal(got, live[mine])


@pytest.mark.cpu_test
def test_large_windows_narrow_sweeps_then_tile():
    """Windows to 4096 rows run in one call (one down group per sweep where
    2048 columns do not fit); past that in tiles of such a call."""
    for window in (512, 1024, 2048, 3072, 4096):
        assert tp.PrefillMoETPSpec(window=window, shared=True).row_tiles == 1
    assert len(tp.PrefillMoETPSpec(window=3072, shared=True).sweeps) == 3
    assert len(tp.PrefillMoETPSpec(window=4096, shared=True).sweeps) == 5
    spec = tp.PrefillMoETPSpec(window=8192, shared=True)
    assert spec.kernel_tiles() == (tp.PrefillMoETPSpec(window=4096, shared=True), 2)


def _check(spec, valid, same_token=False):
    tpu_only("Pallas interpret mode does not support the kernel's reshaped refs")
    if jax.device_count() < RANKS:
        pytest.skip(f"needs {RANKS} devices")
    window = spec.window
    spans = jnp.array([(0, valid)] if np.isscalar(valid) else valid, jnp.int32).reshape(
        -1
    )
    rng = np.random.default_rng(window + int(spans[-1]))
    router, blobs = _case(rng, spec)
    x = rng.standard_normal((window, spec.hidden)).astype(jnp.bfloat16)
    if same_token:
        x[:] = x[:1]
    mesh = Mesh(np.array(jax.devices()[:RANKS]), ("x",))
    call = pm.prefill_moe_call(mesh, spec, 1, 1, interpret=interpret_params())
    xs = jax.device_put(jnp.asarray(x), NamedSharding(mesh, P("x")))
    named = {
        "router_w": jnp.asarray(router[0]).T[None],
        "router_b": jnp.asarray(router[1]).reshape(1, 1, -1),
        "x_w": [jnp.asarray(np.concatenate(list(blobs)))],
    }
    y, ids, w = call(
        jnp.array([1, 0], jnp.int32), spans, xs, *pm.weight_operands(spec, named)
    )
    want, want_w, want_i = prefill_moe_tp_ref.reference_moe_tp(
        spec, jnp.asarray(x), router, blobs, spans
    )
    np.testing.assert_array_equal(np.asarray(ids)[:, :8], np.asarray(want_i))
    np.testing.assert_array_equal(
        np.asarray(w)[:, :8].view(np.uint32), np.asarray(want_w).view(np.uint32)
    )
    got, ref = np.asarray(y.astype(jnp.float32)), np.asarray(want.astype(jnp.float32))
    live = np.zeros(window, bool)
    for a, b in np.asarray(spans).reshape(-1, 2):
        live[a:b] = True
    assert np.all(got[~live] == 0)
    scale = np.abs(ref[live]).max()
    err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    print("rel l2", err, "max abs / max", np.abs(got - ref).max() / scale)
    # A product's rounding depends on its shape on the MXU (the folded tail is
    # a narrow product in the kernel), so the bound is wider there.
    bound = 2e-2 if jax.devices()[0].platform == "tpu" else 3e-3
    assert err < bound, err
