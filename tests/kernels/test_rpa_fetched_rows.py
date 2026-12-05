# SPDX-License-Identifier: Apache-2.0
"""A KV window row past the rows a step fetched cannot reach ``p @ v``.

The decode attention kernels reuse each lane's KV window across items; a row the
current item did not fetch holds an earlier item's bytes and enters ``p @ v`` with
``p == 0``. ``select_fetched_rows`` zeroes those rows, so a NaN left there by
another sequence leaves the output unchanged. Pure jnp: runs on CPU.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, flash_attention


def _cfgs(layout=configs.KVLayout.HEAD_ALONG_SUBLANE, lanes=2):
    serve = SimpleNamespace(
        kv_layout=layout, per_token_scale=False, dtype_out=jnp.float32, scale_v=None
    )
    return SimpleNamespace(
        serve=serve, block=SimpleNamespace(batch_size=lanes), fuse_accum=True
    )


def _pv(p, v, cfgs):
    lanes, kv, tq, _ = p.shape
    zeros = jnp.zeros((kv, tq, v.shape[-1]), jnp.float32)
    alpha = [jnp.ones((kv, tq, 128), jnp.float32)] * lanes
    is_last = np.ones((1, lanes), dtype=bool)
    out, _ = flash_attention.flash_attention_pv(
        p, v, alpha, zeros, 0, is_last, cfgs=cfgs
    )
    return np.asarray(out)


def test_rows_past_the_fetched_rows_are_zero_and_the_rest_untouched():
    rng = np.random.default_rng(0)
    v = jnp.asarray(rng.normal(size=(2, 1, 16, 128)), jnp.bfloat16)
    out = flash_attention.select_fetched_rows(v, [5, 16], _cfgs())
    got, ref = np.asarray(out, np.float32), np.asarray(v, np.float32)
    assert (got[0, :, 5:] == 0).all()
    np.testing.assert_array_equal(got[0, :, :5], ref[0, :, :5])
    np.testing.assert_array_equal(got[1], ref[1])
    # Lanes along the lane axis (SEQ_ALONG_LANE: [B, KV, H, S]).
    vt = jnp.swapaxes(v, -1, -2)
    out_t = flash_attention.select_fetched_rows(
        vt, [5, 16], _cfgs(configs.KVLayout.SEQ_ALONG_LANE)
    )
    np.testing.assert_array_equal(
        np.asarray(out_t), np.asarray(jnp.swapaxes(out, -1, -2))
    )


def test_nan_left_in_unfetched_rows_does_not_reach_the_output():
    rng = np.random.default_rng(1)
    lanes, tq, s, h = 2, 8, 16, 128
    fetched = [6, 11]
    p = rng.uniform(size=(lanes, 1, tq, s)).astype(np.float32)
    for b, n in enumerate(fetched):
        p[b, :, :, n:] = 0.0  # masked: rows the item did not fetch
    p = jnp.asarray(p)
    clean = rng.normal(size=(lanes, 1, s, h)).astype(np.float32)
    stale = clean.copy()
    for b, n in enumerate(fetched):
        stale[b, :, n:, :] = np.nan  # an earlier item's non-finite bytes
    cfgs = _cfgs(lanes=lanes)
    ref = _pv(p, jnp.asarray(clean, jnp.bfloat16), cfgs)
    leaked = _pv(p, jnp.asarray(stale, jnp.bfloat16), cfgs)
    assert np.isnan(leaked).all(axis=-1).any()  # 0 * NaN without the select
    kept = flash_attention.select_fetched_rows(
        jnp.asarray(stale, jnp.bfloat16), fetched, cfgs
    )
    np.testing.assert_array_equal(_pv(p, kept, cfgs), ref)
