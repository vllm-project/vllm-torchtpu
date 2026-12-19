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
"""tc_combine_shared (shared-expert down_proj in the combine's output pass)
against tc_combine + the unfused shared down_proj and add (interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox import tc_combine as K

TOPK = 4
E = 128


def _inputs(t, local, h, ks, seed, empty_block=False):
    rng = np.random.default_rng(seed)
    ids = np.argsort(rng.random((t, E)), axis=1)[:, :TOPK]
    if empty_block:
        # The first token block routes nothing locally.
        ids[: K.TOKEN_BLOCK] = np.arange(local, local + TOPK)
    valid = ids < local
    keys = np.where(valid.reshape(-1), ids.reshape(-1), local)
    order = np.argsort(keys, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(order.size)
    group_sizes = np.bincount(ids[valid], minlength=local)[:local].astype(np.int32)
    count = int(valid.sum())
    y = (rng.standard_normal((t * TOPK, h)) * 3).astype(np.float32)
    y[count:] = np.nan  # rows past the computed prefix are never written
    w = rng.uniform(0.05, 1, (t, TOPK)).astype(np.float32)
    act = (rng.standard_normal((t, ks)) * 2).astype(np.float32)
    ws = rng.standard_normal((ks, h)).astype(np.float32) * 0.05
    scale = 2.0 ** rng.integers(-3, 3, size=(h,)).astype(np.float32)
    return (
        jnp.asarray(y).astype(jnp.bfloat16),
        jnp.asarray(pos.astype(np.int32)),
        jnp.asarray(w.reshape(-1)).astype(jnp.bfloat16),
        jnp.asarray(valid.reshape(-1)),
        jnp.asarray(group_sizes),
        jnp.asarray(act).astype(jnp.bfloat16),
        jnp.asarray(ws).astype(jnp.float8_e4m3fn),
        jnp.asarray(scale).astype(jnp.bfloat16),
    )


def _unfused(y, pos, w, valid, gs, act, ws, scale, routed_scale):
    """The served graph: routed combine * routed_scale, shared down_proj
    (bf16 x bf16(W), bf16 out) * per-channel scale, bf16 add."""
    routed = K.tc_combine(y, pos, w, valid, gs, topk=TOPK, interpret=True)
    routed = routed * jnp.asarray(routed_scale, jnp.bfloat16)
    shared = jnp.dot(act, ws.astype(jnp.bfloat16), preferred_element_type=jnp.bfloat16)
    shared = shared * scale
    return routed + shared


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize(
    "t,local,routed_scale,empty_block",
    [
        (512, 16, 2.0, False),
        (768, 16, 1.0, False),
        (512, 16, 2.0, True),
        (1024, 8, 2.0, False),
    ],
)
def test_shared_combine_matches_unfused(t, local, routed_scale, empty_block, early):
    h, ks = 1024, 384
    args = _inputs(t, local, h, ks, seed=t + local, empty_block=empty_block)
    got = K.tc_combine_shared(
        *args, topk=TOPK, routed_scale=routed_scale, early=early, interpret=True
    )
    want = _unfused(*args, routed_scale)
    g = np.asarray(got.astype(jnp.float32))
    r = np.asarray(want.astype(jnp.float32))
    assert np.isfinite(g).all()
    # Same roundings; only the shared dot's f32 accumulation order may differ.
    np.testing.assert_allclose(g, r, rtol=1e-2, atol=1e-2)
    bitwise = np.mean(
        np.asarray(got).view(np.uint16) == np.asarray(want).view(np.uint16)
    )
    assert bitwise > 0.99, bitwise


def test_shared_combine_fallback_matches_kernel():
    """The plain-gather fallback (rows out of token order) adds the shared
    expert the same way."""
    t, local, h, ks = 512, 16, 1024, 384
    y, pos, w, valid, gs, act, ws, scale = _inputs(t, local, h, ks, seed=7)
    out = K._shared_epilogue(
        K._gather_combine(y, pos, w, valid, TOPK),
        (act, ws.astype(jnp.bfloat16), scale.reshape(1, -1), 2.0),
    )
    got = K.tc_combine_shared(
        y,
        pos,
        w,
        valid,
        gs,
        act,
        ws,
        scale,
        topk=TOPK,
        routed_scale=2.0,
        interpret=True,
    )
    np.testing.assert_allclose(
        np.asarray(got.astype(jnp.float32)),
        np.asarray(out.astype(jnp.float32)),
        rtol=1e-2,
        atol=1e-2,
    )


def test_supported_shared_vmem():
    assert K.supported_shared(8192, 6144, 4, 16, jnp.bfloat16, 384)
    assert not K.supported_shared(8192, 6144, 4, 16, jnp.bfloat16, 3072)


def test_fp8_weight_converted_in_kernel_is_bitwise_bf16():
    """An fp8 shared weight (converted in VMEM) gives the bits of the same
    weight cast to bf16 before the call."""
    args = list(_inputs(512, 16, 1024, 384, seed=11))
    got = K.tc_combine_shared(*args, topk=TOPK, routed_scale=2.0, interpret=True)
    args[6] = args[6].astype(jnp.bfloat16)
    want = K.tc_combine_shared(*args, topk=TOPK, routed_scale=2.0, interpret=True)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


@pytest.mark.parametrize("narrow_x", [False, True])
@pytest.mark.parametrize("n", [2, 4])
def test_column_blocks_are_bitwise_the_whole_call(n, narrow_x):
    """n column-block calls give the whole call's bits; x may hold all
    columns or only the block's."""
    y, pos, w, valid, gs, act, ws, scale = _inputs(768, 16, 2048, 384, seed=5)
    common = dict(topk=TOPK, routed_scale=2.0, fallback=False, interpret=True)
    whole = K.tc_combine_shared(y, pos, w, valid, gs, act, ws, scale, **common)
    cols = y.shape[1] // n
    blocks = []
    for j in range(n):
        x = y[:, j * cols : (j + 1) * cols] if narrow_x else y
        blocks.append(
            K.tc_combine_shared(
                x, pos, w, valid, gs, act, ws, scale, col_block=(j, n), **common
            )
        )
    assert all(b.shape == (768, cols) for b in blocks)
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(blocks, axis=1)).view(np.uint16),
        np.asarray(whole).view(np.uint16),
    )


@pytest.mark.parametrize("narrow_x", [False, True])
def test_routed_only_column_blocks_are_bitwise_the_whole_call(narrow_x):
    """`tc_combine` (no shared expert) in column blocks gives the whole
    call's bits: n ``col_block`` calls on the whole x, or the plain call on
    each block's columns of x."""
    y, pos, w, valid, gs = _inputs(768, 16, 2048, 384, seed=7)[:5]
    common = dict(topk=TOPK, fallback=False, interpret=True)
    whole = K.tc_combine(y, pos, w, valid, gs, **common)
    n = 4
    cols = y.shape[1] // n
    blocks = [
        K.tc_combine(y[:, j * cols : (j + 1) * cols], pos, w, valid, gs, **common)
        if narrow_x
        else K.tc_combine(y, pos, w, valid, gs, col_block=(j, n), **common)
        for j in range(n)
    ]
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(blocks, axis=1)).view(np.uint16),
        np.asarray(whole).view(np.uint16),
    )


@pytest.mark.parametrize("t,local", [(512, 16), (1024, 16), (4096, 16), (1024, 36)])
def test_routed_tile_buffers_are_bitwise_double_buffering(t, local, monkeypatch):
    """Tiles issued `_ROUTED_TILE_BUFFERS` - 1 blocks ahead give the bits of
    double buffering, also with fewer blocks than buffers (t=512, 1024: one
    and two wide blocks) and on blocks that take the chunk loop (local=36)."""
    y, pos, w, valid, gs = _inputs(t, local, 512, 384, seed=t + local)[:5]
    assert K._routed_layout(t, 512, TOPK, local)[1] == K._ROUTED_TILE_BUFFERS > 2
    args = (y, pos, w, valid, gs, None, TOPK, True, False)
    got = K._tc_combine(*args)
    monkeypatch.setattr(K, "_ROUTED_TILE_BUFFERS", 2)
    want = K._tc_combine(*args)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


@pytest.mark.parametrize("t,local", [(1024, 16), (2048, 16), (1024, 36)])
def test_routed_only_wide_token_block_is_bitwise_the_narrow_one(t, local):
    """A token count of whole 2 * TOKEN_BLOCK blocks takes the wide routed
    block; its bits are those of TOKEN_BLOCK-token row pieces (narrow
    blocks: one piece is a single block). The cases give wide blocks of 2
    and 3 chunks (straight-line path) and of 5 (chunk loop)."""
    y, pos, w, valid, gs = _inputs(t, local, 512, 384, seed=t + local)[:5]
    assert K._routed_layout(t, 512, TOPK, local)[0] == 2 * K.TOKEN_BLOCK
    common = dict(topk=TOPK, fallback=False, interpret=True)
    whole = K.tc_combine(y, pos, w, valid, gs, **common)
    tb, k = K.TOKEN_BLOCK, TOPK
    pieces = [
        K.tc_combine(
            y,
            pos[i * tb * k : (i + 1) * tb * k],
            w[i * tb * k : (i + 1) * tb * k],
            valid[i * tb * k : (i + 1) * tb * k],
            gs,
            **common,
        )
        for i in range(t // tb)
    ]
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate(pieces)).view(np.uint16),
        np.asarray(whole).view(np.uint16),
    )


def test_column_block_rejects_bad_split():
    args = _inputs(512, 16, 1024, 384, seed=6)
    with pytest.raises(ValueError):
        K.tc_combine_shared(
            *args, topk=TOPK, fallback=False, col_block=(0, 3), interpret=True
        )


def _routes(t, local, h, topk, seed):
    """Expert-sorted rows for `topk` routes per token (NaN past the prefix)."""
    rng = np.random.default_rng(seed)
    ids = np.argsort(rng.random((t, E)), axis=1)[:, :topk]
    valid = ids < local
    keys = np.where(valid.reshape(-1), ids.reshape(-1), local)
    order = np.argsort(keys, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(order.size)
    group_sizes = np.bincount(ids[valid], minlength=local)[:local].astype(np.int32)
    y = (rng.standard_normal((t * topk, h)) * 3).astype(np.float32)
    y[int(valid.sum()) :] = np.nan
    w = rng.uniform(0.05, 1, (t * topk,)).astype(np.float32)
    return (
        jnp.asarray(y).astype(jnp.bfloat16),
        jnp.asarray(pos.astype(np.int32)),
        jnp.asarray(w),
        jnp.asarray(valid.reshape(-1)),
        jnp.asarray(group_sizes),
    )


@pytest.mark.parametrize("topk", [1, 2, 8])
@pytest.mark.parametrize("w_dtype", [jnp.float32, jnp.bfloat16])
def test_route_split_topk_and_weight_dtype(topk, w_dtype):
    """The slot-major routes for other top-k and for f32 weights against the
    plain gather combine."""
    y, pos, w, valid, gs = _routes(512, 16, 512, topk, seed=topk)
    w = w.astype(w_dtype)
    got = K.tc_combine(y, pos, w, valid, gs, topk=topk, interpret=True)
    want = K._gather_combine(y, pos, w, valid, topk)
    np.testing.assert_allclose(
        np.asarray(got.astype(jnp.float32)),
        np.asarray(want.astype(jnp.float32)),
        rtol=1e-2,
        atol=1e-2,
    )


def test_non_finite_weight_stays_with_its_token():
    """A NaN routing weight drops only its own route: the other tokens of its
    128-lane route group keep finite outputs."""
    y, pos, w, valid, gs = _routes(512, 16, 512, TOPK, seed=3)
    w = w.at[1].set(jnp.nan).astype(jnp.bfloat16)  # token 0, slot 1
    got = np.asarray(K.tc_combine(y, pos, w, valid, gs, topk=TOPK, interpret=True))
    assert np.isfinite(got.astype(np.float32)[1:]).all()
