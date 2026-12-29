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
"""moe_tp_dense load steps on CPU: `_capture` keeps this rank's TP rows of
every expert, and `align_global_scales` follows the layer's per-tensor
scale transform."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3.experimental import moe_tp_dense as tpd

E, EP, RANK, INTER, H = 4, 2, 1, 256, 64
SL = INTER // EP


def _state():
    return {
        "ep": EP,
        "rank": RANK,
        "E": E,
        "H": H,
        "I": INTER,
        "raw": {},
        "seen": {n: set() for n in tpd._RAW},
    }


def _load(st):
    """Feed every expert's checkpoint tensors through `_capture`."""
    g = torch.Generator().manual_seed(0)
    rand = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    ckpt = {
        e: {
            "w1": rand(INTER, H // 2),
            "w3": rand(INTER, H // 2),
            "w2": rand(H, INTER // 2),
            "w1_s": rand(INTER, H // 16),
            "w3_s": rand(INTER, H // 16),
            "w2_s": rand(H, INTER // 16),
            "w1_g": rand(1),
            "w3_g": rand(1),
            "w2_g": rand(1),
        }
        for e in range(E)
    }
    param = torch.empty(0)
    for e, t in ckpt.items():
        for shard in ("w1", "w3"):
            tpd._capture(st, "w13_weight", param, t[shard], shard, e)
            tpd._capture(st, "w13_weight_scale", param, t[f"{shard}_s"], shard, e)
            tpd._capture(st, "w13_weight_scale_2", param, t[f"{shard}_g"], shard, e)
        tpd._capture(st, "w2_weight", param, t["w2"], "w2", e)
        tpd._capture(st, "w2_weight_scale", param, t["w2_s"], "w2", e)
        tpd._capture(st, "w2_weight_scale_2", param, t["w2_g"], "w2", e)
        # Ignored: another shard for the tensor, an expert out of range.
        tpd._capture(st, "w2_weight", param, t["w1"], "w1", e)
        tpd._capture(st, "w13_weight", param, t["w1"], "w1", E + e)
    return ckpt


def test_capture_keeps_this_ranks_rows():
    st = _state()
    ckpt = _load(st)
    raw = st["raw"]
    rows = slice(RANK * SL, (RANK + 1) * SL)
    for e, t in ckpt.items():
        # w13: rank's gate rows at offset 0, its up rows at SL.
        torch.testing.assert_close(raw["w13_weight"][e, :SL], t["w1"][rows])
        torch.testing.assert_close(raw["w13_weight"][e, SL:], t["w3"][rows])
        torch.testing.assert_close(raw["w13_weight_scale"][e, :SL], t["w1_s"][rows])
        torch.testing.assert_close(raw["w13_weight_scale"][e, SL:], t["w3_s"][rows])
        # w2: rank's columns of the contracting dim.
        per = t["w2"].shape[1] // EP
        torch.testing.assert_close(
            raw["w2_weight"][e], t["w2"][:, RANK * per : (RANK + 1) * per]
        )
        per = t["w2_s"].shape[1] // EP
        torch.testing.assert_close(
            raw["w2_weight_scale"][e], t["w2_s"][:, RANK * per : (RANK + 1) * per]
        )
        assert raw["w13_weight_scale_2"][e].tolist() == [
            t["w1_g"].item(),
            t["w3_g"].item(),
        ]
        assert raw["w2_weight_scale_2"][e].item() == t["w2_g"].item()
    assert raw["w13_weight"].shape == (E, 2 * SL, H // 2)
    assert len(st["seen"]["w13_weight"]) == 2 * E


def _layer(st, w13_g, w2_g):
    native = E // EP
    return SimpleNamespace(
        _tpd=st,
        w13_weight_scale_2=torch.nn.Parameter(w13_g[:native], requires_grad=False),
        w2_weight_scale_2=torch.nn.Parameter(w2_g[:native], requires_grad=False),
    )


@pytest.fixture
def scales(monkeypatch):
    monkeypatch.setattr(tpd, "_dummy_weights", lambda: False)
    st = _state()
    st["raw"]["w13_weight_scale_2"] = torch.rand(E, 2) + 0.5
    st["raw"]["w2_weight_scale_2"] = torch.rand(E) + 0.5
    native = slice(RANK * (E // EP), (RANK + 1) * (E // EP))
    return st, {n: st["raw"][n][native].clone() for n in st["raw"]}


def test_align_global_scales_keeps_matching_scales(scales):
    st, mine = scales
    want = {n: t.clone() for n, t in st["raw"].items()}
    tpd.align_global_scales(
        _layer(st, mine["w13_weight_scale_2"], mine["w2_weight_scale_2"])
    )
    for n, t in want.items():
        torch.testing.assert_close(st["raw"][n], t)


def test_align_global_scales_inverts_like_the_layer(scales):
    st, mine = scales
    want = {n: torch.reciprocal(t) for n, t in st["raw"].items()}
    tpd.align_global_scales(
        _layer(
            st,
            torch.reciprocal(mine["w13_weight_scale_2"]),
            torch.reciprocal(mine["w2_weight_scale_2"]),
        )
    )
    for n, t in want.items():
        torch.testing.assert_close(st["raw"][n], t)


def test_align_global_scales_rejects_other_scales(scales):
    st, mine = scales
    with pytest.raises(RuntimeError, match="match neither"):
        tpd.align_global_scales(
            _layer(st, 3 * mine["w13_weight_scale_2"], mine["w2_weight_scale_2"])
        )


@pytest.mark.parametrize("nhit", [0, 1, 4])
@pytest.mark.parametrize("act", ["silu", "swigluoai"])
def test_packed_kernel_matches_reference(nhit, act):
    """`tp_dense_moe_packed` (TPU interpret mode) against `reference` over
    the `pack` layout, for no, one and every hit expert, plain and bd2
    (block diagonal LHS)."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        moe_tp_dense_fp4 as kernel,
    )

    e, k, fs, n, mp = 4, 256, 256, 1024, 8  # two w2 chunks
    ks = jax.random.split(jax.random.PRNGKey(nhit), 6)
    x = jax.random.normal(ks[0], (mp, k)).astype(jnp.bfloat16)
    w1 = jax.random.normal(ks[1], (e, k, 2 * fs)).astype(jnp.float4_e2m1fn)
    s1 = jnp.exp2(jax.random.randint(ks[2], (e, k // 128, 2 * fs), -6, -3))
    w2 = jax.random.normal(ks[3], (e, fs, n)).astype(jnp.float4_e2m1fn)
    s2 = jnp.exp2(jax.random.randint(ks[4], (e, fs // 128, n), -6, -3))
    s1, s2 = s1.astype(jnp.float32), s2.astype(jnp.float32)
    gw = jnp.broadcast_to(jax.random.uniform(ks[5], (e, mp, 1)), (e, mp, 128))
    gw = gw.astype(jnp.float32)
    hit = jnp.array([2, 0, 3, 1], jnp.int32)
    count = jnp.array([nhit], jnp.int32)
    packed_w, packed_s = kernel.pack(w1, s1, w2, s2)
    ref = kernel.reference(x, gw, w1, s1, w2, s2, hit, count, act=act)
    outs = [
        kernel.tp_dense_moe_packed(
            x,
            gw,
            packed_w,
            packed_s,
            hit,
            count,
            fs=fs,
            act=act,
            bd2=bd2,
            interpret=True,
        )
        for bd2 in (False, True)
    ]
    scale = max(float(jnp.max(jnp.abs(ref))), 1e-6)
    # The MXU gives bd2 the plain kernel's bits; the CPU dot of interpret
    # mode sums 256 rows in another order, so allow one bf16 step here.
    np.testing.assert_allclose(
        np.asarray(outs[1], np.float32),
        np.asarray(outs[0], np.float32),
        atol=2**-8 * scale,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.asarray(outs[0], np.float32), np.asarray(ref), atol=1e-2 * scale, rtol=0
    )
    if nhit == 0:
        assert not np.asarray(outs[0], np.float32).any()


@pytest.mark.parametrize("bd2", [False, True])
@pytest.mark.parametrize("mp", [8, 24])
def test_packed_kernel_compiles_for_tpu7x(mp, bd2):
    """Mosaic lowering of the packed kernel (DMA ring, block-diagonal LHS
    scratch under bd2) at the agentx-c4 shapes: hidden 6144, a TP8 slice of
    384 intermediate columns, up to 24 tokens (deviceless AOT compile)."""
    import functools

    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    from tests.models.minimax_m3.experimental.tpu7x_aot import compile_for_tpu7x
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        moe_tp_dense_fp4 as kernel,
    )

    e, k, fs, n = 8, 6144, 384, 6144
    rows = k + (n // (2 * fs)) * fs
    srows = k // 128 + (n // (2 * fs)) * (fs // 128)
    compiled = compile_for_tpu7x(
        functools.partial(kernel.tp_dense_moe_packed, fs=fs, bd2=bd2),
        ((mp, k), jnp.bfloat16),
        ((e, mp, 128), jnp.float32),
        ((e, rows, 2 * fs), jnp.float4_e2m1fn),
        ((e, srows, 2 * fs), jnp.float32),
        ((e,), jnp.int32),
        ((1,), jnp.int32),
    )
    assert compiled.out_info.shape == (mp, n)
