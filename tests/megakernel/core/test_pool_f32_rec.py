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
"""Split pool I/O with an f32 recurrent state (`PoolLayout.rec_dtype == f32`).

vLLM's `mamba_ssm_cache_dtype="float32"` (the stock GDN kernel's default) keeps
the recurrent state in f32: one f32 per u32 row element, the key-major
`(vh, KD, VD)` state as `vh * KD` rows of 128 lanes from the slot's first page.
That is twice the bf16 bytes, so 8 value heads of `128 x 128` per rank (Qwen3.5
TP8) take 8 recurrent pages and the conv page follows them. Values here are
full f32 (not bf16-representable), so any bf16 round trip would show.
`test_f32_conv_stock_interop.py` checks the same bytes against the stock kernel.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.megakernel.core import test_pool_gather as tg
from tests.megakernel.core import test_pool_scatter as ts
from vllm_torchtpu.megakernel.core import pool
from vllm_torchtpu.megakernel.core.ops import F32


def _full_f32(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    x = jax.random.normal(key, shape, dtype=jnp.float32) * 0.1
    assert not np.array_equal(
        np.asarray(x), np.asarray(x.astype(jnp.bfloat16).astype(jnp.float32))
    )
    return x


def _f32_rec(lay: pool.PoolLayout, rec_pages: int = 4) -> pool.PoolLayout:
    """`lay` with an f32 recurrent state (and f32 conv, as the framework pools
    it) in `rec_pages` recurrent pages."""
    return replace(lay, rec_dtype=F32, rec_pages_per_slot=rec_pages, conv_dtype=F32)


def _wide(lay: pool.PoolLayout) -> pool.PoolLayout:
    """8 value heads per rank at R=1 (Qwen3.5 TP8's per-rank state): 1024 f32
    u32 rows, 8 recurrent pages."""
    out = _f32_rec(replace(lay, kh=2, vh=8), rec_pages=8)
    assert out.ssm_u32_rows(1) == out.rec_u32_rows == 1024
    return out


@pytest.fixture(autouse=True)
def _full_f32_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tg, "_bf16_f32", _full_f32)
    monkeypatch.setattr(ts, "_bf16_f32", _full_f32)


def test_f32_rec_pages_follow_the_framework_granule_layout():
    """`ssm_to_raw_pages` writes the f32 state as the pages' `(rows, 128)` u32
    view, one f32 per u32, row `h * KD + k`, lane `v`; zeros past the state."""
    lay = _f32_rec(tg._layout(1), rec_pages=8)  # 4 heads: half of 8 pages
    rec = _full_f32(jax.random.key(5), (4, 128, 128))
    raw = np.asarray(pool.ssm_to_raw_pages(rec, lay)).view(np.uint8)
    assert raw.shape == (8, *lay.kv_page_shape)
    u32 = raw.reshape(-1, 4, 128).transpose(0, 2, 1).copy().view(np.uint32)[..., 0]
    assert u32.shape == (lay.rec_u32_rows, 128)
    np.testing.assert_array_equal(
        u32[: 4 * 128].view(np.float32), np.asarray(rec).reshape(-1, 128)
    )
    assert not u32[4 * 128 :].any()


@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize(
    "name,ckpt_ndim", [("slots3", 3), ("slots3", 2), ("slots1", 3), ("slots1", 2)]
)
def test_f32_rec_gather_is_exact(name: str, ckpt_ndim: int, T: int):
    lay = _f32_rec(tg._layout(tg.SLOTS[name]))
    ex = tg._exec(R=2, B=2 * T, T=T)
    lay.validate(ex)
    st = tg._random_states(lay, ex, seed=41 + T)
    st["rec"] = _full_f32(jax.random.key(7 + T), st["rec"].shape)
    pt, ckpt, roff = tg._tables(lay, ex, ckpt_ndim)
    raw_pools = pool.states_to_pool(lay, ex, st, pt, ckpt, roff)
    raw_r0 = tuple(tg._unfold(r, ex.R)[0] for r in raw_pools)
    _, rec = pool.gather_gdn_states(lay, ex, raw_r0, ckpt, roff)
    assert rec.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(rec), np.asarray(st["rec"][0]))


@pytest.mark.parametrize("T", [1, 2])
@pytest.mark.parametrize(
    "name,ckpt_ndim", [("slots3", 3), ("slots3", 2), ("slots1", 3), ("slots1", 2)]
)
def test_f32_rec_scatter_is_exact(name: str, ckpt_ndim: int, T: int):
    ts._check_scatter(
        _f32_rec(ts._layout(ts.SLOTS[name])),
        ts._exec(R=2, B=2 * T, T=T),
        ckpt_ndim,
        71 + T,
    )


@pytest.mark.parametrize("T", [1, 4])
def test_f32_rec_eight_pages_round_trip(T: int):
    """The 8-page f32 slot (conv page 8 of 9): scatter then gather is exact,
    and a bf16 state handed to an f32 layout is widened, not reinterpreted."""
    lay = _wide(ts._layout(1, num_pools=1))
    assert lay.pages_per_slot == 9 and lay.conv_page == 8
    ex = ts._exec(R=1, B=2 * T, T=T)
    lay.validate(ex)
    ts._check_scatter(lay, ex, 3, seed=131 + T)
    st = tg._random_states(lay, ex, seed=141 + T)
    pt, ckpt, roff = tg._tables(lay, ex, 3)
    raw_pools = pool.states_to_pool(lay, ex, st, pt, ckpt, roff)
    conv, rec = pool.gather_gdn_states(lay, ex, tuple(raw_pools), ckpt, roff)
    np.testing.assert_array_equal(np.asarray(rec), np.asarray(st["rec"][0]))
    if T > 1:
        np.testing.assert_array_equal(
            np.asarray(conv)[:, :, :3], np.asarray(st["conv"][0])
        )


def test_f32_rec_scatter_widens_a_bf16_state():
    """A bf16 state handed to an f32-state layout's scatter is widened to f32
    (exactly), not reinterpreted as f32 bytes."""
    lay = _wide(ts._layout(1, num_pools=1))
    ex = ts._exec(R=1, B=2, T=1)
    st = tg._random_states(lay, ex, seed=161)
    pt, ckpt, roff = tg._tables(lay, ex, 3)
    raw_pools = pool.states_to_pool(lay, ex, st, pt, ckpt, roff)
    vh, qkv = lay.vh_per_rank(1), lay.qkv_per_rank(1)
    k = jax.random.split(jax.random.key(171), 2)
    rec_bf16 = (jax.random.normal(k[0], (1, ex.B * vh, lay.KD, lay.VD)) * 0.1).astype(
        jnp.bfloat16
    )
    conv_in = _full_f32(k[1], (1, 8 * ((3 * ex.B + 7) // 8), qkv))
    kv = jnp.zeros((1, ex.MR, lay.hd), jnp.float8_e4m3fn)
    pos = jnp.arange(ex.B, dtype=jnp.int32) + 10
    (out,) = pool.scatter_pool_states(
        lay, ex, tuple(raw_pools), pos, pt, kv, kv, conv_in, rec_bf16, ckpt
    )
    _, rec = pool.gather_gdn_states(lay, ex, (out,), ckpt, roff)
    np.testing.assert_array_equal(
        np.asarray(rec), np.asarray(rec_bf16.astype(jnp.float32))
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("T", [1, 2])
def test_f32_rec_gather_and_scatter_on_tpu(T: int):
    """On TPU (`interpret=False`), gather and scatter an 8-page f32 recurrent
    state and compare bit-for-bit against the CPU interpret-mode reference."""
    try:
        tpu_devs = jax.devices("tpu")
    except RuntimeError:
        tpu_devs = []
    if not tpu_devs:
        pytest.skip("Requires TPU device")
    cpu_dev = jax.devices("cpu")[0]
    tpu_dev = tpu_devs[0]
    lay = _wide(ts._layout(1, num_pools=1))
    ex_ref = ts._exec(R=1, B=2 * T, T=T)
    ex_tpu = replace(ex_ref, interpret=False)
    with jax.default_device(cpu_dev):
        st = tg._random_states(lay, ex_ref, seed=401 + T)
        pt_cpu, ckpt_cpu, roff_cpu = tg._tables(lay, ex_ref, 3)
        raw_pools_cpu = tuple(
            pool.states_to_pool(lay, ex_ref, st, pt_cpu, ckpt_cpu, roff_cpu)
        )
        conv_ref, rec_ref = pool.gather_gdn_states(
            lay, ex_ref, raw_pools_cpu, ckpt_cpu, roff_cpu, interpret=True
        )
        k = jax.random.split(jax.random.key(421 + T), 4)
        pos_cpu = jnp.arange(ex_ref.B, dtype=jnp.int32)
        knew_cpu = (jax.random.normal(k[0], (1, ex_ref.MR, lay.hd)) * 0.2).astype(
            jnp.float8_e4m3fn
        )
        vnew_cpu = (jax.random.normal(k[1], (1, ex_ref.MR, lay.hd)) * 0.2).astype(
            jnp.float8_e4m3fn
        )
        qkv = lay.qkv_per_rank(1)
        vh = lay.vh_per_rank(1)
        conv_shape = (
            (1, 8 * ((3 * ex_ref.B + 7) // 8), qkv)
            if T == 1
            else (1, ex_ref.NS, 8, qkv)
        )
        conv_in_cpu = _full_f32(k[2], conv_shape)
        rec_in_cpu = _full_f32(k[3], (1, ex_ref.B * vh, lay.KD, lay.VD))
        out_ref = pool.scatter_pool_states(
            lay,
            ex_ref,
            raw_pools_cpu,
            pos_cpu,
            pt_cpu,
            knew_cpu,
            vnew_cpu,
            conv_in_cpu,
            rec_in_cpu,
            ckpt_cpu,
            interpret=True,
        )

    with jax.default_device(tpu_dev):
        args = jax.device_put(
            (
                raw_pools_cpu,
                pt_cpu,
                ckpt_cpu,
                roff_cpu,
                pos_cpu,
                knew_cpu,
                vnew_cpu,
                conv_in_cpu,
                rec_in_cpu,
            ),
            tpu_dev,
        )
        raw_pools, pt, ckpt, roff, pos, knew, vnew, conv_in, rec_in = args
        conv_tpu, rec_tpu = jax.jit(
            lambda r, c, ro: pool.gather_gdn_states(
                lay, ex_tpu, r, c, ro, interpret=False
            )
        )(raw_pools, ckpt, roff)
        np.testing.assert_array_equal(np.asarray(conv_tpu), np.asarray(conv_ref))
        np.testing.assert_array_equal(np.asarray(rec_tpu), np.asarray(rec_ref))
        out_tpu = jax.jit(
            lambda r, p, pt_i, kn, vn, cv, rc, ck: pool.scatter_pool_states(
                lay, ex_tpu, r, p, pt_i, kn, vn, cv, rc, ck, interpret=False
            )
        )(raw_pools, pos, pt, knew, vnew, conv_in, rec_in, ckpt)
        np.testing.assert_array_equal(
            np.asarray(out_tpu[0]).view(np.uint8),
            np.asarray(out_ref[0]).view(np.uint8),
        )
