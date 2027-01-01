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
"""Prefill-sized 4-bit MSA writes quantized per run in the write kernel
(`msa_write.write_fp4_window_runs`), interpret mode: the same cache bytes as
the XLA quantization (`msa.write_fp4_xla`) for DCP-strided owner pages,
requests starting mid-page, one to four KV heads, a shared scale page and a
cap on the runs."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa, msa_fp4, msa_write


@pytest.fixture(autouse=True)
def _window_write(monkeypatch):
    """msa_fp4_window_write (r5 c40443ea6c, 15a333624b, ff42e905e4,
    16d41b62aa) on."""
    model_plan.pin_value("msa_fp4_window_write", "1", monkeypatch)

PAGE, D, DCP, RANK = 128, 128, 4, 1


def _case(rng, heads, q_lens, starts, pages_total=40):
    """Requests with `q_lens` new tokens at positions from `starts`; a
    token's logical block goes to DCP rank ``block % DCP``, and only this
    rank's blocks get a page (the others' tokens are dropped)."""
    pages, pos = [], []
    free = list(rng.permutation(np.arange(1, pages_total)))
    for q, s in zip(q_lens, starts):
        owned = {}
        for p in range(s, s + q):
            block = p // PAGE
            if block % DCP == RANK and block not in owned:
                owned[block] = free.pop()
            pages.append(owned.get(block, msa._DROPPED_PAGE))
            pos.append(p)
    kv = rng.integers(0, 256, (pages_total, PAGE // 8, 4, 2 * heads * D), np.uint8)
    idx = rng.integers(0, 256, (pages_total, PAGE // 8 + 1, 4, D), np.uint8)
    sc = rng.uniform(0.0, 1.0, (pages_total, msa_fp4.SCALE_ROWS, PAGE)).astype(
        np.float32
    )
    t = len(pos)
    k = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 4.0, (t, heads, 1))
    v = rng.standard_normal((t, heads, D))
    ik = rng.standard_normal((t, D))
    k[0, 0] = 0.0  # an all-zero vector: scale 0
    as_bf16 = lambda x: jnp.asarray(x, jnp.bfloat16)  # noqa: E731
    return (
        tuple(jnp.asarray(x) for x in (kv, idx, sc)),
        (as_bf16(k), as_bf16(v), as_bf16(ik)),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(pos, jnp.int32),
    )


def _assert_same(ref, got):
    for a, b in zip(ref, got):
        a, b = msa_fp4.pages_of(a), msa_fp4.pages_of(b)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


CASES = [
    (4, [1024], [0], 0),  # one chunk from a page boundary
    (4, [300, 500, 224], [5000, 77, 1300], 0),  # mid-page starts, 3 requests
    (2, [640, 128], [129, 0], 4),  # shared scale page rows
    (1, [544], [3], 2),
]


@pytest.mark.parametrize("heads,q_lens,starts,row0", CASES)
def test_window_write_bitwise(heads, q_lens, starts, row0):
    rng = np.random.default_rng(heads * 10 + len(q_lens))
    caches, (k, v, ik), pages, pos = _case(rng, heads, q_lens, starts)
    caches = (*caches[:2], msa_fp4.with_row0(caches[2], row0))
    seqs = len(q_lens) + 1
    assert msa_write.fp4_window_fits(
        caches[0], msa_fp4.pages_of(caches[2]), row0,
        k.transpose(1, 0, 2), v.transpose(1, 0, 2), ik, head_dim=D,
    )  # fmt: skip
    ref = msa.write_fp4_xla(*caches, k, v, ik, pages, pos, max_num_seqs=seqs,
                            interpret=True)  # fmt: skip
    got = msa.write_fp4(*caches, k, v, ik, pages, pos, max_num_seqs=seqs,
                        interpret=True)  # fmt: skip
    _assert_same(ref, got)
    assert msa_fp4.split_scales(got[2])[1] == row0
    assert not np.array_equal(np.asarray(ref[0]), np.asarray(caches[0]))


def test_window_write_head_major_direct():
    """`write_fp4_window_runs` called on head-major keys and owner pages
    straight: the same bytes, and a cap on the runs leaves later runs out."""
    heads = 4
    rng = np.random.default_rng(7)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [700, 324], [60, 2000])
    scale_pages, row0 = msa_fp4.split_scales(caches[2])
    i_nib, i_scale = msa_fp4.quantize(msa_fp4.rotate_keys(ik))
    for max_runs in (msa_write.max_write_runs(k.shape[0], 3, PAGE), 2):
        ref = msa_write.write_runs(
            [
                msa_write.Rows(caches[0], _nibbles(k, v), 4),
                msa_write.Rows(caches[1], i_nib, 4, i_scale),
                msa_write.SlotValues(scale_pages, _kv_scales(k, v), row0),
            ],
            pages, pos % PAGE, max_runs=max_runs, interpret=True,
        )  # fmt: skip
        got = msa_write.write_fp4_window_runs(
            caches[0], caches[1], scale_pages, row0, k.transpose(1, 0, 2),
            v.transpose(1, 0, 2), ik, pages, pos % PAGE, max_runs=max_runs,
            interpret=True,
        )  # fmt: skip
        _assert_same(ref, got)


def test_window_write_token_major():
    """Token-major keys (``token_major``, the step's own K / V) write the same
    bytes as their head-major transposes; a head mix-up is caught."""
    heads = 4
    rng = np.random.default_rng(11)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [700, 324], [60, 2000])
    scale_pages, row0 = msa_fp4.split_scales(caches[2])
    common = dict(
        max_runs=msa_write.max_write_runs(k.shape[0], 3, PAGE), interpret=True
    )
    ref = msa_write.write_fp4_window_runs(
        caches[0], caches[1], scale_pages, row0, k.transpose(1, 0, 2),
        v.transpose(1, 0, 2), ik, pages, pos % PAGE, **common,
    )  # fmt: skip
    assert msa_write.fp4_window_fits(
        caches[0], scale_pages, row0, k, v, ik, head_dim=D, token_major=True
    )
    got = msa_write.write_fp4_window_runs(
        caches[0], caches[1], scale_pages, row0, k, v, ik, pages, pos % PAGE,
        token_major=True, **common,
    )  # fmt: skip
    _assert_same(ref, got)
    bad = msa_write.write_fp4_window_runs(
        caches[0], caches[1], scale_pages, row0, k[:, ::-1], v, ik, pages,
        pos % PAGE, token_major=True, **common,
    )  # fmt: skip
    with pytest.raises(AssertionError):
        _assert_same(ref, bad)


def _nibbles(k, v):
    k_nib, _ = msa_fp4.quantize(msa_fp4.rotate_keys(k))
    v_nib, _ = msa_fp4.quantize(msa_fp4.rotate_keys(v))
    return jnp.concatenate([k_nib, v_nib], axis=-1).reshape(k.shape[0], -1)


def _kv_scales(k, v):
    _, k_scale = msa_fp4.quantize(msa_fp4.rotate_keys(k))
    _, v_scale = msa_fp4.quantize(msa_fp4.rotate_keys(v))
    return jnp.stack([k_scale, v_scale], axis=-1).reshape(k.shape[0], -1)


def test_window_write_fault_caught():
    """A one-token shift of the window source is caught by the comparison."""
    heads = 2
    rng = np.random.default_rng(3)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [600], [17])
    ref = msa.write_fp4_xla(*caches, k, v, ik, pages, pos, max_num_seqs=2,
                            interpret=True)  # fmt: skip
    got = msa.write_fp4(*caches, jnp.roll(k, 1, axis=0), v, ik, pages, pos,
                        max_num_seqs=2, interpret=True)  # fmt: skip
    with pytest.raises(AssertionError):
        _assert_same(ref, got)


def test_window_write_from_group_gather():
    """`write_fp4` with `kv_head_major`: K and V read at lanes 0 / 128 of one
    head-major [G, T, 3D] group gather, the same bytes as the XLA path."""
    heads = 4
    rng = np.random.default_rng(11)
    caches, (k, v, ik), pages, pos = _case(rng, heads, [700, 324], [60, 2000])
    iq = jnp.asarray(rng.standard_normal(k.shape), jnp.bfloat16)
    kvq = jnp.concatenate([k, v, iq], axis=-1).transpose(1, 0, 2)
    kw = dict(max_num_seqs=3, interpret=True)
    pages_of = msa_fp4.pages_of(caches[2])
    assert msa_write.fp4_window_fits(
        caches[0], pages_of, 0, kvq, kvq, ik, 0, D, head_dim=D
    )
    assert not msa_write.fp4_window_fits(
        caches[0], pages_of, 0, kvq, kvq, ik, 0, D, head_dim=2 * D
    )
    ref = msa.write_fp4_xla(*caches, k, v, ik, pages, pos, **kw)
    got = msa.write_fp4(*caches, k, v, ik, pages, pos, kv_head_major=kvq, **kw)
    _assert_same(ref, got)


def test_window_write_knob_off(monkeypatch):
    """Knob off: `write_fp4` never takes the window kernel (the same bytes
    via `write_fp4_xla`)."""
    model_plan.pin_value("msa_fp4_window_write", "0", monkeypatch)
    monkeypatch.setattr(
        msa_write,
        "write_fp4_window_runs",
        lambda *a, **kw: pytest.fail("window write with the knob off"),
    )
    rng = np.random.default_rng(3)
    caches, (k, v, ik), pages, pos = _case(rng, 4, [700, 324], [60, 2000])
    kw = dict(max_num_seqs=3, interpret=True)
    ref = msa.write_fp4_xla(*caches, k, v, ik, pages, pos, **kw)
    _assert_same(ref, msa.write_fp4(*caches, k, v, ik, pages, pos, **kw))
