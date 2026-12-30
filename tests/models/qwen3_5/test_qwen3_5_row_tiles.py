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
"""The row tiles of the Qwen3.5 kernels that tile their token rows in VMEM
(``kernels/row_tiles.py``)."""

import functools
import pathlib
import re

import jax
import jax.extend
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.qwen3_5 import hooks
from vllm_torchtpu.models.qwen3_5.kernels import row_tiles
from vllm_torchtpu.models.qwen3_5.kernels.gated_norm_quant import kernel as gnq
from vllm_torchtpu.models.qwen3_5.kernels.qk_norm_rope_gate import kernel as qk

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "rows, cap, tile, padded",
    [
        (1, 1024, 1, 1),
        (4, 128, 4, 4),
        (8, 16, 8, 8),
        (13, 1024, 16, 16),
        (64, 32, 32, 64),
        (48, 32, 24, 48),
        (8192, 128, 128, 8192),
        # No multiple of 8 up to the cap divides these: padded, then tiled.
        (36, 32, 8, 40),
        (1001, 512, 504, 1008),
        (16385, 1024, 24, 16392),
    ],
)
def test_row_tile(rows, cap, tile, padded):
    assert row_tiles.row_tile(rows, cap) == (tile, padded)


@pytest.mark.parametrize("cap", [8, 16, 128, 200, 256, 512, 1024])
def test_no_block_holds_more_than_the_cap(cap):
    """At every row count up to 3000, the block is at most the cap (or the
    whole of at most 8 rows), divides the padded rows, and pads fewer than 8
    rows."""
    for rows in range(1, 3001):
        tile, padded = row_tiles.row_tile(rows, cap)
        assert tile <= max(cap, 8), (rows, tile)
        assert padded % tile == 0 and 0 <= padded - rows < 8, (rows, tile, padded)
        assert tile == padded or tile % 8 == 0, (rows, tile)


def _served_row_counts():
    """The token buckets the validation entries compile (``compile_sizes``)."""
    counts = set()
    for path in (pathlib.Path(hooks.__file__).parent / "validation").glob("*.yaml"):
        for sizes in re.findall(r'compile_sizes\\":\[([0-9, ]+)\]', path.read_text()):
            counts |= {int(n) for n in sizes.split(",")}
    return sorted(counts)


def test_the_served_row_counts_keep_their_tiles():
    """Every bucket the entries compile is a multiple of 8 or at most 8 rows,
    so it is never padded and keeps the largest multiple of 8 up to the cap
    that divides it: the tile the kernels took before this helper. The caps
    are the q/k kernel's at the 397B heads of TP1, TP2 and TP8."""
    counts = _served_row_counts()
    assert 8192 in counts and 4 in counts
    caps = [qk.row_cap(h, kv, 256, 64, 2) for h, kv in ((32, 2), (16, 1), (4, 1))]
    assert caps == [128, 256, 1024]
    for cap in caps:
        for rows in counts:
            tile, padded = row_tiles.row_tile(rows, cap)
            assert padded == rows, (rows, cap)
            divisors = [t for t in range(8, min(cap, rows) + 1, 8) if rows % t == 0]
            assert tile == (max(divisors) if divisors else rows), (rows, cap)


def test_pad_and_trim_rows_round_trip():
    a = jnp.arange(10 * 3, dtype=jnp.float32).reshape(10, 3)
    b = jnp.ones((10,), jnp.bfloat16)
    pa, pb = row_tiles.pad_rows(16, a, b)
    assert pa.shape == (16, 3) and pb.shape == (16,)
    assert not np.asarray(pa[10:]).any() and not np.asarray(pb[10:], np.float32).any()
    ta, tb = row_tiles.trim_rows(10, pa, pb)
    np.testing.assert_array_equal(np.asarray(ta), np.asarray(a))
    assert tb.shape == (10,)
    # Nothing to pad or trim: the arrays come back as they are.
    assert row_tiles.pad_rows(10, a)[0] is a
    assert row_tiles.trim_rows(10, a)[0] is a


def _pallas_calls(jaxpr):
    """Every pallas_call in ``jaxpr``, inside nested jit calls too."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for value in eqn.params.values():
            if isinstance(value, jax.extend.core.ClosedJaxpr):
                yield from _pallas_calls(value.jaxpr)
            elif isinstance(value, jax.extend.core.Jaxpr):
                yield from _pallas_calls(value)


def _grid_and_rows(fn, *args):
    """The grid of the one pallas_call ``fn`` traces, and the leading (row)
    dimension of each of its operands that has rows (the norm weights, one
    row or 1D, are left out)."""
    (eqn,) = _pallas_calls(jax.make_jaxpr(fn)(*args).jaxpr)
    rows = {
        v.aval.shape[0] for v in eqn.invars if v.aval.ndim >= 2 and v.aval.shape[0] > 1
    }
    return tuple(eqn.params["grid_mapping"].grid), rows


def test_qk_kernel_pads_a_row_count_without_a_multiple_of_8_divisor():
    """37 rows at a 16-row cap: padded to 40 and run as five 8-row blocks
    (before, the kernel ran all 37 rows as one block, above the cap), with
    the outputs equal to the reference's. The kernel's inputs are the padded
    rows, not a partial last block."""
    rng = np.random.default_rng(0)
    heads, kv_heads, dim, rot, rows = 2, 1, 128, 64, 37
    q_gate = jnp.asarray(rng.standard_normal((rows, heads * 2 * dim)), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((rows, kv_heads * dim)), jnp.bfloat16)
    w = jnp.asarray(1.0 + 0.1 * rng.standard_normal(dim), jnp.float32)
    angle = rng.random((rows, rot // 2))
    cos_sin = jnp.asarray(
        np.concatenate([np.cos(angle), np.sin(angle)], 1), jnp.bfloat16
    )
    kw = dict(heads=heads, kv_heads=kv_heads, dim=dim, rot=rot, eps=1e-6)
    with jax.default_device(jax.devices("cpu")[0]):
        # The kernel gets the 40 padded rows of every input, in five blocks.
        assert _grid_and_rows(
            lambda *a: qk.qk_norm_rope_gate(*a, **kw, tile=16, interpret=True),
            q_gate,
            k,
            w,
            w,
            cos_sin,
        ) == ((5,), {40})
        got = qk.qk_norm_rope_gate(
            q_gate, k, w, w, cos_sin, **kw, tile=16, interpret=True
        )
        want = qk.reference(q_gate, k, w, w, cos_sin, **kw)
    for a, b in zip(got, want):
        assert a.shape == b.shape == (rows, a.shape[1])
        np.testing.assert_array_equal(
            np.asarray(a, np.float32), np.asarray(b, np.float32)
        )


def test_the_step_budget_binds_when_the_kv_heads_and_rope_are_wide():
    """8 q and 8 kv heads of 256 with a full 256-column rope in bf16: the q
    block alone allows 512 rows, but a row of the step's double-buffered blocks
    takes 51,200 bytes, so the 24 MiB budget allows 491. No served geometry
    reaches this term; it bounds the others."""
    heads, kv_heads, dim, rot, itemsize = 8, 8, 256, 256, 2
    row_bytes = 2 * (itemsize * (4 * heads + 2 * kv_heads) * dim + 4 * rot)
    assert qk.MAX_Q_BLOCK_BYTES // (heads * dim * itemsize) == 512
    assert row_bytes == 51200
    assert qk.row_cap(heads, kv_heads, dim, rot, itemsize) == 491
    assert 491 * row_bytes <= qk.TILE_VMEM_BUDGET_BYTES < 492 * row_bytes


def test_an_f32_step_keeps_its_blocks_within_the_vmem_budget():
    """f32 activations at the 397B TP8 heads: the q/k kernel's row cap counts
    the itemsize, the kv heads and the rope rows, so a 4096-row step runs as
    eight 512-row blocks whose double-buffered blocks take 18.25 MiB, within
    the 24 MiB budget (an element cap gave it 1024 rows, 36.5 MiB). bf16 at
    the same heads keeps its 1024-row cap."""
    heads, kv_heads, dim, rot, tokens = 4, 1, 256, 64, 4096
    cap = qk.row_cap(heads, kv_heads, dim, rot, 4)
    row_bytes = 2 * (4 * (4 * heads + 2 * kv_heads) * dim + 4 * rot)
    assert cap == 512
    assert cap * row_bytes <= qk.TILE_VMEM_BUDGET_BYTES < 1024 * row_bytes
    assert qk.row_cap(heads, kv_heads, dim, rot, 2) == 1024
    shapes = (
        jax.ShapeDtypeStruct((tokens, heads * 2 * dim), jnp.float32),
        jax.ShapeDtypeStruct((tokens, kv_heads * dim), jnp.float32),
        jax.ShapeDtypeStruct((dim,), jnp.float32),
        jax.ShapeDtypeStruct((dim,), jnp.float32),
        jax.ShapeDtypeStruct((tokens, rot), jnp.float32),
    )
    kw = dict(heads=heads, kv_heads=kv_heads, dim=dim, rot=rot, eps=1e-6)
    with jax.default_device(jax.devices("cpu")[0]):
        assert _grid_and_rows(
            lambda *a: qk.qk_norm_rope_gate(*a, **kw, interpret=True), *shapes
        ) == ((8,), {4096})


def test_the_gated_norm_kernels_served_row_counts_keep_their_blocks():
    """The gated norm + FP8 kernel's blocks and VREG steps at the 397B GDN
    widths per device (64, 32 and 8 value heads of 128: TP1, TP2, TP8) for
    every bucket the entries compile: never padded, and each the largest
    multiple of 8 up to its cap that divides the rows, as before this
    helper."""

    def largest(rows, cap):
        divisors = [t for t in range(8, min(cap, rows) + 1, 8) if rows % t == 0]
        return max(divisors) if divisors else rows

    for cols in (8192, 4096, 1024):
        for rows in _served_row_counts():
            cap = gnq.default_tile_cap(rows, cols)
            block, padded = row_tiles.row_tile(rows, cap)
            assert padded == rows and block == largest(rows, cap), (cols, rows)
            step, step_padded = row_tiles.row_tile(block, gnq.default_vreg_step(cols))
            assert step_padded == block
            assert step == largest(block, gnq.default_vreg_step(cols)), (cols, rows)


@pytest.mark.parametrize(
    "z_2d, rows, cap, grid, padded, body",
    [
        (False, 37, 16, 5, 40, "_kernel"),
        # 8-row blocks are neither a multiple of 32 rows nor the whole step,
        # so the 2D gate is reshaped and runs the 3D kernel.
        (True, 37, 16, 5, 40, "_kernel"),
        (True, 60, 32, 2, 64, "_kernel_2dz"),
    ],
    ids=["3d_z", "2d_z_reshaped", "2d_z"],
)
def test_gated_norm_kernel_pads_a_row_count_without_a_multiple_of_8_divisor(
    monkeypatch, z_2d, rows, cap, grid, padded, body
):
    """A row count with no multiple-of-8 divisor is padded and run in blocks
    of at most the cap (before, all its rows were one block, above the cap),
    with the outputs equal to the reference's. The kernel's inputs are the
    padded rows, not a partial last block. 37 rows at a 16-row cap run as five
    8-row blocks over 40 rows in the 3D kernel; 60 rows at a 32-row cap with a
    2D gate run as two 32-row blocks over 64 rows in the 2D-gate kernel."""
    traced = []
    for name in ("_kernel", "_kernel_2dz"):
        kernel_body = getattr(gnq, name)

        def spy(*args, _name=name, _body=kernel_body, **kwargs):
            traced.append(_name)
            return _body(*args, **kwargs)

        monkeypatch.setattr(gnq, name, functools.wraps(kernel_body)(spy))
    rng = np.random.default_rng(1)
    heads, dim = 2, 128
    o = jnp.asarray(3 * rng.standard_normal((rows, heads, dim)), jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((rows, heads, dim)), jnp.bfloat16)
    w = jnp.asarray(1.0 + 0.1 * rng.standard_normal(dim), jnp.bfloat16)
    z_in = z.reshape(rows, -1) if z_2d else z
    with jax.default_device(jax.devices("cpu")[0]):
        # The kernel gets the padded rows of o and z, in blocks of the cap or less.
        assert _grid_and_rows(
            lambda o, z, w: gnq.gated_norm_quant(
                o, z, w, 1e-6, tile=cap, interpret=True
            ),
            o,
            z_in,
            w,
        ) == ((grid,), {padded})
        q, s = gnq.gated_norm_quant(o, z_in, w, 1e-6, tile=cap, interpret=True)
        q_ref, s_ref = gnq.reference(o, z_in, w, 1e-6)
    assert set(traced) == {body}
    assert q.shape == z_in.shape and s.shape == (rows, 1)
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_ref))
    np.testing.assert_array_equal(
        np.asarray(q, np.float32), np.asarray(q_ref, np.float32)
    )
