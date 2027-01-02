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
"""The ragged all-to-all row copy kernels against the XLA ops they replace."""

import itertools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.qwen3_5.experimental.kernels import row_copy
from vllm_torchtpu.models.qwen3_5.experimental.kernels.row_copy import (
    copy_send_rows,
    gather_rows,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    ragged_a2a_core as ragged_a2a_moe,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import _scatter_send

# bf16 bit patterns the one-hot permute changes or must keep: +-0,
# subnormals, +-Inf, NaNs, the smallest and largest normals.
_SPECIALS = np.array(
    [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F80, 0xFF80, 0x7FC0,
     0xFFC1, 0x7F7F, 0xFF7F, 0x0080, 0x8080],
    np.uint16,
)  # fmt: skip


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


def _onehot_permute(x, index):
    """Rows ``index`` of ``x`` (out of range: a zero row) by a one-hot
    matmul, non-finite values zeroed first: the permute the row gather
    replaces."""
    x = jnp.where(jnp.isfinite(x), x, 0)
    return jax.nn.one_hot(index, x.shape[0], dtype=x.dtype) @ x


def _rows(rng, num_rows, hidden):
    """bf16 rows [num_rows, hidden] with special values in about 1% of the
    elements."""
    x = np.array(
        jnp.asarray(rng.standard_normal((num_rows, hidden)), jnp.bfloat16)
    ).view(np.uint16)
    hit = rng.random(x.shape) < 0.01
    x[hit] = rng.choice(_SPECIALS, size=int(hit.sum()))
    return jnp.asarray(x.view(jnp.bfloat16))


def _group_sizes(rng, count, groups=16):
    """``groups`` sizes that sum to ``count``, like a route plan's."""
    cuts = np.sort(rng.integers(0, count + 1, size=groups - 1))
    return np.diff(np.concatenate([[0], cuts, [count]])).astype(np.int32)


def _check_gather_rows(num_src, num_routes, count, hidden):
    """Every row the expert kernel reads (the computed routes, padded to whole
    16-row blocks with zeros) is bitwise the one-hot permute's row."""
    count = num_routes if count < 0 else count
    rng = np.random.default_rng(num_routes * 10 + count + num_src)
    rows2d = _rows(rng, num_src, hidden)
    index = rng.integers(0, num_src, size=num_routes).astype(np.int32)
    # Routes past the computed ones read no row (the plan's out-of-range index).
    index[count:] = num_src
    sizes = _group_sizes(rng, count)
    # The rows the routes read lie below the filled bound, as in the exchange.
    filled = int(index[:count].max()) + 1 if count else 0
    got = gather_rows(
        rows2d.reshape(num_src, 16, hidden // 16),
        jnp.asarray(index),
        jnp.asarray(sizes),
        jnp.asarray([filled], jnp.int32),
    )
    want = jax.jit(_onehot_permute)(rows2d, jnp.asarray(index))
    written = min(num_routes, -(-count // 16) * 16)
    got = np.asarray(got).view(np.uint16)[:written]
    want = np.asarray(want).view(np.uint16)[:written]
    np.testing.assert_array_equal(got, want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_routes", [512, 640, 1024, 1840])
@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 260, -1])
@pytest.mark.parametrize("hidden", [8192, 2048])
def test_gather_rows_matches_the_onehot_permute(num_routes, count, hidden):
    _require_tpu()
    # Receive rows of a full-size exchange (184 rows for 1840 routes) and of a
    # capacity exchange (480 rows).
    num_src = 184 if num_routes == 1840 else 480
    _check_gather_rows(num_src, num_routes, count, hidden)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_src", [8, 48])
@pytest.mark.parametrize("num_routes", [16, 128])
@pytest.mark.parametrize("count", [0, 1, -1])
@pytest.mark.parametrize("hidden", [8192, 2048])
def test_gather_rows_matches_the_onehot_permute_at_small_sizes(
    num_src, num_routes, count, hidden
):
    """Fewer source rows than one copy chunk, and fewer routes than one
    output tile at 16 routes: a decode step of a few tokens."""
    _require_tpu()
    _check_gather_rows(num_src, num_routes, count, hidden)


def _send_layout(routed, num_members, rows):
    """The capacity exchange's send layout from each route's member [S, K]
    (``num_members``: none): send rows [S, D] (``rows``: not sent) in
    destination order, each destination in token order, the token of each
    send row (the XLA path's index) and the rows the exchange sends."""
    need = (routed[:, :, None] == np.arange(num_members)).any(axis=1)
    sizes = need.sum(axis=0)
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out_row = np.where(need, start + np.cumsum(need, axis=0) - 1, rows)
    index = np.zeros(rows, np.int32)
    for t, d in zip(*np.nonzero(need & (out_row < rows))):
        index[out_row[t, d]] = t
    return out_row.astype(np.int32), index, min(int(sizes.sum()), rows)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_members", [2, 8, 16, 32])
@pytest.mark.parametrize("num_tokens", [4, 8, 12, 13, 26, 92, 104, 112, 128])
@pytest.mark.parametrize("routing", ["random", "one_member", "none", "overflow"])
def test_copy_send_rows_writes_the_send_rows(num_members, num_tokens, routing):
    """The send buffer rows the exchange sends are exact copies of their
    token rows, each one [16, H / 16] block of whole tiles."""
    _require_tpu()
    topk = 10
    rng = np.random.default_rng(num_members * 1000 + num_tokens)
    routed = rng.integers(0, num_members + 1, size=(num_tokens, topk))
    if routing == "one_member":
        routed[:] = num_members
        routed[:, 3] = num_members // 2
        routed[::2, 7] = num_members // 2
    elif routing == "none":
        routed[:] = num_members
    need = (routed[:, :, None] == np.arange(num_members)).any(axis=1)
    rows = max(16, -(-int(need.sum()) // 32) * 32)
    if routing == "overflow":
        # Buffers smaller than the step: rows past the buffer are dropped.
        rows = max(16, rows // 2 // 16 * 16)
    _, index, total = _send_layout(routed, num_members, rows)
    x = _rows(rng, num_tokens, 8192)
    got = copy_send_rows(x, jnp.asarray(index), jnp.asarray([total], jnp.int32), rows)
    assert got.shape == (rows, 16, 8192 // 16)
    want = np.asarray(x).view(np.uint16)[index].reshape(got.shape)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16)[:total], want[:total])


def _eqns(jaxpr, conditional=False):
    """Every equation of a jaxpr with whether it is inside a conditional,
    nested jaxprs included."""
    for eqn in jaxpr.eqns:
        yield eqn, conditional
        inside = conditional or eqn.primitive.name == "cond"
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else (value,):
                # A closed jaxpr carries its jaxpr; a jaxpr carries equations.
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    yield from _eqns(sub, inside)


@pytest.mark.parametrize("num_tokens", [4, 8, 13, 26, 104, 112])
def test_copy_send_rows_reads_only_rows_of_the_array(monkeypatch, num_tokens):
    """The row scatter's kernel reads whole 16-row blocks of the token rows
    only at the steps that have one, and from a partial last block only the
    rows the array has."""
    monkeypatch.setattr(
        row_copy.pltpu,
        "get_tpu_info",
        lambda: types.SimpleNamespace(vmem_capacity_bytes=64 << 20),
    )
    jaxpr = jax.make_jaxpr(
        lambda x, index, count: row_copy.copy_send_rows(x, index, count, 32)
    )(
        jax.ShapeDtypeStruct((num_tokens, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((32,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
    )
    (call,) = [e for e, _ in _eqns(jaxpr.jaxpr) if e.primitive.name == "pallas_call"]
    # (rows, inside a conditional) of every read of token rows in the kernel.
    reads = [
        (eqn.outvars[0].aval.shape[0], conditional)
        for eqn, conditional in _eqns(call.params["jaxpr"])
        if eqn.primitive.name == "get" and eqn.outvars[0].aval.shape[1:] == (8192,)
    ]
    whole, rest = divmod(num_tokens, 16)
    want = [(16, bool(rest))] * bool(whole) + [(rest, True)] * bool(rest)
    assert sorted(reads) == sorted(want)


def _canonical_rows(rows):
    """The bits of bf16 rows [N, H] as the one-hot permute writes them: +0
    for zeros, subnormals, infinities and NaNs, every other value
    unchanged."""
    bits = np.asarray(rows).view(np.uint16)
    exponent = (bits >> 7) & 0xFF
    return np.where((exponent > 0) & (exponent < 0xFF), bits, np.uint16(0))


# Vector clock entries in the race checked interpret mode: more than the DMAs
# of one kernel call here.
_CLOCKS = 64


def _race_checked_interpret_mode(monkeypatch):
    """TPU interpret mode on the host with a tpu7x core's VMEM, recording DMA
    races (``ipc.races``). Each DMA counts in a vector clock entry of its own,
    so two DMAs that no wait orders never look ordered (by default interpret
    mode draws each DMA's entry at random from one per core)."""
    monkeypatch.setattr(
        row_copy.pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    dmas = itertools.count()
    monkeypatch.setattr(
        ipc.memory.SharedMemory,
        "get_random_virtual_device_id",
        lambda self: self.num_cores + next(dmas) % (_CLOCKS - self.num_cores),
    )
    return pltpu.force_tpu_interpret_mode(
        pltpu.InterpretParams(
            detect_races=True, on_race="warn", vector_clock_size=_CLOCKS
        )
    )


def _race_free():
    """Whether the last kernel ran in the race checked interpret mode and no
    two of its accesses raced."""
    return ipc.races is not None and not ipc.races.races_found


# Source rows past the last whole 64-row copy chunk, filled to the buffer's
# end (184: 2 chunks and 56 rows) or into the cut chunk (480: 7 chunks and 32
# rows), and fewer than one chunk.
@pytest.mark.parametrize("num_src,filled", [(184, 184), (480, 449), (48, 48)])
def test_gather_rows_copies_no_row_twice(monkeypatch, num_src, filled):
    """Interpret mode with the race detector: the source row copies write
    each VMEM row once (the last one cut at the buffer's end), so no two
    copies race, and every gathered row is the one-hot permute's, over 4
    output tiles."""
    hidden, num_routes, count = 2048, 256, 200
    rng = np.random.default_rng(num_src)
    rows2d = _rows(rng, num_src, hidden)
    index = rng.integers(0, filled, size=num_routes).astype(np.int32)
    index[0] = filled - 1
    index[count:] = num_src
    sizes = _group_sizes(rng, count)
    with _race_checked_interpret_mode(monkeypatch):
        got = gather_rows(
            rows2d.reshape(num_src, 16, hidden // 16),
            jnp.asarray(index),
            jnp.asarray(sizes),
            jnp.asarray([filled], jnp.int32),
        )
        got = np.asarray(jax.block_until_ready(got)).view(np.uint16)
    assert _race_free()
    written = -(-count // 16) * 16
    want = np.zeros((written, hidden), np.uint16)
    want[:count] = _canonical_rows(rows2d)[index[:count]]
    np.testing.assert_array_equal(got[:written], want)


# Send rows past the last whole 64-row output chunk, filled to the buffer's
# end (480: 7 chunks and 32 rows) or into the cut chunk (184: 2 chunks and 56
# rows).
@pytest.mark.parametrize("rows,count", [(480, 480), (184, 150)])
def test_copy_send_rows_sends_no_row_twice(monkeypatch, rows, count):
    """Interpret mode with the race detector: the output copies write each
    send row once (the last one cut at the buffer's end), so no two copies
    race, and every sent row is its token's row; 3 grid steps, the last one
    a partial block of tokens."""
    num_tokens, hidden = 40, 2048
    rng = np.random.default_rng(rows)
    x = _rows(rng, num_tokens, hidden)
    index = rng.integers(0, num_tokens, size=rows).astype(np.int32)
    with _race_checked_interpret_mode(monkeypatch):
        got = copy_send_rows(
            x, jnp.asarray(index), jnp.asarray([count], jnp.int32), rows
        )
        got = np.asarray(jax.block_until_ready(got)).view(np.uint16)
    assert _race_free()
    want = np.asarray(x).view(np.uint16)[index[:count]]
    np.testing.assert_array_equal(got[:count], want.reshape(got[:count].shape))


def _need(rng, num_tokens, num_members, routing):
    """Whether token t goes to member d [S, D]: ``random`` (each member
    about half the tokens), ``skewed`` (most tokens to member 0, a few to
    the others), ``dense`` (every token to most members), ``unrouted`` (the
    last fifth of the tokens to none) or ``none``."""
    if routing == "none":
        return np.zeros((num_tokens, num_members), bool)
    p = {"random": 0.5, "skewed": 0.05, "dense": 0.9, "unrouted": 0.5}[routing]
    need = rng.random((num_tokens, num_members)) < p
    if routing == "skewed":
        need[:, 0] = rng.random(num_tokens) < 0.95
    if routing == "unrouted":
        need[num_tokens - max(1, num_tokens // 5) :] = False
    return need


def _send_rows(need, rows, layout):
    """The send row of each (token, member) pair [S, D] (``rows``: not
    sent): the capacity exchange's gapless destination groups (positions
    past the buffer are dropped), or the full-size exchange's region of S
    rows per member."""
    num_tokens, num_members = need.shape
    rank = np.cumsum(need, axis=0) - 1
    if layout == "regions":
        start = np.arange(num_members) * num_tokens
    else:
        sizes = need.sum(axis=0)
        start = np.cumsum(sizes) - sizes
    return np.where(need, start + rank, rows).astype(np.int32)


@pytest.mark.parametrize("num_members", [2, 8, 16, 32])
@pytest.mark.parametrize("layout", ["capacity", "regions"])
def test_send_index_rows_minor_matches_the_default(monkeypatch, num_members, layout):
    """The index and count `_scatter_send` hands `copy_send_rows` with
    ``rows_minor`` equal the default's on every row: capacity buffers from one
    row to the whole step (smaller than the step: positions past the buffer
    dropped) and the full-size exchange's regions, with empty, partial and
    full destination groups."""
    monkeypatch.setattr(
        ragged_a2a_moe, "copy_send_rows", lambda x, index, count, rows: (index, count)
    )
    send = jax.jit(
        lambda x, out_row, rows, rows_minor: _scatter_send(
            x, out_row, rows=rows, rows_minor=rows_minor
        ),
        static_argnames=("rows", "rows_minor"),
    )
    rng = np.random.default_rng(num_members)
    for num_tokens in (4, 13, 104, 128):
        x = jnp.zeros((num_tokens, 128), jnp.bfloat16)
        slots = num_members * num_tokens
        if layout == "regions":
            row_counts = [slots]
        else:
            row_counts = sorted({1, 2, 15, 16, 17, slots // 3, slots // 2, slots})
        for rows in row_counts:
            for routing in ("random", "skewed", "dense", "unrouted", "none"):
                out_row = jnp.asarray(
                    _send_rows(
                        _need(rng, num_tokens, num_members, routing), rows, layout
                    )
                )
                want = send(x, out_row, rows=rows, rows_minor=False)
                got = send(x, out_row, rows=rows, rows_minor=True)
                np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(want[0]))
                np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))
                # Both are the token of each send row, and the rows sent.
                sent = np.asarray(out_row)
                ref = np.zeros(rows, np.int32)
                for t, d in zip(*np.nonzero(sent < rows)):
                    ref[sent[t, d]] = t
                np.testing.assert_array_equal(np.asarray(want[0]), ref)
                count = sent[sent < rows].max() + 1 if (sent < rows).any() else 0
                assert int(np.asarray(want[1])[0]) == count


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_members,num_tokens,rows",
    [
        # Capacity buffers and full-size regions (rows = members x tokens);
        # at 128 tokens the default sum compiles with the send rows major.
        (8, 104, 480),
        (8, 104, 832),
        (8, 128, 912),
        (16, 112, 544),
        (16, 112, 1056),
        (16, 128, 1216),
        (16, 128, 2048),
    ],
)
def test_send_index_rows_minor_matches_the_default_on_tpu(
    monkeypatch, num_members, num_tokens, rows
):
    """Compiled for TPU at the exchange's 8- and 16-member sizes, the send
    index and count with ``rows_minor`` are the default's on every row, for
    uniform, skewed, overflowing, partly unrouted and empty steps, and the
    send rows written are the same bits."""
    _require_tpu()
    rng = np.random.default_rng(rows)
    layout = "regions" if rows == num_members * num_tokens else "capacity"
    x = _rows(rng, num_tokens, 8192)

    def compiled(rows_minor):
        return jax.jit(
            lambda x, out_row: _scatter_send(
                x, out_row, rows=rows, rows_minor=rows_minor
            )
        )

    # Traced with copy_send_rows returning its index and count operands.
    with monkeypatch.context() as m:
        m.setattr(
            ragged_a2a_moe,
            "copy_send_rows",
            lambda x, index, count, rows: (index, count),
        )
        index_default, index_rows_minor = compiled(False), compiled(True)
        outs = []
        for routing in ("random", "skewed", "dense", "unrouted", "none"):
            need = _need(rng, num_tokens, num_members, routing)
            out_row = jnp.asarray(_send_rows(need, rows, layout))
            outs.append(
                (out_row, index_default(x, out_row), index_rows_minor(x, out_row))
            )
    send_default, send_rows_minor = compiled(False), compiled(True)
    for out_row, want, got in outs:
        np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(want[0]))
        np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))
        count = int(np.asarray(want[1])[0])
        sent = np.asarray(send_rows_minor(x, out_row)).view(np.uint16)
        sent_default = np.asarray(send_default(x, out_row)).view(np.uint16)
        np.testing.assert_array_equal(sent[:count], sent_default[:count])


@pytest.mark.parametrize("vmem_mib", [32, 64])
@pytest.mark.parametrize("buffer_rows", [128, 832, 1664, 3840])
def test_fit_checks_match_where_the_kernels_build(monkeypatch, vmem_mib, buffer_rows):
    """`send_rows_fit` and `gather_rows_fit` admit exactly the shapes the
    kernels build and refuse those they reject (of fp8 rows too), so the
    exchange turns a row copy off (and XLA copies the rows) instead of
    failing to trace. The fp8 row copies hold one byte per value: they build
    wherever the bf16 checks the exchange admits them with hold."""
    monkeypatch.setattr(
        row_copy.pltpu,
        "get_tpu_info",
        lambda: types.SimpleNamespace(vmem_capacity_bytes=vmem_mib << 20),
    )
    num_tokens, hidden, num_routes = 104, 8192, 1024
    bf16, fp8 = jnp.bfloat16, jnp.float8_e4m3fn

    def send():
        jax.make_jaxpr(
            lambda x, index, count: copy_send_rows(x, index, count, buffer_rows)
        )(
            jax.ShapeDtypeStruct((num_tokens, hidden), bf16),
            jax.ShapeDtypeStruct((buffer_rows,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )

    def gather():
        jax.make_jaxpr(gather_rows)(
            jax.ShapeDtypeStruct((buffer_rows, 16, hidden // 16), bf16),
            jax.ShapeDtypeStruct((num_routes,), jnp.int32),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )

    def send_fp8():
        jax.make_jaxpr(
            lambda x, inv, index, count: row_copy.copy_send_rows_fp8(
                x, inv, index, count, buffer_rows
            )
        )(
            jax.ShapeDtypeStruct((num_tokens, hidden), bf16),
            jax.ShapeDtypeStruct((num_tokens,), jnp.float32),
            jax.ShapeDtypeStruct((buffer_rows,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )

    def gather_fp8():
        jax.make_jaxpr(gather_rows)(
            jax.ShapeDtypeStruct((buffer_rows, 8, hidden // 32), jnp.uint32),
            jax.ShapeDtypeStruct((num_routes,), jnp.int32),
            jax.ShapeDtypeStruct((8,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((buffer_rows,), jnp.float32),
        )

    # The kernels are jitted on their static sizes: drop traces that earlier
    # tests made under the real VMEM capacity, and this test's afterwards.
    fp8_fits = row_copy.gather_rows_fit(buffer_rows, num_routes, hidden, fp8)
    jax.clear_caches()
    try:
        for fits, build in (
            (row_copy.send_rows_fit(num_tokens, buffer_rows, hidden, bf16), send),
            (row_copy.send_rows_fit(num_tokens, buffer_rows, hidden, fp8), send_fp8),
            (row_copy.gather_rows_fit(buffer_rows, num_routes, hidden, bf16), gather),
            (fp8_fits, gather_fp8),
        ):
            if fits:
                build()
            else:
                with pytest.raises(ValueError, match="do not fit VMEM"):
                    build()
        if row_copy.send_rows_fit(num_tokens, buffer_rows, hidden, bf16):
            send_fp8()
        if row_copy.gather_rows_fit(buffer_rows, num_routes, hidden, bf16):
            gather_fp8()
    finally:
        jax.clear_caches()


def _index(n):
    return jnp.zeros((n,), jnp.int32)


# Each call hands its kernel rows it does not take: f32 rows (of width 4096
# for the fp8 copies), rows of 8 sublanes, fp8 row words of a width that is
# not whole 4096-element tiles, rows with fp8 scales that are bf16 or of 16
# sublanes (each otherwise fp8 row words of width 4096), a gather of rows that
# are not whole 16-row tiles, and rows of a width that is not whole
# 2048-element tiles (4096 for fp8 rows).
_ROW_COPY_REFUSALS = {
    "gather_f32_rows": (
        lambda: gather_rows(
            jnp.zeros((64, 16, 128), jnp.float32), _index(64), _index(8), _index(1)
        ),
        "gather_rows takes bf16",
    ),
    "gather_rows_of_8_sublanes": (
        lambda: gather_rows(
            jnp.zeros((64, 8, 256), jnp.bfloat16), _index(64), _index(8), _index(1)
        ),
        "gather_rows takes bf16",
    ),
    "gather_rows_of_1024": (
        lambda: gather_rows(
            jnp.zeros((64, 16, 64), jnp.bfloat16), _index(64), _index(8), _index(1)
        ),
        "gather_rows takes bf16",
    ),
    "gather_fp8_words_of_2048": (
        lambda: gather_rows(
            jnp.zeros((64, 8, 64), jnp.uint32),
            _index(64),
            _index(8),
            _index(1),
            jnp.ones((64,), jnp.float32),
        ),
        "gather_rows takes fp8 row words",
    ),
    "gather_scaled_bf16_rows": (
        lambda: gather_rows(
            jnp.zeros((64, 8, 128), jnp.bfloat16),
            _index(64),
            _index(8),
            _index(1),
            jnp.ones((64,), jnp.float32),
        ),
        "gather_rows takes fp8 row words",
    ),
    "gather_scaled_rows_of_16_sublanes": (
        lambda: gather_rows(
            jnp.zeros((64, 16, 64), jnp.uint32),
            _index(64),
            _index(8),
            _index(1),
            jnp.ones((64,), jnp.float32),
        ),
        "gather_rows takes fp8 row words",
    ),
    "gather_partial_row_tile": (
        lambda: gather_rows(
            jnp.zeros((64, 16, 128), jnp.bfloat16), _index(24), _index(8), _index(1)
        ),
        "whole 16-row tiles",
    ),
    "send_f32_rows": (
        lambda: copy_send_rows(
            jnp.zeros((24, 2048), jnp.float32), _index(64), _index(1), 64
        ),
        "copy_send_rows takes bf16",
    ),
    "send_rows_of_1024": (
        lambda: copy_send_rows(
            jnp.zeros((24, 1024), jnp.bfloat16), _index(64), _index(1), 64
        ),
        "copy_send_rows takes bf16",
    ),
    "fp8_send_rows_of_2048": (
        lambda: row_copy.copy_send_rows_fp8(
            jnp.zeros((24, 2048), jnp.bfloat16),
            jnp.ones((24,), jnp.float32),
            _index(64),
            _index(1),
            64,
        ),
        "copy_send_rows_fp8 takes bf16",
    ),
    "fp8_source_rows_of_2048": (
        lambda: row_copy.fp8_source_rows(
            jnp.zeros((24, 2048), jnp.bfloat16), jnp.ones((24,), jnp.float32)
        ),
        "fp8_source_rows takes bf16",
    ),
    "fp8_send_f32_rows": (
        lambda: row_copy.copy_send_rows_fp8(
            jnp.zeros((24, 4096), jnp.float32),
            jnp.ones((24,), jnp.float32),
            _index(64),
            _index(1),
            64,
        ),
        "copy_send_rows_fp8 takes bf16",
    ),
    "fp8_source_f32_rows": (
        lambda: row_copy.fp8_source_rows(
            jnp.zeros((24, 4096), jnp.float32), jnp.ones((24,), jnp.float32)
        ),
        "fp8_source_rows takes bf16",
    ),
}


@pytest.mark.parametrize("case", sorted(_ROW_COPY_REFUSALS))
def test_row_copies_refuse_rows_their_kernels_do_not_take(case):
    """Each row copy raises on rows its kernel does not take, before building
    the kernel."""
    call, message = _ROW_COPY_REFUSALS[case]
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_routes", [640, 1840])
@pytest.mark.parametrize("count", [0, 1, 65, -1])
@pytest.mark.parametrize("hidden", [8192, 4096])
def test_gather_rows_dequantizes_fp8_rows(num_routes, count, hidden):
    """fp8 rows with a scale per receive row: every computed route's row is
    bf16 ``row * scale`` of its receive row, rows past them to the end of
    their 16-row block are zeros."""
    _require_tpu()
    count = num_routes if count < 0 else count
    rng = np.random.default_rng(num_routes * 7 + count)
    num_src = 184 if num_routes == 1840 else 480
    x = jnp.asarray(rng.standard_normal((num_src, hidden)), jnp.float32)
    q = x.astype(jnp.float8_e4m3fn)
    scale = jnp.asarray(rng.uniform(0.01, 4.0, size=num_src), jnp.float32)
    index = rng.integers(0, num_src, size=num_routes).astype(np.int32)
    index[count:] = num_src
    sizes = _group_sizes(rng, count)
    filled = int(index[:count].max()) + 1 if count else 0
    got = gather_rows(
        row_copy.fp8_row_words(q),
        jnp.asarray(index),
        jnp.asarray(sizes),
        jnp.asarray([filled], jnp.int32),
        scale,
    )
    assert got.dtype == jnp.bfloat16
    rows = np.asarray(q.astype(jnp.float32) * scale[:, None])
    want = np.zeros((num_routes, hidden), np.float32)
    want[:count] = rows[index[:count]]
    want = np.asarray(jnp.asarray(want, jnp.bfloat16).astype(jnp.float32))
    written = min(num_routes, -(-count // 16) * 16)
    np.testing.assert_array_equal(
        np.asarray(got.astype(jnp.float32))[:written], want[:written]
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [12, 13, 48, 92])
@pytest.mark.parametrize("hidden", [8192, 4096])
def test_copy_send_rows_fp8_writes_the_fp8_words(num_tokens, hidden):
    """Each written send row is bitwise the words of its token's row times its
    inverse scale as fp8 (non-finite values as zeros)."""
    _require_tpu()
    rng = np.random.default_rng(num_tokens * 3 + hidden)
    x = _rows(rng, num_tokens, hidden)
    inv = jnp.asarray(rng.uniform(0.5, 300.0, size=num_tokens), jnp.float32)
    rows = 480
    index = rng.integers(0, num_tokens, size=rows).astype(np.int32)
    count = min(rows, 7 * num_tokens)
    got = row_copy.copy_send_rows_fp8(
        x, inv, jnp.asarray(index), jnp.asarray([count], jnp.int32), rows
    )
    xf = x.astype(jnp.float32)
    xf = jnp.where(jnp.isfinite(xf), xf, 0.0)
    want = row_copy.fp8_row_words((xf * inv[:, None]).astype(jnp.float8_e4m3fn))
    want = np.asarray(want)[index[:count]]
    np.testing.assert_array_equal(np.asarray(got)[:count], want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [12, 13, 48, 92])
@pytest.mark.parametrize("hidden", [8192, 4096])
def test_fp8_source_rows_are_the_send_rows(num_tokens, hidden):
    """Row t of `fp8_source_rows` is bitwise `copy_send_rows_fp8`'s send row
    of token t."""
    _require_tpu()
    rng = np.random.default_rng(num_tokens * 5 + hidden)
    x = _rows(rng, num_tokens, hidden)
    inv = jnp.asarray(rng.uniform(0.5, 300.0, size=num_tokens), jnp.float32)
    want = row_copy.copy_send_rows_fp8(
        x,
        inv,
        jnp.arange(num_tokens, dtype=jnp.int32),
        jnp.asarray([num_tokens], jnp.int32),
        num_tokens,
    )
    got = row_copy.fp8_source_rows(x, inv)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
