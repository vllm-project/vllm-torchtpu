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
"""A decode layer's output convs on the all-reduce's pieces
(``kernels/piece_conv.py``), interpreted on CPU devices: the k|v call reading
the piece rows, the two piece-conv all-reduces, the piece write-back and the
sync of owned columns give the outputs and the pool of the plain chain (k|v
conv, all-reduce, conv, all-reduce, conv, residual add), bit for bit."""

from __future__ import annotations

import functools
import os
import subprocess
import sys

import numpy as np
import pytest

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"
_CHILD_TIMEOUT_S = 900
_KERNEL_SIZE = 4
_KV = 256
_SLOTS = 12
_MAX_SEQS = 10
# (tokens before this step, tokens this step) per request.
_CASES = {
    "decode16": ([(5, 1), (0, 1), (9, 1), (2, 1), (1, 1)], 16),
    "decode32": ([(7, 1)] * 3 + [(0, 1)] + [(30, 1)] * 6, 32),
    "mixed16": ([(5, 1), (0, 3), (9, 2), (0, 1), (4, 5)], 16),
    "mixed32": ([(0, 7), (3, 1), (12, 4), (2, 2), (0, 1)], 32),
}


def _metadata(reqs, rng):
    starts = np.cumsum([0] + [q for _, q in reqs])
    qsl = np.full(_MAX_SEQS + 1, starts[-1], np.int32)
    qsl[: len(starts)] = starts
    seq_lens = np.zeros(_MAX_SEQS, np.int32)
    seq_lens[: len(reqs)] = [c + q for c, q in reqs]
    slots = np.zeros(_MAX_SEQS, np.int32)
    slots[: len(reqs)] = rng.permutation(_SLOTS)[: len(reqs)]
    return slots, qsl, np.array([0, 0, len(reqs)], np.int32), seq_lens


def _check(devices: int, hidden: int, case: str, boundary: bool) -> None:
    """Two layers, each on its own pool: the second layer's k|v call writes
    the first layer's new piece rows and k|v rows, the second's are written
    on their own."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.inkling2_mini.kernels import (
        direct_all_reduce,
        piece_conv,
        short_conv,
    )

    reqs, tokens = _CASES[case]
    rng = np.random.default_rng(tokens + len(reqs))
    metadata = tuple(map(jnp.asarray, _metadata(reqs, rng)))

    def bf16(shape):
        return np.asarray(jnp.asarray(rng.standard_normal(shape), jnp.bfloat16))

    k = _KERNEL_SIZE
    x_kv, x_attn, x_mlp = (bf16((devices * tokens, c)) for c in (_KV, hidden, hidden))
    pools = [bf16((_SLOTS, k - 1, _KV + 2 * hidden)) for _ in range(2)]
    taps = [np.asarray(rng.standard_normal((k, c)), np.float32) for c in (_KV, hidden)]
    taps.append(np.asarray(rng.standard_normal((k, hidden)), np.float32))
    h = bf16((tokens, hidden))
    width = direct_all_reduce.piece_width(devices, hidden)
    layout = np.array(
        [direct_all_reduce.piece_columns(i, devices, hidden) for i in range(devices)],
        np.int32,
    )
    offsets = (_KV, _KV + hidden)
    interpret = pltpu.InterpretParams()
    conv = functools.partial(short_conv.short_conv, interpret=interpret)
    reduce = functools.partial(
        direct_all_reduce.direct_all_reduce_local,
        axis_name="x",
        num_devices=devices,
        interpret=interpret,
    )
    piece_reduce = functools.partial(
        direct_all_reduce.direct_all_reduce_epilogue,
        axis_name="x",
        num_devices=devices,
        interpret=interpret,
    )
    rows_md = piece_conv.metadata_rows(*metadata)

    def plain_layer(xs, h, pool, t_kv, t_attn, t_mlp):
        x_kv, x_attn, x_mlp = xs
        y_kv, pool = conv(x_kv, pool, t_kv, None, *metadata, chan_offset=0)
        a, pool = conv(reduce(x_attn), pool, t_attn, None, *metadata, chan_offset=_KV)
        y, pool = conv(
            reduce(x_mlp), pool, t_mlp, None, *metadata, chan_offset=offsets[1]
        )
        partial = a.astype(jnp.float32)
        if not boundary:
            partial = h.astype(jnp.float32) + partial
        return [y_kv, a, (partial + y.astype(jnp.float32)).astype(y.dtype)], pool

    def piece_layer(xs, h, pool, t_kv, t_attn, t_mlp, column, flush, flush_rows):
        x_kv, x_attn, x_mlp = xs
        y_kv, pool, (rows_attn, rows_mlp), other, rows_kv = (
            short_conv.short_conv_read_pieces(
                x_kv,
                pool,
                t_kv,
                None,
                *metadata,
                chan_offset=0,
                column=column,
                piece_offsets=offsets,
                piece_width=width,
                flush=flush,
                flush_rows=flush_rows,
                defer=True,
                interpret=interpret,
            )
        )
        a, rows_attn = piece_reduce(
            x_attn, piece_conv.PieceConv(k, _SLOTS, 0), t_attn, rows_attn, *rows_md
        )
        residual = (a,) if boundary else (h, a)
        out, rows_mlp = piece_reduce(
            x_mlp,
            piece_conv.PieceConv(k, _SLOTS, len(residual)),
            t_mlp,
            rows_mlp,
            *rows_md,
            *residual,
        )
        return [y_kv, a, out], pool, (rows_attn, rows_mlp), other, rows_kv

    def local(x_kv, x_attn, x_mlp, h, pool_a, pool_b, t_kv, t_attn, t_mlp, layout):
        xs = (x_kv, x_attn, x_mlp)
        # The second layer's inputs differ from the first's.
        xs_b = tuple((x * 2).astype(x.dtype) for x in xs)
        want_a, want_pool_a = plain_layer(xs, h, pool_a, t_kv, t_attn, t_mlp)
        want_b, want_pool_b = plain_layer(xs_b, h, pool_b, t_kv, t_attn, t_mlp)
        mine = layout[jax.lax.axis_index("x")]
        column = mine[:1]
        got_a, pool_a, rows_a, _, kv_a = piece_layer(
            xs, h, pool_a, t_kv, t_attn, t_mlp, column, None, None
        )
        got_b, pool_b, rows_b, pool_a, kv_b = piece_layer(
            xs_b, h, pool_b, t_kv, t_attn, t_mlp, column, (pool_a, rows_a), kv_a
        )
        pool_b = short_conv.write_pieces(
            pool_b, column, rows_b, offsets, (kv_b, 0), interpret=interpret
        )
        lane = jnp.arange(hidden)
        owned = jnp.tile((lane >= mine[0]) & (lane < mine[1]), 2)

        def sync(pool):
            tail = pool[:, :, _KV:]
            tail = jax.lax.psum(jnp.where(owned, tail, jnp.zeros_like(tail)), "x")
            return jnp.concatenate([pool[:, :, :_KV], tail], axis=2)[None]

        want = [*want_a, *want_b, want_pool_a[None], want_pool_b[None]]
        got = [*got_a, *got_b, sync(pool_a), sync(pool_b)]
        return tuple(want), tuple(got)

    fn = jax.jit(
        jax.shard_map(
            local,
            mesh=Mesh(np.asarray(jax.devices("cpu")[:devices]), ("x",)),
            in_specs=(P("x"),) * 3 + (P(),) * 7,
            out_specs=((P("x"),) * 8,) * 2,
            check_vma=False,
        )
    )
    want, got = fn(x_kv, x_attn, x_mlp, h, *pools, *taps, layout)
    names = [f"layer {i} {n}" for i in "ab" for n in ("k|v", "attention", "output")]
    names += ["pool a", "pool b"]
    for name, w, g in zip(names, want, got, strict=True):
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint16), np.asarray(w).view(np.uint16), err_msg=name
        )


def _run(devices: int, hidden: int, case: str, boundary: bool) -> None:
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={devices}"]),
    )
    # The CPU device count is fixed when JAX starts, so each case runs in a
    # fresh process.
    args = [devices, hidden, case, int(boundary)]
    proc = subprocess.run(
        [sys.executable, __file__, *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("boundary", [False, True])
def test_piece_convs_match_the_plain_chain(case: str, boundary: bool) -> None:
    """At a width whose pieces overlap (two chips' devices convolve the same
    columns), on decode steps and on steps with multi-token requests."""
    _run(8, 4608, case, boundary)


@pytest.mark.parametrize("case", ["decode32", "mixed16"])
def test_piece_convs_match_the_plain_chain_served_layout(case: str) -> None:
    """The served layout: 16 devices, owned pieces of 2 and 3 lane tiles."""
    _run(16, 4608, case, boundary=False)


@pytest.mark.parametrize(
    "devices,hidden,layout",
    [
        (16, 4608, [(0, 256), (2304, 2560), (256, 512), (2560, 2816), (1920, 2304)]),
        (8, 1024, [(0, 128), (512, 640), (128, 256), (640, 768), (384, 512)]),
    ],
)
def test_pieces_partition_the_row(devices, hidden, layout) -> None:
    """The owned columns of the devices' pieces tile the row once (mesh
    indices 0..3 and the last but one in ``layout``)."""
    from vllm_torchtpu.models.inkling2_mini.kernels import direct_all_reduce

    got = [direct_all_reduce.piece_columns(i, devices, hidden) for i in range(devices)]
    assert got[:4] + [got[-2]] == layout
    hits = np.zeros(hidden, np.int32)
    for start, end in got:
        hits[start:end] += 1
    assert np.all(hits == 1)


@pytest.mark.parametrize("channels,dyn_width", [(256, 16), (2048, 128)])
def test_piece_reads_take_the_decode_path(channels, dyn_width) -> None:
    """The k|v call of a piece step defers its rows, which only the decode
    path does: wherever a piece read is offered, the decode path fits, at
    every slot count and both decode buckets."""
    from vllm_torchtpu.models.inkling2_mini.kernels import short_conv

    offered = []
    for slots in (9, 33, 64, 128, 192, 256, 320, 400, 512, 700):
        for tokens in (16, 32):
            if not short_conv.reads_pieces(
                tokens, channels, slots, _KERNEL_SIZE, dyn_width
            ):
                continue
            offered.append(slots)
            block_tokens, blocks, block_channels = short_conv._blocks(
                tokens, channels, slots, _KERNEL_SIZE
            )
            assert short_conv._takes_decode_path(
                block_tokens, blocks, block_channels, slots, _KERNEL_SIZE, dyn_width
            ), (tokens, slots)
    # The served Inkling-2-Small rank (2 x 128 k|v channels, 33 slots) reads.
    assert channels != 256 or 33 in offered


@pytest.mark.parametrize("shared", [True, False], ids=["one_input", "two_inputs"])
@pytest.mark.parametrize("case", ["decode16", "decode32", "mixed16"])
def test_projecting_piece_read_matches_projected_x(case: str, shared: bool) -> None:
    """A k|v call that makes x from the k and v projections' inputs (one
    array for both, or one each) and weights gives the outputs, pool, piece
    rows and new rows of the call given the projections, bit for bit (with a
    flush, on decode steps and the general path); the comparison rejects the
    weights swapped."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.models.inkling2_mini.kernels import short_conv

    reqs, tokens = _CASES[case]
    rng = np.random.default_rng(tokens + len(reqs))
    metadata = tuple(map(jnp.asarray, _metadata(reqs, rng)))
    hidden, width, k = 1024, 256, _KERNEL_SIZE

    def bf16(shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    inputs = bf16((tokens, hidden))
    inputs = (inputs, inputs if shared else bf16((tokens, hidden)))
    weights = (bf16((hidden, _KV // 2), 0.03), bf16((hidden, _KV // 2), 0.03))
    pool, other = (bf16((_SLOTS, k - 1, _KV + 2 * hidden)) for _ in range(2))
    taps = jnp.asarray(rng.standard_normal((k, _KV)), jnp.float32)
    pieces = tuple(bf16((k - 1, _SLOTS, width)) for _ in range(2))
    rows = bf16((k - 1, _SLOTS, _KV))
    column = jnp.array([512], jnp.int32)

    def call(x, project):
        return short_conv.short_conv_read_pieces(
            x, pool, taps, None, *metadata, chan_offset=0, column=column,
            piece_offsets=(_KV, _KV + hidden), piece_width=width,
            flush=(other, pieces), flush_rows=rows, defer=True,
            project=project, interpret=True,
        )  # fmt: skip

    def projected(ws):
        return jnp.concatenate(
            [
                jnp.dot(a.astype(jnp.float32), w.astype(jnp.float32)).astype(
                    jnp.bfloat16
                )
                for a, w in zip(inputs, ws, strict=True)
            ],
            axis=1,
        )

    def flat(out):
        y, new_pool, piece_rows, new_other, new_rows = out
        return [y, new_pool, *piece_rows, new_other, new_rows]

    project = tuple(zip(inputs, weights, strict=True))
    got = flat(jax.jit(lambda: call(None, project))())
    want = flat(jax.jit(lambda: call(projected(weights), ()))())
    swapped = flat(jax.jit(lambda: call(projected(weights[::-1]), ()))())
    names = ["y", "pool", "attention rows", "mlp rows", "other pool", "new rows"]
    for name, g, w in zip(names, got, want, strict=True):
        np.testing.assert_array_equal(
            np.asarray(g).view(np.uint16), np.asarray(w).view(np.uint16), err_msg=name
        )
    assert not np.array_equal(np.asarray(swapped[0]), np.asarray(got[0]))


if __name__ == "__main__":
    devices, hidden, case, boundary = sys.argv[1:]
    _check(int(devices), int(hidden), case, bool(int(boundary)))
