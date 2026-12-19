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
"""TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_MIN_TOKENS: (8 host devices, interpret)
`exchange_o_proj` gives the SP o_proj of the scales' all-to-all + rows'
all-to-all + `_o_proj_e4m3_rotated` math, for row blocks of one and of
several row tiles, in the default and another block order, with all sends in
flight and with a window of 2. Only the f32 accumulation order differs, so
the outputs agree to a few bf16 roundings. Given the bf16 rows and their
scales (TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_QUANT), the kernel's own
quantization gives the bits of the "2k" pass followed by the kernel, also
when the kernel exchanges the scales itself and when it looks the scales of
the rows' amax up (`sp_quant_rows.scale_table`)."""

import os
import subprocess
import sys
import textwrap

import pytest

_E2E = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import sp_o_exchange as X
    rows, order, window = int(sys.argv[1]), eval(sys.argv[2]), eval(sys.argv[3])
    E, K, N = 8, 256, 2048
    mesh = jax.make_mesh((E,), ("x",), devices=jax.devices()[:E])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("x")))
    rng = np.random.default_rng(0)
    # Rows with scales spread over a few powers of two, as attention outputs.
    a = rng.standard_normal((E * E * rows, K)) * np.exp(rng.standard_normal((E * E * rows, 1)))
    attn = put(jnp.asarray(a, jnp.bfloat16))
    w = np.asarray(jnp.asarray(rng.standard_normal((E, K, N)) * 50, jnp.float8_e4m3fn))
    # Rank m holds every rank's block, block j rank (m + j) % E's (the
    # replicated weight `sp_o_proj.prepare` leaves).
    wrot = put(np.stack([w[[(m + j) % E for j in range(E)]] for m in range(E)]).reshape(-1, K, N))
    s = put(jnp.asarray(np.tile(rng.uniform(0.5, 2, N), E), jnp.float32))
    ranks = put(np.arange(E, dtype=np.int32))

    def quant(x):
        amax = jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True)
        scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(amax, 1e-30) / 448.0)))
        return (x.astype(jnp.float32) / scale).astype(jnp.float8_e4m3fn), scale

    def reference(rank, x, w, s):
        q, r = quant(x)
        q = jax.lax.all_to_all(q.reshape(E, rows, K), "x", 0, 0)
        r = jax.lax.all_to_all(r.reshape(E, rows, 1), "x", 0, 0)
        rot = (jnp.arange(E, dtype=jnp.int32) + rank[0]) % E
        q, r = q[rot], r[rot]
        top = jnp.max(r, axis=0)
        q = (q.astype(jnp.float32) * (r / top)).astype(jnp.float8_e4m3fn)
        acc = jax.lax.dot_general(
            q, w, (((0, 2), (0, 1)), ((), ())), preferred_element_type=jnp.float32)
        return (acc * top * s[None, :]).astype(jnp.bfloat16)

    def exchanged(rank, x, w, s):
        q, r = quant(x)
        r = jax.lax.all_to_all(r.reshape(E, rows, 1), "x", 0, 0)
        return X.exchange_o_proj(q.reshape(E, rows, K), r, rank[0], w, s, axis="x",
                                 order=order, window=window, interpret=True)

    def sm(f):
        return jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("x"),) * 4,
                                     out_specs=P("x"), check_vma=False))

    want = np.asarray(sm(reference)(ranks, attn, wrot, s), np.float64)
    got = np.asarray(sm(exchanged)(ranks, attn, wrot, s), np.float64)
    err = np.abs(got - want).max() / np.abs(want).max()
    assert np.abs(want).max() > 0 and err < 2 ** -8, err
    print("OK", err)
    """
)


@pytest.mark.parametrize(
    "rows,order,window",
    [
        (128, "None", "None"),
        (384, "None", "2"),
        (256, "(0, 1, 2, 3, 4, 5, 6, 7)", "None"),
    ],
)
def test_exchange_o_proj_matches_all_to_all(rows, order, window):
    r = subprocess.run(
        [sys.executable, "-c", _E2E, str(rows), order, window],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


_QUANT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import sp_o_exchange as X
    from vllm_torchtpu.models.minimax_m3.kernels import sp_quant_rows as Q
    rows, order, window = int(sys.argv[1]), eval(sys.argv[2]), eval(sys.argv[3])
    E, K, N = 8, 256, 2048
    mesh = jax.make_mesh((E,), ("x",), devices=jax.devices()[:E])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("x")))
    rng = np.random.default_rng(0)
    spread = np.exp(rng.standard_normal((E * E * rows, 1)))
    a = rng.standard_normal((E * E * rows, K)) * spread
    attn = put(jnp.asarray(a, jnp.bfloat16))
    w = np.asarray(jnp.asarray(rng.standard_normal((E, K, N)) * 50, jnp.float8_e4m3fn))
    wrot = np.stack([w[[(m + j) % E for j in range(E)]] for m in range(E)])
    wrot = put(wrot.reshape(-1, K, N))
    s = put(jnp.asarray(np.tile(rng.uniform(0.5, 2, N), E), jnp.float32))
    ranks = put(np.arange(E, dtype=np.int32))
    kw = dict(axis="x", order=order, window=window, interpret=True)

    def two_pass(rank, x, w, s):
        q, r = Q.quantize_rows_pow2(x, mode="2k", interpret=True)
        r = jax.lax.all_to_all(r.reshape(E, rows, 1), "x", 0, 0)
        return X.exchange_o_proj(q.reshape(E, rows, K), r, rank[0], w, s, **kw)

    def in_kernel(rank, x, w, s):
        scale = Q.row_scales_pow2(x, interpret=True)
        r = jax.lax.all_to_all(scale.reshape(E, rows, 1), "x", 0, 0)
        return X.exchange_o_proj(x.reshape(E, rows, K), r, rank[0], w, s,
                                 q_scale=scale.reshape(E, rows, 1), **kw)

    def sm(f):
        return jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("x"),) * 4,
                                     out_specs=P("x"), check_vma=False))

    def scales_in_kernel(rank, x, w, s):
        scale = Q.row_scales_pow2(x, interpret=True)
        return X.exchange_o_proj(x.reshape(E, rows, K), None, rank[0], w, s,
                                 q_scale=scale.reshape(E, rows, 1), **kw)

    table = Q.scale_table(Q.scale_table_input())

    def scales_looked_up(rank, x, w, s):
        amax = Q.row_amax(x, interpret=True).reshape(Q.amax_shape(x.shape[0]))
        return X.exchange_o_proj(x.reshape(E, rows, K), None, rank[0], w, s,
                                 q_scale=amax.reshape(E, rows), scale_table=table, **kw)

    want = np.asarray(sm(two_pass)(ranks, attn, wrot, s))
    assert np.abs(want.astype(np.float32)).max() > 0
    for f in (in_kernel, scales_in_kernel, scales_looked_up):
        got = np.asarray(sm(f)(ranks, attn, wrot, s))
        bad = int((want.view(np.uint16) != got.view(np.uint16)).sum())
        assert bad == 0, (f.__name__, bad)
    print("OK")
    """
)


@pytest.mark.parametrize(
    "rows,order,window",
    [
        (128, "None", "None"),  # one chunk a block
        (384, "None", "2"),  # 128-row chunks, sends held for later steps
        (256, "None", "1"),  # every send but the first from a later step
        (512, "(0, 1, 2, 3, 4, 5, 6, 7)", "None"),  # 256-row chunks
    ],
)
def test_exchange_quantizes_rows_as_two_pass(rows, order, window):
    r = subprocess.run(
        [sys.executable, "-c", _QUANT, str(rows), order, window],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


# The served 8-device mesh of a tpu7x 2x2x1: mesh index -> device id, and
# device id d's (chip coords, core on chip).
_TPU7X_MESH = (0, 1, 4, 5, 6, 7, 2, 3)
_TPU7X_LAYOUT = repr([(((d // 2) % 2, d // 4, 0), d % 2) for d in _TPU7X_MESH])

_SEND_ORDER = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, NamedSharding
    from vllm_torchtpu.models.minimax_m3.kernels import sp_o_exchange as X
    from vllm_torchtpu.models.minimax_m3.kernels import sp_quant_rows as Q
    rows, layout = int(sys.argv[1]), eval(sys.argv[2])
    E, K, N = 8, 256, 2048
    mesh = jax.make_mesh((E,), ("x",), devices=jax.devices()[:E])
    put = lambda a: jax.device_put(jnp.asarray(a), NamedSharding(mesh, P("x")))
    rng = np.random.default_rng(0)
    spread = np.exp(rng.standard_normal((E * E * rows, 1)))
    a = rng.standard_normal((E * E * rows, K)) * spread
    attn = put(jnp.asarray(a, jnp.bfloat16))
    w = np.asarray(jnp.asarray(rng.standard_normal((E, K, N)) * 50, jnp.float8_e4m3fn))
    wrot = np.stack([w[[(m + j) % E for j in range(E)]] for m in range(E)])
    wrot = put(wrot.reshape(-1, K, N))
    s = put(jnp.asarray(np.tile(rng.uniform(0.5, 2, N), E), jnp.float32))
    ranks = put(np.arange(E, dtype=np.int32))
    table = Q.scale_table(Q.scale_table_input())
    send = X.link_send_order(layout)

    def looked_up(send_order):
        def f(rank, x, w, s):
            amax = Q.row_amax(x, interpret=True).reshape(Q.amax_shape(x.shape[0]))
            return X.exchange_o_proj(
                x.reshape(E, rows, K), None, rank[0], w, s, axis="x",
                q_scale=amax.reshape(E, rows), scale_table=table,
                send_order=send_order, interpret=True)
        return f

    def e4m3(send_order):
        def f(rank, x, w, s):
            q, r = Q.quantize_rows_pow2(x, mode="2k", interpret=True)
            r = jax.lax.all_to_all(r.reshape(E, rows, 1), "x", 0, 0)
            return X.exchange_o_proj(
                q.reshape(E, rows, K), r, rank[0], w, s, axis="x",
                send_order=send_order, interpret=True)
        return f

    def sm(f):
        return jax.jit(jax.shard_map(f, mesh=mesh, in_specs=(P("x"),) * 4,
                                     out_specs=P("x"), check_vma=False))

    for path in (looked_up, e4m3):
        want = np.asarray(sm(path(None))(ranks, attn, wrot, s))
        got = np.asarray(sm(path(send))(ranks, attn, wrot, s))
        assert np.abs(want.astype(np.float32)).max() > 0
        bad = int((want.view(np.uint16) != got.view(np.uint16)).sum())
        assert bad == 0, (path.__name__, bad)
    print("OK")
    """
)


@pytest.mark.parametrize("rows", [128, 256])
def test_link_send_order_keeps_the_bits(rows):
    """TPU_MINIMAX_M3_SP_OPROJ_EXCHANGE_LINK_ORDER: sending by link changes
    only when the blocks leave, not the order they are multiplied in."""
    r = subprocess.run(
        [sys.executable, "-c", _SEND_ORDER, str(rows), _TPU7X_LAYOUT],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        timeout=1800,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_link_send_order_by_link():
    from vllm_torchtpu.models.minimax_m3.kernels import sp_o_exchange as X

    layout = eval(_TPU7X_LAYOUT)
    send = X.link_send_order(layout)
    chip = [c for c, _ in layout]
    for me, row in enumerate(send):
        assert sorted(row) == list(range(8)) and row[0] == 0, row
        peers = [chip[(me - s) % 8] for s in row[1:]]
        mine = chip[me]
        # dim-1 neighbour, dim-0 neighbour, diagonal (two each), then the
        # chip-pair core.
        kinds = [
            "pair"
            if p == mine
            else (
                "diag"
                if p[0] != mine[0] and p[1] != mine[1]
                else ("dim1" if p[1] != mine[1] else "dim0")
            )
            for p in peers
        ]
        assert kinds == ["dim1"] * 2 + ["dim0"] * 2 + ["diag"] * 2 + ["pair"], kinds
    with pytest.raises(ValueError):
        X.link_send_order(layout[:6] + [(layout[0][0], 0), (layout[0][0], 1)])
