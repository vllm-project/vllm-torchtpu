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
"""On-TPU tests for the fused all-reduce + residual add + RMSNorm + FP8 linear
(kernels/collectives/all_reduce_fp8_stream.py) against the unfused ops: the
small all-reduce, the residual add and RMSNorm of ir_ops.fused_add_rms_norm,
then fp8_stream's matmul or gated MLP."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.collectives import all_reduce_fp8_stream as arf
from vllm_torchtpu.kernels.collectives import small_all_reduce as sar
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream

P = jax.sharding.PartitionSpec
EPS = 1e-5


@pytest.fixture(autouse=True)
def _runtime_checks(monkeypatch):
    # The served kernel skips Mosaic's semaphore and bounds checks: run every
    # test with them, so an unbalanced semaphore halts instead of passing.
    monkeypatch.setattr(arf, "_CHECKS", True)
    arf._build.cache_clear()
    yield
    arf._build.cache_clear()


def _needs_tpus():
    # Called inside tests: touching the backend during collection claims the
    # TPU (tests/conftest.py).
    if jax.default_backend() != "tpu" or jax.device_count() < 2:
        pytest.skip("needs at least 2 TPU devices")


def _mesh():
    devices = sorted(jax.devices(), key=lambda d: d.id)
    return jax.sharding.Mesh(np.asarray(devices), ("d",))


def _reference(x, residual, norm_w, rank, w1, s1, w2=None, s2=None, *, n):
    total = sar.all_reduce(x, rank, axis_name="d", n=n, max_bytes=1 << 30)
    r = (total.astype(jnp.float32) + residual.astype(jnp.float32)).astype(jnp.bfloat16)
    y = r.astype(jnp.float32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + EPS)
    y = (y * norm_w.astype(jnp.float32)).astype(jnp.bfloat16)
    if w2 is None:
        return fp8_stream.fp8_stream_matmul(y, w1, s1), r
    return fp8_stream.fp8_stream_gated_mlp(y, w1, s1, w2, s2), r


def _operands(mesh, m, h, n1, n2, seed):
    """Per-rank partials, a replicated residual and norm weight, and per-rank
    FP8 weights, stacked on axis 0 for the mesh axis."""
    n = mesh.devices.size
    rng = np.random.default_rng(seed)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    args = [
        put(rng.standard_normal((n * m, h)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        put(rng.uniform(0.5, 1.5, n * n1) * 1e-3, jnp.float32),
    ]
    if n2 is not None:
        args += [
            fp8(n1 // 2, n2),
            put(rng.uniform(0.5, 1.5, n * n2) * 1e-3, jnp.float32),
        ]
    return args


def _run(mesh, body, args):
    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("d"),) * len(args),
            out_specs=(P("d"), P("d")),
            check_vma=False,
        )
    )
    return [np.asarray(a.astype(jnp.float32)) for a in fn(*args)]


def _oracle(args, residual, *, n, m, h, n1, n2):
    """Rank 0's linear in float64 from the bf16 residual, without FP8
    activation quantization."""
    a = [np.asarray(x.astype(jnp.float32), np.float64) for x in args]
    r = residual.reshape(n, m, h)[0].astype(np.float64)
    y = r / np.sqrt((r * r).mean(1, keepdims=True) + EPS) * a[2].reshape(n, h)[0]
    out = (y @ a[4].reshape(n, h, n1)[0]) * a[5].reshape(n, n1)[0]
    if n2 is None:
        return out
    gate, up = out[:, : n1 // 2], out[:, n1 // 2 :]
    act = gate / (1.0 + np.exp(-gate)) * up
    return (act @ a[6].reshape(n, n1 // 2, n2)[0]) * a[7].reshape(n, n2)[0]


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    "m,h_per_rank,n1,gated",
    [
        (16, 1536, 1792, False),  # Mistral-Medium-3.5 TP8 qkv_proj
        (16, 1536, 7168, True),  # and its MLP
        (32, 1536, 7168, True),
        (8, 256, 512, False),  # padded to a whole bf16 row tile
        (16, 256, 1024, True),
    ],
)
def test_matches_unfused_ops(m, h_per_rank, n1, gated):
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h = n * h_per_rank
    n2 = h if gated else None
    args = _operands(mesh, m, h, n1, n2, seed=m + n1)
    outs = [
        _run(
            mesh,
            functools.partial(
                arf.all_reduce_norm_linear, n=n, eps=EPS, max_prefix=max_prefix
            ),
            args,
        )
        for max_prefix in (None, 0, 6)
    ]
    want_out, want_res = _run(mesh, functools.partial(_reference, n=n), args)
    out, res = outs[0]
    # The residual add and the all-reduce are the unfused ops' arithmetic.
    np.testing.assert_array_equal(res, want_res)
    for d in range(1, n):
        np.testing.assert_array_equal(res.reshape(n, m, h)[d], res.reshape(n, m, h)[0])
    # How many weight tiles are copied ahead does not change the arithmetic.
    for other, _ in outs[1:]:
        np.testing.assert_array_equal(other, out)
    # RMSNorm reduces in another order than XLA's, which moves some bf16
    # roundings of the normed rows and so their FP8 quantization (twice for a
    # gated MLP): the kernel must be as close to float64 as the unfused ops.
    oracle = _oracle(args, want_res, n=n, m=m, h=h, n1=n1, n2=n2)
    scale = np.abs(oracle).max()
    err = np.abs(out.reshape(n, m, -1)[0] - oracle).max() / scale
    want_err = np.abs(want_out.reshape(n, m, -1)[0] - oracle).max() / scale
    assert err <= 1.25 * want_err + 1e-3, (err, want_err)


@pytest.mark.cpu_test
def test_plan_holds_a_matmul_weight_and_an_mlp_prefix():
    rows1, tiles1, _, tiles2, prefix, vmem = arf._plan(32, 12288, 1792, None)
    assert (rows1, tiles1, tiles2, prefix) == (1024, 12, 0, 12)
    assert vmem <= arf._max_vmem_bytes(32)
    rows1, tiles1, rows2, tiles2, prefix, vmem = arf._plan(32, 12288, 7168, 12288)
    assert (rows1, tiles1, rows2, tiles2) == (256, 48, 128, 28)
    assert 0 < prefix <= tiles1 - fp8_stream._NBUF
    assert vmem <= arf._max_vmem_bytes(32)
    assert arf._plan(32, 12288, 7168, 12288, max_prefix=0)[4] == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("m", [16, 32])
def test_plan_fills_the_vmem_limit_with_the_built_scratch(m):
    # A Mistral 3 decode layer's MLP call with o_proj in front, over 8 ranks.
    n, h, n1, n2, kx = 8, 12288, 7168, 12288, 1536
    rows1, tiles1, _, _, prefix, vmem = arf._plan(m, h, n1, n2, kx=kx, n=n)
    # _plan counts the norm weight as f32, whatever the caller passes.
    scratch = arf._scratch(n, m, h, n1, n2, kx, prefix, jnp.float32)
    assert vmem == arf._vmem_bytes(scratch) + arf._vmem_headroom(m, h)
    assert vmem <= arf._max_vmem_bytes(m)
    assert arf._max_vmem_bytes(m) - vmem < rows1 * n1  # no further tile fits
    assert fp8_stream._NBUF <= prefix <= tiles1 - fp8_stream._NBUF


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m", [16, 32])
def test_mlp_output_in_parts_matches_the_whole_output(m):
    # A gated MLP call (o_proj in front) whose output goes out as the next
    # all-reduce's first round, then the qkv call that finishes it: the same
    # bits as the gated MLP's whole output all-reduced by the qkv call.
    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    h, n1, kx, nqkv = n * 256, 1024, 512, 512
    rng = np.random.default_rng(m)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    def scale(cols):
        return put(rng.uniform(0.5, 1.5, n * cols) * 1e-3, jnp.float32)

    def norm_w():
        return put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16)

    args = [
        put(rng.standard_normal((n * m, kx)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        norm_w(),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        scale(n1),
        fp8(n1 // 2, h),
        scale(h),
        fp8(kx, h),
        scale(h),
        norm_w(),
        fp8(h, nqkv),
        scale(nqkv),
    ]

    def chain(parts, chips=None):
        def body(x, res, nw2, rank, w1, s1, w2, s2, wx, sx, nw1, wq, sq):
            fused = functools.partial(
                arf.all_reduce_norm_linear, n=n, eps=EPS, chips=chips
            )
            out, res = fused(
                x, res, nw2, rank, w1, s1, w2, s2, wx, sx, out_parts=parts
            )
            return fused(out, res, nw1, rank, wq, sq, x_parts=parts)

        return body

    want_out, want_res = _run(mesh, chain(False), args)
    out, res = _run(mesh, chain(True), args)
    np.testing.assert_array_equal(res, want_res)
    np.testing.assert_array_equal(out, want_out)
    # Gathered by chip (two TensorCores per chip on tpu7x), and with the
    # second all-reduce and the qkv linear in the MLP call (`tail`): the
    # same bits.
    chips = sar.device_chips(list(mesh.devices.flat))
    if chips is None or sar.chip_routes(chips) is None:
        pytest.skip("needs two devices per chip")
    out, res = _run(mesh, chain(True, chips), args)
    np.testing.assert_array_equal(res, want_res)
    np.testing.assert_array_equal(out, want_out)

    def tail_call(x, res, nw2, rank, w1, s1, w2, s2, wx, sx, nw1, wq, sq):
        return arf.all_reduce_norm_linear(
            x,
            res,
            nw2,
            rank,
            w1,
            s1,
            w2,
            s2,
            wx,
            sx,
            n=n,
            eps=EPS,
            out_parts=True,
            tail=(nw1, wq, sq),
            chips=chips,
        )

    out, res = _run(mesh, tail_call, args)
    np.testing.assert_array_equal(res, want_res)
    np.testing.assert_array_equal(out, want_out)


def _rotate(x, cos, sin):
    """`rope_in_graph._rotate_neox_full_fp32` on x [tokens, heads, 128]."""
    d = x.shape[-1]
    xf = x.astype(jnp.float32)
    cos2 = jnp.concatenate([cos, cos], -1).astype(jnp.float32)[:, None, :]
    sin2 = jnp.concatenate([-sin, sin], -1).astype(jnp.float32)[:, None, :]
    swapped = jnp.concatenate([xf[..., d // 2 :], xf[..., : d // 2]], -1)
    return (xf * cos2 + swapped * sin2).astype(x.dtype)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("m,num_q_heads", [(16, 12), (32, 12), (16, 4)])
def test_tail_rotates_qkv_into_attention_inputs(m, num_q_heads):
    # The tail qkv projection rotated in the call (given cos_sin): the bits
    # of the plain tail call's output rotated by XLA and packed by RPA v3's
    # prepare_inputs, and the same residual.
    from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa

    _needs_tpus()
    mesh = _mesh()
    n = mesh.devices.size
    d = 128
    h, n1, nqkv = n * 256, 1024, (num_q_heads + 2) * d
    rng = np.random.default_rng(m + num_q_heads)
    sharding = jax.sharding.NamedSharding(mesh, P("d"))

    def put(a, dtype):
        return jax.device_put(jnp.asarray(a, dtype), sharding)

    def fp8(rows, cols):
        w = np.clip(rng.standard_normal((n * rows, cols)) * 64.0, -448.0, 448.0)
        return put(w, jnp.float8_e4m3fn)

    def scale(cols):
        return put(rng.uniform(0.5, 1.5, n * cols) * 1e-3, jnp.float32)

    def norm_w():
        return put(np.tile(rng.uniform(0.5, 1.5, h), n), jnp.bfloat16)

    angles = rng.integers(0, 8192, (m, 1)) / (1e4 ** (np.arange(d // 2) / (d // 2)))
    cos_sin = 1.4 * np.concatenate([np.cos(angles), np.sin(angles)], -1)
    args = [
        put(rng.standard_normal((n * m, h)), jnp.bfloat16),
        put(np.tile(rng.standard_normal((m, h)), (n, 1)), jnp.bfloat16),
        norm_w(),
        put(np.arange(n), jnp.int32),
        fp8(h, n1),
        scale(n1),
        fp8(n1 // 2, h),
        scale(h),
        norm_w(),
        fp8(h, nqkv),
        scale(nqkv),
        put(np.tile(cos_sin, (n, 1)), jnp.bfloat16),
    ]
    chips = sar.device_chips(list(mesh.devices.flat))

    def call(rope):
        def body(x, res, nw2, rank, w1, s1, w2, s2, nw1, wq, sq, cs):
            return arf.all_reduce_norm_linear(
                x,
                res,
                nw2,
                rank,
                w1,
                s1,
                w2,
                s2,
                n=n,
                eps=EPS,
                out_parts=True,
                tail=(nw1, wq, sq),
                chips=chips,
                cos_sin=cs if rope else None,
            )

        return jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("d"),) * len(args),
                out_specs=(P("d"),) * (3 if rope else 2),
                check_vma=False,
            )
        )

    out, want_res = call(False)(*args)
    q, kv, res = call(True)(*args)
    np.testing.assert_array_equal(np.asarray(res), np.asarray(want_res))
    cs = jnp.asarray(cos_sin, jnp.bfloat16)
    cos, sin = cs[:, : d // 2], cs[:, d // 2 :]
    for r in range(n):
        o = out[r * m : (r + 1) * m]
        want_q, want_kv = rpa.prepare_inputs(
            _rotate(o[:, : num_q_heads * d].reshape(m, num_q_heads, d), cos, sin),
            _rotate(o[:, num_q_heads * d : -d].reshape(m, 1, d), cos, sin),
            o[:, -d:].reshape(m, 1, d),
            fuse_non_tiling_axis_swap=False,
        )
        for got, want in ((q[r : r + 1], want_q), (kv[r * m : (r + 1) * m], want_kv)):
            assert got.shape == want.shape
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(want, jnp.uint16)),
            )
