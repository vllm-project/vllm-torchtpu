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
"""kernels/shared_expert_stream.py against the ops it replaces.

On a TPU the reference is the served path: gmm_v2's gate_up (equal bit for
bit), then SiLU * up, the bf16 down projection and the gate as XLA computes
them (the chunked f32 down sum rounds once: within a bf16 ulp). Off a TPU the
kernel runs in interpret mode against the same math written in jnp; XLA:CPU
keeps excess precision across bf16 roundings, so there the check is a
relative error, which still catches a dropped chunk.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import shared_expert_stream as se

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"

QB = se.QUANT_BLOCK


def _inputs(rows, hidden, inter, seed=0):
    r = np.random.default_rng(seed)
    x = jnp.asarray(r.standard_normal((rows, hidden)) * 0.8, jnp.bfloat16)
    w = r.standard_normal((hidden, 2 * inter)) * 0.02
    scale = np.abs(w.reshape(hidden // QB, QB, -1)).max(axis=1) / 448.0
    w13 = jnp.asarray(w / np.repeat(scale, QB, axis=0), jnp.float8_e4m3fn)
    w13_scale = jnp.asarray(scale.reshape(1, hidden // QB, 1, -1), jnp.float32)
    w2 = jnp.asarray(r.standard_normal((inter, hidden)) * 0.02, jnp.bfloat16)
    gate = jax.nn.sigmoid(jnp.asarray(r.standard_normal((rows, 1)), jnp.bfloat16))
    return x, gate, w13, w13_scale, w2


def _gate_up_jnp(x, w13, w13_scale):
    """gmm_v2's quantized path (activations FP8 per 512-column block, bf16
    accumulation over the K blocks, its op order), in jnp."""
    rows = x.shape[0]
    acc = jnp.zeros((rows, w13.shape[1]), jnp.bfloat16)
    for b in range(x.shape[1] // QB):
        block = x[:, b * QB : (b + 1) * QB]
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / 448.0
        inv = jnp.where(scale == 0, 0, 1 / scale)
        q = (block * inv).astype(jnp.float8_e4m3fn)
        part = jnp.matmul(
            q, w13[b * QB : (b + 1) * QB], preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        part *= scale
        part *= w13_scale[0, b].astype(jnp.bfloat16)
        acc += part
    return acc


def _tail(gu, gate, w2):
    inter = w2.shape[0]
    g = gu[:, :inter].astype(jnp.float32)
    h = (g / (1.0 + jnp.exp(-g))).astype(jnp.bfloat16) * gu[:, inter:]
    # f32 accumulation, as the MXU does for a bf16 dot (XLA:CPU would not).
    down = jnp.dot(h, w2, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return (gate * down).astype(jnp.bfloat16)


def _rel_err(a, b):
    a = np.asarray(a.astype(jnp.float32))
    b = np.asarray(b.astype(jnp.float32))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _max_ulps(a, b):
    a = np.asarray(a.astype(jnp.float32))
    b = np.asarray(b.astype(jnp.float32))
    ulp = np.maximum(np.abs(b), 1e-3) * 2.0**-7
    return float(np.max(np.abs(a - b) / ulp))


@pytest.mark.parametrize(
    "chunk,strip,slots,window",
    [
        (256, 512, (2, 2), 4),
        (256, 1024, (3, 1), 4),
        (512, 512, (1, 2), 1),
        (256, 2048, (4, 2), 4),
        (256, 512, (2, 3), 2),
        (256, 512, (4, 4), 8),
    ],
)
def test_interpret_matches_jnp(chunk, strip, slots, window):
    x, gate, w13, w13_scale, w2 = _inputs(16, 2048, 1024)
    want = _tail(_gate_up_jnp(x, w13, w13_scale), gate, w2)
    kw = dict(
        chunk=chunk,
        strip=strip,
        gate_up_slots=slots[0],
        down_slots=slots[1],
        window=window,
    )
    with pltpu.force_tpu_interpret_mode():
        got = se.shared_expert(x, gate, w13, w13_scale, w2, **kw)
    assert _rel_err(got, want) < 5e-3
    # Faults: the last chunk's down rows, or the last strip's columns, dropped.
    for bad_w2 in (w2.at[-chunk:].set(0), w2.at[:, -strip:].set(0)):
        with pltpu.force_tpu_interpret_mode():
            bad = se.shared_expert(x, gate, w13, w13_scale, bad_w2, **kw)
        assert _rel_err(bad, want) > 5e-2


@pytest.mark.parametrize("slots", [(1, 1), (2, 1), (4, 4), (3, 5), (8, 8)])
@pytest.mark.parametrize("window", [1, 2, 4, 6, 16])
def test_issue_plan(slots, window):
    """Every unit starts before its own step, into a slot its previous occupant's
    step emptied, with at most `window` units started and not yet consumed."""
    spec = se.Spec(
        64,
        8192,
        2048,
        strip=1024,
        gate_up_slots=slots[0],
        down_slots=slots[1],
        window=window,
    )
    units = spec.chunks + spec.strips
    after = [spec.issue_after(u) for u in range(units)]
    for u, a in enumerate(after):
        assert -1 <= a < u
        ring, first = (slots[0], 0) if u < spec.chunks else (slots[1], spec.chunks)
        if u - ring >= first:
            assert a >= u - ring
    for step in range(-1, units):
        in_flight = sum(1 for u in range(step + 1, units) if after[u] <= step)
        assert in_flight <= window


def test_spec_refuses_partial_blocks():
    with pytest.raises(ValueError):
        se.Spec(64, 8192, 2048, chunk=128)
    with pytest.raises(ValueError):
        se.Spec(64, 7168, 2048)
    with pytest.raises(ValueError):
        se.Spec(64, 8192, 2048, strip=3072)


@pytest.mark.tpu_test
@pytest.mark.parametrize("rows", [64, 128])
def test_matches_served_path(rows):
    from vllm_torchtpu.kernels.megablox.gmm_v2 import gmm_v2

    x, gate, w13, w13_scale, w2 = _inputs(rows, 8192, 2048, seed=rows)
    gu = gmm_v2(
        lhs=x,
        rhs=w13[None],
        group_sizes=jnp.array([rows], jnp.int32),
        rhs_scale=w13_scale,
        group_offset=jnp.array([0], jnp.int32),
        preferred_element_type=x.dtype,
        maybe_quantize_lhs=True,
        zero_initialize=True,
    )
    want = jax.jit(_tail)(gu, gate, w2)
    got = jax.jit(se.shared_expert)(x, gate, w13, w13_scale, w2)
    assert _max_ulps(got, want) <= 2.0


@pytest.mark.parametrize(
    "hidden,inter,parts",
    [(8192, 2048, 2), (4096, 512, 2), (2048, 512, 1), (6144, 2048, 1), (8192, 768, 1)],
)
def test_shared_parts_split_only_whole_halves(hidden, inter, parts):
    """The chip's cores split the expert only where each half is whole
    gate_up chunks and combine column ranges; elsewhere the fit is still
    answered (each core runs it all)."""
    from vllm_torchtpu.kernels import routing_moe_replicated as rmr

    assert rmr._shared_parts(hidden, inter) == parts
    assert isinstance(rmr.shared_expert_fits(64, hidden, inter, 32, 20), bool)


def test_combine_admits_whole_rank_blocks():
    from vllm_torchtpu.kernels import routing_moe_replicated as rmr

    assert [t for t in range(32, 257, 32) if rmr.shared_expert_combines(t, 32)] == [
        32,
        64,
        128,
        256,
    ]


@pytest.mark.parametrize("mode", ["side", "norm_side", "side_one_part"])
def test_side_combine_interpret(mode):
    """The routing MoE op's shared-expert Side beside the staged gather (32 CPU
    devices, interpret mode): every rank's output is the gathered routed rows,
    in mesh order, + the gated expert, whether a chip's two cores split the
    expert (default) or each runs all of it ("side_one_part"); with the next
    layer's input norm ("norm_side"), the residual + that sum and its RMS
    norm."""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=32"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__, mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    assert "SIDE_OK" in out.stdout, out.stdout[-2000:]


def _check_side_in_process(next_norm: bool = False, parts: int | None = None) -> None:
    from jax.experimental import pallas as pl
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels import routing_moe_replicated as rmr
    from vllm_torchtpu.kernels.collectives import staged_tp32

    if parts is not None:
        rmr._SHARED_PARTS = parts
    rows, hidden, inter = 64, 4096, 512
    x, gate, w13, w13_scale, w2 = _inputs(rows, hidden, inter, seed=5)
    shared = _tail(_gate_up_jnp(x, w13, w13_scale), gate, w2)
    routed = jnp.asarray(
        np.random.default_rng(6).standard_normal((rows, hidden)) * 0.05, jnp.bfloat16
    )
    want = np.asarray((shared + routed).astype(jnp.float32))
    r = np.random.default_rng(8)
    residual = jnp.asarray(r.standard_normal((rows, hidden)), jnp.bfloat16)
    norm_w = jnp.asarray(r.standard_normal(hidden) * 0.1, jnp.bfloat16)
    eps = 1e-6
    mesh = Mesh(np.array(jax.devices()), ("x",))
    order = [int(i) for i in np.random.default_rng(7).permutation(32)]
    devices = []
    for p in order:  # a scrambled 2x2x4 slice: q order is not mesh order
        chip = p // 2
        coords = (chip % 2, (chip // 2) % 2, chip // 4)
        devices.append(SimpleNamespace(coords=coords, core_on_chip=p % 2))
    table, qs = staged_tp32.layout(staged_tp32.device_coords(devices))

    def copy_in(r_ref, block):
        block[...] = r_ref[...]

    def local(t, i, r, x, gate, w13, w13_scale, w2, residual, norm_w, n):
        if next_norm:
            side = rmr._shared_expert_side(
                x,
                (
                    jnp.broadcast_to(gate, (rows, 128)),
                    w13,
                    w13_scale,
                    w2,
                    residual,
                    norm_w,
                ),
                slots=(2, 1),
                norm_eps=eps,
            )
        else:
            side = rmr._shared_expert_side(x, (gate, w13, w13_scale, w2), slots=(2, 1))
        return staged_tp32.produce_and_all_gather(
            copy_in,
            (r,),
            [pl.BlockSpec(memory_space=pltpu.VMEM)],
            r.shape,
            r.dtype,
            t[i[0]],
            qs,
            side=side,
            valid_rows=None if valid is None else n,
        )

    def run(valid_rows=None):
        nonlocal valid
        valid = valid_rows
        f = jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(P(), P("x"), P("x")) + (P(),) * 7 + (P("x"),),
                out_specs=(P("x"), P("x")) if next_norm else P("x"),
                check_vma=False,
            )
        )
        with pltpu.force_tpu_interpret_mode():
            return f(
                jnp.asarray(table),
                jnp.arange(32, dtype=jnp.int32),
                routed,
                x,
                gate,
                w13,
                w13_scale,
                w2,
                residual,
                norm_w,
                jnp.full((32,), valid_rows or 0, jnp.int32),
            )

    valid = None
    out = run()
    # 23 valid rows: their row tiles (16 rows) come out bit for bit as with
    # every row; the tiles past them hold padding (zeros; with the next norm,
    # the residual and a zero norm).
    part = run(23)
    for got, full in zip(
        part if next_norm else (part,), out if next_norm else (out,), strict=True
    ):
        got = np.asarray(got.astype(jnp.float32)).reshape(32, rows, hidden)
        full = np.asarray(full.astype(jnp.float32)).reshape(32, rows, hidden)
        np.testing.assert_array_equal(got[:, :32], full[:, :32])
    tail = [
        np.asarray(o.astype(jnp.float32)).reshape(32, rows, hidden)[:, 32:]
        for o in (part if next_norm else (part,))
    ]
    if next_norm:
        np.testing.assert_array_equal(
            tail[0],
            np.broadcast_to(np.asarray(residual, np.float32)[32:], tail[0].shape),
        )
        assert not tail[1].any()
    else:
        assert not tail[0].any()
    if next_norm:
        res_out, normed = (
            np.asarray(o.astype(jnp.float32)).reshape(32, rows, hidden) for o in out
        )
        res_ref = np.asarray(
            (jnp.asarray(want) + residual.astype(jnp.float32)).astype(jnp.bfloat16),
            np.float32,
        )
        var = (res_ref * res_ref).mean(axis=1, keepdims=True)
        w = np.asarray(norm_w, np.float32)[None] + 1.0
        normed_ref = res_ref / np.sqrt(var + eps) * w
        for m in range(32):
            for got, ref in ((res_out[m], res_ref), (normed[m], normed_ref)):
                err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
                assert err < 5e-3, (m, err)
            # Every rank (both cores of each chip) holds the same values.
            assert np.array_equal(res_out[m], res_out[0]), m
            assert np.array_equal(normed[m], normed[0]), m
        # Fault: the norm weight without its +1 is caught.
        bad = res_ref / np.sqrt(var + eps) * (w - 1.0)
        assert np.linalg.norm(normed[0] - bad) / np.linalg.norm(normed[0]) > 5e-2
        print("SIDE_OK")
        return
    out = np.asarray(out.astype(jnp.float32)).reshape(32, rows, hidden)
    for m in range(32):
        err = np.linalg.norm(out[m] - want) / np.linalg.norm(want)
        assert err < 5e-3, (m, err)
        assert np.array_equal(out[m], out[0]), m
    # Fault: the routed rows in q order (what the gather holds) are caught.
    q_order = np.asarray(routed, np.float32).reshape(32, 2, hidden)[np.argsort(qs)]
    bad = np.asarray(shared.astype(jnp.float32)) + q_order.reshape(rows, hidden)
    assert np.linalg.norm(bad - want) / np.linalg.norm(want) > 5e-2
    print("SIDE_OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["side"]:
        _check_side_in_process()
    elif sys.argv[1:] == ["norm_side"]:
        _check_side_in_process(next_norm=True)
    elif sys.argv[1:] == ["side_one_part"]:
        _check_side_in_process(parts=1)
