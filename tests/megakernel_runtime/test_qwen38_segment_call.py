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
"""The composed Qwen3.8 segment call (pool gather -> kernel -> scatter) on CPU.

Real per-rank GDN shapes (2 k-heads, 6 v-heads, 128x128 state) at R=2 and the
real pool byte layout. The residual must match `segment_reference` fed with the
pool's states, and every verify token's GDN checkpoint must land in its block.
Run: JAX_PLATFORMS=cpu PYTHONPATH=src pytest --noconftest <this file>
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
import types

try:
    import vllm.envs  # noqa: F401
except ImportError:
    _vllm = types.ModuleType("vllm")
    _envs = types.ModuleType("vllm.envs")
    _envs.VLLM_KV_CACHE_LAYOUT = "NHD"
    _vllm.envs = _envs
    sys.modules.setdefault("vllm", _vllm)
    sys.modules.setdefault("vllm.envs", _envs)

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.megakernel import kernel  # noqa: E402
from vllm_torchtpu.megakernel.exec_spec import ExecSpec, Tiles  # noqa: E402
from vllm_torchtpu.megakernel.models import qwen38  # noqa: E402
from vllm_torchtpu.megakernel.models.qwen38_inputs import (  # noqa: E402
    pack_segment,
    random_segment_inputs,
)
from vllm_torchtpu.megakernel.models.qwen38_reference import (
    segment_reference,  # noqa: E402
)
from vllm_torchtpu.megakernel_runtime import qwen38_gdn_state as gs  # noqa: E402
from vllm_torchtpu.megakernel_runtime.qwen38_segment_call import (  # noqa: E402
    T_VERIFY,
    build_segment_call,
    gdn_prep,
    prep_rows,
)

_spec = importlib.util.spec_from_file_location(
    "gdn_state_test",
    os.path.join(os.path.dirname(__file__), "test_qwen38_gdn_state.py"),
)
_gst = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gst)

import pytest  # noqa: E402

R, NS = 2, 2
B = NS * T_VERIFY
NMB = 1 + 3 * NS * T_VERIFY  # block 0 = null; up to 3 GDN layers
G = qwen38.TINY
TILES = Tiles(bank=1 << 20, nbd=10, nbe=8, ebank=512 << 10, vmem_mib=64)


def _blocks(NL):
    """ckpt [NL, NS, T] distinct per (layer, request, token); reads at offset 2."""
    ck = 1 + np.arange(NL * NS * T_VERIFY, dtype=np.int32).reshape(NL, NS, T_VERIFY)
    off = np.zeros((NL, NMB), np.int32)
    for ln in range(NL):
        for s in range(NS):
            off[ln, ck[ln, s, 0]] = 2
    return ck, off


@pytest.mark.parametrize(
    "L,head,pool_gdn,kb,flat_smalls,stacked",
    [
        (4, False, False, 128, False, False),
        (4, False, True, 128, False, False),
        (2, True, True, 128, False, False),
        (4, False, True, 512, False, False),
        (2, True, True, 512, False, False),
        (4, False, True, 128, True, False),
        (2, True, True, 128, True, False),
        (4, False, True, 128, False, True),
        (2, True, True, 128, False, True),
    ],
)
def test_segment_call_matches_reference_and_writes_checkpoints(
    L, head, pool_gdn, kb, flat_smalls, stacked
):
    """`stacked` (VLLM_TPU_MK_STACKED_MAMBA_OPERANDS): the GDN metadata as the
    staged walk's stacks at static rows, among unused rows; the runner's one
    read-offset table. The call must also equal the per-layer operands' bitwise."""
    POOL_SHAPE = (NMB * (512 // kb), kb, 1, 4, 256)  # served: 128- or 512-row blocks
    NL = L if head else L - 1
    rng = np.random.default_rng(0)
    ck, off = _blocks(NL)
    raws = []
    for _ in range(R):
        raw = np.zeros(POOL_SHAPE, np.uint8)
        for m in range(1, NMB):
            _gst.ref_write(
                raw,
                m,
                rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05,
                rng.standard_normal((3, 1280)).astype(np.float32) * 0.05,
            )
        raws.append(raw)
    ex = ExecSpec(R=R, B=B, T=T_VERIFY, ctx=128, interpret=True, tiles=TILES)
    spec = qwen38.segment_spec(G, R, L=L, head=head)
    inp = random_segment_inputs(jax.random.PRNGKey(5), G, ex, L, gain=0.25, head=head)

    # The reference reads the same initial states the kernel gathers.
    conv0 = np.zeros((R, NL, NS, 3, 1280), np.float32)
    rec0 = np.zeros((R, NL, NS, 6, 128, 128), np.float32)
    for r in range(R):
        for ln in range(NL):
            for s in range(NS):
                ssm, conv = _gst.ref_read(raws[r], ck[ln, s, 2])
                rec0[r, ln, s], conv0[r, ln, s] = ssm, conv
    inp.st_l = {
        "conv": jnp.asarray(conv0),
        "rec": jnp.asarray(rec0).astype(jnp.bfloat16),
    }
    ref, ref_states = segment_reference(
        G, ex, inp.x, inp.hc, inp.w_l, inp.st_l, inp.attn, inp.o_proj, L=L, head=head
    )

    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    w_mk, _, _ = pack_segment(spec, G, ex, inp, head=head)
    spec = qwen38.segment_spec(G, R, L=L, head=head, pool_gdn=pool_gdn)
    flat = []
    for name in kernel.build(spec, ex)[1]["plan"].w_names:
        v = w_mk[name]
        flat.extend(v if isinstance(v, tuple) else (v,))
    flat = [kernel.fold(x) for x in flat]
    if flat_smalls:
        # The packer's `boundary` layout: "smalls" as [L * S / 128, 128] per rank and
        # the expert scales as [L * EW, 1, X].
        names = [
            n
            for n in kernel.build(spec, ex)[1]["plan"].w_names
            for _ in range(len(w_mk[n]) if isinstance(w_mk[n], tuple) else 1)
        ]
        k = names.index("smalls")
        if not head:  # a head group's smalls stay [L, 1, S] (`smalls_flat`)
            flat[k] = flat[k].reshape(-1, 128)
        k = names.index("es")
        flat[k] = flat[k].reshape(-1, *flat[k].shape[-2:])
    flat = [jax.device_put(x, tp) for x in flat]
    hidden = jax.device_put(jnp.tile(inp.x, (R, 1)), tp)
    attn = jax.device_put(inp.attn.reshape(R * B, -1), tp)
    pool = jax.device_put(jnp.concatenate([_gst._to_pool(r) for r in raws], axis=0), tp)
    meta = []
    for ln in range(NL):
        meta += [
            jnp.asarray(ck[ln, :, 0]),  # state ids
            jnp.asarray(off[ln]),
            jnp.asarray(ck[ln]),
            jnp.arange(NS + 1, dtype=jnp.int32) * T_VERIFY,
            jnp.full((NS,), 100, jnp.int32),
        ]
    stack_rows = None
    if stacked:
        # Every layer's read ids in one table (the ids are distinct across layers).
        shared_off = jnp.asarray(off.max(axis=0))
        meta = [shared_off if k % 5 == 1 else m for k, m in enumerate(meta)]
        stack_rows = tuple(int(r) for r in rng.permutation(NL + 2)[:NL])
        st_stack = np.full((NL + 2, NS), 7, np.int32)
        ck_stack = np.full((NL + 2, NS, T_VERIFY), 7, np.int32)
        for ln, r in enumerate(stack_rows):
            st_stack[r], ck_stack[r] = ck[ln, :, 0], ck[ln]
        meta_s = [jnp.asarray(st_stack), shared_off, jnp.asarray(ck_stack), *meta[3:5]]
    meta = [jax.device_put(m, rep) for m in meta]

    layout = gs.Qwen38GdnPoolLayout(pool_shape=POOL_SHAPE, pool_dtype="float8_e4m3fn")
    lead = (hidden,) if head else (hidden, attn)
    # Through the fixed-arity wrapper the TPU bridge needs (no *args signature).
    from vllm_torchtpu.megakernel_runtime.exported_bridge import make_typed_step_wrapper

    def run(meta, rows, pre_rows=None, row_io=False, tiles=TILES):
        fn, in_specs, out_specs, donate = build_segment_call(
            mesh,
            G,
            L,
            B,
            layout,
            interpret=True,
            tiles=tiles,
            head=head,
            pool_gdn=pool_gdn,
            flat_smalls=flat_smalls,
            stack_rows=rows,
            pre_rows=pre_rows,
            row_io=row_io,
        )
        assert len(in_specs) == len(lead) + len(flat) + 1 + len(meta)
        assert donate == (len(lead) + len(flat),)
        typed = make_typed_step_wrapper(
            "seg_call_test", fn, len(in_specs), len(out_specs)
        )
        return jax.jit(typed)(*lead, *flat, pool, *meta)

    res, new_pool = run(meta, None)
    # `row_io`: hidden in and residual out at B rows, no pad / crop around the kernel.
    # With `io_chunk` too: the residual load in row chunks, one past the B rows.
    for tiles in (TILES, dataclasses.replace(TILES, io_chunk=B)):
        res_io, pool_io = run(meta, None, row_io=True, tiles=tiles)
        np.testing.assert_array_equal(np.asarray(res_io), np.asarray(res))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(pool_io, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(new_pool, jnp.uint8)),
        )
    if stacked:
        # The stacks at static rows, and gdn_prep's block ids shared with another
        # call (this call's layers are rows 1 .. NL of them).
        groups = ((NL + 1,), stack_rows)
        pre = gdn_prep(meta_s, NS, groups)
        for io, rows, pre_rows in (
            (meta_s, stack_rows, None),
            (pre, None, prep_rows(groups)[1]),
        ):
            res_s, pool_s = run([jax.device_put(m, rep) for m in io], rows, pre_rows)
            np.testing.assert_array_equal(np.asarray(res_s), np.asarray(res))
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(pool_s, jnp.uint8)),
                np.asarray(jax.lax.bitcast_convert_type(new_pool, jnp.uint8)),
            )

    res0 = np.asarray(res.reshape(R, B, -1)[0], np.float32)
    refn = np.asarray(ref, np.float32)
    scale = float(np.abs(refn).mean())
    assert float(np.std(refn - np.asarray(inp.x, np.float32))) > 0.05
    assert float(np.abs(res0 - refn).mean()) < 1e-2 * scale

    new_raw = np.asarray(jax.lax.bitcast_convert_type(new_pool, jnp.uint8)).reshape(
        R, *POOL_SHAPE
    )
    for ln in range(NL):
        rec_ck = np.asarray(ref_states[ln]["rec_ckpt"], np.float32).reshape(
            R, NS, T_VERIFY, 6, 128, 128
        )
        for r in range(R):
            for s in range(NS):
                for t in range(T_VERIFY):
                    ssm, _ = _gst.ref_read(new_raw[r], ck[ln, s, t])
                    np.testing.assert_allclose(
                        ssm,
                        rec_ck[r, s, t],
                        atol=2e-2,
                        rtol=2e-2,
                        err_msg=f"layer {ln} rank {r} req {s} token {t}",
                    )


def _ckpt_write_inputs(L, head, kb):
    """Segment-call operands with random pool states (block 0 = null, never written)."""
    POOL_SHAPE = (NMB * (512 // kb), kb, 1, 4, 256)
    NL = L if head else L - 1
    rng = np.random.default_rng(4)
    ck, off = _blocks(NL)
    ck[0, 1, 3] = 0  # a checkpoint addressed to the null block is not written
    raws = []
    for _ in range(R):
        raw = rng.integers(0, 120, POOL_SHAPE, dtype=np.uint8)  # finite FP8 bytes
        for m in range(1, NMB):
            _gst.ref_write(
                raw,
                m,
                rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05,
                rng.standard_normal((3, 1280)).astype(np.float32) * 0.05,
            )
        raws.append(raw)
    ex = ExecSpec(R=R, B=B, T=T_VERIFY, ctx=128, interpret=True, tiles=TILES)
    inp = random_segment_inputs(jax.random.PRNGKey(7), G, ex, L, gain=0.25, head=head)
    spec = qwen38.segment_spec(G, R, L=L, head=head)
    w_mk, _, _ = pack_segment(spec, G, ex, inp, head=head)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    flat = []
    for name in kernel.build(qwen38.segment_spec(G, R, L=L, head=head, pool_gdn=True), ex)[1][
        "plan"
    ].w_names:
        v = w_mk[name]
        flat.extend(v if isinstance(v, tuple) else (v,))
    flat = [jax.device_put(kernel.fold(x), tp) for x in flat]
    lead = (jax.device_put(jnp.tile(inp.x, (R, 1)), tp),)
    if not head:
        lead += (jax.device_put(inp.attn.reshape(R * B, -1), tp),)
    pool = jnp.concatenate([_gst._to_pool(r) for r in raws], axis=0)
    meta = []
    for ln in range(NL):
        meta += [
            jnp.asarray(ck[ln, :, 0]),
            jnp.asarray(off[ln]),
            jnp.asarray(ck[ln]),
            jnp.arange(NS + 1, dtype=jnp.int32) * T_VERIFY,
            jnp.full((NS,), 100, jnp.int32),
        ]
    layout = gs.Qwen38GdnPoolLayout(pool_shape=POOL_SHAPE, pool_dtype="float8_e4m3fn")
    return mesh, layout, lead, flat, pool, [jax.device_put(m, rep) for m in meta], tp


def _ckpt_write_run(L, head, kb, ckpt_write):
    mesh, layout, lead, flat, pool, meta, tp = _ckpt_write_inputs(L, head, kb)
    fn, in_specs, out_specs, donate = build_segment_call(
        mesh, G, L, B, layout, interpret=True, tiles=TILES, head=head, ckpt_write=ckpt_write
    )
    res, new_pool = jax.jit(fn)(*lead, *flat, jax.device_put(pool, tp), *meta)
    raw = np.asarray(jax.lax.bitcast_convert_type(new_pool, jnp.uint8))
    return np.asarray(res), raw, np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8))


@pytest.mark.parametrize(
    "L,head,kb", [(2, True, 128), (4, False, 128), (2, True, 512), (4, False, 512)]
)
def test_in_kernel_ckpt_writes_match_the_scatter(L, head, kb):
    """VLLM_TPU_MK_GDN_CKPT_WRITE: the kernel's own checkpoint writes leave the pool
    bytes of kernel + `scatter_gdn_ckpts_fast`, written rows and untouched rows alike,
    and the residual is unchanged."""
    res0, pool0, before = _ckpt_write_run(L, head, kb, False)
    res1, pool1, _ = _ckpt_write_run(L, head, kb, True)
    assert (pool0 != before).any()
    np.testing.assert_array_equal(res1, res0)
    np.testing.assert_array_equal(pool1, pool0)


def test_in_kernel_ckpt_write_check_catches_a_wrong_write_block(monkeypatch):
    """Positive control: checkpoints t = 0 and 1 written to each other's block."""
    from vllm_torchtpu.megakernel_runtime import qwen38_segment_call as sc

    _, pool0, _ = _ckpt_write_run(2, True, 128, False)
    real = sc.gdn_blocks

    def swapped(*a, **k):
        rb, wb, hi = real(*a, **k)
        return rb, wb[..., jnp.array([1, 0, 2, 3])], hi

    monkeypatch.setattr(sc, "gdn_blocks", swapped)
    _, pool1, _ = _ckpt_write_run(2, True, 128, True)
    assert (pool1 != pool0).any()
