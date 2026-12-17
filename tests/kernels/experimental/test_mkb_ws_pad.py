# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_PAD numerics (c16 T24 on the T32 program), CPU interpret mode, 8 ranks (c32 env: DCP 2,
4 lanes, fp4 caches), on the served T24 mb operands (cu_q_lens ends at 24: rows 24..31 of the padded step are
padding rows):

  1. the padded T32 MKB split attention (mkb_attn_split on the rows the model's pad op gives, sliced back to 24 rows)
     equals the SERVED T24 attention: o_proj partial xa (bound: the CPU interpreter's dot order, as
     test_mkb_c32_split) and the three caches bitwise -> padding rows write no KV / index / scale entry;
  2. the padded rows' content does not matter: zeros (the pad op) vs real data in rows 24..31 give the same first 24
     rows and caches bitwise, through one c32 layer + the EP MoE block with qkvn (ws_mb.ws_seq at NL 1: the stages
     the whole-step program chains), and the same with Kernel A's valid mask (TPU_MKB_WS_VALID_MASK form:
     valid = 24, skip_padded).
The whole-step program itself does not run in this jax's Pallas interpreter (test_mkb_ws_period xfail); its T32
bits vs the layer chain are TPU-proven (M1), and the exos kit (ws_pad vs ws_padg vs ws_pad_vm) re-checks them on
the padded rows. Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import functools
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: E402,I001
from vllm_torchtpu.kernels.experimental.mkb import ws_mb, ws_pad_mb  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb.tools import harness  # noqa: E402

N, SRC = 8, 24
CTX = (2000, 30000)


def _sibling(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _sibling("test_mkb_c32_split")  # its served reference (_served) and comparison (_compare, xa ulp bound)
served_interp = S.served_interp
_bits = S._bits


def _mesh():
    return Mesh(np.array(jax.devices()[:N]), ("x",))


def _run(case, mesh, ops, fn, nout):
    names = case.names()
    f = jax.shard_map(lambda *a: fn(dict(zip(names, a))), mesh=mesh, in_specs=tuple(harness.specs(case)),
                      out_specs=(P("x"),) * nout, check_vma=False)
    return jax.jit(f)(*[ops[n] for n in names])


def test_pad24_attention_equals_served_t24(served_interp):
    cfg = C.served(layers=1, interpret=True, ctx=CTX)
    mesh = _mesh()
    case = M.served_c32(SRC, cfg)  # the T24 operands (served T24 step)
    ops = dict(zip(case.names(), harness.Pool(mesh, seed=0).args(case)))
    want = S._served(cfg, mesh, case, ops)
    sn = C._scale_name(cfg, 0)

    def mkb(o):
        r = M.mkb_attn_split(ws_pad_mb.padded(o), cfg)
        return r["xa"][:SRC], r["kv_00"], r["idx_00"], r[sn]

    xa, kv, idx, sc = _run(case, mesh, ops, mkb, 4)
    got = dict(xa=np.asarray(xa).reshape(N, SRC, -1), kv_00=kv, idx_00=idx, sc=sc)
    assert np.abs(np.asarray(want["xa"], np.float32)).max() > 0
    bad = S._compare(want, got, keys=("kv_00", "idx_00", "sc", "xa"))
    assert not bad, bad
    # the caches did change (the 24 real rows were written)
    assert not np.array_equal(_bits(np.asarray(ops["kv_00"])), _bits(np.asarray(kv)))


@pytest.mark.parametrize("valid_mask", [False, True])
def test_pad24_rows_do_not_matter(served_interp, monkeypatch, valid_mask):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer

    monkeypatch.setattr(ws_mb.B, "F_EP", 512)  # reduced, as test_mkb_ws_period (H 1024 = 2F)
    if valid_mask:  # Kernel A's mask from the step's real rows (ws_period.valid_mask, cu_q_lens[-1] = 24)
        monkeypatch.setattr(ep_layer, "ep_moe", functools.partial(ep_layer.ep_moe, valid=SRC))
    cfg = C.served(layers=1, interpret=True, ctx=CTX, h=1024, is_=128)
    mesh = _mesh()
    case = ws_mb.ws_seq(SRC, cfg, nl=1)
    ops = dict(zip(case.names(), harness.Pool(mesh, seed=0).args(case)))
    sn = C._scale_name(ws_mb._cfg(cfg), 0)
    keys = ("qkv", "residual", sn, "kv_00", "idx_00")

    def run(fill):
        def fn(o):
            r = ws_mb.ws_seq_fn(ws_pad_mb.padded(o, fill), cfg=case.cfg, nl=1)
            return tuple(r[k][:SRC] if k in ("qkv", "residual") else r[k] for k in keys)
        return [np.asarray(x) for x in _run(case, mesh, ops, fn, len(keys))]

    zero, fill = run(False), run(True)
    assert np.isfinite(zero[0].astype(np.float32)).all() and np.abs(zero[1].astype(np.float32)).max() > 0
    for k, a, b in zip(keys, zero, fill):
        assert np.array_equal(_bits(a), _bits(b)), k
