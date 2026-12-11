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
"""TPU_MINIMAX_M3_MK_BACKBONE call site (models/minimax_m3/mkb_backbone.py) on CPU: the step prologue op and the
Kernel A / EP layer op bodies trace at the served c16 per-rank shapes (8 ranks, DCP 2, fp4 caches) at the decode
buckets, and the generated jax_op signature carries one annotated operand per name.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import pytest

jax = pytest.importorskip("jax")

from vllm_torchtpu.kernels.experimental.mkb.tools import cases  # noqa: E402,I001  (sets the served env first)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import layer as ly  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402

N = 8
S, PPS, NB, H = 32, 4096, 508, 6144
OPTS = frozenset({"gate_bf16", "norank", "dsc", "wdma", "qkvn"})
F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
E4M3, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn


_MESH = []


@pytest.fixture(autouse=True)
def _tpu7x_info(monkeypatch):
    """The EP routed stage sizes its tiles from the chip (gmm_decode_stream): trace as on tpu7x."""
    from jax.experimental.pallas import tpu as pltpu

    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1))


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    if not _MESH:
        _MESH.append(jax.make_mesh((N,), ("x",)))
    return _MESH[0]


def _sds(shape, dt):
    """Per-rank shape -> the global ShapeDtypeStruct of a P('x') operand."""
    return jax.ShapeDtypeStruct((shape[0] * N, *shape[1:]) if shape else (N,), dt,
                                sharding=jax.sharding.NamedSharding(_mesh(), P("x")))


def _local(fn, mesh, nin, nout):
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=tuple(P("x") for _ in range(nin)),
                                 out_specs=tuple(P("x") for _ in range(nout)), check_vma=False))


def _meta(t):
    return dict(seq_lens=((S,), I32), block_tables=((S * PPS,), I32), query_start_loc=((S + 1,), I32),
                request_distribution=((3,), I32), positions=((t,), I32), dcp_rank=((1,), I32),
                cos_sin_cache=((8192, 64), BF16), is_padding=((t + 128,), jnp.bool_),
                kv0=((NB, 16, 4, 256), U8), idx0=((NB, 17, 4, 128), U8))


def _cfg(kind, stack=(), offsets=(), unstack=False):
    moe_kind = {"ka": None, "ep": "ep", "attn": ly.ATTN}[kind]
    un = () if not unstack else (ly.STACKED if moe_kind is None else ly.EP_STACKED)
    per, stk = ly.operand_groups(moe_kind, tuple(stack), un)
    return mb.SiteCfg(kind=kind, moe_kind=moe_kind, row0=6, axis="x", n=N, hq=8, d=128, dcp=2, sm_scale=128 ** -0.5,
                      topk=16, from_scores=tuple(sorted(dict(init_blocks=0, local_blocks=1, depth=6).items())),
                      stack=tuple(stack), per_names=per, stk_names=stk, offsets=tuple(offsets), qkvn_eps=1e-6,
                      opts=OPTS, topk_e=4, routed_scale=2.0, eps=1e-6, plus_one=False, plus_one2=False,
                      moe_offset=0 if unstack else 23, unstack=tuple(un))


PER_SHAPES = dict(tw=((128, 9216, 768), FP4), ts=((128, 72, 768), F32), ep_gate=((128, H), F32),
                  ep_bias=((128,), F32), ep_w13=((18, H, H), FP4), ep_s13=((18, 48, 1, H), F32),
                  ep_w2=((18, 3072, H), FP4), ep_s2=((18, 24, 1, H), F32), ep_rx_moves=((32,), I32),
                  qk_tab=((11, 128), F32), kv=((NB, 16, 4, 256), U8), idx=((NB, 17, 4, 128), U8),
                  sc=((NB, 8, 128), F32), o_w=((1024, H), E4M3), o_s=((H,), BF16), norm_w=((H,), F32),
                  bias=((128,), F32), s1=((768,), BF16), s2=((H,), BF16), w1=((H, 768), E4M3), w2=((384, H), E4M3),
                  nw2=((H,), F32), wq=((H, 1536), E4M3), sq=((1536,), BF16), gate_w=((128, H), BF16))
STK_SHAPES = dict(tw=((23, 128, 9216, 768), FP4), ts=((23, 128, 72, 768), F32),
                  ep_gate=((34, 128, H), F32), ep_bias=((34, 128), F32), ep_w13=((57, 18, H, H), FP4),
                  ep_s13=((57, 18, 48, 1, H), F32), ep_w2=((57, 18, 3072, H), FP4), ep_s2=((57, 18, 24, 1, H), F32),
                  ep_rx_moves=((34, 32), I32), o_w=((60, 1024, H), E4M3), o_s=((60, H), F32),
                  qk_tab=((60, 11, 128), F32), norm_w=((121, H), F32), nw2=((121, H), F32))


@pytest.mark.parametrize("t", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("kind", ["ka", "ep", "attn"])
def test_prologue_and_layer_body_trace_at_served_shapes(t, kind):
    mesh = _mesh()
    meta = _meta(t)
    pro = mb.prologue_padded(mb._prologue_fn(2, 16, 8))  # the served op's form: outputs padded to T_max
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    outs = jax.eval_shape(_local(pro, mesh, len(ins), len(mb.PLAN_OUT)), *ins)
    assert len(outs) == len(mb.PLAN_OUT)
    p = dict(zip(mb.PLAN_OUT, outs))
    tm = mb.MAX_TOKENS
    assert p["cos_sin"].shape == (tm * N, 64) and p["mask"].shape == (tm * N, 1)
    c = _cfg(kind)
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16),
                 sl=ins[0], bt=ins[1], cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update({nm: p[nm] for nm in mb.PLAN_OUT})
    args = [fixed[nm] for nm in mb.LAYER_FIXED]
    args += [_sds(*PER_SHAPES[nm]) for nm in c.per_names] + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names]
    assert len(args) == len(mb.layer_arg_names(c))
    q2, r2 = jax.eval_shape(_local(mb.layer_body(c), mesh, len(args), 2), *args)
    assert q2.shape == ((t * N, H) if kind == "attn" else (t * N, 1536)) and q2.dtype == BF16
    assert r2.shape == (t * N, H) and r2.dtype == BF16


def test_ka_body_traces_with_oproj_stack():
    mesh = _mesh()
    t = 16
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    p = dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), mesh, len(ins), len(mb.PLAN_OUT)),
                                             *ins)))
    c = _cfg("ka", stack=("o_w", "o_s"), offsets=(("o_w", 3), ("o_s", 3)))
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16),
                 sl=ins[0], bt=ins[1], cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update(p)
    args = ([fixed[nm] for nm in mb.LAYER_FIXED] + [_sds(*PER_SHAPES[nm]) for nm in c.per_names]
            + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names])
    q2, _ = jax.eval_shape(_local(mb.layer_body(c), mesh, len(args), 2), *args)
    assert q2.shape == (t * N, 1536)


@pytest.mark.parametrize("kind", ["ka", "ep", "attn"])
def test_body_traces_with_norm_stacks(kind):
    """TPU_MINIMAX_M3_NORM_STACK: q/k tables [60, 11, 128] and the 6144 norms [121, H] (rows 2 l / 2 l + 1) as
    stacked operands with (mul, add) rows."""
    mesh = _mesh()
    t = 16
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    p = dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), mesh, len(ins), len(mb.PLAN_OUT)),
                                             *ins)))
    offs = (("qk_tab", (1, 3)),) if kind == "attn" else (("qk_tab", (1, 3)), ("norm_w", (2, 7)), ("nw2", (2, 8)))
    c = _cfg(kind, stack=tuple(n for n, _ in offs), offsets=offs)
    assert not set(c.stack) & set(c.per_names)
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16),
                 sl=ins[0], bt=ins[1], cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update(p)
    args = ([fixed[nm] for nm in mb.LAYER_FIXED] + [_sds(*PER_SHAPES[nm]) for nm in c.per_names]
            + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names])
    q2, _ = jax.eval_shape(_local(mb.layer_body(c), mesh, len(args), 2), *args)
    assert q2.shape == ((t * N, H) if kind == "attn" else (t * N, 1536))


def test_norm_rows_from_norm_hoist(monkeypatch):
    import torch

    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_NORM_STACK", True, raising=False)

    def layer(i):
        m = torch.nn.Module()
        m.self_attn, m.input_layernorm, m.post_attention_layernorm = (torch.nn.Module() for _ in range(3))
        m.self_attn.__dict__[norm_hoist._ROW] = {norm_hoist.QK_TABLE: ("qk", i)}
        m.input_layernorm.__dict__[norm_hoist._ROW] = {norm_hoist._WEIGHT: ("nrm", 2 * i)}
        m.post_attention_layernorm.__dict__[norm_hoist._ROW] = {norm_hoist._WEIGHT: ("nrm", 2 * i + 1)}
        return m

    a, b = layer(30), layer(31)
    # EP layer 30 at segment row 7 (l0 = 7): rows qk 30, norm_w 61, nw2 (layer 31's input norm) 62
    offs, keys = mb._norm_rows(a, b, 7, "full")
    assert dict(offs) == dict(qk_tab=(1, 23), norm_w=(2, 47), nw2=(2, 48))
    assert keys == dict(qk_tab="qk", norm_w="nrm", nw2="nrm")
    offs2, _ = mb._norm_rows(b, layer(32), 8, "full")
    assert offs2 == offs  # affine rows: one op for the whole segment
    assert mb._norm_rows(a, b, 7, "attn")[0] == (("qk_tab", (1, 23)),)
    monkeypatch.setattr(mb.envs, "TPU_MINIMAX_M3_NORM_STACK", False, raising=False)
    assert mb._norm_rows(a, b, 7, "full") == ((), {})


def test_annotated_signature():
    import inspect

    fn = mb._annotated(("a", "b", "c"), lambda *x: x, 2)
    sig = inspect.signature(fn)
    assert list(sig.parameters) == ["a", "b", "c"]
    assert all(p.annotation is jax.Array for p in sig.parameters.values())
    assert fn(1, 2, 3) == (1, 2, 3)
    assert cases.PAGE == 128


def _body_args(c, t):
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    p = dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), _mesh(), len(ins),
                                                    len(mb.PLAN_OUT)), *ins)))
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16), sl=ins[0], bt=ins[1],
                 cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update(p)
    return ([fixed[nm] for nm in mb.LAYER_FIXED]
            + [_sds(*PER_SHAPES[nm]) for _ in range(mb._nl(c)) for nm in c.per_names]
            + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names])


@pytest.mark.parametrize("kind,row0s,qkvn", [("ka", (0, 2, 4, 6), True), ("ka", (2,), False),
                                             ("ep", (0, 2, 4, 6), True), ("ep", (4, 6), True)])
def test_group_bodies_trace(kind, row0s, qkvn):
    import dataclasses

    t = 16
    c = dataclasses.replace(_cfg(kind), row0s=row0s, qkvn=qkvn)
    args = _body_args(c, t)
    assert len(args) == len(mb.layer_arg_names(c))
    a, r = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert a.shape == ((t * N, 1536) if qkvn else (t * N, H)) and r.shape == (t * N, H)


def test_groups_c16_layout():
    S_ = mb.LayerSite
    sites = [S_(i, None, "ka" if i < 26 else "ep", 2 * (i % 4), i - 3, None, ()) for i in range(3, 60)]
    g = mb._groups(sites, set(), 4)
    spans = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in g]
    assert spans == ([(3, 3, True)] + [(i, i + 3, True) for i in range(4, 24, 4)] + [(24, 24, True), (25, 25, False),
                     (26, 27, True)] + [(i, i + 3, True) for i in range(28, 56, 4)] + [(56, 58, True), (59, 59, False)])
    # an aux hidden state read after layer 30 ends a group there
    g2 = mb._groups(sites, {31}, 4)
    assert (28, 30, True) in [(x[0][0].idx, x[0][-1].idx, x[1]) for x in g2]


def test_group_body_lists_trace():
    """group_body: the same layer body behind (fixed..., per-layer list, stack list)."""
    import dataclasses

    t = 16
    c = dataclasses.replace(_cfg("ka"), row0s=(0, 2, 4, 6), qkvn=True)
    args = _body_args(c, t)
    nf = len(mb.LAYER_FIXED)
    npl = mb._nl(c) * len(c.per_names)
    fixed, pers, stks = list(args[:nf]), args[nf:nf + npl], args[nf + npl:]
    fixed[mb.LAYER_FIXED.index("l0")] = jax.ShapeDtypeStruct((1,), I32, sharding=jax.sharding.NamedSharding(
        _mesh(), P()))
    fn = jax.jit(jax.shard_map(mb.group_body(c), mesh=_mesh(), in_specs=mb.group_specs(c),
                               out_specs=(P("x"), P("x")), check_vma=False))
    a, r = jax.eval_shape(fn, *fixed, list(pers), list(stks))
    assert a.shape == (t * N, 1536) and r.shape == (t * N, H)


@pytest.mark.parametrize("kind", ["ka", "ep"])
def test_unstacked_nl4_bodies_trace(kind):
    """TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=0: nl = 4 groups on the served per-layer tensors (layers_call unstack=)."""
    import dataclasses

    t = 16
    c = dataclasses.replace(_cfg(kind, unstack=True), row0s=(0, 2, 4, 6), qkvn=True)
    assert not set(c.stk_names) & {"tw", "ts"} and not any(x.startswith("ep_") for x in c.stk_names)
    args = _body_args(c, t)
    a, r = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert a.shape == (t * N, 1536) and r.shape == (t * N, H)


def test_replicated_oproj_per_layer_traces():
    """sp_o_proj replicate: each layer's o_proj weight is [TP, K/TP, N]; the kernel DMAs block 0 (nl = 4)."""
    import dataclasses

    t = 16
    c = dataclasses.replace(_cfg("ka", unstack=True), row0s=(0, 2, 4, 6), qkvn=True)
    args = _body_args(c, t)
    nf = len(mb.LAYER_FIXED)
    i = 0
    for li in range(4):
        for nm in c.per_names:
            if nm == "o_w":
                args[nf + i] = _sds((8, 1024, H), E4M3)
            i += 1
    a, r = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert a.shape == (t * N, 1536)


def test_segment_last_ka_only():
    """TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS: "ka" stops MKB after the last Kernel A layer (EP served)."""
    from types import SimpleNamespace as S

    sites = [S(idx=i, kind="ka") for i in range(3, 26)] + [S(idx=i, kind="ep") for i in range(26, 60)]
    assert mb._segment_last(sites, "all") == -1
    assert mb._segment_last(sites, "ka") == 25
    assert mb._segment_last(sites[:23], "ka") == -1  # nothing after the KA segment: the full plan
    with pytest.raises(RuntimeError, match="one of"):
        mb._segment_last(sites, "ep")
    groups = mb._groups([s for s in sites if s.idx <= 25], set(), 4)
    assert groups[-1] == ((sites[22],), False)  # layer 25 alone, qkvn=False: (hidden, residual) to the served 26


# ------------------------------------------------------------------ TPU_MINIMAX_M3_MK_BACKBONE_DENSE (layers 0-2)
import dataclasses  # noqa: E402

DENSE_SHAPES = dict(PER_SHAPES, w1=((H, 3072), E4M3), s1=((3072,), BF16), w2=((1536, H), E4M3), s2=((H,), BF16))
SWIGLU = (7.0, 1.702, 1.0)


def _dense_cfg(stack=(), offsets=(), row0s=(0, 2, 4)):
    from vllm_torchtpu.kernels.experimental.mkb import dense_chain

    per, stk = ly.operand_groups(ly.DENSE, tuple(stack))
    tab = tuple(tuple(int(x) for x in r) for r in dense_chain.hier_table(N))
    return mb.SiteCfg(kind="dense", moe_kind=ly.DENSE, row0=row0s[0], axis="x", n=N, hq=8, d=128, dcp=2,
                      sm_scale=128 ** -0.5, topk=16,
                      from_scores=tuple(sorted(dict(init_blocks=0, local_blocks=1, depth=6).items())),
                      stack=tuple(stack), per_names=per, stk_names=stk, offsets=tuple(offsets), qkvn_eps=1e-6,
                      opts=frozenset(), topk_e=0, routed_scale=1.0, eps=1e-6, plus_one=False, plus_one2=False,
                      moe_offset=0, row0s=row0s, qkvn=True, swiglu=SWIGLU, ar_tab=tab)


def _dense_args(c, t):
    args = _body_args(dataclasses.replace(c, per_names=(), stk_names=()), t)
    return (args + [_sds(*DENSE_SHAPES[nm]) for _ in range(mb._nl(c)) for nm in c.per_names]
            + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names])


@pytest.fixture
def _dash_ar(monkeypatch):
    """The c16 dash env's all-reduce settings (flat below 24 rows, hier full from 24)."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_chain

    for k, v in dense_chain.AR_ENV.items():
        monkeypatch.setenv(k, v)


@pytest.mark.parametrize("t", [4, 8, 16, 24, 32])
@pytest.mark.parametrize("nstack", [False, True])
def test_dense_group_body_traces(t, nstack, _dash_ar):
    """The dense layers 0-2 as one layers_call(moe=DENSE) group (qkvn: layer 3's qkv), at every c16 decode bucket,
    on per-layer norms and on the NORM_STACK rows (qk 1 l, norm_w 2 l + 1, nw2 2 (l + 1))."""
    offs = (("qk_tab", (1, 0)), ("norm_w", (2, 1)), ("nw2", (2, 2))) if nstack else ()
    c = _dense_cfg(stack=tuple(n for n, _ in offs), offsets=offs)
    args = _dense_args(c, t)
    assert len(args) == len(mb.layer_arg_names(c))
    jx = jax.make_jaxpr(_local(mb.layer_body(c), _mesh(), len(args), 2))(*args)
    assert "mkb_layers_dense-l3" in str(jx)
    a, r = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert a.shape == (t * N, 1536) and r.shape == (t * N, H) and a.dtype == BF16


def test_dense_group_body_list_form(_dash_ar):
    """group_body: the dense group behind (fixed..., per-layer list, stack list), nl = 1 and nl = 2."""
    for row0s in ((4,), (0, 2)):
        c = _dense_cfg(row0s=row0s)
        args = _dense_args(c, 16)
        nf = len(mb.LAYER_FIXED)
        npl = mb._nl(c) * len(c.per_names)
        fixed, pers, stks = list(args[:nf]), args[nf:nf + npl], args[nf + npl:]
        fixed[mb.LAYER_FIXED.index("l0")] = jax.ShapeDtypeStruct((1,), I32, sharding=jax.sharding.NamedSharding(
            _mesh(), P()))
        fn = jax.jit(jax.shard_map(mb.group_body(c), mesh=_mesh(), in_specs=mb.group_specs(c),
                                   out_specs=(P("x"), P("x")), check_vma=False))
        a, r = jax.eval_shape(fn, *fixed, list(pers), list(stks))
        assert a.shape == (16 * N, 1536) and r.shape == (16 * N, H)


def test_dense_hier_needs_table(_dash_ar):
    c = dataclasses.replace(_dense_cfg(), ar_tab=())
    args = _dense_args(c, 24)
    with pytest.raises(RuntimeError, match="no hier layout table"):
        jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)


def test_groups_with_dense_sites():
    """Dense 0-2 in one qkvn call (layer 3's front in-kernel), then the unchanged KA / EP layout."""
    S_ = mb.LayerSite
    kind = lambda i: "dense" if i < 3 else "ka" if i < 26 else "ep"  # noqa: E731
    sites = [S_(i, None, kind(i), 2 * (i % 4), i, None, ()) for i in range(60)]
    spans = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in mb._groups(sites, set(), 4)]
    ref = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in mb._groups(sites[3:], set(), 4)]
    assert spans == [(0, 2, True)] + ref
    assert ref[0] == (3, 3, True)
    # an aux hidden state read at layer 2's input ends the dense group after layer 1 (both calls qkvn)
    spans2 = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in mb._groups(sites, {2}, 4)]
    assert spans2[:2] == [(0, 1, True), (2, 2, True)]
    # NL = 2: (0, 1) then (2,), never qkvn=False in the dense segment
    spans3 = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in mb._groups(sites, set(), 2)]
    assert spans3[:2] == [(0, 1, True), (2, 2, True)]
    # NL = 8: still at most 3 dense layers per call
    assert mb._groups(sites, set(), 8)[0][0][-1].idx == 2
    # SEGMENTS=ka with dense: MKB 0..25, layer 25 alone qkvn=False
    last = mb._segment_last(sites, "ka")
    assert last == 25
    g = mb._groups([s for s in sites if s.idx <= last], set(), 4)
    assert g[0][0][-1].idx == 2 and g[0][1] and g[-1] == ((sites[25],), False)


_DASH = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1",
         "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824", "TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS": "32",
         "TPU_MINIMAX_M3_MEGA_MOE_OPTS": "gate_bf16+norank+dsc+wdma+qkvn", "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
         "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64", "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "24",
         "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full", "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64"}


def test_dense_env_refusals():
    assert mb.env_refusals(_DASH) == []
    on = dict(_DASH, TPU_MINIMAX_M3_MK_BACKBONE_DENSE="1")
    assert mb.env_refusals(on) == []
    assert mb.env_refusals(dict(on, TPU_MINIMAX_M3_MK_BACKBONE_SEGMENTS="ka")) == []
    assert mb.env_refusals(dict(on, TPU_MINIMAX_M3_MK_BACKBONE_DENSE="0")) == []
    bad = mb.env_refusals(dict(on, TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS="32"))
    assert any("no in-kernel dense all-reduce at T 32" in b for b in bad), bad
    bad = mb.env_refusals(dict(on, TPU_TP_QAR_MIN_TOKENS="16"))
    assert any("at T 16" in b and "qar" in b for b in bad), bad
    bad = mb.env_refusals(dict(on, TPU_MINIMAX_M3_FUSED_RESIDUAL_AR="1"))
    assert any("FUSED_RESIDUAL_AR" in b for b in bad), bad
    bad = mb.env_refusals(dict(on, TPU_MINIMAX_M3_MK_BACKBONE_MODE="attn"))
    assert any("DENSE needs TPU_MINIMAX_M3_MK_BACKBONE_MODE=full" in b for b in bad), bad
    # the RH / qar items only matter with the dense flag on
    assert mb.env_refusals(dict(_DASH, TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS="32")) == []


def test_step_tally_finds_plan_on_inner_model(monkeypatch):
    """The runner passes its top-level model; the plan sits on the inner MiniMaxM3Model (plan_holder)."""
    import torch

    inner = torch.nn.Module()
    setattr(inner, mb.PLAN_ATTR, object())
    outer = torch.nn.Module()
    outer.model = inner
    assert mb.plan_holder(outer) is inner and mb.plan_holder(inner) is inner
    monkeypatch.setattr(mb, "plan_of", lambda m: object() if m is inner else None)
    monkeypatch.setattr(mb, "applies", lambda m, t: m is inner and t <= 32)
    mb._TALLY.update(mkb={}, served={}, n=0)
    for t in (8, 16, 64):
        mb.tally(outer, t)
    assert mb._TALLY["mkb"] == {8: 1, 16: 1} and mb._TALLY["served"] == {64: 1} and mb._TALLY["n"] == 3
