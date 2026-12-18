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

import dataclasses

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
                  qk_tab=((60, 11, 128), F32), norm_w=((121, H), F32), nw2=((121, H), F32),
                  kv=((60, NB, 16, 4, 256), U8), idx=((60, NB, 17, 4, 128), U8), sc=((15, NB, 8, 128), F32))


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


@pytest.mark.parametrize("kind", ["ka", "ep"])
def test_body_traces_with_small_stacks(kind):
    """TPU_MINIMAX_M3_MK_SMALL_STACKS: o_s / s1 / s2 read from f32 [L, N] stacks (o_w / w1 / w2 per layer)."""
    mesh = _mesh()
    t = 16
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    p = dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), mesh, len(ins), len(mb.PLAN_OUT)),
                                             *ins)))
    off = 0 if kind == "ka" else 23
    c = _cfg(kind, stack=("o_s", "s1", "s2"), offsets=(("o_s", off), ("s1", off), ("s2", off)))
    assert {"o_s", "s1", "s2"} <= set(c.stk_names) and not {"o_s", "s1", "s2"} & set(c.per_names)
    assert {"o_w", "w1", "w2"} <= set(c.per_names)
    stk = dict(STK_SHAPES, o_s=((57, H), F32), s1=((57, 768), F32), s2=((57, H), F32))
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16),
                 sl=ins[0], bt=ins[1], cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update(p)
    args = ([fixed[nm] for nm in mb.LAYER_FIXED] + [_sds(*PER_SHAPES[nm]) for nm in c.per_names]
            + [_sds(*stk[nm]) for nm in c.stk_names])
    q2, r2 = jax.eval_shape(_local(mb.layer_body(c), mesh, len(args), 2), *args)
    assert q2.shape == (t * N, 1536) and r2.shape == (t * N, H)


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


def _spans(g):
    return [(x[0][0].idx, x[0][-1].idx, x[1]) for x in g]


def test_groups_nl_ep_merges_ep_segment():
    """TPU_MINIMAX_M3_MK_BACKBONE_NL_EP: EP groups of up to nl_ep layers, no id alignment, split at aux layers and
    before the segment's last layer; Kernel A groups unchanged."""
    S_ = mb.LayerSite
    sites = [S_(i, None, "ka" if i < 26 else "ep", 2 * (i % 4), i - 3, None, ()) for i in range(3, 60)]
    ka = [x for x in _spans(mb._groups(sites, {18, 46}, 4)) if x[0] < 26]
    g = _spans(mb._groups(sites, {18, 46}, 4, nl_ep=32))
    assert [x for x in g if x[0] < 26] == ka
    assert [x for x in g if x[0] >= 26] == [(26, 45, True), (46, 58, True), (59, 59, False)]
    assert [x for x in _spans(mb._groups(sites, set(), 4, nl_ep=32)) if x[0] >= 26] == [
        (26, 57, True), (58, 58, True), (59, 59, False)]
    assert [x for x in _spans(mb._groups(sites, {46}, 4, nl_ep=8)) if x[0] >= 26] == [
        (26, 33, True), (34, 41, True), (42, 45, True), (46, 53, True), (54, 58, True), (59, 59, False)]
    # nl_ep = 0 is today's grouping
    assert _spans(mb._groups(sites, {18, 46}, 4, nl_ep=0)) == _spans(mb._groups(sites, {18, 46}, 4))


def test_nl_ep_env_default(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_NL_EP", raising=False)
    assert envs.TPU_MINIMAX_M3_MK_BACKBONE_NL_EP == 0
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_NL_EP", "32")
    assert envs.TPU_MINIMAX_M3_MK_BACKBONE_NL_EP == 32


@pytest.mark.parametrize("n", [13, 20])
def test_long_ep_group_body_traces(n):
    """An unaligned EP group of n layers (the c16 NL_EP=32 groups 46-58 / 26-45) traces with n per-layer sets."""
    import dataclasses

    t = 16
    c = dataclasses.replace(_cfg("ep"), row0s=tuple(2 * ((26 + i) % 4) for i in range(n)), qkvn=True)
    args = _body_args(c, t)
    assert len(args) == len(mb.layer_arg_names(c))
    a, r = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert a.shape == (t * N, 1536) and r.shape == (t * N, H)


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


KV_OFFS = (("kv", 7), ("idx", 7), ("sc", (1, 7, 4)))


@pytest.mark.parametrize("kind", ["ka", "ep", "attn"])
def test_body_traces_with_kv_stacks(kind):
    """TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: kv / idx / sc as the layer-major stacks (no per-layer cache operands)."""
    mesh = _mesh()
    t = 16
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    p = dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), mesh, len(ins), len(mb.PLAN_OUT)),
                                             *ins)))
    c = _cfg(kind, stack=("kv", "idx", "sc"), offsets=KV_OFFS)
    assert not {"kv", "idx", "sc"} & set(c.per_names) and {"kv", "idx", "sc"} <= set(c.stk_names)
    fixed = dict(l0=_sds((1,), I32), qkv=_sds((t, 1536), BF16), res=_sds((t, H), BF16),
                 sl=ins[0], bt=ins[1], cu=ins[2], dr=ins[5], hadamard=_sds((128, 128), BF16))
    fixed.update(p)
    args = ([fixed[nm] for nm in mb.LAYER_FIXED] + [_sds(*PER_SHAPES[nm]) for nm in c.per_names]
            + [_sds(*STK_SHAPES[nm]) for nm in c.stk_names])
    q2, r2 = jax.eval_shape(_local(mb.layer_body(c), mesh, len(args), 2), *args)
    assert q2.shape == ((t * N, H) if kind == "attn" else (t * N, 1536)) and r2.shape == (t * N, H)


@pytest.mark.parametrize("kind", ["ka", "ep"])
def test_group_body_traces_with_kv_stacks(kind):
    """nl = 4 group on the restacked layout with the KV stacks: 3 x nl fewer per-layer operands."""
    t = 16
    c0 = dataclasses.replace(_cfg(kind), row0s=(0, 2, 4, 6), qkvn=True)
    c = dataclasses.replace(_cfg(kind, stack=("kv", "idx", "sc"), offsets=KV_OFFS), row0s=(0, 2, 4, 6), qkvn=True)
    assert len(mb.layer_arg_names(c)) == len(mb.layer_arg_names(c0)) - 4 * 3 + 3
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


def test_kv_rows_offsets(monkeypatch):
    import torch

    from vllm_torchtpu import envs

    class _C:
        def __init__(self, x):
            self.kv_cache = x

    class _A:
        scale_row0 = 4
        kv_cache = _C(torch.empty((60, 2, 16, 4, 256), dtype=torch.uint8))
        index_cache = _C(torch.empty((60, 2, 17, 4, 128), dtype=torch.uint8))
        scale_cache = _C(torch.empty((15, 2, 8, 128), dtype=torch.float32))

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", False, raising=False)
    assert mb._kv_rows(_A, 10, 3) == ()
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", True, raising=False)
    assert mb._kv_rows(_A, 10, 3) == (("kv", 7), ("idx", 7), ("sc", (1, 7, 4)))

    class _B(_A):
        kv_cache = _C(torch.empty((2, 16, 4, 256), dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="not layer-major stacks"):
        mb._kv_rows(_B, 10, 3)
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


def test_plan_call_sites_use_plan_fields():
    """Every Plan(...) call in mkb_backbone passes only declared fields (a merge once left `last` outside Plan, so the
    full-mode arm raised TypeError on TPU while every body trace still passed)."""
    import ast
    import inspect

    fields = {f.name for f in dataclasses.fields(mb.Plan)}
    calls = [n for n in ast.walk(ast.parse(inspect.getsource(mb)))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "Plan"]
    assert len(calls) >= 3
    for n in calls:
        assert {k.arg for k in n.keywords} <= fields, (n.lineno, {k.arg for k in n.keywords} - fields)


def test_plan_last_field():
    """SEGMENTS=ka: arm passes last= (full mode); the default -1 runs the whole plan."""
    kw = dict(first=0, sites=[], mesh=None, axis="x", n=8, mode="full", stack=())
    assert mb.Plan(**kw).last == -1
    assert mb.Plan(**kw, last=25).last == 25


@pytest.fixture
def c4_env(monkeypatch):
    """The c4 dash's attention env (mkb/c4_chain.py C4_ENV / C4_UNSET): no cs, pv1/g32, 256-page indexer groups."""
    from vllm_torchtpu.kernels.experimental.mkb import c4_chain

    for k, v in c4_chain.C4_ENV.items():
        monkeypatch.setenv(k, v)
    for k in c4_chain.C4_UNSET:
        monkeypatch.delenv(k, raising=False)
    yield monkeypatch


def _plan_out(t):
    meta = _meta(t)
    ins = [_sds(*meta[nm]) for nm in mb.META_IN]
    return dict(zip(mb.PLAN_OUT, jax.eval_shape(_local(mb._prologue_fn(2, 16, 8), _mesh(), len(ins),
                                                       len(mb.PLAN_OUT)), *ins)))


@pytest.mark.parametrize("t", [8, 16, 24])
@pytest.mark.parametrize("row0s", [(6,), (0, 2, 4, 6)])
def test_c4_prologue_and_ka_body_trace(c4_env, t, row0s):
    """c4 (KA on every MoE layer, decode T8/16/24): the prologue takes the non-cs fused options and hands the layer
    ops the 256-page indexer group width; one-layer and 4-layer Kernel A bodies trace."""
    import dataclasses

    p = _plan_out(t)
    assert p["idx_pps"].shape == (256 * N,)
    c = dataclasses.replace(_cfg("ka"), row0s=row0s)
    args = _body_args(c, t)
    assert len(args) == len(mb.layer_arg_names(c))
    q2, r2 = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert q2.shape == (t * N, 1536) and r2.shape == (t * N, H)


def test_c16_env_keeps_the_128_page_indexer_groups():
    """Negative control for the c4 width: the c16 served env (no pages<N>) keeps 128-page groups."""
    assert _plan_out(16)["idx_pps"].shape == (128 * N,)


def test_groups_c4_layout():
    """c4: Kernel A on layers 3-59 (no TP_DENSE_FP4_LAYERS), no EP segment: layer 3 alone, then 4-layer groups
    aligned to layer % 4 with qkvn; the model's last layer runs alone with qkvn=False (the served final norm)."""
    S_ = mb.LayerSite
    sites = [S_(i, None, "ka", 2 * (i % 4), i - 3, None, ()) for i in range(3, 60)]
    spans = [(x[0][0].idx, x[0][-1].idx, x[1]) for x in mb._groups(sites, set(), 4)]
    assert spans == [(3, 3, True)] + [(i, i + 3, True) for i in range(4, 56, 4)] + [(56, 58, True), (59, 59, False)]


C4_FUSED = "rows+mt+pk+rp+et+rls+one+pv1+g32"  # the c4 served fused set: no "cs"


@pytest.mark.parametrize("t", [8, 16, 24])
@pytest.mark.parametrize("cands", [True, False])
def test_c4_cands_body_traces(monkeypatch, t, cands):
    """TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS=1 reaches the kernel: SiteCfg.cands -> layers_call gets
    LayerGeom.cands and fused parts without from_scores (the served candidates form), and the candidates stage
    traces once per layer; off (negative control): the "cs" form, no candidates stage. Under the c4 fused set."""
    from vllm_torchtpu.kernels.experimental.mkb import layer as lyr
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT", C4_FUSED)
    if cands:
        monkeypatch.setenv("TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS", "1")
    else:
        monkeypatch.delenv("TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS", raising=False)
    assert bool(mb.envs.TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS) is cands
    seen, calls = [], []
    real_lc, real_slot = lyr.layers_call, msa_dcp._slot_candidates_kernel

    def spy_lc(geom, nl, **kw):
        seen.append((geom, kw["fused_parts"]))
        return real_lc(geom, nl, **kw)

    def spy_slot(*a, **kw):
        calls.append(kw.get("pair"))
        return real_slot(*a, **kw)
    monkeypatch.setattr(lyr, "layers_call", spy_lc)
    monkeypatch.setattr(msa_dcp, "_slot_candidates_kernel", spy_slot)
    c = mb.dataclasses.replace(_cfg("ka"), row0s=(0, 2, 4, 6),
                               cands=bool(mb.envs.TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS))
    args = _body_args(c, t)
    q2, r2 = jax.eval_shape(_local(mb.layer_body(c), _mesh(), len(args), 2), *args)
    assert q2.shape == (t * N, 1536) and r2.shape == (t * N, H)
    (geom, fps), = seen
    kws = [fp.kern.keywords for fp in fps]
    if cands:
        cc = dict(geom.cands)
        assert cc["num_rows"] == t and cc["num_cols"] == PPS and cc["depth"] == 6 and cc["topk"] == 16
        assert all("from_scores" not in k for k in kws) and all(len(fp.in_specs) == 6 for fp in fps)
    else:
        assert geom.cands == () and all("from_scores" in k for k in kws)
    # one candidates pick per layer either way: the stage (cands) or the fused body's cand_fill (cs, pair 1)
    assert len(calls) == 4, calls


def test_c4_cands_env_refusals():
    base = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_C4_CANDS": "1"}
    bad = mb.env_refusals(dict(base, TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT="rows+mt+pk+rp+et+cs"))
    assert any("C4_CANDS" in x and "cs" in x for x in bad)
    ok = mb.env_refusals(dict(base, TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=C4_FUSED))
    assert not any("C4_CANDS" in x for x in ok)
    assert not any("C4_CANDS" in x for x in mb.env_refusals(
        {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "rows+mt+pk+rp+et+cs"}))
