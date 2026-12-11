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
"""Load-time gate for TPU_MINIMAX_M3_MK_BACKBONE: every jax_op the flag builds at load / KV init is constructed
here through the modules' own builders, so torch_tpu resolves each JAX function's signature (postponed
annotations included) in the defining module's globals, as on TPU: the restack put op (mkb_layout.put_op), the
step prologue op, a Kernel A / EP / attn layer-group op and the anchor op (mkb_backbone._jax_op with the bodies
it builds). Needs torch_tpu (skipped without it)."""

import dataclasses
import inspect

import pytest

pallas = pytest.importorskip("torch_tpu._internal.pallas")
jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import layer as ly  # noqa: E402
from vllm_torchtpu.layers.adapter import mkb_layout  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402


def _mesh():
    return jax.make_mesh((len(jax.devices()),), ("x",))


def test_restack_put_op_constructs_with_module_globals():
    mkb_layout._PUT_OP = None
    op = mkb_layout.put_op()
    assert op is not None
    sig = inspect.signature(inspect.unwrap(mkb_layout._put_jax), eval_str=True)
    assert all(p.annotation is jax.Array for p in sig.parameters.values())


def test_prologue_op_constructs():
    fn = mb._prologue_fn(2, 16, 8)
    mesh = _mesh()
    op = mb._jax_op("pallas::gate_mkb_prologue", mesh, fn, mb.META_IN, tuple(P("x") for _ in mb.META_IN),
                    tuple(P("x") for _ in mb.PLAN_OUT), lambda *a: tuple(torch.empty(1) for _ in mb.PLAN_OUT))
    assert op is not None


def _cfg(kind, nl=1, qkvn=True):
    moe_kind = {"ka": None, "ep": "ep", "attn": ly.ATTN}[kind]
    if moe_kind == "ep":
        per, stk = tuple(ly.EP_PER_LAYER), tuple(ly.EP_STACKED)
    else:
        per, stk = ly.operand_groups(moe_kind, ())
    c = mb.SiteCfg(kind=kind, moe_kind=moe_kind, row0=0, axis="x", n=8, hq=8, d=128, dcp=2, sm_scale=128 ** -0.5,
                   topk=16, from_scores=(("depth", 6), ("init_blocks", 0), ("local_blocks", 1)), stack=(),
                   per_names=per, stk_names=stk, offsets=(), qkvn_eps=1e-6, opts=frozenset({"wdma", "norank"}),
                   topk_e=4, routed_scale=2.0, eps=1e-6, plus_one=False, plus_one2=False, moe_offset=23)
    fields = {f.name for f in dataclasses.fields(mb.SiteCfg)}
    if "row0s" in fields:
        c = dataclasses.replace(c, row0s=tuple(2 * i for i in range(nl)), qkvn=qkvn)
    return c


@pytest.mark.parametrize("kind", ["ka", "ep", "attn"])
def test_layer_op_constructs(kind):
    c = _cfg(kind)
    names = mb.layer_arg_names(c)
    op = mb._jax_op(f"pallas::gate_mkb_{kind}", _mesh(), mb.layer_body(c), names,
                    tuple(P() if nm == "l0" else P("x") for nm in names), (P("x"), P("x")),
                    lambda *a: (torch.empty(1), torch.empty(1)))
    assert op is not None


def test_dense_group_op_constructs():
    """TPU_MINIMAX_M3_MK_BACKBONE_DENSE: the layers 0-2 group op (layers_call(moe=DENSE), nl = 3, the hier layout
    table baked in) through the real builders, <= 64 schema arguments."""
    per, stk = ly.operand_groups(ly.DENSE, ())
    tab = tuple(tuple(i for i in range(8)) for _ in range(7))
    c = mb.SiteCfg(kind="dense", moe_kind=ly.DENSE, row0=0, axis="x", n=8, hq=8, d=128, dcp=2,
                   sm_scale=128 ** -0.5, topk=16, from_scores=(("depth", 6), ("init_blocks", 0), ("local_blocks", 1)),
                   stack=(), per_names=per, stk_names=stk, offsets=(), qkvn_eps=1e-6, opts=frozenset(), topk_e=0,
                   routed_scale=1.0, eps=1e-6, plus_one=False, plus_one2=False, moe_offset=0, row0s=(0, 2, 4),
                   qkvn=True, swiglu=(7.0, 1.702, 1.0), ar_tab=tab)
    assert len(mb.GROUP_ARGS) <= 64
    op = mb._jax_op("pallas::gate_mkb_dense3", _mesh(), mb.group_body(c), mb.GROUP_ARGS, mb.group_specs(c),
                    (P("x"), P("x")), lambda *a: (torch.empty(1), torch.empty(1)), list_names=mb.GROUP_LISTS)
    assert op is not None


def test_env_gate_dense_flag():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    assert env_gate.check(_C4_DESC, _OK + ("TPU_MINIMAX_M3_MK_BACKBONE_DENSE=1",)) == []
    bad = env_gate.check(_C4_DESC, _OK + ("TPU_MINIMAX_M3_MK_BACKBONE_DENSE=1", "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS=8"))
    assert any("no in-kernel dense all-reduce" in b for b in bad), bad


def test_anchor_op_constructs():
    names = tuple(f"a{i}" for i in range(mb.ANCHOR_CHUNK))
    op = mb._jax_op("pallas::gate_mkb_anchor", _mesh(), lambda *a: jnp.zeros((1,), jnp.int32), names,
                    tuple(P("x") for _ in names), P(), lambda *a: torch.zeros((1,), dtype=torch.int32))
    assert op is not None


@pytest.mark.parametrize("kind", ["ka", "ep"])
def test_group_op_with_list_operands_constructs(kind):
    """nl = 4 groups: the per-layer and stack operands are two Tensor[] schema arguments (<= 64 in all)."""
    c = _cfg(kind, nl=4)
    assert len(mb.GROUP_ARGS) <= 64
    op = mb._jax_op(f"pallas::gate_mkb_{kind}4", _mesh(), mb.group_body(c), mb.GROUP_ARGS, mb.group_specs(c),
                    (P("x"), P("x")), lambda *a: (torch.empty(1), torch.empty(1)), list_names=mb.GROUP_LISTS)
    assert op is not None


# ------------------------------------------------------------------------------- server-env prerequisites (desc)
_C4_DESC = ("EXTRA_VLLM_ARGS=--decode-context-parallel-size=2 --cp-kv-cache-interleave-size=128 "
            "EXTRA_SERVER_ENV=TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=589824,"
            "TPU_TOKEN_BUCKET_EXTRA=4,8,24,48,TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=32,"
            "TPU_MINIMAX_M3_MEGA_MOE_OPTS=gate_bf16+norank+dsc+wdma+qkvn,TPU_MOE_TP_DENSE_FP4_MAX_TOKENS=24 "
            "KV_CACHE_DTYPE=int4_per_token_head\n")
_MK = ("TPU_MINIMAX_M3_MK_BACKBONE=1", "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS=24", "TPU_MINIMAX_M3_NORM_STACK=1",
       "TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=0")
_OK = _MK + ("TPU_MINIMAX_M3_NORM_WEIGHT_HOIST=1",)


def test_env_gate_parses_list_values():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    env = env_gate.parse_env(_C4_DESC)
    assert env["TPU_TOKEN_BUCKET_EXTRA"] == "4,8,24,48"
    assert env["TPU_MINIMAX_M3_MEGA_MOE_OPTS"] == "gate_bf16+norank+dsc+wdma+qkvn"
    assert env["TPU_MOE_TP_DENSE_FP4_MAX_TOKENS"] == "24"


def test_env_gate_refuses_mk_without_hoist():
    """The c4 stack2 boot failure (MK + NORM_STACK on the c4 dash env, which has no hoist) is caught on CPU."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    bad = env_gate.check(_C4_DESC, _MK)
    assert any("MK_BACKBONE needs TPU_MINIMAX_M3_NORM_WEIGHT_HOIST" in b for b in bad), bad
    assert any("NORM_STACK needs" in b for b in bad), bad
    assert env_gate.check(_C4_DESC, _OK) == []


@pytest.mark.parametrize("drop,needle", [("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=32", "MEGA_MOE_MAX_TOKENS"),
                                         ("+qkvn", "qkvn"),
                                         ("TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES=589824", "ALL_REDUCE_MAX_BYTES"),
                                         ("KV_CACHE_DTYPE=int4_per_token_head", "int4_per_token_head"),
                                         ("--decode-context-parallel-size=2", "decode-context-parallel-size")])
def test_env_gate_refuses_missing_prerequisite(drop, needle):
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    assert drop in _C4_DESC
    bad = env_gate.check(_C4_DESC.replace(drop, ""), _OK)
    assert any(needle in b for b in bad), bad


def test_env_gate_accepts_restack_1():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    # the native fp4 restack (typed stacks + eager donated put) lifts the RESTACK=0 requirement
    ok = tuple(x for x in _OK if "RESTACK" not in x) + ("TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=1",)
    assert env_gate.check(_C4_DESC, ok) == []


@pytest.mark.parametrize("extra,needle", [
    (("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS=48",), "<= TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS"),
    (("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=o_w",), "XLA_STACKS"),
    (("TPU_HOST_PARAMS_AS_GRAPH_ATTRS=1",), "GRAPH_ATTRS"),
    (("TPU_SPEC_FUSED_POST_BACKBONE=1",), "PAIR_COLLECTIVE_ID=6"),
])
def test_env_gate_refuses_bad_arm_items(extra, needle):
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    bad = env_gate.check(_C4_DESC, _OK + extra)
    assert any(needle in b for b in bad), bad
    if extra == ("TPU_SPEC_FUSED_POST_BACKBONE=1",):
        assert env_gate.check(_C4_DESC, _OK + extra + ("TPU_DRAFT_PAIR_COLLECTIVE_ID=6",)) == []


def test_env_gate_mk_off_and_layout_mode_pass():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate

    assert env_gate.check(_C4_DESC) == []
    assert env_gate.check(_C4_DESC, ("TPU_MINIMAX_M3_MK_BACKBONE=1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE=layout")) == []
