# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE ATTN_KIND=dcp4 (models/minimax_m3/mkb_c48.py, MODE=full c48) on CPU, under the served
c48 env (the S0 perf desc's EXTRA_SERVER_ENV, /tmp/r5m/c48s0/c48_perf_fix.txt, or the copy below when absent) + the
arm's MK flags (c48full/ARM_ENV.txt): the group op body (NL = 4 and NL = 1: per layer the DCP 4 attention + o_proj,
the EP MoE block, the next layer's served-form qkv; the step tables computed in-op) traces at the served per-rank
shapes at T96 / T128 / T192 (8 ranks, eval_shape; the replicated o_proj weight form), the env gate passes the arm
env and refuses it without ROUTE_LARGE / with RESTACK, forms / groups / large_q_bound / bucket coverage.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8 (the env is applied at import and per module run, and
restored after both, so other test modules in the session do not see it)."""

import os

import pytest

DESC = "/tmp/r5m/c48s0/c48_perf_fix.txt"
ARM = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_MODE": "full",
       "TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND": "dcp4", "TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS": "96",
       "TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS": "192", "TPU_MINIMAX_M3_MK_BACKBONE_NL": "4",
       "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE": "1", "TPU_MINIMAX_M3_MK_BACKBONE_RESTACK": "0"}


def _served_env():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate, served_env
    if os.path.exists(DESC):
        text = open(DESC).read()
        return env_gate.parse_env(text), text
    env = dict(served_env.C48)
    env.update({"TPU_MINIMAX_M3_DCP4_STAGE_MAX_TOKENS": "256", "TPU_MINIMAX_M3_FP4_SCORE_GLUE_OPT": "1",
                "TPU_MINIMAX_M3_FP8_WIDEN_LINEARS": "qkv_proj@97-512;o_proj@97-512",
                "TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824", "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST": "1"})
    env.pop("TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES", None)
    return env, " ".join(f"{k}={v}" for k, v in env.items()) + " --decode-context-parallel-size=4 int4_per_token_head"


SERVED, DESC_TEXT = _served_env()
_APPLY = {k: v for k, v in {**SERVED, **ARM}.items() if k.startswith(("TPU_", "MKB_"))}
_SAVED = {k: os.environ.get(k) for k in _APPLY}


def _restore():
    for k, v in _SAVED.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


os.environ.update(_APPLY)  # for the imports below; restored after them (other modules in the session must not see it)

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.experimental.mkb import c32b_mb_tab  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_c48  # noqa: E402

_restore()


@pytest.fixture(autouse=True, scope="module")
def _served_arm_env():
    os.environ.update(_APPLY)
    yield
    _restore()


N, S, PPS, NB, H, NQ, E, LOC, F, IS = 8, 48, 2048, 600, 6144, 1536, 128, 16, 3072, 384
F32, BF16, I32, U8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint8
E4M3, FP4 = jnp.float8_e4m3fn, jnp.float4_e2m1fn
_MESH = []


@pytest.fixture(autouse=True)
def _tpu7x_info(monkeypatch):
    from jax.experimental.pallas import tpu as pltpu
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1))


def _mesh():
    if len(jax.devices()) < N:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    if not _MESH:
        _MESH.append(jax.make_mesh((N,), ("x",)))
    return _MESH[0]


def _sds(shape, dt):
    return jax.ShapeDtypeStruct((shape[0] * N, *shape[1:]), dt, sharding=jax.sharding.NamedSharding(_mesh(), P("x")))


def _meta(t):
    return [((S,), I32), ((S * PPS,), I32), ((S + 1,), I32), ((3,), I32), ((t,), I32), ((1,), I32),
            ((1 << 20, 64), BF16), ((t + 128,), jnp.bool_), ((1, 1), I32)]


def _per(oproj_rep):
    return [((11, 128), F32), ((NB, 16, 4, 512), U8), ((NB, 17, 4, 128), U8), ((NB, 8, 128), F32),
            ((N, 1024, H), E4M3) if oproj_rep else ((1024, H), E4M3), ((H,), F32), ((H,), F32), ((E, H), BF16),
            ((E,), F32), ((H, 2 * IS), E4M3), ((2 * IS,), F32), ((IS, H), E4M3), ((H,), F32),
            ((LOC, H, 2 * F), FP4), ((LOC, H // 128, 1, F), I32), ((LOC, F, H), FP4), ((LOC, F // 128, 1, H // 2), I32),
            ((H,), F32), ((H, NQ), E4M3), ((NQ,), BF16)]


def _cfg(nl, row0s):
    return mkb_c48.C48Cfg(axis="x", n=N, row0s=row0s, num_experts=E, local=LOC, topk_e=4, routed_scale=2.0, eps=1e-6,
                          skip_padded=True, chunk=1536, forms=tuple(sorted(mkb_c48.forms(nl=nl).items())), topk=16,
                          decode_rows=8, h=H)


@pytest.mark.parametrize("t", [96, 128, 192])
@pytest.mark.parametrize("nl,rep", [(4, True), (1, False)])
def test_group_body_traces_at_served_shapes(t, nl, rep):
    mesh = _mesh()
    row0s = (0, 4, 0, 4)[:nl]
    c = _cfg(nl, row0s)
    body = mkb_c48.group_body(c, {"rh": c32b_mb_tab.canonical_tab("rh_bf16", N)})
    shapes = _meta(t) + [((t, NQ), BF16), ((t, H), BF16)]
    args = [_sds(s, d) for s, d in shapes] + [[_sds(s, d) for s, d in _per(rep) * nl]]
    f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(P("x") for _ in args), out_specs=(P("x"), P("x")),
                              check_vma=False))
    q, r = jax.eval_shape(f, *args)
    assert q.shape == (t * N, NQ) and q.dtype == BF16 and r.shape == (t * N, H) and r.dtype == BF16
    if nl == 1:
        # no partition-id outside the kernels: the served GSPMD graph cannot partition one (the rank is the
        # tp_rank operand)
        jaxpr = str(jax.make_jaxpr(f)(*args))
        assert "axis_index" not in jaxpr.split("pallas_call")[0]


def test_forms_defaults_and_override():
    f1, f4 = mkb_c48.forms("", nl=1), mkb_c48.forms("", nl=4)
    assert f1[192].slots == 3 and f4[192].slots == 2 and f4[256].slots == 2 and f4[96].slots == 3
    assert f4[96].ka == "o+y" and f4[288].ka == "o+a+y" and f4[96].rc == 96 and f4[128].rc == 0
    g = mkb_c48.forms("192=rh_i8@4:s3:rc64:ka=o+a+y;160=s2", nl=4)
    assert g[192] == mkb_c48.Form("rh_i8@4", 3, 64, "o+a+y") and g[160].slots == 2


def test_groups_split_at_aux():
    class S:
        def __init__(self, i):
            self.idx = i
    sites = [S(i) for i in range(3, 60)]
    gs = mkb_c48.groups(sites, {30}, 4)
    assert sum(len(g) for g in gs) == 57 and all(len(g) <= 4 for g in gs)
    assert any(g[-1].idx == 29 for g in gs)  # aux 30 is read after layer 29


def test_env_gate_arm_env():
    from vllm_torchtpu.kernels.experimental.mkb.tools import env_gate
    extra = [f"{k}={v}" for k, v in ARM.items()]
    assert env_gate.check(DESC_TEXT, extra) == []
    bad = env_gate.check(DESC_TEXT, [x for x in extra if "ROUTE_LARGE" not in x])
    assert any("ROUTE_LARGE" in b for b in bad)
    bad = env_gate.check(DESC_TEXT, [x for x in extra if "RESTACK" not in x])
    assert any("RESTACK=0" in b for b in bad)


def test_bucket_coverage_and_route_bound():
    assert mkb_c48.bucket_refusals((48, 96, 128, 192, 288), 96, 192, 4) == []
    assert mkb_c48.bucket_refusals((96, 160, 192), 96, 192, 4)

    class _P:
        mode, attn_kind = "full", "dcp4"
    assert mb.large_q_bound(_P()) == 64
