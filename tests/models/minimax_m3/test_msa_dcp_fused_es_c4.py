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
"""TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT item ``es`` (early send of the
partner's half of each tile's partial) on the served c4 / c16 combination
(4-bit KV on a shared scale page, max-free + MXU mask, rows+mt): bit for bit
the unfused call's on a 2-device CPU platform, a fault (this rank's own half
sent) caught by the same oracle, and deviceless tpu7x compiles at every
decode bucket the c4 (T <= 32) and c16 (T <= 48) envs send to the fused call,
at the served page tables (4 / 16 sequences x 4096 pages)."""

import os

import pytest

from tests.models.minimax_m3.test_msa_dcp_fused import _run
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused

SERVED = "rows+mt+es"
# The measured stack (MSA.md): packed operands, early table-row windows, per-tile early send.
STACK = "rows+mt+pk+rp+et"


@pytest.mark.parametrize(
    "ctx,pad,control",
    [
        ("5000", "0", "1"),  # T 8: one tile (c4), partner candidates matter
        ("6000,2600", "0", "0"),  # T 16
        ("5000,3000,700", "8", "0"),  # T 32: a short request + a padding tile
        ("6000,2600,4100,900,3300", "8", "0"),  # T 48 (c16)
    ],
)
def test_es_matches_unfused_bitwise(ctx, pad, control):
    _run("fp4", ctx, pad, control, "shared,maxfree,opt=" + SERVED)


@pytest.mark.parametrize(
    "opt,ctx,pad,control",
    [
        ("rows+mt+pk", "5000", "0", "1"),
        ("rows+mt+pk", "5000,3000,700", "8", "0"),
        ("rows+mt+sh", "5000", "0", "1"),
        ("rows+mt+sh", "5000,3000,700", "8", "0"),
        ("rows+mt+pk+sh", "6000,2600,4100,900,3300", "8", "0"),
        ("pk+sh", "6000,2600", "0", "0"),  # whole table in SMEM (no rows)
        ("rows+mt+wu", "5000", "0", "1"),
        ("rows+mt+wu", "6000,2600,4100,900,3300", "8", "0"),
        ("rows+mt+pk+sh+wu", "5000,3000,700", "8", "0"),
        ("rows+mt+et", "5000", "0", "1"),
        ("rows+mt+et", "6000,2600,4100,900,3300", "8", "0"),
    ],
)
def test_pk_sh_match_unfused_bitwise(opt, ctx, pad, control):
    """``pk`` (packed operands, in-kernel hadamard) and ``sh`` (static KV
    head) on the served combination: bit for bit the unfused call's."""
    _run("fp4", ctx, pad, control, "shared,maxfree,opt=" + opt)


@pytest.mark.parametrize(
    "ctx,pad,control",
    [("5000", "0", "1"), ("5000,3000,700", "8", "0"), ("6000,2600,4100,900,3300", "8", "0")],
)
def test_rp_matches_unfused_bitwise(ctx, pad, control):
    """``rp`` (early table-row windows; a 1024-page table a sequence, past
    one window): bit for bit the unfused call's."""
    _run("fp4", ctx, pad, control, "shared,maxfree,bigtable,opt=rows+mt+pk+rp")


@pytest.mark.parametrize(
    "ctx,pad,control",
    [("5000", "0", "1"), ("6000,2600,4100,900,3300", "8", "0")],
)
def test_ai_stack_matches_unfused_bitwise(ctx, pad, control):
    """``ai`` (inputs left in HBM) with the rest of the stack."""
    _run("fp4", ctx, pad, control, "shared,maxfree,bigtable,opt=rows+mt+pk+rp+et+ai")


def test_ai_mutation_detected():
    """The per-token words copied in by ``ai`` feed the attention: the
    `_MUTATE_PK` column fault shows through them too."""
    _run("fp4", "5000,3000,700", "8", "0", "maxfree,opt=rows+mt+pk+ai,mutpk")


def test_rp_mutation_detected():
    """`msa_dcp_fused._MUTATE_RP`: the window lands one table row off."""
    _run("fp4", "5000", "0", "0", "maxfree,bigtable,opt=rows+mt+pk+rp,mutrp")


def test_et_mutation_detected():
    """`msa_dcp_fused._MUTATE_ES` under ``et``: each tile sends this rank's
    own heads' rows in place of the partner's."""
    _run("fp4", "5000,3000,700", "8", "0", "maxfree,opt=rows+mt+et,mutes")


def test_pk_mutation_detected():
    """`msa_dcp_fused._MUTATE_PK`: the own-page column read as the limit."""
    _run("fp4", "5000,3000,700", "8", "0", "maxfree,opt=rows+mt+pk,mutpk")


def test_es_mutation_detected():
    """`msa_dcp_fused._MUTATE_ES`: each tile sends this rank's own half in
    place of the partner's; the bitwise oracle must see it."""
    _run("fp4", "5000,3000,700", "8", "0", "maxfree,opt=" + SERVED + ",mutes")


def test_es_parse_and_pair_guard(monkeypatch):
    assert msa_dcp_fused.fused_opt("rows+mt+es") == {"rows", "mt", "es"}
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, "pair+rows+es")
    with pytest.raises(ValueError):
        _compile(8, 16)


def _compile(tokens, seqs, pps=4096, pages=8192):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    mesh = Mesh(np.array(topo.devices[:2]), ("dcp",))
    hl, d, topk = 8, 128, 16
    sh, rep = P("dcp"), P()

    def s(shape, dt, spec):
        return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))

    args = [
        s((2,), jnp.int32, sh),
        s((2 * hl, tokens, d), jnp.bfloat16, sh),
        s((2 * pages, 16, 4, 2 * d), jnp.uint8, sh),
        s((2 * tokens, 2 * topk), jnp.float32, sh),
        s((seqs,), jnp.int32, rep),
        s((seqs * pps,), jnp.int32, rep),
        s((seqs + 1,), jnp.int32, rep),
        s((2 * pages, 8, 128), jnp.float32, sh),
        s((d, d), jnp.bfloat16, rep),
    ]
    old = msa_attention_lse.MAX_FREE, msa_attention_lse.MXU_MASK
    msa_attention_lse.MAX_FREE = msa_attention_lse.MXU_MASK = True
    try:
        f = jax.jit(
            jax.shard_map(
                lambda *a: msa_dcp_fused.fused_attend_and_merge(
                    *a[:7], msa_fp4.with_row0(a[7], 4), a[8],
                    axis="dcp", dcp=2, sm_scale=d**-0.5, topk=topk,
                ),  # fmt: skip
                mesh=mesh,
                in_specs=(sh,) * 4 + (rep,) * 3 + (sh, rep),
                out_specs=sh,
                check_vma=False,
            )
        )
        return f.lower(*args).compile().as_text()
    finally:
        msa_attention_lse.MAX_FREE, msa_attention_lse.MXU_MASK = old


@pytest.mark.parametrize(
    "tokens,seqs",
    [(t, 4) for t in (8, 16, 24, 32)] + [(t, 16) for t in (8, 16, 24, 32, 40, 48)],
)
@pytest.mark.parametrize(
    "opt",
    ["rows+mt", SERVED, "rows+mt+pk+sh", "pair+rows+mt+pk+sh", "rows+mt+pk+sh+wu", "rows+mt+pk+rp",
     "rows+mt+pk+rp+et", "rows+mt+pk+rp+et+ai"],
)
def test_compiles_for_tpu7x_served_buckets(tokens, seqs, opt, monkeypatch):
    """c4 buckets 8..32 (max_num_seqs 4), c16 8..48 (16): the fused call with
    and without ``es`` lowers on tpu7x at the served table size."""
    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, opt)
    assert "minimax_m3_msa_dcp_fused_decode" in _compile(tokens, seqs)


def test_es_keeps_placeholders_and_dynamo_fullgraph(monkeypatch):
    """``es`` is read from the environment when the JAX body traces: the
    fused op's torch-level inputs (placeholder lists, tests/utils/
    placeholder_signature.py) are the same with it on and off, at two decode
    buckets, and the op traces under Dynamo ``fullgraph=True`` with it on."""
    pytest.importorskip("torch_tpu")
    import torch

    from tests.models.minimax_m3 import test_msa_dcp_fused_fake_tracing as ft
    from tests.utils.placeholder_signature import compare, trace_placeholders

    op = ft._keep(
        ("fused_es", True),
        lambda: ft._ops()._get_msa_dcp_attend_merge_op(
            ft.SCALE * 2.125, ft.TOPK, 2, True, "fake_dattn_es", fused=True
        ),
    )

    def make_args(t):
        return [a.to("meta") for a in ft._args(t, True)]

    # The query arg is head-major [Hl, T, D] (token dim 1, which the helper
    # does not mark dynamic), so buckets are compared flag-off vs flag-on at
    # the same token count.
    traces = {}
    for value in ("rows+mt", SERVED, STACK):
        monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, value)
        traces[value] = trace_placeholders(
            lambda *xs: op(*xs) + 1, make_args, (16, 24), label=value
        )
    problems = [
        p
        for other in (SERVED, STACK)
        for a, b in zip(traces["rows+mt"], traces[other])
        if (p := compare(a, b))
    ]
    assert not problems, "\n".join(problems)
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, STACK)
    meta = make_args(ft.TOKENS)
    torch._dynamo.mark_dynamic(meta[1], 1)
    torch._dynamo.mark_dynamic(meta[3], 0)
    torch._dynamo.reset()
    out = torch.compile(lambda *xs: op(*xs) + 1, backend="eager", fullgraph=True)(*meta)
    assert out.shape == (ft.TOKENS, ft.HEADS * ft.HEAD_DIM)


def test_dense_union_row_sub_matches():
    """`_dense_union_row_sub` (``wu``) gives `_dense_union_row`'s unions on
    random tiles with duplicates and empty slots; a perturbed key changes
    them (the comparison can fail)."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.models.minimax_m3.kernels import msa_attention, msa_attention_lse

    rng = np.random.default_rng(0)
    for _ in range(200):
        pool = rng.integers(0, 5000, rng.integers(1, 40))
        x = rng.choice(pool, 128)
        x[rng.random(128) < rng.random()] = msa_attention._NO_PAGE
        x = jnp.asarray(x[None], jnp.int32)
        want = np.asarray(msa_attention_lse._dense_union_row(x))
        assert np.array_equal(want, np.asarray(msa_attention_lse._dense_union_row_sub(x)))
    y = np.asarray(x).copy()
    y[0, np.argmax(y[0] != msa_attention._NO_PAGE)] = 6000  # a new largest key
    assert not np.array_equal(
        want, np.asarray(msa_attention_lse._dense_union_row_sub(jnp.asarray(y)))
    )
