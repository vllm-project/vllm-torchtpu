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
"""The fused DCP-2 decode attention call (`msa_dcp_fused`,
TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS) against the unfused
`msa_dcp.attend_and_merge`, in Pallas interpret mode on a 2-device CPU
platform (a subprocess: the device count is fixed at JAX start-up): bit for
bit at 8/16/32/128 decode rows (8 verify rows per request, contexts past the
top-k so the selection is exercised, a short request, padding rows), for fp8
caches (c4 / c16) and 4-bit caches; a positive control (the partner's
candidates matter); the eligibility rule; and deviceless tpu7x compiles at
the served shapes."""

import os
import subprocess
import sys

import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused

ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dcp_fused_spmd.py")


def _run(*argv, devices=2, timeout=3000):
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={devices}",
        PYTHONPATH=f"{ROOT}:{ROOT}/src",
    )
    res = subprocess.run(
        [sys.executable, _WORKER, *argv],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-4000:]


@pytest.mark.parametrize(
    "kind,ctx,pad,control",
    [
        ("fp8", "5000", 0, "1"),  # T 8 (c4: one request)
        ("fp8", "6000,2600", 0, "0"),  # T 16 (c16: two requests)
        ("fp8", "5000,3000,700", 8, "0"),  # T 32: a short request, a padding tile
        ("fp4", "6000,2600", 0, "1"),  # 4-bit caches (c48 layout), T 16
        ("fp4", "5000,3000,700", 8, "0"),
    ],
)
def test_fused_matches_unfused_bitwise(kind, ctx, pad, control):
    _run(kind, ctx, str(pad), control)


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
def test_fused_matches_unfused_bitwise_max_free(kind):
    """With the max-free softmax (TPU_MINIMAX_M3_MSA_MAX_FREE) the fused call
    still matches the unfused one bit for bit (both run the same body)."""
    _run(kind, "5000,3000,700", "8", "0", "maxfree")


def test_fused_matches_unfused_bitwise_shared_scale_page():
    """TPU_MINIMAX_M3_KV4_SHARED_SCALES: with the layer's K/V scales at rows
    6 / 7 of a scale page shared with three layers, the fused call matches
    the unfused one over the layer's own page bit for bit."""
    _run("fp4", "5000,3000,700", "8", "0", "shared")


def test_fused_matches_unfused_bitwise_128_rows():
    """16 requests (the c16 128-row bucket): 16 tiles, the work list's
    bitonic unions (the unfused call's XLA work list)."""
    ctx = ",".join(str(1500 + 300 * i) for i in range(16))
    _run("fp8", ctx, "0", "0")


def test_fused_matches_unfused_bitwise_wide_groups():
    """17 requests, 4-bit (c48 decode past 128 rows): the unfused call's
    32-page groups, attended in the same groups by the fused call."""
    ctx = ",".join(str(1500 + 250 * i) for i in range(17))
    _run("fp4", ctx, "0", "0")


def test_fused_matches_unfused_bitwise_wide_groups_shared_max_free():
    """The c48 combination: 17 requests past 128 rows on 4-bit caches, the
    layer's scales on a shared scale page (TPU_MINIMAX_M3_KV4_SHARED_SCALES)
    and the max-free softmax: the fused call matches the unfused one."""
    ctx = ",".join(str(1500 + 250 * i) for i in range(17))
    _run("fp4", ctx, "0", "0", "shared,maxfree")


@pytest.mark.parametrize("kind,ctx", [("fp4", "5000,3000,700"), ("fp8", "6000,2600")])
def test_fused_matches_unfused_bitwise_index_reuse(kind, ctx):
    """TPU_MINIMAX_M3_DCP_FUSED_DECODE_REUSE: selection "return" (Full layer:
    output and merged selection) and "given" (Shared layer) match the
    unfused attend+merge bit for bit."""
    _run(kind, ctx, "8", "0", "reuse,maxfree")


def test_fused_takes_index_split_parts():
    """The index-split path's per-lane candidate lists (`msa_dcp.split_merge`'s
    parts) merged in the fused "return" call: the same output, selection and
    work list as the call over the merged candidates, bit for bit (11
    requests and a padding tile: the 96-row step the split serves)."""
    ctx = ",".join(str(1500 + 300 * i) for i in range(11))
    _run("fp4", ctx, "8", "0", "reuse,maxfree,pps128,opt=rows+mt+rls+one,parts")


def test_fused_takes_index_split_parts_pair():
    """`test_fused_takes_index_split_parts` under "pair" (the merge runs
    ahead of the barrier, outside the group loop), every DMA semaphore 0 at
    exit."""
    ctx = ",".join(str(1500 + 300 * i) for i in range(11))
    _run(
        "fp4", ctx, "8", "0",
        "reuse,maxfree,checksems,pps128,opt=pair+rows+mt+rls+one,parts",
    )  # fmt: skip


@pytest.mark.parametrize(
    "modes",
    [
        "shared,maxfree,close,pps128,opt=rows+mt+rls+one+pv1+g32+ip,parts",
        "shared,maxfree,checksems,pps128,opt=pair+rows+mt+rls+one+pv1+g32+ip,parts",
    ],
)
def test_fused_takes_index_split_parts_no_reuse(modes):
    """fused_opt "ip": a non-reuse index-split step's lane lists merged in the
    fused "candidates" call (served c32 options, with and without pair): bit
    for bit the call over the merged candidates, at T96."""
    ctx = ",".join(str(1500 + 300 * i) for i in range(11))
    _run("fp4", ctx, "8", "0", modes)


def test_takes_parts_gate():
    """"ip" alone turns the parts path on; ai / cs (no parts) and its absence
    keep the XLA merge."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused as f

    assert f.takes_parts(96, "rows+mt+rls+one+pv1+g32+ip")
    assert f.takes_parts(96, "pair+rows+mt+rls+one+pv1+g32+ip")
    assert not f.takes_parts(96, "rows+mt+rls+one+pv1+g32")
    assert not f.takes_parts(96, "rows+mt+pk+ai+ip")
    assert not f.takes_parts(96, "rows+mt+pk+cs+ip")
    assert f.takes_parts(224, "rows+mt+pk+cs+ip")  # cs is off past 128 rows


# 11 requests and a padding tile: the 96-row step (index split, 9-12 requests).
_T96 = ",".join(str(1500 + 300 * i) for i in range(11))


@pytest.mark.parametrize(
    "kind,modes",
    [
        # Full ("return") and Shared ("given") layers of an index-reuse step.
        ("fp4", "reuse,maxfree,pps128,opt=rows+mt+rls+one"),
        ("fp8", "reuse,maxfree,pps128,opt=rows+mt"),
        # The served options: within bf16 rounding of the unfused call (pv1 /
        # g32), bit for bit the call's earlier order; 4-bit shared scales.
        ("fp4", "shared,maxfree,close,prechange,pps128,opt=rows+mt+rls+one+pv1+g32"),
        ("fp4", "shared,maxfree,prechange,checksems,pps128,opt=rows+mt+rls+one"),
        ("fp8", "maxfree,prechange,checksems,pps128,opt=rows+mt"),
        # Our early-send / early-window items with the earlier first copies.
        ("fp4", "shared,maxfree,prechange,checksems,opt=rows+mt+es"),
        ("fp4", "shared,maxfree,prechange,checksems,bigtable,opt=rows+mt+pk+rp+et"),
        # "pair" starts its own first copies (`_pair_loop`): the call keeps
        # them there, every semaphore 0 at exit.
        ("fp4", "shared,maxfree,prechange,checksems,pps128,opt=pair+rows+mt+rls+one"),
        ("fp4", "reuse,maxfree,checksems,pps128,opt=pair+rows+mt+rls+one"),
    ],
)
def test_fused_first_copies_before_query_wait(kind, modes):
    """The first groups' page copies start before the wait for the partner's
    query heads (`msa_dcp_fused` `first_copies`): fused == unfused bit for
    bit (pv1 / g32: close) and == the earlier order bit for bit, at T96."""
    _run(kind, _T96, "8", "0", modes)


@pytest.mark.parametrize(
    "kind,modes",
    [
        # Index reuse: Full ("return") and Shared ("given") layers.
        ("fp4", "reuse,maxfree,pps128,opt=rows+mt+rls+one"),
        ("fp8", "reuse,maxfree,pps128,opt=rows+mt"),
        # Served options (pv1 / g32: close to the unfused call, bit for bit
        # the earlier merge order), 4-bit on a shared scale page; fp8.
        ("fp4", "shared,maxfree,close,prechange,pps128,opt=rows+mt+rls+one+pv1+g32"),
        ("fp4", "shared,maxfree,prechange,checksems,pps128,opt=rows+mt+rls+one"),
        ("fp8", "maxfree,prechange,checksems,pps128,opt=rows+mt"),
        # Per-tile sends ("et" / "es"): the late tiles' own semaphores.
        ("fp4", "shared,maxfree,prechange,checksems,pps128,opt=rows+mt+rls+one+et"),
        ("fp4", "shared,maxfree,prechange,checksems,opt=rows+mt+es"),
        # "pair" (sends after the attention): split the same way.
        ("fp4", "shared,maxfree,prechange,checksems,pps128,opt=pair+rows+mt+rls+one"),
        ("fp4", "shared,maxfree,close,prechange,checksems,pps128,opt=pair+rows+mt+rls+one+pv1+g32"),
        ("fp4", "reuse,maxfree,pps128,opt=pair+rows+mt+rls+one"),
    ],
)
def test_fused_merges_earlier_tiles_first(kind, modes):
    """The LSE merge merges the earlier tiles' rows while the last
    `msa_dcp_fused._LATE_TILES` tiles' partials are in flight: fused ==
    unfused bit for bit (pv1 / g32: close) and == the merge after every
    tile's partials bit for bit, at T96 (11 requests and a padding tile)."""
    _run(kind, _T96, "8", "0", modes)


_SERVED_PAIR = "pair+rows+mt+rls+one+pv1+g32"
_PAIR_BITWISE = "pair+rows+mt+rls+one"
# T96 (11 requests and a padding tile), T16 (two requests), T48 (6 requests).
_PAIR_STEPS = [
    (_T96, "8"),
    ("6000,2600", "0"),
    (",".join(str(2000 + 700 * i) for i in range(6)), "0"),
]


def _pair_item_modes(item):
    """Served pair options (pv1 / g32: close to the unfused call) and the
    bitwise ones, each with `item`: bit for bit the same options without it,
    every DMA semaphore 0 at exit."""
    return [
        f"shared,maxfree,close,checksems,pps128,opt={_SERVED_PAIR}+{item},vs={_SERVED_PAIR}",
        f"shared,maxfree,checksems,pps128,opt={_PAIR_BITWISE}+{item},vs={_PAIR_BITWISE}",
    ]


@pytest.mark.parametrize("ctx,pad", _PAIR_STEPS)
@pytest.mark.parametrize("modes", _pair_item_modes("pes"))
def test_fused_pair_early_send(ctx, pad, modes):
    """fused_opt "pes": under "pair" each tile's partner rows and lse row go
    to the partner from `_pair_loop`'s write hook (here, CPU interpret: the
    hook stages the rows the sends then read, once per tile): fused ==
    unfused bit for bit (pv1 / g32: close), == pair without "pes" bit for
    bit, every DMA semaphore 0 at exit."""
    _run("fp4", ctx, pad, "0", modes)


@pytest.mark.parametrize("ctx,pad", _PAIR_STEPS)
@pytest.mark.parametrize("call", ["u8", "smem", "u8,smem", "pm", "u8,smem,pm"])
def test_fused_pair_issue8_table_in_smem(ctx, pad, call):
    """The whole-step program's knobs (ws_period TPU_MKB_WS_ATT_ISSUE8 /
    TPU_MKB_WS_ATT_TABLE_SMEM): 8 page copies per issue-loop iteration (counts
    past and short of a multiple of 8, with and without the 4-page block) and
    the page table as a scalar operand under OPT "rows", pairs only of tiles
    that use the same width body (TPU_MKB_WS_ATT_PAIR_MATCH; the steps hold a
    padding tile and pairs of a <= 16-page and a 17-32-page tile): bit for bit
    the call without them, every DMA semaphore 0 at exit."""
    opt = f"{_SERVED_PAIR}+pes"
    modes = f"maxfree,close,checksems,pps128,opt={opt},vs={opt},{call}"
    _run("fp4", ctx, pad, "0", modes)


@pytest.mark.parametrize("ctx,pad", _PAIR_STEPS[:2])
def test_fused_pair_match_running_max(ctx, pad):
    """TPU_MKB_WS_ATT_PAIR_MATCH with the running-max softmax (one p @ v dot
    over the width, no "pv1"): bit for bit the pair loop without it."""
    opt = f"{_SERVED_PAIR}+pes"
    _run("fp4", ctx, pad, "0", f"close,checksems,pps128,opt={opt},vs={opt},pm")


def test_fused_pair_early_send_hook_before_store_detected():
    """A `_pair_loop` write hook ahead of its pair's store sends stale rows:
    the "pes" interpret check changes the output."""
    _run("fp4", _T96, "8", "0", f"maxfree,pps128,opt={_PAIR_BITWISE}+pes,mutpes")


def test_fused_opt_pair_items_gate():
    """"pes" runs with "pair"; the served string is unchanged."""
    e = msa_dcp_fused.effective_opt
    assert e(96, _SERVED_PAIR + "+pes") == set(_SERVED_PAIR.split("+")) | {"pes"}
    assert "et" not in e(96, _SERVED_PAIR + "+et")  # still dropped under pair
    assert e(96, _SERVED_PAIR) == set(_SERVED_PAIR.split("+"))


def test_eligible():
    e = msa_dcp_fused.eligible
    assert e(8, 32, dcp=2, kv_heads=1)
    assert e(32, 32, dcp=2, kv_heads=1)
    assert not e(40, 32, dcp=2, kv_heads=1)  # over the switch
    assert not e(12, 32, dcp=2, kv_heads=1)  # not whole 8-row tiles
    assert not e(8, 0, dcp=2, kv_heads=1)  # off
    assert not e(8, 32, dcp=4, kv_heads=1)
    assert not e(8, 32, dcp=8, kv_heads=4)
    assert not e(264, 512, dcp=2, kv_heads=1)  # past MAX_TOKENS
    assert e(128, 512, dcp=2, kv_heads=1)
    assert e(256, 512, dcp=2, kv_heads=1)  # c48 decode: 32-page groups


def test_eligible_wide_groups_need_default_options(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_DECODE_OPT", "pps=16")
    assert msa_dcp_fused.eligible(128, 256, dcp=2, kv_heads=1)
    assert not msa_dcp_fused.eligible(136, 256, dcp=2, kv_heads=1)


@pytest.mark.parametrize(
    "opt,ctx",
    [
        ("rows", "5000,3000,700"),  # T 32 with a padding tile: table rows streamed
        ("pair", "6000,2600,4100,900"),  # T 32: two pairs
        ("pair+rows", "6000,2600,4100,900"),
        ("pair+rows", "5000"),  # T 8: one tile (singles path)
        ("pair+rows", ",".join(str(1500 + 250 * i) for i in range(17))),  # 32-page groups
        ("mt", "5000,3000,700"),  # transposed candidate merge, T 32 + padding tile
        ("rows+mt", "5000,3000,700"),
        ("pair+rows+mt", "6000,2600,4100,900"),
        ("pair+rows+mt", "5000"),  # T 8
        ("pair+rows+mt", ",".join(str(1500 + 250 * i) for i in range(17))),
    ],
)
def test_fused_opt_matches_unfused_bitwise(opt, ctx):
    """TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT (rows / pair / pair+rows / mt) on the
    c4 / c16 / c32 combination (4-bit, shared scale page, max-free + MXU
    mask): bit for bit the unfused call's (so the default fused call's)."""
    _run("fp4", ctx, "8" if "700" in ctx else "0", "0", "shared,maxfree,opt=" + opt)


# Contexts whose tiles' rank unions hold 25-38 pages: tiles of two groups.
_WIDE_UNIONS = "12000,9000,15000,7000"


@pytest.mark.parametrize("ctx", ["6000,2600,4100,900", _WIDE_UNIONS])
@pytest.mark.parametrize("pair", ["pair+", ""])
def test_fused_opt_k16_levers_match_unfused_bitwise(ctx, pair):
    """TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT "rls" + "one" (the attention body's
    u32 page read and one body per width, so the last group of a tile of
    several runs at its own width), with and without "pair": still bit for
    bit the unfused call's."""
    _run("fp4", ctx, "0", "0", f"shared,maxfree,opt={pair}rows+mt+rls+one")


@pytest.mark.parametrize(
    "ctx,pad,opt",
    [
        (_WIDE_UNIONS, "0", "pair+rows+mt+rls+one+g32"),
        ("12000,9000,15000", "8", "pair+rows+mt+rls+one+g32"),
        ("12000,9000,15000", "8", "rows+mt+rls+one+pv1+g32"),  # served, no pairs
    ],
)
def test_fused_opt_g32_close_to_unfused(ctx, pad, opt):
    """"g32" (32-page groups): tiles of 25-32 pages run one group instead of
    two, so the sums round differently; within bf16 rounding of the unfused
    call, padding rows zero."""
    _run("fp4", ctx, pad, "0", f"maxfree,close,opt={opt}")


def test_fused_opt_pv1_close_to_unfused():
    """"pv1" (p @ v one dot a page, chained in the MXU): f32 rounding apart,
    within bf16 rounding of the unfused call."""
    _run(
        "fp4", _WIDE_UNIONS, "0", "0", "maxfree,close,opt=pair+rows+mt+rls+one+pv1+g32"
    )


def test_fused_opt_g32_bitwise_below_24_pages():
    """With every union under 25 pages "g32" runs the same groups and widths:
    bit for bit."""
    _run("fp4", "5000,3000,4100,900", "0", "0", "shared,maxfree,opt=pair+rows+mt+g32")


def test_fused_opt_rows_mutation_detected():
    """A wrong page through the table-row ring changes the fused output: the
    "rows" call really reads its pages through the ring."""
    _run("fp4", "6000,2600,4100,900", "0", "0", "shared,maxfree,opt=pair+rows,mutrows")


def test_fused_opt_parse():
    assert msa_dcp_fused.fused_opt("") == frozenset()
    assert msa_dcp_fused.fused_opt("pair+rows") == {"pair", "rows"}
    assert msa_dcp_fused.fused_opt("pair+rows+mt") == {"pair", "rows", "mt"}
    assert msa_dcp_fused.fused_opt("pair+rls+one+pv1+g32") == {
        "pair", "rls", "one", "pv1", "g32"
    }
    with pytest.raises(ValueError):
        msa_dcp_fused.fused_opt("bogus")


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("tokens", [8, 16, 32, 128, 160, 256])
def test_compiles_for_tpu7x(kind, tokens):
    """Mosaic lowers the fused call at the served shapes (TP 8: 8 query heads
    per rank, top-16, 128-token blocks) within its 32 MiB VMEM limit."""
    _compile_tpu7x(kind, tokens)


@pytest.mark.parametrize(
    "opt",
    [
        _SERVED_PAIR,
        _SERVED_PAIR + "+pes",
    ],
)
@pytest.mark.parametrize("tokens", [16, 48, 96, 128, 192])
def test_compiles_for_tpu7x_pair_items(opt, tokens, monkeypatch):
    """The served pair options with "pes" lower for tpu7x (4-bit)."""
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, opt)
    _compile_tpu7x("fp4", tokens)


def _compile_tpu7x(kind, tokens):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:  # no libtpu
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    mesh = Mesh(np.array(topo.devices[:2]), ("dcp",))
    hl, d, topk, pages, seqs, pps = 8, 128, 16, 4096, 32, 1024
    sh, rep = P("dcp"), P()

    def s(shape, dt, spec):
        return jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))

    fp4 = kind == "fp4"
    kv = (
        s((2 * pages, 16, 4, 2 * d), jnp.uint8, sh)
        if fp4
        else s((2 * pages, 32, 4, 2 * d), jnp.float8_e4m3fn, sh)
    )
    args = [
        s((2,), jnp.int32, sh),
        s((2 * hl, tokens, d), jnp.bfloat16, sh),
        kv,
        s((2 * tokens, 2 * topk), jnp.float32, sh),
        s((seqs,), jnp.int32, rep),
        s((seqs * pps,), jnp.int32, rep),
        s((seqs + 1,), jnp.int32, rep),
    ]
    specs = (sh,) * 4 + (rep,) * 3
    if fp4:
        args += [s((2 * pages, 8, 128), jnp.float32, sh), s((d, d), jnp.bfloat16, rep)]
        specs += (sh, rep)
    f = jax.jit(
        jax.shard_map(
            lambda *a: msa_dcp_fused.fused_attend_and_merge(
                *a, axis="dcp", dcp=2, sm_scale=d**-0.5, topk=topk
            ),
            mesh=mesh,
            in_specs=specs,
            out_specs=sh,
            check_vma=False,
        )
    )
    assert "minimax_m3_msa_dcp_fused_decode" in f.lower(*args).compile().as_text()
