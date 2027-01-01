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
"""Capacity exchange that moves fp8 token rows with a float32 scale per token
(``fp8_dispatch``): close to the bf16 exchange (the expert inputs carry fp8
rounding); a step that runs the full-size exchange alone, or whose capacity
exchange does not take fp8 rows (unscaled experts, which the fused kernel does
not take, a shape the plan kernel does not take, or row copies that do not fit
VMEM), lowers to the bf16 program. The route plan kernel
(``route_plan_kernel``) leaves either exchange's result bitwise unchanged. The
SparseCore dispatch (``sc_dispatch``) stays within bf16 rounding of the fp8
exchange: its expert kernel multiplies the exact fp8 values and scales the f32
sums, where the fp8 exchange's row gather rounds ``fp8 * scale`` to bf16. The
SC dispatch's stages (``sc_dispatch_stages``) leave its result bitwise
unchanged. fp8 combine rows (``fp8_combine``) go with the SC dispatch only:
over it they stay close to the bf16 combine's, and without it the program and
the result are the bf16 combine's. Tokens naming one expert more than once stay
within fp8 rounding of the returned-partials exchange. A step the SC dispatch
cannot take runs the capacity exchange and warns which requirement it misses.

A broken SC dispatch protocol hangs rather than fails: its tests time out by
the thread method, the only one that ends a test blocked in the runtime (it
ends the session too)."""

import functools
import re
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    capacity_branch,
    exchange_collective_id,
    fill_receive_buffers,
    poison_other_exchange,
    scatter_kernel,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels import route_plan
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2 import (
    FP8_ROW_SUBLANES,
    fp8_combine_row_shape,
    store_fp8_combine_rows,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.row_copy import fp8_source_rows
from vllm_torchtpu.models.qwen3_5.experimental.kernels.sc_dispatch import (
    TUNED_STAGES,
    StageLayout,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core as ram
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    _fp8_scales,
    _sc_dispatch_blocker,
    exchange_capacity,
    ragged_a2a_moe,
)

# fp8 rows travel as uint32 words [8, H / 32] of whole tiles: H % 4096 == 0.
HIDDEN = 4096
INTER = 512
# The fp8 row gather and the route plan kernel in a lowered program.
FP8_GATHER = re.compile(r"row_copy_gather-[A-Za-z0-9_\-]*-f8\b")
ROUTE_PLAN = re.compile(r"local_route_plan-")
SC_DISPATCH = re.compile(r"\bsc_dispatch\b(?!_)")
# The expert kernel summing the owned tokens in its tail.
OWNER_TAIL = re.compile(r"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*-t\b")
# The SC dispatch's send plan, from each member's own routing.
LOCAL_SEND_PLAN = re.compile(r"\bsc_local_send_plan-")
# The SC dispatch's remote copies from the SparseCore into TensorCore memory.
# A global flag (Mosaic's per-kernel flags do not take it); production passes
# it in LIBTPU_INIT_ARGS.
SC_FLAGS = dict(xla_mosaic_unsafe_allow_multicore_remote_dma=True)


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _inputs(tp_size, num_tokens, num_experts, *, topk, skew, hidden=HIDDEN):
    num_ranks = 8
    key = jax.random.key(num_ranks * 100 + num_tokens + 7 * skew)
    kx, kl, k1, k2 = jax.random.split(key, 4)
    engines = num_ranks // tp_size
    x = (jax.random.normal(kx, (engines, 1, num_tokens, hidden)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, hidden)).reshape(-1, hidden)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, num_experts))
    if skew:
        local = num_experts // num_ranks
        owner_dp = (jnp.arange(num_experts) // local) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, num_experts))
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits.reshape(-1, num_experts)), topk)
    w1 = jax.random.normal(k1, (num_experts, hidden, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, hidden)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = jnp.arange(num_ranks, dtype=jnp.int32) * (num_experts // num_ranks)
    return x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids.astype(jnp.int32), es


# (dp, tp, tokens per engine, topk, rows x, routes x, padded tokens, skewed
# routing, combine). Every layout takes the capacity exchange with the plan
# kernel; with capacity-sized buffers the skewed one overflows into the
# full-size exchange (`_expect_branch`): under uniform routing every rank's
# rows sit at least 4.9 and its routes at least 10 standard deviations below
# the capacity sizes, and the skewed routing sends all 192 token rows to
# rank 0, past its 176. Padded tokens (the last 5 per engine) weigh 0:
# "skip" skips them, "route" routes them, "unrouted" names expert -1 for
# them.
LAYOUTS = [
    (2, 4, 92, 10, 1.2, 2.0, "", False, "owner"),
    (4, 2, 48, 10, 1.15, 1.5, "skip", False, "owner"),  # padded tokens skipped
    (4, 2, 48, 10, 1.15, 1.5, "", False, "owner"),
    (4, 2, 24, 2, 2.0, 0.0, "", False, "owner"),  # top-2
    (8, 1, 24, 10, 1.15, 1.5, "", False, "owner"),
    (4, 2, 48, 10, 1.15, 1.5, "", False, "streamed"),
    (8, 1, 24, 10, 1.15, 1.5, "", False, "streamed"),
    (8, 1, 24, 10, 1.15, 1.5, "", True, "owner"),  # overflows: full size
    (2, 4, 128, 10, 1.15, 1.5, "", False, "owner"),  # the 128-token bucket
    (4, 2, 48, 10, 1.15, 1.5, "route", False, "owner"),  # layout 1, padded routed
    # Layout 1's padded tokens as production sends them: ids -1, weights 0.
    (4, 2, 48, 10, 1.15, 1.5, "unrouted", False, "owner"),
]


def _setup(layout, hidden=HIDDEN):
    """The stacked operands, the exchange's keywords and the shared-expert
    keyword of one layout (an index into LAYOUTS, or such a tuple), with
    token rows of ``hidden`` values."""
    dp_size, tp_size, num_tokens, topk, factor, route_factor, padded, skew, combine = (
        LAYOUTS[layout] if isinstance(layout, int) else layout
    )
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        tp_size, num_tokens, 64, topk=topk, skew=skew, hidden=hidden
    )
    if padded:
        weights = weights.reshape(8, num_tokens, topk).at[:, -5:].set(0)
        weights = weights.reshape(-1, topk)
    if padded == "unrouted":
        ids = ids.reshape(8, num_tokens, topk).at[:, -5:].set(-1).reshape(-1, topk)
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    owner = combine == "owner"
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        skip_padded_tokens=padded == "skip",
        capacity_factor=factor,
        route_factor=route_factor,
        row_gather=True,
        row_scatter=True,
        streamed_combine=not owner,
        owner_combine=owner,
        owner_tail=owner,
        sorted_plan=True,
        routing_dma=True,
        send_index_rows_minor=True,
        plan_kernel=True,
    )
    kwargs = {}
    if owner:
        rng = np.random.default_rng(3)
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, hidden)) / 8,
            jnp.bfloat16,
        )
    return stacked, common, kwargs


def _expect_branch(monkeypatch, layout, stacked):
    """Asserts that ``layout``'s routing takes the exchange LAYOUTS says (the
    skewed layout overflows, the others fit the capacity sizes), and makes
    the other exchange of the programs traced from here on return NaN rows
    (`poison_other_exchange`): their results are finite only if they take
    it. Returns that exchange as `capacity_branch` names it."""
    dp_size, tp_size, num_tokens, topk, factor, route_factor = LAYOUTS[layout][:6]
    _, _, branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert branch == ("overflow" if LAYOUTS[layout][7] else "capacity")
    poison_other_exchange(monkeypatch, branch)
    return branch


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_fp8_dispatch_is_close_to_bf16(monkeypatch, layout):
    """Every rank's result within fp8 rounding of the bf16 exchange, and every
    row within bf16 rounding of the bf16 exchange on the fp8-rounded tokens:
    TP 1 / 2 / 4, top-10 and top-2, padded tokens skipped, routed or
    unrouted, owner (with the shared expert and the owner tail) and streamed
    combine, and a step that overflows into the (bf16) full-size
    exchange. Each result comes from the exchange the step takes."""
    stacked, common, kwargs = _setup(layout)
    _expect_branch(monkeypatch, layout, stacked)
    run = jax.jit(functools.partial(ragged_a2a_moe, fp8_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert FP8_GATHER.search(lowered)
    base = np.asarray(
        jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked, **kwargs)
    )
    got = np.asarray(run(*stacked, **kwargs)).astype(np.float32)
    base = base.astype(np.float32)
    assert np.abs(base).max() > 0
    assert np.isfinite(base).all()
    assert np.isfinite(got).all()
    # fp8 e4m3 keeps 3 mantissa bits: ~2-3% relative rounding per input element,
    # averaged down by the matmuls.
    err = np.linalg.norm(got - base) / np.linalg.norm(base)
    assert err < 0.05, err
    # Per row: a misplaced or stale route row moves its token's row by ~1/K or
    # more, within the whole result's 5%. Where no step overflows, the expert
    # inputs are the tokens rounded through fp8: within bf16 rounding of the
    # bf16 exchange on those. The overflowing step's full-size exchange takes
    # the bf16 tokens.
    tokens = stacked[0] if LAYOUTS[layout][7] else _fp8_rounded(stacked[0])
    ref = jax.jit(functools.partial(ragged_a2a_moe, **common))(
        tokens, *stacked[1:], **kwargs
    )
    assert np.isfinite(np.asarray(ref).astype(np.float32)).all()
    _, worst, _ = _row_errors(got, ref)
    assert worst < SC_ROW_TOL, worst


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("fp8_dispatch", [False, True])
@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_route_plan_kernel_is_bitwise(monkeypatch, layout, fp8_dispatch):
    """Every rank's result with the route plan kernel equals the XLA route
    plan's bitwise, with bf16 and fp8 rows, in every layout above, from the
    exchange the step takes."""
    stacked, common, kwargs = _setup(layout)
    _expect_branch(monkeypatch, layout, stacked)
    common["fp8_dispatch"] = fp8_dispatch
    run = jax.jit(functools.partial(ragged_a2a_moe, route_plan_kernel=True, **common))
    # The kernel does not skip padded routes: such a layout keeps the XLA plan.
    skip = LAYOUTS[layout][6] == "skip"
    assert bool(ROUTE_PLAN.search(run.lower(*stacked, **kwargs).as_text())) != skip
    base = jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked, **kwargs)
    got = run(*stacked, **kwargs)
    assert np.abs(np.asarray(base).astype(np.float32)).max() > 0
    assert np.isfinite(np.asarray(base).astype(np.float32)).all()
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(base).view(np.uint16)
    )


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("route_plan_kernel", [False, True])
@pytest.mark.parametrize("layout", [0, 5, 10])
def test_fp8_row_gather_reads_only_the_rows_the_sources_send(
    monkeypatch, layout, route_plan_kernel
):
    """The capacity exchange's receive buffer of fp8 row words is
    uninitialized, so the fp8 row gather must read only the rows the sources
    send: with fp8 1.0 and NaN bytes in the others (past the received rows),
    every output bit of the same run with zeros there, with the XLA route
    plan and the route plan kernel: TP 4 and 2, owner and streamed combine,
    unrouted padded tokens."""
    stacked, common, kwargs = _setup(layout)
    _expect_branch(monkeypatch, layout, stacked)
    dp_size, tp_size, num_tokens, topk = LAYOUTS[layout][:4]
    rows, _ = exchange_capacity(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        factor=common["capacity_factor"],
        onehot_moe_permute_threshold=common["onehot_moe_permute_threshold"],
        use_sparse_core=True,
        route_factor=common["route_factor"],
    )
    common |= dict(fp8_dispatch=True, route_plan_kernel=route_plan_kernel)
    out = {}
    for fill in ("zeros", "garbage"):
        filled = fill_receive_buffers(monkeypatch, fill)
        run = jax.jit(functools.partial(ragged_a2a_moe, **common))
        out[fill] = np.asarray(run(*stacked, **kwargs))
        assert (jnp.dtype(jnp.uint32), rows) in filled, filled
    base, got = out["zeros"], out["garbage"]
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))


@pytest.mark.multichip
def test_route_plan_kernel_admission_counts_the_capacity_routes(monkeypatch):
    """The capacity exchange admits the route plan kernel by the VMEM of its
    capacity routes: with the budget at exactly that need, which ``rows *
    topk`` routes exceed, layout 0 still runs the kernel."""
    stacked, common, kwargs = _setup(0)
    dp_size, tp_size, num_tokens, topk = LAYOUTS[0][:4]
    rows, routes = exchange_capacity(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        factor=common["capacity_factor"],
        onehot_moe_permute_threshold=common["onehot_moe_permute_threshold"],
        use_sparse_core=True,
        route_factor=common["route_factor"],
    )
    shape = dict(
        num_members=dp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        tp_size=tp_size,
        rows=rows,
    )
    need = route_plan._vmem_bytes(**shape, routes=routes)
    assert route_plan._vmem_bytes(**shape, routes=rows * topk) > need
    monkeypatch.setattr(route_plan, "_VMEM_BUDGET", need)
    assert not route_plan.local_route_plan_supported(**shape, owner=True)
    assert route_plan.local_route_plan_supported(
        **shape, owner=True, owner_plan=True, routes=routes
    )
    run = jax.jit(functools.partial(ragged_a2a_moe, route_plan_kernel=True, **common))
    assert ROUTE_PLAN.search(run.lower(*stacked, **kwargs).as_text())


def _sc_layouts():
    """The owner-combine layouts without padded tokens skipped, all of which
    the SC dispatch takes."""
    return [
        i
        for i, layout in enumerate(LAYOUTS)
        if layout[-1] == "owner" and layout[6] != "skip"
    ]


def _sc_run(common, compiler_options, layers=1, first=0):
    """``layers`` exchanges back to back in one jit, each layer's routing the
    previous one's with the expert ids shifted (whole local blocks plus one;
    unrouted ids stay -1) and its tokens the previous layer's result; the
    first one is layer ``first``."""
    num_experts = 64

    def run(x, w1, w2, s1, s2, weights, ids, es, **kwargs):
        outs = []
        for layer in range(first, first + layers):
            shifted = (ids + layer * (num_experts // 8 + 1)) % num_experts
            shifted = jnp.where(ids < 0, ids, shifted)
            x = ragged_a2a_moe(
                x, w1, w2, s1, s2, weights, shifted, es, **common, **kwargs
            )
            outs.append(x)
        return jnp.stack(outs)

    return jax.jit(run, compiler_options=compiler_options)


def _fp8_rounded(x):
    """``x`` [..., H] rounded through fp8 e4m3 with its rows' scales
    (`_fp8_scales`, non-finite values as zeros), as bf16: the SC dispatch's
    rows times their scales, rounded to bf16."""
    rows = x.reshape(-1, HIDDEN)
    scale, inv = _fp8_scales(rows)
    xf = rows.astype(jnp.float32)
    q = (jnp.where(jnp.isfinite(xf), xf, 0.0) * inv[:, None]).astype(jnp.float8_e4m3fn)
    rounded = q.astype(jnp.float32) * scale[:, None]
    return rounded.astype(jnp.bfloat16).reshape(x.shape)


# Largest relative error of a result row of the SC dispatch against the bf16
# exchange on the same tokens rounded through fp8 (`_fp8_rounded`): the bf16
# rounding of those rows (2**-9 relative per element), averaged down by the
# matmuls. A misplaced or stale route row is off by ~1/K of its token's sum
# or more.
SC_ROW_TOL = 1e-2


def _check_sc_close(layout, *, layers, compiler_options):
    """Each layer's result with the SC dispatch against the bf16 exchange's
    on the same tokens (the SC run's previous result) rounded through fp8:
    through a chain of layers, the fp8 rounding of each layer's tokens
    amplifies the first layer's differences. The reference holds whether or
    not its capacity-sized step overflows into the bf16 full-size exchange.
    The SC program has no conditional: whole-group sizes need no full-size
    fallback."""
    stacked, common, kwargs = _setup(layout)
    common.update(route_plan_kernel=True)
    run = _sc_run(
        dict(common, fp8_dispatch=True, sc_dispatch=True), compiler_options, layers
    )
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert SC_DISPATCH.search(lowered)
    assert not FP8_GATHER.search(lowered)
    assert "stablehlo.case" not in lowered and "stablehlo.if" not in lowered
    got = run(*stacked, **kwargs)
    assert np.isfinite(np.asarray(got).astype(np.float32)).all()
    for layer in range(layers):
        x = _fp8_rounded(stacked[0] if layer == 0 else got[layer - 1])
        base = _sc_run(common, None, first=layer)(x, *stacked[1:], **kwargs)[0]
        assert np.abs(np.asarray(base).astype(np.float32)).max() > 0
        mean, worst, whole = _row_errors(got[layer], base)
        print(
            f"RESULT sc dispatch layout {layout} layer {layer}: row rel err "
            f"mean {mean:.2e} max {worst:.2e} whole {whole:.2e}"
        )
        assert worst < SC_ROW_TOL, (layer, worst)


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layout", _sc_layouts())
def test_sc_dispatch_is_close(layout):
    """Every rank's result with the SC dispatch within bf16 rounding of the
    bf16 exchange's on the tokens rounded through fp8, with the owner
    combine: TP 1 / 2 / 4, top-10 and top-2, routing skewed onto one DP
    member, and 92 and 128 tokens per engine (past the 64 tokens the send
    plan kernel's narrow layout takes)."""
    _check_sc_close(layout, layers=1, compiler_options=SC_FLAGS)


@pytest.mark.multichip
@pytest.mark.parametrize("layout", [0, 8])
def test_sc_dispatch_stands_alone(layout):
    """The SC dispatch asked for alone (no ``fp8_dispatch``, no
    ``route_plan_kernel``) lowers to the program it has with both: it brings
    its own fp8 rows and route plan kernel."""
    stacked, common, kwargs = _setup(layout)
    alone = _sc_run(dict(common, sc_dispatch=True), SC_FLAGS)
    both = dict(common, sc_dispatch=True, fp8_dispatch=True, route_plan_kernel=True)
    lowered = alone.lower(*stacked, **kwargs).as_text()
    assert SC_DISPATCH.search(lowered)
    assert lowered == _sc_run(both, SC_FLAGS).lower(*stacked, **kwargs).as_text()


@pytest.mark.multichip
def test_sc_dispatch_leaves_padded_route_skipping_to_the_capacity_exchange(
    monkeypatch,
):
    """With padded tokens skipped (layout 1) the SC dispatch is not taken:
    the layer lowers to the capacity exchange's program, which skips them,
    and warns why."""
    warned = _warnings(monkeypatch)
    stacked, common, kwargs = _setup(1)
    common.update(fp8_dispatch=True, route_plan_kernel=True)
    run = jax.jit(functools.partial(ragged_a2a_moe, sc_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not SC_DISPATCH.search(lowered)
    assert warned and all("skip_padded_tokens is on" in w for w in warned), warned
    # The SC dispatch's own warning, besides the route plan kernel's.
    sc_said = [w for w in warned if "a2a_sc_dispatch" in w]
    assert any("skip_padded_tokens is on" in w for w in sc_said), warned
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    num_warned = len(warned)
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()
    assert len(warned) == num_warned


# The knobs that warn where they do not apply.
KNOBS = ("fp8_dispatch", "route_plan_kernel", "fp8_combine")


def _warnings(monkeypatch):
    """The layer's warnings from now on, each once (as `warning_once` logs
    them)."""
    warned = {}
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core.logger",
        types.SimpleNamespace(
            warning_once=lambda msg, *a: warned.setdefault(msg % a),
            info_once=lambda *a: None,
        ),
    )
    return warned


@pytest.mark.multichip
def test_sc_dispatch_leaves_partial_fp8_tiles_to_the_capacity_exchange(monkeypatch):
    """48 routes per DP group (2 members of 12 tokens, top-2) are whole 16-row
    groups but not whole 32-row fp8 tiles, which the expert kernel needs for
    rows that land while it runs: the SC dispatch is not taken, the layer
    lowers to the capacity exchange's program and warns why."""
    warned = _warnings(monkeypatch)
    stacked, common, kwargs = _setup((2, 4, 12, 2, 2.0, 0.0, "", False, "owner"))
    run = jax.jit(functools.partial(ragged_a2a_moe, sc_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not SC_DISPATCH.search(lowered)
    assert any("48 landing rows" in w for w in warned), warned
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()


@pytest.mark.multichip
@pytest.mark.parametrize(
    "layout, change, reason",
    [
        (2, dict(fp8_dispatch=True, route_plan_kernel=True), None),
        (2, dict(fp8_dispatch=True, plan_kernel=False), "plan_kernel, row_scatter"),
        (2, dict(route_plan_kernel=True, plan_kernel=False), "plan_kernel option"),
        (1, dict(route_plan_kernel=True), "skip_padded_tokens is on"),
        (2, dict(fp8_dispatch=True, capacity_factor=0.0), "full-size exchange runs"),
        (2, dict(fp8_combine=True), "needs the SC dispatch"),
        (2, dict(fp8_combine=True, sc_dispatch=True, owner_tail=False), "owner tail"),
    ],
)
def test_knobs_that_do_not_apply_warn_why(monkeypatch, layout, change, reason):
    """fp8 dispatch rows, the route plan kernel and fp8 combine rows asked for
    where the step does not take them warn once with the reason, and only
    then."""
    warned = _warnings(monkeypatch)
    stacked, common, kwargs = _setup(layout)
    run = jax.jit(functools.partial(ragged_a2a_moe, **dict(common, **change)))
    run.lower(*stacked, **kwargs)
    knobs = [name for name in change if name in KNOBS]
    said = [w for w in warned if any(f"{knob} (" in w for knob in knobs)]
    if reason is None:
        assert not said, said
    else:
        assert said and reason in said[0], (said, list(warned))


@pytest.mark.multichip
@pytest.mark.parametrize("routing_dma", [True, False])
def test_fp8_dispatch_scales_ride_only_with_the_capacity_exchange(routing_dma):
    """Layout 2 with fp8 dispatch rows, the routing gathered by the remote-DMA
    all-gather or XLA's: at its capacity sizes the step moves fp8 rows; with
    sizes that hold every token slot (capacity factor 0) it runs the bf16
    full-size exchange alone and lowers to the program without fp8 dispatch
    rows (no row scales computed, none gathered with the routing)."""
    stacked, common, kwargs = _setup(2)
    common["routing_dma"] = routing_dma
    capacity = jax.jit(functools.partial(ragged_a2a_moe, fp8_dispatch=True, **common))
    assert FP8_GATHER.search(capacity.lower(*stacked, **kwargs).as_text())
    common["capacity_factor"] = 0.0
    run = jax.jit(functools.partial(ragged_a2a_moe, fp8_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not FP8_GATHER.search(lowered)
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()


@pytest.mark.multichip
@pytest.mark.parametrize("routing_dma", [True, False])
def test_fp8_dispatch_leaves_unscaled_experts_bf16(monkeypatch, routing_dma):
    """Layout 2 at its capacity sizes with unscaled (bf16) experts, as an
    MTP draft layer's exchange runs them, the routing gathered by the
    remote-DMA all-gather or XLA's: the fused kernel does not take them, so
    the capacity exchange moves bf16 rows, and with fp8 dispatch rows asked
    for the layer lowers to the program without them (no row scales
    computed, none gathered with the routing) and warns why."""
    warned = _warnings(monkeypatch)
    stacked, common, kwargs = _setup(2)
    common["routing_dma"] = routing_dma
    dp_size, tp_size = LAYOUTS[2][:2]
    x, _, _, _, _, weights, ids, es = stacked
    # Only the lowering runs: the experts' shapes and dtype are enough.
    local = 64 // (dp_size * tp_size)
    w1 = jax.ShapeDtypeStruct(
        (dp_size, tp_size, local, HIDDEN, 2 * INTER), jnp.bfloat16
    )
    w2 = jax.ShapeDtypeStruct((dp_size, tp_size, local, INTER, HIDDEN), jnp.bfloat16)
    args = (x, w1, w2, weights, ids, es)

    def lower(**options):
        call = functools.partial(ragged_a2a_moe, **common, **options)
        run = jax.jit(
            lambda x, w1, w2, w, i, e, **kw: call(x, w1, w2, None, None, w, i, e, **kw)
        )
        return run.lower(*args, **kwargs).as_text()

    lowered = lower(fp8_dispatch=True)
    assert not FP8_GATHER.search(lowered)
    assert lowered == lower()
    said = [w for w in warned if "fp8_dispatch (" in w]
    reason = "the fused expert kernel does not take the capacity exchange"
    assert said and reason in said[0], (said, list(warned))


@pytest.mark.multichip
@pytest.mark.parametrize(
    "refused, reason",
    [
        ("exchange_plan_supported", "exchange_plan_supported is False"),
        ("gather_rows_fit", "its row gather or row scatter is off"),
        ("send_rows_fit", "its row gather or row scatter is off"),
        ("_padded_gather_admitted", "its row gather or row scatter is off"),
    ],
)
def test_fp8_dispatch_needs_the_plan_kernel_and_the_row_copies(
    monkeypatch, refused, reason
):
    """Layout 2 at its capacity sizes where the plan kernel does not take the
    capacity exchange's shape, its row gather or row scatter does not fit
    VMEM, or the expert kernel does not take the row gather's 16-row tiles:
    the capacity exchange moves bf16 rows, and with fp8 dispatch rows asked
    for the layer lowers to the program without them (no row scales
    computed, none gathered with the routing) and warns why."""
    warned = _warnings(monkeypatch)
    monkeypatch.setattr(ram, refused, lambda *args, **kwargs: False)
    stacked, common, kwargs = _setup(2)
    run = jax.jit(functools.partial(ragged_a2a_moe, fp8_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not FP8_GATHER.search(lowered)
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()
    said = [w for w in warned if "fp8_dispatch (" in w]
    assert said and reason in said[0], (said, list(warned))


@pytest.mark.multichip
def test_fp8_dispatch_leaves_rows_of_partial_fp8_tiles_bf16(monkeypatch):
    """Layout 2 at its capacity sizes with hidden 2048, which fp8 rows (whole
    4096-value word tiles) do not take: the capacity exchange moves bf16 rows,
    and with fp8 dispatch rows asked for the layer lowers to the program
    without them (no row scales computed, none gathered with the routing) and
    warns why."""
    warned = _warnings(monkeypatch)
    stacked, common, kwargs = _setup(2, hidden=2048)
    run = jax.jit(functools.partial(ragged_a2a_moe, fp8_dispatch=True, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not FP8_GATHER.search(lowered)
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()
    said = [w for w in warned if "fp8_dispatch (" in w]
    reason = "fp8_rows_supported(hidden=2048) is False"
    assert said and reason in said[0], (said, list(warned))


# A wide decode layout: DP 16 x TP 4, 12 of 768 experts per rank, top-10,
# hidden 8192, 128 tokens per DP rank.
_SC_OPTIONS = dict(
    plan_kernel=True,
    row_gather=True,
    row_scatter=True,
    sorted_plan=True,
    owner_combine=True,
)
_SC_STEP = dict(
    options=_SC_OPTIONS,
    skip_padded_tokens=False,
    x_dtype=jnp.bfloat16,
    weights_dtype=jnp.bfloat16,
    num_tokens=128,
    hidden=8192,
    topk=10,
    dp_size=16,
    tp_size=4,
    local_num_experts=12,
)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "change, reason",
    [
        ({}, None),
        (dict(num_tokens=48), None),
        (
            dict(options=dict(_SC_OPTIONS, row_gather=False, owner_combine=False)),
            "row_gather, owner_combine",
        ),
        (dict(skip_padded_tokens=True), "skip_padded_tokens is on"),
        (dict(x_dtype=jnp.float32), "got float32 and bfloat16"),
        (dict(weights_dtype=jnp.float32), "got bfloat16 and float32"),
        (dict(hidden=2048), "fp8_rows_supported(hidden=2048) is False"),
        (dict(num_tokens=256), "num_tokens=256"),
        (dict(local_num_experts=24), "local_num_experts=24"),
        # DP 8 x TP 4 with 512 experts: 16 per rank, as many as the run table
        # holds.
        (dict(dp_size=8, local_num_experts=16), None),
        (dict(dp_size=8, local_num_experts=17), "local_num_experts=17"),
        # EP128 (DP 16 x TP 8): past the capacity exchange's plan kernel's 64
        # ranks, which the SC dispatch does not run.
        (dict(dp_size=16, tp_size=8, num_tokens=48, local_num_experts=16), None),
        (dict(num_tokens=5, topk=3, dp_size=1), "15 routes"),
    ],
)
def test_sc_dispatch_blocker_names_the_first_missed_requirement(change, reason):
    """The reason the fallback warning gives: none at the wide layout's decode
    steps (48 and 128 tokens per DP rank), else the first requirement the
    step misses, with its values."""
    blocker = _sc_dispatch_blocker(**dict(_SC_STEP, **change))
    if reason is None:
        assert blocker is None
    else:
        assert reason in blocker


# Row maxima on both sides of 448 * 2**-126 (~5.3e-36), below which amax / 448
# is not a normal float32, an all-zero row and ordinary rows.
TINY_AMAXES = np.array([0.0, 2e-38, 5e-37, 1e-36, 1e-35, 1e-30, 0.25, 3.0], np.float32)


def _check_tiny_row_scales(amax, scale, values):
    """Rows whose amax / 448 is a normal float32 keep it as their scale (largest
    fp8 value 448), the others take scale 1 and fp8 zeros; no fp8 value is NaN."""
    normal = amax / np.float32(448) >= np.finfo(np.float32).tiny
    assert np.isfinite(1 / scale).all()
    assert not np.isnan(values).any()
    np.testing.assert_allclose(scale[normal], amax[normal] / 448, rtol=1e-6)
    peaks = np.abs(values).reshape(len(values), -1).max(axis=1)
    np.testing.assert_array_equal(peaks[normal], 448)
    assert (scale[~normal] == 1).all()
    assert (values[~normal] == 0).all()


@pytest.mark.cpu_test
def test_fp8_dispatch_rows_of_tiny_tokens_are_zeros():
    """A token row too small for a normal fp8 scale leaves as fp8 zeros with
    scale 1, not as NaN (scale 0 and an infinite inverse)."""
    x = np.zeros((len(TINY_AMAXES), HIDDEN), np.float32)
    x[:, ::3] = TINY_AMAXES[:, None]
    x[:, 1::3] = -TINY_AMAXES[:, None] / 2
    x = jnp.asarray(x, jnp.bfloat16)
    scale, inv = _fp8_scales(x)
    with pltpu.force_tpu_interpret_mode():
        words = fp8_source_rows(x, inv)
    values = jax.lax.bitcast_convert_type(words, jnp.float8_e4m3fn)
    _check_tiny_row_scales(
        np.abs(np.asarray(x, np.float32)).max(axis=1),
        np.asarray(scale),
        np.asarray(values.astype(jnp.float32)),
    )


def test_fp8_dispatch_scales_count_non_finite_values_as_zeros():
    """Inf and NaN values of a token row count as zeros in its fp8 scale: the
    scale is its finite values' amax / 448 (1 for a row with none), and its
    inverse is finite."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, (5, HIDDEN)) * rng.choice([-1.0, 1.0], (5, HIDDEN))
    x = x.astype(np.float32)
    x[0, ::7] = np.inf
    x[1, ::5] = -np.inf
    x[2, ::9] = np.nan
    x[3] = np.where(np.arange(HIDDEN) % 2, np.inf, np.nan)
    x[4, :3] = [np.nan, np.inf, -np.inf]
    x = jnp.asarray(x, jnp.bfloat16)
    finite = np.asarray(x, np.float32)
    finite = np.where(np.isfinite(finite), finite, np.float32(0))
    amax = np.abs(finite).max(axis=1)
    scale, inv = _fp8_scales(x)
    np.testing.assert_allclose(
        np.asarray(scale), np.where(amax > 0, amax / 448, 1), rtol=1e-6
    )
    assert np.isfinite(np.asarray(inv)).all()


def _fp8_combine_rows(y):
    """The scales [m] and the fp8 values (as float32, in word order, [m, H]) of
    the fp8 combine rows `store_fp8_combine_rows` stores for y [m, 16, H / 16]."""

    def kernel(y_ref, out_ref):
        store_fp8_combine_rows(out_ref, y_ref[...])

    shape = (len(y), *fp8_combine_row_shape(HIDDEN))
    with pltpu.force_tpu_interpret_mode():
        rows = pl.pallas_call(
            kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.uint32)
        )(jnp.asarray(y))
    rows = np.asarray(rows)
    values = jax.lax.bitcast_convert_type(
        jnp.asarray(rows[:, :FP8_ROW_SUBLANES]), jnp.float8_e4m3fn
    )
    return (
        rows[:, FP8_ROW_SUBLANES, 0, 0].view(np.float32),
        np.asarray(values.astype(jnp.float32)).reshape(len(y), HIDDEN),
    )


@pytest.mark.cpu_test
def test_fp8_combine_rows_of_tiny_outputs_are_zeros():
    """An expert output row too small for a normal fp8 scale is stored as fp8
    zeros with scale 1, not as NaN, which the owner tail would add to its
    token."""
    y = np.zeros((len(TINY_AMAXES), 16, HIDDEN // 16), np.float32)
    y[:, :, ::2] = TINY_AMAXES[:, None, None]
    _check_tiny_row_scales(TINY_AMAXES, *_fp8_combine_rows(y))


@pytest.mark.cpu_test
def test_fp8_combine_rows_store_non_finite_outputs_as_zeros():
    """Inf and NaN values of an expert output row are stored as fp8 zeros: the
    row's scale is its finite values' (1 for a row with none) and no fp8 value
    is NaN, which the owner tail would add to its token."""
    rng = np.random.default_rng(0)
    shape = (5, 16, HIDDEN // 16)
    y = rng.uniform(0.5, 2.0, shape) * rng.choice([-1.0, 1.0], shape)
    y = y.astype(np.float32)
    y[0, 3, ::7] = np.inf
    y[1, 5, ::5] = -np.inf
    y[2, :, ::9] = np.nan
    y[3] = np.where(np.arange(HIDDEN // 16) % 2, np.inf, np.nan)
    y[4, 0, :3] = [np.nan, np.inf, -np.inf]
    finite = np.where(np.isfinite(y), y, np.float32(0)).reshape(len(y), HIDDEN)
    amax = np.abs(finite).max(axis=1)
    scale, values = _fp8_combine_rows(y)
    assert not np.isnan(values).any()
    np.testing.assert_allclose(scale, np.where(amax > 0, amax / 448, 1), rtol=1e-6)
    # The words hold each row's values in another order: compare them sorted.
    # Every finite value is at least amax / 4, far from fp8 zero.
    np.testing.assert_allclose(
        np.sort(values * scale[:, None], axis=1),
        np.sort(finite, axis=1),
        rtol=2**-4,
    )


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layout", [9, 4, 7])
def test_sc_dispatch_layers_back_to_back(layout):
    """Three layers in one jit, each routing differently, every one close to
    the bf16 exchange's on its tokens rounded through fp8: the dispatch's
    barrier and wave semaphores are reused from layer to layer."""
    _check_sc_close(layout, layers=3, compiler_options=SC_FLAGS)


_INSTRUCTION = re.compile(r"^\s+(?:ROOT\s+)?%([\w.\-]+)\s*=\s*(.*)$")
_COMPUTATION = re.compile(r"^(?:ENTRY\s+)?%([\w.\-]+)\s.*\{\s*$")


def _computations(text):
    """{name: [(instruction, right-hand side)]} of an HLO module's text, in
    the module's order (its schedule, once scheduled). An attribute may span
    lines (a kernel's metadata): its lines join their instruction's."""
    comps, name = {}, None
    for line in text.splitlines():
        head = _COMPUTATION.match(line)
        if head:
            name = head.group(1)
            comps[name] = []
        elif line.rstrip() == "}":
            name = None
        elif name is not None and (m := _INSTRUCTION.match(line)):
            comps[name].append(m.groups())
        elif name is not None and comps[name]:
            instr, rhs = comps[name][-1]
            comps[name][-1] = (instr, rhs + line.strip())
    return comps


def _refers(rhs, names):
    return any(re.search(rf"%{re.escape(n)}(?![\w.\-])", rhs) for n in names)


_ASYNC_NEXT = re.compile(r"async-(?:update|done)\(%([\w.\-]+)")


def _async_runs(instrs, kernel, comps):
    """The schedule positions of each async run (start, updates, done) of
    the SC kernel named ``kernel`` (not a longer name), in start order."""
    own = re.compile(rf"{re.escape(kernel)}(?![\w])")
    wrapped = [
        n
        for n, body in comps.items()
        if any(
            own.search(i) or ("custom-call(" in r and own.search(r)) for i, r in body
        )
    ]
    runs = []
    for pos, (name, rhs) in enumerate(instrs):
        # An update or done takes its run's previous op first.
        prev = _ASYNC_NEXT.search(rhs)
        for run, members in runs:
            if prev and prev.group(1) in members:
                run.append(pos)
                members.add(name)
                break
        else:
            if "async-start(" in rhs and (
                own.search(name) or _refers(rhs.replace("calls=", ""), wrapped)
            ):
                runs.append(([pos], {name}))
    return [run for run, _ in runs]


# Production's SC dispatch stages.
DRAIN_STAGES = ((2, 12000),)


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layers", [1, 3])
def test_sc_drain_runs_beside_the_expert_kernel(tmp_path, layers):
    """In the compiled program (128 tokens per engine and the tuned
    stages), every layer's drain, which holds the source rows until the
    dispatch's copies are done, exists, starts before its expert kernel and
    is waited for only after it: the expert kernel does not wait for it. XLA
    drops an op whose result nothing reads (it dropped the drain tied to the
    result by an optimization barrier) and then frees the source rows under
    the copies. Every layer's dispatch takes its rows and send table before
    the routing all-gather."""
    stacked, common, kwargs = _setup(8)
    common.update(
        fp8_dispatch=True,
        route_plan_kernel=True,
        sc_dispatch=True,
        sc_dispatch_stages=DRAIN_STAGES,
    )
    options = dict(SC_FLAGS, xla_dump_to=str(tmp_path), xla_dump_hlo_as_text=True)
    lowered = _sc_run(common, options, layers).lower(*stacked, **kwargs)
    hlo = lowered.as_text()
    assert LOCAL_SEND_PLAN.search(hlo)
    lowered.compile()
    dumps = [
        p.read_text()
        for p in tmp_path.glob("*after_optimizations.txt")
        if "gmm_v2_mlp_scatter" in p.read_text()
    ]
    assert dumps, sorted(p.name for p in tmp_path.iterdir())
    text = max(dumps, key=len)
    assert "sc_dispatch_drain" in text, "the drain is gone from the compiled program"
    comps = _computations(text)

    def expert_kernel(name, rhs):
        return "gmm_v2_mlp_scatter" in name + rhs and "custom-call(" in rhs

    homes = [n for n, body in comps.items() if any(expert_kernel(*i) for i in body)]
    assert homes, {n: len(body) for n, body in comps.items()}
    instrs = comps[homes[0]]
    gmms = [p for p, i in enumerate(instrs) if expert_kernel(*i)]
    gathers = [
        p
        for p, (name, rhs) in enumerate(instrs)
        if name.startswith("dma_all_gather") and "custom-call(" in rhs
    ]
    drains = _async_runs(instrs, "sc_dispatch_drain", comps)
    dispatches = _async_runs(instrs, "sc_dispatch", comps)
    # An async run's operands arrive with its last op before the done (its
    # operand-less start may be hoisted anywhere).
    runs = [r for r in dispatches + drains if len(r) > 1]
    first = max(0, min([r[-2] for r in runs] or [0]) - 3)
    last = min(len(instrs), max([*gmms, *(r[-1] for r in drains)]) + 3)
    ours = {p for r in drains for p in r}
    for pos in range(first, last):
        name, rhs = instrs[pos]
        if layers == 1 or "async-" in rhs or "custom-call(" in rhs:
            width = 400 if pos in ours else 150
            print(f"RESULT schedule {pos:5d} %{name} = {rhs[:width]}")
    print(
        f"RESULT routing all-gathers {gathers} dispatches {dispatches} "
        f"drains {drains} expert kernels {gmms}"
    )
    assert len(gmms) == layers and len(drains) == layers, (gmms, drains)
    for gmm, drain in zip(gmms, drains, strict=True):
        assert len(drain) > 1 and drain[-2] < gmm < drain[-1], (gmm, drain)
    assert len(gathers) == layers and len(dispatches) == layers
    for gather, dispatch in zip(gathers, dispatches, strict=True):
        # The dispatch takes its operands with the op before its done.
        assert len(dispatch) > 1, dispatch
        assert dispatch[-2] < gather, (gather, dispatch)


# The expert kernel with fp8 combine rows (gmm_v2_mlp_scatter's name).
FP8_COMBINE = re.compile(r"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*-f8c-t\b")


def _row_errors(got, base):
    """Relative error of every result row with a nonzero reference: the
    rows' (mean, max) and the whole result's."""
    got = np.asarray(got).astype(np.float32).reshape(-1, HIDDEN)
    base = np.asarray(base).astype(np.float32).reshape(-1, HIDDEN)
    norm = np.linalg.norm(base, axis=1)
    keep = norm > 0
    rows = np.linalg.norm(got - base, axis=1)[keep] / norm[keep]
    whole = np.linalg.norm(got - base) / np.linalg.norm(base)
    return rows.mean(), rows.max(), whole


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layout", _sc_layouts())
def test_fp8_combine_is_close_to_bf16(layout):
    """Every rank's result with fp8 combine rows (the owner tail dequantizing
    them) within fp8 rounding of the bf16 combine's, both over the SC
    dispatch: TP 1 / 2 / 4, top-10 and top-2, skewed routing. Prints the
    errors next to the dispatch's (against the bf16 exchange)."""
    stacked, common, kwargs = _setup(layout)
    common.update(route_plan_kernel=True)

    def run(**keywords):
        return jax.jit(
            functools.partial(ragged_a2a_moe, **common, **keywords),
            compiler_options=SC_FLAGS,
        )

    fp8 = dict(fp8_dispatch=True, sc_dispatch=True)
    combine = run(fp8_combine=True, **fp8)
    assert FP8_COMBINE.search(combine.lower(*stacked, **kwargs).as_text())
    base = run(**fp8)(*stacked, **kwargs)
    got = combine(*stacked, **kwargs)
    assert np.abs(np.asarray(base).astype(np.float32)).max() > 0
    assert np.isfinite(np.asarray(got).astype(np.float32)).all()
    mean, worst, whole = _row_errors(got, base)
    bf16 = run()(*stacked, **kwargs)
    d_mean, d_worst, d_whole = _row_errors(base, bf16)
    print(
        f"RESULT fp8 combine layout {layout}: row rel err "
        f"mean {mean:.4f} max {worst:.4f} whole {whole:.4f} | dispatch: "
        f"mean {d_mean:.4f} max {d_worst:.4f} whole {d_whole:.4f}"
    )
    # fp8 e4m3 rounds each route output by up to 1/16 relative; the K routes'
    # roundings and the bf16 shared partials average it down.
    assert whole < 0.05, whole
    assert worst < 0.1, worst


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("layout", [0, 4])
def test_fp8_combine_without_the_sc_dispatch_is_bf16(layout):
    """Without the SC dispatch, fp8 combine lowers to the bf16 combine's
    program (no fp8 combine rows in the expert kernel), and every rank's
    result equals the bf16 combine's bitwise."""
    stacked, common, kwargs = _setup(layout)
    common.update(route_plan_kernel=True)
    run = jax.jit(functools.partial(ragged_a2a_moe, fp8_combine=True, **common))
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert not FP8_COMBINE.search(lowered)
    assert lowered == base_run.lower(*stacked, **kwargs).as_text()
    base = base_run(*stacked, **kwargs)
    got = run(*stacked, **kwargs)
    assert np.abs(np.asarray(base).astype(np.float32)).max() > 0
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(base).view(np.uint16)
    )


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layout", [0, 4, 8])
def test_stage_slots_are_bitwise_with_sc_dispatch(layout):
    """With the SC dispatch and fp8 combine rows, every rank's result with 2
    row stage slots in the expert kernel bitwise the default's (4, which fit
    VMEM at these shapes), over three layers back to back: TP 4 and 1, 92 and
    128 tokens per engine."""
    stacked, common, kwargs = _setup(layout)
    common.update(
        fp8_dispatch=True, route_plan_kernel=True, sc_dispatch=True, fp8_combine=True
    )
    got = _sc_run(dict(common, scatter_stage_slots=2), SC_FLAGS, layers=3)
    base = _sc_run(common, SC_FLAGS, layers=3)
    for run, slots in ((got, 2), (base, 4)):
        lowered = run.lower(*stacked, **kwargs).as_text()
        assert SC_DISPATCH.search(lowered)
        assert re.search(rf"gmm_v2_mlp_scatter-[A-Za-z0-9_\-]*-s{slots}-c\d", lowered)
    base = np.asarray(base(*stacked, **kwargs))
    got = np.asarray(got(*stacked, **kwargs))
    assert np.abs(base.astype(np.float32)).max() > 0
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))


def _repeat_routes(stacked):
    """The operands with some tokens naming their first expert again in
    slots 2 and 5 (the same tokens on every TP rank of an engine), half of
    them with weight 0 in slot 2: a route skipped with the padded tokens
    (computed with weight 0 without that)."""
    weights, ids = np.array(stacked[5]), np.array(stacked[6])
    rng = np.random.default_rng(11)
    again = rng.random((ids.shape[0], 1, ids.shape[2])) < 0.3
    drop = again & (rng.random(again.shape) < 0.5)
    for k in (2, 5):
        ids[..., k] = np.where(again, ids[..., 0], ids[..., k])
    weights[..., 2] = np.where(drop, 0, weights[..., 2]).astype(weights.dtype)
    return (*stacked[:5], jnp.asarray(weights), jnp.asarray(ids), *stacked[7:])


# The paths that give each route of a token its own row at its owner (or, with
# the streamed combine, at its sender): bf16 rows (no MoE flags) and fp8 rows,
# each with the XLA route plan or the route plan kernel, and the SC dispatch.
REPEATED_EXPERT_PATHS = {
    "bf16": {},
    "bf16_plan_kernel": dict(route_plan_kernel=True),
    "xla_plan": dict(fp8_dispatch=True),
    "plan_kernel": dict(fp8_dispatch=True, route_plan_kernel=True),
    "sc_dispatch": dict(fp8_dispatch=True, route_plan_kernel=True, sc_dispatch=True),
}
# (layout, path): the owner tail at TP 4 and 2 (92, 48 and 128 tokens per
# engine) on every path; the owner tail with padded tokens skipped (48 tokens
# per engine) and the streamed combine on the paths without the SC dispatch,
# which takes neither.
REPEATED_EXPERT_CASES = [
    (layout, path)
    for layout in (0, 1, 2, 8, 5)
    for path in REPEATED_EXPERT_PATHS
    if layout in _sc_layouts() or path != "sc_dispatch"
]


@pytest.mark.multichip
# An owner tail waiting for rows that never land blocks the test in the
# runtime, where only the thread method's timeout ends it (and the session,
# which a halt ends too).
@pytest.mark.timeout(600, method="thread")
@pytest.mark.parametrize("layout, path", REPEATED_EXPERT_CASES)
def test_repeated_experts_match_the_returned_partials(monkeypatch, layout, path):
    """Tokens naming their first expert three times: every rank's result
    within fp8 rounding of the returned-partials exchange, which computes and
    sums each route on its own (with the owner combine, plus the shared
    partials). Where a token's repeated routes shared one owner-order
    position, the owner tail miscounted the rows landing for its chunks: the
    cores halted with rows left on its semaphore ("Semaphore ... has a
    nonzero value upon exit from a Mosaic kernel"), or the tail waited for
    rows that never land (a hang). Off the SC dispatch, the result comes
    from the capacity exchange."""
    stacked, common, kwargs = _setup(layout)
    stacked = _repeat_routes(stacked)
    keywords = REPEATED_EXPERT_PATHS[path]
    owner = common["owner_tail"]
    sc_dispatch = keywords.get("sc_dispatch", False)
    plain = (
        "mesh",
        "topk",
        "activation",
        "use_sparse_core",
        "onehot_moe_permute_threshold",
    )
    returned = jax.jit(
        functools.partial(ragged_a2a_moe, **{k: common[k] for k in plain})
    )(*stacked)
    # A repeated expert takes none of a token's rows to more ranks and leaves
    # every rank's routes far below the capacity routes: the steps still fit
    # the capacity sizes.
    branch = _expect_branch(monkeypatch, layout, stacked)
    run = jax.jit(
        functools.partial(ragged_a2a_moe, **common, **keywords),
        compiler_options=SC_FLAGS if sc_dispatch else None,
    )
    lowered = run.lower(*stacked, **kwargs).as_text()
    # The taken exchange's fused expert kernel (the SC dispatch's is on the
    # capacity exchange's id), with the owner tail where the layout has one.
    taken = scatter_kernel(exchange_collective_id(branch), tail=owner)
    assert taken.search(lowered)
    if not owner:
        assert not OWNER_TAIL.search(lowered)
    assert bool(SC_DISPATCH.search(lowered)) == sc_dispatch
    # The route plan kernel does not skip padded routes (layout 1).
    kernel = "route_plan_kernel" in keywords and LAYOUTS[layout][6] != "skip"
    assert bool(ROUTE_PLAN.search(lowered)) == kernel
    fp8_gather = "fp8_dispatch" in keywords and not sc_dispatch
    assert bool(FP8_GATHER.search(lowered)) == fp8_gather
    got = np.asarray(run(*stacked, **kwargs)).astype(np.float32)
    assert np.isfinite(got).all()
    want = np.asarray(returned).astype(np.float32)
    if owner:
        # Every TP rank holds the engine's sum with the shared partials.
        want = want + np.asarray(kwargs["shared"]).astype(np.float32)
        want = np.broadcast_to(want.sum(axis=1, keepdims=True), want.shape)
    assert np.abs(want).max() > 0
    for r in range(got.shape[1]):
        mean, worst, whole = _row_errors(got[:, r], want[:, r])
        print(
            f"RESULT repeated experts layout {layout} {path} TP rank {r}: row rel "
            f"err mean {mean:.4f} max {worst:.4f} whole {whole:.4f}"
        )
        # fp8 e4m3 inputs: ~3% relative rounding per route output, and the
        # bf16 sums. A dropped or doubled route moves its token's row by
        # its weight's share (~10% or more).
        assert whole < 0.05 and worst < 0.1, (r, worst, whole)


@pytest.mark.multichip
@pytest.mark.timeout(1200, method="thread")
@pytest.mark.parametrize(
    "layout, stages", [(8, ((2, 8000),)), (4, ((1, 4000), (3, 2000)))]
)
def test_sc_dispatch_stages_are_bitwise(layout, stages):
    """Three layers back to back in one jit, each routing differently: every
    rank's result with the SC dispatch paused before its later waves
    (``stages``: one stage, and two) equals the unpaused dispatch's bitwise,
    fp8 combine rows on: TP 4 and 1, 128 and 24 tokens per engine."""
    stacked, common, kwargs = _setup(layout)
    common.update(
        fp8_dispatch=True, route_plan_kernel=True, sc_dispatch=True, fp8_combine=True
    )
    run = _sc_run(dict(common, sc_dispatch_stages=stages), SC_FLAGS, layers=3)
    unstaged = _sc_run(common, SC_FLAGS, layers=3)
    lowered = run.lower(*stacked, **kwargs).as_text()
    assert LOCAL_SEND_PLAN.search(lowered)
    # The pauses live in the dispatch kernels: without them the program is
    # the unstaged one.
    assert lowered != unstaged.lower(*stacked, **kwargs).as_text()
    got = np.asarray(run(*stacked, **kwargs))
    base = np.asarray(unstaged(*stacked, **kwargs))
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))


@pytest.mark.multichip
@pytest.mark.timeout(900, method="thread")
@pytest.mark.parametrize("layout", [8, 4])
def test_sc_dispatch_takes_the_tuned_stages_of_its_layout(monkeypatch, layout):
    """Without asked-for stages, the SC dispatch takes `tuned_stages`' for its
    layout on this chip: the program is the unstaged one while TUNED_STAGES
    does not list the layout, and the one with those stages asked for once it
    does (lowered only): TP 4 and 1."""
    stacked, common, kwargs = _setup(layout)
    common.update(
        fp8_dispatch=True, route_plan_kernel=True, sc_dispatch=True, fp8_combine=True
    )
    dp_size, tp_size, _, topk = LAYOUTS[layout][:4]

    def lowered(**stages):
        run = _sc_run(dict(common, **stages), SC_FLAGS)
        return run.lower(*stacked, **kwargs).as_text()

    unstaged = lowered(sc_dispatch_stages=())
    assert LOCAL_SEND_PLAN.search(unstaged)
    assert lowered() == unstaged
    chip = pltpu.get_tpu_info().chip_version
    # 64 experts over the 8 ranks.
    layout_key = StageLayout(chip, dp_size, tp_size, 8, HIDDEN, topk)
    monkeypatch.setitem(TUNED_STAGES, layout_key, DRAIN_STAGES)
    staged = lowered(sc_dispatch_stages=DRAIN_STAGES)
    assert staged != unstaged
    assert lowered() == staged
