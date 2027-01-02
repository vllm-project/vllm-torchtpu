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
"""Ragged all-to-all EP exchange whose expert kernel sends the output rows back."""

import dataclasses
import functools
import re
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    SCATTER_KERNEL_ID,
    capacity_branch,
    capacity_checks,
    exchange_collective_id,
    poison_exchange,
    poison_other_exchange,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2 import (
    MLP_VMEM_LIMIT_FRACTION,
    ScatterStage,
    mlp_unsupported_reason,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange_gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core as ram
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    CAPACITY_EXCHANGE_COLLECTIVE_ID,
    DP_AXIS,
    FULL_EXCHANGE_COLLECTIVE_ID,
    TP_AXIS,
    _capacity_overflow,
    _member_index,
    _sender_routes,
    exchange_capacity,
    owner_order,
    owner_sum_kernel,
    ragged_a2a_moe,
    route_order,
    sender_sum_kernel,
)

HIDDEN = 2048
INTER = 512
BF16 = ml_dtypes.bfloat16


def _kernels_in(run, *args, **kwargs):
    """The text of the jitted ``run``'s lowered program and the collective
    ids of its fused expert kernels."""
    text = run.lower(*args, **kwargs).as_text()
    return text, set(SCATTER_KERNEL_ID.findall(text))


def test_route_order_groups_routes_by_member():
    """A permutation per token: in-group routes first by expert id (members in
    DP order, each member's experts ascending), then the others in k order."""
    rng = np.random.default_rng(0)
    ids = np.stack([rng.choice(64, 10, replace=False) for _ in range(32)])
    ids[3, 4] = -1
    in_group = (ids >= 0) & ((ids // 8) % 2 == 0)
    got = np.asarray(route_order(jnp.asarray(ids, jnp.int32), jnp.asarray(in_group)))
    for t in range(ids.shape[0]):
        assert sorted(got[t]) == list(range(10))
        inside = [k for k in range(10) if in_group[t, k]]
        outside = [k for k in range(10) if not in_group[t, k]]
        want = sorted(inside, key=lambda k: ids[t, k]) + outside
        assert [int(np.argwhere(got[t] == j)[0, 0]) for j in range(10)] == want


def test_owner_order_is_a_permutation_with_repeated_ids():
    """Repeated expert ids (a routing simulator may draw them) keep their k
    order, so no two routes of a token share a receive row."""
    ids = np.asarray([[5, 3, 5, -1, 3, 9], [0, 1, 2, 3, 4, 5]], np.int32)
    mesh = dict(dp_size=2, tp_size=2, local_num_experts=2)
    got = np.asarray(owner_order(jnp.asarray(ids), **mesh))
    for t, order in enumerate(_owner_order_np(ids, 2, 2, 2)):
        assert sorted(got[t]) == list(range(ids.shape[1]))
        assert [int(np.argwhere(got[t] == j)[0, 0]) for j in range(6)] == order


def test_scatter_admission_checks_the_fused_kernel_on_the_local_routes(monkeypatch):
    """The combines call the fused expert kernel themselves, so they take it
    on its own admission, without the local MoE's expert MLP switch (decode
    path a2a_fused_expert_mlp)."""
    checked = []

    def mlp_unsupported_reason(rows, *args, **kwargs):
        checked.append(rows.shape)

    monkeypatch.setattr(exchange_gmm, "mlp_unsupported_reason", mlp_unsupported_reason)
    assert _scatter_moe_supported()
    assert checked == [(480, HIDDEN)]


@pytest.mark.parametrize("refusal", ["owner_output_mode", "dense_expert_kernel"])
def test_scatter_admission_refuses_steps_fused_moe_func_runs_elsewhere(
    monkeypatch, refusal
):
    """fused_moe_func leaves the local-routes path with owner_output_mode on,
    and may take the dense-expert kernel up to its token threshold; the
    scatter admission refuses both, so the fused kernel's rows stay the ones
    fused_moe_func computes on overflow steps. It reads the mode it is
    passed, not TPU_MOE_OWNER_OUTPUT_MODE, and the threshold it is passed,
    not main's TPU_MOE_DENSE_EXPERT_THRESHOLD (both set the other way
    here)."""
    monkeypatch.setattr(
        exchange_gmm, "mlp_unsupported_reason", lambda *args, **kwargs: None
    )
    monkeypatch.setenv("TPU_MOE_OWNER_OUTPUT_MODE", "on")
    # The step's token count.
    monkeypatch.setattr(fused_moe_gmm, "_DENSE_EXPERT_THRESHOLD", 96)
    assert _scatter_moe_supported()
    overrides = {}
    if refusal == "owner_output_mode":
        overrides["owner_output_mode"] = "on"
    else:
        overrides["dense_expert_threshold"] = 96
    assert not _scatter_moe_supported(**overrides)


def test_scatter_admission_counts_the_expert_kernel_row_stages(monkeypatch):
    """The expert kernel's row stage slots count against its VMEM: its default
    3 slots fit, 1024 do not, and the admission refuses them instead of
    leaving the kernel to fail at compile."""
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(
            mxu_column_size=256,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=0,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: 8
            * (32 // jax.dtypes.itemsize_bits(dtype)),
        ),
    )
    assert _scatter_moe_supported()
    assert _scatter_moe_supported(stage=ScatterStage(3))
    assert not _scatter_moe_supported(stage=ScatterStage(1024))


# A planned owner combine with the SC dispatch, per rank at DP 8 x TP 4
# (EP 32): 104 tokens per DP rank land as 832 rows and
# 8,320 routes on 16 fp4 experts (H 8192, I 2048, scale blocks of 256), with
# the top-10 owner tail, 4 shared-expert partials per token and fp8 combine
# rows.
DECODE_STAGE = ScatterStage(3, (10, 4), fp8_combine=True, wave=True)


def _decode_stage(monkeypatch, vmem_limit_bytes=None):
    """`scatter_moe_stage` of the DP 8 x TP 4 decode's expert kernel on a TPU v7x
    core under the kernel's VMEM limit ``vmem_limit_bytes`` (default: its
    own), and the bytes the kernel holds in VMEM with each slot count it
    tried (from its refusal at a 1-byte limit)."""
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    held = {}

    def reason(*args, stage, **kwargs):
        refusal = mlp_unsupported_reason(
            *args, stage=stage, vmem_limit_bytes=1, **kwargs
        )
        held[stage.slots] = int(re.search(r"holds (\d+) bytes", refusal).group(1))
        return mlp_unsupported_reason(
            *args, stage=stage, vmem_limit_bytes=vmem_limit_bytes, **kwargs
        )

    monkeypatch.setattr(exchange_gmm, "mlp_unsupported_reason", reason)
    experts, hidden, inter, routes = 16, 8192, 2048, 8320
    fp4, f32 = jnp.float4_e2m1fn, jnp.float32
    stage = exchange_gmm.scatter_moe_stage(
        jax.ShapeDtypeStruct((832, hidden), jnp.bfloat16),
        jax.ShapeDtypeStruct((experts, hidden, 2 * inter), fp4),
        jax.ShapeDtypeStruct((experts, inter, hidden), fp4),
        jax.ShapeDtypeStruct((experts, hidden // 256, 2 * inter), f32),
        jax.ShapeDtypeStruct((experts, inter // 256, hidden), f32),
        stage=DECODE_STAGE,
        num_routes=routes,
        max_local_routes=routes,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=0,
        row_gather=True,
    )
    return stage, held


def test_decode_expert_kernel_takes_four_stage_slots(monkeypatch):
    """The DP 8 x TP 4 decode's expert kernel takes 4 row stage slots
    on a TPU v7x core: with them it fits the kernel's VMEM limit."""
    stage, held = _decode_stage(monkeypatch)
    assert stage == dataclasses.replace(DECODE_STAGE, slots=4)
    assert held[4] <= int(64 * 1024 * 1024 * MLP_VMEM_LIMIT_FRACTION)


def test_expert_kernel_falls_back_to_three_stage_slots(monkeypatch):
    """Under a VMEM limit that holds the decode's expert kernel with 3 row
    stage slots but not 4, it takes 3; under one that holds neither, None:
    the exchange runs without the kernel."""
    four = _decode_stage(monkeypatch)[1][4]
    stage, held = _decode_stage(monkeypatch, four - 1)
    assert stage == dataclasses.replace(DECODE_STAGE, slots=3)
    assert held[3] < four
    assert _decode_stage(monkeypatch, held[3])[0] == stage
    assert _decode_stage(monkeypatch, held[3] - 1)[0] is None


def _scatter_moe_supported(**overrides):
    """`scatter_moe_supported` for 96 tokens and 480 local routes of four fp4
    experts with 3-D f32 scales in blocks of 256; ``overrides`` replace
    arguments."""
    experts, fp4 = 4, jnp.float4_e2m1fn
    args = dict(
        hidden_states=jax.ShapeDtypeStruct((96, HIDDEN), jnp.bfloat16),
        w1=jax.ShapeDtypeStruct((experts, HIDDEN, 2 * INTER), fp4),
        w2=jax.ShapeDtypeStruct((experts, INTER, HIDDEN), fp4),
        w1_scale=jax.ShapeDtypeStruct((experts, HIDDEN // 256, 2 * INTER), jnp.float32),
        w2_scale=jax.ShapeDtypeStruct((experts, INTER // 256, HIDDEN), jnp.float32),
        num_routes=960,
        max_local_routes=480,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=960,
    )
    return exchange_gmm.scatter_moe_supported(**(args | overrides))


def _sds(*shape, dtype=jnp.float4_e2m1fn):
    return jax.ShapeDtypeStruct(shape, dtype)


# One broken condition each, with gmm_v2_mlp's admission stubbed to accept.
_SCATTER_REFUSALS = {
    "no w1 scale": dict(w1_scale=None),
    "no w2 scale": dict(w2_scale=None),
    "no SparseCore": dict(use_sparse_core=False),
    "routes past the one-hot bound": dict(onehot_moe_permute_threshold=479),
    "routes past the row cap": dict(
        num_routes=8192, max_local_routes=4112, onehot_moe_permute_threshold=8192
    ),
    "w1 and w2 dtypes differ": dict(w2=_sds(4, INTER, HIDDEN, dtype=jnp.float8_e4m3fn)),
    "packed weights": dict(
        w1=_sds(4, HIDDEN, 2 * INTER, dtype=jnp.uint8),
        w2=_sds(4, INTER, HIDDEN, dtype=jnp.uint8),
        rhs_quant_dtype=jnp.float4_e2m1fn,
    ),
    "compact uint8 w1 scale": dict(
        w1_scale=_sds(4, HIDDEN // 256, 2 * INTER, dtype=jnp.uint8)
    ),
    "compact uint8 w2 scale": dict(
        w2_scale=_sds(4, INTER // 256, HIDDEN, dtype=jnp.uint8)
    ),
    "w1 rows other than hidden": dict(w1=_sds(4, HIDDEN // 2, 2 * INTER)),
    "w2 columns other than hidden": dict(w2=_sds(4, INTER, HIDDEN // 2)),
    "f32 rows": dict(hidden_states=_sds(96, HIDDEN, dtype=jnp.float32)),
    "rows of part of a tile": dict(
        hidden_states=_sds(96, 1024, dtype=jnp.bfloat16),
        w1=_sds(4, 1024, 2 * INTER),
        w2=_sds(4, INTER, 1024),
    ),
}


@pytest.mark.parametrize("case", sorted(_SCATTER_REFUSALS))
def test_scatter_admission_refuses_each_unsupported_shape(monkeypatch, case):
    monkeypatch.setattr(
        exchange_gmm, "mlp_unsupported_reason", lambda *args, **kwargs: None
    )
    assert _scatter_moe_supported()
    assert not _scatter_moe_supported(**_SCATTER_REFUSALS[case])


@pytest.mark.parametrize("name", ["w1_scale", "w2_scale"])
def test_the_planned_scatter_refuses_compact_uint8_scales(name):
    """`fused_moe_scatter_planned` raises on a compact 3D uint8 scale instead
    of handing its E4M3 bytes to the expert kernel as numbers."""
    scales = dict(
        w1_scale=jnp.zeros((4, HIDDEN // 256, 2 * INTER), jnp.float32),
        w2_scale=jnp.zeros((4, INTER // 256, HIDDEN), jnp.float32),
    )
    scales[name] = jnp.zeros(scales[name].shape, jnp.uint8)
    # The scales are checked first; the other operands are not read.
    unused = jnp.zeros((16,), jnp.int32)
    with pytest.raises(ValueError, match=f"Compact 3D uint8 {name}"):
        exchange_gmm.fused_moe_scatter_planned(
            unused,
            unused,
            unused,
            scales["w1_scale"],
            scales["w2_scale"],
            *(unused,) * 6,
            activation="silu",
            num_recv_rows=16,
            axis=DP_AXIS,
            num_members=1,
            collective_id=0,
        )


# Local routes past the one-hot bound, the expert kernel's row cap (4096
# rows), or both (4112 routes, bound 960).
_ROUTE_BOUNDS = {
    "one-hot bound": _SCATTER_REFUSALS["routes past the one-hot bound"],
    "row cap": _SCATTER_REFUSALS["routes past the row cap"],
    "both": dict(num_routes=8192, max_local_routes=4112),
}


@pytest.mark.parametrize("row_gather", [False, True])
@pytest.mark.parametrize("bound", sorted(_ROUTE_BOUNDS))
def test_scatter_admission_of_gathered_rows_skips_the_route_bounds(
    monkeypatch, bound, row_gather
):
    """Routes whose rows come from the row gather (``row_gather``) skip the
    one-hot permute, and the expert kernel computes only the routes a step
    has: local routes past the one-hot bound, the row cap or both are taken
    with it and refused without it."""
    monkeypatch.setattr(
        exchange_gmm, "mlp_unsupported_reason", lambda *args, **kwargs: None
    )
    supported = _scatter_moe_supported(**_ROUTE_BOUNDS[bound], row_gather=row_gather)
    assert supported is row_gather


@pytest.mark.parametrize(
    "overrides, supported",
    [
        # The 3-D scales gain their unit axis before gmm_v2_mlp's admission.
        ({}, True),
        # Block-16 scales apply before the matmul, which gmm_v2_mlp refuses.
        (
            dict(
                w1_scale=_sds(4, HIDDEN // 16, 2 * INTER, dtype=jnp.float32),
                w2_scale=_sds(4, INTER // 16, HIDDEN, dtype=jnp.float32),
            ),
            False,
        ),
    ],
)
def test_scatter_admission_takes_gmm_v2_mlp_admission(
    monkeypatch, overrides, supported
):
    monkeypatch.setattr(
        "vllm_torchtpu.models.qwen3_5.experimental.kernels.gmm_v2.pltpu.get_tpu_info",
        lambda: SimpleNamespace(
            mxu_column_size=256,
            num_lanes=128,
            vmem_capacity_bytes=64 * 1024 * 1024,
            smem_capacity_bytes=1024 * 1024,
            fp8_ops_per_second=0,
            int8_ops_per_second=0,
            get_sublane_tiling=lambda dtype: 8
            * (32 // jax.dtypes.itemsize_bits(dtype)),
        ),
    )
    assert _scatter_moe_supported(**overrides) is supported


def _sender_sum(
    recv,
    topk_ids,
    topk_weights,
    *,
    member_index,
    dp_size,
    skip_padded_tokens,
    dtype,
):
    """The jnp formulation of `sender_sum_kernel`: this rank's [S, H] sum of
    the expert outputs its tokens' routes got back.

    ``recv`` [K * S, 16, H / 16] holds route ``j`` of token ``t`` (in
    ``route_order``) at row ``j * S + t``, unweighted. As the combine of the
    returned partials: per member, its routes weighted and summed in f32 in its
    expert order and rounded once to the activation dtype; then the members'
    partials summed in f32 in DP order and rounded once.
    """
    num_tokens, topk = topk_ids.shape
    member_s, valid_s, weight_s = _sender_routes(
        topk_ids,
        topk_weights,
        member_index=member_index,
        dp_size=dp_size,
        skip_padded_tokens=skip_padded_tokens,
        dtype=dtype,
    )
    rows = recv.reshape(topk, num_tokens, *recv.shape[1:])
    shape = (num_tokens,) + recv.shape[1:]
    info = jnp.finfo(dtype)

    def round_to(a):
        # The rounding a returned partial gets in memory. A convert pair to
        # ``dtype`` and back may be folded away by XLA; reduce_precision is not.
        return jax.lax.reduce_precision(
            a, exponent_bits=info.nexp, mantissa_bits=info.nmant
        )

    bcast = (slice(None),) + (None,) * (len(shape) - 1)
    acc = jnp.zeros(shape, jnp.float32)
    out = jnp.zeros(shape, jnp.float32)
    for j in range(topk):
        prod = jnp.where(
            valid_s[j][bcast],
            weight_s[j][bcast] * rows[j].astype(jnp.float32),
            0.0,
        )
        if j:
            acc = jnp.where((member_s[j] == member_s[j - 1])[bcast], acc, 0.0)
        acc = acc + prod
        end = member_s[j] < dp_size
        if j + 1 < topk:
            end = end & (member_s[j + 1] != member_s[j])
        out = out + jnp.where(end[bcast], round_to(acc), 0.0)
    return out.astype(dtype).reshape(num_tokens, -1)


def _sender_sum_reference(rows, ids, weights, member, dp_size, skip_padded):
    """Per member: its routes in expert order, products and sums in f32, one
    bf16 rounding; then the members' partials summed in f32 in DP order."""
    num_tokens, topk = ids.shape
    w = weights.astype(BF16).astype(np.float32)
    w = np.where(np.isfinite(w), w, 0)
    out = np.zeros((num_tokens, rows.shape[-1]), np.float32)
    for t in range(num_tokens):
        order = route_order_np(ids[t], member[t] < dp_size)
        for d in range(dp_size):
            acc = np.zeros(rows.shape[-1], np.float32)
            hit = False
            for j in range(topk):
                k = order.index(j)
                if member[t, k] != d:
                    continue
                hit = True
                if skip_padded and w[t, k] == 0:
                    continue
                acc = acc + np.float32(w[t, k]) * rows[t, j].astype(np.float32)
            if hit:
                out[t] = out[t] + acc.astype(BF16).astype(np.float32)
    return out.astype(BF16)


def route_order_np(ids, in_group):
    keys = [(0, int(ids[k]), k) if in_group[k] else (1, k, k) for k in range(len(ids))]
    ranked = sorted(range(len(ids)), key=lambda k: keys[k])
    order = [0] * len(ids)
    for j, k in enumerate(ranked):
        order[k] = j
    return order


@pytest.mark.parametrize("skip_padded", [False, True])
def test_sender_sum_matches_reference(skip_padded):
    dp_size, tp_size, local, num_tokens, topk = 4, 2, 4, 6, 10
    rng = np.random.default_rng(1)
    ids = np.stack(
        [
            rng.choice(dp_size * tp_size * local, topk, replace=False)
            for _ in range(num_tokens)
        ]
    ).astype(np.int32)
    weights = rng.uniform(0.01, 1.0, size=ids.shape).astype(np.float32)
    weights[0, :3] = 0
    weights[1, 2] = np.nan
    ep_rank = 2  # DP position 1, TP rank 0
    member_index = functools.partial(
        _member_index,
        ep_rank=jnp.int32(ep_rank),
        dp_size=dp_size,
        tp_size=tp_size,
        local_num_experts=local,
    )
    member = np.asarray(member_index(jnp.asarray(ids)))
    # Zero and NaN weights on routes members of this group serve.
    in_group = np.argwhere(member < dp_size)
    weights[tuple(in_group[0])] = 0
    weights[tuple(in_group[1])] = np.nan
    w = weights.astype(BF16).astype(np.float32)
    zero = ~(np.isfinite(w) & (w != 0))
    rows = (
        rng.standard_normal((num_tokens, topk, HIDDEN))
        * np.exp2(rng.integers(-6, 6, size=(num_tokens, topk, 1)))
    ).astype(BF16)
    # Slots of routes no member of this group serves, and with skip_padded
    # those of zero-weight routes, are never written.
    for t in range(num_tokens):
        order = route_order_np(ids[t], member[t] < dp_size)
        for k in range(topk):
            if member[t, k] >= dp_size or (skip_padded and zero[t, k]):
                rows[t, order[k]] = np.nan
    got = _sender_sum(
        jnp.asarray(rows.transpose(1, 0, 2)).reshape(
            topk * num_tokens, 16, HIDDEN // 16
        ),
        jnp.asarray(ids),
        jnp.asarray(weights, jnp.bfloat16),
        member_index=member_index,
        dp_size=dp_size,
        skip_padded_tokens=skip_padded,
        dtype=jnp.bfloat16,
    )
    want = _sender_sum_reference(rows, ids, weights, member, dp_size, skip_padded)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), want.view(np.uint16))


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


def _inputs(num_ranks, tp_size, num_tokens, num_experts, *, topk, skew, seed=0):
    key = jax.random.key(seed * 1000 + num_ranks * 100 + num_tokens + skew)
    kx, kl, k1, k2 = jax.random.split(key, 4)
    engines = num_ranks // tp_size
    x = (jax.random.normal(kx, (engines, 1, num_tokens, HIDDEN)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, HIDDEN)).reshape(-1, HIDDEN)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, num_experts))
    if skew:
        local = num_experts // num_ranks
        owner_dp = (jnp.arange(num_experts) // local) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, num_experts))
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits.reshape(-1, num_experts)), topk)
    w1 = jax.random.normal(k1, (num_experts, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = jnp.arange(num_ranks, dtype=jnp.int32) * (num_experts // num_ranks)
    return x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids.astype(jnp.int32), es


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("factor", [0.0, 0.5, 2.0])
# The last column: the exchanges the step's results at factor 0.5 and 2.0
# come from, as `capacity_branch` names them (factor 0: "full"). Uniform
# routing reaches a rank with probability 0.236 per token at top-2 and 0.77
# at top-10: the 2.0 "capacity" sizes sit at least 6 standard deviations
# above every rank's rows and routes, the uniform "overflow" ones at least
# 1.6 below each rank's mean rows, so that some rank of 8 overflows them with
# probability above 1 - 1e-9. The skewed routing puts nearly every route on
# DP position 0's ranks: at DP 4 each receives 73.6 of the 96 token rows on
# average (standard deviation 4.1), at DP 8 rank 0 receives all 96, past 48.
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,skew,padded,branches",
    [
        (8, 1, 12, 2, False, False, ("overflow", "capacity")),
        (8, 1, 12, 2, True, False, ("overflow", "overflow")),
        (8, 1, 24, 10, False, False, ("overflow", "full")),
        (8, 1, 24, 10, False, True, ("overflow", "full")),
        (4, 2, 24, 10, False, False, ("overflow", "full")),
        (4, 2, 24, 2, True, False, ("overflow", "overflow")),
        (2, 4, 48, 10, False, False, ("overflow", "full")),  # dp2 x tp4
    ],
)
def test_streamed_combine_matches_returned_partials(
    monkeypatch, dp_size, tp_size, num_tokens, topk, skew, padded, branches, factor
):
    """Bitwise the returned-partials exchange where no member serves three or
    more routes of one token (top-2); otherwise the members' f32 sums may round
    differently in the last place. Both programs check the step against the
    capacity sizes, and the result comes from the exchange the step
    takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=topk, skew=skew
    )
    if padded:
        weights = weights.reshape(8, num_tokens, topk).at[:, -5:].set(0)
        weights = weights.reshape(-1, topk)
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        skip_padded_tokens=padded,
        capacity_factor=factor,
    )
    rows, routes, branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=0.0,
    )
    assert branch == {0.0: "full", 0.5: branches[0], 2.0: branches[1]}[factor]
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    base = np.asarray(jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked))
    want_checks = set() if branch == "full" else {(rows, routes)}
    assert set(checks) == want_checks
    # The checks of the streamed program alone.
    checks.clear()
    run = jax.jit(functools.partial(ragged_a2a_moe, streamed_combine=True, **common))
    # The fused kernel of the exchange the step takes and the sum kernel ran
    # (no fallback to the partials).
    text, ids_seen = _kernels_in(run, *stacked)
    assert str(exchange_collective_id(branch)) in ids_seen
    assert "ragged_a2a_sender_sum" in text
    got = np.asarray(run(*stacked))
    assert set(checks) == want_checks
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    assert np.isfinite(got.astype(np.float32)).all()
    if topk <= 2:
        np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))
    else:
        b, g = base.astype(np.float32), got.astype(np.float32)
        differ = (got.view(np.uint16) != base.view(np.uint16)).mean()
        assert differ < 1e-3, differ
        np.testing.assert_allclose(g, b, rtol=2**-7, atol=1e-6)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
def test_streamed_combine_runs_both_capacity_branches(monkeypatch):
    """One step that fits the capacity buffers, one that overflows them, through
    the same jitted program (the overflowing step's capacity kernel sends
    nothing and expects nothing). With the full-size exchange's rows NaN, the
    program returns the capacity exchange's rows on the step that fits and
    NaN rows on the one that overflows."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(4, 2), (DP_AXIS, TP_AXIS))
    common = dict(
        mesh=mesh,
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(4 * 24 * 2),
        capacity_factor=2.0,
    )
    args = _inputs(8, 2, 24, 64, topk=2, skew=False)
    # Every route on experts 0 and 1, both on rank 0: rank 0 receives all 96
    # token rows.
    forced_ids = jnp.broadcast_to(jnp.asarray([0, 1], jnp.int32), args[6].shape)
    # The capacity sizes are 48 rows and 96 routes: top-2, so a rank's routes
    # stay within 96 while its rows stay within 48. Under the uniform top-2
    # routing a token reaches a given rank with probability
    # 1 - (56/64) * (55/63) = 0.236, so a rank receives 22.7 of the 96 token
    # rows on average (standard deviation 4.2) and each (engine, TP position)
    # sends as many (standard deviation 3.2): 48 rows sit at least 6 standard
    # deviations above every count.
    routings = ((args[6], "capacity"), (forced_ids, "overflow"))
    sizes = set()
    for ids, want in routings:
        rows, routes, branch = capacity_branch(
            ids,
            dp_size=4,
            tp_size=2,
            num_tokens=24,
            topk=2,
            local_num_experts=8,
            capacity_factor=2.0,
            route_factor=0.0,
        )
        assert branch == want
        sizes.add((rows, routes))
    checks = capacity_checks(monkeypatch)
    base_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    streamed_run = jax.jit(
        functools.partial(ragged_a2a_moe, streamed_combine=True, **common)
    )
    stacked = tuple(a.reshape(4, 2, -1, *a.shape[1:]) for a in args)
    # Both programs check the routing against the same sizes, each on its own.
    base_run.lower(*stacked)
    assert set(checks) == sizes
    checks.clear()
    # Both branches run the fused kernel, each on its own collective id.
    text, ids_seen = _kernels_in(streamed_run, *stacked)
    assert set(checks) == sizes
    assert ids_seen == {
        str(FULL_EXCHANGE_COLLECTIVE_ID),
        str(CAPACITY_EXCHANGE_COLLECTIVE_ID),
    }
    assert "ragged_a2a_sender_sum" in text
    steps = []
    for ids, want in routings:
        stacked = tuple(
            a.reshape(4, 2, -1, *a.shape[1:]) for a in (*args[:6], ids, args[7])
        )
        base = np.asarray(base_run(*stacked)).view(np.uint16)
        got = np.asarray(streamed_run(*stacked)).view(np.uint16)
        np.testing.assert_array_equal(got, base)
        steps.append((stacked, want, base))
    # The streamed program traced again (a new function) with the full-size
    # exchange's rows NaN.
    poison_exchange(monkeypatch, "full")
    marked_run = jax.jit(
        functools.partial(ragged_a2a_moe, streamed_combine=True, **common)
    )
    for stacked, want, base in steps:
        got = np.asarray(marked_run(*stacked))
        if want == "capacity":
            np.testing.assert_array_equal(got.view(np.uint16), base)
        else:
            assert np.isnan(got.astype(np.float32)).all()


@pytest.mark.multichip
@pytest.mark.parametrize("owner_output_mode", ["off", "on"])
def test_owner_output_mode_reaches_the_local_moe_and_its_admission(
    monkeypatch, owner_output_mode
):
    """Every fused_moe_func call and fused-kernel admission the exchange
    traces gets its owner_output_mode: "on" leaves both exchanges without the
    fused kernel (their local MoE runs fused_moe_func), "off" runs it in
    both."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(4, 2), (DP_AXIS, TP_AXIS))
    args = _inputs(8, 2, 24, 64, topk=2, skew=False)
    stacked = tuple(a.reshape(4, 2, -1, *a.shape[1:]) for a in args)
    seen = []

    def spy(name):
        real = getattr(ram, name)

        def call(*args, **kwargs):
            seen.append((name, kwargs.get("owner_output_mode")))
            return real(*args, **kwargs)

        return call

    for name in ("fused_moe_func", "scatter_moe_supported"):
        monkeypatch.setattr(ram, name, spy(name))
    run = jax.jit(
        functools.partial(
            ragged_a2a_moe,
            mesh=mesh,
            topk=2,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=resolve_onehot_permute_threshold(4 * 24 * 2),
            owner_output_mode=owner_output_mode,
            capacity_factor=2.0,
            streamed_combine=True,
        )
    )
    _, ids_seen = _kernels_in(run, *stacked)
    assert {mode for _, mode in seen} == {owner_output_mode}
    names = {name for name, _ in seen}
    if owner_output_mode == "on":
        assert names == {"fused_moe_func", "scatter_moe_supported"}
        assert not ids_seen
    else:
        assert "scatter_moe_supported" in names
        assert ids_seen == {
            str(FULL_EXCHANGE_COLLECTIVE_ID),
            str(CAPACITY_EXCHANGE_COLLECTIVE_ID),
        }


@pytest.mark.parametrize(
    "threshold, admitted",
    [
        (0, {48: True, 96: True}),
        (48, {48: False, 96: True}),
        (96, {48: False, 96: False}),
    ],
)
def test_dense_expert_threshold_reaches_the_local_moe_and_its_admission(
    monkeypatch, threshold, admitted
):
    """Every fused_moe_func call and fused-kernel admission the exchange
    traces gets its dense_expert_threshold, which the admission compares with
    the rows its exchange receives: at DP 4 x TP 2, 24 tokens per DP rank,
    top-2 and capacity factor 2, the capacity exchange receives 48 rows and
    the full-size exchange 96, so a threshold of 48 refuses the fused kernel
    for the capacity exchange only and one of 96 for both. Traced on an
    abstract mesh: the admission stand-in records the real answer
    (gmm_v2_mlp's admission stubbed to accept) and refuses, so both exchanges
    run fused_moe_func, whose stand-in records its threshold."""
    monkeypatch.setattr(
        exchange_gmm, "mlp_unsupported_reason", lambda *args, **kwargs: None
    )
    answers, seen = {}, set()

    def supported(lhs, *experts, **kwargs):
        real = exchange_gmm.scatter_moe_supported(lhs, *experts, **kwargs)
        answers[lhs.shape[0]] = real
        seen.add(("scatter_moe_supported", kwargs.get("dense_expert_threshold")))
        return False

    def local_moe(received, *args, **kwargs):
        seen.add(("fused_moe_func", kwargs.get("dense_expert_threshold")))
        return jnp.zeros_like(received)

    monkeypatch.setattr(ram, "scatter_moe_supported", supported)
    monkeypatch.setattr(ram, "fused_moe_func", local_moe)
    mesh = jax.sharding.AbstractMesh((4, 2), (DP_AXIS, TP_AXIS))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(DP_AXIS, TP_AXIS)
    )

    def rank_arrays(*shape, dtype):
        return jax.ShapeDtypeStruct((4, 2, *shape), dtype, sharding=sharding)

    local, fp4 = 8, jnp.float4_e2m1fn
    args = (
        rank_arrays(24, HIDDEN, dtype=jnp.bfloat16),
        rank_arrays(local, HIDDEN, 2 * INTER, dtype=fp4),
        rank_arrays(local, INTER, HIDDEN, dtype=fp4),
        rank_arrays(local, HIDDEN // 256, 2 * INTER, dtype=jnp.float32),
        rank_arrays(local, INTER // 256, HIDDEN, dtype=jnp.float32),
        rank_arrays(24, 2, dtype=jnp.bfloat16),
        rank_arrays(24, 2, dtype=jnp.int32),
        rank_arrays(1, dtype=jnp.int32),
    )
    run = functools.partial(
        ragged_a2a_moe,
        mesh=mesh,
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=4 * 24 * 2,
        dense_expert_threshold=threshold,
        capacity_factor=2.0,
        streamed_combine=True,
    )
    jax.jit(run).trace(*args)
    assert answers == admitted
    assert seen == {
        ("scatter_moe_supported", threshold),
        ("fused_moe_func", threshold),
    }


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_tokens", [92, 48, 12, 7])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_sender_sum_kernel_matches_reference(num_tokens, skip_padded):
    """The sending-side sum kernel is bitwise the jnp formulation, with
    stale NaN rows where no output comes back, which stay out of the sums."""
    _require_tpu()
    dp_size, tp_size, local, topk = 8, 4, 16, 10
    rng = np.random.default_rng(num_tokens)
    ids = np.stack(
        [
            rng.choice(dp_size * tp_size * local, topk, replace=False)
            for _ in range(num_tokens)
        ]
    ).astype(np.int32)
    weights = rng.uniform(0.01, 1.0, size=ids.shape).astype(np.float32)
    weights[0, :3] = 0
    member_index = functools.partial(
        _member_index,
        ep_rank=jnp.int32(5),
        dp_size=dp_size,
        tp_size=tp_size,
        local_num_experts=local,
    )
    member = np.asarray(member_index(jnp.asarray(ids)))
    # A zero-weight route a member of this group serves.
    weights[tuple(np.argwhere(member < dp_size)[0])] = 0
    rows = (
        rng.standard_normal((topk * num_tokens, HIDDEN))
        * np.exp2(rng.integers(-8, 8, size=(topk * num_tokens, 1)))
    ).astype(BF16)
    # Rows no output comes back for hold stale NaN.
    for t in range(num_tokens):
        order = route_order_np(ids[t], member[t] < dp_size)
        for k in range(topk):
            if member[t, k] >= dp_size or (skip_padded and weights[t, k] == 0):
                rows[order[k] * num_tokens + t] = np.nan
    recv = jnp.asarray(rows).reshape(topk * num_tokens, 16, HIDDEN // 16)
    common = dict(
        member_index=member_index,
        dp_size=dp_size,
        skip_padded_tokens=skip_padded,
        dtype=jnp.bfloat16,
    )
    args = (recv, jnp.asarray(ids), jnp.asarray(weights, jnp.bfloat16))
    want = jax.jit(functools.partial(_sender_sum, **common))(*args)
    got = jax.jit(functools.partial(sender_sum_kernel, **common))(*args)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )
    assert np.isfinite(np.asarray(got, np.float32)).all()


@pytest.mark.tpu_test
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("num_tokens", [4, 12, 13, 22, 24, 92])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_owner_sum_kernel_matches_reference(
    tp_size, num_tokens, with_shared, skip_padded
):
    """The owner-side sum kernel is bitwise a reference over routing built in
    NumPy, on the last owner's block of an engine (padded tokens where tp
    does not divide the tokens), with zero, negative and NaN weights, and
    stale NaN rows where no output comes."""
    _require_tpu()
    dp_size, local, topk = 8 // tp_size, 8, 10
    mesh = dict(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    blk = -(-num_tokens // tp_size)
    real = num_tokens - (tp_size - 1) * blk
    rng = np.random.default_rng(10 * num_tokens + tp_size)
    ids = np.stack(
        [rng.choice(dp_size * tp_size * local, topk, replace=False) for _ in range(blk)]
    ).astype(np.int32)
    weights = rng.uniform(0.01, 1.0, size=ids.shape).astype(np.float32)
    # NaN, negative and zero weights on the first owned token; every weight
    # zero on the second, where there is one.
    weights[0, 3] = np.nan
    weights[0, 5] *= -1
    weights[0, 7] = 0
    if blk > 1:
        weights[1] = 0
    ids[real:] = -1
    weights[real:] = 0
    weights = weights.astype(BF16)
    tp_s, dp_s, sent_s, weight_s = _owner_routes_np(
        ids, weights, dp_size, tp_size, local, skip_padded
    )
    rows = (
        rng.standard_normal((topk, blk, HIDDEN))
        * np.exp2(rng.integers(-8, 8, size=(topk, blk, 1)))
    ).astype(BF16)
    # Rows no output comes for hold stale NaN.
    rows[~sent_s] = np.nan
    recv = jnp.asarray(rows.reshape(topk * blk, 16, HIDDEN // 16))
    shared = None
    if with_shared:
        shared = jnp.asarray(
            rng.standard_normal((tp_size * blk, 16, HIDDEN // 16)) / 4, jnp.bfloat16
        )
    want = jax.jit(functools.partial(_owner_sum_reference, tp_size=tp_size))(
        recv, tp_s, dp_s, sent_s, weight_s, shared=shared
    )
    common = dict(skip_padded_tokens=skip_padded, dtype=jnp.bfloat16, **mesh)
    got = jax.jit(functools.partial(owner_sum_kernel, **common))(
        recv, jnp.asarray(ids), jnp.asarray(weights), shared=shared
    )
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


def _owner_order_np(ids, dp_size, tp_size, local):
    """Per token, its route indices in owner order: by the TP rank of the
    expert, then its DP position, then the local expert; routes naming no
    expert of the mesh last, by k."""
    num_ranks = dp_size * tp_size

    def key(row, k):
        e = int(row[k])
        rank = e // local
        if e < 0 or rank >= num_ranks:
            return (1, k)
        return (0, ((rank % tp_size) * dp_size + rank // tp_size) * local + e % local)

    return [sorted(range(len(row)), key=lambda k: key(row, k)) for row in ids]


def _owner_routes_np(ids, weights, dp_size, tp_size, local, skip_padded):
    """Per owner-order position and token ([K, N] each): the TP rank of the
    route's expert (``tp_size``: none), its DP position, whether an output
    comes for it, and its weight in f32 (non-finite weights read as 0)."""
    num_tokens, topk = ids.shape
    tp = np.full((topk, num_tokens), tp_size, np.int32)
    dp = np.zeros((topk, num_tokens), np.int32)
    sent = np.zeros((topk, num_tokens), bool)
    w = weights.astype(np.float32)
    w = np.where(np.isfinite(w), w, np.float32(0))
    weight = np.zeros((topk, num_tokens), np.float32)
    for i, order in enumerate(_owner_order_np(ids, dp_size, tp_size, local)):
        for j, k in enumerate(order):
            e = int(ids[i, k])
            rank = e // local
            weight[j, i] = w[i, k]
            if e < 0 or rank >= dp_size * tp_size:
                continue
            tp[j, i], dp[j, i] = rank % tp_size, rank // tp_size
            sent[j, i] = not (skip_padded and w[i, k] == 0)
    return tp, dp, sent, weight


def _owner_sum_reference(recv, tp_s, dp_s, sent_s, weight_s, *, tp_size, shared):
    """The owned tokens' sums from ``recv`` [K * N, 16, H / 16] in owner
    order. Per TP rank of the experts: per DP member, its routes' products
    summed in f32 in expert order and rounded once; the members summed in
    f32 and rounded once; with ``shared`` [tp * N, 16, H / 16] each rank's
    partial plus its shared partial rounded once; the ranks summed in f32 in
    rank order and rounded once."""
    topk, num_tokens = tp_s.shape
    rows = recv.reshape(topk, num_tokens, -1).astype(jnp.float32)

    def rnd(a):
        return jax.lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7)

    def col(a):
        return a[:, None]

    acc_m = acc_r = out = jnp.zeros(rows.shape[1:], jnp.float32)
    parts = [jnp.zeros(rows.shape[1:], jnp.float32) for _ in range(tp_size)]
    for j in range(topk):
        prod = jnp.where(col(sent_s[j]), col(weight_s[j]) * rows[j], 0.0)
        if j:
            new_r = tp_s[j] != tp_s[j - 1]
            new_m = new_r | (dp_s[j] != dp_s[j - 1])
            acc_r = jnp.where(col(new_r), 0.0, acc_r)
            acc_m = jnp.where(col(new_m), 0.0, acc_m)
        acc_m = acc_m + prod
        group = tp_s[j] < tp_size
        if j + 1 < topk:
            end_r = tp_s[j + 1] != tp_s[j]
            end_m = end_r | (dp_s[j + 1] != dp_s[j])
        else:
            end_r = end_m = jnp.ones_like(group)
        acc_r = acc_r + jnp.where(col(group & end_m), rnd(acc_m), 0.0)
        if shared is None:
            out = out + jnp.where(col(group & end_r), rnd(acc_r), 0.0)
        else:
            parts = [
                jnp.where(col(group & end_r & (tp_s[j] == r)), rnd(acc_r), parts[r])
                for r in range(tp_size)
            ]
    if shared is not None:
        sh = shared.reshape(tp_size, num_tokens, -1).astype(jnp.float32)
        for r in range(tp_size):
            out = out + rnd(sh[r] + parts[r])
    return out.astype(jnp.bfloat16)


def _tp_sum_f32(partials):
    """Sum over the TP axis (axis 1) in f32 in rank order, one rounding."""
    acc = partials[:, 0].astype(np.float32)
    for r in range(1, partials.shape[1]):
        acc = acc + partials[:, r].astype(np.float32)
    return acc.astype(BF16)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("with_shared", [False, True])
# The last column: the exchange the step's result comes from, as
# `capacity_branch` names it. Top-10 at factor 2 sizes the rows past the
# group's tokens. Under uniform top-2 a rank receives 22.7 of the 96 token
# rows on average (standard deviation 4.2): the 16 rows at factor 0.5 sit 1.6
# standard deviations below, and some rank of 8 overflows them with
# probability above 1 - 1e-9.
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,factor,branch",
    [
        (2, 4, 24, 10, 0.0, "full"),  # dp2 x tp4
        (4, 2, 24, 10, 2.0, "full"),
        (4, 2, 24, 2, 0.5, "overflow"),
        (2, 4, 22, 10, 0.0, "full"),  # tokens not a multiple of tp: padded owner blocks
        (2, 4, 12, 10, 0.0, "full"),  # three owned tokens per core
        (2, 4, 4, 10, 0.0, "full"),  # one owned token per core
        (2, 4, 13, 10, 0.0, "full"),
        (2, 4, 92, 10, 0.0, "full"),  # 92 tokens per engine
    ],
)
def test_owner_combine_matches_tp_sum(
    monkeypatch, dp_size, tp_size, num_tokens, topk, factor, branch, with_shared
):
    """Owner mode returns every TP rank the engine's tokens summed over TP,
    bitwise the returned-partials path plus (the shared partial, rounded per
    rank, and) an f32 rank-order TP sum, from the exchange the step takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=topk, skew=False
    )
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        capacity_factor=factor,
    )
    rows, routes, got_branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=0.0,
    )
    assert got_branch == branch
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    shared = None
    if with_shared:
        rng = np.random.default_rng(3)
        shared = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    base = np.asarray(jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked))
    assert np.isfinite(base.astype(np.float32)).all()
    want_checks = set() if branch == "full" else {(rows, routes)}
    assert set(checks) == want_checks
    # The checks of the owner program alone.
    checks.clear()
    if shared is not None:
        base = (base.astype(np.float32) + np.asarray(shared).astype(np.float32)).astype(
            BF16
        )
    want = _tp_sum_f32(base)
    run = jax.jit(functools.partial(ragged_a2a_moe, owner_combine=True, **common))
    # The fused kernel of the exchange the step takes and the owner sum kernel
    # ran (no fallback TP sum).
    text, ids_seen = _kernels_in(run, *stacked, shared=shared)
    assert str(exchange_collective_id(branch)) in ids_seen
    assert "ragged_a2a_owner_sum" in text
    got = np.asarray(run(*stacked, shared=shared))
    for r in range(tp_size):
        np.testing.assert_array_equal(got[:, r].view(np.uint16), want.view(np.uint16))
    assert set(checks) == want_checks


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,factor",
    [
        (2, 4, 24, 10, 0.0),
        (2, 4, 22, 10, 0.0),
        (2, 4, 96, 10, 0.0),
        (4, 2, 24, 2, 2.0),  # fits the capacity buffers
    ],
)
def test_owner_combine_without_fused_kernel_adds_shared_and_tp_sum(
    monkeypatch, dp_size, tp_size, num_tokens, topk, factor, with_shared
):
    """Paths that do not take the fused kernel (prefill-size steps) return the
    returned-partials result plus the shared partial (when the layer has one),
    summed over TP with the owner ranks' arithmetic (f32, rank order, one
    rounding), from the full-size exchange and from a capacity exchange the
    step fits."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=topk, skew=False
    )
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    # Threshold 0: every step takes the SparseCore path, never the fused kernel.
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=0,
        capacity_factor=factor,
    )
    sizes = set()
    if factor:
        # Fewer capacity rows than group tokens and no rank past them: the
        # capacity exchange's result is returned, not the full-size one's.
        rows, routes = exchange_capacity(
            dp_size=dp_size,
            tp_size=tp_size,
            num_tokens=num_tokens,
            topk=topk,
            local_num_experts=8,
            factor=factor,
            onehot_moe_permute_threshold=0,
            use_sparse_core=True,
        )
        assert rows < dp_size * num_tokens
        gathered = ids.reshape(dp_size, tp_size, num_tokens, topk)[:, 0]
        assert not _capacity_overflow(
            gathered, tp_size=tp_size, local_num_experts=8, rows=rows, routes=routes
        )
        sizes.add((rows, routes))
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, "capacity" if factor else "full")
    shared = None
    if with_shared:
        rng = np.random.default_rng(4)
        shared = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    base = np.asarray(jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked))
    # Both programs check the step against the capacity sizes, each on its own.
    assert set(checks) == sizes
    checks.clear()
    if shared is not None:
        base = (base.astype(np.float32) + np.asarray(shared).astype(np.float32)).astype(
            BF16
        )
    want = _tp_sum_f32(base)
    # The partials that owner_tp_sum sums in the programs traced from here on.
    tp_sums = []
    real_tp_sum = ram.owner_tp_sum

    def tp_sum(partial, **kwargs):
        tp_sums.append(partial.shape)
        return real_tp_sum(partial, **kwargs)

    monkeypatch.setattr(ram, "owner_tp_sum", tp_sum)
    run = jax.jit(functools.partial(ragged_a2a_moe, owner_combine=True, **common))
    # Neither the fused kernel nor the owner sum kernel ran; owner_tp_sum
    # summed each rank's partial.
    text, ids_seen = _kernels_in(run, *stacked, shared=shared)
    assert not ids_seen and "ragged_a2a_owner_sum" not in text
    assert set(tp_sums) == {(num_tokens, HIDDEN)}
    got = np.asarray(run(*stacked, shared=shared))
    assert np.isfinite(got.astype(np.float32)).all()
    for r in range(tp_size):
        np.testing.assert_array_equal(got[:, r].view(np.uint16), want.view(np.uint16))
    assert set(checks) == sizes
