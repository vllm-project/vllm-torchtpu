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
"""FP8 experts (fp8 e4m3 weights, K-major, with float32 scales per 256 rows
along K, as the FP8 MoE method installs them) through the exchange's expert
GMMs (`ops/gmm.py`, bf16 activations, run by the fused-MoE copy
`ops/fused_moe.py`) and the ragged all-to-all exchange: the grouped-matmul
path stays within bf16 rounding of a float32 MoE on the dequantized weights;
the exchange with the owner combine matches the all-gather path whether or
not its fused expert kernel takes the experts; and the SC dispatch with fp8
rows stays within bf16 rounding of the bf16 exchange on the tokens rounded
through fp8."""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops import exchange_gmm, gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.fused_moe import fused_moe_func
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    _fp8_scales,
    ragged_a2a_moe,
)

# fp8 rows travel as uint32 words [8, H / 32] of whole tiles: H % 4096 == 0.
HIDDEN = 4096
INTER = 512
NUM_EXPERTS = 64
BLOCK = 256
# The fused expert kernel in a lowered program, and the SC dispatch.
SCATTER_KERNEL = re.compile(r"gmm_v2_mlp_scatter-")
SC_DISPATCH = re.compile(r"\bsc_dispatch\b(?!_)")
SC_FLAGS = dict(xla_mosaic_unsafe_allow_multicore_remote_dma=True)
# Largest relative error of a result row against its reference: bf16
# rounding of the GMM outputs and the combine, averaged down by the matmuls.
# A route with a wrong scale block or a misplaced row is off by far more.
ROW_TOL = 2e-2


def _require_tpu_devices(count):
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < count:
        pytest.skip(f"needs {count} TPU devices")
    return devices[:count]


def _quantize_fp8_kmajor(w):
    """[E, K, N] float32 -> (fp8 e4m3 [E, K, N], float32 [E, K / BLOCK, 1, N]):
    one absmax scale per BLOCK rows of K and output column."""
    e, k, n = w.shape
    blocks = w.reshape(e, k // BLOCK, BLOCK, n)
    scale = jnp.max(jnp.abs(blocks), axis=2, keepdims=True) / 448.0
    scale = jnp.where(scale == 0, 1.0, scale)
    q = (blocks / scale).astype(jnp.float8_e4m3fn).reshape(e, k, n)
    return q, scale.astype(jnp.float32)


def _dequantize(q, scale):
    e, k, n = q.shape
    blocks = q.astype(jnp.float32).reshape(e, k // BLOCK, BLOCK, n)
    return (blocks * scale).reshape(e, k, n)


def _experts(seed, num_experts=NUM_EXPERTS, hidden=HIDDEN):
    """FP8 experts whose scale blocks differ by up to x16 along K, so a GMM
    that pairs a row block with the wrong scale block is visibly off."""
    k1, k2, k3, k4 = jax.random.split(jax.random.key(seed), 4)

    def weight(key, skey, k, n):
        w = jax.random.normal(key, (num_experts, k, n)) / 8
        spread = 2.0 ** jax.random.randint(skey, (num_experts, k // BLOCK, 1, n), -2, 3)
        w = (w.reshape(num_experts, k // BLOCK, BLOCK, n) * spread).reshape(w.shape)
        return _quantize_fp8_kmajor(w)

    w1, s1 = weight(k1, k2, hidden, 2 * INTER)
    w2, s2 = weight(k3, k4, INTER, hidden)
    return w1, w2, s1, s2


def _dense_moe(x, w1, w2, s1, s2, topk_weights, topk_ids):
    """The float32 MoE on the dequantized experts: silu(gate) * up, then down,
    summed with the routing weights."""
    w1, w2 = _dequantize(w1, s1), _dequantize(w2, s2)
    xf = x.astype(jnp.float32)
    h = jnp.einsum("th,ehn->ten", xf, w1, precision="highest")
    act = jax.nn.silu(h[..., :INTER]) * h[..., INTER:]
    out = jnp.einsum("tei,eih->teh", act, w2, precision="highest")
    onehot = jax.nn.one_hot(topk_ids, w1.shape[0], dtype=jnp.float32)
    combine = (onehot * topk_weights[..., None].astype(jnp.float32)).sum(axis=1)
    return jnp.einsum("te,teh->th", combine, out, precision="highest")


def _row_errors(got, ref):
    """Relative error of every result row with a nonzero reference: the
    rows' (mean, max)."""
    got = np.asarray(got).astype(np.float32).reshape(-1, HIDDEN)
    ref = np.asarray(ref).astype(np.float32).reshape(-1, HIDDEN)
    norm = np.linalg.norm(ref, axis=1)
    keep = norm > 0
    rows = np.linalg.norm(got - ref, axis=1)[keep] / norm[keep]
    return rows.mean(), rows.max()


@pytest.mark.tpu_test
@pytest.mark.parametrize("fused_expert_mlp", [False, True])
def test_fp8_expert_gmms_match_the_dequantized_moe(fused_expert_mlp):
    """The fused-MoE copy's expert GMMs (bf16 activations) on FP8 experts with
    256-row scale blocks: within bf16 rounding of the float32 MoE on the
    dequantized weights, as two gmm_v2 kernels and as one gmm_v2_mlp. Prints
    the error of main's GMMs, which quantize the activations, next to it."""
    _require_tpu_devices(1)
    num_tokens, topk, num_experts = 64, 4, 8
    w1, w2, s1, s2 = _experts(5, num_experts=num_experts)
    kx, kr = jax.random.split(jax.random.key(6))
    x = (jax.random.normal(kx, (num_tokens, HIDDEN)) / 4).astype(jnp.bfloat16)
    scores = jax.nn.softmax(jax.random.normal(kr, (num_tokens, num_experts)))
    topk_weights, topk_ids = jax.lax.top_k(scores, topk)
    topk_weights = topk_weights.astype(jnp.bfloat16)
    topk_ids = topk_ids.astype(jnp.int32)
    # Every expert is local (the copy is EP only).
    args = (x, w1, w2, s1, s2, topk_weights, topk_ids, jnp.int32(0))
    kwargs = dict(
        topk=topk,
        activation="silu",
        use_sparse_core=False,
        fused_expert_mlp=fused_expert_mlp,
    )
    main_args = (x, w1, w2, s1, s2, None, None, topk_weights, topk_ids)
    main_kwargs = dict(
        topk=topk, activation="silu", use_ep=False, use_sparse_core=False
    )
    ref = _dense_moe(x, w1, w2, s1, s2, topk_weights, topk_ids)

    fused_moe_func.clear_cache()
    fused_moe_gmm.fused_moe_func.clear_cache()
    try:
        lowered = fused_moe_func.lower(*args, **kwargs).as_text()
        got = fused_moe_func(*args, **kwargs)
        main = fused_moe_gmm.fused_moe_func(*main_args, **main_kwargs)
    finally:
        fused_moe_func.clear_cache()
        fused_moe_gmm.fused_moe_func.clear_cache()
    assert ("gmm_v2_mlp" in lowered) is fused_expert_mlp
    assert np.isfinite(np.asarray(got, np.float32)).all()
    mean, worst = _row_errors(got, ref)
    main_mean, main_worst = _row_errors(main, ref)
    print(
        f"RESULT fp8 experts, fused {fused_expert_mlp}: profile GMMs row rel err "
        f"mean {mean:.2e} max {worst:.2e}; main GMMs mean {main_mean:.2e} "
        f"max {main_worst:.2e}"
    )
    assert worst < ROW_TOL


def _inputs(dp_size, tp_size, num_tokens, topk):
    num_ranks = dp_size * tp_size
    kx, kl = jax.random.split(jax.random.key(num_tokens + 31 * dp_size))
    engines = dp_size
    # TP ranks of one engine hold the same tokens.
    x = (jax.random.normal(kx, (engines, 1, num_tokens, HIDDEN)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, HIDDEN)).reshape(-1, HIDDEN)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, NUM_EXPERTS))
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, NUM_EXPERTS))
    weights, ids = jax.lax.top_k(
        jax.nn.softmax(logits.reshape(-1, NUM_EXPERTS), axis=-1), topk
    )
    w1, w2, s1, s2 = _experts(7)
    es = jnp.arange(num_ranks, dtype=jnp.int32) * (NUM_EXPERTS // num_ranks)
    shared = (
        jax.random.normal(jax.random.key(8), (num_ranks * num_tokens, HIDDEN)) / 8
    ).astype(jnp.bfloat16)
    return (
        x,
        w1,
        w2,
        s1,
        s2,
        weights.astype(jnp.bfloat16),
        ids.astype(jnp.int32),
        es,
        shared,
    )


def _allgather_owner_sum(
    x, w1, w2, s1, s2, weights, ids, es, shared, *, topk, threshold
):
    """The all-gather EP path with the exchange's local MoE: DP all-gather,
    local experts with the fused-MoE copy's GMMs, DP reduce-scatter, then the
    TP sum with the shared-expert partials, as the owner combine returns it."""
    gathered = [jax.lax.all_gather(a, DP_AXIS, tiled=True) for a in (x, weights, ids)]
    out = fused_moe_func(
        gathered[0],
        w1,
        w2,
        s1,
        s2,
        gathered[1],
        gathered[2],
        es[0],
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    part = jax.lax.psum_scatter(out, DP_AXIS, scatter_dimension=0, tiled=True)
    total = jax.lax.psum(part.astype(jnp.float32) + shared.astype(jnp.float32), TP_AXIS)
    return total.astype(x.dtype)


# (dp, tp, tokens per engine, topk, rows x, routes x): capacity exchanges with
# the plan kernel (uniform routing fits the capacity sizes).
LAYOUTS = [
    (2, 4, 92, 10, 1.2, 2.0),
    (4, 2, 48, 10, 1.15, 1.5),
    (8, 1, 24, 10, 1.15, 1.5),
]


def _setup(layout):
    dp_size, tp_size, num_tokens, topk, factor, route_factor = LAYOUTS[layout]
    devices = _require_tpu_devices(8)
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    args = _inputs(dp_size, tp_size, num_tokens, topk)
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=factor,
        route_factor=route_factor,
        row_gather=True,
        row_scatter=True,
        owner_combine=True,
        owner_tail=True,
        sorted_plan=True,
        routing_dma=True,
        send_index_rows_minor=True,
        plan_kernel=True,
        route_plan_kernel=True,
    )
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)
    return mesh, args, stacked, common, threshold


def _exchange(common, compiler_options=None):
    def run(x, w1, w2, s1, s2, weights, ids, es, shared):
        return ragged_a2a_moe(
            x, w1, w2, s1, s2, weights, ids, es, **common, shared=shared
        )

    return jax.jit(run, compiler_options=compiler_options)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_fp8_experts_exchange_matches_the_allgather_path(monkeypatch, layout, fused):
    """The exchange with the owner combine on FP8 experts against the
    all-gather path under the profile: with the fused expert kernel, and
    with every fused kernel refusing the experts (the exchange's local MoE
    and owner sum, and the two gmm_v2 kernels)."""
    mesh, args, stacked, common, threshold = _setup(layout)
    if not fused:
        reason = "the kernel holds too many bytes in VMEM"
        monkeypatch.setattr(
            exchange_gmm, "mlp_unsupported_reason", lambda *a, **k: reason
        )
        monkeypatch.setattr(gmm, "mlp_unsupported_reason", lambda *a, **k: reason)
        common = dict(common, fused_expert_mlp=True)
    run = _exchange(common)
    lowered = run.lower(*stacked).as_text()
    assert bool(SCATTER_KERNEL.search(lowered)) is fused
    got = np.asarray(run(*stacked)).reshape(-1, HIDDEN)
    spec = P((DP_AXIS, TP_AXIS))
    ref = jax.jit(
        jax.shard_map(
            functools.partial(
                _allgather_owner_sum, topk=common["topk"], threshold=threshold
            ),
            mesh=mesh,
            in_specs=(spec,) * 9,
            out_specs=spec,
            check_vma=False,
        )
    )(*args)
    assert np.isfinite(got.astype(np.float32)).all()
    assert np.abs(np.asarray(ref, np.float32)).max() > 0
    mean, worst = _row_errors(got, ref)
    print(
        f"RESULT fp8 experts exchange layout {layout} fused {fused}: row rel err "
        f"mean {mean:.2e} max {worst:.2e}"
    )
    assert worst < ROW_TOL


def _fp8_rounded(x):
    """``x`` [..., H] rounded through fp8 e4m3 with its rows' scales, as
    bf16: the SC dispatch's rows times their scales."""
    rows = x.reshape(-1, HIDDEN)
    scale, inv = _fp8_scales(rows)
    xf = rows.astype(jnp.float32)
    q = (jnp.where(jnp.isfinite(xf), xf, 0.0) * inv[:, None]).astype(jnp.float8_e4m3fn)
    return (
        (q.astype(jnp.float32) * scale[:, None]).astype(jnp.bfloat16).reshape(x.shape)
    )


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("fp8_combine", [False, True])
@pytest.mark.parametrize("layout", range(len(LAYOUTS)))
def test_fp8_experts_sc_dispatch_is_close(layout, fp8_combine):
    """The decode benchmark's exchange (SC dispatch with fp8 rows, owner
    tail, with and without fp8 combine rows) on FP8 experts: its fused
    expert kernel takes them, and every rank's result stays within bf16
    rounding of the bf16 exchange's on the tokens rounded through fp8; fp8
    combine rows round each route output by up to 1/16 relative, which the
    K routes and the bf16 shared partials average down."""
    _, _, stacked, common, _ = _setup(layout)
    sc = dict(common, fp8_dispatch=True, sc_dispatch=True, fp8_combine=fp8_combine)
    run = _exchange(sc, SC_FLAGS)
    lowered = run.lower(*stacked).as_text()
    assert SC_DISPATCH.search(lowered)
    assert SCATTER_KERNEL.search(lowered)
    got = run(*stacked)
    rounded = (_fp8_rounded(stacked[0]),) + stacked[1:]
    base = _exchange(common)(*rounded)
    assert np.isfinite(np.asarray(got).astype(np.float32)).all()
    assert np.abs(np.asarray(base).astype(np.float32)).max() > 0
    mean, worst = _row_errors(got, base)
    print(
        f"RESULT fp8 experts sc dispatch layout {layout} fp8 combine "
        f"{fp8_combine}: row rel err mean {mean:.2e} max {worst:.2e}"
    )
    assert worst < (0.1 if fp8_combine else ROW_TOL)
