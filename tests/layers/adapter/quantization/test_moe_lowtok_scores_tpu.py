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
"""The scores op on a TPU against the routing and grouped path it replaces.

The op's JAX function, built by _build_op with the EP8 cap armed, runs one
EP8 rank of a Qwen3.5-397B-A17B MoE layer (64 of 512 experts, top-10) at 448
rows, where the few-token kernel routes in the kernel, and at 512, where the
op's grouped fallback routes with the default router (rowmax). Both are
compared with moe_routing.select_experts on the router logits followed by
fused_moe_func on the same weights."""

from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.quantization import moe_lowtok_scores as scores
from vllm_torchtpu.layers.core import fused_moe_gmm

pytestmark = pytest.mark.tpu_test

FP8 = jnp.float8_e4m3fn
EXPERTS, GLOBAL, HIDDEN, INTER, TOPK, START = 64, 512, 4096, 1024, 10, 192
CAP = 448


@pytest.fixture
def op_fn(monkeypatch):
    """The scores op's JAX function as _build_op binds it, under the EP8 cap,
    the default router and grouped matmul schedule, and padded-token
    skipping off."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires tpu")
    monkeypatch.setenv("TPU_MOE_ROUTER_TOPK", "rowmax")
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "0")
    monkeypatch.setenv("TPU_MOE_TOPK_WEIGHTS_FLOAT32", "0")
    monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", 0)
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    fused_moe_gmm.set_lowtok_max_tokens(CAP)
    built = {}

    def jax_op(name, fn):
        built[name] = Mock(fn=fn)
        return built[name]

    monkeypatch.setattr(scores, "jax_op", jax_op)
    monkeypatch.setattr(scores, "_OPS", {})
    # The plain top-k op, under the default schedule. free_op_name reads the
    # process's torch op registry, so its name is the free one now.
    name = scores.free_op_name(f"pallas::moe_lowtok_scores_k{TOPK}")
    op = scores._build_op(TOPK, None)
    assert list(built) == [name] and built[name] is op
    return op.fn


def _operands(rows):
    rng = np.random.default_rng(rows)
    x = jnp.asarray(rng.standard_normal((rows, HIDDEN)), jnp.bfloat16)
    # Distinct logits, about half of each row's top-10 on this rank's experts.
    logits = rng.standard_normal((rows, GLOBAL)).astype(np.float32) * 2
    logits[:, START : START + EXPERTS] += 1.5
    w13 = np.clip(rng.standard_normal((EXPERTS, HIDDEN, 2 * INTER)) * 40, -448, 448)
    w2 = np.clip(rng.standard_normal((EXPERTS, INTER, HIDDEN)) * 40, -448, 448)
    s13 = rng.random((EXPERTS, 1, 1, 2 * INTER)) / (40 * np.sqrt(HIDDEN))
    s2 = rng.random((EXPERTS, 1, 1, HIDDEN)) / (40 * np.sqrt(INTER))
    weights = (
        jnp.asarray(w13, FP8),
        jnp.asarray(w2, FP8),
        jnp.asarray(s13, jnp.float32),
        jnp.asarray(s2, jnp.float32),
    )
    return x, logits, weights


def _grouped_path(x, logits, weights):
    """select_experts on the logits (softmax, top-10, renormalized), then
    fused_moe_func with the same options the op's fallback passes."""
    statics = scores.op_statics()
    topk_weights, topk_ids = moe_routing.select_experts(
        torch.empty(x.shape, dtype=torch.bfloat16),
        torch.from_numpy(logits),
        topk=TOPK,
        renormalize=True,
        scoring_fn="softmax",
    )
    w13, w2, s13, s2 = weights
    return fused_moe_gmm.fused_moe_func(
        x,
        w13,
        w2,
        s13,
        s2,
        None,
        None,
        jnp.asarray(topk_weights.float().numpy()),
        jnp.asarray(topk_ids.numpy()),
        jnp.int32(START),
        topk=TOPK,
        activation="silu",
        use_ep=True,
        use_sparse_core=statics.use_sparse_core,
        onehot_moe_permute_threshold=statics.onehot_moe_permute_threshold,
        rhs_quant_dtype=None,
        skip_padded_tokens=False,
    )


# At 448 rows the kernel quantizes its activations to FP8 per row and the
# grouped matmul per 512-column block of each row (gmm_v2's quant_block_size),
# so the two differ by their FP8 roundings: 0.062 to 0.065 relative L2 at 8 to
# 448 rows in a TPU7x bench at these layer shapes, and 0.063 in this test's
# first TPU run. The bound leaves room for that and stays far below a
# misrouted or missing expert, which moves the output by much more.
KERNEL_REL_L2 = 1e-1


@pytest.mark.parametrize(
    "rows, kernel, rel_l2",
    [(CAP, True, KERNEL_REL_L2), (CAP + 64, False, 1e-2)],
    ids=["448-few-token-kernel", "512-grouped-fallback"],
)
def test_scores_op_matches_select_experts_then_fused_moe_func(
    op_fn, rows, kernel, rel_l2
):
    """At 448 rows the kernel's per-row FP8 activations differ from the
    grouped matmul's per-block ones (KERNEL_REL_L2); at 512 rows the op runs
    fused_moe_func itself, and only the routing weights' rounding differs."""
    x, logits, weights = _operands(rows)
    w13, w2, s13, s2 = weights
    args = (x, jnp.asarray(logits), w13, w2, s13, s2, jnp.int32(START))
    program = str(jax.make_jaxpr(op_fn)(*args))
    assert ("moe_lowtok" in program) is kernel
    got = np.asarray(jax.block_until_ready(jax.jit(op_fn)(*args)), np.float32)
    want = np.asarray(_grouped_path(x, logits, weights), np.float32)
    assert got.shape == want.shape == (rows, HIDDEN)
    assert np.isfinite(got).all()
    scale = np.max(np.abs(want)) + 1e-6
    np.testing.assert_allclose(got / scale, want / scale, atol=1e-1, rtol=0)
    err = np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-9)
    assert err < rel_l2, err
