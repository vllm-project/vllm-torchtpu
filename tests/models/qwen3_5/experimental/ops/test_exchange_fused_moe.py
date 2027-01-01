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
"""The ragged all-to-all exchange's local MoE: the folder's fused-MoE copy
(`ops/fused_moe.py`), its expert MLP switches and its local-routes path."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    exchange_gmm,
    fused_moe,
    gmm,
    ragged_a2a_core,
)


def test_exchange_runs_the_folder_copy():
    """The exchange's local MoE is the folder's copy, not the shared
    `fused_moe_func`."""
    assert ragged_a2a_core.fused_moe_func is fused_moe.fused_moe_func
    assert fused_moe.fused_moe_func is not fused_moe_gmm.fused_moe_func


def _record_kernels(monkeypatch):
    """Replaces `gmm.expert_mlp`'s kernels with recorders; the fused kernel
    admits every step."""
    calls = []
    monkeypatch.setattr(gmm, "mlp_unsupported_reason", lambda *a, **k: None)

    def gmm_v2(*, lhs, rhs, fuse_act, weight_lookahead, **kwargs):
        calls.append(("gmm_v2", lhs.shape[0], weight_lookahead))
        cols = rhs.shape[-1] // 2 if fuse_act else rhs.shape[-1]
        return jnp.zeros((lhs.shape[0], cols), lhs.dtype)

    def gmm_v2_mlp(x, w1, w2, group_sizes, w1_scale, w2_scale, offset, **kwargs):
        calls.append(("gmm_v2_mlp", x.shape[0], kwargs["fuse_act"]))
        return jnp.zeros((x.shape[0], w2.shape[-1]), x.dtype)

    monkeypatch.setattr(gmm, "gmm_v2", gmm_v2)
    monkeypatch.setattr(gmm, "gmm_v2_mlp", gmm_v2_mlp)
    return calls


def _local_moe(w1_scale=None, w2_scale=None, **kwargs):
    """The exchange's local MoE on 4 tokens, top-2 of 4 experts, experts 0
    and 1 local: one route of each token, 8 routes in all (one-hot
    threshold 8)."""
    ids = jnp.asarray([[0, 2], [1, 3], [2, 0], [3, 1]], jnp.int32)
    run = ragged_a2a_core.fused_moe_func
    run.clear_cache()
    try:
        return run(
            jnp.ones((4, 128), jnp.bfloat16),
            jnp.zeros((2, 128, 256), jnp.bfloat16),
            jnp.zeros((2, 128, 128), jnp.bfloat16),
            w1_scale,
            w2_scale,
            jnp.full((4, 2), 0.5, jnp.bfloat16),
            ids,
            experts_start=jnp.int32(0),
            topk=2,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=8,
            **kwargs,
        )
    finally:
        run.clear_cache()


@pytest.mark.parametrize(
    "max_local_routes, rows",
    [(0, 8), (4, 4)],
    ids=["routed", "local_routes"],
)
@pytest.mark.parametrize(
    "fused, lookahead",
    [(True, False), (False, True), (False, False)],
    ids=["fused_mlp", "lookahead", "neither"],
)
def test_local_moe_runs_the_fused_expert_mlp_and_the_lookahead(
    monkeypatch, max_local_routes, rows, fused, lookahead
):
    """On the routed one-hot path and on the local-routes path, the
    exchange's local MoE runs gate/up and down as one `gmm_v2_mlp` kernel with
    ``fused_expert_mlp`` (decode path a2a_fused_expert_mlp), else as two
    `gmm_v2` kernels whose weight lookahead ``weight_lookahead``
    (a2a_weight_lookahead) sets; the environment plays no part."""
    monkeypatch.setenv("TPU_MOE_FUSED_EXPERT_MLP", "0" if fused else "1")
    monkeypatch.setenv("TPU_MOE_GMM_WEIGHT_LOOKAHEAD", "0" if lookahead else "1")
    calls = _record_kernels(monkeypatch)
    out = _local_moe(
        max_local_routes=max_local_routes,
        fused_expert_mlp=fused,
        weight_lookahead=lookahead,
    )
    assert out.shape == (4, 128)
    if fused:
        assert calls == [("gmm_v2_mlp", rows, "silu")]
    else:
        assert calls == [("gmm_v2", rows, lookahead), ("gmm_v2", rows, lookahead)]


@pytest.mark.parametrize("name", ["w1_scale", "w2_scale"])
def test_local_moe_refuses_compact_uint8_scales(monkeypatch, name):
    """The copy takes no global scales, so it raises on a compact 3D uint8
    scale instead of handing its E4M3 bytes to the expert kernels as
    numbers; float32 scales of the same shapes run."""
    calls = _record_kernels(monkeypatch)
    scales = dict(
        w1_scale=jnp.ones((2, 1, 256), jnp.float32),
        w2_scale=jnp.ones((2, 1, 128), jnp.float32),
    )
    assert _local_moe(**scales).shape == (4, 128)
    assert calls == [("gmm_v2", 8, False)] * 2
    calls.clear()
    scales[name] = jnp.ones(scales[name].shape, jnp.uint8)
    with pytest.raises(ValueError, match=f"Compact 3D uint8 {name} requires"):
        _local_moe(**scales)
    assert calls == []


@pytest.mark.parametrize(
    ("threshold", "max_local_routes", "owner_output", "sparse_core", "handed"),
    [
        (8, 4, "off", True, 4),
        # The local routes, not all 8 routes, decide the one-hot admission.
        (4, 4, "off", True, 4),
        # A promise above the 8 routes there are is cut to them.
        (8, 16, "off", True, 8),
        # The owner-output one-hot unpermute keeps the routed path.
        (8, 4, "on", True, None),
        # So do local routes past the one-hot threshold.
        (3, 4, "off", True, None),
        # And steps without the SparseCore (tpu_moe_exchange.use_sparse_core).
        (8, 4, "off", False, None),
    ],
)
def test_local_routes_go_to_onehot_moe_local_routes(
    monkeypatch, threshold, max_local_routes, owner_output, sparse_core, handed
):
    """With ``max_local_routes``, the one-hot EP step runs
    `exchange_gmm.onehot_moe_local_routes` on the routing in local expert ids
    (routes to other ranks' experts dropped), with non-finite hidden states
    and routing weights zeroed, and returns its rows cut to the tokens and
    the hidden size. ``owner_output_mode`` decides, not
    TPU_MOE_OWNER_OUTPUT_MODE (set to the other mode here)."""
    # The plain gather the SparseCore one falls back to on a host without it.
    monkeypatch.setattr(
        fused_moe_gmm,
        "ragged_gather_v2",
        lambda x, indices, _starts, _counts: x[indices],
    )
    monkeypatch.setenv(
        "TPU_MOE_OWNER_OUTPUT_MODE", "off" if owner_output == "on" else "on"
    )
    routed = []

    def routed_moe_gmm(x, *args, num_tokens, **kwargs):
        routed.append((num_tokens, kwargs.get("owner_output_mode")))
        return jnp.zeros((num_tokens, x.shape[-1]), x.dtype)

    monkeypatch.setattr(fused_moe, "moe_gmm", routed_moe_gmm)
    seen = {}

    def local_routes(hidden_states, *weights, **kwargs):
        topk_weights, topk_ids = weights[-2], weights[-1]
        seen.update(kwargs)
        # Rows carry each token's local ids and weights, summed, then whether
        # every hidden state and routing weight handed over is finite.
        row = (topk_ids.sum(-1) * 10 + topk_weights.sum(-1)).astype(jnp.float32)
        finite = jnp.isfinite(hidden_states).all() & jnp.isfinite(topk_weights).all()
        rows = jnp.broadcast_to(
            row[:, None], (hidden_states.shape[0], kwargs["padded_hidden_size"])
        )
        rows = rows.at[:, 1].set(finite.astype(jnp.float32))
        # One row past the tokens, which the caller cuts with the padded
        # columns.
        return jnp.pad(rows, ((0, 1), (0, 0)))

    monkeypatch.setattr(exchange_gmm, "onehot_moe_local_routes", local_routes)
    ids = jnp.asarray([[0, 2], [1, 3], [2, 0], [3, 1]], jnp.int32)
    # Token 1's hidden state and its route to local expert 1 are NaN. The
    # hidden size, 120, is under the experts' padded 128.
    hidden = jnp.ones((4, 120), jnp.bfloat16).at[1].set(jnp.nan)
    weights = jnp.full((4, 2), 0.5, jnp.bfloat16).at[1, 0].set(jnp.nan)
    run = fused_moe.fused_moe_func
    run.clear_cache()
    try:
        out = run(
            hidden,
            jnp.zeros((2, 128, 256), jnp.bfloat16),
            jnp.zeros((2, 128, 128), jnp.bfloat16),
            None,
            None,
            weights,
            ids,
            experts_start=jnp.int32(0),
            topk=2,
            use_sparse_core=sparse_core,
            onehot_moe_permute_threshold=threshold,
            max_local_routes=max_local_routes,
            owner_output_mode=owner_output,
        )
    finally:
        run.clear_cache()
    assert out.shape == (4, 120)
    if handed is None:
        assert not seen
        # The routed path's combine takes the same owner_output_mode.
        assert routed == [(4, owner_output)]
        return
    assert not routed
    assert seen["max_local_routes"] == handed
    assert seen["padded_hidden_size"] == 128
    # The local-routes step gets token 1's NaNs as zeros.
    np.testing.assert_array_equal(np.asarray(out[:, 1]), np.ones(4, np.float32))
    # Experts 2 and 3 live on another rank: id -1, weight 0. Token 1 keeps
    # only its zeroed weight; the other tokens' rows are unchanged.
    np.testing.assert_array_equal(
        np.asarray(out[:, 0]), np.asarray([-9.5, 0.0, -9.5, 0.5], np.float32)
    )


@pytest.mark.parametrize("skip_padded", [True, False])
def test_sort_local_routes_drops_zero_weight_routes_before_the_bound(skip_padded):
    """With ``skip_padded_tokens`` the route sort drops the zero-weight routes
    (padded tokens), so a bound of the real local routes keeps every one of
    them; without it the zero-weight routes, on a lower expert, sort first
    and take two of the four places."""
    # Four tokens, top-2 of two local experts: routes 0 and 2 (tokens 0 and 1)
    # go to expert 0 with weight 0, routes 1, 3, 4 and 6 to expert 1, and
    # routes 5 and 7 nowhere.
    ids = jnp.asarray([[0, 1], [0, 1], [1, -1], [1, -1]], jnp.int32)
    weights = jnp.asarray([[0, 0.5], [0, 0.5], [0.5, 0], [0.5, 0]], jnp.bfloat16)
    route, _, valid, group_sizes = exchange_gmm.sort_local_routes(
        weights,
        ids,
        local_num_experts=2,
        max_local_routes=4,
        skip_padded_tokens=skip_padded,
    )
    if skip_padded:
        assert np.asarray(route).tolist() == [1, 3, 4, 6]
        assert np.asarray(group_sizes).tolist() == [0, 4]
    else:
        assert np.asarray(route).tolist() == [0, 2, 1, 3]
        assert np.asarray(group_sizes).tolist() == [2, 4]
    assert np.asarray(valid).all()


@pytest.mark.parametrize("threshold, dense", [(0, False), (3, False), (4, True)])
def test_dense_expert_steps_follow_the_exchange_setting(monkeypatch, threshold, dense):
    """Steps of at most ``dense_expert_threshold`` tokens (the exchange's
    setting) take the dense-expert kernel where it admits them; main's
    TPU_MOE_DENSE_EXPERT_THRESHOLD, read at import, plays no part."""
    monkeypatch.setattr(fused_moe_gmm, "_DENSE_EXPERT_THRESHOLD", 64)
    monkeypatch.setattr(fused_moe, "can_use_dense_expert", lambda *a, **k: True)
    used = []

    def dense_expert_moe(hidden_states, *args):
        used.append(hidden_states.shape[0])
        return jnp.zeros_like(hidden_states)

    monkeypatch.setattr(fused_moe, "dense_expert_moe", dense_expert_moe)
    _record_kernels(monkeypatch)
    assert _local_moe(dense_expert_threshold=threshold).shape == (4, 128)
    assert used == ([4] if dense else [])


@pytest.mark.parametrize("owner_output, unpermuted", [("on", True), ("off", False)])
def test_owner_output_mode_selects_the_blockwise_onehot_unpermute(
    monkeypatch, owner_output, unpermuted
):
    """On the one-hot combine, `moe_gmm` returns the blockwise one-hot
    unpermute (where it admits the step) only with ``owner_output_mode``
    "on", else the one-hot matmul combine; TPU_MOE_OWNER_OUTPUT_MODE (set to
    the other mode here) plays no part."""
    monkeypatch.setenv(
        "TPU_MOE_OWNER_OUTPUT_MODE", "off" if owner_output == "on" else "on"
    )
    monkeypatch.setattr(gmm, "expert_mlp", lambda x, *args, **kwargs: jnp.ones_like(x))
    monkeypatch.setattr(
        fused_moe, "can_use_blockwise_onehot_unpermute", lambda *a, **k: True
    )
    calls = []

    def unpermute(rows, token_indices, weights, valid_count, *, num_tokens):
        calls.append(num_tokens)
        return jnp.full((num_tokens, rows.shape[1]), 7, rows.dtype)

    monkeypatch.setattr(fused_moe, "blockwise_onehot_unpermute", unpermute)
    num_tokens, topk = 4, 2
    routes = num_tokens * topk
    out = fused_moe.moe_gmm(
        jnp.ones((routes, 128), jnp.bfloat16),
        None,
        None,
        None,
        None,
        jnp.asarray([4, 4], jnp.int32),
        jnp.arange(routes, dtype=jnp.int32),
        jnp.full((routes,), 0.5, jnp.bfloat16),
        jnp.ones((routes,), bool),
        jnp.arange(routes, dtype=jnp.int32) // topk,
        activation="silu",
        num_tokens=num_tokens,
        topk=topk,
        use_sparse_core=True,
        onehot_moe_permute_threshold=routes,
        owner_output_mode=owner_output,
    )
    assert calls == ([num_tokens] if unpermuted else [])
    # The one-hot matmul combine sums each token's two rows of ones at 0.5.
    want = 7.0 if unpermuted else 1.0
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.full((num_tokens, 128), want, np.float32)
    )
