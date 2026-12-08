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
"""The env switches that keep an earlier curve point's code path on the curve
branch give that path's values: TPU_MINIMAX_M3_SP_PREFILL_LEGACY (SP norm
kernel and tiling), TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY (page-major
prefill), TPU_HOST_TOKEN_PADDING_REUSE_ONE, VLLM_TPU_OFFLOAD_PACK_HOST_RUNS,
TPU_MINIMAX_M3_MSA_IGNORE_DECODE_ROWS."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_indexer,
    msa_prefill_pairs,
    msa_prefill_pairs_legacy,
    sp_norm,
)


def _set(monkeypatch, name, value):
    monkeypatch.setattr(envs, name, value, raising=False)


@pytest.mark.parametrize("rows", [64, 256])
def test_sp_norm_legacy_kernel(monkeypatch, rows):
    """The DCP-2 points' SP add + norm + e4m3 kernel (f32 residual sum, scale
    from the bf16 rows): the same residual bits as the current kernel, scales
    within rounding (not bitwise on the CPU interpreter: a few rows' amax
    differ in the last bf16 bit, so the switch is what keeps those points'
    bits); a wrong eps shows."""
    hidden = 512
    rng = np.random.default_rng(rows)
    shard = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    update = jnp.asarray(rng.standard_normal((rows, hidden)) * 3, jnp.bfloat16)
    weight = jnp.asarray(1 + rng.standard_normal(hidden) * 0.1, jnp.float32)
    outs = {}
    for legacy in (False, True):
        _set(monkeypatch, "TPU_MINIMAX_M3_SP_PREFILL_LEGACY", legacy)
        jax.clear_caches()
        outs[legacy] = sp_norm.add_norm_quant(
            shard, update, weight, eps=1e-6, interpret=True
        )
    f32 = lambda x: np.asarray(x.astype(jnp.float32))  # noqa: E731
    np.testing.assert_array_equal(f32(outs[False][0]), f32(outs[True][0]))
    np.testing.assert_allclose(f32(outs[False][2]), f32(outs[True][2]), rtol=1e-2)
    deq = [f32(o[1]) * f32(o[2]) for o in (outs[False], outs[True])]
    np.testing.assert_allclose(deq[0], deq[1], atol=0.07 * np.abs(deq[0]).max())
    jax.clear_caches()
    other = sp_norm.add_norm_quant(shard, update, weight, eps=1e-1, interpret=True)
    assert not np.array_equal(f32(other[2]), f32(outs[True][2]))


def test_sp_norm_legacy_tiling(monkeypatch):
    """Legacy: 128-row steps or one whole block only (a 192-row shard falls
    back); current: whole e4m3 tiles dividing the shard (96)."""
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_PREFILL_LEGACY", False, raising=False)
    assert sp_norm.step_rows(192) == 96 and sp_norm.step_rows(256) == 128
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_SP_PREFILL_LEGACY", True, raising=False)
    assert sp_norm.step_rows(192) is None
    assert sp_norm.step_rows(256) == 128 and sp_norm.step_rows(96) == 96


def test_token_padding_reuse_one(monkeypatch):
    """REUSE_ONE keeps one buffer, rewritten only when the split changes."""
    from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState

    monkeypatch.setattr(envs, "TPU_HOST_TOKEN_PADDING_REUSE", True, raising=False)
    monkeypatch.setattr(envs, "TPU_HOST_TOKEN_PADDING_REUSE_ONE", True, raising=False)
    state = TokenPaddingState.create(32, "cpu")
    buf = state.local_padding_mask
    writes = []
    real_copy = buf.copy_
    monkeypatch.setattr(buf, "copy_", lambda x: writes.append(1) or real_copy(x))
    state.update(5, 8)
    state.update(5, 8)
    assert state.local_padding_mask is buf and len(writes) == 1
    assert state.local_padding_mask[:8].tolist() == [False] * 5 + [True] * 3
    state.update(6, 8)
    assert len(writes) == 2 and state.local_padding_mask[5].item() is False
    # Without REUSE_ONE: the recent splits' masks, a new tensor per split.
    monkeypatch.setattr(envs, "TPU_HOST_TOKEN_PADDING_REUSE_ONE", False, raising=False)
    multi = TokenPaddingState.create(32, "cpu")
    multi.update(5, 8)
    first = multi.local_padding_mask
    multi.update(6, 8)
    multi.update(5, 8)
    assert multi.local_padding_mask is first


def test_ignore_decode_rows(monkeypatch):
    """IGNORE_DECODE_ROWS: the per-class bound is max_num_seqs x 64 rows
    whatever the decode rows."""
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_IGNORE_DECODE_ROWS", False)
    assert msa_indexer.is_prefill_step(300, 32, 8)
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_IGNORE_DECODE_ROWS", True)
    assert not msa_indexer.is_prefill_step(300, 32, 8)
    assert msa_indexer.is_prefill_step(32 * 64 + 1, 32, 8)


def test_pack_host_runs_switch(monkeypatch):
    """VLLM_TPU_OFFLOAD_PACK_HOST_RUNS=0: the connector keeps host order."""
    import inspect

    from vllm_torchtpu.offload import raiden_connector

    src = inspect.getsource(
        raiden_connector.TPURaidenOffloadingScheduler._align_load_blocks_to_host_order
    )
    assert "VLLM_TPU_OFFLOAD_PACK_HOST_RUNS" in src
    assert envs.environment_variables["VLLM_TPU_OFFLOAD_PACK_HOST_RUNS"]() is True


@pytest.fixture
def pairs_config(monkeypatch):
    from tests.kernels import test_minimax_m3_msa_prefill_pairs as t

    t.prefill_config.__wrapped__(monkeypatch)
    monkeypatch.setattr(msa_prefill_pairs_legacy, "CHUNK_TOKENS", 128)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    return t


@pytest.mark.parametrize("num_heads,num_tokens", [(1, 300), (2, 200)])
def test_prefill_pairs_legacy_modes(pairs_config, monkeypatch, num_heads, num_tokens):
    """The page-major prefill gives the same outputs with the current plan,
    the two-operand page-start sort (c4) and the earlier plan and kernel
    (c16); all three against the float64 reference."""
    t = pairs_config
    # The modes are forms of the two-step plan; the one-step form (default on)
    # is checked against the reference in test_minimax_m3_msa_prefill_pairs_onestep.
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_ONE_STEP", False)
    x = t._inputs(num_heads, num_tokens, seed=num_heads)
    ref_out, ref_lse = t._reference(x)
    seen = np.isfinite(ref_lse)
    outs = {}
    for mode in ("", "sort2", "base"):
        _set(monkeypatch, "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY", mode)
        jax.clear_caches()
        out, lse = t._attend(x)
        np.testing.assert_allclose(lse[seen], ref_lse[seen], atol=2e-3)
        np.testing.assert_allclose(out, ref_out, atol=1e-2 * np.abs(ref_out).max())
        outs[mode] = (out, lse)
    np.testing.assert_array_equal(outs[""][0], outs["sort2"][0])
    np.testing.assert_array_equal(outs[""][1], outs["sort2"][1])
    np.testing.assert_allclose(outs[""][0], outs["base"][0], atol=1e-6)
    np.testing.assert_allclose(outs[""][1][seen], outs["base"][1][seen], atol=1e-6)


def test_prefill_pairs_legacy_unknown_mode(monkeypatch):
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY", "v0")
    with pytest.raises(ValueError, match="PAIRS_LEGACY"):
        msa_prefill_pairs.msa_sparse_attention_lse_pairs.__wrapped__(
            *([None] * 6), sm_scale=1.0, scale_cache=None
        )


def test_switch_defaults_keep_the_dcp4_tree():
    for name, want in (
        ("TPU_MINIMAX_M3_SP_PREFILL_LEGACY", False),
        ("TPU_MINIMAX_M3_MSA_WORK_LIST_LANE_SORT", False),
        ("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY", ""),
        ("TPU_MINIMAX_M3_MSA_WRITE_FP4_LEGACY", False),
        ("TPU_MINIMAX_M3_MSA_IGNORE_DECODE_ROWS", False),
        ("TPU_HOST_TOKEN_PADDING_REUSE_ONE", False),
        ("VLLM_TPU_OFFLOAD_PACK_HOST_RUNS", True),
        ("TPU_MINIMAX_M3_NORM_WEIGHT_HOIST_DRAFT", True),
        ("TPU_SPEC_VERIFY_ROW_SPLIT_HEAD_ANY_SHAPE", False),
        ("TPU_HBM_PIN_OPERANDS", False),
        ("TPU_MOE_DECODE_STREAM_FOLD_WIDE_COMBINE", True),
        ("TPU_MINIMAX_M3_DCP_FUSED_EARLY_COPIES", False),
        ("TPU_MINIMAX_M3_DCP_FUSED_LATE_TILES", False),
        ("TPU_MOE_DECODE_STREAM_FOLD_RAGGED_XLA", False),
        ("TPU_MINIMAX_M3_MSA_PAGE_WHOLE_ROWS", True),
        ("TPU_MINIMAX_M3_REASONING_FAST_SEARCH", True),
        ("TPU_DRAFT_DCP_SHARED_RANK_BUFFER", True),
        ("TPU_VOCAB_EMBED_INT32_BOUNDS", True),
        ("TPU_DRAFT_ATTEND_LEAN", True),
        ("TPU_TP_PALLAS_SMALL_GATHER_16BIT", False),
        ("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_ONE_STEP", True),
    ):
        assert envs.environment_variables[name]() == want, name



def test_vocab_embed_bound_dtype(monkeypatch):
    """TPU_VOCAB_EMBED_INT32_BOUNDS picks the embedding patch's bound dtype."""
    import torch

    import vllm_torchtpu

    _set(monkeypatch, "TPU_VOCAB_EMBED_INT32_BOUNDS", False)
    assert vllm_torchtpu._bound_dtype() is torch.int64
    _set(monkeypatch, "TPU_VOCAB_EMBED_INT32_BOUNDS", True)
    assert vllm_torchtpu._bound_dtype() is torch.int32


def test_one_step_pairs_route(monkeypatch):
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_ONE_STEP routes the page-major prefill
    to `msa_prefill_pairs_onestep`."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_prefill_pairs_onestep

    seen = []
    monkeypatch.setattr(
        msa_prefill_pairs_onestep,
        "msa_sparse_attention_lse_pairs",
        lambda *a, **k: seen.append(1) or "one-step",
    )
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY", "")
    _set(monkeypatch, "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_ONE_STEP", True)
    got = msa_prefill_pairs.msa_sparse_attention_lse_pairs.__wrapped__(
        *([None] * 6), sm_scale=1.0, scale_cache=None
    )
    assert got == "one-step" and seen


def test_fold_wide_combine_switch(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_WIDE_COMBINE=0 (c56) keeps the folded
    combine's 512-column steps; on (c48) a 1536-column chunk at T <= 256."""
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S

    _set(monkeypatch, "TPU_MOE_DECODE_STREAM_FOLD_WIDE_COMBINE", True)
    assert S._fold_cols(128, 1536) == 1536
    assert S._fold_cols(384, 1536) == 512
    _set(monkeypatch, "TPU_MOE_DECODE_STREAM_FOLD_WIDE_COMBINE", False)
    assert S._fold_cols(128, 1536) == 512


def test_fused_decode_switch_helpers(monkeypatch):
    """The fused DCP-2 decode's early first copies and late tiles follow
    their switches (the c32 point sets both)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused as F

    for on in (False, True):
        _set(monkeypatch, "TPU_MINIMAX_M3_DCP_FUSED_EARLY_COPIES", on)
        _set(monkeypatch, "TPU_MINIMAX_M3_DCP_FUSED_LATE_TILES", on)
        assert F._early_copies_enabled() is on
        assert F._late_tiles_enabled() is on
    monkeypatch.setattr(F, "_EARLY_FIRST_COPIES", False)
    assert F._early_copies_enabled() is False


def test_fold_ragged_xla_plan_c32(monkeypatch):
    """TPU_MOE_DECODE_STREAM_FOLD_RAGGED_XLA (the c32 point) at the c32 served
    decode MoE shapes (EP8, 18 local slots, K 6144, F 3072, top-4, stream
    1536:3, FOLD_COMBINE=768, FOLD_RAGGED=192): T192 folds on the XLA path
    with every routed row in VMEM; off, it stays unfolded (as the c48 tree
    plans it without the route-plan kernel); T128 folds either way."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as S
    from vllm_torchtpu.layers.core import fused_moe_gmm as M

    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "768")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", "1536:3@2048")
    monkeypatch.setattr(S, "eligible", lambda *a: None)
    monkeypatch.setattr(M, "_use_bounded_onehot", lambda t, *a: t % 128 == 0)
    _set(monkeypatch, "TPU_MOE_DECODE_STREAM_FOLD_RAGGED", "192")
    fp4, k, f, g = jnp.float4_e2m1fn, 6144, 3072, 18
    args = (
        jax.ShapeDtypeStruct((g, k, 2 * f), fp4),
        jax.ShapeDtypeStruct((g, f, k), fp4),
        jax.ShapeDtypeStruct((g, k // 128, 1, 2 * f), jnp.float32),
        jax.ShapeDtypeStruct((g, f // 128, 1, k), jnp.float32),
    )

    def plan(t):
        return M._stream_fold_plan(
            jax.ShapeDtypeStruct((t, k), jnp.bfloat16), *args,
            jax.ShapeDtypeStruct((t, 4), jnp.bfloat16), topk=4,
            activation="swigluoai", rhs_quant_dtype=None, padded_hidden_size=k,
            onehot_moe_permute_threshold=2048, tc_shared=False,
        )

    _set(monkeypatch, "TPU_MOE_DECODE_STREAM_FOLD_RAGGED_XLA", False)
    assert plan(192) is None
    t128 = plan(128)
    assert t128 is not None
    _set(monkeypatch, "TPU_MOE_DECODE_STREAM_FOLD_RAGGED_XLA", True)
    assert plan(192) == (1536, 3, 768)
    assert plan(160) is None  # not listed
    assert plan(128) == t128
