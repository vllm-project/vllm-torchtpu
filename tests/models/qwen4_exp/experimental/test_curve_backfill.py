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
"""CPU unit tests for active curve-point QSA / HC / PLE / MoE backfill."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import (
    envs,
    moe_decode,
    ple_offload,
    pooled_ple,
    qsa_rank_operands,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    dcp_merge_fused,
    fused_kv_write,
    hc_decode,
    hc_decode_wide,
    ple_d14_fold,
    ple_fused,
    qsa_fused_union_keys,
    qsa_glueb,
    qsa_qchain,
    qsa_qprep_fused,
    sparsecore_topk,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    pool as ple_pool,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels import (
    vllm_adapter as hc_adapter,
)
from vllm_torchtpu.models.qwen4_exp.experimental.ops import qsa_qproj_fill_op

# ---------------------------------------------------------------------------
# QSA Prefill
# ---------------------------------------------------------------------------


def test_qsa_qchain_edits_and_validation(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_QSA_QCHAIN", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_QCHAIN_EDITS", raising=False)
    assert qsa_qchain.edits() == frozenset()
    assert not qsa_qchain.engaged(1)

    monkeypatch.setenv("VLLM_TPU_QSA_QCHAIN", "1")
    assert qsa_qchain.edits() == frozenset({"1", "2", "3", "4"})
    assert qsa_qchain.engaged(2)

    monkeypatch.setenv("VLLM_TPU_QSA_QCHAIN_EDITS", "14")
    assert qsa_qchain.edits() == frozenset({"1", "4"})
    assert qsa_qchain.engaged(1) and not qsa_qchain.engaged(3)

    monkeypatch.setenv("VLLM_TPU_QSA_QCHAIN_EDITS", "19")
    with pytest.raises(ValueError, match="VLLM_TPU_QSA_QCHAIN_EDITS"):
        qsa_qchain.edits()


def test_qsa_qprep_fused_decide_and_partner_matrix():
    assert qsa_qprep_fused.decide(1024, 16, 256, 64) is None
    assert qsa_qprep_fused.applies(1024, 16, 256, 64)
    assert qsa_qprep_fused.decide(512, 16, 256, 64) == "rows<1024"
    assert qsa_qprep_fused.decide(1024, 4, 256, 64) == "heads%8!=0"
    assert qsa_qprep_fused.decide(1024, 16, 192, 64) == "head_dim%128!=0"
    assert qsa_qprep_fused.decide(1024, 16, 256, 63) == "rotary_odd"

    perm = qsa_qprep_fused._partner_matrix(64)
    assert perm.shape == (128, 128)
    x = np.arange(128, dtype=np.float32)
    y = x @ perm
    np.testing.assert_array_equal(y[:32], x[32:64])
    np.testing.assert_array_equal(y[32:64], x[:32])
    np.testing.assert_array_equal(y[64:], np.zeros(64, dtype=np.float32))


def test_qsa_glueb_predicates_and_fold_mask(monkeypatch):
    assert qsa_glueb.prefill_step(1024, 8, 4)
    assert not qsa_glueb.prefill_step(512, 8, 4)
    assert not qsa_glueb.prefill_step(1024, 256, 4)

    raw = jnp.zeros((1024, 128), jnp.bfloat16)
    ring = jnp.zeros((16, 8, 128), jnp.bfloat16)
    tags = jnp.zeros((16, 8, 2), jnp.int32)
    monkeypatch.delenv("VLLM_TPU_QSA_PREFILL_RING_PRODUCER", raising=False)
    assert not qsa_glueb.ring_producer_applies(raw, ring, tags, 4, True)
    assert not qsa_glueb.value_shift_applies(raw, 4, True)

    monkeypatch.setenv("VLLM_TPU_QSA_PREFILL_RING_PRODUCER", "1")
    assert qsa_glueb.ring_producer_applies(raw, ring, tags, 4, True)
    assert not qsa_glueb.ring_producer_applies(
        raw, ring, tags, 4, True, update_shift=True
    )
    assert qsa_glueb.value_shift_applies(raw, 4, True)

    monkeypatch.setenv("VLLM_TPU_QSA_PREFILL_EPI_FOLD", "1")
    assert qsa_glueb.epi_fold()
    out = qsa_glueb.fold_mask(jnp.array([True, False]), jnp.array([3.0, 5.0]))
    np.testing.assert_array_equal(np.asarray(out), np.array([3.0, 0.0]))


def test_qsa_qproj_fill_slices_and_fake():
    assert qsa_qproj_fill_op.fill_slices(2048, 16, 4, 0) == 2
    assert qsa_qproj_fill_op.fill_slices(1024, 16, 4, 0) == 0
    assert qsa_qproj_fill_op.fill_slices(128, 32, 4, 0) == 0
    h = torch.empty((16, 64), dtype=torch.bfloat16)
    w = torch.empty((128, 64), dtype=torch.bfloat16)
    out = qsa_qproj_fill_op._fake_qproj_fill(
        h, w, group_base=0, slots=4, max_query_len=1, chunk_override=0, precision="bf16"
    )
    assert out.shape == (16, 128) and out.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# QSA Decode
# ---------------------------------------------------------------------------


def test_qsa_rank_operands_sharing(monkeypatch):
    qsa_rank_operands._SHARED.clear()
    monkeypatch.delenv("VLLM_TPU_QSA_SHARED_RANK_OPERANDS", raising=False)
    a = qsa_rank_operands.rank_operand("dcp", 2)
    b = qsa_rank_operands.rank_operand("dcp", 2)
    assert a is not b
    assert int(a.item()) == 2 and a.dtype == torch.int32

    monkeypatch.setenv("VLLM_TPU_QSA_SHARED_RANK_OPERANDS", "1")
    c = qsa_rank_operands.rank_operand("dcp", 2)
    d = qsa_rank_operands.rank_operand("dcp", 2)
    e = qsa_rank_operands.rank_operand("dcp", 3)
    assert c is d
    assert c is not e
    qsa_rank_operands._SHARED.clear()


def test_qsa_fused_union_keys_and_helpers(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_QSA_DECODE_FUSED_UNION", raising=False)
    monkeypatch.delenv("VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE", raising=False)
    assert not qsa_fused_union_keys.enabled()
    assert qsa_fused_union_keys.issue() == "serial"
    assert qsa_fused_union_keys.compile_factors() == {}

    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_FUSED_UNION", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE", "overlap")
    assert qsa_fused_union_keys.enabled()
    assert qsa_fused_union_keys.issue() == "overlap"
    assert qsa_fused_union_keys.compile_factors() == {
        "VLLM_TPU_QSA_DECODE_FUSED_UNION": "1",
        "VLLM_TPU_QSA_DECODE_FUSED_UNION_ISSUE": "overlap",
    }

    assert dcp_merge_fused._block_rows(128) == 128
    assert dcp_merge_fused._block_rows(12) == 8
    vals_pair = jnp.ones((2, 4, 8), jnp.float32)
    pos_pair = jnp.full((2, 4, 8), dcp_merge_fused.EMPTY, jnp.int32)
    gathered = dcp_merge_fused._gathered_rows(vals_pair, pos_pair)
    assert gathered.shape == (4, 16)
    assert int(gathered[0, 0]) == dcp_merge_fused.BITS_NEG_INF


def test_sparsecore_bounded_copy_and_lean_kv_write(monkeypatch):
    ok, reason = sparsecore_topk.bounded_copy_decision(16, 2048, False)
    assert not ok and reason == "bounded copy not requested"
    assert sparsecore_topk.bounded_copy_decision(16, 2048, True)[0] is False
    assert sparsecore_topk.bounded_copy_decision(32, 2048, True)[0] is True

    monkeypatch.delenv("VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN", raising=False)
    assert not fused_kv_write.lean_writer_enabled()
    monkeypatch.setenv("VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN", "1")
    assert fused_kv_write.lean_writer_enabled()
    assert fused_kv_write.bind_geometry_supported(
        (8, 16, 1, 2, 128), torch.bfloat16, main_slot=None
    )
    assert fused_kv_write.bind_geometry_supported(
        (8, 16, 1, 4, 128), torch.float8_e4m3fn, main_slot=0
    )
    assert not fused_kv_write.bind_geometry_supported(
        (8, 16, 1, 2, 128), torch.bfloat16, main_slot=0
    )


# ---------------------------------------------------------------------------
# HC
# ---------------------------------------------------------------------------


def test_hc_decode_limits_wide_and_choice(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_HC_XLA_MAX_ROWS", raising=False)
    monkeypatch.delenv("VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS", raising=False)
    assert hc_decode.decode_xla_max_rows() == 0
    assert not hc_decode.decode_xla_applies(32, 0)
    assert hc_decode.decode_xla_applies(32, 64)
    assert not hc_decode.decode_xla_applies(128, 64)

    assert hc_decode.decode_fused_max_rows() == (0, 0)
    assert hc_decode.decode_fused_allows(256, (0, 0))
    monkeypatch.setenv("VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS", "128:256")
    assert hc_decode.decode_fused_max_rows() == (128, 256)
    assert hc_decode.decode_fused_allows(128, (128, 256))
    assert not hc_decode.decode_fused_allows(192, (128, 256))
    assert hc_decode.decode_fused_allows(256, (128, 256))

    # Half-open 128-row gate: 128 falls through to the divisor loop (returns 128)
    # without evaluating `tokens <= 128`.
    class _HalfOpenCheck(int):
        def __le__(self, other):
            raise AssertionError("decode_token_tile must use < 128, not <= 128")

    assert hc_decode.decode_token_tile(_HalfOpenCheck(128)) == 128
    assert hc_decode.decode_token_tile(_HalfOpenCheck(64)) == 64

    assert hc_decode_wide.wide_applies(160)
    assert hc_decode_wide.wide_applies(320)
    assert not hc_decode_wide.wide_applies(128)
    assert not hc_decode_wide.wide_applies(512)
    assert hc_decode_wide.row_blocks(320, 128) == ((0, 128), (128, 96), (224, 96))

    fn, tag = hc_adapter._decode_mix_choice(
        cmp=False, wide=1, inject_fold=True, w1_sched="1"
    )
    assert callable(fn) and tag == "_w1fs"
    with pytest.raises(ValueError, match="exclusive"):
        hc_adapter._decode_mix_choice(cmp=True, wide=1, inject_fold=False, w1_sched="")
    with pytest.raises(ValueError, match="TPU_QWEN4_HC_DECODE_INJECT_FOLD"):
        hc_adapter._decode_mix_choice(cmp=False, wide=0, inject_fold=True, w1_sched="")


# ---------------------------------------------------------------------------
# PLE
# ---------------------------------------------------------------------------


def test_ple_helpers_d14_fold_host_ids_and_channel_shard(monkeypatch):
    assert ple_pool.bounded_request_rows(64, 128, 4) == 16
    assert ple_pool.bounded_request_rows(64, 8, 4) == 8

    monkeypatch.delenv("VLLM_TPU_PLE_WRDEFER", raising=False)
    assert ple_pool.wrdefer_depth() == 0
    monkeypatch.setenv("VLLM_TPU_PLE_WRDEFER", "4")
    assert ple_pool.wrdefer_depth() == 4

    monkeypatch.delenv("VLLM_TPU_PLE_CHANNEL_SHARD", raising=False)
    assert ple_pool.channel_shard_streams() == 0
    monkeypatch.setenv("VLLM_TPU_PLE_CHANNEL_SHARD", "4")
    assert ple_pool.channel_shard_streams() == 4

    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
        parallel_config=None,
        cache_config=None,
    )
    spec = pooled_ple.channel_shard_spec(
        tp_rank=1, tp_size=4, hc_count=4, hidden_size=2560, cfg=cfg
    )
    assert spec == (4, 1, 1)
    monkeypatch.delenv("VLLM_TPU_PLE_CHANNEL_SHARD", raising=False)
    assert pooled_ple.channel_shard_spec(1, 4, 4, 2560, cfg) is None

    # D14 fold geometry and VMEM budget check.
    pool_arr = jnp.zeros((16, 32, 2, 128), jnp.bfloat16)
    geom = ple_d14_fold.fold_geometry(pool_arr, channels=512, state_len=3, window=4)
    assert geom == (2, 4)
    x = jnp.zeros((32, 512), jnp.bfloat16)
    weight = jnp.zeros((512, 4), jnp.bfloat16)
    ckpt_ids = jnp.zeros((8, 4), jnp.int32)
    assert ple_d14_fold.fold_applies(
        pool_arr, x, weight, ckpt_ids, dilation=1, state_len=3
    )

    # PLE fused projection dim helper.
    assert ple_fused._proj_dims(False) == (((1,), (1,)), ((), ()))
    assert ple_fused._proj_dims(True) == (((1,), (0,)), ((), ()))

    # PLE host ids stash/take match and shape-mismatch fallback.
    ple_offload.clear_host_ids()
    monkeypatch.setenv("VLLM_TPU_PLE_HOST_IDS", "1")
    monkeypatch.setenv("VLLM_TPU_PLE_HOST_IDS_CHECK", "0")
    assert ple_offload.host_ids_enabled()
    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    ple_offload.stash_host_ids("layer0", ids)
    taken = ple_offload.take_host_ids("layer0", ids)
    assert taken is ids
    assert ple_offload.take_host_ids("layer0", ids) is None

    ple_offload.stash_host_ids("layer0", torch.tensor([1, 2], dtype=torch.int32))
    assert ple_offload.take_host_ids("layer0", ids) is None


# ---------------------------------------------------------------------------
# MoE Decode Compaction Wiring
# ---------------------------------------------------------------------------


def test_moe_decode_compact_and_pipe_wiring(monkeypatch):
    seen = []

    def fake_kernel(rank, x, *args, **kwargs):
        seen.append(kwargs)
        return x

    monkeypatch.setattr(moe_decode, "_kernel_body", fake_kernel)
    monkeypatch.setattr(moe_decode, "plan_weight_ring", lambda *a, **k: (None, 3))
    rank = np.array([[0, 0]], np.int32)
    w = np.zeros((1, 1), np.float32)

    # Non-pipelined compact_rows activates at >= 256 tokens when fold != "off".
    moe_decode._layer(
        rank,
        np.zeros((256, 8), np.float32),
        *([w] * 9),
        np.zeros((256, 2), np.float32),
        np.zeros((256, 2), np.int32),
        n_ranks=8,
        topk=2,
        expert_parallel=False,
        max_tokens=256,
        fold="kernel",
        compact_rows=32,
    )
    assert seen[-1]["compact_rows"] == 32
    assert "compact_pipe" not in seen[-1]

    # Pipelined compact_pipe takes precedence at >= compact_pipe_min.
    moe_decode._layer(
        rank,
        np.zeros((160, 8), np.float32),
        *([w] * 9),
        np.zeros((160, 2), np.float32),
        np.zeros((160, 2), np.int32),
        n_ranks=8,
        topk=2,
        expert_parallel=False,
        max_tokens=256,
        fold="kernel",
        compact_rows=48,
        compact_pipe_min=160,
        compact_pipe_rows=32,
    )
    assert seen[-1]["compact_rows"] == 32
    assert seen[-1]["compact_pipe"] is True

    # Invalid FUSED_MOE_DECODE_COMPACT_ROWS rejected by _build_op.
    monkeypatch.setenv("FUSED_MOE_DECODE_COMPACT_ROWS", "12")
    with pytest.raises(ValueError, match="FUSED_MOE_DECODE_COMPACT_ROWS"):
        moe_decode._build_op(object(), 8, 2, False, 256)
    monkeypatch.delenv("FUSED_MOE_DECODE_COMPACT_ROWS")
    monkeypatch.setenv("FUSED_MOE_DECODE_COMPACT_PIPE", "160")
    monkeypatch.setenv("FUSED_MOE_DECODE_COMPACT_PIPE_ROWS", "12")
    with pytest.raises(ValueError, match="FUSED_MOE_DECODE_COMPACT_PIPE_ROWS"):
        moe_decode._build_op(object(), 8, 2, False, 256)


def test_all_backfilled_env_flags_registered():
    expected = (
        "VLLM_TPU_QSA_QCHAIN",
        "VLLM_TPU_QSA_QCHAIN_EDITS",
        "VLLM_TPU_QSA_MAIN_KV_DMA_BATCH",
        "VLLM_TPU_QSA_PREFILL_EPI_FOLD",
        "VLLM_TPU_QSA_PREFILL_INDEXER_NO_COND",
        "VLLM_TPU_QSA_PREFILL_QPREP_FUSED",
        "VLLM_TPU_QSA_PREFILL_QPROJ_FILL",
        "VLLM_TPU_QSA_PREFILL_RING_PRODUCER",
        "VLLM_TPU_QSA_PREFILL_UNION_ALIGN_GATHER",
        "VLLM_TPU_QSA_PREFILL_UNION_BF16_SOFTMAX",
        "VLLM_TPU_QSA_PREFILL_UNION_FOS",
        "VLLM_TPU_QSA_PREFILL_UNION_LEAN_TILE",
        "VLLM_TPU_QSA_PREFILL_UNION_MASK_VIEW",
        "VLLM_TPU_QSA_PREFILL_UNION_VGUARD_LEAN",
        "VLLM_TPU_QSA_PREFILL_UNION_WALK_RING",
        "VLLM_TPU_QSA_DCP_FUSED_MERGE",
        "VLLM_TPU_QSA_DCP_SC_BOUNDED_COPY",
        "VLLM_TPU_QSA_DECODE_FUSED_UNION",
        "VLLM_TPU_QSA_INDEXER_PADDED_ROWS",
        "VLLM_TPU_QSA_INDEX_ROPE_DERIVED",
        "VLLM_TPU_QSA_FUSED_KV_WRITE_LEAN",
        "VLLM_TPU_QSA_INDEXER_KEY_LANES",
        "VLLM_TPU_QSA_DCP_ONE_GATHER",
        "VLLM_TPU_QSA_DECODE_KV_BLOCK_ONE_WINDOW",
        "VLLM_TPU_QSA_DECODE_NO_EARLY_EXIT",
        "VLLM_TPU_QSA_DRAFT_NO_INDEX_STATE",
        "VLLM_TPU_QSA_INDEXER_STRIDED_KEYS",
        "VLLM_TPU_QSA_SHARED_RANK_OPERANDS",
        "TPU_QWEN4_HC_DECODE_WIDE",
        "TPU_QWEN4_HC_DECODE_INJECT_FOLD",
        "TPU_QWEN4_HC_DECODE_W1_SCHED",
        "TPU_QWEN4_HC_PREFILL_DOWN_ASM",
        "TPU_QWEN4_HC_PREFILL_FOLD",
        "VLLM_TPU_HC_DECODE_FUSED_MAX_ROWS",
        "VLLM_TPU_HC_XLA_MAX_ROWS",
        "VLLM_TPU_PLE_FUSED",
        "VLLM_TPU_PLE_FUSED_PRECISION",
        "VLLM_TPU_PLE_FUSED_TAP_MODE",
        "VLLM_TPU_PLE_FUSED_TILE",
        "VLLM_TPU_PLE_CONV_ONEHOT",
        "VLLM_TPU_PLE_HOST_IDS",
        "VLLM_TPU_PLE_D14_FOLD",
        "VLLM_TPU_PLE_DECODE_BOUNDED",
        "VLLM_TPU_PLE_LOOKUP_CHUNK_MIN_ROWS",
        "VLLM_TPU_PLE_WRDEFER",
        "VLLM_TPU_PLE_CHANNEL_SHARD",
        "FUSED_MOE_DECODE_COMPACT_PIPE",
        "FUSED_MOE_DECODE_COMPACT_PIPE_ROWS",
        "FUSED_MOE_DECODE_COMPACT_ROWS",
        "TPU_MOE_NONEP_RFORM_PORT",
        "TPU_MOE_COMBINE_PRESORTED",
        "TPU_MOE_NONEP_DISPATCH_CHUNKS",
    )
    for name in expected:
        assert name in envs.environment_variables, name
