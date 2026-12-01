# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DeepSeek-V4.1 v2 local-query PCP."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.core.pcp_sequence_layout import (
    PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutPlan,
)
from vllm_torchtpu.models.vllm import (
    _TPUDeepseekV41Config,
    install_pcp_model_capabilities,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import (
    attention as v2_attn,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2 import (
    host_engram,
    pcp,
)
from vllm_torchtpu.utils import HostSequenceLookbackInputs

pytestmark = pytest.mark.cpu_test


@dataclass
class _FakeAttnMetadata:
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    block_tables: torch.Tensor
    request_distribution: torch.Tensor


def test_pcp_step_local_metadata_and_shared_block_table_identity(monkeypatch):
    # Global batch: 2 requests of lengths 5 and 3 (total=8), split across PCP=2
    # -> interleave=4; rank 0 owns [0..4) (req 0 tokens 0..3),
    # rank 1 owns [4..8) (req 0 token 4 + req 1 tokens 0..2).
    local_bucket = 4
    rank0_pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    rank1_pos = torch.tensor([4, 0, 1, 2], dtype=torch.int32)
    packed_all = torch.cat([rank0_pos, rank1_pos], dim=0)
    monkeypatch.setattr(pcp, "all_gather_equal_tokens", lambda x, dim=0: packed_all)

    shared_table = torch.tensor([[10, 11], [20, 21], [0, 0]], dtype=torch.int32)
    meta_a = _FakeAttnMetadata(
        seq_lens=torch.tensor([5, 3, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5, 8, 8], dtype=torch.int32),
        block_tables=shared_table,
        request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32),
    )
    meta_b = _FakeAttnMetadata(
        seq_lens=meta_a.seq_lens,
        query_start_loc=meta_a.query_start_loc,
        block_tables=shared_table,
        request_distribution=meta_a.request_distribution,
    )
    window_starts = torch.tensor([1, 2, 0], dtype=torch.int32)

    step1 = pcp.PcpStep.build(
        {"l0.swa_cache": meta_a, "l1.swa_cache": meta_b},
        rank1_pos,
        rank=torch.tensor(1, dtype=torch.int32),
        pcp_size=2,
        window_starts=window_starts,
    )

    assert torch.equal(
        step1.positions, torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.int32)
    )
    assert torch.equal(step1.seq_lens, torch.tensor([5, 3, 0], dtype=torch.int32))
    assert torch.equal(
        step1.query_start_loc, torch.tensor([0, 1, 4, 4], dtype=torch.int32)
    )
    assert torch.equal(
        step1.request_distribution, torch.tensor([0, 0, 2], dtype=torch.int32)
    )
    assert step1.local_window_starts is not None
    assert torch.equal(
        step1.local_window_starts, torch.tensor([1, 2, 0], dtype=torch.int32)
    )

    local_dict = step1.local_dict({"l0.swa_cache": meta_a, "l1.swa_cache": meta_b})
    # Shared block tables must retain identity after local compaction so
    # `_swa_group_tables` and stage-cache lookups hit across layers.
    assert (
        local_dict["l0.swa_cache"].block_tables
        is local_dict["l1.swa_cache"].block_tables
    )
    assert local_dict["l0.swa_cache"].block_tables.tolist() == [
        [10, 11],
        [20, 21],
        [0, 0],
    ]

    # Rank 0 trims req 0 from 5 down to 4 and drops req 1.
    step0 = pcp.PcpStep.build(
        {"l0.swa_cache": meta_a},
        rank0_pos,
        rank=torch.tensor(0, dtype=torch.int32),
        pcp_size=2,
        window_starts=window_starts,
    )
    assert torch.equal(step0.seq_lens, torch.tensor([4, 0, 0], dtype=torch.int32))
    assert torch.equal(
        step0.query_start_loc, torch.tensor([0, 4, 4, 4], dtype=torch.int32)
    )
    assert torch.equal(
        step0.request_distribution, torch.tensor([0, 0, 1], dtype=torch.int32)
    )
    assert torch.equal(
        step0.local_window_starts, torch.tensor([1, 0, 0], dtype=torch.int32)
    )
    assert step0.local_rows(step0.positions, local_bucket).tolist() == [0, 1, 2, 3]


def test_pcp_phase1_bumps_phase2_candidate_index_version():
    attn = object.__new__(v2_attn.DeepseekV41Attention)
    attn.indexer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="l2.indexer.k_cache"),
        wk=lambda x: x,
        k_norm=lambda x: x,
    )
    attn._rotate = lambda x, pos: x

    phase1_cache: dict = {}
    phase2_cache: dict = {}
    with (
        mock.patch.object(v2_attn, "_insert"),
        mock.patch.object(v2_attn, "_active_stage_attn_cache", phase2_cache),
    ):
        attn._produce_index_k(
            torch.zeros(4, 8),
            torch.arange(4, dtype=torch.int32),
            torch.zeros(2, 4, 8),
            torch.arange(4, dtype=torch.int32),
            torch.ones(4, dtype=torch.bool),
            stage_cache=phase1_cache,
            extra_stage_cache=phase2_cache,
        )

    key = ("candidate_index_version", "l2.indexer.k_cache")
    assert phase1_cache[key] == 1
    assert phase2_cache[key] == 1


def test_capture_host_engram_inputs_contiguous_pcp_and_async_substitution(monkeypatch):
    # Two requests of length 3 and 2 (total=5), PCP=2 -> interleave=3, padded=4.
    # Packed layout: rank 0 holds [t0, t1, t2, pad], rank 1 holds [t3, t4, pad, pad].
    req_to_packed = np.array([0, 1, 2, 4, 5], dtype=np.int32)
    plan = SequenceLayoutPlan(
        descriptor=PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR,
        token_slice=slice(4, 8),
        global_num_tokens=5,
        global_padded_num_tokens=8,
        local_num_tokens=2,
        local_padded_num_tokens=4,
        interleave_size=3,
        _request_major_to_packed_token_indices=req_to_packed,
    )
    runner = SimpleNamespace(
        _last_sequence_layout_plan=plan,
        _attn_metadata_builder_ctx=SimpleNamespace(start_index=0, num_reqs=2),
        input_ids_cpu=torch.tensor([10, 11, 12, 0, 20, 999, 0, 0], dtype=torch.int32),
        positions_cpu=torch.tensor([0, 1, 2, 0, 5, 6, 0, 0], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 3, 5, 5], dtype=torch.int32),
        lookback_token_ids=SimpleNamespace(
            cpu=torch.full((4, 2), -1, dtype=torch.int32)
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2),
        input_batch=SimpleNamespace(
            req_ids=["r0", "r1"],
            num_computed_tokens_cpu=np.array([0, 5], dtype=np.int32),
            token_ids_cpu=np.array(
                [
                    [10, 11, 12, 0, 0, 0, 0],
                    [1, 2, 3, 4, 5, 20, 999],
                ],
                dtype=np.int32,
            ),
        ),
        _pre_async_results=SimpleNamespace(
            req_id_to_index_copy={"r1": 0},
            wait_for_copy=lambda: torch.tensor([20, 777], dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        host_engram,
        "get_pcp_group",
        lambda: SimpleNamespace(rank_in_group=1, world_size=2),
    )

    out = host_engram.capture_host_engram_inputs(runner, num_reqs=2)
    assert isinstance(out, HostSequenceLookbackInputs)
    assert out.tokens.tolist() == [10, 11, 12, 20, 777]
    assert out.positions.tolist() == [0, 1, 2, 5, 6]
    assert out.query_start_loc.tolist() == [0, 3, 5]
    assert out.lookback_token_ids.tolist() == [[-1, -1], [5, 4]]
    assert out.local_start == 3
    assert out.num_local == 2

    # Dummy PCP plans must return None so warmup skips host hashing.
    dummy_plan = SequenceLayoutPlan(
        descriptor=PCP_CONTIGUOUS_SEQUENCE_LAYOUT_DESCRIPTOR,
        token_slice=slice(0, 4),
        global_num_tokens=8,
        global_padded_num_tokens=8,
        local_num_tokens=4,
        local_padded_num_tokens=4,
        is_dummy=True,
        interleave_size=4,
    )
    runner._last_sequence_layout_plan = dummy_plan
    assert host_engram.capture_host_engram_inputs(runner, num_reqs=2) is None

    # CP=1 (ALL layout) remains on the HostEngramInputs path.
    runner._last_sequence_layout_plan = SequenceLayoutPlan(
        descriptor=DEFAULT_SEQUENCE_LAYOUT_DESCRIPTOR,
        token_slice=slice(0, 4),
        global_num_tokens=4,
        global_padded_num_tokens=4,
        local_num_tokens=4,
        local_padded_num_tokens=4,
    )
    runner.seq_lens_np = np.array([3, 7], dtype=np.int32)
    runner.input_batch.num_prompt_tokens = np.array([3, 7], dtype=np.int32)
    cp1_out = host_engram.capture_host_engram_inputs(runner, num_reqs=2)
    assert isinstance(cp1_out, host_engram.HostEngramInputs)


def test_engram_gathered_num_tokens_guards_dp1(monkeypatch):
    monkeypatch.setattr(
        host_engram,
        "get_forward_context",
        lambda: SimpleNamespace(
            additional_kwargs={"tpu_num_tokens_across_dp_cpu": [128, 128]}
        ),
    )
    monkeypatch.setattr(
        host_engram,
        "get_dp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(host_engram, "upstream_engram_gathered_num_tokens", lambda: 64)
    assert host_engram.engram_gathered_num_tokens() == 64


def test_pcp_model_capabilities_and_replicated_kv_memory_budget():
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    import vllm_torchtpu

    install_pcp_model_capabilities()
    assert _TPUDeepseekV41Config.uses_contiguous_pcp_layout is True
    assert _TPUDeepseekV41Config.shares_engram_host_table_across_pcp is True

    vllm_torchtpu._patch_vllm_hybrid_pcp_block_sizes()
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
    )
    pcp_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=1024, uses_contiguous_pcp_layout=True
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=8, decode_context_parallel_size=1
        ),
    )
    sharded_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=1024, uses_contiguous_pcp_layout=False
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=8, decode_context_parallel_size=1
        ),
    )
    # Contiguous PCP replicates full KV across PCP ranks -> 8x pages vs sharded PCP.
    assert spec.max_memory_usage_bytes(pcp_cfg) == 8 * spec.max_memory_usage_bytes(
        sharded_cfg
    )


def test_engram_dp_group_pcp_patch_allows_shared_memory_at_tp1_dp1():
    from vllm.config.engram import EngramConfig

    import vllm_torchtpu

    vllm_torchtpu._patch_vllm_engram_dp_group_pcp()
    cfg = EngramConfig(cpu_offload=True)
    model_cfg = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
        shares_engram_host_table_across_pcp=True,
    )
    parallel_cfg = SimpleNamespace(
        prefill_context_parallel_size=8,
        data_parallel_size=1,
        tensor_parallel_size=1,
        enable_elastic_ep=False,
        embedding_across_dp=False,
    )
    cfg.verify_model_config(model_cfg)
    cfg.resolve_dp_shared_memory(parallel_cfg)
    assert cfg.dp_shared_memory is True
    # Must not raise even though data_parallel_size == 1.
    cfg.verify_parallel_config(parallel_cfg)


def test_pcp_host_engram_hashes_pad_with_in_bounds_row_zero():
    from vllm_torchtpu.models.vllm.deepseek_v41.v2.model import DeepseekV41Model

    model = object.__new__(DeepseekV41Model)
    model.engram_hash = SimpleNamespace(
        multipliers=torch.zeros((2, 3), dtype=torch.int64),
        primes=torch.zeros((2, 2, 4), dtype=torch.int64),
        hash_on_host=lambda tokens, *args: torch.full(
            (tokens.shape[0], 2, 8), 7, dtype=torch.int32
        ),
    )

    # Empty local slice (e.g. high PCP rank on a short prompt).
    empty_host = HostSequenceLookbackInputs(
        tokens=torch.tensor([1, 2], dtype=torch.int32),
        positions=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        lookback_token_ids=torch.full((1, 2), -1, dtype=torch.int32),
        local_start=2,
        num_local=0,
    )
    hashes, mask = model._pcp_host_engram_hashes(empty_host, local_tokens=4)
    assert hashes.shape == (4, 2, 8)
    assert (hashes >= 0).all()
    assert hashes.max().item() == 0
    assert mask.tolist() == [False, False, False, False]

    # Partial local slice (count < local_tokens): valid rows hold hashes, tail holds 0.
    partial_host = HostSequenceLookbackInputs(
        tokens=torch.tensor([1, 2, 3], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        lookback_token_ids=torch.full((1, 2), -1, dtype=torch.int32),
        local_start=1,
        num_local=2,
    )
    hashes, mask = model._pcp_host_engram_hashes(partial_host, local_tokens=4)
    assert (hashes >= 0).all()
    assert (hashes[:2] == 7).all()
    assert (hashes[2:] == 0).all()
    assert mask.tolist() == [True, True, False, False]


def test_dsv41_moe_gathers_input_ids_over_pcp_for_gmm(monkeypatch):
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE as UpstreamMoE

    from vllm_torchtpu.layers.adapter.quantization import (
        deepseek_v41 as dsv41_quant,
    )

    seen: list[torch.Tensor] = []

    def fake_super_forward(self, hidden_states, input_ids=None, mega_gate=None):
        del self, hidden_states, mega_gate
        seen.append(input_ids)
        return input_ids

    monkeypatch.setattr(UpstreamMoE, "forward", fake_super_forward)
    pcp_calls: list[int] = []

    class _FakeGroup:
        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            pcp_calls.append(dim)
            return torch.cat([x, x + 100], dim=dim)

    monkeypatch.setattr(dsv41_quant, "get_pcp_group", lambda: _FakeGroup())

    def make_moe(*, fused_owns: bool, has_tid2eid: bool, has_bias_vl: bool):
        moe = object.__new__(dsv41_quant.DeepseekV41MoE)
        moe.use_sequence_parallel = False
        moe.gate = SimpleNamespace(tid2eid=torch.zeros(1) if has_tid2eid else None)
        moe.experts = SimpleNamespace(
            do_naive_dispatch_combine=False,
            routed_experts=SimpleNamespace(
                bias_vl=torch.zeros(1) if has_bias_vl else None
            ),
            moe_config=SimpleNamespace(
                pcp_size=2,
                moe_parallel_config=SimpleNamespace(use_all2all_kernels=False),
            ),
            _fused_ep_owns_pcp_collectives=lambda: fused_owns,
        )
        return moe

    local_ids = torch.tensor([1, 2], dtype=torch.int32)
    hidden = torch.zeros((2, 4))

    # GMM + PCP with bias_vl or tid2eid gathers input_ids across PCP.
    make_moe(fused_owns=False, has_tid2eid=False, has_bias_vl=True).forward(
        hidden, local_ids
    )
    assert pcp_calls == [0]
    assert seen[-1].tolist() == [1, 2, 101, 102]

    make_moe(fused_owns=False, has_tid2eid=True, has_bias_vl=False).forward(
        hidden, local_ids
    )
    assert pcp_calls == [0, 0]
    assert seen[-1].tolist() == [1, 2, 101, 102]

    # Fused EP owning PCP collectives keeps input_ids local.
    make_moe(fused_owns=True, has_tid2eid=True, has_bias_vl=True).forward(
        hidden, local_ids
    )
    assert pcp_calls == [0, 0]
    assert seen[-1] is local_ids


def test_moe_routing_uses_pcp_group_for_partitioned_logits(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    from vllm_torchtpu.layers.adapter import moe_routing

    used_groups: list[str] = []

    class _FakeGroup:
        def __init__(self, name: str, rank: int = 1):
            self.name = name
            self.rank_in_group = rank

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            used_groups.append(self.name)
            return torch.cat([x, x], dim=dim)

    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: _FakeGroup("pcp"))
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: _FakeGroup("dp"))
    monkeypatch.setattr(parallel_state, "get_ep_group", lambda: _FakeGroup("ep"))

    layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            experts_per_token=2,
            is_sequence_parallel=False,
            pcp_size=2,
            dp_size=1,
        ),
        custom_routing_function=None,
        renormalize=False,
        scoring_func="softmax",
        hash_indices_table=None,
        use_grouped_topk=False,
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
    )
    hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]], dtype=torch.float32)

    weights, ids, gathered = moe_routing._route_logical(layer, hidden, logits)
    assert gathered is True
    assert used_groups == ["pcp"]
    assert weights.shape == (4, 2)
    assert ids.shape == (4, 2)
