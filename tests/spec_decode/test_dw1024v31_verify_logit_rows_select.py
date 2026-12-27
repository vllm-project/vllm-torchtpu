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
"""Unit tests for dw1024v31: bit-exact DDP3 unequal-partition
`select_verify_hidden_rows` -> `compute_verify_logit_rows` (`lm_head_stream_a2a`)
and new fast profiles (`r24b-fp8idx-dw1024-rw8`, `r23c-fast`)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

# Older local Cloudtop torch_tpu builds reject list[jax.Array] in
# lora_slot_update_op.py at import time; stub only that unrelated LoRA op if
# importing tpu_runner hits it locally (container torch_tpu imports natively).
try:
    from vllm_torchtpu.runner import tpu_runner
except ValueError as _exc:
    if "stacked_weights: list[jax.Array]" not in str(_exc):
        raise
    _stub = ModuleType("vllm_torchtpu.layers.adapter.custom_ops.lora_slot_update_op")
    _stub.write_adapter_to_slot = None
    _stub.update_lora_slot = None
    sys.modules[_stub.__name__] = _stub
    from vllm_torchtpu.runner import tpu_runner

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    RejectionSampler,
)
from vllm_torchtpu.models.minimax_m3.experimental import profiles
from vllm_torchtpu.runner.tpu_runner import (
    TPUModelRunner,
    _verify_logit_rows_from_shards,
    _verify_logit_rows_select_enabled,
)


def _ddp3_vllm_config(partitions: int):
    return SimpleNamespace(
        additional_config={"kv_rank_partitions": partitions}
    )


def test_fit_preserves_non_ddp3_contract_and_unlocks_ddp3(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_VERIFY_ROW_SPLIT_SELECT", raising=False)
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")

    sampler = RejectionSampler()
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 8)
    fit = TPUModelRunner._verify_logit_rows_fit

    # Non-partitioned runner (existing contract: hidden_rows > logits_rows rejected).
    plain_runner = SimpleNamespace(rejection_sampler=sampler)
    md = SimpleNamespace(
        target_logits_indices=torch.zeros(320, dtype=torch.int32),
        fine_logits_indices=None,
    )
    idx = torch.zeros(320, dtype=torch.int32)
    assert not _verify_logit_rows_select_enabled(plain_runner)
    assert fit(plain_runner, torch.zeros(320, 4), idx, md)
    assert not fit(plain_runner, torch.zeros(512, 4), idx, md)

    # DDP3 runner (kv_rank_partitions=8): hidden_rows=512 > logits_rows=320 accepted!
    ddp3_runner = SimpleNamespace(
        rejection_sampler=sampler,
        vllm_config=_ddp3_vllm_config(8),
    )
    assert _verify_logit_rows_select_enabled(ddp3_runner)
    assert fit(ddp3_runner, torch.zeros(512, 4), idx, md)
    assert fit(ddp3_runner, torch.zeros(448, 4), idx, md)
    assert fit(ddp3_runner, torch.zeros(320, 4), idx, md)
    # Row-sharded hidden states (64 * 8 = 512 >= 320) accepted too.
    assert fit(ddp3_runner, torch.zeros(64, 4), idx, md, row_shards=8)
    # Guards still hold:
    # 1) Too few hidden rows
    assert not fit(ddp3_runner, torch.zeros(256, 4), idx, md)
    # 2) Coarse pad still rejected
    md_coarse = SimpleNamespace(
        target_logits_indices=torch.zeros(320, dtype=torch.int32),
        fine_logits_indices=idx,
    )
    assert not fit(ddp3_runner, torch.zeros(512, 4), idx, md_coarse)
    # 3) Mismatched target_logits_indices length
    md_bad = SimpleNamespace(
        target_logits_indices=torch.zeros(256, dtype=torch.int32),
        fine_logits_indices=None,
    )
    assert not fit(ddp3_runner, torch.zeros(512, 4), idx, md_bad)
    # 4) Explicit env override =0 disables even on DDP3
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_SELECT", "0")
    assert not fit(ddp3_runner, torch.zeros(512, 4), idx, md)
    # 5) Explicit env override =1 enables even on plain runner
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_SELECT", "1")
    assert fit(plain_runner, torch.zeros(512, 4), idx, md)


@pytest.mark.parametrize("split_bonus", [False, True])
def test_select_plus_identity_bit_exact_with_direct_compute_verify(split_bonus):
    """Selecting `hidden_states[logits_indices]` first and passing identity
    indices `[0..M-1]` into `compute_verify_logit_rows` produces bit-for-bit
    identical bonus and target logits on every TP rank."""
    torch.manual_seed(42)
    tp = 8
    hidden_rows = 512
    logits_rows = 320  # 40 reqs x 8 tokens, unequal-partition DDP3 step
    num_reqs = 40
    hidden_dim = 16
    shard_vocab = 24
    vocab = tp * shard_vocab - 5  # unaligned vocab to exercise [:vocab] trim

    hidden_states = torch.randn(hidden_rows, hidden_dim, dtype=torch.bfloat16)
    logits_indices = torch.randint(0, hidden_rows, (logits_rows,), dtype=torch.int32)
    bonus_indices = torch.randint(0, logits_rows, (num_reqs,), dtype=torch.int32)
    target_indices = torch.randint(0, logits_rows, (logits_rows,), dtype=torch.int32)
    weights = [
        torch.randn(shard_vocab, hidden_dim, dtype=torch.bfloat16) for _ in range(tp)
    ]

    def run_direct(rank: int):
        if split_bonus:
            per_t, per_b = logits_rows // tp, num_reqs // tp
            idx = torch.cat(
                [
                    target_indices.reshape(tp, per_t),
                    bonus_indices.reshape(tp, per_b),
                ],
                dim=1,
            ).reshape(-1)
            ordered_idx = torch.index_select(logits_indices, 0, idx)
            ordered = torch.index_select(hidden_states, 0, ordered_idx)
            shards = [ordered @ w.T for w in weights]
            # Simulate all_to_all: rank receives block `rank` from every rank s
            recv = torch.stack(
                [
                    s.reshape(tp, per_t + per_b, shard_vocab)[rank]
                    for s in shards
                ],
                dim=0,
            )
            rows = recv.permute(1, 0, 2).reshape(per_t + per_b, tp * shard_vocab)
            return rows[per_t:, :vocab], rows[:per_t, :vocab]
        selected = torch.index_select(hidden_states, 0, logits_indices)
        shards = [selected @ w.T for w in weights]
        return _verify_logit_rows_from_shards(
            shards[rank],
            bonus_indices,
            target_indices,
            vocab,
            tp,
            lambda x: torch.cat([torch.index_select(s, 0, bonus_indices) for s in shards], dim=-1),
            lambda x: torch.stack(
                [
                    torch.index_select(s, 0, target_indices).reshape(
                        tp, logits_rows // tp, shard_vocab
                    )[rank]
                    for s in shards
                ],
                dim=0,
            ),
            split_bonus=False,
        )

    # Two-step: select_verify_hidden_rows + cached identity indices
    runner = SimpleNamespace(device="cpu")
    selected_hidden = torch.index_select(hidden_states, 0, logits_indices)
    ident = TPUModelRunner._verify_identity_indices(runner, logits_rows)
    assert ident is TPUModelRunner._verify_identity_indices(runner, logits_rows)

    def run_selected(rank: int):
        if split_bonus:
            per_t, per_b = logits_rows // tp, num_reqs // tp
            idx = torch.cat(
                [
                    target_indices.reshape(tp, per_t),
                    bonus_indices.reshape(tp, per_b),
                ],
                dim=1,
            ).reshape(-1)
            ordered_idx = torch.index_select(ident, 0, idx)
            ordered = torch.index_select(selected_hidden, 0, ordered_idx)
            shards = [ordered @ w.T for w in weights]
            recv = torch.stack(
                [
                    s.reshape(tp, per_t + per_b, shard_vocab)[rank]
                    for s in shards
                ],
                dim=0,
            )
            rows = recv.permute(1, 0, 2).reshape(per_t + per_b, tp * shard_vocab)
            return rows[per_t:, :vocab], rows[:per_t, :vocab]
        selected = torch.index_select(selected_hidden, 0, ident)
        shards = [selected @ w.T for w in weights]
        return _verify_logit_rows_from_shards(
            shards[rank],
            bonus_indices,
            target_indices,
            vocab,
            tp,
            lambda x: torch.cat([torch.index_select(s, 0, bonus_indices) for s in shards], dim=-1),
            lambda x: torch.stack(
                [
                    torch.index_select(s, 0, target_indices).reshape(
                        tp, logits_rows // tp, shard_vocab
                    )[rank]
                    for s in shards
                ],
                dim=0,
            ),
            split_bonus=False,
        )

    for rank in range(tp):
        ref_b, ref_t = run_direct(rank)
        got_b, got_t = run_selected(rank)
        assert torch.equal(got_b, ref_b)
        assert torch.equal(got_t, ref_t)


def test_precompile_select_verify_hidden_rows(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_VERIFY_ROW_SPLIT_SELECT", raising=False)
    monkeypatch.setenv("TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS", "32")
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda t, wait=True: None)
    monkeypatch.setattr(tpu_runner, "_rotate_precompile_sweep", lambda items, name: items)

    sampler = RejectionSampler()
    sampler.verify_row_split = (torch.tensor([0], dtype=torch.int32), 8)

    warmed = []

    def fake_select(hidden, idx, row_shards=1):
        warmed.append((hidden.shape[0], idx.shape[0], row_shards))
        return torch.zeros(idx.shape[0], hidden.shape[1], dtype=hidden.dtype)

    from contextlib import nullcontext

    runner = SimpleNamespace(
        rejection_sampler=sampler,
        _verify_logit_rows_on=True,
        vllm_config=_ddp3_vllm_config(8),
        num_tokens_paddings=[32, 64, 128, 256],
        device="cpu",
        _dummy_final_hidden=lambda nt: (torch.zeros(nt, 8, dtype=torch.bfloat16), 1),
        _precompile_timed=lambda name: nullcontext(),
        select_verify_hidden_rows=fake_select,
        _verify_identity_indices=lambda rows: TPUModelRunner._verify_identity_indices(
            runner, rows
        ),
    )
    head_pairs = [(16, 2), (32, 4), (64, 8), (128, 16)]
    TPUModelRunner._precompile_select_verify_hidden_rows(runner, head_pairs)
    # 16 < MIN_ROWS=32 skipped; pairs with hidden_rows > logits_len warmed:
    assert set(warmed) == {
        (64, 32, 1),
        (128, 32, 1),
        (128, 64, 1),
        (256, 32, 1),
        (256, 64, 1),
        (256, 128, 1),
    }


def test_new_dw1024v31_profiles():
    p = profiles.PROFILES["agentx-disagg-prefill-r24b-fp8idx-dw1024-rw8"]
    assert p["indexer_fp8_scores"] == ("2",)
    assert p["pp_draft_kv_window"] == ("1024",)
    assert p["pp_stage3_register_workers"] == ("8",)

    d = profiles.PROFILES["agentx-disagg-decode-ddp3-opt-r23c-fast"]
    assert d["fp8_draft_linears"] == ("on",)
    assert d["msa_local_heads_glue"] == ("on",)
    assert d["nvfp4_dense_max_rows"] == ("48",)
    assert d["spec_verify_logit_rows"] == ("on",)
    assert d["spec_verify_bonus_rows"] == ("on",)
