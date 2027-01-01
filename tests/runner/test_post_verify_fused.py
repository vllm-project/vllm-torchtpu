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
"""CPU unit tests for opt-in ``TPU_FUSED_POST_VERIFY``."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner import spec_boundary_state as sbs
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode import eagle3


def _fake_apply_pool_copies(pools, src, dst):
    for pool in pools:
        pool[dst.long()] = pool[src.long()].clone()


def test_cached_num_reqs_scalar_reuses_device_tensor():
    runner = SimpleNamespace(device="cpu", _cached_num_reqs_scalars={})
    a = sbs.cached_num_reqs_scalar(runner, 5, torch.int32)
    b = sbs.cached_num_reqs_scalar(runner, 5, torch.int32)
    c = sbs.cached_num_reqs_scalar(runner, 5, torch.int64)
    assert a is b
    assert a.dtype == torch.int32 and c.dtype == torch.int64
    assert int(a.item()) == 5 and int(c.item()) == 5


@pytest.mark.parametrize("with_boundary", [False, True])
def test_update_offsets_and_copy_states_matches_unfused(
    with_boundary: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(sbs, "_apply_pool_copies", _fake_apply_pool_copies)
    num_blocks = 24
    num_reqs = 3
    block_size = 4
    window = 3
    split = 1
    next_tokens = torch.tensor(
        [
            [10, 11, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            [20, 21, 22, INVALID_TOKEN_ID],
            [30, INVALID_TOKEN_ID, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            # Non-invalid tokens past num_reqs so dropping the valid mask fails.
            [40, 41, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
        ],
        dtype=torch.int32,
    )
    g0 = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
    g1 = torch.tensor([11, 12, 13, 0], dtype=torch.int32)

    pool0_ref = torch.arange(num_blocks * 2, dtype=torch.float32).view(num_blocks, 2)
    pool1_ref = pool0_ref.clone() + 100.0
    pool0_got = pool0_ref.clone()
    pool1_got = pool1_ref.clone()
    ro_ref = torch.zeros(num_blocks, dtype=torch.int32)
    ro_got = torch.zeros(num_blocks, dtype=torch.int32)

    plan = None
    if with_boundary:
        # entries: (row, boundary, num_scheduled, g0 blocks..., g1 blocks...)
        entries = torch.tensor(
            [
                [0, 4, 2, 1, 2, 3, 4, 11, 12, 13, 14],
                [1, 8, 3, 5, 6, 7, 8, 15, 16, 17, 18],
            ],
            dtype=torch.int32,
        )
        seq_lens = torch.tensor([5, 9, 3, 0], dtype=torch.int32)
        plan = sbs.SpecBoundaryPlan(
            entries=entries, seq_lens=seq_lens, block_size=block_size
        )

    from vllm_torchtpu.runner import tpu_runner as tr

    runner_got = SimpleNamespace(
        device="cpu",
        mamba_slot_read_offsets=ro_got,
        bm_pool_layout=None,
        _cached_num_reqs_scalars={},
        _mamba_copy_plan=[(1, [pool0_got]), (2, [pool1_got])],
        _mamba_ckpt_window=window,
        _pool_block_split=split,
        _bucket_len=tr.TPUModelRunner._bucket_len,
    )
    ok = sbs.update_offsets_and_copy_states(
        runner_got, [g0, g1], next_tokens, num_reqs, plan
    )
    assert ok is True

    # Unfused reference: production _update_mamba_slot_read_offsets.
    offsets_ref = tr.TPUModelRunner._update_mamba_slot_read_offsets(
        SimpleNamespace(mamba_slot_read_offsets=ro_ref),
        [g0, g1],
        next_tokens,
        num_reqs,
    )
    assert offsets_ref is not None
    if plan is not None:
        blen = tr.TPUModelRunner._bucket_len(int(plan.entries.shape[0]) * split)
        pairs = sbs._spec_boundary_pairs_impl(
            plan.entries,
            plan.seq_lens,
            offsets_ref,
            block_size,
            window + 1,
            split,
            (0, 1),
            (blen, blen),
        )
        for pools, (src, dst) in zip(([pool0_ref], [pool1_ref]), pairs):
            _fake_apply_pool_copies(pools, src, dst)

    assert torch.equal(ro_got, ro_ref)
    assert torch.equal(pool0_got, pool0_ref)
    assert torch.equal(pool1_got, pool1_ref)


def test_update_offsets_and_copy_states_falls_back_on_overlapping_pools():
    shared = torch.zeros((8, 2), dtype=torch.float32)
    other = torch.zeros((8, 2), dtype=torch.float32)
    plan = sbs.SpecBoundaryPlan(
        entries=torch.zeros((1, 11), dtype=torch.int32),
        seq_lens=torch.zeros((4,), dtype=torch.int32),
        block_size=4,
    )
    runner = SimpleNamespace(
        device="cpu",
        mamba_slot_read_offsets=torch.zeros(8, dtype=torch.int32),
        bm_pool_layout=None,
        _cached_num_reqs_scalars={},
        _mamba_copy_plan=[(1, [shared]), (2, [shared, other])],
        _mamba_ckpt_window=3,
        _pool_block_split=1,
    )
    ok = sbs.update_offsets_and_copy_states(
        runner,
        [torch.zeros(4, dtype=torch.int32)],
        torch.zeros((4, 3), dtype=torch.int32),
        2,
        plan,
    )
    assert ok is False


def test_eagle3_async_seed_and_input_ids_matches_unfused_and_skips_h2d(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", True)
    next_tokens = torch.tensor(
        [
            [10, 11, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            [20, 21, 22, INVALID_TOKEN_ID],
            [INVALID_TOKEN_ID] * 4,
            [INVALID_TOKEN_ID] * 4,
        ],
        dtype=torch.int32,
    )
    num_draft = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 3, 6, 6, 6], dtype=torch.int32)
    input_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
    overrides = torch.full((4,), INVALID_TOKEN_ID, dtype=torch.int32)
    num_reqs = torch.tensor(2, dtype=torch.int64)
    gather_rows = 4

    lti_ref, nti_ref, nr_ref, gidx_ref = eagle3._async_seed_rows_impl(
        next_tokens, num_draft, qsl, overrides, num_reqs, gather_rows
    )
    dids_ref = eagle3._seed_input_ids_impl(input_ids, lti_ref, nti_ref)

    dids_got, gidx_got, nr_got = eagle3._async_seed_and_input_ids_impl(
        next_tokens, num_draft, qsl, overrides, num_reqs, input_ids, gather_rows
    )
    assert torch.equal(dids_got, dids_ref)
    assert torch.equal(gidx_got, gidx_ref)
    assert torch.equal(nr_got, nr_ref)

    # _seed_overrides caches all-INVALID overrides with zero H2D uploads.
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer._cached_invalid_overrides = {}
    proposer.runner = SimpleNamespace(device="cpu", requests={})
    with patch.object(eagle3, "stage_h2d_upload") as mock_upload:
        ov1 = proposer._seed_overrides(
            SimpleNamespace(num_scheduled_tokens={}),
            ["r0", "r1"],
            0,
            np.array([0, 1, 1, 1]),
            set(),
        )
        ov2 = proposer._seed_overrides(
            SimpleNamespace(num_scheduled_tokens={}),
            ["r0", "r1"],
            0,
            np.array([0, 1, 1, 1]),
            set(),
        )
        assert mock_upload.call_count == 0
        assert ov1 is ov2
        assert ov1.dtype == torch.int32 and torch.all(ov1 == INVALID_TOKEN_ID)


def test_precompile_async_seed_and_input_ids_covers_verify_shapes(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *_a: None)
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    proposer._dp_lockstep_sharded = lambda: False
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        pcp_manager=None,
        _cached_num_reqs_scalars={},
        num_tokens_paddings=[16, 64, 128, 256, 512, 2048, 4096, 8192],
        num_reqs_paddings=[16, 32, 64, 128],
        max_num_reqs=128,
        num_reqs_max_model_len=128,
        num_reqs_most_model_len=128,
        _precompile_timed=lambda _name: contextlib.nullcontext(),
    )
    seen: list[tuple[int, int, int, int]] = []

    def _record(next_tokens, num_draft, qsl, overrides, num_reqs, input_ids, p):
        assert next_tokens.dtype == torch.int32 and next_tokens.shape[1] == 4
        assert num_draft.dtype == torch.int32 and num_draft.shape == (
            next_tokens.shape[0],
        )
        assert qsl.dtype == torch.int32
        assert overrides.dtype == torch.int32 and torch.all(
            overrides == INVALID_TOKEN_ID
        )
        assert num_reqs.dtype == torch.int64 and num_reqs.ndim == 0
        assert input_ids.dtype == torch.int32
        seen.append((input_ids.shape[0], num_draft.shape[0], qsl.shape[0], p))
        return input_ids, qsl, num_draft

    monkeypatch.setattr(eagle3, "_async_seed_and_input_ids", _record)

    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", False)
    proposer._precompile_async_seed_and_input_ids()
    assert seen == []

    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", True)
    proposer._precompile_async_seed_and_input_ids()
    assert (4096, 64, 129, 64) in seen
    assert (4096, 128, 129, 128) in seen
    assert (512, 128, 129, 128) in seen


def test_precompile_compute_top_tokens_covers_spec_verify_len(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm_torchtpu.runner import tpu_runner as tr

    monkeypatch.setattr(tr, "synchronize_tensors", lambda *_a: None)
    seen: list[tuple[int, int]] = []

    def _make_runner(with_spec: bool):
        runner = tr.TPUModelRunner.__new__(tr.TPUModelRunner)
        runner._greedy_head_owner = object()
        runner.model_config = SimpleNamespace(get_hidden_size=lambda: 8)
        runner.num_tokens_paddings = [16, 64, 128, 256, 512, 4096]
        runner.num_reqs_paddings = [16, 32, 64, 128]
        runner.max_num_reqs = 128
        runner._hidden_states_dtype = torch.bfloat16
        runner.device = torch.device("cpu")
        runner.pcp_manager = None
        runner.speculative_config = (
            SimpleNamespace(num_speculative_tokens=3) if with_spec else None
        )
        runner._precompile_timed = lambda _name: contextlib.nullcontext()
        runner.compute_selected_top_tokens = lambda h, idx: (
            seen.append((h.shape[0], idx.shape[0])),
            idx,
        )[1]
        return runner

    _make_runner(with_spec=True)._precompile_compute_top_tokens()
    assert (4096, 512) in seen
    assert (512, 512) in seen

    seen.clear()
    _make_runner(with_spec=False)._precompile_compute_top_tokens()
    assert (4096, 128) in seen
    assert (4096, 512) not in seen


def test_precompile_spec_boundary_copies_warms_fused(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm_torchtpu.runner import tpu_runner as tr

    monkeypatch.setattr(tr, "synchronize_tensors", lambda *_a: None)
    monkeypatch.setattr(sbs, "enabled", lambda _r: True)
    monkeypatch.setattr(sbs, "entries_shape", lambda _r, n: (16, 9))
    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", True)

    fused_calls: list[tuple[int, int, tuple[int, ...] | None, int]] = []
    copy_calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        sbs,
        "update_offsets_and_copy_states",
        lambda _r, mi, nt, nr, plan: (
            fused_calls.append(
                (
                    len(mi),
                    mi[0].shape[0],
                    None if plan is None else tuple(plan.entries.shape),
                    nt.shape[0],
                )
            ),
            nt.shape[0] != 999,
        )[1],
    )
    monkeypatch.setattr(
        sbs,
        "copy_states",
        lambda _r, plan, _ro: copy_calls.append(tuple(plan.entries.shape)),
    )

    runner = tr.TPUModelRunner.__new__(tr.TPUModelRunner)
    runner.max_num_reqs = 128
    runner.num_reqs_max_model_len = 128
    runner.num_reqs_most_model_len = 64
    runner.num_reqs_paddings = [16, 32, 64, 128]
    runner._mamba_column_stride = lambda: 64
    runner.mamba_slot_read_offsets = torch.zeros(1)
    runner.kv_cache_config = None
    runner._unified_kv_layout = False
    runner._mamba_copy_plan = [(0, [torch.zeros(1)]), (1, [torch.zeros(1)])]
    runner.bm_pool_layout = None
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.device = torch.device("cpu")
    runner._precompile_timed = lambda _name: contextlib.nullcontext()

    runner._precompile_spec_boundary_copies()
    for rows in (64, 128):
        for width in (16, 32, 64, 128):
            assert (2, rows, None, width) in fused_calls
    assert (2, 128, (16, 9), 64) in fused_calls
    assert (2, 128, (16, 9), 128) in fused_calls
    assert (2, 64, (16, 9), 128) in fused_calls
    assert copy_calls == []

    # plan=None warmup still runs when boundary copies are disabled (e.g. APC off).
    fused_calls.clear()
    monkeypatch.setattr(sbs, "enabled", lambda _r: False)
    runner._precompile_spec_boundary_copies()
    for rows in (64, 128):
        for width in (16, 32, 64, 128):
            assert (2, rows, None, width) in fused_calls
    assert all(shape is None for _, _, shape, _ in fused_calls)
    assert copy_calls == []

    # Unified layout with empty _mamba_copy_plan counts only mamba KV groups.
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )

    attn_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(
        shapes=((4, 16), (4, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    runner._mamba_copy_plan = []
    runner._unified_kv_layout = True
    runner.kv_cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["attn0"], kv_cache_spec=attn_spec),
            KVCacheGroupSpec(layer_names=["m0"], kv_cache_spec=mamba_spec),
            KVCacheGroupSpec(layer_names=["m1"], kv_cache_spec=mamba_spec),
        ],
    )
    fused_calls.clear()
    runner._precompile_spec_boundary_copies()
    assert fused_calls and all(n_groups == 2 for n_groups, _, _, _ in fused_calls)

    # Compact pool with empty _mamba_copy_plan warms with a single group.
    runner._unified_kv_layout = False
    runner.kv_cache_config = None
    fused_calls.clear()
    runner._precompile_spec_boundary_copies()
    assert fused_calls and all(n_groups == 1 for n_groups, _, _, _ in fused_calls)

    # Restore plan for fallback check: warms copy_states when fused declines.
    runner._mamba_copy_plan = [(0, [torch.zeros(1)]), (1, [torch.zeros(1)])]
    fused_calls.clear()
    monkeypatch.setattr(sbs, "enabled", lambda _r: True)
    monkeypatch.setattr(sbs, "update_offsets_and_copy_states", lambda *_a: False)
    runner._precompile_spec_boundary_copies()
    assert copy_calls == [(16, 9), (16, 9)]


def test_eagle3_prepare_draft_inputs_fused_matches_unfused_and_int32_num_draft(
    monkeypatch: pytest.MonkeyPatch,
):
    req_state = SimpleNamespace(
        num_computed_tokens=2,
        get_token_id=lambda pos: 777 + pos,
    )
    proposer = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    proposer._cached_invalid_overrides = {}
    proposer._draft_seed_input_ids = eagle3._seed_input_ids_impl
    proposer._loop_bucket = lambda n: 4
    proposer.runner = SimpleNamespace(
        device="cpu",
        _cached_num_reqs_scalars={},
        requests={"r0": req_state, "r1": req_state},
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
    )
    chunk = SimpleNamespace(
        num_reqs=2,
        start_index=0,
        query_start_loc_np=np.array([0, 3, 6], dtype=np.int32),
        draft_lengths=None,
        pcp_draft_layout=None,
        attn_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 3, 6, 6, 6], dtype=torch.int32)
        ),
        input_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32),
        position_ids=torch.tensor([0, 1, 2, 0, 1, 2, 0, 0], dtype=torch.int32),
    )
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"r0": [11, 12], "r1": [21, 22]},
        num_scheduled_tokens={"r0": 3, "r1": 3},
    )
    next_tokens = torch.tensor(
        [
            [10, 11, INVALID_TOKEN_ID, INVALID_TOKEN_ID],
            [20, 21, 22, INVALID_TOKEN_ID],
            [INVALID_TOKEN_ID] * 4,
            [INVALID_TOKEN_ID] * 4,
        ],
        dtype=torch.int32,
    )

    seen_dtypes: list[torch.dtype] = []
    real_async_seed_rows = eagle3._async_seed_rows

    def _spy_async_seed_rows(nt, num_draft, *args, **kwargs):
        seen_dtypes.append(num_draft.dtype)
        return real_async_seed_rows(nt, num_draft, *args, **kwargs)

    monkeypatch.setattr(eagle3, "stage_h2d_upload", lambda _r, t: t)
    monkeypatch.setattr(eagle3, "_async_seed_rows", _spy_async_seed_rows)

    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", False)
    unfused = proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[1],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    assert seen_dtypes == [torch.int32]

    monkeypatch.setattr(envs, "TPU_FUSED_POST_VERIFY", True)
    fused = proposer._prepare_draft_inputs(
        chunk,
        sampled_token_ids=None,
        discard_sampled_tokens_req_indices=[1],
        num_rejected_tokens_np=None,
        scheduler_output=scheduler_output,
        next_tokens_device=next_tokens,
    )
    for got, ref in zip(fused, unfused):
        assert torch.equal(got, ref)
    # Request 1 is discarded so its seed comes from get_token_id(2 + 3) = 782.
    assert 782 in fused[0].tolist()
