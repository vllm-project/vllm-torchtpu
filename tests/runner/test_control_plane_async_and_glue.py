# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for qwen38_control_plane_async_and_glue."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _make_block_table(arr: np.ndarray, *, numpy_only: bool = True):
    cpu_tensor = torch.from_numpy(arr)
    if numpy_only:

        def _fail_cpu_tensor():
            raise AssertionError(
                "get_cpu_tensor() should not be called when get_numpy_array() exists"
            )

        return SimpleNamespace(
            get_numpy_array=lambda a=arr: a,
            get_cpu_tensor=_fail_cpu_tensor,
        )
    return SimpleNamespace(get_cpu_tensor=lambda t=cpu_tensor: t)


def test_collect_mamba_state_seed_copies_uses_numpy_and_matches_tensor_fallback():
    """_collect_mamba_state_seed_copies reads block_table via get_numpy_array()
    and produces identical copy plans to the get_cpu_tensor() fallback."""
    bt0 = np.array([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], dtype=np.int32)
    bt1 = np.array([[30, 31, 32, 33, 34], [40, 41, 42, 43, 44]], dtype=np.int32)
    raw0 = torch.zeros((1,), dtype=torch.int32)
    raw1 = torch.zeros((1,), dtype=torch.int32)

    def _run(numpy_only: bool):
        runner = object.__new__(TPUModelRunner)
        runner.device = torch.device("cpu")
        runner.requests = {"r0": object(), "r1": object()}
        runner._registered_h2d_sources = set()
        runner._unfenced_h2d_sources = []
        runner._mamba_state_block_size = 128
        runner._mamba_ckpt_window = 3
        runner._pool_block_split = 1
        runner._mamba_copy_plan = [(1, [raw0]), (2, [raw1])]
        runner._mamba_state_pos = {"r0": 0, "r1": 1}
        runner._mamba_offset_seeded = {"r0"}
        runner.mamba_slot_read_offsets = torch.zeros((64,), dtype=torch.int32)
        runner._pending_mamba_state_copies = []
        runner._pre_async_results = None
        runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        runner.speculative_config = None
        runner.input_batch = SimpleNamespace(
            num_computed_tokens_cpu=np.array([128, 256], dtype=np.int32),
            req_ids=["r0", "r1"],
            block_table={
                1: _make_block_table(bt0, numpy_only=numpy_only),
                2: _make_block_table(bt1, numpy_only=numpy_only),
            },
        )
        runner._mamba_column_stride = lambda: 128
        captured_rows = []
        runner._spec_seed_copies = lambda rows, window: (
            captured_rows.append((rows, window))
            or (
                torch.zeros((8,), dtype=torch.int32),
                torch.zeros((8,), dtype=torch.int32),
            )
        )
        with patch("vllm_torchtpu.runner.tpu_runner._rollback_offsets_seed"):
            scheduler_output = SimpleNamespace(num_scheduled_tokens={"r0": 4, "r1": 4})
            runner._collect_mamba_state_seed_copies(scheduler_output, 0, 2)
        return captured_rows

    np_rows = _run(numpy_only=True)
    fb_rows = _run(numpy_only=False)
    assert np_rows == fb_rows
    assert len(np_rows) == 2
    assert np_rows[0][0] == [
        [10, 0, 1, 11, 10, 11, 12],
        [21, 1, 1, 22, 21, 22, 23],
    ]
    assert np_rows[1][0] == [
        [30, 0, 1, 31, 30, 31, 32],
        [41, 1, 1, 42, 41, 42, 43],
    ]


def test_plan_spec_boundary_copies_uses_numpy_and_matches_tensor_fallback():
    """_plan_spec_boundary_copies packs host_entries via NumPy and matches fallback."""
    bt0 = np.array([[10, 11, 12, 13, 14]], dtype=np.int32)
    bt1 = np.array([[20, 21, 22, 23, 24]], dtype=np.int32)

    def _run(numpy_only: bool):
        runner = object.__new__(TPUModelRunner)
        runner.device = torch.device("cpu")
        runner._registered_h2d_sources = set()
        runner._unfenced_h2d_sources = []
        runner.max_num_reqs = 4
        runner._mamba_ckpt_window = 2
        runner._mamba_copy_plan = [(1, []), (2, [])]
        runner.mamba_slot_read_offsets = torch.zeros((32,), dtype=torch.int32)
        runner.cache_config = SimpleNamespace(enable_prefix_caching=True)
        runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
        runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        runner.speculative_config = None
        runner.input_batch = SimpleNamespace(
            num_computed_tokens_cpu=np.array([126], dtype=np.int32),
            req_ids=["r0"],
            block_table={
                1: _make_block_table(bt0, numpy_only=numpy_only),
                2: _make_block_table(bt1, numpy_only=numpy_only),
            },
        )
        runner._copies_spec_boundary_states = lambda: True
        runner._mamba_column_stride = lambda: 128
        scheduler_output = SimpleNamespace(
            scheduled_spec_decode_tokens={"r0": [1, 2, 3]},
            num_scheduled_tokens={"r0": 4},
        )
        seq_lens = torch.tensor([130], dtype=torch.int32)
        return runner._plan_spec_boundary_copies(scheduler_output, 0, 1, seq_lens)

    np_plan = _run(numpy_only=True)
    fb_plan = _run(numpy_only=False)
    assert np_plan is not None and fb_plan is not None
    assert torch.equal(np_plan.host_entries, fb_plan.host_entries)
    assert np_plan.host_entries[0].tolist() == [0, 128, 4, 10, 11, 12, 20, 21, 22]


def test_dp_coordinated_step_avoids_per_element_item_calls():
    """_dp_coordinated_step uses t.tolist() and preserves exact return values."""
    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True
    runner.num_tokens_paddings = [4, 8, 16, 32]
    fake_group = SimpleNamespace(cpu_group="cpu")

    with (
        patch("vllm.distributed.parallel_state.get_dp_group", return_value=fake_group),
        patch("torch.distributed.all_reduce", return_value=None),
    ):
        bucket, num_chunks = runner._dp_coordinated_step(
            local_num_tokens=11,
            local_num_chunks=2,
            local_num_reqs=3,
            has_encoder_inputs=True,
        )

    assert bucket == 16
    assert num_chunks == 2
    assert runner._dp_step_max_reqs == 3
    assert runner._dp_step_has_encoder_inputs is True


def test_qwen4_exp_forward_impl_hoists_int64_casts():
    """_forward_impl casts positions and input_ids to int64 once outside the layer loop."""
    from vllm_torchtpu.models.vllm.qwen4_exp.model import Qwen4ExpBackbone

    backbone = object.__new__(Qwen4ExpBackbone)
    backbone.host_ple_index = None
    backbone.sp_pad_rows = 0
    backbone.hc_count = 1
    backbone.emit_mtp_hidden = False
    backbone.embed_tokens = lambda ids: torch.zeros(
        (ids.shape[0], 4), dtype=torch.bfloat16
    )
    backbone.hyper_connection_mixer = SimpleNamespace(mix=lambda h: (h, None))

    seen = []

    def _fake_layer(hidden, positions, input_ids, *args, **kwargs):
        seen.append((positions.dtype, input_ids.dtype, positions, input_ids))
        return hidden

    backbone.layers = [_fake_layer, _fake_layer, _fake_layer]

    input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    zeros = torch.zeros((4,), dtype=torch.int32)
    out = backbone._forward_impl(
        input_ids,
        positions,
        inputs_embeds=None,
        sequence_parallel=False,
        query_start_loc=zeros,
        ngram_context=zeros,
        state_slots=zeros,
        context_lens=zeros,
        valid_tokens=torch.ones((4,), dtype=torch.bool),
        main_block_table=zeros,
        compressed_block_table=zeros,
    )
    assert out.shape == (4, 4)
    assert len(seen) == 3
    # Every layer receives the exact same hoisted int64 tensor objects.
    assert all(
        d_pos == torch.int64 and d_id == torch.int64 for d_pos, d_id, _, _ in seen
    )
    assert seen[0][2] is seen[1][2] is seen[2][2]
    assert seen[0][3] is seen[1][3] is seen[2][3]
