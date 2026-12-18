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


def test_c32_sp_microbatch_fold_align_and_drop_unused_attn_out_full(monkeypatch):
    """Under c32 flags (SP_MICROBATCH_OVERLAP=1 + MAMBA_TAIL_FOLD=1 +
    TPU_GDN_CHUNK_PAIR=1, FOLD_ALIGN unset), Qwen4Exp defaults
    VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN=1, admits TP=8 SP microbatching, and
    drops unused replicated attn_out_full weights."""
    import os

    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm.qwen4_exp import config as qcfg
    from vllm_torchtpu.models.vllm.qwen4_exp import sequence_parallel as sp
    from vllm_torchtpu.models.vllm.qwen4_exp.model import (
        Qwen4ExpForCausalLM,
        _attn_out_full_name,
    )

    sp.reset_microbatch()
    patched_keys = (
        "QWEN4_EXP_PREFILL_SP",
        "VLLM_TPU_SP_MICROBATCH_OVERLAP",
        "VLLM_TPU_SP_MICROBATCH_OVERLAP_FORCE_OFF",
        "VLLM_TPU_MAMBA_TAIL_FOLD",
        "VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN",
        "TPU_GDN_CHUNK_PAIR",
    )
    for k in patched_keys:
        envs.__dict__.pop(k, None)
    try:
        with patch.dict(os.environ, clear=False):
            os.environ["LIBTPU_INIT_ARGS"] = (
                "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true"
            )
            os.environ["QWEN4_EXP_PREFILL_SP"] = "1"
            os.environ["VLLM_TPU_SP_MICROBATCH_OVERLAP"] = "1"
            os.environ["VLLM_TPU_MAMBA_TAIL_FOLD"] = "1"
            os.environ["TPU_GDN_CHUNK_PAIR"] = "1"
            os.environ.pop("VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN", None)
            monkeypatch.setattr(
                qcfg.Qwen4ExpForCausalLMConfig,
                "verify_and_update_config",
                staticmethod(lambda cfg: None),
            )
            monkeypatch.setattr(qcfg, "validate_config", lambda cfg: None)
            monkeypatch.setattr(qcfg, "use_unified_pool", lambda: False)
            monkeypatch.setattr(qcfg, "native_cache_capacity", lambda cfg: 32)

            vllm_cfg = SimpleNamespace(
                scheduler_config=SimpleNamespace(
                    max_num_seqs=32, async_scheduling=True
                ),
                speculative_config=SimpleNamespace(num_speculative_tokens=3),
                additional_config={},
                cache_config=SimpleNamespace(
                    kv_cache_layout="HND", num_gpu_blocks_override=32
                ),
            )
            qcfg.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)
            assert envs.VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN is True

            mb_rows = Qwen4ExpForCausalLM._sp_microbatch_rows(
                vllm_cfg, tp_size=8, rows=sp.ROW_ALIGNMENT
            )
            assert sp.microbatch_enabled() is True
            assert sp.fold_align_grid() == 256
            assert mb_rows == 16
            assert sp.sequence_parallel_eligible(1024, tp_size=8, rows=mb_rows)

            layers = [
                SimpleNamespace(attn_out_full=object()),
                SimpleNamespace(attn_out_full=object()),
            ]
            stub_model = object.__new__(Qwen4ExpForCausalLM)
            object.__setattr__(stub_model, "model", SimpleNamespace(layers=layers))
            assert stub_model._drop_unused_sp_exit_replicas() == 2
            assert all(lay.attn_out_full is None for lay in layers)
            assert _attn_out_full_name(layers[0], "self_attn", "o_proj.weight") is None

            # Explicit VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN=0 override is respected.
            sp.reset_microbatch()
            envs.__dict__.pop("VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN", None)
            os.environ["VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN"] = "0"
            qcfg.TPUQwen4ExpConfig.verify_and_update_config(vllm_cfg)
            assert envs.VLLM_TPU_SP_MICROBATCH_FOLD_ALIGN is False
            assert sp.microbatch_enabled() is False
    finally:
        for k in patched_keys:
            envs.__dict__.pop(k, None)
        sp.reset_microbatch()


def test_chunk_rows_is_rank_agnostic_for_peer_replay(monkeypatch):
    """chunk_rows slices via pre-initialized _TP_RANK_BUFFER so FX graphs are
    identical across TP ranks and guard against lazy init during Dynamo trace."""
    import pytest
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_torchtpu.models.vllm.qwen4_exp import sequence_parallel as sp

    sp.reset_tp_rank_buffer()
    try:
        monkeypatch.setattr(sp, "tp_world_size", lambda: 4)
        x = torch.arange(32, dtype=torch.float32).reshape(16, 2)

        monkeypatch.setattr(sp, "tp_rank", lambda: 1)
        with patch("torch.compiler.is_compiling", return_value=True):
            with pytest.raises(RuntimeError, match="init_tp_rank_buffer"):
                sp.chunk_rows(x)

        sp.init_tp_rank_buffer(x.device)
        gm_r1 = make_fx(sp.chunk_rows)(x)
        out_r1 = gm_r1(x)
        assert torch.equal(out_r1, x[4:8])

        monkeypatch.setattr(sp, "tp_rank", lambda: 3)
        sp.init_tp_rank_buffer(x.device)
        gm_r3 = make_fx(sp.chunk_rows)(x)
        out_r3 = gm_r3(x)
        assert torch.equal(out_r3, x[12:16])

        ops_r1 = [(n.op, str(n.target)) for n in gm_r1.graph.nodes]
        ops_r3 = [(n.op, str(n.target)) for n in gm_r3.graph.nodes]
        assert ops_r1 == ops_r3
    finally:
        sp.reset_tp_rank_buffer()


def test_qwen38_driver_routes_b96_b128_to_segment_and_prunes_sizes(monkeypatch):
    """Default wholeabove='seg' routes b4..b64 to whole_program and b96/b128
    to segment program while pruning segment compile_sizes to [96, 128]."""
    import contextlib

    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel_runtime import qwen38_driver as qdrv

    monkeypatch.setattr(envs, "VLLM_TPU_MK_ALLOW_FALLBACK", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_TRYFWD_LEAN", True, raising=False)

    calls = []
    drv = object.__new__(qdrv.Qwen38SegmentDriver)
    drv.__dict__.update(
        buckets=qdrv.DEFAULT_BUCKETS,
        whole=True,
        whole_max_rows=64,
        whole_above="seg",
        whole_cap=262144,
        whole_dry=False,
        whole_program=lambda **kw: (calls.append(("whole", kw["input_ids"].shape[0])) or torch.zeros((kw["input_ids"].shape[0], 2))),
        program=lambda **kw: (calls.append(("seg", kw["input_ids"].shape[0])) or torch.zeros((kw["input_ids"].shape[0], 2))),
        check_left=0,
        wholecheck_left=0,
        segx_left=0,
        h0check_left=0,
        seq=0,
        mk_calls=10,
        whole_calls=0,
        warm=False,
        sync=False,
        stats={},
        _whole_checked=True,
        calls_total=0,
    )
    drv._whole_contexts = lambda r: contextlib.nullcontext()
    drv._serve_contexts = lambda r: contextlib.nullcontext()

    paddings = [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 8192]
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=32),
            model_config=SimpleNamespace(max_model_len=262144),
            compilation_config=SimpleNamespace(compile_sizes=list(paddings)),
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(num_reqs=16),
        mamba_slot_read_offsets=torch.zeros(4),
        _cached_comb_key=(16, 16, 16),
        query_start_loc_np=np.arange(0, 132, 4, dtype=np.int32),
        input_batch=SimpleNamespace(
            num_computed_tokens_cpu=np.full(64, 16384, dtype=np.int32)
        ),
        warmup_done=True,
    )

    seg_cfg = drv._segment_config(runner)
    assert seg_cfg.compilation_config.compile_sizes == [96, 128]

    for n_req, rows, expected_tag in ((16, 64, "whole"), (24, 96, "seg"), (32, 128, "seg")):
        runner._attn_metadata_builder_ctx.num_reqs = n_req
        runner._cached_comb_key = (n_req, n_req, n_req)
        ids = torch.zeros(rows, dtype=torch.int32)
        hit, _ = drv.try_forward(runner, ids, ids, None, None, model_kwargs={})
        assert hit is True
        assert calls[-1] == (expected_tag, rows)
    assert drv.stats["whole_b64"] == 1
    assert drv.stats["seg_b96"] == 1
    assert drv.stats["seg_b128"] == 1

    # Explicit wholeabove=stock falls back to stock for rows > 64.
    drv.whole_above = "stock"
    runner._attn_metadata_builder_ctx.num_reqs = 24
    runner._cached_comb_key = (24, 24, 24)
    ids96 = torch.zeros(96, dtype=torch.int32)
    hit, _ = drv.try_forward(runner, ids96, ids96, None, None, model_kwargs={})
    assert hit is False
    assert drv.stats["stock_above_whole_b96"] == 1


def test_steady_decode_fast_paths_for_read_offsets_seed_copies_and_adapter(monkeypatch):
    """Verify steady-decode host control-plane fast paths preserve exact state
    and fall through cleanly on new requests or block-edge crossings."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm.qwen4_exp.inputs import Qwen4ExpAdapter
    from vllm_torchtpu.runner.model_adapters import ModelInputSnapshot

    # 1. _reset_read_offsets_for_new_requests fast-returns without touching groups
    runner = object.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.mamba_slot_read_offsets = torch.zeros((16,), dtype=torch.int32)
    runner.requests = {"r0": object(), "r1": object()}
    runner._mamba_offset_seeded = {"r0", "r1", "stale_finished"}
    runner.input_batch = SimpleNamespace(req_ids=["r0", "r1"])
    runner._dp_lockstep_enabled = lambda: False
    runner._mamba_state_index_groups = lambda: (_ for _ in ()).throw(
        AssertionError("should not query groups when all active reqs are seeded")
    )
    runner._reset_read_offsets_for_new_requests(0, 2)
    assert runner._mamba_offset_seeded == {"r0", "r1"}

    # Adding a new unseeded request falls through and invokes _reset_read_offsets
    reset_calls = []
    runner.requests["r2"] = object()
    runner.input_batch.req_ids = ["r0", "r2"]
    runner._read_offset_scratch = {}
    runner._mamba_state_index_groups = lambda: [torch.tensor([1, 2, 0, 0], dtype=torch.int32)]
    with patch(
        "vllm_torchtpu.runner.tpu_runner._reset_read_offsets",
        side_effect=lambda *a: reset_calls.append(a[1].clone()),
    ):
        runner._reset_read_offsets_for_new_requests(0, 2)
    assert len(reset_calls) == 1
    assert reset_calls[0].tolist() == [False, True, False, False]
    assert "r2" in runner._mamba_offset_seeded

    # 2. _collect_mamba_state_seed_copies interior steady fast-return vs edge fallthrough
    runner2 = object.__new__(TPUModelRunner)
    runner2.device = torch.device("cpu")
    runner2._mamba_copy_plan = [(0, [])]
    runner2.requests = {"r0": object(), "r1": object()}
    runner2._mamba_state_block_size = 128
    runner2._mamba_state_pos = {"r0": 1, "r1": 1}
    runner2.scheduler_config = SimpleNamespace(async_scheduling=True)
    runner2.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner2._attn_metadata_builder_ctx = SimpleNamespace(steady_hit=True)
    wait_called = []
    runner2._pre_async_results = SimpleNamespace(
        num_draft_per_req={0: 3, 1: 3},
        req_id_to_index_copy={"r0": 0, "r1": 1},
        wait_for_copy=lambda: (
            wait_called.append(True)
            or torch.tensor([[1, 1, 1, 1], [1, -1, -1, -1]], dtype=torch.int32)
        ),
    )
    runner2.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([150, 200], dtype=np.int32),
        req_ids=["r0", "r1"],
        block_table={},
    )
    so = SimpleNamespace(num_scheduled_tokens={"r0": 4, "r1": 4})
    runner2._collect_mamba_state_seed_copies(so, 0, 2)
    assert not wait_called

    # Near block edge (255 -> 255+4-1 = 258 crosses 256): falls through and waits
    runner2.input_batch.num_computed_tokens_cpu = np.array([150, 255], dtype=np.int32)
    runner2._mamba_ckpt_window = 2
    runner2.mamba_slot_read_offsets = torch.zeros((16,), dtype=torch.int32)
    runner2._collect_mamba_state_seed_copies(so, 0, 2)
    assert len(wait_called) == 1

    # 3. Qwen4ExpAdapter steady_prep_memo & _block_tables memoization
    monkeypatch.setattr(envs, "VLLM_TPU_QWEN4_NGRAM_WINDOW", "1", raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_QWEN4_FUSED_PREP_CHECK", "", raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL", True, raising=False)

    fake_runner = SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=4,
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=["full_attention"],
                ngram_size=3,
                eos_token_id=2,
            )
        ),
        cache_config=SimpleNamespace(block_size=128),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        query_start_loc_np=np.array([0, 4, 8, 8, 8], dtype=np.int32),
        input_batch=SimpleNamespace(
            req_ids=["r0", "r1", None, None],
            token_ids_cpu_tensor=torch.ones((4, 32), dtype=torch.int32),
            num_computed_tokens_cpu=np.array([16, 20, 0, 0], dtype=np.int32),
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(
            query_start_loc=torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32),
            seq_lens=torch.tensor([20, 24, 0, 0], dtype=torch.int32),
            mamba_state_indices=torch.tensor([0, 1, 0, 0], dtype=torch.int32),
            steady_hit=False,
        ),
    )
    adapter = object.__new__(Qwen4ExpAdapter)
    adapter.runner = fake_runner
    adapter.pooled = True
    adapter.config = fake_runner.model_config.hf_text_config
    adapter.spec_window = 4
    adapter.attention_prefix = "model.layers.0"
    adapter.cache = None
    adapter._recent = []
    adapter._previous_rows = {}
    adapter._current_rows = {}
    adapter._window_prev = None
    seen_scalars = []
    adapter._fused = lambda starts, seq_lens, state_indices, store, scalars, prev, curr, ids, **kw: (
        seen_scalars.append(scalars)
        or (
            torch.zeros((4,), dtype=torch.int32),
            torch.zeros((4, 2), dtype=torch.int32),
            torch.zeros((4,), dtype=torch.int32),
            torch.ones((8,), dtype=torch.bool),
            curr,
        )
    )
    bt_main = torch.arange(16, dtype=torch.int32).reshape(4, 4)
    bt_comp = torch.arange(16, 32, dtype=torch.int32).reshape(4, 4)
    attn_meta = {
        "model.layers.0.self_attn": SimpleNamespace(block_tables=bt_main),
        "model.layers.0.self_attn.compressed_k": SimpleNamespace(block_tables=bt_comp),
    }
    ids = torch.ones((8,), dtype=torch.int32)

    # Step 1 (non-steady): populates _current_rows
    snap1 = ModelInputSnapshot(fake_runner.input_batch.token_ids_cpu_tensor, 0, 2, 8, attn_meta, ids, None)
    out1 = adapter._prepare_inputs_fused(snap1)
    # Step 2 (first steady_hit): populates _steady_prep_memo
    adapter.begin_step()
    fake_runner._attn_metadata_builder_ctx.steady_hit = True
    out2 = adapter._prepare_inputs_fused(snap1)
    # Step 3 (consecutive steady_hit): hits _steady_prep_memo and _block_tables_memo
    adapter.begin_step()
    out3 = adapter._prepare_inputs_fused(snap1)
    assert seen_scalars[-1] is seen_scalars[-2]
    assert seen_scalars[-1].tolist() == [0, 2, 0, 1, -1, -1]
    assert out3["main_block_table"] is out2["main_block_table"] is out1["main_block_table"]
    assert out3["compressed_block_table"] is out2["compressed_block_table"]
