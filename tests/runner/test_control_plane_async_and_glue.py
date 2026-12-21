# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for qwen38_control_plane_async_and_glue."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm_torchtpu.compilation.direct_dispatch import DirectDispatch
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
    and produces identical vectorized copy plans to the get_cpu_tensor() fallback."""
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
        real_spec_seed = runner._spec_seed_copies

        def _capture_spec_seed(rows, window):
            rows_list = rows.tolist() if isinstance(rows, np.ndarray) else rows
            captured_rows.append((rows_list, window))
            return real_spec_seed(rows, window)

        runner._spec_seed_copies = _capture_spec_seed
        with patch("vllm_torchtpu.runner.tpu_runner._rollback_offsets_seed"):
            scheduler_output = SimpleNamespace(num_scheduled_tokens={"r0": 4, "r1": 4})
            runner._collect_mamba_state_seed_copies(scheduler_output, 0, 2)
        return captured_rows, runner._pending_mamba_state_copies

    (np_rows, np_pending), (fb_rows, fb_pending) = (
        _run(numpy_only=True),
        _run(numpy_only=False),
    )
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
    assert len(np_pending) == len(fb_pending) == 2
    for (_, np_src, np_dst), (_, fb_src, fb_dst) in zip(np_pending, fb_pending):
        assert torch.equal(np_src, fb_src)
        assert torch.equal(np_dst, fb_dst)


def test_apply_kv_cache_block_copies_vectorized_split_and_offsets():
    """_apply_kv_cache_block_copies packs manager offset migrations and
    pool-split block copies via NumPy without Python pair-list allocations."""
    runner = object.__new__(TPUModelRunner)
    runner.device = torch.device("cpu")
    runner._registered_h2d_sources = set()
    runner._unfenced_h2d_sources = []
    runner._pool_block_split = 2
    runner._mamba_copy_plan = [(1, [torch.zeros((16, 4), dtype=torch.float32)])]
    runner.bm_pool_layout = None
    runner.mamba_slot_read_offsets = torch.zeros((16,), dtype=torch.int32)
    runner.mamba_slot_read_offsets[3] = 2
    runner.mamba_slot_read_offsets[5] = 1
    pool0 = torch.zeros((16, 4), dtype=torch.float32)
    runner.kv_cache_raw_tensors = [pool0]

    captured_copy = []
    copies = [
        SimpleNamespace(src_block_id=3, dst_block_id=4),
        SimpleNamespace(src_block_id=5, dst_block_id=6),
    ]
    with patch(
        "vllm_torchtpu.runner.tpu_runner.copy_mamba_state_blocks",
        side_effect=lambda pools, src, dst: captured_copy.append(
            (pools, src.tolist(), dst.tolist())
        ),
    ):
        runner._apply_kv_cache_block_copies(copies)

    assert int(runner.mamba_slot_read_offsets[4]) == 2
    assert int(runner.mamba_slot_read_offsets[6]) == 1
    assert len(captured_copy) == 1
    _, src_ids, dst_ids = captured_copy[0]
    assert src_ids == [6, 7, 10, 11, 0, 0, 0, 0]
    assert dst_ids == [8, 9, 12, 13, 0, 0, 0, 0]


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


def test_qwen38_driver_defaults_whole_above_to_stock_for_v7x_vmem_safety(monkeypatch):
    """Regression guard: whole=1 defaults wholeabove to 'stock' so b96/b128
    route to stock backbone instead of compiling 96/128-row segment kernels
    that exceed TPU v7x's 63 MiB Scoped VMEM limit (67.9 MiB at 96 rows)."""
    import inspect
    import re

    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel_runtime import qwen38_driver as qdrv

    monkeypatch.setattr(
        envs, "VLLM_TPU_MEGAKERNEL", "qwen38,whole=1,wholemax=64", raising=False
    )
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ALLOW_FALLBACK", False, raising=False)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_TRYFWD_LEAN", True, raising=False)

    m_above = re.search(
        r'self\.whole_above\s*=\s*"([^"]+)"',
        inspect.getsource(qdrv.Qwen38SegmentDriver.__init__),
    )
    assert m_above is not None and m_above.group(1) == "stock"

    calls = []
    drv = object.__new__(qdrv.Qwen38SegmentDriver)
    drv.__dict__.update(
        buckets=qdrv.DEFAULT_BUCKETS,
        whole=True,
        whole_max_rows=64,
        whole_above=m_above.group(1),
        whole_cap=262144,
        whole_dry=False,
        whole_program=lambda **kw: (
            calls.append(("whole", kw["input_ids"].shape[0]))
            or torch.zeros((kw["input_ids"].shape[0], 2))
        ),
        program=lambda **kw: (
            calls.append(("seg", kw["input_ids"].shape[0]))
            or torch.zeros((kw["input_ids"].shape[0], 2))
        ),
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

    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=32),
            model_config=SimpleNamespace(max_model_len=262144),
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

    ids64 = torch.zeros(64, dtype=torch.int32)
    hit64, _ = drv.try_forward(runner, ids64, ids64, None, None, model_kwargs={})
    assert hit64 is True
    assert calls == [("whole", 64)]
    assert drv.stats["whole_b64"] == 1

    runner._attn_metadata_builder_ctx.num_reqs = 24
    runner._cached_comb_key = (24, 24, 24)
    ids96 = torch.zeros(96, dtype=torch.int32)
    hit96, _ = drv.try_forward(runner, ids96, ids96, None, None, model_kwargs={})
    assert hit96 is False
    assert calls == [("whole", 64)]
    assert drv.stats["stock_above_whole_b96"] == 1


def test_step_glue_and_draft_helpers_use_direct_dispatch_without_dynamo_reentry(
    monkeypatch,
):
    """Step-path sampling, rejection, mamba-copy, and Eagle3 draft helpers
    decorated with @tpu_compile learn DirectDispatch entries and execute
    repeated shapes without re-entering Dynamo, including tensors carrying
    dynamic-dim marks."""
    import inspect

    import torch._dynamo

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import direct_dispatch
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer, _static_shape_args

    real_lookup = torch._dynamo.lookup_backend
    monkeypatch.setattr(
        torch._dynamo,
        "lookup_backend",
        lambda name: real_lookup("aot_eager" if name == "tpu" else name),
    )
    monkeypatch.setattr(envs, "VLLM_TPU_DIRECT_DISPATCH", True, raising=False)
    torch._dynamo.reset()
    direct_dispatch.reset()

    def _unwrap_raw_fn(obj):
        cur = obj
        while hasattr(cur, "__wrapped__"):
            cur = cur.__wrapped__
        return cur

    def _region_and_callable(obj, *, bind=None, static_shape: bool = False):
        # Verify the definition in source uses @tpu_compile / tpu_compile(...).
        raw_fn = _unwrap_raw_fn(obj)
        src = inspect.getsource(raw_fn)
        assert "@tpu_compile" in src or "tpu_compile(" in inspect.getsource(
            inspect.getmodule(raw_fn)
        )
        cur = obj
        while not isinstance(cur, DirectDispatch) and hasattr(cur, "__wrapped__"):
            cur = cur.__wrapped__
        if isinstance(cur, DirectDispatch):
            cur._backend.tpu = torch._dynamo.lookup_backend("tpu")
            region = cur
            fn_to_call = obj.__get__(bind, type(bind)) if bind is not None else obj
        else:
            # Module was imported while VLLM_TPU_DIRECT_DISPATCH was False:
            # instantiate DirectDispatch directly on the unwrapped function.
            region = DirectDispatch(raw_fn)
            wrapped = _static_shape_args(region) if static_shape else region
            fn_to_call = (
                wrapped.__get__(bind, type(bind)) if bind is not None else wrapped
            )
        return region, fn_to_call

    def _assert_direct_only(region: DirectDispatch, call_fn):
        saved_compiled = region._compiled
        try:
            first = call_fn()
            assert any(e is not None for e in region._entries.values())

            def _forbid_dynamo(*a, **k):
                raise AssertionError(f"{region.__qualname__} re-entered Dynamo")

            region._compiled = _forbid_dynamo
            second = call_fn()
            return first, second
        finally:
            region._compiled = saved_compiled
            region._entries.clear()

    # 1. TPUModelRunner step helpers
    runner = object.__new__(TPUModelRunner)
    logits = torch.randn(8, 16)
    bonus_idx = torch.tensor([3, 7], dtype=torch.int64)
    target_idx = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int64)
    r_bonus, fn_bonus = _region_and_callable(
        TPUModelRunner.spec_bonus_and_target_logits, bind=runner
    )
    (b1, t1), (b2, t2) = _assert_direct_only(
        r_bonus,
        lambda: fn_bonus(logits, bonus_idx, target_idx),
    )
    assert torch.equal(b1, b2) and torch.equal(t1, t2)

    tokens = torch.arange(8, dtype=torch.int32)
    r_toks, fn_toks = _region_and_callable(
        TPUModelRunner.spec_bonus_and_target_tokens, bind=runner
    )
    (bt1, tt1), (bt2, tt2) = _assert_direct_only(
        r_toks,
        lambda: fn_toks(tokens, bonus_idx, target_idx),
    )
    assert torch.equal(bt1, bt2) and torch.equal(tt1, tt2)

    next_tokens = torch.tensor([[10, 11, -1, -1], [20, -1, -1, -1]], dtype=torch.int32)
    lp_bonus_idx = torch.tensor([3, 7], dtype=torch.int64)
    draft_lengths = torch.tensor([3, 3], dtype=torch.int32)
    final_logits_idx = torch.arange(8, dtype=torch.int64)
    r_lp, fn_lp = _region_and_callable(
        TPUModelRunner.spec_logprob_row_tokens, bind=runner
    )
    lp1, lp2 = _assert_direct_only(
        r_lp,
        lambda: fn_lp(next_tokens, lp_bonus_idx, draft_lengths, final_logits_idx),
    )
    assert torch.equal(lp1, lp2)

    # 2. Rejection sampler helpers
    num_draft = torch.tensor([3, 3], dtype=torch.int32)
    seg_ids, grp_idx = rejection_sampler._get_segment_info(num_draft, 6)
    accepted = torch.tensor([1, 0, 1, 1, 1, 1], dtype=torch.int32)
    recovered = torch.tensor([101, 102, 103, 201, 202, 203], dtype=torch.int32)
    draft_1d = torch.tensor([11, 12, 13, 21, 22, 23], dtype=torch.int32)
    bonus_1d = torch.tensor([99, 88], dtype=torch.int32)
    r_cand, fn_cand = _region_and_callable(rejection_sampler.candidate_rejection_output)
    out1, out2 = _assert_direct_only(
        r_cand,
        lambda: fn_cand(
            accepted, recovered, draft_1d, num_draft, bonus_1d, seg_ids, grp_idx, 3
        ),
    )
    assert torch.equal(out1, out2)

    # 3. Eagle3Proposer @_static_shape_args + @tpu_compile methods (with mark_dynamic!)
    proposer = object.__new__(Eagle3Proposer)
    positions = torch.arange(16, dtype=torch.int32)
    torch._dynamo.mark_dynamic(positions, 0)
    indices = torch.tensor([2, 5, 9, 14], dtype=torch.int64)
    r_pos, fn_pos = _region_and_callable(
        Eagle3Proposer._draft_gather_positions, bind=proposer, static_shape=True
    )
    p1, p2 = _assert_direct_only(
        r_pos,
        lambda: fn_pos(positions, indices),
    )
    assert torch.equal(p1, p2)
    assert p2.tolist() == [2, 5, 9, 14]

    input_ids = torch.arange(100, 108, dtype=torch.int32)
    torch._dynamo.mark_dynamic(input_ids, 0)
    last_idx = torch.tensor([3, 7], dtype=torch.int64)
    seed_toks = torch.tensor([555, 777], dtype=torch.int32)
    r_seed, fn_seed = _region_and_callable(
        Eagle3Proposer._draft_seed_input_ids, bind=proposer, static_shape=True
    )
    s1, s2 = _assert_direct_only(
        r_seed,
        lambda: fn_seed(input_ids, last_idx, seed_toks),
    )
    assert torch.equal(s1, s2)
    assert s2.tolist() == [101, 102, 103, 555, 105, 106, 107, 777]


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
    runner._mamba_state_index_groups = lambda: [
        torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    ]
    with patch(
        "vllm_torchtpu.runner.tpu_runner._reset_read_offsets",
        side_effect=lambda *a: reset_calls.append(a[1].clone()),
    ):
        runner._reset_read_offsets_for_new_requests(0, 2)
    assert len(reset_calls) == 1
    assert reset_calls[0].tolist() == [False, True, False, False]
    assert "r2" in runner._mamba_offset_seeded

    # 2. _collect_mamba_state_seed_copies: interior steady fast-return vs edge
    # fallthrough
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
    monkeypatch.setattr(
        envs, "VLLM_TPU_QWEN4_FUSED_PREP_FUNCTIONAL", True, raising=False
    )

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
    adapter._fused = (
        lambda starts, seq_lens, state_indices, store, scalars, prev, curr, ids, **kw: (
            seen_scalars.append(scalars)
            or (
                torch.zeros((4,), dtype=torch.int32),
                torch.zeros((4, 2), dtype=torch.int32),
                torch.zeros((4,), dtype=torch.int32),
                torch.ones((8,), dtype=torch.bool),
                curr,
            )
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
    snap1 = ModelInputSnapshot(
        fake_runner.input_batch.token_ids_cpu_tensor, 0, 2, 8, attn_meta, ids, None
    )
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
    assert (
        out3["main_block_table"] is out2["main_block_table"] is out1["main_block_table"]
    )
    assert out3["compressed_block_table"] is out2["compressed_block_table"]
