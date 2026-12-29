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
"""CPU unit tests for opt-in DCP intra-manager-block cache-run coalescing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule_cp,
    wrapper,
)
from vllm_torchtpu.layers.adapter import attention, cp_attention
from vllm_torchtpu.runner.kernel_block_table import KernelBlockTable
from vllm_torchtpu.runner.kv_cache_manager import (
    KVCacheManager,
    prove_dcp_cache_run_ratio,
)
from vllm_torchtpu.runner.vllm_v1.worker.block_table import BlockTable


def _make_rpa_cfgs(
    *,
    kv_layout: configs.KVLayout = configs.KVLayout.SEQ_ALONG_LANE,
    page_size: int = 256,
    bkv_sz: int = 4096,
    cache_run_ratio: int = 1,
    mode: configs.RpaCase = configs.RpaCase.DECODE,
    scope: configs.AttentionScope = configs.AttentionScope.CACHE_ONLY,
    cp_group_size: int | None = 4,
) -> configs.RpaConfigs:
    return configs.RpaConfigs(
        block=configs.BlockSizes(bq_sz=8, bq_c_sz=8, bkv_sz=bkv_sz, batch_size=1),
        model=configs.ModelConfigs(
            num_q_heads=8,
            num_kv_heads=1,
            head_dim=256,
            mask_value=-1e9,
        ),
        serve=configs.ServingConfigs(
            num_seqs=4,
            page_size=page_size,
            total_q_tokens=32,
            num_page_indices=64,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            kv_layout=kv_layout,
            cp_group_size=cp_group_size,
            attention_scope=scope,
            return_lse=True,
            cache_run_ratio=cache_run_ratio,
        ),
        mode=mode,
        vmem_limit_bytes=128 * 1024 * 1024,
    )


def test_default_off_preserves_shapes_and_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_info = SimpleNamespace(num_lanes=128, num_sublanes=8)
    monkeypatch.setattr(configs.pltpu, "get_tpu_info", lambda: fake_info)
    assert (
        additional_config_flags.additional_config_bool(
            None, additional_config_flags.DCP_CACHE_RUN_COALESCING_KEY
        )
        is False
    )
    cfgs_off = _make_rpa_cfgs(cache_run_ratio=1)
    assert cfgs_off.cache_run_coalesced is False
    assert cfgs_off.bkv_p_cache == cfgs_off.bkv_p == 16
    assert "-cr" not in kernel.get_kernel_name(cfgs_off)

    cfgs_on = _make_rpa_cfgs(cache_run_ratio=5)
    assert cfgs_on.cache_run_coalesced is True
    assert cfgs_on.bkv_p_cache == 4
    assert "-cr5" in kernel.get_kernel_name(cfgs_on)
    # Page-major VMEM tile for SEQ_ALONG_LANE coalesced DECODE/CACHE_ONLY.
    assert cfgs_on.kv_vmem_shape == (1, 16, 2, 64, 4, 256)

    # MIXED and NEW_TOKENS_ONLY stay uncoalesced even with R > 1.
    cfgs_mixed = _make_rpa_cfgs(cache_run_ratio=5, mode=configs.RpaCase.MIXED)
    cfgs_new = _make_rpa_cfgs(
        cache_run_ratio=5, scope=configs.AttentionScope.NEW_TOKENS_ONLY
    )
    assert cfgs_mixed.cache_run_coalesced is False
    assert cfgs_new.cache_run_coalesced is False
    assert cfgs_mixed.bkv_p_cache == 16
    assert cfgs_new.bkv_p_cache == 16

    # HEAD_ALONG_SUBLANE keeps flat token-axis VMEM shape.
    cfgs_nhd = _make_rpa_cfgs(
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE, cache_run_ratio=5
    )
    assert cfgs_nhd.cache_run_coalesced is True
    assert cfgs_nhd.bkv_p_cache == 4
    assert cfgs_nhd.kv_vmem_shape[1] == 4096


def test_fragment_bound_table_and_oracle_exhaustive() -> None:
    bkv_sz = 4096
    cases = [
        (128, 9, 5),
        (128, 5, 8),
        (128, 3, 12),
        (256, 5, 4),
        (256, 3, 6),
    ]
    rng = np.random.default_rng(2026)
    total_cases = 0
    total_runs = 0
    for page_size, ratio, expected_f in cases:
        p_tile = bkv_sz // page_size
        max_f = ((p_tile + ratio - 1) + ratio - 1) // ratio
        assert max_f == expected_f
        num_mgr_blocks = (p_tile + 2 * ratio) // ratio + 4
        perm = rng.permutation(num_mgr_blocks)
        page_table = np.concatenate(
            [m * ratio + np.arange(ratio) for m in perm]
        ).astype(np.int32)
        for start_offset in range(ratio):
            kv_p_start = start_offset
            for rem_tokens in range(0, bkv_sz + 1):
                v_pages = (rem_tokens + page_size - 1) // page_size
                j = 0
                reconstructed: list[int] = []
                wait_tokens = 0
                runs_in_case = 0
                for _ in range(max_f):
                    if j < v_pages:
                        assert 0 <= j < v_pages
                        p_idx = kv_p_start + j
                        run_pages = min(v_pages - j, ratio - (p_idx % ratio))
                        start_phys = int(page_table[p_idx])
                        reconstructed.extend(range(start_phys, start_phys + run_pages))
                        wait_tokens += run_pages * page_size
                        runs_in_case += 1
                        j += run_pages
                expected_pages = page_table[kv_p_start : kv_p_start + v_pages].tolist()
                assert reconstructed == expected_pages
                assert wait_tokens == v_pages * page_size
                assert runs_in_case <= max_f
                total_cases += 1
                total_runs += runs_in_case
    assert total_cases == 102425
    assert total_runs == 354304


@pytest.mark.parametrize(
    "rem_tokens",
    [0, 1, 127, 128, 129, 255, 256, 257, 1024, 4096],
)
@pytest.mark.parametrize("kv_p_start", [0, 1, 4])
def test_jax_compute_cache_run_fragments_and_oob_guard(
    rem_tokens: int,
    kv_p_start: int,
) -> None:
    page_size = 256
    page_size_log2 = 8
    bkv_sz = 4096
    ratio = 5
    pages_per_seq = 32
    # Fill unused entries past V with sentinel -999 to prove they are never read.
    mgr_order = np.array([7, 2, 11, 0, 5, 3, 9], dtype=np.int32)
    table_np = np.full((pages_per_seq,), -999, dtype=np.int32)
    v_pages = (rem_tokens + page_size - 1) // page_size
    full_table = np.concatenate([m * ratio + np.arange(ratio) for m in mgr_order])
    table_np[kv_p_start : kv_p_start + v_pages] = full_table[
        kv_p_start : kv_p_start + v_pages
    ]
    table_jax = jnp.asarray(table_np)

    def run(c_rem, p_start):
        return schedule_cp.compute_cache_run_fragments(
            kv_left_frm_cache=c_rem,
            kv_p_start=p_start,
            bkv_sz=bkv_sz,
            page_size=page_size,
            page_size_log2=page_size_log2,
            cache_run_ratio=ratio,
            pages_per_seq=pages_per_seq,
            read_page_index=lambda p: table_jax[p],
        )

    frags = jax.jit(run)(jnp.int32(rem_tokens), jnp.int32(kv_p_start))
    assert len(frags) == 4
    reconstructed: list[int] = []
    expected_dst = 0
    saw_inactive = False
    for src_page, dst_tokens, sz_tokens in frags:
        s, d, n = int(src_page), int(dst_tokens), int(sz_tokens)
        if n == 0:
            assert (s, d, n) == (0, 0, 0)
            saw_inactive = True
            continue
        assert not saw_inactive
        assert s != -999
        assert d == expected_dst
        assert n % page_size == 0
        run_pages = n // page_size
        reconstructed.extend(range(s, s + run_pages))
        expected_dst += n
    assert reconstructed == full_table[kv_p_start : kv_p_start + v_pages].tolist()
    # Whole-page wait tokens equal V * page_size (never align_to(C, 128)).
    assert expected_dst == v_pages * page_size


def test_jax_compute_cache_run_fragments_p128_r9_five_fragments() -> None:
    page_size, page_size_log2, bkv_sz, ratio, pages_per_seq = 128, 7, 4096, 9, 64
    mgr_order = np.array([12, 3, 7, 0, 15, 2, 9], dtype=np.int32)
    full_table = np.concatenate([m * ratio + np.arange(ratio) for m in mgr_order])
    table_jax = jnp.asarray(full_table)
    # kv_p_start=8 forces a 1-page first run, leaving 31 pages across 4 more
    # blocks (5 total).
    frags = jax.jit(
        lambda: schedule_cp.compute_cache_run_fragments(
            kv_left_frm_cache=jnp.int32(4096),
            kv_p_start=jnp.int32(8),
            bkv_sz=bkv_sz,
            page_size=page_size,
            page_size_log2=page_size_log2,
            cache_run_ratio=ratio,
            pages_per_seq=pages_per_seq,
            read_page_index=lambda p: table_jax[p],
        )
    )()
    assert len(frags) == 5
    run_pages = [int(sz) // page_size for _, _, sz in frags]
    assert run_pages == [1, 9, 9, 9, 4]
    reconstructed: list[int] = []
    for src_page, _, sz_tokens in frags:
        s = int(src_page)
        reconstructed.extend(range(s, s + int(sz_tokens) // page_size))
    assert reconstructed == full_table[8:40].tolist()


def test_wrapper_rejects_invalid_cache_run_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_info = SimpleNamespace(vmem_capacity_bytes=128 * 1024 * 1024)
    monkeypatch.setattr(wrapper.pltpu, "get_tpu_info", lambda: fake_info)
    dummy = jnp.zeros((1,), dtype=jnp.int32)
    with pytest.raises(ValueError, match="cache_run_ratio must be >= 1"):
        wrapper.ragged_paged_attention(
            queries=jnp.zeros((1, 8, 128), dtype=jnp.bfloat16),
            keys=jnp.zeros((1, 1, 128), dtype=jnp.bfloat16),
            values=jnp.zeros((1, 1, 128), dtype=jnp.bfloat16),
            kv_cache=jnp.zeros((4, 2, 1, 1, 128), dtype=jnp.bfloat16),
            kv_lens=dummy,
            page_indices=dummy,
            cu_q_lens=jnp.zeros((2,), dtype=jnp.int32),
            distribution=jnp.zeros((3,), dtype=jnp.int32),
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            cache_run_ratio=0,
        )
    with pytest.raises(ValueError, match="mask_invalid_v=True"):
        wrapper.ragged_paged_attention(
            queries=jnp.zeros((1, 8, 128), dtype=jnp.bfloat16),
            keys=jnp.zeros((1, 1, 128), dtype=jnp.bfloat16),
            values=jnp.zeros((1, 1, 128), dtype=jnp.bfloat16),
            kv_cache=jnp.zeros((4, 2, 1, 1, 128), dtype=jnp.bfloat16),
            kv_lens=dummy,
            page_indices=dummy,
            cu_q_lens=jnp.zeros((2,), dtype=jnp.int32),
            distribution=jnp.zeros((3,), dtype=jnp.int32),
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            attention_scope=configs.AttentionScope.CACHE_ONLY,
            mask_invalid_v=False,
            cache_run_ratio=5,
        )


def _make_full_spec(block_size: int) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float8_e4m3fn,
    )


def _make_kernel_bt(mgr_bs: int, kern_bs: int, interleave: int = 1) -> KernelBlockTable:
    base = BlockTable(
        block_size=mgr_bs,
        max_num_reqs=4,
        max_num_blocks_per_req=8,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=interleave,
    )
    return KernelBlockTable.from_block_table(base, kern_bs)


def test_prove_dcp_cache_run_ratio_positive_and_negative_guards() -> None:
    kbt = _make_kernel_bt(1280, 256, interleave=1)
    ok_kwargs = dict(
        enabled=True,
        dcp_size=4,
        pcp_size=1,
        block_major=False,
        orig_spec=_make_full_spec(1280),
        kernel_block_size=256,
        block_table=kbt,
        num_manager_blocks=10,
        builder_block_size=256,
        cache_num_pages=50,
        is_batched_rpa_impl=True,
        use_causal_mask=True,
        sliding_window=None,
        kv_replicated_over_dcp=False,
        is_shared_kv_layer=False,
    )
    assert prove_dcp_cache_run_ratio(**ok_kwargs) == (5, "ok")

    kbt_tok = _make_kernel_bt(1280, 256, interleave=256)
    assert prove_dcp_cache_run_ratio(**{**ok_kwargs, "block_table": kbt_tok}) == (
        5,
        "ok",
    )

    plain_bt = BlockTable(
        block_size=256,
        max_num_reqs=4,
        max_num_blocks_per_req=8,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        cp_kv_cache_interleave_size=1,
    )
    swa_spec = SlidingWindowSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.float8_e4m3fn,
        sliding_window=512,
    )
    mamba_spec = MambaSpec(
        shapes=((4, 128),),
        dtypes=(torch.bfloat16,),
        block_size=1280,
    )
    negatives = [
        {"enabled": False},
        {"dcp_size": 1},
        {"pcp_size": 2},
        {"block_major": True},
        {"orig_spec": swa_spec},
        {"orig_spec": mamba_spec},
        {"orig_spec": _make_full_spec(256)},
        {"orig_spec": _make_full_spec(1000)},
        {"kernel_block_size": None},
        {"block_table": plain_bt},
        {"block_table": _make_kernel_bt(1024, 256, interleave=1)},
        {"block_table": _make_kernel_bt(1280, 256, interleave=64)},
        {"builder_block_size": 1280},
        {"cache_num_pages": 49},
        {"is_batched_rpa_impl": False},
        {"use_causal_mask": False},
        {"sliding_window": 512},
        {"kv_replicated_over_dcp": True},
        {"is_shared_kv_layer": True},
    ]
    for override in negatives:
        ratio, reason = prove_dcp_cache_run_ratio(**{**ok_kwargs, **override})
        assert ratio == 1, f"expected fallback for {override}, got {(ratio, reason)}"


def test_build_dcp_kernels_registry_and_op_name_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_names: list[str] = []

    def fake_build(op_name: str, fn, **_kw):
        created_names.append(op_name)
        return SimpleNamespace(op_name=op_name, fn=fn)

    monkeypatch.setattr(cp_attention, "_DCP_KERNEL_REGISTRY", {})
    monkeypatch.setattr(cp_attention, "_build_dcp_kernel_op", fake_build)

    common = dict(
        sliding_window=None,
        sm_scale=0.125,
        logits_soft_cap=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        cp_group_size=4,
        cp_rank=0,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=8,
    )
    with patch.object(cp_attention, "_alloc_instance_id", side_effect=[0, 1, 2, 3]):
        c1, n1 = cp_attention.build_dcp_kernels(**common, cache_run_ratio=1)
        c5, n5 = cp_attention.build_dcp_kernels(**common, cache_run_ratio=5)
    assert c1 is not c5
    assert n1 is not n5
    assert c1.op_name == "pallas::rpa_dcp_cache_0"
    assert c5.op_name == "pallas::rpa_dcp_cache_r5_2"
    assert c5.fn.keywords["cache_run_ratio"] == 5
    assert c1.fn.keywords["cache_run_ratio"] == 1


def test_bind_dcp_cache_run_ratios_reinitializes_kernels_on_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu.runner import kv_cache_manager as kcm

    reinit_calls: list[bool] = []
    kbt = _make_kernel_bt(1280, 256, interleave=1)
    fake_impl = SimpleNamespace(
        _dcp_cache_run_ratio=1,
        use_causal_mask=True,
        sliding_window=None,
        kv_replicated_over_dcp=False,
    )
    # Satisfy isinstance(impl, PallasBatchedRPAAttentionBackendImpl) cleanly.
    monkeypatch.setattr(
        attention, "PallasBatchedRPAAttentionBackendImpl", type(fake_impl)
    )
    monkeypatch.setattr(
        kcm,
        "get_layers_from_vllm_config",
        lambda *_args: {"l0": SimpleNamespace(impl=fake_impl)},
    )
    monkeypatch.setattr(
        kcm,
        "set_current_vllm_config",
        lambda _cfg: __import__("contextlib").nullcontext(),
    )

    group = SimpleNamespace(
        kv_cache_group_id=0,
        layer_names=["l0"],
        metadata_builders=[SimpleNamespace(kv_cache_spec=_make_full_spec(256))],
    )
    runner = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=4,
            prefill_context_parallel_size=1,
        ),
        vllm_config=SimpleNamespace(),
        input_batch=SimpleNamespace(block_table=SimpleNamespace(block_tables=[kbt])),
        attn_groups=[[group]],
        shared_kv_cache_layers={},
        _initialize_attention_kernels=lambda force=False: reinit_calls.append(force),
    )
    mgr = object.__new__(KVCacheManager)
    mgr.runner = runner
    kv_cfg = SimpleNamespace(num_blocks=10)
    kv_caches = {"l0": torch.empty((50, 2), dtype=torch.uint8)}
    mgr._bind_dcp_cache_run_ratios(
        kv_cache_config=kv_cfg,  # type: ignore[arg-type]
        manager_specs_by_gid={0: _make_full_spec(1280)},
        kernel_block_size_by_gid={0: 256},
        kv_caches=kv_caches,
    )
    assert fake_impl._dcp_cache_run_ratio == 5
    assert reinit_calls == [True]

    # Calling again with no ratio change skips re-initialization.
    mgr._bind_dcp_cache_run_ratios(
        kv_cache_config=kv_cfg,  # type: ignore[arg-type]
        manager_specs_by_gid={0: _make_full_spec(1280)},
        kernel_block_size_by_gid={0: 256},
        kv_caches=kv_caches,
    )
    assert reinit_calls == [True]
