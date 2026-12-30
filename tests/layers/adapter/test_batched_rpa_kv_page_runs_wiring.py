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
"""Wiring of the shared feature `batched_rpa_kv_page_runs`.

The config check at start-up, the check that the probed manager blocks' kernel
pages sit at consecutive pool indices, the binding of the attention layers, and
the kernel entry, which hands the runs to the batched RPA kernel module
(`batched_rpa_kernel_module`, a stub here). The kernel equivalence is tested
with the batched RPA kernel copy of models/qwen3_5 (TPU).
"""

import dataclasses
import functools
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout, flat_kernel_ids
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
)
from vllm_torchtpu.layers.adapter import attention as adapter
from vllm_torchtpu.runner import kv_page_runs as page_runs
from vllm_torchtpu.runner.kernel_block_table import install_kernel_block_tables
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager
from vllm_torchtpu.runner.kv_page_runs import kv_page_runs
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    MultiGroupBlockTable,
)

_LANE = batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
# Served geometry: 2176-token manager blocks of 128-token kernel pages, a
# 1744-block pool and a 1M-token table (482 manager blocks per request).
_BLOCK, _PAGE, _NUM_BLOCKS, _BLOCKS_PER_REQ = 2176, 128, 1744, 482
_RUNS = _BLOCK // _PAGE


def _block_table(
    block_size=_BLOCK, kernel_block_size=_PAGE, blocks_per_req=_BLOCKS_PER_REQ
) -> BlockTable:
    """The group's block table as the runner installs it."""
    tables = MultiGroupBlockTable(
        max_num_reqs=4,
        max_num_batched_tokens=64,
        pin_memory=False,
        device=torch.device("cpu"),
        block_sizes=[block_size],
        max_num_blocks=[blocks_per_req],
    )
    install_kernel_block_tables(tables, [kernel_block_size])
    return tables.block_tables[0]


def test_served_block_table_keeps_each_manager_block_consecutive():
    table = _block_table()
    order = np.random.default_rng(0).permutation(np.arange(1, _NUM_BLOCKS))
    # Three requests of 61 shuffled manager blocks, added and then grown.
    rows = [order[61 * r : 61 * (r + 1)].tolist() for r in range(3)]
    for r, ids in enumerate(rows):
        table.add_row(ids[:40], r)
        table.append_row(ids[40:], r)
    pages_np = table.get_numpy_array()
    for r, ids in enumerate(rows):
        pages = pages_np[r, : len(ids) * _RUNS].reshape(len(ids), _RUNS)
        np.testing.assert_array_equal(
            pages, np.asarray(ids)[:, None] * _RUNS + np.arange(_RUNS)
        )
        # The block-major remap keeps them consecutive in every region.
        for pool_index in range(4):
            flat = flat_kernel_ids(
                torch.from_numpy(pages.ravel().copy()), pool_index, 4, _RUNS
            ).numpy()
            flat = flat.reshape(len(ids), _RUNS)
            np.testing.assert_array_equal(
                flat - flat[:, :1], np.broadcast_to(np.arange(_RUNS), flat.shape)
            )
    assert kv_page_runs(table, _BLOCK, _PAGE, _NUM_BLOCKS, _NUM_BLOCKS * _RUNS) == 17
    layout = BlockMajorPoolLayout(_NUM_BLOCKS, 4, _RUNS, {})
    for pool_index in range(4):
        runs = kv_page_runs(
            table,
            _BLOCK,
            _PAGE,
            _NUM_BLOCKS,
            _NUM_BLOCKS * 4 * _RUNS,
            layout,
            pool_index,
        )
        assert runs == _RUNS
    # The probe leaves its row empty.
    assert table.num_blocks_per_row[-1] == 0
    assert not pages_np[-1].any()


@pytest.mark.parametrize("blocks_per_req", [1, 2])
def test_page_run_check_fits_rows_shorter_than_the_probe(blocks_per_req):
    # A max_model_len of one or two manager blocks: a row holds fewer manager
    # blocks than the check probes.
    table = _block_table(blocks_per_req=blocks_per_req)
    pages = _NUM_BLOCKS * _RUNS
    assert kv_page_runs(table, _BLOCK, _PAGE, _NUM_BLOCKS, pages) == _RUNS
    assert table.num_blocks_per_row[-1] == 0
    assert not table.get_numpy_array()[-1].any()


def test_page_run_check_refuses_pages_that_are_not_consecutive(monkeypatch):
    pages = _NUM_BLOCKS * _RUNS
    with pytest.raises(NotImplementedError, match="do not span several"):
        kv_page_runs(_block_table(_PAGE, _PAGE), _PAGE, _PAGE, _NUM_BLOCKS, pages)
    with pytest.raises(NotImplementedError, match="holds manager blocks"):
        kv_page_runs(_block_table(_BLOCK, _BLOCK), _BLOCK, _PAGE, _NUM_BLOCKS, pages)
    with pytest.raises(NotImplementedError, match="maps manager blocks to 34"):
        kv_page_runs(_block_table(2 * _BLOCK), _BLOCK, _PAGE, _NUM_BLOCKS, pages)
    with pytest.raises(NotImplementedError, match="pool holds"):
        kv_page_runs(_block_table(), _BLOCK, _PAGE, _NUM_BLOCKS, pages - _RUNS)
    layout = BlockMajorPoolLayout(_NUM_BLOCKS, 4, 2 * _RUNS, {})
    with pytest.raises(NotImplementedError, match="block-major pool splits"):
        kv_page_runs(_block_table(), _BLOCK, _PAGE, _NUM_BLOCKS, 4 * pages, layout)
    busy = _block_table()
    busy.append_row([5], 3)
    with pytest.raises(NotImplementedError, match="probe row is in use"):
        kv_page_runs(busy, _BLOCK, _PAGE, _NUM_BLOCKS, pages)
    # An expansion that strides a manager block's pages across the pool.
    strided = _block_table()

    def append_strided(block_ids, row_idx):
        ids = np.asarray(block_ids)[:, None] + _NUM_BLOCKS * np.arange(_RUNS)
        BlockTable.append_row(strided, ids.reshape(-1).tolist(), row_idx)

    monkeypatch.setattr(strided, "append_row", append_strided)
    with pytest.raises(NotImplementedError, match="map to kernel pages"):
        kv_page_runs(strided, _BLOCK, _PAGE, _NUM_BLOCKS, pages)


def _batched_impl(**attrs):
    impl = object.__new__(adapter.PallasBatchedRPAAttentionBackendImpl)
    impl._pool_is_seq_along_lane = True
    impl.head_size = 256
    impl.sliding_window = None
    impl.kv_sharing_target_layer_name = None
    impl.kv_run_pages = None
    for key, value in attrs.items():
        setattr(impl, key, value)
    return impl


def _binding(
    monkeypatch,
    impls,
    *,
    pool_shape=(_NUM_BLOCKS * _RUNS, 1),
    bm_layout=None,
    mamba=False,
    empty=False,
):
    """`bind()` runs `bind_kv_page_runs` on one attention group of `impls`
    (none if empty), after a GDN group when `mamba` is set and a layerless
    group when `empty` is set."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

    groups, tables, kernel_pages, caches = [], [], {}, {}
    if mamba:
        # State tensors per layer, and a table of whole manager blocks.
        gdn = "model.layers.0.linear_attn"
        spec = MambaSpec(block_size=_BLOCK, shapes=((4, 64),), dtypes=(torch.float32,))
        groups.append(KVCacheGroup.from_layers({gdn: MambaManager.layer_config(spec)}))
        tables.append(_block_table(kernel_block_size=_BLOCK))
        kernel_pages[0] = _BLOCK
        caches[gdn] = [torch.empty((_NUM_BLOCKS, 4, 64))]
    if empty:
        # Projected pipeline stages can carry a layerless group with no kernel
        # page size and no pool.
        groups.append(
            KVCacheGroup(
                kv_cache_specs={},
                manager_config=FullAttentionManager.config(),
                block_size=_BLOCK,
                unprojected_specs=(
                    AttentionSpec(
                        block_size=_BLOCK,
                        num_kv_heads=1,
                        head_size=256,
                        dtype=torch.bfloat16,
                    ),
                ),
            )
        )
        tables.append(_block_table())
    if impls:
        spec = AttentionSpec(
            block_size=_BLOCK, num_kv_heads=1, head_size=256, dtype=torch.bfloat16
        )
        kernel_pages[len(groups)] = _PAGE
        groups.append(
            KVCacheGroup.from_layers(
                dict.fromkeys(impls, FullAttentionManager.layer_config(spec))
            )
        )
        tables.append(_block_table())
        caches.update(dict.fromkeys(impls, torch.empty(pool_shape, dtype=torch.uint8)))
    rebuilt = []
    runner = SimpleNamespace(
        vllm_config=None,
        input_batch=SimpleNamespace(block_table=tables),
        _initialize_attention_kernels=lambda force: rebuilt.append(force),
    )
    layers = {name: SimpleNamespace(impl=impl) for name, impl in impls.items()}
    monkeypatch.setattr(page_runs, "get_layers_from_vllm_config", lambda *_: layers)
    config = SimpleNamespace(num_blocks=_NUM_BLOCKS, kv_cache_groups=groups)
    materialized = SimpleNamespace(bm_pool_layout=bm_layout, kv_caches=caches)

    def bind():
        page_runs.bind_kv_page_runs(runner, config, kernel_pages, materialized)

    return bind, rebuilt


def test_binding_hands_every_attention_layer_its_runs(monkeypatch):
    impls = {
        "model.layers.3.attn": _batched_impl(),
        "mtp.layers.0.attn": _batched_impl(),
    }
    bind, rebuilt = _binding(monkeypatch, impls)
    bind()
    assert [impl.kv_run_pages for impl in impls.values()] == [_RUNS, _RUNS]
    # The custom ops are rebuilt with the runs.
    assert rebuilt == [True]


def test_binding_skips_mamba_groups(monkeypatch):
    # A hybrid pool: the GDN group (gid 0) holds no pages to copy in runs.
    impl = _batched_impl()
    bind, rebuilt = _binding(monkeypatch, {"model.layers.3.attn": impl}, mamba=True)
    bind()
    assert impl.kv_run_pages == _RUNS
    assert rebuilt == [True]
    # Without attention groups there is nothing to copy runs for.
    bind, rebuilt = _binding(monkeypatch, {}, mamba=True)
    with pytest.raises(NotImplementedError, match="no attention layer"):
        bind()
    assert not rebuilt


def test_binding_skips_empty_groups(monkeypatch):
    # Layerless projected groups have no pool or kernel page size to bind.
    impl = _batched_impl()
    bind, rebuilt = _binding(
        monkeypatch, {"model.layers.3.attn": impl}, mamba=True, empty=True
    )
    bind()
    assert impl.kv_run_pages == _RUNS
    assert rebuilt == [True]
    bind, rebuilt = _binding(monkeypatch, {}, empty=True)
    with pytest.raises(NotImplementedError, match="no attention layer"):
        bind()
    assert not rebuilt


@pytest.mark.parametrize(
    ("impl", "kwargs", "match"),
    [
        (SimpleNamespace(), {}, "does not run the batched RPA kernel"),
        (_batched_impl(_pool_is_seq_along_lane=False), {}, "SEQ_ALONG_LANE"),
        (_batched_impl(head_size=64), {}, "head size other than 64"),
        (_batched_impl(sliding_window=1024), {}, "no sliding window"),
        (_batched_impl(kv_sharing_target_layer_name="a"), {}, "its own KV cache"),
        (
            _batched_impl(),
            {"pool_shape": (_NUM_BLOCKS * _RUNS, 128, 4, 64)},
            "shared packed KV pool",
        ),
    ],
)
def test_binding_refuses_layers_that_would_not_copy_runs(
    monkeypatch, impl, kwargs, match
):
    bind, rebuilt = _binding(monkeypatch, {"model.layers.3.attn": impl}, **kwargs)
    with pytest.raises(NotImplementedError, match=match):
        bind()
    assert not rebuilt


def test_binding_probes_the_block_major_remap(monkeypatch):
    # The merged block-major pool: two regions of 17 kernel pages per block.
    name = "model.layers.3.attn"
    layout = BlockMajorPoolLayout(
        num_blocks=_NUM_BLOCKS, num_pools=2, split=_RUNS, pool_index_by_layer={name: 1}
    )
    impl = _batched_impl()
    bind, rebuilt = _binding(
        monkeypatch,
        {name: impl},
        pool_shape=(_NUM_BLOCKS, layout.rows_per_block, 1),
        bm_layout=layout,
    )
    bind()
    assert impl.kv_run_pages == _RUNS
    assert rebuilt == [True]
    # A merged pool that splits manager blocks differently is refused.
    other = dataclasses.replace(layout, split=_RUNS + 1)
    bind, rebuilt = _binding(
        monkeypatch,
        {name: _batched_impl()},
        pool_shape=(_NUM_BLOCKS, other.rows_per_block, 1),
        bm_layout=other,
    )
    with pytest.raises(NotImplementedError, match="block-major pool splits"):
        bind()
    assert not rebuilt


def test_kv_cache_refuses_page_runs_on_an_adapter_owned_cache(monkeypatch):
    turn_on(monkeypatch, batched_rpa_kv_page_runs=True)
    manager = KVCacheManager(SimpleNamespace(_unified_kv_layout=True))
    manager.model_adapter = SimpleNamespace()
    with pytest.raises(NotImplementedError, match="adapter owns its KV cache"):
        manager.initialize_kv_cache(SimpleNamespace(num_blocks=_NUM_BLOCKS))


def _startup_config(*, pcp=1, dcp=1, model=True):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        ),
        model_config=SimpleNamespace() if model else None,
    )


@pytest.mark.parametrize(
    ("kwargs", "config", "unified", "match"),
    [
        ({"batched_backend": False}, {}, True, "attention-backend CUSTOM"),
        ({"seq_along_lane": False}, {}, True, "VLLM_KV_CACHE_LAYOUT=HND"),
        ({}, {"pcp": 2}, True, "no context parallelism"),
        ({}, {"dcp": 2}, True, "no context parallelism"),
        ({}, {}, False, "the unified KV layout"),
    ],
)
def test_startup_refuses_configs_without_page_runs(
    monkeypatch, kwargs, config, unified, match
):
    from vllm_torchtpu.platforms import tpu_platform

    monkeypatch.setattr(tpu_platform, "unified_kv_layout_enabled", lambda _: unified)
    flags = {"batched_backend": True, "seq_along_lane": True, **kwargs}
    with pytest.raises(NotImplementedError, match=match):
        tpu_platform._validate_kv_page_runs_config(_startup_config(**config), **flags)


def test_startup_refuses_page_runs_without_a_batched_rpa_kernel_module(monkeypatch):
    """Main's batched RPA kernel copies one page per DMA, so the feature
    needs a model directory's kernel module before the KV cache is built."""
    from vllm_torchtpu.platforms import tpu_platform

    monkeypatch.setattr(tpu_platform, "unified_kv_layout_enabled", lambda _: True)
    turn_on(monkeypatch, batched_rpa_kv_page_runs=True)
    with pytest.raises(NotImplementedError, match="batched_rpa_kernel_module"):
        tpu_platform._validate_kv_page_runs_config(
            _startup_config(), batched_backend=True, seq_along_lane=True
        )


def test_startup_accepts_the_served_config(monkeypatch):
    from vllm_torchtpu.platforms import tpu_platform

    monkeypatch.setattr(tpu_platform, "unified_kv_layout_enabled", lambda _: True)
    # Only the module's name is read at start-up.
    turn_on(
        monkeypatch,
        batched_rpa_kernel_module="_batched_rpa_page_runs_stub",
        batched_rpa_kv_page_runs=True,
    )
    tpu_platform._validate_kv_page_runs_config(
        _startup_config(), batched_backend=True, seq_along_lane=True
    )


def test_kernel_entry_binds_page_runs(monkeypatch):
    seen = {}

    def capture(*args, rpa_func, **kwargs):
        seen["rpa_func"] = rpa_func

    monkeypatch.setattr(adapter, "_pallas_rpa_kernel_impl", capture)
    call = functools.partial(
        adapter._pallas_rpa_kernel_batched,
        *([None] * 12),
        mesh=None,
        sliding_window=None,
        skip_kv_update=False,
        kv_layout=_LANE,
    )
    call()
    assert seen["rpa_func"] is adapter.ragged_paged_attention_batched
    # Main's batched RPA kernel copies one page per DMA.
    with pytest.raises(NotImplementedError, match="batched_rpa_kernel_module"):
        call(kv_run_pages=_RUNS)
    # A batched RPA kernel module builds the call that copies the runs.
    module = types.ModuleType("_batched_rpa_page_runs_stub")
    module.build_rpa_func = lambda *args, **kwargs: ("built", args, kwargs)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # The entry runs the module the layer was built with, bound like its flags.
    call(kv_run_pages=_RUNS, rpa_kernel_module=module.__name__)
    assert seen["rpa_func"] == ("built", (1,), {"kv_run_pages": _RUNS})


def test_build_rpa_kernel_binds_kv_run_pages(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.attention import AttentionConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        set_vllm_model_wrapper_context,
    )

    captured = []

    class FakeOp:
        def register_fake(self, _fake_impl):
            pass

    def fake_jax_op(_name, wrapped_fn, **_kwargs):
        captured.append(wrapped_fn)
        return FakeOp()

    monkeypatch.setattr(adapter.PallasAttentionBackendImpl, "_kernel_registry", {})
    # One mesh for every layer, as in serving: only the key tells kernels apart.
    kernel_mesh = (object(), object(), None)
    monkeypatch.setattr(
        adapter.PallasAttentionBackendImpl,
        "_select_kernel_mesh",
        staticmethod(lambda _mesh, _pcp: kernel_mesh),
    )
    monkeypatch.setattr(adapter.pallas, "jax_op", fake_jax_op)
    mesh = SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.CUSTOM),
    )
    # HND (SEQ_ALONG_LANE pages), set on the config so that neither
    # VLLM_KV_CACHE_LAYOUT nor vLLM's env cache picks the layout.
    config.cache_config.kv_cache_layout = "LBHNC"

    def impl():
        with set_current_vllm_config(config):
            layer = adapter.PallasBatchedRPAAttentionBackendImpl(
                num_heads=2,
                head_size=128,
                scale=1.0,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="bfloat16",
            )
        layer.decode_query_size = 4
        return layer

    def build(layer):
        with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
            layer._build_rpa_kernel(None, None, None)
        return captured[-1].keywords

    plain, runs = impl(), impl()
    assert runs.kv_layout is _LANE
    runs.set_kv_run_pages(_RUNS)
    assert "kv_run_pages" not in build(plain)
    assert build(runs)["kv_run_pages"] == _RUNS
    # Layers with and without runs get separate kernels.
    assert len(captured) == 2
    # Runs set after a layer's first build reach its rebuilt kernel, as when
    # the KV cache setup binds them after load_model built the kernels.
    with set_vllm_model_wrapper_context(mesh=mesh, vllm_config=None):
        without = plain._build_rpa_kernel(None, None, None)
        with_runs = runs._build_rpa_kernel(None, None, None)
        plain.set_kv_run_pages(_RUNS)
        assert plain._build_rpa_kernel(None, None, None) is with_runs
    assert with_runs is not without

    def one_page_per_dma(
        *args,
        mesh,
        sliding_window,
        sm_scale,
        soft_cap,
        q_scale,
        k_scale,
        v_scale,
        skip_kv_update,
        use_causal_mask,
        kv_layout,
        decode_query_size=1,
    ):
        raise AssertionError("not called")

    other = impl()
    other.set_kv_run_pages(_RUNS)
    other._kernel_entry = one_page_per_dma
    other._kernel_op_prefix = "pallas::rpa_kernel_one_page_per_dma"
    with pytest.raises(NotImplementedError, match="one page per DMA"):
        build(other)
