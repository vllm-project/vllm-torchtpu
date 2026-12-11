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
"""TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: KVCacheManager allocates one
layer-major stack per MiniMax-M3 MSA cache kind (kv / index / scale) and binds
it to every layer; the drafter's caches stay per layer; flag off unchanged."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)

from tests.runner.test_kv_cache_manager import _attention_layer_mock
from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.models.minimax_m3.attention import (
    MiniMaxM3Cache,
    MiniMaxM3ScaleCache,
    tag_kv_stack_caches,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import kv_cache_manager as kvm
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

NUM_BLOCKS = 4
INDEX_DIM = 128  # folded-scale index pages need a 128-wide row (= block size)
KV_WIDTH = 2 * 128  # [K | V], one DCP KV head


def _names(layer: int) -> tuple[str, str, str]:
    base = f"model.layers.{layer}.self_attn.attn"
    return base, f"{base}.index_cache", f"{base}.scale_cache"


class _Harness:
    """A TPUModelRunner mock over a real KVCacheManager (as
    tests/runner/test_kv_cache_manager.py, with an explicit CPU device config
    so the VllmConfig builds on a CPU host)."""

    def __init__(self):
        vllm_config = VllmConfig(
            model_config=ModelConfig(
                tokenizer_mode="auto",
                trust_remote_code=False,
                seed=0,
                dtype=torch.bfloat16,
            ),
            cache_config=CacheConfig(block_size=128, cache_dtype="auto"),
            scheduler_config=SchedulerConfig(
                max_num_seqs=16, max_model_len=1024, is_encoder_decoder=False
            ),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
            observability_config={},
            additional_config={},
        )
        runner = MagicMock(spec=TPUModelRunner)
        runner.device = torch.device("cpu")
        runner.block_size = 128
        runner.use_spmd = False
        runner.vllm_config = vllm_config
        runner.cache_config = vllm_config.cache_config
        runner.scheduler_config = vllm_config.scheduler_config
        runner.model_config = vllm_config.model_config
        runner.shared_kv_cache_layers = {}
        runner.runner_only_attn_layers = set()
        runner.enforce_eager = False
        runner.speculative_config = None
        runner._mamba_num_blocks = None
        runner._uniform_mamba_layout = False
        runner._unified_kv_layout = False
        runner.kv_cache_raw_tensors = []
        runner.kv_cache_manager = kvm.KVCacheManager(runner)
        runner.initialize_kv_cache = TPUModelRunner.initialize_kv_cache.__get__(runner)
        self.runner = runner


@pytest.fixture
def harness():
    with patch.object(
        TpuPlatform, "_find_non_ssm_backend", return_value=PallasAttentionBackend
    ):
        yield _Harness()


def _build(harness, num_layers, share, tag, drafter=True, shared_region=False):
    """MiniMax-M3 caches of `num_layers` decoder layers as attention.py builds
    them (scale page owners every `share` layers), plus one dense drafter
    layer after them (DSpark: layer ids from num_hidden_layers)."""
    runner = harness.runner
    ctx = runner.vllm_config.compilation_config.static_forward_context
    ctx.clear()
    owners: dict[int, MiniMaxM3Cache] = {}
    attn = []
    with set_current_vllm_config(runner.vllm_config):
        for layer in range(num_layers):
            kv_n, idx_n, sc_n = _names(layer)
            kv = MiniMaxM3Cache(KV_WIDTH, torch.uint8, prefix=kv_n)
            idx = MiniMaxM3Cache(
                INDEX_DIM, torch.uint8, prefix=idx_n, scales_in_page=True
            )
            owner = layer - layer % share
            if owner == layer:
                owners[layer] = MiniMaxM3ScaleCache(1, prefix=sc_n)
            sc = owners[owner]
            if tag:
                tag_kv_stack_caches(kv, idx, sc, layer, share)
            attn.append((kv, idx, sc))
    specs = {
        name: mod.get_kv_cache_spec(runner.vllm_config) for name, mod in ctx.items()
    }
    draft_name = f"model.layers.{num_layers}.self_attn.attn"
    if drafter:
        ctx[draft_name] = _attention_layer_mock()
        specs[draft_name] = FullAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
    tensors = []
    offset = 0
    for name, spec in specs.items():
        page = spec.page_size_bytes
        offset_i = offset
        offset += page * NUM_BLOCKS
        tensors.append(
            KVCacheTensor(
                size=page * NUM_BLOCKS,
                layers=[name],
                layer_stride=page * NUM_BLOCKS,
                block_stride=page,
                offset=offset_i,
            )
        )
    if shared_region:  # layer 1's kv cache in layer 0's kv region
        tensors[3] = KVCacheTensor(
            size=tensors[0].size,
            layers=tensors[3].layers,
            layer_stride=tensors[0].layer_stride,
            block_stride=tensors[0].block_stride,
            offset=0,
        )
    composite = MagicMock()
    composite.kv_cache_specs = specs
    composite.block_size = 128
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=tensors,
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=list(specs), kv_cache_spec=composite)
        ],
    )
    runner.block_table_cpu = torch.zeros((1, 4), dtype=torch.int32)
    runner.kv_caches = []
    bt = MagicMock()
    bt.max_num_blocks_per_req = 4
    bt.get_cpu_tensor.return_value = torch.zeros((1, 4), dtype=torch.int32)
    runner.input_batch = MagicMock()
    runner.input_batch.block_table = [bt]
    return config, attn, draft_name


def _init(harness, config, record=None):
    """initialize_kv_cache; `record`: lists filled with the torch.zeros results
    and the copy_ destinations seen during it."""
    zeros, copy_ = torch.zeros, torch.Tensor.copy_

    def zeros_spy(*args, **kwargs):
        out = zeros(*args, **kwargs)
        record["zeros"].append(out)
        return out

    def copy_spy(self, src, *args, **kwargs):
        record["copy_"].append(self)
        return copy_(self, src, *args, **kwargs)

    with (
        patch.object(kvm, "AttentionMetadataBuilder", MagicMock()),
        patch.object(kvm, "has_kv_transfer_group", return_value=False),
    ):
        if record is None:
            harness.runner.initialize_kv_cache(config)
        else:
            with (
                patch.object(torch, "zeros", zeros_spy),
                patch.object(torch.Tensor, "copy_", copy_spy),
            ):
                harness.runner.initialize_kv_cache(config)
    ctx = harness.runner.vllm_config.compilation_config.static_forward_context
    return {name: mod.kv_cache for name, mod in ctx.items()}


def _bound_order(caches):
    """runner.kv_caches as tpu_bind_kv_cache orders it (layer index, name)."""
    from vllm.v1.worker.utils import extract_layer_index

    names = sorted(caches, key=lambda n: (extract_layer_index(n), n))
    return [caches[n] for n in names]


@pytest.mark.parametrize("num_layers,share", [(8, 4), (6, 2), (4, 1)])
def test_kv_stack_allocation_and_bind(harness, monkeypatch, num_layers, share):
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", True, raising=False
    )
    config, attn, draft_name = _build(harness, num_layers, share, tag=True)
    record = {"zeros": [], "copy_": []}
    caches = _init(harness, config, record)
    kv, idx, sc = attn[0][0].kv_cache, attn[0][1].kv_cache, attn[0][2].kv_cache
    page = {
        k: m.kv_cache_shape(NUM_BLOCKS) for k, m in zip(("kv", "idx", "sc"), attn[0])
    }
    # Shapes: [L, NB, S/8, 4, W], [L, NB, S/8 + 1, 4, D], [ceil(L / share), NB, R, 128].
    assert (
        kv.shape
        == (num_layers, NUM_BLOCKS, 16, 4, KV_WIDTH)
        == (num_layers, *page["kv"])
    )
    assert (
        idx.shape
        == (num_layers, NUM_BLOCKS, 17, 4, INDEX_DIM)
        == (num_layers, *page["idx"])
    )
    assert sc.shape == (num_layers // share, *page["sc"])
    assert (kv.dtype, idx.dtype, sc.dtype) == (torch.uint8, torch.uint8, torch.float32)
    # Every layer binds the stack itself (same tensor object, same storage).
    for layer, (k, i, s) in enumerate(attn):
        assert k.kv_cache is kv and i.kv_cache is idx and s.kv_cache is sc
        assert k.kv_stack == ("kv", layer, 1) and i.kv_stack == ("index", layer, 1)
        # Scale row = layer // share; non-owners alias the owner's module.
        assert s.kv_stack == ("scale", layer // share, share)
        assert s is attn[layer - layer % share][2]
    assert len({t.untyped_storage().data_ptr() for t in (kv, idx, sc)}) == 3
    # The drafter's cache stays per layer, outside the stacks.
    draft = caches[draft_name]
    assert draft.shape[0] == NUM_BLOCKS
    assert draft.untyped_storage().data_ptr() not in {
        t.untyped_storage().data_ptr() for t in (kv, idx, sc)
    }
    # runner.kv_caches keeps the per-layer order (layer index, then name).
    assert len(harness.runner.kv_caches) == len(caches)
    assert all(a is b for a, b in zip(harness.runner.kv_caches, _bound_order(caches)))
    # Fresh allocations: torch.zeros results, not views, no copy_ into them.
    for stack in (kv, idx, sc):
        assert any(stack is z for z in record["zeros"])
        assert stack._base is None and stack.storage_offset() == 0
        assert stack.untyped_storage().nbytes() == stack.numel() * stack.element_size()
        assert stack.is_contiguous() and not stack.any()
    stack_ptrs = {t.untyped_storage().data_ptr() for t in (kv, idx, sc)}
    assert not [
        t for t in record["copy_"] if t.untyped_storage().data_ptr() in stack_ptrs
    ]


def test_kv_stack_same_bytes_as_per_layer(harness, monkeypatch):
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", False, raising=False
    )
    config, _, _ = _build(harness, 8, 4, tag=True)
    off = _init(harness, config)
    off_bytes = sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in off.values()
        }.values()
    )
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", True, raising=False
    )
    config, _, _ = _build(harness, 8, 4, tag=True)
    on = _init(harness, config)
    on_bytes = sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in on.values()
        }.values()
    )
    assert on_bytes == off_bytes


@pytest.mark.parametrize("tag", [False, True])
def test_flag_off_unchanged(harness, monkeypatch, tag):
    """Flag off: one [NB, ...] cache per layer and kind, tags ignored."""
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", False, raising=False
    )
    config, attn, _ = _build(harness, 8, 4, tag=tag)
    caches = _init(harness, config)
    ptrs = [t.untyped_storage().data_ptr() for t in caches.values()]
    assert len(set(ptrs)) == len(ptrs) == 8 * 2 + 2 + 1
    for name, t in caches.items():
        assert t.shape[0] == NUM_BLOCKS, name
    for layer, (k, i, s) in enumerate(attn):
        assert k.kv_cache.shape == k.kv_cache_shape(NUM_BLOCKS)
        assert i.kv_cache.shape == i.kv_cache_shape(NUM_BLOCKS)
        assert s.kv_cache.shape == s.kv_cache_shape(NUM_BLOCKS)
    assert list(caches) == list(config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs)
    assert all(a is b for a, b in zip(harness.runner.kv_caches, _bound_order(caches)))


def test_kv_stack_refuses_shared_regions(harness, monkeypatch):
    """Two layers' kv caches in one native region (HMA array sharing): a
    stack would take more HBM than today, so it is refused."""
    monkeypatch.setattr(
        envs, "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK", True, raising=False
    )
    config, _, _ = _build(harness, 4, 1, tag=True, drafter=False, shared_region=True)
    with pytest.raises(NotImplementedError, match="share a native region"):
        _init(harness, config)


def test_allocate_layer_kv_stacks_validates_rows():
    geo = ((2, 3), torch.uint8)

    def entry(kind, row, share=1, region=None):
        return (kind, row, share, *geo, region or (kind, row))

    good = {
        "kv0": entry("kv", 0),
        "kv1": entry("kv", 1),
        "i0": entry("index", 0),
        "i1": entry("index", 1),
        "s0": entry("scale", 0, 2),
    }
    out = kvm.allocate_layer_kv_stacks(good, "cpu")
    assert out["kv0"] is out["kv1"] and out["kv0"].shape == (2, 2, 3)
    assert out["s0"].shape == (1, 2, 3)
    with pytest.raises(ValueError, match="not 0..1"):
        kvm.allocate_layer_kv_stacks({**good, "kv1": entry("kv", 2)}, "cpu")
    with pytest.raises(ValueError, match="both claim"):
        kvm.allocate_layer_kv_stacks({**good, "kv1": entry("kv", 0)}, "cpu")
    with pytest.raises(ValueError, match="rows"):
        kvm.allocate_layer_kv_stacks({**good, "s0": entry("scale", 0, 1)}, "cpu")
    with pytest.raises(ValueError, match="expected kv, index and scale"):
        kvm.allocate_layer_kv_stacks({"kv0": entry("kv", 0)}, "cpu")
