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
"""Deviceless duck-typed tensor fakes for the Raiden pool-manifest tests.

Moved out of tpu_connector_v2_test_utils.py so that collecting the live
Raiden tests no longer imports the TPUConnectorV2 cluster at module scope.
FakeStorage and FakeTensor move as a pair: FakeTensor's default constructor
builds a FakeStorage, and FakeStorage._next_ptr is mutable class state that
must exist exactly once (two copies would hand out colliding data_ptr()
values and silently weaken the dead-storage check).
"""

import types


class FakeStorage:
    """Duck-typed untyped_storage() stand-in with a unique data pointer."""

    _next_ptr = 0x1000

    def __init__(self):
        FakeStorage._next_ptr += 0x100000000
        self._ptr = FakeStorage._next_ptr

    def data_ptr(self):
        return self._ptr


class FakeTensor:
    """Duck-typed tensor for pool-manifest tests (no torch required)."""

    def __init__(
        self,
        shape,
        element_size,
        dtype="torch.fake",
        storage=None,
        storage_offset_elems=0,
    ):
        self.shape = tuple(shape)
        self._element_size = int(element_size)
        self.dtype = dtype
        self._storage = storage if storage is not None else FakeStorage()
        self._storage_offset = int(storage_offset_elems)
        numel = 1
        for dim in self.shape:
            numel *= dim
        self.nbytes = numel * self._element_size

    def element_size(self):
        return self._element_size

    def untyped_storage(self):
        return self._storage

    def storage_offset(self):
        return self._storage_offset


KIMI_KV_ITEMSIZE = {"bfloat16": 2, "float8_e4m3fn": 1}


def kimi_pool_manifest(heads, pool=None, kv_dtype="bfloat16"):
    """The stock full K3 unified pool for a local KDA head count.

    ``kv_dtype`` is the pool's attention KV dtype. The KDA state regions are
    sized the same for either: conv stays bf16 and SSM stays f32.
    """
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout

    state_shape = ((3, 3, heads, 128), (heads, 128, 128))
    layout = derive_pooled_gdn_state_layout(
        ssm_bytes=heads * 128 * 128 * 4,
        conv_bytes=3 * 3 * heads * 128 * 4,
        token_bytes=2560,
    )
    rows = layout.required_tokens
    if pool is None:
        itemsize = KIMI_KV_ITEMSIZE[kv_dtype]
        pool = FakeTensor(
            (4, rows, 4 // itemsize, 640), itemsize, dtype=f"torch.{kv_dtype}"
        )
    packing = pool.shape[2]
    state_layer, fa_layer = "model.layers.1.kda", "model.layers.4.attn"
    groups = [
        types.SimpleNamespace(
            layer_names=[state_layer],
            kv_cache_spec=types.SimpleNamespace(
                shapes=state_shape,
                dtypes=("torch.float32", "torch.float32"),
                page_size_bytes=rows * 2560,
            ),
        ),
        types.SimpleNamespace(
            layer_names=[fa_layer],
            kv_cache_spec=types.SimpleNamespace(
                block_size=rows * packing, page_size_bytes=rows * 2560
            ),
        ),
    ]
    return rpm.build_kimi_k3_pool_manifest(
        named_kv_caches={state_layer: [pool], fa_layer: pool},
        kv_cache_groups=groups,
        raw_tensors=[pool],
        mamba_group_ordinal_by_layer={state_layer: 0},
    )


def glm_named_kv_caches(
    *,
    num_blocks=16,
    block_size_tokens=1024,
    nope_shape=None,
    rope_shape=None,
    idx_shape=None,
):
    """Named per-layer caches shaped like a GLM-5.2 materialization.

    Each MLA layer holds a (nope, rope) uint8 tensor pair and
    one  uint8 DSA indexer cache. Nope packs one token per
    [packing, width] row, rope packs `packing` tokens per row.
    """
    nope_shape = nope_shape or (num_blocks, block_size_tokens, 4, 128)
    rope_shape = rope_shape or (num_blocks, block_size_tokens // 4, 4, 128)
    idx_shape = idx_shape or (num_blocks, block_size_tokens // 4, 4, 256)
    named = {
        f"model.layers.{idx}.self_attn.mla_attn": (
            FakeTensor(nope_shape, 1, dtype="torch.uint8"),
            FakeTensor(rope_shape, 1, dtype="torch.uint8"),
        )
        for idx in range(2)
    }
    named["model.layers.0.self_attn.indexer"] = FakeTensor(
        idx_shape, 1, dtype="torch.uint8"
    )
    return named


# DSv4 page geometry, mirroring _allocate_ds_v4_kv_caches: a CSA layer pages
# 1024 tokens at compress_ratio 4, and VllmDeepseekV4SWACache._swa_block_size
# gives 1024 // 4 // 2 = 128 so the SWA page lands on the same byte size as the
# CSA NoPE page it overlays.
DSV4_CSA_BLOCK_TOKENS = 1024
DSV4_CSA_COMPRESS_RATIO = 4
DSV4_SWA_BLOCK_TOKENS = DSV4_CSA_BLOCK_TOKENS // DSV4_CSA_COMPRESS_RATIO // 2


def dsv4_mla_spec(*, block_size, head_size, tokens_per_state):
    """A DSv4 compressed-KV layer spec. torch and vLLM are imported in these
    builders rather than at module scope so the fake-tensor helpers above stay
    importable without them."""
    import torch
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=torch.uint8,
        tokens_per_state=tokens_per_state,
        alignment=None,
    )


def dsv4_swa_spec(*, block_size, sliding_window, head_size=1024):
    """A DSv4 sliding-window layer spec."""
    import torch
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    return SlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=torch.uint8,
        sliding_window=sliding_window,
        alignment=None,
    )


def uniform_type_group(layer_names, spec):
    """A cache group as a worker sees it: one spec per layer under vLLM's
    uniform-type wrapper, which `generate_scheduler_kv_cache_config` strips
    for the scheduler."""
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec, UniformTypeKVCacheSpecs

    wrapper = UniformTypeKVCacheSpecs.from_specs(dict.fromkeys(layer_names, spec))
    assert wrapper is not None
    return KVCacheGroupSpec(layer_names=list(layer_names), kv_cache_spec=wrapper)


def dsv4_kv_cache_groups():
    """The three real DSv4 attention groups: CSA, indexer, then SWA.

    Page sizes differ per group by design, so no single connector-wide page
    size can validate all three.
    """
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    def mla(head_size):
        return dsv4_mla_spec(
            block_size=DSV4_CSA_BLOCK_TOKENS,
            head_size=head_size,
            tokens_per_state=DSV4_CSA_COMPRESS_RATIO,
        )

    return [
        KVCacheGroupSpec(
            layer_names=["model.layers.0.self_attn"], kv_cache_spec=mla(1024)
        ),
        KVCacheGroupSpec(
            layer_names=["model.layers.0.self_attn.indexer"], kv_cache_spec=mla(256)
        ),
        KVCacheGroupSpec(
            layer_names=["model.layers.1.self_attn"],
            kv_cache_spec=dsv4_swa_spec(
                block_size=DSV4_SWA_BLOCK_TOKENS, sliding_window=512
            ),
        ),
    ]


def dsv4_materialization(*, num_blocks=16, tokens_per_page=256):
    """A DSv4 materialization with the runner's overlay plan applied.

    Two CSA layers, two indexer layers, one HCA layer, two SWA layers and the
    four compressor state caches. Every SWA and state cache aliases an
    already-allocated array, so the returned caches exercise the
    block-ID-disjoint aliasing DSv4 admission has to describe.

    Returns `(named_kv_caches, kv_cache_groups)`.
    """
    tokens = int(tokens_per_page)

    def cache(rows, width):
        return FakeTensor((num_blocks, rows, 4, width), 1, dtype="torch.uint8")

    def words(rows):
        return FakeTensor((num_blocks, rows, 128), 4, dtype="torch.int32")

    # CSA NoPE and RoPE are int32 word rows, like `_initialize_ds_v4_kv_cache`
    # allocates them; everything overlaid on NoPE inherits that.
    csa_nope = [words(tokens) for _ in range(2)]
    csa_rope = [words(tokens // 4) for _ in range(2)]
    indexer = [cache(33, 256) for _ in range(2)]
    hca = cache(tokens * 2, 128)

    csa_names = [f"model.layers.{i}.self_attn.attn" for i in range(2)]
    idx_names = [f"model.layers.{i}.self_attn.attn.indexer.k_cache" for i in range(2)]
    hca_name = "model.layers.2.self_attn.attn"
    swa_names = [f"model.layers.{i}.self_attn.swa_cache" for i in range(2)]

    named = {}
    for name, nope, rope in zip(csa_names, csa_nope, csa_rope):
        named[name] = (nope, rope)
    for name, array in zip(idx_names, indexer):
        named[name] = array
    named[hca_name] = hca
    # SWA overlays the CSA NoPE arrays by position within its cache group.
    for name, host in zip(swa_names, csa_nope):
        named[name] = host

    csa_state = [f"{name}.compressor.state_cache" for name in csa_names]
    idx_state = [
        f"model.layers.{i}.self_attn.attn.indexer.compressor.state_cache"
        for i in range(2)
    ]
    hca_state = f"{hca_name}.compressor.state_cache"
    # CSA/indexer states share their own compressed-KV array; the HCA state is
    # far too big for the HCA page, so it overlays a CSA NoPE array instead.
    for name, host in zip(csa_state, csa_nope):
        named[name] = (host, csa_rope[csa_nope.index(host)])
    for name, host in zip(idx_state, indexer):
        named[name] = host
    named[hca_state] = csa_nope[0]

    import torch

    from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
        deepseek_v4_compressor,
    )

    csa_spec = dsv4_mla_spec(block_size=tokens * 4, head_size=1024, tokens_per_state=4)
    idx_spec = dsv4_mla_spec(block_size=tokens * 4, head_size=256, tokens_per_state=4)
    hca_spec = dsv4_mla_spec(block_size=tokens, head_size=1024, tokens_per_state=1)
    # SWA keeps raw latents, so its page holds an eighth of the CSA group's
    # tokens at the same byte size, and it pages at that smaller size.
    swa_spec = dsv4_swa_spec(block_size=tokens // 2, sliding_window=tokens // 2)
    # Each state role has its own window, so vLLM puts it in its own group;
    # the HCA state is run-local (`RunLocalStateSpec`).
    csa_state_spec = dsv4_swa_spec(
        block_size=tokens * 4, head_size=1024, sliding_window=tokens * 4
    )
    idx_state_spec = dsv4_swa_spec(
        block_size=tokens * 4, head_size=256, sliding_window=tokens * 4
    )
    hca_state_spec = deepseek_v4_compressor.RunLocalStateSpec(
        block_size=tokens,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=tokens,
        alignment=None,
    )
    groups = [
        uniform_type_group(csa_names, csa_spec),
        uniform_type_group(idx_names, idx_spec),
        uniform_type_group([hca_name], hca_spec),
        uniform_type_group(swa_names, swa_spec),
        uniform_type_group(csa_state, csa_state_spec),
        uniform_type_group(idx_state, idx_state_spec),
        uniform_type_group([hca_state], hca_state_spec),
    ]
    return named, groups


# Qwen3.5-397B seq-on-lane FA: 2 KV heads, head_dim 256, fp8.
SOL_PRODUCER_SHAPE = (2048, 4, 64, 4, 128)  # 262,144 tokens = 32 blocks of 8192
SOL_LAYOUT = ((4, 3, 2, 1, 0), ((4, 128), (4, 1)), 8)


def sol_tp8_gdn():
    """TP8 GDN head geometry for seq-on-lane manifest tests."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    return rpm.GdnHeadGeometry(
        local_key_heads=2, local_value_heads=8, key_head_dim=128, value_head_dim=128
    )


def seq_on_lane_manifest(fa_shape, gdn_geometry, *, num_kv_heads, builder):
    """Build a synthetic Qwen3.5 FA + GDN manifest for seq-on-lane tests."""
    fa_name = "model.layers.3.self_attn.attn"
    gdn_name = "model.layers.0.linear_attn"
    tokens = fa_shape[0] * fa_shape[4]
    blocks = tokens // 8192
    conv = FakeTensor((blocks, 3, gdn_geometry.conv_dim), 2, dtype="torch.bfloat16")
    ssm = FakeTensor(
        (blocks, gdn_geometry.local_value_heads, 128, 128), 4, dtype="torch.float32"
    )
    named = {
        fa_name: FakeTensor(fa_shape, 1, dtype="torch.float8_e4m3fn"),
        gdn_name: (conv, ssm),
    }
    groups = (
        types.SimpleNamespace(
            layer_names=(fa_name,),
            kv_cache_spec=types.SimpleNamespace(
                block_size=8192, num_kv_heads=num_kv_heads, head_size=256
            ),
        ),
        types.SimpleNamespace(
            layer_names=(gdn_name,), kv_cache_spec=types.SimpleNamespace()
        ),
    )
    return builder(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=(),
        gdn_geometry=gdn_geometry,
    )


def make_vllm_config(
    *,
    is_producer: bool = True,
    block_size: int = 16,
    enable_prefix_caching: bool = False,
    architecture: str | None = None,
    dp_rank: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    interleave_size: int = 1,
    pp_size: int = 1,
):
    """Build a minimal mock VllmConfig for Raiden connector unit tests."""
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.kv_transfer_config.kv_role = "kv_producer" if is_producer else "kv_consumer"
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.kv_transfer_config.is_kv_producer = is_producer
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    cfg.cache_config.block_size = block_size
    cfg.num_hash_lookahead_tokens = 0
    cfg.cache_config.enable_prefix_caching = enable_prefix_caching
    cfg.model_config.max_model_len = 64
    cfg.model_config.architecture = architecture
    cfg.model_config.hf_config = types.SimpleNamespace(
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
    )
    cfg.model_config.hf_text_config = types.SimpleNamespace(
        linear_attn_config={"num_heads": 96}
    )
    cfg.parallel_config.data_parallel_rank = dp_rank
    cfg.parallel_config.data_parallel_size = dp_size
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.prefill_context_parallel_size = pcp_size
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.cp_kv_cache_interleave_size = interleave_size
    cfg.parallel_config.pipeline_parallel_size = pp_size
    return cfg


def make_raiden_worker(
    *,
    tp_rank: int = 1,
    tp_size: int = 4,
    is_producer: bool = True,
    dp_rank: int = 0,
    dp_size: int = 1,
    pcp_size: int = 1,
    interleave_size: int = 1,
    block_size: int = 16,
    architecture: str | None = None,
    pp_size: int = 1,
    send_completion: bool = False,
    load_failure_policy: str = "recompute",
):
    """Construct a ``TPURaidenConnectorWorker`` without an active TP group."""
    from unittest.mock import patch

    from vllm_torchtpu.distributed.kv_transfer import tpu_connector

    cfg = make_vllm_config(
        is_producer=is_producer,
        block_size=block_size,
        architecture=architecture,
        dp_rank=dp_rank,
        dp_size=dp_size,
        tp_size=tp_size,
        pcp_size=pcp_size,
        interleave_size=interleave_size,
        pp_size=pp_size,
    )
    cfg.additional_config = {"raiden_pd_send_completion": send_completion}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_load_failure_policy = load_failure_policy
    with (
        patch.object(
            tpu_connector, "get_tensor_model_parallel_rank", return_value=tp_rank
        ),
        patch.object(
            tpu_connector, "get_tensor_model_parallel_world_size", return_value=tp_size
        ),
        patch.object(
            tpu_connector.dist_utils, "get_kv_transfer_port", return_value=9100
        ),
    ):
        return tpu_connector.TPURaidenConnectorWorker(cfg)
