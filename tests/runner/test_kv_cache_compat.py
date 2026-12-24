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
from collections.abc import Mapping
from types import SimpleNamespace

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheSpecKind,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu.core import kv_cache_compat as kcc
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu
from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend
from vllm_torchtpu.offload import raiden_store
from vllm_torchtpu.runner.pcp.head_tail_sharding_plan import mla_kv_page_size
from vllm_torchtpu.runner.tpu_pooling import compute_pooling_kv_cache_cap_bytes


def _make_kv_cache_group(
    layer_names: list[str],
    spec_or_specs: KVCacheSpec | Mapping[str, KVCacheSpec],
) -> KVCacheGroupSpec:
    if isinstance(spec_or_specs, Mapping):
        specs_dict = dict(spec_or_specs)
        first_spec = next(iter(specs_dict.values()))
        wrapped = UniformTypeKVCacheSpecs(
            block_size=first_spec.block_size, kv_cache_specs=specs_dict
        )
        return KVCacheGroupSpec(
            layer_names=list(specs_dict.keys()), kv_cache_spec=wrapped
        )
    return KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec_or_specs)


def test_layer_entry_construction_and_predicates():
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    fa_draft = kcc.mark_entry_as_draft(fa)
    swa = kcc.make_sliding_window_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    mla = kcc.make_mla_entry(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    swa_mla = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=128,
    )

    assert kcc.is_full_attention_entry(fa)
    assert kcc.is_exact_full_attention_entry(fa)
    assert not kcc.is_sliding_window_entry(fa)
    assert fa_draft.is_draft is True
    assert fa.is_draft is False

    assert kcc.is_sliding_window_entry(swa)
    assert not kcc.is_full_attention_entry(swa)
    assert kcc.get_sliding_window(swa) == 128

    assert kcc.is_full_attention_entry(mla)
    assert not kcc.is_exact_full_attention_entry(mla)
    assert isinstance(kcc.unwrap_layer_spec(mla), MLAAttentionSpec)

    assert kcc.is_sliding_window_entry(swa_mla)
    assert kcc.get_sliding_window(swa_mla) == 128

    enc = EncoderOnlyAttentionSpec(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    assert kcc.is_encoder_only_spec(enc)
    assert not kcc.is_encoder_only_spec(fa)

    assert kcc.can_layers_share_block_table({"l0": fa, "l1": fa}) is True
    assert kcc.can_layers_share_block_table({"l0": fa, "l1": swa}) is False
    assert kcc.can_layers_share_block_table({}) is False


def test_normalizer_and_pooling_cap_preserve_policy():
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    swa = kcc.make_sliding_window_entry(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    norm = normalize_kv_cache_specs_for_tpu(
        {"l0": fa, "l1": swa},
        torch.bfloat16,
        attention_backend=PallasAttentionBackend,
    )
    assert kcc.is_full_attention_entry(norm["l0"])
    assert kcc.is_sliding_window_entry(norm["l1"])
    assert kcc.get_sliding_window(norm["l1"]) == 128
    assert isinstance(kcc.unwrap_layer_spec(norm["l0"]), AttentionSpec)

    cap = compute_pooling_kv_cache_cap_bytes(
        {"l0": norm["l0"], "l1": norm["l0"]},
        max_model_len=128,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        async_scheduling=False,
        long_prefill_token_threshold=0,
    )
    assert cap is not None and cap > 0


def test_group_page_sizes_and_raiden_helpers(monkeypatch):
    fa = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    per_layer = kcc.unwrap_layer_spec(fa).page_size_bytes
    grp_fa = _make_kv_cache_group(["l0", "l1"], fa)
    assert kcc.group_block_size(grp_fa) == 16
    assert kcc.group_layer_page_size_bytes(grp_fa) == per_layer
    assert kcc.group_spec_kind(grp_fa) is KVCacheSpecKind.FULL_ATTENTION

    fa_wide = kcc.make_full_attention_entry(
        block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )
    wide_per_layer = kcc.unwrap_layer_spec(fa_wide).page_size_bytes
    grp_uniform = _make_kv_cache_group(
        ["u0", "u1"],
        {
            "u0": kcc.make_full_attention_entry(
                block_size=16,
                num_kv_heads=4,
                head_size=128,
                dtype=torch.bfloat16,
                page_size_padded=wide_per_layer,
            ),
            "u1": fa_wide,
        },
    )
    assert len(kcc.group_leaf_specs(grp_uniform)) == 2
    assert kcc.group_layer_page_size_bytes(grp_uniform) == wide_per_layer
    assert set(kcc.group_named_specs(grp_uniform)) == {"u0", "u1"}

    mla = kcc.make_mla_entry(
        block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    mla_pg = kcc.unwrap_layer_spec(mla).page_size_bytes
    grp_mla = _make_kv_cache_group(["m0"], mla)
    cfg_mla = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8 * mla_pg,
                layers=["m0"],
                layer_stride=8 * mla_pg,
                block_stride=mla_pg,
            )
        ],
        kv_cache_groups=[grp_mla],
    )
    assert mla_kv_page_size(cfg_mla) == 16
    assert raiden_store._worker_kv_bytes_per_block(cfg_mla) == mla_pg

    swa_mla = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1024,
        dtype=torch.uint8,
        sliding_window=128,
    )
    grp_swa_mla = _make_kv_cache_group(["s0"], swa_mla)
    cfg_multi = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[grp_mla, grp_swa_mla],
    )
    monkeypatch.setattr(raiden_store, "_all_ranks_leaf_kv_cache_specs", None)
    leaves = raiden_store.record_all_ranks_leaf_kv_cache_specs([cfg_multi])
    assert len(leaves) == 2
    assert raiden_store.has_multi_shapes_kv_caches() is True

    mamba_spec = MambaSpec(
        shapes=((4, 16), (4, 16, 16)),
        dtypes=(torch.float32, torch.float32),
        block_size=16,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        num_speculative_blocks=2,
        num_prefill_checkpoint_blocks=3,
        prefill_checkpoint_alignment=64,
    )
    grp_mamba = _make_kv_cache_group(["g0"], mamba_spec)
    mamba_entry = kcc.group_representative_entry(grp_mamba)
    assert kcc.is_mamba_entry(mamba_entry)
    assert kcc.get_mamba_num_speculative_blocks(mamba_entry) == 2
    assert kcc.get_mamba_num_prefill_checkpoint_blocks(mamba_entry) == 3
    assert kcc.get_mamba_prefill_checkpoint_alignment(mamba_entry) == 64

    dummy_vcfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(max_model_len=128),
    )
    assert kcc.group_max_num_blocks_per_req(grp_fa, dummy_vcfg, 128) == 8
    assert kcc.group_max_num_blocks_per_req(grp_fa, dummy_vcfg) == 8
