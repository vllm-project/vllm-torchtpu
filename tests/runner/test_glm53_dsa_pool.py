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
"""CPU tests for the GLM-5.3 dsa unified pool: one layout helper, every reader.

Every consumer of the dsa pool bytes (block sizing, the spec normalizer, vLLM
planning, the materializer, the sparse MLA cache specs, the KDA state layout,
the Index-K layout and the pipeline stages) must agree with
`glm53_dsa_pool_layout`; these tests fail if any of them drifts.
"""

from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.distributed.utils import get_pp_indices
from vllm.v1.core.kv_cache_planning import (
    _project_kv_cache_groups_to_worker,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.gdn_pool_layout import pooled_gdn_conv_state_bytes
from vllm_torchtpu.glm53_dsa_pool_layout import (
    ROW_BYTES,
    glm53_dsa_block_size,
    glm53_dsa_enabled,
    glm53_dsa_layout_for_config,
    glm53_dsa_pool_layout,
    tail_ring_size,
)
from vllm_torchtpu.kernels.glm53_dsa import kpool, selection
from vllm_torchtpu.kv_cache_materializer import materialize_glm53_dsa_pool
from vllm_torchtpu.kv_cache_spec_normalizer import normalize_kv_cache_specs_for_tpu
from vllm_torchtpu.layers.adapter.attention import PallasMLAttentionBackend
from vllm_torchtpu.layers.adapter.custom_ops.glm53_dsa_indexer_op import index_k_layout
from vllm_torchtpu.layers.adapter.custom_ops.glm53_kda_tpu import (
    glm53_kda_pool_state_layout,
    glm53_kda_state_dtype,
    glm53_kda_state_shape,
)
from vllm_torchtpu.platforms import tpu_block_size_utils
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

TP8 = dict(kda_local_heads=8, kda_head_dim=128, kda_conv_kernel_size=4)


def _layout(num_spec=3, **kw):
    args = dict(TP8, block_size=1024, num_speculative_tokens=num_spec)
    args.update(kw)
    return glm53_dsa_pool_layout(**args)


def test_tp8_page_geometry():
    lay = _layout(num_spec=3)
    # NoPE: no rope owner, only the latent (main) and Index-K/ring (aux).
    assert (lay.main_rows, lay.aux_rows) == (1024, 74)
    assert (lay.index_k_rows, lay.ring_row0, lay.ring_size) == (66, 66, 8)
    assert lay.index_k_records == 256
    assert lay.page_rows == 1098 and lay.page_bytes == 562_176
    assert lay.main_bytes + lay.aux_bytes == lay.page_bytes
    assert set(lay.owner_shapes(1)) == {"main", "aux"}
    assert lay.kda_ssm_bytes == 524_288 and lay.kda_conv_bytes == 36_864
    assert lay.kda_conv_rows == 72 <= lay.aux_rows
    # Without MTP the ring is one pool and the conv state sets the aux rows.
    lay0 = _layout(num_spec=0)
    assert lay0.ring_size == 4 and lay0.aux_rows == 72 and lay0.page_bytes == 561_152


def test_tp4_doubles_the_block():
    assert glm53_dsa_block_size(16, 128) == 2048
    assert glm53_dsa_block_size(8, 128) == 1024
    lay = glm53_dsa_pool_layout(
        block_size=2048, kda_local_heads=16, kda_head_dim=128, kda_conv_kernel_size=4
    )
    assert lay.main_rows == 2048 and lay.index_k_rows == 132
    assert lay.aux_rows == max(132 + lay.ring_size, lay.kda_conv_rows) == 144


@pytest.mark.parametrize("num_spec", range(13))
def test_ring_sizing_matches_upstream(num_spec):
    ring = tail_ring_size(4, num_spec)
    pools = -(-(4 + num_spec) // 4)
    assert ring == 4 * (1 << (pools - 1).bit_length())
    assert ring >= 4 + num_spec
    assert ring == kpool.tail_ring_size(4, num_spec)
    lay = _layout(num_spec=num_spec)
    # The ring starts right after the Index-K records and never overlaps them.
    assert lay.ring_row0 == -(-lay.index_k_records * 132 // ROW_BYTES)
    assert lay.ring_row0 >= lay.index_k_rows
    assert lay.ring_row0 + lay.ring_size <= lay.aux_rows


def test_sparse_mla_nope_spec_equals_main_owner():
    lay = _layout()
    nope = PallasMLAttentionBackend.get_sparse_nope_kv_cache_spec(
        37, lay.block_size, 512, torch.float8_e4m3fn
    )
    assert tuple(nope.shape) == lay.owner_shapes(37)["main"]
    assert nope.torch_dtype == torch.uint32


def test_kda_state_layout_matches_pool_layout():
    lay = _layout()
    kda = glm53_kda_pool_state_layout(
        conv_kernel_size=4, local_num_heads=8, head_dim=128, token_bytes=ROW_BYTES
    )
    assert kda.ssm_bytes == lay.kda_ssm_bytes and kda.ssm_tokens == lay.kda_ssm_rows
    assert kda.conv_bytes == lay.kda_conv_bytes
    assert pooled_gdn_conv_state_bytes(kernel_size=4, conv_dim=3 * 8 * 128) == (
        lay.kda_conv_bytes
    )
    conv_shape, ssm_shape = glm53_kda_state_shape(4, 8, 128)
    conv_dtype, ssm_dtype = glm53_kda_state_dtype()
    assert np.prod(ssm_shape) * ssm_dtype.itemsize == lay.kda_ssm_bytes
    assert np.prod(conv_shape) * conv_dtype.itemsize == lay.kda_conv_bytes


def test_index_k_record_round_trip_through_scorer_addressing():
    """A record written at block b, pool p reads back where the scorer reads."""
    lay = _layout()
    num_blocks = 6
    aux = jnp.zeros((num_blocks, lay.aux_rows, 128), jnp.uint32)
    banks = jax.lax.bitcast_convert_type(aux, jnp.int32).reshape(-1, 128)
    layout = index_k_layout(lay, num_blocks)
    assert layout.page_rows == lay.index_k_rows
    assert layout.page_stride == lay.aux_rows and layout.page_size == 256
    rng = np.random.default_rng(0)
    keys = jnp.asarray(rng.standard_normal((3, 128)), jnp.float32)
    words = kpool.pack_index_records(*kpool.ue8m0_quantize(keys.astype(jnp.bfloat16)))
    block_table = np.array([[4, 2, 5]])  # request blocks; pools 0..767
    pools = np.array([3, 300, 700])
    records = block_table[0][pools // 256] * 256 + pools % 256
    from vllm_torchtpu.kernels.index_selection.fp8.cache import (
        write_fp8_record_words,
    )

    (banks,) = write_fp8_record_words((banks,), jnp.asarray(records), words, layout)
    got, valid = selection.gather_index_records((banks,), jnp.asarray(records), layout)
    assert bool(valid.all())
    np.testing.assert_array_equal(np.asarray(got), np.asarray(words))
    # The records live in their block's aux rows [0, 66), never in the ring.
    aux2 = np.asarray(banks).reshape(num_blocks, lay.aux_rows, 128)
    assert not aux2[:, lay.ring_row0 :].any()
    for blk in (0, 1, 3):
        assert not aux2[blk].any()
    # Scorer addressing: request block table [4, 2, 5], key j = pool j.
    q8, qs = kpool.quantize_query(
        jnp.asarray(rng.standard_normal((1, 32, 128)), jnp.float32).astype(jnp.bfloat16)
    )
    w = kpool.indexer_weights(jnp.ones((1, 32), jnp.float32), qs)
    scores = selection.paged_index_scores_reference(
        q8,
        banks,
        w,
        jnp.asarray([768]),
        jnp.asarray(block_table, jnp.int32),
        query_start_loc=jnp.asarray([0, 1], jnp.int32),
        max_model_len=768,
        q_scale=jnp.ones_like(w),
        cache_layout=layout,
    )
    scores = np.asarray(scores)[0]
    written = np.zeros(768, bool)
    written[pools] = True
    assert np.all(scores[~written] == 0.0)
    assert np.all(scores[written] != 0.0)


def _glm_vllm_config(tp=8, num_spec=3, block_size=1024, index_topk: int | None = 2048):
    text = SimpleNamespace(
        linear_num_heads=64,
        linear_head_dim=128,
        linear_conv_kernel_dim=4,
        index_topk=index_topk,
        index_kpool=4,
        index_head_dim=128,
        kv_lora_rank=512,
    )
    cache = SimpleNamespace(
        block_size=block_size,
        user_specified_block_size=False,
        mamba_cache_mode="align",
        mamba_block_size=None,
        mamba_page_size_padded=None,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text,
            architecture="Glm5NextForConditionalGeneration",
            is_hybrid=True,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec),
        cache_config=cache,
    )


def test_block_size_derivation_uses_the_layout(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_GLM53_MLA_IMPL", "auto", raising=False)
    cfg = _glm_vllm_config(block_size=16)
    assert glm53_dsa_enabled(cfg)
    assert not glm53_dsa_enabled(_glm_vllm_config(block_size=16, index_topk=None))
    tpu_block_size_utils.update_tpu_block_size_and_slot_config(cfg, backend_cls=None)
    lay = glm53_dsa_layout_for_config(cfg)
    assert cfg.cache_config.block_size == lay.block_size == 1024
    assert cfg.cache_config.mamba_block_size == 1024
    assert cfg.cache_config.mamba_page_size_padded == lay.page_bytes == 562_176
    monkeypatch.setattr(envs, "VLLM_TPU_GLM53_MLA_IMPL", "absorbed", raising=False)
    assert not glm53_dsa_enabled(cfg)


def _dsa_specs(lay, num_mla=12, num_kda=34):
    """Real GLM dsa specs: sparse MLA (published page) + KDA mamba layers."""
    specs = {}
    mla_idx = list(range(3, 4 * num_mla, 4))[: num_mla - 1] + [45]
    kda_idx = [i for i in range(46) if i not in mla_idx][:num_kda]
    for i in mla_idx:
        specs[f"model.layers.{i}.self_attn.attn"] = MLAAttentionSpec(
            block_size=lay.block_size,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.float8_e4m3fn,
            cache_dtype_str="fp8",
            page_size_padded=lay.page_bytes,
            num_head_slots=1,
            state_content_bytes=lay.page_bytes // lay.block_size,
        )
    conv_shape, ssm_shape = glm53_kda_state_shape(4, 8, 128)
    for i in kda_idx:
        specs[f"model.layers.{i}.self_attn"] = MambaSpec(
            block_size=lay.block_size,
            shapes=(conv_shape, ssm_shape),
            dtypes=glm53_kda_state_dtype(),
            mamba_cache_mode="align",
        )
    fixed = {n for n in specs if n.endswith(".attn")}
    return specs, fixed


def _cpu_vllm_config() -> VllmConfig:
    from vllm.platforms import current_platform

    with (
        mock.patch.object(current_platform, "device_name", "cpu"),
        mock.patch.object(current_platform, "device_type", "cpu"),
    ):
        config = VllmConfig()
    config.cache_config.kv_cache_layout = "LBNHC"
    return config


def _planned_config():
    lay = _layout()
    specs, fixed = _dsa_specs(lay)
    normalized = normalize_kv_cache_specs_for_tpu(
        specs,
        torch.float8_e4m3fn,
        enable_unified_kv_layout=True,
        fixed_page_layers=fixed,
        attention_backend=None,
    )
    # Sparse MLA keeps its published page; KDA is padded to the same page.
    assert {normalized[n].page_size_bytes for n in normalized} == {lay.page_bytes}
    for name in fixed:
        assert normalized[name] is specs[name]

    config = _cpu_vllm_config()
    groups = get_kv_cache_groups(config, normalized)
    kinds = sorted(type(g.kv_cache_spec).__name__ for g in groups)
    assert kinds.count("MLAAttentionSpec") == 1
    assert kinds.count("MambaSpec") == 3
    assert {g.kv_cache_spec.page_size_bytes for g in groups} == {lay.page_bytes}
    num_blocks = 5
    budget = num_blocks * 12 * lay.page_bytes
    kv_config = get_kv_cache_config_from_groups(config, groups, budget)
    assert kv_config.num_blocks == num_blocks
    # vLLM describes one backing allocation shared by every placement.
    assert {t.size for t in kv_config.kv_cache_tensors} == {budget}
    return kv_config


def test_normalizer_and_vllm_planning_on_dsa_specs():
    kv_config = _planned_config()
    assert len(kv_config.kv_cache_groups) == 4


def test_normalizer_rejects_a_drifted_fixed_page():
    lay = _layout()
    specs, fixed = _dsa_specs(lay)
    name = next(iter(fixed))
    specs[name] = MLAAttentionSpec(
        block_size=lay.block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.float8_e4m3fn,
        cache_dtype_str="fp8",
        page_size_padded=lay.page_bytes + ROW_BYTES,
    )
    with pytest.raises(ValueError, match="Fixed-page"):
        normalize_kv_cache_specs_for_tpu(
            specs,
            torch.float8_e4m3fn,
            enable_unified_kv_layout=True,
            fixed_page_layers=fixed,
            attention_backend=None,
        )


def _materialize(lay, kv_config):
    groups = [
        [SimpleNamespace(kv_cache_spec=g.kv_cache_spec, layer_names=g.layer_names)]
        for g in kv_config.kv_cache_groups
    ]
    nope = PallasMLAttentionBackend.get_sparse_nope_kv_cache_spec(
        kv_config.num_blocks, lay.block_size, 512, torch.float8_e4m3fn
    )
    return materialize_glm53_dsa_pool(
        kv_cache_config=kv_config,
        attn_groups=groups,
        layout=lay,
        mla_cache_shape=tuple(nope.shape),
        device=torch.device("cpu"),
    )


def test_materializer_owners_bindings_and_exact_budget():
    lay = _layout()
    kv_config = _planned_config()
    mat = _materialize(lay, kv_config)
    nb = kv_config.num_blocks
    regions = len(mat.owners)
    assert regions == 12
    allocated = sum(t.numel() * t.element_size() for t in mat.raw_tensors)
    assert allocated == regions * nb * lay.page_bytes
    assert {allocated} == {t.size for t in kv_config.kv_cache_tensors}
    for region in mat.owners:
        assert tuple(region.main.shape) == (nb, 1024, 128)
        assert tuple(region.aux.shape) == (nb, 74, 128)
        assert len(region.tensors) == 2
    mla = [n for n in mat.kv_caches if n.endswith(".attn")]
    kda = [n for n in mat.kv_caches if not n.endswith(".attn")]
    assert len(mla) == 12 and len(kda) == 34
    for name in mla:
        (nope,) = mat.kv_caches[name]
        assert any(mat.aux_by_layer[name] is o.aux for o in mat.owners)
        region = next(o for o in mat.owners if o.main is nope)
        assert region.aux is mat.aux_by_layer[name]
    for name in kda:
        main, aux = mat.kv_caches[name]
        assert any(o.main is main and o.aux is aux for o in mat.owners)
    # Block-id semantics: a block written by one group's layer is row b of
    # every owner of that region, and no other block moves.
    some_kda = kda[0]
    main, aux = mat.kv_caches[some_kda]
    main[2].fill_(7)
    aux[2].fill_(9)
    owner = next(o for o in mat.owners if o.main is main)
    assert torch.count_nonzero(owner.main[[0, 1, 3, 4]].view(torch.int32)) == 0
    assert torch.all(owner.aux[2].view(torch.int32) == 9)
    mla_sharing = [n for n in mla if mat.kv_caches[n][0] is main]
    assert len(mla_sharing) == 1


def test_materializer_rejects_drifted_shapes():
    lay = _layout()
    kv_config = _planned_config()
    groups = [
        [SimpleNamespace(kv_cache_spec=g.kv_cache_spec, layer_names=g.layer_names)]
        for g in kv_config.kv_cache_groups
    ]
    with pytest.raises(AssertionError, match="owner shapes"):
        materialize_glm53_dsa_pool(
            kv_cache_config=kv_config,
            attn_groups=groups,
            layout=lay,
            mla_cache_shape=(kv_config.num_blocks, 512, 128),
            device=torch.device("cpu"),
        )


def _layer_index(name: str) -> int:
    return int(name.split(".")[2])


def _stage_specs(specs, fixed, pp_size: int, num_layers: int = 45):
    """Each pipeline stage's normalized specs (MTP layer 45 on the last)."""
    stages = []
    for rank in range(pp_size):
        start, end = get_pp_indices(num_layers, rank, pp_size)
        own = {
            name: spec
            for name, spec in specs.items()
            if start <= _layer_index(name) < end
            or (rank == pp_size - 1 and _layer_index(name) >= num_layers)
        }
        stages.append(
            normalize_kv_cache_specs_for_tpu(
                own,
                torch.float8_e4m3fn,
                enable_unified_kv_layout=True,
                fixed_page_layers=own.keys() & fixed,
                attention_backend=None,
            )
        )
    return stages


def _mamba_copy_split(kv_config, layer_to_raw) -> int:
    runner = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="align"), _pool_block_split=7
    )
    TPUModelRunner._build_mamba_copy_plan(runner, kv_config, layer_to_raw, None)
    return runner._pool_block_split


def test_pipeline_parallel_2_plans_and_materializes_every_stage():
    """PP=2: each stage holds MLA and KDA layers on the full dsa page, vLLM
    plans one set of groups, and every stage materializes its own owners."""
    lay = _layout()
    specs, fixed = _dsa_specs(lay)
    stages = _stage_specs(specs, fixed, 2)
    for stage in stages:
        assert {s.page_size_bytes for s in stage.values()} == {lay.page_bytes}
        assert any(isinstance(s, MLAAttentionSpec) for s in stage.values())
        assert any(isinstance(s, MambaSpec) for s in stage.values())
    assert sum(len(stage) for stage in stages) == len(specs)
    config = _cpu_vllm_config()
    groups = get_kv_cache_groups(
        config, {name: spec for stage in stages for name, spec in stage.items()}
    )
    assert len(groups) == 4
    budget = 5 * 12 * lay.page_bytes
    for stage in stages:
        kv_config = get_kv_cache_config_from_groups(
            config, _project_kv_cache_groups_to_worker(groups, stage), budget
        )
        mat = _materialize(lay, kv_config)
        nb = kv_config.num_blocks
        assert nb > 0
        assert set(mat.kv_caches) == set(stage)
        allocated = sum(t.numel() * t.element_size() for t in mat.raw_tensors)
        assert allocated == len(mat.owners) * nb * lay.page_bytes
        for region in mat.owners:
            assert tuple(region.main.shape) == (nb, lay.main_rows, 128)
            assert tuple(region.aux.shape) == (nb, lay.aux_rows, 128)
        mla = [n for n in stage if n.endswith(".attn")]
        assert set(mat.aux_by_layer) == set(mla)
        assert _mamba_copy_split(kv_config, mat.layer_to_raw) == 1


def test_mamba_copy_plan_accepts_multi_owner_entries_without_mamba_groups():
    """A stage with no local mamba group but multi-owner (list) entries plans
    no state copies instead of hashing or sizing the lists."""
    lay = _layout()
    kv_config = _planned_config()
    mat = _materialize(lay, kv_config)
    mla_only = SimpleNamespace(
        kv_cache_groups=[
            g
            for g in kv_config.kv_cache_groups
            if isinstance(g.kv_cache_spec, MLAAttentionSpec)
        ],
        num_blocks=kv_config.num_blocks,
    )
    layer_to_raw = {n: v for n, v in mat.layer_to_raw.items() if n.endswith(".attn")}
    assert all(isinstance(v, list) for v in layer_to_raw.values())
    assert _mamba_copy_split(mla_only, layer_to_raw) == 1
