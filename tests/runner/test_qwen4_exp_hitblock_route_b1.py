# SPDX-License-Identifier: Apache-2.0
"""Merged compressed keys through routed Stage-3 staging, b1 form (CPU).

``QWEN4_EXP_MERGE_COMPRESSED_K=1`` on the TP1 pipeline producer keeps block
``b``'s compressed keys in a region after the ``N`` scheduler pages of the
layer's main-KV carrier (byte ``N * page + b * key``), so a cached block takes
one block ID instead of a main-KV ID and a keys ID. The served decode lands
through routed staging (``QWEN4_EXP_PD_ROUTED_DST``) and takes the producer's
F2 draft KV (``QWEN4_EXP_PD_DRAFT_KV``); both refused a merged producer.

These tests pin, on the b1 form (``Q38_FORM=b1``; skipped otherwise):

- the route accepts a merged TP1 producer whose key block is one page's pair
  rows, and still refuses a PCP producer and a key block of another size;
- bytes: producer spans read from the merged key pool (base ``N * page``,
  stride ``key``) land the same decode pool as an unmerged producer holding
  the same keys, on every rank and with a decode-local prefix; a key column
  left stale by its previous occupant changes the landing (planted control);
- F2 draft KV no longer refuses a merged producer, and still refuses PCP.
"""

import dataclasses
import importlib.util
import os
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("Q38_FORM", "").strip() != "b1",
    reason="needs Q38_FORM=b1 (merged keys through routed staging live in _forms/b1)",
)

jax = pytest.importorskip("jax")

_B1 = (
    pathlib.Path(__file__).parents[2]
    / "src/vllm_torchtpu/_forms/b1/vllm_torchtpu/models/vllm/qwen4_exp"
)


def _load(name):
    spec = importlib.util.spec_from_file_location(f"hitblock_b1_{name}", _B1 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def b1():
    return _load("pd_staging")


@pytest.fixture
def base(monkeypatch, b1):
    """The routed-landing harness of test_qwen4_exp_pd_route, bound to the b1 module."""
    from tests.runner import test_qwen4_exp_pd_route as base

    rt = b1.pd_route
    geo = rt.RouteGeometry(
        tp=base.TP, dcp=base.DCP, dst_block=base.DST_BLOCK, src_block=base.SRC_BLOCK,
        ratio=base.RATIO, ssm_rows_src=8, conv_rows_src=8, ssm_rows_dst=2, stage_rows=2,
    )
    monkeypatch.setattr(base, "st", b1)
    monkeypatch.setattr(base, "rt", rt)
    monkeypatch.setattr(base, "GEO", geo)
    return base


# -- the route --------------------------------------------------------------------


def _served_layouts(merged):
    from tests.runner.test_qwen4_exp_pool import pool_config
    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import pooled_cache_specs

    cfg = pool_config(tp=1, kv="fp8_e4m3", ssm="float32")
    layout, _ = pooled_cache_specs(cfg, merge_compressed=merged, pack_compressed=False)
    return cfg, layout


def test_route_accepts_a_merged_tp1_producer_and_refuses_pcp_or_another_key_size(
    monkeypatch,
):
    # The package module: route_geometry_for reads the model config through
    # pd_staging's relative imports.
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging as b1

    monkeypatch.setenv("QWEN4_EXP_PD_ROUTED_DST", "8:4:512")
    cfg, merged = _served_layouts(True)
    _, plain = _served_layouts(False)
    assert merged.merged_compressed and merged.block_size == 3200
    dst = SimpleNamespace(token_bytes=1024, block_size=512)
    rank = SimpleNamespace(tp_size=8, main_dcp=4)
    # The served geometry: one key block a main-KV ID = 400 pair rows = 409,600 B.
    assert merged.page_bytes // merged.compressed_columns_per_page == 400 * 1024
    got = b1.route_geometry_for(cfg, merged, dst, rank)
    want = b1.route_geometry_for(cfg, plain, dst, rank)
    # The routed geometry does not depend on where the producer keeps its keys.
    assert got == want and got.pairs_per_src_page == 400
    # A PCP producer (split main KV) is refused.
    with pytest.raises(ValueError, match="plain TP1 producer only"):
        b1.route_geometry_for(cfg, dataclasses.replace(merged, main_dcp=2), dst, rank)
    # Planted: key blocks of twice the size would be routed as 400 pair rows and
    # drop half of every block's keys; refused.
    wide = dataclasses.replace(
        merged, compressed_kernel_bytes=merged.compressed_kernel_bytes * 2
    )
    with pytest.raises(ValueError, match="merged producer keys"):
        b1.route_geometry_for(cfg, wide, dst, rank)


# -- bytes: merged key pool -> routed spans -> compact staging -> repack ------------

KEY_IDS, REGION = 16, 2  # scheduler pages N and the key region's pages (8 columns a page)


def _merged_key_blocks(base, prod_keys, ids, stale=None):
    """The producer's merged key pool, emulated from one carrier: the key block
    of ID ``x`` sits at byte ``N * page + x * key`` (pd_manifest's key pool),
    and a span's source ordinal ``i`` reads the block of ``ids[i]``. ``stale``:
    ordinals whose column still holds another block's keys."""
    page = base.SRC_BLOCK * base.RB
    key = base.GEO.pairs_per_src_page * base.RB
    cols = page // key
    assert cols == 8 and REGION * cols >= KEY_IDS
    rng = np.random.default_rng(7)
    storage = rng.integers(0, 256, (KEY_IDS + REGION) * page, dtype=np.uint8)
    for i, x in enumerate(ids):
        src = prod_keys[(i + 1) % len(prod_keys)] if stale and i in stale else prod_keys[i]
        storage[KEY_IDS * page + x * key : KEY_IDS * page + (x + 1) * key] = (
            src.reshape(-1)[:key]
        )
    return [
        storage[KEY_IDS * page + x * key : KEY_IDS * page + (x + 1) * key] for x in ids
    ]


def _key_page_blocks(base, prod_keys, ids, stale=None):
    """The key-page form: ``key_page_spans`` names region pages of one carrier
    and each block's byte offset there; returns (spans, source pages)."""
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_manifest import MergedKeyPages

    page = base.SRC_BLOCK * base.RB
    key = base.GEO.pairs_per_src_page * base.RB
    geometry = MergedKeyPages(KEY_IDS, page // key, key)
    rng = np.random.default_rng(11)
    storage = rng.integers(0, 256, ((KEY_IDS + REGION), page), dtype=np.uint8)
    for i, x in enumerate(ids):
        src = prod_keys[(i + 1) % len(prod_keys)] if stale and i in stale else prod_keys[i]
        p, off = geometry.locate(x)
        storage[p, off : off + key] = src.reshape(-1)[:key]
    block_ids, spans = base.rt.key_page_spans(ids, geometry, base.GEO)
    assert all(KEY_IDS <= b < KEY_IDS + REGION for b in block_ids)
    assert len(set(block_ids)) == len(block_ids)
    return spans, [storage[b] for b in block_ids]


def _routed_landing_merged(
    base, num_tokens, skip, rank, prod, tables, stale=None, key_pages=False
):
    names = base.owners()
    rng = np.random.default_rng(num_tokens + 1)
    staging, pages, counts = base.routed_staging(num_tokens, skip, rank, prod, names)
    flat = staging.reshape(-1, base.ROWS, base.LANES)
    for name in names:
        if base.st.owner_kind(name) != "compressed":
            continue
        ids = [int(x) for x in rng.permutation(KEY_IDS)[: len(prod[name])]]
        flat[np.concatenate([np.arange(p * base.GEO.stage_rows, (p + 1) * base.GEO.stage_rows)
                             for p in pages[name]])] = 0
        if key_pages:
            spans, blocks = _key_page_blocks(base, prod[name], ids, stale)
        else:
            blocks = _merged_key_blocks(base, prod[name], ids, stale)
            spans = base.rt.producer_spans("compressed", num_tokens, len(ids), base.GEO)
        base.apply_spans(spans, sum(s[3] for s in spans), blocks, rank.tp_rank, pages[name],
                         base.rt.skip_rows("compressed", skip, base.GEO) * base.RB, flat)
    idx = base.consumer(rank)._routed_indices(pages, tables, num_tokens, skip)
    pool = np.zeros((400, base.DST_BLOCK, 1, base.ROWS, base.LANES), np.uint8)
    return base.run(base.make_fn(rank, True), pool, staging, idx)


@pytest.mark.parametrize("key_pages", [False, True], ids=["key_blocks", "key_pages"])
@pytest.mark.parametrize("num_tokens,skip", [(321, 0), (1000, 0), (2049, 0), (2049, 512)])
def test_merged_keys_land_the_same_pool_as_unmerged_keys(base, num_tokens, skip, key_pages):
    rng = np.random.default_rng(num_tokens)
    prod, tables = base.producer_pages(num_tokens, rng), base.dst_tables(num_tokens, rng)
    for r in range(base.TP):
        rank = base.rank_slice(r)
        want, _ = base.routed_landing(num_tokens, skip, rank, prod, tables)
        got = _routed_landing_merged(
            base, num_tokens, skip, rank, prod, tables, key_pages=key_pages
        )
        np.testing.assert_array_equal(got, want, err_msg=f"rank {r}, {num_tokens} tokens")
        assert want.any()


@pytest.mark.parametrize("key_pages", [False, True], ids=["key_blocks", "key_pages"])
def test_a_stale_key_column_changes_the_landing(base, key_pages):
    """Planted control: the main-KV ID is fresh but its key column still holds
    another block's keys; the landing must differ from the reference."""
    num_tokens = 2049
    rng = np.random.default_rng(num_tokens)
    prod, tables = base.producer_pages(num_tokens, rng), base.dst_tables(num_tokens, rng)
    rank = base.rank_slice(0)
    want, _ = base.routed_landing(num_tokens, 0, rank, prod, tables)
    got = _routed_landing_merged(
        base, num_tokens, 0, rank, prod, tables, stale={1}, key_pages=key_pages
    )
    assert not np.array_equal(got, want)


def test_key_page_spans_refuse_another_key_size(base):
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_manifest import MergedKeyPages

    key = base.GEO.pairs_per_src_page * base.RB
    with pytest.raises(ValueError, match="merged key blocks"):
        base.rt.key_page_spans([3], MergedKeyPages(KEY_IDS, 4, 2 * key), base.GEO)


def test_key_page_pools_lease_like_unmerged_keys():
    """tpu_sync's bounded host staging sizes each storage's arena from these
    hints: merged keys in the key-page form need what unmerged keys need (a
    key pool on the main group's tag still leases pages of its own)."""
    from vllm_torchtpu.models.vllm.qwen4_exp.pd_manifest import qwen_staging_hints

    def pools(merged):
        out = []
        for storage, layer in ((0, 3), (1, 7)):
            attn = f"model.layers.{layer}.self_attn"
            keys_group = "g4" if merged else "g5"
            out += [
                SimpleNamespace(layer_name=attn, tag=f"qwen4.g4.{attn}", storage_index=storage,
                                base_offset_bytes=0),
                SimpleNamespace(layer_name=attn + ".compressed_k",
                                tag=f"qwen4.{keys_group}.{attn}.compressed_k",
                                storage_index=storage, base_offset_bytes=0),
                SimpleNamespace(layer_name=attn + ".raw_ring", tag=f"qwen4.g6.{attn}.raw_ring",
                                storage_index=storage, base_offset_bytes=0),
                SimpleNamespace(layer_name=f"model.layers.{layer - 1}.linear_attn",
                                tag=f"qwen4.g0.model.layers.{layer - 1}.linear_attn",
                                storage_index=storage, base_offset_bytes=0),
            ]
        return out

    unmerged = qwen_staging_hints(pools(False), 3200, 262144)
    merged = qwen_staging_hints(pools(True), 3200, 262144)
    assert unmerged == merged == [2 * 82 + 2] * 8
    # The key-block form shares the main group's pages in this count.
    blocks = pools(True)
    for p in blocks:
        if p.layer_name.endswith(".compressed_k"):
            p.base_offset_bytes = 1
    assert qwen_staging_hints(blocks, 3200, 262144) == [82 + 2] * 8


# -- F2 draft KV ------------------------------------------------------------------


def test_draft_kv_takes_a_merged_producer_and_refuses_pcp(monkeypatch):
    from tests.runner.test_qwen4_exp_pd_staging import _decode_cfg
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_staging

    monkeypatch.setenv("QWEN4_EXP_PD_DRAFT_KV", "1")
    monkeypatch.setenv("QWEN4_EXP_PD_PRODUCER_PCP", "2")
    with pytest.raises(ValueError, match="plain TP1 pipeline producer only"):
        pd_staging.StagedConsumer(_decode_cfg(3), None, None, None, None, 1 << 20)
    monkeypatch.delenv("QWEN4_EXP_PD_PRODUCER_PCP")
    monkeypatch.setenv("QWEN4_EXP_PD_PRODUCER_MERGED", "1")
    # Past the producer check: fails later, on the stand-in config.
    with pytest.raises(Exception) as other:
        pd_staging.StagedConsumer(_decode_cfg(3), None, None, None, None, 1 << 20)
    assert "plain TP1 pipeline producer" not in str(other.value)


def test_key_page_manifest_lists_whole_carrier_pages(monkeypatch):
    """The routed producer's manifest with ``key_pages``: each QSA layer's key
    pool lists whole pages of its own carrier (scheduler pages and the key
    region), passes the page-layout check, and leases what unmerged keys do."""
    import torch
    from vllm.v1.core.kv_cache_utils import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.worker.utils import AttentionGroup

    from tests.runner.test_qwen4_exp_pool import pool_config
    from vllm_torchtpu.kv_cache_materializer import materialize_kv_cache_tensors
    from vllm_torchtpu.models.vllm.qwen4_exp import pd_manifest as pm
    from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import pooled_cache_specs
    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import Qwen4ExpPooledQSABackend

    cfg = pool_config(tp=1, ssm="float32")
    cfg.cache_config.enable_prefix_caching = False
    cfg.cache_config.mamba_cache_mode = "none"
    layout, specs = pooled_cache_specs(cfg, merge_compressed=True, pack_compressed=False)
    cfg.cache_config.block_size = layout.block_size
    cfg.cache_config.mamba_block_size = cfg.model_config.max_model_len
    groups = get_kv_cache_groups(cfg, specs)
    n = 40
    rows = n + layout.compressed_region_pages(n)

    def plan(pages):
        config = get_kv_cache_config_from_groups(cfg, groups, pages * layout.page_bytes)
        config.kv_cache_layout = "BLHNC"
        return config

    config, alloc = plan(n), plan(rows)
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=alloc,
        attn_groups=[
            [AttentionGroup(backend=Qwen4ExpPooledQSABackend, layer_names=g.layer_names,
                            kv_cache_spec=g.kv_cache_spec, kv_cache_group_id=i,
                            metadata_builders=[])]
            for i, g in enumerate(groups)
        ],
        kernel_block_sizes=[g.kv_cache_spec.block_size for g in groups],
        device=torch.device("cpu"),
        cache_dtype="fp8_e4m3",
    )
    blocks = pm.build_transfer_manifest(config, materialized, layout)
    pages = pm.build_transfer_manifest(config, materialized, layout, key_pages=True)
    owners = {name for g in groups for name in g.layer_names}
    key_pools = [p for p in pages.pools if pm.is_key_page_pool(p, owners)]
    assert key_pools and all(
        p.base_offset_bytes == 0
        and p.block_stride_bytes == layout.page_bytes
        and p.num_blocks == rows
        for p in key_pools
    )
    assert not any(pm.is_key_page_pool(p, owners) for p in blocks.pools)
    # Same tags (the decode pairs pools by tag), same storages.
    assert [(p.tag, p.storage_index) for p in pages.pools] == [
        (p.tag, p.storage_index) for p in blocks.pools
    ]
    # tpu_sync stages a storage in bounded leases only when every pool on it
    # has the same stride and block count (kv_cache_manager_base.cc
    # ConfigurePoolStaging); the key-block form breaks both.
    def bounded(manifest):
        by_storage = {}
        for p in manifest.pools:
            by_storage.setdefault(p.storage_index, set()).add((p.block_stride_bytes, p.num_blocks))
        return all(len(v) == 1 for v in by_storage.values())

    assert bounded(pages) and not bounded(blocks)
    assert {p.num_blocks for p in pages.pools} == {rows}
    geometry = pm.merged_key_pages(n, layout)
    assert geometry.locate(17) == (n + 2, 1 * layout.page_bytes // 8)

    def fake_layout(raw):
        return pm.EXPECTED_FA_MINOR_TO_MAJOR, pm.EXPECTED_FA_TILES, 8

    pm.measure_transfer_layout(pages, layout_getter=fake_layout,
                               package_version=lambda name: "0")
    hints_pages = pm.qwen_staging_hints(pages.pools, layout.block_size, 262144)
    hints_blocks = pm.qwen_staging_hints(blocks.pools, layout.block_size, 262144)
    # Each key-page pool leases up to a max-length request's pages of its own
    # (one per main-KV ID), as an unmerged compressed owner does; this plan
    # keeps every layer on one storage.
    per_storage = max(
        sum(1 for p in key_pools if p.storage_index == s)
        for s in {p.storage_index for p in key_pools}
    )
    assert hints_pages[0] == hints_blocks[0] + per_storage * -(-262144 // layout.block_size)
