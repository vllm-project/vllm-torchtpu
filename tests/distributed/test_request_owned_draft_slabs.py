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
"""Request-owned DSpark draft slabs (`pool_manifest.request_owned_draft_slabs`):
the decode allocates each draft cache as a base ``[bpr, parts, *page]``
(row ``j`` = local page ``j`` of every owner), the model addresses it through
a ``[parts * bpr, *page]`` view at remapped block ids
(`attention.owner_slab_rows`), the native engine wraps the base unchanged with
one pool per owner (byte ``o * page``, the base row as block stride), the
producer aliases its draft pool under the same tags, and a load pulls only its
owner's slab tag."""

import types
import unittest.mock as mock

import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    owner_slab_rows,
)
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager


def test_owner_draft_tags():
    tag = rtags.owner_draft_tag("mm3.draft.l57", 3)
    assert tag == "mm3.draft.l57.o3"
    assert rtags.split_layer_tag(tag) == ("mm3.draft", 57)
    assert rtags.class_tag(tag) == rpm.TAG_MM3_DRAFT
    assert rtags.draft_tag_owner(tag) == ("mm3.draft.l57", 3)
    assert rtags.draft_tag_owner("mm3.draft.o12") == ("mm3.draft", 12)
    assert rtags.draft_tag_owner("mm3.kv.l3") == ("mm3.kv.l3", None)
    assert rtags.class_tag("mm3.draft.o2") == rpm.TAG_MM3_DRAFT
    with pytest.raises(ValueError):
        rtags.owner_draft_tag("mm3.kv.l3", 0)
    with pytest.raises(ValueError):
        rtags.owner_draft_tag(tag, 1)


@pytest.mark.parametrize("bpr,parts", [(37, 8), (5, 16), (64, 2)])
def test_owner_slab_rows(bpr, parts):
    """Engine block b (owner b // bpr, local page b % bpr) is the view row of
    base [b % bpr, b // bpr]: a bijection, the null block stays row 0."""
    engine = torch.arange(bpr * parts)
    rows = owner_slab_rows(engine, bpr, parts)
    assert sorted(rows.tolist()) == engine.tolist()
    assert int(rows[0]) == 0
    base = torch.empty(bpr, parts, dtype=torch.int64)
    for owner in range(parts):
        base[:, owner] = owner * bpr + torch.arange(bpr)
    view = base.view(bpr * parts)
    assert torch.equal(view[rows], engine)
    # Block tables of any shape map elementwise.
    table = engine.reshape(parts, bpr)
    assert torch.equal(owner_slab_rows(table, bpr, parts).reshape(-1), rows)


# The native engine's rule (tpu_sync KVCacheManager): every wrapped storage is
# a layout-preserving full view of its device buffer, and all share one major
# dimension. `_BUFFERS` stands in for the device buffers' allocation shapes.
_BUFFERS: dict[int, tuple[int, ...]] = {}


def _allocate(shape, dtype=torch.uint8):
    tensor = torch.zeros(shape, dtype=dtype)
    _BUFFERS[tensor.untyped_storage().data_ptr()] = tuple(shape)
    return tensor


def _native_accepts(storages):
    majors = set()
    for tensor in storages:
        buffer = _BUFFERS[tensor.untyped_storage().data_ptr()]
        if (
            int(tensor.shape[0]) != buffer[0]
            or tensor.storage_offset() != 0
            or not tensor.is_contiguous()
            or tensor.nbytes != tensor.untyped_storage().nbytes()
        ):
            raise ValueError(
                "Tensor's leading (block) dimension does not match its base "
                "storage buffer"
            )
        majors.add(int(tensor.shape[0]))
    if len(majors) != 1:
        raise ValueError(f"storages disagree on the major dimension: {majors}")


def _entry(tag, name, index, tensor):
    stride = tensor.nbytes // int(tensor.shape[0])
    region = rpm.RegionSpec(
        name="page", offset_bytes=0, stride_bytes=stride, unit_bytes=stride,
        num_units=1, units_per_stride=1,
    )  # fmt: skip
    return rpm.PoolEntry(
        tag=tag, layer_name=name, storage_index=index, base_offset_bytes=0,
        block_stride_bytes=stride, num_blocks=int(tensor.shape[0]),
        regions=(region,), dtype_tag="u8",
    )  # fmt: skip


PAGE = (4, 16)  # a draft page: 64 bytes


def _decode(bpr, parts, layers=2):
    """A request-owned decode's manifest (one target pool, `layers` draft
    pools over model views of owner-minor bases) and the bases."""
    kv = _allocate((bpr, 256))
    bases = {f"draft.{i}": _allocate((bpr, parts, *PAGE)) for i in range(layers)}
    views = {name: base.view(bpr * parts, *PAGE) for name, base in bases.items()}
    pools = [_entry("mm3.kv.l0", "layers.0.kv", 0, kv)]
    for i, (name, view) in enumerate(views.items()):
        pools.append(_entry(f"mm3.draft.l{60 + i}", name, 1 + i, view))
    manifest = rpm.PoolManifest(
        binding="private_typed", storages=[kv, *views.values()], pools=pools
    )
    return manifest, bases


def test_model_view_aliases_the_base():
    bpr, parts = 37, 8
    manifest, bases = _decode(bpr, parts)
    for i, base in enumerate(bases.values()):
        view = manifest.storages[1 + i]
        assert view.data_ptr() == base.data_ptr()
        assert view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
        view[owner_slab_rows(torch.tensor([3 * bpr + 5]), bpr, parts)] = 7
        assert int(base[5, 3].sum()) == 7 * base[5, 3].numel()
        assert int(base.sum()) == 7 * base[5, 3].numel()
    # The views themselves break the native rule (what j-47488e61 hit).
    with pytest.raises(ValueError, match="leading"):
        _native_accepts(manifest.storages)


@pytest.mark.parametrize("bpr,parts", [(37, 8), (50, 16)])
def test_decode_slabs_wrap_full_bases_one_pool_per_owner(bpr, parts):
    manifest, bases = _decode(bpr, parts)
    page = int(np.prod(PAGE))
    out, storages = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases=bases
    )
    # Native receives the target storage and the bases themselves.
    _native_accepts(storages)
    assert storages[0] is manifest.storages[0]
    assert [storages[1 + i] for i in range(len(bases))] == list(bases.values())
    assert out.storages is manifest.storages
    draft = [p for p in out.pools if rpm.class_tag(p.tag) == rpm.TAG_MM3_DRAFT]
    assert [p.tag for p in draft] == [
        f"mm3.draft.l{60 + i}.o{o}" for i in range(len(bases)) for o in range(parts)
    ]
    pool_layout = pytest.importorskip("tpu_sync.api.torch.pool_layout")
    for pool in draft:
        spec = pool_layout.coerce_pool_spec(pool.to_pool_dict())
        spec.validate(storages[pool.storage_index].nbytes)
    for i, (name, base) in enumerate(bases.items()):
        layer = draft[i * parts : (i + 1) * parts]
        addressed = []
        for owner, pool in enumerate(layer):
            assert pool.layer_name == name
            assert pool.num_blocks == bpr
            assert pool.block_stride_bytes == parts * page == base.nbytes // bpr
            assert pool.base_offset_bytes == owner * page
            for j in range(bpr):
                offset = pool.base_offset_bytes + j * pool.block_stride_bytes
                addressed.append(offset)
                # Owner-local block j is base [j, owner], the view row of
                # engine block owner * bpr + j.
                row = int(owner_slab_rows(torch.tensor(owner * bpr + j), bpr, parts))
                assert offset == row * page == (j * parts + owner) * page
        # Every page of the base once.
        assert sorted(addressed) == [r * page for r in range(bpr * parts)]
    geometry = out.geometry_by_tag()[rpm.TAG_MM3_DRAFT]
    assert geometry == {
        "num_blocks": bpr,
        "block_stride_bytes": parts * page,
        "live_bytes_per_block": page,
    }


@pytest.mark.parametrize("bpr,parts", [(37, 8), (50, 16)])
def test_decode_flat_slab_pools_address_view_rows_from_offset_zero(bpr, parts):
    """``flat``: every owner's pool spans the whole base from offset 0 at the
    page stride, so view row ``owner_slab_rows(b)`` is block ``b``'s page and
    no pool has a base offset or an owner-spanning stride. Owner 0's
    addresses match the owner-offset pools."""
    manifest, bases = _decode(bpr, parts)
    page = int(np.prod(PAGE))
    out, storages = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases=bases, flat=True
    )
    old, _ = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases=bases
    )
    _native_accepts(storages)
    assert [storages[1 + i] for i in range(len(bases))] == list(bases.values())
    draft = [p for p in out.pools if rpm.class_tag(p.tag) == rpm.TAG_MM3_DRAFT]
    old_draft = [p for p in old.pools if rpm.class_tag(p.tag) == rpm.TAG_MM3_DRAFT]
    assert [p.tag for p in draft] == [p.tag for p in old_draft]
    pool_layout = pytest.importorskip("tpu_sync.api.torch.pool_layout")
    for pool in draft:
        assert (pool.base_offset_bytes, pool.block_stride_bytes, pool.num_blocks) == (
            0,
            page,
            bpr * parts,
        )
        spec = pool_layout.coerce_pool_spec(pool.to_pool_dict())
        spec.validate(storages[pool.storage_index].nbytes)
    for owner in range(parts):
        for j in (0, 1, bpr - 1):
            b = owner * bpr + j
            row = int(owner_slab_rows(torch.tensor(b), bpr, parts))
            flat_pool, old_pool = draft[owner], old_draft[owner]
            flat_addr = flat_pool.base_offset_bytes + row * flat_pool.block_stride_bytes
            old_addr = old_pool.base_offset_bytes + j * old_pool.block_stride_bytes
            assert flat_addr == old_addr == (j * parts + owner) * page
    # Producer pools are untouched by ``flat``.
    prod, _ = rpm.request_owned_draft_slabs(manifest, parts, consumer=False, flat=True)
    prod_old, _ = rpm.request_owned_draft_slabs(manifest, parts, consumer=False)
    assert prod.pools == prod_old.pools


def test_decode_slabs_refuse_missing_or_foreign_bases():
    bpr, parts = 10, 4
    manifest, bases = _decode(bpr, parts, layers=1)
    with pytest.raises(rpm.ManifestError, match="no owner slab base"):
        rpm.request_owned_draft_slabs(manifest, parts, consumer=True)
    other = {"draft.0": _allocate((bpr, parts, *PAGE))}
    with pytest.raises(rpm.ManifestError, match="not a view of its base"):
        rpm.request_owned_draft_slabs(
            manifest, parts, consumer=True, slab_bases=other
        )
    wrong = {"draft.0": bases["draft.0"].view(parts, bpr, *PAGE)}
    with pytest.raises(rpm.ManifestError, match=r"is not \[10, 4"):
        rpm.request_owned_draft_slabs(
            manifest, parts, consumer=True, slab_bases=wrong
        )
    short, short_bases = _decode(bpr, parts, layers=1)
    short.pools[0] = _entry("mm3.kv.l0", "layers.0.kv", 0, _allocate((bpr + 1, 8)))
    with pytest.raises(rpm.ManifestError, match="not 4 x 11"):
        rpm.request_owned_draft_slabs(
            short, parts, consumer=True, slab_bases=short_bases
        )


def test_producer_draft_aliases():
    draft = _allocate((50, *PAGE))
    kv = _allocate((50, 256))
    manifest = rpm.PoolManifest(
        binding="private_typed",
        storages=[kv, draft],
        pools=[
            _entry("mm3.kv.l0", "layers.0.kv", 0, kv),
            _entry("mm3.draft.l60", "draft.0", 1, draft),
        ],
    )
    out, storages = rpm.request_owned_draft_slabs(manifest, 16, consumer=False)
    assert storages == list(manifest.storages)
    draft_pools = [p for p in out.pools if rpm.class_tag(p.tag) == rpm.TAG_MM3_DRAFT]
    assert len(draft_pools) == 16
    assert {
        (p.base_offset_bytes, p.block_stride_bytes, p.num_blocks) for p in draft_pools
    } == {(0, 64, 50)}
    assert len(out.pools) == 17


def test_fingerprint_reads_the_draft_page_not_the_slab_stride():
    """The decode's layout fingerprint pairs the draft by token-head bytes of
    a page; the slab pools' owner-spanning stride must not change it."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as lf

    bpr, parts = 12, 4
    manifest, bases = _decode(bpr, parts, layers=1)
    out, _ = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases=bases
    )
    ranks = {rpm.TAG_MM3_KV: 2, rpm.TAG_MM3_DRAFT: 3}
    seen = {}
    with mock.patch.object(
        lf,
        "_measure_packed_row_layouts",
        lambda m, **kw: {rpm.class_tag(p.tag): {} for p in m.pools},
    ):
        for name, m in (("raw", manifest), ("slabs", out)):
            _, payload = _fingerprint(lf, m, ranks)
            seen[name] = payload["layouts"][rpm.TAG_MM3_DRAFT]["token_head_bytes"]
    assert seen["raw"] == seen["slabs"] == int(np.prod(PAGE)) // 16


def _fingerprint(lf, manifest, ranks):
    """`measured_minimax_m3_layout_fingerprint` of a manifest whose fake
    storages have ranks ``ranks`` (per class tag) instead of the served 4 / 5."""
    real = {rpm.TAG_MM3_KV: 4, rpm.TAG_MM3_DRAFT: 5}
    storages = []
    for index, tensor in enumerate(manifest.storages):
        tag = next(
            rpm.class_tag(p.tag) for p in manifest.pools if p.storage_index == index
        )
        storages.append(tensor.reshape(*tensor.shape, *([1] * (real[tag] - ranks[tag]))))
    faked = rpm.PoolManifest(
        binding=manifest.binding, storages=storages, pools=manifest.pools
    )
    return lf.measured_minimax_m3_layout_fingerprint(
        faked, page_tokens=128, tp_size=4, dcp_size=1, interleave_size=1,
        request_owned=True, draft_page_token_heads=16,
        package_version=lambda _: "0",
    )  # fmt: skip


def test_load_pulls_only_the_owner_slab():
    bpr, parts = 100, 16
    worker = types.SimpleNamespace(
        _stage3_owned_slabs=parts, _stage3_owned_pages_per_rank=bpr, tp_size=parts
    )
    worker._stage3_request_owner = types.MethodType(
        tc.TPURaidenConnectorWorker._stage3_request_owner, worker
    )
    tags = ["mm3.kv.l0", "mm3.idx.l0"] + [
        rtags.owner_draft_tag("mm3.draft.l60", o) for o in range(parts)
    ]
    got = tc.TPURaidenConnectorWorker._stage3_owned_slab_tags(
        worker, tags, [5 * bpr + 7, 5 * bpr + 9]
    )
    assert got == ["mm3.kv.l0", "mm3.idx.l0", "mm3.draft.l60.o5"]
    worker._stage3_owned_slabs = 0
    assert tc.TPURaidenConnectorWorker._stage3_owned_slab_tags(worker, tags, [1]) == tags


def _impl(bm=False):
    impl = object.__new__(PallasAttentionBackendImpl)
    impl._bm_kernel = bm
    impl._owner_slab = None
    return impl


def test_layer_maps_block_tables_only_when_bound():
    impl = _impl()
    md = types.SimpleNamespace(block_tables=torch.tensor([0, 7, 33, 63]))
    assert impl.kernel_block_tables(md) is md.block_tables
    impl.set_owner_slab(16, 4)
    assert impl.kernel_block_tables(md).tolist() == [0, 7 * 4, 1 * 4 + 2, 15 * 4 + 3]
    with pytest.raises(NotImplementedError, match="BLOCK_MAJOR"):
        _impl(bm=True).set_owner_slab(16, 4)
    with pytest.raises(ValueError):
        _impl().set_owner_slab(16, 1)


def test_owner_slab_refuses_int16_overflow():
    impl = _impl()
    impl.set_owner_slab(2048, 16)  # 32768 engine blocks
    md16 = types.SimpleNamespace(block_tables=torch.tensor([0, 5], dtype=torch.int16))
    with pytest.raises(ValueError, match="int16"):
        impl.kernel_block_tables(md16)
    md32 = types.SimpleNamespace(block_tables=torch.tensor([0, 2049], dtype=torch.int32))
    assert impl.kernel_block_tables(md32).tolist() == [0, 1 * 16 + 1]
    small = _impl()
    small.set_owner_slab(16, 4)
    md = types.SimpleNamespace(block_tables=torch.tensor([7], dtype=torch.int16))
    assert small.kernel_block_tables(md).tolist() == [28]


def _manager(impl):
    module = types.SimpleNamespace(impl=impl)
    runner = types.SimpleNamespace(
        kv_rank_draft_slabs={},
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(
                static_forward_context={"draft.0": module}
            )
        ),
    )
    manager = object.__new__(KVCacheManager)
    manager.runner = runner
    return manager, runner


def test_allocate_draft_slab_gives_the_model_a_view_of_the_base():
    impl = _impl()
    manager, runner = _manager(impl)
    shapes = []

    def allocate(shape):
        shapes.append(shape)
        return torch.arange(int(np.prod(shape)), dtype=torch.int32).reshape(shape)

    view = manager._allocate_draft_slab("draft.0", (8 * 5, *PAGE), 5, allocate)
    base = runner.kv_rank_draft_slabs["draft.0"]
    assert shapes == [(5, 8, *PAGE)]
    assert tuple(view.shape) == (40, *PAGE)
    assert view.data_ptr() == base.data_ptr()
    assert view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    assert impl._owner_slab == (5, 8)
    # Engine block b reads base [b % 5, b // 5] through the remapped row.
    for b in (0, 6, 39):
        row = int(owner_slab_rows(torch.tensor(b), 5, 8))
        assert torch.equal(view[row], base[b % 5, b // 5])
    with pytest.raises(ValueError, match="multiple"):
        manager._allocate_draft_slab("draft.0", (41, *PAGE), 5, allocate)
    plain, plain_runner = _manager(types.SimpleNamespace())
    with pytest.raises(NotImplementedError, match="owner slab"):
        plain._allocate_draft_slab("draft.0", (40, *PAGE), 5, allocate)
    assert plain_runner.kv_rank_draft_slabs == {}


def test_slab_write_and_attend_equal_the_engine_layout():
    """The DSpark draft's write and cached attention (`cp_draft_attention`,
    interpret mode) on an owner-minor cache at remapped block tables put every
    engine block's page at base [b % bpr, b // bpr] and attend exactly as on
    the engine-major cache."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    split, head_ranks, block, d, heads, q_block = 4, 2, 128, 128, 4, 7
    bpr, parts = 6, 4
    rng = np.random.default_rng(1)
    ctx = [300, 37]
    owners = [3, 1]
    cols = -(-(max(ctx) + q_block) // block)
    tables = np.zeros((len(ctx), cols), np.int32)
    for r, owner in enumerate(owners):
        tables[r] = owner * bpr + 1 + rng.permutation(bpr - 1)[:cols]
    rows = owner_slab_rows(torch.from_numpy(tables), bpr, parts).numpy()
    shape = tuple(
        PallasAttentionBackend.get_kv_cache_shape(
            bpr * parts, block // split, split // head_ranks, d, torch.float8_e4m3fn
        )
    )
    n_ctx = sum(ctx)
    k = jnp.asarray(rng.standard_normal((n_ctx, 1, d)), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((n_ctx, 1, d)), jnp.bfloat16)
    cu = jnp.asarray(np.concatenate([[0], np.cumsum(ctx)]), jnp.int32)
    q = jnp.asarray(rng.standard_normal((len(ctx) * q_block, heads, d)), jnp.bfloat16)
    cu_q = jnp.asarray(np.arange(len(ctx) + 1) * q_block, jnp.int32)
    seq_q = jnp.asarray(np.asarray(ctx) + q_block, jnp.int32)

    def as_bytes(x):
        return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))

    for rank in range(head_ranks):
        kw = dict(dcp=split, head_ranks=head_ranks, rank=jnp.int32(rank),
                  k_scale=0.05, v_scale=0.04, interpret=True)  # fmt: skip

        def write(t, kw=kw):
            return cda.write_kv(
                jnp.zeros(shape, jnp.float8_e4m3fn), k, v,
                jnp.asarray(ctx, jnp.int32), jnp.asarray(t), cu, **kw,
            )  # fmt: skip

        caches = {"engine": write(tables), "slab": write(rows)}
        engine = as_bytes(caches["engine"])
        assert engine.any()
        want = engine.reshape(parts, bpr, *engine.shape[1:]).swapaxes(0, 1)
        got = as_bytes(caches["slab"]).reshape(want.shape)
        np.testing.assert_array_equal(got, want)
        # Negative control: the slab cache written at engine ids is not it.
        assert not np.array_equal(as_bytes(write(tables)).reshape(want.shape), want)
        outs = {}
        for name, t in (("engine", tables), ("slab", rows)):
            outs[name] = cda.attend_cached(
                q, caches[name], seq_q, jnp.asarray(t), cu_q,
                head_ranks=head_ranks, max_query_len=q_block, sliding_window=256,
                sm_scale=1 / np.sqrt(d), dcp=split, rank=jnp.int32(rank),
                k_scale=0.05, v_scale=0.04, interpret=True, uniform_blocks=True,
            )  # fmt: skip
        for a, b in zip(outs["engine"], outs["slab"], strict=True):
            a = np.asarray(a.astype(jnp.float32))
            b = np.asarray(b.astype(jnp.float32))
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


# Served-rank geometry for the layout fingerprint: a rank-4 target page and a
# rank-5 draft page (`measured_minimax_m3_layout_fingerprint`).
KV_PAGE = (4, 4, 128)
DRAFT_PAGE = (2, 1, 4, 128)


def _tiles(shape):
    return ((shape[-2], 128), (shape[-2], 1))


def _materialized_only_getter(tensor):
    """torch_tpu's layout query: a view has no materialized layout of its own;
    a materialized buffer reports the natural order and packed tiles."""
    if tensor._base is not None:
        return None
    rank = tensor.dim()
    page = tuple(tensor.shape[2:]) if rank == 6 else tuple(tensor.shape[1:])
    return (tuple(range(rank - 1, -1, -1)), _tiles(page), 0)


def _fp_manifest(kv_blocks, draft):
    kv = _allocate((kv_blocks, *KV_PAGE))
    return rpm.PoolManifest(
        binding="private_typed",
        storages=[kv, draft],
        pools=[
            _entry("mm3.kv.l0", "layers.0.kv", 0, kv),
            _entry("mm3.draft.l60", "draft.0", 1, draft),
        ],
    )


def _owned_fingerprint(manifest, **kwargs):
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as lf

    return lf.measured_minimax_m3_layout_fingerprint(
        manifest, page_tokens=128, tp_size=4, dcp_size=1, interleave_size=1,
        request_owned=True, draft_page_token_heads=16,
        package_version=lambda _: "0", **kwargs,
    )  # fmt: skip


def _decode_slab_manifest(bpr, parts):
    base = _allocate((bpr, parts, *DRAFT_PAGE))
    manifest = _fp_manifest(bpr, base.view(bpr * parts, *DRAFT_PAGE))
    out, storages = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases={"draft.0": base}
    )
    view_bases = {
        i: s for i, (s, t) in enumerate(zip(storages, out.storages)) if s is not t
    }
    return out, view_bases, base


def test_slab_view_layout_is_measured_through_its_base():
    """The decode's draft storage is a view (no materialized layout, what
    j-dcc1bfea hit); its layout derives from the base and fingerprints like
    the producer's plain draft pool of the same page."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as lf

    bpr, parts = 12, 4
    decode, view_bases, base = _decode_slab_manifest(bpr, parts)
    assert view_bases == {1: base}
    producer, _ = rpm.request_owned_draft_slabs(
        _fp_manifest(40, _allocate((40, *DRAFT_PAGE))), parts, consumer=False
    )
    getter = _materialized_only_getter
    with pytest.raises(RuntimeError, match="no materialized TPU layout"):
        lf._measure_packed_row_layouts(
            decode, page_tokens=None, layout_getter=lambda t: None,
            include_page_shape=True,
        )  # fmt: skip
    plain = lf._measure_packed_row_layouts(
        producer, page_tokens=None, layout_getter=getter, include_page_shape=True
    )
    for bases in (view_bases, None):  # explicit bases, else the view's _base
        derived = lf._measure_packed_row_layouts(
            decode, page_tokens=None, layout_getter=getter,
            include_page_shape=True, view_bases=bases,
        )  # fmt: skip
        assert derived == plain
        assert derived[rpm.TAG_MM3_DRAFT]["minor_to_major"] == [4, 3, 2, 1, 0]
        fp_d, payload_d = _owned_fingerprint(
            decode, layout_getter=getter, view_bases=bases
        )
        fp_p, payload_p = _owned_fingerprint(producer, layout_getter=getter)
        assert fp_d == fp_p
        assert payload_d["layouts"][rpm.TAG_MM3_DRAFT] == {
            "dtype_tag": "u8",
            "pool_count": parts,
            "token_head_bytes": int(np.prod(DRAFT_PAGE)) // 16,
        }


@pytest.mark.parametrize(
    "layout,match",
    [
        # The owner dim more minor than the block dim: not a merged view.
        (((5, 4, 3, 2, 0, 1), _tiles(DRAFT_PAGE), 0), "two most-major"),
        # The owner dim between page dims.
        (((5, 4, 3, 1, 2, 0), _tiles(DRAFT_PAGE), 0), "two most-major"),
        # A tile reaching the owner dim.
        (((5, 4, 3, 2, 1, 0), ((1, 1, 1, 1, 4, 128),), 0), "two most-major"),
        (None, "base .* has no materialized TPU layout"),
    ],
)
def test_slab_view_refuses_an_incompatible_base_layout(layout, match):
    bpr, parts = 12, 4
    decode, view_bases, base = _decode_slab_manifest(bpr, parts)

    def getter(tensor):
        if tensor is base:
            return layout
        return _materialized_only_getter(tensor)

    with pytest.raises(RuntimeError, match=match):
        _owned_fingerprint(decode, layout_getter=getter, view_bases=view_bases)


def test_slab_view_refuses_a_base_that_is_not_its_merged_shape():
    from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as lf

    bpr, parts = 12, 4
    decode, _, _ = _decode_slab_manifest(bpr, parts)
    other = _allocate((bpr, parts + 1, *DRAFT_PAGE))
    with pytest.raises(RuntimeError, match="not a \\[a \\* b, \\*page\\] view"):
        lf._measure_packed_row_layouts(
            decode, page_tokens=None, layout_getter=_materialized_only_getter,
            include_page_shape=True, view_bases={1: other},
        )  # fmt: skip


def test_materialized_storages_never_read_a_base():
    """Off the slab path the measured layout is used as is; a base given for a
    materialized storage is ignored, and a non-view with no layout raises."""
    manifest = _fp_manifest(40, _allocate((40, *DRAFT_PAGE)))
    calls = []

    def getter(tensor):
        calls.append(tuple(tensor.shape))
        return _materialized_only_getter(tensor)

    fp, _ = _owned_fingerprint(manifest, layout_getter=getter)
    fp_with, _ = _owned_fingerprint(
        manifest, layout_getter=getter, view_bases={1: _allocate((5, 8, *DRAFT_PAGE))}
    )
    assert fp == fp_with
    assert calls == [(40, *KV_PAGE), (40, *DRAFT_PAGE)] * 2
    with pytest.raises(RuntimeError, match="mm3.kv.l0 storage has no materialized"):
        _owned_fingerprint(manifest, layout_getter=lambda t: None)


def test_pipeline_stages_pair_with_the_slab_view_decode():
    """A pipeline producer (per-layer tags, the draft on the last stage only,
    plain [blocks, *page] draft pools) and a request-owned decode whose draft
    is the slab view measure, validate and fingerprint alike under
    ``request_owned`` + ``layer_subset`` on both peers."""
    bpr, parts = 12, 4
    decode, view_bases, _ = _decode_slab_manifest(bpr, parts)
    getter = _materialized_only_getter
    kv = _allocate((40, *KV_PAGE))
    first = rpm.PoolManifest(
        binding="private_typed",
        storages=[kv],
        pools=[_entry("mm3.kv.l0", "layers.0.kv", 0, kv)],
    )
    last, _ = rpm.request_owned_draft_slabs(
        _fp_manifest(40, _allocate((40, *DRAFT_PAGE))), parts, consumer=False
    )
    fps = {
        name: _owned_fingerprint(m, layout_getter=getter, layer_subset=True, **kw)
        for name, m, kw in (
            ("decode", decode, {"view_bases": view_bases}),
            ("first", first, {}),
            ("last", last, {}),
        )
    }
    assert fps["decode"] == fps["first"] == fps["last"]
    assert rpm.TAG_MM3_DRAFT not in fps["decode"][1]["layouts"]
    # The decode's slab view is still measured (and so still validated).
    with pytest.raises(RuntimeError, match="base .* no materialized TPU layout"):
        _owned_fingerprint(
            decode, layout_getter=lambda t: None if t.dim() >= 5 else getter(t),
            layer_subset=True, view_bases=view_bases,
        )  # fmt: skip


@pytest.mark.parametrize(
    ("leases", "hints", "blocks", "want"),
    [
        (2, [8192, 8192], [11850, 11850], 1),  # served D: 2 x 8192 >= 11850
        (8, [512, 512], [11850, 11850], 8),  # fits: unchanged
        (8, [512, 0, 1], [2000, 10, 4], 3),  # page pools (hint > 1) only
        (2, [8192], [8000], 2),  # one lease cannot fit: unchanged (full mirror)
    ],
)
def test_fit_staging_leases(leases, hints, blocks, want):
    pools = [types.SimpleNamespace(num_blocks=b) for b in blocks]
    assert tc._fit_staging_leases(leases, hints, pools) == want


def test_allocate_draft_slab_materializes_the_base_on_tpu(monkeypatch):
    # The base is synced in its own shape before any consumer sees the view:
    # a deferred buffer first consumed through the [P * bpr] view would take
    # that shape and the transfer engine would refuse the base.
    synced = []
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors", lambda ts: synced.extend(ts)
    )

    class _TpuTensor(torch.Tensor):
        @property
        def device(self):
            return types.SimpleNamespace(type="tpu")

    impl = _impl()
    manager, runner = _manager(impl)

    def allocate(shape):
        return torch.zeros(shape, dtype=torch.int32).as_subclass(_TpuTensor)

    manager._allocate_draft_slab("draft.0", (8 * 5, *PAGE), 5, allocate)
    base = runner.kv_rank_draft_slabs["draft.0"]
    assert len(synced) == 1 and synced[0] is base
    assert tuple(synced[0].shape) == (5, 8, *PAGE)
    # CPU tensors (the other tests) are not synced.
    synced.clear()
    manager._allocate_draft_slab(
        "draft.0", (8 * 5, *PAGE), 5, lambda s: torch.zeros(s, dtype=torch.int32)
    )
    assert synced == []


@pytest.mark.parametrize("bpr,parts", [(37, 8)])
def test_decode_landing_pools_wrap_one_slice_per_block(bpr, parts):
    """``landing``: native wraps a ``[bpr, *page]`` landing buffer per draft
    layer and every owner's pool spans it from offset 0, one landing row per
    block: a pool block is exactly one major-dimension slice."""
    manifest, bases = _decode(bpr, parts)
    page = int(np.prod(PAGE))
    landing = {
        name: _allocate((bpr, *base.shape[2:]), dtype=base.dtype)
        for name, base in bases.items()
    }
    out, storages = rpm.request_owned_draft_slabs(
        manifest, parts, consumer=True, slab_bases=bases, flat=True, landing=landing
    )
    _native_accepts(storages)
    assert [storages[1 + i] for i in range(len(bases))] == list(landing.values())
    draft = [p for p in out.pools if rpm.class_tag(p.tag) == rpm.TAG_MM3_DRAFT]
    assert len(draft) == parts * len(bases)
    for pool in draft:
        assert (pool.base_offset_bytes, pool.block_stride_bytes, pool.num_blocks) == (
            0,
            page,
            bpr,
        )
        assert storages[pool.storage_index].nbytes == bpr * page
    bad = {name: torch.zeros((bpr + 1, *PAGE)) for name in bases}
    with pytest.raises(rpm.ManifestError, match="landing"):
        rpm.request_owned_draft_slabs(
            manifest, parts, consumer=True, slab_bases=bases, flat=True, landing=bad
        )
