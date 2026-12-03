# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""The DSpark ring of a PP8 prefill: the last stage keeps the slots of the
ring layers before it in the last MLA layer's pool (pools.ring_pool_slots).
It writes the same rows as PP4's last stage, reads them back for a resumed
request, and the KV transfer brings them to a decoder that reads the same
ring."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_kda_state_fanout_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    measured_kimi_k3_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import split_layer_tag
from vllm_torchtpu.megakernel.kimi_k3 import pools
from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_stage import stage_plan
from vllm_torchtpu.megakernel.kimi_k3.layout import LAYOUT, STAGE_SPLIT
from vllm_torchtpu.megakernel.kimi_k3.pools import DRAFT_ROW0, DRAFT_ROWS

pytestmark = pytest.mark.cpu_test

CONFIG = dspark.DraftConfig(
    aux_layers=(76, 80, 84, 88, 92), mask_token=163839, markov_rank=512
)
RING = dspark.RING_STATE_LAYERS
LANES = dspark.RING_ROW_LANES
HELD = STAGE_SPLIT  # TP32 ranks per stage core
SHARE = dspark.RANKS // CONFIG.kv_heads
HEADS = HELD // SHARE
ROWS = LAYOUT.block_shape[0]  # a decode block's pool rows
ROW_BYTES = 2560
CORE = 5  # the stage core under test: decode ranks 20..23
DTYPES = {"bfloat16": torch.bfloat16, "float8_e4m3fn": torch.float8_e4m3fn}
PACKING = {"bfloat16": 2, "float8_e4m3fn": 4}


# ------------------------------------------------------------ placement
def test_slots_per_depth():
    pp4, pp8 = stage_plan(3, 4), stage_plan(7, 8)
    assert pools.ring_pool_slots(pp4["kda_layers"], RING) == 0
    assert pools.ring_pool_slots(pp8["kda_layers"], RING) == 9
    assert pools.RING_POOL_LAYER == 92 == pp8["last"] - 1
    assert pools.ring_pool_rows(9) == 105
    assert pools.ring_pool_pages(9) == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
    # 6 KDA blocks' draft rows and 3 pages of 105 rows: the packed ring.
    assert 6 * DRAFT_ROWS + 3 * pools.ring_pool_rows(9) == RING * DRAFT_ROWS
    assert dspark.ring_rows(CONFIG) // 2 + 1 <= RING * DRAFT_ROWS
    with pytest.raises(NotImplementedError):
        pools.ring_pool_slots(2, RING)
    # Slot j's page is a block of KDA group j % 3, as slot j's own block.
    first = pools.KDA_LAYERS - RING
    held = pools.KDA_LAYERS - 6
    for j in range(9):
        assert (first + j) % 3 == (held + j % 3) % 3
    assert [LAYOUT.state_layers[held + g] for g in range(3)] == [84, 85, 86]


def _vllm_config(role, pp=1, ring=True):
    return types.SimpleNamespace(
        role=role,
        ring=ring,
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=pp),
    )


@pytest.fixture
def fake_backend(monkeypatch):
    from vllm_torchtpu.megakernel import backend

    monkeypatch.setattr(backend, "role", lambda c: c.role)
    monkeypatch.setattr(
        backend, "draft_ring_rows", lambda c: DRAFT_ROWS if c.ring else 0
    )
    monkeypatch.setattr(backend, "packed_kda_states", lambda c: False)
    return backend


def test_pp8_ring_keeps_kda_states_unpacked(monkeypatch):
    from vllm_torchtpu.megakernel import backend

    monkeypatch.setattr(backend, "role", lambda c: c.role)
    monkeypatch.setattr(
        backend, "draft_ring_rows", lambda c: DRAFT_ROWS if c.ring else 0
    )

    def config(pp, ring=True):
        return types.SimpleNamespace(
            role="prefill",
            ring=ring,
            parallel_config=types.SimpleNamespace(pipeline_parallel_size=pp),
            model_config=types.SimpleNamespace(architecture=backend.K31_ARCHITECTURE),
            cache_config=types.SimpleNamespace(cache_dtype="fp8"),
        )

    assert backend.packed_kda_states(config(4))
    assert backend.ring_sites(config(4)).index_layers
    assert not backend.packed_kda_states(config(8))
    assert backend.ring_sites(config(8)).block_layers == (84, 85, 86)
    assert backend.packed_kda_states(config(8, ring=False))
    assert backend.ring_sites(config(8, ring=False)) is None
    for units, packed in (("64", False), ("32", True)):
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", units)
        decode = config(1)
        decode.role = "decode"
        assert backend.packed_kda_states(decode) == packed


def test_backend_slots_and_sites(fake_backend, monkeypatch):
    b = fake_backend
    assert b.ring_pool_slots(_vllm_config("prefill", 8)) == 9
    assert b.ring_pool_slots(_vllm_config("prefill", 4)) == 0
    assert b.ring_pool_slots(_vllm_config("prefill", 1)) == 0
    assert b.ring_pool_slots(_vllm_config("prefill", 8, ring=False)) == 0
    assert b.ring_sites(_vllm_config("prefill", 4)) is None
    sites = b.ring_sites(_vllm_config("prefill", 8))
    assert sites == rpm.KimiRingSites(92, 105, (84, 85, 86))
    # The decode follows the producer's source units (8 per stage).
    for units, slots in (("64", 9), ("32", 0), ("8", 0)):
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", units)
        assert b.ring_pool_slots(_vllm_config("decode", 1)) == slots
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "64")
    assert b.ring_sites(_vllm_config("decode", 1)) == sites
    assert b.ring_pool_slots(_vllm_config("decode", 1, ring=False)) == 0


# ------------------------------------------------------------ host fakes
def _rows(pool, dtype):
    """A pool ``[blocks, rows, packing, lanes]`` as ``dtype`` rows."""
    blocks, rows = pool.shape[:2]
    if pool.dtype == dtype:
        return pool.reshape(blocks, rows, -1)
    ratio = jnp.dtype(dtype).itemsize // jnp.dtype(pool.dtype).itemsize
    return jax.lax.bitcast_convert_type(pool.reshape(blocks, rows, -1, ratio), dtype)


def _gather(pool, ids, *, tok0, ntok, out_dtype, out_lanes=None, split=1):
    assert split == 1 and out_lanes is None
    return _rows(pool, out_dtype)[ids, tok0 : tok0 + ntok]


def _scatter(pool, vals, ids, *, tok0, ntok, split=1):
    assert split == 1
    rows = _rows(pool, vals.dtype)
    rows = rows.at[ids, tok0 : tok0 + ntok].set(vals.reshape(ids.shape[0], ntok, -1))
    if rows.dtype != pool.dtype:
        rows = jax.lax.bitcast_convert_type(rows, pool.dtype)
    return rows.reshape(pool.shape)


def _as_jax(t):
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.view(torch.int16).numpy()).view(jnp.bfloat16)
    if t.dtype == torch.float8_e4m3fn:
        return jnp.asarray(t.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)
    return jnp.asarray(t.numpy())


def _as_torch(a):
    a = np.array(a)
    if a.dtype.name == "bfloat16":
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if a.dtype.name == "float8_e4m3fn":
        return torch.from_numpy(a.view(np.uint8)).view(torch.float8_e4m3fn)
    return torch.from_numpy(a)


def _bytes(t):
    """A torch pool's bytes, ``[blocks, rows, row bytes]``."""
    return t.view(torch.uint8).numpy().reshape(t.shape[0], t.shape[1], -1)


def _cpu_sharded_jax_op(name, fn, *, mesh, output_partition_specs, **_):
    """``sharded_jax_op`` on the host: the op register_op builds (its
    shard_map over a one-device mesh)."""

    def call(*args):
        out = fn(*map(_as_jax, args))
        assert isinstance(out, tuple) and len(out) == len(output_partition_specs)
        return tuple(map(_as_torch, out))

    return call


@pytest.fixture
def host_ops(monkeypatch):
    from vllm_torchtpu.kernels import pool_adapters
    from vllm_torchtpu.megakernel import bridge
    from vllm_torchtpu.megakernel.kimi_k3 import stage as stage_module

    monkeypatch.setattr(bridge, "sharded_jax_op", _cpu_sharded_jax_op)
    monkeypatch.setattr(pool_adapters, "gather_region", _gather)
    monkeypatch.setattr(pool_adapters, "scatter_region", _scatter)
    monkeypatch.setattr(
        stage_module,
        "_device_i32",
        lambda v: torch.tensor(np.asarray(v), dtype=torch.int32),
    )
    return stage_module


# ------------------------------------------------------------ the stages
# The last stage's pools: PP4 holds tensors 18..23 (KDA 54..68, MLA 75..92),
# PP8 tensors 21..23 (KDA 63..68, MLA 87, 91, 92); tensor t holds KDA layers
# 3t..3t+2 (groups 0, 1, 2) and MLA layer t.
LAST = {4: (18, 15), 8: (21, 6)}


def _stage(stage_module, stages, dtype, blocks, seed):
    from jax.sharding import Mesh

    from vllm_torchtpu.megakernel.kimi_k3.draft_ring import StageRing

    first, kda = LAST[stages]
    tensors = 24 - first
    rng = np.random.default_rng(seed)
    item = 2 if dtype == "bfloat16" else 1
    shape = (blocks, STAGE_SPLIT * ROWS, PACKING[dtype], 640 * item)
    st = object.__new__(stage_module.KimiPrefillStage)
    st.stage, st.stages = stages - 1, stages
    st.mesh = Mesh(np.array(jax.devices("cpu")[:1]), (stage_module.AXIS,))
    st._ops, st._index = {}, None
    st._raw = [
        torch.from_numpy(rng.integers(0, 256, shape, np.uint8)).view(DTYPES[dtype])
        for _ in range(tensors)
    ]
    st._kda_raw = tuple(k // 3 for k in range(kda))
    st._mla_raw = tuple(range(tensors))
    st.ring_pool_slots = pools.ring_pool_slots(kda, RING)
    ring = types.SimpleNamespace(dspark=dspark, config=CONFIG, held=HELD, heads=HEADS)
    ring.pack = lambda caches, metas: StageRing.pack(ring, caches, metas)
    st.ring = ring
    st._kda_segments = st._kda_raw  # unpacked: one state block per KDA layer
    st._kda_groups = [(k % 3, None) for k in range(kda)]
    st._index_slot = {}
    st._ring_sites = st._place_ring()
    return st


def _rings(n, seed):
    rng = np.random.default_rng(seed)
    shape = (n, HEADS, CONFIG.layers, CONFIG.window, 2 * CONFIG.head_dim)
    rings = jnp.asarray(rng.standard_normal(shape, np.float32), jnp.bfloat16)
    metas = jnp.asarray([[4096 + 512 * i, 2048 + i] for i in range(n)], jnp.int32)
    packed = jnp.stack(
        [dspark.pack_ring(rings[:, g // SHARE], metas, g % 2) for g in range(HELD)],
        axis=1,
    )  # [n, held, 15, 35, lanes]
    return rings, metas, packed


def _group_blocks(n):
    """Sequence i's state block of KDA group g: 1 + 3 i + g."""
    return np.array([[1 + 3 * i + g for g in range(3)] for i in range(n)], np.int32)


def _finals(groups, kda):
    """Per sequence, the block of each of the stage's KDA layers (group k % 3)."""
    return np.array([[row[k % 3] for k in range(kda)] for row in groups], np.int32)


def _write(st, rings, metas, groups):
    kda = len(st._kda_raw)
    st._write_rings(
        [
            (_as_torch(rings[i : i + 1]), _as_torch(metas[i]))
            for i in range(rings.shape[0])
        ],
        _finals(groups, kda).reshape(-1),
    )


def _stage_slots(st, groups):
    """An independent read of one sequence's 15 ring slots per held rank from
    a stage's pools (bytes, ``[held, 15, 35, row bytes]``)."""
    raw = [_bytes(t) for t in st._raw]
    slots = st.ring_pool_slots
    out = np.zeros((HELD, RING, DRAFT_ROWS, ROW_BYTES), np.uint8)
    for i in range(HELD):
        for j in range(RING):
            if j < slots:
                block, row = groups[j % 3], DRAFT_ROWS * (j // 3)
                tensor = raw[len(raw) - 1]  # the pool of layer 92
            else:
                k = j - slots
                block, row = groups[k % 3], DRAFT_ROW0
                tensor = raw[st._kda_raw[k]]
            first = ROWS * i + row
            out[i, j] = tensor[block, first : first + DRAFT_ROWS]
    return out


def _packed_bytes(packed):
    return np.asarray(packed).view(np.uint8).reshape(*packed.shape[:-1], ROW_BYTES)


def _ring_rows(st, groups):
    """Each pool's rows the ring's placement covers for these blocks."""
    mask = [np.zeros(_bytes(t).shape[:2], bool) for t in st._raw]
    slots = st.ring_pool_slots
    for i in range(HELD):
        for j in range(RING):
            if j < slots:
                index, block, row = len(mask) - 1, groups[j % 3], DRAFT_ROWS * (j // 3)
            else:
                k = j - slots
                index, block, row = st._kda_raw[k], groups[k % 3], DRAFT_ROW0
            mask[index][block, ROWS * i + row : ROWS * i + row + DRAFT_ROWS] = True
    return mask


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_pp8_last_stage_writes_the_pp4_rows(host_ops, dtype):
    n, blocks = 2, 8
    rings, metas, packed = _rings(n, 0)
    groups = _group_blocks(n)
    stages = {s: _stage(host_ops, s, dtype, blocks, s) for s in (4, 8)}
    before = {s: [_bytes(t).copy() for t in st._raw] for s, st in stages.items()}
    for st in stages.values():
        _write(st, rings, metas, groups)
    want = _packed_bytes(packed)
    for i in range(n):
        pp4 = _stage_slots(stages[4], groups[i])
        pp8 = _stage_slots(stages[8], groups[i])
        np.testing.assert_array_equal(pp4, want[i])
        np.testing.assert_array_equal(pp8, pp4)
    # Nothing outside the ring's rows changes (KDA states, MLA pages).
    for s, st in stages.items():
        masks = [m for m in _ring_rows(st, groups[0])]
        for i in range(1, n):
            for m, more in zip(masks, _ring_rows(st, groups[i]), strict=True):
                m |= more
        for old, t, m in zip(before[s], st._raw, masks, strict=True):
            np.testing.assert_array_equal(_bytes(t)[~m], old[~m])


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_resumed_request_reads_the_ring_back(host_ops, dtype):
    n, blocks = 2, 12
    rings, metas, _ = _rings(n, 1)
    groups = _group_blocks(n)
    for stages in (4, 8):
        st = _stage(host_ops, stages, dtype, blocks, 10 + stages)
        _write(st, rings, metas, groups)
        kda = len(st._kda_raw)
        for i in range(n):
            cache, meta = st._read_ring(
                _finals(groups[i : i + 1], kda)[0], int(metas[i, 0])
            )
            np.testing.assert_array_equal(
                cache[0].view(torch.int16).numpy(),
                _as_torch(rings[i]).view(torch.int16).numpy(),
            )
            np.testing.assert_array_equal(meta.numpy(), np.asarray(metas[i]))
        # Another length: an empty ring covering it.
        _, meta = st._read_ring(_finals(groups[:1], kda)[0], int(metas[0, 0]) + 512)
        assert meta.numpy().tolist() == [int(metas[0, 0]) + 512] * 2
        # A copy-on-write copy (whole blocks of every stage pool) carries it.
        moved = np.array([9, 10, 11], np.int32)
        st._copy_blocks([(int(a), int(b)) for a, b in zip(groups[1], moved)])
        cache, meta = st._read_ring(_finals(moved[None], kda)[0], int(metas[1, 0]))
        np.testing.assert_array_equal(
            cache[0].view(torch.int16).numpy(),
            _as_torch(rings[1]).view(torch.int16).numpy(),
        )
        # The host store saves and loads whole block rows of every stage pool:
        # a request restored into other blocks gets its ring back.
        saved = [t[groups[0]].clone() for t in st._raw]
        for t in st._raw:
            t[groups[0]] = 0
        restored = np.array([6, 7, 8], np.int32)
        for t, rows in zip(st._raw, saved, strict=True):
            t[restored] = rows
        cache, meta = st._read_ring(_finals(restored[None], kda)[0], int(metas[0, 0]))
        np.testing.assert_array_equal(
            cache[0].view(torch.int16).numpy(),
            _as_torch(rings[0]).view(torch.int16).numpy(),
        )
        np.testing.assert_array_equal(meta.numpy(), np.asarray(metas[0]))


# ------------------------------------------------------------ the transfer
def _layer_name(layer):
    kind = "attn" if pools.is_mla_layer(layer) else "kda"
    return f"model.layers.{layer}.self_attn.{kind}"


def _manifest(layers, tensors, sub_blocks, ring, dtype):
    """A Kimi pool manifest for ``layers`` over ``tensors`` (by tensor index
    t: MLA layer t and KDA layers 3t..3t+2), vLLM's groups: the MLA layers,
    then KDA groups 0, 1, 2."""
    from tests.distributed.raiden_test_utils import FakeTensor

    rows = ROWS * sub_blocks
    item = 2 if dtype == "bfloat16" else 1
    fakes = {
        t: FakeTensor((4, rows, PACKING[dtype], 640), item, dtype=f"torch.{dtype}")
        for t in tensors
    }
    stacked = 3 * sub_blocks
    state_spec = types.SimpleNamespace(
        shapes=((3, 3, stacked, 128), (stacked, 128, 128)),
        dtypes=("torch.float32", "torch.float32"),
        page_size_bytes=rows * ROW_BYTES,
    )
    mla_spec = types.SimpleNamespace(
        block_size=rows * PACKING[dtype], page_size_bytes=rows * ROW_BYTES
    )
    named, ordinals = {}, {}
    groups = [types.SimpleNamespace(layer_names=[], kv_cache_spec=mla_spec)] + [
        types.SimpleNamespace(layer_names=[], kv_cache_spec=state_spec)
        for _ in range(3)
    ]
    for layer in layers:
        name = _layer_name(layer)
        if pools.is_mla_layer(layer):
            named[name] = fakes[pools.mla_state_index(layer)]
            groups[0].layer_names.append(name)
        else:
            k = pools.kda_state_index(layer)
            named[name] = [fakes[k // 3]]
            groups[1 + k % 3].layer_names.append(name)
            ordinals[name] = k % 3
    manifest = rpm.build_kimi_k3_pool_manifest(
        named_kv_caches=named,
        kv_cache_groups=groups,
        raw_tensors=list(fakes.values()),
        mamba_group_ordinal_by_layer=ordinals,
        extra_state_rows=DRAFT_ROWS,
        per_layer_tags=True,
        sub_blocks=sub_blocks,
        ring=ring,
    )
    return manifest, fakes


def _state_pairs(manifest):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector

    worker = types.SimpleNamespace(
        _raiden_manifest=manifest, _stage3_state_group_count=3
    )
    return tpu_connector.TPURaidenConnectorWorker._stage3_state_registration_tags(
        worker
    )


SITES = rpm.KimiRingSites(92, 105, (84, 85, 86))


def _producer(stages, dtype, ring):
    first = stage_plan(stages - 1, stages)["first"]
    tensors = range(LAST[stages][0], 24)
    return _manifest(range(first, 93), tensors, STAGE_SPLIT, ring, dtype)


def _consumer(dtype, ring):
    return _manifest(range(93), range(24), 1, ring, dtype)


@pytest.fixture
def per_layer_tags(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector

    monkeypatch.setattr(tpu_connector, "_use_per_layer_pool_tags", lambda: True)


def test_ring_pools_in_the_manifests(per_layer_tags):
    producer, _ = _producer(8, "bfloat16", SITES)
    consumer, _ = _consumer("bfloat16", SITES)
    ring_tags = sorted(p.tag for p in producer.pools if p.tag.startswith("kda.ring"))
    assert [split_layer_tag(t) for t in ring_tags] == [
        (f"kda.ring.pool.g{g}", 92) for g in range(3)
    ]
    assert ring_tags == sorted(
        p.tag for p in consumer.pools if p.tag.startswith("kda.ring")
    )
    pairs = dict(_state_pairs(producer))
    for tag in ring_tags:
        assert pairs[tag] == int(split_layer_tag(tag)[0][-1])
    assert set(pairs) <= set(dict(_state_pairs(consumer)))
    # Stage 6 has no ring pools (it does not hold layer 92).
    stage6, _ = _manifest(range(72, 84), range(18, 21), STAGE_SPLIT, SITES, "bfloat16")
    assert not [p for p in stage6.pools if p.tag.startswith("kda.ring")]
    # Without ring sites (PP4) the manifests are those without the argument.
    for build in (
        lambda r: _producer(4, "bfloat16", r),
        lambda r: _consumer("bfloat16", r),
    ):
        plain, _ = build(None)
        assert not [p for p in plain.pools if p.tag.startswith("kda.ring")]
    # The ring pools need per-layer tags.
    with pytest.raises(rpm.ManifestError, match="per-layer"):
        _manifest_without_layer_tags()


def _manifest_without_layer_tags():
    from tests.distributed.raiden_test_utils import FakeTensor

    fake = FakeTensor((4, ROWS, 2, 640), 2, dtype="torch.bfloat16")
    state = types.SimpleNamespace(
        shapes=((3, 3, 3, 128), (3, 128, 128)),
        dtypes=("torch.float32", "torch.float32"),
        page_size_bytes=ROWS * ROW_BYTES,
    )
    mla = types.SimpleNamespace(block_size=ROWS * 2, page_size_bytes=ROWS * ROW_BYTES)
    names = [_layer_name(92), _layer_name(84)]
    return rpm.build_kimi_k3_pool_manifest(
        named_kv_caches={names[0]: fake, names[1]: [fake]},
        kv_cache_groups=[
            types.SimpleNamespace(layer_names=[names[0]], kv_cache_spec=mla),
            types.SimpleNamespace(layer_names=[names[1]], kv_cache_spec=state),
        ],
        raw_tensors=[fake],
        mamba_group_ordinal_by_layer={names[1]: 0},
        extra_state_rows=DRAFT_ROWS,
        ring=SITES,
    )


def _fingerprint(manifest, fragments, ring, sub_blocks):
    return measured_kimi_k3_layout_fingerprint(
        manifest,
        page_tokens=ROWS * sub_blocks * 2,
        state_fragment_heads=3,
        state_fragments=fragments,
        layout_getter=lambda tensor: ([3, 2, 1, 0], [[2, 128], [2, 1]], 0),
        package_version=lambda package: "test",
        sub_blocks=sub_blocks,
        ring=ring,
    )


def test_fingerprints_pair_only_with_the_same_placement():
    pp8, _ = _producer(8, "bfloat16", SITES)
    pp4, _ = _producer(4, "bfloat16", None)
    decode_pp8, _ = _consumer("bfloat16", SITES)
    decode_pp4, _ = _consumer("bfloat16", None)
    fp8_stage = _fingerprint(pp8, 4, SITES, STAGE_SPLIT)
    fp4_stage = _fingerprint(pp4, 4, None, STAGE_SPLIT)
    fp8_decode = _fingerprint(decode_pp8, 1, SITES, 1)
    fp4_decode = _fingerprint(decode_pp4, 1, None, 1)
    assert fp8_stage[0] == fp8_decode[0]
    assert fp4_stage[0] == fp4_decode[0]
    assert fp8_stage[0] != fp4_decode[0] and fp4_stage[0] != fp8_decode[0]
    assert fp8_stage[1]["kda_ring"] == {
        "pool_layer": 92,
        "pool_rows": 105,
        "block_layers": (84, 85, 86),
    }
    assert "kda_ring" not in fp4_stage[1] and "kda_ring" not in fp4_decode[1]


def _live(block, pool):
    live = bytearray()
    for region in pool.regions:
        for unit in range(region.num_units):
            start = pool.base_offset_bytes + region.offset_bytes
            start += unit * region.stride_bytes
            live += block[start : start + region.unit_bytes * region.units_per_stride]
    return bytes(live)


def _place(block, pool, data):
    """Write a pool's compact live bytes into one physical block."""
    at = 0
    for region in pool.regions:
        for unit in range(region.num_units):
            start = pool.base_offset_bytes + region.offset_bytes
            start += unit * region.stride_bytes
            size = region.unit_bytes * region.units_per_stride
            block[start : start + size] = np.frombuffer(data[at : at + size], np.uint8)
            at += size
    assert at == len(data)


def _transfer(st, producer, fakes, consumer, consumer_fakes, src_groups, dst_groups):
    """Stage-3's state transfer of one request from stage core CORE: every
    state and ring pool's fan-out spans, landed in the decode ranks' blocks of
    the same tags. Returns the decode ranks' pools, ``{rank: {tensor: bytes
    [blocks, rows, row bytes]}}``."""
    tensor_of = {id(f): t for t, f in fakes.items()}
    position = {t: i for i, t in enumerate(sorted(fakes))}
    by_tag = {p.tag: p for p in consumer.pools}
    dst_tensor_of = {id(f): t for t, f in consumer_fakes.items()}
    decode = {
        4 * CORE + i: {t: np.zeros((16, ROWS, ROW_BYTES), np.uint8) for t in range(24)}
        for i in range(HELD)
    }
    for tag, ordinal in _state_pairs(producer):
        pool = next(p for p in producer.pools if p.tag == tag)
        tensor = tensor_of[id(producer.storages[pool.storage_index])]
        src = _bytes(st._raw[position[tensor]])[src_groups[ordinal]].reshape(-1)
        registration = lower_kda_state_fanout_spans(
            tag=tag,
            block_id=int(src_groups[ordinal]),
            transfer_rank=CORE,
            fan_out=STAGE_SPLIT,
            regions=pool.regions,
        )
        live = _live(src.tobytes(), pool)
        dst_pool = by_tag[tag]  # the decode has the same tags
        dst_tensor = dst_tensor_of[id(consumer.storages[dst_pool.storage_index])]
        for span in registration.spans:
            data = live[span.src_offset_bytes : span.src_offset_bytes + span.size_bytes]
            assert (
                span.dst_offset_bytes == 0
                and len(data) == dst_pool.live_bytes_per_block
            )
            block = decode[span.dst_unit_ordinal][dst_tensor][dst_groups[ordinal]]
            flat = block.reshape(-1)
            _place(flat, dst_pool, data)
    return decode


def _decode_ring(ranks, dtype, dst_groups, length, pool_slots, rank):
    """The decoder's ring import for decode rank ``rank`` (pools.ring_sites and
    pools.read_ring, then the partner join): ``(ring of its KV head, meta)``."""

    def raws(r):
        return [
            jnp.asarray(ranks[r][t].reshape(16, ROWS, -1))
            .view(jnp.uint8)
            .reshape(16, ROWS, PACKING[dtype], -1)
            .view(jnp.dtype(dtype))
            .reshape(16, ROWS, PACKING[dtype], 640)
            for t in range(24)
        ]

    blocks = jnp.asarray(
        [[dst_groups[k % 3] for k in range(pools.KDA_LAYERS)]], jnp.int32
    )
    kda_raw = [k // 3 for k in range(pools.KDA_LAYERS)]
    groups = [k % 3 for k in range(pools.KDA_LAYERS)]
    sites = pools.ring_sites(
        kda_raw, groups, False, 23, [], 0, dspark, CONFIG, pool_slots
    )
    halves = {
        r: pools.read_ring(
            raws(r), None, sites, lambda column: blocks[:, column], RING * DRAFT_ROWS
        ).reshape(RING, DRAFT_ROWS, LANES)
        for r in (rank, rank ^ 1)
    }
    return dspark.unpack_ring(CONFIG, halves[rank], halves[rank ^ 1], rank % 2, length)


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_decoder_reads_the_transferred_ring(host_ops, per_layer_tags, dtype):
    rings, metas, _ = _rings(1, 2)
    src = _group_blocks(1)[0]
    dst = np.array([13, 4, 9], np.int32)
    length = int(metas[0, 0])
    got = {}
    for stages, sites in ((4, None), (8, SITES)):
        st = _stage(host_ops, stages, dtype, 8, 20 + stages)
        _write(st, rings, metas, src[None])
        producer, fakes = _producer(stages, dtype, sites)
        consumer, consumer_fakes = _consumer(dtype, sites)
        ranks = _transfer(st, producer, fakes, consumer, consumer_fakes, src, dst)
        slots = st.ring_pool_slots
        for i in range(HELD):
            rank = 4 * CORE + i
            ring, meta = _decode_ring(ranks, dtype, dst, length, slots, rank)
            np.testing.assert_array_equal(
                np.asarray(ring), np.asarray(rings[0, i // SHARE])
            )
            np.testing.assert_array_equal(np.asarray(meta), np.asarray(metas[0]))
            got[stages, rank] = np.asarray(ring)
        if slots:
            # A decoder reading the PP4 placement takes other rows for slots
            # 0-8 (the header, in slot 14, still matches): only the
            # fingerprints keep it from pairing with this producer.
            ring, _ = _decode_ring(ranks, dtype, dst, length, 0, 4 * CORE)
            assert not np.array_equal(np.asarray(ring), np.asarray(rings[0, 0]))
    for i in range(HELD):
        np.testing.assert_array_equal(got[8, 4 * CORE + i], got[4, 4 * CORE + i])


def test_backend_slots_import_no_kernel_module():
    """The engine config computes the slots before the kernel config is
    installed: importing a kernel module there would fix it too early."""
    import subprocess
    import sys

    code = (
        "import sys, types\n"
        "from vllm_torchtpu.megakernel import backend\n"
        "backend.role = lambda c: 'prefill'\n"
        "backend.draft_ring_rows = lambda c: 35\n"
        "c = types.SimpleNamespace(parallel_config="
        "types.SimpleNamespace(pipeline_parallel_size=8))\n"
        "assert backend.ring_pool_slots(c) == 9 and backend.ring_sites(c)\n"
        "print([m for m in sys.modules if '.kimi_k3.kernels' in m"
        " or m.endswith('.kimi_k3.pools')])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip().splitlines()[-1] == "[]"


# ------------------------------------------------------------ the FP8 ring
@pytest.fixture
def fp8_ring(monkeypatch):
    """KernelConfig.draft_ring_fp8 on (rings as dspark.pack_ring_fp8 words)."""
    from vllm_torchtpu.megakernel.kimi_k3 import config as kernel_config

    fp8 = kernel_config.KernelConfig(draft_ring_fp8=True)
    monkeypatch.setattr(kernel_config, "active", lambda: fp8)


def _fp8_round_trip(ring):
    return dspark.ring_from_fp8(dspark.ring_to_fp8(ring), CONFIG.window)


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_fp8_ring_halves_land_in_the_bf16_rings_rows(host_ops, fp8_ring, dtype):
    """The FP8 ring's halves take the first rows of the same sites (PP4 and
    PP8 placements write the same bytes), and a resumed request reads back its
    dequantized ring."""
    n, blocks = 2, 12
    rings, metas, _ = _rings(n, 3)
    groups = _group_blocks(n)
    packed = jnp.stack(
        [dspark.pack_ring_fp8(rings[:, g // SHARE], metas, g % 2) for g in range(HELD)],
        axis=1,
    )  # [n, held, 15, 35, words]
    want = _packed_bytes(packed)
    used = dspark.ring_half_rows(CONFIG, True)
    slots = {}
    for stages in (4, 8):
        st = _stage(host_ops, stages, dtype, blocks, 30 + stages)
        _write(st, rings, metas, groups)
        kda = len(st._kda_raw)
        for i in range(n):
            got = _stage_slots(st, groups[i]).reshape(HELD, -1, ROW_BYTES)
            np.testing.assert_array_equal(
                got[:, :used], want[i].reshape(HELD, -1, ROW_BYTES)[:, :used]
            )
            slots[stages, i] = got
            cache, meta = st._read_ring(
                _finals(groups[i : i + 1], kda)[0], int(metas[i, 0])
            )
            np.testing.assert_array_equal(
                cache[0].view(torch.int16).numpy(),
                _as_torch(_fp8_round_trip(rings[i])).view(torch.int16).numpy(),
            )
            np.testing.assert_array_equal(meta.numpy(), np.asarray(metas[i]))
    for i in range(n):
        np.testing.assert_array_equal(slots[8, i], slots[4, i])


def _decode_ring_fp8(ranks, dtype, dst_groups, length, pool_slots, rank):
    """:func:`_decode_ring` of the FP8 ring: the words read as int32 and joined
    into the decoder's ring (uint8)."""

    def raws(r):
        return [
            jnp.asarray(ranks[r][t].reshape(16, ROWS, -1))
            .view(jnp.uint8)
            .reshape(16, ROWS, PACKING[dtype], -1)
            .view(jnp.dtype(dtype))
            .reshape(16, ROWS, PACKING[dtype], 640)
            for t in range(24)
        ]

    blocks = jnp.asarray(
        [[dst_groups[k % 3] for k in range(pools.KDA_LAYERS)]], jnp.int32
    )
    kda_raw = [k // 3 for k in range(pools.KDA_LAYERS)]
    groups = [k % 3 for k in range(pools.KDA_LAYERS)]
    sites = pools.ring_sites(
        kda_raw, groups, False, 23, [], 0, dspark, CONFIG, pool_slots
    )
    halves = {
        r: pools.read_ring(
            raws(r),
            None,
            sites,
            lambda column: blocks[:, column],
            RING * DRAFT_ROWS,
            dtype=jnp.int32,
        ).reshape(RING, DRAFT_ROWS, dspark.RING_ROW_WORDS)
        for r in (rank, rank ^ 1)
    }
    return dspark.unpack_ring_fp8(
        CONFIG, halves[rank], halves[rank ^ 1], rank % 2, length
    )


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_decoder_reads_the_transferred_fp8_ring(
    host_ops, per_layer_tags, fp8_ring, dtype
):
    """A stage core's FP8 rings, through the manifests' fan-out of its four
    TP32 ranks (PP4, and PP8 with the pool slots), are the decoders' FP8 rings
    byte for byte; a decoder expecting the BF16 ring finds none."""
    rings, metas, _ = _rings(1, 4)
    src = _group_blocks(1)[0]
    dst = np.array([13, 4, 9], np.int32)
    length = int(metas[0, 0])
    for stages, sites in ((4, None), (8, SITES)):
        st = _stage(host_ops, stages, dtype, 8, 40 + stages)
        _write(st, rings, metas, src[None])
        producer, fakes = _producer(stages, dtype, sites)
        consumer, consumer_fakes = _consumer(dtype, sites)
        ranks = _transfer(st, producer, fakes, consumer, consumer_fakes, src, dst)
        slots = st.ring_pool_slots
        for i in range(HELD):
            rank = 4 * CORE + i
            cache, meta = _decode_ring_fp8(ranks, dtype, dst, length, slots, rank)
            np.testing.assert_array_equal(
                np.asarray(cache), np.asarray(dspark.ring_to_fp8(rings[0, i // SHARE]))
            )
            np.testing.assert_array_equal(np.asarray(meta), np.asarray(metas[0]))
        _, meta = _decode_ring(ranks, dtype, dst, length, slots, 4 * CORE)
        assert np.asarray(meta).tolist() == [length, length]


def test_fp8_ring_fingerprints_pair_only_with_an_fp8_ring():
    pp8, _ = _producer(8, "bfloat16", SITES)
    decode, _ = _consumer("bfloat16", SITES)

    def fingerprint(manifest, fragments, sub_blocks, fp8):
        return measured_kimi_k3_layout_fingerprint(
            manifest,
            page_tokens=ROWS * sub_blocks * 2,
            state_fragment_heads=3,
            state_fragments=fragments,
            layout_getter=lambda tensor: ([3, 2, 1, 0], [[2, 128], [2, 1]], 0),
            package_version=lambda package: "test",
            sub_blocks=sub_blocks,
            ring=SITES,
            fp8_ring=fp8,
        )

    stage = {fp8: fingerprint(pp8, 4, STAGE_SPLIT, fp8)[0] for fp8 in (False, True)}
    consumer = {fp8: fingerprint(decode, 1, 1, fp8)[0] for fp8 in (False, True)}
    assert stage == consumer and stage[True] != stage[False]
    assert stage[False] == _fingerprint(pp8, 4, SITES, STAGE_SPLIT)[0]
