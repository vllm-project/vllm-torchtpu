"""Tests for Pallas in-place DMA gathered_draft kernels, chunk cap, and
draft_landing view selection (preventing 4.67G HLO temp & 5x936M copy OOMs)."""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from vllm_torchtpu.offload import gathered_draft as gd
from vllm_torchtpu.offload.raiden_staging import PoolGeometry


def _rand_pools(shapes, dtype, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for sh in shapes:
        raw = rng.integers(0, 256, size=sh, dtype=np.uint8)
        if dtype == jnp.float8_e4m3fn:
            # Avoid NaN bit patterns (0x7f / 0xff) for clean comparison, though bit-exact holds either way.
            raw = raw & np.uint8(0x7E)
            out.append(jax.lax.bitcast_convert_type(jnp.asarray(raw), dtype))
        elif dtype == jnp.bfloat16:
            raw2 = rng.integers(0, 256, size=sh + (2,), dtype=np.uint8)
            raw2[..., 1] &= np.uint8(0x7E)
            out.append(jax.lax.bitcast_convert_type(jnp.asarray(raw2), dtype))
        else:
            out.append(jnp.asarray(raw, dtype=dtype))
    return out


def _as_u8(arr) -> np.ndarray:
    a = jax.lax.bitcast_convert_type(arr, jnp.uint8)
    return np.asarray(a)


def test_chunk_pairs_no_overshoot_and_env_cap(monkeypatch):
    monkeypatch.delenv("TPU_RAIDEN_GATHERED_DRAFT_MAX_CHUNK_PAIRS", raising=False)
    # rows=128 preserves existing 128 bucket
    assert gd.chunk_pairs(8, 81920, 128) == 128
    # rows=256 must NOT overshoot to 512 (which wasted 640 MiB transient reserve)
    assert gd.chunk_pairs(8, 81920, 256) == 128
    # rows < _BUCKET_MIN still returns at least one bucket (8)
    assert gd.chunk_pairs(8, 81920, 4) == 8

    # Env cap clamps to 32 (40 MiB transient reserve, 0.00 MiB scatter/gather/take temp)
    monkeypatch.setenv("TPU_RAIDEN_GATHERED_DRAFT_MAX_CHUNK_PAIRS", "32")
    assert gd.chunk_pairs(8, 81920, 256) == 32
    assert gd.transient_bytes(8, 81920, 256) == 2 * 8 * 32 * 81920
    assert gd.chunk_pairs(8, 81920, 4) == 8


def test_pallas_eligibility_positive_and_negative_controls():
    parts, bpr = 8, 4
    # Positive: MiniMax-M3.1 DSpark 5D float8_e4m3fn [parts*bpr, 32, 1, 4, 128]
    pg_fp8 = PoolGeometry((parts * bpr, 32, 1, 4, 128), "float8_e4m3fn", 1)
    lay_fp8 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_fp8,) * 5)
    assert gd._can_use_pallas_scatter(lay_fp8) is True
    assert gd._can_use_pallas_region(lay_fp8) is True

    # Positive: 5D bfloat16 [parts*bpr, 32, 1, 2, 128]
    pg_bf16 = PoolGeometry((parts * bpr, 32, 1, 2, 128), "bfloat16", 2)
    lay_bf16 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_bf16,) * 5)
    assert gd._can_use_pallas_scatter(lay_bf16) is True
    assert gd._can_use_pallas_region(lay_bf16) is True

    # Negative control: 1-byte tensor with dim[-2]==2 (Mosaic would pad 2->4 and blow up HBM!)
    pg_bad_fp8 = PoolGeometry((parts * bpr, 64, 1, 2, 128), "float8_e4m3fn", 1)
    lay_bad_fp8 = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_bad_fp8,) * 5)
    assert gd._can_use_pallas_scatter(lay_bad_fp8) is False

    # Negative control: 2D pool (too few dims)
    pg_2d = PoolGeometry((parts * bpr, 128), "uint8", 1)
    lay_2d = gd.GatherLayout(parts=parts, bpr=bpr, rows=16, pools=(pg_2d,))
    assert gd._can_use_pallas_scatter(lay_2d) is False

    # Negative control: slot_bytes not a multiple of 4096 B (32x128 int8 tile)
    pg_unaligned_slot = PoolGeometry((parts * bpr, 4, 1, 4, 128), "float8_e4m3fn", 1)
    lay_unaligned_slot = gd.GatherLayout(
        parts=parts, bpr=bpr, rows=16, pools=(pg_unaligned_slot,)
    )
    assert lay_unaligned_slot.slot_bytes == 2048
    assert gd._can_use_pallas_region(lay_unaligned_slot) is False


@pytest.mark.parametrize("bases", [True, False])
@pytest.mark.parametrize(
    "tail,dtype_str,itemsize,jdt",
    [
        ((8, 1, 4, 128), "float8_e4m3fn", 1, jnp.float8_e4m3fn),
        ((8, 1, 2, 128), "bfloat16", 2, jnp.bfloat16),
    ],
)
def test_pallas_scatter_bit_exact_and_sentinel_safe(
    bases, tail, dtype_str, itemsize, jdt
):
    parts, bpr, m = 4, 3, 4
    pg = PoolGeometry((parts * bpr, *tail), dtype_str, itemsize)
    lay = gd.GatherLayout(parts=parts, bpr=bpr, rows=8, pools=(pg, pg))
    ref_fns = gd.make_gathered_fns(lay)
    pfns = gd.make_pallas_gathered_fns(lay, bases=bases, interpret=True)
    assert "scatter" in pfns and "place" in pfns and "take" in pfns

    view_shapes = [g.shape for g in lay.pools]
    base_shapes = [(bpr, parts, *g.shape[1:]) for g in lay.pools]
    src_views = _rand_pools(view_shapes, jdt, seed=11)
    init_views = _rand_pools(view_shapes, jdt, seed=29)

    # Mix valid indices, duplicates, and sentinel rows (which MUST stay untouched!)
    ids_list = [
        0, 5, 5, lay.sentinel,
        lay.sentinel, 7, 11, 2,
        1, lay.sentinel, 9, 1,
        lay.sentinel, lay.sentinel, 4, 10,
    ]
    ids = jnp.asarray(ids_list, jnp.int32)
    # Gather using valid indices (replace sentinel with 0 for gather)
    g_ids = jnp.asarray([0 if x == lay.sentinel else x for x in ids_list], jnp.int32)
    send = ref_fns["gather"](src_views, g_ids)

    # Reference XLA scatter
    ref_out = ref_fns["scatter"](init_views, send, ids)
    if bases:
        ref_out = [a.reshape(sh) for a, sh in zip(ref_out, base_shapes)]
        init_in = [a.reshape(sh) for a, sh in zip(init_views, base_shapes)]
    else:
        init_in = list(init_views)

    got_out = pfns["scatter"](init_in, send, ids)
    for k in range(len(lay.pools)):
        assert np.array_equal(_as_u8(got_out[k]), _as_u8(ref_out[k])), f"pool {k}"
        # Verify untouched rows (3, 6, 8) equal initial bytes
        got_v = _as_u8(got_out[k]).reshape(view_shapes[k][0], -1)
        init_v = _as_u8(init_views[k]).reshape(view_shapes[k][0], -1)
        for untouched in (3, 6, 8):
            assert np.array_equal(got_v[untouched], init_v[untouched])


@pytest.mark.parametrize("rpp,half", [(1, 0), (2, 0), (2, 1)])
def test_pallas_place_and_take_bit_exact_multi_rpp(rpp, half):
    parts, bpr, m = 4, 2, 4
    pg = PoolGeometry((parts * bpr, 8, 1, 4, 128), "float8_e4m3fn", 1)
    lay = gd.GatherLayout(
        parts=parts, bpr=bpr, rows=8, ranks_per_part=rpp, pools=(pg,)
    )
    ref_fns = gd.make_gathered_fns(lay, half=half)
    pfns = gd.make_pallas_gathered_fns(lay, half=half, interpret=True)
    assert "place" in pfns and "take" in pfns

    rng = np.random.default_rng(77 + half)
    region0 = jnp.asarray(rng.integers(-128, 128, size=lay.shape, dtype=np.int8))
    recv = jnp.asarray(
        rng.integers(-128, 128, size=(lay.world, m, lay.slot_bytes), dtype=np.int8)
    )
    rows = jnp.asarray([6, 1, 6, 3], jnp.int32)

    ref_reg = ref_fns["place"](region0, recv, rows)
    got_reg = pfns["place"](region0, recv, rows)
    assert np.array_equal(np.asarray(got_reg), np.asarray(ref_reg))

    ref_take = ref_fns["take"](ref_reg, rows)
    got_take = pfns["take"](got_reg, rows)
    assert np.array_equal(np.asarray(got_take), np.asarray(ref_take))


def test_connector_init_uses_views_when_draft_landing_enabled():
    from types import MethodType, SimpleNamespace
    from unittest.mock import patch
    import torch
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    parts, bpr = 4, 2
    base = torch.zeros(bpr, parts, 2, 2, 4, 128, dtype=torch.uint8)
    view = base.view(parts * bpr, 2, 2, 4, 128)
    for landing_flag, want_bases in ((False, True), (True, False)):
        fake = SimpleNamespace(
            _staging_blocks=8,
            _kv_rank_draft_slabs={"draft.0": base},
            _vllm_config=SimpleNamespace(
                additional_config={"kv_rank_draft_landing": landing_flag}
            ),
        )
        fake._owner_minor_base = MethodType(
            TPURaidenOffloadingConnector._owner_minor_base, fake
        )
        made = []
        synced = []
        with (
            patch.object(gd, "check_tp_group", lambda n, r, rpp=1: None),
            patch.object(
                gd,
                "TorchGatherOps",
                lambda lay, pools, dev, bases=False, half=0: made.append(
                    (pools, bases)
                )
                or SimpleNamespace(
                    tensor=torch.zeros(lay.shape, dtype=torch.int8),
                    precompile=lambda: None,
                    pools=pools,
                ),
            ),
            patch("vllm_torchtpu.utils.synchronize_tensors", synced.extend),
        ):
            TPURaidenOffloadingConnector._init_gathered_draft(
                fake, [view], bpr, parts, 2
            )
        ((pools, bases),) = made
        assert bases is want_bases
        expected_tensor = base if want_bases else view
        assert pools[0] is expected_tensor
        assert any(t is expected_tensor for t in synced)

