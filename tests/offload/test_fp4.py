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
"""MXFP4 transforms and transcoder helpers of VLLM_TPU_OFFLOAD_FP4 (offload/fp4.py)."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from vllm_torchtpu.offload import fp4, model_hooks

jax = pytest.importorskip("jax")
jnp = jax.numpy
lax = jax.lax


def _fp8_pages(rng, n, rows, scale=4.0):
    vals = rng.standard_normal((n, rows, 4, 256)).astype(np.float32) * scale
    f8 = jnp.asarray(vals).astype(jnp.float8_e4m3fn)
    return np.asarray(lax.bitcast_convert_type(f8, jnp.uint8)), np.asarray(
        f8.astype(jnp.float32)
    )


def test_geometry():
    assert fp4.page_rows(3_276_800) == 3200
    assert fp4.fp4_page_bytes(3_276_800) == 1_740_800
    assert fp4.staging_shape(3_276_800, 7) == (7, 1700, 4, 256)
    assert fp4.fp4_page_bytes(3_276_800) == 1700 * 4 * 256
    assert fp4.gdn_packed_rows(3200) == 425
    assert fp4.fp4_gdn_page_bytes(3_276_800) == 425 * 4 * 256


def test_round_trip_error():
    rng = np.random.default_rng(0)
    rows = 32
    pages, ref = _fp8_pages(rng, 3, rows)
    staged = fp4.quantize_pages(jnp.asarray(pages), jnp, lax)
    assert staged.shape == (3, rows * 4 + rows // 4, 128) and staged.dtype == jnp.uint8
    back_u8 = fp4.dequantize_pages(staged, rows, jnp, lax)
    assert back_u8.shape == pages.shape
    back = np.asarray(
        lax.bitcast_convert_type(back_u8, jnp.float8_e4m3fn).astype(jnp.float32)
    )
    assert np.isfinite(back).all()
    rel = np.sqrt(np.mean((back - ref) ** 2)) / np.sqrt(np.mean(ref**2))
    # e2m1 with a per-32 power-of-two scale: ~10% RMS on Gaussian values.
    assert rel < 0.16, rel
    # Each value lands on the grid scaled by its group's power of two.
    g = ref.reshape(3, rows, 4, 8, 32)
    amax = np.abs(g).max(-1, keepdims=True)
    assert (np.abs(back.reshape(g.shape)) <= 2 * amax + 1e-6).all()


def test_codes_match_reference():
    rng = np.random.default_rng(1)
    rows = 4
    pages, ref = _fp8_pages(rng, 1, rows)
    staged = np.asarray(fp4.quantize_pages(jnp.asarray(pages), jnp, lax))
    packed = staged[0, : rows * 4].reshape(rows, 4, 128)
    nib = np.stack([packed & 0xF, packed >> 4], -1).reshape(rows, 4, 8, 32)
    codes, e = fp4.quantize_reference(ref[0].reshape(rows, 4, 8, 32).astype(np.float64))
    np.testing.assert_array_equal(nib, codes)
    scales = (
        staged[0, rows * 4 :].reshape(rows, 4, 8, 1).astype(np.int64) - fp4.SCALE_BIAS
    )
    np.testing.assert_array_equal(scales, e)


def test_extremes_and_zeros():
    rows = 4
    vals = np.zeros((1, rows, 4, 256), np.float32)
    vals[0, 0, 0, :32] = 448.0  # FP8 max: must not overflow on the way back
    vals[0, 0, 1, :32] = -0.001953125  # FP8 smallest subnormal region
    f8 = jnp.asarray(vals).astype(jnp.float8_e4m3fn)
    pages = lax.bitcast_convert_type(f8, jnp.uint8)
    back = fp4.dequantize_pages(fp4.quantize_pages(pages, jnp, lax), rows, jnp, lax)
    out = np.asarray(
        lax.bitcast_convert_type(back, jnp.float8_e4m3fn).astype(jnp.float32)
    )
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[0, 0, 0, :32], 448.0)
    assert (out[0, 1:] == 0).all() and (out[0, 0, 2:] == 0).all()


def test_gdn_round_trip_and_no_fp8_nan_bytes():
    rng = np.random.default_rng(2)
    rows = 128
    f32 = rng.standard_normal((2, rows, fp4.GDN_ROW_VALUES)).astype(np.float32)
    f32 *= np.float32(10.0) ** rng.uniform(-4, 2, (2, rows, 1)).astype(np.float32)
    # Include huge FP32 values near float32 max to verify upper scale clamping.
    f32[1, 0, :32] = np.float32(3.0e38)
    f32[1, 1, :32] = np.float32(-3.0e38)
    f32[1, 2, :] = 0.0
    raw = fp4.gdn_rows_from_f32(f32)
    np.testing.assert_array_equal(fp4.gdn_f32_from_rows(raw), f32)

    staged = fp4.quantize_gdn_pages(jnp.asarray(raw), jnp, lax)
    assert staged.shape == (2, fp4.gdn_packed_rows(rows), 4, 256)
    back_u8 = np.asarray(fp4.dequantize_gdn_pages(staged, rows, jnp, lax))
    # Decoded GDN bytes must never contain 0x7F/0xFF (FP8 e4m3fn NaN bit pattern).
    assert not np.isin(back_u8, [0x7F, 0xFF]).any()
    back = fp4.gdn_f32_from_rows(back_u8)
    assert np.isfinite(back).all()
    # Normal Gaussian rows (page 0) stay within MXFP4 relative RMS error budget.
    num = np.sqrt(np.mean((back[0] - f32[0]) ** 2, axis=-1))
    den = np.maximum(np.sqrt(np.mean(f32[0] ** 2, axis=-1)), 1e-30)
    assert float(np.mean(num / den)) < 0.16
    assert (back[1, 2] == 0).all()


def test_transcoder_validation_routing_and_hbm_estimate(monkeypatch):
    page = 128 * 1024
    # Rejects slots smaller than the largest warmup bucket.
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_FP4_SLOTS"):
        fp4.Fp4Transcoder({}, page, slots=fp4.BUCKETS[-1] - 1)

    t = fp4.Fp4Transcoder({}, page, slots=fp4.BUCKETS[-1], kind="gdn", offset=100)
    assert t.owns(100) and t.owns(163) and not t.owns(99) and not t.owns(164)
    assert t._local([(1, 99), (2, 105), (3, 164)], slot_at=1) == [(2, 5)]
    assert t.warmup_and_selftest() == {}

    batches = list(t._batches([(i, i) for i in range(66)]))
    assert [b for b, _ in batches] == [64, 4]
    assert len(batches[1][1]) == 4 and tuple(batches[1][1][-1]) == (65, 65)

    # estimate_staging_hbm_bytes with and without registered geometry hook.
    cfg = NS(model_config=NS(architecture="TestFp4Arch"))
    monkeypatch.setattr(model_hooks, "_OFFLOAD_HOOKS", {})
    monkeypatch.setattr(model_hooks, "_AUTO_REGISTERED", True)
    assert fp4.estimate_staging_hbm_bytes(cfg) == 0

    hooks = NS(fp4_staging_geometry=lambda _cfg: (3_276_800, 2, 1))
    model_hooks.register_offload_hooks(("TestFp4Arch",), hooks)
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_SLOTS", "128")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_GDN", "0")
    assert fp4.estimate_staging_hbm_bytes(cfg) == 2 * 128 * fp4.fp4_page_bytes(
        3_276_800
    )

    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_GDN", "1")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS", "64")
    expected = 2 * 128 * fp4.fp4_page_bytes(
        3_276_800
    ) + 1 * 64 * fp4.fp4_gdn_page_bytes(3_276_800)
    assert fp4.estimate_staging_hbm_bytes(cfg) == expected

    # configured_slot_layout rejects slot counts below the largest warmup bucket.
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_SLOTS", "32")
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_FP4_SLOTS"):
        fp4.configured_slot_layout()
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_SLOTS", "128")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS", "16")
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS"):
        fp4.configured_slot_layout()
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_FP4_SLOTS", "-5")
    with pytest.raises(ValueError, match="must be >= 0"):
        fp4.configured_slot_layout()


def test_slot_pool():
    pool = fp4.SlotPool(4)
    a = pool.take(3)
    assert sorted(a) == [0, 1, 2] and pool.free == 1
    assert pool.take(2) is None
    pool.give(a)
    assert pool.free == 4
    with pytest.raises(AssertionError):
        pool.give([0])


def test_fp4_victim_stores_yield_slots_to_deferred_loads(monkeypatch):
    from vllm_torchtpu.offload import victim
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
    from vllm_torchtpu.offload.tier_classes import TieredOffloadingManager

    monkeypatch.setattr(victim, "select_victims", lambda items, *_a: (items, {}))

    class _StubManager(TieredOffloadingManager):
        def __init__(self):
            self.bound_kinds: list[str] = []
            self.cancelled: list[list[bytes]] = []
            self.submitted_loads: list[int] = []

        def prepare_victim_store(self, keys):
            return list(keys)

        def fp4_kind_of(self, key):
            return "main" if key.startswith(b"m") else "gdn"

        def fp4_bind_store(self, job_id, keys):
            kind = self.fp4_kind_of(keys[0])
            self.bound_kinds.append(kind)
            return list(range(len(keys)))

        def on_store_job_cancelled(self, keys):
            self.cancelled.append(list(keys))

        def submit_load_job(self, job_id, keys, block_ids, req_id, pinned=False):
            self.submitted_loads.append(job_id)

    mgr = _StubManager()
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = mgr
    sched._fp4 = True
    sched._fp4_busy = set()
    sched._fp4_step_quant = []
    sched._fp4_step_victims = []
    sched._fp4_deferred_loads = [(10, [b"m_load0", b"m_load1"], [1, 2], "r1", True)]
    sched._victim_tap = NS(
        take=lambda: [(b"m_vic0", 3), (b"g_vic0", 4)], step=1, advance=lambda: None
    )
    sched._victim_min_age = 0
    sched._victim_groups = None
    sched._job_counter = 100
    sched._generate_job_id = lambda: 101
    sched._telemetry = {}
    sched._fp4_slots_fit = lambda keys: True

    # Step 1: deferred load waits on "main" -> main victim yields slots while gdn
    # victim (different pool) still binds.
    sched._store_victims()
    assert mgr.bound_kinds == ["gdn"]
    assert mgr.cancelled == [[b"m_vic0"]]
    assert sched.telemetry["fp4_victim_no_slot"] == 1
    assert sched.telemetry["fp4_victim_keys_gdn"] == 1

    # Step 2: once deferred load drains, main victim binds normally.
    sched._submit_fp4_deferred_loads()
    assert mgr.submitted_loads == [10]
    assert sched._fp4_deferred_loads == []
    sched._victim_tap = NS(take=lambda: [(b"m_vic1", 5)], step=2, advance=lambda: None)
    sched._store_victims()
    assert mgr.bound_kinds == ["gdn", "main"]
    assert sched.telemetry["fp4_victim_keys"] == 1


@pytest.mark.tpu_test
def test_pallas_page_dma_helpers():
    rng = np.random.default_rng(7)
    # 128 rows with tile=64 exercises >= 2 tiles per page in page_gather_u8.
    raw = rng.integers(0, 256, size=(6, 128, 4, 256), dtype=np.uint8)
    src = lax.bitcast_convert_type(jnp.asarray(raw), jnp.float8_e4m3fn)
    ids = jnp.asarray([4, 1, 5], dtype=jnp.int32)

    gathered = fp4.page_gather(src, ids)
    np.testing.assert_array_equal(
        np.asarray(lax.bitcast_convert_type(gathered, jnp.uint8)),
        raw[[4, 1, 5]],
    )

    gathered_u8 = fp4.page_gather_u8(src, ids, tile=64)
    np.testing.assert_array_equal(
        np.asarray(gathered_u8),
        raw[[4, 1, 5]].reshape(-1, 4, 256),
    )

    target = jnp.zeros((6, 128, 4, 256), dtype=jnp.uint8)
    vals = jnp.asarray(raw[:3])
    dst = jnp.asarray([5, 2, 0], dtype=jnp.int32)
    scattered = np.asarray(fp4.page_scatter(target, vals, dst))
    expected = np.zeros_like(raw)
    expected[[5, 2, 0]] = raw[:3]
    np.testing.assert_array_equal(scattered, expected)
