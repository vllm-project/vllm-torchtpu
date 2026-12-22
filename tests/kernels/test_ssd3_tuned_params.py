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
"""Unit tests for fused SSD-3 Pallas kernel tuned parameters and lookup wiring."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.ssd_scan import ssd3_fused_pallas, tuned_params
from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
    PackedSSD3Prefill,
    ssd3_decode_inplace_pallas,
    ssd3_fused_ragged_prefill_pallas,
)
from vllm_torchtpu.kernels.ssd_scan.tuned_params import (
    MIB,
    TunableParams,
    TuningKey,
    get_tuned_params,
    make_decode_tuning_key,
    make_prefill_tuning_key,
    tuned_params_mapping,
)


def _siso_tp1_decode_key(batch_size: int = 16) -> TuningKey:
    return make_decode_tuning_key(
        num_heads=64,
        head_dim=64,
        d_state=128,
        mimo_rank=1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        batch_size=batch_size,
        is_mimo=False,
        device_kind="TPU7x",
    )


def _mimo_tp1_prefill_key(batch_size: int = 8192) -> TuningKey:
    return make_prefill_tuning_key(
        num_heads=64,
        head_dim=64,
        d_state=128,
        chunk_size=32,
        mimo_rank=4,
        is_mimo=True,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        batch_size=batch_size,
        device_kind="TPU7x",
    )


def test_tuned_params_mapping_invariants() -> None:
    assert len(tuned_params_mapping) > 0
    for key, val in tuned_params_mapping.items():
        assert key.case in ("decode", "prefill")
        assert key.num_heads > 0
        assert key.head_dim > 0
        assert key.d_state > 0
        assert key.mimo_rank > 0
        assert val.head_block > 0
        assert key.num_heads % val.head_block == 0
        assert val.vmem_limit_bytes is None or val.vmem_limit_bytes > 0
        if key.case == "decode":
            assert key.chunk_size == 0
        else:
            assert key.chunk_size > 0


def test_exact_decode_and_prefill_lookup_hits() -> None:
    siso_dec_1 = get_tuned_params(_siso_tp1_decode_key(batch_size=1))
    assert siso_dec_1 == TunableParams(head_block=32, vmem_limit_bytes=48 * MIB)

    siso_dec_16 = get_tuned_params(_siso_tp1_decode_key(batch_size=16))
    assert siso_dec_16 == TunableParams(head_block=64, vmem_limit_bytes=32 * MIB)

    mimo_pre_8k = get_tuned_params(_mimo_tp1_prefill_key(batch_size=8192))
    assert mimo_pre_8k == TunableParams(head_block=32, vmem_limit_bytes=48 * MIB)

    mimo_pre_2k = get_tuned_params(_mimo_tp1_prefill_key(batch_size=2048))
    assert mimo_pre_2k == TunableParams(head_block=32, vmem_limit_bytes=48 * MIB)

    siso_tp2_pre_2k = get_tuned_params(
        make_prefill_tuning_key(
            num_heads=32,
            head_dim=64,
            d_state=128,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=False,
            input_dtype=jnp.bfloat16,
            rec_dtype=jnp.float32,
            batch_size=2048,
            device_kind="TPU7x",
        )
    )
    assert siso_tp2_pre_2k == TunableParams(head_block=16, vmem_limit_bytes=24 * MIB)


def test_batch_size_fallback_and_miss() -> None:
    # Un-enumerated batch size falls back to the batch_size=0 shape default.
    fallback = get_tuned_params(_siso_tp1_decode_key(batch_size=24))
    assert fallback == TunableParams(head_block=64, vmem_limit_bytes=48 * MIB)

    prefill_fallback = get_tuned_params(_mimo_tp1_prefill_key(batch_size=4096))
    assert prefill_fallback == TunableParams(head_block=32, vmem_limit_bytes=48 * MIB)

    # Unlisted device kind or geometry returns None so callers use the heuristic.
    assert (
        get_tuned_params(replace(_siso_tp1_decode_key(), device_kind="TPU v6 lite"))
        is None
    )
    assert get_tuned_params(replace(_siso_tp1_decode_key(), num_heads=12)) is None
    assert (
        get_tuned_params(replace(_siso_tp1_decode_key(), input_dtype="float32")) is None
    )


def test_invalid_tuning_overrides_raise_value_error() -> None:
    H, P, N, R, k_cap = 8, 16, 128, 1, 2
    rec = jnp.zeros((4, H, P, N), dtype=jnp.float32)
    x0 = jnp.zeros((k_cap, H, R, P), dtype=jnp.bfloat16)
    k0 = jnp.zeros((k_cap, H, R, N), dtype=jnp.bfloat16)
    q0 = jnp.zeros((k_cap, H, R, N), dtype=jnp.bfloat16)
    sc = jnp.ones((k_cap, H), dtype=jnp.float32)
    slots = jnp.arange(k_cap, dtype=jnp.int32)
    mask = jnp.ones((k_cap,), dtype=jnp.bool_)

    with pytest.raises(ValueError, match="head_block"):
        ssd3_decode_inplace_pallas(
            rec,
            x0,
            k0,
            q0,
            x0,
            k0,
            sc,
            sc,
            sc,
            slots,
            mask,
            mask,
            mask,
            jnp.int32(k_cap),
            head_block=3,
            interpret=True,
        )

    with pytest.raises(ValueError, match="vmem_limit_bytes"):
        ssd3_decode_inplace_pallas(
            rec,
            x0,
            k0,
            q0,
            x0,
            k0,
            sc,
            sc,
            sc,
            slots,
            mask,
            mask,
            mask,
            jnp.int32(k_cap),
            vmem_limit_bytes=0,
            interpret=True,
        )

    chunk_size = 16
    packed = PackedSSD3Prefill(
        v_packed=jnp.zeros((H, chunk_size * 2, P), dtype=jnp.bfloat16),
        B_packed=jnp.zeros((H, chunk_size * 2, N), dtype=jnp.bfloat16),
        C_packed=jnp.zeros((H, chunk_size * 2, N), dtype=jnp.bfloat16),
        adt_c=jnp.zeros((1, H, chunk_size), dtype=jnp.float32),
        w_c=jnp.zeros((1, H, chunk_size), dtype=jnp.float32),
        gamma_c=jnp.zeros((1, H, chunk_size), dtype=jnp.float32),
        z_packed=None,
        chunk_tok_start=jnp.zeros((1,), dtype=jnp.int32),
        chunk_is_start=jnp.ones((1,), dtype=jnp.int32),
        chunk_has_init=jnp.zeros((1,), dtype=jnp.int32),
        chunk_init_idx=jnp.zeros((1,), dtype=jnp.int32),
        chunk_out_slot=jnp.zeros((1,), dtype=jnp.int32),
        num_active_chunks=jnp.int32(1),
        chunk_valid_len=jnp.full((1,), chunk_size, dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match="head_block"):
        ssd3_fused_ragged_prefill_pallas(
            packed,
            jnp.ones((H,), dtype=jnp.float32),
            None,
            None,
            None,
            jnp.zeros((1, H, P, N), dtype=jnp.float32),
            rec,
            chunk_size=chunk_size,
            mimo_rank=1,
            is_mimo=False,
            head_block=5,
            interpret=True,
        )


def test_decode_kernel_uses_tuned_params_and_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[int, int | None]] = []

    def fake_pallas_call(kernel, *, grid_spec, out_shape, compiler_params, **_kwargs):
        del kernel
        num_hg = int(grid_spec.grid[0])
        captured.append((num_hg, compiler_params.vmem_limit_bytes))

        def _runner(*_args):
            return [jnp.zeros(s.shape, dtype=s.dtype) for s in out_shape]

        return _runner

    monkeypatch.setattr(
        ssd3_fused_pallas,
        "_get_tpu_vmem_geometry",
        lambda *, interpret: (64 * MIB, 8, 128, int(0.8 * 64 * MIB)),
    )
    monkeypatch.setattr(tuned_params, "current_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(ssd3_fused_pallas.pl, "pallas_call", fake_pallas_call)

    H, P, N, R, k_cap = 64, 64, 128, 1, 16
    rec = jnp.zeros((20, H, P, N), dtype=jnp.float32)
    x0 = jnp.zeros((k_cap, H, R, P), dtype=jnp.bfloat16)
    k0 = jnp.zeros((k_cap, H, R, N), dtype=jnp.bfloat16)
    q0 = jnp.zeros((k_cap, H, R, N), dtype=jnp.bfloat16)
    sc = jnp.ones((k_cap, H), dtype=jnp.float32)
    slots = jnp.arange(k_cap, dtype=jnp.int32)
    mask = jnp.ones((k_cap,), dtype=jnp.bool_)

    # 1. Default call picks tuned (head_block=64 -> num_hg=1, vmem=32 MiB).
    ssd3_decode_inplace_pallas(
        rec, x0, k0, q0, x0, k0, sc, sc, sc, slots, mask, mask, mask, jnp.int32(k_cap)
    )
    assert captured[-1] == (1, 32 * MIB)

    # 2. Explicit overrides take precedence over tuned_params_mapping.
    ssd3_decode_inplace_pallas(
        rec,
        x0,
        k0,
        q0,
        x0,
        k0,
        sc,
        sc,
        sc,
        slots,
        mask,
        mask,
        mask,
        jnp.int32(k_cap),
        head_block=8,
        vmem_limit_bytes=24 * MIB,
    )
    assert captured[-1] == (8, 24 * MIB)

    # 3. Unknown device falls back to heuristic (head_block=32 -> num_hg=2).
    monkeypatch.setattr(tuned_params, "current_device_kind", lambda: "TPU-unknown")
    ssd3_decode_inplace_pallas(
        rec, x0, k0, q0, x0, k0, sc, sc, sc, slots, mask, mask, mask, jnp.int32(k_cap)
    )
    assert captured[-1] == (2, int(0.8 * 64 * MIB))


def test_prefill_kernel_uses_tuned_params_and_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[int, int | None, int]] = []

    def fake_pallas_call(kernel, *, grid_spec, out_shape, compiler_params, **_kwargs):
        del kernel
        num_hg = int(grid_spec.grid[0])
        v_nbuf = int(grid_spec.scratch_shapes[1].shape[0])
        captured.append((num_hg, compiler_params.vmem_limit_bytes, v_nbuf))

        def _runner(*_args):
            return [jnp.zeros(s.shape, dtype=s.dtype) for s in out_shape]

        return _runner

    monkeypatch.setattr(
        ssd3_fused_pallas,
        "_get_tpu_vmem_geometry",
        lambda *, interpret: (64 * MIB, 8, 128, int(0.8 * 64 * MIB)),
    )
    monkeypatch.setattr(tuned_params, "current_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(ssd3_fused_pallas.pl, "pallas_call", fake_pallas_call)

    H, P, N, chunk_size, num_chunks = 64, 64, 128, 128, 16
    num_tokens = chunk_size * num_chunks  # 2048
    t_pad = num_tokens + chunk_size
    packed = PackedSSD3Prefill(
        v_packed=jnp.zeros((H, t_pad, P), dtype=jnp.bfloat16),
        B_packed=jnp.zeros((H, t_pad, N), dtype=jnp.bfloat16),
        C_packed=jnp.zeros((H, t_pad, N), dtype=jnp.bfloat16),
        adt_c=jnp.zeros((num_chunks, H, chunk_size), dtype=jnp.float32),
        w_c=jnp.zeros((num_chunks, H, chunk_size), dtype=jnp.float32),
        gamma_c=jnp.zeros((num_chunks, H, chunk_size), dtype=jnp.float32),
        z_packed=None,
        chunk_tok_start=jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size,
        chunk_is_start=(jnp.arange(num_chunks, dtype=jnp.int32) == 0).astype(jnp.int32),
        chunk_has_init=jnp.zeros((num_chunks,), dtype=jnp.int32),
        chunk_init_idx=jnp.zeros((num_chunks,), dtype=jnp.int32),
        chunk_out_slot=jnp.full((num_chunks,), -1, dtype=jnp.int32),
        num_active_chunks=jnp.int32(num_chunks),
        chunk_valid_len=jnp.full((num_chunks,), chunk_size, dtype=jnp.int32),
    )
    D_param = jnp.ones((H,), dtype=jnp.float32)
    init_h = jnp.zeros((1, H, P, N), dtype=jnp.float32)
    rec = jnp.zeros((4, H, P, N), dtype=jnp.float32)

    # 1. Default call picks tuned (head_block=32 -> num_hg=2, vmem=48 MiB, nbuf=2).
    ssd3_fused_ragged_prefill_pallas(
        packed,
        D_param,
        None,
        None,
        None,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=1,
        is_mimo=False,
    )
    assert captured[-1] == (2, 48 * MIB, 2)

    # 2. Explicit overrides take precedence (and tight 32 MiB disables ping-pong).
    ssd3_fused_ragged_prefill_pallas(
        packed,
        D_param,
        None,
        None,
        None,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=1,
        is_mimo=False,
        head_block=32,
        vmem_limit_bytes=32 * MIB,
    )
    assert captured[-1] == (2, 32 * MIB, 1)

    # 3. Unknown device falls back to VMEM heuristic (head_block=8 -> num_hg=8, nbuf=2).
    monkeypatch.setattr(tuned_params, "current_device_kind", lambda: "TPU-unknown")
    ssd3_fused_ragged_prefill_pallas(
        packed,
        D_param,
        None,
        None,
        None,
        init_h,
        rec,
        chunk_size=chunk_size,
        mimo_rank=1,
        is_mimo=False,
    )
    assert captured[-1] == (8, int(0.8 * 64 * MIB), 2)


def test_tuner_script_helpers_and_presets() -> None:
    tuner_path = Path(__file__).resolve().parents[2] / "scripts" / "ssd3_fused_tuner.py"
    spec = importlib.util.spec_from_file_location("ssd3_fused_tuner", tuner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ssd3_fused_tuner"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("ssd3_fused_tuner", None)

    assert mod._divisors(64, mod.DEFAULT_DECODE_HEAD_BLOCKS) == [1, 2, 4, 8, 16, 32, 64]
    assert mod._divisors(32, mod.DEFAULT_PREFILL_HEAD_BLOCKS) == [1, 2, 4, 8, 16, 32]
    assert mod._parse_int_list("32, 48, 56") == [32, 48, 56]
    with pytest.raises(ValueError):
        mod._parse_int_list("32,0")

    for name, preset in mod.MODEL_PRESETS.items():
        assert preset.name == name
        assert preset.num_heads > 0
        assert preset.chunk_size * preset.mimo_rank == 128
        assert len(preset.decode_batches) > 0
        assert len(preset.prefill_num_chunks) > 0
