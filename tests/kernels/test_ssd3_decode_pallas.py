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
"""Correctness, shape-envelope, and Mosaic lowering tests for SSD-3 decode kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export

from tests.kernels.test_ssd_scan import _FakeTpuDevice
from vllm_torchtpu.kernels.ssd_scan import (
    is_supported_by_ssd3_decode_pallas,
    is_supported_by_ssd3_fused_pallas,
    ssd3_decode_inplace_pallas,
)
from vllm_torchtpu.kernels.ssd_scan import ssd3_fused_pallas as mod
from vllm_torchtpu.kernels.ssd_scan.ssd3_fused_pallas import (
    _select_decode_head_block,
    _ssd3_decode_inplace_reference,
)


def _make_decode_inputs(
    *,
    num_slots: int,
    k_cap: int,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    in_dtype,
    rec_dtype,
    seed: int = 101,
    all_decode: bool = False,
):
    rng = jax.random.key(seed)
    ks = jax.random.split(rng, 9)
    rec = (
        jax.random.normal(ks[0], (num_slots, num_heads, head_dim, d_state)) * 0.2
    ).astype(rec_dtype)
    x0 = (
        jax.random.normal(ks[1], (k_cap, num_heads, mimo_rank, head_dim)) * 0.3
    ).astype(in_dtype)
    k0 = (
        jax.random.normal(ks[2], (k_cap, num_heads, mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    q0 = (
        jax.random.normal(ks[3], (k_cap, num_heads, mimo_rank, d_state)) * 0.3
    ).astype(in_dtype)
    px0 = jax.random.normal(ks[4], (k_cap, num_heads, mimo_rank, head_dim)) * 0.2
    pk0 = jax.random.normal(ks[5], (k_cap, num_heads, mimo_rank, d_state)) * 0.2
    eadt = jax.random.uniform(ks[6], (k_cap, num_heads), minval=0.5, maxval=0.99)
    gam = jax.random.uniform(ks[7], (k_cap, num_heads), minval=0.05, maxval=0.3)
    bet = jax.random.uniform(ks[8], (k_cap, num_heads), minval=0.05, maxval=0.3)
    if all_decode:
        # Consecutive active decode rows 0..3 with distinct slots so ping-pong
        # buffer slot 1 and overlapped read/write DMAs execute.
        slots = jnp.array([2, 5, 1, 7, -1, 0], dtype=jnp.int32)
        valid_slot = jnp.array([True, True, True, True, False, True])
        valid_init = jnp.array([True, True, True, True, False, True])
        is_decode = jnp.array([True, True, True, True, False, True])
    else:
        # Mixed batch of 4 active rows in k_cap=6:
        # row 0: carried decode -> writes slot 2
        # row 1: prefill row (is_decode=False) -> skipped
        # row 2: carried decode -> writes slot 1
        # row 3: fresh decode with invalid write slot (valid_slot=False)
        # rows 4..5: inactive beyond num_active=4 (slot 0 must stay untouched!)
        slots = jnp.array([2, 5, 1, 7, -1, 0], dtype=jnp.int32)
        valid_slot = jnp.array([True, True, True, False, False, True])
        valid_init = jnp.array([True, True, True, False, False, True])
        is_decode = jnp.array([True, False, True, True, False, True])
    num_active = jnp.int32(4)
    return (
        rec,
        x0,
        k0,
        q0,
        px0,
        pk0,
        eadt,
        gam,
        bet,
        slots,
        valid_slot,
        valid_init,
        is_decode,
        num_active,
    )


def _decode_numpy_reference(
    rec,
    x0,
    k0,
    q0,
    px0,
    pk0,
    eadt,
    gam,
    bet,
    slots,
    valid_slot,
    valid_init,
    is_decode,
    num_active,
) -> tuple[np.ndarray, np.ndarray]:
    rec_np = np.asarray(rec.astype(jnp.float32), dtype=np.float32).copy()
    x_np = np.asarray(x0.astype(jnp.float32), dtype=np.float32)
    k_np = np.asarray(k0.astype(jnp.float32), dtype=np.float32)
    q_np = np.asarray(q0.astype(jnp.float32), dtype=np.float32)
    px_np = np.asarray(px0.astype(jnp.float32), dtype=np.float32)
    pk_np = np.asarray(pk0.astype(jnp.float32), dtype=np.float32)
    eadt_np = np.asarray(eadt, dtype=np.float32)
    gam_np = np.asarray(gam, dtype=np.float32)
    bet_np = np.asarray(bet, dtype=np.float32)
    y_np = np.zeros_like(x_np)
    num_slots = rec_np.shape[0]
    n_act = min(int(num_active), x_np.shape[0])
    for s in range(n_act):
        if not bool(is_decode[s]):
            continue
        slot = int(slots[s])
        in_bounds = 0 <= slot < num_slots
        if bool(valid_init[s]) and in_bounds:
            trap = (
                np.einsum("hrp,hrn->hpn", px_np[s], pk_np[s]) * bet_np[s][:, None, None]
            )
            s_aug = rec_np[slot] + trap
        else:
            s_aug = np.zeros_like(rec_np[0])
        kv = np.einsum("hrp,hrn->hpn", x_np[s], k_np[s]) * gam_np[s][:, None, None]
        s_new = s_aug * eadt_np[s][:, None, None] + kv
        y_np[s] = np.einsum("hrn,hpn->hrp", q_np[s], s_new)
        if bool(valid_slot[s]) and in_bounds:
            rec_np[slot] = np.asarray(
                jnp.asarray(s_new).astype(rec.dtype).astype(jnp.float32)
            )
    return rec_np, y_np


def test_ssd3_decode_validates_input_shapes() -> None:
    inputs = _make_decode_inputs(
        num_slots=4,
        k_cap=6,
        num_heads=4,
        mimo_rank=1,
        head_dim=8,
        d_state=8,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    rec, x0, k0, q0, px0, pk0, eadt, gam, bet, slots, vslot, vinit, isdec, nact = inputs
    with pytest.raises(ValueError, match="Expected positive 4D X_0"):
        ssd3_decode_inplace_pallas(
            rec,
            x0[0],
            k0,
            q0,
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected q_rot_0 shape"):
        ssd3_decode_inplace_pallas(
            rec,
            x0,
            k0,
            q0[..., :4],
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )
    with pytest.raises(ValueError, match="Expected recurrent_state shape"):
        ssd3_decode_inplace_pallas(
            rec[:, :2],
            x0,
            k0,
            q0,
            px0,
            pk0,
            eadt,
            gam,
            bet,
            slots,
            vslot,
            vinit,
            isdec,
            nact,
            interpret=True,
        )


def test_ssd3_decode_rejects_unsupported_envelope_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported dtypes, alignments, missing TPU, or VMEM OOM must raise."""
    dec_inputs = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=4,
        mimo_rank=1,
        head_dim=8,
        d_state=8,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    # 1. interpret=False without an active TPU raises ValueError.
    with pytest.raises(ValueError, match="no active TPU"):
        ssd3_decode_inplace_pallas(*dec_inputs, interpret=False)

    # 2. Unsupported float16 dtype raises ValueError naming the dtype/operand.
    dec_f16 = (dec_inputs[0], dec_inputs[1].astype(jnp.float16), *dec_inputs[2:])
    with pytest.raises(ValueError, match="unsupported X_0 dtype"):
        ssd3_decode_inplace_pallas(*dec_f16, interpret=True)
    dec_rec_f16 = (dec_inputs[0].astype(jnp.float16), *dec_inputs[1:])
    with pytest.raises(ValueError, match="unsupported rec_dtype"):
        ssd3_decode_inplace_pallas(*dec_rec_f16, interpret=True)

    # 3. Unaligned head_dim raises ValueError.
    dec_bad_p = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=4,
        mimo_rank=1,
        head_dim=4,
        d_state=8,
        in_dtype=jnp.float32,
        rec_dtype=jnp.float32,
    )
    with pytest.raises(ValueError, match="head_dim=4"):
        ssd3_decode_inplace_pallas(*dec_bad_p, interpret=True)

    # 4. Unaligned d_state under TPU AbstractMesh (interpret=False) raises ValueError.
    mesh_v6e = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v6 lite")
    )
    with (
        jax.sharding.use_abstract_mesh(mesh_v6e),
        pytest.raises(ValueError, match="d_state=8"),
    ):
        ssd3_decode_inplace_pallas(*dec_inputs, interpret=False)

    # 5. Tight VMEM OOM raises ValueError without falling back.
    monkeypatch.setattr(
        mod, "_get_tpu_vmem_geometry", lambda *, interpret: (1024, 8, 128, None)
    )
    with pytest.raises(ValueError, match="TPU VMEM"):
        ssd3_decode_inplace_pallas(*dec_inputs, interpret=True)


def test_ssd3_decode_and_fused_support_predicates_and_vmem_head_blocks() -> None:
    """Verify decode and combined fused predicates and VMEM head blocking."""
    assert not is_supported_by_ssd3_decode_pallas(
        num_heads=64, head_dim=64, d_state=128
    )
    assert is_supported_by_ssd3_fused_pallas(
        num_heads=64, head_dim=64, d_state=128, chunk_size=128, interpret=True
    )
    assert is_supported_by_ssd3_fused_pallas(
        num_heads=4, head_dim=8, d_state=8, chunk_size=8, interpret=True
    )
    assert not is_supported_by_ssd3_fused_pallas(
        num_heads=4, head_dim=8, d_state=8, chunk_size=4, interpret=True
    )
    assert not is_supported_by_ssd3_fused_pallas(
        num_heads=4,
        head_dim=8,
        d_state=8,
        chunk_size=8,
        input_dtype=jnp.float16,
        interpret=True,
    )

    mesh_v4 = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v4")
    )
    mesh_v6e = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice("TPU v6 lite")
    )

    with jax.sharding.use_abstract_mesh(mesh_v6e):
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, mimo_rank=1
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=True,
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=32,
            mimo_rank=4,
            is_mimo=False,
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=32, mimo_rank=4
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=4, head_dim=16, d_state=128, chunk_size=16, mimo_rank=4
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=64, chunk_size=128
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=4, d_state=128, chunk_size=128
        )
        assert not is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=4
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, interpret=True
        )
        for bad_dtype in (jnp.float16, jnp.float8_e4m3fn, jnp.int8):
            assert not is_supported_by_ssd3_decode_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                input_dtype=bad_dtype,
                rec_dtype=jnp.float32,
            )
            assert not is_supported_by_ssd3_decode_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                input_dtype=jnp.bfloat16,
                rec_dtype=bad_dtype,
            )
            assert not is_supported_by_ssd3_fused_pallas(
                num_heads=8,
                head_dim=16,
                d_state=128,
                chunk_size=16,
                input_dtype=bad_dtype,
                rec_dtype=jnp.float32,
            )
        for ok_in in (jnp.bfloat16, jnp.float32):
            for ok_rec in (jnp.bfloat16, jnp.float32):
                assert is_supported_by_ssd3_fused_pallas(
                    num_heads=8,
                    head_dim=16,
                    d_state=128,
                    chunk_size=16,
                    input_dtype=ok_in,
                    rec_dtype=ok_rec,
                )
        for in_dt, rec_dt in (
            (jnp.bfloat16, jnp.bfloat16),
            (jnp.bfloat16, jnp.float32),
            (jnp.float32, jnp.float32),
        ):
            for is_mimo_case in (False, True):
                assert not is_supported_by_ssd3_fused_pallas(
                    num_heads=1,
                    head_dim=2048,
                    d_state=4096,
                    chunk_size=128,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )
                assert not is_supported_by_ssd3_fused_pallas(
                    num_heads=1,
                    head_dim=128,
                    d_state=1024,
                    chunk_size=2048,
                    mimo_rank=1,
                    is_mimo=is_mimo_case,
                    input_dtype=in_dt,
                    rec_dtype=rec_dt,
                )

    hg_dec_v6e = _select_decode_head_block(
        64,
        64,
        128,
        1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=128 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    hg_dec_v4_large = _select_decode_head_block(
        64,
        128,
        256,
        1,
        input_dtype=jnp.bfloat16,
        rec_dtype=jnp.float32,
        vmem_capacity_bytes=16 * 1024 * 1024,
        num_sublanes=8,
        num_lanes=128,
    )
    assert hg_dec_v6e == 32
    assert hg_dec_v4_large is not None and hg_dec_v4_large < 32

    with jax.sharding.use_abstract_mesh(mesh_v4):
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64, head_dim=64, d_state=128, chunk_size=128, mimo_rank=1
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=32,
            mimo_rank=4,
            is_mimo=True,
        )
        assert is_supported_by_ssd3_fused_pallas(
            num_heads=64,
            head_dim=64,
            d_state=128,
            chunk_size=128,
            mimo_rank=1,
            is_mimo=True,
        )


@pytest.mark.parametrize("device_kind", ["TPU v4", "TPU v6 lite"])
@pytest.mark.parametrize(
    (
        "num_heads",
        "mimo_rank",
        "head_dim",
        "d_state",
        "rec_dtype",
    ),
    [
        (64, 1, 64, 128, jnp.float32),
        (64, 4, 64, 128, jnp.float32),
        (12, 1, 32, 128, jnp.bfloat16),
        (8, 1, 16, 128, jnp.bfloat16),
        (8, 12, 16, 128, jnp.float32),
        (80, 1, 64, 128, jnp.float32),
    ],
)
def test_ssd3_decode_mosaic_lowering(
    device_kind: str,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    rec_dtype,
) -> None:
    """Verify the fused SSD-3 decode kernel lowers cleanly to Mosaic TPU MLIR."""
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), abstract_device=_FakeTpuDevice(device_kind)
    )
    k_cap, num_slots = 8, 16
    in_dtype = jnp.bfloat16

    with jax.sharding.use_abstract_mesh(mesh):
        exp_dec = export.export(
            jax.jit(lambda *a: ssd3_decode_inplace_pallas(*a, interpret=False)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((num_slots, num_heads, head_dim, d_state), rec_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, head_dim), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), in_dtype),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads, mimo_rank, d_state), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap, num_heads), jnp.float32),
            jax.ShapeDtypeStruct((k_cap,), jnp.int32),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((k_cap,), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        assert "ssd3_decode_inplace_pallas" in exp_dec.mlir_module()


@pytest.mark.parametrize("in_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("rec_dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("mimo_rank", [1, 4])
def test_ssd3_decode_inplace_correctness_interpret(
    in_dtype, rec_dtype, mimo_rank: int
) -> None:
    inputs = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=4,
        mimo_rank=mimo_rank,
        head_dim=8,
        d_state=8,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    rec_got, y_got = ssd3_decode_inplace_pallas(*inputs, interpret=True)
    rec_ref, y_ref = _decode_numpy_reference(*inputs)
    assert rec_got.dtype == rec_dtype
    assert y_got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(y_got), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)), rec_ref, rtol=1e-4, atol=1e-4
    )
    # Inactive rows (indices >= num_active=4) and prefill row (index 1) must be 0.
    np.testing.assert_array_equal(np.asarray(y_got[1]), 0.0)
    np.testing.assert_array_equal(np.asarray(y_got[4:]), 0.0)


@pytest.mark.parametrize("mimo_rank", [1, 4])
@pytest.mark.parametrize("all_decode", [False, True])
@pytest.mark.parametrize("num_active_val", [0, 1, 2, 3, 4])
def test_ssd3_decode_inplace_num_active_edges_interpret(
    mimo_rank: int, all_decode: bool, num_active_val: int
) -> None:
    """Exercise decode Pallas ping-pong prologue/epilogue and slot 1 DMAs."""
    inputs = list(
        _make_decode_inputs(
            num_slots=10,
            k_cap=6,
            num_heads=4,
            mimo_rank=mimo_rank,
            head_dim=8,
            d_state=8,
            in_dtype=jnp.bfloat16,
            rec_dtype=jnp.float32,
            seed=150 + mimo_rank + num_active_val + (10 if all_decode else 0),
            all_decode=all_decode,
        )
    )
    inputs[-1] = jnp.int32(num_active_val)
    rec_got, y_got = ssd3_decode_inplace_pallas(*inputs, interpret=True)
    rec_ref, y_ref = _decode_numpy_reference(*inputs)
    np.testing.assert_allclose(np.asarray(y_got), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)), rec_ref, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_array_equal(np.asarray(y_got[num_active_val:]), 0.0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("in_dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(
    ("num_heads", "mimo_rank", "head_dim", "d_state", "rec_dtype"),
    [
        (4, 1, 16, 128, jnp.float32),
        (12, 4, 32, 128, jnp.float32),
        (8, 12, 16, 128, jnp.float32),
        (8, 4, 16, 128, jnp.bfloat16),
        (64, 1, 64, 128, jnp.float32),
        (64, 4, 64, 128, jnp.float32),
    ],
)
def test_ssd3_decode_inplace_pallas_tpu(
    in_dtype,
    num_heads: int,
    mimo_rank: int,
    head_dim: int,
    d_state: int,
    rec_dtype,
) -> None:
    inputs = _make_decode_inputs(
        num_slots=10,
        k_cap=6,
        num_heads=num_heads,
        mimo_rank=mimo_rank,
        head_dim=head_dim,
        d_state=d_state,
        in_dtype=in_dtype,
        rec_dtype=rec_dtype,
    )
    rec_got, y_got = jax.jit(ssd3_decode_inplace_pallas)(*inputs)
    rec_ref, y_ref = jax.jit(_ssd3_decode_inplace_reference)(*inputs)
    assert rec_got.dtype == rec_dtype
    assert y_got.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(y_got), np.asarray(y_ref), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)),
        np.asarray(rec_ref.astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(np.asarray(y_got[1]), 0.0)
    np.testing.assert_array_equal(np.asarray(y_got[4:]), 0.0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("mimo_rank", [1, 4])
@pytest.mark.parametrize("all_decode", [False, True])
@pytest.mark.parametrize("num_active_val", [0, 1, 2, 3, 4])
def test_ssd3_decode_inplace_pallas_num_active_tpu(
    mimo_rank: int, all_decode: bool, num_active_val: int
) -> None:
    """Verify decode double-buffered DMA prologue/epilogue and slot 1 DMAs on TPU."""
    inputs = list(
        _make_decode_inputs(
            num_slots=10,
            k_cap=6,
            num_heads=16,
            mimo_rank=mimo_rank,
            head_dim=16,
            d_state=128,
            in_dtype=jnp.bfloat16,
            rec_dtype=jnp.float32,
            seed=250 + mimo_rank + num_active_val + (10 if all_decode else 0),
            all_decode=all_decode,
        )
    )
    inputs[-1] = jnp.int32(num_active_val)
    rec_got, y_got = jax.jit(ssd3_decode_inplace_pallas)(*inputs)
    rec_ref, y_ref = jax.jit(_ssd3_decode_inplace_reference)(*inputs)
    np.testing.assert_allclose(
        np.asarray(y_got), np.asarray(y_ref), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(rec_got.astype(jnp.float32)),
        np.asarray(rec_ref.astype(jnp.float32)),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(np.asarray(y_got[num_active_val:]), 0.0)
