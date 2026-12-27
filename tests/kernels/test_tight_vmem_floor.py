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
"""Unit tests for tight_vmem static VMEM scratch floor pruning."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem

_MIB = 1 << 20


def _dummy_kernel(*args):
    return None


def test_static_vmem_floor_skips_impossible_candidates_for_large_scratch():
    """Positive control: a 41.6 MiB scratch kernel (like gmm_decode_stream)
    must skip 32 MiB and 40 MiB candidates without futile compile retries."""
    tight_vmem._picked.clear()
    # Exact gmm_decode_stream-g_20-m_3584-k_6144-f_3072-c_1536x3 geometry:
    # rhs1 (3, 1536, 6144) in int4/fp4 occupies 1 byte/element in TPU VMEM
    # (27.0 MiB, not 13.5 MiB), plus acc/x/o/scales -> >40 MiB total.
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((3, 4, 128, 1536), jnp.bfloat16),  # 4.5 MiB
            pltpu.VMEM((2, 128, 6144), jnp.float32),      # 6.0 MiB
            pltpu.VMEM((2, 144, 6144), jnp.bfloat16),     # 3.375 MiB
            pltpu.VMEM((3, 1536, 6144), jnp.int4),        # 27.0 MiB in TPU VMEM (1B/elem)
            pltpu.VMEM((3, 12, 6144), jnp.float32),       # 0.84 MiB -> total 41.7 MiB
            pltpu.SMEM((3, 4096), jnp.int32),
            pltpu.SemaphoreType.DMA((3, 2)),
        ],
    )
    args = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((128, 6144), jnp.bfloat16),
    )
    kw = {
        "name": "gmm_decode_stream_test_fp4_41p7m",
        "grid_spec": grid_spec,
        "out_shape": jax.ShapeDtypeStruct((128, 6144), jnp.bfloat16),
    }
    floor = tight_vmem._static_vmem_floor_bytes(kw, args)
    assert floor > 40 * _MIB and floor < 44 * _MIB

    probed_mib: list[int] = []

    class _FakeLowered:
        def compile(self):
            return None

    class _FakeJit:
        def __init__(self, fn):
            self.fn = fn

        def lower(self, *a):
            # Trigger lambda to inspect compiler_params.vmem_limit_bytes
            self.fn(*a)
            return _FakeLowered()

    def _fake_pallas_call(kernel, *, compiler_params=None, **k):
        probed_mib.append(compiler_params.vmem_limit_bytes // _MIB)
        return lambda *a: None

    cp = pltpu.CompilerParams(vmem_limit_bytes=52 * _MIB)
    with (
        patch.object(jax, "jit", side_effect=_FakeJit),
        patch.object(pl, "pallas_call", side_effect=_fake_pallas_call),
    ):
        chosen = tight_vmem._pick(_dummy_kernel, kw, cp, args)

    # 32 MiB and 40 MiB must be skipped completely; 48 MiB is probed first and picked!
    assert probed_mib == [48]
    assert chosen == 48 * _MIB


def test_static_vmem_floor_negative_control_small_kernel_probes_32mib():
    """Negative control: a small kernel (8 MiB VMEM scratch) still probes 32 MiB."""
    tight_vmem._picked.clear()
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((2, 1024, 1024), jnp.float32),  # 8.0 MiB
        ],
    )
    args = (jax.ShapeDtypeStruct((128, 128), jnp.bfloat16),)
    kw = {
        "name": "small_kernel_8m",
        "grid_spec": grid_spec,
        "out_shape": jax.ShapeDtypeStruct((128, 128), jnp.bfloat16),
    }
    assert tight_vmem._static_vmem_floor_bytes(kw, args) == 8 * _MIB

    probed_mib: list[int] = []

    class _FakeLowered:
        def compile(self):
            return None

    class _FakeJit:
        def __init__(self, fn):
            self.fn = fn

        def lower(self, *a):
            self.fn(*a)
            return _FakeLowered()

    def _fake_pallas_call(kernel, *, compiler_params=None, **k):
        probed_mib.append(compiler_params.vmem_limit_bytes // _MIB)
        return lambda *a: None

    cp = pltpu.CompilerParams(vmem_limit_bytes=48 * _MIB)
    with (
        patch.object(jax, "jit", side_effect=_FakeJit),
        patch.object(pl, "pallas_call", side_effect=_fake_pallas_call),
    ):
        chosen = tight_vmem._pick(_dummy_kernel, kw, cp, args)

    assert probed_mib == [32]
    assert chosen == 32 * _MIB


def test_static_vmem_floor_counts_vmem_blockspecs_and_handles_missing_grid_spec():
    """VMEM-resident in_specs/out_specs are counted; absent grid_spec returns 0."""
    assert tight_vmem._static_vmem_floor_bytes({}, ()) == 0

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        scratch_shapes=[],
    )
    args = (
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16),  # 2 MiB in VMEM
    )
    kw = {
        "grid_spec": grid_spec,
        "out_shape": (
            jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 1024), jnp.float32),  # 4 MiB in VMEM
        ),
    }
    assert tight_vmem._static_vmem_floor_bytes(kw, args) == 6 * _MIB

    # Symbolic / non-int dims in a mock BlockSpec must never crash.
    bad_spec = SimpleNamespace(
        memory_space=pltpu.VMEM, block_shape=(None, "dyn")
    )
    assert tight_vmem._static_vmem_floor_bytes(
        {"in_specs": [bad_spec]},
        (jax.ShapeDtypeStruct((8, 8), jnp.float32),),
    ) == 0
