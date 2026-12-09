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
"""TPU_PREFILL_GATHER_LIVE_WRITES: the window-cache SparseCore gather that
writes only the streams holding a live key lowers for TPU7x deviceless, as
its own kernel, and is refused without the window cache."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax._src import tpu_info as jax_tpu_info
from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

from vllm_torchtpu.kernels.mla.sparse import native_sc_gather

TOKENS = 512
TOPK = 2048


def _gather(live_writes: bool, window_cache: bool = True):
    out_size = TOKENS * TOPK
    meta = native_sc_gather.WINDOW_META_ROWS * 128 if window_cache else 0

    def fn(n, r, i, nlive):
        return native_sc_gather.dsa_gather_native_sc(
            n,
            r,
            i,
            out_size=out_size,
            atoms_per_batch=16,
            num_live_indices=nlive,
            live_multiple=16 * 64,
            linear_indices=True,
            packed_rope=True,
            packed_out=True,
            window_cache=window_cache,
            live_writes=live_writes,
        )

    args = (
        jax.ShapeDtypeStruct((64, 256, 128), jnp.uint32),
        jax.ShapeDtypeStruct((64, 32, 128), jnp.uint32),
        jax.ShapeDtypeStruct(((out_size + meta) // 128, 128), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    return jax.jit(fn), args


@pytest.fixture
def tpu7x(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)
    monkeypatch.setattr(jax_tpu_info, "get_tpu_info", lambda: info)
    dev = AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    return AbstractMesh((1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=dev)


@pytest.mark.parametrize("live_writes", [False, True])
def test_window_gather_live_writes_lowers(tpu7x, live_writes):
    fn, args = _gather(live_writes)
    with use_abstract_mesh(tpu7x):
        hlo = fn.trace(*args).lower(lowering_platforms=("tpu",)).as_text()
    name = "sc_native_sc_gather_window_a16_live_packedrope_packedout"
    assert (name + "_lw" in hlo) == live_writes
    assert name in hlo


def test_live_writes_needs_window_cache(tpu7x):
    fn, args = _gather(live_writes=True, window_cache=False)
    with use_abstract_mesh(tpu7x), pytest.raises(ValueError, match="window_cache"):
        fn.trace(*args)
