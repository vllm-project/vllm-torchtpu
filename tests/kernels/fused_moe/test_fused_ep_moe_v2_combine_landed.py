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
"""The combine kernel's landed variant (build arg ``landed=True``) gives the
default per-row DMA path's output bit for bit; ``landed`` defaults off. So
does the default path with its tables streamed through SMEM windows, which
it takes where they do not fit SMEM whole.

Runs the Pallas kernels in TPU interpret mode on CPU.
"""

import dataclasses
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel


def test_landed_defaults_off():
    params = inspect.signature(kernel._build_combine_kernel).parameters
    assert params["landed"].default is False


def _tpu7x(monkeypatch):
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )


def _inputs(topk, t_local=256, hidden=256, lane_blocks=2, recv_rows=640):
    rng = np.random.default_rng(topk)
    arrivals = jnp.asarray(
        rng.standard_normal((recv_rows, lane_blocks, 128)), dtype=jnp.float32
    )
    pos = jnp.asarray(rng.integers(0, recv_rows, (t_local, topk)), dtype=jnp.int32)
    coef = jnp.asarray(rng.standard_normal((t_local, topk)), dtype=jnp.float32)
    args = dict(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=jnp.float32,
        out_dtype=jnp.bfloat16,
    )
    return args, arrivals, coef, pos


def _record_pallas_names(monkeypatch):
    names = []
    pallas_call = kernel.pl.pallas_call

    def recording_pallas_call(*a, **kw):
        names.append(kw.get("name", ""))
        return pallas_call(*a, **kw)

    monkeypatch.setattr(kernel.pl, "pallas_call", recording_pallas_call)
    return names


def _landed(names):
    return [n for n in names if n.startswith("moe_v2_combine_landed_")]


def _windowed(names):
    return [n for n in names if n.startswith("moe_v2_combine_windowed_")]


# 256 tokens is one pass of the step loop; 512 runs past COMBINE_PARITIES
# steps, so the out-buffer wait and the reuse of an output parity run too.
@pytest.mark.parametrize("t_local", [256, 512])
@pytest.mark.parametrize("topk", [2, 4])
def test_landed_matches_the_row_dma_path(monkeypatch, topk, t_local):
    _tpu7x(monkeypatch)
    args, arrivals, coef, pos = _inputs(topk, t_local=t_local)
    recv_rows, hidden = arrivals.shape[0], args["hidden"]
    names = _record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        default = kernel._build_combine_kernel(**args)(arrivals, coef, pos)
        jax.block_until_ready(default)
        # The default build never builds or runs the landed kernel.
        assert not _landed(names)
        landed = kernel._build_combine_kernel(**args, landed=True)(arrivals, coef, pos)
        jax.block_until_ready(landed)
    # A missing or misplaced DMA wait shows up as a race in interpret mode.
    assert ipc.races is not None and not ipc.races.races_found
    # The landed build fits here, so it really ran its own kernel.
    assert _landed(names)
    np.testing.assert_array_equal(
        np.asarray(landed, dtype=np.float32), np.asarray(default, dtype=np.float32)
    )
    rows = np.asarray(arrivals).reshape(recv_rows, hidden)[np.asarray(pos)]
    expected = (rows * np.asarray(coef)[..., None]).sum(axis=1)
    np.testing.assert_allclose(
        np.asarray(default, dtype=np.float32), expected, rtol=1e-2, atol=1e-2
    )


def test_landed_falls_back_to_the_row_dma_path_when_it_does_not_fit(monkeypatch):
    _tpu7x(monkeypatch)
    # Shrink the budget so the arrival buffer cannot land in VMEM.
    monkeypatch.setattr(kernel, "COMBINE_LAND_VMEM_FRACTION", 1e-6)
    args, arrivals, coef, pos = _inputs(topk=2)
    names = _record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        landed = kernel._build_combine_kernel(**args, landed=True)(arrivals, coef, pos)
        default = kernel._build_combine_kernel(**args)(arrivals, coef, pos)
        jax.block_until_ready((landed, default))
    assert not _landed(names)
    assert any(n.startswith("moe_v2_combine_t") for n in names)
    np.testing.assert_array_equal(
        np.asarray(landed, dtype=np.float32), np.asarray(default, dtype=np.float32)
    )


# 512 tokens are the fewest whose tables outgrow four steps of windows, and
# run the window rotation twice; at topk 2 a window is one 128-entry HBM tile.
@pytest.mark.parametrize("landed", [False, True])
def test_windowed_tables_match_the_prefetch_path(monkeypatch, landed):
    t_local, topk = 512, 2
    _tpu7x(monkeypatch)
    args, arrivals, coef, pos = _inputs(topk, t_local=t_local)
    names = _record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        prefetch = kernel._build_combine_kernel(**args, landed=landed)
        prefetch = jax.block_until_ready(prefetch(arrivals, coef, pos))
        assert not _windowed(names)
        landed_builds = len(_landed(names))
        # SMEM one byte short of the whole tables.
        info = dataclasses.replace(
            pltpu.get_tpu_info(),
            smem_capacity_bytes=host.SMEM_HEADROOM_BYTES
            + kernel.combine_prefetch_bytes(t_local, topk)
            - 1,
        )
        monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
        windowed = kernel._build_combine_kernel(**args, landed=landed)
        windowed = jax.block_until_ready(windowed(arrivals, coef, pos))
    # A window read before its DMA wait shows up as a race in interpret mode.
    assert ipc.races is not None and not ipc.races.races_found
    assert _windowed(names)
    # The landed kernel takes its tables by scalar prefetch, so a windowed
    # build never builds it.
    assert len(_landed(names)) == landed_builds
    np.testing.assert_array_equal(
        np.asarray(windowed, dtype=np.float32), np.asarray(prefetch, dtype=np.float32)
    )
