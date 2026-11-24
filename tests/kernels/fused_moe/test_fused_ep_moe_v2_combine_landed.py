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
it takes where they do not fit SMEM whole and the rows are long enough; the
gate that decides (combine_uses_kernel) is tested here too.

Runs the Pallas kernels in TPU interpret mode on CPU.
"""

import dataclasses
import inspect
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu

from tests.kernels.fused_moe.fused_moe_test_utils import record_pallas_names
from vllm_torchtpu.kernels.fused_moe.v2 import host, kernel, layer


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
    """Build arguments and the combine's operands, (arrivals, pos, coef,
    routes), with every third token unrouted."""
    rng = np.random.default_rng(topk)
    arrivals = jnp.asarray(
        rng.standard_normal((recv_rows, lane_blocks, 128)), dtype=jnp.float32
    )
    pos = jnp.asarray(rng.integers(0, recv_rows, (t_local, topk)), dtype=jnp.int32)
    coef = jnp.asarray(rng.standard_normal((t_local, topk)), dtype=jnp.float32)
    routes = jnp.asarray(np.arange(t_local) % 3 != 2)
    args = dict(
        t_local=t_local,
        topk=topk,
        hidden=hidden,
        lane_blocks=lane_blocks,
        wire_dtype=jnp.float32,
        out_dtype=jnp.bfloat16,
    )
    return args, (arrivals, pos, coef, routes)


def _landed(names):
    return [n for n in names if n.startswith("moe_v2_combine_landed_")]


def _windowed(names):
    return [n for n in names if n.startswith("moe_v2_combine_windowed_")]


# 200 tokens run the unrolled schedule with a short last step, 256 with four
# full ones; 512 runs past COMBINE_PARITIES steps of the rotation, so the
# out-buffer wait and the reuse of an output parity run too.
@pytest.mark.parametrize("t_local", [200, 256, 512])
@pytest.mark.parametrize("topk", [2, 4])
def test_landed_matches_the_row_dma_path(monkeypatch, topk, t_local):
    _tpu7x(monkeypatch)
    args, operands = _inputs(topk, t_local=t_local)
    arrivals, pos, coef, routes = operands
    recv_rows, hidden = arrivals.shape[0], args["hidden"]
    names = record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        default = kernel._build_combine_kernel(**args)
        default = jax.block_until_ready(default(*operands))
        # The default build never builds or runs the landed kernel.
        assert not _landed(names)
        landed = kernel._build_combine_kernel(**args, landed=True)
        landed = jax.block_until_ready(landed(*operands))
    # A missing or misplaced DMA wait shows up as a race in interpret mode.
    assert ipc.races is not None and not ipc.races.races_found
    # The landed build fits here, so it really ran its own kernel.
    assert _landed(names)
    np.testing.assert_array_equal(
        np.asarray(landed, dtype=np.float32), np.asarray(default, dtype=np.float32)
    )
    rows = np.asarray(arrivals).reshape(recv_rows, hidden)[np.asarray(pos)]
    expected = (rows * np.asarray(coef)[..., None]).sum(axis=1)
    expected = np.where(np.asarray(routes)[:, None], expected, 0.0)
    np.testing.assert_allclose(
        np.asarray(default, dtype=np.float32), expected, rtol=1e-2, atol=1e-2
    )


def test_landed_falls_back_to_the_row_dma_path_when_it_does_not_fit(monkeypatch):
    _tpu7x(monkeypatch)
    # Shrink the budget so the arrival buffer cannot land in VMEM.
    monkeypatch.setattr(kernel, "COMBINE_LAND_VMEM_FRACTION", 1e-6)
    args, operands = _inputs(topk=2)
    names = record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        landed = kernel._build_combine_kernel(**args, landed=True)(*operands)
        default = kernel._build_combine_kernel(**args)(*operands)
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
    args, operands = _inputs(topk, t_local=t_local)
    # Rows this short only stream with the cutoff lowered to them, which keeps
    # interpret mode fast; on chip the same check runs at 4 KiB rows.
    monkeypatch.setattr(kernel, "COMBINE_WINDOW_MIN_ROW_BYTES", args["hidden"] * 4)
    names = record_pallas_names(monkeypatch)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
        prefetch = kernel._build_combine_kernel(**args, landed=landed)
        prefetch = jax.block_until_ready(prefetch(*operands))
        assert not _windowed(names)
        landed_builds = len(_landed(names))
        assert bool(landed_builds) is landed
        # SMEM one byte short of the whole tables.
        info = dataclasses.replace(
            pltpu.get_tpu_info(),
            smem_capacity_bytes=host.SMEM_HEADROOM_BYTES
            + kernel.combine_prefetch_bytes(t_local, topk)
            - 1,
        )
        monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
        logged = []
        monkeypatch.setattr(
            kernel.logger, "info_once", lambda msg, *a: logged.append(msg % a)
        )
        windowed = kernel._build_combine_kernel(**args, landed=landed)
        windowed = jax.block_until_ready(windowed(*operands))
    # A window read before its DMA wait shows up as a race in interpret mode.
    assert ipc.races is not None and not ipc.races.races_found
    assert _windowed(names)
    # The landed kernel takes its tables by scalar prefetch, so a windowed
    # build never builds it, and says so when landed was asked for.
    assert len(_landed(names)) == landed_builds
    fallback = [m for m in logged if "using the windowed per-row DMA" in m]
    assert bool(fallback) is landed, logged
    np.testing.assert_array_equal(
        np.asarray(windowed, dtype=np.float32), np.asarray(prefetch, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "t_local,topk,entries",
    [
        (16384, 10, 640),
        (32768, 10, 640),
        (16384, 8, 512),
        (16384, 2, 128),
        (16384, 9, 0),  # 576 is not a multiple of 128
        (16384, 1, 0),  # 64
        (13, 10, 0),  # no combine step at all
        (256, 10, 0),  # an unrolled schedule, which never streams
    ],
)
def test_combine_window_covers_one_step_in_whole_hbm_tiles(t_local, topk, entries):
    assert kernel.combine_window_entries(t_local, topk) == entries


def test_combine_windows_fit_counts_one_window_per_parity():
    """16384 x 10 streams 4 parities of 640 int32 pos and 640 f32 coef beside
    its 16384 int32 route flags."""
    need = kernel.COMBINE_PARITIES * 640 * 8 + 16384 * 4
    assert need == 86016
    smem = host.SMEM_HEADROOM_BYTES + need
    fits = types.SimpleNamespace(smem_capacity_bytes=smem)
    short = types.SimpleNamespace(smem_capacity_bytes=smem - 1)
    assert kernel.combine_windows_fit(16384, 10, fits)
    assert kernel.combine_uses_kernel(16384, 10, 4096, fits)
    assert not kernel.combine_windows_fit(16384, 10, short)
    assert not kernel.combine_uses_kernel(16384, 10, 4096, short)


@pytest.mark.parametrize(
    "t_local,row_bytes,uses",
    [
        # 672 KiB of tables fit SMEM: the prefetch kernel at any width.
        (8192, 2048, True),
        (8192, 4096, True),
        # 1,344 KiB do not, but their windows do: streamed from 4 KiB rows
        # (FP8 at hidden 4096, bf16 at 2048) only.
        (16384, 2048, False),
        (16384, 4095, False),
        (16384, 4096, True),
        (16384, 8192, True),
    ],
)
def test_combine_streams_tables_only_from_the_min_row_bytes(t_local, row_bytes, uses):
    """Streamed tables lose to XLA on narrow rows; tables that fit SMEM keep
    the prefetch kernel."""
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    assert kernel.combine_windows_fit(t_local, 10, info)
    assert kernel.combine_uses_kernel(t_local, 10, row_bytes, info) is uses


def test_combine_misfit_reason_names_the_min_row_bytes():
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    reason = kernel.combine_misfit_reason(16384, 10, 2048, info)
    assert reason.endswith("only beats XLA from 4096-byte rows, got 2048-byte rows")


def test_combine_arrivals_passes_its_row_bytes_to_the_gate(monkeypatch):
    """Over SMEM with windows that fit, _combine_arrivals streams the tables
    only once its rows are COMBINE_WINDOW_MIN_ROW_BYTES long."""
    t_local, topk, lane_blocks, lanes, tile_m = 512, 10, 4, 128, 128
    hidden = lane_blocks * lanes
    # bf16 rows of 1024 bytes: unlike hidden and t_local (512), and unlike
    # the 2048 bytes hidden would give at the f32 item size of `coef` or of
    # the output.
    row_bytes = hidden * 2
    # 43008 bytes of tables against a 22528-byte budget, which the four
    # windows of a step's 640 entries (20480 bytes) and the 2048 bytes of
    # route flags just fit.
    assert kernel.combine_prefetch_bytes(t_local, topk) == 43008
    smem = types.SimpleNamespace(smem_capacity_bytes=host.SMEM_HEADROOM_BYTES + 22528)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: smem)
    assert not kernel.combine_tables_fit(t_local, topk)
    assert kernel.combine_windows_fit(t_local, topk)

    rng = np.random.default_rng(0)
    recv_rows = 64
    args = (
        jnp.asarray(
            rng.uniform(-1.0, 1.0, (recv_rows, lane_blocks, lanes)), jnp.bfloat16
        ),
        jnp.asarray(rng.uniform(0.5, 1.5, (2, tile_m)), jnp.float32),
        jnp.asarray(rng.integers(0, recv_rows, (t_local, topk)), jnp.int32),
        jnp.asarray(rng.integers(0, 2 * tile_m, (t_local, topk)), jnp.int32),
        jnp.asarray(rng.uniform(0.05, 0.25, (t_local, topk)), jnp.float32),
        jnp.ones((t_local, 1), jnp.bool_),
        jnp.float32,
    )
    logged = []
    monkeypatch.setattr(
        layer.logger, "info_once", lambda msg, *a: logged.append(msg % a)
    )
    built = []
    sentinel = jnp.zeros((t_local, hidden), jnp.bfloat16)

    def _fake_builder(**kwargs):
        built.append(kwargs["hidden"])
        return lambda arrivals, rows, coef, routes: sentinel

    monkeypatch.setattr(layer, "build_combine_kernel", _fake_builder)
    assert layer._combine_arrivals(*args).shape == (t_local, hidden)
    assert built == []
    assert logged[-1].startswith("fused_ep_moe_v2: "), logged
    assert logged[-1].endswith(
        f"got {row_bytes}-byte rows; using XLA combine epilogue"
    ), logged
    # One byte above keeps XLA too, so a larger value passed in place of
    # the row bytes would build the kernel here, and a smaller one (the
    # hidden size or t_local) keeps XLA below.
    monkeypatch.setattr(kernel, "COMBINE_WINDOW_MIN_ROW_BYTES", row_bytes + 1)
    layer._combine_arrivals(*args)
    assert built == []
    monkeypatch.setattr(kernel, "COMBINE_WINDOW_MIN_ROW_BYTES", row_bytes)
    assert layer._combine_arrivals(*args) is sentinel
    assert built == [hidden]


def test_builder_streams_tables_only_where_the_gate_does(monkeypatch):
    """_build_combine_kernel streams over-budget tables by the rule
    combine_uses_kernel applies (combine_streams_tables), so a caller that
    skips the gate gets a ValueError naming the failing check where the layer
    would keep XLA."""
    # 512 x 10 tables are 43008 bytes against a 22528-byte budget, which the
    # four windows of a step's 640 entries and the route flags just fit.
    t_local, topk = 512, 10
    info = dataclasses.replace(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
        smem_capacity_bytes=host.SMEM_HEADROOM_BYTES + 22528,
    )
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    assert not kernel.combine_tables_fit(t_local, topk)
    assert kernel.combine_windows_fit(t_local, topk)
    # Rows of hidden 1024 are 2048 bytes in bf16 and 4096 in f32.
    args, operands = _inputs(topk, t_local, hidden=1024, lane_blocks=8)
    with pytest.raises(ValueError, match=r"from 4096-byte rows, got 2048-byte rows"):
        kernel._build_combine_kernel(**dict(args, wire_dtype=jnp.bfloat16))
    assert not kernel.combine_uses_kernel(t_local, topk, 2048)
    names = record_pallas_names(monkeypatch)
    combine = kernel._build_combine_kernel(**args)
    jax.eval_shape(combine, *operands)
    assert _windowed(names), names
    assert kernel.combine_uses_kernel(t_local, topk, 4096)
    # Windows that do not fit either: the four windows of a step's 640
    # entries and the route flags are 22528 bytes, against 16384 bytes.
    short = dataclasses.replace(info, smem_capacity_bytes=48 * 1024)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: short)
    with pytest.raises(
        ValueError,
        match=r"43008 bytes.*16384-byte SMEM budget.*640 entries and the route "
        r"flags need 22528",
    ):
        kernel._build_combine_kernel(**args)
    # Nor does an unrolled schedule stream: 256 x 10 tables are 21504 bytes.
    with pytest.raises(
        ValueError, match=r"21504 bytes.*an unrolled schedule does not stream"
    ):
        kernel._build_combine_kernel(**dict(args, t_local=256))
