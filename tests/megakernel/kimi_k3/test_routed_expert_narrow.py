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
"""The narrow pass of a one- or two-row expert visit against the eight-row pass of
the same rows (Pallas interpret mode): the same products and scales with the f32
block sums reassociated, so equal to f32 rounding; a missing block is caught."""

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_test

TOLERANCE = 1e-6  # of the output's scale: an expert's block sums reassociated in f32


def _pass(narrow, rows, dropped_block=None):
    """Both entries' gate/up dot, gated activation and down dot of one pass (the core
    of the stream's compute_pass) for the first ``rows`` of eight random rows. The
    ring's gate/up scale rows hold E8M0 bytes as the repacked layout packs them, which
    the narrow pass reads; the eight-row pass reads their expanded multipliers.
    ``dropped_block``: that gate/up block of entry 0 zeroed in the ring's bytes."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_layout as rel
    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as res

    rng = np.random.default_rng(0)
    shape = (res.SLOTS, rel.NSL, rel.GU_ROWS, 2 * rel.WS)
    gate_up = rng.integers(0, 2**32, shape, np.uint64).astype(np.uint32)
    shape = (res.SLOTS, rel.DN_ROWS, rel.K)
    down = rng.integers(0, 2**32, shape, np.uint64).astype(np.uint32)
    shape = (res.SLOTS, rel.NSL, rel.GU_BLOCKS, 2 * rel.WS)
    exponents = rng.integers(117, 125, shape).astype(np.uint8)
    multipliers = (exponents[1].astype(np.uint32) << 23).view(np.float32)  # slot 1
    if dropped_block is not None:
        exponents[:, 0, dropped_block] = 0  # E8M0 byte 0: multiplier 0
    gate_up[..., rel.K // 8 :, :] = rel._pack_bytes(exponents, rel.GU_SCALE_ROWS)
    down_scales = 2.0 ** rng.integers(-10, -2, (res.DOWN_SCALE_ROWS, rel.K))
    down_scales = down_scales.astype(np.float32)
    count = rows if narrow else res.TILE  # the eight-row pass runs all eight rows
    x = rng.standard_normal((res.TILE, rel.K)).astype(np.float32)[:count]
    row_scale = np.abs(x).max(-1, keepdims=True) / np.float32(448.0)
    lhs = jnp.asarray(x / row_scale).astype(jnp.float8_e4m3fn)

    def kernel(lhs_ref, row_scale_ref, gate_up_ring, down_ring, gus, dns, out_ref):
        lhs, row_scale, slot = lhs_ref[...], row_scale_ref[...], 1
        out = 0.0
        for u in range(rel.NSL):
            act = res._gate_up_activation(
                lhs, row_scale, gate_up_ring, gus, slot, u, narrow=narrow
            )
            out = out + res._down(act, down_ring, dns, slot, u, narrow=narrow)
        out_ref[...] = out

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((count, rel.K), jnp.float32),
        in_specs=[vmem] * 6,
        out_specs=vmem,
        interpret=pltpu.InterpretParams(),
    )
    out = call(lhs, row_scale, gate_up, down, multipliers, down_scales)
    return np.asarray(out)[:rows]


@pytest.mark.parametrize("rows", [1, 2])
def test_narrow_pass_matches_the_eight_row_pass(monkeypatch, rows):
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.kimi_k3.kernels import routed_expert_stream as res

    def ds(start, size=None, stride=None):  # the interpreter has no stride-0 loads
        return pl.ds(start, 1) if stride == 0 else pl.ds(start, size, stride)

    monkeypatch.setattr(res, "pl", SimpleNamespace(**{**vars(pl), "ds": ds}))
    monkeypatch.setattr(res, "REPACKED", True)  # the conftest installs Kimi's loop
    wide = _pass(narrow=False, rows=rows)
    scale = np.abs(wide).max()
    assert np.isfinite(wide).all() and scale > 0
    error = np.abs(_pass(narrow=True, rows=rows) - wide).max() / scale
    assert error <= TOLERANCE
    # The control: the narrow pass without one of entry 0's 112 gate/up blocks.
    missing = _pass(narrow=True, rows=rows, dropped_block=37)
    assert np.abs(missing - wide).max() / scale > 1e3 * TOLERANCE
