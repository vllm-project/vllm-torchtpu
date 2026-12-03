# SPDX-License-Identifier: Apache-2.0
"""The HBM read meter's two copy forms, in Pallas' TPU interpret mode."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental import stream_meter as SM


@pytest.mark.parametrize("form", ["whole", "window"])
def test_meter_runs_every_copy(form):
    x = jnp.arange(4 * 64 * 512, dtype=jnp.int32).reshape(4, 64, 512)
    x = x.astype(jnp.float8_e4m3fn)
    out = SM.stream_meter(x, form=form, copies=10, depth=3, width=128, interpret=True)
    assert out.shape == (1, 128) and int(out[0, 0]) == 10


def test_copy_bytes_are_the_megakernels_spans():
    assert SM.copy_bytes((256, 6144, 256), jnp.float8_e4m3fn, "whole", 256) == 1572864
    assert SM.copy_bytes((256, 128, 6144), jnp.float8_e4m3fn, "window", 256) == 32768
