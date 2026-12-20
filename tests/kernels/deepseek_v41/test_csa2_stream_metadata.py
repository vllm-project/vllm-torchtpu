# SPDX-License-Identifier: Apache-2.0
"""Streaming CSA2 metadata per tile gives the resident result bit for bit."""

import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2


@pytest.fixture(scope="module")
def benchmark():
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "long_benchmark", root / "scripts/dsv41_bench/bench_csa2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("batch, queries", [(1, 16), (3, 6), (8, 6)])
def test_streamed_metadata_is_bitwise_resident(benchmark, batch, queries):
    if jax.default_backend() != "tpu":
        pytest.skip("Async MXU operations require TPU")
    host = benchmark.make_inputs(batch, queries, 64, varied_counts=True)
    inputs = jax.device_put(host)
    resident = csa2(**inputs, bq=8)
    streamed = csa2(**inputs, bq=8, stream_metadata=True)
    np.testing.assert_array_equal(
        np.asarray(streamed, np.float32), np.asarray(resident, np.float32)
    )
