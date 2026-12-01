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
"""The split-e4m3 terms + VMEM-weight dot kernel of the qkv projection
(TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM, `kernels/e4m3_dot.py`) against the XLA
path, in Pallas interpret mode, at the decode qkv shape of TP8 and smaller
ones. Bit-exactness on the device is checked on a TPU, not here."""

import importlib.util
import pathlib

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

_M3 = pathlib.Path(__file__).parents[3] / "src/vllm_torchtpu/models/minimax_m3"


def _load(name, path):
    # By path: the modules are JAX-only, the package imports torch and vLLM.
    spec = importlib.util.spec_from_file_location(name, _M3 / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fp8_split = _load("fp8_split", "fp8_split.py")
e4m3_dot = _load("e4m3_dot", "kernels/e4m3_dot.py")


def _case(rows, k, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k)).astype(np.float32)
    x[:, rng.choice(k, 8, replace=False)] *= 30.0
    w = np.clip(rng.standard_normal((k, n)) * 48.0, -448, 448)
    s = 2.0 ** rng.integers(-14, -8, n)
    return (
        jnp.asarray(x, jnp.bfloat16),
        jnp.asarray(w, jnp.float8_e4m3fn),
        jnp.asarray(s, jnp.bfloat16),
    )


def _close(a, b):
    np.testing.assert_allclose(
        np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("rows,k,n", [(8, 6144, 1536), (24, 512, 1024), (1, 256, 512)])
def test_split_matmul_matches_xla_dot(rows, k, n):
    x, w, s = _case(rows, k, n, rows + n)
    ref = fp8_split.split_e4m3_matmul(x, w, s)
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        out = fp8_split.split_e4m3_matmul(x, w, s, e4m3_dot.split_dot)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    _close(out, ref)


def test_fault_dropped_low_term_fails():
    """Positive control: a dot that loses the low term's rows misses the bar."""
    x, w, s = _case(8, 512, 1024, 3)
    ref = fp8_split.split_e4m3_matmul(x, w, s)

    def hi_only(rows, scales, w):
        return e4m3_dot.split_dot(rows, scales, w).at[rows.shape[0] :].set(0)

    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        out = fp8_split.split_e4m3_matmul(x, w, s, hi_only)
    with pytest.raises(AssertionError):
        _close(out, ref)


def test_low_term_scale_matches_xla_path():
    assert e4m3_dot._SPLIT_LO == fp8_split._SPLIT_LO
