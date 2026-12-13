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
"""`kv_cache_utils.pack_tokens` against a numpy byte-band oracle (runs on CPU).

Random bytes viewed as bf16 include NaNs, whose payloads a TPU may canonicalize
in the pack, so the test pins the CPU backend.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla import kv_cache_utils


def _oracle(values: np.ndarray, token_bytes: int) -> np.ndarray:
    """Word `w` holds byte `w` of each of the four `token_bytes / 4` bands."""
    u8 = np.ascontiguousarray(values).view(np.uint8).reshape(values.shape[0], -1)
    u8 = np.pad(u8, ((0, 0), (0, token_bytes - u8.shape[1])))
    bands = u8.reshape(u8.shape[0], 4, token_bytes // 4).astype(np.uint32)
    return bands[:, 0] | bands[:, 1] << 8 | bands[:, 2] << 16 | bands[:, 3] << 24


# (dtype, values per token, token_bytes): the fp8 latent and rope rows (padded
# and packed rope), a bf16 row, TurboQuant's 256 B uint8 codes.
_CASES = [
    (jnp.float8_e4m3fn, 512, 512),
    (jnp.float8_e4m3fn, 64, 128),
    (jnp.float8_e4m3fn, 64, 64),
    (jnp.bfloat16, 64, 128),
    (jnp.uint8, 256, 256),
]


@pytest.fixture(autouse=True)
def _on_cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.mark.parametrize("num_tokens", [1, 13, 4096])
@pytest.mark.parametrize("dtype,width,token_bytes", _CASES)
def test_pack_tokens_matches_byte_bands(num_tokens, dtype, width, token_bytes):
    rng = np.random.default_rng(num_tokens * 1000 + token_bytes)
    raw = rng.integers(0, 256, (num_tokens, width * jnp.dtype(dtype).itemsize))
    values = jax.lax.bitcast_convert_type(
        jnp.asarray(raw.astype(np.uint8)).reshape(num_tokens, width, -1), dtype
    ).reshape(num_tokens, width)
    got = np.asarray(kv_cache_utils.pack_tokens(values, token_bytes))
    want = _oracle(np.asarray(values), token_bytes)
    assert got.dtype == np.uint32 and got.shape == (num_tokens, token_bytes // 4)
    np.testing.assert_array_equal(got, want)
