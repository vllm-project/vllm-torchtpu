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
"""bf16-pair block scales (MOE_REQUANTIZE_SCALE_DTYPE=bfloat16) on the CPU."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.megablox import scale_pairs


def _bf16_exact(shape, seed=0):
    rng = np.random.default_rng(seed)
    s = jnp.asarray(rng.uniform(1e-4, 3e-2, shape), jnp.float32)
    return s.astype(jnp.bfloat16).astype(jnp.float32)


def test_pack_unpack_round_trip():
    s = _bf16_exact((3, 48, 1, 512))
    packed = scale_pairs.pack(s)
    assert packed.dtype == scale_pairs.PACKED_DTYPE
    assert packed.shape == (3, 48, 1, 256)
    assert scale_pairs.is_packed(packed) and not scale_pairs.is_packed(s)
    assert scale_pairs.columns(packed) == scale_pairs.columns(s) == 512
    np.testing.assert_array_equal(scale_pairs.unpack(packed), s)


def test_unpack_half_is_row_half():
    s = _bf16_exact((2, 8, 1, 256), seed=1)
    packed = scale_pairs.pack(s)
    low, high = (scale_pairs.unpack_half(packed, h) for h in (False, True))
    np.testing.assert_array_equal(low, s[..., :128])
    np.testing.assert_array_equal(high, s[..., 128:])


def test_unpack_experts_matches_unpack():
    """The Pallas unpack (gmm_v2's per-call widening) equals the jnp one."""
    for experts in (1, 2, 5):
        packed = scale_pairs.pack(_bf16_exact((experts, 24, 1, 512), seed=experts))
        np.testing.assert_array_equal(
            scale_pairs.unpack_experts(packed, interpret=True),
            scale_pairs.unpack(packed),
        )


def test_widen_into_matches_unpack():
    """The in-VMEM widen gmm_v2's tiles run stores unpack()'s values."""
    packed = scale_pairs.pack(_bf16_exact((24, 1, 512), seed=3))

    def kernel(words_ref, out_ref):
        scale_pairs.widen_into(words_ref, out_ref)

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((24, 1, 512), jnp.float32),
        interpret=True,
    )(packed)
    np.testing.assert_array_equal(out, scale_pairs.unpack(packed))
