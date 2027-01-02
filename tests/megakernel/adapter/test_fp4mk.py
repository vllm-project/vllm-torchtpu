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
"""Unit tests for megakernel optional FP4 adapter bridge and native op."""

from __future__ import annotations

import jax.numpy as jnp
import pytest
import torch

from vllm_torchtpu.megakernel.adapter.fp4mk_native_op import fp4mk_native_jax
from vllm_torchtpu.megakernel.adapter.jax_bridge import _out_structs, torch_cpu_to_jax


def test_fp4mk_native_jax_and_jax_bridge_f4x2_conversion():
    """Verify `fp4mk_native_jax` bitcast unpack and `jax_bridge` float4x2 conversion."""
    # Nibbles: 1->0.5, 2->1.0, 3->1.5, 10->-1.0.
    raw_u8 = jnp.array([[0x21, 0xA3]], dtype=jnp.uint8)
    unpacked = fp4mk_native_jax(raw_u8)
    assert unpacked.dtype == jnp.float4_e2m1fn and unpacked.shape == (1, 4)
    assert jnp.allclose(
        unpacked.astype(jnp.float32), jnp.array([[0.5, 1.0, 1.5, -1.0]])
    )

    f4x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if f4x2 is None:
        pytest.skip("torch.float4_e2m1fn_x2 unavailable")

    raw_t = torch.tensor([[0x21, 0xA3]], dtype=torch.uint8)
    t_f4 = raw_t.view(f4x2)
    j_f4 = torch_cpu_to_jax(t_f4)
    assert j_f4.dtype == jnp.float4_e2m1fn and j_f4.shape == (1, 4)
    assert jnp.allclose(j_f4.astype(jnp.float32), jnp.array([[0.5, 1.0, 1.5, -1.0]]))

    structs = _out_structs(lambda x: (x.astype(jnp.float32),), [t_f4], n_out=1)
    assert structs[0].shape == (1, 4) and structs[0].dtype == jnp.float32
