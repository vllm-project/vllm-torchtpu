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
"""The routed experts at e2m1 as the cut op takes them: the engine's
float4_e2m1fn_x2 tensors (two values an element along the last axis) bound in
place to the program's float4_e2m1fn operands, by their values, not their
elements (`_values`, `_fits`), and declared to JAX at the doubled last axis
(`_jax_shape`, `_jax_dtype`), as torch_tpu hands such a tensor to JAX."""

import ml_dtypes
import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP

X2 = getattr(torch, "float4_e2m1fn_x2", None)
pytestmark = pytest.mark.skipif(X2 is None, reason="this torch has no float4_e2m1fn_x2")


def test_the_program_dtype_maps_to_the_packed_torch_dtype():
    assert MP.torch_dtype(np.dtype(ml_dtypes.float4_e2m1fn)) is X2
    assert MP.torch_dtype("float4_e2m1fn") is X2
    assert MP.PACKED[X2] == 2


def test_an_engine_w13_fits_the_program_operand_by_values():
    # EP2 x TP4: w13 [128, 6144, 512] float4_e2m1fn_x2 is the program's
    # float4_e2m1fn [128, 6144, 1024] (gate and up, 512 inputs each).
    t = torch.empty((4, 64, 16), dtype=X2)
    shp = (4, 64, 32)
    assert MP._values(t) == 4 * 64 * 32
    assert MP._fits(t, shp, X2)
    assert MP._jax_shape(t) == shp
    assert MP._jax_dtype(t.dtype) == np.dtype(ml_dtypes.float4_e2m1fn)


def test_an_element_count_alone_does_not_fit():
    # (the control: the program's shape at the tensor's element count is half
    # its values, and is refused)
    t = torch.empty((4, 64, 16), dtype=X2)
    assert not MP._fits(t, (4, 64, 16), X2)
    assert not MP._fits(t, (4, 64, 32), torch.uint8)


def test_unpacked_dtypes_keep_their_elements_and_shape():
    t = torch.empty((3, 5), dtype=torch.float32)
    assert MP._values(t) == 15 and MP._jax_shape(t) == (3, 5)
    assert MP._jax_dtype(torch.bfloat16) == np.dtype(ml_dtypes.bfloat16)
    assert MP._jax_dtype(torch.uint32) == np.dtype(np.uint32)
