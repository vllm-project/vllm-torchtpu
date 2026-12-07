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
"""TPU_FUSED_NORM_QKVA's [1, n] weight rows, built once at arm time.

The fused norm + qkv_a kernel reads four per-layer vectors (the input norm's
weight, the projection's per-channel scale, the two latent norm weights) as
[1, n] rows. Each row is shaped on the host and uploaded into a buffer of its
own, so no step relays a 1-D vector out into a row.
"""

import inspect

import pytest
import torch

from vllm_torchtpu.layers.adapter import rmsnorm


@pytest.mark.parametrize(
    ("n", "dtype"),
    [
        (6144, torch.bfloat16),
        (2624, torch.float32),
        (2048, torch.bfloat16),
        (512, torch.bfloat16),
    ],
)
def test_a_row_is_a_two_d_copy_in_its_own_buffer(n, dtype):
    t = torch.randn(n).to(dtype)
    row = rmsnorm._uploaded_row(t)
    assert row.shape == (1, n) and row.dtype == dtype and row.device == t.device
    assert row.is_contiguous() and row._base is None
    assert row.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
    assert row.untyped_storage().nbytes() == n * row.element_size()
    torch.testing.assert_close(row[0], t, rtol=0, atol=0)


def test_a_row_of_a_view_does_not_alias_the_base():
    base = torch.randn(4, 512, dtype=torch.bfloat16)
    row = rmsnorm._uploaded_row(base[2])
    assert row.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    assert row.untyped_storage().nbytes() == 512 * row.element_size()
    base.zero_()
    assert row.abs().sum() > 0


def test_a_row_does_not_track_the_weight():
    w = torch.nn.Parameter(torch.randn(2048, dtype=torch.bfloat16))
    row = rmsnorm._uploaded_row(w)
    assert not row.requires_grad and row.grad_fn is None


def test_arm_norm_qkva_builds_every_row_through_the_upload():
    src = inspect.getsource(rmsnorm.arm_norm_qkva)
    assert "register_buffer(name, _uploaded_row(t), persistent=False)" in src
    assert ".reshape(1, -1).clone()" not in src
    for name in ("_nq_lnw", "_nq_ws", "_nq_qa", "_nq_kva"):
        assert f'("{name}",' in src
