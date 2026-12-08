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
"""The vocabulary-parallel verify's Pallas ops, read from a torch.compile'd caller."""

import pytest
import torch

pytest.importorskip("torch_tpu")

from vllm_torchtpu.layers.adapter.sample import vp_spec_verify_ops as ops  # noqa: E402


def test_compiled_caller_reads_the_prebuilt_ops():
    """After the prebuild, a fullgraph-compiled caller gets the same op objects
    and never traces `pallas.jax_op`, which Dynamo cannot trace."""
    ops.prebuild_vp_spec_verify_ops()
    built = (ops.get_vp_topp_cand_mass_op(), ops.get_vp_post_topp_race_and_mass_op())

    @torch.compile(backend="eager", fullgraph=True)
    def caller(x: torch.Tensor) -> torch.Tensor:
        assert ops.get_vp_topp_cand_mass_op() is built[0]
        assert ops.get_vp_post_topp_race_and_mass_op() is built[1]
        return x + 1

    assert torch.equal(caller(torch.ones(4)), torch.full((4,), 2.0))


def test_prebuild_keeps_the_ops():
    ops.prebuild_vp_spec_verify_ops()
    first = ops.get_vp_topp_cand_mass_op()
    ops.prebuild_vp_spec_verify_ops()
    assert ops.get_vp_topp_cand_mass_op() is first
