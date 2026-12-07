# Copyright 2025 Google LLC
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
"""Torch ops over the vocabulary-parallel verify kernels in
`kernels/vp_spec_verify_pallas.py`, registered once outside `torch.compile`
traces."""

import functools

import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.vp_spec_verify_pallas import (
    vp_post_topp_race_and_mass,
    vp_topp_cand_mass,
)


@functools.cache
def get_vp_topp_cand_mass_op():
    """Torch op `(probs_pad [m, n_pad] f32, thresholds [num_cand, m] f32)`
    -> `[num_cand, m] f32`."""
    op = pallas.jax_op("pallas::vp_topp_cand_mass", vp_topp_cand_mass)
    op.register_fake(
        lambda probs_pad, thresholds: torch.empty(
            thresholds.shape[0],
            probs_pad.shape[0],
            dtype=torch.float32,
            device=probs_pad.device,
        )
    )
    return op


@functools.cache
def get_vp_post_topp_race_and_mass_op():
    """Torch op `(probs_pad, eff_thr, local_excl, rng_key, meta) -> [m, 4] f32`."""
    op = pallas.jax_op("pallas::vp_post_topp_race_and_mass", vp_post_topp_race_and_mass)
    op.register_fake(
        lambda probs_pad, eff_thr, local_excl, rng_key, meta: torch.empty(
            probs_pad.shape[0], 4, dtype=torch.float32, device=probs_pad.device
        )
    )
    return op


def prebuild_vp_spec_verify_ops() -> None:
    """Registers both ops outside `torch.compile` traces."""
    get_vp_topp_cand_mass_op()
    get_vp_post_topp_race_and_mass_op()
