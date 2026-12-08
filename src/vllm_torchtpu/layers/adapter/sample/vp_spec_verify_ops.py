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
`kernels/vp_spec_verify_pallas.py`.

Each op is built on its first call and kept in a module global. The verify
runs inside `torch.compile`, which cannot trace `pallas.jax_op`, so the runner
builds both ops (`prebuild_vp_spec_verify_ops`) before its first trace; a
traced call then reads the global as a constant. `functools.cache` does not do
this: Dynamo skips the cache wrapper and traces the builder.
"""

from typing import Any

import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.vp_spec_verify_pallas import (
    vp_post_topp_race_and_mass,
    vp_topp_cand_mass,
)

_CAND_MASS_OP: Any = None
_POST_TOPP_OP: Any = None


def get_vp_topp_cand_mass_op() -> Any:
    """Torch op `(probs_pad [m, n_pad] f32, thresholds [num_cand, m] f32)`
    -> `[num_cand, m] f32`."""
    global _CAND_MASS_OP
    if _CAND_MASS_OP is None:
        op = pallas.jax_op("pallas::vp_topp_cand_mass", vp_topp_cand_mass)
        op.register_fake(
            lambda probs_pad, thresholds: torch.empty(
                thresholds.shape[0],
                probs_pad.shape[0],
                dtype=torch.float32,
                device=probs_pad.device,
            )
        )
        _CAND_MASS_OP = op
    return _CAND_MASS_OP


def get_vp_post_topp_race_and_mass_op() -> Any:
    """Torch op `(probs_pad, eff_thr, local_excl, rng_key, meta) -> [m, 4] f32`."""
    global _POST_TOPP_OP
    if _POST_TOPP_OP is None:
        op = pallas.jax_op(
            "pallas::vp_post_topp_race_and_mass", vp_post_topp_race_and_mass
        )
        op.register_fake(
            lambda probs_pad, eff_thr, local_excl, rng_key, meta: torch.empty(
                probs_pad.shape[0], 4, dtype=torch.float32, device=probs_pad.device
            )
        )
        _POST_TOPP_OP = op
    return _POST_TOPP_OP


def prebuild_vp_spec_verify_ops() -> None:
    """Builds both ops outside `torch.compile` traces."""
    get_vp_topp_cand_mass_op()
    get_vp_post_topp_race_and_mass_op()
