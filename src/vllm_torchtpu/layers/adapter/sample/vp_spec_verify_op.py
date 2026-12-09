# SPDX-License-Identifier: Apache-2.0
"""Torch ops over the vocabulary-parallel speculative-verify kernels in
``kernels/vp_spec_verify_pallas.py``.

The kernels stay JAX and Pallas only; this module registers them as
``pallas.jax_op``s with fake implementations for ``torch.compile``.
"""

from __future__ import annotations

from typing import Any

from vllm_torchtpu.kernels.vp_spec_verify_pallas import (
    vp_post_topp_race_and_mass,
    vp_topp_cand_mass,
)

_CAND_MASS_OP: Any = None
_POST_TOPP_OP: Any = None


def get_vp_topp_cand_mass_op() -> Any:
    """Torch op `(probs_pad [m, n_pad] f32, thresholds [num_cand, m] f32)
    -> [num_cand, m] f32`."""
    global _CAND_MASS_OP
    if _CAND_MASS_OP is None:
        import torch
        from torch_tpu._internal import pallas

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
        import torch
        from torch_tpu._internal import pallas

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
    """Register both `pallas.jax_op`s outside `torch.compile` traces."""
    get_vp_topp_cand_mass_op()
    get_vp_post_topp_race_and_mass_op()
