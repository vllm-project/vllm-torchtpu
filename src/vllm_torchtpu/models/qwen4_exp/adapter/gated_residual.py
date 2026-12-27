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
"""PyTorch-to-JAX bridge for tokamax's gated-residual hyper-connection ops."""

from __future__ import annotations

import functools
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    MixOp = Callable[
        [
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            float,
        ],
        tuple[torch.Tensor, torch.Tensor],
    ]
    MixNoInjectOp = Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, float],
        torch.Tensor,
    ]
    CombineOp = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

_TOKAMAX_MODULE = "tokamax._src.ops.experimental.gated_residual"

__all__ = ["GatedResidualOps", "load_gated_residual_ops"]


@dataclass(frozen=True, kw_only=True)
class GatedResidualOps:
    """Registered ``torch.tpu.pallas.jax_op`` handles for gated residual."""

    mix: MixOp
    mix_no_inject: MixNoInjectOp
    combine: CombineOp


def _has_module(dotted: str) -> bool:
    parts = dotted.split(".")
    for end in range(1, len(parts) + 1):
        if importlib.util.find_spec(".".join(parts[:end])) is None:
            return False
    return True


def _register_mix_ops(
    src_dir: Path,
) -> tuple[MixOp, MixNoInjectOp]:
    # Lazy import avoids importing tokamax when the experimental op is absent.
    from tokamax._src.ops.experimental import gated_residual as tk_gr  # noqa: PLC0415

    mix_name = hashed_op_name("pallas::qwen4_exp_hc_mix", src_dir)
    mix_no_inj_name = hashed_op_name("pallas::qwen4_exp_hc_mix_no_inject", src_dir)

    @pallas.jax_op(mix_name)
    def mix_op(
        x: jax.Array,
        w_norm: jax.Array,
        w_down: jax.Array,
        w_up_t: jax.Array,
        w_inject: jax.Array,
        hc_count: int,
        rms_norm_eps: float,
    ) -> tuple[jax.Array, jax.Array]:
        weights = tk_gr.GatedResidualWeights(
            w_norm=w_norm,
            w_down=w_down,
            w_up_t=w_up_t,
            w_inject=w_inject,
        )
        block_in, inj = tk_gr.gated_residual_mix_pallas(
            x, weights, hc_count=hc_count, rms_norm_eps=rms_norm_eps
        )
        assert inj is not None
        return block_in, inj

    @mix_op.register_fake
    def _(
        x: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up_t: torch.Tensor,
        w_inject: torch.Tensor,
        hc_count: int,
        rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del w_norm, w_down, w_up_t, w_inject, rms_norm_eps
        tokens, hc_hidden = x.shape
        return (
            x.new_empty((tokens, hc_hidden // hc_count), dtype=torch.bfloat16),
            x.new_empty((tokens, hc_count), dtype=torch.float32),
        )

    @pallas.jax_op(mix_no_inj_name)
    def mix_no_inject_op(
        x: jax.Array,
        w_norm: jax.Array,
        w_down: jax.Array,
        w_up_t: jax.Array,
        hc_count: int,
        rms_norm_eps: float,
    ) -> jax.Array:
        weights = tk_gr.GatedResidualWeights(
            w_norm=w_norm,
            w_down=w_down,
            w_up_t=w_up_t,
            w_inject=None,
        )
        block_in, _ = tk_gr.gated_residual_mix_pallas(
            x, weights, hc_count=hc_count, rms_norm_eps=rms_norm_eps
        )
        return block_in

    @mix_no_inject_op.register_fake
    def _(
        x: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up_t: torch.Tensor,
        hc_count: int,
        rms_norm_eps: float,
    ) -> torch.Tensor:
        del w_norm, w_down, w_up_t, rms_norm_eps
        tokens, hc_hidden = x.shape
        return x.new_empty((tokens, hc_hidden // hc_count), dtype=torch.bfloat16)

    return cast("MixOp", mix_op), cast("MixNoInjectOp", mix_no_inject_op)


def _register_combine_op(src_dir: Path) -> CombineOp:
    # Lazy import avoids importing tokamax when the experimental op is absent.
    from tokamax._src.ops.experimental import gated_residual as tk_gr  # noqa: PLC0415

    combine_name = hashed_op_name("pallas::qwen4_exp_hc_combine", src_dir)

    @pallas.jax_op(combine_name)
    def combine_op(
        block_output: jax.Array,
        x: jax.Array,
        inject_weight: jax.Array,
    ) -> jax.Array:
        return tk_gr.gated_residual_combine_pallas(block_output, x, inject_weight)

    @combine_op.register_fake
    def _(
        block_output: torch.Tensor,
        x: torch.Tensor,
        inject_weight: torch.Tensor,
    ) -> torch.Tensor:
        del block_output, inject_weight
        return torch.empty_like(x)

    return cast("CombineOp", combine_op)


@functools.cache
def load_gated_residual_ops() -> GatedResidualOps | None:
    """Returns registered tokamax gated-residual ops, or None if unavailable.

    Callers resolve this once at layer init so ``torch.compile`` never traces a
    cold import or op registration.
    """
    if not _has_module(_TOKAMAX_MODULE):
        return None
    # Lazy import keeps tokamax registration out of module import time.
    from tokamax._src.ops.experimental import gated_residual as tk_gr  # noqa: PLC0415

    assert tk_gr.__file__ is not None
    src_dir = Path(tk_gr.__file__).parent
    mix_op, mix_no_inject_op = _register_mix_ops(src_dir)
    combine_op = _register_combine_op(src_dir)
    return GatedResidualOps(
        mix=mix_op,
        mix_no_inject=mix_no_inject_op,
        combine=combine_op,
    )
