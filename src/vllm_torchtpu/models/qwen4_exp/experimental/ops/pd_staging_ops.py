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
"""Torch custom-op bridges for Qwen4Exp P/D pool staging kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def build_pd_shared_scatter_op(fn: Callable[..., Any]) -> Any:
    """Register the donating shared-scatter custom op for P/D pool staging."""
    import jax
    from torch_tpu._internal import pallas

    # pallas.jax_op verifies that every argument is annotated; an unannotated
    # function is refused at registration.
    def scatter_fn(
        pool: jax.Array, gathered: jax.Array, src: jax.Array, dst: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return fn(pool, gathered, src, dst), src[0]

    op = pallas.jax_op(
        "pallas::qwen4_exp_pd_shared_scatter", scatter_fn, donate_argnums=(0,)
    )
    op.register_fake(
        lambda pool, gathered, src, dst: (
            torch.empty_like(pool),
            torch.empty((), dtype=src.dtype, device=src.device),
        )
    )
    return op


def build_pd_verify_split_keys_op(
    gather: Callable[..., Any], row_sublanes: int, row_lanes: int
) -> Any:
    """Register the read-only split-key verification custom op."""
    import jax
    from torch_tpu._internal import pallas

    def verify_fn(
        pool: jax.Array, staging: jax.Array, src: jax.Array, dst: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        stage_rows = gather(staging.reshape(-1, row_sublanes, row_lanes), src)
        pool_rows = gather(pool.reshape(-1, row_sublanes, row_lanes), dst)
        return stage_rows, pool_rows

    op = pallas.jax_op("pallas::qwen4_exp_pd_verify_split_keys", verify_fn)
    op.register_fake(
        lambda pool, staging, src, dst: tuple(
            torch.empty(
                (src.shape[0], row_sublanes, row_lanes),
                dtype=torch.uint8,
                device=src.device,
            )
            for _ in range(2)
        )
    )
    return op


def build_pd_repack_op(name: str, fn: Callable[..., Any]) -> Any:
    """Register a donating P/D repack custom op under the qwen4_exp namespace."""
    import jax
    from torch_tpu._internal import pallas

    def repack_fn(
        pool: jax.Array,
        staging: jax.Array,
        main_src: jax.Array,
        main_dst: jax.Array,
        copy_src: jax.Array,
        copy_dst: jax.Array,
        gdn_src: jax.Array,
        gdn_dst: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        out = fn(
            pool, staging, main_src, main_dst, copy_src, copy_dst, gdn_src, gdn_dst
        )
        return out, main_src.reshape(-1)[0]

    op = pallas.jax_op(f"pallas::qwen4_exp_{name}", repack_fn, donate_argnums=(0,))
    op.register_fake(
        lambda pool, staging, main_src, *rest: (
            torch.empty_like(pool),
            torch.empty((), dtype=main_src.dtype, device=main_src.device),
        )
    )
    return op
