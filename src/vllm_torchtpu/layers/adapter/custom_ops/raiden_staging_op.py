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
"""Compiled pack and unpack of Raiden block-major HBM staging.

`StagingBuffer` (`offload/raiden_staging.py`) runs these on the worker. The
program bodies are `kernels/raiden_staging.py`.
"""

from __future__ import annotations

import functools

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.raiden_staging import (
    StagingLayout,
    make_pack_fn,
    make_unpack_fn,
)


@functools.cache
def staging_programs(layout: StagingLayout):
    """The compiled pack and unpack of one layout."""
    pack_fn = make_pack_fn(layout)
    unpack_fn = make_unpack_fn(layout)
    tag = layout.signature()

    def _pack(
        staging: jax.Array, pools: list[jax.Array], blocks: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return pack_fn(staging, pools, blocks, rows), rows[0]

    def _unpack(
        pools: list[jax.Array], staging: jax.Array, rows: jax.Array, blocks: jax.Array
    ) -> tuple[list[jax.Array], jax.Array]:
        return unpack_fn(pools, staging, rows, blocks), blocks[0]

    pack_op = pallas.jax_op(
        f"pallas::raiden_staging_pack_{tag}", _pack, donate_argnums=(0,)
    )
    unpack_op = pallas.jax_op(
        f"pallas::raiden_staging_unpack_{tag}", _unpack, donate_argnums=(0,)
    )

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_pack(staging, pools, blocks, rows):
        # The staging buffer is donated and written back with `copy_`. The
        # body writes with `.at[].set()`, an XLA scatter, not a Pallas kernel
        # with `input_output_aliases` as `copy_pool_blocks` is, so the write
        # is in place only where XLA honours the donation.
        new_staging, marker = pack_op(staging, pools, blocks, rows)
        staging.copy_(new_staging)
        return marker

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run_unpack(pools, staging, rows, blocks):
        new_pools, marker = unpack_op(pools, staging, rows, blocks)
        for pool, new_pool in zip(pools, new_pools):
            pool.copy_(new_pool)
        return marker

    return run_pack, run_unpack
