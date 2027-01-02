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
"""The op that copies KV cache pages inside a forward (`tree.copy_tree_pages`)."""

from __future__ import annotations

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.page_copy import copy_pages


def _copy(
    src: jax.Array, dst: jax.Array, caches: list[jax.Array]
) -> tuple[jax.Array, ...]:
    return copy_pages(src, dst, *caches)


# `copy_pages` on any number of caches, each donated and updated in place.
copy_pages_op = pallas.jax_op(
    "pallas::hy4_flash_copy_pages", _copy, donate_argnums=(2,)
)
copy_pages_op.register_fake(
    lambda src, dst, caches: tuple(torch.empty_like(c) for c in caches)
)
