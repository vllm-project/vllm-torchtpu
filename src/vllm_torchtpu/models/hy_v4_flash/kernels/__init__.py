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
"""Pallas kernels for Hy4-Flash, and what they ask the chip."""

from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def scoped_vmem_limit(fraction: float = 0.5, interpret: bool = False) -> int | None:
    """The VMEM a kernel may take: `fraction` of the chip's VMEM, which its
    double-buffered blocks need beyond the compiler's default scoped limit.
    None (that default) under the interpreter, which has no chip to ask."""
    if interpret:
        return None
    return int(pltpu.get_tpu_info().vmem_capacity_bytes * fraction)


def sparse_core_info(without: str):
    """The chip's SparseCore info (`get_sparse_core_info`) for a caller that
    was asked to use the SparseCores. On a chip without SparseCores these
    kernels support, None after one warning that says what the caller does
    `without` them: the same result, slower."""
    info = get_sparse_core_info()
    if info is None:
        logger.warning_once(
            "Hy4-Flash: this chip has no SparseCore the kernels support: %s.",
            without,
        )
    return info
