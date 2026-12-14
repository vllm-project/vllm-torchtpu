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
"""The sparse MLA SparseCore gather, with its batch fitted to top-k widths
that are not a power-of-two multiple.

The shared ``dsa_gather_native_sc`` needs ``out_size`` to split into whole
owner batches of ``atoms_per_batch``; ERNIE 5.5's DSA top-k width (2048
indexer picks + a 128-token window = 2176) does not at small token buckets.
`patch.py` installs `dsa_gather_native_sc` in place of the shared function
for ERNIE 5.5 only: it lowers ``atoms_per_batch`` with `fit_atoms_per_batch`
and runs the shared gather, which then keeps it. Every width the shared gather
serves fits unchanged.
"""

from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import native_sc_gather

# Captured at import, before `install` rebinds the module attribute.
_shared_dsa_gather_native_sc = native_sc_gather.dsa_gather_native_sc


def fit_atoms_per_batch(out_size: int, atoms_per_batch: int, num_owners: int) -> int:
    """`atoms_per_batch`, lowered so `out_size` rows fill whole owner batches.

    Clamped to the atoms `out_size` holds per owner; if those do not split
    into whole batches of the request, the largest power of two that does
    (so a top-k width of 2560 gathers at 32-token chunks with 8 atoms).
    """
    atoms_per_owner = out_size // (num_owners * native_sc_gather.OCCURRENCES_PER_ATOM)
    if atoms_per_batch > atoms_per_owner > 0:
        atoms_per_batch = atoms_per_owner
    if atoms_per_batch <= 0:
        raise ValueError(
            f"atoms_per_batch ({atoms_per_batch}) must be > 0 "
            f"(out_size={out_size}, num_owners={num_owners})"
        )
    if (
        out_size % (num_owners * native_sc_gather.OCCURRENCES_PER_ATOM) == 0
        and atoms_per_owner % atoms_per_batch
    ):
        largest_pow2 = 1 << (atoms_per_batch.bit_length() - 1)
        atoms_per_batch = min(atoms_per_owner & -atoms_per_owner, largest_pow2)
    return atoms_per_batch


def dsa_gather_native_sc(
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    indices: jax.Array,
    *,
    out_size: int,
    atoms_per_batch: int = 16,
    **kwargs: Any,
) -> tuple[jax.Array, jax.Array]:
    """The shared gather at `fit_atoms_per_batch`'s batch."""
    # The shared gather's owner count.
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core if tpu_info is not None else None
    num_cores = sc_info.num_cores if sc_info is not None else native_sc_gather.NUM_CORES
    num_subcores = (
        sc_info.num_subcores if sc_info is not None else native_sc_gather.NUM_SUBCORES
    )
    return _shared_dsa_gather_native_sc(
        nope_cache,
        rope_cache,
        indices,
        out_size=out_size,
        atoms_per_batch=fit_atoms_per_batch(
            out_size, atoms_per_batch, num_cores * num_subcores
        ),
        **kwargs,
    )


def install() -> None:
    """Serve the shared sparse MLA kernel (it calls
    ``native_sc_gather.dsa_gather_native_sc``) with the fitted batch;
    idempotent."""
    native_sc_gather.dsa_gather_native_sc = dsa_gather_native_sc
