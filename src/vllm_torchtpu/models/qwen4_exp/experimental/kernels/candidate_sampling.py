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
# pyrefly: ignore-errors

# Provenance: copied from src/vllm_torchtpu/layers/core/candidate_sampling.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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
"""Qwen4Exp's candidate verify program: the shared one
(``layers/core/candidate_sampling.py``), whose candidate records the ranks can
also exchange with ``oneshot_all_gather``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.core import candidate_sampling as shared
from vllm_torchtpu.layers.core.candidate_sampling import (
    NUM_RESULTS,
    _decide,
    _merge_records,
    _picked_rows,
    _records,
    shard_candidates,
)

from ..kernels.oneshot_all_gather import oneshot_all_gather


def verify_local(
    logits,
    bonus_idx,
    target_idx,
    bounds,
    *operands,
    axis: str,
    kc: int,
    vocab_size: int,
    synthetic: bool,
    oneshot_gather: bool = False,
):
    """The shared ``verify_local``: this rank's shard of the chunk's logits
    [L, Vl], the rows of its bonus tokens [B] and verified slots [T], the
    vocab bounds, then ``operands`` = draft, the sampling parameters, the
    draws, rates and seed in the shared order. ``oneshot_gather``: exchange
    the candidate records with ``oneshot_all_gather`` instead of
    ``lax.all_gather`` (same values)."""
    if not oneshot_gather:
        return shared.verify_local(
            logits,
            bonus_idx,
            target_idx,
            bounds,
            *operands,
            axis=axis,
            kc=kc,
            vocab_size=vocab_size,
            synthetic=synthetic,
        )
    picked = jnp.concatenate([bonus_idx, target_idx])
    x, vals, ids, top, first = shard_candidates(logits, bounds, kc)
    # [tp, L, 2 kc + 2] -> [L, tp, 2 kc + 2], as lax.all_gather's.
    records = oneshot_all_gather(
        _records(vals, ids, top, first), axis, lax.axis_size(axis)
    ).transpose(1, 0, 2)

    def full_rows():
        rows = lax.all_gather(x, axis, axis=1, tiled=True)[:, :vocab_size]
        return jnp.take(rows, picked, axis=0, mode="clip")

    return _decide(
        bonus_idx.shape[0],
        _picked_rows(_merge_records(records, kc), picked),
        full_rows,
        *operands,
        vocab_size=vocab_size,
        synthetic=synthetic,
    )


def candidate_verify(
    *operands, mesh, axis, kc, vocab_size, synthetic, oneshot_gather=False
):
    """Global-view entry: every operand is the ranks' local arrays stacked on
    one leading axis [tp, ...], and so are the results."""
    spec = P(axis)
    local = functools.partial(
        verify_local,
        axis=axis,
        kc=kc,
        vocab_size=vocab_size,
        synthetic=synthetic,
        oneshot_gather=oneshot_gather,
    )

    def body(*args):
        return tuple(o[None] for o in local(*(a[0] for a in args)))

    return jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * len(operands),
        out_specs=(spec,) * NUM_RESULTS,
        check_vma=False,
    )(*operands)
