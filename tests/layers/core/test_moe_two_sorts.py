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
"""The non-EP grouped-matmul MoE's routing metadata where neither the counting
sort nor the single packed sort builds it (above the single-sort cap here):
two sorts, the token ids by division of the forward permutation, and the same
metadata as the three sorts gave. The expert-parallel path keeps its sorts."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.layers.core import fused_moe_gmm

pytestmark = pytest.mark.cpu_test

# A whole-expert (non-EP) layer of the Qwen3.5 prefill legs: 512 experts,
# top-10. 256 tokens route 2,560 rows, above the 2,048-row single-sort cap.
EXPERTS, TOPK, HIDDEN = 512, 10, 16


def _inputs(num_tokens, seed, padded_tokens=0):
    rng = np.random.default_rng(seed)
    ids = np.stack(
        [rng.choice(EXPERTS, TOPK, replace=False) for _ in range(num_tokens)]
    ).astype(np.int32)
    weights = rng.random((num_tokens, TOPK)).astype(np.float32)
    if padded_tokens:
        # Padded tokens keep their ids with zero weights; with
        # skip_padded_tokens they become invalid rows on the sentinel key.
        weights[-padded_tokens:] = 0.0
    hidden = rng.standard_normal((num_tokens, HIDDEN)).astype(np.float32)
    return jnp.asarray(hidden), jnp.asarray(ids), jnp.asarray(weights)


def _prepare(*args, use_ep=False, skip_padded_tokens=False):
    return fused_moe_gmm.prepare_routed_gmm_inputs(
        *args,
        local_num_experts=EXPERTS,
        topk=TOPK,
        use_ep=use_ep,
        use_sparse_core=False,
        skip_padded_tokens=skip_padded_tokens,
    )


def _reference(hidden, ids, weights, skip_padded_tokens=False):
    """The metadata the three sorts built (a stable sort of the keys, its
    inverse, and the token ids gathered in sorted order), in numpy."""
    ids, weights = np.asarray(ids).reshape(-1), np.asarray(weights).reshape(-1)
    valid = ids >= 0
    if skip_padded_tokens:
        valid &= weights != 0
    keys = np.where(valid, ids, EXPERTS)
    order = np.argsort(keys, kind="stable")
    tokens = np.arange(np.asarray(hidden).shape[0], dtype=np.int32).repeat(TOPK)
    token_ids = tokens[order]
    return (
        np.asarray(hidden)[token_ids],
        np.bincount(keys[valid], minlength=EXPERTS)[:EXPERTS].astype(np.int32),
        np.argsort(order, kind="stable").astype(np.int32),
        weights,
        valid,
        token_ids,
    )


def _sorts(*args, **kwargs):
    """The number of sort ops prepare_routed_gmm_inputs traces."""
    jaxpr = jax.make_jaxpr(functools.partial(_prepare, **kwargs))(*args)

    def subjaxprs(eqn):
        for value in eqn.params.values():
            for v in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(v, "jaxpr", v)
                if hasattr(inner, "eqns"):
                    yield inner

    def count(jpr):
        n = 0
        for eqn in jpr.eqns:
            n += eqn.primitive.name == "sort"
            for sub in subjaxprs(eqn):
                n += count(sub)
        return n

    return count(jaxpr.jaxpr)


@pytest.mark.parametrize(
    "num_tokens,padded,skip,use_ep",
    [
        (256, 0, False, False),
        (256, 37, True, False),
        (2048, 0, False, False),
        (256, 0, False, True),
        (128, 0, False, False),
    ],
    ids=[
        "2560_rows",
        "2560_rows_padded",
        "20480_rows",
        "expert_parallel",
        "within_the_single_sort_cap",
    ],
)
def test_the_metadata_is_the_three_sorts_metadata(num_tokens, padded, skip, use_ep):
    args = _inputs(num_tokens, seed=num_tokens + padded, padded_tokens=padded)
    got = _prepare(*args, use_ep=use_ep, skip_padded_tokens=skip)
    want = _reference(*args, skip_padded_tokens=skip)
    assert len(got) == len(want) == 6
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(a), b)


def test_the_non_ep_path_above_the_cap_runs_two_sorts():
    """The forward permutation and its inverse; no packed sort for the token
    ids."""
    assert _sorts(*_inputs(256, seed=1)) == 2


def test_the_expert_parallel_path_keeps_its_three_sorts():
    """Expert parallelism without the SparseCore permute, above the cap: the
    forward permutation, its inverse and the packed sort of the token ids."""
    assert _sorts(*_inputs(256, seed=1), use_ep=True) == 3
