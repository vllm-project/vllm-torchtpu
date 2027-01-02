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
"""The batched RPA MIXED kernel skips the QK mask only where it is all True.

`kernel.block_fully_visible` decides from a step's scalars that
`kernel.generate_mask` would keep every score of the block, for the first q
chunk and so for every later one, on every lane. This checks the two against
each other on the boundary of each term: the causal offset (the block's last
key against the first query row), the lane's valid keys, and NEW_TOKENS_ONLY's
`local_k_start`; a CACHE_ONLY lane's valid keys end at its `local_k_end`, as
the kernel builds them. Without causality, only the valid keys count. It also
checks that each static guard alone (a sliding window, DECODE,
`ServingConfigs.vpu_diet` off) turns the skip off for a block every term
passes, and that the wrapper's `vpu_diet` reaches the MIXED kernel.
"""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from tests.kernels.experimental.batched_rpa.batched_rpa_test_utils import (
    _sub_jaxprs,
    rpa_kernels_of_a_16_token_bucket,
)
from vllm_torchtpu.kernels.experimental.batched_rpa import configs, kernel

_BQ, _BKV, _NQ = 16, 256, 4
_FULL = configs.AttentionScope.FULL
_NEW = configs.AttentionScope.NEW_TOKENS_ONLY
_CACHE = configs.AttentionScope.CACHE_ONLY
# Each term just inside and just outside its bound.
_CAUSAL = (-_BKV - 1, -_BKV, 1 - _BKV, 2 - _BKV, 0)
_N_VALID = (_BKV - 1, _BKV)
_LOCAL_K_START = (-1, 0, 1)
_LOCAL_K_END = (_BKV - 1, _BKV, _BKV + 1)
# A lane every term passes.
_VISIBLE = (-_BKV, _BKV, 0, _BKV)


def _cfgs(
    scope,
    batch_size,
    mode=configs.RpaCase.MIXED,
    sliding_window=None,
    causal=True,
    vpu_diet=True,
):
    serve = configs.ServingConfigs(
        num_seqs=8,
        page_size=128,
        total_q_tokens=_BQ,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        attention_scope=scope,
        vpu_diet=vpu_diet,
    )
    model = configs.ModelConfigs(
        num_q_heads=_NQ,
        num_kv_heads=1,
        head_dim=256,
        mask_value=-1e9,
        sliding_window=sliding_window,
        causal=causal,
    )
    block = configs.BlockSizes(
        bq_sz=_BQ, bq_c_sz=_BQ, bkv_sz=_BKV, batch_size=batch_size
    )
    return configs.RpaConfigs(
        block=block,
        model=model,
        serve=serve,
        mode=mode,
        vmem_limit_bytes=1 << 26,
    )


def _metadata(scope, lanes):
    """lanes: (causal_offset, n_valid, local_k_start, local_k_end) per lane."""

    def ints(values):
        return [jnp.int32(v) for v in values]

    causal, n_valid, start, end = zip(*lanes)
    # The CACHE_ONLY pass fetches no new token.
    new = [0 if scope == _CACHE else n - n // 2 for n in n_valid]
    stitch = kernel.StitchMetadata(
        bkv_sz_frm_cache=ints(n - k for n, k in zip(n_valid, new)),
        bkv_sz_frm_new=ints(new),
        new_kv_len_start=ints(0 for _ in lanes),
    )
    step = kernel.ComputeMetadata(
        causal_offset=ints(causal),
        local_k_start=ints(start) if scope == _NEW else None,
        local_k_end=ints(end) if scope == _CACHE else None,
    )
    return stitch, step


def _check_against_the_mask(cfgs, scope, batch_size):
    shape = (batch_size, 1, _BQ * cfgs.aligned_num_q_heads_per_kv_head, _BKV)
    starts = _LOCAL_K_START if scope == _NEW else (0,)
    ends = _LOCAL_K_END if scope == _CACHE else (_BKV,)
    outcomes = set()
    for lane in itertools.product(_CAUSAL, _N_VALID, starts, ends):
        if scope == _CACHE:
            # Its valid keys are its cached ones: local_k_end, clamped.
            lane = (lane[0], min(max(lane[3], 0), _BKV), lane[2], lane[3])
        # With two lanes, the lane under test sits next to a fully visible
        # lane, first and second.
        orders = [[lane]] if batch_size == 1 else [[lane, _VISIBLE], [_VISIBLE, lane]]
        for lanes in orders:
            stitch, step = _metadata(scope, lanes)
            masks = kernel.generate_mask(
                shape, bq_start=0, stitch_meta=stitch, step_meta=step, cfgs=cfgs
            )
            want = all(bool(np.all(np.asarray(m))) for m in masks)
            got = kernel.block_fully_visible(stitch, step, cfgs)
            assert got is not None
            assert bool(got) == want, lanes
            outcomes.add(want)
    assert outcomes == {True, False}


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("scope", [_FULL, _NEW, _CACHE])
def test_block_fully_visible_iff_the_mask_keeps_every_score(scope, batch_size):
    _check_against_the_mask(_cfgs(scope, batch_size), scope, batch_size)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_non_causal_block_fully_visible_iff_the_mask_keeps_every_score(batch_size):
    # A non-causal call takes no attention scope, and its mask bounds keys by
    # the tile's valid KV count alone: a block past the first query row whose
    # keys are all valid is fully visible.
    cfgs = _cfgs(_FULL, batch_size, causal=False)
    _check_against_the_mask(cfgs, _FULL, batch_size)
    stitch, step = _metadata(_FULL, [(0, _BKV, 0, _BKV)] * batch_size)
    assert bool(kernel.block_fully_visible(stitch, step, cfgs))


@pytest.mark.parametrize("guard", ["sliding_window", "decode", "diet_off"])
def test_each_static_guard_keeps_the_mask(guard):
    stitch, step = _metadata(_FULL, [_VISIBLE])
    # Without the guard, this block skips the mask.
    assert bool(kernel.block_fully_visible(stitch, step, _cfgs(_FULL, 1)))
    mode = configs.RpaCase.DECODE if guard == "decode" else configs.RpaCase.MIXED
    window = _BKV // 2 if guard == "sliding_window" else None
    cfgs = _cfgs(
        _FULL, 1, mode=mode, sliding_window=window, vpu_diet=guard != "diet_off"
    )
    if guard == "sliding_window":
        # The window masks scores in this block, so skipping the mask would
        # attend past it.
        shape = (1, 1, _BQ * cfgs.aligned_num_q_heads_per_kv_head, _BKV)
        (mask,) = kernel.generate_mask(
            shape, bq_start=0, stitch_meta=stitch, step_meta=step, cfgs=cfgs
        )
        assert not np.all(np.asarray(mask))
    assert kernel.block_fully_visible(stitch, step, cfgs) is None


def _dots(jaxpr):
    """The dot_generals in `jaxpr` and in every jaxpr below it."""
    return sum(
        1
        if eqn.primitive.name == "dot_general"
        else sum(_dots(sub) for sub in _sub_jaxprs(eqn))
        for eqn in jaxpr.eqns
    )


def test_the_wrappers_vpu_diet_reaches_the_mixed_kernel():
    # With the diet, MIXED traces its step twice, unmasked under
    # pl.when(block_fully_visible) and masked under its negation; without
    # it, once, masked. The kernels come in trace order: DECODE, MIXED.
    _, plain = rpa_kernels_of_a_16_token_bucket(vpu_diet=False)
    _, diet = rpa_kernels_of_a_16_token_bucket(vpu_diet=True)
    assert _dots(diet.params["jaxpr"]) > _dots(plain.params["jaxpr"]) > 0
