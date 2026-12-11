# SPDX-License-Identifier: Apache-2.0
"""Prefill slot-list candidates stacked on the decode-row bound: with
``decode_rows`` given, a step past the bound still routes its classes through
`_prefill_candidates`, and ``return_scores`` still refuses it."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

def _args():
    return (
        jnp.zeros((4, 2, 128), jnp.bfloat16),
        jnp.zeros((8, 128, 128), jnp.bfloat16),
        jnp.array([4], jnp.int32),
        jnp.zeros((1, 8), jnp.int32),
        jnp.array([0, 4], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
    )
KW = dict(block_size=128, topk=16, init_blocks=1, local_blocks=2, rank=0, dcp=4)


@pytest.fixture
def routed(monkeypatch):
    seen = {}

    def fake_class_candidates(*args, **kwargs):
        seen["candidates"] = args[8]
        return jnp.zeros((4, 64), jnp.float32)

    def fake_is_prefill(rows, max_num_seqs, decode_rows=None):
        seen["gate"] = (rows, max_num_seqs, decode_rows)
        return True

    monkeypatch.setattr(msa_dcp, "_class_candidates", fake_class_candidates)
    monkeypatch.setattr(msa_dcp.msa_indexer, "is_prefill_step", fake_is_prefill)
    monkeypatch.setattr(msa_dcp.envs, "TPU_MINIMAX_M3_PREFILL_CANDIDATES_SLOTS", 6)
    return seen


@pytest.mark.parametrize("decode_rows", [None, 1, 3])
def test_slot_candidates_with_decode_rows(routed, decode_rows):
    msa_dcp.candidates_dcp(*_args(), decode_rows=decode_rows, **KW)
    assert routed["candidates"].func is msa_dcp._prefill_candidates
    assert routed["candidates"].keywords["depth"] == 6
    num_heads = _args()[0].shape[1]
    want = None if decode_rows is None else num_heads * decode_rows
    assert routed["gate"][2] == want


def test_return_scores_still_refused_on_prefill(routed):
    with pytest.raises(ValueError, match="decode steps only"):
        msa_dcp.candidates_dcp(*_args(), decode_rows=2, return_scores=True, **KW)
