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
"""TPU tests for Qwen4Exp's tokamax QSA path.

Kept separate from ``test_qwen4_exp_tokamax_qsa.py`` so that file remains
CPU-only and TPU checks skip cleanly on TPU generations below 7.
"""

from __future__ import annotations

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.adapter.qsa import (
    TokamaxQsaStatics,
    load_tokamax_qsa_op,
    tokamax_qsa_attention,
)

pytestmark = pytest.mark.tpu_test

_RATIO = 4
_STATICS = TokamaxQsaStatics(
    compress_ratio=_RATIO,
    topk_blocks=4,
    rope_dim=64,
    rope_theta=1e7,
    scale=256**-0.5,
    norm_eps=1e-6,
)


@pytest.fixture
def tpu_gen7() -> None:
    jax = pytest.importorskip("jax")
    pltpu = pytest.importorskip("jax.experimental.pallas.tpu")
    if jax.default_backend() != "tpu":
        pytest.skip("tokamax QSA needs a TPU backend.")
    if pltpu.get_tpu_info().generation < 7:  # pyrefly: ignore[missing-attribute]
        pytest.skip("tokamax QSA is supported on TPU generation 7+.")


def test_tokamax_qsa_no_ring_slot_does_not_overwrite_last_slot(
    tpu_gen7: None,  # noqa: ARG001
) -> None:
    """A dummy/padded row with raw_ring_indices == -1 must drop its ring write
    rather than wrapping to slot num_ring_slots - 1 or aliasing row 0."""
    pytest.importorskip("torch_tpu")
    op = load_tokamax_qsa_op()
    # Kept until rebased onto main's tokamax pin; replace with `assert op is not None`.
    if op is None:
        pytest.skip("installed tokamax wheel predates qsa_attention")

    device = torch.device("tpu")
    num_ring_slots = 4
    last_slot = num_ring_slots - 1
    page_size = 16
    ring_size = 2 * _RATIO
    main_pool = torch.zeros(
        (4, page_size, 1, 2, 256), dtype=torch.bfloat16, device=device
    )
    index_pool = torch.zeros(
        (4, page_size // _RATIO // 2, 2, 128), dtype=torch.bfloat16, device=device
    )
    sentinel_last_slot = torch.full((ring_size, 128), 7.5, dtype=torch.bfloat16)
    raw_ring_cpu = torch.zeros((num_ring_slots, ring_size, 128), dtype=torch.bfloat16)
    raw_ring_cpu[last_slot] = sentinel_last_slot
    raw_ring = raw_ring_cpu.to(device)

    # Row 0: active request in slot 1 (1 token, key 3.0).
    # Row 1: dummy/padded with -1 (distinct key 5.0 to catch aliasing row 0).
    q = torch.ones((2, 2, 256), dtype=torch.bfloat16, device=device)
    k = torch.ones((2, 1, 256), dtype=torch.bfloat16, device=device)
    v = torch.ones((2, 1, 256), dtype=torch.bfloat16, device=device)
    index_q = torch.ones((2, 4, 128), dtype=torch.bfloat16, device=device)
    index_k = torch.stack(
        [
            torch.full((128,), 3.0, dtype=torch.bfloat16),
            torch.full((128,), 5.0, dtype=torch.bfloat16),
        ]
    ).to(device)
    index_norm_weight = torch.ones((128,), dtype=torch.bfloat16, device=device)
    block_tables = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    distribution = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)
    raw_ring_indices = torch.tensor([1, -1], dtype=torch.int32, device=device)

    tokamax_qsa_attention(
        op,
        q=q,
        k=k,
        v=v,
        index_q=index_q,
        index_k=index_k,
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        block_tables=block_tables,
        distribution=distribution,
        index_norm_weight=index_norm_weight,
        index_block_tables=None,
        raw_ring_indices=raw_ring_indices,
        statics=_STATICS,
        k_scale=None,
        v_scale=None,
    )
    updated_ring = raw_ring.cpu()
    expected_ring = raw_ring_cpu.clone()
    expected_ring[1, 0] = torch.full((128,), 3.0, dtype=torch.bfloat16)
    assert torch.equal(updated_ring, expected_ring)
