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
"""One GLM Loop MTP5 verification batch, without weights or a model forward.

Exercise TPU greedy verification, async commit and position correction. Check
the resulting MLA write addresses and SWA visibility with JAX on CPU. This
does not exercise scheduler dispatch, DCP collectives or physical KV writes.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch_tpu  # noqa: F401
from vllm import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    build_causal_window_indices,
    get_page_and_slot,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.runner.speculative_decoding_manager import SpeculativeDecodingManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncPreResults,
    AsyncTPUCopyState,
    compiled_subtract_num_rejected_tokens,
)
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
    CachedRequestState,
    InputBatch,
)

_K = 5
_WIDTH = _K + 1
_PAGE = 1024


@pytest.mark.tpu_test
def test_mtp5_rejection_commit_and_next_window() -> None:
    # Every possible first rejection, including none. Later matching draft
    # tokens must still be discarded after the first mismatch.
    accepted = np.array([5, 0, 2, 1, 4, 3, 0, 5], dtype=np.int32)
    n = len(accepted)
    rows = _WIDTH * n
    device = torch.device("tpu")
    runner = object.__new__(TPUModelRunner)
    runner.device = device
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=_K)
    runner.rejection_sampler = RejectionSampler()
    runner.arange_np = np.arange(rows, dtype=np.int32)
    runner.num_tokens_paddings = [16, 32, rows, 1024]
    runner.input_batch = InputBatch(
        max_num_reqs=n,
        max_model_len=2 * _PAGE,
        max_num_batched_tokens=rows,
        device=torch.device("cpu"),
        vocab_size=128,
        block_sizes=[_PAGE],
        max_num_blocks_per_req=[2],
        num_spec_tokens=_K,
    )

    # Each request already has one sampled, uncomputed continuation. The next
    # window straddles a page boundary for some requests after rollback.
    prefix = _PAGE - 8 + np.arange(n, dtype=np.int32)
    table = np.arange(1, 2 * n + 1, dtype=np.int32).reshape(n, 2)
    records = []
    for i, length in enumerate(prefix.tolist()):
        req = CachedRequestState(
            req_id=f"r{i}",
            prompt_token_ids=[1] * length,
            mm_features=[],
            sampling_params=SamplingParams(temperature=0, max_tokens=32),
            generator=None,
            block_ids=(table[i].tolist(),),
            num_computed_tokens=length,
            output_token_ids=[7],
        )
        runner.input_batch.add_request(req)
        records.append((i, req, length + _WIDTH, req.req_id))
    runner.input_batch.refresh_metadata()

    targets = torch.arange(16, 16 + rows).reshape(n, _WIDTH)
    inputs = torch.full((n, _WIDTH), 7, dtype=torch.int32)
    inputs[:, 1:] = targets[:, :-1]
    for i, count in enumerate(accepted.tolist()):
        if count < _K:
            inputs[i, count + 1] = 99
    runner.input_ids_cpu = inputs.flatten()
    starts = np.arange(n + 1, dtype=np.int32) * _WIDTH
    md = SpeculativeDecodingManager(runner).get_spec_decode_metadata(
        np.full(n, _K, dtype=np.int32), starts[1:], n
    )
    logits = torch.nn.functional.one_hot(targets.flatten(), 128).float().to(device)
    sampled = runner._sample_spec_verify_chunk(
        logits, md, None, SchedulerOutput.make_empty(), 0, n, True, None
    )
    assert isinstance(sampled, torch.Tensor)
    proposals = torch.arange(64, 64 + n * _K, dtype=torch.int32).reshape(n, _K)
    chunks, indices, rejected, counts = runner._assemble_async_spec_substitution(
        proposals.to(device),
        [sampled],
        SimpleNamespace(num_reqs_list=[n], spec_decode_metadata_list=[md]),
    )
    assert rejected is not None
    mapping = runner._update_placeholder([], records, indices, counts)
    runner._pre_async_results = AsyncPreResults(
        req_ids=[req.req_id for _, req, _, _ in records],
        next_tokens_tpu=chunks[0],
        request_seq_lens=records,
        discard_sampled_tokens_req_indices=[],
        req_id_to_index_copy=mapping,
        copy_state=AsyncTPUCopyState.from_device_chunks([sampled], [n]),
        spec_decode_num_rejected_tokens=rejected,
        num_draft_per_req=counts,
    )

    # Reverse the next batch to distinguish request identity from row number.
    order = np.arange(n - 1, -1, -1, dtype=np.int32)
    source = np.array([mapping[f"r{i}"] for i in order], dtype=np.int32)
    optimistic = runner.input_batch.num_tokens_no_spec[order] - 1
    offsets = np.arange(_WIDTH, dtype=np.int32)
    seq, positions = compiled_subtract_num_rejected_tokens(
        torch.from_numpy(optimistic + _WIDTH).to(device),
        torch.from_numpy((optimistic[:, None] + offsets).flatten()).to(device),
        rejected,
        torch.from_numpy(source).to(device),
        torch.from_numpy(source.repeat(_WIDTH)).to(device),
    )
    runner._modify_prev_results()
    np.testing.assert_array_equal(rejected.cpu().numpy(), _K - accepted)
    continuation = chunks[0].cpu().reshape(n, _WIDTH)
    for i, req, _, _ in records:
        committed = targets[i, : int(accepted[i]) + 1].tolist()
        assert req.output_token_ids == [7, *committed]
        end = runner.input_batch.num_tokens_no_spec[i]
        assert end == prefix[i] + 1 + len(committed)
        assert runner.input_batch.token_ids_cpu[i, prefix[i] : end].tolist() == [
            7,
            *committed,
        ]
        assert continuation[i].tolist() == [committed[-1], *proposals[i].tolist()]

    expected_start = (prefix + accepted + 1)[order]
    expected_pos = (expected_start[:, None] + offsets).flatten()
    np.testing.assert_array_equal(positions.cpu().numpy(), expected_pos)
    seq_cpu = seq.cpu().numpy()
    np.testing.assert_array_equal(seq_cpu, expected_start + _WIDTH)
    with jax.default_device(jax.devices("cpu")[0]):
        lengths, cu = jnp.asarray(seq_cpu), jnp.asarray(starts)
        pages, slots = get_page_and_slot(
            rows, lengths, jnp.asarray(table[order]), cu, _PAGE
        )
        window = build_causal_window_indices(rows, lengths, cu, 128)
    np.testing.assert_array_equal(
        pages, table[order.repeat(_WIDTH), expected_pos // _PAGE]
    )
    np.testing.assert_array_equal(slots, expected_pos % _PAGE)
    np.testing.assert_array_equal(window, expected_pos[:, None] - np.arange(128))
