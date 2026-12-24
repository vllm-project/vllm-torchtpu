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
"""Unit tests for stable candidate extraction, sentinel output, and top-k cutoff."""

from __future__ import annotations

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import distributed_sampling, top_k_top_p


class TestExtractCandidatesAndTopkCutoff:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("vs", [64, 50, 20])
    def test_extract_candidates_stable_with_ties_signed_zeros_and_unaligned_shards(
        self, dtype, vs
    ):
        torch.manual_seed(0)
        kc, block = 4, 8
        logits = torch.randn((5, vs), dtype=dtype)
        logits[0, [1, 3, 7, 11, 15]] = torch.tensor(10.0, dtype=dtype)
        logits[1, :] = torch.tensor(-0.0, dtype=dtype)
        logits[1, 12] = torch.tensor(0.0, dtype=dtype)
        if vs >= 24:
            # Earlier block (0) has lower max (5.0) than later block (2, max 9.0),
            # exercising the ascending block re-sort for cross-block ties.
            logits[2] = torch.tensor(-10.0, dtype=dtype)
            logits[2, [3, 20]] = torch.tensor(5.0, dtype=dtype)
            logits[2, 21] = torch.tensor(9.0, dtype=dtype)
        # Positive and negative NaNs must both sort first and tie-break by ID.
        logits[3, 4] = torch.tensor(float("nan"), dtype=dtype)
        logits[3, 14] = -torch.tensor(float("nan"), dtype=dtype)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            100,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=True,
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals.isnan(), sorted_vals[:, :kc].isnan())
        valid = ~sorted_vals[:, :kc].isnan()
        assert torch.equal(vals[valid], sorted_vals[:, :kc][valid])
        assert torch.equal(ids, sorted_idx[:, :kc].to(torch.int32) + 100)
        assert torch.equal(sent.isnan(), sorted_vals[:, kc : kc + 1].isnan())
        s_valid = ~sorted_vals[:, kc : kc + 1].isnan()
        assert torch.equal(sent[s_valid], sorted_vals[:, kc : kc + 1][s_valid])

    def test_extract_candidates_stable_bf16_sort_fallback_over_256_blocks(self):
        """bf16 with num_blocks > 256 takes the stable torch.sort fallback."""
        torch.manual_seed(4)
        kc, block, vs = 4, 2, 600  # 300 blocks > 256
        logits = torch.randn((4, vs), dtype=torch.bfloat16)
        logits[0, [5, 100, 250, 400, 599]] = torch.tensor(12.0, dtype=torch.bfloat16)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            200,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=True,
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(ids, sorted_idx[:, :kc].to(torch.int32) + 200)
        assert torch.equal(sent, sorted_vals[:, kc : kc + 1])

    @pytest.mark.parametrize("vs", [20, 64])
    def test_extract_candidates_unstable_return_sentinel_is_sorted(self, vs):
        """return_sentinel=True with stable=False returns exact top-k and sentinel."""
        torch.manual_seed(6)
        kc, block = 4, 8
        logits = torch.randn((4, vs), dtype=torch.float32)
        vals, _ids, sent = distributed_sampling._extract_candidates(
            logits,
            0,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=False,
        )
        sorted_vals = torch.sort(logits, dim=-1, descending=True).values
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(sent, sorted_vals[:, kc : kc + 1])

    def test_extract_candidates_small_shard_sentinel_is_neg_inf(self):
        logits = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.bfloat16)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            10,
            num_candidates=4,
            block_size=8,
            return_sentinel=True,
            stable=True,
        )
        assert torch.equal(vals, torch.tensor([[3.0, 2.0, 1.0]], dtype=torch.bfloat16))
        assert torch.equal(ids, torch.tensor([[11, 12, 10]], dtype=torch.int32))
        assert torch.equal(sent, torch.tensor([[float("-inf")]], dtype=torch.bfloat16))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_topk_mask_cutoff_bitwise_matches_topk_mask(self, dtype):
        torch.manual_seed(2)
        logits = torch.randn((10, 16), dtype=dtype)
        logits[1, [2, 5, 9]] = logits[1, 2].item()
        logits[2, :] = float("-inf")
        logits[3, 0] = float("inf")
        logits[4, 3] = float("nan")
        logits[8, 0] = float("inf")
        logits[9, 0] = float("inf")
        k = torch.tensor(
            [[1], [3], [2], [1], [4], [0], [20], [-2], [0], [-1]], dtype=torch.int32
        )
        ref = top_k_top_p.topk_mask(logits, k)
        got = top_k_top_p.topk_mask_cutoff(logits, k)
        assert torch.equal(got.isnan(), ref.isnan())
        mask = ~ref.isnan()
        assert torch.equal(got[mask], ref[mask])

    def test_apply_top_k_top_p_cutoff_matches_apply_top_k_top_p(self):
        torch.manual_seed(3)
        logits = torch.randn((6, 16), dtype=torch.float32)
        top_k = torch.tensor([[0], [4], [8], [1], [16], [5]], dtype=torch.int32)
        top_p = torch.tensor(
            [[1.0], [0.9], [0.5], [0.8], [1.0], [0.95]], dtype=torch.float32
        )
        ref = top_k_top_p.apply_top_k_top_p(logits, top_k, top_p)
        got = top_k_top_p.apply_top_k_top_p_cutoff(logits, top_k, top_p)
        assert torch.equal(got, ref)

    @pytest.mark.tpu_test
    def test_tpu_compiled_extract_candidates_and_cutoff_match_cpu(self):
        """Compiled TPU _extract_candidates matches CPU ids/vals/sent including -0.0."""
        import torch_tpu  # noqa: F401

        from vllm_torchtpu.utils import synchronize_tensors

        tpu = torch.device("tpu")
        torch.manual_seed(11)
        kc, block = 4, 8
        logits = torch.randn((4, 64), dtype=torch.bfloat16)
        # Row 0 exercises -0.0 / +0.0 canonicalization: ids[0] must be [0, 1, 2, 3]
        # (not [12, 0, 1, 2] if XLA folds float canonicalization).
        logits[0, :] = torch.tensor(-0.0, dtype=torch.bfloat16)
        logits[0, 12] = torch.tensor(0.0, dtype=torch.bfloat16)
        logits[1, [2, 10, 18, 26, 34]] = torch.tensor(9.0, dtype=torch.bfloat16)

        def run_extract(x: torch.Tensor):
            return distributed_sampling._extract_candidates(
                x,
                0,
                num_candidates=kc,
                block_size=block,
                return_sentinel=True,
                stable=True,
            )

        with torch.compiler.set_stance("force_eager"):
            cpu_vals, cpu_ids, cpu_sent = run_extract(logits)

        compiled_extract = torch.compile(
            run_extract, backend="tpu", fullgraph=True, dynamic=False
        )
        tpu_vals, tpu_ids, tpu_sent = compiled_extract(logits.to(tpu))
        synchronize_tensors([tpu_vals, tpu_ids, tpu_sent])
        assert torch.equal(tpu_vals.cpu(), cpu_vals)
        assert torch.equal(tpu_ids.cpu(), cpu_ids)
        assert torch.equal(tpu_sent.cpu(), cpu_sent)
        assert tpu_ids.cpu()[0].tolist() == [0, 1, 2, 3]

        cand_logits = torch.randn((5, 16), dtype=torch.float32)
        cand_logits[4, :] = float("-inf")
        cand_logits[4, 3] = 2.0
        top_k = torch.tensor([[0], [4], [1], [8], [4]], dtype=torch.int32)
        top_p = torch.tensor([[0.9], [0.85], [1.0], [0.5], [1.0]], dtype=torch.float32)
        with torch.compiler.set_stance("force_eager"):
            cpu_masked = top_k_top_p.apply_top_k_top_p_cutoff(cand_logits, top_k, top_p)
        compiled_cutoff = torch.compile(
            top_k_top_p.apply_top_k_top_p_cutoff,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        tpu_masked = compiled_cutoff(cand_logits.to(tpu), top_k.to(tpu), top_p.to(tpu))
        synchronize_tensors([tpu_masked])
        assert torch.equal(tpu_masked.cpu(), cpu_masked)
