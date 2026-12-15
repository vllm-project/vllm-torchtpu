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
"""The stochastic and penalized samplers take the runner's candidate-block
top-k path (`TPU_SAMPLER_TOPK_CANDIDATES`) only on batches where it samples as
the full vocabulary does, and the exporter composes both paths into one module."""

from unittest import mock

import pytest
import torch

from vllm_torchtpu.experimental.export import random_sample, sampling

BLOCKS = 64
VOCAB = 128 * 96


def _batch(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, VOCAB, generator=g) * 3
    temperature = torch.rand(rows, generator=g) + 0.3
    top_k = torch.randint(1, BLOCKS // 2 + 1, (rows,), generator=g, dtype=torch.int32)
    top_p = torch.where(torch.rand(rows, generator=g) < 0.5, 0.9, 1.0)
    uniform = torch.rand(rows, generator=g)
    # A greedy row, a padding row (greedy, no top-k / top-p) and a sampled row
    # without filters, as the runtime fills them.
    temperature[0] = 0.0
    temperature[1], top_k[1], top_p[1] = 0.0, 0, 1.0
    top_k[2], top_p[2] = 0, 1.0
    # Grammar-masked rows: a few allowed tokens, and fewer than top_k of them.
    logits[3, torch.randperm(VOCAB, generator=g)[: VOCAB - 500]] = float("-inf")
    logits[4, torch.randperm(VOCAB, generator=g)[: VOCAB - 3]] = float("-inf")
    top_k[4] = BLOCKS // 2
    # Ties at the k-th logit.
    logits[5, :40] = 50.0
    top_k[5] = 10
    return logits, temperature, top_k, top_p, torch.zeros(rows), uniform


@pytest.mark.parametrize("seed", range(8))
def test_candidate_path_samples_as_the_full_vocabulary(seed) -> None:
    logits, temperature, top_k, top_p, min_p, uniform = _batch(16, seed)
    assert int(sampling.use_topk_candidates(temperature, top_k, top_p, BLOCKS)) == 1
    for dtype in (torch.float32, torch.bfloat16):
        args = (logits.to(dtype), temperature, top_k, top_p, min_p, uniform)
        with mock.patch.object(
            random_sample,
            "apply_top_k_top_p_candidates",
            wraps=random_sample.apply_top_k_top_p_candidates,
        ) as spy:
            full = sampling.stochastic_tokens(*args)
            spy.assert_not_called()
            cand = sampling.stochastic_tokens(*args, topk_candidates=BLOCKS)
            spy.assert_called_once()
        torch.testing.assert_close(cand, full)


def test_penalized_candidate_path_samples_as_the_full_vocabulary() -> None:
    logits, temperature, top_k, top_p, min_p, uniform = _batch(16, 0)
    rows = logits.shape[0]
    g = torch.Generator().manual_seed(1)
    history = torch.randint(0, VOCAB, (rows, 64), generator=g, dtype=torch.int32)
    history[:, 48:] = -1
    penalties = (
        torch.full((rows,), 1.3),
        torch.full((rows,), 0.5),
        torch.full((rows,), 0.2),
        history,
        torch.full((rows,), 16, dtype=torch.int32),
    )
    args = (logits, temperature, top_k, top_p, min_p, uniform, *penalties)
    torch.testing.assert_close(
        sampling.penalized_tokens(*args, topk_candidates=BLOCKS),
        sampling.penalized_tokens(*args),
    )


@pytest.mark.parametrize(
    "temperature,top_k,top_p,expected",
    [
        (0.7, 1, 1.0, 1),
        (0.7, BLOCKS // 2, 0.9, 1),
        (0.7, BLOCKS // 2 + 1, 1.0, 0),
        (0.7, 0, 0.9, 0),  # top-p without top-k
        (0.7, 0, 1.0, 1),  # no filter
        (0.0, 0, 0.9, 1),  # greedy
        (0.7, VOCAB, 1.0, 0),
    ],
)
def test_use_topk_candidates(temperature, top_k, top_p, expected) -> None:
    rows = 4
    t = torch.full((rows,), 0.5)
    k = torch.full((rows,), 5, dtype=torch.int32)
    p = torch.full((rows,), 0.9)
    t[2], k[2], p[2] = temperature, top_k, top_p
    assert int(sampling.use_topk_candidates(t, k, p, BLOCKS)) == expected


def _export(tmp_path, vocab: int, topk_candidates: int):
    lowered = []

    def lower(fn, specs, *, module_name=None, donate_argnums=()):
        lowered.append((module_name, fn))
        return f"{module_name}#{len(lowered)}"

    with (
        mock.patch.object(
            sampling.tpu_lowering, "lower_torch_callable_to_mlir", side_effect=lower
        ),
        mock.patch.object(
            sampling.case_compose,
            "compose_by_selector",
            side_effect=lambda variants, selector: f"case({variants},{selector})",
        ) as compose,
    ):
        sampling.export_samplers(
            str(tmp_path),
            0,
            (8, vocab),
            torch.float32,
            "f32",
            32,
            topk_candidates=topk_candidates,
        )
    return lowered, compose


def test_exporter_composes_both_paths_for_filtered_samplers(tmp_path) -> None:
    lowered, compose = _export(tmp_path, VOCAB, BLOCKS)
    composed = {c.args[0][0].split("#")[0] for c in compose.call_args_list}
    assert composed == {"sample_tokens_stochastic_req8", "sample_tokens_penalized_req8"}
    text = (tmp_path / "sample_tokens_stochastic_req8.mlir").read_text()
    assert text.startswith("case(")
    # The selector lowered for the stochastic sampler reads its inputs.
    stochastic = [fn for name, fn in lowered if name.startswith("sample_tokens_sto")]
    selector = stochastic[2]
    rows = 8
    k = torch.full((rows,), 5, dtype=torch.int32)
    t, p = torch.full((rows,), 0.5), torch.full((rows,), 0.9)
    logits, zeros = torch.zeros(rows, VOCAB), torch.zeros(rows)
    assert int(selector(logits, t, k, p, zeros, zeros)) == 1
    k[0] = 0
    assert int(selector(logits, t, k, p, zeros, zeros)) == 0


@pytest.mark.parametrize("vocab,blocks", [(VOCAB, 0), (VOCAB + 1, BLOCKS)])
def test_exporter_keeps_one_path_without_candidate_blocks(
    tmp_path, vocab, blocks
) -> None:
    lowered, compose = _export(tmp_path, vocab, blocks)
    compose.assert_not_called()
    assert len(lowered) == 4
