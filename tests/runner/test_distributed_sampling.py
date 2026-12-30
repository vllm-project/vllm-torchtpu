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
"""Tests for vocabulary-parallel distributed non-greedy sampling."""

import contextlib
import functools
import inspect
import logging
import math
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import (
    _host_copy_state,
    _sample_tokens_runner,
    run_sample_tokens,
)
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    _random_rejection_sample_with_segment,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)
from vllm_torchtpu.runner import (
    distributed_sampling,
    distributed_spec_verify,
    token_id_logprobs,
    tpu_runner,
    trace_replay,
)
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

Mode = distributed_sampling_ops.DistributedSamplingMode
Config = distributed_sampling.VocabParallelSamplingConfig
_MIN_SHARD_ROWS = 128


class _HeadShard(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        start: int,
        tp_size: int,
        num_pad: int,
        *,
        num_added: int = 0,
        transposed: bool = False,
        bias: torch.Tensor | None = None,
        vocab: int | None = None,
    ) -> None:
        super().__init__()
        shard_vocab = weight.shape[0]
        self.num_embeddings_per_partition = shard_vocab
        self.tp_size = tp_size
        # The global vocabulary, every rank's rows unless given.
        self.num_embeddings = self.org_vocab_size = (
            shard_vocab * tp_size if vocab is None else vocab
        )
        self.weight = weight.T.contiguous() if transposed else weight
        self.bias = bias
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            num_org_vocab_padding=num_pad,
            num_added_elements=num_added,
        )
        # Mirrors the buffers registered by the TPU VocabParallelEmbedding patch.
        self.register_buffer(
            "org_vocab_start_index", torch.tensor(start), persistent=False
        )
        self.register_buffer(
            "num_org_vocab_padding", torch.tensor(num_pad), persistent=False
        )

        def _apply(
            layer: _HeadShard, x: torch.Tensor, bias: torch.Tensor | None = None
        ) -> torch.Tensor:
            proj = x @ layer.weight if transposed else x @ layer.weight.T
            return proj + bias if bias is not None else proj

        self.quant_method = SimpleNamespace(apply=_apply)


class _Owner(torch.nn.Module):
    def __init__(
        self,
        head: torch.nn.Module,
        vocab_size: int,
        *,
        scale: float = 1.0,
        soft_cap: float | None = None,
        logits_as_input: bool = False,
        processor_cls: type[LogitsProcessor] = LogitsProcessor,
    ) -> None:
        super().__init__()
        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = processor_cls(
                vocab_size,
                scale=scale,
                logits_as_input=logits_as_input,
                soft_cap=soft_cap,
            )


def _shards(
    weight: torch.Tensor,
    tp_size: int,
    *,
    min_shard_rows: int | None = None,
    transposed: bool = False,
    bias: torch.Tensor | None = None,
) -> list[_HeadShard]:
    vocab, hidden = weight.shape
    floor_rows = _MIN_SHARD_ROWS if min_shard_rows is None else min_shard_rows
    per_rank = max(math.ceil(vocab / tp_size), floor_rows)
    pad_rows = torch.full((per_rank * tp_size - vocab, hidden), 1e4, dtype=weight.dtype)
    padded = torch.cat([weight, pad_rows])
    padded_bias = None
    if bias is not None:
        padded_bias = torch.cat(
            [bias, torch.zeros(per_rank * tp_size - vocab, dtype=bias.dtype)]
        )
    shards = []
    for rank in range(tp_size):
        start = rank * per_rank
        num_pad = max(0, start + per_rank - vocab) if start < vocab else per_rank
        shard_bias = (
            None if padded_bias is None else padded_bias[start : start + per_rank]
        )
        shards.append(
            _HeadShard(
                padded[start : start + per_rank],
                start,
                tp_size,
                num_pad,
                transposed=transposed,
                bias=shard_bias,
                vocab=vocab,
            )
        )
    return shards


def _run_across_ranks(fn_per_rank, tp_size: int, monkeypatch):
    """Executes ``fn_per_rank(rank)`` in lockstep across ``tp_size`` TP ranks."""
    tls = threading.local()
    barrier = threading.Barrier(tp_size)
    slots: list[torch.Tensor | None] = [None] * tp_size
    outputs: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def lockstep_gather(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        slots[tls.rank] = tensor
        barrier.wait()
        gathered = torch.cat([t for t in slots if t is not None], dim=dim)
        barrier.wait()
        return gathered

    def lockstep_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        slots[tls.rank] = tensor
        barrier.wait()
        reduced = torch.stack([t for t in slots if t is not None], dim=0).sum(dim=0)
        barrier.wait()
        return reduced

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", lockstep_gather
    )
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_reduce",
        lockstep_all_reduce,
    )

    def worker(rank: int) -> None:
        tls.rank = rank
        try:
            outputs[rank] = fn_per_rank(rank)
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return [out for out in outputs if out is not None]


def _make_batch(
    *params: SamplingParams,
    max_num_logprobs=None,
    logprob_token_ids=None,
    vocab_size=100000,
):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    top_k_vals = [p.top_k if p.top_k > 0 else vocab_size for p in params]
    input_batch = SimpleNamespace(
        num_reqs=len(params),
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        logprob_token_ids={} if logprob_token_ids is None else logprob_token_ids,
        req_ids=[*requests, None],
        req_id_to_index={r: i for i, r in enumerate(requests)},
        temperature_cpu_tensor=torch.tensor(
            [p.temperature for p in params], dtype=torch.float32
        ),
        top_k_cpu_tensor=torch.tensor(top_k_vals, dtype=torch.int32),
        top_p_cpu_tensor=torch.tensor([p.top_p for p in params], dtype=torch.float32),
        no_top_k=all(p.top_k <= 0 for p in params),
        no_top_p=all(p.top_p >= 1.0 for p in params),
    )
    return input_batch, requests


@contextlib.contextmanager
def _capture_vllm_logs(level: int):
    for fn_name in ("_print_info_once", "_print_warning_once"):
        fn = getattr(vllm_logger, fn_name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    vllm_log = logging.getLogger("vllm")
    old_level = vllm_log.level
    old_disable = logging.root.manager.disable
    vllm_log.addHandler(handler)
    vllm_log.setLevel(level)
    logging.disable(logging.NOTSET)
    try:
        yield records
    finally:
        vllm_log.removeHandler(handler)
        vllm_log.setLevel(old_level)
        logging.disable(old_disable)


def test_topk_topp_greedy_row_caps_before_argmax_on_bf16_ties(monkeypatch):
    """Greedy rows in TOPK_TOPP tie-break on softcapped bf16 logits, not raw."""
    vocab, hidden, tp_size = 256, 4, 2
    weight = torch.zeros((vocab, hidden), dtype=torch.bfloat16)
    # In bf16 with soft_cap=30.0, 60.0 and 60.5 both round to 29.0:
    # full-logits argmax picks the lower ID (3), whereas raw argmax would pick
    # 9 intra-shard or 135 cross-shard.
    weight[3, 0] = 60.0
    weight[9, 0] = 60.5
    weight[135, 0] = 60.5
    shards = _shards(weight, tp_size, min_shard_rows=128)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, soft_cap=30.0), dp_lockstep=False
        )
        for r in range(tp_size)
    ]
    assert all(o is not None for o in owners)

    hidden_t = torch.zeros((2, hidden), dtype=torch.bfloat16)
    hidden_t[:, 0] = 1.0
    full_capped = torch.tanh((hidden_t @ weight.T) / 30.0) * 30.0
    assert full_capped[0, 3] == full_capped[0, 9] == full_capped[0, 135]
    ref_greedy = torch.argmax(full_capped[:1], dim=-1, keepdim=True)
    assert int(ref_greedy.item()) == 3

    temps = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    top_k = torch.tensor([[0], [16]], dtype=torch.int32)
    top_p = torch.ones((2, 1), dtype=torch.float32)
    u = torch.full(
        (2, distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, 128)),
        0.5,
        dtype=torch.float32,
    )
    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_topk_topp(
            owners[r], hidden_t, temps, top_k, top_p, u
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs[0][:1], ref_greedy)


def test_softcap_preserves_masked_vocab_padding(monkeypatch):
    """soft_cap must never turn -inf vocab-padding slots into finite -soft_cap."""
    gen = torch.Generator().manual_seed(99)
    vocab, hidden, tp_size = 128, 8, 2
    weight = torch.full((vocab, hidden), -50.0, dtype=torch.float32)
    shards = _shards(weight, tp_size, min_shard_rows=128)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, soft_cap=30.0), dp_lockstep=False
        )
        for r in range(tp_size)
    ]

    hidden_states = torch.ones((64, hidden), dtype=torch.float32)
    temps = torch.full((64, 1), 50.0, dtype=torch.float32)
    top_k = torch.full((64, 1), 64, dtype=torch.int32)
    top_p = torch.ones((64, 1), dtype=torch.float32)

    u_tktp = torch.rand(
        (64, distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, 128)),
        generator=gen,
        dtype=torch.float32,
    )
    outs_tktp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_topk_topp(
            owners[r], hidden_states, temps, top_k, top_p, u_tktp
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs_tktp[0], outs_tktp[1])
    assert int(outs_tktp[0].max().item()) < vocab

    u_temp = torch.rand(
        (64, distributed_sampling_ops.rng_width(Mode.PURE_TEMP, tp_size, 128)),
        generator=gen,
        dtype=torch.float32,
    )
    outs_temp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_pure_temp(
            owners[r], hidden_states, temps, u_temp
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs_temp[0], outs_temp[1])
    assert int(outs_temp[0].max().item()) < vocab


def test_quantized_transposed_head_weight_and_bias(monkeypatch):
    """Transposed [hidden, shard_vocab] quantized weights and head bias work."""
    gen = torch.Generator().manual_seed(21)
    vocab, hidden, tp_size = 300, 16, 2
    weight = torch.randn(vocab, hidden, generator=gen, dtype=torch.float32)
    bias = torch.randn(vocab, generator=gen, dtype=torch.float32)

    ref_shards = _shards(weight, tp_size, transposed=False, bias=bias)
    quant_shards = _shards(weight, tp_size, transposed=True, bias=bias)
    assert quant_shards[0].weight.shape == (hidden, 150)

    ref_owners = [
        distributed_sampling.resolve_head_owner(_Owner(ref_shards[r], vocab), False)
        for r in range(tp_size)
    ]
    quant_owners = [
        distributed_sampling.resolve_head_owner(_Owner(quant_shards[r], vocab), False)
        for r in range(tp_size)
    ]
    assert quant_owners[0] is not None
    assert distributed_sampling.head_tp_and_shard_vocab(quant_owners[0]) == (2, 150)

    h = torch.randn(8, hidden, generator=gen, dtype=torch.float32)
    temps = torch.tensor([[0.0], [1.0], [0.8], [1.2]] * 2, dtype=torch.float32)
    top_k = torch.full((8, 1), 32, dtype=torch.int32)
    top_p = torch.full((8, 1), 0.9, dtype=torch.float32)

    u_tktp = torch.rand(
        (8, distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, 150)),
        generator=gen,
        dtype=torch.float32,
    )
    ref_tktp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_topk_topp(
            ref_owners[r], h, temps, top_k, top_p, u_tktp
        ),
        tp_size,
        monkeypatch,
    )
    quant_tktp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_topk_topp(
            quant_owners[r], h, temps, top_k, top_p, u_tktp
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(ref_tktp[0], quant_tktp[0])

    u_temp = torch.rand(
        (8, distributed_sampling_ops.rng_width(Mode.PURE_TEMP, tp_size, 150)),
        generator=gen,
        dtype=torch.float32,
    )
    ref_temp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_pure_temp(
            ref_owners[r], h, temps, u_temp
        ),
        tp_size,
        monkeypatch,
    )
    quant_temp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_pure_temp(
            quant_owners[r], h, temps, u_temp
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(ref_temp[0], quant_temp[0])


def test_two_stage_extraction_exact_when_all_top_k_cluster_in_one_lane():
    """Two-stage block-max + topk preserves all top-100 tokens even when every
    top token shares a single mod-256 lane or lies contiguously on one shard."""
    shard_vocab = 4205  # > 128 * 32 = 4096 and not divisible by 32 (exercises padding)
    vocab_start = torch.tensor(1000, dtype=torch.int32)
    logits = torch.full((2, shard_vocab), -10.0, dtype=torch.float32)

    # Row 0: 16 top tokens all in the same mod-256 lane (7, 263, 519, ...).
    same_lane_ids = [7 + 256 * i for i in range(16)]
    for rank, idx in enumerate(same_lane_ids):
        logits[0, idx] = 20.0 - 0.1 * rank

    # Row 1: 100 top tokens packed contiguously at [0, 100) on one shard.
    contig_ids = list(range(100))
    for rank, idx in enumerate(contig_ids):
        logits[1, idx] = 20.0 - 0.05 * rank

    vals, ids = distributed_sampling_ops._extract_candidates(logits, vocab_start)
    assert vals.shape == (2, distributed_sampling_ops.CANDIDATES_PER_SHARD)
    assert {i + 1000 for i in same_lane_ids}.issubset(set(ids[0].tolist()))
    assert {i + 1000 for i in contig_ids}.issubset(set(ids[1].tolist()))


def _assert_exact_candidates_with_masked_logits(extract, dtype, device):
    """``extract`` returns each row's top candidates and their token ids when
    the shard holds ``-inf`` logits and needs block padding."""
    num_candidates = distributed_sampling_ops.CANDIDATES_PER_SHARD
    # Qwen3's shard at TP=8: two-stage path, not a multiple of the block size.
    shard_vocab, start = 18992, 1000
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(4, shard_vocab, generator=gen)
    logits[:, -100:] = float("-inf")
    logits[:, 5000] = float("-inf")
    # Fewer finite tokens than candidates.
    logits[3] = float("-inf")
    logits[3, 100:160] = torch.randn(60, generator=gen)
    logits = logits.to(dtype)

    vals, ids = extract(
        logits.to(device), torch.tensor(start, dtype=torch.int32).to(device)
    )
    vals, ids = vals.cpu().float(), ids.cpu().long() - start

    expected = torch.topk(logits.float(), num_candidates, dim=-1).values
    assert torch.equal(vals.sort(dim=-1).values, expected.sort(dim=-1).values)
    finite = torch.isfinite(vals)
    assert int(finite[3].sum()) == 60
    at_ids = logits.float().gather(1, ids.clamp(0, shard_vocab - 1))
    assert torch.equal(at_ids[finite], vals[finite])
    for row in range(vals.shape[0]):
        row_ids = ids[row, finite[row]]
        assert row_ids.unique().numel() == row_ids.numel()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_two_stage_extraction_preserves_nan_logits(dtype):
    shard_vocab, start = 18992, 1000
    logits = torch.randn(2, shard_vocab, generator=torch.Generator().manual_seed(1))
    logits[0, 123] = float("nan")
    logits = logits.to(dtype)
    vals, _ = distributed_sampling_ops._extract_candidates(
        logits, torch.tensor(start, dtype=torch.int32)
    )
    assert torch.isnan(vals[0]).any()
    assert not torch.isnan(vals[1]).any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_two_stage_extraction_exact_with_masked_logits(dtype):
    _assert_exact_candidates_with_masked_logits(
        distributed_sampling_ops._extract_candidates, dtype, "cpu"
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_two_stage_extraction_exact_with_masked_logits_compiled(dtype):
    compiled = torch.compile(
        distributed_sampling_ops._extract_candidates, backend="tpu", fullgraph=True
    )
    _assert_exact_candidates_with_masked_logits(compiled, dtype, "tpu")


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("soft_cap", [None, 30.0])
def test_distributed_sampling_modes_lockstep_padding_and_ties(
    monkeypatch, tp_size, soft_cap
):
    gen = torch.Generator().manual_seed(42 + tp_size)
    # Non-multiple shard width (> 4096 for TP=2 to exercise two-stage + padding).
    vocab, hidden = (8501 if tp_size == 2 else 9205), 16
    weight = (torch.randn(vocab, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    # Row 0 is greedy with an exact tie across shards: lowest token ID 5 wins.
    weight[:, 0] = 0.0
    weight[5, 0] = 4.0
    weight[vocab - 7, 0] = 4.0
    shards = _shards(weight, tp_size, min_shard_rows=4205 if tp_size == 2 else 1280)

    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, scale=0.8, soft_cap=soft_cap),
            dp_lockstep=False,
        )
        for r in range(tp_size)
    ]

    hidden_states = torch.randn(4, hidden, generator=gen).to(torch.bfloat16)
    hidden_states[0] = 0.0
    hidden_states[0, 0] = 1.0

    temps = torch.tensor([[0.0], [1.0], [0.7], [1.2]], dtype=torch.float32)
    top_k = torch.tensor([[0], [64], [16], [1]], dtype=torch.int32)
    top_p = torch.tensor([[1.0], [0.95], [0.85], [1.0]], dtype=torch.float32)
    assert owners[0] is not None
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])

    u_tktp = torch.rand(
        (4, distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, shard_vocab)),
        generator=gen,
        dtype=torch.float32,
    )
    outs_tktp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_topk_topp(
            owners[r], hidden_states, temps, top_k, top_p, u_tktp
        ),
        tp_size,
        monkeypatch,
    )
    expected_greedy = torch.tensor(5, dtype=torch.int64)
    for out in outs_tktp:
        assert torch.equal(out, outs_tktp[0])
        assert torch.equal(out[0, 0], expected_greedy)
        assert bool((out < vocab).all())

    u_temp = torch.rand(
        (4, distributed_sampling_ops.rng_width(Mode.PURE_TEMP, tp_size, shard_vocab)),
        generator=gen,
        dtype=torch.float32,
    )
    outs_temp = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_pure_temp(
            owners[r], hidden_states, temps, u_temp
        ),
        tp_size,
        monkeypatch,
    )
    for out in outs_temp:
        assert torch.equal(out, outs_temp[0])
        assert torch.equal(out[0, 0], expected_greedy)
        assert bool((out < vocab).all())

    u_search = torch.rand(
        (
            4,
            distributed_sampling_ops.rng_width(
                Mode.SEARCH_TOPK_TOPP, tp_size, shard_vocab
            ),
        ),
        generator=gen,
        dtype=torch.float32,
    )
    outs_search = _run_across_ranks(
        lambda r: distributed_sampling_ops.sample_by_cutoff_search(
            owners[r], hidden_states, temps, top_k, top_p, u_search
        ),
        tp_size,
        monkeypatch,
    )
    for out in outs_search:
        assert torch.equal(out, outs_search[0])
        assert torch.equal(out[0, 0], expected_greedy)
        assert bool((out < vocab).all())


@pytest.mark.parametrize(
    "tp_size, mode, top_k_val, top_p_val, max_kl, max_tvd",
    [
        (2, Mode.TOPK_TOPP, 32, 0.90, 0.005, 0.020),
        (4, Mode.TOPK_TOPP, 100, 0.90, 0.010, 0.030),
        (2, Mode.PURE_TEMP, -1, 1.0, 0.060, 0.075),
        # Rows of a chunk that mixes small top_k with pure temperature.
        (2, Mode.SEARCH_TOPK_TOPP, 32, 0.90, 0.005, 0.020),
        (2, Mode.SEARCH_TOPK_TOPP, -1, 1.0, 0.060, 0.075),
    ],
)
def test_statistical_kl_and_support_parity(
    monkeypatch, tp_size, mode, top_k_val, top_p_val, max_kl, max_tvd
):
    gen = torch.Generator().manual_seed(123 + tp_size)
    # Use shard_vocab > 4096 with top_k to exercise the two-stage block-max
    # + topk path; keep pure temperature at 4096 so finite-sample KL bias
    # (V / 2N) stays small with 16k draws.
    vocab = 4096 if top_k_val <= 0 else (9000 if tp_size == 2 else 17000)
    hidden = 16
    weight = torch.randn(vocab, hidden, generator=gen, dtype=torch.float32) * 1.4
    h = torch.randn(1, hidden, generator=gen, dtype=torch.float32)
    raw_logits = (30.0 * torch.tanh((h @ weight.T) / 30.0)) * 0.85
    raw_probs = raw_logits.softmax(dim=-1).squeeze(0)
    if top_k_val > 0 or top_p_val < 1.0:
        ref_masked = apply_top_k_top_p(
            raw_logits.clone(),
            torch.tensor([[max(top_k_val, 0)]], dtype=torch.int32),
            torch.tensor([[top_p_val]], dtype=torch.float32),
        )
        target_probs = ref_masked.softmax(dim=-1).squeeze(0)
    else:
        target_probs = raw_probs

    shards = _shards(weight, tp_size)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, scale=0.85, soft_cap=30.0),
            dp_lockstep=False,
        )
        for r in range(tp_size)
    ]
    assert owners[0] is not None
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    n_draws = 16384
    batch = 256
    h_rep = h.expand(batch, hidden).contiguous()
    t_rep = torch.ones((batch, 1), dtype=torch.float32)
    k_rep = torch.full((batch, 1), max(top_k_val, 0), dtype=torch.int32)
    p_rep = torch.full((batch, 1), top_p_val, dtype=torch.float32)
    counts = torch.zeros(vocab, dtype=torch.float32)

    u_width = distributed_sampling_ops.rng_width(mode, tp_size, shard_vocab)
    for _ in range(n_draws // batch):
        u = torch.rand((batch, u_width), generator=gen, dtype=torch.float32)
        if mode is Mode.TOPK_TOPP:
            outs = _run_across_ranks(
                lambda r, u_step=u: distributed_sampling_ops.sample_topk_topp(
                    owners[r], h_rep, t_rep, k_rep, p_rep, u_step
                ),
                tp_size,
                monkeypatch,
            )
        elif mode is Mode.SEARCH_TOPK_TOPP:
            outs = _run_across_ranks(
                lambda r, u_step=u: distributed_sampling_ops.sample_by_cutoff_search(
                    owners[r], h_rep, t_rep, k_rep, p_rep, u_step
                ),
                tp_size,
                monkeypatch,
            )
        else:
            outs = _run_across_ranks(
                lambda r, u_step=u: distributed_sampling_ops.sample_pure_temp(
                    owners[r], h_rep, t_rep, u_step
                ),
                tp_size,
                monkeypatch,
            )
        for r in range(1, tp_size):
            assert torch.equal(outs[0], outs[r])
        counts.scatter_add_(0, outs[0].view(-1), torch.ones(batch, dtype=torch.float32))

    emp_probs = counts / n_draws
    support = target_probs > 0
    min_kept_prob = float(raw_probs[support].min().item())
    relaxed_support = support | (raw_probs >= min_kept_prob * (1.0 - 1e-5))
    assert counts[~relaxed_support].sum().tolist() == 0.0
    nz = (emp_probs > 0) & relaxed_support
    p_ref_nz = (
        target_probs[nz]
        if bool((target_probs[nz] > 0).all())
        else raw_probs[nz] / raw_probs[relaxed_support].sum()
    )
    kl = float((emp_probs[nz] * torch.log(emp_probs[nz] / p_ref_nz)).sum().tolist())
    tvd = float((0.5 * (emp_probs - target_probs).abs().sum()).tolist())
    max_err = float((emp_probs - target_probs).abs().max().tolist())
    assert kl < max_kl
    assert tvd < max_tvd
    assert max_err < 0.010


def test_config_enum_validation():
    assert distributed_sampling.get_vocab_parallel_sampling_config(None) is Config.OFF
    assert (
        distributed_sampling.get_vocab_parallel_sampling_config(
            SimpleNamespace(additional_config={})
        )
        is Config.OFF
    )
    for raw, expected in (
        ("off", Config.OFF),
        ("greedy", Config.GREEDY),
        ("all", Config.ALL),
    ):
        cfg = SimpleNamespace(additional_config={VOCAB_PARALLEL_SAMPLING_KEY: raw})
        assert distributed_sampling.get_vocab_parallel_sampling_config(cfg) is expected

    for bad in (True, 1, "distributed", None):
        cfg = SimpleNamespace(additional_config={VOCAB_PARALLEL_SAMPLING_KEY: bad})
        with pytest.raises(ValueError, match=VOCAB_PARALLEL_SAMPLING_KEY):
            distributed_sampling.get_vocab_parallel_sampling_config(cfg)


def test_resolve_head_owner_ignores_ineligible_configs_with_warning():
    shard = _shards(torch.zeros(16, 2), 2)[0]

    tpu_lp_owner = _Owner(
        _shards(torch.zeros(16, 2), 2)[0],
        16,
        processor_cls=dp_vocab_parallel.TpuLogitsProcessor,
    )
    assert (
        distributed_sampling.resolve_head_owner(tpu_lp_owner, dp_lockstep=False)
        is tpu_lp_owner
    )

    tp1_shard = _shards(torch.zeros(8, 2), 1)[0]
    dp_shard = _HeadShard(torch.zeros(8, 2), 0, tp_size=2, num_pad=0)
    setattr(dp_shard, dp_vocab_parallel.DP_VOCAB_ATTR, True)
    added_shard = _HeadShard(torch.zeros(8, 2), 0, tp_size=2, num_pad=0, num_added=4)
    no_buf_shard = _HeadShard(torch.zeros(8, 2), 0, tp_size=2, num_pad=0)
    del no_buf_shard._buffers["org_vocab_start_index"]

    class _CustomLogitsProcessor(LogitsProcessor):
        pass

    lora_owner = _Owner(shard, 16)
    lora_owner.logits_processor = MagicMock(spec=LogitsProcessorWithLoRA)
    lora_owner.logits_processor.scale = 1.0

    ineligible_cases = [
        (_Owner(tp1_shard, 8), False, "tp_size <= 1"),
        (_Owner(shard, 16), True, "expert-parallel data parallelism"),
        (_Owner(dp_shard, 16), True, "TPU_DP_VOCAB_PARALLEL"),
        (_Owner(shard, 16, logits_as_input=True), False, "logits_as_input=True"),
        (_Owner(shard, 16, soft_cap=0.0), False, "non-positive soft_cap"),
        (_Owner(shard, 16, scale=0.0), False, "non-positive logit scale"),
        (_Owner(added_shard, 16), False, "added vocabulary"),
        (
            _Owner(shard, 16, processor_cls=_CustomLogitsProcessor),
            False,
            "_CustomLogitsProcessor",
        ),
        (lora_owner, False, "LoRA-wrapped"),
        (_Owner(no_buf_shard, 16), False, "not registered as buffers"),
    ]
    for model, dp_lockstep, expected_substr in ineligible_cases:
        with _capture_vllm_logs(logging.WARNING) as records:
            assert (
                distributed_sampling.resolve_head_owner(model, dp_lockstep=dp_lockstep)
                is None
            )
        assert any(expected_substr in r.getMessage() for r in records), (
            expected_substr,
            [r.getMessage() for r in records],
        )
        assert not any("candidate sampling" in r.getMessage() for r in records), [
            r.getMessage() for r in records
        ]
    with _capture_vllm_logs(logging.WARNING) as records:
        assert (
            distributed_sampling.resolve_head_owner(
                _Owner(shard, 16), dp_lockstep=True, has_spec_decode=True
            )
            is None
        )
    assert any("candidate sampling" in r.getMessage() for r in records), [
        r.getMessage() for r in records
    ]
    with _capture_vllm_logs(logging.WARNING) as records:
        assert (
            distributed_sampling.resolve_head_owner(
                _Owner(tp1_shard, 8), dp_lockstep=False, has_spec_decode=True
            )
            is None
        )
    assert any(
        "Falling back to full-logits sampling." in r.getMessage() for r in records
    ), [r.getMessage() for r in records]
    assert not any("candidate sampling" in r.getMessage() for r in records)


def test_probe_enforces_exact_head_bias_and_allows_vllm_torchtpu_passthrough():
    """Probe accepts matching lm_head.bias and vllm_torchtpu passthroughs, and
    rejects omitted/mismatched bias or custom compute_logits."""

    class _PassthroughLM(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states)

    class _BiasForwardingLM(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states, self.lm_head.bias)

    class _WrongBiasLM(_Owner):
        def __init__(self, head, vocab):
            super().__init__(head, vocab)
            self.other_bias = torch.zeros_like(head.bias)

        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states, self.other_bias)

    class _CleanWrapper(torch.nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.language_model = lm

        def compute_logits(self, hidden_states):
            return self.language_model.compute_logits(hidden_states)

    class _SuppressingWrapper(_CleanWrapper):
        def compute_logits(self, hidden_states):
            logits = super().compute_logits(hidden_states)
            logits[..., 0] = float("-inf")
            return logits

    class _PreNormLM(_Owner):
        def __init__(self, head):
            super().__init__(head, 16)
            self.norm = torch.nn.RMSNorm(2)

        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, self.norm(hidden_states))

    # Clean passthrough wrapper -> accepted.
    clean_lm = _PassthroughLM(_shards(torch.zeros(16, 2), 2)[0], 16)
    assert (
        distributed_sampling.resolve_head_owner(
            _CleanWrapper(clean_lm), dp_lockstep=False
        )
        is clean_lm
    )

    # Passthrough method defined under vllm_torchtpu.* -> accepted (not rejected
    # by module name, e.g. DeepseekV4ForCausalLM / KimiLinearForCausalLM).
    tpu_passthrough = _PassthroughLM(_shards(torch.zeros(16, 2), 2)[0], 16)
    tpu_cls = type(
        "_TpuPassthroughLM",
        (_PassthroughLM,),
        {"__module__": "vllm_torchtpu.models.vllm.deepseek_v4.model"},
    )
    tpu_cls.compute_logits = lambda self, h: self.logits_processor(self.lm_head, h)
    tpu_cls.compute_logits.__module__ = "vllm_torchtpu.models.vllm.deepseek_v4.model"
    tpu_model = tpu_cls(_shards(torch.zeros(16, 2), 2)[0], 16)
    assert distributed_sampling.resolve_head_owner(tpu_model, dp_lockstep=False) is (
        tpu_model
    )
    assert (
        distributed_sampling.resolve_greedy_head_owner(
            tpu_model, dp_lockstep=False, config=Config.ALL
        )
        is tpu_model
    )
    _ = tpu_passthrough

    # Head with bias: accepted iff compute_logits passes the exact head.bias.
    bias_shard = _shards(torch.zeros(16, 2), 2, bias=torch.ones(16))[0]
    bias_ok = _BiasForwardingLM(bias_shard, 16)
    assert distributed_sampling.resolve_head_owner(bias_ok, dp_lockstep=False) is (
        bias_ok
    )
    # top_tokens forwards lm_head.bias, so the greedy path admits this head.
    assert (
        distributed_sampling.resolve_greedy_head_owner(
            bias_ok, dp_lockstep=False, config=Config.GREEDY
        )
        is bias_ok
    )
    # Omitting head.bias or passing a different tensor is rejected.
    assert (
        distributed_sampling.resolve_head_owner(
            _PassthroughLM(bias_shard, 16), dp_lockstep=False
        )
        is None
    )
    assert (
        distributed_sampling.resolve_head_owner(
            _WrongBiasLM(bias_shard, 16), dp_lockstep=False
        )
        is None
    )

    # Custom pre/post processing -> rejected (returns None).
    suppressed = _SuppressingWrapper(
        _PassthroughLM(_shards(torch.zeros(16, 2), 2)[0], 16)
    )
    assert (
        distributed_sampling.resolve_head_owner(suppressed, dp_lockstep=False) is None
    )
    assert (
        distributed_sampling.resolve_head_owner(
            _PreNormLM(_shards(torch.zeros(16, 2), 2)[0]), dp_lockstep=False
        )
        is None
    )


def test_step_eligible_and_chunk_routing():
    ib_greedy, reqs_greedy = _make_batch(SamplingParams(temperature=0.0))
    assert not distributed_sampling.step_eligible(ib_greedy, reqs_greedy)

    grammar = SamplingParams(
        temperature=1.0, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )
    assert not distributed_sampling.step_eligible(*_make_batch(grammar))
    assert not distributed_sampling.step_eligible(
        *_make_batch(SamplingParams(temperature=1.0), max_num_logprobs=1)
    )
    # logprobs=0 asks for the sampled token alone, which the shards report
    # only in raw_logprobs mode.
    assert distributed_sampling.step_eligible(
        *_make_batch(SamplingParams(temperature=1.0), max_num_logprobs=0)
    )
    for mode in ("raw_logits", "processed_logprobs", "processed_logits"):
        assert not distributed_sampling.step_eligible(
            *_make_batch(SamplingParams(temperature=1.0), max_num_logprobs=0),
            logprobs_mode=mode,
        )
        assert distributed_sampling.step_eligible(
            *_make_batch(SamplingParams(temperature=1.0), max_num_logprobs=None),
            logprobs_mode=mode,
        )
    assert not distributed_sampling.step_eligible(
        *_make_batch(SamplingParams(temperature=1.0), logprob_token_ids={"r0": [1, 2]})
    )
    assert distributed_sampling.step_eligible(
        *_make_batch(SamplingParams(temperature=1.0), logprob_token_ids={"r0": []})
    )

    ib_k, reqs_k = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
    )
    assert distributed_sampling.step_eligible(ib_k, reqs_k)
    assert distributed_sampling.select_chunk_mode(ib_k, 0, 2, 100000) is Mode.TOPK_TOPP

    ib_t, _ = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=-1, top_p=1.0),
    )
    assert distributed_sampling.select_chunk_mode(ib_t, 0, 2, 100000) is Mode.PURE_TEMP

    # Small top_k next to pure temperature (+ greedy) searches both cutoffs.
    ib_k_and_t, _ = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.9, top_k=-1, top_p=1.0),
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_k_and_t, 0, 3, 100000)
        is Mode.SEARCH_TOPK_TOPP
    )

    # top_p without top_k searches the top-p cutoff only.
    ib_p, reqs_p = _make_batch(SamplingParams(temperature=0.8, top_k=-1, top_p=0.95))
    assert distributed_sampling.step_eligible(ib_p, reqs_p)
    assert (
        distributed_sampling.select_chunk_mode(ib_p, 0, 1, 100000) is Mode.SEARCH_TOPP
    )

    # A chunk mixing that row with a top_k row searches both cutoffs; split
    # into separate chunks, each row keeps its own mode.
    ib_mix_kp, _ = _make_batch(
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95),
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 2, 100000)
        is Mode.SEARCH_TOPK_TOPP
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 1, 100000)
        is Mode.TOPK_TOPP
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 1, 2, 100000)
        is Mode.SEARCH_TOPP
    )

    ib_wide, _ = _make_batch(SamplingParams(temperature=1.0, top_k=200, top_p=0.95))
    assert (
        distributed_sampling.select_chunk_mode(ib_wide, 0, 1, 100000)
        is Mode.SEARCH_TOPK_TOPP
    )
    # Only an empty chunk has no mode.
    assert distributed_sampling.select_chunk_mode(ib_wide, 1, 1, 100000) is None


def test_runner_distributed_sampling_step_gating():
    """Step gating checks owner plus active logits-level features."""
    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = object()
    runner.vocab_size = 100000
    runner.model_config = SimpleNamespace(logprobs_mode="raw_logprobs")
    runner._min_tokens = SimpleNamespace(any_in=lambda _idx: False)
    runner._repetition_penalty = SimpleNamespace(active=lambda _ib: False)
    runner._thinking_budget = None

    ib_ok, reqs_ok = _make_batch(SamplingParams(temperature=1.0, top_k=32, top_p=0.95))
    runner.input_batch = ib_ok
    runner.requests = reqs_ok
    assert runner._distributed_sampling_step_eligible()

    # Non-raw_logprobs modes must disable sharded logprobs=0 through the runner.
    ib_lp0, reqs_lp0 = _make_batch(
        SamplingParams(temperature=1.0, top_k=32, top_p=0.95), max_num_logprobs=0
    )
    runner.input_batch = ib_lp0
    runner.requests = reqs_lp0
    assert runner._distributed_sampling_step_eligible()
    runner.model_config.logprobs_mode = "processed_logprobs"
    assert not runner._distributed_sampling_step_eligible()
    runner.model_config.logprobs_mode = "raw_logprobs"
    runner.input_batch = ib_ok
    runner.requests = reqs_ok

    # Preempted thinking-budget request not in input_batch does not block step.
    runner._thinking_budget = SimpleNamespace(requests={"preempted_req": 100})
    assert runner._distributed_sampling_step_eligible()

    # Active thinking-budget request in input_batch gates distributed sampling off.
    runner._thinking_budget = SimpleNamespace(requests={"r0": 100})
    assert not runner._distributed_sampling_step_eligible()
    runner._thinking_budget = None

    # A traced request gates it off while in input_batch, not while preempted.
    replay = trace_replay.TraceReplayTracker(
        max_num_reqs=4, device=torch.device("cpu"), upload=lambda _key, host: host
    )
    runner._trace_replay = replay

    def new_req(req_id):
        params = SimpleNamespace(trace_decode_token_ids=[7])
        return SimpleNamespace(req_id=req_id, sampling_params=params)

    replay.update_states(
        SimpleNamespace(
            scheduled_new_reqs=[new_req("preempted_req")], finished_req_ids=set()
        )
    )
    assert runner._distributed_sampling_step_eligible()
    replay.update_states(
        SimpleNamespace(scheduled_new_reqs=[new_req("r0")], finished_req_ids=set())
    )
    assert not runner._distributed_sampling_step_eligible()
    runner._trace_replay = None

    runner._repetition_penalty = SimpleNamespace(active=lambda _ib: True)
    assert not runner._distributed_sampling_step_eligible()
    runner._repetition_penalty = SimpleNamespace(active=lambda _ib: False)

    runner._min_tokens = SimpleNamespace(any_in=lambda _idx: True)
    assert not runner._distributed_sampling_step_eligible()


@pytest.mark.parametrize("mode", list(Mode))
def test_runner_sample_distributed_routes_mode_and_preserves_fp32_temperature(mode):
    shard = _shards(torch.zeros(512, 8), 2, min_shard_rows=4096)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, 512), dp_lockstep=False
    )
    ib, _ = _make_batch(
        SamplingParams(temperature=0.7, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.3, top_k=-1, top_p=1.0),
    )
    ib.req_ids = ["__warmup_0__", "__warmup_1__", None]
    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = owner
    runner.input_batch = ib
    runner.vocab_size = 512
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()

    seen: dict[Mode, tuple[torch.Tensor, tuple[int, ...]]] = {}
    search_top_k: list[torch.Tensor | None] = []

    def record(m: Mode, tok_val: int):
        def fn(*args):
            seen[m] = (args[1], tuple(args[-1].shape))
            return torch.full((args[0].shape[0], 1), tok_val, dtype=torch.int64)

        return fn

    def record_search(hidden, temps, top_k, _top_p, u):
        search_top_k.append(top_k)
        return record(mode, 33)(hidden, temps, u)

    runner.sample_distributed_topk_topp = record(Mode.TOPK_TOPP, 11)
    runner.sample_distributed_pure_temp = record(Mode.PURE_TEMP, 22)
    runner.sample_distributed_cutoff_search = record_search
    runner._sample_distributed(
        torch.zeros((4, 8), dtype=torch.bfloat16), mode, 0, 2, None
    )
    # Each chunk runs one LM-head sampling graph.
    assert set(seen) == {mode}
    temps, u_shape = seen[mode]
    assert temps.dtype == torch.float32
    torch.testing.assert_close(
        temps[:2, 0], torch.tensor([0.7, 0.3], dtype=torch.float32), rtol=0, atol=0
    )
    assert u_shape == (4, distributed_sampling_ops.rng_width(mode, 2, 4096))
    # The top-k search is skipped only when no row of the chunk sets top_k.
    if mode is Mode.SEARCH_TOPP:
        assert search_top_k == [None]
    elif mode is Mode.SEARCH_TOPK_TOPP:
        assert [k[:2, 0].tolist() for k in search_top_k] == [[64, 0]]
    else:
        assert search_top_k == []


@pytest.mark.parametrize("preselected_hidden", [False, True])
def test_runner_execute_model_and_sample_tokens_with_distributed_owner(
    preselected_hidden,
):
    """Real TPUModelRunner.execute_model + sample_tokens with an active owner:
    every chunk samples from hidden states. The runner stub has no full-logits
    methods, so computing or sampling full logits would raise."""
    # Chunk 0: req 0 (TOPK_TOPP); Chunk 1: req 1,2 (top_k + pure temperature);
    # Chunk 2: req 3 (top_p-only).
    ib, reqs = _make_batch(
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=1.0, top_k=32, top_p=0.95),
        SamplingParams(temperature=0.8, top_k=-1, top_p=1.0),
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95),
        vocab_size=128,
    )
    ib.num_tokens_no_spec = [1, 1, 1, 1]
    ib.token_ids_cpu = np.zeros((4, 8), dtype=np.int32)
    ib.req_ids = ["r0", "r1", "r2", "r3"]
    for rid, st in reqs.items():
        st.num_computed_tokens = 0
        st.num_tokens = 1
        st.output_token_ids = []
        _ = rid

    shard = _shards(torch.zeros(128, 8), 2, min_shard_rows=128)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, 128), dp_lockstep=False
    )
    assert owner is not None

    select_calls: list[int] = []
    dist_sample_calls: list[tuple[Mode, int, int]] = []

    chunk_spans = [(0, 1), (1, 3), (3, 4)]
    chunk_iter = iter(chunk_spans)
    last_logits_idx: list[torch.Tensor] = []

    def _prepare_inputs(_so, start_index, _num_decode, _num_windowed):
        s, e = next(chunk_iter)
        assert s == start_index
        n = e - s
        empty = torch.empty(0, dtype=torch.int32)
        logits_idx = torch.arange(n, dtype=torch.int64)
        last_logits_idx[:] = [logits_idx]
        return (
            None,
            logits_idx,
            n,
            n,
            e,
            empty,
            empty,
            None,
            None,
            None,
        )

    runner = SimpleNamespace(
        model_adapter=None,
        _pp_handoff=None,
        _dp_step_other_decode=False,
        _thinking_budget=None,
        _trace_replay=None,
        _routed_experts=None,
        _pp_is_first=True,
        _pp_is_last=True,
        _pp_pending_scheduler_output=None,
        _pp_pending_kv_save_nan_check=None,
        execute_model_state=None,
        _update_states=lambda _so: None,
        model_config=SimpleNamespace(max_logprobs=5, logprobs_mode="raw_logprobs"),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        _mtp_prefill_only=False,
        _reorder_batch_for_rpa=lambda _so: (0, 0),
        _count_input_chunks=lambda _so: (len(chunk_spans), 2),
        _dp_lockstep_enabled=lambda: False,
        _dp_coordinated_step=lambda *_a, **_kw: (None, len(chunk_spans)),
        _dp_local_prompt_logprob_rows=lambda _so: 0,
        _dp_step_prompt_logprob_rows=0,
        _dp_num_tokens_across_dp=lambda _n: None,
        supports_mm_inputs=False,
        phase_based_profiler=None,
        _is_async_drafter=False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=owner,
        _candidate_head=None,
        vocab_size=128,
        _min_tokens=SimpleNamespace(any_in=lambda _idx: False),
        _min_tokens_batch_state=lambda: {},
        _repetition_penalty=SimpleNamespace(
            active=lambda _ib: False, begin_step=lambda _ib: False
        ),
        vllm_config=SimpleNamespace(),
        maybe_setup_kv_connector=lambda *_a, **_kw: None,
        input_batch=ib,
        requests=reqs,
        num_prompt_logprobs={},
        _run_dp_dummy_chunk=MagicMock(),
        query_start_loc_np=np.zeros(4, dtype=np.int32),
        position_ids=torch.zeros(4, dtype=torch.int32),
        _flush_mamba_state_seed_copies=lambda: None,
        _reset_read_offsets_for_new_requests=lambda *_a: None,
        input_ids=torch.zeros(4, dtype=torch.int32),
        _apply_async_token_substitution=lambda ids, *_a: ids,
        _record_input_staging_fence=lambda: None,
        _get_model_inputs=lambda ids, _mm: (ids, None),
        _token_padding_update=lambda _n: None,
        _pp_take_topk_indices=lambda *_a: None,
        mesh=None,
        _kv_cache_bundle=None,
        _stage_timing=MagicMock(),
        is_pooling_model=False,
        pcp_manager=(
            SimpleNamespace(
                maybe_select_logits_hidden_states=lambda hs: hs.index_select(
                    0, last_logits_idx[0]
                ),
                finalize_hidden_states=lambda hs: hs,
            )
            if preselected_hidden
            else None
        ),
        select_sample_hidden_states=lambda h, idx: (
            select_calls.append(idx.shape[0]) or h.index_select(0, idx)
        ),
        _sample_distributed=lambda h, mode, s, e, _g: (
            dist_sample_calls.append((mode, s, e))
            or torch.full((h.shape[0], 1), 7, dtype=torch.int64)
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(
            mamba_state_indices=None,
            unified_mamba_state_indices=None,
            seq_lens=None,
            mamba_window_boundary=None,
        ),
        mamba_slot_read_offsets=None,
        speculative_config=None,
        _fence_spec_kv_under_token_copy=False,
        _is_dspark_pd_producer=False,
        _adaptive_verification=None,
        _get_sampling_generator=lambda: None,
        _update_mamba_slot_read_offsets=lambda *_a: None,
        _update_num_xla_graphs=lambda *_a: None,
        _prepare_inputs=_prepare_inputs,
        forward_model=MagicMock(
            side_effect=[(torch.zeros((4, 8)), None) for _ in chunk_spans]
        ),
    )
    runner._stage_timing.stage.return_value = contextlib.nullcontext()
    runner._stage_timing.take_samples.return_value = ([], [])
    for name in (
        "_any_decode",
        "_readmit_trimmed_drafts",
        "_greedy_top_tokens_this_step",
        "_distributed_sampling_step_eligible",
        "_candidate_sampling_step_width",
        "_finalize_hidden_states",
        "_maybe_select_logits_hidden_states",
        "_sample_plain_chunk",
        "_plain_chunk_processors",
        "maybe_wait_for_kv_save",
        "get_finished_kv_transfers",
        "_build_kv_connector_output",
        "_sample_tokens_pp_intermediate_stage",
        "sample_tokens",
        "execute_model",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 1, "r1": 1, "r2": 1, "r3": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
        scheduled_spec_decode_tokens={},
    )

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        runner.execute_model(scheduler_output)
        assert runner.execute_model_state is not None
        assert runner.execute_model_state.distributed_sampling_modes == [
            Mode.TOPK_TOPP,
            Mode.SEARCH_TOPK_TOPP,
            Mode.SEARCH_TOPP,
        ]
        out = runner.sample_tokens(None)

    if preselected_hidden:
        assert select_calls == []
    else:
        assert select_calls == [1, 2, 1]
    assert dist_sample_calls == [
        (Mode.TOPK_TOPP, 0, 1),
        (Mode.SEARCH_TOPK_TOPP, 1, 3),
        (Mode.SEARCH_TOPP, 3, 4),
    ]
    assert out.sampled_token_ids == [[7], [7], [7], [7]]


def test_log_step_path_skips_synthetic_warmup_and_logs_once():
    with _capture_vllm_logs(logging.INFO) as records:
        distributed_sampling.log_step_path(Mode.TOPK_TOPP, ["__warmup_0__", None])
        assert records == []
        for mode in (
            Mode.TOPK_TOPP,
            Mode.TOPK_TOPP,
            Mode.PURE_TEMP,
            Mode.SEARCH_TOPK_TOPP,
        ):
            distributed_sampling.log_step_path(mode, ["__warmup_0__", "req-1"])
    assert [r.getMessage() for r in records] == [
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=topk_topp",
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=pure_temp",
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=search_topk_topp",
    ]


def test_precompile_distributed_sampling_warms_all_subgraphs(monkeypatch):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    shard = _shards(torch.zeros(512, 16), 2, min_shard_rows=256)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, 512), dp_lockstep=False
    )
    select_grad_modes: list[bool] = []
    seen_u: list[tuple[Mode, torch.Tensor]] = []
    seen_temp_dtypes: list[torch.dtype] = []
    logprob_calls: list[tuple[torch.dtype, tuple[int, ...]]] = []

    def _rec_logprobs(h: torch.Tensor, tokens: torch.Tensor) -> LogprobsTensors:
        logprob_calls.append((h.dtype, tuple(tokens.shape)))
        return LogprobsTensors(tokens, torch.zeros(tokens.shape), tokens[:, 0])

    def _rec_select(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        select_grad_modes.append(torch.is_grad_enabled())
        return h.index_select(0, idx)

    def _rec_sample(
        mode_val: Mode, temps: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        seen_temp_dtypes.append(temps.dtype)
        seen_u.append((mode_val, u))
        return torch.zeros((u.shape[0], 1), dtype=torch.int64)

    @contextlib.contextmanager
    def _timed(_name: str):
        with torch.no_grad():
            yield

    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        speculative_config=None,
        _mtp_prefill_only=False,
        drafter=None,
        pcp_manager=None,
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 16, logprobs_mode="raw_logprobs"
        ),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[8, 16],
        num_reqs_paddings=[4, 8],
        max_num_reqs=8,
        _precompile_timed=_timed,
        select_sample_hidden_states=_rec_select,
        sample_distributed_topk_topp=lambda _h, t, _k, _p, u: _rec_sample(
            Mode.TOPK_TOPP, t, u
        ),
        sample_distributed_pure_temp=lambda _h, t, u: _rec_sample(Mode.PURE_TEMP, t, u),
        sample_distributed_cutoff_search=lambda _h, t, k, _p, u: _rec_sample(
            Mode.SEARCH_TOPP if k is None else Mode.SEARCH_TOPK_TOPP, t, u
        ),
        gather_distributed_sampled_logprobs=_rec_logprobs,
    )
    runner._verify_logits_paddings = TPUModelRunner._verify_logits_paddings.__get__(
        runner
    )
    TPUModelRunner._precompile_distributed_sampling(runner)
    assert select_grad_modes and not any(select_grad_modes)
    assert seen_temp_dtypes == [torch.float32] * 8
    # Per request bucket; top_k=None and a top_k tensor are separate graphs.
    assert [mode_val for mode_val, _ in seen_u] == [
        Mode.TOPK_TOPP,
        Mode.PURE_TEMP,
        Mode.SEARCH_TOPP,
        Mode.SEARCH_TOPK_TOPP,
    ] * 2
    assert owner is not None
    tp_size, v_loc = distributed_sampling.head_tp_and_shard_vocab(owner)
    for mode_val, u in seen_u:
        assert u.shape[1] == distributed_sampling_ops.rng_width(
            mode_val, tp_size, v_loc
        )
    assert logprob_calls == [(torch.bfloat16, (4, 1)), (torch.bfloat16, (8, 1))]

    # Non-raw_logprobs modes never dispatch logprobs=0 to the shards, so skip warmup.
    logprob_calls.clear()
    runner.model_config.logprobs_mode = "processed_logprobs"
    TPUModelRunner._precompile_distributed_sampling(runner)
    assert logprob_calls == []


_DTYPES = pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
_TP_SIZES = pytest.mark.parametrize("tp_size", [2, 4])
# Not a multiple of either TP size, so the last shard ends in vocab padding.
_SEARCH_VOCAB = 613


def _column(values: list[float], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype).unsqueeze(-1)


def _spread_logits(rows: int, dtype: torch.dtype) -> torch.Tensor:
    """``[rows, _SEARCH_VOCAB]`` logits ``-0.5 * rank``, ranks shuffled per row.

    The shuffle spreads the top tokens over all shards; the top 256 values are
    exact and distinct in ``bfloat16``.
    """
    gen = torch.Generator().manual_seed(0)
    ranks = torch.stack(
        [torch.randperm(_SEARCH_VOCAB, generator=gen) for _ in range(rows)]
    )
    return (-0.5 * ranks).to(dtype)


def _run_cutoff_search(
    monkeypatch,
    full_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs ``sample_by_cutoff_search`` on ``tp_size`` simulated TP ranks.

    Each rank's head returns its slice of ``full_logits`` [B, V] as is.

    Returns:
      kept_logits: The ``float32`` scaled logits every rank samples from,
        concatenated over shards, with dropped tokens at ``-inf``.
        [B, padded_vocab]
      tokens: Sampled token ids per rank. [tp_size, B]
    """
    rows, vocab = full_logits.shape
    shards = _shards(full_logits.T.contiguous(), tp_size, min_shard_rows=1)
    for shard in shards:
        # A matmul would turn -0.0 into +0.0.
        shard.quant_method = SimpleNamespace(
            apply=lambda layer, _hidden, bias=None: layer.weight.T
        )
    owners = [_Owner(shard, vocab) for shard in shards]
    hidden = torch.zeros((rows, 1), dtype=full_logits.dtype)
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    width = distributed_sampling_ops.rng_width(
        Mode.SEARCH_TOPK_TOPP, tp_size, shard_vocab
    )
    u = torch.rand((rows, width), generator=torch.Generator().manual_seed(0))

    kept_by_vocab_start: dict[int, torch.Tensor] = {}
    shard_sample_payload = distributed_sampling_ops._shard_sample_payload

    def record_kept(scaled_shard, vocab_start, *args):
        kept_by_vocab_start[int(vocab_start)] = scaled_shard
        return shard_sample_payload(scaled_shard, vocab_start, *args)

    monkeypatch.setattr(distributed_sampling_ops, "_shard_sample_payload", record_kept)
    tokens = _run_across_ranks(
        lambda rank: distributed_sampling_ops.sample_by_cutoff_search(
            owners[rank], hidden, temperatures, top_k, top_p, u
        ),
        tp_size,
        monkeypatch,
    )
    kept_logits = torch.cat(
        [kept_by_vocab_start[start] for start in sorted(kept_by_vocab_start)], dim=-1
    )
    return kept_logits, torch.cat(tokens, dim=-1).T


def _float32_oracle_support(
    full_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Tokens that full-vocab ``apply_top_k_top_p`` keeps on ``float32``
    ``logits / T``.

    This is not the ``bfloat16`` full-logits path, which scales and
    normalizes in ``bfloat16`` and can keep a different set.
    """
    if top_k is None:
        top_k = torch.zeros_like(top_p, dtype=torch.int32)
    scaled = full_logits.to(torch.float32) / temperatures
    return apply_top_k_top_p(scaled, top_k, top_p) > MASKED_LOGIT_VALUE


@_TP_SIZES
@_DTYPES
@pytest.mark.parametrize(
    ("temperatures", "top_k", "top_p", "expected_kept"),
    [
        pytest.param(
            [1.0, 0.7, 10.0], None, [0.9, 0.6, 0.8], [5, 2, 33], id="top_p_only"
        ),
        pytest.param(
            [1.0, 1.0], [101, 150], [1.0, 1.0], [101, 150], id="top_k_above_100"
        ),
        # top_k alone keeps 150 tokens and top_p alone 72.
        pytest.param([50.0], [150], [0.51], [51], id="binding_top_k_and_top_p"),
        # Rows with top_k <= 0 or top_p == 1.0 skip that filter.
        pytest.param(
            [1.0, 1.0, 1.0, 1.0],
            [0, -1, 150, 0],
            [0.9, 0.9, 1.0, 1.0],
            [5, 5, 150, _SEARCH_VOCAB],
            id="rows_without_top_k_or_top_p",
        ),
    ],
)
def test_cutoff_search_support_matches_float32_oracle(
    monkeypatch, dtype, tp_size, temperatures, top_k, top_p, expected_kept
):
    full_logits = _spread_logits(len(temperatures), dtype)
    temperatures = _column(temperatures)
    top_k = None if top_k is None else _column(top_k, torch.int32)
    top_p = _column(top_p)
    kept_logits, _ = _run_cutoff_search(
        monkeypatch, full_logits, temperatures, top_k, top_p, tp_size
    )
    kept = torch.isfinite(kept_logits[:, :_SEARCH_VOCAB])
    oracle = _float32_oracle_support(full_logits, temperatures, top_k, top_p)
    assert torch.equal(kept, oracle)
    assert kept.sum(dim=-1).tolist() == expected_kept


@_DTYPES
def test_cutoff_search_top_p_uses_mass_renormalized_after_top_k(monkeypatch, dtype):
    """With probabilities [.4, .2, .3, .1] and ``top_k=2``, the top token holds
    .4 / .7 of the kept mass, which reaches ``top_p=0.5``; .4 of the full mass
    would not."""
    full_logits = torch.tensor([[0.4, 0.2, 0.3, 0.1]]).log().to(dtype)
    kept_logits, _ = _run_cutoff_search(
        monkeypatch,
        full_logits,
        temperatures=_column([1.0]),
        top_k=_column([2], torch.int32),
        top_p=_column([0.5]),
        tp_size=2,
    )
    assert torch.isfinite(kept_logits).tolist() == [[True, False, False, False]]


@_DTYPES
@pytest.mark.parametrize("tied", [(1.0, 1.0), (0.0, -0.0)], ids=["equal", "zeros"])
def test_cutoff_search_keeps_cross_shard_ties_at_top_k_cutoff(monkeypatch, dtype, tied):
    """Both tokens tied for third place are kept with ``top_k=3``, one per
    shard, including ``+0.0`` against ``-0.0``."""
    full_logits = torch.tensor([[3.0, tied[0], -3.0, 2.0, tied[1], -3.0]], dtype=dtype)
    kept_logits, _ = _run_cutoff_search(
        monkeypatch,
        full_logits,
        temperatures=_column([1.0]),
        top_k=_column([3], torch.int32),
        top_p=_column([1.0]),
        tp_size=2,
    )
    assert torch.isfinite(kept_logits).tolist() == [
        [True, True, False, True, True, False]
    ]
    assert torch.signbit(kept_logits[0, [1, 4]]).tolist() == [
        math.copysign(1.0, value) < 0 for value in tied
    ]


@_TP_SIZES
@pytest.mark.parametrize("top_k", [None, _SEARCH_VOCAB + 1])
def test_cutoff_search_never_keeps_vocab_padding(monkeypatch, tp_size, top_k):
    """Padding is dropped even when ``top_k`` exceeds the real vocabulary."""
    full_logits = _spread_logits(1, torch.bfloat16)
    kept_logits, tokens = _run_cutoff_search(
        monkeypatch,
        full_logits,
        temperatures=_column([1.0]),
        top_k=None if top_k is None else _column([top_k], torch.int32),
        top_p=_column([1.0]),
        tp_size=tp_size,
    )
    kept = torch.isfinite(kept_logits)
    assert kept.shape[1] > _SEARCH_VOCAB
    assert kept[:, :_SEARCH_VOCAB].all()
    assert not kept[:, _SEARCH_VOCAB:].any()
    assert int(tokens.max()) < _SEARCH_VOCAB


@_TP_SIZES
@pytest.mark.parametrize("with_top_k", [False, True])
def test_cutoff_search_ranks_agree_on_argmax_for_greedy_rows_and_a_kept_token(
    monkeypatch, tp_size, with_top_k
):
    rows = 4
    full_logits = _spread_logits(rows, torch.bfloat16)
    temperatures = _column([0.0, 0.0, 10.0, 10.0])
    kept_logits, tokens = _run_cutoff_search(
        monkeypatch,
        full_logits,
        temperatures,
        top_k=torch.full((rows, 1), 120, dtype=torch.int32) if with_top_k else None,
        top_p=torch.full((rows, 1), 0.8),
        tp_size=tp_size,
    )
    assert torch.equal(tokens, tokens[:1].expand(tp_size, rows))
    assert torch.equal(tokens[0, :2], full_logits[:2].argmax(dim=-1))
    assert torch.isfinite(kept_logits.gather(1, tokens[:1].T))[2:].all()


@_TP_SIZES
@_DTYPES
def test_cutoff_search_samples_greedy_small_top_k_and_pure_temp_chunk(
    monkeypatch, dtype, tp_size
):
    """Three requests in a four-row bucket; the last row is padding."""
    ib, _ = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=5, top_p=0.9),
        SamplingParams(temperature=2.0, top_k=-1, top_p=1.0),
        vocab_size=_SEARCH_VOCAB,
    )
    assert (
        distributed_sampling.select_chunk_mode(ib, 0, 3, _SEARCH_VOCAB)
        is Mode.SEARCH_TOPK_TOPP
    )
    runner = object.__new__(TPUModelRunner)
    runner.input_batch = ib
    runner.vocab_size = _SEARCH_VOCAB
    runner.device = torch.device("cpu")
    runner._unfenced_h2d_sources = []
    runner._registered_h2d_sources = set()
    full_logits = _spread_logits(4, dtype)
    temperatures, top_k, top_p = runner._build_padded_sampling_params(
        0, 3, full_logits, temp_dtype=torch.float32
    )
    assert top_k[:, 0].tolist() == [0, 5, 0, 0]

    kept_logits, tokens = _run_cutoff_search(
        monkeypatch, full_logits, temperatures, top_k, top_p, tp_size
    )
    assert torch.equal(tokens, tokens[:1].expand(tp_size, 4))
    assert tokens[0, 0] == full_logits[0].argmax()
    kept = torch.isfinite(kept_logits[:, :_SEARCH_VOCAB])
    oracle = _float32_oracle_support(full_logits, temperatures, top_k, top_p)
    assert torch.equal(kept[1:], oracle[1:])
    assert kept[1:].sum(dim=-1).tolist() == [4, _SEARCH_VOCAB, _SEARCH_VOCAB]
    assert kept.gather(1, tokens[:1].T)[1:].all()


@pytest.mark.parametrize("tp_size", [2, 8])
def test_spmd_compile_graph_symmetry_across_tp_ranks(monkeypatch, tp_size):
    """Compiled graphs must be rank-symmetric across TP=2 and TP=8 (no rank ints)."""
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t] * tp_size, dim=dim),
    )
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_reduce",
        lambda t: t * tp_size,
    )
    vocab, hidden = (8501 if tp_size == 2 else 33501), 16
    shards = _shards(
        torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        tp_size,
        min_shard_rows=4205,
    )
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, scale=0.9, soft_cap=30.0), dp_lockstep=False
        )
        for r in range(tp_size)
    ]

    for r in range(tp_size):
        assert owners[r] is not None
        assert isinstance(owners[r].lm_head.org_vocab_start_index, torch.Tensor)
        assert isinstance(owners[r].lm_head.num_org_vocab_padding, torch.Tensor)
        assert not hasattr(owners[r].lm_head, "_tpu_tp_rank")

    h = torch.zeros((4, hidden), dtype=torch.bfloat16)
    temps = torch.ones((4, 1), dtype=torch.float32)
    top_k = torch.full((4, 1), 16, dtype=torch.int32)
    top_p = torch.full((4, 1), 0.9, dtype=torch.float32)
    assert owners[0] is not None
    _, v_loc = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    u_tktp = torch.full(
        (4, distributed_sampling_ops.rng_width(Mode.TOPK_TOPP, tp_size, v_loc)), 0.5
    )
    u_temp = torch.full(
        (4, distributed_sampling_ops.rng_width(Mode.PURE_TEMP, tp_size, v_loc)), 0.5
    )

    for fn, args in (
        (distributed_sampling_ops.sample_topk_topp, (h, temps, top_k, top_p, u_tktp)),
        (distributed_sampling_ops.sample_pure_temp, (h, temps, u_temp)),
        (distributed_sampling_ops.greedy_tokens, (h,)),
        (
            distributed_sampling_ops.sample_by_cutoff_search,
            (h, temps, None, top_p, u_temp),
        ),
        (
            distributed_sampling_ops.sample_by_cutoff_search,
            (h, temps, top_k, top_p, u_temp),
        ),
        (
            distributed_sampling_ops.sampled_token_logprobs,
            (h, torch.zeros((4, 1), dtype=torch.int64)),
        ),
        *(
            (
                functools.partial(
                    distributed_sampling_ops.verify_spec_vocab_parallel, mode=mode
                ),
                (
                    h,
                    *_spec_metadata([[0], [0]]),
                    1,
                    temps[:2],
                    top_k[:2],
                    top_p[:2],
                    torch.full((3,), 0.5),
                    (u_tktp if mode is Mode.TOPK_TOPP else u_temp)[:2],
                ),
            )
            for mode in Mode
        ),
        (
            functools.partial(
                distributed_sampling_ops.verify_spec_vocab_parallel,
                mode=Mode.PURE_TEMP,
                synthetic_conditional_rates=torch.tensor([0.5]),
                synthetic_mode=True,
            ),
            (
                h,
                *_spec_metadata([[0], [0]]),
                1,
                temps[:2],
                top_k[:2],
                top_p[:2],
                torch.full((3,), 0.5),
                u_temp[:2],
            ),
        ),
    ):
        codes: list[str] = []
        for r in range(tp_size):
            torch._dynamo.reset()

            def backend(gm, _example_inputs, bucket=codes):
                bucket.append(gm.code)
                return gm.forward

            compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)
            compiled(owners[r], *args)
        assert len(codes) == tp_size
        for r in range(1, tp_size):
            assert codes[r] == codes[0]


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", ["random", "ties", "nan", "negative_inf"])
@pytest.mark.parametrize(("vocab", "min_shard_rows"), [(1001, 1), (300, 128)])
def test_greedy_tokens_match_full_vocab_argmax(
    monkeypatch, tp_size, dtype, case, vocab, min_shard_rows
):
    """Every rank's ``greedy_tokens`` is the argmax over the vocabulary of the
    gathered logits: ties within and across shards go to the lowest id, and
    the padding that ends the vocabulary (rows of 1e4 in ``_shards``, above
    every real logit) never wins, nor does a shard of padding only (vocab 300
    at TP >= 4)."""
    torch.manual_seed(19)
    hidden, rows = 16, 9
    h = torch.randn(rows, hidden).to(dtype)
    weight = torch.randn(vocab, hidden).to(dtype)
    if case == "ties":
        # Integer logits, exact in bf16; the four rows of 3s tie at 48.
        h = torch.ones(rows, hidden, dtype=dtype)
        weight = torch.randint(-2, 3, (vocab, hidden)).to(dtype)
        weight[[3, vocab // 2, vocab - 7, vocab - 1]] = 3.0
    elif case == "nan":
        weight[[17, vocab - 30]] = float("nan")
    elif case == "negative_inf":
        h = torch.ones(rows, hidden, dtype=dtype)
        weight.fill_(-float("inf"))
    owners = [
        _Owner(shard, vocab)
        for shard in _shards(weight, tp_size, min_shard_rows=min_shard_rows)
    ]
    gathered_logits = torch.cat(
        [o.logits_processor(o.lm_head, h, None, skip_gather=True) for o in owners],
        dim=-1,
    )
    expected = gathered_logits[:, :vocab].argmax(dim=-1, keepdim=True)
    if case == "ties":
        assert expected.eq(3).all()

    outputs = _run_across_ranks(
        lambda rank: distributed_sampling_ops.greedy_tokens(owners[rank], h),
        tp_size,
        monkeypatch,
    )
    assert len(outputs) == tp_size
    for out in outputs:
        assert out.dtype == torch.int64
        assert torch.equal(out, expected)


def test_head_owners_admit_tp_heads_over_exactly_the_logits_vocab():
    """A draft's head takes the pairs with no EP-DP lockstep refusal, and only
    when its rows are exactly the vocabulary its logits keep. The target's
    resolve_head_owner refuses the other heads too: the shard pairs would
    sample the ids that the full logits cut."""
    vocab = 300

    def owner(rows=vocab, logits_vocab=vocab, tp_size=2, **head_attrs):
        head = _shards(torch.zeros(vocab, 8), tp_size, min_shard_rows=1)[0]
        head.num_embeddings, head.org_vocab_size = rows, vocab
        for name, value in head_attrs.items():
            setattr(head, name, value)
        return _Owner(head, logits_vocab)

    admitted = owner()
    assert distributed_sampling.draft_greedy_head_owner(admitted) == (admitted, None)
    assert distributed_sampling.resolve_head_owner(admitted, False) is admitted
    other_vocab = (
        (owner(rows=vocab + 64), "364 rows over a 300-token vocabulary"),
        (owner(logits_vocab=vocab - 1), "logits keep 299 tokens"),
    )
    for refused, expected_substr in (
        *other_vocab,
        (owner(tp_size=1), "tp_size <= 1"),
        (owner(**{dp_vocab_parallel.DP_VOCAB_ATTR: True}), "TPU_DP_VOCAB_PARALLEL"),
        (owner(parallel_group=object()), "TPU_DP_VOCAB_PARALLEL"),
    ):
        got, reason = distributed_sampling.draft_greedy_head_owner(refused)
        assert got is None
        assert reason is not None and expected_substr in reason, reason
    for refused, expected_substr in other_vocab:
        with _capture_vllm_logs(logging.WARNING) as records:
            assert distributed_sampling.resolve_head_owner(refused, False) is None
        messages = [r.getMessage() for r in records]
        assert any(expected_substr in m for m in messages), messages


def _shard_pair(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    return distributed_sampling_ops._prepare_shard_logits(owner, hidden_states)[2]


@pytest.mark.tpu_test
@pytest.mark.parametrize("tp_size", [2, 4])
def test_greedy_tokens_on_tpu_keep_the_bf16_logits(monkeypatch, device, tp_size):
    """Compiled on TPU, each rank's pair comes from its bf16 logits, as the
    gathered logits do: a token whose logit rounds onto a lower id's (48 +
    1/16 -> 48) loses to it, exact ties go to the lowest id, and the padding
    that ends the last shard never wins. Ranks run one after another on one
    device; the gather hands each the others' compiled pairs."""
    torch._dynamo.reset()
    vocab, hidden, rows = 1001, 16, 8
    h = torch.ones(rows, hidden, dtype=torch.bfloat16)
    weight = torch.randint(-2, 3, (vocab, hidden)).to(torch.bfloat16)
    weight[[3, vocab // 2, vocab - 1]] = 3.0
    weight[vocab - 7] = 3.0
    weight[vocab - 7, 0] = 3.0625  # 48.0625 in fp32, 48 in bf16
    owners = []
    for shard in _shards(weight, tp_size, min_shard_rows=1):
        shard.weight = shard.weight.to(device)
        owners.append(_Owner(shard, vocab).to(device))
    h = h.to(device)
    pairs = [tpu_compile(_shard_pair)(owner, h) for owner in owners]
    for rank in range(tp_size):

        def gather(t, dim=-1, rank=rank):
            return torch.cat(
                [t if r == rank else pairs[r] for r in range(tp_size)], dim=dim
            )

        monkeypatch.setattr(
            distributed_sampling_ops, "tensor_model_parallel_all_gather", gather
        )
        out = tpu_compile(distributed_sampling_ops.greedy_tokens)(owners[rank], h)
        assert out.cpu().view(-1).tolist() == [3] * rows, rank


def test_cutoff_search_nonfinite_scaled_max_falls_back_to_argmax(monkeypatch):
    """Overflowed logits/T (+inf), literal +inf, and all--inf fall back to argmax."""
    vocab = 16
    # Tokens 3 and 11 both overflow to +inf; only the raw logits tell which is
    # the argmax.
    overflow = torch.zeros((1, vocab), dtype=torch.bfloat16)
    overflow[0, 3] = 5e34
    overflow[0, 11] = 1e35

    pos_inf = torch.zeros((1, vocab), dtype=torch.bfloat16)
    pos_inf[0, 9] = float("inf")
    pos_inf[0, 3] = 200.0
    pos_inf[0, 4] = 199.0

    neg_inf = torch.full((1, vocab), float("-inf"), dtype=torch.bfloat16)

    cases = [
        (overflow, 2e-5, 2, 1.0, 11),
        (pos_inf, 1.0, -1, 0.9, 9),
        (neg_inf, 1.0, -1, 0.9, 0),
    ]
    for full_logits, temperature, k, p, expected in cases:
        for top_k in (_column([k], torch.int32), None):
            _, tokens = _run_cutoff_search(
                monkeypatch,
                full_logits,
                _column([temperature]),
                top_k,
                _column([p]),
                tp_size=2,
            )
            assert tokens.tolist() == [[expected], [expected]]


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "use_top_k", [False, True], ids=["search_topp", "search_topk_topp"]
)
@torch.inference_mode()
def test_cutoff_search_and_payload_compiled_matches_cpu(monkeypatch, dtype, use_top_k):
    """Compiled `_cutoff_keep_mask` + `_shard_sample_payload` on TPU matches CPU."""
    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_reduce", lambda x: x
    )
    rows, vocab, start = 4, 2000, 1000
    gen = torch.Generator().manual_seed(0)
    logits = (torch.randn(rows, vocab, generator=gen) * 3.0).to(dtype)
    # Include -inf vocab padding and scattered masked entries.
    logits[:, -100:] = float("-inf")
    logits[:, 500] = float("-inf")
    temperatures = _column([0.8, 1.0, 1.5, 0.7])
    top_k = _column([150, 120, 0, 200], torch.int32) if use_top_k else None
    top_p = _column([0.9, 0.7, 0.85, 1.0])
    block = distributed_sampling_ops.CANDIDATE_BLOCK
    num_blocks = (vocab + block - 1) // block
    u = torch.rand(
        rows,
        1 + num_blocks + block,
        generator=gen,
        dtype=torch.float32,
    ).clamp(1e-4, 1.0 - 1e-4)
    vocab_start = torch.tensor(start, dtype=torch.int32)

    def run(x, temps, k, p, vstart, u_in):
        scaled = x.to(torch.float32) / temps
        scaled_max = scaled.amax(dim=-1)
        keep = distributed_sampling_ops._cutoff_keep_mask(x, scaled, scaled_max, k, p)
        masked = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))
        payload, _ = distributed_sampling_ops._shard_sample_payload(
            masked, vstart, 1, u_in
        )
        return keep, payload[:, 1]

    cpu_keep, cpu_tok = run(logits, temperatures, top_k, top_p, vocab_start, u)

    compiled = torch.compile(run, backend="tpu", fullgraph=True, dynamic=False)
    tpu_keep, tpu_tok = compiled(
        logits.to("tpu"),
        temperatures.to("tpu"),
        None if top_k is None else top_k.to("tpu"),
        top_p.to("tpu"),
        vocab_start.to("tpu"),
        u.to("tpu"),
    )
    assert torch.equal(tpu_keep.cpu(), cpu_keep)
    assert torch.equal(tpu_tok.cpu(), cpu_tok)


@_DTYPES
@pytest.mark.parametrize("tp_size", [2, 8])
def test_sampled_token_logprobs_match_full_logits(monkeypatch, dtype, tp_size):
    """Logprobs and ranks equal ``gather_logprobs`` on the gathered logits, for
    tokens on every shard, the argmax, the least likely token and a tie."""
    gen = torch.Generator().manual_seed(tp_size)
    vocab, hidden, rows = 9205, 16, 64
    weight = torch.randn(vocab, hidden, generator=gen).to(dtype)
    weight[11] = weight[7000]
    # Leaves vocab padding on the last shard(s); its weights give huge logits.
    shards = _shards(weight, tp_size, min_shard_rows=1280)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shard, vocab, scale=0.8), dp_lockstep=False
        )
        for shard in shards
    ]
    hidden_states = torch.randn(rows, hidden, generator=gen).to(dtype)
    full_logits = torch.cat(
        [
            distributed_sampling_ops._prepare_shard_logits(owner, hidden_states)[0]
            for owner in owners
        ],
        dim=-1,
    )
    tokens = torch.randint(0, vocab, (rows, 1), generator=gen)
    tokens[0] = full_logits[0].argmax()
    tokens[1] = full_logits[1, :vocab].argmin()
    tokens[2] = 11
    tokens[3] = vocab - 1

    outs = _run_across_ranks(
        lambda rank: distributed_sampling_ops.sampled_token_logprobs(
            owners[rank], hidden_states, tokens
        ),
        tp_size,
        monkeypatch,
    )

    logprobs, ranks = outs[0]
    for rank_logprobs, rank_ranks in outs:
        assert torch.equal(rank_logprobs, logprobs)
        assert torch.equal(rank_ranks, ranks)
    expected = token_id_logprobs.gather_logprobs(full_logits, tokens)
    assert logprobs.dtype == expected.logprobs.dtype
    assert ranks.dtype == expected.selected_token_ranks.dtype
    assert torch.equal(ranks, expected.selected_token_ranks)
    assert ranks[0] == 1 and ranks[1] == vocab and ranks[2] >= 2
    torch.testing.assert_close(logprobs, expected.logprobs, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_sampled_token_logprobs_compiled_matches_cpu(monkeypatch, dtype):
    """Compiled `sampled_token_logprobs` on a padded TPU shard matches CPU."""
    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_reduce", lambda x: x
    )
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda x, dim=-1: x,
    )
    vocab, shard_vocab, rows = 1800, 2048, 8
    gen = torch.Generator().manual_seed(0)
    shard_logits = (torch.randn(rows, shard_vocab, generator=gen) * 3.0).to(dtype)
    # Huge values in the 248 padded columns must be masked to -inf by
    # _prepare_shard_logits; also include a tie and a scattered -inf entry.
    shard_logits[:, vocab:] = 1e4
    shard_logits[:, 11] = shard_logits[:, 100]
    shard_logits[:, 500] = float("-inf")

    dummy_w = torch.zeros(shard_vocab, 1, dtype=dtype)
    cpu_shard = _HeadShard(dummy_w, start=0, tp_size=1, num_pad=shard_vocab - vocab)
    cpu_owner = _Owner(cpu_shard, vocab, scale=1.0, logits_as_input=True)
    tokens = torch.randint(0, vocab, (rows, 1), generator=gen, dtype=torch.int32)
    tokens[0] = shard_logits[0, :vocab].argmax()
    # Pick the minimum finite token in row 1 (excluding the -inf entry at 500).
    finite_row1 = torch.where(
        torch.isfinite(shard_logits[1, :vocab]),
        shard_logits[1, :vocab],
        torch.full((vocab,), float("inf"), dtype=dtype),
    )
    tokens[1] = finite_row1.argmin()
    tokens[2] = 11
    tokens[3] = vocab - 1

    cpu_lp, cpu_ranks = distributed_sampling_ops.sampled_token_logprobs(
        cpu_owner, shard_logits.clone(), tokens
    )
    assert cpu_ranks[0] == 1 and cpu_ranks[1] == vocab - 1 and cpu_ranks[2] >= 2

    tpu_shard = _HeadShard(dummy_w, start=0, tp_size=1, num_pad=shard_vocab - vocab).to(
        "tpu"
    )
    tpu_owner = _Owner(tpu_shard, vocab, scale=1.0, logits_as_input=True)
    compiled = torch.compile(
        lambda x, t: distributed_sampling_ops.sampled_token_logprobs(tpu_owner, x, t),
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    tpu_lp, tpu_ranks = compiled(shard_logits.to("tpu"), tokens.to("tpu"))
    assert torch.equal(tpu_ranks.cpu(), cpu_ranks)
    torch.testing.assert_close(tpu_lp.cpu(), cpu_lp, rtol=1e-4, atol=1e-4)


def test_sample_tokens_reports_logprobs_of_distributed_chunks():
    """A ``logprobs=0`` step gathers each distributed chunk's logprobs from its
    hidden states. The runner stub has no ``gather_sampled_token_logprobs`` or
    ``gather_logprobs``, so reading them off full logits would raise."""
    hidden = [torch.full((2, 8), 1.0), torch.full((4, 8), 2.0)]
    runner = _sample_tokens_runner(
        hidden,
        [2, 3],
        _sample_distributed=lambda h, _mode, start, _end, _gen: (
            torch.arange(start, start + h.shape[0]).unsqueeze(-1)
        ),
        gather_distributed_sampled_logprobs=lambda h, tokens: LogprobsTensors(
            logprob_token_ids=tokens.to(torch.int32),
            logprobs=-h[:, :1] - tokens,
            selected_token_ranks=tokens[:, 0].to(torch.int32) + 1,
        ),
    )
    runner.execute_model_state.distributed_sampling_modes = [
        Mode.TOPK_TOPP,
        Mode.SEARCH_TOPP,
    ]
    batch = runner.input_batch
    batch.all_greedy = False
    batch.max_num_logprobs = 0
    batch.num_logprobs = dict.fromkeys(batch.req_ids, 0)

    out = run_sample_tokens(runner)

    assert out.sampled_token_ids == [[0], [1], [2], [3], [4]]
    assert out.logprobs.logprob_token_ids.tolist() == [[0], [1], [2], [3], [4]]
    assert out.logprobs.logprobs.tolist() == [[-1.0], [-2.0], [-4.0], [-5.0], [-6.0]]
    assert out.logprobs.sampled_token_ranks.tolist() == [1, 2, 3, 4, 5]


def _spec_metadata(
    drafts: list[list[int]], padding_drafts: int = 1
) -> tuple[torch.Tensor, ...]:
    """Draft metadata of ``verify_spec_vocab_parallel``, in argument order.

    Request ``b`` owns ``len(drafts[b]) + 1`` consecutive hidden-state rows:
    one per draft, then its bonus row. ``padding_drafts`` slots with an
    out-of-range segment follow the drafts.
    """
    starts = np.cumsum([0] + [len(d) + 1 for d in drafts]).tolist()
    pad = [0] * padding_drafts
    slots = [(b, j) for b, d in enumerate(drafts) for j in range(len(d))]
    return (
        torch.tensor([t for d in drafts for t in d] + pad, dtype=torch.int32),
        torch.tensor([len(d) for d in drafts], dtype=torch.int32),
        torch.tensor([starts[b] + j for b, j in slots] + pad, dtype=torch.int32),
        torch.tensor(
            [starts[b] + len(d) for b, d in enumerate(drafts)], dtype=torch.int32
        ),
        torch.tensor([b for b, _ in slots] + [len(drafts)] * len(pad)),
        torch.tensor([j for _, j in slots] + pad, dtype=torch.int32),
    )


def _run_spec_verify(
    monkeypatch,
    full_logits: torch.Tensor,
    drafts: list[list[int]],
    tp_size: int,
    mode: Mode,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    *,
    max_draft_tokens: int,
    padding_drafts: int = 1,
    **kwargs,
) -> torch.Tensor:
    """Runs ``verify_spec_vocab_parallel`` on ``tp_size`` simulated TP ranks.

    The hidden-state rows of ``_spec_metadata`` are the rows of ``full_logits``
    [N, V]: each rank's head returns its slice of the selected rows as is.
    ``accept_u`` covers the padding slots too.

    Returns:
      The tokens every rank returns. [B, max_draft_tokens + 1]
    """
    num_rows, vocab = full_logits.shape
    shards = _shards(full_logits.T.contiguous(), tp_size, min_shard_rows=1)
    for shard in shards:
        # A matmul would turn -inf into NaN; the hidden state holds the row
        # to return.
        shard.quant_method = SimpleNamespace(
            apply=lambda layer, hidden, bias=None: layer.weight.T[hidden[:, 0].long()]
        )
    owners = [_Owner(shard, vocab) for shard in shards]
    hidden = torch.arange(num_rows, dtype=torch.float32).unsqueeze(-1)
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    width = distributed_sampling_ops.rng_width(mode, tp_size, shard_vocab)
    sample_u = torch.rand(
        (len(drafts), width), generator=torch.Generator().manual_seed(1)
    )
    tokens = _run_across_ranks(
        lambda rank: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[rank],
            hidden,
            *_spec_metadata(drafts, padding_drafts),
            max_draft_tokens,
            temperatures,
            top_k,
            top_p,
            accept_u,
            sample_u,
            mode=mode,
            **kwargs,
        ),
        tp_size,
        monkeypatch,
    )
    assert len(tokens) == tp_size
    for rank_tokens in tokens:
        assert rank_tokens.dtype == torch.int32
        assert torch.equal(rank_tokens, tokens[0])
    return tokens[0]


# Per mode, the (top_k, top_p) of four requests.
_SPEC_VERIFY_PARAMS = {
    Mode.TOPK_TOPP: ([5, 50, 3, 100], [0.9, 1.0, 1.0, 0.8]),
    Mode.PURE_TEMP: ([0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0]),
    Mode.SEARCH_TOPP: ([0, 0, 0, 0], [0.9, 0.6, 1.0, 0.8]),
    Mode.SEARCH_TOPK_TOPP: ([150, 0, 5, 120], [1.0, 0.9, 0.9, 0.8]),
}
_SPEC_MODES = pytest.mark.parametrize("mode", list(Mode))


@_TP_SIZES
@_DTYPES
@_SPEC_MODES
def test_spec_verify_accepts_like_the_full_vocab_rejection_sampler(
    monkeypatch, mode, dtype, tp_size
):
    """On the same accept draws, every request keeps the drafts that the
    full-vocabulary ``RejectionSampler`` keeps and then emits one token: the
    argmax on the greedy request, otherwise a token that the row of its first
    rejected draft (or its bonus row) keeps, never the rejected draft."""
    max_draft_tokens, greedy_request = 3, 2
    # Each draft's rank in the logit order of its row; None is a placeholder.
    draft_ranks = [[0, 0, 0], [0, 1, 400], [0, 0, 1], [0, None, 0], []]
    num_requests = len(draft_ranks)
    row_starts = np.cumsum([0] + [len(ranks) + 1 for ranks in draft_ranks])
    full_logits = _spread_logits(int(row_starts[-1]), dtype)
    by_rank = full_logits.argsort(dim=-1, descending=True)
    drafts = [
        [
            PLACEHOLDER_TOKEN_ID if rank is None else int(by_rank[start + j, rank])
            for j, rank in enumerate(ranks)
        ]
        for start, ranks in zip(row_starts, draft_ranks, strict=False)
    ]
    top_k, top_p = _SPEC_VERIFY_PARAMS[mode]
    temperatures = _column([1.0, 0.7, 0.0, 2.0, 1.0])
    top_k = _column([*top_k, top_k[0]], torch.int32)
    top_p = _column([*top_p, top_p[0]])
    md = _spec_metadata(drafts)
    num_slots = md[0].shape[0]
    accept_u = torch.rand(num_slots, generator=torch.Generator().manual_seed(3))

    tokens = _run_spec_verify(
        monkeypatch,
        full_logits,
        drafts,
        tp_size,
        mode,
        temperatures,
        top_k,
        top_p,
        accept_u,
        max_draft_tokens=max_draft_tokens,
    )

    draft_ids, num_draft_tokens, target_rows, _, segment_ids, group_indices = md
    request = segment_ids.clamp(max=num_requests - 1)
    bonus_marker = -7
    # The compiled sampler needs a TPU; its Python body runs anywhere.
    reference = inspect.unwrap(_random_rejection_sample_with_segment)(
        draft_ids,
        full_logits[target_rows],
        num_draft_tokens,
        torch.full((num_requests,), bonus_marker, dtype=torch.int32),
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures[request],
        top_k[request],
        top_p[request],
        accept_u,
        torch.rand(
            (num_slots, _SEARCH_VOCAB), generator=torch.Generator().manual_seed(4)
        ),
        None,
        False,
    )
    num_accepted = (reference != PLACEHOLDER_TOKEN_ID).sum(dim=-1, keepdim=True) - 1
    not_sampled = torch.arange(max_draft_tokens + 1).unsqueeze(0) != num_accepted
    assert torch.equal(tokens[not_sampled], reference[not_sampled])

    sampled = tokens.gather(1, num_accepted).squeeze(1).long()
    sampled_rows = torch.from_numpy(row_starts[:-1]) + num_accepted.squeeze(1)
    got_bonus = reference.gather(1, num_accepted).squeeze(1) == bonus_marker
    assert got_bonus[1:].tolist() == [False, False, False, True]
    assert num_accepted[greedy_request] == 2
    padded_drafts = torch.tensor(
        [d + [PLACEHOLDER_TOKEN_ID] * (max_draft_tokens + 1 - len(d)) for d in drafts]
    )
    assert (sampled != padded_drafts.gather(1, num_accepted).squeeze(1)).all()
    assert sampled[greedy_request] == full_logits[sampled_rows[greedy_request]].argmax()
    random_requests = [b for b in range(num_requests) if b != greedy_request]
    kept = _float32_oracle_support(
        full_logits[sampled_rows[random_requests]],
        temperatures[random_requests],
        top_k[random_requests],
        top_p[random_requests],
    )
    assert kept.gather(1, sampled[random_requests].unsqueeze(1)).all()


@_SPEC_MODES
def test_spec_verify_emits_the_target_distribution(monkeypatch, mode):
    """With one draft per request, always the most likely token of its row,
    the first emitted token follows the draft row's target distribution and
    the token after an accepted draft follows the bonus row's."""
    vocab, num_requests = 48, 2048
    gen = torch.Generator().manual_seed(11)
    pair = torch.stack([-0.5 * torch.randperm(vocab, generator=gen) for _ in range(2)])
    draft = int(pair[0].argmax())
    top_k, top_p = _SPEC_VERIFY_PARAMS[mode]
    top_k = torch.full((num_requests, 1), min(top_k[0], 20), dtype=torch.int32)
    top_p = torch.full((num_requests, 1), top_p[0])
    target = apply_top_k_top_p(pair.clone(), top_k[:2], top_p[:2]).softmax(dim=-1)

    tokens = _run_spec_verify(
        monkeypatch,
        pair.repeat(num_requests, 1),
        [[draft]] * num_requests,
        2,
        mode,
        torch.ones((num_requests, 1)),
        top_k,
        top_p,
        torch.rand(num_requests + 1, generator=gen),
        max_draft_tokens=1,
    )

    accepted = tokens[:, 1] != PLACEHOLDER_TOKEN_ID
    assert (tokens[accepted, 0] == draft).all()
    for row, emitted, max_tvd in (
        (0, tokens[:, 0], 0.05),
        (1, tokens[accepted, 1], 0.08),
    ):
        counts = torch.bincount(emitted.long(), minlength=vocab)
        assert counts[target[row] == 0].sum() == 0
        tvd = 0.5 * (counts / counts.sum() - target[row]).abs().sum()
        assert tvd < max_tvd, tvd


def _masked_row(vocab: int, finite: dict[int, float]) -> torch.Tensor:
    """A ``[vocab]`` row of ``-inf`` except the ``finite`` ``{token: logit}``."""
    row = torch.full((vocab,), float("-inf"))
    for token, logit in finite.items():
        row[token] = logit
    return row


@_DTYPES
@_SPEC_MODES
def test_spec_verify_masked_tied_and_non_finite_rows(monkeypatch, mode, dtype):
    """Rows with fewer finite tokens than ``top_k``, split over both shards
    of a 7-token vocabulary whose last shard ends in one padding column."""
    vocab = 7
    two = _masked_row(vocab, {1: 0.0, 5: 0.0})
    one = _masked_row(vocab, {2: 1.0})
    bonus = _masked_row(vocab, {3: 0.0, 6: 1.0})
    tie = _masked_row(vocab, {0: 1.0, 2: 4.0, 6: 4.0})
    pos_inf = _masked_row(vocab, {1: 3.0, 4: float("inf")})
    pos_inf_tie = _masked_row(vocab, {2: float("inf"), 6: float("inf")})
    overflow_hi = _masked_row(vocab, {1: 1e38, 6: 2e38})
    empty = _masked_row(vocab, {})
    # (rows, drafts, accept draws, temperature, expected tokens);
    # a set holds the tokens that a sampled position may take.
    requests = [
        # p(5) = 0.5 and p(2) = 1 accept; the bonus row is sampled.
        ([two, one, bonus], [5, 2], [0.4, 0.99], 1.0, [5, 2, {3, 6}]),
        # p(5) = 0.5 rejects, which leaves token 1 alone.
        ([two, one, bonus], [5, 2], [0.6, 0.0], 1.0, [1, -1, -1]),
        # A masked draft, the padding column, and an id beyond every shard.
        ([two, bonus], [0], [0.0], 1.0, [{1, 5}, -1, -1]),
        ([two, bonus], [7], [0.0], 1.0, [{1, 5}, -1, -1]),
        ([two, bonus], [100], [0.0], 1.0, [{1, 5}, -1, -1]),
        # Greedy: the lower id of a cross-shard tie is the argmax.
        ([tie, bonus], [6], [0.0], 0.0, [2, -1, -1]),
        ([tie, bonus], [2], [0.99], 0.0, [2, 6, -1]),
        # +inf, overflowed logits / T, and all -inf rows resolve to greedy.
        ([pos_inf, empty], [4], [0.99], 1.0, [4, 0, -1]),
        ([pos_inf, bonus], [1], [0.0], 1.0, [4, -1, -1]),
        ([pos_inf_tie, bonus], [6], [0.0], 1.0, [2, -1, -1]),
        ([overflow_hi, bonus], [0], [0.0], 1e-4, [6, -1, -1]),
        ([bonus], [], [], 1.0, [{3, 6}, -1, -1]),
    ]
    rows = [row for request in requests for row in request[0]]
    accept_u = [u for request in requests for u in request[2]]
    tokens = _run_spec_verify(
        monkeypatch,
        torch.stack(rows).to(dtype),
        [request[1] for request in requests],
        2,
        mode,
        _column([request[3] for request in requests]),
        torch.full((len(requests), 1), 5, dtype=torch.int32),
        torch.ones((len(requests), 1)),
        torch.tensor([*accept_u, 0.0]),
        max_draft_tokens=2,
    )
    for got, request in zip(tokens.tolist(), requests, strict=True):
        for token, allowed in zip(got, request[4], strict=True):
            allowed = allowed if isinstance(allowed, set) else {allowed}
            assert token in allowed, (got, request[4])


@_DTYPES
@_SPEC_MODES
def test_spec_verify_non_finite_synthetic_rejection_uses_greedy(
    monkeypatch, mode, dtype
):
    """Synthetically rejecting a +inf (or overflowed logits / T) draft with
    ``top_p == 1.0`` must fall back to greedy rather than sampling another
    finite token."""
    vocab = 7
    pos_inf = _masked_row(vocab, {1: 3.0, 4: float("inf")})
    overflow = _masked_row(vocab, {1: 1.0, 5: 1e38})
    bonus = _masked_row(vocab, {3: 0.0})
    tokens = _run_spec_verify(
        monkeypatch,
        torch.stack([pos_inf, bonus, overflow, bonus]).to(dtype),
        [[4], [5]],
        2,
        mode,
        _column([1.0, 1e-4]),
        torch.full((2, 1), 5, dtype=torch.int32),
        torch.ones((2, 1)),
        torch.full((3,), 0.5),
        max_draft_tokens=1,
        synthetic_conditional_rates=torch.tensor([0.0]),
        synthetic_mode=True,
    )
    assert tokens.tolist() == [[4, -1], [5, -1]]


@_SPEC_MODES
@pytest.mark.parametrize("padding_drafts", [0, 1])
def test_spec_verify_without_drafts_samples_each_bonus_row(
    monkeypatch, mode, padding_drafts
):
    """Covers both the T == 0 branch and a padding-only draft slot."""
    vocab = 7
    rows = [_masked_row(vocab, {3: 0.0}), _masked_row(vocab, {1: 0.0, 6: 0.0})]
    tokens = _run_spec_verify(
        monkeypatch,
        torch.stack(rows),
        [[], []],
        2,
        mode,
        _column([1.0, 1.0]),
        _column([5, 5], torch.int32),
        _column([1.0, 1.0]),
        torch.zeros(padding_drafts),
        max_draft_tokens=1,
        padding_drafts=padding_drafts,
    )
    assert tokens[:, 1].tolist() == [PLACEHOLDER_TOKEN_ID] * 2
    assert tokens[0, 0] == 3
    assert int(tokens[1, 0]) in (1, 6)


@_SPEC_MODES
def test_spec_verify_synthetic_rates_replace_the_accept_test(monkeypatch, mode):
    """Conditional rates [1, 0, 1] accept position 0 and reject position 1
    whatever the target probabilities. A placeholder draft is still rejected,
    and a rejected draft that held all the mass is emitted as the argmax."""
    vocab = 7
    likely = _masked_row(vocab, {1: 0.0, 5: 9.0})
    one = _masked_row(vocab, {2: 1.0})
    bonus = _masked_row(vocab, {3: 0.0})
    rows = [likely, likely, likely, bonus, one, bonus, likely, one, one, bonus]
    tokens = _run_spec_verify(
        monkeypatch,
        torch.stack(rows),
        [[5, 5, 5], [PLACEHOLDER_TOKEN_ID], [1, 2, 2]],
        2,
        mode,
        _column([1.0] * 3),
        _column([5] * 3, torch.int32),
        _column([1.0] * 3),
        torch.full((8,), 0.5),
        max_draft_tokens=3,
        synthetic_conditional_rates=torch.tensor([1.0, 0.0, 1.0]),
        synthetic_mode=True,
    )
    assert tokens.tolist() == [[5, 1, -1, -1], [2, -1, -1, -1], [1, 2, -1, -1]]


def test_spec_verify_synthetic_mode_requires_rates():
    with pytest.raises(ValueError, match="synthetic_conditional_rates"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            torch.nn.Module(),
            *[torch.zeros(0)] * 7,
            1,
            *[torch.zeros(0)] * 5,
            mode=Mode.PURE_TEMP,
            synthetic_mode=True,
        )


@pytest.mark.tpu_test
@_DTYPES
@_SPEC_MODES
@torch.inference_mode()
def test_spec_verify_compiled_matches_cpu(monkeypatch, device, mode, dtype):
    """Compiled on TPU, the last of two shards (one padding column) returns
    the tokens it returns on CPU; the collectives stand in a second rank with
    the same payload."""
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t, t], dim=dim),
    )
    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_reduce", lambda t: 2 * t
    )
    vocab, max_draft_tokens = 2001, 3
    draft_lens = [3, 2, 0, 3]
    num_rows = sum(n + 1 for n in draft_lens)
    gen = torch.Generator().manual_seed(0)
    # One-hot hidden states keep the LM-head matmul exact across CPU and TPU
    # MXU rounding so the comparison isolates the sampling ops.
    weight = (torch.randn(vocab, num_rows, generator=gen) * 3.0).to(dtype)
    shard = _shards(weight, 2, min_shard_rows=1)[1]
    owner = _Owner(shard, vocab)
    start = int(shard.org_vocab_start_index)
    hidden = torch.eye(num_rows, dtype=dtype)
    top_tokens = start + (hidden @ shard.weight.T)[:, : vocab - start].argmax(dim=-1)
    rows = iter(top_tokens.tolist())
    drafts = []
    for n in draft_lens:
        drafts.append([next(rows) for _ in range(n)])
        next(rows)
    drafts[1][1] = PLACEHOLDER_TOKEN_ID
    top_k, top_p = _SPEC_VERIFY_PARAMS[mode]
    width = distributed_sampling_ops.rng_width(mode, 2, shard.weight.shape[0])
    # TOPK_TOPP extracts candidates with sorted=False, so slot order differs
    # between CPU and TPU; a constant sample_u keeps the draw order-invariant
    # while still checking accept/reject, exclusion, collapse, and scatter.
    sample_u = (
        torch.full((len(drafts), width), 0.5)
        if mode is Mode.TOPK_TOPP
        else torch.rand((len(drafts), width), generator=gen).clamp(1e-4, 1.0 - 1e-4)
    )
    args = (
        hidden,
        *_spec_metadata(drafts),
        max_draft_tokens,
        _column([1.0, 0.7, 0.0, 2.0]),
        _column(top_k, torch.int32),
        _column(top_p),
        torch.rand(sum(draft_lens) + 1, generator=gen),
        sample_u,
    )

    def run(owner, *args):
        return distributed_sampling_ops.verify_spec_vocab_parallel(
            owner, *args, mode=mode
        )

    expected = run(owner, *args)
    assert (expected[:, 0] != PLACEHOLDER_TOKEN_ID).all()

    torch._dynamo.reset()
    shard.weight = shard.weight.to(device)
    tpu_args = [a.to(device) if isinstance(a, torch.Tensor) else a for a in args]
    got = tpu_compile(run)(owner.to(device), *tpu_args)
    assert torch.equal(got.cpu(), expected)


def _fake_dspark(*, probabilistic: bool) -> DSparkProposer:
    proposer = object.__new__(DSparkProposer)
    proposer.probabilistic = probabilistic
    return proposer


def test_spec_verify_chunk_eligible_excludes_probabilistic_and_custom_hook():
    class _CustomSampleHooks(ModelHooks):
        def sample_verify_chunk(self, runner, chunk):
            return None

    class _CustomLogitsHooks(ModelHooks):
        def verify_logits(self, *args, **kwargs):
            return None

    class _OtherHooks(ModelHooks):
        def on_load(self, runner):
            return None

    assert distributed_spec_verify.chunk_eligible(
        SimpleNamespace(drafter=None)  # type: ignore[arg-type]
    )
    assert distributed_spec_verify.chunk_eligible(
        SimpleNamespace(
            drafter=_fake_dspark(probabilistic=False),
            model_hooks=_OtherHooks(),
        )  # type: ignore[arg-type]
    )
    assert not distributed_spec_verify.chunk_eligible(
        SimpleNamespace(drafter=_fake_dspark(probabilistic=True))  # type: ignore[arg-type]
    )
    assert not distributed_spec_verify.chunk_eligible(
        SimpleNamespace(drafter=None, model_hooks=_CustomSampleHooks())  # type: ignore[arg-type]
    )
    assert not distributed_spec_verify.chunk_eligible(
        SimpleNamespace(drafter=None, model_hooks=_CustomLogitsHooks())  # type: ignore[arg-type]
    )


def test_select_verify_chunk_mode_excludes_topk_topp_and_greedy():
    ib, _ = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.8, top_k=64, top_p=0.95),
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=0.8, top_p=0.95),
        SamplingParams(temperature=0.8, top_k=200, top_p=0.95),
        vocab_size=512,
    )
    assert distributed_spec_verify.select_verify_chunk_mode(ib, 0, 0, 512) is None
    assert distributed_spec_verify.select_verify_chunk_mode(ib, 0, 1, 512) is None
    assert distributed_spec_verify.select_verify_chunk_mode(ib, 1, 2, 512) is None
    assert (
        distributed_spec_verify.select_verify_chunk_mode(ib, 2, 3, 512)
        is Mode.PURE_TEMP
    )
    assert (
        distributed_spec_verify.select_verify_chunk_mode(ib, 3, 4, 512)
        is Mode.SEARCH_TOPP
    )
    assert (
        distributed_spec_verify.select_verify_chunk_mode(ib, 4, 5, 512)
        is Mode.SEARCH_TOPK_TOPP
    )
    assert (
        distributed_spec_verify.select_verify_chunk_mode(ib, 1, 3, 512)
        is Mode.SEARCH_TOPK_TOPP
    )


def test_precompile_distributed_sampling_spec_verify_rounds_bucket(monkeypatch):
    """select_sample_hidden_states warms verify row buckets via
    ``_selected_logits_rows_for_tokens`` and ``_verify_logits_paddings`` when
    ``chunk_eligible`` is True, and passes empty verify paddings when False."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    shard = _shards(torch.zeros(512, 16), 2, min_shard_rows=256)[0]
    owner = distributed_sampling.resolve_head_owner(_Owner(shard, 512), False)
    seen_select_shapes: list[tuple[int, int]] = []
    seen_verify_paddings: list[list[int]] = []

    orig_rows_fn = tpu_runner._selected_logits_rows_for_tokens

    def _spy_rows(
        num_tokens: int,
        num_reqs_paddings: list[int],
        verify_paddings: list[int],
        max_num_reqs: int,
    ) -> list[int]:
        seen_verify_paddings.append(list(verify_paddings))
        return orig_rows_fn(
            num_tokens, num_reqs_paddings, verify_paddings, max_num_reqs
        )

    monkeypatch.setattr(tpu_runner, "_selected_logits_rows_for_tokens", _spy_rows)

    def _rec_select(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        seen_select_shapes.append((h.shape[0], idx.shape[0]))
        return h.index_select(0, idx)

    @contextlib.contextmanager
    def _timed(_name: str):
        with torch.no_grad():
            yield

    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        _mtp_prefill_only=False,
        drafter=None,
        pcp_manager=None,
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 16, logprobs_mode="processed_logprobs"
        ),
        structured_decoding_manager=SimpleNamespace(
            target_grammar_bitmask_cpu=torch.zeros((1024, 1))
        ),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[1, 128, 256, 512, 1024, 2048],
        num_reqs_paddings=[64, 128],
        max_num_reqs=128,
        _precompile_timed=_timed,
        select_sample_hidden_states=_rec_select,
        sample_distributed_topk_topp=lambda _h, _t, _k, _p, u: torch.zeros(
            (u.shape[0], 1), dtype=torch.int64
        ),
        sample_distributed_pure_temp=lambda _h, _t, u: torch.zeros(
            (u.shape[0], 1), dtype=torch.int64
        ),
        sample_distributed_cutoff_search=lambda _h, _t, _k, _p, u: torch.zeros(
            (u.shape[0], 1), dtype=torch.int64
        ),
    )
    runner._verify_logits_paddings = TPUModelRunner._verify_logits_paddings.__get__(
        runner
    )
    TPUModelRunner._precompile_distributed_sampling(runner)  # type: ignore[arg-type]
    # Verify bucket 1 is excluded; max_target_rows=1024 bounds verify paddings.
    assert seen_verify_paddings == [[128, 256, 512, 1024]] * 6
    assert len(seen_select_shapes) == len(set(seen_select_shapes))
    assert (1024, 1024) in seen_select_shapes
    assert (2048, 1024) in seen_select_shapes
    assert (2048, 2048) not in seen_select_shapes
    assert (128, 1) not in seen_select_shapes

    seen_select_shapes.clear()
    seen_verify_paddings.clear()
    runner._mtp_prefill_only = True
    TPUModelRunner._precompile_distributed_sampling(runner)  # type: ignore[arg-type]
    assert seen_verify_paddings == [[]] * 6
    assert (1024, 1024) not in seen_select_shapes
    assert (2048, 1024) not in seen_select_shapes

    seen_select_shapes.clear()
    seen_verify_paddings.clear()
    runner._mtp_prefill_only = False
    runner.drafter = _fake_dspark(probabilistic=True)
    TPUModelRunner._precompile_distributed_sampling(runner)  # type: ignore[arg-type]
    assert seen_verify_paddings == [[]] * 6
    assert (1024, 1024) not in seen_select_shapes
    assert (2048, 1024) not in seen_select_shapes


@pytest.mark.parametrize("synthetic_mode", [False, True])
def test_distributed_spec_verify_precompile_matches_serving_signatures(
    monkeypatch, synthetic_mode
):
    """Unrotated precompile tensor shapes, dtypes, and rng_width match serving."""
    monkeypatch.setattr(
        distributed_spec_verify, "synchronize_tensors", lambda *a, **k: None
    )
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")

    shard = _shards(torch.zeros(512, 16), 2, min_shard_rows=256)[0]
    owner = distributed_sampling.resolve_head_owner(_Owner(shard, 512), False)
    assert owner is not None
    tp_size, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owner)
    synth_rates = (
        torch.tensor([0.6, 0.5, 0.4], dtype=torch.float32) if synthetic_mode else None
    )

    recorded: list[tuple[tuple[tuple[int, ...], torch.dtype], ...]] = []
    recorded_meta: list[tuple[int, int, Mode, bool, bool]] = []

    def _rec_verify(
        h,
        draft_ids,
        draft_lens,
        target_idx,
        bonus_idx,
        seg_ids,
        grp_idx,
        max_k,
        temps,
        top_k,
        top_p,
        accept_u,
        sample_u,
        *,
        mode,
        synthetic_conditional_rates,
        synthetic_mode,
    ):
        sig = tuple(
            (tuple(t.shape), t.dtype)
            for t in (
                h,
                draft_ids,
                draft_lens,
                target_idx,
                bonus_idx,
                seg_ids,
                grp_idx,
                temps,
                top_k,
                top_p,
                accept_u,
                sample_u,
            )
        )
        recorded.append(sig)
        recorded_meta.append(
            (
                h.shape[0],
                draft_lens.shape[0],
                mode,
                synthetic_mode,
                synthetic_conditional_rates is synth_rates,
            )
        )
        return torch.full(
            (draft_lens.shape[0], max_k + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32
        )

    @contextlib.contextmanager
    def _timed(_name: str):
        with torch.no_grad():
            yield

    ib, _ = _make_batch(
        SamplingParams(temperature=0.8, top_k=32, top_p=0.95),
        SamplingParams(temperature=1.0),
    )
    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        rejection_sampler=SimpleNamespace(
            synthetic_mode=synthetic_mode,
            synthetic_conditional_rates=synth_rates,
        ),
        _mtp_prefill_only=False,
        drafter=None,
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 16, logprobs_mode="processed_logprobs"
        ),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[8, 16, 32],
        num_reqs_paddings=[2, 4],
        max_num_reqs=4,
        vocab_size=512,
        input_batch=ib,
        _registered_h2d_sources={},
        _unfenced_h2d_sources=[],
        _get_sampling_generator=lambda: None,
        _precompile_timed=_timed,
        verify_distributed_spec=_rec_verify,
    )
    runner._max_spec_verify_len = (
        lambda: TPUModelRunner._max_spec_verify_len(runner)  # type: ignore[arg-type]
    )
    runner._spec_verify_bucket_reachable = (
        lambda nt, nr: TPUModelRunner._spec_verify_bucket_reachable(
            runner,  # type: ignore[arg-type]
            nt,
            nr,
        )
    )
    runner._spec_verify_warm_pairs = (
        lambda: TPUModelRunner._spec_verify_warm_pairs(runner)  # type: ignore[arg-type]
    )
    runner._build_padded_sampling_params = lambda s, e, logits, temp_dtype=None: (
        TPUModelRunner._build_padded_sampling_params(
            runner,  # type: ignore[arg-type]
            s,
            e,
            logits,
            temp_dtype=temp_dtype,
        )
    )

    distributed_spec_verify.precompile(runner)  # type: ignore[arg-type]
    # Unrotated order even under TPU_PARALLEL_PRECOMPILE=1 and LOCAL_RANK=3.
    expected_pairs = [(8, 2), (8, 4), (16, 4)]
    expected_meta = [
        (nt, nr, m, synthetic_mode, True)
        for nt, nr in expected_pairs
        for m in distributed_spec_verify.VERIFY_MODES
    ]
    assert recorded_meta == expected_meta
    precompiled_sigs = {
        (meta[0], meta[1], meta[2]): sig for meta, sig in zip(recorded_meta, recorded)
    }

    # Serving hits the exact precompiled signature for every sharded verify mode.
    md = SpecDecodeMetadata(
        draft_token_ids=torch.zeros(8, dtype=torch.int32),
        draft_lengths=torch.tensor([2, 1], dtype=torch.int32),
        draft_lengths_cpu=np.array([2, 1], dtype=np.int32),
        target_logits_indices=torch.zeros(8, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(2, dtype=torch.int32),
        final_logits_indices=torch.zeros(8, dtype=torch.int32),
        segment_ids=torch.zeros(8, dtype=torch.int64),
        group_indices=torch.zeros(8, dtype=torch.int32),
    )
    hidden = torch.zeros((8, 16), dtype=torch.bfloat16)
    for chunk_mode in distributed_spec_verify.VERIFY_MODES:
        recorded.clear()
        recorded_meta.clear()
        distributed_spec_verify.sample_spec_verify(
            runner,  # type: ignore[arg-type]
            hidden,
            md,
            chunk_mode,
            0,
            2,
            None,
        )
        assert recorded_meta == [(8, 2, chunk_mode, synthetic_mode, True)]
        assert recorded[0] == precompiled_sigs[(8, 2, chunk_mode)]
        assert recorded[0][-1][0] == (
            2,
            distributed_sampling_ops.rng_width(chunk_mode, tp_size, shard_vocab),
        )

    # Guard early returns.
    class _CustomVerifyHooks(ModelHooks):
        def sample_verify_chunk(self, runner, chunk):
            return None

    recorded.clear()
    for field, val in (
        ("_mtp_prefill_only", True),
        ("speculative_config", None),
        ("_distributed_sampling_owner", None),
        ("drafter", _fake_dspark(probabilistic=True)),
        ("model_hooks", _CustomVerifyHooks()),
    ):
        had_attr = hasattr(runner, field)
        orig = getattr(runner, field, None)
        setattr(runner, field, val)
        distributed_spec_verify.precompile(runner)  # type: ignore[arg-type]
        if had_attr:
            setattr(runner, field, orig)
        else:
            delattr(runner, field)
    assert recorded == []


def test_runner_spec_verify_and_plain_chunks_dispatch_distributed(monkeypatch):
    """_sample_spec_verify_chunk and _sample_plain_chunk route distributed modes
    on speculative steps without invoking full-logits sampling."""
    calls: list[tuple[str, Mode, int, int]] = []

    monkeypatch.setattr(
        distributed_spec_verify,
        "sample_spec_verify",
        lambda _r, _h, _md, mode, s, e, _g: (
            calls.append(("spec", mode, s, e))
            or torch.full((e - s, 3), 9, dtype=torch.int32)
        ),
    )
    runner = SimpleNamespace(
        rejection_sampler=object(),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
        _stage_timing=SimpleNamespace(stage=lambda _name: contextlib.nullcontext()),
        _sample_distributed=lambda _h, mode, s, e, _g: (
            calls.append(("plain", mode, s, e))
            or torch.full((e - s, 1), 11, dtype=torch.int64)
        ),
    )
    md = SpecDecodeMetadata(
        draft_token_ids=torch.zeros(4, dtype=torch.int32),
        draft_lengths=torch.ones(2, dtype=torch.int32),
        draft_lengths_cpu=np.ones(2, dtype=np.int32),
        target_logits_indices=torch.zeros(4, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(2, dtype=torch.int32),
        final_logits_indices=torch.zeros(4, dtype=torch.int32),
        segment_ids=torch.zeros(4, dtype=torch.int64),
        group_indices=torch.zeros(4, dtype=torch.int32),
    )
    spec_out = TPUModelRunner._sample_spec_verify_chunk(
        runner,  # type: ignore[arg-type]
        torch.zeros((4, 8), dtype=torch.bfloat16),
        md,
        None,
        SimpleNamespace(),
        0,
        2,
        False,
        None,
        False,
        None,
        (),
        None,
        Mode.SEARCH_TOPP,
    )
    plain_out, _ = TPUModelRunner._sample_plain_chunk(
        runner,  # type: ignore[arg-type]
        torch.zeros((1, 8), dtype=torch.bfloat16),
        cur_start_idx=2,
        cur_end_idx=3,
        top_tokens=False,
        distributed_mode=Mode.PURE_TEMP,
        all_greedy=False,
        sampling_generator=None,
        grammar_output=None,
        scheduler_output=SimpleNamespace(),
        is_spec_step=True,
        min_toks={},
    )
    assert calls == [
        ("spec", Mode.SEARCH_TOPP, 0, 2),
        ("plain", Mode.PURE_TEMP, 2, 3),
    ]
    assert isinstance(spec_out, torch.Tensor)
    assert spec_out.shape == (2, 3)
    assert plain_out.shape == (1, 1)


@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "topk_candidate",
        "topk_mixed_step",
        "probabilistic_drafter",
        "logprobs_zero",
    ],
)
def test_runner_execute_model_and_sample_tokens_spec_verify_routing(monkeypatch, case):
    """Real TPUModelRunner.execute_model + sample_tokens on a two-chunk
    speculative step (chunk 0 with SpecDecodeMetadata, chunk 1 plain md=None).

    Verifies:
    - eligible (SEARCH_TOPP): chunk 0 uses distributed spec verify, chunk 1 uses
      distributed plain sampling.
    - topk_candidate (all sampled reqs 1 <= top_k <= 100 with candidate head):
      chunk 0 uses candidate verify, chunk 1 uses distributed plain sampling.
    - topk_mixed_step (TOPK_TOPP verify chunk on a mixed step where candidate
      width is None): chunk 0 falls back to full logits (never runs sharded
      distributed_spec_verify for TOPK_TOPP), chunk 1 uses distributed plain
      sampling.
    - probabilistic_drafter (chunk_eligible=False): chunk 0 falls back to full
      logits verify, chunk 1 still uses distributed plain sampling.
    - logprobs_zero (max_num_logprobs=0): chunk 0 falls back to full logits
      verify + full-logits logprobs, chunk 1 uses distributed plain sampling +
      gather_distributed_sampled_logprobs.
    """
    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import CandidateLogits
    from vllm_torchtpu.runner import candidate_sampling

    logprobs_val = 0 if case == "logprobs_zero" else None
    if case == "topk_candidate":
        params = (
            SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
            SamplingParams(temperature=0.8, top_k=32, top_p=0.95),
            SamplingParams(temperature=0.8, top_k=32, top_p=0.95),
        )
    elif case == "topk_mixed_step":
        params = (
            SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
            SamplingParams(temperature=0.8, top_k=32, top_p=0.95),
            SamplingParams(temperature=0.8, top_k=-1, top_p=1.0),
        )
    else:
        params = (
            SamplingParams(temperature=1.0, top_p=0.95, logprobs=logprobs_val),
            SamplingParams(temperature=0.8, top_p=0.9, logprobs=logprobs_val),
            SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, logprobs=logprobs_val),
        )
    ib, reqs = _make_batch(
        *params,
        max_num_logprobs=logprobs_val,
        vocab_size=128,
    )
    ib.num_tokens_no_spec = [1, 1, 1]
    ib.token_ids_cpu = np.zeros((3, 8), dtype=np.int32)
    ib.req_ids = ["r0", "r1", "r2"]
    for st in reqs.values():
        st.num_computed_tokens = 0
        st.num_tokens = 1
        st.output_token_ids = []

    shard = _shards(torch.zeros(128, 8), 2, min_shard_rows=128)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, 128), dp_lockstep=False
    )
    assert owner is not None

    md0 = SpecDecodeMetadata(
        draft_token_ids=torch.zeros(4, dtype=torch.int32),
        draft_lengths=torch.ones(2, dtype=torch.int32),
        draft_lengths_cpu=np.ones(2, dtype=np.int32),
        target_logits_indices=torch.tensor([0, 2, 0, 2], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([1, 3], dtype=torch.int32),
        final_logits_indices=torch.arange(4, dtype=torch.int32),
        segment_ids=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
    )

    calls: list[tuple[str, object]] = []
    select_calls: list[int] = []
    full_logits_calls: list[int] = []
    chunk_spans = [(0, 2, md0, 4), (2, 3, None, 1)]
    chunk_iter = iter(chunk_spans)

    def _prepare_inputs(_so, start_index, _num_decode, _num_windowed):
        s, e, md, n_logits = next(chunk_iter)
        assert s == start_index
        n = e - s
        empty = torch.empty(0, dtype=torch.int32)
        logits_idx = torch.arange(n_logits, dtype=torch.int64)
        return (None, logits_idx, n, n, e, empty, empty, md, None, None)

    monkeypatch.setattr(
        distributed_spec_verify,
        "sample_spec_verify",
        lambda _r, _h, _md, mode, s, e, _g: (
            calls.append(("spec_dist", (mode, s, e)))
            or torch.tensor([[9, 9, PLACEHOLDER_TOKEN_ID]] * (e - s), dtype=torch.int32)
        ),
    )
    monkeypatch.setattr(
        candidate_sampling,
        "chunk_logits",
        lambda _r, h, idx, width: CandidateLogits(
            torch.zeros((idx.shape[0], 64), dtype=torch.bfloat16), width
        ),
    )
    monkeypatch.setattr(
        candidate_sampling,
        "sample_verify_chunk",
        lambda _r, chunk, _md, s, e, _g, _mt: (
            calls.append(("spec_candidate", (chunk.width, s, e)))
            or torch.tensor([[8, 8, PLACEHOLDER_TOKEN_ID]] * (e - s), dtype=torch.int32)
        ),
    )
    monkeypatch.setattr(
        token_id_logprobs,
        "gather_chunk_logprobs",
        lambda _r, logits, tokens, **_kw: (
            calls.append(("full_logprobs", tuple(logits.shape)))
            or LogprobsTensors(
                logprob_token_ids=tokens.view(-1, 1).to(torch.int32),
                logprobs=torch.zeros((tokens.numel(), 1), dtype=torch.float32),
                selected_token_ranks=torch.zeros(tokens.numel(), dtype=torch.int32),
            )
        ),
    )

    class _FakeRejectionSampler:
        synthetic_mode = False
        synthetic_conditional_rates = None

        def __call__(self, *_a, **_kw):
            calls.append(("spec_full", (0, 2)))
            return torch.tensor([[5, 5, PLACEHOLDER_TOKEN_ID]] * 2, dtype=torch.int32)

    rejection_sampler = _FakeRejectionSampler()

    def _sample_chunk_logits(logits, *, cur_start_idx, cur_end_idx, **_kw):
        calls.append(("sample_chunk_logits", (cur_start_idx, cur_end_idx)))
        n = cur_end_idx - cur_start_idx
        return (
            torch.full((n, 1), 5, dtype=torch.int64),
            SimpleNamespace(
                temperatures=torch.ones((n, 1), dtype=torch.float32),
                top_k=torch.full((n, 1), 64, dtype=torch.int32),
                top_p=torch.full((n, 1), 0.95, dtype=torch.float32),
                topk_candidates=0,
            ),
        )

    head = candidate_sampling.CandidateHead(
        owner=owner, bounds=torch.tensor([0, 64], dtype=torch.int32)
    )
    runner = SimpleNamespace(
        model_adapter=None,
        _pp_handoff=None,
        _dp_step_other_decode=False,
        _thinking_budget=None,
        _trace_replay=None,
        _routed_experts=None,
        _pp_is_first=True,
        _pp_is_last=True,
        _pp_pending_scheduler_output=None,
        _pp_pending_kv_save_nan_check=None,
        execute_model_state=None,
        _update_states=lambda _so: None,
        model_config=SimpleNamespace(max_logprobs=5, logprobs_mode="raw_logprobs"),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        _mtp_prefill_only=False,
        drafter=(
            _fake_dspark(probabilistic=True)
            if case == "probabilistic_drafter"
            else None
        ),
        _reorder_batch_for_rpa=lambda _so: (0, 0),
        _count_input_chunks=lambda _so: (len(chunk_spans), 2),
        _dp_lockstep_enabled=lambda: False,
        _dp_coordinated_step=lambda *_a, **_kw: (None, len(chunk_spans)),
        _dp_local_prompt_logprob_rows=lambda _so: 0,
        _dp_step_prompt_logprob_rows=0,
        _dp_num_tokens_across_dp=lambda _n: None,
        supports_mm_inputs=False,
        phase_based_profiler=None,
        _is_async_drafter=False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=owner,
        _candidate_head=(
            head if case in ("eligible", "topk_candidate", "topk_mixed_step") else None
        ),
        vocab_size=128,
        _min_tokens=SimpleNamespace(any_in=lambda _idx: False),
        _min_tokens_batch_state=lambda: {},
        _repetition_penalty=SimpleNamespace(
            active=lambda _ib: False, begin_step=lambda _ib: False
        ),
        vllm_config=SimpleNamespace(),
        maybe_setup_kv_connector=lambda *_a, **_kw: None,
        input_batch=ib,
        requests=reqs,
        num_prompt_logprobs={},
        _run_dp_dummy_chunk=MagicMock(),
        query_start_loc_np=np.zeros(4, dtype=np.int32),
        position_ids=torch.zeros(4, dtype=torch.int32),
        _flush_mamba_state_seed_copies=lambda: None,
        _reset_read_offsets_for_new_requests=lambda *_a: None,
        input_ids=torch.zeros(4, dtype=torch.int32),
        _apply_async_token_substitution=lambda ids, *_a: ids,
        _record_input_staging_fence=lambda: None,
        _get_model_inputs=lambda ids, _mm: (ids, None),
        _token_padding_update=lambda _n: None,
        _pp_take_topk_indices=lambda *_a: None,
        mesh=None,
        _kv_cache_bundle=None,
        _stage_timing=MagicMock(),
        is_pooling_model=False,
        pcp_manager=None,
        select_sample_hidden_states=lambda h, idx: (
            select_calls.append(idx.shape[0]) or h.index_select(0, idx)
        ),
        _logits_at_dp_vocab_rows=lambda _h, idx: (
            full_logits_calls.append(idx.shape[0])
            or torch.zeros((idx.shape[0], 128), dtype=torch.float32)
        ),
        _sample_distributed=lambda h, mode, s, e, _g: (
            calls.append(("plain_dist", (mode, s, e)))
            or torch.full((h.shape[0], 1), 7, dtype=torch.int64)
        ),
        gather_distributed_sampled_logprobs=lambda h, tokens: (
            calls.append(("dist_logprobs", tuple(h.shape)))
            or LogprobsTensors(
                logprob_token_ids=tokens.to(torch.int32),
                logprobs=torch.zeros(tokens.shape, dtype=torch.float32),
                selected_token_ranks=torch.zeros(tokens.shape[0], dtype=torch.int32),
            )
        ),
        spec_gather_bonus_and_target_logits=lambda logits, b_idx, t_idx: (
            logits.index_select(0, b_idx),
            logits.index_select(0, t_idx),
        ),
        spec_logprob_row_tokens=lambda _nt, _bi, _dl, fi: torch.full(
            (fi.shape[0],), 5, dtype=torch.int32
        ),
        _sample_chunk_logits=_sample_chunk_logits,
        _sampler_applies_topk_topp=lambda: True,
        _gather_spec_draft_probs=lambda *_a: None,
        rejection_sampler=rejection_sampler,
        _two_slot_ckpts=False,
        _attn_metadata_builder_ctx=SimpleNamespace(
            mamba_state_indices=None,
            unified_mamba_state_indices=None,
            seq_lens=None,
            mamba_window_boundary=None,
        ),
        mamba_slot_read_offsets=None,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=2,
            method="ngram",
            use_eagle=lambda: False,
            use_eagle_block_drop=lambda: False,
        ),
        spec_decode_manager=SimpleNamespace(propose_draft_token_ids=lambda **_kw: None),
        _fence_spec_kv_under_token_copy=False,
        _is_dspark_pd_producer=False,
        _adaptive_verification=None,
        _get_sampling_generator=lambda: None,
        _update_mamba_slot_read_offsets=lambda *_a: None,
        _update_num_xla_graphs=lambda *_a: None,
        _prepare_inputs=_prepare_inputs,
        forward_model=MagicMock(
            side_effect=[(torch.zeros((4, 8)), None) for _ in chunk_spans]
        ),
    )
    runner._stage_timing.stage.return_value = contextlib.nullcontext()
    runner._stage_timing.take_samples.return_value = ([], [])
    for name in (
        "_any_decode",
        "_readmit_trimmed_drafts",
        "_greedy_top_tokens_this_step",
        "_distributed_sampling_step_eligible",
        "_candidate_sampling_step_width",
        "_finalize_hidden_states",
        "_maybe_select_logits_hidden_states",
        "_sample_plain_chunk",
        "_sample_spec_verify_chunk",
        "_plain_chunk_processors",
        "maybe_wait_for_kv_save",
        "get_finished_kv_transfers",
        "_build_kv_connector_output",
        "_sample_tokens_pp_intermediate_stage",
        "sample_tokens",
        "execute_model",
    ):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=5,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 2, "r1": 2, "r2": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
        scheduled_spec_decode_tokens={"r0": [1], "r1": [1]},
    )

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=False
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        runner.execute_model(scheduler_output)
        assert runner.execute_model_state is not None
        expected_plain_mode = (
            Mode.TOPK_TOPP if case == "topk_candidate" else Mode.PURE_TEMP
        )
        expected_modes = (
            [Mode.SEARCH_TOPP, expected_plain_mode]
            if case == "eligible"
            else [None, expected_plain_mode]
        )
        assert runner.execute_model_state.distributed_sampling_modes == expected_modes
        out = runner.sample_tokens(None)

    assert ("plain_dist", (expected_plain_mode, 2, 3)) in calls
    assert ("sample_chunk_logits", (2, 3)) not in calls
    if case == "eligible":
        assert select_calls == [4, 1]
        assert full_logits_calls == []
        assert calls == [
            ("spec_dist", (Mode.SEARCH_TOPP, 0, 2)),
            ("plain_dist", (Mode.PURE_TEMP, 2, 3)),
        ]
        assert head.counts.sharded_verify == 1
        assert head.counts.full_logits == 0
        assert out.sampled_token_ids == [[9, 9], [9, 9], [7]]
    elif case == "topk_candidate":
        assert select_calls == [1]
        assert full_logits_calls == []
        assert calls == [
            ("spec_candidate", (128, 0, 2)),
            ("plain_dist", (Mode.TOPK_TOPP, 2, 3)),
        ]
        assert head.counts.candidates[128] == 1
        assert head.counts.sharded_verify == 0
        assert head.counts.full_logits == 0
        assert out.sampled_token_ids == [[8, 8], [8, 8], [7]]
    elif case in ("topk_mixed_step", "probabilistic_drafter"):
        assert select_calls == [1]
        assert full_logits_calls == [4]
        assert ("spec_full", (0, 2)) in calls
        assert not any(tag == "spec_dist" for tag, _ in calls)
        if case == "topk_mixed_step":
            assert head.counts.full_logits == 1
            assert head.counts.sharded_verify == 0
        assert out.sampled_token_ids == [[5, 5], [5, 5], [7]]
    else:
        assert select_calls == [1]
        assert full_logits_calls == [4]
        assert ("spec_full", (0, 2)) in calls
        assert ("full_logprobs", (4, 128)) in calls
        assert ("dist_logprobs", (1, 8)) in calls
        assert not any(tag == "spec_dist" for tag, _ in calls)
        assert out.sampled_token_ids == [[5, 5], [5, 5], [7]]
