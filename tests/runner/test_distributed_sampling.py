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
import logging
import math
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import _host_copy_state
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.lora.layers import LogitsProcessorWithLoRA
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.layers.adapter.sample import (
    distributed_sampling as distributed_sampling_ops,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.runner import distributed_sampling, tpu_runner
from vllm_torchtpu.runner.model_adapters import ModelHooks
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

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
    ) -> None:
        super().__init__()
        shard_vocab = weight.shape[0]
        self.num_embeddings_per_partition = shard_vocab
        self.tp_size = tp_size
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

    monkeypatch.setattr(
        distributed_sampling_ops, "tensor_model_parallel_all_gather", lockstep_gather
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
    logits = torch.full((2, shard_vocab), -10.0, dtype=torch.float32)

    # Row 0: 16 top tokens all in the same mod-256 lane (7, 263, 519, ...).
    same_lane_ids = [7 + 256 * i for i in range(16)]
    for rank, idx in enumerate(same_lane_ids):
        logits[0, idx] = 20.0 - 0.1 * rank

    # Row 1: 100 top tokens packed contiguously at [0, 100) on one shard.
    contig_ids = list(range(100))
    for rank, idx in enumerate(contig_ids):
        logits[1, idx] = 20.0 - 0.05 * rank

    vals, ids = distributed_sampling_ops._extract_candidates(logits)
    assert vals.shape == (2, distributed_sampling_ops.CANDIDATES_PER_SHARD)
    assert set(same_lane_ids).issubset(set(ids[0].tolist()))
    assert set(contig_ids).issubset(set(ids[1].tolist()))


def test_take_columns_matches_gather():
    gen = torch.Generator().manual_seed(0)
    table = torch.randint(0, 243, (64, 128), generator=gen)
    cols = torch.randint(0, 128, (64, 128), generator=gen)
    got = distributed_sampling_ops._take_columns(table, cols)
    assert got.dtype == table.dtype
    assert torch.equal(got, torch.gather(table, 1, cols))


def _one_hot_gather(src: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """torch.gather as TPU computes it for a float operand: a -inf anywhere in
    the gathered row turns the row's outputs into NaN (0 x -inf)."""
    assert dim == 1 and src.dim() == 3
    one_hot = index[..., 0].unsqueeze(-1) == torch.arange(src.shape[1])
    return torch.einsum("bkn,bnc->bkc", one_hot.to(src.dtype), src)


def test_two_stage_extraction_keeps_inf_out_of_the_block_gather(monkeypatch):
    """A shard that is not a multiple of the stage-1 block (Qwen3.8 at TP32:
    248320 / 32 = 7760 columns) with masked vocab padding: the candidates stay
    exact under a gather that turns -inf into NaN."""
    shard_vocab, num_pad = 7760, 40
    gen = torch.Generator().manual_seed(0)
    logits = (3 * torch.randn((4, shard_vocab), generator=gen)).to(torch.bfloat16)
    logits = distributed_sampling_ops._mask_shard_padding(
        logits, torch.tensor(num_pad, dtype=torch.int32)
    )
    float_gather = torch.gather

    def gather(src, dim, index):
        if src.is_floating_point():
            return _one_hot_gather(src, dim, index)
        return float_gather(src, dim, index)

    monkeypatch.setattr(distributed_sampling_ops.torch, "gather", gather)
    vals, ids = distributed_sampling_ops._extract_candidates(logits)
    k = distributed_sampling_ops.CANDIDATES_PER_SHARD
    ref_vals = torch.topk(logits.float(), k, dim=-1).values
    assert torch.isfinite(vals.float()).all()
    assert torch.equal(torch.sort(vals.float(), dim=-1).values, ref_vals.flip(-1))
    assert torch.equal(logits.float().gather(1, ids.long()), vals.float())
    assert (ids < shard_vocab - num_pad).all()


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


@pytest.mark.parametrize(
    "tp_size, mode, top_k_val, top_p_val, max_kl, max_tvd",
    [
        (2, Mode.TOPK_TOPP, 32, 0.90, 0.005, 0.020),
        (4, Mode.TOPK_TOPP, 100, 0.90, 0.010, 0.030),
        (2, Mode.PURE_TEMP, -1, 1.0, 0.060, 0.075),
    ],
)
def test_statistical_kl_and_support_parity(
    monkeypatch, tp_size, mode, top_k_val, top_p_val, max_kl, max_tvd
):
    gen = torch.Generator().manual_seed(123 + tp_size)
    # Use shard_vocab > 4096 for TOPK_TOPP to exercise the two-stage block-max
    # + topk path; keep PURE_TEMP at 4096 so finite-sample KL bias (V / 2N)
    # stays small with 16k draws.
    vocab = 4096 if mode is Mode.PURE_TEMP else (9000 if tp_size == 2 else 17000)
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


def test_step_eligible_and_mixed_chunk_routing():
    ib_greedy, reqs_greedy = _make_batch(SamplingParams(temperature=0.0))
    assert not distributed_sampling.step_eligible(ib_greedy, reqs_greedy)

    grammar = SamplingParams(
        temperature=1.0, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )
    assert not distributed_sampling.step_eligible(*_make_batch(grammar))
    assert not distributed_sampling.step_eligible(
        *_make_batch(SamplingParams(temperature=1.0), max_num_logprobs=1)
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

    # Mixed TOPK_TOPP + PURE_TEMP (+ greedy) chunk -> Mode.MIXED (eligible!).
    ib_mixed, _ = _make_batch(
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.9, top_k=-1, top_p=1.0),
    )
    assert distributed_sampling.select_chunk_mode(ib_mixed, 0, 3, 100000) is Mode.MIXED

    # Pure top_p-only (top_k=-1, top_p=0.95) -> None (full-logits fallback).
    ib_p, reqs_p = _make_batch(SamplingParams(temperature=0.8, top_k=-1, top_p=0.95))
    assert distributed_sampling.step_eligible(ib_p, reqs_p)
    assert distributed_sampling.select_chunk_mode(ib_p, 0, 1, 100000) is None

    # A chunk mixing an eligible row with a top_p-only row falls back to None,
    # while separate chunks route individually.
    ib_mix_kp, _ = _make_batch(
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95),
    )
    assert distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 2, 100000) is None
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 1, 100000)
        is Mode.TOPK_TOPP
    )
    assert distributed_sampling.select_chunk_mode(ib_mix_kp, 1, 2, 100000) is None

    ib_wide, _ = _make_batch(SamplingParams(temperature=1.0, top_k=200, top_p=0.95))
    assert distributed_sampling.select_chunk_mode(ib_wide, 0, 1, 100000) is None


def test_runner_distributed_sampling_step_gating():
    """Step gating checks owner plus active logits-level features."""
    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = object()
    runner.vocab_size = 100000
    runner._min_tokens = SimpleNamespace(any_in=lambda _idx: False)
    runner._repetition_penalty = SimpleNamespace(active=lambda _ib: False)
    runner._thinking_budget = None

    ib_ok, reqs_ok = _make_batch(SamplingParams(temperature=1.0, top_k=32, top_p=0.95))
    runner.input_batch = ib_ok
    runner.requests = reqs_ok
    assert runner._distributed_sampling_step_eligible()

    # Preempted thinking-budget request not in input_batch does not block step.
    runner._thinking_budget = SimpleNamespace(requests={"preempted_req": 100})
    assert runner._distributed_sampling_step_eligible()

    # Active thinking-budget request in input_batch gates distributed sampling off.
    runner._thinking_budget = SimpleNamespace(requests={"r0": 100})
    assert not runner._distributed_sampling_step_eligible()
    runner._thinking_budget = None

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

    seen: dict[Mode, tuple[torch.Tensor, tuple[int, ...]]] = {}

    def record(m: Mode, tok_val: int):
        def fn(*args):
            seen[m] = (args[1], tuple(args[-1].shape))
            return torch.full((args[0].shape[0], 1), tok_val, dtype=torch.int64)

        return fn

    runner.sample_distributed_topk_topp = record(Mode.TOPK_TOPP, 11)
    runner.sample_distributed_pure_temp = record(Mode.PURE_TEMP, 22)
    runner.select_mixed_distributed_tokens = lambda tk, topk_t, pure_t: torch.where(
        tk > 0, topk_t, pure_t
    )
    out = runner._sample_distributed(
        torch.zeros((4, 8), dtype=torch.bfloat16), mode, 0, 2, None
    )
    if mode is Mode.MIXED:
        assert set(seen) == {Mode.TOPK_TOPP, Mode.PURE_TEMP}
        assert out[:2, 0].tolist() == [11, 22]
        for sub_mode in (Mode.TOPK_TOPP, Mode.PURE_TEMP):
            temps, u_shape = seen[sub_mode]
            assert temps.dtype == torch.float32
            assert u_shape == (
                4,
                distributed_sampling_ops.rng_width(sub_mode, 2, 4096),
            )
    else:
        temps, u_shape = seen[mode]
        assert temps.dtype == torch.float32
        torch.testing.assert_close(
            temps[:2, 0], torch.tensor([0.7, 0.3], dtype=torch.float32), rtol=0, atol=0
        )
        assert u_shape == (4, distributed_sampling_ops.rng_width(mode, 2, 4096))


@pytest.mark.parametrize("preselected_hidden", [False, True])
def test_runner_execute_model_and_sample_tokens_with_distributed_owner(
    preselected_hidden,
):
    """Real TPUModelRunner.execute_model + sample_tokens with an active owner:
    per-chunk modes route eligible chunks through hidden states and fallback
    chunks through full logits."""
    # Chunk 0: req 0 (TOPK_TOPP); Chunk 1: req 1,2 (MIXED); Chunk 2: req 3 (top_p-only).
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
    full_selected_calls: list[int] = []
    full_from_hidden_calls: list[int] = []
    dist_sample_calls: list[tuple[Mode, int, int]] = []
    full_sample_calls: list[tuple[int, int]] = []

    chunk_spans = [(0, 1), (1, 3), (3, 4)]
    chunk_iter = iter(chunk_spans)

    def _prepare_inputs(_so, start_index, _num_decode, _num_windowed):
        s, e = next(chunk_iter)
        assert s == start_index
        n = e - s
        empty = torch.empty(0, dtype=torch.int32)
        return (
            None,
            torch.arange(n, dtype=torch.int64),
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
        _routed_experts=None,
        _pp_is_first=True,
        _pp_is_last=True,
        _pp_pending_scheduler_output=None,
        _pp_pending_kv_save_nan_check=None,
        execute_model_state=None,
        _update_states=lambda _so: None,
        scheduler_config=SimpleNamespace(async_scheduling=False),
        _mtp_prefill_only=False,
        _reorder_batch_for_rpa=lambda _so: (0, 0),
        _count_input_chunks=lambda _so: (len(chunk_spans), 2),
        _dp_coordinated_step=lambda *_a, **_kw: (None, len(chunk_spans)),
        _dp_local_prompt_logprob_rows=lambda _so: 0,
        _dp_step_prompt_logprob_rows=0,
        _dp_num_tokens_across_dp=lambda _n: None,
        supports_mm_inputs=False,
        phase_based_profiler=None,
        _is_async_drafter=False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=owner,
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
        _last_sequence_layout_plan=None,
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
        sequence_layout_planner=SimpleNamespace(
            maybe_select_logits_hidden_states=(
                (lambda hs, _plan, idx: hs.index_select(0, idx))
                if preselected_hidden
                else (lambda _hs, _plan, _idx: None)
            ),
            finalize_hidden_states=lambda hs, _plan: hs,
        ),
        select_sample_hidden_states=lambda h, idx: (
            select_calls.append(idx.shape[0]) or h.index_select(0, idx)
        ),
        _logits_at_dp_vocab_rows=lambda h, idx: (
            full_selected_calls.append(idx.shape[0]) or torch.zeros((idx.shape[0], 128))
        ),
        compute_logits_from_hidden_states=lambda h: (
            full_from_hidden_calls.append(h.shape[0]) or torch.zeros((h.shape[0], 128))
        ),
        _sample_distributed=lambda h, mode, s, e, _g: (
            dist_sample_calls.append((mode, s, e))
            or torch.full((h.shape[0], 1), 7, dtype=torch.int64)
        ),
        _sample_chunk_logits=lambda logits, cur_start_idx, cur_end_idx, **_kw: (
            full_sample_calls.append((cur_start_idx, cur_end_idx))
            or (torch.full((logits.shape[0], 1), 11, dtype=torch.int64), None)
        ),
        _attn_metadata_builder_ctx=SimpleNamespace(
            mamba_state_indices=None, unified_mamba_state_indices=None, seq_lens=None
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
        "_finalize_hidden_states",
        "_maybe_select_logits_hidden_states",
        "_sample_plain_chunk",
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
            Mode.MIXED,
            None,
        ]
        out = runner.sample_tokens(None)

    if preselected_hidden:
        assert select_calls == []
        assert full_selected_calls == []
        assert full_from_hidden_calls == [1]
    else:
        assert select_calls == [1, 2]
        assert full_selected_calls == [1]
        assert full_from_hidden_calls == []
    assert dist_sample_calls == [(Mode.TOPK_TOPP, 0, 1), (Mode.MIXED, 1, 3)]
    assert full_sample_calls == [(3, 4)]
    assert out.sampled_token_ids == [[7], [7], [7], [11]]


def test_log_step_path_skips_synthetic_warmup_and_logs_once():
    with _capture_vllm_logs(logging.INFO) as records:
        distributed_sampling.log_step_path(Mode.TOPK_TOPP, ["__warmup_0__", None])
        assert records == []
        for mode in (Mode.TOPK_TOPP, Mode.TOPK_TOPP, Mode.PURE_TEMP, Mode.MIXED):
            distributed_sampling.log_step_path(mode, ["__warmup_0__", "req-1"])
    assert [r.getMessage() for r in records] == [
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=topk_topp",
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=pure_temp",
        f"{VOCAB_PARALLEL_SAMPLING_KEY}: step took mode=mixed",
    ]


def test_precompile_distributed_sampling_warms_all_subgraphs(monkeypatch):
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    shard = _shards(torch.zeros(512, 16), 2, min_shard_rows=256)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, 512), dp_lockstep=False
    )
    select_grad_modes: list[bool] = []
    seen_u: list[torch.Tensor] = []
    seen_temp_dtypes: list[torch.dtype] = []
    mixed_calls: list[int] = []

    def _rec_select(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        select_grad_modes.append(torch.is_grad_enabled())
        return h.index_select(0, idx)

    def _rec_sample(temps: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        seen_temp_dtypes.append(temps.dtype)
        seen_u.append(u)
        return torch.zeros((u.shape[0], 1), dtype=torch.int64)

    @contextlib.contextmanager
    def _timed(_name: str):
        with torch.no_grad():
            yield

    runner = SimpleNamespace(
        _distributed_sampling_owner=owner,
        get_pcp_planner=lambda: SimpleNamespace(
            uses_selected_logits_hidden_states=False
        ),
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[8, 16],
        num_reqs_paddings=[4, 8],
        max_num_reqs=8,
        _precompile_timed=_timed,
        select_sample_hidden_states=_rec_select,
        sample_distributed_topk_topp=lambda _h, t, _k, _p, u: _rec_sample(t, u),
        sample_distributed_pure_temp=lambda _h, t, u: _rec_sample(t, u),
        select_mixed_distributed_tokens=lambda tk, a, b: (
            mixed_calls.append(tk.shape[0]) or torch.where(tk > 0, a, b)
        ),
    )
    TPUModelRunner._precompile_distributed_sampling(runner)
    assert select_grad_modes and not any(select_grad_modes)
    assert seen_temp_dtypes == [torch.float32] * 4
    assert len(seen_u) == 4
    assert len({id(t) for t in seen_u}) == 4
    assert mixed_calls == [4, 8]


@pytest.mark.parametrize("tp_size", [2, 8])
def test_spmd_compile_graph_symmetry_across_tp_ranks(monkeypatch, tp_size):
    """Compiled graphs must be rank-symmetric across TP=2 and TP=8 (no rank ints)."""
    monkeypatch.setattr(
        distributed_sampling_ops,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t] * tp_size, dim=dim),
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


def _verify_case(vocab: int, gen: torch.Generator, full: torch.Tensor):
    """Three requests with 3, 2 and 3 drafts over ``full`` [10, vocab] target
    logits (8 target rows, padded to 10, the padding in a 4th request slot);
    the second request is greedy. Drafts mix each row's argmax, its second
    token and a random token, plus one placeholder."""
    segment_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3], dtype=torch.int64)
    ranked = torch.argsort(full, dim=-1, descending=True)
    draft = torch.randint(0, vocab, (10,), generator=gen, dtype=torch.int32)
    draft[::3] = ranked[::3, 0].to(torch.int32)
    draft[1::3] = ranked[1::3, 1].to(torch.int32)
    draft[4] = -1
    req_temps = torch.tensor([[0.7], [0.0], [1.0], [1.0]], dtype=torch.float32)
    req_top_k = torch.tensor([[5], [0], [20], [0]], dtype=torch.int32)
    req_top_p = torch.tensor([[0.9], [1.0], [0.95], [1.0]], dtype=torch.float32)
    request = segment_ids.clamp(max=3)
    return SimpleNamespace(
        num_draft=torch.tensor([3, 2, 3, 0], dtype=torch.int32),
        segment_ids=segment_ids,
        group_indices=torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 0, 0], dtype=torch.int32),
        draft=draft,
        req_temps=req_temps,
        req_top_k=req_top_k,
        req_top_p=req_top_p,
        temps=req_temps[request],
        top_k=req_top_k[request],
        top_p=req_top_p[request],
    )


@pytest.mark.parametrize("seed", range(16))
def test_candidate_rejection_matches_vocab_wide_sampler_on_full_candidates(seed):
    """With every token a candidate and the same draws, the candidate verify
    returns the vocab-wide rejection sampler's tokens."""
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    vocab = 64
    gen = torch.Generator().manual_seed(seed)
    logits = (2 * torch.randn((10, vocab), generator=gen)).to(torch.bfloat16).float()
    c = _verify_case(vocab, gen, logits)
    bonus = torch.tensor([11, 12, 13, 0], dtype=torch.int64)
    accept_u = torch.rand((10,), generator=gen)
    recover_u = torch.rand((10, vocab), generator=gen)
    vocab_wide = getattr(
        rs._random_rejection_sample_with_segment,
        "__wrapped__",
        rs._random_rejection_sample_with_segment,
    )
    expected = vocab_wide(
        c.draft, logits, c.num_draft, bonus, c.segment_ids, c.group_indices,
        3, c.temps, c.top_k, c.top_p, accept_u, recover_u, None, False,
    )  # fmt: skip
    ids = torch.arange(vocab, dtype=torch.int32).expand(10, vocab)
    got = rs.random_rejection_sample_from_candidates(
        c.draft, logits, ids, torch.argmax(logits, dim=-1), c.num_draft,
        bonus, c.segment_ids, c.group_indices, 3, c.temps, c.top_k, c.top_p,
        accept_u, recover_u,
    )  # fmt: skip
    assert torch.equal(got, expected)


def _shard_owners(vocab: int, hidden: int, tp_size: int, gen: torch.Generator):
    weight = torch.randn((vocab, hidden), generator=gen)
    shards = _shards(weight, tp_size)
    return weight, [_Owner(shards[r], vocab) for r in range(tp_size)]


@pytest.mark.parametrize("seed", range(8))
def test_spec_verify_from_shards_matches_vocab_wide_decisions(seed, monkeypatch):
    """Across TP ranks, every rank returns the same verify output; accept
    decisions and greedy rows follow the vocab-wide p, and every recovered or
    bonus token is one its row's top-k/top-p keeps."""
    vocab, hidden, tp_size = 512, 16, 2
    gen = torch.Generator().manual_seed(seed)
    weight, owners = _shard_owners(vocab, hidden, tp_size, gen)
    hidden_states = torch.randn((10, hidden), generator=gen)
    full = hidden_states @ weight.T
    c = _verify_case(vocab, gen, full)
    bonus_rows = torch.tensor([3, 6, 9, 0], dtype=torch.int32)
    width = distributed_sampling_ops.verify_candidate_width(tp_size, vocab // tp_size)
    u = torch.rand((4 + 10, width + 1), generator=gen)

    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.spec_verify_topk_topp(
            owners[r],
            hidden_states,
            bonus_rows,
            torch.arange(10, dtype=torch.int32),
            c.draft,
            c.num_draft,
            c.segment_ids,
            c.group_indices,
            3,
            c.req_temps,
            c.req_top_k,
            c.req_top_p,
            u,
        ),  # fmt: skip
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs[0], outs[1])
    out = outs[0]
    assert out.shape == (4, 4)

    keeps = apply_top_k_top_p(full / (c.temps + 1e-9), c.top_k, c.top_p) > -1e11
    probs = torch.softmax(
        apply_top_k_top_p(full / (c.temps + 1e-9), c.top_k, c.top_p), dim=-1
    )
    argmax = torch.argmax(full, dim=-1)
    for req, (start, n) in enumerate([(0, 3), (3, 2), (5, 3)]):
        greedy = float(c.req_temps[req]) == 0.0
        accepted = 0
        for t in range(start, start + n):
            d = int(c.draft[t])
            if greedy:
                ok = d == int(argmax[t])
            else:
                ok = d >= 0 and float(u[4 + t, width]) < float(probs[t, d])
            if not ok:
                break
            accepted += 1
        assert (
            out[req, :accepted].tolist() == c.draft[start : start + accepted].tolist()
        )
        tok = int(out[req, accepted])
        row = start + accepted if accepted < n else int(bonus_rows[req])
        if greedy:
            assert tok == int(argmax[row])
        elif accepted < n:
            assert bool(keeps[row, tok]) and tok != int(c.draft[row])
        else:
            bonus_keep = apply_top_k_top_p(
                full[row : row + 1] / c.req_temps[req],
                c.req_top_k[req : req + 1],
                c.req_top_p[req : req + 1],
            )
            assert bool(bonus_keep[0, tok] > -1e11)
        assert (out[req, accepted + 1 :] == -1).all()


def test_spec_verify_from_shards_samples_bonus_and_recovery_from_p(monkeypatch):
    """Bonus tokens (no drafts) and recovered tokens (a draft p rejects) follow
    the vocab-wide top-k/top-p distribution of their own request's row."""
    vocab, hidden, tp_size, reqs = 512, 16, 2, 4096
    gen = torch.Generator().manual_seed(11)
    weight, owners = _shard_owners(vocab, hidden, tp_size, gen)
    row = torch.randn((1, hidden), generator=gen)
    full = (row @ weight.T)[0]
    temp, top_k, top_p = 0.8, 20, 0.9
    p = torch.softmax(
        apply_top_k_top_p(
            (full / temp).view(1, -1),
            torch.tensor([[top_k]]),
            torch.tensor([[top_p]]),
        ),
        dim=-1,
    )[0]
    # Request i's verify rows are hidden rows 2i (one draft) and 2i + 1
    # (bonus); even requests draft no token, odd ones draft the argmax and
    # are always rejected (accept u = 1).
    draft_id = int(torch.argmax(full))
    hidden_states = row.expand(2 * reqs, hidden).contiguous()
    num_draft = torch.tensor([i % 2 for i in range(reqs)], dtype=torch.int32)
    segment_ids = torch.repeat_interleave(torch.arange(reqs), num_draft)
    pad = 2 * reqs - segment_ids.shape[0]
    segment_ids = torch.cat([segment_ids, torch.full((pad,), reqs)])
    target_rows = torch.cat(
        [torch.arange(1, reqs, 2) * 2, torch.zeros(pad, dtype=torch.int64)]
    ).to(torch.int32)
    width = distributed_sampling_ops.verify_candidate_width(tp_size, vocab // tp_size)
    u = torch.rand((reqs + 2 * reqs, width + 1), generator=gen)
    u[reqs:, width] = 1.0
    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.spec_verify_topk_topp(
            owners[r],
            hidden_states,
            (torch.arange(reqs) * 2 + 1).to(torch.int32),
            target_rows,
            torch.full((2 * reqs,), draft_id, dtype=torch.int32),
            num_draft,
            segment_ids,
            torch.zeros(2 * reqs, dtype=torch.int32),
            1,
            torch.full((reqs, 1), temp),
            torch.full((reqs, 1), top_k, dtype=torch.int32),
            torch.full((reqs, 1), top_p),
            u,
        ),  # fmt: skip
        tp_size,
        monkeypatch,
    )
    out = outs[0]
    bonus = out[0::2, 0]
    recovered = out[1::2, 0]
    assert (recovered != draft_id).all()
    q = p.clone()
    q[draft_id] = 0
    q = q / q.sum()
    for tokens, dist in ((bonus, p), (recovered, q)):
        freq = torch.bincount(tokens.to(torch.int64), minlength=vocab).float()
        tv = 0.5 * (freq / freq.sum() - dist).abs().sum()
        assert tv < 0.06, float(tv)


@pytest.mark.parametrize("rows", [64, 128])
def test_keep_top_candidates_merges_bf16_shards_exactly(rows):
    """The merge keeps the shard logits' dtype and returns the float32
    merge's candidates, sorted descending. CPU's topk may order and cut bf16
    ties differently from TPU, so ids are compared as a set, above the
    128th value."""
    gen = torch.Generator().manual_seed(rows)
    logits = (torch.randn((rows, 32 * 128), generator=gen) * 2 + 12).bfloat16()
    ids = torch.randperm(248320, generator=gen)[: 32 * 128].int().expand(rows, -1)
    values, kept = distributed_sampling_ops._keep_top_candidates(logits, ids, 128)
    cols = torch.sort(logits.float(), dim=-1, descending=True, stable=True).indices
    expected_values = torch.gather(logits.float(), -1, cols[:, :128])
    assert values.dtype == torch.float32
    assert torch.equal(values, expected_values)
    above = values > values[:, -1:]
    expected_ids = torch.gather(ids, -1, cols[:, :128])
    for row in range(rows):
        assert set(kept[row][above[row]].tolist()) == set(
            expected_ids[row][above[row]].tolist()
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shard_vocab", [100, 4000, 4200])
def test_gathered_candidates_carry_every_shards_candidates(
    dtype, shard_vocab, monkeypatch
):
    """The all-gather payload (one word per candidate for 16-bit logits, a
    value and an id word otherwise) delivers each shard's exact candidates
    with global ids, in rank order, and the greedy tokens."""
    hidden, tp_size, rows = 16, 4, 64
    vocab = tp_size * shard_vocab - 7  # vocab padding on the last shard
    gen = torch.Generator().manual_seed(shard_vocab)
    weight = torch.randn((vocab, hidden), generator=gen).to(dtype)
    shards = _shards(weight, tp_size, min_shard_rows=1)
    owners = [_Owner(shards[r], vocab) for r in range(tp_size)]
    hidden_states = torch.randn((rows, hidden), generator=gen).to(dtype)

    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops._gathered_candidates(
            owners[r], hidden_states
        ),
        tp_size,
        monkeypatch,
    )
    all_logits, all_ids, greedy = outs[0]
    expected_logits, expected_ids = [], []
    for owner in owners:
        logits, start, _, _ = distributed_sampling_ops._prepare_shard_logits(
            owner, hidden_states
        )
        vals, ids = distributed_sampling_ops._extract_candidates(logits)
        expected_logits.append(vals)
        expected_ids.append(ids + start)
    assert all_logits.dtype == dtype
    assert torch.equal(all_logits, torch.cat(expected_logits, dim=-1))
    assert torch.equal(all_ids, torch.cat(expected_ids, dim=-1))
    full = (hidden_states @ weight.T).float()
    assert torch.equal(full.gather(1, greedy).view(-1), full.max(dim=-1).values)


def _reference_spec_verify(owner, hidden_states, bonus_rows, target_rows, c, u):
    """`spec_verify_topk_topp` as float32 candidates in XLA TopK's order
    (value descending, ties lower column first) masked by the bisection."""
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    all_logits, all_ids, greedy = distributed_sampling_ops._gathered_candidates(
        owner, hidden_states
    )
    all_logits = all_logits.float()
    cols = torch.sort(all_logits, dim=-1, descending=True, stable=True).indices
    cols = cols[:, : distributed_sampling_ops.CANDIDATES_PER_SHARD]
    all_logits = torch.gather(all_logits, -1, cols)
    all_ids = torch.gather(all_ids, -1, cols)
    num_reqs, width = bonus_rows.shape[0], all_logits.shape[-1]
    bonus = distributed_sampling_ops._sample_candidates(
        all_logits[bonus_rows], all_ids[bonus_rows], greedy[bonus_rows],
        c.req_temps, c.req_top_k, c.req_top_p, u[:num_reqs, :width],
    ).view(-1)  # fmt: skip
    request = c.segment_ids.clamp(min=0, max=num_reqs - 1)
    return rs.random_rejection_sample_from_candidates(
        c.draft, all_logits[target_rows], all_ids[target_rows],
        greedy[target_rows].view(-1), c.num_draft, bonus, c.segment_ids,
        c.group_indices, 3, c.req_temps[request], c.req_top_k[request],
        c.req_top_p[request], u[num_reqs:, width], u[num_reqs:, :width],
    )  # fmt: skip


def _bucket_case(rows: int, vocab: int, full: torch.Tensor, gen: torch.Generator):
    """A ``rows``-row verify bucket: rows // 4 request slots of 3 drafts and
    a bonus row each, the last quarter of them padding (no drafts)."""
    num_reqs = rows // 4
    live = num_reqs - num_reqs // 4
    num_draft = torch.tensor([3] * live + [0] * (num_reqs - live), dtype=torch.int32)
    segment_ids = torch.full((rows,), num_reqs, dtype=torch.int64)
    segment_ids[: 3 * live] = torch.arange(live).repeat_interleave(3)
    group_indices = torch.zeros(rows, dtype=torch.int32)
    group_indices[: 3 * live] = torch.arange(3).repeat(live).to(torch.int32)
    target_rows = torch.zeros(rows, dtype=torch.int32)
    target_rows[: 3 * live] = (
        4 * torch.arange(live).repeat_interleave(3) + torch.arange(3).repeat(live)
    ).to(torch.int32)
    bonus_rows = (4 * torch.arange(num_reqs) + 3).to(torch.int32)
    ranked = torch.argsort(full[target_rows.long()], dim=-1, descending=True)
    draft = torch.randint(0, vocab, (rows,), generator=gen, dtype=torch.int32)
    pick = torch.randint(0, 4, (rows,), generator=gen)
    draft = torch.where(pick == 0, ranked[:, 0].to(torch.int32), draft)
    draft = torch.where(pick == 1, ranked[:, 1].to(torch.int32), draft)
    draft = torch.where(pick == 2, ranked[:, 2].to(torch.int32), draft)
    draft[3 * live :] = -1
    req_temps = torch.tensor([1.0, 1.0, 0.0, 0.7] * num_reqs)[:num_reqs, None]
    req_top_k = torch.tensor([20, 20, 0, 5] * num_reqs, dtype=torch.int32)
    req_top_p = torch.tensor([0.95, 0.95, 1.0, 1.0] * num_reqs)
    return SimpleNamespace(
        num_draft=num_draft,
        segment_ids=segment_ids,
        group_indices=group_indices,
        draft=draft,
        target_rows=target_rows,
        bonus_rows=bonus_rows,
        req_temps=req_temps,
        req_top_k=req_top_k[:num_reqs, None],
        req_top_p=req_top_p[:num_reqs, None],
    )


@pytest.mark.parametrize("candidates", [64, 128])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("rows", [64, 128])
def test_spec_verify_from_shards_matches_float32_bisection_path(
    seed, rows, candidates, monkeypatch
):
    """Shards past the two-stage threshold (4,200 columns): the verify output,
    at either per-shard candidate count for top_k <= 32, equals the float32
    merge of 128 candidates per shard + bisection masks on the same
    uniforms."""
    vocab, hidden, tp_size = 4 * 4200, 16, 4
    gen = torch.Generator().manual_seed(seed)
    weight, owners = _shard_owners(vocab, hidden, tp_size, gen)
    hidden_states = torch.randn((rows, hidden), generator=gen)
    full = hidden_states @ weight.T
    c = _bucket_case(rows, vocab, full, gen)
    width = distributed_sampling_ops.verify_candidate_width(tp_size, vocab // tp_size)
    num_reqs = c.bonus_rows.shape[0]
    u = torch.rand((num_reqs + rows, width + 1), generator=gen)

    def run(fn):
        return _run_across_ranks(lambda r: fn(owners[r]), tp_size, monkeypatch)[0]

    got = run(
        lambda owner: distributed_sampling_ops.spec_verify_topk_topp(
            owner,
            hidden_states,
            c.bonus_rows,
            c.target_rows,
            c.draft,
            c.num_draft,
            c.segment_ids,
            c.group_indices,
            3,
            c.req_temps,
            c.req_top_k,
            c.req_top_p,
            u,
            candidates,
        )  # fmt: skip
    )
    expected = run(
        lambda owner: _reference_spec_verify(
            owner, hidden_states, c.bonus_rows, c.target_rows, c, u
        )
    )
    assert torch.equal(got, expected)
    assert (got[: num_reqs - num_reqs // 4, 0] >= 0).all()


def test_chunk_verify_candidates_per_shard_reads_sampled_rows_only():
    ib, _ = _make_batch(
        SamplingParams(temperature=0.7, top_k=32, top_p=0.95),
        SamplingParams(temperature=0.0, top_k=-1),  # greedy, stored as vocab
        SamplingParams(temperature=1.0, top_k=33, top_p=0.95),
        vocab_size=512,
    )
    pick = distributed_sampling.chunk_verify_candidates_per_shard
    assert pick(ib, 0, 2) == distributed_sampling_ops.SMALL_VERIFY_CANDIDATES_PER_SHARD
    assert pick(ib, 1, 2) == distributed_sampling_ops.SMALL_VERIFY_CANDIDATES_PER_SHARD
    assert pick(ib, 0, 3) == distributed_sampling_ops.CANDIDATES_PER_SHARD


def test_verify_mode_supported_only_for_topk_topp_without_synthetic_rates():
    plain = SimpleNamespace(synthetic_mode=False)
    synthetic = SimpleNamespace(synthetic_mode=True)
    assert distributed_sampling.verify_mode_supported(Mode.TOPK_TOPP, plain)
    assert not distributed_sampling.verify_mode_supported(Mode.TOPK_TOPP, synthetic)
    assert not distributed_sampling.verify_mode_supported(Mode.PURE_TEMP, plain)
    assert not distributed_sampling.verify_mode_supported(Mode.MIXED, plain)
    assert not distributed_sampling.verify_mode_supported(None, plain)


def test_draft_less_chunk_of_a_spec_step_samples_from_the_shards():
    """A speculative step can carry a chunk without drafts (fresh prefills
    behind the verify chunk); it samples its hidden rows from the shards."""
    runner = object.__new__(TPUModelRunner)
    runner._stage_timing = MagicMock()
    runner._stage_timing.stage.return_value = contextlib.nullcontext()
    calls = []
    runner._sample_distributed = lambda h, mode, s, e, _g: (
        calls.append((mode, s, e)) or torch.full((h.shape[0], 1), 5)
    )
    selected, _ = runner._sample_plain_chunk(
        torch.zeros((8, 4)),
        cur_start_idx=2,
        cur_end_idx=5,
        top_tokens=False,
        distributed_mode=Mode.TOPK_TOPP,
        all_greedy=False,
        sampling_generator=None,
        grammar_output=None,
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1]}),
        is_spec_step=True,
        min_toks={},
    )
    assert calls == [(Mode.TOPK_TOPP, 2, 5)]
    assert selected.shape == (8, 1)


def test_runner_verify_distributed_draws_one_uniform_table_per_chunk():
    """`_sample_spec_verify_chunk` with a mode skips the model hook and the
    vocab-wide sampler: one [num_reqs + target rows, width + 1] draw and the
    float32 per-request params go to the verify program."""
    vocab, tp_size = 512, 2
    shard = _shards(torch.zeros(vocab, 8), tp_size)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, vocab), dp_lockstep=False
    )
    ib, _ = _make_batch(
        SamplingParams(temperature=0.7, top_k=20, top_p=0.95),
        SamplingParams(temperature=0.0, top_k=20, top_p=0.95),
        vocab_size=vocab,
    )
    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = owner
    runner.input_batch = ib
    runner.vocab_size = vocab
    runner.model_hooks = MagicMock()
    seen = {}

    def verify(h, bonus, target, draft, lengths, seg, grp, temps, k, p, u, cands):
        seen.update(rows=h.shape[0], temps=temps, top_k=k, u=tuple(u.shape))
        seen["candidates"] = cands
        return torch.zeros((bonus.shape[0], 4), dtype=torch.int32)

    runner.verify_distributed_topk_topp = verify
    md = SimpleNamespace(
        draft_token_ids=torch.zeros(8, dtype=torch.int32),
        draft_lengths=torch.tensor([3, 3, 0, 0], dtype=torch.int32),
        bonus_logits_indices=torch.zeros(4, dtype=torch.int32),
        target_logits_indices=torch.zeros(8, dtype=torch.int32),
        segment_ids=torch.zeros(8, dtype=torch.int64),
        group_indices=torch.zeros(8, dtype=torch.int32),
    )
    out = runner._sample_spec_verify_chunk(
        torch.zeros((8, 8), dtype=torch.bfloat16),
        md,
        None,
        None,
        0,
        2,
        False,
        None,
        distributed_mode=Mode.TOPK_TOPP,
    )
    assert out.shape == (4, 4)
    runner.model_hooks.sample_verify_chunk.assert_not_called()
    width = distributed_sampling_ops.verify_candidate_width(
        tp_size, shard.weight.shape[0]
    )
    assert seen["u"] == (4 + 8, width + 1)
    assert seen["temps"].dtype == torch.float32
    assert seen["temps"][:2, 0].tolist() == pytest.approx([0.7, 0.0])
    assert int(seen["top_k"][0, 0]) == 20
    assert seen["candidates"] == 64


def test_precompiled_distributed_verify_graphs_serve_runtime_metadata():
    """Each graph `_precompile_distributed_verify` warms is the one a verify
    step of its shape runs: `_verify_distributed` on the metadata
    `get_spec_decode_metadata` builds compiles nothing new."""
    vocab, tp_size, hidden = 512, 2, 8
    shard = _shards(torch.zeros(vocab, hidden), tp_size)[0]
    owner = distributed_sampling.resolve_head_owner(
        _Owner(shard, vocab), dp_lockstep=False
    )
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    @torch.compile(backend=backend, fullgraph=True, dynamic=False)
    def verify(h, bonus, target, draft, lengths, seg, grp, temps, k, p, u, cands):
        rows = bonus.shape[0]
        total = h.float().sum() + temps.sum() + k.sum() + p.sum() + u.sum()
        total = total + target.sum() + draft.sum() + seg.sum() + grp.sum()
        return (bonus + lengths).unsqueeze(1).expand(rows, 4) + total.int() + cands

    runner = object.__new__(TPUModelRunner)
    runner._distributed_sampling_owner = owner
    runner.verify_distributed_topk_topp = verify
    runner._verify_from_shards_supported = lambda _mode: True
    runner.get_pcp_planner = lambda: SimpleNamespace(
        uses_selected_logits_hidden_states=True
    )
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: hidden)
    runner._hidden_states_dtype = torch.bfloat16
    runner.device = torch.device("cpu")
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner._mtp_prefill_only = False
    runner.structured_decoding_manager = SimpleNamespace(
        target_grammar_bitmask_cpu=torch.zeros(32, 1)
    )
    runner.num_tokens_paddings = [16, 32]
    runner.num_reqs_paddings = [4, 8]
    runner.max_num_reqs = 8
    runner.check_recompilation = False
    runner.vocab_size = vocab
    runner._precompile_distributed_verify()
    warmed = len(graphs)
    assert runner._spec_verify_warm_pairs() == [(16, 4), (16, 8), (32, 8)]
    assert warmed == 6  # each pair at 64 and 128 candidates per shard

    manager_runner = MagicMock()
    manager_runner.device = runner.device
    manager_runner.arange_np = np.arange(64, dtype=np.int32)
    manager_runner.num_tokens_paddings = runner.num_tokens_paddings
    manager_runner.input_ids_cpu = torch.arange(64, dtype=torch.int32)
    for drafts, padded_num_reqs, top_k in (
        ([3, 3, 3], 4, 20),
        ([3, 3, 2, 1, 0], 8, 20),
        ([3] * 6, 8, 20),
        ([3] * 6, 8, 64),
    ):
        num_draft_tokens = np.array(drafts, dtype=np.int32)
        md = SpeculativeDecodingManager(manager_runner).get_spec_decode_metadata(
            num_draft_tokens=num_draft_tokens,
            cu_num_scheduled_tokens=np.cumsum(num_draft_tokens + 1),
            padded_num_reqs=padded_num_reqs,
        )
        runner.input_batch, _ = _make_batch(
            *[SamplingParams(temperature=1.0, top_k=top_k, top_p=0.95)] * len(drafts),
            vocab_size=vocab,
        )
        rows = md.target_logits_indices.shape[0]
        hidden_states = torch.zeros((rows, hidden), dtype=torch.bfloat16)
        with torch.no_grad():  # as sample_tokens
            runner._verify_distributed(hidden_states, md, 0, len(drafts), None)
    assert len(graphs) == warmed, "a verify step recompiled a warmed shape"


def test_verify_from_shards_defers_to_a_model_that_owns_its_verify():
    class _OwnVerify(ModelHooks):
        def sample_verify_chunk(self, runner, chunk):
            return None

    runner = object.__new__(TPUModelRunner)
    runner.rejection_sampler = SimpleNamespace(synthetic_mode=False)
    runner._pp_is_last = True
    runner.speculative_config = SimpleNamespace(use_eagle=lambda: True, method="mtp")
    assert runner._verify_from_shards_supported(Mode.TOPK_TOPP)
    runner.model_hooks = _OwnVerify()
    assert not runner._verify_from_shards_supported(Mode.TOPK_TOPP)
    runner.model_hooks = ModelHooks()
    # An ngram drafter's verify is not warmed: it keeps the full logits.
    runner.speculative_config = SimpleNamespace(use_eagle=lambda: False, method="ngram")
    assert not runner._verify_from_shards_supported(Mode.TOPK_TOPP)
