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
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.runner import (
    distributed_sampling,
    distributed_spec_verify,
    tpu_runner,
)
from vllm_torchtpu.runner.speculative_decoding_manager import SpecDecodeMetadata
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


def _make_batch(*params: SamplingParams, max_num_logprobs=None, vocab_size=100000):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    top_k_vals = [p.top_k if p.top_k > 0 else vocab_size for p in params]
    input_batch = SimpleNamespace(
        num_reqs=len(params),
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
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
    # Greedy top-tokens ignores head bias until upstream forwarding lands.
    assert (
        distributed_sampling.resolve_greedy_head_owner(
            bias_ok, dp_lockstep=False, config=Config.GREEDY
        )
        is None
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

    # Pure top_p-only (top_k=-1, top_p=0.95) -> Mode.TOPP_ONLY (one 4-way search).
    ib_p, reqs_p = _make_batch(SamplingParams(temperature=0.8, top_k=-1, top_p=0.95))
    assert distributed_sampling.step_eligible(ib_p, reqs_p)
    assert distributed_sampling.select_chunk_mode(ib_p, 0, 1, 100000) is Mode.TOPP_ONLY

    # Mixing top_k with top_p-only routes to Mode.TOPP_GENERAL, while separate
    # chunks pick their tighter mode.
    ib_mix_kp, _ = _make_batch(
        SamplingParams(temperature=1.0, top_k=64, top_p=0.95),
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95),
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 2, 100000)
        is Mode.TOPP_GENERAL
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 0, 1, 100000)
        is Mode.TOPK_TOPP
    )
    assert (
        distributed_sampling.select_chunk_mode(ib_mix_kp, 1, 2, 100000)
        is Mode.TOPP_ONLY
    )

    ib_wide, _ = _make_batch(SamplingParams(temperature=1.0, top_k=200, top_p=0.95))
    assert (
        distributed_sampling.select_chunk_mode(ib_wide, 0, 1, 100000)
        is Mode.TOPP_GENERAL
    )
    assert distributed_sampling.select_chunk_mode(ib_wide, 1, 1, 100000) is None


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
    runner.sample_distributed_topp_only = record(Mode.TOPP_ONLY, 33)
    runner.sample_distributed_topp_general = record(Mode.TOPP_GENERAL, 44)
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
    per-chunk modes route TOPK_TOPP, MIXED, and TOPP_ONLY chunks through hidden
    states without computing full logits."""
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
            Mode.TOPP_ONLY,
        ]
        out = runner.sample_tokens(None)

    if preselected_hidden:
        assert select_calls == []
    else:
        assert select_calls == [1, 2, 1]
    assert full_selected_calls == []
    assert full_from_hidden_calls == []
    assert dist_sample_calls == [
        (Mode.TOPK_TOPP, 0, 1),
        (Mode.MIXED, 1, 3),
        (Mode.TOPP_ONLY, 3, 4),
    ]
    assert full_sample_calls == []
    assert out.sampled_token_ids == [[7], [7], [7], [7]]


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
    seen_u: list[tuple[Mode, torch.Tensor]] = []
    seen_temp_dtypes: list[torch.dtype] = []
    mixed_calls: list[int] = []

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
        sample_distributed_topk_topp=lambda _h, t, _k, _p, u: _rec_sample(
            Mode.TOPK_TOPP, t, u
        ),
        sample_distributed_pure_temp=lambda _h, t, u: _rec_sample(Mode.PURE_TEMP, t, u),
        sample_distributed_topp_only=lambda _h, t, _p, u: _rec_sample(
            Mode.TOPP_ONLY, t, u
        ),
        sample_distributed_topp_general=lambda _h, t, _k, _p, u: _rec_sample(
            Mode.TOPP_GENERAL, t, u
        ),
        select_mixed_distributed_tokens=lambda tk, a, b: (
            mixed_calls.append(tk.shape[0]) or torch.where(tk > 0, a, b)
        ),
    )
    TPUModelRunner._precompile_distributed_sampling(runner)
    assert select_grad_modes and not any(select_grad_modes)
    assert seen_temp_dtypes == [torch.float32] * 8
    assert len(seen_u) == 8
    assert len({id(u) for _, u in seen_u}) == 8
    assert owner is not None
    tp_size, v_loc = distributed_sampling.head_tp_and_shard_vocab(owner)
    for mode_val, u in seen_u:
        assert u.shape[1] == distributed_sampling_ops.rng_width(
            mode_val, tp_size, v_loc
        )
    assert mixed_calls == [4, 8]


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sample_topp_general_matches_full_vocab_support_and_greedy(
    monkeypatch, tp_size, dtype
):
    """Sharded 4-way search matches full-vocab apply_top_k_top_p support
    bit-for-bit across top_p-only, wide top_k, binding top_k+top_p, cross-shard
    ties at the k-th cutoff, padding, and greedy rows."""
    gen = torch.Generator().manual_seed(101 + tp_size)
    vocab, hidden = 613, 16
    weight = (torch.randn(vocab, hidden, generator=gen) * 1.5).to(dtype)
    # Dedicate column 0 to an exact cross-shard tie at rank k=4 on row 4.
    weight[:, 0] = 0.0
    shard_rows = max(math.ceil(vocab / tp_size), 160)
    tie_a, tie_b = 10, shard_rows + 10
    assert tie_b < vocab
    for idx, val in ((0, 5.0), (1, 4.0), (shard_rows, 3.0), (tie_a, 2.0), (tie_b, 2.0)):
        weight[idx, 0] = val
    shards = _shards(weight, tp_size, min_shard_rows=160)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, soft_cap=30.0), dp_lockstep=False
        )
        for r in range(tp_size)
    ]

    h = torch.randn(6, hidden, generator=gen).to(dtype)
    h[:, 0] = 0.0
    # Row 3: low-variance logits so unconstrained top_p=0.99 keeps many tokens
    # while top_k=3 strictly binds.
    h[3] = h[3] * 0.15
    # Row 4: selects column 0 directly so tie_a (shard 0) and tie_b (shard 1)
    # tie at the 4th-largest logit.
    h[4] = 0.0
    h[4, 0] = 1.0

    full_logits = torch.tanh((h @ weight.T) / 30.0) * 30.0
    temps = torch.tensor(
        [[0.0], [0.8], [1.0], [0.9], [1.0], [1.1]], dtype=torch.float32
    )
    top_k = torch.tensor([[0], [-1], [150], [3], [4], [0]], dtype=torch.int32)
    top_p = torch.tensor(
        [[1.0], [0.75], [1.0], [0.99], [1.0], [1.0]], dtype=torch.float32
    )

    safe_t = torch.where(temps <= 1e-5, torch.ones_like(temps), temps)
    scaled_full = full_logits.to(torch.float32) / safe_t
    ref_masked = apply_top_k_top_p(scaled_full, top_k, top_p)
    ref_support = ref_masked > -1e11
    ref_greedy = int(torch.argmax(full_logits[0].to(torch.float32)).item())

    # Confirm top_k actually binds on rows 2, 3, and 4 (and ties expand row 4 to 5).
    assert int(ref_support[2].sum().item()) == 150
    unconstrained_row3 = (
        apply_top_k_top_p(
            scaled_full[3:4],
            torch.tensor([[0]], dtype=torch.int32),
            top_p[3:4],
        )
        > -1e11
    )
    assert int(unconstrained_row3.sum().item()) > 10
    assert int(ref_support[3].sum().item()) <= 3
    assert int(ref_support[4].sum().item()) == 5
    assert bool(ref_support[4, tie_a]) and bool(ref_support[4, tie_b])

    # Verify exact row-by-row keep mask parity across TP shards (catches both
    # too-tight and too-loose cutoffs, missing apply_topk, or broken ties).
    def _rank_keep(r: int, *, apply_topk: bool) -> torch.Tensor:
        logits_r, _, greedy_r, tp = distributed_sampling_ops._prepare_shard_logits(
            owners[r], h
        )
        scaled_r = logits_r.to(torch.float32) / safe_t
        global_max, _ = distributed_sampling_ops._gather_greedy_max_and_argmax(
            greedy_r, tp
        )
        scaled_max = torch.where(
            torch.isfinite(global_max), global_max / safe_t.squeeze(-1), 0.0
        )
        return distributed_sampling_ops._vp_topp_general_keep_mask(
            logits_r,
            scaled_r,
            scaled_max,
            top_k if apply_topk else None,
            top_p,
            tp,
            apply_topk=apply_topk,
        )

    keeps_general = _run_across_ranks(
        lambda r: _rank_keep(r, apply_topk=True), tp_size, monkeypatch
    )
    vp_support_general = torch.cat(keeps_general, dim=-1)[:, :vocab]
    assert torch.equal(vp_support_general, ref_support)

    keeps_topp_only = _run_across_ranks(
        lambda r: _rank_keep(r, apply_topk=False), tp_size, monkeypatch
    )
    vp_support_topp_only = torch.cat(keeps_topp_only, dim=-1)[:, :vocab]
    assert torch.equal(vp_support_topp_only[[0, 1, 5]], ref_support[[0, 1, 5]])

    _, v_loc = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    width = distributed_sampling_ops.rng_width(Mode.TOPP_GENERAL, tp_size, v_loc)
    for apply_topk, row_indices in ((True, range(6)), (False, [0, 1, 5])):
        for trial in range(8):
            u = torch.rand((6, width), generator=gen, dtype=torch.float32)
            outs = _run_across_ranks(
                lambda r,
                _u=u,
                _ak=apply_topk: distributed_sampling_ops.sample_topp_general(
                    owners[r],
                    h,
                    temps,
                    top_k if _ak else None,
                    top_p,
                    _u,
                    apply_topk=_ak,
                ),
                tp_size,
                monkeypatch,
            )
            for r in range(1, tp_size):
                assert torch.equal(outs[r], outs[0])
            toks = outs[0].squeeze(-1).tolist()
            assert toks[0] == ref_greedy
            for row in row_indices:
                assert 0 <= toks[row] < vocab
                if row > 0:
                    assert bool(ref_support[row, toks[row]]), (
                        f"trial={trial} row={row} tok={toks[row]} outside exact support"
                    )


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

    def _sample_topp_only(owner, h_in, t_in, p_in, u_in):
        return distributed_sampling_ops.sample_topp_general(
            owner, h_in, t_in, None, p_in, u_in, apply_topk=False
        )

    h_spec = torch.zeros((8, hidden), dtype=torch.bfloat16)
    draft_ids = torch.zeros((8,), dtype=torch.int32)
    draft_lens = torch.full((4,), 2, dtype=torch.int32)
    target_idx = torch.arange(8, dtype=torch.int32)
    bonus_idx = torch.arange(4, dtype=torch.int32)
    seg_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int64)
    grp_idx = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    accept_u = torch.full((8,), 0.5, dtype=torch.float32)

    def _make_spec_fn(verify_mode: Mode):
        def _run(owner, *call_args):
            return distributed_sampling_ops.verify_spec_vocab_parallel(
                owner, *call_args, mode=verify_mode
            )

        return _run

    spec_cases = tuple(
        (
            _make_spec_fn(verify_mode),
            (
                h_spec,
                draft_ids,
                draft_lens,
                target_idx,
                bonus_idx,
                seg_ids,
                grp_idx,
                2,
                temps,
                top_k,
                top_p,
                accept_u,
                u_tktp if verify_mode is Mode.TOPK_TOPP else u_temp,
            ),
        )
        for verify_mode in distributed_sampling_ops.SPEC_VERIFY_MODES
    )

    for fn, args in (
        (distributed_sampling_ops.sample_topk_topp, (h, temps, top_k, top_p, u_tktp)),
        (distributed_sampling_ops.sample_pure_temp, (h, temps, u_temp)),
        (_sample_topp_only, (h, temps, top_p, u_temp)),
        (
            distributed_sampling_ops.sample_topp_general,
            (h, temps, top_k, top_p, u_temp),
        ),
        *spec_cases,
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "verify_mode, top_k_val, top_p_val",
    [
        (Mode.PURE_TEMP, 0, 1.0),
        (Mode.TOPP_ONLY, 0, 0.90),
        (Mode.TOPP_GENERAL, 200, 0.90),
        (Mode.TOPK_TOPP, 32, 0.90),
    ],
)
def test_verify_spec_vocab_parallel_exact_acceptance_and_collapse(
    monkeypatch, dtype, verify_mode, top_k_val, top_p_val
):
    """Exact acceptance parity, (K+1)->1 collapse, greedy rows, draft=-1 vs
    draft=0 exclusion, singleton fallback, and all-accepted bonus slots."""
    gen = torch.Generator().manual_seed(909)
    tp_size = 4
    vocab, hidden = 1037, 8  # non-128-aligned with trailing vocab padding
    weight = (torch.randn(vocab, hidden, generator=gen) * 1.5).to(dtype)
    # Column 0: sharp singleton peak at token 777 (rank 2).
    weight[:, 0] = -20.0
    weight[777, 0] = 20.0
    # Column 1: exact 2-token nucleus {0, 5} for draft=0 vs draft=-1 checks.
    weight[:, 1] = -20.0
    weight[0, 1] = 10.0
    weight[5, 1] = 10.0
    shards = _shards(weight, tp_size, min_shard_rows=260)
    owners = [
        distributed_sampling.resolve_head_owner(
            _Owner(shards[r], vocab, soft_cap=30.0), dp_lockstep=False
        )
        for r in range(tp_size)
    ]
    assert all(o is not None for o in owners)
    assert owners[0] is not None
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])

    # 7 requests: ragged drafts [3, 2, 0, 3, 2, 1, 2] (13 draft + 7 bonus rows).
    # Req 0: sampled, slot 0 accepted, slot 1 forced rejected, slot 2 would accept
    # Req 1: slot 0 draft=-1 (must reject without excluding real token 0)
    # Req 2: 0 drafts (bonus only)
    # Req 3: greedy (slot 0 match, slot 1 mismatch)
    # Req 4: singleton peak 777 (all accepted under target; fallback under synth)
    # Req 5: 2-token {0, 5} with draft=0 forced rejected -> must emit 5, never 0
    # Req 6: sampled general row
    num_drafts = torch.tensor([3, 2, 0, 3, 2, 1, 2], dtype=torch.int32)
    max_k = 3
    batch_size = 7
    total_drafts = int(num_drafts.sum().item())
    n_verify = total_drafts + batch_size

    h_verify = torch.randn(n_verify, hidden, generator=gen, dtype=dtype)
    h_verify[:, :2] = 0.0
    # Req 1 slot 0 (row 3): two-token peak {0, 5} with draft=-1.
    h_verify[3] = 0.0
    h_verify[3, 1] = 1.0
    # Req 4 drafts (rows 8, 9) and bonus: singleton peak at 777.
    h_verify[8:10] = 0.0
    h_verify[8:10, 0] = 1.0
    h_verify[total_drafts + 4] = 0.0
    h_verify[total_drafts + 4, 0] = 1.0
    # Req 5 draft (row 10): two-token peak {0, 5} with draft=0.
    h_verify[10] = 0.0
    h_verify[10, 1] = 1.0

    target_idx = torch.arange(total_drafts, dtype=torch.int32)
    bonus_idx = torch.arange(total_drafts, n_verify, dtype=torch.int32)
    seg_ids = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int64), num_drafts
    )
    grp_idx = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 0, 0, 1], dtype=torch.int32)

    full_logits = (torch.tanh((h_verify @ weight.T) / 30.0) * 30.0).to(torch.float32)
    full_argmax = torch.argmax(full_logits, dim=-1).to(torch.int32)

    draft_ids = torch.randint(
        0, vocab, (total_drafts,), generator=gen, dtype=torch.int32
    )
    draft_ids[0] = full_argmax[0]  # Req 0 slot 0: accepted
    draft_ids[1] = full_argmax[1]  # Req 0 slot 1: forced rejected via accept_u=0.9999
    # Req 0 slot 2: would accept, must be masked by slot 1 rejection.
    draft_ids[2] = full_argmax[2]
    draft_ids[3] = PLACEHOLDER_TOKEN_ID
    draft_ids[5] = full_argmax[5]
    draft_ids[6] = (full_argmax[6] + 1) % vocab
    draft_ids[8] = 777
    draft_ids[9] = 777
    draft_ids[10] = 0

    temps = torch.tensor(
        [[0.8], [0.9], [0.7], [0.0], [0.5], [1.0], [1.0]], dtype=torch.float32
    )
    top_k = torch.full((batch_size, 1), top_k_val, dtype=torch.int32)
    top_p = torch.full((batch_size, 1), top_p_val, dtype=torch.float32)
    accept_u = torch.rand((total_drafts,), generator=gen, dtype=torch.float32)
    accept_u[0] = 0.0
    accept_u[1] = 0.9999
    accept_u[2] = 0.0
    accept_u[8:10] = 0.5
    accept_u[10] = 0.9999
    u_width = distributed_sampling_ops.rng_width(verify_mode, tp_size, shard_vocab)
    sample_u = torch.rand((batch_size, u_width), generator=gen, dtype=torch.float32)

    apply_topk = verify_mode in (Mode.TOPK_TOPP, Mode.TOPP_GENERAL)
    apply_topp = verify_mode is not Mode.PURE_TEMP
    ref_acc = torch.zeros(total_drafts, dtype=torch.bool)
    for t in range(total_drafts):
        b = int(seg_ids[t].item())
        dx = int(draft_ids[t].item())
        if dx < 0:
            ref_acc[t] = False
        elif float(temps[b, 0].item()) <= 1e-5:
            ref_acc[t] = dx == int(full_argmax[t].item())
        else:
            sc = full_logits[t : t + 1] / temps[b, 0]
            if apply_topk or apply_topp:
                sc = apply_top_k_top_p(
                    sc,
                    top_k[b : b + 1]
                    if apply_topk
                    else torch.zeros((1, 1), dtype=torch.int32),
                    top_p[b : b + 1]
                    if apply_topp
                    else torch.ones((1, 1), dtype=torch.float32),
                )
            p_row = torch.softmax(sc, dim=-1)[0]
            ref_acc[t] = float(accept_u[t].item()) < float(p_row[dx].item())

    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[r],
            h_verify,
            draft_ids,
            num_drafts,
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
            mode=verify_mode,
        ),
        tp_size,
        monkeypatch,
    )
    for r in range(1, tp_size):
        assert torch.equal(outs[0], outs[r])
    out = outs[0]
    assert out.shape == (batch_size, max_k + 1)
    assert out.dtype == torch.int32

    for b in range(batch_size):
        rows_b = [t for t in range(total_drafts) if int(seg_ids[t].item()) == b]
        exp_acc = 0
        for g_i, t in enumerate(rows_b):
            if bool(ref_acc[t].item()):
                assert int(out[b, g_i].item()) == int(draft_ids[t].item())
                exp_acc += 1
            else:
                break
        rec_tok = int(out[b, exp_acc].item())
        assert 0 <= rec_tok < vocab
        for g_i in range(exp_acc + 1, max_k + 1):
            assert int(out[b, g_i].item()) == PLACEHOLDER_TOKEN_ID

    # Req 0: slot 0 accepted, slot 1 rejected (never resampled), slot 2 masked.
    assert int(out[0, 0].item()) == int(full_argmax[0].item())
    assert int(out[0, 1].item()) != int(draft_ids[1].item())
    assert int(out[0, 2].item()) == PLACEHOLDER_TOKEN_ID
    # Req 1: placeholder draft=-1 rejected without excluding token 0.
    assert int(out[1, 1].item()) == PLACEHOLDER_TOKEN_ID
    # Req 2: 0 drafts -> bonus at slot 0.
    assert all(
        int(out[2, j].item()) == PLACEHOLDER_TOKEN_ID for j in range(1, max_k + 1)
    )
    # Req 3: greedy match at slot 0, argmax recovery at slot 1.
    assert int(out[3, 0].item()) == int(full_argmax[5].item())
    assert int(out[3, 1].item()) == int(full_argmax[6].item())
    assert int(out[3, 2].item()) == PLACEHOLDER_TOKEN_ID
    # Req 4: all accepted -> drafts 777, 777 plus bonus 777.
    assert out[4, :3].tolist() == [777, 777, 777]
    assert int(out[4, 3].item()) == PLACEHOLDER_TOKEN_ID
    # Req 5: real draft=0 rejected on {0, 5} -> token 0 excluded, emits 5.
    assert int(out[5, 0].item()) == 5
    assert int(out[5, 1].item()) == PLACEHOLDER_TOKEN_ID

    # Verify placeholder draft=-1 on Req 1 can still draw real token 0.
    saw_zero_for_placeholder = False
    for _ in range(32):
        u_try = torch.rand((batch_size, u_width), generator=gen, dtype=torch.float32)
        res = _run_across_ranks(
            lambda r, _u=u_try: distributed_sampling_ops.verify_spec_vocab_parallel(
                owners[r],
                h_verify,
                draft_ids,
                num_drafts,
                target_idx,
                bonus_idx,
                seg_ids,
                grp_idx,
                max_k,
                temps,
                top_k,
                top_p,
                accept_u,
                _u,
                mode=verify_mode,
            ),
            tp_size,
            monkeypatch,
        )[0]
        if int(res[1, 0].item()) == 0:
            saw_zero_for_placeholder = True
            break
    assert saw_zero_for_placeholder

    # Synthetic forced rejection on singleton peak 777 falls back to 777 (not 0).
    synth_rates = torch.zeros((max_k,), dtype=torch.float32)
    outs_syn = _run_across_ranks(
        lambda r: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[r],
            h_verify,
            draft_ids,
            num_drafts,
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
            mode=verify_mode,
            synthetic_conditional_rates=synth_rates,
            synthetic_mode=True,
        ),
        tp_size,
        monkeypatch,
    )
    for r in range(1, tp_size):
        assert torch.equal(outs_syn[0], outs_syn[r])
    if apply_topp:
        assert int(outs_syn[0][4, 0].item()) == 777
    else:
        assert int(outs_syn[0][4, 0].item()) != 777
    assert int(outs_syn[0][4, 1].item()) == PLACEHOLDER_TOKEN_ID

    # Non-zero per-slot synthetic rates [1.0, 0.0, 1.0]: valid slot-0 drafts
    # accept, slot-1 rejects (masking slot 2), Req 1's placeholder draft=-1 at
    # slot 0 still rejects, and Req 5 (1 draft) advances to its bonus slot.
    mixed_rates = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    outs_syn_mix = _run_across_ranks(
        lambda r: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[r],
            h_verify,
            draft_ids,
            num_drafts,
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
            mode=verify_mode,
            synthetic_conditional_rates=mixed_rates,
            synthetic_mode=True,
        ),
        tp_size,
        monkeypatch,
    )
    for r in range(1, tp_size):
        assert torch.equal(outs_syn_mix[0], outs_syn_mix[r])
    syn_mix = outs_syn_mix[0]
    # Req 0 (3 drafts): slot 0 accepts, slot 1 rejects, slot 2 stays placeholder.
    assert int(syn_mix[0, 0].item()) == int(draft_ids[0].item())
    assert 0 <= int(syn_mix[0, 1].item()) < vocab
    assert int(syn_mix[0, 1].item()) != int(draft_ids[1].item())
    assert int(syn_mix[0, 2].item()) == PLACEHOLDER_TOKEN_ID
    # Req 1: placeholder draft=-1 at slot 0 must still reject despite rate 1.0.
    assert 0 <= int(syn_mix[1, 0].item()) < vocab
    assert int(syn_mix[1, 1].item()) == PLACEHOLDER_TOKEN_ID
    # Req 2 (0 drafts): bonus only at slot 0.
    assert 0 <= int(syn_mix[2, 0].item()) < vocab
    assert int(syn_mix[2, 1].item()) == PLACEHOLDER_TOKEN_ID
    # Req 4 (2 drafts, peak 777): slot 0 accepts 777, slot 1 rejects -> fallback/tail.
    assert int(syn_mix[4, 0].item()) == 777
    assert int(syn_mix[4, 2].item()) == PLACEHOLDER_TOKEN_ID
    # Req 5 (1 draft, draft=0): slot 0 accepts 0, slot 1 gets bonus token.
    assert int(syn_mix[5, 0].item()) == 0
    assert 0 <= int(syn_mix[5, 1].item()) < vocab
    assert int(syn_mix[5, 2].item()) == PLACEHOLDER_TOKEN_ID


@pytest.mark.parametrize(
    "verify_mode, top_k_val, top_p_val",
    [
        (Mode.PURE_TEMP, 0, 1.0),
        (Mode.TOPP_ONLY, 0, 0.85),
        (Mode.TOPP_GENERAL, 200, 0.90),
        (Mode.TOPK_TOPP, 16, 0.90),
    ],
)
def test_verify_spec_vocab_parallel_marginal_distribution_parity(
    monkeypatch, verify_mode, top_k_val, top_p_val
):
    """Unconditional emitted marginal (accept + residual recovery) matches exact p."""
    gen = torch.Generator().manual_seed(4242)
    tp_size, vocab, hidden = 2, 512, 8
    weight = (torch.randn(vocab, hidden, generator=gen) * 1.6).to(torch.bfloat16)
    shards = _shards(weight, tp_size, min_shard_rows=256)
    owners = [
        distributed_sampling.resolve_head_owner(_Owner(shards[r], vocab), False)
        for r in range(tp_size)
    ]
    assert owners[0] is not None
    _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owners[0])
    u_width = distributed_sampling_ops.rng_width(verify_mode, tp_size, shard_vocab)

    h1 = torch.randn(1, hidden, generator=gen, dtype=torch.bfloat16)
    raw = (h1 @ weight.T).to(torch.float32)
    apply_topk = verify_mode in (Mode.TOPK_TOPP, Mode.TOPP_GENERAL)
    apply_topp = verify_mode is not Mode.PURE_TEMP
    masked = (
        apply_top_k_top_p(
            raw.clone(),
            torch.tensor([[top_k_val if apply_topk else 0]], dtype=torch.int32),
            torch.tensor([[top_p_val]], dtype=torch.float32),
        )
        if apply_topp
        else raw
    )
    target_probs = torch.softmax(masked, dim=-1).squeeze(0)
    # Draft the top-1 token so acceptance is non-trivial (~0.2-0.6) and residual
    # recovery must redistribute the remaining 1 - p(x) mass exactly.
    draft_tok = int(torch.argmax(target_probs).item())

    batch = 256
    n_steps = 32
    h_batch = h1.expand(batch, hidden).contiguous()
    draft_ids = torch.full((batch,), draft_tok, dtype=torch.int32)
    num_drafts = torch.ones((batch,), dtype=torch.int32)
    idx = torch.arange(batch, dtype=torch.int32)
    seg_ids = torch.arange(batch, dtype=torch.int64)
    grp_idx = torch.zeros((batch,), dtype=torch.int32)
    temps = torch.ones((batch, 1), dtype=torch.float32)
    tk = torch.full((batch, 1), top_k_val, dtype=torch.int32)
    tp = torch.full((batch, 1), top_p_val, dtype=torch.float32)

    counts = torch.zeros(vocab, dtype=torch.float32)
    for _ in range(n_steps):
        acc_u = torch.rand((batch,), generator=gen, dtype=torch.float32)
        samp_u = torch.rand((batch, u_width), generator=gen, dtype=torch.float32)
        out = _run_across_ranks(
            lambda r, _au=acc_u, _su=samp_u: (
                distributed_sampling_ops.verify_spec_vocab_parallel(
                    owners[r],
                    h_batch,
                    draft_ids,
                    num_drafts,
                    idx,
                    idx,
                    seg_ids,
                    grp_idx,
                    1,
                    temps,
                    tk,
                    tp,
                    _au,
                    _su,
                    mode=verify_mode,
                )
            ),
            tp_size,
            monkeypatch,
        )[0]
        # Rejected rows have placeholder in slot 1 and must never emit draft_tok.
        rejected = out[:, 1] == PLACEHOLDER_TOKEN_ID
        if bool(rejected.any()):
            assert bool((out[rejected, 0] != draft_tok).all())
        counts.scatter_add_(
            0, out[:, 0].to(torch.int64), torch.ones(batch, dtype=torch.float32)
        )

    emp_probs = counts / (batch * n_steps)
    tvd = float((0.5 * (emp_probs - target_probs).abs().sum()).item())
    assert tvd < 0.04


def test_verify_spec_vocab_parallel_boundaries_and_validation(monkeypatch):
    """Covers cross-shard ties, padded sentinel segments, negative group indices,
    total_tokens == 0, mixed TOPP_GENERAL batches, and invalid argument errors."""
    tp_size, vocab, hidden = 2, 512, 4
    shard_rows = vocab // tp_size
    weight = torch.full((vocab, hidden), -20.0, dtype=torch.bfloat16)
    # Column 0: cross-shard tie at rank k=2 (tokens 10 on rank 0 and 266 on rank 1).
    weight[5, 0] = 6.0
    weight[10, 0] = 4.0
    weight[shard_rows + 10, 0] = 4.0
    # Column 1: cross-shard greedy tie (tokens 20 and 276) -> lowest id 20 wins.
    weight[20, 1] = 8.0
    weight[shard_rows + 20, 1] = 8.0
    shards = _shards(weight, tp_size, min_shard_rows=shard_rows)
    owners = [
        distributed_sampling.resolve_head_owner(_Owner(shards[r], vocab), False)
        for r in range(tp_size)
    ]
    assert owners[0] is not None
    u_width = distributed_sampling_ops.rng_width(Mode.TOPP_GENERAL, tp_size, shard_rows)

    h = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.bfloat16,
    )
    batch_size, max_k = 3, 2
    draft_lens = torch.tensor([1, 1, 0], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 0, 0, 0], dtype=torch.int32)
    bonus_idx = torch.tensor([0, 1, 2], dtype=torch.int32)
    # Req 0 drafts cross-shard tied token 266 (rank 1) under top_k=2; must be kept
    # and accepted with accept_u=0.0. Req 1 (greedy) drafts 276 vs tied 20 -> rejects
    # and recovers lowest id 20. Slots 2..4 are padded sentinels / negative group_idx.
    draft_ids = torch.tensor(
        [shard_rows + 10, shard_rows + 20, 5, 5, 5], dtype=torch.int32
    )
    seg_ids = torch.tensor([0, 1, batch_size, -1, 0], dtype=torch.int64)
    grp_idx = torch.tensor([0, 0, 0, 1, -1], dtype=torch.int32)
    temps = torch.tensor([[1.0], [0.0], [1.0]], dtype=torch.float32)
    tk = torch.tensor([[2], [0], [0]], dtype=torch.int32)
    tp = torch.tensor([[1.0], [1.0], [0.9]], dtype=torch.float32)
    acc_u = torch.zeros((5,), dtype=torch.float32)
    samp_u = torch.full((batch_size, u_width), 0.5, dtype=torch.float32)

    outs = _run_across_ranks(
        lambda r: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[r],
            h,
            draft_ids,
            draft_lens,
            target_idx,
            bonus_idx,
            seg_ids,
            grp_idx,
            max_k,
            temps,
            tk,
            tp,
            acc_u,
            samp_u,
            mode=Mode.TOPP_GENERAL,
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs[0], outs[1])
    assert int(outs[0][0, 0].item()) == shard_rows + 10
    assert int(outs[0][0, 1].item()) in (5, 10, shard_rows + 10)
    assert int(outs[0][0, 2].item()) == PLACEHOLDER_TOKEN_ID
    assert int(outs[0][1, 0].item()) == 20
    assert int(outs[0][1, 1].item()) == PLACEHOLDER_TOKEN_ID
    assert int(outs[0][2, 0].item()) in (5, 10, shard_rows + 10)
    assert int(outs[0][2, 1].item()) == PLACEHOLDER_TOKEN_ID

    # total_tokens == 0 (empty draft tensors, bonus-only).
    empty_i32 = torch.zeros((0,), dtype=torch.int32)
    empty_i64 = torch.zeros((0,), dtype=torch.int64)
    empty_f32 = torch.zeros((0,), dtype=torch.float32)
    outs_empty = _run_across_ranks(
        lambda r: distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[r],
            h,
            empty_i32,
            torch.zeros((batch_size,), dtype=torch.int32),
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            empty_f32,
            samp_u,
            mode=Mode.TOPP_GENERAL,
        ),
        tp_size,
        monkeypatch,
    )
    assert torch.equal(outs_empty[0], outs_empty[1])
    assert int(outs_empty[0][1, 0].item()) == 20
    assert int(outs_empty[0][1, 1].item()) == PLACEHOLDER_TOKEN_ID

    with pytest.raises(ValueError, match="verify_spec_vocab_parallel expects"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            empty_f32,
            samp_u,
            mode=Mode.MIXED,
        )
    with pytest.raises(ValueError, match="synthetic_conditional_rates"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            empty_f32,
            samp_u,
            mode=Mode.TOPP_ONLY,
            synthetic_mode=True,
        )
    with pytest.raises(ValueError, match="max_draft_tokens"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            -1,
            temps,
            tk,
            tp,
            empty_f32,
            samp_u,
            mode=Mode.TOPP_ONLY,
        )
    with pytest.raises(ValueError, match="sample_u width"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            empty_f32,
            samp_u[:, :1],
            mode=Mode.TOPP_ONLY,
        )
    with pytest.raises(ValueError, match="accept_u shape"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            torch.zeros((2,), dtype=torch.float32),
            samp_u,
            mode=Mode.TOPP_ONLY,
        )
    with pytest.raises(ValueError, match="sample_u must have shape"):
        distributed_sampling_ops.verify_spec_vocab_parallel(
            owners[0],
            h,
            empty_i32,
            draft_lens,
            empty_i32,
            bonus_idx,
            empty_i64,
            empty_i32,
            max_k,
            temps,
            tk,
            tp,
            empty_f32,
            torch.zeros((batch_size + 1, u_width), dtype=torch.float32),
            mode=Mode.TOPP_ONLY,
        )

    # All-(-inf) logits reject even at accept_u=0.0 and fall back cleanly.
    w_inf = torch.full((vocab, 1), float("-inf"), dtype=torch.bfloat16)
    inf_shards = _shards(w_inf, tp_size, min_shard_rows=shard_rows)
    inf_owners = [
        distributed_sampling.resolve_head_owner(_Owner(inf_shards[r], vocab), False)
        for r in range(tp_size)
    ]
    for check_mode in (Mode.TOPK_TOPP, Mode.TOPP_GENERAL):
        w = distributed_sampling_ops.rng_width(check_mode, tp_size, shard_rows)
        outs_inf = _run_across_ranks(
            lambda r, _m=check_mode, _w=w: (
                distributed_sampling_ops.verify_spec_vocab_parallel(
                    inf_owners[r],
                    torch.ones((1, 1), dtype=torch.bfloat16),
                    torch.tensor([5], dtype=torch.int32),
                    torch.tensor([1], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int64),
                    torch.tensor([0], dtype=torch.int32),
                    1,
                    torch.ones((1, 1), dtype=torch.float32),
                    torch.tensor([[8]], dtype=torch.int32),
                    torch.tensor([[0.9]], dtype=torch.float32),
                    torch.zeros((1,), dtype=torch.float32),
                    torch.full((1, _w), 0.5, dtype=torch.float32),
                    mode=_m,
                )
            ),
            tp_size,
            monkeypatch,
        )
        assert torch.equal(outs_inf[0], outs_inf[1])
        assert 0 <= int(outs_inf[0][0, 0].item()) < vocab
        assert int(outs_inf[0][0, 1].item()) == PLACEHOLDER_TOKEN_ID


def test_precompile_distributed_sampling_spec_verify_rounds_bucket(monkeypatch):
    """select_sample_hidden_states warms rounded-up max_num_reqs*(K+1) buckets."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        distributed_spec_verify, "synchronize_tensors", lambda *a, **k: None
    )
    shard = _shards(torch.zeros(512, 16), 2, min_shard_rows=256)[0]
    owner = distributed_sampling.resolve_head_owner(_Owner(shard, 512), False)
    seen_select_shapes: list[tuple[int, int]] = []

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
        get_pcp_planner=lambda: SimpleNamespace(
            uses_selected_logits_hidden_states=False
        ),
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[128, 256, 512, 1024, 2048],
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
        sample_distributed_topp_only=lambda _h, _t, _p, u: torch.zeros(
            (u.shape[0], 1), dtype=torch.int64
        ),
        sample_distributed_topp_general=lambda _h, _t, _k, _p, u: torch.zeros(
            (u.shape[0], 1), dtype=torch.int64
        ),
        select_mixed_distributed_tokens=lambda tk, a, b: torch.where(tk > 0, a, b),
    )
    TPUModelRunner._precompile_distributed_sampling(runner)  # type: ignore[arg-type]
    # 128 * (5 + 1) = 768 rounds up to 1024.
    assert (1024, 1024) in seen_select_shapes
    assert (2048, 1024) in seen_select_shapes
    assert (2048, 2048) not in seen_select_shapes

    seen_select_shapes.clear()
    runner._mtp_prefill_only = True
    TPUModelRunner._precompile_distributed_sampling(runner)  # type: ignore[arg-type]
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
        model_config=SimpleNamespace(get_hidden_size=lambda: 16),
        device=torch.device("cpu"),
        _hidden_states_dtype=torch.bfloat16,
        num_tokens_paddings=[8, 16, 32],
        num_reqs_paddings=[2, 4],
        max_num_reqs=4,
        vocab_size=512,
        input_batch=ib,
        _precompile_timed=_timed,
        verify_distributed_spec=_rec_verify,
    )
    runner._spec_verify_bucket_reachable = (
        lambda nt, nr: TPUModelRunner._spec_verify_bucket_reachable(runner, nt, nr)
    )
    runner._build_padded_sampling_params = lambda s, e, logits, temp_dtype=None: (
        TPUModelRunner._build_padded_sampling_params(
            runner, s, e, logits, temp_dtype=temp_dtype
        )
    )

    distributed_spec_verify.precompile(runner)  # type: ignore[arg-type]
    # Unrotated order even under TPU_PARALLEL_PRECOMPILE=1 and LOCAL_RANK=3.
    expected_pairs = [(8, 2), (8, 4), (16, 4)]
    expected_meta = [
        (nt, nr, m, synthetic_mode, True)
        for nt, nr in expected_pairs
        for m in distributed_sampling_ops.SPEC_VERIFY_MODES
    ]
    assert recorded_meta == expected_meta
    precompiled_sigs = {
        (meta[0], meta[1], meta[2]): sig for meta, sig in zip(recorded_meta, recorded)
    }

    # Verify serving hits the exact precompiled signature for every chunk mode.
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
    for chunk_mode in (
        Mode.TOPK_TOPP,
        Mode.PURE_TEMP,
        Mode.TOPP_ONLY,
        Mode.TOPP_GENERAL,
        Mode.MIXED,
    ):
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
        expected_mode = Mode.TOPP_GENERAL if chunk_mode is Mode.MIXED else chunk_mode
        assert recorded_meta == [(8, 2, expected_mode, synthetic_mode, True)]
        assert recorded[0] == precompiled_sigs[(8, 2, expected_mode)]
        assert recorded[0][-1][0] == (
            2,
            distributed_sampling_ops.rng_width(expected_mode, tp_size, shard_vocab),
        )

    # Guard early returns.
    recorded.clear()
    for field, val in (
        ("_mtp_prefill_only", True),
        ("speculative_config", None),
        ("_distributed_sampling_owner", None),
    ):
        orig = getattr(runner, field)
        setattr(runner, field, val)
        distributed_spec_verify.precompile(runner)  # type: ignore[arg-type]
        setattr(runner, field, orig)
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
        Mode.TOPP_ONLY,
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
    assert calls == [("spec", Mode.TOPP_ONLY, 0, 2), ("plain", Mode.PURE_TEMP, 2, 3)]
    assert spec_out.shape == (2, 3)
    assert plain_out.shape == (1, 1)


def test_spec_verify_bucket_pairs_shared_across_precompile_callers(monkeypatch):
    """distributed_spec_verify.precompile and _precompile_rejection_sampler
    derive their bucket sweep from spec_verify_bucket_pairs."""
    expected = [(32, 8), (64, 16)]
    pair_calls = 0

    def fake_pairs(runner):
        nonlocal pair_calls
        pair_calls += 1
        return list(expected)

    monkeypatch.setattr(distributed_spec_verify, "spec_verify_bucket_pairs", fake_pairs)
    monkeypatch.setattr(distributed_spec_verify, "synchronize_tensors", lambda _o: None)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda _o: None)
    monkeypatch.delenv("TPU_PARALLEL_PRECOMPILE", raising=False)

    dist_seen: list[tuple[int, int]] = []
    rej_seen: list[tuple[int, int]] = []

    class _RecSampler:
        synthetic_conditional_rates = None
        synthetic_mode = False

        def __call__(self, *, draft_token_ids, num_draft_tokens, **_kw):
            rej_seen.append((draft_token_ids.shape[0], num_draft_tokens.shape[0]))
            return draft_token_ids

    owner = SimpleNamespace(
        lm_head=SimpleNamespace(tp_size=2, num_embeddings_per_partition=16)
    )
    runner = SimpleNamespace(
        _is_async_drafter=True,
        _distributed_sampling_owner=owner,
        _greedy_head_owner=None,
        _mtp_prefill_only=False,
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        rejection_sampler=_RecSampler(),
        model_config=SimpleNamespace(get_hidden_size=lambda: 4),
        vocab_size=32,
        _hidden_states_dtype=torch.bfloat16,
        device="cpu",
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _topk_candidate_blocks=lambda: 0,
        spec_bonus_and_target_logits=lambda logits, b_idx, _t_idx: (b_idx, logits),
        spec_gather_bonus_and_target_logits=lambda logits, b_idx, _t_idx: (
            b_idx,
            logits,
        ),
        verify_distributed_spec=lambda h, _d, dl, *_a, **_kw: (
            dist_seen.append((h.shape[0], dl.shape[0]))
            or torch.zeros((dl.shape[0], 4), dtype=torch.int32)
        ),
    )
    distributed_spec_verify.precompile(runner)  # type: ignore[arg-type]
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    assert pair_calls == 2
    assert dist_seen[:: len(distributed_sampling_ops.SPEC_VERIFY_MODES)] == expected
    assert rej_seen[::3] == expected
