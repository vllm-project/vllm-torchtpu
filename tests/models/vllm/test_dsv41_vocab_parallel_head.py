# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight layout and model-side eligibility for EP vocabulary sharding."""

from types import SimpleNamespace

import pytest

from vllm_torchtpu.models.vllm.deepseek_v41.common import vocab_parallel_head

WORLD, VOCAB, WIDTH = 8, 384, 64


def _head_setup(monkeypatch, vocab=VOCAB, width=WIDTH, device="cpu", **changes):
    """An LM head, logits processor and vLLM config as DeepSeek-V4.1 Flash
    serves them on 8 EP ranks with DP lockstep, 64 requests and DSpark K=5,
    with ``changes`` applied."""
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm_torchtpu.distributed import ep_mesh

    monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda: list(range(WORLD)))
    monkeypatch.setattr(ep_mesh, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: WORLD)
    monkeypatch.setenv("TPU_DEEPSEEK_V41_EP_VOCAB", "1")
    monkeypatch.delenv("TPU_GREEDY_HEAD_BACKEND", raising=False)
    lm_head = torch.nn.Module()
    lm_head.weight = torch.nn.Parameter(
        torch.zeros(vocab, width, dtype=torch.bfloat16, device=device),
        requires_grad=False,
    )
    lm_head.quant_method = UnquantizedEmbeddingMethod()
    lm_head.bias = None
    processor = SimpleNamespace(
        logits_as_input=False,
        soft_cap=None,
        scale=1.0,
        org_vocab_size=vocab,
        head_dtype=None,
    )
    parallel = SimpleNamespace(
        data_parallel_size=WORLD,
        enable_expert_parallel=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=5,
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(to_dict=dict)),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        lora_config=None,
    )
    for name, value in changes.items():
        if name == "greedy_head_backend":
            monkeypatch.setenv("TPU_GREEDY_HEAD_BACKEND", value)
        elif name == "world_size":
            monkeypatch.setattr(
                torch.distributed, "get_world_size", lambda value=value: value
            )
        elif name == "ep_ranks":
            ranks = list(range(value))
            monkeypatch.setattr(ep_mesh, "ep_device_ids", lambda ranks=ranks: ranks)
        elif name == "quantized":
            lm_head.quant_method = object()
        elif name == "bias":
            lm_head.bias = torch.nn.Parameter(torch.zeros(vocab), requires_grad=False)
        elif name == "max_num_seqs":
            config.scheduler_config.max_num_seqs = value
        elif name == "sample_from_anchor":
            draft = config.speculative_config.draft_model_config
            draft.hf_config.to_dict = lambda value=value: {"sample_from_anchor": value}
        elif hasattr(parallel, name):
            setattr(parallel, name, value)
        else:
            setattr(processor, name, value)
    return lm_head, processor, config


def test_measured_setup_splits_the_head(monkeypatch):
    head = _head_setup(monkeypatch)
    assert vocab_parallel_head.whole_head_reason(*head) is None


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"data_parallel_size": 1}, "DP lockstep"),
        ({"enable_expert_parallel": False}, "DP lockstep"),
        ({"greedy_head_backend": "pallas"}, "TPU_GREEDY_HEAD_BACKEND=pallas"),
        ({"tensor_parallel_size": 2}, "TP1"),
        ({"scale": 0.5}, "scaled"),
        ({"soft_cap": 30.0}, "soft-capped"),
        ({"bias": True}, "bias"),
        ({"quantized": True}, "quantized"),
        ({"ep_ranks": 1}, "EP over 2 or more ranks"),
        ({"ep_ranks": 7}, "divisible by 7"),
        ({"world_size": 2 * WORLD}, "whole world of 16 ranks"),
    ],
)
def test_unsupported_setups_keep_the_whole_head(monkeypatch, changes, reason):
    lm_head, processor, config = _head_setup(monkeypatch, **changes)
    weight = lm_head.weight
    assert reason in vocab_parallel_head.whole_head_reason(lm_head, processor, config)
    assert not vocab_parallel_head.shard_lm_head(lm_head, processor, config)
    assert lm_head.weight is weight
    assert not vocab_parallel_head.is_vocab_parallel(lm_head)


def test_auto_bf16_verify_is_not_replaced_by_fp32(monkeypatch):
    import torch

    from vllm_torchtpu.kernels import fused_greedy_head

    monkeypatch.setattr(fused_greedy_head, "get_device_name", lambda: "TPU v7")
    setup = _head_setup(
        monkeypatch,
        vocab=129280,
        width=5120,
        device="meta",
        max_num_seqs=48,
        head_dtype=torch.float32,
    )
    assert "BF16 verify" in vocab_parallel_head.whole_head_reason(*setup)
    monkeypatch.setenv("TPU_GREEDY_HEAD_BACKEND", "logits")
    assert vocab_parallel_head.whole_head_reason(*setup) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_any_replica_veto_leaves_shared_head_intact(monkeypatch, bad):
    import torch

    from vllm_torchtpu.distributed import ep_mesh

    head, processor, config = _head_setup(monkeypatch)
    weight = head.weight
    table = torch.ones(VOCAB, 3, dtype=torch.bfloat16)
    if bad is not None:
        table[-1, 0] = bad  # Not an anchor; the load-time check must still veto.

    def vote(local, *, op, group):
        assert op == torch.distributed.ReduceOp.MIN and group == "ep-cpu"
        assert bool(local) == (bad is None)
        local.zero_()  # A peer can veto even when our own table is finite.

    monkeypatch.setattr(
        ep_mesh, "get_ep_group", lambda: SimpleNamespace(cpu_group="ep-cpu")
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    assert not vocab_parallel_head.shard_lm_head(
        head, processor, config, markov_w1=table
    )
    assert head.weight is weight and not vocab_parallel_head.is_vocab_parallel(head)
