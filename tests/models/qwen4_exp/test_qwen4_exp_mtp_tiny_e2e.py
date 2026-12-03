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
"""End-to-end check that MTP leaves a tiny Qwen4Exp's output unchanged.

The checkpoint is the tiny model of test_qwen4_exp_tiny_e2e.py plus an MTP
head: a copy of the target's QSA layer and final mixer, with zero
``fc_embedding`` and a least-squares ``fc_hidden`` that maps the target's
residual streams to the next token's embedding for most of the vocabulary
(and to a wrong successor for a fixed fraction so every acceptance count
0..K occurs). Because ``fc_embedding`` is zero, the draft depends strictly on
the target-to-draft residual streams handoff.

The model is served without MTP once, then with K=3 drafts:

- TP=1, async scheduling and the fused draft loop. Greedy tokens are the
  same, and so are the logprobs of the prompts that stay inside one cache
  block. Every acceptance count 0..K occurs, so every GDN and PLE checkpoint
  slot is read back. A prefix-cache hit reproduces the miss.
- TP=2. Greedy tokens are the same, the draft is accepted in part, and a
  prefix-cache hit reproduces the miss.
"""

from __future__ import annotations

import contextlib
import json
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tests.models.qwen4_exp.test_qwen4_exp_tiny_e2e import (
    LM_HEAD_SCALE,
    PROMPT_LENGTHS,
    _tiny_config,
)
from transformers import Qwen4ExpForCausalLM
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = [pytest.mark.tpu_test, pytest.mark.spawns_tpu_workers]

DECODE_STEPS = 24
NUM_SPEC = 3
# Fraction of vocabulary tokens fitted to a wrong successor in mtp.fc_hidden
# so partial acceptance spans every count 0..K.
DRAFT_MISS_FRACTION = 0.20
# The prompts that stay inside one cache block with their continuation.
# Serving with MTP raises the cache block size and takes 1 + K tokens per
# running request out of each step's token budget, so a longer prompt is
# prefilled in different chunks. The model's logprobs depend on where those
# chunks end, with or without MTP: without MTP, moving the 1000-token
# prompt's chunk ends to the ones MTP gives changed its logprobs by up to
# 0.08.
SAME_LOGPROB_PROMPTS = 3
# On TPU the two runs agreed exactly on these prompts, and a PLE checkpoint
# read from the wrong slot moved their logprobs by 0.1 or more.
LOGPROB_ATOL = 1e-3


def _make_checkpoint(path: Path) -> None:
    """Saves the tiny target of test_qwen4_exp_tiny_e2e.py with an MTP head."""
    # Seed only the CPU generator: torch.manual_seed would also claim the TPU.
    torch.default_generator.manual_seed(0)
    config = _tiny_config()
    model = Qwen4ExpForCausalLM(config).eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn(param.shape, generator=generator) * 0.02)
        permutation = torch.randperm(config.vocab_size, generator=generator)
        model.lm_head.weight.copy_(
            LM_HEAD_SCALE * model.model.embed_tokens.weight[permutation]
        )
    model.to(torch.bfloat16)
    model.save_pretrained(path, safe_serialization=True)

    # The MTP fields of the released config.json.
    config_path = path / "config.json"
    raw_config = json.loads(config_path.read_text())
    raw_config["mtp_num_hidden_layers"] = 1
    raw_config["mtp_use_dedicated_embeddings"] = False
    raw_config["mtp"] = {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": None,
        "num_hidden_layers": 1,
        "rope_theta": 10000000,
    }
    config_path.write_text(json.dumps(raw_config, indent=2))

    weights_path = path / "model.safetensors"
    tensors = load_file(str(weights_path))
    hidden = config.hidden_size

    # lm_head row j is LM_HEAD_SCALE * E[permutation[j]], so a hidden state near
    # E[c] predicts inv_perm[c]. Fit fc_hidden by least squares at unit RMS
    # scale so rms_norm(E[c]) @ A approximates rms_norm(E[inv_perm[c]]) (keeping
    # the projected residual above the random QSA layer's update, with a wrong
    # successor for DRAFT_MISS_FRACTION of tokens), while setting fc_embedding to
    # zero so the draft cannot succeed without the target's residual streams.
    inv_perm = torch.argsort(permutation)
    embeddings = model.model.embed_tokens.weight.float()
    normed = F.rms_norm(embeddings, (hidden,), eps=config.rms_norm_eps)
    target_tokens = inv_perm.clone()
    miss_mask = torch.rand(config.vocab_size, generator=generator) < DRAFT_MISS_FRACTION
    target_tokens[miss_mask] = (target_tokens[miss_mask] + 1) % config.vocab_size
    fit = torch.linalg.lstsq(normed, normed[target_tokens]).solution

    head = {
        "mtp.pre_fc_norm_embedding.weight": torch.zeros(hidden),
        "mtp.pre_fc_norm_hidden.weight": torch.zeros(hidden * config.hc_count),
        "mtp.fc_embedding.weight": torch.zeros(hidden, hidden),
        "mtp.fc_hidden.weight": fit.T.contiguous(),
    }
    # The target's last layer is its QSA layer.
    for source, target in (
        ("model.layers.3.", "mtp.layers.0."),
        ("model.hyper_connection_mixer.", "mtp.hyper_connection_mixer."),
    ):
        for name, tensor in tensors.items():
            if name.startswith(source):
                head[target + name.removeprefix(source)] = tensor.clone()
    tensors.update({name: tensor.to(torch.bfloat16) for name, tensor in head.items()})
    save_file(tensors, str(weights_path))


def _metric(llm: LLM, name: str) -> float:
    return sum(m.value for m in llm.get_metrics() if m.name == name)


def _accepted_per_position(llm: LLM) -> list[int]:
    rows = [
        m.values
        for m in llm.get_metrics()
        if m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
    ]
    return [int(sum(column)) for column in zip(*rows, strict=True)]


class _FusedLoopDrafter(Protocol):
    _mtp_fused_loop: object | None
    _mtp_fused_loop_warm: bool


class _FusedLoopWorker(Protocol):
    model_runner: _FusedLoopModelRunner


class _FusedLoopModelRunner(Protocol):
    drafter: _FusedLoopDrafter


def _fused_loop_state(worker: object) -> tuple[bool, bool]:
    drafter = cast("_FusedLoopWorker", worker).model_runner.drafter
    return drafter._mtp_fused_loop is not None, bool(drafter._mtp_fused_loop_warm)


_TPU_LAUNCH_ENV_KEYS = (
    "TORCH_TPU_TOPOLOGY",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
)


@contextlib.contextmanager
def _serve(
    model_path: str, *, num_spec: int, tp: int = 1, async_scheduling: bool = False
) -> Iterator[LLM]:
    speculative_config = (
        {"method": "mtp", "num_speculative_tokens": num_spec} if num_spec else None
    )
    # Save/restore TPU distributed bootstrap env vars mutated by TpuPlatform so
    # TP=2 tests do not leak a 2-chip TORCH_TPU_TOPOLOGY into subsequent TP=8
    # tests running in the same pytest process.
    saved_env = {key: os.environ.get(key) for key in _TPU_LAUNCH_ENV_KEYS}
    llm: LLM | None = None
    try:
        for key in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES"):
            os.environ.pop(key, None)
        llm = LLM(
            model=model_path,
            skip_tokenizer_init=True,
            max_model_len=2048,
            max_num_seqs=8,
            max_num_batched_tokens=256,
            compilation_config={"compile_sizes": [16, 64, 256]},
            tensor_parallel_size=tp,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.5,
            disable_log_stats=False,
            async_scheduling=async_scheduling,
            speculative_config=speculative_config,
        )
        yield llm
    finally:
        # The tests serve one configuration after another in this process,
        # and each needs the TPU the previous one held.
        try:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
        finally:
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _greedy(llm: LLM, prompts: list[list[int]]) -> SimpleNamespace:
    """Greedy continuations and the logprob of each generated token."""
    params = SamplingParams(
        temperature=0.0, max_tokens=DECODE_STEPS, ignore_eos=True, logprobs=0
    )
    outputs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params)
    return SimpleNamespace(
        tokens=[list(o.outputs[0].token_ids) for o in outputs],
        logprobs=[
            torch.tensor(
                [
                    step[token].logprob
                    for token, step in zip(
                        o.outputs[0].token_ids,
                        o.outputs[0].logprobs or [],
                        strict=True,
                    )
                ]
            )
            for o in outputs
        ],
    )


def _prefix_cache_hit_matches_miss(llm: LLM) -> bool:
    """Serves a fresh multi-block prompt twice: a miss, then a hit."""
    prompt = torch.randint(
        3, 512, (976,), generator=torch.Generator().manual_seed(999)
    ).tolist()
    hits = [_metric(llm, "vllm:prefix_cache_hits")]
    tokens = []
    for _ in range(2):
        tokens.append(_greedy(llm, [prompt]).tokens)
        hits.append(_metric(llm, "vllm:prefix_cache_hits"))
    return hits[1] == hits[0] and hits[2] > hits[1] and tokens[0] == tokens[1]


@pytest.fixture(scope="module")
def tiny_mtp(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """The checkpoint, the prompts, and what the target generates without MTP."""
    path = tmp_path_factory.mktemp("qwen4_exp_mtp_tiny")
    _make_checkpoint(path)
    generator = torch.Generator().manual_seed(2)
    prompts = [
        torch.randint(3, 512, (n,), generator=generator).tolist()
        for n in PROMPT_LENGTHS
    ]
    with _serve(str(path), num_spec=0) as llm:
        without_mtp = _greedy(llm, prompts)
    return SimpleNamespace(path=str(path), prompts=prompts, without_mtp=without_mtp)


def test_mtp_leaves_greedy_output_unchanged(
    tiny_mtp: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_TPU_FUSED_DRAFT_LOOP", "1")
    # For collective_rpc below.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with _serve(tiny_mtp.path, num_spec=NUM_SPEC, async_scheduling=True) as llm:
        with_mtp = _greedy(llm, tiny_mtp.prompts)
        drafts = _metric(llm, "vllm:spec_decode_num_drafts")
        accepted = _accepted_per_position(llm)
        prefix_cache_ok = _prefix_cache_hit_matches_miss(llm)
        fused_loop = llm.collective_rpc(_fused_loop_state)

    assert with_mtp.tokens == tiny_mtp.without_mtp.tokens
    for expected, actual in zip(
        tiny_mtp.without_mtp.logprobs[:SAME_LOGPROB_PROMPTS],
        with_mtp.logprobs[:SAME_LOGPROB_PROMPTS],
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=LOGPROB_ATOL)
    # A strictly decreasing chain means each acceptance count 0..K occurred,
    # so each checkpoint slot was the one read back at least once.
    assert len(accepted) == NUM_SPEC
    assert drafts > accepted[0] > accepted[1] > accepted[2] > 0, (drafts, accepted)
    assert prefix_cache_ok
    assert fused_loop == [(True, True)]


@pytest.mark.multichip
def test_mtp_leaves_greedy_output_unchanged_at_tp2(
    tiny_mtp: SimpleNamespace,
) -> None:
    with _serve(tiny_mtp.path, num_spec=NUM_SPEC, tp=2) as llm:
        with_mtp = _greedy(llm, tiny_mtp.prompts)
        drafted = _metric(llm, "vllm:spec_decode_num_draft_tokens")
        accepted = _metric(llm, "vllm:spec_decode_num_accepted_tokens")
        prefix_cache_ok = _prefix_cache_hit_matches_miss(llm)

    assert with_mtp.tokens == tiny_mtp.without_mtp.tokens
    assert 0 < accepted < drafted
    assert prefix_cache_ok
