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
"""End-to-end tests of Reflection Beam with the DFlash2 drafter on TPU.

Runs the small dummy Beam of test_generate_beam.py and a 2-layer drafter of the
released architecture and matching KV geometry on dummy weights (TP=1 on
default BF16 KV cache, TP=2 on FP8 KV cache with HND layout). Greedy speculative
decoding must reproduce target-only greedy decoding, both with dummy weights and
when an oracle wrapper forces draft acceptances.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from vllm import LLM

from tests.distributed.tpu_test_utils import isolated_tpu_launch_env
from tests.entrypoints.llm.spec_decode_test_utils import (
    SPEC_NUM_DRAFTS_METRIC,
    read_spec_counters,
    shutdown_llm,
    sum_metric_counter,
)
from tests.entrypoints.llm.test_generate_beam import (
    BLOCK,
    GREEDY,
    HF_OVERRIDES,
    MAX_MODEL_LEN,
    MODEL_NAME,
    PAST_WINDOW_LEN,
    SHORT_LEN,
    WINDOW,
    _assert_greedy_close,
    _cache_misses,
    _graph_breaks,
    _kv_cache_group_windows,
    _reinit_weights,
    _token_ids,
)

pytestmark = [pytest.mark.tpu_test, pytest.mark.timeout(1800)]

NUM_SPECULATIVE_TOKENS = 7
# Shorter than PAST_WINDOW_LEN, so drafting runs past the drafter's window.
DRAFT_WINDOW = 128
DRAFT_CONFIG = {
    "architectures": ["DFlash2BeamDraftModel"],
    "model_type": "qwen3",
    "is_causal": False,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention"] * 2,
    # Qwen3Config drops sliding_window unless use_sliding_window is True.
    "use_sliding_window": True,
    "sliding_window": DRAFT_WINDOW,
    "hidden_size": HF_OVERRIDES["hidden_size"],
    "intermediate_size": 512,
    "num_attention_heads": 2,
    # Matches the target's KV geometry so KV pages align.
    "num_key_value_heads": HF_OVERRIDES["num_key_value_heads"],
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": MAX_MODEL_LEN,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "hidden_act": "silu",
    "torch_dtype": "bfloat16",
    "dflash_config": {
        "target_layer_ids": [0, 1],
        "mask_token_id": 151669,
        "block_size": 16,
        "selector_rank": 32,
        "selector_top_k": 16,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "final_logit_softcapping": 30,
    },
}
PROMPTS = [_token_ids(SHORT_LEN), _token_ids(PAST_WINDOW_LEN)]


def _make_draft_dir(tmp_path_factory, name, num_kv_heads):
    path = tmp_path_factory.mktemp(name)
    config = {**DRAFT_CONFIG, "num_key_value_heads": num_kv_heads}
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _engine(hf_overrides=HF_OVERRIDES, **kwargs) -> LLM:
    llm = LLM(
        model=MODEL_NAME,
        load_format="dummy",
        dtype="bfloat16",
        hf_overrides=hf_overrides,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        attention_backend="CUSTOM",
        block_size=BLOCK,
        disable_log_stats=False,
        **kwargs,
    )
    try:
        # Reaches the target only; the drafter keeps its dummy weights.
        llm.apply_model(_reinit_weights)
    except BaseException:
        shutdown_llm(llm)
        raise
    return llm


def _generate(llm: LLM, prompts):
    return llm.generate([{"prompt_token_ids": p} for p in prompts], GREEDY)


def _draft_attention(worker) -> tuple[list[tuple[str, bool, object]], str | None]:
    """Per draft layer: impl class, causality, window; plus fixed stage."""
    drafter = worker.model_runner.drafter
    layers = [
        (type(impl).__name__, impl.use_causal_mask, impl.sliding_window)
        for impl in drafter._draft_attn_impls()
    ]
    return layers, drafter._draft_fixed_length_stage()


def _install_oracle_drafter(worker, oracle_tokens: list[int]) -> None:
    """Replaces draft token picks with target-reference tokens by position."""
    drafter = worker.model_runner.drafter
    orig = drafter._dflash_forward_and_sample
    table = torch.tensor(oracle_tokens, dtype=torch.int32, device=drafter.runner.device)

    def _oracle(input_ids, positions, block_size):
        draft_ids, hidden = orig(input_ids, positions, block_size)
        num_block_tokens = (hidden.shape[0] // block_size) * block_size
        mask_pos = positions[:num_block_tokens].view(-1, block_size)[:, 1:]
        return table[mask_pos].to(draft_ids.dtype), hidden

    drafter._dflash_forward_and_sample = _oracle


def _run_pair(
    draft_dir,
    *,
    tp_size=1,
    hf_overrides=HF_OVERRIDES,
    kv_cache_dtype="auto",
    kv_cache_layout=None,
):
    """Runs target-only greedy then speculative greedy, returning metrics."""
    spec = {
        "method": "dflash",
        "model": draft_dir,
        "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
    }
    with pytest.MonkeyPatch.context() as monkeypatch, isolated_tpu_launch_env():
        monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        if kv_cache_layout is not None:
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", kv_cache_layout)
        else:
            monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        ref_llm = _engine(
            hf_overrides=hf_overrides,
            tensor_parallel_size=tp_size,
            kv_cache_dtype=kv_cache_dtype,
        )
        try:
            reference = _generate(ref_llm, PROMPTS)
            vocab_size = ref_llm.llm_engine.vllm_config.model_config.get_vocab_size()
        finally:
            shutdown_llm(ref_llm)

        llm = _engine(
            hf_overrides=hf_overrides,
            tensor_parallel_size=tp_size,
            kv_cache_dtype=kv_cache_dtype,
            speculative_config=spec,
        )
        try:
            outputs = _generate(llm, PROMPTS)
            misses_before = llm.llm_engine.collective_rpc(_cache_misses)
            # Same buckets, one position further: new lengths, no new compilation.
            _generate(llm, [p + p[-1:] for p in PROMPTS])
            misses_after = llm.llm_engine.collective_rpc(_cache_misses)
            graph_breaks = llm.llm_engine.collective_rpc(_graph_breaks)
            kv_windows = llm.llm_engine.collective_rpc(_kv_cache_group_windows)
            draft_attention = llm.llm_engine.collective_rpc(_draft_attention)
            draft_tokens, accepted_tokens = read_spec_counters(llm)
            num_drafts = sum_metric_counter(llm, SPEC_NUM_DRAFTS_METRIC)
            print(
                f"tp={tp_size} dummy drafter: "
                f"accepted={accepted_tokens:.0f}/{draft_tokens:.0f}"
            )

            # Force draft acceptances using the target's own greedy continuation.
            oracle_table = [0] * MAX_MODEL_LEN
            for prompt, ref in zip(PROMPTS, reference, strict=True):
                start = len(prompt)
                ref_tokens = list(ref.outputs[0].token_ids)
                oracle_table[start : start + len(ref_tokens)] = ref_tokens
            llm.llm_engine.collective_rpc(_install_oracle_drafter, args=(oracle_table,))
            oracle_outputs = _generate(llm, PROMPTS)
            draft_after, accepted_after = read_spec_counters(llm)
            num_drafts_after = sum_metric_counter(llm, SPEC_NUM_DRAFTS_METRIC)
            oracle_draft_tokens = draft_after - draft_tokens
            oracle_accepted_tokens = accepted_after - accepted_tokens
            oracle_num_drafts = num_drafts_after - num_drafts
            print(
                f"tp={tp_size} oracle drafter: "
                f"accepted={oracle_accepted_tokens:.0f}/{oracle_draft_tokens:.0f} "
                f"in {oracle_num_drafts:.0f} steps"
            )
            return SimpleNamespace(
                reference=reference,
                outputs=outputs,
                oracle_outputs=oracle_outputs,
                vocab_size=vocab_size,
                draft_tokens=draft_tokens,
                accepted_tokens=accepted_tokens,
                oracle_draft_tokens=oracle_draft_tokens,
                oracle_accepted_tokens=oracle_accepted_tokens,
                oracle_num_drafts=oracle_num_drafts,
                misses_before=misses_before,
                misses_after=misses_after,
                graph_breaks=graph_breaks,
                kv_windows=kv_windows,
                draft_attention=draft_attention,
            )
        finally:
            shutdown_llm(llm)


@pytest.fixture(scope="module")
def tp1_runs(tmp_path_factory):
    draft_dir = _make_draft_dir(
        tmp_path_factory, "beam_dflash2_tp1", HF_OVERRIDES["num_key_value_heads"]
    )
    return _run_pair(draft_dir, tp_size=1, hf_overrides=HF_OVERRIDES)


def test_greedy_speculative_decoding_matches_target_only(tp1_runs):
    for output, reference in zip(tp1_runs.outputs, tp1_runs.reference, strict=True):
        _assert_greedy_close(
            output.outputs[0], reference.outputs[0], tp1_runs.vocab_size
        )


def _assert_draft_attention(runs, expected_stage: str) -> None:
    """Every draft layer uses non-causal RPA backend in ``expected_stage``."""
    assert runs.draft_tokens > 0
    for layers, stage in runs.draft_attention:
        assert len(layers) == DRAFT_CONFIG["num_hidden_layers"]
        for impl_name, causal, window in layers:
            assert impl_name == "PallasBatchedRPAAttentionBackendImpl"
            assert causal is False
            assert window == DRAFT_WINDOW
        assert stage == expected_stage


def test_drafter_drafts(tp1_runs):
    _assert_draft_attention(tp1_runs, "prefill")


def test_warm_drafting_compiles_nothing_and_never_breaks(tp1_runs):
    assert tp1_runs.misses_after == tp1_runs.misses_before
    assert tp1_runs.graph_breaks == [0]


def test_draft_layers_form_their_own_sliding_group(tp1_runs):
    [windows] = tp1_runs.kv_windows
    assert DRAFT_WINDOW in windows
    assert {WINDOW, None} <= set(windows)


def _assert_oracle_acceptance(runs) -> None:
    """Asserts the oracle accepts most of each block and matches target greedy."""
    assert runs.oracle_draft_tokens > 0
    assert runs.oracle_num_drafts > 0
    accepted_per_step = runs.oracle_accepted_tokens / runs.oracle_num_drafts
    # Dummy weights leave target logits with BF16 near-ties that can flip across
    # verify vs target-only batch shapes; keep the floor well above 1 while
    # tolerating occasional verification flips below all 7 drafts.
    assert accepted_per_step >= NUM_SPECULATIVE_TOKENS // 2
    for output, reference in zip(runs.oracle_outputs, runs.reference, strict=True):
        _assert_greedy_close(output.outputs[0], reference.outputs[0], runs.vocab_size)


def test_oracle_drafter_accepts_and_matches_target(tp1_runs):
    _assert_oracle_acceptance(tp1_runs)


# At TP > 1 the drafter is sharded and stays on CUSTOM's batched RPA.
BATCHED_RPA_TP = 2
BATCHED_RPA_HF_OVERRIDES = {**HF_OVERRIDES, "num_key_value_heads": BATCHED_RPA_TP}


@pytest.fixture(scope="module")
def tp2_runs(tmp_path_factory):
    draft_dir = _make_draft_dir(tmp_path_factory, "beam_dflash2_tp2", BATCHED_RPA_TP)
    return _run_pair(
        draft_dir,
        tp_size=BATCHED_RPA_TP,
        hf_overrides=BATCHED_RPA_HF_OVERRIDES,
        kv_cache_dtype="fp8",
        kv_cache_layout="HND",
    )


@pytest.mark.multichip
def test_batched_rpa_greedy_speculative_decoding_matches_target_only(tp2_runs):
    for output, reference in zip(tp2_runs.outputs, tp2_runs.reference, strict=True):
        _assert_greedy_close(
            output.outputs[0], reference.outputs[0], tp2_runs.vocab_size
        )


@pytest.mark.multichip
def test_batched_rpa_runs_the_draft_layers(tp2_runs):
    """Every draft layer runs non-causal batched RPA and takes the DECODE stage."""
    _assert_draft_attention(tp2_runs, "decode")


@pytest.mark.multichip
def test_batched_rpa_drafting_compiles_nothing_warm(tp2_runs):
    assert tp2_runs.misses_after == tp2_runs.misses_before
    assert set(tp2_runs.graph_breaks) == {0}


@pytest.mark.multichip
def test_batched_rpa_oracle_drafter_accepts_and_matches_target(tp2_runs):
    _assert_oracle_acceptance(tp2_runs)
