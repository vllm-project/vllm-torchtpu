# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""CPU tests for GaaD (Grammar-as-a-Drafter) draft-row planning."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import SpeculativeConfig

from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.structured_decoding import gaad
from vllm_torchtpu.structured_decoding.gaad import (
    DRAFT_FLAG_GRAMMAR as G,
)
from vllm_torchtpu.structured_decoding.gaad import (
    DRAFT_FLAG_MODEL as M,
)
from vllm_torchtpu.structured_decoding.gaad import (
    GrammarCursor,
    plan_draft_row,
    plan_request,
    scheduled_flags,
)

# A JSON-like grammar `{"a":<free>}` whose one free slot takes "x" or "y".
VOCAB = {1: '{"', 2: "a", 3: '":', 4: '"', 5: ":", 7: "x", 8: "y", 9: "}", 10: "{"}
TEMPLATE = ['{"a":', None, "}"]
FREE = {7, 8}


class _Matcher:
    """Character-level matcher of TEMPLATE with xgrammar's matcher surface."""

    def __init__(self) -> None:
        self.part = 0
        self.offset = 0
        self.history: list[tuple[int, int]] = []

    def is_terminated(self) -> bool:
        return self.part == len(TEMPLATE)

    def find_jump_forward_string(self) -> str:
        if self.is_terminated() or TEMPLATE[self.part] is None:
            return ""
        return TEMPLATE[self.part][self.offset :]

    def accept_token(self, token: int) -> bool:
        state = (self.part, self.offset)
        if self.is_terminated():
            return False
        if TEMPLATE[self.part] is None:
            if token not in FREE:
                return False
            self.part, self.offset = self.part + 1, 0
        else:
            text = VOCAB.get(token, "")
            rest = TEMPLATE[self.part][self.offset :]
            if not text or not rest.startswith(text):
                return False
            self.offset += len(text)
            if self.offset == len(TEMPLATE[self.part]):
                self.part, self.offset = self.part + 1, 0
        self.history.append(state)
        return True

    def rollback(self, n: int) -> None:
        for _ in range(n):
            self.part, self.offset = self.history.pop()

    def fork(self) -> _Matcher:
        return copy.deepcopy(self)


class _Tokenizer:
    """Encodes by longest match over VOCAB, or by a fixed table."""

    def __init__(self, table: dict[str, list[int]] | None = None) -> None:
        self.table = table or {}
        self.calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        self.calls += 1
        if text in self.table:
            return list(self.table[text])
        tokens = []
        while text:
            tid, piece = max(
                ((t, s) for t, s in VOCAB.items() if text.startswith(s)),
                key=lambda ts: len(ts[1]),
            )
            tokens.append(tid)
            text = text[len(piece) :]
        return tokens


def _plan(model_draft, k=7, tokenizer=None, matcher=None):
    matcher = matcher or _Matcher()
    cursor = GrammarCursor(matcher, tokenizer or _Tokenizer())
    try:
        return plan_draft_row(model_draft, cursor, k)
    finally:
        cursor.rollback()


def test_grammar_fills_a_row_without_a_drafter():
    assert _plan([], k=7) == ([1, 2, 3], [G, G, G])


def test_row_stops_at_the_budget():
    assert _plan([], k=2) == ([1, 2], [G, G])


def test_forced_model_tokens_are_upgraded_and_free_ones_stay_model():
    # x at the free slot stays MODEL; the "}" after it is forced again.
    assert _plan([1, 2, 3, 7, 9]) == ([1, 2, 3, 7, 9], [G, G, G, M, G])


def test_grammar_fills_after_a_model_token():
    assert _plan([1, 2, 3, 8]) == ([1, 2, 3, 8, 9], [G, G, G, M, G])


def test_a_non_canonical_model_tokenization_is_cut():
    # '{' '"' 'a' spells the forced text but not its tokens: the row takes the
    # forced tokens instead of continuing from the drafter's tokenization.
    assert _plan([10, 4, 2, 3, 7]) == ([1, 2, 3], [G, G, G])


def test_a_model_token_the_grammar_rejects_is_cut():
    assert _plan([1, 2, 3, 9]) == ([1, 2, 3], [G, G, G])


def test_a_jump_the_grammar_rejects_anywhere_forces_nothing():
    # 'y' cannot follow '{"': the whole encoding is dropped, not its prefix.
    tokenizer = _Tokenizer({'{"a":': [1, 8, 3]})
    assert _plan([], tokenizer=tokenizer) == ([], [])


def test_planning_restores_the_matcher():
    matcher = _Matcher()
    _plan([1, 2, 3, 7], matcher=matcher)
    assert (matcher.part, matcher.offset, matcher.history) == (0, 0, [])


def test_a_jump_run_is_encoded_once():
    tokenizer = _Tokenizer()
    _plan([], tokenizer=tokenizer)
    # One encode for the run; looking past its end finds the free slot.
    assert tokenizer.calls == 1


def _request(**overrides):
    params = SimpleNamespace(
        logprobs=None,
        logprob_token_ids=None,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
    )
    grammar = SimpleNamespace(matcher=_Matcher(), is_terminated=lambda: False)
    fields = dict(
        request_id="r",
        is_prefill_chunk=False,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(grammar=grammar),
        sampling_params=params,
        max_tokens=100,
        num_output_tokens=0,
        spec_token_ids=[],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _manager(constraint_start=0):
    return SimpleNamespace(
        tokenizer=_Tokenizer(),
        _get_constraint_bounds=lambda request, spec: SimpleNamespace(
            constraint_start=constraint_start
        ),
    )


def test_plan_request_replaces_the_drafts():
    request = _request(spec_token_ids=[1, 2])
    assert plan_request(request, _manager(), 7) == [G, G, G]
    assert request.spec_token_ids == [1, 2, 3]


def test_plan_request_leaves_the_last_output_token_out_of_the_budget():
    request = _request(max_tokens=3, num_output_tokens=1)
    assert plan_request(request, _manager(), 7) == [G]
    assert request.spec_token_ids == [1]


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_prefill_chunk": True},
        {"num_output_placeholders": 1},
        {"structured_output_request": None},
        {
            "structured_output_request": SimpleNamespace(
                grammar=SimpleNamespace(is_terminated=lambda: False)
            )
        },
        {"sampling_params": SimpleNamespace(logprobs=1)},
        {
            "sampling_params": SimpleNamespace(
                logprobs=None,
                logprob_token_ids=[5],
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
            )
        },
        {
            "sampling_params": SimpleNamespace(
                logprobs=None,
                logprob_token_ids=None,
                presence_penalty=0.5,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
            )
        },
        {"max_tokens": 1},
    ],
)
def test_plan_request_skips(overrides):
    request = _request(spec_token_ids=[7], **overrides)
    assert plan_request(request, _manager(), 7) is None
    assert request.spec_token_ids == [7]


def test_plan_request_skips_while_reasoning():
    request = _request(spec_token_ids=[7])
    assert plan_request(request, _manager(constraint_start=1), 7) is None


def test_plan_request_skips_a_terminated_grammar():
    grammar = SimpleNamespace(matcher=_Matcher(), is_terminated=lambda: True)
    request = _request(structured_output_request=SimpleNamespace(grammar=grammar))
    assert plan_request(request, _manager(), 7) is None


def test_scheduled_flags_follow_the_scheduled_drafts():
    flags = scheduled_flags({"a": [G, G, M], "b": [G]}, {"a": [1, 2], "c": [5, 6]})
    assert flags == {"a": [G, G]}


def _vllm_config(speculative_config=None, async_scheduling=True, gaad=None):
    return SimpleNamespace(
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        additional_config={} if gaad is None else {"gaad": gaad},
    )


_STANDALONE = SimpleNamespace(
    method=gaad.GAAD_METHOD, model=None, num_speculative_tokens=7
)
_DRAFTER = SimpleNamespace(method="mtp", model=None, num_speculative_tokens=7)


def test_check_config_needs_gaad_for_standalone():
    with pytest.raises(ValueError, match="gaad entry"):
        gaad.check_config(_vllm_config(_STANDALONE))


def test_check_config_accepts_standalone_gaad():
    config = _vllm_config(_STANDALONE, async_scheduling=False, gaad={})
    gaad.check_config(config)


def test_check_config_needs_a_speculative_config():
    with pytest.raises(ValueError, match="speculative config"):
        gaad.check_config(_vllm_config(gaad={}))


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (True, "must be a dict"),
        ({"draft_token": 3}, "Unknown"),
        ({"draft_tokens": 0}, "from 1 to"),
        ({"draft_tokens": 8}, "from 1 to"),
        ({"draft_tokens": "3"}, "from 1 to"),
        ({"draft_tokens": True}, "from 1 to"),
    ],
)
def test_check_config_rejects_bad_options(options, match):
    with pytest.raises(ValueError, match=match):
        gaad.check_config(_vllm_config(_DRAFTER, gaad=options))


def test_check_config_accepts_valid_options():
    config = _vllm_config(_DRAFTER, async_scheduling=False, gaad={"draft_tokens": 3})
    gaad.check_config(config)


def test_check_config_leaves_other_configs_alone():
    config = _vllm_config(SimpleNamespace(method="ngram", model=None))
    gaad.check_config(config)
    assert config.scheduler_config.async_scheduling is True


def test_register_speculative_method_accepts_standalone_gaad():
    gaad.register_speculative_method()
    target_mc = MagicMock()
    target_mc.max_model_len = 2048
    target_mc.hf_overrides = None
    target_pc = SimpleNamespace(decode_context_parallel_size=1)
    spec_cfg = SpeculativeConfig(
        method="gaad",
        num_speculative_tokens=4,
        target_model_config=target_mc,
        target_parallel_config=target_pc,
    )
    assert spec_cfg.custom_method == "gaad"
    assert spec_cfg.method is None
    assert spec_cfg.draft_model_config is target_mc
    assert not spec_cfg.use_eagle()
    assert gaad.is_standalone(spec_cfg)
    gaad.check_config(_vllm_config(spec_cfg, async_scheduling=False, gaad={}))


def _manager_for(req_ids, enabled):
    manager = SpeculativeDecodingManager.__new__(SpeculativeDecodingManager)
    manager.runner = SimpleNamespace(
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(req_ids=req_ids),
        vllm_config=_vllm_config(_DRAFTER, gaad={} if enabled else None),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
    )
    return manager


def test_draft_flags_are_laid_out_like_the_drafts():
    manager = _manager_for(["x", "a", "b", "c"], enabled=True)
    flat = manager._flat_draft_flags(
        np.array([3, 0, 2], dtype=np.int32), {"a": [G, G, M], "c": [G]}, start_index=1
    )
    # a: its flags; b: no drafts; c: G then MODEL by default.
    assert flat.tolist() == [G, G, M, G, M]
    flags = manager._build_draft_flags_tensor(flat, 8)
    assert flags.tolist() == [G, G, M, G, M, 0, 0, 0]
    assert len(manager.runner._unfenced_h2d_sources) == 1
    assert manager.runner._unfenced_h2d_sources[0][0].tolist() == [
        G,
        G,
        M,
        G,
        M,
        0,
        0,
        0,
    ]


@pytest.mark.parametrize("enabled", [False, True])
def test_get_spec_decode_metadata_skips_draft_flags_when_gaad_disabled(
    monkeypatch, enabled
):
    manager = _manager_for(["a", "b"], enabled)
    manager._meta_cache_key = None
    manager._meta_cache = None
    manager._meta_cache_np = None
    manager.runner.input_ids_cpu = torch.arange(16, dtype=torch.int32)
    manager.runner.arange_np = np.arange(16, dtype=np.int32)
    manager.runner.num_tokens_paddings = [8, 16]

    calls = {"flat": 0, "build": 0}
    orig_flat = manager._flat_draft_flags
    orig_build = manager._build_draft_flags_tensor

    def spy_flat(*args, **kwargs):
        calls["flat"] += 1
        return orig_flat(*args, **kwargs)

    def spy_build(*args, **kwargs):
        calls["build"] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(manager, "_flat_draft_flags", spy_flat)
    monkeypatch.setattr(manager, "_build_draft_flags_tensor", spy_build)

    num_drafts = np.array([2, 1], dtype=np.int32)
    cu_tokens = np.array([3, 5], dtype=np.int32)
    flags_map = {"a": [G, M], "b": [M]}

    miss_meta = manager.get_spec_decode_metadata(
        num_drafts, cu_tokens, padded_num_reqs=2, scheduled_spec_decode_flags=flags_map
    )
    hit_meta = manager.get_spec_decode_metadata(
        num_drafts, cu_tokens, padded_num_reqs=2, scheduled_spec_decode_flags=flags_map
    )

    if enabled:
        assert calls == {"flat": 2, "build": 2}
        assert miss_meta.draft_flags is not None
        assert hit_meta.draft_flags is not None
        assert miss_meta.draft_flags.tolist()[:3] == [G, M, M]
        assert hit_meta.draft_flags.tolist()[:3] == [G, M, M]
    else:
        assert calls == {"flat": 0, "build": 0}
        assert miss_meta.draft_flags is None
        assert hit_meta.draft_flags is None


def test_grammar_rows_skip_the_lm_head():
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpeculativeDecodingManager,
    )

    # Request 0 drafts [G, M, G] (logits rows 0-2, bonus row 3); request 1
    # drafts [G, G] (rows 4-5, bonus row 6).
    logits, bonus, target = SpeculativeDecodingManager._skip_grammar_rows(
        np.array([3, 2]),
        np.array([G, M, G, G, G]),
        np.array([10, 11, 12, 13, 20, 21, 22]),
        np.array([3, 6]),
        np.array([0, 1, 2, 4, 5]),
    )
    # Only the MODEL draft's row and the bonus rows keep the LM head.
    assert logits.tolist() == [11, 13, 22]
    assert bonus.tolist() == [1, 2]
    # GRAMMAR drafts point at their request's bonus row.
    assert target.tolist() == [1, 0, 1, 2, 2]


def test_skip_grammar_rows_metadata_shapes_and_cache_bypass():
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpeculativeDecodingManager,
    )

    manager = SpeculativeDecodingManager.__new__(SpeculativeDecodingManager)
    manager._meta_cache_key = None
    manager._meta_cache = None
    manager._meta_cache_np = None
    manager.runner = SimpleNamespace(
        device=torch.device("cpu"),
        arange_np=np.arange(32, dtype=np.int32),
        num_tokens_paddings=[4, 8, 16],
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        input_ids_cpu=torch.arange(100, 132, dtype=torch.int32),
        vllm_config=_vllm_config(_DRAFTER, gaad={}),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
    )
    num_draft_tokens = np.array([3, 1], dtype=np.int32)
    cu_num_scheduled = np.array([4, 6], dtype=np.int32)
    flags = {"r0": [G, G, M], "r1": [G]}

    # 1. Non-skip populates _meta_cache (full 6 logits rows -> padded to 8).
    full_md = manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=False,
    )
    assert full_md.final_logits_indices.shape == (8,)
    assert full_md.target_logits_indices.shape == (8,)
    assert full_md.draft_token_ids.shape == (8,)
    assert full_md.draft_token_ids[:4].tolist() == [101, 102, 103, 105]

    # 2. Skip bypasses _meta_cache on read: final_logits_indices shrinks to 4
    # (3 kept rows: r0's MODEL + bonus, r1's bonus), while draft/target keep 8
    # and draft_token_ids still reads the unremapped token positions.
    skip_md = manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=True,
    )
    assert skip_md.final_logits_indices.shape == (4,)
    assert skip_md.final_logits_indices[:3].tolist() == [2, 3, 5]
    assert skip_md.bonus_logits_indices[:2].tolist() == [1, 2]
    assert skip_md.target_logits_indices.shape == (8,)
    assert skip_md.target_logits_indices[:4].tolist() == [1, 1, 0, 2]
    assert skip_md.draft_token_ids.shape == (8,)
    assert skip_md.draft_token_ids[:4].tolist() == [101, 102, 103, 105]

    # 3. Skip also bypassed _meta_cache on write: a fresh manager with skip
    # first followed by non-skip still produces the full 8-row result.
    manager._meta_cache_key = None
    manager._meta_cache = None
    manager._meta_cache_np = None
    manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=True,
    )
    assert manager._meta_cache is None
    after_skip_full = manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=False,
    )
    assert after_skip_full.final_logits_indices.shape == (8,)


def test_skip_grammar_rows_stays_cached_when_bucket_does_not_shrink():
    from vllm_torchtpu.runner.speculative_decoding_manager import (
        SpeculativeDecodingManager,
    )

    manager = SpeculativeDecodingManager.__new__(SpeculativeDecodingManager)
    manager._meta_cache_key = None
    manager._meta_cache = None
    manager._meta_cache_np = None
    manager.runner = SimpleNamespace(
        device=torch.device("cpu"),
        arange_np=np.arange(32, dtype=np.int32),
        # Smallest bucket is 16, so dropping 3 of 6 rows stays in bucket 16.
        num_tokens_paddings=[16, 32],
        input_batch=SimpleNamespace(req_ids=["r0", "r1"]),
        input_ids_cpu=torch.arange(100, 132, dtype=torch.int32),
        vllm_config=_vllm_config(_DRAFTER, gaad={}),
        _registered_h2d_sources=set(),
        _unfenced_h2d_sources=[],
    )
    num_draft_tokens = np.array([3, 1], dtype=np.int32)
    cu_num_scheduled = np.array([4, 6], dtype=np.int32)
    flags = {"r0": [G, G, M], "r1": [G]}

    md1 = manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=True,
    )
    assert md1.final_logits_indices.shape == (16,)
    assert manager._meta_cache is md1
    md2 = manager.get_spec_decode_metadata(
        num_draft_tokens,
        cu_num_scheduled,
        padded_num_reqs=4,
        scheduled_spec_decode_flags=flags,
        skip_grammar_rows=True,
    )
    assert md2.final_logits_indices is md1.final_logits_indices


def test_the_drafter_fills_only_its_share_of_the_row():
    assert gaad.draft_limit(_vllm_config(_DRAFTER, gaad={"draft_tokens": 1})) == 1
    # The drafter's x after the forced run is past its share; the grammar
    # still fills the row.
    request = _request(spec_token_ids=[1, 2, 3, 7])
    assert plan_request(request, _manager(), 7, 1) == [G, G, G]
    assert request.spec_token_ids == [1, 2, 3]


def test_a_skipped_request_keeps_the_drafters_share():
    skipped = _request(request_id="s", spec_token_ids=[7, 8, 9], is_prefill_chunk=True)
    scheduler = SimpleNamespace(
        structured_output_manager=_manager(),
        num_spec_tokens=7,
        running=[skipped],
        vllm_config=_vllm_config(_DRAFTER, gaad={"draft_tokens": 2}),
    )
    assert gaad.plan_running_requests(scheduler) == {}
    assert skipped.spec_token_ids == [7, 8]


def test_draft_limit_is_the_row_without_draft_tokens():
    assert gaad.draft_limit(_vllm_config(_DRAFTER)) == 7
    assert gaad.draft_limit(_vllm_config(_DRAFTER, gaad={})) == 7


@pytest.mark.parametrize("gaad_enabled", [True, False])
def test_patch_scheduler_plans_real_scheduler_with_xgrammar(
    monkeypatch, tmp_path, gaad_enabled
):
    import xgrammar
    from transformers import LlamaConfig
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    monkeypatch.setattr(Scheduler, "schedule", Scheduler.schedule)
    monkeypatch.setattr(Scheduler, "_tpu_gaad_patched", False, raising=False)
    monkeypatch.setattr(
        SchedulerOutput,
        "scheduled_spec_decode_flags",
        getattr(SchedulerOutput, "scheduled_spec_decode_flags", None),
        raising=False,
    )
    gaad.patch_scheduler()

    model_dir = tmp_path / "tiny-llama"
    LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=128,
    ).save_pretrained(model_dir)

    block_size = 16
    spec_config = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=7,
        prompt_lookup_max=3,
        prompt_lookup_min=1,
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(model_dir),
            tokenizer=str(model_dir),
            dtype="bfloat16",
            skip_tokenizer_init=True,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=128,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            async_scheduling=False,
            disable_hybrid_kv_cache_manager=True,
        ),
        cache_config=CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=spec_config,
        additional_config={"gaad": {"draft_tokens": 2}} if gaad_enabled else {},
    )
    num_blocks = 16
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.bfloat16,
                ),
            )
        ],
    )
    manager = StructuredOutputManager(vllm_config)
    manager.tokenizer = _Tokenizer()
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=manager,
        block_size=block_size,
    )

    ebnf = r'root ::= "{\"a\":" ("x" | "y") "}"'
    encoded_vocab = [VOCAB.get(i, f"<t{i}>") for i in range(16)]
    tokenizer_info = xgrammar.TokenizerInfo(encoded_vocab, vocab_size=16)
    compiler = xgrammar.GrammarCompiler(tokenizer_info)
    compiled = compiler.compile_grammar(xgrammar.Grammar.from_ebnf(ebnf))
    matcher = xgrammar.GrammarMatcher(compiled)

    params = SamplingParams(
        max_tokens=16,
        ignore_eos=True,
        structured_outputs=StructuredOutputsParams(grammar=ebnf),
    )
    request = Request(
        request_id="gaad-req",
        prompt_token_ids=[10, 4],
        sampling_params=params,
        pooling_params=None,
    )
    assert request.structured_output_request is not None
    request.structured_output_request.grammar = SimpleNamespace(
        matcher=matcher,
        is_terminated=matcher.is_terminated,
    )
    scheduler.requests[request.request_id] = request
    scheduler.kv_cache_manager.allocate_slots(request, request.num_tokens)
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = request.num_tokens
    request.append_output_token_ids(10)
    request.spec_token_ids = [1, 2, 3, 7]
    scheduler.running.append(request)

    output = scheduler.schedule()

    if gaad_enabled:
        assert output.scheduled_spec_decode_tokens == {"gaad-req": [1, 2, 3]}
        assert output.scheduled_spec_decode_flags == {"gaad-req": [G, G, G]}
        # Planning must roll the real xgrammar matcher back to its prior state.
        assert matcher.find_jump_forward_string() == '{"a":'
    else:
        assert output.scheduled_spec_decode_tokens == {"gaad-req": [1, 2, 3, 7]}
        assert output.scheduled_spec_decode_flags is None
