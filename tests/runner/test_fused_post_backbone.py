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
"""TPU_SPEC_FUSED_POST_BACKBONE host logic: which steps take the fused
post-backbone program (`_fused_post_reject`), the keys and sampler variant
its warm-up compiles, and the fused / fallback tally. Stand-in runner and
drafter, CPU only."""

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer

K = 7
TP = 8
MAX_REQS = 64
PADDINGS = [
    16,
    32,
    48,
    64,
    96,
    128,
    160,
    192,
    224,
    256,
    288,
    320,
    352,
    384,
    448,
    480,
    512,
]


class _Drafter(DFlashProposer):
    """The drafter state `_fused_post_reject` and the warm keys read."""

    block_size = K + 1
    bucketed_drafts = True
    use_confidence_head = False

    def __init__(self, md):
        self.md = md
        self.fold = True

    def _fold_applies(self, chunk):
        return self.fold

    def _get_padded_len(self, target_len):
        return -(-target_len // 16) * 16

    def _max_chunk_reqs(self):
        return MAX_REQS

    def _build_draft_layer_metadata(self, attn_metadata):
        return (self.md,) * 5


class _Sampler:
    """`RejectionSampler.row_split_for` at TP ranks from 32 verify rows."""

    synthetic_mode = True

    def row_split_for(self, num_rows, vocab, has_draft_probs):
        if num_rows % TP or num_rows < 32:
            return ()
        return (torch.zeros(1, dtype=torch.int32), TP)


class _Runner(TPUModelRunner):
    _is_async_drafter = True
    _fence_spec_kv_under_token_copy = False

    def __init__(self):
        ctx = types.SimpleNamespace(
            query_start_loc=torch.zeros(MAX_REQS + 1, dtype=torch.int32),
            seq_lens=torch.zeros(MAX_REQS, dtype=torch.int32),
            request_distribution=torch.zeros(3, dtype=torch.int32),
        )
        self.attn_ctx = ctx
        self.drafter = _Drafter(
            types.SimpleNamespace(
                query_start_loc=ctx.query_start_loc,
                seq_lens=ctx.seq_lens,
                request_distribution=ctx.request_distribution,
            )
        )
        self.rejection_sampler = _Sampler()
        self.speculative_config = types.SimpleNamespace(
            num_speculative_tokens=K, draft_tensor_parallel_size=TP
        )
        self.scheduler_config = types.SimpleNamespace(async_scheduling=True)
        self._pp_is_last = True
        self.is_pooling_model = False
        self._mtp_prefill_only = False
        self.input_batch = types.SimpleNamespace(
            all_greedy=False, max_num_logprobs=None, req_id_to_index={}
        )
        self._min_tokens = types.SimpleNamespace(any_in=lambda req_ids: False)
        self._is_dspark_pd_producer = False
        self.mamba_slot_read_offsets = None
        self._lm_head_dump = None
        self.num_tokens_paddings = PADDINGS
        self.num_reqs_paddings = [8, 16, 32, 64]
        self.max_num_reqs = MAX_REQS
        self.vocab_size = 200064
        self.variant = (0, True, False)

    def _dp_lockstep_enabled(self):
        return False

    def _verify_row_scoped_armed(self):
        return True

    def _fused_post_variant(self, num_reqs):
        return self.variant


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_BACKBONE", "1")
    monkeypatch.setenv("TPU_SAMPLER_KEYED_RNG", "1")
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", raising=False)


def _warmed(r):
    r._fused_post_logits_dtype = torch.bfloat16
    r._fused_post_keys = frozenset(r._fused_post_warm_keys())
    r._fused_post_variants = ((0, True, False),)
    return r


def _step(num_reqs):
    """A pure decode step of ``num_reqs`` requests at K drafts: the
    eligibility arguments after the runner."""
    tokens = tpu_runner._get_padded_token_len(PADDINGS, num_reqs * (1 + K))
    padded = tpu_runner._get_padded_num_reqs_with_upper_limit(num_reqs, MAX_REQS)
    md = types.SimpleNamespace(
        draft_token_ids=torch.zeros(tokens, dtype=torch.int32),
        fine_logits_indices=None,
        synthetic_output=None,
        synthetic_verify=None,
        draft_lengths_cpu=np.full(padded, K, dtype=np.int32),
        draft_lengths=torch.full((padded,), K, dtype=torch.int32),
    )
    return dict(
        scheduler_output=types.SimpleNamespace(has_structured_output_requests=False),
        md=md,
        num_chunks=1,
        num_reqs=num_reqs,
        row_scoped=tokens >= 32,
        num_tokens_padded=tokens,
        logits_rows=tokens,
    )


def _reject(r, kw):
    return r._fused_post_reject(
        kw["scheduler_output"],
        kw["md"],
        kw["num_chunks"],
        kw["num_reqs"],
        r.attn_ctx,
        {},
        kw["row_scoped"],
        kw["num_tokens_padded"],
        kw["logits_rows"],
    )


def test_flags_declared_and_off_by_default(monkeypatch):
    for name in (
        "TPU_SPEC_FUSED_POST_BACKBONE",
        "TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS",
        "TPU_SPEC_FUSED_POST_BACKBONE_CHECK",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
    assert not envs.TPU_SPEC_FUSED_POST_BACKBONE
    assert envs.TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS == 0
    assert not envs.TPU_SPEC_FUSED_POST_BACKBONE_CHECK


@pytest.mark.parametrize("num_reqs", [2, 4, 16, 64])
def test_served_decode_steps_are_fused(env, num_reqs):
    r = _warmed(_Runner())
    assert _reject(r, _step(num_reqs)) is None


def _set(obj, path, value):
    *parents, leaf = path.split(".")
    for p in parents:
        obj = getattr(obj, p)
    setattr(obj, leaf, value)


DISQUALIFIERS = [
    ("unwarmed", lambda r, kw: _set(r, "_fused_post_logits_dtype", None)),
    ("sched", lambda r, kw: _set(r, "scheduler_config.async_scheduling", False)),
    (
        "drafter",
        lambda r, kw: _set(r, "speculative_config.draft_tensor_parallel_size", 1),
    ),
    ("chunks", lambda r, kw: kw.update(num_chunks=2)),
    ("md", lambda r, kw: _set(kw["md"], "synthetic_output", torch.zeros(1))),
    ("draft_len", lambda r, kw: kw["md"].draft_lengths_cpu.__setitem__(0, K - 1)),
    ("greedy", lambda r, kw: _set(r, "input_batch.all_greedy", True)),
    ("keyed", lambda r, kw: _set(r, "rejection_sampler", None)),
    ("features", lambda r, kw: _set(r, "input_batch.max_num_logprobs", 5)),
    ("misc", lambda r, kw: _set(r, "_lm_head_dump", object())),
    ("fold", lambda r, kw: _set(r, "drafter.fold", False)),
    ("draft_md", lambda r, kw: _set(r, "drafter.md.seq_lens", torch.zeros(1))),
    ("key", lambda r, kw: kw.update(row_scoped=False)),
    ("variant", lambda r, kw: _set(r, "variant", (0, True, True))),
]


@pytest.mark.parametrize(
    "reason,mutate", DISQUALIFIERS, ids=[d[0] for d in DISQUALIFIERS]
)
def test_each_disqualifier_names_its_reason(env, reason, mutate):
    r = _warmed(_Runner())
    kw = _step(16)
    mutate(r, kw)
    assert _reject(r, kw) == reason


def test_flag_off_rejects(monkeypatch):
    monkeypatch.delenv("TPU_SPEC_FUSED_POST_BACKBONE", raising=False)
    assert _reject(_warmed(_Runner()), _step(16)) == "off"


def test_cap_rejects_and_trims_warm_keys(env, monkeypatch):
    monkeypatch.setenv("TPU_SPEC_FUSED_POST_BACKBONE_MAX_TOKENS", "128")
    r = _warmed(_Runner())
    assert max(k[0] for k in r._fused_post_keys) == 128
    assert _reject(r, _step(16)) is None
    assert _reject(r, _step(17)) == "cap"


def test_warm_keys_cover_every_request_count(env):
    r = _Runner()
    keys = r._fused_post_warm_keys()
    assert len(keys) == len(set(keys))
    for num_reqs in range(1, MAX_REQS + 1):
        kw = _step(num_reqs)
        key = (
            kw["num_tokens_padded"],
            kw["logits_rows"],
            kw["md"].draft_lengths.shape[0],
            r.drafter._get_padded_len(num_reqs * (K + 1)),
            kw["row_scoped"],
        )
        assert key in keys, (num_reqs, key)
    # The row-scoped head exactly where the row split applies (32+ rows here).
    assert {k[0] for k in keys if not k[4]} == {16}


def test_warm_keys_drop_rows_past_the_glue_length(env, monkeypatch):
    r = _Runner()
    monkeypatch.setattr(_Runner, "_spec_glue_rejected_len", lambda self: 16)
    assert max(k[2] for k in r._fused_post_warm_keys()) == 16


@pytest.mark.parametrize(
    "defaults,want",
    [
        ({"temperature": 1.0, "top_p": 0.95}, (0, True, False)),
        ({"temperature": 1.0}, (0, False, True)),
        ({"temperature": 0.0, "top_p": 0.95}, (0, False, True)),
        ({"temperature": 1.0, "top_k": 50, "top_p": 0.95}, (0, True, True)),
    ],
)
def test_warm_variant_is_the_default_params_variant(defaults, want):
    r = _Runner()
    r.model_config = types.SimpleNamespace(get_diff_sampling_param=lambda: defaults)
    r._topk_candidate_blocks = lambda: 0
    assert r._fused_post_warm_variants() == (want,)


def test_warm_variant_topk_candidates():
    r = _Runner()
    r.model_config = types.SimpleNamespace(
        get_diff_sampling_param=lambda: {"temperature": 1.0, "top_k": 20}
    )
    r._topk_candidate_blocks = lambda: 64
    assert r._fused_post_warm_variants() == ((64, True, True),)


def test_tally_counts_and_logs_reasons(monkeypatch):
    monkeypatch.setattr(_Runner, "_FUSED_POST_TALLY_EVERY", 4)
    lines = []
    monkeypatch.setattr(
        tpu_runner.logger, "info", lambda msg, *args: lines.append(msg % args)
    )
    r = _Runner()
    for reason in (None, "key", None, "key"):
        r._fused_post_last_reason = reason
        assert r._fused_post_tally(reason is None) == (reason is None)
    assert r._fused_post_counts == [4, 2]
    assert len(lines) == 1
    assert "fused 2 / 4" in lines[0] and "'key': 2" in lines[0]
