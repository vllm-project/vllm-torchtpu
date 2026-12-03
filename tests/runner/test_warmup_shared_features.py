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
"""Warmup/compile shared features (default off == main):
warm_spec_logits_lengths and the runner's direct_dispatch regions."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu import model_features
from vllm_torchtpu.compilation import direct_dispatch
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner import tpu_runner_async_output as glue
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

# A K=7 drafter at max_num_seqs 48: the served token buckets.
PADDINGS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512, 1024]


def _features(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        model_features, "_current", model_features.SharedFeatures(**kwargs)
    )


def _logits_runner(warmed: set, prefill_only: bool = False):
    runner = SimpleNamespace(
        _mtp_prefill_only=prefill_only,
        model_config=SimpleNamespace(get_hidden_size=lambda: 4),
        _hidden_states_dtype=torch.float32,
        device=torch.device("cpu"),
        num_tokens_paddings=PADDINGS,
        num_reqs_paddings=[8, 16, 32, 48],
        max_num_reqs=48,
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
        _precompile_timed=lambda name: contextlib.nullcontext(),
        compute_selected_logits=lambda h, i: warmed.add((h.shape[0], i.shape[0])),
    )
    runner._precompile_spec_logits_lengths = (
        TPUModelRunner._precompile_spec_logits_lengths.__get__(runner)
    )
    return runner


@pytest.mark.parametrize("enabled", [False, True])
def test_warm_spec_logits_lengths(monkeypatch, enabled):
    _features(monkeypatch, warm_spec_logits_lengths=enabled)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    warmed: set = set()
    TPUModelRunner._precompile_compute_selected_logits(_logits_runner(warmed))
    stock = {(t, r) for t, r in warmed if r in (8, 16, 32, 48)}
    extra = warmed - stock
    # The stock pass: request buckets up to min(num_tokens, max_num_reqs).
    assert (1024, 48) in stock and (8, 8) in stock
    if not enabled:
        assert extra == set()
        return
    # Verify lengths: token buckets up to the padded max_num_reqs * (1 + K),
    # 384 here, each with every num_tokens bucket at least that long.
    lengths = {r for _, r in extra}
    assert lengths == {4, 24, 64, 96, 128, 256, 384}
    assert all(t >= r for t, r in extra)
    assert (1024, 384) in extra and (256, 384) not in extra


def test_warm_spec_logits_lengths_skips_prefill_only_mtp(monkeypatch):
    """Prefill-only MTP verifies no drafts: no verify lengths to warm."""
    _features(monkeypatch, warm_spec_logits_lengths=True)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
    warmed: set = set()
    TPUModelRunner._precompile_compute_selected_logits(
        _logits_runner(warmed, prefill_only=True)
    )
    assert all(r in (8, 16, 32, 48) for _, r in warmed)


def test_direct_dispatch_rebinds_runner_regions(monkeypatch):
    names = (
        "_update_read_offsets_compiled",
        "_spec_seed_rows_compiled",
        "_subst_prefix_compiled",
        "_subst_prefix_extract_compiled",
        "_spec_tail_compiled",
        "_spec_tail_columns_compiled",
    )
    for name in names:
        monkeypatch.setattr(tpu_runner, name, getattr(tpu_runner, name))
    before = {name: getattr(tpu_runner, name) for name in names}
    assert not isinstance(
        tpu_runner._update_read_offsets_compiled, direct_dispatch.DirectDispatch
    )
    glue_names = (
        "_subtract_num_rejected_tokens_tpu",
        "_subtract_rejected_packed_tpu",
        "_extract_draft_token_ids_tpu",
    )
    for name in glue_names:
        monkeypatch.setattr(glue, name, getattr(glue, name))
    tpu_runner._install_direct_dispatch()
    after = {name: getattr(tpu_runner, name) for name in names}
    assert all(after[n] is not before[n] for n in names)
    assert all(
        isinstance(getattr(glue, n), direct_dispatch.DirectDispatch) for n in glue_names
    )
    assert isinstance(
        tpu_runner._update_read_offsets_compiled, direct_dispatch.DirectDispatch
    )
    # Idempotent.
    tpu_runner._install_direct_dispatch()
    assert all(getattr(tpu_runner, n) is after[n] for n in names)
