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
from model_features_test_utils import turn_on

from vllm_torchtpu.compilation import direct_dispatch
from vllm_torchtpu.runner import spec_step_glue, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

# A K=7 drafter at max_num_seqs 48: the served token buckets.
PADDINGS = [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512, 1024]


def _features(monkeypatch, **kwargs) -> None:
    turn_on(monkeypatch, **kwargs)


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
        # StructuredDecodingManager's verify rows: the padded 48 * (1 + 7).
        structured_decoding_manager=SimpleNamespace(
            target_grammar_bitmask_cpu=torch.zeros(384, 1)
        ),
    )
    for name in ("_precompile_spec_logits_lengths", "_verify_logits_paddings"):
        setattr(runner, name, getattr(TPUModelRunner, name).__get__(runner))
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


# Each runner glue region and the module that builds it.
RUNNER_REGIONS = {
    "_update_read_offsets_compiled": tpu_runner,
    "_spec_seed_rows_compiled": tpu_runner,
    "subst_prefix_compiled": spec_step_glue,
    "subst_prefix_extract_compiled": spec_step_glue,
    "spec_tail_compiled": spec_step_glue,
    "spec_tail_columns_compiled": spec_step_glue,
}


def _region(name: str) -> direct_dispatch._CallTimeCompile:
    """The `tpu_compile` region behind a runner glue region (under
    `static_shape_args_owned` for four of them)."""
    region = getattr(RUNNER_REGIONS[name], name)
    if not isinstance(region, direct_dispatch._CallTimeCompile):
        region = region.__wrapped__
    assert isinstance(region, direct_dispatch._CallTimeCompile), name
    return region


def test_runner_regions_are_built_with_tpu_compile():
    """Each glue region picks DirectDispatch or torch.compile at its first
    call, by SharedFeatures.direct_dispatch then."""
    for name in RUNNER_REGIONS:
        _region(name)


def _region_args(name: str, gen: torch.Generator, device) -> tuple:
    """Arguments of one glue region at a fixed shape, values from `gen`."""

    def ints(*shape, high=8, dtype=torch.int32):
        return torch.randint(0, high, shape, generator=gen, dtype=dtype).to(device)

    def tokens(rows, cols):
        t = torch.randint(0, 100, (rows, cols), generator=gen, dtype=torch.int32)
        t[1:, -1] = tpu_runner.INVALID_TOKEN_ID
        return t.to(device)

    if name == "_update_read_offsets_compiled":
        # Distinct slots: a repeated index_put_ index has no defined winner.
        slots = torch.randperm(16, generator=gen)[:8].to(torch.int32).to(device)
        groups = [slots[:4].clone(), slots[4:].clone()]
        num_reqs = torch.tensor(int(ints(1, high=4)[0]) + 1, dtype=torch.int32)
        return (ints(16), groups, tokens(4, 3), num_reqs.to(device))
    if name == "_spec_seed_rows_compiled":
        packed = ints(3, 6, high=16, dtype=torch.long)
        packed[:, 1:3] = ints(3, 2, high=2, dtype=torch.long)
        return (ints(16, high=2), packed, 2, 8)
    if name == "subst_prefix_compiled":
        return (ints(4, 3, high=100, dtype=torch.long), 8, torch.int32)
    if name == "subst_prefix_extract_compiled":
        return (
            ints(4, 3, high=100, dtype=torch.long),
            8,
            torch.int32,
            ints(8),
            ints(4, high=7),
        )
    if name == "spec_tail_columns_compiled":
        return (
            tokens(4, 3),
            ints(4, high=3),
            2,
            16,
            None,
            ints(4, high=100),
            ints(4, high=100),
        )
    assert name == "spec_tail_compiled"
    return (tokens(4, 3), ints(4, 2, high=100), ints(4, high=3), 4, None, 16)


def _flat(out) -> list:
    """The tensors of a (nested) result or argument tuple, on the CPU."""
    if isinstance(out, torch.Tensor):
        return [out.cpu()]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _flat(o)]
    return []


def _cpu(args: tuple) -> tuple:
    return tuple(
        a.cpu().clone()
        if isinstance(a, torch.Tensor)
        else [t.cpu().clone() for t in a]
        if isinstance(a, list)
        else a
        for a in args
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("name", list(RUNNER_REGIONS))
def test_runner_region_direct_call_on_tpu(monkeypatch, name):
    """With direct_dispatch on, the second call of each runner glue region
    (same shapes, new values) calls the "tpu" backend's graph without Dynamo
    and returns, and writes, what the eager function does."""
    _features(monkeypatch, direct_dispatch=True)
    region = _region(name)
    monkeypatch.setattr(region, "_compiled", None)
    caller = getattr(RUNNER_REGIONS[name], name)
    device = torch.device("tpu")
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        caller(*_region_args(name, gen, device))
        compiled = region._compiled
        assert isinstance(compiled, direct_dispatch.DirectDispatch)

        def through_dynamo(*a, **k):
            raise AssertionError(f"{name}: second call went through Dynamo")

        monkeypatch.setattr(compiled, "_compiled", through_dynamo)
        args = _region_args(name, gen, device)
        ref_args = _cpu(args)
        got = caller(*args)
        ref = region._fn(*ref_args)
    got_flat, ref_flat = _flat(got), _flat(ref)
    assert len(got_flat) == len(ref_flat)
    for g, r in zip(got_flat, ref_flat):
        assert torch.equal(g, r), name
    # In-place writes (the read offsets) match too.
    for a, r in zip(_flat(list(args)), _flat(list(ref_args))):
        assert torch.equal(a, r), name


def test_profile_run_drops_direct_calls_after_the_dynamo_reset(monkeypatch):
    """`profile_run` clears every direct-dispatch region's direct calls right
    after its `torch._dynamo.reset()`: they hold the kv=0 profile graphs the
    reset drops."""
    from vllm.compilation import wrapper

    from vllm_torchtpu.layers.adapter import linear_common

    _features(monkeypatch, direct_dispatch=True)
    region = direct_dispatch.DirectDispatch(lambda x: x + 1)
    region._entries[("learned",)] = None
    calls = []
    monkeypatch.setattr(
        tpu_runner, "set_current_vllm_config", lambda cfg: contextlib.nullcontext()
    )
    monkeypatch.setattr(wrapper, "reset_compile_wrapper", lambda m: None)
    monkeypatch.setattr(linear_common, "_get_quantized_matmul_op", lambda: None)
    monkeypatch.setattr(linear_common, "_get_quantized_matmul_fp4_op", lambda: None)
    monkeypatch.setattr(
        torch._dynamo, "reset", lambda: calls.append(("dynamo", len(region._entries)))
    )
    monkeypatch.setattr(
        tpu_runner,
        "synchronize_device",
        lambda: calls.append(("sync", len(region._entries))),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cache_dir="c", local_cache_dir="l", compile_sizes=[8]
            )
        ),
        _initialize_attention_kernels=lambda: None,
        _backbone_token_paddings=lambda: [16],
        _profile_isolated_cache=contextlib.nullcontext,
        _dummy_run=lambda *a: calls.append("dummy"),
        num_reqs_max_model_len=1,
        max_num_blocks_per_req=1,
        model=None,
        enforce_eager=True,
    )
    TPUModelRunner.profile_run(runner, 16)
    assert calls == ["dummy", ("dynamo", 1), ("sync", 0)]
