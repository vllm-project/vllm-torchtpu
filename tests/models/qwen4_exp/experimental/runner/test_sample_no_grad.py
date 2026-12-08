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
"""`Qwen38Runner.sample_tokens` runs under no_grad, so a program it calls finds
the entries the warm-up compiled under `_precompile_timed`'s no_grad; called
with grad on, each served key compiles again.

The programs are a decode one, `spec_boundary_state._spec_boundary_pairs_impl`
(sample_tokens -> `spec_boundary_state.copy_states`, warmed by
`_precompile_spec_boundary_copies`), and the prefill drafter's seed program
(sample_tokens -> propose -> `Eagle3Proposer._draft_seed_input_ids`, warmed by
`_precompile_draft_seed`). Each program goes in place of its eager body, so the
real CPU dispatch reaches it as the TPU dispatch reaches the compiled one."""

import types
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode import eagle3
from vllm_torchtpu.runner import spec_boundary_state, tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

SEED_ENV = "VLLM_TPU_DRAFT_SEED_WARM_ALL"
# The q38 ix decode: max_num_reqs 64, and boundary entries 188 wide, the
# (8, 188) the leg compiled after warm-up. Any split of 3 + groups * (window + 1)
# = 188 stages the same shapes; this one is 37 groups at window 4.
DECODE_REQS = 64
COPY_GROUPS = 37
CKPT_WINDOW = 4
# The q38 ix prefill's PP7 drafter.
TOKENS = [16, 32, 64, 128, 256, 512, 1024, 2048, 3200, 4096, 6400, 8192]
REQS = [8, 14]
MAX_REQS = 14


def _counting_compile(fn, compiles):
    def backend(gm, example_inputs):
        compiles.append(1)
        return gm.forward

    return torch.compile(fn, backend=backend, fullgraph=True, dynamic=False)


@pytest.fixture
def seen(monkeypatch):
    """Compile counts of the two programs, by site."""
    torch._dynamo.reset()
    # The runner's limits (TPUModelRunner.__init__).
    with torch._dynamo.config.patch(
        cache_size_limit=1024, accumulated_recompile_limit=1024
    ):
        monkeypatch.delenv(SEED_ENV, raising=False)
        counts = {"boundary": [], "seed": []}
        monkeypatch.setattr(
            spec_boundary_state,
            "_spec_boundary_pairs_impl",
            _counting_compile(
                spec_boundary_state._spec_boundary_pairs_impl, counts["boundary"]
            ),
        )
        monkeypatch.setattr(
            eagle3.Eagle3Proposer,
            "_draft_seed_input_ids_impl",
            eagle3._static_shape_args(
                _counting_compile(
                    eagle3.Eagle3Proposer._draft_seed_input_ids_impl, counts["seed"]
                )
            ),
        )
        monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *a, **k: None)
        monkeypatch.setattr(eagle3, "synchronize_tensors", lambda *a, **k: None)
        yield counts
    torch._dynamo.reset()


def _with_pass_wrapper(runner):
    # The runner's own pass wrapper, with its no_grad.
    runner._update_num_xla_graphs = lambda name: None
    runner._precompile_timed = types.MethodType(
        TPUModelRunner._precompile_timed, runner
    )
    return runner


def _decode_runner():
    raw = torch.zeros(1)
    return _with_pass_wrapper(
        SimpleNamespace(
            device=torch.device("cpu"),
            max_num_reqs=DECODE_REQS,
            num_reqs_max_model_len=DECODE_REQS,
            num_reqs_most_model_len=None,
            mamba_slot_read_offsets=torch.zeros(DECODE_REQS, dtype=torch.int32),
            _mamba_ckpt_window=CKPT_WINDOW,
            _mamba_copy_plan=[(g, [raw]) for g in range(COPY_GROUPS)],
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            vllm_config=SimpleNamespace(kv_transfer_config=None),
            _bucket_len=TPUModelRunner._bucket_len,
            _mamba_column_stride=lambda: 64,
            _expand_pool_split=lambda src, dst: (src, dst),
            _pad_dev_to_bucket=lambda t: t,
            _copy_mamba_state_blocks=lambda raws, src, dst: None,
        )
    )


def _drafter():
    p = eagle3.Eagle3Proposer.__new__(eagle3.Eagle3Proposer)
    p.runner = _with_pass_wrapper(
        SimpleNamespace(
            num_tokens_paddings=TOKENS,
            num_reqs_paddings=REQS,
            max_num_reqs=MAX_REQS,
            _mtp_prefill_only=True,
            device=torch.device("cpu"),
        )
    )
    return p


def _warm(decode, drafter):
    """The precompiles as capture_model runs them: from
    compile_or_warm_up_model, with grad on outside the pass wrapper."""
    with torch.enable_grad():
        TPUModelRunner._precompile_spec_boundary_copies(decode)
        drafter._precompile_draft_seed()


def _boundary_keys(decode):
    """Every entries shape the decode stages, with the leg's (8, 188) first."""
    shapes = {
        spec_boundary_state.entries_shape(decode, n) for n in range(1, DECODE_REQS + 1)
    }
    assert (8, 188) in shapes
    return sorted(shapes)


def _served_calls(decode, drafter, seed_keys, grad):
    """The two programs' served calls; records the grad mode they ran in."""

    def calls():
        grad.append(torch.is_grad_enabled())
        seq_lens = torch.zeros(DECODE_REQS, dtype=torch.int32)
        read_offsets = torch.zeros(DECODE_REQS, dtype=torch.int32)
        for shape in _boundary_keys(decode):
            plan = spec_boundary_state.SpecBoundaryPlan(
                torch.zeros(shape, dtype=torch.int32), seq_lens, 64
            )
            spec_boundary_state.copy_states(decode, plan, read_offsets)
        for T, n in seed_keys:
            drafter._draft_seed_input_ids(
                torch.zeros(T, dtype=torch.int32),
                torch.zeros(n, dtype=torch.int64),
                torch.zeros(n, dtype=torch.int32),
            )
        return "served"

    return calls


def _serve(decode, drafter, seed_keys):
    """One sample_tokens call, entered with grad on as the worker calls it,
    that makes the served calls; returns the grad mode they ran in."""
    grad = []
    host = SimpleNamespace(
        execute_model_state=None,
        _pp_is_last=False,
        _sample_tokens_pp_intermediate_stage=_served_calls(
            decode, drafter, seed_keys, grad
        ),
    )
    with torch.enable_grad():
        assert Qwen38Runner.sample_tokens(host, None) == "served"
    return grad[0]


def _stock_seed_keys():
    # p in the request buckets and the token buckets up to the loop bucket
    # pad(max_num_reqs) = 16, with p <= T.
    return sorted({(T, p) for T in TOKENS for p in (8, 14, 16) if p <= T})


def _warmed(seen, decode, drafter):
    _warm(decode, drafter)
    warmed = {site: len(c) for site, c in seen.items()}
    assert warmed == {
        "boundary": len(_boundary_keys(decode)),
        "seed": len(_stock_seed_keys()),
    }
    return warmed


def test_served_keys_add_no_entry_after_warmup(seen):
    decode, drafter = _decode_runner(), _drafter()
    warmed = _warmed(seen, decode, drafter)
    grad = _serve(decode, drafter, _stock_seed_keys())
    added = {site: len(c) - warmed[site] for site, c in seen.items()}
    assert added == {"boundary": 0, "seed": 0}
    assert grad is False


def test_served_keys_compile_again_with_grad_on(seen):
    """The same served calls with grad on, as sample_tokens ran them without
    no_grad: each key misses its grad-off entry and compiles once more."""
    decode, drafter = _decode_runner(), _drafter()
    warmed = _warmed(seen, decode, drafter)
    grad = []
    with torch.enable_grad():
        _served_calls(decode, drafter, _stock_seed_keys(), grad)()
    added = {site: len(c) - warmed[site] for site, c in seen.items()}
    assert added == {
        "boundary": len(_boundary_keys(decode)),
        "seed": len(_stock_seed_keys()),
    }
    assert grad == [True]


def test_seed_at_every_count_after_warmup(seen, monkeypatch):
    """With VLLM_TPU_DRAFT_SEED_WARM_ALL on, the served seed at every request
    count adds no entry."""
    monkeypatch.setenv(SEED_ENV, "1")
    decode, drafter = _decode_runner(), _drafter()
    _warm(decode, drafter)
    warmed = len(seen["seed"])
    assert warmed == 180
    keys = [(T, n) for T in TOKENS for n in range(1, min(T, MAX_REQS) + 1)]
    assert _serve(decode, drafter, keys) is False
    assert len(seen["seed"]) == warmed
