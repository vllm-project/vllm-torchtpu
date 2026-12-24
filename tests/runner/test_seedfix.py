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
"""Unit tests for runner/seedfix.py (VLLM_TPU_SEEDED_SAMPLING)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner import seedfix as sf

FLAG = "VLLM_TPU_SEEDED_SAMPLING"


@pytest.fixture(autouse=True)
def _clean_seedfix_env(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    sf._reset_for_tests()
    yield
    sf._reset_for_tests()


def _make_runner(
    reqs: list[tuple[str, int | None, bool]],
    *,
    vocab: int = 32,
    k: int = 3,
    cand_width: int = 0,
    top_k: list[int] | None = None,
    temps: list[float] | None = None,
):
    """Build a minimal fake runner on CPU for seedfix unit tests.

    Each entry in ``reqs`` is ``(req_id, seed_or_None, is_partial)``.
    """
    n = len(reqs)
    gens = {
        i: torch.Generator(device="cpu").manual_seed(seed)
        for i, (_, seed, _) in enumerate(reqs)
        if seed is not None
    }
    req_states = {
        rid: NS(
            num_computed_tokens=10 if partial else 96,
            num_tokens=1000 if partial else 100,
        )
        for rid, _, partial in reqs
    }
    sched = NS(num_scheduled_tokens={rid: 4 for rid, _, _ in reqs})
    tk = torch.tensor(top_k if top_k is not None else [20] * n, dtype=torch.int32)
    tp = torch.tensor(temps if temps is not None else [0.8] * n, dtype=torch.float32)
    runner = NS(
        vocab_size=vocab,
        device=torch.device("cpu"),
        speculative_config=NS(num_speculative_tokens=k) if k > 0 else None,
        _vps_head=NS(tp_size=1) if cand_width else None,
        _vps_cand_draws=bool(cand_width),
        input_batch=NS(
            generators=gens,
            num_reqs=n,
            req_ids=[rid for rid, _, _ in reqs],
            temperature_cpu_tensor=tp,
            top_k_cpu_tensor=tk,
        ),
        requests=req_states,
    )
    return runner, sched


def _compile_env_ignored() -> set[str]:
    try:
        from vllm_torchtpu.compilation import tpu_compiler

        return set(tpu_compiler._TPU_COMPILE_ENV_IGNORED)
    except ImportError:
        path = Path(envs.__file__).resolve().parent / "compilation" / "tpu_compiler.py"
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Name)
                        and tgt.id == "_TPU_COMPILE_ENV_IGNORED"
                    ):
                        return set(ast.literal_eval(node.value))
        raise AssertionError("_TPU_COMPILE_ENV_IGNORED not found") from None


def test_flag_registered_default_off_and_compile_ignored(monkeypatch):
    assert FLAG in envs.environment_variables
    assert FLAG in _compile_env_ignored()
    assert envs.VLLM_TPU_SEEDED_SAMPLING is False
    assert sf.enabled() is False

    for val, expected in (("0", False), ("false", False), ("1", True), ("true", True)):
        monkeypatch.setenv(FLAG, val)
        assert envs.VLLM_TPU_SEEDED_SAMPLING is expected
        assert sf.enabled() is expected


def test_platform_validate_request_gates_seeded_sampling(monkeypatch):
    from vllm.sampling_params import SamplingParams

    seeded = SamplingParams(temperature=0.8, seed=42)
    # Default OFF: rejected with base error message.
    with pytest.raises(ValueError, match="JAX does not support per-request seed."):
        TpuPlatform.validate_request(None, seeded)  # type: ignore[arg-type]

    # Flag ON: admitted.
    monkeypatch.setenv(FLAG, "1")
    TpuPlatform.validate_request(None, seeded)  # type: ignore[arg-type]


def test_build_plan_skips_partial_and_respects_flag_off(monkeypatch):
    runner, sched = _make_runner(
        [("u0", None, False), ("p1", 101, True), ("s2", 202, False)]
    )
    p1_state_before = runner.input_batch.generators[1].get_state().clone()
    s2_state_before = runner.input_batch.generators[2].get_state().clone()

    # Flag off -> None, no generator moves.
    monkeypatch.setenv(FLAG, "0")
    assert sf.build_plan(runner, sched) is None
    assert torch.equal(runner.input_batch.generators[1].get_state(), p1_state_before)
    assert torch.equal(runner.input_batch.generators[2].get_state(), s2_state_before)

    # Flag on -> partial row untouched, non-partial row drawn.
    monkeypatch.setenv(FLAG, "1")
    plan = sf.build_plan(runner, sched)
    assert plan is not None
    assert plan.rows == [2]
    assert plan.partial == [1]
    assert torch.equal(runner.input_batch.generators[1].get_state(), p1_state_before)
    assert not torch.equal(
        runner.input_batch.generators[2].get_state(), s2_state_before
    )

    # Pieces match direct draw_pieces from a fresh generator with the same seed.
    expected = sf.draw_pieces(
        torch.Generator(device="cpu").manual_seed(202), 32, 3, 0, torch.device("cpu")
    )
    for got, exp in zip(plan.pieces[2][:3], expected[:3]):
        assert torch.equal(got, exp)


@pytest.mark.parametrize(
    ("start", "end", "draft_lengths", "seeded_local_rows", "unseeded_local_rows"),
    [
        (0, 4, [2, 3, 1, 2], [(1, slice(2, 5)), (3, slice(6, 8))], [0, 2, 4, 5]),
        (2, 4, [1, 2], [(1, slice(1, 3))], [0, 2, 3, 4, 5]),
    ],
    ids=("chunk0", "chunk_nonzero_start"),
)
def test_overlay_rows_and_targets_preserve_unseeded_bitwise(
    monkeypatch, start, end, draft_lengths, seeded_local_rows, unseeded_local_rows
):
    monkeypatch.setenv(FLAG, "1")
    runner, sched = _make_runner(
        [
            ("u0", None, False),
            ("s1", 501, False),
            ("u2", None, False),
            ("s3", 503, False),
        ],
        vocab=16,
        k=3,
    )
    plan = sf.build_plan(runner, sched)
    assert plan is not None

    base_gen = torch.Generator(device="cpu").manual_seed(7)
    bonus_base = torch.rand((6, 16), dtype=torch.float32, generator=base_gen)
    accept_base = torch.rand((12,), dtype=torch.float32, generator=base_gen)
    recover_base = torch.rand((12, 16), dtype=torch.float32, generator=base_gen)

    bonus = bonus_base.clone()
    accept = accept_base.clone()
    recover = recover_base.clone()
    md = NS(draft_lengths_cpu=np.array(draft_lengths, dtype=np.int32))

    sf.overlay_verify(runner, plan, bonus, accept, recover, start, end, md)

    # Unseeded and padded rows in the chunk are bitwise unchanged.
    for row in unseeded_local_rows:
        assert torch.equal(bonus[row], bonus_base[row])
    seeded_slots = {
        idx for _, sl in seeded_local_rows for idx in range(sl.start, sl.stop)
    }
    for slot in range(12):
        if slot not in seeded_slots:
            assert torch.equal(accept[slot], accept_base[slot])
            assert torch.equal(recover[slot], recover_base[slot])

    # Seeded rows carry their exact drawn pieces at chunk-local indices.
    for local_row, sl in seeded_local_rows:
        batch_idx = start + local_row
        d = sl.stop - sl.start
        assert torch.equal(bonus[local_row], plan.pieces[batch_idx][0])
        assert torch.equal(accept[sl], plan.pieces[batch_idx][1][:d])
        assert torch.equal(recover[sl], plan.pieces[batch_idx][2][:d])


def _install_fake_vp_sampler(monkeypatch, kc: int = 32) -> None:
    vp_mod = NS(VP_KC=kc)
    sample_pkg = NS(vp_sampler=vp_mod)
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.layers.adapter.sample", sample_pkg)
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.layers.adapter.sample.vp_sampler", vp_mod
    )


def test_overlay_verify_cand_draws(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    _install_fake_vp_sampler(monkeypatch, kc=8)
    runner, sched = _make_runner(
        [
            ("u0", None, False),
            ("s1", 601, False),
            ("u2", None, False),
            ("s3", 603, False),
        ],
        vocab=16,
        k=3,
        cand_width=8,
    )
    plan = sf.build_plan(runner, sched)
    assert plan is not None
    assert plan.cw == 8

    expected = sf.draw_pieces(
        torch.Generator(device="cpu").manual_seed(601), 16, 3, 8, torch.device("cpu")
    )
    assert plan.pieces[1][3] is not None
    assert plan.pieces[1][4] is not None
    assert torch.equal(plan.pieces[1][3], expected[3])
    assert torch.equal(plan.pieces[1][4], expected[4])

    base_gen = torch.Generator(device="cpu").manual_seed(11)
    bonus_base = torch.rand((6, 8), dtype=torch.float32, generator=base_gen)
    accept_base = torch.rand((12,), dtype=torch.float32, generator=base_gen)
    recover_base = torch.rand((12, 8), dtype=torch.float32, generator=base_gen)

    bonus = bonus_base.clone()
    accept = accept_base.clone()
    recover = recover_base.clone()
    md = NS(draft_lengths_cpu=np.array([2, 3, 1, 2], dtype=np.int32))

    sf.overlay_verify(runner, plan, bonus, accept, recover, 0, 4, md, cand=True)

    for row in (0, 2, 4, 5):
        assert torch.equal(bonus[row], bonus_base[row])
    seeded_slots = {2, 3, 4, 6, 7}
    for slot in range(12):
        if slot not in seeded_slots:
            assert torch.equal(accept[slot], accept_base[slot])
            assert torch.equal(recover[slot], recover_base[slot])

    for batch_idx, sl in ((1, slice(2, 5)), (3, slice(6, 8))):
        d = sl.stop - sl.start
        assert torch.equal(bonus[batch_idx], plan.pieces[batch_idx][3])
        assert torch.equal(accept[sl], plan.pieces[batch_idx][1][:d])
        assert torch.equal(recover[sl], plan.pieces[batch_idx][4][:d])


def test_overlay_fb_places_seeded_range_rows_in_stable_slots(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    _install_fake_vp_sampler(monkeypatch, kc=32)
    # top_k=0 -> range row (outside [1, VP_KC]), top_k=20 -> in-range (< vocab).
    runner, sched = _make_runner(
        [("u0", None, False), ("s1", 701, False), ("u2", None, False)],
        vocab=64,
        k=2,
        top_k=[0, 0, 20],
        temps=[0.8, 0.8, 0.8],
    )
    plan = sf.build_plan(runner, sched)
    assert plan is not None
    md = NS(draft_lengths_cpu=np.array([1, 2, 2], dtype=np.int32))
    plan.chunk = (0, 3, md, torch.float32)

    # Range slots order: bonus u0 (0), bonus s1 (1), target u0[0] (2),
    # target s1[0] (3), target s1[1] (4).
    fb_base = torch.rand((6, 64), dtype=torch.float32)
    fb = fb_base.clone()
    sf.overlay_fb(runner, plan, fb, fallback_rows=6)

    assert torch.equal(fb[0], fb_base[0])
    assert torch.equal(fb[1], plan.pieces[1][0])
    assert torch.equal(fb[2], fb_base[2])
    assert torch.equal(fb[3], plan.pieces[1][2][0])
    assert torch.equal(fb[4], plan.pieces[1][2][1])
    assert torch.equal(fb[5], fb_base[5])

    # Boundary case: chunk start > 0, greedy row excluded, top_k >= vocab_size
    # normalized to 0 (range row), and slot >= fallback_rows skipped & counted.
    runner2, sched2 = _make_runner(
        [
            ("prefix_u0", None, False),
            ("greedy_s1", 702, False),
            ("vocabk_s2", 703, False),
            ("inrange_u3", None, False),
        ],
        vocab=64,
        k=2,
        top_k=[0, 0, 64, 20],
        temps=[0.8, 0.0, 0.8, 0.8],
    )
    plan2 = sf.build_plan(runner2, sched2)
    assert plan2 is not None
    md2 = NS(draft_lengths_cpu=np.array([1, 2, 1], dtype=np.int32))
    plan2.chunk = (1, 4, md2, torch.float32)

    before_uncovered = sf._counts["fb_tie_or_uncovered"]
    fb2_base = torch.rand((2, 64), dtype=torch.float32)
    fb2 = fb2_base.clone()
    sf.overlay_fb(runner2, plan2, fb2, fallback_rows=2)

    # Only vocabk_s2 (batch_idx=2) is a range row in [1, 4):
    # bonus -> slot 0, target[0] -> slot 1, target[1] -> slot 2 (uncovered).
    assert torch.equal(fb2[0], plan2.pieces[2][0])
    assert torch.equal(fb2[1], plan2.pieces[2][2][0])
    assert sf._counts["fb_tie_or_uncovered"] == before_uncovered + 1


def test_warm_rows_and_warm_bucket_respect_flag(monkeypatch):
    _install_fake_vp_sampler(monkeypatch, kc=8)
    runner, _ = _make_runner([("s0", 11, False)], vocab=16, k=2, cand_width=8)
    s0_state = runner.input_batch.generators[0].get_state().clone()

    monkeypatch.setenv(FLAG, "0")
    sf.warm_rows(runner, 4, 16)
    sf.warm_bucket(runner, 8, 4, (2,))
    assert "_seedfix_warmed" not in runner.__dict__

    monkeypatch.setenv(FLAG, "1")
    sf.warm_rows(runner, 4, 16)
    sf.warm_bucket(runner, 8, 4, (2,))
    assert "pieces" in runner._seedfix_warmed
    assert ("rows", 4, 16) in runner._seedfix_warmed
    assert ("tgt", 8, 16) in runner._seedfix_warmed
    assert ("rows", 4, 8) in runner._seedfix_warmed
    assert ("tgt", 8, 8) in runner._seedfix_warmed
    assert ("fb", 2, 16) in runner._seedfix_warmed
    # Serving generator is untouched by warmup.
    assert torch.equal(runner.input_batch.generators[0].get_state(), s0_state)


def test_runner_sample_chunk_logits_seeded_reproducible_and_unseeded_unchanged(
    monkeypatch,
):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    logits = torch.zeros((2, 64), dtype=torch.float32)

    def _run_once(flag_on: bool, req_seed: int, shared_seed: int) -> torch.Tensor:
        monkeypatch.setenv(FLAG, "1" if flag_on else "0")
        runner, sched = _make_runner(
            [("u0", None, False), ("s1", req_seed, False)], vocab=64, k=0
        )
        runner.input_batch.all_greedy = False
        runner.input_batch.no_top_k = True
        runner.input_batch.no_top_p = True
        runner._seed_plan = sf.build_plan(runner, sched)
        runner._sampler_topk_candidates = lambda *_args: 0
        runner._sampler_applies_topk_topp = lambda: False
        runner._build_padded_sampling_params = lambda _s, _e, x: (
            torch.ones((x.shape[0], 1), dtype=torch.float32),
            torch.full((x.shape[0], 1), -1, dtype=torch.int32),
            torch.ones((x.shape[0], 1), dtype=torch.float32),
        )
        runner.sample_from_logits_func = (
            lambda _logits, _temps, u, _tk, _tp, **_kw: torch.argmax(
                u, dim=-1, keepdim=True
            )
        )
        shared_gen = torch.Generator(device="cpu").manual_seed(shared_seed)
        token_ids, _ = TPUModelRunner._sample_chunk_logits(
            runner,  # type: ignore[arg-type]
            logits,
            cur_start_idx=0,
            cur_end_idx=2,
            all_greedy=False,
            grammar_output=None,
            sampling_generator=shared_gen,
        )
        return token_ids

    out_off = _run_once(flag_on=False, req_seed=123, shared_seed=77)
    out_on_a = _run_once(flag_on=True, req_seed=123, shared_seed=77)
    out_on_b = _run_once(flag_on=True, req_seed=123, shared_seed=999)
    out_on_diff = _run_once(flag_on=True, req_seed=456, shared_seed=77)

    # Unseeded row 0 matches flag-off output when shared generator matches.
    assert int(out_on_a[0].item()) == int(out_off[0].item())
    # Seeded row 1 is identical for the same request seed even with a different
    # shared generator seed, and changes when the request seed changes.
    assert int(out_on_a[1].item()) == int(out_on_b[1].item())
    assert int(out_on_a[1].item()) != int(out_on_diff[1].item())


def test_distributed_sampling_ineligible_for_seeded_batch(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner as tr
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setattr(tr.distributed_sampling, "step_eligible", lambda *_: True)
    monkeypatch.setattr(tr, "_step_has_min_tokens_or_rep_pen", lambda *_: False)
    runner = NS(
        _distributed_sampling_owner=object(),
        input_batch=NS(
            generators={0: torch.Generator(device="cpu").manual_seed(1)},
            req_id_to_index={"r0": 0},
        ),
        requests={},
        _thinking_budget=None,
        _trace_replay=None,
    )
    monkeypatch.setenv(FLAG, "0")
    assert TPUModelRunner._distributed_sampling_step_eligible(runner) is True  # type: ignore[arg-type]
    monkeypatch.setenv(FLAG, "1")
    assert TPUModelRunner._distributed_sampling_step_eligible(runner) is False  # type: ignore[arg-type]
    runner.input_batch.generators = {}
    assert TPUModelRunner._distributed_sampling_step_eligible(runner) is True  # type: ignore[arg-type]


@pytest.mark.parametrize("flag_val", ("0", "1"))
def test_precompile_rejection_sampler_vps_cand_draws(monkeypatch, flag_val):
    import contextlib
    import functools

    from vllm_torchtpu.runner import tpu_runner as tr
    from vllm_torchtpu.runner import vps_wiring
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv(FLAG, flag_val)
    monkeypatch.setattr(tr, "synchronize_tensors", lambda *_: None)
    _install_fake_vp_sampler(monkeypatch, kc=8)

    class _FakeRejectionSampler:
        synthetic_mode = False

        def __call__(self, **kw):
            return kw["draft_token_ids"]

    runner = NS(
        _is_async_drafter=True,
        speculative_config=NS(num_speculative_tokens=2),
        rejection_sampler=_FakeRejectionSampler(),
        num_tokens_paddings=[8],
        num_reqs_paddings=[4],
        max_num_reqs=4,
        vocab_size=16,
        _hidden_states_dtype=torch.float32,
        device=torch.device("cpu"),
        spec_bonus_and_target_logits=lambda logits, b_idx, _t_idx: (b_idx, logits),
        spec_gather_bonus_and_target_logits=lambda logits, b_idx, _t_idx: (
            b_idx,
            logits,
        ),
        _precompile_timed=lambda _name: contextlib.nullcontext(),
        _greedy_head_owner=None,
        _topk_candidate_blocks=lambda: 0,
        _vps_head=NS(tp_size=1, full_vocab=16),
        _vps_cand_draws=True,
        _vps_fb_max=2,
        _precompile_vps_verify=lambda *_args, **_kw: None,
    )
    runner._spec_verify_bucket_reachable = functools.partial(
        TPUModelRunner._spec_verify_bucket_reachable, runner
    )
    TPUModelRunner._precompile_rejection_sampler(runner)  # type: ignore[arg-type]
    if flag_val == "1":
        warmed = runner._seedfix_warmed
        assert "pieces" in warmed
        assert ("rows", 4, 16) in warmed
        assert ("tgt", 8, 16) in warmed
        assert ("rows", 4, 8) in warmed
        assert ("tgt", 8, 8) in warmed
        fb_variants = [
            f for f in vps_wiring.fallback_variants(runner._vps_fb_max) if f > 0
        ]
        assert fb_variants
        for f in fb_variants:
            assert ("fb", f, 16) in warmed
    else:
        assert "_seedfix_warmed" not in runner.__dict__


def test_sample_spec_verify_chunk_skips_model_hook_when_seeded(monkeypatch):
    from vllm_torchtpu.runner import tpu_runner as tr
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv(FLAG, "1")
    hook_calls = 0

    class _Hook:
        def sample_verify_chunk(self, _runner, _chunk):
            nonlocal hook_calls
            hook_calls += 1
            return torch.zeros((2, 2), dtype=torch.int32)

    monkeypatch.setattr(tr, "model_hooks", lambda _r: _Hook())
    base_runner, sched = _make_runner([("u0", None, False), ("s1", 42, False)], k=1)
    plan = sf.build_plan(base_runner, sched)
    assert plan is not None

    vps_calls = 0

    def _fake_vps(*_args, **_kw):
        nonlocal vps_calls
        vps_calls += 1
        return torch.ones((2, 2), dtype=torch.int32)

    runner = NS(
        _seed_plan=plan,
        rejection_sampler=object(),
        speculative_config=NS(num_speculative_tokens=1),
        _sample_spec_verify_vps=_fake_vps,
    )
    md = NS(draft_token_ids=torch.zeros((2, 1), dtype=torch.int32))
    # Seeded chunk (row 1 in [0, 2)): must bypass model_hooks and reach runner path.
    out = TPUModelRunner._sample_spec_verify_chunk(
        runner,  # type: ignore[arg-type]
        torch.zeros((2, 16)),
        md,
        None,
        sched,
        0,
        2,
        False,
        None,
        vps=True,
    )
    assert hook_calls == 0
    assert vps_calls == 1
    assert torch.equal(out, torch.ones((2, 2), dtype=torch.int32))

    # Unseeded chunk (no seeded rows in [2, 4)): model_hooks still runs.
    out2 = TPUModelRunner._sample_spec_verify_chunk(
        runner,  # type: ignore[arg-type]
        torch.zeros((2, 16)),
        md,
        None,
        sched,
        2,
        4,
        False,
        None,
        vps=True,
    )
    assert hook_calls == 1
    assert vps_calls == 1
    assert torch.equal(out2, torch.zeros((2, 2), dtype=torch.int32))


def test_dspark_probabilistic_drafts_greedily_for_seeded_chunk(monkeypatch):
    """With VLLM_TPU_SEEDED_SAMPLING=1, a DSpark probabilistic chunk holding a
    seeded row falls back to greedy drafting so its drafts are independent of
    the shared sampling generator, while unseeded chunks keep probabilistic
    drafting."""
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer
    from vllm_torchtpu.spec_decode.utils import DraftChunkInputs

    monkeypatch.setenv("VLLM_TPU_SEEDED_SAMPLING", "1")
    seeded_chunk = DraftChunkInputs(
        start_index=0,
        num_reqs=2,
        padded_num_reqs=2,
        query_start_loc_cpu=np.array([0, 1, 2], dtype=np.int32),
        seq_lens_cpu=np.array([4, 4], dtype=np.int32),
    )
    unseeded_chunk = DraftChunkInputs(
        start_index=2,
        num_reqs=2,
        padded_num_reqs=2,
        query_start_loc_cpu=np.array([0, 1, 2], dtype=np.int32),
        seq_lens_cpu=np.array([4, 4], dtype=np.int32),
    )

    def _run_draft(shared_seed: int, chunk: DraftChunkInputs) -> torch.Tensor:
        shared_gen = torch.Generator().manual_seed(shared_seed)
        proposer = object.__new__(DSparkProposer)
        proposer.probabilistic = True
        proposer._max_draft_rows = lambda: 8  # type: ignore[method-assign]
        proposer._greedy_fallback_logged = False
        proposer.runner = SimpleNamespace(
            input_batch=SimpleNamespace(
                all_greedy=False,
                generators={1: torch.Generator().manual_seed(77)},
            ),
            _get_sampling_generator=lambda: shared_gen,
        )
        if not proposer._needs_sampling_inputs(chunk, warmup=False, rows=2):
            return torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
        return torch.randint(0, 100, (2, 2), generator=shared_gen, dtype=torch.int32)

    # Seeded chunk drafts identically regardless of the shared generator's seed.
    d1 = _run_draft(101, seeded_chunk)
    d2 = _run_draft(202, seeded_chunk)
    assert torch.equal(d1, d2)

    # Unseeded chunk still takes probabilistic drafting from the shared generator.
    u1 = _run_draft(101, unseeded_chunk)
    u2 = _run_draft(202, unseeded_chunk)
    assert not torch.equal(u1, u2)
