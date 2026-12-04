# SPDX-License-Identifier: Apache-2.0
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
        path = (
            Path(envs.__file__).resolve().parent / "compilation" / "tpu_compiler.py"
        )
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


def test_overlay_rows_and_targets_preserve_unseeded_bitwise(monkeypatch):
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
    md = NS(draft_lengths_cpu=np.array([2, 3, 1, 2], dtype=np.int32))

    sf.overlay_verify(runner, plan, bonus, accept, recover, 0, 4, md)

    # Unseeded rows (0, 2) and padded rows (4, 5) are bitwise unchanged.
    for row in (0, 2, 4, 5):
        assert torch.equal(bonus[row], bonus_base[row])
    # Unseeded target slots: req 0 -> [0:2], req 2 -> [5:6], pad -> [8:12].
    for sl in (slice(0, 2), slice(5, 6), slice(8, 12)):
        assert torch.equal(accept[sl], accept_base[sl])
        assert torch.equal(recover[sl], recover_base[sl])

    # Seeded rows (1, 3) carry their exact drawn pieces.
    assert torch.equal(bonus[1], plan.pieces[1][0])
    assert torch.equal(bonus[3], plan.pieces[3][0])
    # Target slots: req 1 -> [2:5] (d=3), req 3 -> [6:8] (d=2).
    assert torch.equal(accept[2:5], plan.pieces[1][1][:3])
    assert torch.equal(recover[2:5], plan.pieces[1][2][:3])
    assert torch.equal(accept[6:8], plan.pieces[3][1][:2])
    assert torch.equal(recover[6:8], plan.pieces[3][2][:2])


def test_overlay_fb_places_seeded_range_rows_in_stable_slots(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    vp_mod = NS(VP_KC=32)
    sample_pkg = NS(vp_sampler=vp_mod)
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.layers.adapter.sample", sample_pkg
    )
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.layers.adapter.sample.vp_sampler", vp_mod
    )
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


def test_warm_rows_and_warm_bucket_respect_flag(monkeypatch):
    runner, _ = _make_runner([("s0", 11, False)], vocab=16, k=2)
    s0_state = runner.input_batch.generators[0].get_state().clone()

    monkeypatch.setenv(FLAG, "0")
    sf.warm_rows(runner, 4, 16)
    sf.warm_bucket(runner, 8, 4, (2,))
    assert "_seedfix_warmed" not in runner.__dict__

    monkeypatch.setenv(FLAG, "1")
    sf.warm_rows(runner, 4, 16)
    sf.warm_bucket(runner, 8, 4, (2,))
    assert ("rows", 4, 16) in runner._seedfix_warmed
    assert ("tgt", 8, 16) in runner._seedfix_warmed
    # Serving generator is untouched by warmup.
    assert torch.equal(runner.input_batch.generators[0].get_state(), s0_state)
