# SPDX-License-Identifier: Apache-2.0
"""The runner side of MTP draft step 0 as the KV-only pass alone under a
pipeline (TPU_PP_MTP_PASS1_ONLY with TPU_PP_MTP_PREFILL_KV).

CPU tests: the MLP release step runs last in load_model, only under the
mode, and passes the target in; under TPU_PP_MTP_PREFILL_KV, with the switch
on or off, pipeline-chunk buckets reach the draft's compilation config and a
stage whose draft lacks a target bucket refuses to start, checked in
capture_model after the drafter's precompile.
"""

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_torchtpu.runner.tpu_runner as tr
from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode import mtp_mlp_release
from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch):
    monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", True)


# ---------------------------------------------------------------------------
# The MLP release step
# ---------------------------------------------------------------------------


def test_load_model_releases_the_mtp_mlp_last():
    """After every hook that reads the draft's MoE (the nvfp4 arming and the
    prefill split included) and before the KV cache is sized: the last
    statement of load_model."""
    source = textwrap.dedent(inspect.getsource(TPUModelRunner.load_model))
    (func,) = ast.parse(source).body
    assert isinstance(func, ast.FunctionDef)
    last = func.body[-1]
    assert isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
    callee = last.value.func
    assert isinstance(callee, ast.Attribute)
    assert callee.attr == "_release_pass1_only_mtp_mlp"


@pytest.mark.parametrize(
    "case, expected",
    [("pp_mtp", True), ("switch_off", False), ("not_pp_mtp", False)],
)
def test_release_step_runs_only_under_the_mode(monkeypatch, case, expected):
    if case == "switch_off":
        monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", False)
    calls = []
    monkeypatch.setattr(
        mtp_mlp_release,
        "release_pass1_only_mtp_mlp",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    runner = SimpleNamespace(
        _pp_mtp_kv_only=case != "not_pp_mtp",
        drafter=object(),
        vllm_config=object(),
        parallel_config=object(),
        device=torch.device("cpu"),
        model=object(),
    )

    TPUModelRunner._release_pass1_only_mtp_mlp(runner)

    if expected:
        args = (runner.drafter, runner.vllm_config, runner.parallel_config)
        # The target goes in: its armed MoE layers share buffers with the
        # draft's, which the release then counts as kept.
        assert calls == [((*args, runner.device), {"target_model": runner.model})]
    else:
        assert calls == []


# ---------------------------------------------------------------------------
# Pipeline-chunk buckets reach the draft
# ---------------------------------------------------------------------------

# A pipeline step an eighth of the largest bucket long: the chunk buckets
# added to these paddings.
PADDINGS = [16, 4096, 8192, 16384]
WITH_CHUNKS = [16, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384]


def _bucket_runner(pp_mtp=True):
    from vllm_torchtpu.core.pp_chunk_scheduler import SCHEDULER_CLS

    runner = MagicMock(spec=TPUModelRunner)
    runner._pcp_enabled = False
    runner.num_tokens_paddings = list(PADDINGS)
    runner.max_num_tokens = PADDINGS[-1]
    runner._pp_chunk_granularity = None
    runner._has_mamba_state = False
    runner._pp_mtp_kv_only = pp_mtp
    runner.cache_config = SimpleNamespace(block_size=4352, mamba_cache_mode="none")
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=8),
        scheduler_config=SimpleNamespace(scheduler_cls=SCHEDULER_CLS),
        compilation_config=SimpleNamespace(compile_sizes=list(PADDINGS)),
    )
    runner._add_pipeline_chunk_buckets = (
        TPUModelRunner._add_pipeline_chunk_buckets.__get__(runner)
    )
    runner._check_draft_buckets = TPUModelRunner._check_draft_buckets.__get__(runner)
    drafter = MagicMock(spec=Eagle3Proposer)
    drafter.draft_vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=list(PADDINGS))
    )
    drafter.set_draft_compile_sizes.side_effect = lambda sizes: setattr(
        drafter.draft_vllm_config.compilation_config, "compile_sizes", list(sizes)
    )
    runner.drafter = drafter
    return runner


@pytest.mark.parametrize("switch", [True, False])
def test_chunk_buckets_reach_the_draft_compilation_config(monkeypatch, switch):
    """With the switch off as well: the full draft needs those graphs too."""
    monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", switch)
    runner = _bucket_runner()
    runner._add_pipeline_chunk_buckets()

    assert runner.num_tokens_paddings == WITH_CHUNKS
    assert runner.vllm_config.compilation_config.compile_sizes == WITH_CHUNKS
    runner.drafter.set_draft_compile_sizes.assert_called_once_with(WITH_CHUNKS)
    # And the bucket check then passes.
    runner._check_draft_buckets()


@pytest.mark.parametrize("case", ["not_pp_mtp", "no_drafter"])
def test_chunk_buckets_leave_the_draft_alone_without_pp_mtp(case):
    """As without this change: only the target's config gains the buckets."""
    runner = _bucket_runner(pp_mtp=case != "not_pp_mtp")
    drafter = runner.drafter
    if case == "no_drafter":
        runner.drafter = None

    runner._add_pipeline_chunk_buckets()

    assert runner.vllm_config.compilation_config.compile_sizes == WITH_CHUNKS
    drafter.set_draft_compile_sizes.assert_not_called()
    assert drafter.draft_vllm_config.compilation_config.compile_sizes == PADDINGS


def test_draft_bucket_check_refuses_a_bucket_the_draft_never_compiles():
    runner = _bucket_runner()
    runner.num_tokens_paddings = [16, 2048, 4096, 8192, 16384]
    with pytest.raises(
        RuntimeError, match=r"has no compiled graph for token buckets \[2048\]"
    ):
        runner._check_draft_buckets()


def test_draft_bucket_check_skips_a_stage_without_a_drafter():
    runner = _bucket_runner()
    runner.num_tokens_paddings = [16, 2048, 4096, 8192, 16384]
    runner.drafter = None
    runner._check_draft_buckets()


# ---------------------------------------------------------------------------
# capture_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["switch_on", "switch_off", "not_pp_mtp"])
def test_capture_model_checks_draft_buckets_after_the_drafter_precompile(
    monkeypatch, case
):
    monkeypatch.setattr(envs, "TPU_PP_MTP_PASS1_ONLY", case != "switch_off")
    monkeypatch.setattr(tr, "maybe_create_mm_encoder_manager", lambda *_args: None)
    runner = MagicMock(spec=TPUModelRunner)
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.enforce_eager = False
    runner.lora_config = None
    runner.vllm_config = runner.device = runner.model = None
    runner._pp_mtp_kv_only = case != "not_pp_mtp"
    runner._pcp_enabled = False
    runner._is_async_drafter = True
    calls = []
    runner._async_drafter = MagicMock()
    runner._async_drafter.precompile.side_effect = lambda: calls.append("precompile")
    runner._check_draft_buckets.side_effect = lambda: calls.append("check")

    TPUModelRunner.capture_model(runner)

    if case == "not_pp_mtp":
        # As without this change: no check, the real-path warmups run.
        assert calls == ["precompile"]
        runner._warmup_spec_decode.assert_called_once_with()
        return
    assert calls == ["precompile", "check"]
    # The pipeline's real-path warmups stay skipped (no P4 here).
    runner._warmup_spec_decode.assert_not_called()
    runner._precompile_rejection_sampler.assert_not_called()
