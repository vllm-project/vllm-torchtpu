# Copyright 2025 Google LLC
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

from __future__ import annotations

import collections
import contextlib
import json
import os
import random
import re
import shutil
import signal
import socket
import string
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest
from tpu_release import wait_for_tpu_release
from vllm import LLM, SamplingParams
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.metrics.reader import Counter

from vllm_torchtpu import tpu_info
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

pytestmark = pytest.mark.tpu_test


@pytest.fixture(autouse=True)
def _release_tpu_between_tests(request):
    """Hold the next test until the finished one has given its chips back.

    Tests here that tear an engine down in the test body leave nothing waiting
    on it, so the next test's first engine races the previous one's workers for
    the same device. This supplies that wait.

    It is scoped to this module rather than to every test because other suites
    keep a module-scoped engine alive on purpose, and waiting for those to exit
    between tests would never finish.

    A failed test is skipped. Its engine is still referenced by the traceback
    pytest is holding, so the chips stay busy until the report is written, and
    charging the full timeout there would bury the assertion that matters.
    """
    yield
    report = getattr(request.node, "report_call", None)
    if report is not None and report.failed:
        return
    wait_for_tpu_release()


# Spec-decode e2e integration suite, split across the PR and nightly steps in
# `.buildkite/pipeline_tests.yml`:
#
#   correctness tests  -- representative cases run at PR time AND nightly.
#       Basic model-based tests use bs1 + async and batched + sync on PRs,
#       covering both scheduling modes and batch sizes for each method. The
#       remaining combinations run nightly. Multi-chunk, structured-output,
#       multi-step MTP, sharded-draft, and DP coverage also runs on PRs.
#
#   `*_performance*`   -- `@pytest.mark.nightly`, so the PR steps
#       (`-m "not nightly"`) deselect them and only the nightly steps run
#       them. They assert acceptance-rate floors that are calibration
#       sensitive: a loaded shared agent can push an otherwise healthy run
#       under the floor, and the floors are re-measured against the nightly
#       baselines anyway. They gate throughput, not correctness.


# Every engine in this file runs max_model_len=256 with at most 10 short prompts,
# so no step goes over 256 tokens: a batch-10 prefill is ~200, and a batch-10
# verify with 15 draft tokens is 160. vLLM's default budget here is
# max_model_len * max_num_seqs (2560 at bs10, 1024 at bs4), which only adds
# 512..2560 token buckets that every engine compiles and no step uses.
MAX_NUM_BATCHED_TOKENS = 256


def _is_v7x():
    return (tpu_info.get_tpu_type() or "").startswith("tpu7x")


def _get_tensor_parallel_size():
    if _is_v7x():
        return 2
    return 1


def get_ngram_test_prompts():
    # Seeded: unseeded prompts made every nightly compare a different letter
    # set, so test_sd_correctness_greedy_multi_chunk flapped between 0 and 2
    # divergences on the identical commit (a rolled letter can land on a
    # near-tie between the reference and chunked-spec batch shapes). A fixed
    # seed makes the comparison deterministic run-to-run, like the fixed
    # prompt strings the other methods use.
    rng = random.Random(0)
    num_prompts = 10
    prompts = []
    for _ in range(num_prompts):
        w = rng.choice(list(string.ascii_lowercase))
        prompts.append(f"Keep repeating: {w} {w} {w} {w} {w} {w} {w} {w} {w} {w}")
    return prompts


def get_eagle3_test_prompts():
    num_prompts = 10
    return [
        "Predict the continuation of this sequence: 1 2 3 4 5 6 7 8"
        for _ in range(num_prompts)
    ]


def get_dflash_test_prompts():
    num_prompts = 10
    return [
        "Predict the continuation of this sequence: 1 2 3 4 5 6 7 8"
        for _ in range(num_prompts)
    ]


def get_mtp_test_prompts():
    num_prompts = 10
    return [
        "Predict the continuation of this sequence: 1 2 3 4 5 6 7 8"
        for _ in range(num_prompts)
    ]


def get_dspark_test_prompts():
    num_prompts = 10
    return [
        "Predict the continuation of this sequence: 1 2 3 4 5 6 7 8"
        for _ in range(num_prompts)
    ]


def get_test_prompts(speculative_config: dict):
    method = speculative_config["method"]
    if method == "ngram":
        return get_ngram_test_prompts()
    if method == "eagle3":
        return get_eagle3_test_prompts()
    if method == "dflash":
        return get_dflash_test_prompts()
    if method == "mtp":
        return get_mtp_test_prompts()
    if method == "dspark":
        return get_dspark_test_prompts()
    raise NotImplementedError(f"{method} is not supported yet.")


# Qwen3.5 ships its MTP head inside the target checkpoint, so the speculative
# config carries no separate draft `model`: vLLM resolves the draft to the
# target model itself (SpeculativeConfig, method="mtp"). Qwen3.5-4B declares
# `mtp_num_hidden_layers: 1`, i.e. one MTP decoder layer; K > 1 re-runs that
# same layer per draft step.
QWEN35_MTP_MODEL = "Qwen/Qwen3.5-4B"

# The data-parallel tests run the MoE sibling rather than the dense 4B, and the
# choice is load-bearing. TorchTPU runs ONE chip slice across every DP engine,
# so a forward's collectives pair mesh-wide: an engine that stops issuing
# forwards strands the engines still running, which block in the device program
# on a peer that never arrives. The idle-rank pairing that prevents that
# (TPUModelRunner._run_dp_idle_pairing) is gated on expert parallelism, and
# vLLM refuses `--enable-expert-parallel` for a dense model ("Number of experts
# in the model must be greater than 0 when expert parallelism is enabled"), so
# dense DP deadlocks as soon as the engines drain unevenly. A3B keeps the
# active parameter count small; the MTP head and method="mtp" are identical to
# the 4B, so these tests still exercise the same speculative path.
QWEN35_MTP_DP_MODEL = "Qwen/Qwen3.5-35B-A3B-FP8"

# Separate draft checkpoint; block size 16, hence num_speculative_tokens=15.
QWEN35_DFLASH_DP_DRAFT = "z-lab/Qwen3.5-35B-A3B-DFlash"

# Measured 50.03% per engine on v7x at dp=2 x tp=4.
DFLASH_DP_MIN_ACCEPTANCE_RATE = 0.45

# dp=2 x tp=4: the deployed topology, and the only TP where the draft and
# target KV geometry match. Same 8 chips as the MTP DP tests.
DFLASH_DP_SIZE = 2
DFLASH_DP_TP_SIZE = 4

# Probabilistic DSpark under EP-DP lockstep needs an MoE target with a DSpark
# draft, and DeepSeek-V4-Flash is the one there is (Qwen3-4B has no experts,
# so vLLM rejects expert parallelism for it). dp=8 x tp=1 with expert
# parallelism pairs every engine's draft forward.
DSPARK_DP_SIZE = 8
DSPARK_DP_TP_SIZE = 1
# The sampled rows' acceptance measured 97.91% to 98.82% over five runs on
# v7x. The floor is 0.9 x the lowest, as the single-engine test's.
DSPARK_DP_MIN_ACCEPTANCE_RATE = 0.88


def _qwen35_dflash_dp_kwargs() -> dict:
    return {
        **QWEN35_KWARGS,
        "data_parallel_size": DFLASH_DP_SIZE,
        "tensor_parallel_size": DFLASH_DP_TP_SIZE,
        "kv_cache_dtype": "fp8",
        "enable_expert_parallel": True,
    }


def _qwen35_dflash_speculative_config() -> dict:
    return {
        "method": "dflash",
        "model": QWEN35_DFLASH_DP_DRAFT,
        "num_speculative_tokens": 15,
        # A DFlash draft must shard exactly like its target; draft_tp=1 against
        # a sharded target is rejected at KV-pool materialisation.
        "draft_tensor_parallel_size": DFLASH_DP_TP_SIZE,
    }


# Engine kwargs every Qwen3.5 run in this file needs, on top of the shared
# ones the helpers set.
QWEN35_KWARGS = {
    # Qwen3.5 declares a vision modality; run it text-only so vLLM takes the
    # language-model-only path (see TpuPlatform.check_and_update_config).
    "language_model_only": True,
    "limit_mm_per_prompt": {"image": 0, "video": 0},
    # Qwen3.5 is hybrid (GDN linear attention + full attention). TpuPlatform
    # rejects prefix caching together with speculative decoding on hybrid
    # Mamba models, so keep it off on both the reference and the spec engine
    # (the reference must match the spec run's cache behaviour anyway).
    "enable_prefix_caching": False,
}


def _qwen35_mtp_speculative_config(num_speculative_tokens: int = 1) -> dict:
    return {
        "method": "mtp",
        "num_speculative_tokens": num_speculative_tokens,
    }


# Generation horizon for eagle3 tests, pinned separately from the
# shared one below. The horizon and the floor are one calibration: changing either
# without re-measuring the other invalidates the test.
EAGLE3_PERF_MAX_TOKENS = 16


def _make_sampling_config(
    temperature: float = 0, max_tokens: int = 200, top_k: int = 0
) -> SamplingParams:
    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        top_k=top_k,
        ignore_eos=True,
        repetition_penalty=1,
        frequency_penalty=0,
        presence_penalty=0,
        min_p=0,
        logprobs=None,
    )


@pytest.fixture
def sampling_config():
    return _make_sampling_config()


@pytest.fixture
def model_name():
    return "Qwen/Qwen3-0.6B"


# Spec-decode counter names. `llm.get_metrics()` reports the bare names;
# the HTTP /metrics endpoint reports the Prometheus form with a `_total`
# suffix. Same counters, so both transports derive their names from here.
SPEC_DRAFT_METRIC = "vllm:spec_decode_num_draft_tokens"
SPEC_ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens"
# Request-steps that verified at least one draft.
SPEC_NUM_DRAFTS_METRIC = "vllm:spec_decode_num_drafts"


def _assert_no_spec_divergence(
    prompts: list[str],
    ref_texts: list[str],
    spec_texts: list[str],
    group_keys: list | None = None,
):
    """Speculation must not change greedy output. Shared by the in-process
    and served correctness tests so both apply the same standard.

    Greedy decoding of one prompt has a single answer, but on TPU at
    batch > 1 NEITHER run reproduces it on every row: a row's logits depend
    on its position in the batch (tiling and reduction order), so a near-tie
    argmax can flip for one row while its siblings agree. Speculation does
    not cause this -- the same flip, to the same alternative text, has been
    observed in the no-spec reference -- and because the two runs batch
    differently it lands on different rows. Comparing spec[i] to ref[i]
    positionally charges it to speculation.

    Compare each group's majority output instead. Every row of a group is
    the same prompt with the same params, so each run must agree with itself
    on a majority of the group, and the two majorities must then match. A
    group of one degenerates to exact comparison, so unique-prompt callers
    lose no strictness. A systematic masking or rejection bug moves a
    group's majority and is still caught; a single flipped row inside an
    otherwise-agreeing group is indistinguishable from the tiling noise
    above and is tolerated -- for structured requests the caller's per-row
    schema check still covers every row.

    Rows are grouped by prompt. Pass `group_keys` when rows sharing a prompt
    do NOT share sampling params (a mixed structured/unconstrained batch):
    only rows that are supposed to produce the same text may vote in the
    same majority, so the key has to carry whatever else varies per row.
    """
    assert len(ref_texts) == len(spec_texts) == len(prompts), (
        f"{len(prompts)} prompts, reference produced {len(ref_texts)} "
        f"outputs, speculative produced {len(spec_texts)}"
    )
    keys = prompts if group_keys is None else group_keys
    assert len(keys) == len(prompts), (
        f"{len(prompts)} prompts but {len(keys)} group keys"
    )

    rows_by_key: dict[object, list[int]] = collections.defaultdict(list)
    for i, key in enumerate(keys):
        rows_by_key[key].append(i)
    # A group votes on one expected text, so a key must be at least as
    # fine-grained as the prompt. A key that pools rows with different
    # prompts would compare unrelated outputs and still report a pass.
    for key, rows in rows_by_key.items():
        distinct = {prompts[i] for i in rows}
        assert len(distinct) == 1, (
            f"group key {key!r} pools {len(distinct)} different prompts "
            f"across rows {rows}; the key must include the prompt"
        )

    def majority(texts: list[str], rows: list[int], label: str, key: object) -> str:
        counts = collections.Counter(texts[i] for i in rows)
        modal_text, modal_rows = counts.most_common(1)[0]
        if modal_rows != len(rows):
            print(
                f"{label} is not row-uniform for {key!r}: {len(counts)} "
                f"distinct outputs across {len(rows)} rows "
                f"(majority {modal_rows}/{len(rows)})"
            )
        assert modal_rows * 2 > len(rows), (
            f"no majority {label} output for {key!r}; it is too unstable to "
            f"compare against: {dict(counts)}"
        )
        return modal_text

    misses = 0
    for key, rows in rows_by_key.items():
        ref_modal = majority(ref_texts, rows, "reference", key)
        spec_modal = majority(spec_texts, rows, "speculative", key)
        if spec_modal != ref_modal:
            misses += 1
            print(f"ref_output: {ref_modal}")
            print(f"spec_output: {spec_modal}")

    assert misses == 0


def _assert_acceptance_rate(
    num_draft_tokens: float,
    num_accepted_tokens: float,
    min_acceptance_rate: float,
    method: str,
) -> float:
    """Report the acceptance rate and hold it above the collapse floor.

    Shared by the in-process and served performance tests; each reads the
    counters from its own transport and hands the totals here.
    """
    acceptance_rate = 0.0
    if num_draft_tokens > 0:
        acceptance_rate = num_accepted_tokens / num_draft_tokens
        print(f"Acceptance rate: {acceptance_rate:.2%}")
        print("num_accepted_tokens:" + str(num_accepted_tokens))
        print("num_draft_tokens:" + str(num_draft_tokens))

    assert num_draft_tokens > 0, "Draft tokens should be greater than 0."
    assert acceptance_rate >= min_acceptance_rate, (
        f"Expected at least {min_acceptance_rate:.2%} acceptance rate for "
        f"{method}, got {acceptance_rate:.2%}"
    )
    return acceptance_rate


class _InProcessEngine:
    """Engine backed by LLM(...) in this process -- the default."""

    def __init__(self, llm: LLM):
        self._llm = llm

    def generate(
        self, prompts: list[str], sampling_config: SamplingParams
    ) -> list[str]:
        outputs = self._llm.generate(prompts, sampling_config)
        return [output.outputs[0].text for output in outputs]

    def generate_outputs(
        self,
        prompts: list[str],
        sampling_config: SamplingParams | list[SamplingParams],
    ):
        """The full RequestOutputs, for callers that need more than text."""
        return self._llm.generate(prompts, sampling_config)

    def spec_counters(self) -> tuple[float, float, dict[str, float]]:
        num_draft_tokens = num_accepted_tokens = 0.0
        for metric in self._llm.get_metrics():
            if metric.name == SPEC_DRAFT_METRIC:
                assert isinstance(metric, Counter)
                num_draft_tokens += metric.value
            elif metric.name == SPEC_ACCEPTED_METRIC:
                assert isinstance(metric, Counter)
                num_accepted_tokens += metric.value
        # One engine, reported under the same shape the served backend uses so
        # callers can check per-engine counts without knowing the transport.
        return num_draft_tokens, num_accepted_tokens, {"0": num_draft_tokens}

    def num_drafts(self) -> float:
        num_drafts = 0.0
        for metric in self._llm.get_metrics():
            if metric.name == SPEC_NUM_DRAFTS_METRIC:
                assert isinstance(metric, Counter)
                num_drafts += metric.value
        return num_drafts

    def collective_rpc(self, method, args: tuple = ()) -> list:
        """``method(worker, *args)`` in every worker, one result per worker."""
        return self._llm.llm_engine.collective_rpc(method, args=args)

    def shutdown(self) -> None:
        self._llm.llm_engine.engine_core.shutdown()


@contextlib.contextmanager
def _engine(model_name: str, speculative_config: dict | None, kwargs: dict):
    """Yield a spec-decode engine, in-process or served.

    Data parallelism forces the served path: vLLM rejects
    LLM(data_parallel_size>1) for single-process use unless
    `current_platform.is_tpu()`, and this plugin registers TpuPlatform with
    `_enum = PlatformEnum.OOT`, so the exemption never applies and the
    constructor raises. Everything above the backend -- prompts, the
    reference/speculative sequencing, the assertions -- stays shared.
    """
    if kwargs.get("data_parallel_size", 1) > 1:
        with _serve(model_name, speculative_config, kwargs) as served:
            yield served
        return

    llm_kwargs = {k: v for k, v in kwargs.items() if k != "data_parallel_size"}
    llm = LLM(model=model_name, speculative_config=speculative_config, **llm_kwargs)
    engine = _InProcessEngine(llm)
    try:
        yield engine
    finally:
        engine.shutdown()
        del llm, engine
        cleanup_dist_env_and_memory()
        wait_for_tpu_release()


def _test_correctness_helper(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_name: str,
    speculative_config: dict,
    max_num_seqs: int = 4,
    async_scheduling: bool | None = None,
    extra_kwargs: dict | None = None,
):
    with monkeypatch.context():
        test_prompts = get_test_prompts(speculative_config)

        kwargs = {
            "max_model_len": 256,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "max_num_seqs": max_num_seqs,
            "tensor_parallel_size": _get_tensor_parallel_size(),
            "async_scheduling": async_scheduling,
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        # 1. Reference Run (no speculation)
        with _engine(model_name, None, kwargs) as ref_engine:
            ref_texts = ref_engine.generate(test_prompts, sampling_config)

        # 2. Speculative Run
        with _engine(model_name, speculative_config, kwargs) as spec_engine:
            spec_texts = spec_engine.generate(test_prompts, sampling_config)

        _assert_no_spec_divergence(test_prompts, ref_texts, spec_texts)


@pytest.mark.timeout(1800)
def test_ngram_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_name: str,
):
    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        model_name,
        {
            "method": "ngram",
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 3,
            "num_speculative_tokens": 3,
        },
    )


@pytest.mark.timeout(1800)
def test_ngram_prompt_logprobs(monkeypatch: pytest.MonkeyPatch, model_name: str):
    """Prompt logprobs under ngram speculative decoding match a no-spec run.

    Requests stop after different numbers of tokens and only max_num_seqs run
    at once, so later prompts prefill in the same steps as earlier requests
    verify their drafts.
    """
    prompts = get_ngram_test_prompts()
    sampling = [
        SamplingParams(
            temperature=0, max_tokens=8 + 4 * i, ignore_eos=True, prompt_logprobs=1
        )
        for i in range(len(prompts))
    ]
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 4,
        "tensor_parallel_size": _get_tensor_parallel_size(),
        "disable_log_stats": False,
    }
    with monkeypatch.context():
        with _engine(model_name, None, kwargs) as ref_engine:
            ref_outputs = ref_engine.generate_outputs(prompts, sampling)
        with _engine(
            model_name,
            {
                "method": "ngram",
                "prompt_lookup_max": 5,
                "prompt_lookup_min": 3,
                "num_speculative_tokens": 3,
            },
            kwargs,
        ) as spec_engine:
            spec_outputs = spec_engine.generate_outputs(prompts, sampling)
            assert spec_engine.num_drafts() > 0

    for ref_output, spec_output in zip(ref_outputs, spec_outputs):
        token_ids = spec_output.prompt_token_ids
        ref_rows, spec_rows = ref_output.prompt_logprobs, spec_output.prompt_logprobs
        assert spec_rows is not None and len(spec_rows) == len(token_ids)
        assert ref_rows is not None and spec_rows[0] is None
        for pos, token in enumerate(token_ids[1:], start=1):
            ref_lp = ref_rows[pos][token].logprob
            spec_lp = spec_rows[pos][token].logprob
            # One bf16 step of the logsumexp around the logits' magnitude.
            assert abs(ref_lp - spec_lp) <= 0.125, (pos, ref_lp, spec_lp)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "max_num_seqs,async_scheduling",
    [
        pytest.param(1, False, id="bs1-sync", marks=pytest.mark.nightly),
        pytest.param(1, True, id="bs1-async"),
        pytest.param(10, False, id="bs10-sync"),
        pytest.param(10, True, id="bs10-async", marks=pytest.mark.nightly),
    ],
)
def test_eagle3_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    async_scheduling: bool,
):
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"

    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        model_name,
        {
            "method": "eagle3",
            "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
            "num_speculative_tokens": 3,
            "draft_tensor_parallel_size": 1,
        },
        max_num_seqs=max_num_seqs,
        async_scheduling=async_scheduling,
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "async_scheduling",
    [
        pytest.param(False, id="sync"),
        pytest.param(True, id="async", marks=pytest.mark.nightly),
    ],
)
def test_eagle3_dynamic_schedule_cuts_verified_drafts(
    sampling_config: SamplingParams,
    async_scheduling: bool,
):
    """A num_speculative_tokens_per_batch_size schedule below the drafter's K
    sets how many drafts each step verifies, and greedy output is unchanged.

    The drafter still proposes K. Sync scheduling verifies every draft the
    runner returns, so the runner cuts them; async sizes the next window in
    the scheduler.
    """
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    speculative_config = {
        "method": "eagle3",
        "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": 1,
        # One draft per request and step, at every batch size.
        "num_speculative_tokens_per_batch_size": [[1, 10, 1]],
    }
    prompts = get_eagle3_test_prompts()
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 10,
        "tensor_parallel_size": _get_tensor_parallel_size(),
        "async_scheduling": async_scheduling,
        "disable_log_stats": False,
    }
    with _engine(model_name, None, kwargs) as ref_engine:
        ref_texts = ref_engine.generate(prompts, sampling_config)
    with _engine(model_name, speculative_config, kwargs) as spec_engine:
        spec_texts = spec_engine.generate(prompts, sampling_config)
        num_draft_tokens, _, _ = spec_engine.spec_counters()
        num_drafts = spec_engine.num_drafts()

    _assert_no_spec_divergence(prompts, ref_texts, spec_texts)
    print(f"num_drafts={num_drafts} num_draft_tokens={num_draft_tokens}")
    assert num_drafts > 0
    assert num_draft_tokens == num_drafts, (
        "every verifying step must carry the one draft the schedule allows"
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "max_num_seqs,async_scheduling",
    [
        pytest.param(1, False, id="bs1-sync", marks=pytest.mark.nightly),
        pytest.param(1, True, id="bs1-async"),
        pytest.param(10, False, id="bs10-sync"),
        pytest.param(10, True, id="bs10-async", marks=pytest.mark.nightly),
    ],
)
def test_dflash_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    async_scheduling: bool,
):
    model_name = "Qwen/Qwen3-4B"
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        model_name,
        {
            "method": "dflash",
            "model": "z-lab/Qwen3-4B-DFlash-b16",
            "num_speculative_tokens": 15,
            "draft_tensor_parallel_size": 1,
        },
        max_num_seqs=max_num_seqs,
        async_scheduling=async_scheduling,
        extra_kwargs={"gpu_memory_utilization": 0.6},
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "max_num_seqs,async_scheduling",
    [
        pytest.param(1, False, id="bs1-sync", marks=pytest.mark.nightly),
        pytest.param(1, True, id="bs1-async"),
        pytest.param(10, False, id="bs10-sync"),
        pytest.param(10, True, id="bs10-async", marks=pytest.mark.nightly),
    ],
)
def test_dspark_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    async_scheduling: bool,
):
    """DSpark must not change greedy output vs a no-spec reference.

    Rejection sampling guarantees equality regardless of what the block
    drafter proposes; a mismatch means the Markov sampling loop, the dense
    query-block layout (K slots, anchor is the first prediction), or the
    draft KV plumbing corrupted the verify pass.
    """
    model_name = "Qwen/Qwen3-4B"
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        model_name,
        {
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "draft_tensor_parallel_size": 1,
        },
        max_num_seqs=max_num_seqs,
        async_scheduling=async_scheduling,
        extra_kwargs={"gpu_memory_utilization": 0.6},
    )


def _count_gathered_q(worker) -> bool:
    """From now on, count the verify chunks this worker's drafter hands a q
    (gather_draft_probs returns one, which the rejection sampler takes as
    draft_probs). Returns whether the drafter samples its drafts."""
    drafter = worker.model_runner.drafter
    gather = drafter.gather_draft_probs
    drafter.num_gathered_q = 0

    def counted(*args):
        q = gather(*args)
        drafter.num_gathered_q += q is not None
        return q

    drafter.gather_draft_probs = counted
    return drafter.probabilistic


def _num_gathered_q(worker) -> int:
    return worker.model_runner.drafter.num_gathered_q


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "min_acceptance_rate",
    # Measured 93.4-95.7% (mean 94.7%) over 5 runs at engine seeds 0-4 on v7x
    # with the sharded drafter this test uses (94.3-95.3% with a replicated
    # one). The floor is 0.9 x mean, the margin upstream's GPU DSpark test
    # uses.
    [0.85],
)
def test_dspark_probabilistic_mixed_batch(
    monkeypatch: pytest.MonkeyPatch, min_acceptance_rate: float
):
    """Probabilistic DSpark drafting in a batch of greedy and sampled rows.

    Sampled rows (temperature 1, top_k 1) take the probabilistic path end to
    end: the drafter samples at temperature 1 (top-k is not applied to the
    draft), q is kept per request, and verification runs the min(1, p / q)
    accept test and the max(0, p - q) recovery. With top_k 1 the target p is
    one-hot at its argmax, so the output is still deterministic: every row
    must match a no-spec reference, and a mismatch means the probabilistic
    path corrupted a row. The sampled rows' acceptance rate is then the
    drafter's hit rate on fixed text, stable enough to catch a NaN q (every
    draft rejected) or broken draft sampling. One-hot p also makes the
    output the same with or without q, so the workers count the verify
    chunks that got one.
    """
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")
    model_name = "Qwen/Qwen3-4B"
    prompts = get_dspark_test_prompts()
    # Alternate greedy and sampled rows so every step's batch mixes both.
    greedy_rows = list(range(0, len(prompts), 2))
    sampled_rows = list(range(1, len(prompts), 2))
    params = [
        _make_sampling_config(temperature=0)
        if i in greedy_rows
        else _make_sampling_config(temperature=1.0, top_k=1)
        for i in range(len(prompts))
    ]
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": len(prompts),
        "tensor_parallel_size": _get_tensor_parallel_size(),
        "async_scheduling": True,
        "disable_log_stats": False,
        "gpu_memory_utilization": 0.6,
    }
    speculative_config = {
        "method": "dspark",
        "model": "deepseek-ai/dspark_qwen3_4b_block7",
        "num_speculative_tokens": 7,
        # Sharded like the target: under TP > 1 a replicated drafter drafts
        # greedily (see DSparkProposer.load_model).
        "draft_tensor_parallel_size": _get_tensor_parallel_size(),
        "draft_sample_method": "probabilistic",
    }
    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        with _engine(model_name, None, kwargs) as ref_engine:
            ref_outputs = ref_engine.generate_outputs(prompts, params)
        with _engine(model_name, speculative_config, kwargs) as spec_engine:
            assert all(spec_engine.collective_rpc(_count_gathered_q)), (
                "the drafter fell back to greedy drafting"
            )
            spec_outputs = spec_engine.generate_outputs(prompts, params)
            gathered = spec_engine.collective_rpc(_num_gathered_q)
            # The sampled rows' acceptance on their own: the greedy rows'
            # would mask a collapse in the counters of the mixed run.
            drafted_before, accepted_before, _ = spec_engine.spec_counters()
            spec_engine.generate_outputs(
                [prompts[i] for i in sampled_rows], [params[i] for i in sampled_rows]
            )
            drafted, accepted, _ = spec_engine.spec_counters()

    assert all(n > 0 for n in gathered), (
        f"a worker never handed the rejection sampler a q: {gathered}"
    )
    _assert_acceptance_rate(
        drafted - drafted_before,
        accepted - accepted_before,
        min_acceptance_rate,
        "dspark (probabilistic)",
    )
    # Greedy and sampled rows vote separately: their params differ.
    _assert_no_spec_divergence(
        prompts,
        [o.outputs[0].text for o in ref_outputs],
        [o.outputs[0].text for o in spec_outputs],
        group_keys=[(prompts[i], i in greedy_rows) for i in range(len(prompts))],
    )


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_dspark_probabilistic_mixed_batch_dp_ep():
    """test_dspark_probabilistic_mixed_batch under EP-DP lockstep.

    Expert parallelism pairs the DP engines' draft forwards, so an engine
    whose batch is all greedy, or that replays a padding chunk, must run the
    program a sampling engine runs; a mismatch hangs until the timeout.
    """
    _require_chips_for_dp(DSPARK_DP_SIZE, DSPARK_DP_TP_SIZE)
    # Two rows per engine on average, alternating greedy and sampled.
    prompts = get_dspark_test_prompts() * 2
    greedy_rows = set(range(0, len(prompts), 2))
    sampled_rows = [i for i in range(len(prompts)) if i not in greedy_rows]
    params = [
        _make_sampling_config(temperature=0)
        if i in greedy_rows
        else _make_sampling_config(temperature=1.0, top_k=1)
        for i in range(len(prompts))
    ]
    kwargs = {
        **_dsv4_dspark_kwargs(),
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": len(prompts),
        "tensor_parallel_size": DSPARK_DP_TP_SIZE,
        "data_parallel_size": DSPARK_DP_SIZE,
        # As in the other DeepSeek-V4 DSpark tests.
        "async_scheduling": False,
    }
    speculative_config = {
        **_dsv4_dspark_speculative_config(),
        "draft_sample_method": "probabilistic",
    }
    with _serve(DSV4_DSPARK_MODEL, None, kwargs) as ref_engine:
        ref_texts = ref_engine.generate_each(prompts, params)
    with _serve(DSV4_DSPARK_MODEL, speculative_config, kwargs) as spec_engine:
        spec_texts = spec_engine.generate_each(prompts, params)
        drafted_before, accepted_before, _ = spec_engine.spec_counters()
        spec_engine.generate_each(
            [prompts[i] for i in sampled_rows], [params[i] for i in sampled_rows]
        )
        drafted, accepted, _ = spec_engine.spec_counters()
        server_log = _read_log(spec_engine.log_path)

    assert "probabilistic drafting enabled" in server_log, (
        "the drafter fell back to greedy drafting"
    )
    _assert_acceptance_rate(
        drafted - drafted_before,
        accepted - accepted_before,
        DSPARK_DP_MIN_ACCEPTANCE_RATE,
        "dspark (probabilistic, DP + EP)",
    )
    _assert_no_spec_divergence(
        prompts,
        ref_texts,
        spec_texts,
        group_keys=[(prompts[i], i in greedy_rows) for i in range(len(prompts))],
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "max_num_seqs,async_scheduling",
    [
        pytest.param(1, False, id="bs1-sync", marks=pytest.mark.nightly),
        pytest.param(1, True, id="bs1-async"),
        pytest.param(4, False, id="bs4-sync"),
        pytest.param(4, True, id="bs4-async", marks=pytest.mark.nightly),
    ],
)
def test_qwen35_mtp_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    async_scheduling: bool,
):
    """Qwen3.5 MTP must not change greedy output vs a no-spec reference.

    This is the hybrid-model spec-decode path: between the target's verify
    forward and the draft's propose the runner has to roll the GDN recurrent
    state back over the rejected tokens. A broken rollback shows up here as a
    text mismatch (the target decodes from contaminated state), which the
    acceptance-rate check in test_qwen35_mtp_performance_greedy cannot see.
    """
    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        QWEN35_MTP_MODEL,
        _qwen35_mtp_speculative_config(),
        max_num_seqs=max_num_seqs,
        async_scheduling=async_scheduling,
        extra_kwargs=QWEN35_KWARGS,
    )


@pytest.mark.timeout(1800)
def test_qwen35_mtp_correctness_greedy_multi_step(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """Same correctness guarantee with K=2 draft tokens per step.

    Qwen3.5-4B has a single MTP layer, so K=2 runs that layer twice per step
    and exercises the drafter's multi-step loop (per-step draft attention
    metadata, GDN state advance/rollback across >1 speculated token) that the
    K=1 configuration never reaches.
    """
    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        QWEN35_MTP_MODEL,
        _qwen35_mtp_speculative_config(num_speculative_tokens=2),
        max_num_seqs=4,
        async_scheduling=False,
        extra_kwargs=QWEN35_KWARGS,
    )


def _generated_logprobs(output) -> list[tuple[int, float, int]]:
    """(token id, its logprob, top-1 token id) for each generated token."""
    completion = output.outputs[0]
    assert completion.logprobs is not None
    assert len(completion.logprobs) == len(completion.token_ids)
    rows = []
    for token_id, entry in zip(completion.token_ids, completion.logprobs):
        # A logprobs row paired with the wrong slot or request shows up here:
        # every entry must carry the token that was actually generated.
        assert token_id in entry, f"token {token_id} missing from {entry}"
        top1 = next(t for t, lp in entry.items() if lp.rank == 1)
        rows.append((token_id, entry[token_id].logprob, top1))
    return rows


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "max_num_seqs,async_scheduling",
    [
        pytest.param(1, True, id="bs1-async"),
        pytest.param(4, False, id="bs4-sync", marks=pytest.mark.nightly),
    ],
)
def test_qwen35_mtp_logprobs_greedy(
    monkeypatch: pytest.MonkeyPatch,
    max_num_seqs: int,
    async_scheduling: bool,
):
    """MTP must return the logprobs a no-spec reference returns.

    A verify step computes a logprobs row for every draft and bonus slot and
    keeps each request's accepted rows once the tokens reach the host. K=2
    gives every verify two draft slots plus the bonus. Rows whose greedy text
    differs from the reference (batch-position near-ties, see
    _assert_no_spec_divergence) are not compared, but most must match.
    """
    sampling = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, logprobs=1)
    requested_ids = [10, 20, 30]
    custom_sampling = SamplingParams(
        temperature=0,
        max_tokens=64,
        ignore_eos=True,
        logprob_token_ids=requested_ids,
    )
    prompts = get_mtp_test_prompts()
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": max_num_seqs,
        "tensor_parallel_size": _get_tensor_parallel_size(),
        "async_scheduling": async_scheduling,
        **QWEN35_KWARGS,
    }
    with monkeypatch.context():
        with _engine(QWEN35_MTP_MODEL, None, kwargs) as ref_engine:
            ref_outputs = ref_engine.generate_outputs(prompts, sampling)
            ref_custom_outputs = ref_engine.generate_outputs(prompts, custom_sampling)
        with _engine(
            QWEN35_MTP_MODEL,
            _qwen35_mtp_speculative_config(num_speculative_tokens=2),
            kwargs,
        ) as spec_engine:
            spec_outputs = spec_engine.generate_outputs(prompts, sampling)
            spec_custom_outputs = spec_engine.generate_outputs(prompts, custom_sampling)

    compared = 0
    for ref_output, spec_output in zip(ref_outputs, spec_outputs):
        ref_rows = _generated_logprobs(ref_output)
        spec_rows = _generated_logprobs(spec_output)
        if [r[0] for r in ref_rows] != [s[0] for s in spec_rows]:
            continue
        compared += 1
        for pos, ((_, ref_lp, ref_top), (_, spec_lp, spec_top)) in enumerate(
            zip(ref_rows, spec_rows)
        ):
            # One bf16 step of the logsumexp around the logits' magnitude.
            assert abs(ref_lp - spec_lp) <= 0.125, (pos, ref_lp, spec_lp)
            assert ref_top == spec_top, (pos, ref_top, spec_top)
    assert compared > len(prompts) // 2, (
        f"only {compared}/{len(prompts)} outputs matched the reference text"
    )

    compared_custom = 0
    for ref_output, spec_output in zip(ref_custom_outputs, spec_custom_outputs):
        ref_comp = ref_output.outputs[0]
        spec_comp = spec_output.outputs[0]
        assert ref_comp.logprobs is not None and spec_comp.logprobs is not None
        assert len(ref_comp.logprobs) == len(ref_comp.token_ids)
        assert len(spec_comp.logprobs) == len(spec_comp.token_ids)
        if list(ref_comp.token_ids) != list(spec_comp.token_ids):
            continue
        compared_custom += 1
        for pos, (token_id, ref_entry, spec_entry) in enumerate(
            zip(ref_comp.token_ids, ref_comp.logprobs, spec_comp.logprobs)
        ):
            expected_keys = set(requested_ids) | {token_id}
            assert set(ref_entry.keys()) == expected_keys, (pos, ref_entry)
            assert set(spec_entry.keys()) == expected_keys, (pos, spec_entry)
            for tid in expected_keys:
                # Sampled tokens sit near the top logit (1 bf16 ULP = 0.125);
                # arbitrary deep-tail IDs (e.g. logprob ~ -15) combine bf16
                # rounding on both the tail logit and logsumexp across verify
                # vs. plain decode matmuls.
                tol = 0.125 if tid == token_id else 0.5
                assert abs(ref_entry[tid].logprob - spec_entry[tid].logprob) <= tol, (
                    pos,
                    tid,
                    ref_entry[tid].logprob,
                    spec_entry[tid].logprob,
                )
    assert compared_custom > len(prompts) // 2, (
        f"only {compared_custom}/{len(prompts)} custom logprob_token_ids outputs "
        "matched the reference text"
    )


def _direct_calls(self) -> int:
    """This worker's direct calls through ``tpu_compile``'s wrappers so far."""
    from vllm_torchtpu.compilation import fast_dispatch

    return fast_dispatch._STATS[0]


@pytest.mark.timeout(1800)
def test_qwen35_mtp_fast_compiled_call_keeps_greedy_tokens(
    monkeypatch: pytest.MonkeyPatch, sampling_config: SamplingParams
):
    """``tpu_compile.fast_compiled_call`` runs the compiled functions' code
    directly, without Dynamo's call path around the ``tpu`` backend, so a
    ``torch_tpu`` change can break it without breaking the default path. It
    must give Qwen3.5 MTP's greedy tokens exactly as the option off does: one
    request at a time, the two engines run the same programs on the same
    batches."""
    prompts = get_mtp_test_prompts()
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 1,
        "tensor_parallel_size": _get_tensor_parallel_size(),
        "async_scheduling": True,
        **QWEN35_KWARGS,
    }
    armed = {
        **kwargs,
        "additional_config": {"tpu_compile": {"fast_compiled_call": True}},
    }
    speculative_config = _qwen35_mtp_speculative_config(num_speculative_tokens=2)
    results = {}
    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        for arm, engine_kwargs in (("off", kwargs), ("on", armed)):
            with _engine(QWEN35_MTP_MODEL, speculative_config, engine_kwargs) as engine:
                # The warm-up already dispatches directly; count generation only.
                before = engine.collective_rpc(_direct_calls)
                outputs = engine.generate_outputs(prompts, sampling_config)
                after = engine.collective_rpc(_direct_calls)
                results[arm] = (
                    [list(output.outputs[0].token_ids) for output in outputs],
                    [b - a for a, b in zip(before, after, strict=True)],
                )
    off_tokens, off_direct = results["off"]
    on_tokens, on_direct = results["on"]
    assert on_tokens == off_tokens
    assert all(n == 0 for n in off_direct), (
        f"the default engine dispatched directly during generation (the tokens "
        f"matched): {off_direct}"
    )
    # The option took effect while serving: every worker dispatched directly.
    assert on_direct and all(n > 0 for n in on_direct), (
        f"the armed engine did not dispatch directly during generation (the tokens "
        f"matched): {on_direct}"
    )


def _spy_candidate_verifies(self) -> None:
    """Count this worker's verify chunks sampled from per-shard candidates."""
    from vllm_torchtpu.runner import candidate_sampling

    sample = candidate_sampling.sample_verify_chunk

    def counted(*args, **kwargs):
        counted.calls += 1
        return sample(*args, **kwargs)

    counted.calls = 0
    candidate_sampling.sample_verify_chunk = counted


def _candidate_verifies(self) -> int | None:
    """The count `_spy_candidate_verifies` keeps, or None when the candidate
    verify did not arm on this worker."""
    from vllm_torchtpu.runner import candidate_sampling

    if self.model_runner._candidate_head is None:
        return None
    return candidate_sampling.sample_verify_chunk.calls


def _candidate_op_mismatch(self) -> str | None:
    """Run this worker's candidate verify op, the TP mesh program verify
    steps call, at a verify shape the warm-up compiled, on rows whose
    decisions do not depend on the draws: each row has one maximum, each
    request is greedy or keeps top_k=1, and every second draft is its row's
    maximum. None when the bonus and recovered tokens are the maxima and the
    accept flags mark the drafts that are, else what differs."""
    import torch

    from vllm_torchtpu.layers.adapter.sample.candidate_sampling import (
        candidate_verify_decisions,
    )
    from vllm_torchtpu.runner.candidate_sampling import NARROW_CANDIDATES

    runner = self.model_runner
    candidate_head = runner._candidate_head
    if candidate_head is None or candidate_head.gathered_logits:
        return "no candidate verify mesh on this worker"
    head = candidate_head.head
    vocab, shard = head.org_vocab_size, head.num_embeddings_per_partition
    rows, num_bonus = max(runner._spec_verify_warm_pairs(), key=lambda p: p[1])
    # Seeded alike on every rank, so the ranks hold shards of the same rows.
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn((rows, head.tp_size * shard), generator=gen).clamp(-4, 4)
    maxima = torch.randint(0, vocab, (rows,), generator=gen)
    logits[torch.arange(rows), maxima] = 8.0
    start = head.tp_rank * shard
    local = logits[:, start : start + shard].to(torch.bfloat16).contiguous()
    # Every row is a verified slot, and the last num_bonus rows hold the
    # bonus tokens.
    num_targets = rows
    bonus_idx = torch.arange(rows - num_bonus, rows, dtype=torch.int32)
    target_idx = torch.arange(rows, dtype=torch.int32)
    bonus_max, target_max = maxima[rows - num_bonus :], maxima
    draft = torch.where(
        torch.arange(num_targets) % 2 == 0, target_max, (target_max + 1) % vocab
    ).to(torch.int32)
    # Odd requests keep top_k=1 at temperature 1, even ones are greedy.
    sampled = (torch.arange(num_bonus) % 2 == 1)[:, None]
    temps = sampled.to(torch.bfloat16)
    top_k = sampled.to(torch.int32)
    top_p = torch.ones((num_bonus, 1), dtype=torch.float32)
    segment = torch.arange(num_targets) % num_bonus
    # The width steps whose requests keep top_k <= 48 take.
    width = NARROW_CANDIDATES
    accept_u = torch.rand((num_targets,), generator=gen)
    operands = (
        local,
        bonus_idx,
        target_idx,
        candidate_head.bounds,
        draft,
        temps,
        top_k,
        top_p,
        temps[segment],
        top_k[segment],
        top_p[segment],
        torch.rand((num_bonus, width), generator=gen),
        accept_u,
        torch.rand((num_targets, width), generator=gen),
        accept_u,
        torch.zeros((2,), dtype=torch.int32),
    )
    bonus, accepted, recovered, exact = candidate_verify_decisions(
        *(t.to(runner.device) for t in operands),
        vocab_size=vocab,
        kc=width,
        synthetic=False,
    )
    mismatches = [
        f"{name} {got.tolist()} != {want.tolist()}"
        for name, got, want in (
            ("bonus", bonus.cpu().long(), bonus_max),
            ("accepted", accepted.cpu().long(), (draft == target_max).long()),
            ("recovered", recovered.cpu().long(), target_max),
        )
        if not torch.equal(got, want)
    ]
    # Every row has one maximum and keeps at most one token, so the
    # candidates hold every kept token and the program must not fall back.
    if not bool(exact.cpu().all()):
        mismatches.append(f"exact {exact.cpu().tolist()}: the program fell back")
    return "; ".join(mismatches) or None


@pytest.mark.timeout(1800)
def test_qwen35_mtp_candidate_sampling_serves_top_k_requests(
    monkeypatch: pytest.MonkeyPatch,
):
    """tpu_vocab_parallel_sampling="all" arms the candidate verify on a TP > 1
    LM head, non-greedy requests that keep top_k <= 100 verify their MTP
    drafts from per-shard candidates on every worker, and the served verify
    op returns the decisions of rows whose outcome is known."""
    tp = _get_tensor_parallel_size()
    if tp < 2:
        pytest.skip("candidate sampling needs a vocab-parallel LM head")
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 4,
        "tensor_parallel_size": tp,
        "async_scheduling": True,
        "additional_config": {VOCAB_PARALLEL_SAMPLING_KEY: "all"},
        **QWEN35_KWARGS,
    }
    sampling = SamplingParams(
        temperature=0.7, top_k=20, top_p=0.8, max_tokens=32, ignore_eos=True
    )
    speculative_config = _qwen35_mtp_speculative_config(num_speculative_tokens=3)
    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        with _engine(QWEN35_MTP_MODEL, speculative_config, kwargs) as engine:
            engine.collective_rpc(_spy_candidate_verifies)
            outputs = engine.generate_outputs(get_mtp_test_prompts(), sampling)
            verifies = engine.collective_rpc(_candidate_verifies)
            mismatches = engine.collective_rpc(_candidate_op_mismatch)
    assert all(len(output.outputs[0].token_ids) == 32 for output in outputs)
    assert verifies and None not in verifies, (
        f"the candidate verify did not arm on every worker: {verifies}"
    )
    assert all(n > 0 for n in verifies), (
        f"no verify chunk sampled from candidates on some worker: {verifies}"
    )
    # ignore_eos keeps the lengths above whatever tokens the op returns; rows
    # with a known outcome check its decisions.
    assert mismatches and all(m is None for m in mismatches), (
        f"candidate verify op decisions differ: {mismatches}"
    )


def _candidate_step_counts(self) -> tuple[int, int, int] | None:
    """This worker's non-greedy spec steps that sampled 64 candidates per
    shard, 128, and the full logits, or None when the candidate verify did
    not arm."""
    candidate_head = self.model_runner._candidate_head
    if candidate_head is None:
        return None
    counts = candidate_head.counts
    return counts.candidates[64], counts.candidates[128], counts.full_logits


@pytest.mark.timeout(1800)
def test_ngram_candidate_sampling_keeps_top1_greedy(
    monkeypatch: pytest.MonkeyPatch, model_name: str
):
    """tpu_vocab_parallel_sampling="all" arms the candidate verify for ngram
    drafts on a TP > 1 LM head: top_k=1 requests verify from 64 candidates
    per shard and keep the greedy tokens, and top_k=64, top_p=0.95 requests
    verify from 128."""
    tp = _get_tensor_parallel_size()
    if tp < 2:
        pytest.skip("candidate sampling needs a vocab-parallel LM head")
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 4,
        "tensor_parallel_size": tp,
        "async_scheduling": False,
        "additional_config": {VOCAB_PARALLEL_SAMPLING_KEY: "all"},
    }
    speculative_config = {
        "method": "ngram",
        "num_speculative_tokens": 3,
        "prompt_lookup_max": 4,
    }
    prompt = [
        "Repeat the phrase tensor parallelism twice: tensor parallelism, "
        "tensor parallelism, "
    ]
    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        with _engine(model_name, speculative_config, kwargs) as engine:
            greedy = engine.generate_outputs(
                prompt, SamplingParams(temperature=0.0, max_tokens=16)
            )
            before = engine.collective_rpc(_candidate_step_counts)
            top1 = engine.generate_outputs(
                prompt, SamplingParams(temperature=0.8, top_k=1, max_tokens=16)
            )
            after_top1 = engine.collective_rpc(_candidate_step_counts)
            top64 = engine.generate_outputs(
                prompt,
                SamplingParams(temperature=0.8, top_k=64, top_p=0.95, max_tokens=16),
            )
            after = engine.collective_rpc(_candidate_step_counts)
    assert None not in before + after, (
        f"the candidate verify did not arm on every worker: {after}"
    )
    assert len(greedy[0].outputs[0].token_ids) > 0
    assert top1[0].outputs[0].token_ids == greedy[0].outputs[0].token_ids
    # (64-wide, 128-wide) steps each run added: top_k=1 steps take the
    # narrow width only, top_k=64 steps the wide one.
    top1_steps = [(a[0] - b[0], a[1] - b[1]) for a, b in zip(after_top1, before)]
    top64_steps = [(a[0] - b[0], a[1] - b[1]) for a, b in zip(after, after_top1)]
    assert all(n > 0 and w == 0 for n, w in top1_steps), top1_steps
    assert len(top64[0].outputs[0].token_ids) > 0
    assert all(n == 0 and w > 0 for n, w in top64_steps), top64_steps


def _test_performance_helper(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    speculative_config: dict,
    min_acceptance_rate: float,
    max_num_seqs: int = 4,
    model_name: str = "Qwen/Qwen3-0.6B",
    async_scheduling: bool | None = None,
    extra_kwargs: dict | None = None,
):
    with monkeypatch.context():
        test_prompts = get_test_prompts(speculative_config)

        kwargs = {
            "max_model_len": 256,
            "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
            "max_num_seqs": max_num_seqs,
            "tensor_parallel_size": _get_tensor_parallel_size(),
            "enable_prefix_caching": False,
            "async_scheduling": async_scheduling,
            "disable_log_stats": False,
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        with _engine(model_name, speculative_config, kwargs) as spec_engine:
            spec_engine.generate(test_prompts, sampling_config)
            num_draft_tokens, num_accepted_tokens, per_engine = (
                spec_engine.spec_counters()
            )

        # Every engine must have drafted. Under data parallelism a drafter
        # that failed to load on one engine leaves the summed rate looking
        # healthy; with one engine this is just "the drafter ran".
        expected_engines = kwargs.get("data_parallel_size", 1)
        print(f"{speculative_config['method']} per_engine={per_engine}")
        assert len(per_engine) == expected_engines, (
            f"expected {expected_engines} engine(s) to report draft "
            f"counters, got {per_engine}"
        )
        idle = sorted(e for e, n in per_engine.items() if n <= 0)
        assert not idle, f"engine(s) {idle} produced no draft tokens"

        _assert_acceptance_rate(
            num_draft_tokens,
            num_accepted_tokens,
            min_acceptance_rate,
            speculative_config["method"],
        )


@pytest.mark.nightly
@pytest.mark.timeout(1800)
def test_ngram_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    _test_performance_helper(
        monkeypatch,
        sampling_config,
        {
            "method": "ngram",
            "prompt_lookup_max": 2,
            "prompt_lookup_min": 2,
            "num_speculative_tokens": 4,
        },
        min_acceptance_rate=0.85,
    )


@pytest.mark.nightly
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "async_scheduling", [pytest.param(False, id="sync"), pytest.param(True, id="async")]
)
@pytest.mark.parametrize(
    "max_num_seqs", [pytest.param(1, id="bs1"), pytest.param(10, id="bs10")]
)
@pytest.mark.parametrize(
    "temperature, min_acceptance_rate",
    # Non-greedy accepts fewer drafts than greedy (the target samples instead
    # of taking the argmax), so it gets a lower floor. The floor is a
    # regression guard against a broken non-greedy/async pipeline (acceptance
    # collapsing to ~0, hangs, or empty output), not a quality target. The run
    # is deterministic: sampling draws come from the runner's seeded generator
    # (model_config.seed, default 0), so the rate is reproducible run-to-run.
    [pytest.param(0.0, 0.75, id="greedy"), pytest.param(0.7, 0.3, id="non_greedy")],
)
def test_eagle3_performance(
    monkeypatch: pytest.MonkeyPatch,
    max_num_seqs: int,
    async_scheduling: bool,
    temperature: float,
    min_acceptance_rate: float,
):
    _test_performance_helper(
        monkeypatch,
        _make_sampling_config(temperature, max_tokens=EAGLE3_PERF_MAX_TOKENS),
        {
            "method": "eagle3",
            "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
            "num_speculative_tokens": 2,
            "draft_tensor_parallel_size": 1,
        },
        min_acceptance_rate=min_acceptance_rate,
        max_num_seqs=max_num_seqs,
        model_name="NousResearch/Meta-Llama-3.1-8B-Instruct",
        async_scheduling=async_scheduling,
    )


@pytest.mark.nightly
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "async_scheduling", [pytest.param(False, id="sync"), pytest.param(True, id="async")]
)
@pytest.mark.parametrize(
    "max_num_seqs, min_acceptance_rate",
    # The floor is a collapse guard (acceptance ~0, hangs), not a quality
    # target. Nightly v7x/TP2 runs are deterministic per batch size: bs1
    # accepts exactly one draft token per step (80/1200 = 6.67%), bs4 lands
    # at ~7.7-10.8%, so bs1 gets a 5% floor and bs4 gets a 7% floor.
    [pytest.param(1, 0.05, id="bs1"), pytest.param(4, 0.07, id="bs4")],
)
def test_dflash_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    min_acceptance_rate: float,
    async_scheduling: bool,
):
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_performance_helper(
        monkeypatch,
        sampling_config,
        {
            "method": "dflash",
            "model": "z-lab/Qwen3-4B-DFlash-b16",
            "num_speculative_tokens": 15,
            "draft_tensor_parallel_size": 1,
        },
        min_acceptance_rate=min_acceptance_rate,
        max_num_seqs=max_num_seqs,
        model_name="Qwen/Qwen3-4B",
        async_scheduling=async_scheduling,
        extra_kwargs={"gpu_memory_utilization": 0.6},
    )


@pytest.mark.nightly
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "async_scheduling", [pytest.param(False, id="sync"), pytest.param(True, id="async")]
)
@pytest.mark.parametrize(
    "max_num_seqs, min_acceptance_rate",
    [pytest.param(1, 0.05, id="bs1"), pytest.param(4, 0.07, id="bs4")],
)
def test_dspark_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    min_acceptance_rate: float,
    async_scheduling: bool,
):
    """DSpark proposes and gets drafts accepted at a useful rate.

    The floor is a collapse guard, not a quality target: it catches a
    drafter that silently stops proposing or whose Markov-biased drafts
    stop matching the target entirely.
    """
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_performance_helper(
        monkeypatch,
        sampling_config,
        {
            "method": "dspark",
            "model": "deepseek-ai/dspark_qwen3_4b_block7",
            "num_speculative_tokens": 7,
            "draft_tensor_parallel_size": 1,
        },
        min_acceptance_rate=min_acceptance_rate,
        max_num_seqs=max_num_seqs,
        model_name="Qwen/Qwen3-4B",
        async_scheduling=async_scheduling,
        extra_kwargs={"gpu_memory_utilization": 0.6},
    )


@pytest.mark.nightly
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "async_scheduling", [pytest.param(False, id="sync"), pytest.param(True, id="async")]
)
@pytest.mark.parametrize(
    "max_num_seqs", [pytest.param(1, id="bs1"), pytest.param(4, id="bs4")]
)
def test_qwen35_mtp_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    max_num_seqs: int,
    async_scheduling: bool,
):
    """Qwen3.5 MTP proposes and gets drafts accepted at a useful rate.

    The floor is a collapse guard: it catches a drafter that silently stops
    proposing, or one whose accepted tokens fall because the GDN state handed
    to the draft is wrong. The prompt is a trivially predictable sequence and
    K=1, so a healthy v7x/TP2 run accepts every draft — all four
    configurations measure 80/80 = 100%.
    """
    _test_performance_helper(
        monkeypatch,
        sampling_config,
        _qwen35_mtp_speculative_config(),
        min_acceptance_rate=0.9,
        max_num_seqs=max_num_seqs,
        model_name=QWEN35_MTP_MODEL,
        async_scheduling=async_scheduling,
        extra_kwargs=QWEN35_KWARGS,
    )


def test_sd_supports_non_greedy(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str = "Qwen/Qwen3-0.6B",
):
    # Non-greedy (temperature > 0) sampling is now supported under
    # speculative decoding on TPU; generation should succeed. Rejection
    # sampling is stochastic, so we assert non-empty output (a smoke check)
    # rather than exact-match against a reference. ngram is sync-only here
    # (vLLM rejects ngram + async_scheduling at config time); the eagle3 +
    # async + non-greedy path is covered by test_eagle3_performance.
    with monkeypatch.context():
        spec_llm = LLM(
            model=model_name,
            speculative_config={
                "method": "ngram",
                "prompt_lookup_max": 5,
                "prompt_lookup_min": 3,
                "num_speculative_tokens": 3,
            },
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=False,
        )
        try:
            prompts = get_ngram_test_prompts()
            non_greedy = SamplingParams(temperature=0.7)
            outputs = spec_llm.generate(prompts, non_greedy)
            assert len(outputs) == len(prompts)
            for output in outputs:
                assert output.outputs[0].text, (
                    "non-greedy spec decode produced empty output"
                )
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()


def _force_multi_chunk_cap(self, cap: int = 2):
    runner = self.model_runner
    runner.num_reqs_max_model_len = cap
    if runner.num_reqs_most_model_len is not None:
        runner.num_reqs_most_model_len = cap


@pytest.mark.timeout(1800)
def test_sd_correctness_greedy_multi_chunk(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
    model_name: str,
):
    with monkeypatch.context() as mp:
        # collective_rpc below sends a Python function to TPU workers,
        # which requires pickle fallback in vLLM's IPC encoder.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        test_prompts = get_ngram_test_prompts()
        kwargs = dict(
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=False,
        )

        ref_llm = LLM(model=model_name, **kwargs)
        try:
            ref_outputs = ref_llm.generate(test_prompts, sampling_config)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        spec_llm = LLM(
            model=model_name,
            speculative_config={
                "method": "ngram",
                "prompt_lookup_max": 5,
                "prompt_lookup_min": 3,
                "num_speculative_tokens": 3,
            },
            **kwargs,
        )
        try:
            # Force the runner's while-loop in execute_model to iterate at
            # least twice for any batch larger than 2.
            spec_llm.llm_engine.collective_rpc(_force_multi_chunk_cap, args=(2,))

            spec_outputs = spec_llm.generate(test_prompts, sampling_config)

            misses = 0
            for ref, spec in zip(ref_outputs, spec_outputs):
                if ref.outputs[0].text != spec.outputs[0].text:
                    misses += 1
                    print(f"ref:  {ref.outputs[0].text}")
                    print(f"spec: {spec.outputs[0].text}")
            assert misses == 0
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


# ---------------------------------------------------------------------------
# Structured outputs + speculative decoding
#
# The scheduler emits 1 + s_r bitmask rows per structured request on verify
# steps (one per draft position + the bonus row); the runner scatters them
# onto the gathered target/bonus logits before rejection sampling. These
# tests drive that path end to end. Structured decoding WITHOUT speculation
# is covered separately in test_structured_output.py.
# ---------------------------------------------------------------------------

STRUCTURED_SPEC_JSON = '{"name": "Alice", "age": 30}'


def get_structured_spec_prompts() -> list[str]:
    # The expected JSON is embedded verbatim so ngram prompt-lookup proposes
    # drafts inside the constrained generation, driving real (masked) verify
    # traffic instead of degenerating to draft-free steps.
    return [
        f"Repeat exactly this JSON and nothing else: {STRUCTURED_SPEC_JSON}\nJSON: "
        for _ in range(8)
    ]


def _structured_spec_ngram_config() -> dict:
    return {
        "method": "ngram",
        "prompt_lookup_max": 5,
        "prompt_lookup_min": 3,
        "num_speculative_tokens": 3,
    }


def _assert_valid_structured_json(text: str) -> None:
    parsed = json.loads(text)
    assert isinstance(parsed, dict), text
    assert isinstance(parsed.get("name"), str), text
    assert isinstance(parsed.get("age"), int), text


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "multi_chunk",
    [pytest.param(False, id="single_chunk"), pytest.param(True, id="multi_chunk")],
)
def test_structured_output_spec_decode_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    multi_chunk: bool,
):
    """Structured outputs under greedy speculative decoding.

    Asserts three things on a mixed batch (structured + unconstrained
    requests interleaved):
      (a) every structured output satisfies its JSON schema (the grammar
          bitmask actually reached the spec-verify logits);
      (b) greedy output is identical to a no-spec run with the same
          structured params (masking + rejection must not diverge);
      (c) drafts were proposed and accepted (the masked verify path really
          ran, rather than every step degenerating to draft-free sampling).
    The multi_chunk variant shrinks the per-chunk request cap so the
    chunk-local row mapping of both bitmask is exercised.
    """
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    }
    structured = SamplingParams(
        temperature=0,
        max_tokens=64,
        structured_outputs=StructuredOutputsParams(json=schema),
    )
    unconstrained = SamplingParams(temperature=0, max_tokens=64)

    with monkeypatch.context() as mp:
        if multi_chunk:
            # collective_rpc below ships a Python function to the TPU
            # workers, which needs pickle fallback in vLLM's IPC encoder.
            mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        test_prompts = get_structured_spec_prompts()
        params = [
            structured if i % 2 == 0 else unconstrained
            for i in range(len(test_prompts))
        ]
        kwargs = dict(
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=False,
            disable_log_stats=False,
        )

        # 1. Reference run: structured outputs, no speculation.
        ref_llm = LLM(model=model_name, **kwargs)
        try:
            ref_outputs = ref_llm.generate(test_prompts, params)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        # 2. Speculative run with the same structured params.
        spec_llm = LLM(
            model=model_name,
            speculative_config=_structured_spec_ngram_config(),
            **kwargs,
        )
        try:
            if multi_chunk:
                # Cap=2 with max_num_seqs=4: any batch with >2 reqs splits, so
                # the bitmask scatter runs its chunk-local path.
                spec_llm.llm_engine.collective_rpc(_force_multi_chunk_cap, args=(2,))
            spec_outputs = spec_llm.generate(test_prompts, params)

            # (a) Constraint holds on every structured request.
            for i, spec in enumerate(spec_outputs):
                if i % 2 == 0:
                    _assert_valid_structured_json(spec.outputs[0].text)

            # (b) Speculation must not change greedy output. Compared per-group
            # majority, not row-for-row: the unconstrained rows run the full 64
            # free tokens, and at this batch size either run can flip one row on
            # a near-tie (see _assert_no_spec_divergence) -- both directions have
            # been observed here. Structured and unconstrained rows share a
            # prompt but not sampling params, so the group key carries the params
            # too; they must not vote in one majority. Every structured row is
            # still checked individually by (a) above.
            ref_texts = [o.outputs[0].text for o in ref_outputs]
            spec_texts = [o.outputs[0].text for o in spec_outputs]
            group_keys = [
                (prompt, "structured" if i % 2 == 0 else "free")
                for i, prompt in enumerate(test_prompts)
            ]
            _assert_no_spec_divergence(
                test_prompts, ref_texts, spec_texts, group_keys=group_keys
            )

            # (c) The masked verify path actually saw draft traffic.
            num_draft_tokens = num_accepted_tokens = 0
            for metric in spec_llm.get_metrics():
                if metric.name == SPEC_DRAFT_METRIC:
                    assert isinstance(metric, Counter)
                    num_draft_tokens += metric.value
                elif metric.name == SPEC_ACCEPTED_METRIC:
                    assert isinstance(metric, Counter)
                    num_accepted_tokens += metric.value
            print(
                f"structured+spec: accepted={num_accepted_tokens} "
                f"drafted={num_draft_tokens}"
            )
            assert num_draft_tokens > 0, (
                "no draft tokens proposed under structured outputs"
            )
            assert num_accepted_tokens > 0, (
                "no draft tokens accepted under structured outputs"
            )
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


def _count_skipped_grammar_rows(worker) -> None:
    """Count _skip_grammar_rows calls and dropped GRAMMAR rows in generate."""
    manager = worker.model_runner.spec_decode_manager
    orig = manager._skip_grammar_rows
    manager.num_skip_grammar_calls = 0
    manager.num_skipped_grammar_rows = 0

    def counted(
        num_draft_tokens,
        flat_flags,
        logits_indices,
        bonus_logits_indices,
        target_logits_indices,
    ):
        kept, bonus, target = orig(
            num_draft_tokens,
            flat_flags,
            logits_indices,
            bonus_logits_indices,
            target_logits_indices,
        )
        manager.num_skip_grammar_calls += 1
        manager.num_skipped_grammar_rows += int(logits_indices.shape[0] - kept.shape[0])
        return kept, bonus, target

    manager._skip_grammar_rows = counted


def _skip_grammar_stats(worker) -> tuple[int, int]:
    manager = worker.model_runner.spec_decode_manager
    return manager.num_skip_grammar_calls, manager.num_skipped_grammar_rows


@pytest.mark.timeout(1800)
def test_structured_output_gaad_skip_rows_greedy(
    monkeypatch: pytest.MonkeyPatch, model_name: str
):
    """Compare GaaD structured outputs with GRAMMAR LM-head skip against GaaD off.

    Schedules 8 requests with num_speculative_tokens=3 under an EBNF with
    forced spans so skipping GRAMMAR rows shrinks the padded LM-head batch and
    exercises the smaller-row verify path on TPU.
    """
    ebnf = r'root ::= "RESULT=" ("10" | "20") ";DONE"'
    prompts = ["Repeat exactly: RESULT=10;DONE\nAnswer: " for _ in range(8)]
    params = SamplingParams(
        temperature=0,
        max_tokens=24,
        structured_outputs=StructuredOutputsParams(grammar=ebnf),
    )
    common_kwargs = dict(
        model=model_name,
        speculative_config=_structured_spec_ngram_config(),
        max_model_len=256,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=8,
        tensor_parallel_size=_get_tensor_parallel_size(),
        async_scheduling=False,
        disable_log_stats=False,
    )

    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        ref_llm = LLM(**common_kwargs)
        try:
            ref_outputs = ref_llm.generate(prompts, params)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        gaad_llm = LLM(**common_kwargs, additional_config={"gaad": {}})
        try:
            gaad_llm.llm_engine.collective_rpc(_count_skipped_grammar_rows)
            gaad_outputs = gaad_llm.generate(prompts, params)
            skip_stats = gaad_llm.llm_engine.collective_rpc(_skip_grammar_stats)
            accepted = sum(
                m.value
                for m in gaad_llm.get_metrics()
                if m.name == SPEC_ACCEPTED_METRIC and isinstance(m, Counter)
            )
            assert accepted > 0, "no draft tokens accepted under GaaD"
            assert skip_stats and all(
                calls > 0 and skipped > 0 for calls, skipped in skip_stats
            ), f"expected GRAMMAR row skip to fire on every worker, got {skip_stats}"
        finally:
            gaad_llm.llm_engine.engine_core.shutdown()
            del gaad_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

    for out in gaad_outputs:
        assert re.fullmatch(r"RESULT=(10|20);DONE", out.outputs[0].text), out.outputs[
            0
        ].text
    ref_tokens = [str(list(o.outputs[0].token_ids)) for o in ref_outputs]
    gaad_tokens = [str(list(o.outputs[0].token_ids)) for o in gaad_outputs]
    _assert_no_spec_divergence(prompts, ref_tokens, gaad_tokens)


@pytest.mark.timeout(1800)
def test_structured_output_spec_decode_non_greedy(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
):
    """Non-greedy spec decode with a choice constraint.

    Rejection sampling is stochastic, so no reference comparison; the mask
    guarantee is absolute though: every output must be one of the choices
    (bonus sampling, draft verification, and recovery sampling all happen
    on masked distributions).
    """
    choices = ["Positive", "Negative"]
    params = SamplingParams(
        temperature=0.7,
        max_tokens=8,
        structured_outputs=StructuredOutputsParams(choice=choices),
    )
    # The choice words appear in the prompt so ngram lookup has material
    # to draft from.
    prompts = [
        "Positive Positive Positive. The sentiment of 'great movie' is: "
        for _ in range(8)
    ]

    with monkeypatch.context():
        spec_llm = LLM(
            model=model_name,
            speculative_config=_structured_spec_ngram_config(),
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=False,
        )
        try:
            outputs = spec_llm.generate(prompts, params)
            assert len(outputs) == len(prompts)
            for output in outputs:
                assert output.outputs[0].text in choices, (
                    f"constraint violated: {output.outputs[0].text!r}"
                )
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


@pytest.mark.timeout(2400)
@pytest.mark.parametrize(
    "async_scheduling", [pytest.param(False, id="sync"), pytest.param(True, id="async")]
)
def test_structured_output_eagle3_greedy(
    monkeypatch: pytest.MonkeyPatch, async_scheduling: bool
):
    """Structured outputs under greedy eagle3 speculative decoding.

    Same three assertions as the ngram combo test -- (a) every structured
    output satisfies its schema, (b) greedy output matches a no-spec
    reference, (c) drafts were proposed and accepted -- but with a
    model-based drafter. The async archive additionally exercises the
    deferred grammar-bitmask path: the worker stages a host copy of each
    step's device drafts for take_draft_token_ids(), which the engine
    substitutes for the async scheduler's -1 placeholders.
    """
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    }
    structured = SamplingParams(
        temperature=0,
        max_tokens=64,
        structured_outputs=StructuredOutputsParams(json=schema),
    )
    unconstrained = SamplingParams(temperature=0, max_tokens=64)

    with monkeypatch.context():
        test_prompts = get_structured_spec_prompts()
        params = [
            structured if i % 2 == 0 else unconstrained
            for i in range(len(test_prompts))
        ]
        kwargs = dict(
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=async_scheduling,
            disable_log_stats=False,
        )

        # 1. Reference run: structured outputs, no speculation.
        ref_llm = LLM(model=model_name, **kwargs)
        try:
            ref_outputs = ref_llm.generate(test_prompts, params)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        # 2. eagle3 speculative run with the same structured params.
        spec_llm = LLM(
            model=model_name,
            speculative_config={
                "method": "eagle3",
                "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
                "num_speculative_tokens": 3,
                "draft_tensor_parallel_size": 1,
            },
            **kwargs,
        )
        try:
            spec_outputs = spec_llm.generate(test_prompts, params)

            # (a) Constraint holds on every structured request.
            for i, spec in enumerate(spec_outputs):
                if i % 2 == 0:
                    _assert_valid_structured_json(spec.outputs[0].text)

            # (b) Speculation must not change greedy output. Compared per-group
            # majority, not row-for-row: the unconstrained rows run the full 64
            # free tokens, and at this batch size either run can flip one row on
            # a near-tie (see _assert_no_spec_divergence) -- both directions have
            # been observed here. Structured and unconstrained rows share a
            # prompt but not sampling params, so the group key carries the params
            # too; they must not vote in one majority. Every structured row is
            # still checked individually by (a) above.
            ref_texts = [o.outputs[0].text for o in ref_outputs]
            spec_texts = [o.outputs[0].text for o in spec_outputs]
            group_keys = [
                (prompt, "structured" if i % 2 == 0 else "free")
                for i, prompt in enumerate(test_prompts)
            ]
            _assert_no_spec_divergence(
                test_prompts, ref_texts, spec_texts, group_keys=group_keys
            )

            # (c) The masked verify path actually saw draft traffic.
            num_draft_tokens = num_accepted_tokens = 0
            for metric in spec_llm.get_metrics():
                if metric.name == SPEC_DRAFT_METRIC:
                    assert isinstance(metric, Counter)
                    num_draft_tokens += metric.value
                elif metric.name == SPEC_ACCEPTED_METRIC:
                    assert isinstance(metric, Counter)
                    num_accepted_tokens += metric.value
            print(
                f"structured+eagle3({'async' if async_scheduling else 'sync'}): "
                f"accepted={num_accepted_tokens} drafted={num_draft_tokens}"
            )
            assert num_draft_tokens > 0, (
                "no draft tokens proposed under structured outputs"
            )
            assert num_accepted_tokens > 0, (
                "no draft tokens accepted under structured outputs"
            )
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


@pytest.mark.timeout(2400)
def test_structured_output_eagle3_async_adversarial_choice(
    monkeypatch: pytest.MonkeyPatch,
):
    """Async + eagle3 + a choice constraint that fights greedy decoding.

    The repeat-JSON workload above can pass even with a degraded bitmask:
    greedy argmax already lands inside the grammar, so an all-allow mask row
    is a fuse that never blows. Here the prompt pulls greedy decoding toward
    free text while the constraint only allows two fixed multi-token strings.
    If the bitmask were built from the async scheduler's -1 placeholders
    (all-allow from the second draft position on), the model's own
    continuation would slip through a spec-verify step and either violate
    the choice or kill the request with a grammar error -- so every valid,
    completed output is direct evidence the deferred-bitmask path saw the
    real drafts.

    Odd rows run unconstrained on the file's standard eagle3 prompt, whose
    continuation the drafter predicts well. Those rows carry the
    "speculation actually ran" floor, which the constrained rows cannot --
    see the metric comment below.
    """
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    choices = ["strawberry banana kiwi", "pineapple mango papaya"]
    constrained = SamplingParams(
        temperature=0,
        max_tokens=16,
        structured_outputs=StructuredOutputsParams(choice=choices),
    )
    unconstrained = SamplingParams(temperature=0, max_tokens=16)
    # Nothing in the constrained prompt suggests the allowed strings: greedy
    # wants a color word, the grammar only permits fruit. The control rows
    # use the drafter-friendly sequence prompt the other eagle3 tests rest
    # their acceptance floors on -- the adversarial prompt is a poor control
    # (measured: 8 accepted tokens across 4 rows, a thin margin over the
    # floor), and nothing about the constrained rows depends on the control
    # rows sharing their prompt.
    prompts = [
        "My favorite color is " if i % 2 == 0 else get_eagle3_test_prompts()[0]
        for i in range(8)
    ]
    params = [constrained if i % 2 == 0 else unconstrained for i in range(len(prompts))]

    with monkeypatch.context():
        spec_llm = LLM(
            model=model_name,
            speculative_config={
                "method": "eagle3",
                "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
                "num_speculative_tokens": 3,
                "draft_tensor_parallel_size": 1,
            },
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            async_scheduling=True,
            disable_log_stats=False,
        )
        try:
            outputs = spec_llm.generate(prompts, params)
            assert len(outputs) == len(prompts)
            for i, output in enumerate(outputs):
                if i % 2:
                    continue  # unconstrained control row
                assert output.outputs[0].text in choices, (
                    f"constraint violated: {output.outputs[0].text!r}"
                )

            # Speculation must have actually run, or the checks above are
            # just plain decoding and say nothing about the masked verify
            # path. The floor is on ACCEPTED tokens and the unconstrained
            # rows are what supply it; a drafted-token floor cannot work
            # here.
            #
            # `vllm:spec_decode_num_draft_tokens` is reported net of the
            # drafts the grammar threw out: under async scheduling the
            # scheduler counts the K placeholder spec tokens it scheduled,
            # then make_spec_decoding_stats() subtracts
            # scheduler_output.num_invalid_spec_tokens -- the drafts
            # update_draft_token_ids_in_output() handed to
            # grammar.validate_tokens() and the grammar refused -- and
            # records nothing once the remainder reaches 0. validate_tokens
            # keeps only the accepted prefix, and this grammar is built to
            # refuse the model's own drafts from the first position on, so a
            # healthy deferred-bitmask path reports exactly 0 drafted on the
            # constrained rows. A path that regressed to the -1 placeholders
            # would never call validate_tokens and would report K per step
            # instead: a >0 drafted floor fails on the working path and
            # passes on the broken one.
            num_draft_tokens = num_accepted_tokens = 0
            for metric in spec_llm.get_metrics():
                if metric.name == SPEC_DRAFT_METRIC:
                    assert isinstance(metric, Counter)
                    num_draft_tokens += metric.value
                elif metric.name == SPEC_ACCEPTED_METRIC:
                    assert isinstance(metric, Counter)
                    num_accepted_tokens += metric.value
            print(
                "adversarial choice + eagle3(async): "
                f"accepted={num_accepted_tokens} "
                f"drafted(net of grammar-rejected)={num_draft_tokens}"
            )
            assert num_accepted_tokens > 0, (
                "no draft tokens accepted on the unconstrained control rows"
            )
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


@pytest.mark.timeout(1200)
def test_eagle3_correctness_greedy_multi_chunk(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """Force the runner to split each batch into >1 chunk and verify the
    chunked eagle3 draft path:
      (a) never changes greedy output vs a no-spec reference (chunking must
          not corrupt results), and
      (b) still gets draft tokens accepted (the chunked drafter actually
          works, rather than silently falling back to target tokens).

    Unlike the ngram multi-chunk test, eagle3 exercises the per-chunk draft
    propose()/forward path. The cap is shrunk via collective_rpc after
    capture_model precompiled at the original cap; as with the ngram
    multi-chunk test, the attention metadata reaches the kernel via the
    forward context rather than as a traced input, so no new torch.compile
    graph is expected at runtime."""
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    speculative_config = {
        "method": "eagle3",
        "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "num_speculative_tokens": 3,
        "draft_tensor_parallel_size": 1,
    }
    with monkeypatch.context() as mp:
        # collective_rpc ships a Python function to the TPU workers, which
        # needs pickle fallback in vLLM's IPC encoder.
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        test_prompts = get_eagle3_test_prompts()
        kwargs = dict(
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=_get_tensor_parallel_size(),
            enable_prefix_caching=False,
            async_scheduling=False,
            disable_log_stats=False,
        )

        # 1. Reference run (no speculation).
        ref_llm = LLM(model=model_name, **kwargs)
        try:
            ref_outputs = ref_llm.generate(test_prompts, sampling_config)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        # 2. Speculative run, forced multi-chunk.
        spec_llm = LLM(
            model=model_name, speculative_config=speculative_config, **kwargs
        )
        try:
            # cap=2 with max_num_seqs=4 -> any batch with >2 reqs chunks, so the
            # draft propose() runs its per-chunk loop for >=2 chunks.
            spec_llm.llm_engine.collective_rpc(_force_multi_chunk_cap, args=(2,))
            spec_outputs = spec_llm.generate(test_prompts, sampling_config)

            # (a) Chunked drafting must not change greedy output.
            misses = 0
            for ref, spec in zip(ref_outputs, spec_outputs):
                if ref.outputs[0].text != spec.outputs[0].text:
                    misses += 1
                    print(f"ref:  {ref.outputs[0].text}")
                    print(f"spec: {spec.outputs[0].text}")
            assert misses == 0

            # (b) The chunked draft actually proposed and got tokens accepted.
            num_draft_tokens = num_accepted_tokens = 0
            for metric in spec_llm.get_metrics():
                if metric.name == "vllm:spec_decode_num_draft_tokens":
                    assert isinstance(metric, Counter)
                    num_draft_tokens += metric.value
                elif metric.name == "vllm:spec_decode_num_accepted_tokens":
                    assert isinstance(metric, Counter)
                    num_accepted_tokens += metric.value
            print(
                f"multi-chunk eagle3: accepted={num_accepted_tokens} "
                f"drafted={num_draft_tokens}"
            )
            assert num_draft_tokens > 0, "no draft tokens produced under chunking"
            assert num_accepted_tokens > 0, "no draft tokens accepted under chunking"
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


@pytest.mark.skipif(
    _get_tensor_parallel_size() < 2,
    reason="sharded draft (draft_tp == target_tp) needs TP>1",
)
@pytest.mark.timeout(1200)
def test_eagle3_sharded_draft(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """Sharded eagle3 draft: draft_tensor_parallel_size == target tp.
    Verifies the sharded draft (a) doesn't change greedy output vs a no-spec reference
    (b) actually proposes + accepts drafts.
    """
    tp = _get_tensor_parallel_size()
    model_name = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    with monkeypatch.context():
        test_prompts = get_eagle3_test_prompts()
        kwargs = dict(
            max_model_len=256,
            max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
            max_num_seqs=4,
            tensor_parallel_size=tp,
            enable_prefix_caching=False,
            # Spec decode + async scheduling isn't supported on TPU yet; the
            # other eagle3 tests set this too. This test exercises the sharded
            # DRAFT, orthogonal to the scheduling mode.
            async_scheduling=False,
            disable_log_stats=False,
        )

        # 1. Reference run (no speculation).
        ref_llm = LLM(model=model_name, **kwargs)
        try:
            ref_outputs = ref_llm.generate(test_prompts, sampling_config)
        finally:
            ref_llm.llm_engine.engine_core.shutdown()
            del ref_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()

        # 2. Sharded eagle3 draft (draft_tp == target tp).
        spec_llm = LLM(
            model=model_name,
            speculative_config={
                "method": "eagle3",
                "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
                "num_speculative_tokens": 3,
                "draft_tensor_parallel_size": tp,  # == target tp -> SHARDED
            },
            **kwargs,
        )
        try:
            spec_outputs = spec_llm.generate(test_prompts, sampling_config)

            # (a) Sharded drafting must not change greedy output.
            misses = 0
            for ref, spec in zip(ref_outputs, spec_outputs):
                if ref.outputs[0].text != spec.outputs[0].text:
                    misses += 1
                    print(f"ref:  {ref.outputs[0].text}")
                    print(f"spec: {spec.outputs[0].text}")
            assert misses == 0

            # (b) The sharded draft actually proposed + got tokens accepted.
            num_draft_tokens = num_accepted_tokens = 0
            for metric in spec_llm.get_metrics():
                if metric.name == "vllm:spec_decode_num_draft_tokens":
                    assert isinstance(metric, Counter)
                    num_draft_tokens += metric.value
                elif metric.name == "vllm:spec_decode_num_accepted_tokens":
                    assert isinstance(metric, Counter)
                    num_accepted_tokens += metric.value
            print(
                f"sharded eagle3 (tp={tp}, draft_tp={tp}): "
                f"accepted={num_accepted_tokens} drafted={num_draft_tokens}"
            )
            assert num_draft_tokens > 0, "no draft tokens produced (sharded draft)"
            assert num_accepted_tokens > 0, "no draft tokens accepted (sharded draft)"
        finally:
            spec_llm.llm_engine.engine_core.shutdown()
            del spec_llm
            cleanup_dist_env_and_memory()
            wait_for_tpu_release()


# ---------------------------------------------------------------------------
# Served backend (data parallelism)
#
# `_engine` routes here when data_parallel_size > 1, because vLLM rejects
# LLM(data_parallel_size>1) for single-process use unless
# `current_platform.is_tpu()`, and this plugin registers TpuPlatform with
# `_enum = PlatformEnum.OOT`, so the exemption never applies. Serving is also
# how DP actually ships here (see scripts/vllm/benchmarking/configs/*.sh).
# ---------------------------------------------------------------------------

DP_SIZE = 4

# Cold TPU compilation of a DP engine pair takes minutes, and an idle DP
# engine whose peer is still compiling can trip an RPC timeout, so give
# startup room and always drive every engine with concurrent load.
DP_SERVER_STARTUP_TIMEOUT_S = 1800
DP_REQUEST_TIMEOUT_S = 1500
DP_EXECUTE_MODEL_TIMEOUT_S = 1800
DP_CONCURRENCY = 8

# CI mounts this directory into the container and uploads it as a build
# artifact, so a failed server's full log survives the job.
DP_SERVE_LOG_DIR = "/perf_eval_results"
_SERVE_ERROR_LINE = re.compile(r"\b(ERROR|CRITICAL)\b|Traceback|Timed out")

# vLLM logs this when a worker's constructor raises. The engine cannot come up
# after that, but the server does not exit either, so without a check the
# health poll waits out the whole startup deadline.
_WORKER_START_FAILED = "WorkerProc failed to start"

# A worker group whose TPU slice never forms: libtpu times out at its
# PRE_START_SESSION_BARRIER and init_process_group then fails with this. It
# hits a fresh server now and then on CI whatever the change under test (build
# 3390, a typing-only commit whose next run passed), and a new launch on fresh
# ports comes up, so it gets one more attempt. Any other startup failure is
# reported as is.
_TPU_INIT_RACE = "PjRtClient is not initialized"
DP_SERVER_START_ATTEMPTS = 2

# Prometheus renders the same counters the in-process reader exposes, with a
# `_total` suffix.
_DRAFT_METRIC = SPEC_DRAFT_METRIC + "_total"
_ACCEPTED_METRIC = SPEC_ACCEPTED_METRIC + "_total"

# Engine kwargs `_serve` knows how to express as `vllm serve` flags. Anything
# else must be added here, or a served run would quietly differ from the
# in-process run built from the same kwargs.
_SERVE_TRANSLATED_KEYS = {
    "max_model_len",
    "max_num_batched_tokens",
    "max_num_seqs",
    "tensor_parallel_size",
    "data_parallel_size",
    "async_scheduling",
    "enable_prefix_caching",
    "language_model_only",
    "limit_mm_per_prompt",
    "disable_log_stats",
    "enable_expert_parallel",
    "kv_cache_dtype",
    "quantization",
    "gpu_memory_utilization",
    "trust_remote_code",
}


def _serve_args(kwargs: dict) -> list[str]:
    """Translate engine kwargs into `vllm serve` flags.

    Deriving the flags from the same kwargs dict the in-process backend
    receives is what keeps a served run honest: the two transports cannot
    drift apart without this raising.
    """
    unhandled = {k for k, v in kwargs.items() if v is not None} - _SERVE_TRANSLATED_KEYS
    assert not unhandled, (
        f"engine kwargs gained {sorted(unhandled)}; add the matching `vllm "
        "serve` flag here so served runs keep matching in-process runs"
    )

    args: list[str] = []
    for key in (
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "tensor_parallel_size",
        "data_parallel_size",
        "kv_cache_dtype",
        "quantization",
        "gpu_memory_utilization",
    ):
        if kwargs.get(key) is not None:
            args += [f"--{key.replace('_', '-')}", str(kwargs[key])]

    # Tri-state flags: absent means "leave the server default alone".
    for key in ("async_scheduling", "enable_prefix_caching"):
        value = kwargs.get(key)
        if value is not None:
            flag = key.replace("_", "-")
            args.append(f"--{flag}" if value else f"--no-{flag}")

    if kwargs.get("language_model_only"):
        args.append("--language-model-only")
    if kwargs.get("enable_expert_parallel"):
        args.append("--enable-expert-parallel")
    if kwargs.get("trust_remote_code"):
        args.append("--trust-remote-code")
    if kwargs.get("limit_mm_per_prompt") is not None:
        args += ["--limit-mm-per-prompt", json.dumps(kwargs["limit_mm_per_prompt"])]
    # Stats are on by default, which is what /metrics needs; only the
    # disabling direction has a flag.
    if kwargs.get("disable_log_stats"):
        args.append("--disable-log-stats")
    return args


def _get_local_tpu_chip_count() -> int:
    try:
        from tpu_info import device as tpu_device

        _, num_chips = tpu_device.get_local_chips()
        return num_chips
    except Exception as e:  # noqa: BLE001 - detection failure is a skip
        pytest.skip(f"Unable to detect local TPU chip count: {e}")


def _require_chips_for_dp(
    dp_size: int = DP_SIZE,
    tp_size: int | None = None,
) -> None:
    tp = tp_size if tp_size is not None else _get_tensor_parallel_size()
    needed = dp_size * tp
    available = _get_local_tpu_chip_count()
    if available < needed:
        pytest.skip(
            f"DP spec decode needs {needed} chips (dp={dp_size} x "
            f"tp={tp}), found {available}"
        )


def _pick_free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class _ServedEngine:
    """Engine behind an out-of-process `vllm serve`."""

    def __init__(self, base: str, model_name: str, log_path: str):
        self._base = base
        self._model = model_name
        self.log_path = log_path

    def generate(
        self, prompts: list[str], sampling_config: SamplingParams
    ) -> list[str]:
        """Send the prompts concurrently and return their texts.

        Concurrency is required, not incidental: vLLM's DP load balancer only
        spreads work over every engine when several requests are in flight,
        and an engine left idle while its peer compiles can time out its own
        RPC.
        """

        def one(prompt: str) -> str:
            payload = json.dumps(
                {
                    "model": self._model,
                    "prompt": prompt,
                    "max_tokens": sampling_config.max_tokens,
                    "temperature": sampling_config.temperature,
                    "ignore_eos": sampling_config.ignore_eos,
                }
            ).encode()
            request = urllib.request.Request(
                f"{self._base}/v1/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(
                request, timeout=DP_REQUEST_TIMEOUT_S
            ) as response:
                body = json.loads(response.read().decode())
            return body["choices"][0]["text"]

        with ThreadPoolExecutor(max_workers=DP_CONCURRENCY) as pool:
            return list(pool.map(one, prompts))

    def generate_each(
        self, prompts: list[str], params: list[SamplingParams]
    ) -> list[str]:
        """As `generate`, with each prompt's own temperature and top-k."""

        def one(prompt: str, sampling: SamplingParams) -> str:
            body = {
                "model": self._model,
                "prompt": prompt,
                "max_tokens": sampling.max_tokens,
                "temperature": sampling.temperature,
                "ignore_eos": sampling.ignore_eos,
            }
            if sampling.top_k > 0:
                body["top_k"] = sampling.top_k
            request = urllib.request.Request(
                f"{self._base}/v1/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(
                request, timeout=DP_REQUEST_TIMEOUT_S
            ) as response:
                return json.loads(response.read().decode())["choices"][0]["text"]

        with ThreadPoolExecutor(max_workers=DP_CONCURRENCY) as pool:
            return list(pool.map(one, prompts, params))

    def prompt_top1_logprobs(self, prompt: str) -> list[tuple[int, float]]:
        """(top-1 token id, its logprob) at each prompt position after the first."""
        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0,
                "prompt_logprobs": 1,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self._base}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=DP_REQUEST_TIMEOUT_S) as response:
            body = json.loads(response.read().decode())
        rows = []
        # The first position has no context and comes back as None.
        for entry in body["choices"][0]["prompt_logprobs"][1:]:
            token_id, top1 = next(
                (token_id, value)
                for token_id, value in entry.items()
                if value["rank"] == 1
            )
            rows.append((int(token_id), float(top1["logprob"])))
        return rows

    def spec_counters(self) -> tuple[float, float, dict[str, float]]:
        """Sum the counters, keeping the per-engine draft breakdown.

        Each DP engine exports its own series (`engine="0"`, `engine="1"`,
        ...). Matching on `name{` stops the accepted-token counter from also
        swallowing `..._per_pos_total`, which shares its prefix.
        """
        with urllib.request.urlopen(f"{self._base}/metrics", timeout=60) as response:
            body = response.read().decode()

        totals = {_DRAFT_METRIC: 0.0, _ACCEPTED_METRIC: 0.0}
        per_engine: dict[str, float] = {}
        for line in body.splitlines():
            if line.startswith("#"):
                continue
            for name in totals:
                if not (line.startswith(name + "{") or line.startswith(name + " ")):
                    continue
                try:
                    value = float(line.rsplit(" ", 1)[1])
                except (IndexError, ValueError):
                    continue
                totals[name] += value
                if name == _DRAFT_METRIC and 'engine="' in line:
                    engine = line.split('engine="', 1)[1].split('"', 1)[0]
                    per_engine[engine] = per_engine.get(engine, 0.0) + value
        return totals[_DRAFT_METRIC], totals[_ACCEPTED_METRIC], per_engine


class _ServeStartupError(RuntimeError):
    """`vllm serve` never became healthy; `retryable` marks the TPU init race."""

    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


def _read_log(path: str) -> str:
    with open(path, errors="replace") as fh:
        return fh.read()


def _startup_error(log_path: str, message: str) -> _ServeStartupError:
    text = _read_log(log_path)
    lines = text.splitlines()
    kept = log_path
    if os.path.isdir(DP_SERVE_LOG_DIR):
        kept = shutil.copy(log_path, DP_SERVE_LOG_DIR)
    # Every DP worker logs each warmup step, so the end of the log is warmup
    # chatter and the line saying why startup failed scrolls out of any short
    # tail. Report the error lines from the whole log too.
    errors = [line for line in lines if _SERVE_ERROR_LINE.search(line)]
    return _ServeStartupError(
        f"{message}\n--- full log: {kept} ---\n"
        "--- error lines ---\n" + "\n".join(errors[-40:]) + "\n"
        "--- tail ---\n" + "\n".join(lines[-40:]),
        retryable=_TPU_INIT_RACE in text,
    )


def _stop_server(server: subprocess.Popen) -> None:
    """Stop the server and every engine and worker process it started."""
    server.terminate()
    try:
        server.wait(timeout=180)
    except subprocess.TimeoutExpired:
        # The server leads its own process group, which holds every engine and
        # worker it spawned. Killing only the server would orphan them, and a
        # worker stuck in TPU init would keep its chip from the next launch.
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=60)
    wait_for_tpu_release()


def _start_server(
    model_name: str, speculative_config: dict | None, kwargs: dict
) -> tuple[subprocess.Popen, str, str]:
    """Launch `vllm serve` and wait for /health.

    Returns the server, its URL and the path of its log.

    A server that fails to come up is stopped before the error is raised.
    """
    port = _pick_free_port()
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model_name,
        "--port",
        str(port),
        *_serve_args(kwargs),
    ]
    if speculative_config is not None:
        cmd += ["--speculative-config", json.dumps(speculative_config)]

    base = f"http://localhost:{port}"

    # The first request against a fresh engine pair compiles the runtime
    # shapes inside sample_tokens, and on TPU that outruns vLLM's 300s default
    # worker-RPC deadline -- the engine is torn down mid-compile and every
    # request 500s. Raise the deadline past the compile.
    #
    # vLLM also gives its engine processes only 600s by default to report
    # ready, a third of the startup this test allows. A DP engine pair
    # compiles every graph at startup, which is CPU-bound: the DFlash pair
    # takes about 630s on a host with a slower CPU. Wait as long as the
    # health poll does.
    env = dict(
        os.environ,
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=str(DP_EXECUTE_MODEL_TIMEOUT_S),
        VLLM_ENGINE_READY_TIMEOUT_S=str(DP_SERVER_STARTUP_TIMEOUT_S),
    )

    # Log to a file rather than a pipe. vLLM startup writes far more than a
    # pipe buffer holds, and nothing here drains it, so PIPE would block the
    # server mid-startup and the health poll would never succeed.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".log", prefix="vllm_serve_dp_", delete=False
    ) as log:
        server = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            start_new_session=True,
        )
    try:
        deadline = time.time() + DP_SERVER_STARTUP_TIMEOUT_S
        while True:
            if server.poll() is not None:
                raise _startup_error(
                    log.name,
                    f"vllm serve exited with {server.returncode} during startup",
                )
            try:
                urllib.request.urlopen(f"{base}/health", timeout=10).close()
                break
            except (urllib.error.URLError, OSError):
                pass
            if _WORKER_START_FAILED in _read_log(log.name):
                raise _startup_error(log.name, "a vllm serve worker failed to start")
            if time.time() > deadline:
                raise _startup_error(
                    log.name,
                    "vllm serve did not become healthy within "
                    f"{DP_SERVER_STARTUP_TIMEOUT_S}s",
                )
            time.sleep(10)
    except BaseException:
        _stop_server(server)
        raise
    print(f"vllm serve ready at {base}; log: {log.name}")
    return server, base, log.name


@contextlib.contextmanager
def _serve(model_name: str, speculative_config: dict | None, kwargs: dict):
    """Run `vllm serve` with these engine kwargs; yield a _ServedEngine."""
    attempt = 1
    while True:
        try:
            server, base, log_path = _start_server(
                model_name, speculative_config, kwargs
            )
            break
        except _ServeStartupError as e:
            if not e.retryable or attempt == DP_SERVER_START_ATTEMPTS:
                raise
            print(f"vllm serve attempt {attempt} hit the TPU init race:\n{e}")
            attempt += 1
    try:
        yield _ServedEngine(base, model_name, log_path)
    finally:
        _stop_server(server)


def _qwen35_dp_kwargs() -> dict:
    return {
        **QWEN35_KWARGS,
        "data_parallel_size": DP_SIZE,
        # Required, not incidental -- see QWEN35_MTP_DP_MODEL: without it the
        # DP engines deadlock once they drain unevenly.
        "enable_expert_parallel": True,
    }


@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_qwen35_mtp_dp_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """MTP under data parallelism must not change greedy output.

    Same helper, same prompts, same comparison as the single-engine
    correctness tests -- only data_parallel_size differs, which routes both
    the reference and the speculative run through the served backend.
    """
    _require_chips_for_dp()

    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        QWEN35_MTP_DP_MODEL,
        _qwen35_mtp_speculative_config(),
        async_scheduling=False,
        extra_kwargs=_qwen35_dp_kwargs(),
    )


# TPU_DP_VOCAB_PARALLEL splits the embedding under speculative decoding only
# with a draft sharded over TP > 1.
DP_VOCAB_TP_SIZE = 2
# Logged by the ranks once the embedding is split over every DP x TP rank and
# the lm_head kept on the TP group.
DP_VOCAB_EMBEDDING_LOG = "TPU_DP_VOCAB_PARALLEL: the embedding is sharded over all"
DP_VOCAB_LM_HEAD_ON_TP_LOG = "TPU_DP_VOCAB_PARALLEL shards only the embedding"


@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_qwen35_mtp_dp_vocab_parallel_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """MTP with the embedding split over every DP x TP rank must not change
    greedy output against a reference without speculative decoding that keeps
    the stock TP-sharded embedding and lm_head.

    Every draft forward then runs the lookup's DP-wide collectives. With fewer
    prompts than engines, at least one engine stays idle and replays the
    draft's forwards (`Eagle3Proposer.run_dp_dummy_draft`), lookups included;
    a lookup out of step hangs every engine. Two speculative tokens, so the
    draft's loop steps, and the idle engines' replays of them, look up too.
    """
    _require_chips_for_dp(DP_SIZE, DP_VOCAB_TP_SIZE)
    monkeypatch.delenv("TPU_DP_VOCAB_PARALLEL", raising=False)
    speculative_config = _qwen35_mtp_speculative_config(num_speculative_tokens=2)
    prompts = get_test_prompts(speculative_config)[: DP_SIZE - 1]
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 4,
        "async_scheduling": False,
        **_qwen35_dp_kwargs(),
        "tensor_parallel_size": DP_VOCAB_TP_SIZE,
    }
    # The engines take the environment at start: the reference runs before
    # the flag is set.
    with _engine(QWEN35_MTP_DP_MODEL, None, kwargs) as ref_engine:
        ref_texts = ref_engine.generate(prompts, sampling_config)
        ref_log = _read_log(ref_engine.log_path)
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    with _engine(QWEN35_MTP_DP_MODEL, speculative_config, kwargs) as spec_engine:
        spec_texts = spec_engine.generate(prompts, sampling_config)
        log = _read_log(spec_engine.log_path)

    _assert_no_spec_divergence(prompts, ref_texts, spec_texts)
    assert DP_VOCAB_EMBEDDING_LOG not in ref_log
    assert DP_VOCAB_EMBEDDING_LOG in log
    assert DP_VOCAB_LM_HEAD_ON_TP_LOG in log


SP_MOE_NO_FUSED_EP_LOG = "TPU_MOE_SEQUENCE_PARALLEL=1 without USE_MOE_FUSED_EP_KERNEL=1"


@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_qwen35_mtp_dp_sequence_parallel_moe_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """MTP with TPU_MOE_SEQUENCE_PARALLEL=1 at DP=2, TP=4 matches greedy output."""
    _require_chips_for_dp(2, 4)
    speculative_config = _qwen35_mtp_speculative_config()
    test_prompts = get_test_prompts(speculative_config)
    kwargs = {
        "max_model_len": 256,
        "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": 4,
        "async_scheduling": False,
        **QWEN35_KWARGS,
        "data_parallel_size": 2,
        "tensor_parallel_size": 4,
        "enable_expert_parallel": True,
    }
    with monkeypatch.context() as mp:
        mp.setenv("TPU_MOE_SEQUENCE_PARALLEL", "1")
        mp.delenv("USE_MOE_FUSED_EP_KERNEL", raising=False)
        mp.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
        with _serve(QWEN35_MTP_DP_MODEL, None, kwargs) as ref_engine:
            ref_texts = ref_engine.generate(test_prompts, sampling_config)
            ref_log = _read_log(ref_engine.log_path)
        with _serve(QWEN35_MTP_DP_MODEL, speculative_config, kwargs) as spec_engine:
            spec_texts = spec_engine.generate(test_prompts, sampling_config)
            spec_log = _read_log(spec_engine.log_path)

    assert SP_MOE_NO_FUSED_EP_LOG in ref_log
    assert SP_MOE_NO_FUSED_EP_LOG in spec_log
    _assert_no_spec_divergence(test_prompts, ref_texts, spec_texts)


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.timeout(2400)
def test_qwen35_mtp_dp_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """Every DP engine drafts, and the drafts are accepted at a useful rate.

    The helper's per-engine check does the DP-specific work: a drafter that
    failed to load on one engine leaves the summed rate looking healthy.
    """
    _require_chips_for_dp()

    _test_performance_helper(
        monkeypatch,
        sampling_config,
        _qwen35_mtp_speculative_config(),
        min_acceptance_rate=0.9,
        model_name=QWEN35_MTP_DP_MODEL,
        async_scheduling=False,
        extra_kwargs=_qwen35_dp_kwargs(),
    )


@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_qwen35_dflash_dp_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """DFlash under data parallelism must not change greedy output."""
    _require_chips_for_dp(DFLASH_DP_SIZE, DFLASH_DP_TP_SIZE)
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        QWEN35_MTP_DP_MODEL,
        _qwen35_dflash_speculative_config(),
        async_scheduling=False,
        extra_kwargs=_qwen35_dflash_dp_kwargs(),
    )


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.timeout(2400)
def test_qwen35_dflash_dp_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """Every DP engine drafts with DFlash, and drafts are accepted."""
    _require_chips_for_dp(DFLASH_DP_SIZE, DFLASH_DP_TP_SIZE)
    monkeypatch.setenv("MODEL_IMPL_TYPE", "vllm")

    _test_performance_helper(
        monkeypatch,
        sampling_config,
        _qwen35_dflash_speculative_config(),
        min_acceptance_rate=DFLASH_DP_MIN_ACCEPTANCE_RATE,
        model_name=QWEN35_MTP_DP_MODEL,
        async_scheduling=False,
        extra_kwargs=_qwen35_dflash_dp_kwargs(),
    )


# Sequence-parallel MoE with the collection chunked, against the same engine
# unchunked. tp=8 with expert parallelism is the geometry the chunk pipeline
# runs over the EP group.
SP_MOE_TP_SIZE = 8
SP_MOE_CHUNK_SIZE = 256
SP_MOE_PIPELINE_LOG = "MoE multi-chunk pipeline branch active: group=EP"


def _sp_moe_prompt(num_items: int) -> str:
    items = " ".join(f"Item {i} has value {i * 7 % 101}." for i in range(num_items))
    return items + " The largest value above is"


def _sp_moe_prompt_logprobs(
    monkeypatch: pytest.MonkeyPatch, chunk_size: int, prompts: list[str]
) -> tuple[list[list[tuple[int, float]]], str]:
    """Top-1 prompt logprobs of each prompt, and the server log."""
    kwargs = {
        **QWEN35_KWARGS,
        "max_model_len": 2048,
        "max_num_batched_tokens": 1024,
        # One sequence per step, so a difference is the chunking and not the
        # batch a request happened to share.
        "max_num_seqs": 1,
        "tensor_parallel_size": SP_MOE_TP_SIZE,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "fp8",
    }
    with monkeypatch.context() as mp:
        # `vllm serve` reads these when it starts, so each chunk size gets its
        # own server.
        mp.setenv("TPU_MOE_SEQUENCE_PARALLEL", "1")
        mp.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1")
        mp.setenv("TPU_MOE_COLLECTION_CHUNK_SIZE", str(chunk_size))
        with _serve(QWEN35_MTP_DP_MODEL, _qwen35_mtp_speculative_config(), kwargs) as (
            served
        ):
            rows = [served.prompt_top1_logprobs(prompt) for prompt in prompts]
            return rows, _read_log(served.log_path)


@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_qwen35_mtp_sequence_parallel_moe_chunked_prompt_logprobs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Chunking the sequence-parallel MoE collection must not change the model.

    Prompt logprobs are teacher-forced, so every position lines up between the
    two servers. The short prompt pads to a 128-token step, which gathers 128
    rows and stays in one chunk at either setting: its logprobs must be
    identical. The long prompt pads to 1024 and runs in four chunks. Chunked
    and unchunked MoE round differently there, by as much as sequence-parallel
    and replicated MoE do: measured on 8 v7x chips, the top-1 logprob moved by
    0.36 at most, by more than 0.125 at 4 of 585 positions, and the top-1
    token changed at 1.
    """
    _require_chips_for_dp(1, SP_MOE_TP_SIZE)
    prompts = [_sp_moe_prompt(12), _sp_moe_prompt(60)]

    (ref_short, ref_long), ref_log = _sp_moe_prompt_logprobs(monkeypatch, 0, prompts)
    (short, long), log = _sp_moe_prompt_logprobs(
        monkeypatch, SP_MOE_CHUNK_SIZE, prompts
    )

    assert SP_MOE_PIPELINE_LOG not in ref_log
    assert SP_MOE_PIPELINE_LOG in log

    assert 0 < len(short) <= SP_MOE_CHUNK_SIZE
    assert short == ref_short

    # More than 512 tokens, so the step pads to the 1024 bucket.
    assert len(long) == len(ref_long) > 512
    same_top1 = [
        abs(lp - ref_lp)
        for (token, lp), (ref_token, ref_lp) in zip(long, ref_long)
        if token == ref_token
    ]
    assert len(same_top1) >= 0.98 * len(ref_long), (len(same_top1), len(ref_long))
    assert max(same_top1) <= 0.75, max(same_top1)
    within_one_step = sum(diff <= 0.125 for diff in same_top1)
    assert within_one_step >= 0.97 * len(same_top1), (within_one_step, len(same_top1))


# DeepSeek-V4-Flash ships its DSpark draft (three decoder layers, combiner,
# Markov head) inside the target checkpoint under mtp.*, so the speculative
# config carries no separate draft `model`; the TPU registers its own draft
# class for it (DSparkDeepseekV4ForCausalLM). fp8 at tp=8 with expert
# parallelism is the deployed geometry and the only one exercised so far.
DSV4_DSPARK_MODEL = "deepseek-ai/DeepSeek-V4-Flash-DSpark"
DSV4_DSPARK_TP_SIZE = 8
# The checkpoint's dspark_block_size; the proposer rejects any other K.
DSV4_DSPARK_NUM_SPECULATIVE_TOKENS = 5
# Measured 57.6% on 8 mixed prompts at 64 tokens; the floor is a collapse
# guard, not a quality target, like the Qwen3 DSpark floors above.
DSV4_DSPARK_MIN_ACCEPTANCE_RATE = 0.2


def _dsv4_dspark_kwargs() -> dict:
    return {
        "quantization": "deepseek_v4_fp8",
        "tensor_parallel_size": DSV4_DSPARK_TP_SIZE,
        "enable_expert_parallel": True,
        "trust_remote_code": True,
        "kv_cache_dtype": "fp8_e4m3",
        "gpu_memory_utilization": 0.4,
        # Kept off on both engines so the reference matches the spec run's
        # cache behaviour.
        "enable_prefix_caching": False,
    }


def _dsv4_dspark_speculative_config() -> dict:
    return {
        "method": "dspark",
        "num_speculative_tokens": DSV4_DSPARK_NUM_SPECULATIVE_TOKENS,
    }


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.timeout(3600)
def test_dsv4_dspark_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """DSpark on DeepSeek-V4 must not change greedy output.

    Same helper and comparison as the Qwen3 DSpark case; this one runs the
    TPU draft class, its context-KV insert, and the non-causal SWA kernel
    mode, none of which the Qwen3 checkpoint reaches.
    """
    _require_chips_for_dp(1, DSV4_DSPARK_TP_SIZE)
    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        DSV4_DSPARK_MODEL,
        _dsv4_dspark_speculative_config(),
        async_scheduling=False,
        extra_kwargs=_dsv4_dspark_kwargs(),
    )


@pytest.mark.nightly
@pytest.mark.multichip
@pytest.mark.timeout(2400)
def test_dsv4_dspark_performance_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """The DeepSeek-V4 draft proposes and gets drafts accepted."""
    _require_chips_for_dp(1, DSV4_DSPARK_TP_SIZE)
    _test_performance_helper(
        monkeypatch,
        sampling_config,
        _dsv4_dspark_speculative_config(),
        min_acceptance_rate=DSV4_DSPARK_MIN_ACCEPTANCE_RATE,
        model_name=DSV4_DSPARK_MODEL,
        async_scheduling=False,
        extra_kwargs=_dsv4_dspark_kwargs(),
    )


# Kimi-K3 with its separate DSpark draft, Inferact/Kimi-K3-DSpark. The draft
# is a K3DSparkModel checkpoint, so this is the only case that loads the TPU
# K3 draft class through vLLM's draft-model path. The 75%-pruned target fits
# one v7x host at tp=8 with expert parallelism. At ~443 GiB it does not fit
# an agent's disk, so it streams from GCS through runai, as the
# k3-pruned75 integration lane does; KIMI_K3_PRUNED75_MODEL points elsewhere
# off CI. The draft was trained on the full model, so acceptance on the
# pruned one is low; the test checks that the draft loads and leaves greedy
# output unchanged.
K3_DSPARK_MODEL = os.environ.get(
    "KIMI_K3_PRUNED75_MODEL", "gs://tpu-commons-ci/moonshootai/kimi/k3-pruned75"
)
K3_DSPARK_DRAFT = "Inferact/Kimi-K3-DSpark"
K3_DSPARK_TP_SIZE = 8
# K as configs/kimi-k3-tp32-ep-agentx.sh deploys it.
K3_DSPARK_NUM_SPECULATIVE_TOKENS = 7


def _k3_dspark_kwargs() -> dict:
    return {
        "tensor_parallel_size": K3_DSPARK_TP_SIZE,
        "enable_expert_parallel": True,
        "enable_ep_weight_filter": True,
        "trust_remote_code": True,
        "language_model_only": True,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        # Both the target and the draft load through runai; the limit caps
        # its host buffer, as in the integration lane.
        "load_format": "runai_streamer",
        "model_loader_extra_config": {"memory_limit": 16 * 1024**3},
        "kv_cache_dtype": "fp8",
        "block_size": 256,
        "gpu_memory_utilization": 0.85,
        "enable_prefix_caching": False,
    }


@pytest.mark.nightly
@pytest.mark.multichip
# 34 minutes on one v7x host, most of it two loads and two compiles of
# the pruned target, one per engine.
@pytest.mark.timeout(5400)
def test_k3_dspark_correctness_greedy(
    monkeypatch: pytest.MonkeyPatch,
    sampling_config: SamplingParams,
):
    """DSpark on Kimi-K3 must not change greedy output, and its separate
    draft checkpoint must load."""
    _require_chips_for_dp(1, K3_DSPARK_TP_SIZE)
    _test_correctness_helper(
        monkeypatch,
        sampling_config,
        K3_DSPARK_MODEL,
        {
            "method": "dspark",
            "model": K3_DSPARK_DRAFT,
            "num_speculative_tokens": K3_DSPARK_NUM_SPECULATIVE_TOKENS,
        },
        async_scheduling=False,
        extra_kwargs=_k3_dspark_kwargs(),
    )
