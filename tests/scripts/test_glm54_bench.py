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
"""Offline tests for the GLM Loop multihost serving workflow."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from scripts.glm54_bench import bench, million, steady


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_phase_order_and_counts(mode, tmp_path, monkeypatch):
    events = []
    calls = []
    prefill = mode == "prefill"

    async def wave(session, rows, dp, phase, trial, output_len, hit):
        events.append(phase)
        calls.append((len(rows), dp, phase, trial, output_len, hit))
        return dict(wall_s=2.0)

    async def rpc(session, method, **kwargs):
        events.append(method)

    async def drain(*args):
        events.append("idle")

    monkeypatch.setattr(bench, "wave", wave)
    monkeypatch.setattr(bench, "rpc", rpc)
    monkeypatch.setattr(bench, "wait_server_idle", drain)
    monkeypatch.setattr(bench, "counters", AsyncMock(return_value={}))
    monkeypatch.setattr(bench.asyncio, "sleep", AsyncMock())
    args = SimpleNamespace(
        dataset=Path("synthetic"),
        mode=mode,
        output=tmp_path / "client.json",
        phase="all",
        url="http://127.0.0.1:8000",
    )
    asyncio.run(bench.run(args))
    count = 2 if prefill else 1
    assert (
        events
        == ["prime", "benchmark"] * (3 * count)
        + ["prime", "idle", "arm_glm_profile", "profile", "idle", "check_glm_profile"]
        * count
    )
    assert len({c[3] for c in calls}) == count * 4
    for warm, hot in zip(calls[::2], calls[1::2], strict=True):
        assert warm[3] == hot[3]
        assert warm[4:] == (1 if prefill else 64, 0)
        assert hot[1] == (4 if prefill else 16)
        assert hot[4] == (1 if prefill else 512 if hot[2] == "profile" else 1024)
        assert hot[5] == (49152 if prefill else 88064)
    report = json.loads(args.output.read_text())
    assert report["complete"]
    assert report["medians"] == (
        {"prefill-c16": 12288, "prefill-c32": 24576}
        if prefill
        else {"decode-90k-c128": 4096}
    )
    assert "client_tok_s_chip" not in report["trials"][-1]["hot"]


def test_prefill_output_len_override(tmp_path, monkeypatch):
    seen_output_lens = []

    async def wave(session, rows, dp, phase, trial, output_len, hit):
        if phase != "prime":
            seen_output_lens.append(output_len)
        return dict(wall_s=1.0)

    monkeypatch.setattr(bench, "wave", wave)
    monkeypatch.setattr(bench, "counters", AsyncMock(return_value={}))
    args = SimpleNamespace(
        dataset=Path("synthetic"),
        mode="prefill",
        output=tmp_path / "override.json",
        phase="replay",
        output_len=16,
        url="http://127.0.0.1:8000",
    )
    asyncio.run(bench.run(args))
    assert seen_output_lens == [16, 16]


def test_wait_for_all_engines():
    metrics = "\n".join(
        f'vllm:num_requests_{name}{{model_name="glm54",engine="{rank}"}} 0.0'
        for rank in range(4)
        for name in ["waiting", "running"]
    )
    assert bench.idle(metrics, 4)
    assert not bench.idle(metrics.replace('engine="3"} 0', 'engine="3"} 1'), 4)
    with pytest.raises(ValueError):
        bench.idle(metrics, 16)


def test_token_stream_and_cache_guard():
    sent = []

    async def handle(req):
        payload = await req.json()
        assert req.headers["X-data-parallel-rank"] == "3"
        assert req.headers["X-Request-Id"].startswith("glm54-")
        sent.append(payload)
        result = dict(
            choices=[dict(token_ids=[9, 8], prompt_token_ids=payload["prompt"])],
            usage=dict(
                prompt_tokens=len(payload["prompt"]),
                completion_tokens=2,
                prompt_tokens_details=dict(
                    cached_tokens=0 if len(payload["prompt"]) == 89986 else 88064
                ),
            ),
        )
        return web.Response(text=f"data: {json.dumps(result)}\n\ndata: [DONE]\n\n")

    async def exercise():
        app = web.Application()
        app.router.add_post("/v1/completions", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            async with aiohttp.ClientSession(url, read_bufsize=1024 * 1024) as client:
                args = client, np.arange(90000), 19, 16
                for trial in ("round1", "round2", "round3"):
                    await bench.request(*args, "prime", trial, 2, 0)
                    await bench.request(*args, "benchmark", trial, 2, 88064)
                with pytest.raises(ValueError, match="expected"):
                    await bench.request(*args, "replay", "t", 2, 89984)
        finally:
            await runner.cleanup()

    asyncio.run(exercise())
    assert [r["cache_salt"] for r in sent[:-1]] == [
        f"round{i}-19" for i in range(1, 4) for _ in range(2)
    ]
    prime, hot = sent[:2]
    assert len(prime["prompt"]) == 89986
    assert prime["prompt"][:89984] == hot["prompt"][:89984]
    assert prime["prompt"][89984] != hot["prompt"][89984]
    assert prime["cache_salt"] == hot["cache_salt"]


def test_scheduler_to_common_window(tmp_path, monkeypatch):
    # Exercise the real observer with a fake upstream scheduler and 16 ranks.
    class Parent:
        def update_from_output(self, scheduler_output, model_runner_output):
            return model_runner_output

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.sched.async_scheduler",
        SimpleNamespace(AsyncScheduler=Parent),
    )
    import runpy

    classes = runpy.run_path(
        str(Path(steady.__file__).with_name("verify_scheduler.py"))
    )
    monkeypatch.setenv("RESULT_DIR", str(tmp_path))
    clock = Mock()
    monkeypatch.setattr(classes["time"], "time_ns", clock)
    trial = "b" * 32
    for rank in range(16):
        (tmp_path / f"host-{rank // 4}").mkdir(exist_ok=True)
        monkeypatch.setenv("HOST_RANK", str(rank // 4))
        scheduler = classes["RecordingScheduler"]()
        scheduler.parallel_config = SimpleNamespace(data_parallel_rank=rank)
        keys = [
            f"cmpl-glm54-benchmark-{trial}-{i}-0-abcdef" for i in range(rank, 128, 16)
        ]
        for step in range(1, 10):
            clock.return_value = step * 50_000_000
            sched = SimpleNamespace(
                num_scheduled_tokens=dict.fromkeys(keys, 6),
                scheduled_spec_decode_tokens=dict.fromkeys(keys, [-1] * 5),
            )
            if step == 4 and rank == 3:
                # 40 live rows fit a 48-row program but break the entire DP window.
                sched.scheduled_spec_decode_tokens = dict.fromkeys(keys, [-1] * 4)
                sched.num_scheduled_tokens = dict.fromkeys(keys, 5)
            outputs = [
                SimpleNamespace(
                    request_id=k,
                    new_token_ids=[4] * (1 if step == 5 else 3),
                    finish_reason="length" if step == 9 else None,
                )
                for k in keys
            ]
            scheduler.update_from_output(sched, {0: SimpleNamespace(outputs=outputs)})
    summary = steady.decode(tmp_path)[f"benchmark-{trial}"]
    assert summary["step_ms"] == 50.0
    assert summary["mean_tokens_per_verify"] == 3
    assert summary["draft_acceptance"] == 0.4
    assert summary["verified_requests"] == 128 * 3
    assert summary["drafted"] == 128 * 3 * 5
    assert summary["accepted"] == 128 * 3 * 2
    assert summary["emitted"] == 128 * 3 * 3
    assert summary["common_start_ns"] == 250_000_000
    assert summary["common_end_ns"] == 400_000_000
    assert {r["first_step"] for r in summary["per_dp"]} == {5}
    assert {r["last_step"] for r in summary["per_dp"]} == {8}
    assert summary["emitted_tok_s_chip"] == 480
    assert summary["fixed_3p3_tok_s_chip"] == 528
    assert {r["intervals"] for r in summary["per_dp"]} == {3}
    (tmp_path / "benchmark.json").write_text('{"trials": [], "complete": true}')
    with pytest.raises(ValueError, match="mismatched"):
        steady.decode(tmp_path)


def test_no_shared_steady_window():
    groups = {i: [[(1, 100, 3), (2, 110, 3)]] for i in range(16)}
    groups[15] = [[(1, 110, 3), (2, 120, 3)]]
    with pytest.raises(ValueError, match="No common"):
        steady.common_window(groups)


def test_million(tmp_path, monkeypatch):
    prompts = []

    def complete(port, rank, payload, timeout):
        n = payload["max_tokens"]
        prompts.append(payload["prompt"])
        return dict(
            choices=[dict(token_ids=[0] * n)],
            usage=dict(
                prompt_tokens=len(prompts[-1]),
                completion_tokens=n,
                prompt_tokens_details=dict(
                    cached_tokens=1034240 if len(prompts) == 2 else 0
                ),
            ),
        )

    monkeypatch.setattr(million, "_complete", complete)
    path = tmp_path / "million.json"
    million.run("decode", Path("synthetic"), path, 8000)
    cold, hot, decode = prompts
    assert len(cold) == len(hot) == 1048544
    assert cold[:1036288] == hot[:1036288]
    assert cold[1036288] != hot[1036288]
    assert len(decode) == 1047552
    assert json.loads(path.read_text())["checks"]["extend"]["retrieval_ok"] is None


@pytest.mark.parametrize("correct", [True, False])
def test_million_checks_retrieval(tmp_path, monkeypatch, correct):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "archive": 1, million._KEY: 2, "Log": 3}, unk_token="<unk>"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    seen = []

    def complete(port, rank, payload, timeout):
        prompt = payload["prompt"]
        assert prompt.count(2) == 1
        assert 786432 <= prompt.index(2) < 786464
        seen.append(payload["cache_salt"])
        return dict(
            choices=[dict(token_ids=[2 if correct else 0] + [1] * 31)],
            usage=dict(
                prompt_tokens=len(prompt),
                completion_tokens=32,
                prompt_tokens_details=dict(
                    cached_tokens=0 if len(seen) == 1 else 1036288
                ),
            ),
        )

    monkeypatch.setattr(million, "_complete", complete)
    path = tmp_path / "probe.json"
    if correct:
        million.run("prefill", tmp_path, path, 8000)
    else:
        with pytest.raises(ValueError, match="1M probe failed"):
            million.run("prefill", tmp_path, path, 8000)
    assert len(seen) == 2 and seen[0] == seen[1]
    checks = json.loads(path.read_text())["checks"]
    assert {row["retrieval_ok"] for row in checks.values()} == {correct}


def test_memory_snapshot(tmp_path, monkeypatch):
    import runpy

    import torch

    monkeypatch.setenv("HOST_RANK", "0")
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(
            get_dp_group=lambda: SimpleNamespace(rank_in_group=0, cpu_group="cpu"),
            get_pp_group=lambda: SimpleNamespace(rank_in_group=3),
            get_tp_group=lambda: SimpleNamespace(rank_in_group=0),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "scripts.glm52_bench.profile_worker",
        SimpleNamespace(ProfileWorker=object),
    )
    monkeypatch.setattr(torch.accelerator, "get_memory_info", lambda d: (5, 12))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: 4)

    def gather(records, record, group):
        assert group == "cpu" and len(records) == 4
        for i in range(4):
            records[i] = dict(record, dp=i)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    module = runpy.run_path(str(Path(steady.__file__).with_name("profile_worker.py")))
    worker = module["ProfileWorker"]()
    worker.profile_rank = 3
    worker.devices = [torch.device("cpu")]
    worker.cache_config = SimpleNamespace(num_gpu_blocks=1000, block_size=1024)
    snapshots = worker.glm_memory_snapshot()
    assert {row["dp"] for row in snapshots} == set(range(4))
    assert snapshots[0]["num_gpu_blocks"] == 1000
    assert snapshots[0]["devices"][0] == dict(
        device="cpu",
        bytes_in_use=7,
        bytes_limit=12,
        peak_bytes_in_use=None,
    )


@pytest.mark.parametrize(
    "packed,requested,active,warm",
    [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (True, True, True, False),
        (False, True, True, True),
        (True, True, True, True),
    ],
)
def test_decode_profile_runner_steps(
    tmp_path, monkeypatch, packed, requested, active, warm
):
    """Drive the real GLM52 capture hook and GLM54 observer with CPU stand-ins."""
    import runpy

    dist = SimpleNamespace(
        barrier=Mock(),
        get_world_size=lambda group: 1,
        all_gather_object=lambda out, x, group: out.__setitem__(0, x),
    )
    group = Mock(return_value=SimpleNamespace(rank_in_group=0, cpu_group=object()))
    groups = SimpleNamespace(get_dp_group=group, get_pp_group=group, get_tp_group=group)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist))
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(sys.modules, "vllm.distributed", groups)
    monkeypatch.setitem(
        sys.modules, "vllm_torchtpu.utils", SimpleNamespace(synchronize_device=Mock())
    )
    envs = SimpleNamespace(
        TPU_DP_VOCAB_PARALLEL=packed,
        TPU_DP_VOCAB_PARALLEL_LM_HEAD_ONLY=packed,
        TPU_GREEDY_TOP_TOKENS=packed,
        VLLM_TPU_FUSED_DRAFT_LOOP=requested,
    )
    monkeypatch.setitem(sys.modules, "vllm_torchtpu", SimpleNamespace(envs=envs))
    monkeypatch.setitem(
        sys.modules,
        "vllm_torchtpu.runner.distributed_sampling",
        SimpleNamespace(
            get_vocab_parallel_sampling_config=Mock(
                return_value=SimpleNamespace(value="off")
            )
        ),
    )
    path = Path(steady.__file__).with_name("profile_worker.py")
    base = runpy.run_path(str(path.parents[1] / "glm52_bench" / path.name))
    monkeypatch.setitem(
        sys.modules,
        "scripts.glm52_bench.profile_worker",
        SimpleNamespace(ProfileWorker=base["ProfileWorker"]),
    )
    ext = runpy.run_path(str(path))["ProfileWorker"]
    monkeypatch.setenv("RESULT_DIR", str(tmp_path))
    monkeypatch.setenv("HOST_RANK", "0")
    host = tmp_path / "host-0"
    host.mkdir()
    trial = "f" * 32
    keys = [f"cmpl-glm54-profile-{trial}-{i}-0-abcdef" for i in range(0, 128, 16)]

    class Worker(ext):
        profile_rank = 0
        profile_context = None
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=5, enable_adaptive_verification=False
            ),
        )

        def profile(self, is_start, **kwargs):
            self.profile_context = object() if is_start else None

    worker = Worker()
    worker.init_worker_extension()  # no model_runner yet
    prepare = Mock()
    runner = worker.model_runner = SimpleNamespace(
        input_batch=SimpleNamespace(
            num_reqs=8, req_ids=keys, num_computed_tokens_cpu=[90128] * 8
        ),
        _dp_vocab_logits=packed,
        _dp_step_all_top_tokens=False,
        _greedy_head_owner=None,
        _distributed_sampling_owner=None,
        _adaptive_verification=None,
        _prepare_inputs=prepare,
        _dp_coordinated_step=Mock(),
        _pre_async_results=SimpleNamespace(next_tokens_tpu=object()),
    )
    if packed:
        runner._greedy_head_owner = SimpleNamespace(
            logits_processor=SimpleNamespace(_glm_loop_packed_rows=48)
        )
        runner.drafter = SimpleNamespace(
            draft_model=SimpleNamespace(
                logits_processor=SimpleNamespace(_glm_loop_packed_rows=999),
                model=SimpleNamespace(
                    logits_processor=SimpleNamespace(_glm_loop_packed_rows=16)
                ),
            )
        )

    if active:
        if not packed:
            runner.drafter = SimpleNamespace()
        runner.drafter._mtp_fused_loop = object()
        runner.drafter._mtp_fused_loop_warm = warm

    def coordinate(tokens, chunks):
        runner._dp_step_all_top_tokens = packed and tokens == 48

    runner._dp_coordinated_step.side_effect = coordinate
    case = "decode-90k-c128"
    worker.arm_glm_profile(case)
    init = json.loads((host / "sampling-init-rank0.json").read_text())
    assert init["speculative_tokens"] == 5 and "resolved" not in init
    assert "packed_rows" not in init
    sample = json.loads((host / f"sampling-{case}-rank0.json").read_text())
    assert not any(key.startswith("fused_draft_") for key in init)
    assert sample["fused_draft_loop"] is requested
    assert sample["fused_draft_active"] is active
    assert sample["fused_draft_warm"] is warm
    assert sample["resolved"]["greedy_head_owner"] is packed
    assert not sample["resolved"]["adaptive_verification"]
    assert sample["packed_rows"] == {
        "target": 48 if packed else None,
        "draft": 16 if packed else None,
    }
    runner._dp_coordinated_step(40, 1)
    runner._prepare_inputs(None, 0, 0)
    for i in range(6):
        runner._dp_coordinated_step(48, 1)
        if i == 4:
            runner._dp_step_all_top_tokens = False
        if i == 5:
            del runner._dp_step_all_top_tokens
        lengths = np.full(8, 4 if i == 4 else 5)
        query = dict.fromkeys(keys, 6)
        if i == 4:
            query = dict.fromkeys(keys, 5)
        n = sum(query.values())
        src = np.arange(n)
        if i == 5:
            src[0] = 1
        inputs = (
            None,
            None,
            8,
            8,
            8,
            np.arange(n),
            src,
            SimpleNamespace(draft_lengths_cpu=lengths),
            None,
            None,
        )
        prepare.return_value = inputs
        assert (
            runner._prepare_inputs(SimpleNamespace(num_scheduled_tokens=query), 0, 0)
            is inputs
        )
    runner._dp_coordinated_step(48, 1)
    assert worker.check_glm_profile()
    assert runner._prepare_inputs is prepare
    observed = json.loads((host / f"{case}-rank0.json").read_text())["runner_steps"]
    assert len(observed) == 6
    assert all(row["dp_vocab_logits"] is packed for row in observed)
    assert [row["dp_step_all_top_tokens"] for row in observed] == [
        packed,
        packed,
        packed,
        packed,
        False,
        None,
    ]
    assert observed[0]["indices"] == list(range(0, 128, 16))
    assert observed[0]["trial"] == trial
    assert observed[0]["query_lengths"] == [6] * 8
    assert observed[0]["draft_lengths"] == [5] * 8
    assert observed[0]["substituted"] == 48
    assert observed[4]["draft_lengths"] == [4] * 8 and observed[4]["substituted"] == 40
    assert observed[5]["substituted"] == 0
