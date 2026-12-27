"""Tests for dw1024v36 proxy affinity_kv slack & Stage-3 backpressure semaphore."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from types import SimpleNamespace

import pytest


def _load_proxy_module():
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(base, "examples", "disagg", "toy_proxy_server.py")
    spec = importlib.util.spec_from_file_location("toy_proxy_server_testmod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_decode_router_slack_prevents_waiting_jitter_rehoming():
    mod = _load_proxy_module()

    # Reproduce Arm 18 thrash under old slack=0.15 vs fixed slack=2.0
    for slack, expect_rehomed in ((0.15, True), (2.0, False)):
        r = mod._DecodeRouter(
            num_decodes=2,
            policy="affinity_kv",
            log_interval_s=0.0,
            max_num_seqs=64,
            slack=slack,
            kv_high=0.92,
        )
        r.metrics[0] = {"kv_cache_usage_perc": 0.25, "num_requests_running": 12.0, "num_requests_waiting": 80.0}
        r.metrics[1] = {"kv_cache_usage_perc": 0.25, "num_requests_running": 12.0, "num_requests_waiting": 80.0}
        first = r.acquire("sess-A")
        r.release(first)
        # Small 8-request waiting jitter on the sticky decode pod (both still at 25% KV!)
        r.metrics[first]["num_requests_waiting"] = 88.0
        second = r.acquire("sess-A")
        r.release(second)
        assert (second != first) is expect_rehomed
        assert (r.rehomed > 0) is expect_rehomed

    # Even with slack=2.0, real KV overload (> kv_high) STILL rehomes immediately!
    r2 = mod._DecodeRouter(
        num_decodes=2, policy="affinity_kv", log_interval_s=0.0,
        max_num_seqs=64, slack=2.0, kv_high=0.92,
    )
    r2.metrics[0] = {"kv_cache_usage_perc": 0.25, "num_requests_running": 12.0, "num_requests_waiting": 10.0}
    r2.metrics[1] = {"kv_cache_usage_perc": 0.25, "num_requests_running": 12.0, "num_requests_waiting": 10.0}
    d0 = r2.acquire("sess-B")
    r2.release(d0)
    r2.metrics[d0]["kv_cache_usage_perc"] = 0.95
    d1 = r2.acquire("sess-B")
    r2.release(d1)
    assert d1 != d0 and r2.rehomed == 1


def test_stage3_backpressure_semaphore_caps_and_releases_on_first_chunk_and_errors(monkeypatch):
    mod = _load_proxy_module()

    async def _run():
        app_state = SimpleNamespace(
            prefill_router=mod._PrefillRouter(1, "round_robin"),
            prefill_clients=[{"id": 0, "host": "p0", "port": 9300}],
            decode_router=mod._DecodeRouter(1, "round_robin", 0.0),
            decode_clients=[{"id": 0, "host": "d0", "port": 9400}],
            stage3_sem=asyncio.Semaphore(2),
            stage3_limit=2,
            stage3_inflight=0,
        )
        mod.global_args = SimpleNamespace(affinity_chars=4096)

        peak_stage3 = 0
        release_decode_first = asyncio.Event()
        hold_decode_tail = asyncio.Event()

        class _FakeResp:
            def json(self):
                return {"kv_transfer_params": {"uuid": 42}}

        async def fake_prefill(client_info, api, req_data, req_id, forwarded, size_hint=0):
            nonlocal peak_stage3
            peak_stage3 = max(peak_stage3, app_state.stage3_inflight)
            if req_data.get("fail_prefill"):
                raise RuntimeError("boom prefill")
            await asyncio.sleep(0.01)
            return _FakeResp()

        async def fake_stream(client_info, api, req_data, req_id, forwarded, size_hint=0):
            if req_data.get("fail_decode_before_first"):
                raise RuntimeError("boom decode")
            await release_decode_first.wait()
            yield b"data: chunk1\n\n"
            # Wait on tail AFTER first_chunk — stage3 permit MUST already be released!
            await hold_decode_tail.wait()
            yield b"data: chunk2\n\n"

        monkeypatch.setattr(mod, "send_request_to_prefill", fake_prefill)
        monkeypatch.setattr(mod, "stream_from_decode", fake_stream)
        monkeypatch.setattr(mod, "_render_endpoint_for_api", lambda api: None)

        def make_req(payload: dict):
            raw = json.dumps(payload).encode()
            async def _body():
                return raw
            return SimpleNamespace(
                body=_body,
                headers={},
                app=SimpleNamespace(state=app_state),
            )

        # 1. Prefill error must release permit cleanly
        with pytest.raises(RuntimeError, match="boom prefill"):
            await mod._handle_completions("/v1/completions", make_req({"prompt": "hi", "stream": True, "fail_prefill": True}))
        assert app_state.stage3_inflight == 0
        assert app_state.stage3_sem._value == 2

        # 2. Launch 3 requests concurrently with limit=2: 3rd must block until first_chunk!
        async def run_one(idx: int):
            resp = await mod._handle_completions("/v1/completions", make_req({"prompt": f"p{idx}", "stream": True}))
            chunks = []
            async for ch in resp.body_iterator:
                chunks.append(ch)
            if resp.background is not None:
                await resp.background()
            return chunks

        t0 = asyncio.create_task(run_one(0))
        t1 = asyncio.create_task(run_one(1))
        t2 = asyncio.create_task(run_one(2))
        await asyncio.sleep(0.05)
        # Exactly 2 inside stage3, 3rd blocked on semaphore!
        assert app_state.stage3_inflight == 2
        assert peak_stage3 == 2

        # Release first_chunk -> permits free EVEN WHILE tail generation is still held!
        release_decode_first.set()
        await asyncio.sleep(0.05)
        # All 3 have now passed first_chunk and are waiting on tail; stage3_inflight == 0!
        assert app_state.stage3_inflight == 0
        assert app_state.stage3_sem._value == 2

        hold_decode_tail.set()
        res = await asyncio.gather(t0, t1, t2)
        assert all(len(c) == 2 for c in res)
        assert app_state.stage3_inflight == 0
        assert app_state.stage3_sem._value == 2

        # 3. Decode error before first_chunk must also release permit cleanly!
        resp_err = await mod._handle_completions(
            "/v1/completions",
            make_req({"prompt": "err", "stream": True, "fail_decode_before_first": True}),
        )
        with pytest.raises(RuntimeError, match="boom decode"):
            async for _ in resp_err.body_iterator:
                pass
        if resp_err.background is not None:
            await resp_err.background()
        assert app_state.stage3_inflight == 0
        assert app_state.stage3_sem._value == 2

        # 4. Never-started stream (client disconnect): background task alone releases permit!
        resp_drop = await mod._handle_completions(
            "/v1/completions", make_req({"prompt": "drop", "stream": True})
        )
        assert app_state.stage3_inflight == 1
        await resp_drop.background()
        assert app_state.stage3_inflight == 0
        assert app_state.stage3_sem._value == 2

    asyncio.run(_run())
