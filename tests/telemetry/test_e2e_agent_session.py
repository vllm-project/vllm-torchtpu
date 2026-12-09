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
"""End-to-end multi-turn agentic session telemetry scenarios."""

from __future__ import annotations

import json
from types import SimpleNamespace

from vllm_torchtpu.telemetry import ipc
from vllm_torchtpu.telemetry.token_breakdown import CATEGORIES, SPAN_ATTRIBUTE_KEYS
from vllm_torchtpu.telemetry.vllm_hooks import AgenticTelemetryService


def _sum_categories(attrs: dict[str, object]) -> int:
    return sum(int(attrs[SPAN_ATTRIBUTE_KEYS[cat]]) for cat in CATEGORIES)


def _req(
    req_id: str,
    prompt: list[int],
    *,
    output: list[int] | None = None,
    headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        external_req_id=f"ext-{req_id}",
        prompt_token_ids=prompt,
        num_cached_tokens=0,
        trace_headers=headers,
        detokenizer=SimpleNamespace(output_token_ids=list(output or [])),
        is_prefilling=True,
        streaming_input=False,
        lora_name=None,
        stats=None,
    )


def _out(
    req_id: str,
    *,
    cached: int = 0,
    ext_cached: int = 0,
    output: list[int] | None = None,
    headers: dict[str, str] | None = None,
    kv_params: dict[str, object] | None = None,
    dp_rank: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        dp_rank=dp_rank,
        num_cached_tokens=cached,
        num_external_computed_tokens=ext_cached,
        prefill_stats=SimpleNamespace(
            num_cached_tokens=cached,
            num_external_cached_tokens=ext_cached,
        ),
        new_token_ids=list(output or []),
        finish_reason="stop",
        trace_headers=headers,
        kv_transfer_params=kv_params,
    )


def test_full_agent_session_lifecycle_and_jsonl_audit(monkeypatch, tmp_path):
    """Covers hits, eviction+DRAM recall, reply edit, prompt mutation, fork, and hop."""
    monkeypatch.setattr(ipc, "shm_dir", lambda: str(tmp_path))
    ipc.reset_server_token_for_tests("e2e-tok")
    log_path = tmp_path / "e2e_spans.jsonl"

    svc = AgenticTelemetryService(
        block_size=16,
        replica_id="tpu-v6e-rep0",
        span_log_path=str(log_path),
    )

    try:
        # Turn 1: cold start (64 prompt + 32 reply = 96 tokens).
        p1 = list(range(1, 65))
        r1 = list(range(101, 133))
        h1 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "1"}
        a1 = svc.build_span_attributes(
            _req("t1", p1, output=r1, headers=h1),
            _out("t1", cached=0, output=r1, headers=h1),
        )
        assert _sum_categories(a1) == 64
        assert a1[SPAN_ATTRIBUTE_KEYS["new_input"]] == 64

        # Turn 2: full HBM hit on prior 96 tokens + 32 new tool-result tokens.
        p2 = p1 + r1 + list(range(201, 233))
        r2 = list(range(301, 333))
        h2 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "2"}
        a2 = svc.build_span_attributes(
            _req("t2", p2, output=r2, headers=h2),
            _out("t2", cached=96, output=r2, headers=h2),
        )
        assert _sum_categories(a2) == 128
        assert a2[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 96
        assert a2[SPAN_ATTRIBUTE_KEYS["new_input"]] == 32

        # Turn 3: long tool wait caused partial eviction; 64 tokens hit (32 from DRAM),
        # 80 sealed prior tokens (144 - 64) missed HBM -> affinity_honored_eviction,
        # plus 16 unsealed tail + 16 new = 32 new_input tokens.
        p3 = p2 + r2 + list(range(401, 417))
        r3 = list(range(501, 517))
        h3 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "3"}
        a3 = svc.build_span_attributes(
            _req("t3", p3, output=r3, headers=h3),
            _out(
                "t3",
                cached=64,
                ext_cached=32,
                output=r3,
                headers=h3,
                kv_params={"dram_tokens": 32},
            ),
        )
        assert _sum_categories(a3) == 176
        assert a3[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 64
        assert a3[SPAN_ATTRIBUTE_KEYS["affinity_honored_eviction"]] == 80
        assert a3[SPAN_ATTRIBUTE_KEYS["new_input"]] == 32
        assert a3["vllm.kv_cache.external_computed_tokens"] == 32
        assert a3["vllm.kv_cache.dram_tokens"] == 32

        # Turn 4: client stripped/modified prior assistant reply r3 (at [176..192)),
        # while prior prompt [0..176) is unchanged -> unreused_reply_loss (no markers!).
        p4 = list(p3) + list(range(9001, 9017)) + list(range(601, 617))
        h4 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "4"}
        a4 = svc.build_span_attributes(
            _req("t4", p4, headers=h4),
            _out("t4", cached=176, headers=h4),
        )
        assert _sum_categories(a4) == 208
        assert a4[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 176
        assert a4[SPAN_ATTRIBUTE_KEYS["unreused_reply_loss"]] == 16
        assert a4[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] == 0
        assert a4[SPAN_ATTRIBUTE_KEYS["new_input"]] == 16

        # Turn 5: dynamic system prompt edit at token 16 invalidates [16..208).
        p5 = list(p4) + list(range(701, 717))
        p5[16] = 777777
        h5 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "5"}
        a5 = svc.build_span_attributes(
            _req("t5", p5, headers=h5),
            _out("t5", cached=16, headers=h5),
        )
        assert _sum_categories(a5) == 224
        assert a5[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 16
        assert a5[SPAN_ATTRIBUTE_KEYS["prefix_mutation_loss"]] == 192
        assert a5["gen_ai.usage.mutation_offset_token_idx"] == 16
        assert a5[SPAN_ATTRIBUTE_KEYS["new_input"]] == 16

        # Forked child sub-agent inherits parent prefix on the same DP rank.
        p_child = list(p5) + list(range(801, 817))
        h_child = {
            "x-agent-session-id": "subagent-child-01",
            "x-agent-parent-session-id": "agent-run-01",
            "x-agent-turn-id": "1",
        }
        a_child = svc.build_span_attributes(
            _req("tc", p_child, headers=h_child),
            _out("tc", cached=224, headers=h_child),
        )
        assert _sum_categories(a_child) == 240
        assert a_child[SPAN_ATTRIBUTE_KEYS["cache_hit"]] == 224
        assert a_child[SPAN_ATTRIBUTE_KEYS["new_input"]] == 16
        assert a_child["gen_ai.session.parent_id"] == a5["gen_ai.session.id"]

        # Turn 6 of parent hops to DP rank 1 -> routing_loss with vllm.server.dp_rank=1.
        h6 = {"x-agent-session-id": "agent-run-01", "x-agent-turn-id": "6"}
        a6 = svc.build_span_attributes(
            _req("t6", p5, headers=h6),
            _out("t6", cached=0, headers=h6, dp_rank=1),
        )
        assert _sum_categories(a6) == 224
        assert a6["vllm.server.dp_rank"] == 1
        assert a6[SPAN_ATTRIBUTE_KEYS["routing_loss"]] == 224

        # Verify JSONL audit log: 7 records, zero raw customer session IDs leaked.
        raw_log = log_path.read_text(encoding="utf-8")
        assert "agent-run-01" not in raw_log
        assert "subagent-child-01" not in raw_log
        records = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
        assert len(records) == 7
        assert records[-1]["vllm.server.dp_rank"] == 1
    finally:
        svc.shutdown_async()
        ipc.reset_server_token_for_tests(None)
