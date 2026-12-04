#!/usr/bin/env python3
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
"""Shared helpers for inserting benchmark rows into BigQuery.

Table schema: record_id, created_time, repository, run_type, model_id,
metrics ARRAY<STRUCT<type STRING, values JSON>>, config JSON. Each
metrics element's type names the tool that produced its payload (e.g.
'vllm_bench', 'lm_eval'); values keeps that tool's flat leaf keys
verbatim, so generic names (completed, failed, duration) can't clash with
other harnesses writing to the shared table and provenance stays explicit.
'agentx' is one aiperf replay point; aiperf nests its statistics per metric,
so that element holds them flattened (extract_agentx_metrics).

Numbers computed from a tool's payload (bench_metrics.derived_metrics) go in
an element of their own, 'derived', so the tool's payload stays verbatim.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

DEFAULT_BQ_PROJECT_ID = "cloud-ullm-inference-ci-cd"
DEFAULT_BQ_TABLE = "cloud-ullm-inference-ci-cd.llm_benchmark_analytics.benchmark_runs"

# Leaf keys exactly as `vllm bench serve` emits them.
BENCH_METRIC_FIELDS = (
    "request_throughput",
    "request_goodput",
    "output_throughput",
    "total_token_throughput",
    "max_output_tokens_per_s",
    "rtfx",
    "mean_ttft_ms",
    "median_ttft_ms",
    "std_ttft_ms",
    "p90_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "std_tpot_ms",
    "p90_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "std_itl_ms",
    "p90_itl_ms",
    "p99_itl_ms",
    "completed",
    "failed",
    "total_input_tokens",
    "total_output_tokens",
    "duration",
)

# aiperf's profile_export_aiperf.json holds one {"unit", "avg", "p50", ...}
# block per metric. The statistics listed here are kept, as "<metric>_<stat>",
# in aiperf's units: latencies in milliseconds, throughputs per second.
_AGENTX_LATENCY_STATS = ("avg", "p50", "p90", "p99")
AGENTX_METRIC_FIELDS = (
    ("request_throughput", ("avg",)),
    ("request_count", ("avg",)),
    ("error_request_count", ("avg",)),
    ("output_token_throughput", ("avg",)),
    ("input_token_throughput", ("avg",)),
    ("total_token_throughput", ("avg",)),
    ("time_to_first_token", _AGENTX_LATENCY_STATS),
    ("inter_token_latency", _AGENTX_LATENCY_STATS),
    ("request_latency", _AGENTX_LATENCY_STATS),
    ("effective_concurrency", ("avg",)),
    ("benchmark_duration", ("avg",)),
    # The hit rate an unbounded cache would reach on the replayed trace, in
    # percent: a property of the workload, not a measurement of the server.
    ("theoretical_prefix_cache_hit", ("avg",)),
)
AGENTX_STATISTIC_KEYS = frozenset(
    f"{metric}_{stat}" for metric, stats in AGENTX_METRIC_FIELDS for stat in stats
)


def sql_escape(val: str) -> str:
    return val.replace("'", "''")


def extract_bench_metrics(data: dict) -> dict:
    """The `vllm bench serve` payload, with absent metrics omitted so the
    JSON stays compact."""
    return {k: data[k] for k in BENCH_METRIC_FIELDS if data.get(k) is not None}


def extract_agentx_metrics(export: dict) -> dict:
    """The `agentx` element from one aiperf profile_export_aiperf.json, with
    absent metrics omitted. The scenario and aiperf's verdict on the run sit
    in the export's `metadata`, and only when a scenario was named."""
    if not isinstance(export, dict):
        return {}
    out = {}
    for metric, stats in AGENTX_METRIC_FIELDS:
        block = export.get(metric)
        if not isinstance(block, dict):
            continue
        for stat in stats:
            if block.get(stat) is not None:
                out[f"{metric}_{stat}"] = block[stat]
    raw_metadata = export.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    for key, source in (
        ("aiperf_version", export),
        ("was_cancelled", export),
        ("scenario", metadata),
        ("submission_valid", metadata),
    ):
        if source.get(key) is not None:
            out[key] = source[key]
    return out


def created_time_sql(date_str) -> str:
    """TIMESTAMP literal from a measurement time, falling back to insert
    time. Accepts a `vllm bench serve` `date` stamp (20261020-104845) or the
    ISO 8601 `end_time` of an aiperf export. Both tools write the client's
    clock without an offset, which is taken as UTC; a time that carries an
    offset is converted."""
    if date_str is not None and date_str != "":
        try:
            try:
                dt = datetime.strptime(date_str, "%Y%m%d-%H%M%S")
            except ValueError:
                # Python 3.10's fromisoformat does not accept a trailing 'Z'.
                iso = (
                    f"{date_str[:-1]}+00:00"
                    if date_str.endswith(("Z", "z"))
                    else date_str
                )
                dt = datetime.fromisoformat(iso)
            if dt.tzinfo is not None:
                # Buildkite CPU hosts run Python 3.10+
                # (.buildkite/scripts/bootstrap.py), where datetime.UTC does
                # not exist and fromisoformat does not accept trailing 'Z'.
                dt = dt.astimezone(timezone.utc)  # noqa: UP017
            return f"TIMESTAMP '{dt.strftime('%Y-%m-%dT%H:%M:%SZ')}'"
        except (ValueError, TypeError):
            print(
                f"Warning: Could not parse date string: {date_str}. "
                "Using CURRENT_TIMESTAMP()",
                file=sys.stderr,
            )
    return "CURRENT_TIMESTAMP()"


def build_insert_sql(
    record_id: str,
    created_time: str,
    run_type: str,
    model_id: str,
    metrics: list,
    config: dict,
    bq_table=None,
) -> str:
    """Render one INSERT statement for the benchmark_runs table.

    `metrics` is a list of (type, payload-dict) pairs, one array element
    per producing tool. `created_time` is a SQL expression (see
    created_time_sql). `bq_table` falls back to the BQ_TABLE env var, then
    the default; pipelines may export BQ_TABLE as an empty string, so `or`
    (empty falls through) is used instead of os.getenv's unset-only
    default. Backticks around an override are accepted and normalized.
    """
    table = (bq_table or os.getenv("BQ_TABLE") or DEFAULT_BQ_TABLE).strip("`")
    repository = os.getenv("REPOSITORY") or "vllm-torchtpu"
    # Which fleet produced the row, when the fleet says. Older rows in this
    # table came from the VM fleet and carry no runner, so a reader can hold
    # the fleet constant. In config rather than a column of its own because
    # config is JSON for exactly this: a dimension one producer has and the
    # others do not.
    runner = os.getenv("CI_RUNNER")
    if runner:
        config = {**config, "runner": runner}
    config_json = sql_escape(json.dumps(config))
    metrics_elems = ", ".join(
        f"STRUCT('{metrics_type}', "
        f"PARSE_JSON('{sql_escape(json.dumps(payload))}', "
        "wide_number_mode=>'round'))"
        for metrics_type, payload in metrics
    )
    sql = f"""
    INSERT INTO `{table}` (
        record_id, created_time, repository, run_type, model_id, metrics, config
    ) VALUES (
        '{sql_escape(record_id)}', {created_time},
        '{sql_escape(repository)}', '{sql_escape(run_type)}',
        '{sql_escape(model_id)}',
        [{metrics_elems}],
        PARSE_JSON('{config_json}', wide_number_mode=>'round')
    );
    """
    # Single line so the statement survives shell/CLI round-trips intact.
    return " ".join(sql.split())


def run_insert(
    sql: str, project=None, label: str = "", record_id: str = "", skip: bool = False
) -> bool:
    """Execute one INSERT via the bq CLI. Prints the statement either way;
    with skip=True it is printed but not executed."""
    print(f"SQL for BigQuery ({label}):")
    print(sql)

    if skip:
        print(f"=== Skipping BigQuery upload ===. record_id: {record_id}")
        return True

    project = project or os.getenv("BQ_PROJECT_ID") or DEFAULT_BQ_PROJECT_ID
    cmd = ["bq", "query", "--use_legacy_sql=false", f"--project_id={project}", sql]
    print(f"Executing: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        print(
            f"Failed to insert BigQuery record for {label}: 'bq' CLI not found.",
            file=sys.stderr,
        )
        return False
    if proc.returncode != 0:
        print(f"Failed to insert BigQuery record for {label}!", file=sys.stderr)
        print(f"Stdout:\n{proc.stdout}", file=sys.stderr)
        print(f"Stderr:\n{proc.stderr}", file=sys.stderr)
        return False
    print(f"Successfully inserted BigQuery record for {label}. record_id: {record_id}")
    return True
