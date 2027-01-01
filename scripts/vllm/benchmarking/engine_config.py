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
"""Load `<model>/validation/engines/<id>.yaml` and render it for shell scripts.

`run_benchmarks.sh` and `run_eval_flow.sh` read a run's settings as shell
variables. A legacy `configs/<id>.sh` sets them directly. For a YAML engine,
`validate_evals.py render-engine` prints the same assignments: serving settings
from the engine, and the workload from the evaluation manifest and its loads.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from validate_evals import EvalCheckSpec, EvalManifest, LoadSpec

_SCHEMA_METADATA_KEYS = ("$schema", "$id", "title")
# check_regression.py's default for an accuracy check without a tolerance.
_DEFAULT_ACCURACY_TOLERANCE = 0.015
# Shell variables rendered by render_shell(); engine env entries must not
# collide with them, since `export` lines appear after these assignments.
_RESERVED_RENDERED_VARS = frozenset(
    {
        "MODEL",
        "TENSOR_PARALLELISM",
        "DATA_PARALLELISM",
        "ENABLE_EP",
        "MMLU_PRO_DISABLE_MULTITURN_ARGS",
        "QUANTIZATION",
        "MAX_NUM_SEQS",
        "GPU_MEMORY_UTILIZATION",
        "ISL_OSL_CONFIGS",
        "CONCURRENCY_OPTIONS",
        "RANDOM_RANGE_RATIO",
        "EVAL_TOLERANCE",
        "NUM_PROMPTS",
        "BENCHMARK_TEMPERATURE",
        "BENCHMARK_WARMUP_RUNS",
        "PERF_TOLERANCE",
        "EXTRA_SERVE_ARGS",
    }
)


@dataclasses.dataclass(frozen=True)
class EngineSpec:
    """Parsed engine layer specification (`validation/engines/<id>.yaml`)."""

    engine_id: str
    hf_id: str
    tensor_parallel_size: int
    data_parallel_size: int
    enable_expert_parallel: bool
    quantization: str | None
    max_num_seqs: int | None
    gpu_memory_utilization: float | None
    serve_args: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    mmlu_pro_disable_multiturn_args: bool


def parse_engine(data: dict[str, Any], path: Path, schema_path: Path) -> EngineSpec:
    """Validate one engine mapping against `schema_path` and parse it.

    Uses `SchemaValidator`, which needs no `jsonschema` package, so hosts that
    run an evaluation apply the same schema as the pre-commit hook.
    """
    # Imported here: only a YAML engine needs it, and validate_evals.py also
    # serves runs that use a legacy configs/*.sh.
    from eval_json_schema import SchemaValidator

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for key in _SCHEMA_METADATA_KEYS:
        schema.pop(key, None)
    try:
        serialized = json.dumps(data)
    except TypeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    mismatch = SchemaValidator(schema).check(serialized, None)
    if mismatch is not None:
        raise ValueError(f"{path}: {mismatch}")
    if data["id"] != path.stem:
        raise ValueError(
            f"{path}: engine id {data['id']!r} must match filename stem {path.stem!r}"
        )
    env = tuple((entry["name"], entry["value"]) for entry in data.get("env", []))
    names = [name for name, _ in env]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: env sets a variable more than once")
    reserved = sorted(set(names) & _RESERVED_RENDERED_VARS)
    if reserved:
        raise ValueError(
            f"{path}: env cannot set rendered setting(s) {', '.join(reserved)}"
        )
    topology = data["topology"]
    serving = data["serving"]
    return EngineSpec(
        engine_id=data["id"],
        hf_id=data["hf_id"],
        tensor_parallel_size=topology["tensor_parallel_size"],
        data_parallel_size=topology["data_parallel_size"],
        enable_expert_parallel=topology["enable_expert_parallel"],
        quantization=serving.get("quantization"),
        max_num_seqs=serving.get("max_num_seqs"),
        gpu_memory_utilization=serving.get("gpu_memory_utilization"),
        serve_args=tuple(serving.get("args", ())),
        env=env,
        mmlu_pro_disable_multiturn_args=data.get("client", {}).get(
            "mmlu_pro_disable_multiturn_args", False
        ),
    )


def _accuracy_tolerance(
    manifest: EvalManifest,
    checks: Sequence[tuple[EvalCheckSpec, LoadSpec]],
    *,
    for_eval: bool = False,
) -> float:
    """The one EVAL_TOLERANCE a `--config` run applies to every accuracy task."""
    tolerances = {
        _DEFAULT_ACCURACY_TOLERANCE if check.tolerance is None else check.tolerance
        for check, load in checks
        if check.gate != "off"
        and load.kind == "accuracy"
        and load.runner != "json_schema"
    }
    if len(tolerances) > 1:
        if for_eval:
            # Under --eval, check_regression.py applies each check's own
            # tolerance from the manifest; EVAL_TOLERANCE is unused.
            return _DEFAULT_ACCURACY_TOLERANCE
        raise ValueError(
            f"{manifest.path}: accuracy checks use different tolerances "
            f"{sorted(tolerances)}, but the shell scripts take one EVAL_TOLERANCE"
        )
    return tolerances.pop() if tolerances else _DEFAULT_ACCURACY_TOLERANCE


def _workload_settings(
    manifest: EvalManifest,
    checks: Sequence[tuple[EvalCheckSpec, LoadSpec]],
    *,
    for_eval: bool = False,
) -> dict[str, str]:
    active_checks = [(check, load) for check, load in checks if check.gate != "off"]
    bench = [
        (check, load) for check, load in active_checks if load.runner == "bench_serve"
    ]
    if len(bench) > 1:
        raise ValueError(
            f"{manifest.path}: the shell scripts run one bench_serve check, "
            f"got {len(bench)}"
        )
    tolerance = str(_accuracy_tolerance(manifest, active_checks, for_eval=for_eval))
    if not bench:
        # An accuracy-only evaluation sends no benchmark traffic. The scripts
        # still require a range ratio, which nothing then reads.
        return {
            "ISL_OSL_CONFIGS": "",
            "CONCURRENCY_OPTIONS": "",
            "RANDOM_RANGE_RATIO": "0",
            "EVAL_TOLERANCE": tolerance,
        }
    check, load = bench[0]
    params = load.params
    missing = sorted({"isl_osl", "concurrency", "random_range_ratio"} - set(params))
    if missing:
        raise ValueError(f"{load.path}: params must set {', '.join(missing)}")
    settings = {
        "ISL_OSL_CONFIGS": " ".join(params["isl_osl"]),
        "CONCURRENCY_OPTIONS": " ".join(str(c) for c in params["concurrency"]),
        "RANDOM_RANGE_RATIO": str(params["random_range_ratio"]),
        "EVAL_TOLERANCE": tolerance,
    }
    if "num_prompts" in params:
        settings["NUM_PROMPTS"] = str(params["num_prompts"])
    if "temperature" in params:
        settings["BENCHMARK_TEMPERATURE"] = str(params["temperature"])
    if "warmup_runs" in params:
        settings["BENCHMARK_WARMUP_RUNS"] = str(params["warmup_runs"])
    if check.tolerance is not None:
        settings["PERF_TOLERANCE"] = str(check.tolerance)
    return settings


def render_shell(
    engine: EngineSpec,
    manifest: EvalManifest | None = None,
    checks: Sequence[tuple[EvalCheckSpec, LoadSpec]] = (),
    *,
    for_eval: bool = False,
) -> str:
    """Render the assignments a legacy `configs/<id>.sh` would make.

    When `manifest` is None (`--serve-only`), emit only the engine's serving
    settings so the server can boot without reading an evaluation manifest.
    """
    settings = {
        "MODEL": engine.hf_id,
        "TENSOR_PARALLELISM": str(engine.tensor_parallel_size),
        "DATA_PARALLELISM": str(engine.data_parallel_size),
        "ENABLE_EP": str(engine.enable_expert_parallel).lower(),
        "MMLU_PRO_DISABLE_MULTITURN_ARGS": str(
            engine.mmlu_pro_disable_multiturn_args
        ).lower(),
    }
    if manifest is not None:
        if manifest.engine != engine.engine_id:
            raise ValueError(
                f"{manifest.path}: engine is {manifest.engine!r}, "
                f"not {engine.engine_id!r}"
            )
        settings.update(_workload_settings(manifest, checks, for_eval=for_eval))
    for name, value in (
        ("QUANTIZATION", engine.quantization),
        ("MAX_NUM_SEQS", engine.max_num_seqs),
        ("GPU_MEMORY_UTILIZATION", engine.gpu_memory_utilization),
    ):
        if value is not None:
            settings[name] = str(value)
    lines = [f"{name}={shlex.quote(value)}" for name, value in settings.items()]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in engine.env]
    if engine.serve_args:
        # Appended, so a caller's EXTRA_SERVE_ARGS is kept as in configs/*.sh.
        serve_args = shlex.quote(" ".join(engine.serve_args))
        lines.append(
            'EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:+$EXTRA_SERVE_ARGS }"' + serve_args
        )
    return "\n".join(lines) + "\n"
