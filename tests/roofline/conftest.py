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
"""Shared locked-checkpoint fixture loaders for roofline unit tests."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack

import pytest

from vllm_torchtpu.roofline import (
    ChipSpec,
    Dtypes,
    HbmBreakdown,
    ModelGeometry,
    ModelIdentity,
    Parallel,
    PoolMeshPlan,
    SeqKvLayout,
    SliceTopology,
    StepShape,
    TrafficScenario,
    apply_hf_overrides,
    cli,
    dtypes_from_hf_config,
    from_hf_config,
    hbm_breakdown_per_core_bytes,
    pass_costs,
    resolve_model_identity,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vllm_torchtpu.roofline.modules import ModuleCost, PassCostOptions

FIXTURES_DIR: Path = Path(__file__).resolve().parent / "fixtures"
UNIT_BYTE_TOL: float = 1e-6
SWIGLU_MATS: int = 3
UNIT_DTYPES: Dtypes = Dtypes(
    w_dense=1.0,
    w_expert=1.0,
    w_aux=1.0,
    kv=1.0,
    state=1.0,
    conv=1.0,
    router=1.0,
    lm_head=1.0,
)
UNIT_PARALLEL: Parallel = Parallel(tp=1, pp=1, ep=1, moe="tp_slice")


def _load_locked_fixture_files() -> tuple[str, ...]:
    """Load locked HuggingFace checkpoint filenames from fixtures/manifest.json."""
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    return tuple(str(entry["fixture"]) for entry in manifest["checkpoints"])


LOCKED_FIXTURE_FILES: tuple[str, ...] = _load_locked_fixture_files()


@dataclass(frozen=True, slots=True)
class LockedBundle:
    """Bundled config, identity, geometry, and dtypes for a locked fixture."""

    config: dict[str, object]
    identity: ModelIdentity
    geometry: ModelGeometry
    dtypes: Dtypes


@lru_cache(maxsize=16)
def _read_fixture_json(fixture_name: str) -> dict[str, object]:
    """Read and cache one locked HuggingFace config JSON from fixtures/."""
    return json.loads((FIXTURES_DIR / fixture_name).read_text(encoding="utf-8"))


def load_locked_config(
    fixture_name: str = "qwen3_5_397b_fp8.json",
) -> dict[str, object]:
    """Return a fresh copy of a locked HuggingFace checkpoint config."""
    return copy.deepcopy(_read_fixture_json(fixture_name))


@lru_cache(maxsize=1)
def _locked_draft_fixture_map() -> dict[str, str]:
    """Derive checkpoint fixture -> draft_fixture mapping from manifest.json."""
    manifest = _read_fixture_json("manifest.json")
    checkpoints = manifest.get("checkpoints")
    if not isinstance(checkpoints, list):
        return {}
    return {
        str(entry["fixture"]): str(entry["draft_fixture"])
        for entry in checkpoints
        if isinstance(entry, dict)
        and entry.get("fixture")
        and entry.get("draft_fixture")
    }


def load_locked_draft_config(fixture_name: str) -> dict[str, object] | None:
    """Return a fresh copy of a locked fixture's companion draft config if defined."""
    draft_name = _locked_draft_fixture_map().get(fixture_name)
    if draft_name is None:
        return None
    return copy.deepcopy(_read_fixture_json(draft_name))


def load_locked_geometry(
    fixture_name: str = "qwen3_5_397b_fp8.json",
) -> ModelGeometry:
    """Parse a locked HuggingFace checkpoint config into ModelGeometry."""
    return from_hf_config(_read_fixture_json(fixture_name))


def load_locked_dtypes(
    fixture_name: str = "qwen3_5_397b_fp8.json",
) -> Dtypes:
    """Derive Dtypes from a locked HuggingFace checkpoint config."""
    return dtypes_from_hf_config(_read_fixture_json(fixture_name))


def load_locked_bundle(
    fixture_name: str = "qwen3_5_397b_fp8.json",
) -> LockedBundle:
    """Load config copy, canonical identity, geometry, and dtypes for a fixture."""
    config = load_locked_config(fixture_name)
    identity = resolve_model_identity(config)
    geometry = from_hf_config(config)
    dtypes = dtypes_from_hf_config(config)
    return LockedBundle(
        config=config, identity=identity, geometry=geometry, dtypes=dtypes
    )


def override_locked_config(
    fixture_name: str,
    overrides: dict[str, object],
) -> dict[str, object]:
    """Return a locked HF config copy patched via apply_hf_overrides."""
    return dict(apply_hf_overrides(load_locked_config(fixture_name), overrides))


def modules_by_name(
    geometry: ModelGeometry,
    parallel: Parallel,
    shape: StepShape,
    dtypes: Dtypes,
    **pass_cost_kwargs: Unpack[PassCostOptions],
) -> dict[str, ModuleCost]:
    """Return pass_costs indexed by module name."""
    return {
        module.name: module
        for module in pass_costs(geometry, parallel, shape, dtypes, **pass_cost_kwargs)
    }


class _ScenarioKwargs(TypedDict, total=False):
    """Optional TrafficScenario fields accepted by :func:`make_scenario`."""

    isl: int
    osl: int
    prefix_hit_rate: float
    accept_len: float
    think_time_s: float
    concurrencies: tuple[int, ...]
    kv_working_set_turns: float
    prefill_chunk: int
    ttft_slo_ms: float | None
    tpot_slo_ms: float | None
    spec_tokens: int | None
    kv_offload_gb: float


def make_scenario(
    name: str = "test",
    **overrides: Unpack[_ScenarioKwargs],
) -> TrafficScenario:
    """Build a TrafficScenario with compact defaults for roofline tests."""
    return TrafficScenario(
        name=name,
        isl=overrides.get("isl", 2048),
        osl=overrides.get("osl", 256),
        prefix_hit_rate=overrides.get("prefix_hit_rate", 0.0),
        accept_len=overrides.get("accept_len", 1.0),
        think_time_s=overrides.get("think_time_s", 0.0),
        concurrencies=overrides.get("concurrencies", (8,)),
        kv_working_set_turns=overrides.get("kv_working_set_turns", 1.0),
        prefill_chunk=overrides.get("prefill_chunk", 2048),
        ttft_slo_ms=overrides.get("ttft_slo_ms"),
        tpot_slo_ms=overrides.get("tpot_slo_ms"),
        spec_tokens=overrides.get("spec_tokens"),
        kv_offload_gb=overrides.get("kv_offload_gb", 0.0),
    )


def run_cli_json(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    *,
    expected_rc: int = 0,
) -> object:
    """Invoke roofline CLI with JSON output and return parsed stdout JSON."""
    full_argv = [*argv, "--json"] if "--json" not in argv else list(argv)
    rc = cli.main(full_argv)
    assert rc == expected_rc
    return json.loads(capsys.readouterr().out)


def pool_to_parallel(
    pool: PoolMeshPlan,
    topology: SliceTopology | None = None,
) -> Parallel:
    """Convert a solver PoolMeshPlan back into its corresponding Parallel spec."""
    return Parallel(
        tp=pool.tp,
        dp=pool.dp,
        ep=pool.ep,
        pp=pool.pp,
        pcp=pool.pcp,
        kv_split=pool.kv_split,
        moe="ep" if pool.ep > 1 else "tp_slice",
        moe_dispatch=pool.moe_dispatch,
        residual=pool.residual,
        ranks_per_chip=topology.cores_per_chip if topology is not None else None,
        mesh_axes=pool.mesh_axes,
    )


def make_dense_from_locked(
    fixture_name: str = "qwen3_5_397b_fp8.json",
    *,
    num_layers: int = 4,
    dense_inter: int = 8192,
) -> ModelGeometry:
    """Derive a pure dense full-attention geometry from a locked fixture."""
    base = load_locked_geometry(fixture_name)
    return replace(
        base,
        num_layers=num_layers,
        layer_types=("full_attention",) * num_layers,
        num_experts=0,
        top_k=0,
        moe_inter=0,
        shared_inter=0,
        dense_inter=dense_inter,
        first_k_dense_replace=0,
        ffn_kinds=("dense",) * num_layers,
        n_moe_layers=0,
        n_dense_layers=num_layers,
        mtp_layers=0,
    )


class PpConservationOptions(TypedDict, total=False):
    """Optional overrides for :func:`assert_pp_stage_weight_conservation`."""

    chip: ChipSpec | None
    check_kv: bool
    check_state: bool


def assert_pp_stage_weight_conservation(
    geometry: ModelGeometry,
    stages: Sequence[ModelGeometry],
    dtypes: Dtypes,
    parallel: Parallel,
    layout: SeqKvLayout,
    **options: Unpack[PpConservationOptions],
) -> HbmBreakdown:
    """Verify sliced PP stages conserve full-model weights, KV, and state."""
    assert stages
    chip = options.get("chip")
    check_kv = options.get("check_kv", True)
    check_state = options.get("check_state", True)
    stage_parallel = replace(parallel, pp=1)
    full_breakdown = hbm_breakdown_per_core_bytes(
        geometry, dtypes, stage_parallel, layout, chip=chip
    )
    stage_breakdowns = [
        hbm_breakdown_per_core_bytes(stage, dtypes, stage_parallel, layout, chip=chip)
        for stage in stages
    ]
    head_copies = 1 if geometry.tie_word_embeddings else 2
    head_bytes = (
        float(head_copies * geometry.vocab * geometry.hidden)
        * dtypes.lm_head
        / float(max(1, stage_parallel.tp))
    )
    sum_weights = (
        sum(stage_bd.weights for stage_bd in stage_breakdowns)
        - float(len(stages) - 1) * head_bytes
    )
    assert sum_weights == pytest.approx(full_breakdown.weights)
    if check_kv:
        assert sum(stage_bd.kv for stage_bd in stage_breakdowns) == pytest.approx(
            full_breakdown.kv
        )
    if check_state:
        assert sum(stage_bd.state for stage_bd in stage_breakdowns) == pytest.approx(
            full_breakdown.state
        )
    return full_breakdown


@pytest.fixture
def locked_config_path(tmp_path: Path) -> Callable[[str], Path]:
    """Return a helper writing a locked fixture config JSON into tmp_path."""

    def _write(fixture_name: str = "qwen3_5_397b_fp8.json") -> Path:
        """Write a locked fixture config JSON into tmp_path and return its path."""
        target = tmp_path / fixture_name
        target.write_text(
            (FIXTURES_DIR / fixture_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        return target

    return _write
