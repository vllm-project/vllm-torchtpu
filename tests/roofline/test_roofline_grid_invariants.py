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
"""Grid property tests for dtype resolution, step pricing, solver modes, and CLI."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import replace

import pytest

from tests.roofline.conftest import (
    FIXTURES_DIR,
    LOCKED_FIXTURE_FILES,
    load_locked_bundle,
    load_locked_config,
    make_scenario,
)
from vllm_torchtpu.roofline import (
    CHIPS,
    TOPOLOGIES,
    Dtypes,
    Parallel,
    ParetoPoint,
    PoolFloorRecord,
    PoolMeshPlan,
    ScenarioOverrides,
    ServingPlan,
    SliceTopology,
    SolveOptions,
    StepShape,
    build_example_scenario,
    cli,
    solve_serving_plan,
)
from vllm_torchtpu.roofline.constants import (
    BF16_BYTES,
    EXPERT_DTYPE_BYTES,
    FP8_BYTES,
    UNIT_GIGA,
    WEIGHT_DTYPE_BYTES,
)
from vllm_torchtpu.roofline.geometry import from_hf_config
from vllm_torchtpu.roofline.hf_loader import _mtp_ignore_scope, dtypes_from_hf_config
from vllm_torchtpu.roofline.memory import (
    KvFitInput,
    SeqKvLayout,
    _compute_w_mtp,
    compute_w_ffn,
    hbm_footprint_per_core_bytes,
    kv_bytes_per_core_parts,
    kv_capacity_and_hit_rate,
)
from vllm_torchtpu.roofline.modules import (
    ffn_dense_weight_bytes,
    pass_costs,
    resolve_mtp_dtypes,
)
from vllm_torchtpu.roofline.partition import (
    PpStageOptions,
    pp_stage_breakdowns,
    pp_stage_memory_parts,
)
from vllm_torchtpu.roofline.solver import (
    _candidate_prefill_parallels,
    _eval_cached_step_floor,
    _eval_chunk_step_floor_for_count,
    _eval_decode_floor,
    _eval_mixed_step_floors,
    _eval_pp_decode_cycle,
    _eval_pp_step_serial,
    _eval_pure_chunk_step_floor,
    _find_prefill_options,
    _PpDecodeQuery,
    _prefill_chunk_timing,
    _resolve_effective_prefill,
    _solve_mixed_cycle_timings,
    _SolveContext,
)

_TPU_CHIP = CHIPS["tpu7x"]
_WIDTH_TOLERANCE_BYTES = 1e-9
_RELATIVE_TOLERANCE = 1e-9
_ACTIVATION_RANK: dict[str, int] = {"a4": 0, "a8": 1, "a16": 2}
_W8A16_CONFIG_NAME = "awq_w8_bf16_activations"
_DTYPE_CONFIG_NAMES: tuple[str, ...] = (*LOCKED_FIXTURE_FILES, _W8A16_CONFIG_NAME)
_EQUAL_FORMAT_FLAGS: dict[str, dict[str, str]] = {
    "qwen3_5_397b_fp8.json": {
        "aux_dtype": "bf16",
    },
    "qwen3_5_397b_nvfp4.json": {
        "weight_dtype": "bf16",
        "expert_weight_dtype": "nvfp4",
        "aux_dtype": "bf16",
    },
    "glm_5_2_fp8.json": {
        "aux_dtype": "bf16",
    },
    "glm_5_2_nvfp4.json": {
        "weight_dtype": "bf16",
        "expert_weight_dtype": "nvfp4",
        "aux_dtype": "bf16",
    },
    "deepseek_v4_1_flash.json": {
        "expert_weight_dtype": "mxfp4",
        "aux_dtype": "bf16",
    },
    "minimax_m3_1_flash.json": {
        "weight_dtype": "mxfp8",
        "expert_weight_dtype": "nvfp4",
        "aux_dtype": "bf16",
    },
    "qwen3_8_flash_next_fp8.json": {
        "weight_dtype": "bf16",
        "aux_dtype": "bf16",
    },
    _W8A16_CONFIG_NAME: {
        "weight_dtype": "fp8",
        "expert_weight_dtype": "fp8",
        "aux_dtype": "bf16",
    },
}
_WEIGHT_FLAG_VALUES: tuple[str | None, ...] = (None, *sorted(WEIGHT_DTYPE_BYTES))
_EXPERT_FLAG_VALUES: tuple[str | None, ...] = (None, *sorted(EXPERT_DTYPE_BYTES))
_ACT_FLAG_VALUES: tuple[str | None, ...] = (None, "a4", "a8", "a16")
_BATCHES: tuple[int, ...] = tuple(range(1, 14))
_PIPELINE_LAYOUTS: dict[int, tuple[str, Parallel]] = {
    2: ("2x2x2", Parallel(tp=8, pp=2, ep=8, moe="ep")),
    4: ("2x2x4", Parallel(tp=8, pp=4, ep=8, moe="ep")),
}
_MIXED_HIT_RATES: tuple[float, ...] = (0.0, 0.5)
# argparse exits with status 2 on a usage error.
_PARSER_ERROR_EXIT_CODE = 2


def _dtype_config(config_name: str) -> dict[str, object]:
    """Return one locked fixture config or the FP8-weight, BF16-activation dict.

    Args:
        config_name: Locked fixture file name or the W8A16 config name.

    Returns:
        A HuggingFace config dict accepted by ``dtypes_from_hf_config``.
    """
    if config_name == _W8A16_CONFIG_NAME:
        return {
            "dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "awq",
                "bits": 8,
                "group_size": 128,
                "scale_dtype": "bfloat16",
            },
        }
    return load_locked_config(config_name)


def _resolve(
    config: dict[str, object],
    *,
    weight_dtype: str | None = None,
    expert_weight_dtype: str | None = None,
    aux_dtype: str | None = None,
    act: str | None = None,
) -> Dtypes:
    """Resolve dtypes through the CLI flag path.

    Args:
        config: HuggingFace config dict.
        weight_dtype: Optional ``--weight-dtype`` value.
        expert_weight_dtype: Optional ``--expert-weight-dtype`` value.
        aux_dtype: Optional ``--aux-dtype`` value.
        act: Optional ``--act`` value.

    Returns:
        The resolved dtypes.
    """
    argv = ["solve", "--config", "unused.json", "--max-chips", "4"]
    for flag_name, flag_val in (
        ("--weight-dtype", weight_dtype),
        ("--expert-weight-dtype", expert_weight_dtype),
        ("--aux-dtype", aux_dtype),
        ("--act-dtype", act),
    ):
        if flag_val is not None:
            argv.extend((flag_name, flag_val))
    arguments = cli.build_parser().parse_args(argv)
    return cli.resolve_dtypes_from_args(arguments, config, chip=_TPU_CHIP)


def _solve_context(fixture_name: str, spec_k: int) -> _SolveContext:
    """Build a mixed-mode solver context for one locked fixture.

    Args:
        fixture_name: Locked fixture file name.
        spec_k: Draft tokens per speculative cycle.

    Returns:
        A fresh solver context with empty floor caches.
    """
    bundle = load_locked_bundle(fixture_name)
    scenario = make_scenario("grid-invariants", isl=4096, osl=512, concurrencies=(16,))
    hbm_limit_bytes = float(_TPU_CHIP.hbm_bytes)
    return _SolveContext(
        geometry=bundle.geometry,
        dtypes=bundle.dtypes,
        chip=_TPU_CHIP,
        scenario=scenario,
        mode="mixed",
        max_chips=None,
        max_instances=None,
        hbm_reserve_gb=0.0,
        hbm_limit_b=hbm_limit_bytes,
        hbm_limit_gb=hbm_limit_bytes / UNIT_GIGA,
        effective_accept_len=1.0,
        spec_k=spec_k,
        ctx_full=scenario.isl + scenario.osl,
        ctx_mid=scenario.isl + scenario.osl // 2,
        eff_isl=scenario.isl,
        n_chunks=2,
        c_max=16,
        shared_prefix_tokens=0,
    )


def _verify_shape(context: _SolveContext, batch: int, prefill_tokens: int) -> StepShape:
    """Return the verify-step shape the mixed path prices for ``batch`` rows.

    Args:
        context: Solver context.
        batch: Decode rows.
        prefill_tokens: Prefill tokens riding in the same step.

    Returns:
        The step shape.
    """
    return StepShape(
        batch=batch,
        rows_per_seq=context.spec_k + 1,
        context=context.ctx_mid,
        state_writes=1,
        prefill_tokens=prefill_tokens,
        prefix_hit_rate=0.0,
        shared_prefix_tokens=0,
    )


def _is_close(first_value: float, second_value: float) -> bool:
    """Return whether two times agree within the relative tolerance.

    Args:
        first_value: First time in seconds.
        second_value: Second time in seconds.

    Returns:
        True when the values agree.
    """
    scale = max(abs(first_value), abs(second_value))
    return abs(first_value - second_value) <= _RELATIVE_TOLERANCE * scale


@pytest.mark.parametrize("config_name", _DTYPE_CONFIG_NAMES)
def test_dtype_flag_equal_to_config_changes_nothing(config_name: str) -> None:
    """A role flag naming the config's own format leaves every resolved field equal."""
    config = _dtype_config(config_name)
    baseline = _resolve(config)
    equal_flags = _EQUAL_FORMAT_FLAGS[config_name]
    failing = [
        flag_set
        for flag_set in (
            *({flag_name: value} for flag_name, value in equal_flags.items()),
            equal_flags,
        )
        if _resolve(config, **flag_set) != baseline
    ]
    assert not failing, f"{config_name}: flags equal to the config changed dtypes"


@pytest.mark.parametrize("config_name", _DTYPE_CONFIG_NAMES)
def test_widening_weight_flags_never_narrow_activation_mode(config_name: str) -> None:
    """Weight flags that keep or widen every role never narrow main or draft act."""
    config = _dtype_config(config_name)
    baseline = _resolve(config)
    baseline_draft = resolve_mtp_dtypes(baseline)
    failing: list[tuple[str | None, str | None, str, str]] = []
    for weight_dtype, expert_weight_dtype in itertools.product(
        _WEIGHT_FLAG_VALUES, _EXPERT_FLAG_VALUES
    ):
        if weight_dtype is None and expert_weight_dtype is None:
            continue
        resolved = _resolve(
            config, weight_dtype=weight_dtype, expert_weight_dtype=expert_weight_dtype
        )
        draft = resolve_mtp_dtypes(resolved)
        if (
            resolved.w_dense >= baseline.w_dense - _WIDTH_TOLERANCE_BYTES
            and resolved.w_expert >= baseline.w_expert - _WIDTH_TOLERANCE_BYTES
            and _ACTIVATION_RANK[resolved.act] < _ACTIVATION_RANK[baseline.act]
        ):
            failing.append((weight_dtype, expert_weight_dtype, "main", resolved.act))
        if (
            draft.w_dense >= baseline_draft.w_dense - _WIDTH_TOLERANCE_BYTES
            and draft.w_expert >= baseline_draft.w_expert - _WIDTH_TOLERANCE_BYTES
            and _ACTIVATION_RANK[draft.act] < _ACTIVATION_RANK[baseline_draft.act]
        ):
            failing.append((weight_dtype, expert_weight_dtype, "draft", draft.act))
    assert not failing, f"{config_name}: widening narrowed act: {failing}"


@pytest.mark.parametrize("config_name", _DTYPE_CONFIG_NAMES)
def test_aux_dtype_flag_never_changes_activation_mode(config_name: str) -> None:
    """The aux flag never changes the main or draft-pass activation mode."""
    config = _dtype_config(config_name)
    failing: list[tuple[str | None, str | None, str | None]] = []
    for weight_dtype, expert_weight_dtype, act in itertools.product(
        _WEIGHT_FLAG_VALUES, _EXPERT_FLAG_VALUES, _ACT_FLAG_VALUES
    ):
        modes = set()
        for aux_dtype in _WEIGHT_FLAG_VALUES:
            resolved = _resolve(
                config,
                weight_dtype=weight_dtype,
                expert_weight_dtype=expert_weight_dtype,
                aux_dtype=aux_dtype,
                act=act,
            )
            modes.add((resolved.act, resolve_mtp_dtypes(resolved).act))
        if len(modes) > 1:
            failing.append((weight_dtype, expert_weight_dtype, act))
    assert not failing, f"{config_name}: --aux-dtype changed act for {failing}"


def _narrowest_mode_for_weights(
    dense_weight_bytes: float, expert_weight_bytes: float
) -> str:
    """Return the narrowest activation mode a pair of weight widths allows.

    Args:
        dense_weight_bytes: Dense weight width in bytes per element.
        expert_weight_bytes: Expert weight width in bytes per element.

    Returns:
        ``a16`` when both are at BF16 width, ``a8`` when neither is below FP8
        width, else ``a4``.
    """
    narrowest_bytes = min(dense_weight_bytes, expert_weight_bytes)
    if narrowest_bytes >= BF16_BYTES:
        return "a16"
    if narrowest_bytes >= FP8_BYTES:
        return "a8"
    return "a4"


@pytest.mark.parametrize("config_name", _DTYPE_CONFIG_NAMES)
def test_draft_activation_mode_follows_main_mode_unless_draft_weights_need_more(
    config_name: str,
) -> None:
    """Draft act equals main act unless draft weights require a wider mode."""
    config = _dtype_config(config_name)
    modes_by_inputs: dict[tuple[str, float, float, float, float], set[str]] = {}
    failing: list[tuple[str, tuple[str | None, ...]]] = []
    for weight_dtype, expert_weight_dtype, aux_dtype, act in itertools.product(
        _WEIGHT_FLAG_VALUES, _EXPERT_FLAG_VALUES, _WEIGHT_FLAG_VALUES, _ACT_FLAG_VALUES
    ):
        flags = (weight_dtype, expert_weight_dtype, aux_dtype, act)
        resolved = _resolve(
            config,
            weight_dtype=weight_dtype,
            expert_weight_dtype=expert_weight_dtype,
            aux_dtype=aux_dtype,
            act=act,
        )
        draft = resolve_mtp_dtypes(resolved)
        inputs = (
            resolved.act,
            resolved.w_dense,
            resolved.w_expert,
            draft.w_dense,
            draft.w_expert,
        )
        modes_by_inputs.setdefault(inputs, set()).add(draft.act)
        main_required = _narrowest_mode_for_weights(resolved.w_dense, resolved.w_expert)
        draft_required = _narrowest_mode_for_weights(draft.w_dense, draft.w_expert)
        same_weights = (
            abs(draft.w_dense - resolved.w_dense) <= _WIDTH_TOLERANCE_BYTES
            and abs(draft.w_expert - resolved.w_expert) <= _WIDTH_TOLERANCE_BYTES
        )
        if same_weights and draft.act != resolved.act:
            failing.append(("same weights changed act", flags))
        if _ACTIVATION_RANK[draft.act] < _ACTIVATION_RANK[resolved.act]:
            failing.append(("narrower than main", flags))
        if (
            _ACTIVATION_RANK[draft_required] > _ACTIVATION_RANK[main_required]
            and _ACTIVATION_RANK[draft.act] < _ACTIVATION_RANK[draft_required]
        ):
            failing.append(("below draft weight requirement", flags))
    ambiguous = [inputs for inputs, modes in modes_by_inputs.items() if len(modes) > 1]
    assert not ambiguous, f"{config_name}: draft act differs for equal inputs"
    assert not failing, f"{config_name}: {failing[:8]}"


@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_step_serial_matches_decode_cycle_on_the_same_step(
    fixture_name: str, pp: int
) -> None:
    """Both PP pricing paths give the same time for one plain decode step."""
    context = _solve_context(fixture_name, spec_k=0)
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    failing = []
    for batch in _BATCHES:
        decode_s, _, _ = _eval_pp_decode_cycle(
            context, _PpDecodeQuery(topology, parallel, batch, 0)
        )
        step_s, _ = _eval_pp_step_serial(
            context,
            topology,
            parallel,
            StepShape(batch=batch, context=context.ctx_mid, shared_prefix_tokens=0),
            batch,
        )
        if not _is_close(decode_s, step_s):
            failing.append((batch, step_s / decode_s))
    assert not failing, f"{fixture_name} PP{pp}: step/decode ratios {failing}"


@pytest.mark.parametrize("spec_k", [1, 3])
@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_draft_share_is_not_negative(
    fixture_name: str, pp: int, spec_k: int
) -> None:
    """The spec cycle minus its verify-only step is never negative, unclamped."""
    context = _solve_context(fixture_name, spec_k=spec_k)
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    failing = []
    for batch in _BATCHES:
        cycle_s, _, _ = _eval_pp_decode_cycle(
            context, _PpDecodeQuery(topology, parallel, batch, 0)
        )
        verify_s, _ = _eval_pp_step_serial(
            context, topology, parallel, _verify_shape(context, batch, 0), batch
        )
        if cycle_s - verify_s < -_RELATIVE_TOLERANCE * cycle_s:
            failing.append((batch, cycle_s - verify_s))
    assert not failing, f"{fixture_name} PP{pp} k={spec_k}: negative drafts {failing}"


@pytest.mark.parametrize("spec_k", [0, 1, 3])
@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_step_time_and_rows_per_second_never_drop_as_batch_grows(
    fixture_name: str, pp: int, spec_k: int
) -> None:
    """Adding a decode row never lowers step time or rows per second."""
    context = _solve_context(fixture_name, spec_k=spec_k)
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    chunk_tokens = context.scenario.prefill_chunk
    series: dict[str, list[float]] = {
        "decode cycle": [],
        "verify step": [],
        "verify step with prefill": [],
        "mixed decode": [],
        "mixed chunk step": [],
    }
    for batch in _BATCHES:
        pp_query = _PpDecodeQuery(topology, parallel, batch, 0)
        series["decode cycle"].append(_eval_pp_decode_cycle(context, pp_query)[0])
        series["verify step"].append(
            _eval_pp_step_serial(
                context, topology, parallel, _verify_shape(context, batch, 0), batch
            )[0]
        )
        series["verify step with prefill"].append(
            _eval_pp_step_serial(
                context,
                topology,
                parallel,
                _verify_shape(context, batch, chunk_tokens),
                batch,
            )[0]
        )
        mixed = _eval_mixed_step_floors(context, topology, parallel, batch, 0.0)
        series["mixed decode"].append(mixed.decode_serial_s)
        series["mixed chunk step"].append(mixed.mix_serial_s)
    failing = []
    for name, times in series.items():
        for index in range(len(_BATCHES) - 1):
            batch, next_batch = _BATCHES[index], _BATCHES[index + 1]
            time_s, next_time_s = times[index], times[index + 1]
            if next_time_s < time_s * (1.0 - _RELATIVE_TOLERANCE):
                failing.append((name, "time", batch))
            if next_batch / next_time_s < batch / time_s * (1.0 - _RELATIVE_TOLERANCE):
                failing.append((name, "rows/s", batch))
    assert not failing, f"{fixture_name} PP{pp} k={spec_k}: drops at {failing}"


@pytest.mark.parametrize("spec_k", [0, 3])
@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_hard_cycle_never_exceeds_serial_cycle(
    fixture_name: str, pp: int, spec_k: int
) -> None:
    """The PP decode lower bound never exceeds its serial estimate."""
    context = _solve_context(fixture_name, spec_k=spec_k)
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    failing = []
    for batch in _BATCHES:
        serial_s, hard_s, _ = _eval_pp_decode_cycle(
            context, _PpDecodeQuery(topology, parallel, batch, 0), need_hard_floor=True
        )
        if hard_s > serial_s * (1.0 + _RELATIVE_TOLERANCE):
            failing.append((batch, hard_s, serial_s))
    assert not failing, f"{fixture_name} PP{pp} k={spec_k}: bound above estimate"


@pytest.mark.parametrize("spec_k", [0, 3])
@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_pp_returned_binding_belongs_to_returned_time(
    fixture_name: str, pp: int, spec_k: int
) -> None:
    """Each returned binding labels the alternative whose time is returned."""
    context = _solve_context(fixture_name, spec_k=spec_k)
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    full_parallel = replace(parallel, pp=1)
    failing = []
    for batch in _BATCHES[: pp - 1]:
        stage_floor = _eval_decode_floor(context, topology, parallel, 1, 0)
        traversal_floor = _eval_decode_floor(context, topology, full_parallel, 1, 0)
        _, _, binding = _eval_pp_decode_cycle(
            context, _PpDecodeQuery(topology, parallel, batch, 0)
        )
        expected = (
            traversal_floor.binding
            if traversal_floor.serial_estimate_s > batch * stage_floor.serial_estimate_s
            else stage_floor.binding
        )
        if binding != expected:
            failing.append(("decode cycle", batch, binding, expected))
        one_row_shape = _verify_shape(context, 1, 0)
        stage_step = _eval_cached_step_floor(context, topology, parallel, one_row_shape)
        traversal_step = _eval_cached_step_floor(
            context, topology, full_parallel, one_row_shape
        )
        _, step_binding = _eval_pp_step_serial(
            context, topology, parallel, _verify_shape(context, batch, 0), batch
        )
        expected_step = (
            traversal_step.binding
            if traversal_step.serial_estimate_s > batch * stage_step.serial_estimate_s
            else stage_step.binding
        )
        if step_binding != expected_step:
            failing.append(("verify step", batch, step_binding, expected_step))
    for batch, hit_rate in itertools.product(_BATCHES[1:], _MIXED_HIT_RATES):
        mixed = _eval_mixed_step_floors(context, topology, parallel, batch, hit_rate)
        shared_tokens = round(hit_rate * context.scenario.isl)
        previous_s, _, previous_binding = _eval_pp_decode_cycle(
            context, _PpDecodeQuery(topology, parallel, batch - 1, shared_tokens)
        )
        chunk_floor = _eval_pure_chunk_step_floor(context, topology, parallel, hit_rate)
        if _is_close(mixed.mix_serial_s, previous_s + chunk_floor.serial_estimate_s):
            expected = (
                previous_binding
                if previous_s >= chunk_floor.serial_estimate_s
                else chunk_floor.binding
            )
            if mixed.mix_binding != expected:
                failing.append(("mixed", batch, mixed.mix_binding, expected))
    assert not failing, f"{fixture_name} PP{pp} k={spec_k}: {failing}"


def _mixed_context_with_hit(fixture_name: str, hit_rate: float) -> _SolveContext:
    """Build a mixed-mode solver context whose scenario has a prefix hit rate.

    Args:
        fixture_name: Locked fixture file name.
        hit_rate: Scenario prefix hit rate.

    Returns:
        A fresh solver context with empty floor caches.
    """
    context = _solve_context(fixture_name, spec_k=0)
    scenario = replace(context.scenario, prefix_hit_rate=hit_rate)
    uncached_tokens = max(1, math.ceil((1.0 - hit_rate) * scenario.isl))
    return replace(
        context,
        scenario=scenario,
        eff_isl=uncached_tokens,
        n_chunks=max(1, math.ceil(uncached_tokens / scenario.prefill_chunk)),
        shared_prefix_tokens=round(hit_rate * scenario.isl),
    )


@pytest.mark.parametrize("osl", [512, 8, 1])
@pytest.mark.parametrize("pp", sorted(_PIPELINE_LAYOUTS))
@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_mixed_ttft_never_drops_as_resident_batch_grows(
    fixture_name: str, pp: int, osl: int
) -> None:
    """Check in-server TTFT keeps the pipeline fill at every resident batch.

    512 output tokens keep the chunks inside the decode steps; 8 output tokens
    overflow them, so every decode step carries a chunk from batch 2 on; 1
    output token leaves no decode step at all.
    """
    context = _solve_context(fixture_name, spec_k=0)
    context = replace(context, scenario=replace(context.scenario, osl=osl))
    topology_name, parallel = _PIPELINE_LAYOUTS[pp]
    topology = TOPOLOGIES[topology_name]
    failing: list[tuple[float, int, float, float]] = []
    for hit_rate in _MIXED_HIT_RATES:
        previous_ttft_s = 0.0
        for batch in _BATCHES:
            timings = _solve_mixed_cycle_timings(
                context, topology, parallel, batch, hit_rate
            )
            if timings.ttft_own_s < previous_ttft_s * (1.0 - _RELATIVE_TOLERANCE):
                failing.append((hit_rate, batch, previous_ttft_s, timings.ttft_own_s))
            previous_ttft_s = timings.ttft_own_s
    assert not failing, f"{fixture_name} PP{pp}: {failing}"


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_chunk_steps_charge_exactly_the_uncached_prompt(fixture_name: str) -> None:
    """Check a chunk step depends on the chunk count, not on the chunk cap.

    Two chunk caps that split one prompt into the same number of steps must
    give the same step: each step carries 1 / n of the uncached tokens. A
    step that charged a full chunk would grow with the cap instead.
    """
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    failing: list[tuple[int, int, int, float, float]] = []
    chunks_per_prompt = 2
    for isl, caps in ((2049, (1025, 2048)), (4096, (2048, 3000)), (8193, (4097, 8000))):
        floors = []
        for prefill_chunk in caps:
            assert math.ceil(isl / prefill_chunk) == chunks_per_prompt
            context = _solve_context(fixture_name, spec_k=0)
            context = replace(
                context,
                scenario=replace(
                    context.scenario, isl=isl, prefill_chunk=prefill_chunk
                ),
            )
            floors.append(_eval_pure_chunk_step_floor(context, topology, parallel, 0.0))
        if not _is_close(floors[0].serial_estimate_s, floors[1].serial_estimate_s):
            failing.append(
                (
                    isl,
                    *caps,
                    floors[0].serial_estimate_s,
                    floors[1].serial_estimate_s,
                )
            )
    assert not failing, f"{fixture_name}: {failing}"


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_chunked_prefill_time_never_rises_with_hit_rate(fixture_name: str) -> None:
    """Check a higher hit rate never makes one request's chunk steps slower."""
    context = _solve_context(fixture_name, spec_k=0)
    topology = TOPOLOGIES["2x2x1"]
    parallel = Parallel(tp=8, ep=8, moe="ep")
    previous_s = math.inf
    failing: list[tuple[float, float, float]] = []
    for hit_rate in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 0.9):
        uncached_tokens = max(1, math.ceil((1.0 - hit_rate) * context.scenario.isl))
        n_chunks = max(1, math.ceil(uncached_tokens / context.scenario.prefill_chunk))
        chunk_floor = _eval_pure_chunk_step_floor(context, topology, parallel, hit_rate)
        total_s = n_chunks * chunk_floor.serial_estimate_s
        if total_s > previous_s * (1.0 + _RELATIVE_TOLERANCE):
            failing.append((hit_rate, previous_s, total_s))
        previous_s = total_s
    assert not failing, f"{fixture_name}: {failing}"


@pytest.mark.parametrize("fixture_name", LOCKED_FIXTURE_FILES)
def test_clamped_prefill_floor_is_continuous_in_hit_rate(fixture_name: str) -> None:
    """Check the prefill TTFT floor does not jump when the hit rate is clamped."""
    hit_rate = 0.9
    context = _mixed_context_with_hit(fixture_name, hit_rate)
    options, _ = _find_prefill_options(
        replace(context, mode="disagg"), [TOPOLOGIES["2x2x1"]]
    )
    assert options
    failing: list[tuple[str, float, float]] = []
    for option in options:
        _, clamped_floor_ms, _, _ = _resolve_effective_prefill(
            context, option, hit_rate - 1e-7, {}
        )
        if abs(clamped_floor_ms - option.floor_ttft_ms) > 1e-4 * option.floor_ttft_ms:
            failing.append(
                (str(option.parallel), option.floor_ttft_ms, clamped_floor_ms)
            )
    assert not failing, f"{fixture_name}: {failing}"


def _pool_plan_key(pool: PoolMeshPlan) -> tuple[object, ...]:
    """Return every field that tells two pools of one plan apart.

    Args:
        pool: Pool mesh plan.

    Returns:
        Instances, topology, all parallel axes, KV split, residual mode, and
        MoE dispatch.
    """
    return (
        pool.instances,
        pool.topology,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.kv_split,
        pool.residual,
        pool.moe_dispatch,
    )


def _pool_key(record: PoolFloorRecord) -> tuple[object, ...]:
    """Return the structural identity of one pool record.

    Args:
        record: Pool floor record.

    Returns:
        Every field that tells two pools of one plan apart.
    """
    return _pool_plan_key(record.pool)


def _solve_pairs(
    think_time_s: float, concurrencies: tuple[int, ...], osl: int = 1024
) -> ServingPlan:
    """Solve a small disaggregated plan with pairs on one Qwen3.5 FP8 slice.

    Args:
        think_time_s: Client think time.
        concurrencies: Client counts to evaluate.
        osl: Output tokens per request.

    Returns:
        The serving plan.
    """
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario(
        "grid-pairs",
        isl=8192,
        osl=osl,
        think_time_s=think_time_s,
        concurrencies=concurrencies,
    )
    return solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="disagg",
            max_chips=8,
            max_instances=4,
            topologies=(TOPOLOGIES["2x2x1"],),
            include_pairs=True,
            compute_crossovers=False,
        ),
    )


@pytest.mark.parametrize(("osl", "think_time_s"), [(1024, 0.0), (64, 0.0), (1024, 1.0)])
def test_pair_tpot_never_drops_as_concurrency_grows(
    osl: int, think_time_s: float
) -> None:
    """Check one pair layout's TPOT is non-decreasing in client count.

    Short outputs and think time make the client loop, not prefill, bind
    the pair, which is where a skipped decode-occupancy pass shows up.
    """
    concurrencies = (1, 2, 3, 4, 6, 8)
    plan = _solve_pairs(think_time_s, concurrencies, osl)
    tpot_by_layout: dict[tuple[object, ...], dict[int, float]] = {}
    for point in plan.candidates:
        assert point.prefill_pool is not None
        layout = (
            _pool_plan_key(point.prefill_pool),
            _pool_plan_key(point.decode_pool),
        )
        assert point.concurrency not in tpot_by_layout.get(layout, {})
        tpot_by_layout.setdefault(layout, {})[point.concurrency] = point.est_tpot_ms
    failing: list[tuple[tuple[object, ...], int, float, float]] = []
    for layout, tpot_by_c in tpot_by_layout.items():
        previous_tpot_ms = 0.0
        for concurrency in sorted(tpot_by_c):
            tpot_ms = tpot_by_c[concurrency]
            if tpot_ms < previous_tpot_ms * (1.0 - 1e-9):
                failing.append((layout, concurrency, previous_tpot_ms, tpot_ms))
            previous_tpot_ms = tpot_ms
    assert tpot_by_layout
    assert not failing, failing


def test_decode_pool_tpot_never_rises_with_think_time() -> None:
    """Check decode pool records price active clients, as pairs do.

    Think time never raises a decode pool's TPOT, and a long think time must
    lower it for some layout, since fewer clients are active.
    """
    concurrencies = (12,)
    plan_busy = _solve_pairs(0.0, concurrencies)
    plan_thinking = _solve_pairs(1.0, concurrencies)
    plan_idle = _solve_pairs(10.0, concurrencies)
    busy_tpot = {_pool_key(record): record.tpot_ms for record in plan_busy.decode_pools}
    failing: list[tuple[tuple[object, ...], float, float]] = []
    for record in plan_thinking.decode_pools:
        busy_tpot_ms = busy_tpot.get(_pool_key(record))
        if busy_tpot_ms is None or record.tpot_ms is None:
            continue
        if record.tpot_ms > busy_tpot_ms * (1.0 + 1e-9):
            failing.append((_pool_key(record), busy_tpot_ms, record.tpot_ms))
    assert busy_tpot
    assert not failing, failing
    assert any(
        record.tpot_ms is not None
        and _pool_key(record) in busy_tpot
        and record.tpot_ms < busy_tpot[_pool_key(record)] * (1.0 - 1e-9)
        for record in plan_idle.decode_pools
    )


@pytest.mark.parametrize(
    "extra_flags",
    [
        ["--mode", "mixed", "--pairs"],
        ["--mode", "auto", "--pairs", "--max-instances", "1"],
        ["--mode", "disagg", "--pairs", "--max-instances", "1"],
        ["--mode", "disagg", "--max-instances", "4"],
    ],
)
def test_flags_that_cannot_act_are_rejected_in_every_mode(
    extra_flags: list[str],
) -> None:
    """Check pair-only flags are rejected the same way in every mode."""
    config_path = str(FIXTURES_DIR / "qwen3_5_397b_fp8.json")
    argv = [
        "solve",
        "--no-crossover",
        "--config",
        config_path,
        "--example-scenario",
        "chat-8k1k",
        "--max-chips",
        "4",
        *extra_flags,
    ]
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == _PARSER_ERROR_EXIT_CODE


@pytest.mark.parametrize("mode", ["auto", "disagg"])
def test_dropped_pairs_warn_in_every_pair_mode(mode: str) -> None:
    """Check pairs dropped by the chip budget warn in auto and disagg modes."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario("grid-budget", isl=8192, osl=1024, concurrencies=(4,))
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode=mode,
            max_chips=4,
            topologies=(TOPOLOGIES["2x2x1"],),
            include_pairs=True,
            compute_crossovers=False,
        ),
    )
    assert not any(point.mode == "disagg" for point in plan.candidates)
    assert any(
        warning.startswith("NO_DISAGG_PAIR_FITS_BUDGET") for warning in plan.warnings
    )


@pytest.mark.parametrize(
    "kv_scheme",
    ["fp8", "float8_e4m3fn", "fp8_e4m3", "e4m3", "float8_e5m2", "e5m2"],
)
def test_fp8_kv_scheme_label_does_not_depend_on_spelling(kv_scheme: str) -> None:
    """Check string and Mapping FP8 KV schemes give one label and no flag diff."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    labels: list[str] = []
    for raw_scheme in (kv_scheme, {"type": kv_scheme}):
        variant = dict(config)
        quant_config = dict(variant.get("quantization_config") or {})
        quant_config["kv_cache_scheme"] = raw_scheme
        variant["quantization_config"] = quant_config
        dtypes = dtypes_from_hf_config(variant, chip=_TPU_CHIP)
        assert dtypes.kv == pytest.approx(FP8_BYTES)
        labels.append(dtypes.kv_dtype)
        arguments = cli.build_parser().parse_args(
            [
                "solve",
                "--config",
                "unused.json",
                "--max-chips",
                "4",
                "--kv-dtype",
                "fp8",
            ]
        )
        flagged = cli.resolve_dtypes_from_args(arguments, variant, chip=_TPU_CHIP)
        assert not [
            diff for diff in flagged.hf_config_diffs if diff.field.startswith("kv")
        ]
    assert labels[0] == labels[1]


@pytest.mark.parametrize(
    ("mode", "extra_flags", "expected_lines"),
    [
        ("auto", (), ("# Recommended: auto", "# Recommended: mixed")),
        ("disagg", ("--pairs",), ("pool rows omitted because pairs are shown",)),
        ("mixed", (), ("# Recommended: mixed",)),
        ("mixed", ("--ttft-slo-ms", "0.01"), ("# Recommended: none",)),
        ("mixed", ("--accept-len", "3"), (", spec_k=2",)),
    ],
)
def test_text_output_prints_recommended_and_hbm_setting(
    capsys: pytest.CaptureFixture[str],
    mode: str,
    extra_flags: tuple[str, ...],
    expected_lines: tuple[str, ...],
) -> None:
    """Check text output carries the fields JSON carries for the chosen plan.

    Each case must print the HBM setting line and a recommended line, and at
    least one of its expected fragments: the chosen mode, the omitted-pool
    note with pairs, ``none`` for an unreachable TTFT SLO, or the active
    ``spec_k`` when the accept length implies draft tokens.
    """
    argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(FIXTURES_DIR / "qwen3_5_397b_fp8.json"),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        mode,
        "--max-chips",
        "8",
        "--concurrency",
        "4",
        "--hbm-utilization",
        "0.9",
        "--top-k",
        "1",
        *extra_flags,
    ]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert ", act=" in text
    assert "# Settings: hbm_utilization=0.9, hbm_reserve_gb=" in text
    assert "# Recommended: " in text
    assert any(fragment in text for fragment in expected_lines), text


_MTP_LAYER_COUNT = 60
_MTP_SCOPE_CASES: tuple[tuple[str, str], ...] = (
    ("mtp", "whole"),
    ("mtp.layers.0*", "whole"),
    ("model.layers.60.*", "whole"),
    ("mtp.layers.0.mlp", "mlp"),
    ("mtp.mlp", "mlp"),
    ("model.layers.60.mlp", "mlp"),
    ("mtp.layers.0.mlp.experts", "experts"),
    ("mtp.layers.0.mlp.experts.*", "experts"),
    ("mtp.layers.0.mlp.shared_expert", "none"),
    ("model.layers.10.mlp", "none"),
)
_NVFP4_FIXTURES: tuple[str, ...] = ("qwen3_5_397b_nvfp4.json", "glm_5_2_nvfp4.json")


@pytest.mark.parametrize(("entry", "expected_scope"), _MTP_SCOPE_CASES)
def test_mtp_ignore_scope_separates_whole_mlp_and_experts(
    entry: str, expected_scope: str
) -> None:
    """Check an ignore entry for the MTP MLP keeps its shared expert too."""
    assert _mtp_ignore_scope(entry, _MTP_LAYER_COUNT) == expected_scope


def _with_mtp_ignore(fixture_name: str, mtp_entry: str) -> dict[str, object]:
    """Return a fixture config whose only MTP ignore entry is ``mtp_entry``.

    Args:
        fixture_name: Locked NVFP4 fixture file name.
        mtp_entry: Ignore pattern for the MTP block.

    Returns:
        A config copy with every other MTP ignore entry removed.
    """
    config = dict(load_locked_config(fixture_name))
    quant_config = dict(config["quantization_config"])
    num_layers = int(config.get("text_config", config)["num_hidden_layers"])
    kept = [
        entry
        for entry in quant_config["ignore"]
        if _mtp_ignore_scope(entry, num_layers) == "none"
    ]
    quant_config["ignore"] = [*kept, mtp_entry]
    config["quantization_config"] = quant_config
    return config


def _mtp_weight_bytes(config: dict[str, object], dtypes: Dtypes) -> float:
    """Return per-core MTP weight bytes for one config on TP8 x EP8.

    Args:
        config: HuggingFace config dict.
        dtypes: Resolved dtypes.

    Returns:
        MTP weight bytes per core.
    """
    geometry = from_hf_config(config)
    parallel = Parallel(tp=8, ep=8, moe="ep")
    return _compute_w_mtp(
        geometry, dtypes, parallel, compute_w_ffn(geometry, dtypes, parallel)
    )


@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_mtp_mlp_ignore_prices_shared_expert_at_checkpoint_width(
    fixture_name: str,
) -> None:
    """Check scope order whole >= mlp > experts in MTP bytes on NVFP4 dense weights.

    The fixtures keep dense weights at BF16, where the shared expert costs the
    same under every scope, so the dense width is set to NVFP4 to make the
    shared expert's checkpoint width visible.
    """
    mtp_bytes: dict[str, float] = {}
    for entry in ("mtp", "mtp.layers.0.mlp", "mtp.layers.0.mlp.experts"):
        config = _with_mtp_ignore(fixture_name, entry)
        nvfp4_dense = replace(
            _resolve(config), w_dense=EXPERT_DTYPE_BYTES["nvfp4"], w_dense_dtype="nvfp4"
        )
        mtp_bytes[entry] = _mtp_weight_bytes(config, nvfp4_dense)
    assert mtp_bytes["mtp"] >= mtp_bytes["mtp.layers.0.mlp"]
    assert mtp_bytes["mtp.layers.0.mlp"] > mtp_bytes["mtp.layers.0.mlp.experts"]


def _draft_pass_totals(fixture_name: str, mtp_entry: str) -> tuple[float, float, float]:
    """Return draft-pass HBM bytes, envelope bytes, and BF16 FLOPs on NVFP4 dense.

    Args:
        fixture_name: Locked NVFP4 fixture file name.
        mtp_entry: Ignore pattern for the MTP block.

    Returns:
        (hbm_bytes, hbm_bytes_envelope, bf16_flops) summed over modules of one
        prefill pass priced with the draft dtypes.
    """
    config = _with_mtp_ignore(fixture_name, mtp_entry)
    nvfp4_dense = replace(
        _resolve(config), w_dense=EXPERT_DTYPE_BYTES["nvfp4"], w_dense_dtype="nvfp4"
    )
    modules = pass_costs(
        from_hf_config(config),
        Parallel(tp=8, ep=8, moe="ep"),
        StepShape(
            batch=0, rows_per_seq=0, context=0, state_writes=0, prefill_tokens=2048
        ),
        resolve_mtp_dtypes(nvfp4_dense),
        chip=_TPU_CHIP,
    )
    return (
        sum(module.hbm_bytes for module in modules),
        sum(
            module.hbm_bytes
            if module.hbm_bytes_envelope is None
            else module.hbm_bytes_envelope
            for module in modules
        ),
        sum(module.bf16_flops for module in modules),
    )


@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_mtp_mlp_scope_prices_shared_expert_in_draft_pass_costs(
    fixture_name: str,
) -> None:
    """Check the draft pass prices the MLP-scope shared expert at BF16.

    With NVFP4 dense weights, keeping the MTP MLP (shared expert included) at
    BF16 must cost more HBM bytes, more envelope bytes, and more BF16 FLOPs
    than keeping only the routed experts at BF16.
    """
    mlp_scope = _draft_pass_totals(fixture_name, "mtp.layers.0.mlp")
    experts_scope = _draft_pass_totals(fixture_name, "mtp.layers.0.mlp.experts")
    for mlp_value, experts_value in zip(mlp_scope, experts_scope, strict=True):
        assert mlp_value > experts_value


@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_weight_flag_width_guards_mtp_shared_expert(fixture_name: str) -> None:
    """Check --weight-dtype never narrows a BF16 MTP shared expert.

    Under an MLP ignore entry, a narrower dense flag keeps the MTP shared
    expert at BF16, and a BF16 flag lets it follow the main dense weights.
    """
    config = _with_mtp_ignore(fixture_name, "mtp.layers.0.mlp")
    narrower = _resolve(config, weight_dtype="fp8")
    assert narrower.w_mtp_ffn_dense == pytest.approx(BF16_BYTES)
    assert resolve_mtp_dtypes(narrower).w_ffn_dense == pytest.approx(BF16_BYTES)
    as_wide = _resolve(config, weight_dtype="bf16")
    assert as_wide.w_mtp_ffn_dense is None
    assert as_wide.w_mtp_ffn_dense_dtype is None


@pytest.mark.parametrize(
    "mtp_entry", ["mtp", "mtp.layers.0.mlp", "mtp.layers.0.mlp.experts"]
)
@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_wider_expert_flag_never_shrinks_mtp_weights(
    fixture_name: str, mtp_entry: str
) -> None:
    """Check MTP bytes are non-decreasing in the expert flag width."""
    config = _with_mtp_ignore(fixture_name, mtp_entry)
    flags_by_width = sorted(EXPERT_DTYPE_BYTES, key=EXPERT_DTYPE_BYTES.__getitem__)
    previous_bytes = 0.0
    failing: list[tuple[str, float, float]] = []
    for expert_flag in flags_by_width:
        mtp_bytes = _mtp_weight_bytes(
            config, _resolve(config, expert_weight_dtype=expert_flag)
        )
        if mtp_bytes < previous_bytes * (1.0 - _RELATIVE_TOLERANCE):
            failing.append((expert_flag, previous_bytes, mtp_bytes))
        previous_bytes = max(previous_bytes, mtp_bytes)
    assert not failing, f"{fixture_name} {mtp_entry}: {failing}"


@pytest.mark.parametrize(
    "mtp_entry", ["mtp", "mtp.layers.0.mlp", "mtp.layers.0.mlp.experts"]
)
@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_narrower_expert_flag_keeps_mtp_roles_and_labels(
    fixture_name: str, mtp_entry: str
) -> None:
    """Check a narrower expert flag splits MTP roles without moving any of them.

    ``--expert-weight-dtype fp8`` is narrower than the BF16 MTP ignore width,
    so after the per-role split every draft width and label must match the
    unflagged draft dtypes.
    """
    config = _with_mtp_ignore(fixture_name, mtp_entry)
    unflagged = resolve_mtp_dtypes(_resolve(config))
    flagged = resolve_mtp_dtypes(_resolve(config, expert_weight_dtype="fp8"))
    for field_name in (
        "w_dense",
        "w_expert",
        "w_aux",
        "w_ffn_dense",
        "w_dense_dtype",
        "w_expert_dtype",
        "w_aux_dtype",
    ):
        assert getattr(flagged, field_name) == getattr(unflagged, field_name), (
            field_name
        )


def _fp8_config_with_quantized_head() -> dict[str, object]:
    """Return the Qwen3.5 FP8 fixture with the LM head quantized.

    Returns:
        A config copy whose ``lm_head`` is no longer kept unquantized.
    """
    config = dict(load_locked_config("qwen3_5_397b_fp8.json"))
    quant_config = dict(config["quantization_config"])
    quant_config["modules_to_not_convert"] = [
        entry for entry in quant_config["modules_to_not_convert"] if entry != "lm_head"
    ]
    quant_config["quantize_lm_head"] = True
    config["quantization_config"] = quant_config
    return config


def _fp8_config_with_quantized_router_and_conv() -> dict[str, object]:
    """Return the Qwen3.5 FP8 fixture with the router and conv quantized.

    Returns:
        A config copy that sets ``quantize_router`` and ``quantize_conv``.
    """
    config = dict(load_locked_config("qwen3_5_397b_fp8.json"))
    quant_config = dict(config["quantization_config"])
    quant_config["quantize_router"] = True
    quant_config["quantize_conv"] = True
    config["quantization_config"] = quant_config
    return config


@pytest.mark.parametrize("weight_flag", sorted(WEIGHT_DTYPE_BYTES))
def test_weight_flag_moves_roles_tied_to_dense(weight_flag: str) -> None:
    """Check the dense flag moves every role the checkpoint ties to dense."""
    cases = (
        (_fp8_config_with_quantized_head(), ("lm_head",)),
        (_fp8_config_with_quantized_router_and_conv(), ("router", "conv")),
    )
    for config, tied_roles in cases:
        baseline = _resolve(config)
        flagged = _resolve(config, weight_dtype=weight_flag)
        for role in tied_roles:
            assert role in baseline.tied_to_dense
            assert getattr(baseline, role) == pytest.approx(baseline.w_dense), role
            assert getattr(flagged, role) == pytest.approx(flagged.w_dense), role
    untied = load_locked_config("qwen3_5_397b_fp8.json")
    untied_baseline = _resolve(untied)
    untied_flagged = _resolve(untied, weight_dtype=weight_flag)
    for role in ("router", "conv"):
        assert role not in untied_baseline.tied_to_dense
        assert getattr(untied_flagged, role) == pytest.approx(
            getattr(untied_baseline, role)
        )


def test_untied_lm_head_ignores_weight_flag() -> None:
    """Check an LM head kept unquantized by the checkpoint keeps its width."""
    config = load_locked_config("qwen3_5_397b_fp8.json")
    baseline = _resolve(config)
    assert "lm_head" not in baseline.tied_to_dense
    for weight_flag in sorted(WEIGHT_DTYPE_BYTES):
        flagged = _resolve(config, weight_dtype=weight_flag)
        assert flagged.lm_head == pytest.approx(baseline.lm_head)


def _dense_fp8_config(*, quantized: bool) -> dict[str, object]:
    """Return a dense (no routed experts) Llama-style config.

    Args:
        quantized: Whether to add an FP8 quantization config.

    Returns:
        A HuggingFace config dict accepted by ``dtypes_from_hf_config``.
    """
    config: dict[str, object] = {
        "model_type": "llama",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 8,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "torch_dtype": "bfloat16",
    }
    if quantized:
        config["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
        }
    return config


@pytest.mark.parametrize(
    ("weight_flag", "expert_flag"),
    list(itertools.product(_WEIGHT_FLAG_VALUES, _EXPERT_FLAG_VALUES)),
)
def test_dense_model_activation_ignores_expert_role(
    weight_flag: str | None, expert_flag: str | None
) -> None:
    """Check a model without routed experts takes act from dense weights only."""
    quantized = _dense_fp8_config(quantized=True)
    with_expert_flag = _resolve(
        quantized, weight_dtype=weight_flag, expert_weight_dtype=expert_flag
    )
    without_expert_flag = _resolve(quantized, weight_dtype=weight_flag)
    assert with_expert_flag.act == without_expert_flag.act
    if weight_flag in ("bf16", "fp16"):
        unquantized = _resolve(_dense_fp8_config(quantized=False))
        assert with_expert_flag.act == unquantized.act


def _mixed_layout_key(point: ParetoPoint) -> tuple[object, ...]:
    """Return the structural identity of one mixed candidate.

    Args:
        point: Mixed candidate.

    Returns:
        Topology, axes, and residual mode of the pool.
    """
    pool = point.decode_pool
    return (pool.topology, pool.tp, pool.dp, pool.ep, pool.pp, pool.pcp, pool.residual)


def test_mixed_rate_and_latency_hold_past_the_knee() -> None:
    """Check mixed rate never drops, and TTFT and TPOT never fall, as c grows.

    With an 8k prompt in 2k chunks and 64 output tokens, the knee batch is
    16, so concurrency 256 on 4 chips runs well past it. A lower HBM share
    keeps the operating-batch scan short.
    """
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    concurrencies = (16, 64, 256)
    scenario = make_scenario(
        "grid-knee",
        isl=8192,
        osl=64,
        prefix_hit_rate=0.0,
        concurrencies=concurrencies,
        prefill_chunk=2048,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x1"],),
            hbm_utilization=0.8,
            compute_crossovers=False,
        ),
    )
    by_layout: dict[tuple[object, ...], dict[int, ParetoPoint]] = {}
    for point in plan.candidates:
        by_layout.setdefault(_mixed_layout_key(point), {})[point.concurrency] = point
    failing: list[tuple[tuple[object, ...], int, str]] = []
    for layout, points in by_layout.items():
        ordered = [points[c] for c in sorted(points)]
        for previous, current in itertools.pairwise(ordered):
            if current.request_rate_qps < previous.request_rate_qps * (1.0 - 1e-9):
                failing.append((layout, current.concurrency, "rate"))
            if current.est_ttft_ms < previous.est_ttft_ms * (1.0 - 1e-9):
                failing.append((layout, current.concurrency, "ttft"))
            if current.est_tpot_ms < previous.est_tpot_ms * (1.0 - 1e-9):
                failing.append((layout, current.concurrency, "tpot"))
    assert by_layout
    assert not failing, failing


def _prefill_layout_key(record: PoolFloorRecord) -> tuple[object, ...]:
    """Return the structural identity and concurrency of one prefill row.

    Args:
        record: Prefill pool record.

    Returns:
        Concurrency, topology, axes, and residual mode.
    """
    pool = record.pool
    return (
        record.concurrency,
        pool.topology,
        pool.tp,
        pool.dp,
        pool.ep,
        pool.pp,
        pool.pcp,
        pool.residual,
    )


def test_prefill_ttft_never_rises_with_kv_offload() -> None:
    """Check more KV offload, hence a higher hit rate, never slows prefill.

    The GLM-5.2 FP8 coding-agent prompt clamps its hit rate by working set;
    offload raises it and can drop a chunk. Every prefill row, including the
    PP > 1 rows, must keep TTFT non-increasing and rate non-decreasing.
    """
    bundle = load_locked_bundle("glm_5_2_fp8.json")
    rows_by_offload: dict[float, dict[tuple[object, ...], PoolFloorRecord]] = {}
    for offload_gb in (0.0, 64.0, 1024.0):
        scenario = replace(
            build_example_scenario(
                "coding-agent", overrides=ScenarioOverrides(concurrencies=(128,))
            ),
            kv_offload_gb=offload_gb,
        )
        plan = solve_serving_plan(
            bundle.geometry,
            bundle.dtypes,
            _TPU_CHIP,
            scenario,
            SolveOptions(
                mode="disagg",
                topologies=(TOPOLOGIES["2x2x2"],),
                compute_crossovers=False,
            ),
        )
        rows_by_offload[offload_gb] = {
            _prefill_layout_key(record): record for record in plan.prefill_pools
        }
    assert any(key[5] > 1 for key in rows_by_offload[0.0])
    failing: list[tuple[tuple[object, ...], float, str]] = []
    for lower, higher in itertools.pairwise(sorted(rows_by_offload)):
        for key, low_row in rows_by_offload[lower].items():
            high_row = rows_by_offload[higher].get(key)
            if high_row is None or low_row.ttft_ms is None or high_row.ttft_ms is None:
                continue
            if high_row.ttft_ms > low_row.ttft_ms * (1.0 + 1e-9):
                failing.append((key, higher, "ttft"))
            if high_row.request_rate_per_instance < (
                low_row.request_rate_per_instance * (1.0 - 1e-9)
            ):
                failing.append((key, higher, "rate"))
    assert not failing, failing


_BOUNDARY_PROMPT_LENGTHS: tuple[int, ...] = (2049, 4097, 8193)


def _prefill_rows(
    fixture_name: str, isl: int, hit_rate: float
) -> dict[tuple[object, ...], PoolFloorRecord]:
    """Solve disagg prefill pools on 2x2x2 and index them by layout.

    Args:
        fixture_name: Locked fixture file name.
        isl: Prompt length in tokens.
        hit_rate: Scenario prefix hit rate.

    Returns:
        Prefill pool records keyed by axes and residual mode.
    """
    bundle = load_locked_bundle(fixture_name)
    scenario = make_scenario(
        "grid-prefill", isl=isl, osl=64, prefix_hit_rate=hit_rate, concurrencies=(1,)
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="disagg",
            topologies=(TOPOLOGIES["2x2x2"],),
            compute_crossovers=False,
        ),
    )
    return {_pool_key(record): record for record in plan.prefill_pools}


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"])
def test_disagg_prefill_never_slows_with_fewer_uncached_tokens(
    fixture_name: str,
) -> None:
    """Check disagg prefill TTFT and rate are monotone in the uncached prompt.

    One token below a chunk multiple, or a higher hit rate, must never raise
    a prefill row's TTFT or lower its rate, and its floor never exceeds its
    TTFT. The 2x2x2 slice includes PP > 1 prefill layouts.
    """
    sweeps = [
        (
            _prefill_rows(fixture_name, isl, 0.0),
            _prefill_rows(fixture_name, isl - 1, 0.0),
        )
        for isl in _BOUNDARY_PROMPT_LENGTHS
    ]
    hit_rows = [_prefill_rows(fixture_name, 8192, hit) for hit in (0.0, 0.5, 0.9)]
    sweeps += list(itertools.pairwise(hit_rows))
    pp_field = 5
    assert any(key[pp_field] > 1 for key in sweeps[0][0])
    failing: list[tuple[int, tuple[object, ...], str]] = []
    for index, (more_rows, fewer_rows) in enumerate(sweeps):
        for key, more in more_rows.items():
            fewer = fewer_rows.get(key)
            if fewer is None or more.ttft_ms is None or fewer.ttft_ms is None:
                continue
            assert fewer.ttft_floor_ms is not None
            assert fewer.ttft_floor_ms <= fewer.ttft_ms * (1.0 + _RELATIVE_TOLERANCE)
            if fewer.ttft_ms > more.ttft_ms * (1.0 + _RELATIVE_TOLERANCE):
                failing.append((index, key, "ttft"))
            rate_dropped = fewer.request_rate_per_instance < (
                more.request_rate_per_instance * (1.0 - _RELATIVE_TOLERANCE)
            )
            if key[pp_field] > 1:
                ttft_improved = fewer.ttft_ms < (
                    more.ttft_ms * (1.0 - _RELATIVE_TOLERANCE)
                )
                if rate_dropped and not ttft_improved:
                    failing.append((index, key, "pareto_dominated"))
            elif rate_dropped:
                failing.append((index, key, "rate"))
    assert not failing, failing


@pytest.mark.parametrize(
    ("mode", "expected_exit"), [("auto", 0), ("mixed", 0), ("disagg", 2)]
)
def test_chunk_budget_flag_applies_only_where_prefill_is_chunked(
    capsys: pytest.CaptureFixture[str], mode: str, expected_exit: int
) -> None:
    """Check --max-num-batched-tokens is rejected only under --mode disagg."""
    argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(FIXTURES_DIR / "qwen3_5_397b_fp8.json"),
        "--example-scenario",
        "chat-8k1k",
        "--mode",
        mode,
        "--max-chips",
        "4",
        "--concurrency",
        "4",
        "--top-k",
        "1",
        "--max-num-batched-tokens",
        "512",
    ]
    if expected_exit == _PARSER_ERROR_EXIT_CODE:
        with pytest.raises(SystemExit) as exit_info:
            cli.main(argv)
        assert exit_info.value.code == expected_exit
    else:
        assert cli.main(argv) == expected_exit
    capsys.readouterr()


def _pair_plan_warnings(max_instances: int | None) -> tuple[str, ...]:
    """Return warnings of a disagg pair solve whose chip budget fits 18 slices.

    Args:
        max_instances: Explicit instance cap, or None for the default cap.

    Returns:
        The plan warnings.
    """
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario("grid-cap", isl=8192, osl=1024, concurrencies=(4,))
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="disagg",
            max_chips=72,
            max_instances=max_instances,
            topologies=(TOPOLOGIES["2x2x1"],),
            include_pairs=True,
            compute_crossovers=False,
        ),
    )
    return plan.warnings


def test_pair_instances_capped_warns_when_max_chips_exceeds_default_cap() -> None:
    """Check an unset instance cap that binds before the chip budget warns.

    72 chips fit 18 four-chip slices, more than the default instance cap, so
    the pair search stops early and must say so; an explicit cap must not.
    """
    assert any(
        warning.startswith("PAIR_INSTANCES_CAPPED")
        for warning in _pair_plan_warnings(None)
    )
    assert not any(
        warning.startswith("PAIR_INSTANCES_CAPPED")
        for warning in _pair_plan_warnings(4)
    )


_SLO_FLOOR_PATTERN = re.compile(r"single-request prefill floor ([0-9.]+) ms")


def _mixed_ttft_floor_ms(prefill_chunk: int, hit_rate: float) -> float:
    """Return the mixed-mode single-request TTFT floor from its SLO warning.

    Args:
        prefill_chunk: Mixed-mode chunk budget in tokens.
        hit_rate: Scenario prefix hit rate.

    Returns:
        The floor in milliseconds reported by ``INFEASIBLE_SLO``.
    """
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario(
        "grid-slo-floor",
        isl=8192,
        osl=64,
        prefix_hit_rate=hit_rate,
        concurrencies=(1,),
        prefill_chunk=prefill_chunk,
        ttft_slo_ms=0.001,
    )
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x2"],),
            compute_crossovers=False,
        ),
    )
    matches = [
        _SLO_FLOOR_PATTERN.search(warning)
        for warning in plan.warnings
        if warning.startswith("INFEASIBLE_SLO: ttft")
    ]
    floors = [float(match.group(1)) for match in matches if match is not None]
    assert floors
    return floors[0]


def test_mixed_ttft_floor_respects_chunk_cap_and_hit_rate() -> None:
    """Check the mixed single-request TTFT floor honors the chunk budget.

    A smaller mixed chunk budget forces more chunk steps, so it can never
    lower the floor, including on the PP > 1 layouts of 2x2x2; a higher hit
    rate never raises it.
    """
    assert _mixed_ttft_floor_ms(512, 0.0) >= _mixed_ttft_floor_ms(8192, 0.0)
    floors = [_mixed_ttft_floor_ms(2048, hit) for hit in (0.0, 0.5, 0.9)]
    for previous, current in itertools.pairwise(floors):
        assert current <= previous * (1.0 + _RELATIVE_TOLERANCE)


@pytest.mark.parametrize(
    ("extra_flags", "expected_fragment", "expected_rc"),
    [
        (
            ("--mode", "disagg", "--max-chips", "8"),
            "# Recommended: none (pairs not evaluated; pass --pairs)",
            0,
        ),
        (
            ("--mode", "disagg", "--pairs", "--max-chips", "4"),
            "# Recommended: none (no prefill+decode pair fits the budget)",
            0,
        ),
        (
            ("--mode", "mixed", "--max-chips", "4", "--hbm-utilization", "0.05"),
            "# Recommended: none (no feasible candidate)",
            1,
        ),
        (
            ("--mode", "mixed", "--max-chips", "4", "--ttft-slo-ms", "0.01"),
            "# Recommended: none (no candidate met the SLO)",
            0,
        ),
        (
            ("--mode", "mixed", "--max-chips", "4"),
            "# Recommended: mixed ",
            0,
        ),
    ],
)
def test_recommended_reason_distinguishes_empty_candidates_from_slo(
    capsys: pytest.CaptureFixture[str],
    extra_flags: tuple[str, ...],
    expected_fragment: str,
    expected_rc: int,
) -> None:
    """Check # Recommended distinguishes pairs skipped, empty budget, OOM, and SLO."""
    argv = [
        "solve",
        "--no-crossover",
        "--config",
        str(FIXTURES_DIR / "qwen3_5_397b_fp8.json"),
        "--example-scenario",
        "chat-8k1k",
        "--concurrency",
        "4",
        "--top-k",
        "1",
        *extra_flags,
    ]
    assert cli.main(argv) == expected_rc
    text = capsys.readouterr().out
    assert expected_fragment in text, text


@pytest.mark.parametrize("fixture_name", _NVFP4_FIXTURES)
def test_mtp_scope_monotonicity_under_weight_flags(fixture_name: str) -> None:
    """Check MTP weight scope order whole >= mlp >= experts across all weight flags."""
    whole_cfg = _with_mtp_ignore(fixture_name, "mtp")
    mlp_cfg = _with_mtp_ignore(fixture_name, "mtp.layers.0.mlp")
    experts_cfg = _with_mtp_ignore(fixture_name, "mtp.layers.0.mlp.experts")
    base_whole = _resolve(whole_cfg)
    assert base_whole.w_mtp is not None
    unsplit_draft = resolve_mtp_dtypes(base_whole)
    assert unsplit_draft.w_ffn_dense == pytest.approx(base_whole.w_mtp)
    assert unsplit_draft.w_ffn_dense_dtype == base_whole.w_mtp_dtype
    parser = cli.build_parser()
    for w_flag, exp_flag, aux_flag in itertools.product(
        _WEIGHT_FLAG_VALUES, _EXPERT_FLAG_VALUES, (None, "bf16", "fp8")
    ):
        flag_argv = ["solve", "--config", "unused.json", "--max-chips", "4"]
        for opt_name, opt_val in (
            ("--weight-dtype", w_flag),
            ("--expert-weight-dtype", exp_flag),
            ("--aux-dtype", aux_flag),
        ):
            if opt_val is not None:
                flag_argv.extend((opt_name, opt_val))
        args = parser.parse_args(flag_argv)
        dt_whole = cli.resolve_dtypes_from_args(args, whole_cfg, chip=_TPU_CHIP)
        dt_mlp = cli.resolve_dtypes_from_args(args, mlp_cfg, chip=_TPU_CHIP)
        dt_experts = cli.resolve_dtypes_from_args(args, experts_cfg, chip=_TPU_CHIP)
        b_whole = _mtp_weight_bytes(whole_cfg, dt_whole)
        b_mlp = _mtp_weight_bytes(mlp_cfg, dt_mlp)
        b_experts = _mtp_weight_bytes(experts_cfg, dt_experts)
        assert b_whole >= b_mlp - _WIDTH_TOLERANCE_BYTES
        assert b_mlp >= b_experts - _WIDTH_TOLERANCE_BYTES
        expected_ffn_dense = max(base_whole.w_mtp, dt_whole.w_dense)
        assert ffn_dense_weight_bytes(resolve_mtp_dtypes(dt_whole)) == pytest.approx(
            expected_ffn_dense
        )


@pytest.mark.parametrize("fixture_name", ["qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"])
def test_fp8_flag_overrides_fp8_block_to_one_byte(fixture_name: str) -> None:
    """Check --weight-dtype fp8 and --expert-weight-dtype fp8 override fp8_block."""
    config = load_locked_config(fixture_name)
    args = cli.build_parser().parse_args(
        [
            "solve",
            "--config",
            "unused.json",
            "--max-chips",
            "4",
            "--weight-dtype",
            "fp8",
            "--expert-weight-dtype",
            "fp8",
            "--aux-dtype",
            "bf16",
        ]
    )
    flagged = cli.resolve_dtypes_from_args(args, config, chip=_TPU_CHIP)
    assert flagged.w_dense == pytest.approx(FP8_BYTES)
    assert flagged.w_dense_source == "flag"
    assert flagged.w_expert == pytest.approx(FP8_BYTES)
    assert flagged.w_expert_source == "flag"
    diff_fields = {diff.field: diff for diff in flagged.hf_config_diffs}
    assert "w_dense_dtype" in diff_fields
    assert diff_fields["w_dense_dtype"].hf_config == "fp8_block"
    assert diff_fields["w_dense_dtype"].effective == "fp8"
    assert diff_fields["w_dense_dtype"].source == "flag"
    assert "w_expert_dtype" in diff_fields
    assert diff_fields["w_expert_dtype"].hf_config == "fp8_block"
    assert diff_fields["w_expert_dtype"].effective == "fp8"
    assert diff_fields["w_expert_dtype"].source == "flag"
    assert "w_aux_dtype" not in diff_fields
    if fixture_name == "glm_5_2_fp8.json":
        bundle = load_locked_bundle(fixture_name)
        scenario = make_scenario(
            "grid-fp8-cap",
            isl=65536,
            osl=1024,
            prefix_hit_rate=0.88,
            accept_len=2.99,
            concurrencies=(1,),
        )
        opts = SolveOptions(
            mode="mixed",
            topologies=(TOPOLOGIES["2x2x2"],),
            compute_crossovers=False,
        )
        native_plan = solve_serving_plan(
            bundle.geometry, bundle.dtypes, _TPU_CHIP, scenario, opts
        )
        flagged_plan = solve_serving_plan(
            bundle.geometry, flagged, _TPU_CHIP, scenario, opts
        )

        target_tp = 16
        target_ep = 8
        target_kv_split = 16
        native_rfc_kv_tokens = 17_092_193
        flagged_rfc_kv_tokens = 17_096_329

        def _kv_cap(plan: ServingPlan) -> int | None:
            """Return KV capacity for TP16 x DCP16 x EP8 SP layout."""
            matches = [
                pt.kv_cache_capacity_tokens
                for pt in plan.candidates
                if pt.decode_pool.tp == target_tp
                and pt.decode_pool.ep == target_ep
                and pt.decode_pool.kv_split == target_kv_split
                and pt.decode_pool.residual == "sp"
            ]
            assert len(matches) == 1
            return matches[0]

        assert _kv_cap(native_plan) == native_rfc_kv_tokens
        assert _kv_cap(flagged_plan) == flagged_rfc_kv_tokens


def test_pp_chunk_search_is_monotone_in_chunk_cap_at_64k() -> None:
    """Check PP > 1 chunk search is cap-monotone across power-of-two and odd caps."""
    caps: tuple[int | None, ...] = (
        512,
        1024,
        1075,
        1093,
        2048,
        3000,
        4096,
        5000,
        8192,
        None,
    )
    for fixture_name in ("qwen3_5_397b_fp8.json", "glm_5_2_fp8.json"):
        bundle = load_locked_bundle(fixture_name)
        for hit_rate in (0.0, 0.5):
            scenario = make_scenario(
                "grid-64k",
                isl=65536,
                osl=64,
                prefix_hit_rate=hit_rate,
                concurrencies=(1,),
            )
            context = replace(_solve_context(fixture_name, spec_k=0), scenario=scenario)
            for topo_name in ("2x2x1", "2x2x2"):
                topology = TOPOLOGIES[topo_name]
                seen_shapes: set[tuple[int, int, int]] = set()
                sampled: list[Parallel] = []
                for par in _candidate_prefill_parallels(bundle.geometry, topology):
                    if par.pp <= 1:
                        continue
                    key = (par.pp, par.tp, par.pcp)
                    if key not in seen_shapes:
                        seen_shapes.add(key)
                        sampled.append(par)
                assert sampled
                for par in sampled:
                    prev_ttft = math.inf
                    prev_hard = math.inf
                    for cap in caps:
                        timing = _prefill_chunk_timing(
                            context, topology, par, hit_rate, chunk_cap=cap
                        )
                        assert timing.hard_ttft_s <= timing.ttft_s * (
                            1.0 + _RELATIVE_TOLERANCE
                        )
                        assert timing.ttft_s <= prev_ttft * (1.0 + _RELATIVE_TOLERANCE)
                        assert timing.hard_ttft_s <= prev_hard * (
                            1.0 + _RELATIVE_TOLERANCE
                        )
                        prev_ttft = timing.ttft_s
                        prev_hard = timing.hard_ttft_s


def test_pp_chunk_search_matches_brute_force_and_binding_cap_at_64k() -> None:
    """Check PP > 1 64K brute-force optimality, cap sensitivity, and SLO floor."""
    glm_bundle = load_locked_bundle("glm_5_2_fp8.json")
    sc_64k = make_scenario(
        "grid-64k-bf", isl=65536, osl=64, prefix_hit_rate=0.0, concurrencies=(1,)
    )
    glm_ctx = replace(_solve_context("glm_5_2_fp8.json", spec_k=0), scenario=sc_64k)
    topo_8 = TOPOLOGIES["2x2x2"]
    target_pp = 8
    target_tp = 2
    pp8 = next(
        par
        for par in _candidate_prefill_parallels(glm_bundle.geometry, topo_8)
        if par.pp == target_pp and par.tp == target_tp
    )
    searched = _prefill_chunk_timing(glm_ctx, topo_8, pp8, 0.0, chunk_cap=None)
    bf_hard = min(
        float(n + pp8.pp - 1)
        * _eval_chunk_step_floor_for_count(glm_ctx, topo_8, pp8, (0.0, n)).hard_floor_s
        for n in range(1, 257)
    )
    assert searched.hard_ttft_s <= bf_hard * 1.005
    binding_cap = 256
    constrained = _prefill_chunk_timing(
        glm_ctx, topo_8, pp8, 0.0, chunk_cap=binding_cap
    )
    assert constrained.ttft_s > searched.ttft_s * 1.05
    assert constrained.hard_ttft_s > searched.hard_ttft_s * 1.05

    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    sc_64k_h50 = make_scenario(
        "grid-64k-cap1000", isl=65536, osl=64, prefix_hit_rate=0.5, concurrencies=(1,)
    )
    qwen_ctx = replace(
        _solve_context("qwen3_5_397b_fp8.json", spec_k=0), scenario=sc_64k_h50
    )
    target_pp2 = 2
    target_pcp8 = 8
    pp2_pcp8 = next(
        par
        for par in _candidate_prefill_parallels(qwen_bundle.geometry, topo_8)
        if par.pp == target_pp2 and par.pcp == target_pcp8
    )
    binding_non_pow2_cap = 1000
    cap_timing = _prefill_chunk_timing(
        qwen_ctx, topo_8, pp2_pcp8, 0.5, chunk_cap=binding_non_pow2_cap
    )
    eff_32k = 32768
    mc_cap = math.ceil(eff_32k / binding_non_pow2_cap)
    bf_cap_floors = [
        _eval_chunk_step_floor_for_count(qwen_ctx, topo_8, pp2_pcp8, (0.5, n))
        for n in range(mc_cap, mc_cap + 128)
    ]
    bf_cap_ttft = min(
        float(mc_cap + idx + pp2_pcp8.pp - 1) * fl.serial_estimate_s
        for idx, fl in enumerate(bf_cap_floors)
    )
    bf_cap_hard = min(
        float(mc_cap + idx + pp2_pcp8.pp - 1) * fl.hard_floor_s
        for idx, fl in enumerate(bf_cap_floors)
    )
    assert cap_timing.ttft_s <= bf_cap_ttft * 1.005
    assert cap_timing.hard_ttft_s <= bf_cap_hard * 1.005
    # Step-eval budget guard: exact right-tail certification avoids full-range
    # scans (283-608 evals on 64K) while preserving <= 0.5% brute-force gap.
    pp8_state = next(iter(glm_ctx.prefill_chunk_states.values()))
    max_64k_chunk_table_entries = 120
    assert len(pp8_state.table) <= max_64k_chunk_table_entries

    def _floor_64k(chunk_cap: int) -> float:
        """Return 64K mixed single-request TTFT floor on GLM-5.2 2x2x2."""
        sc = make_scenario(
            "grid-64k-slo",
            isl=65536,
            osl=64,
            prefix_hit_rate=0.0,
            concurrencies=(1,),
            prefill_chunk=chunk_cap,
            ttft_slo_ms=0.001,
        )
        plan = solve_serving_plan(
            glm_bundle.geometry,
            glm_bundle.dtypes,
            _TPU_CHIP,
            sc,
            SolveOptions(mode="mixed", topologies=(topo_8,), compute_crossovers=False),
        )
        matches = [
            _SLO_FLOOR_PATTERN.search(w)
            for w in plan.warnings
            if w.startswith("INFEASIBLE_SLO: ttft")
        ]
        floors = [float(m.group(1)) for m in matches if m is not None]
        assert floors
        return floors[0]

    assert _floor_64k(512) >= _floor_64k(2048) >= _floor_64k(8192)


def _assert_dense_pp_chunk_min_chunks(
    ctx: _SolveContext,
    topology: SliceTopology,
    par: Parallel,
    eff_isl: int,
) -> None:
    """Assert monotonicity and <= 0.5% brute-force gap across min_chunks 1..256."""
    dense_limit = 256
    tail_pad = 64
    bf_t = [0.0] * (dense_limit + tail_pad + 1)
    bf_h = [0.0] * (dense_limit + tail_pad + 1)
    for n_cnt in range(1, dense_limit + tail_pad + 1):
        fl = _eval_chunk_step_floor_for_count(ctx, topology, par, (0.5, n_cnt))
        scale = float(n_cnt + par.pp - 1)
        bf_t[n_cnt] = scale * fl.serial_estimate_s
        bf_h[n_cnt] = scale * fl.hard_floor_s
    suffix_t = [math.inf] * (dense_limit + tail_pad + 2)
    suffix_h = [math.inf] * (dense_limit + tail_pad + 2)
    for n_cnt in range(dense_limit + tail_pad, 0, -1):
        suffix_t[n_cnt] = min(bf_t[n_cnt], suffix_t[n_cnt + 1])
        suffix_h[n_cnt] = min(bf_h[n_cnt], suffix_h[n_cnt + 1])
    prev_t = 0.0
    prev_h = 0.0
    for mc in range(1, dense_limit + 1):
        cap = math.ceil(eff_isl / mc)
        if math.ceil(eff_isl / cap) != mc:
            continue
        tm = _prefill_chunk_timing(ctx, topology, par, 0.5, chunk_cap=cap)
        assert tm.ttft_s >= prev_t * (1.0 - _RELATIVE_TOLERANCE)
        assert tm.hard_ttft_s >= prev_h * (1.0 - _RELATIVE_TOLERANCE)
        assert tm.ttft_s <= suffix_t[mc] * 1.005
        assert tm.hard_ttft_s <= suffix_h[mc] * 1.005
        prev_t = tm.ttft_s
        prev_h = tm.hard_ttft_s


def _assert_tight_pp_chunk_caps(
    ctx: _SolveContext,
    topology: SliceTopology,
    par: Parallel,
    eff_isl: int,
) -> None:
    """Assert cap monotonicity and local BnB optimality on tight small caps."""
    small_caps = (24, 30, 31, 32, 33, 48, 64, 96, 128, 256)
    prev_t = math.inf
    prev_h = math.inf
    for cap in small_caps:
        tm = _prefill_chunk_timing(ctx, topology, par, 0.5, chunk_cap=cap)
        assert tm.ttft_s <= prev_t * (1.0 + _RELATIVE_TOLERANCE)
        assert tm.hard_ttft_s <= prev_h * (1.0 + _RELATIVE_TOLERANCE)
        mc = math.ceil(eff_isl / cap)
        local_floors = [
            _eval_chunk_step_floor_for_count(ctx, topology, par, (0.5, n_cnt))
            for n_cnt in range(mc, min(eff_isl, mc + 128) + 1)
        ]
        bf_t = min(
            float(mc + idx + par.pp - 1) * fl.serial_estimate_s
            for idx, fl in enumerate(local_floors)
        )
        bf_h = min(
            float(mc + idx + par.pp - 1) * fl.hard_floor_s
            for idx, fl in enumerate(local_floors)
        )
        assert tm.ttft_s <= bf_t * 1.005
        assert tm.hard_ttft_s <= bf_h * 1.005
        prev_t = tm.ttft_s
        prev_h = tm.hard_ttft_s


def test_pp_chunk_bnb_handles_dense_and_tight_caps_at_64k() -> None:
    """Check PP > 1 BnB on dense min_chunks (1..256) and tight caps (24..256)."""
    qwen_bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    sc_64k_h50 = make_scenario(
        "grid-64k-bnb", isl=65536, osl=64, prefix_hit_rate=0.5, concurrencies=(1,)
    )
    qwen_ctx = replace(
        _solve_context("qwen3_5_397b_fp8.json", spec_k=0), scenario=sc_64k_h50
    )
    topo_8 = TOPOLOGIES["2x2x2"]
    eff_32k = 32768
    target_pp = 2
    for target_pcp in (4, 8):
        par = next(
            cand
            for cand in _candidate_prefill_parallels(qwen_bundle.geometry, topo_8)
            if cand.pp == target_pp and cand.pcp == target_pcp
        )
        _assert_dense_pp_chunk_min_chunks(qwen_ctx, topo_8, par, eff_32k)
        _assert_tight_pp_chunk_caps(qwen_ctx, topo_8, par, eff_32k)


def test_mixed_point_reports_operating_batch() -> None:
    """Check mixed ParetoPoint exposes operating_batch matching its KV and hit rate."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = build_example_scenario(
        "coding-agent", overrides=ScenarioOverrides(concurrencies=(512,))
    )
    topology = TOPOLOGIES["2x2x1"]
    plan = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(mode="mixed", topologies=(topology,), compute_crossovers=False),
    )
    assert plan.candidates
    throttled_checked = 0
    hbm_limit_b = _TPU_CHIP.hbm_bytes - plan.hbm_reserve_gb * UNIT_GIGA
    ctx_full = scenario.isl + scenario.osl
    for pt in plan.candidates:
        cap = pt.decode_pool.resident_batch_cap
        assert cap is not None
        assert pt.operating_batch is not None
        assert 1 <= pt.operating_batch <= cap
        if pt.operating_batch >= cap:
            continue
        p = pt.decode_pool
        par = Parallel(
            tp=p.tp,
            dp=p.dp,
            ep=p.ep,
            pp=p.pp,
            pcp=p.pcp,
            kv_split=p.kv_split,
            residual=p.residual,
            moe="ep" if p.ep > 1 else "tp_slice",
            moe_dispatch=p.moe_dispatch,
        )
        include_mtp_kv = plan.spec_k > 0
        if p.pp > 1:
            pp_part = p.pp_layer_partition
            if pp_part is None:
                even_cap = max(1, math.ceil(bundle.geometry.num_layers / p.pp))
                pp_part, _, _, _ = pp_stage_breakdowns(
                    bundle.geometry,
                    bundle.dtypes,
                    par,
                    (ctx_full, 1),
                    options=PpStageOptions(
                        max_stage_layers=even_cap, include_mtp_kv=include_mtp_kv
                    ),
                    chip=_TPU_CHIP,
                )
            stage_mem_parts = pp_stage_memory_parts(
                bundle.geometry,
                bundle.dtypes,
                par,
                (pp_part, ctx_full),
                include_mtp_kv=include_mtp_kv,
                chip=_TPU_CHIP,
            )
            w_base_b = max(part[0] for part in stage_mem_parts)
            state_per_seq_b = max(part[1] for part in stage_mem_parts)
            b_kv = max(part[2] for part in stage_mem_parts)
            fixed_kv = max(part[3] for part in stage_mem_parts)
        else:
            stage_mem_parts = None
            w_base_b = hbm_footprint_per_core_bytes(
                bundle.geometry, bundle.dtypes, par, SeqKvLayout(0, 0), chip=_TPU_CHIP
            )
            state_per_seq_b = None
            b_kv, fixed_kv = kv_bytes_per_core_parts(
                bundle.geometry,
                bundle.dtypes,
                par,
                ctx_full,
                physical=False,
                include_mtp_kv=include_mtp_kv,
                chip=_TPU_CHIP,
            )
        fit = KvFitInput(
            working_set_batch=max(
                1, math.ceil(scenario.concurrencies[0] / max(1, p.dp))
            ),
            ctx_full=ctx_full,
            hbm_limit_b=hbm_limit_b,
            w_base_b=w_base_b,
            b_kv_phys_core=b_kv,
            offload_b_per_core=0.0,
            prefix_hit_rate=scenario.prefix_hit_rate,
            kv_working_set_turns=scenario.kv_working_set_turns,
            fixed_kv_per_seq_bytes=fixed_kv,
            state_per_seq_bytes=state_per_seq_b,
            stage_memory_parts=stage_mem_parts,
        )
        cap_op, hit_op = kv_capacity_and_hit_rate(
            bundle.geometry, bundle.dtypes, par, pt.operating_batch, fit, chip=_TPU_CHIP
        )
        cap_hbm, _ = kv_capacity_and_hit_rate(
            bundle.geometry,
            bundle.dtypes,
            par,
            cap,
            fit,
            chip=_TPU_CHIP,
        )
        assert pt.kv_cache_capacity_tokens == int(cap_op)
        assert pt.effective_prefix_hit_rate == pytest.approx(hit_op, abs=1e-9)
        assert int(cap_op) > int(cap_hbm)
        throttled_checked += 1
    assert throttled_checked > 0


def test_auto_pairs_top_k_does_not_emit_false_budget_warning() -> None:
    """Check auto mode with pairs checks untruncated disagg candidates."""
    bundle = load_locked_bundle("qwen3_5_397b_fp8.json")
    scenario = make_scenario("grid-auto-topk", isl=2048, osl=256, concurrencies=(4,))
    plan_fits = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="auto",
            max_chips=8,
            topologies=(TOPOLOGIES["2x2x1"],),
            include_pairs=True,
            compute_crossovers=False,
        ),
    )
    assert any(pt.mode == "disagg" for pt in plan_fits.candidates)
    assert not any(
        w.startswith("NO_DISAGG_PAIR_FITS_BUDGET") for w in plan_fits.warnings
    )
    plan_empty = solve_serving_plan(
        bundle.geometry,
        bundle.dtypes,
        _TPU_CHIP,
        scenario,
        SolveOptions(
            mode="auto",
            max_chips=4,
            topologies=(TOPOLOGIES["2x2x1"],),
            include_pairs=True,
            compute_crossovers=False,
        ),
    )
    assert any(w.startswith("NO_DISAGG_PAIR_FITS_BUDGET") for w in plan_empty.warnings)
