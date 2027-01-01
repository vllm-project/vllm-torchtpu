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
"""Checks on the Qwen3.5 validation entries (models/qwen3_5/validation/) and
the other InferenceX AgentX submission points
(scripts/vllm/benchmark/inferencex/qwen3.5/agentx/)."""

from __future__ import annotations

import json
import pathlib
import re
from types import SimpleNamespace

import pytest

from tests.models.qwen3_5 import validation_entries as entries
from tests.models.qwen3_5.gdn_block_size import platform_block_size
from vllm_torchtpu import envs
from vllm_torchtpu.models.qwen3_5 import settings

VALIDATION = entries.VALIDATION
AGENTX = entries.AGENTX
POINTS = entries.POINTS
GATES = entries.GATES
# The merge validation cap: no single deployment above 32 chips.
MAX_CHIPS = 32
# Identifiers outside readers cannot resolve: job ids, full commit ids and
# launcher files of a private deployment.
INTERNAL_REFERENCE = re.compile(r"\bj-[0-9a-f]{8}|\b[0-9a-f]{40}\b|\.jsonnet\b")


def _load(path: pathlib.Path) -> dict:
    """A gate as written; a point with whole legs (a derived point rendered
    from its base point)."""
    return entries.point(path) if path in POINTS else entries.load(path)


def test_all_entries_are_present():
    assert [p.name.split("-")[0] for p in POINTS] == ["p01", "p05", "p08", "p10", "p12"]
    assert {p.stem for p in GATES} == {"gate-tp8-dcp4-1p1d", "gate-dp4tp2-1p1d"}


def test_the_production_folder_holds_the_gates_and_their_base_points():
    """models/qwen3_5/validation/ is the production list: the 1P1D gates and the
    points whose legs they run (p01, p08), so it reads nothing outside itself.
    The other submission points live in the AgentX folder and derive their legs
    from a production point."""
    production = [p.name.split("-")[0] for p in entries.PRODUCTION_POINTS]
    agentx = [p.name.split("-")[0] for p in entries.AGENTX_POINTS]
    assert production == ["p01", "p08"]
    assert agentx == ["p05", "p10", "p12"]
    numbers = {entries.load(p)["point"] for p in entries.PRODUCTION_POINTS}
    assert {entries.load(g)["base_point"] for g in GATES} == numbers
    for path in entries.AGENTX_POINTS:
        assert entries.load(path)["base_point"] in numbers, path.name
    assert not sorted(AGENTX.glob("gate-*.yaml"))


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_entry_is_well_formed(path):
    entry = _load(path)
    assert entry["name"] == path.stem
    assert entry["point"] == int(path.stem[1:3])
    record = entry["record"]
    assert record["mtok_per_dollar"] > 0
    assert record["p90_interactivity"] > 0
    chips = 0
    for leg_name in ("prefill", "decode"):
        leg = entry["legs"][leg_name]
        assert all(isinstance(a, str) for a in leg["serve_args"])
        assert all(isinstance(v, str) for v in leg["env"].values())
        assert isinstance(leg["additional_config"], dict)
        chips += leg["replicas"] * leg["chips_per_replica"]
    assert entry["chips"] == chips <= MAX_CHIPS
    # A name that ends in "-t3" ran the batch-1 host trims, and its record
    # says per leg what each trim does and what runs it.
    trims = record.get("host_trims", {})
    assert bool(trims) == path.stem.endswith("-t3")
    assert set(trims) <= set(entry["legs"])
    for leg_trims in trims.values():
        assert leg_trims
        assert all(isinstance(t, str) and "needs" in t for t in leg_trims.values())


def test_the_tp8_points_derive_from_one_entry():
    """p08 holds the TP8 + DCP4 legs; p05, p10 and p12 set only their replica
    counts and serve argument overrides, so a change to those legs edits one
    file."""
    derived = {}
    for path in POINTS:
        raw = entries.load(path)
        if "base_point" in raw:
            derived[path.name.split("-")[0]] = raw["base_point"]
            assert "not_yet_supported" not in raw
            for leg in raw["legs"].values():
                assert set(leg) <= entries.DERIVED_LEG_KEYS
    assert derived == {"p05": 8, "p10": 8, "p12": 8}


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_name_matches_its_legs(path):
    """The name's replica counts (4p3d) and decode cap (capN) are the legs'
    replicas and decode --max-num-seqs, so an override cannot drift from it."""
    entry = _load(path)
    match = re.search(r"-(\d+)p(\d+)d(?:-cap(\d+))?-", path.stem)
    assert match, path.stem
    prefill, decode = entry["legs"]["prefill"], entry["legs"]["decode"]
    assert (prefill["replicas"], decode["replicas"]) == (
        int(match[1]),
        int(match[2]),
    )
    if match[3] is not None:
        args = decode["serve_args"]
        assert args[args.index("--max-num-seqs") + 1] == match[3]


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_env_uses_declared_variables_only(path):
    """An entry may only set variables envs.py declares: knobs that are not
    declared there are settings or additional_config options."""
    entry = _load(path)
    for leg_name, leg in entry["legs"].items():
        undeclared = sorted(set(leg["env"]) - set(envs.environment_variables))
        assert not undeclared, f"{leg_name}: {undeclared}"


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_env_values_are_accepted_by_this_tree(path, monkeypatch):
    """Each value a leg sets is accepted by this tree's envs.py reader, except
    the ones listed under not_yet_supported, which name the capability they
    need from a later change."""
    entry = _load(path)
    pending = entry.get("not_yet_supported", {})
    assert set(pending) <= set(entry["legs"])
    for leg_name, leg in entry["legs"].items():
        skipped = pending.get(leg_name, {})
        assert set(skipped) <= set(leg["env"]), f"{leg_name}: {sorted(skipped)}"
        assert all(isinstance(need, str) and need for need in skipped.values())
        with monkeypatch.context() as m:
            for name, value in leg["env"].items():
                if name in skipped:
                    m.delenv(name, raising=False)
                else:
                    m.setenv(name, value)
            for name, value in leg["env"].items():
                if name in skipped:
                    continue
                try:
                    envs.environment_variables[name]()
                except ValueError as e:
                    pytest.fail(f"{leg_name}: {name}={value!r} is rejected: {e}")


# A GDN head geometry before the TP split (Qwen3.5-397B-A17B's linear
# attention); the manifest's checks below do not depend on its values.
GDN_HEADS = {"key_heads": 16, "value_heads": 64, "key_dim": 128, "value_dim": 128}


def _flag(args: list[str], name: str, default: str) -> str:
    return args[args.index(name) + 1] if name in args else default


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_raiden_legs_pass_this_trees_pool_manifest(path, monkeypatch):
    """Every point leg runs Raiden pool admission, which builds the pool
    manifest at startup, and this tree's manifest refuses some values that
    envs.py accepts (TPU_GDN_CONV_QK_PAIR_LAYOUT). With the leg's env minus
    its not_yet_supported values, the real GDN conv-region builder must take
    the leg's geometry, so a refused value is listed, not run."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest

    entry = _load(path)
    pending = entry.get("not_yet_supported", {})
    admitted = []
    for leg_name, leg in entry["legs"].items():
        skipped = pending.get(leg_name, {})
        with monkeypatch.context() as m:
            m.delenv("TPU_GDN_CONV_QK_PAIR_LAYOUT", raising=False)
            for name, value in leg["env"].items():
                if name in skipped:
                    m.delenv(name, raising=False)
                else:
                    m.setenv(name, value)
            if not (
                envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER
                and envs.TPU_RAIDEN_QWEN35_ADMISSION
            ):
                continue
            admitted.append(leg_name)
            tp = int(_flag(leg["serve_args"], "--tensor-parallel-size", "1"))
            geometry = pool_manifest.GdnHeadGeometry(
                local_key_heads=GDN_HEADS["key_heads"] // tp,
                local_value_heads=GDN_HEADS["value_heads"] // tp,
                key_head_dim=GDN_HEADS["key_dim"],
                value_head_dim=GDN_HEADS["value_dim"],
            )
            try:
                pool_manifest._gdn_conv_regions(
                    conv_shape=(1, geometry.conv_kernel_size - 1, geometry.conv_dim),
                    itemsize=4,
                    geometry=geometry,
                )
            except pool_manifest.ManifestError as e:
                pytest.fail(f"{leg_name}: the pool manifest refuses the leg: {e}")
    assert admitted == ["prefill", "decode"]


@pytest.mark.parametrize("path", POINTS + GATES, ids=lambda p: p.stem)
def test_entries_carry_no_internal_references(path):
    text = path.read_text()
    assert not INTERNAL_REFERENCE.findall(text)


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_entries_name_no_absolute_paths(path):
    """Paths of one deployment's filesystem do not resolve elsewhere; an entry
    names a file through a placeholder (the validation README)."""
    for leg_name, leg in _load(path)["legs"].items():
        values = list(leg["env"].values()) + leg["serve_args"]
        absolute = [v for v in values if v.startswith("/")]
        assert not absolute, f"{leg_name}: {absolute}"


@pytest.mark.parametrize("folder", [VALIDATION, AGENTX], ids=["validation", "agentx"])
def test_readme_carries_no_internal_references(folder):
    assert not INTERNAL_REFERENCE.findall((folder / "README.md").read_text())


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_does_not_pass_additional_config_inline(path):
    entry = _load(path)
    for leg in entry["legs"].values():
        assert "--additional-config" not in leg["serve_args"]


def _qwen3_5_sections(entry: dict):
    for leg in entry.get("legs", {}).values():
        if "additional_config" in leg:
            yield leg["additional_config"].get(settings.SECTION)
    for arm in entry.get("arms", {}).values():
        yield arm["additional_config"].get(settings.SECTION)


@pytest.mark.parametrize("path", POINTS + GATES, ids=lambda p: p.stem)
def test_qwen3_5_settings_in_entries_exist(path):
    """A qwen3_5 section may only name settings this tree implements."""
    for section in _qwen3_5_sections(_load(path)):
        settings.parse(section)


@pytest.mark.parametrize("path", GATES, ids=lambda p: p.stem)
def test_gate_entry_is_well_formed(path):
    entry = _load(path)
    assert entry["name"] == path.stem
    base = _load(next(p for p in POINTS if _load(p)["point"] == entry["base_point"]))
    assert base["legs"].keys() == entry["legs"].keys()
    assert entry["chips"] == sum(
        leg["replicas"] * base["legs"][name]["chips_per_replica"]
        for name, leg in entry["legs"].items()
    )
    assert set(entry["arms"]) == {"tradeoffs_off", "tradeoffs_on"}
    assert entry["suite"]["gsm8k"]["samples"] == 1319
    assert entry["suite"]["mtp_acceptance_length"] == "real"
    override = entry["legs"]["decode"]["serve_args_override"]["--speculative-config"]
    assert "synthetic" not in override


# The GDN state on this tree (the validation README, "Record tree and main:
# the GDN state"): one block holds a request's whole state, the conv state is
# float32, and the SSM state is the declared dtype, the checkpoint's float32
# unless --mamba-ssm-cache-dtype asks for the bf16 state the record tree stored.


def _arg(args: list[str], flag: str) -> str:
    assert args.count(flag) == 1, flag
    return args[args.index(flag) + 1]


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_every_point_leg_stores_the_record_trees_bf16_ssm_state(path):
    for leg in entries.point(path)["legs"].values():
        assert _arg(leg["serve_args"], "--mamba-ssm-cache-dtype") == "bfloat16"


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_prefill_leg_passes_the_block_size_this_tree_runs(path):
    """Each prefill leg passes 2304 tokens with the bf16 SSM state: the GDN
    state's own size, which the platform keeps. The record's 2176 would be
    raised to it at startup, and to 4352 with the float32 SSM state, as the
    leg's 2304 is in the gates' tradeoffs_off arm."""
    args = entries.point(path)["legs"]["prefill"]["serve_args"]
    assert _arg(args, "--mamba-ssm-cache-dtype") == "bfloat16"
    assert _arg(args, "--block-size") == "2304"
    leg = dict(
        tp=int(_arg(args, "--tensor-parallel-size")),
        attention_backend=_arg(args, "--attention-backend"),
        kv_cache_dtype=_arg(args, "--kv-cache-dtype"),
        num_speculative_tokens=json.loads(_arg(args, "--speculative-config"))[
            "num_speculative_tokens"
        ],
    )
    assert platform_block_size(**leg, block_size=2304, ssm_dtype="bfloat16") == 2304
    assert platform_block_size(**leg, block_size=2176, ssm_dtype="bfloat16") == 2304
    assert platform_block_size(**leg, block_size=2176, ssm_dtype="float32") == 4352
    assert platform_block_size(**leg, block_size=2304, ssm_dtype="float32") == 4352


# What the runner compiles for each point's prefill leg at startup (the
# validation README, "Record tree and main: the GDN state"): the record's
# compile sizes plus the pipeline chunk sizes, for the 2304-token block of the
# bf16 SSM state and the 4352-token block of the float32 state.
CHUNK_SIZES_ADDED = {2304: [2304, 4608, 6912], 4352: []}
PREFILL_COMPILE_SIZES = {
    (1, 2304): 20,
    (8, 2304): 7,
    (1, 4352): 17,
    (8, 4352): 4,
}


@pytest.mark.parametrize("block_size", [2304, 4352], ids=["bf16", "float32"])
@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_prefill_legs_compile_the_record_sizes_and_the_chunk_sizes(path, block_size):
    """Each prefill leg keeps the record run's compile sizes, which hold the
    multiples of the record's 2176-token block below the 8192-token step and
    the step itself. At startup the runner adds a size at every multiple of
    the leg's block below the step, the pipeline chunk scheduler's chunk
    sizes: 2304, 4608 and 6912 with the bf16 SSM state, none with the float32
    state."""
    from unittest.mock import MagicMock

    from vllm_torchtpu.core.pp_chunk_scheduler import SCHEDULER_CLS
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    entry = _load(path)
    args = entry["legs"]["prefill"]["serve_args"]
    record = json.loads(_arg(args, "--compilation-config"))["compile_sizes"]
    assert record == sorted(record)
    assert {2176, 4352, 6528, 8192} <= set(record)
    assert record[-1] == int(_arg(args, "--max-num-batched-tokens")) == 8192
    # The runner as it stands once the KV block size is final: the record's
    # sizes as its token buckets, no chunk granule yet, the platform's
    # pipeline chunk scheduler on this PP > 1 leg, which names none.
    assert "--scheduler-cls" not in args
    runner = MagicMock(spec=TPUModelRunner)
    runner._pcp_enabled = False
    runner.num_tokens_paddings = list(record)
    runner.max_num_tokens = record[-1]
    runner._pp_chunk_granularity = None
    runner.drafter = None
    runner.kv_cache_config = SimpleNamespace(has_mamba_layers=True)
    runner.cache_config = SimpleNamespace(
        block_size=block_size, mamba_cache_mode=_arg(args, "--mamba-cache-mode")
    )
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=int(_arg(args, "--pipeline-parallel-size"))
        ),
        scheduler_config=SimpleNamespace(scheduler_cls=SCHEDULER_CLS),
        compilation_config=SimpleNamespace(compile_sizes=list(record)),
    )
    TPUModelRunner._add_pipeline_chunk_buckets(runner)
    compiled = runner.vllm_config.compilation_config.compile_sizes
    assert runner._pp_chunk_granularity == block_size
    assert compiled == sorted(set(record) | set(CHUNK_SIZES_ADDED[block_size]))
    base = entry.get("base_point", entry["point"])
    assert len(compiled) == PREFILL_COMPILE_SIZES[base, block_size]


@pytest.mark.parametrize("path", GATES, ids=lambda p: p.stem)
def test_gates_run_the_bf16_ssm_state_as_a_trade_off(path):
    """tradeoffs_on runs the points' bf16 SSM state; tradeoffs_off sets main's
    default back, over a flag every base leg passes once."""
    entry = _load(path)
    overrides = entry["arm_serve_args_override"]
    assert set(overrides) == set(entry["arms"])
    assert overrides["tradeoffs_on"] == {"--mamba-ssm-cache-dtype": "bfloat16"}
    assert overrides["tradeoffs_off"] == {"--mamba-ssm-cache-dtype": "auto"}
    base = entries.point(entries.point_path(entry["base_point"]))
    for arm in overrides.values():
        for leg in base["legs"].values():
            entries.override_serve_args(leg["serve_args"], arm)


# Launching a point entry (the validation README, step 2): every leg runs with
# VLLM_KV_CACHE_LAYOUT=HND, as the record runs did, and with the per-pod
# TPU_RAIDEN_ADVERTISE_HOST that store mode needs.


def _raiden_view(leg: dict) -> SimpleNamespace:
    """What Raiden's P/D config check reads from a leg's engine config."""
    from vllm.config import KVTransferConfig

    args = leg["serve_args"]
    transfer = json.loads(_arg(args, "--kv-transfer-config"))
    return SimpleNamespace(
        kv_transfer_config=KVTransferConfig(**transfer),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=int(_flag(args, "--tensor-parallel-size", "1")),
            pipeline_parallel_size=int(_flag(args, "--pipeline-parallel-size", "1")),
            data_parallel_size=int(_flag(args, "--data-parallel-size", "1")),
            prefill_context_parallel_size=int(
                _flag(args, "--prefill-context-parallel-size", "1")
            ),
            decode_context_parallel_size=int(
                _flag(args, "--decode-context-parallel-size", "1")
            ),
        ),
        model_config=SimpleNamespace(architecture="Qwen3_5MoeForConditionalGeneration"),
    )


def _leg_env(m, entry: dict, leg_name: str, layout: str | None) -> None:
    """The leg's environment as the validation README's step 2 sets it, in
    monkeypatch m."""
    skipped = entry.get("not_yet_supported", {}).get(leg_name, {})
    for name, value in entry["legs"][leg_name]["env"].items():
        if name in skipped:
            m.delenv(name, raising=False)
        else:
            m.setenv(name, value)
    if layout is None:
        m.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    else:
        m.setenv("VLLM_KV_CACHE_LAYOUT", layout)
    m.setenv("TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.2")


# Each point's legs and the Qwen3.5 admission topology Raiden names for them.
TOPOLOGIES = {
    1: {"prefill": "pp8_prefill", "decode": "dp4tp2_decode"},
    8: {"prefill": "pp8_prefill", "decode": "tp8dcp4_decode"},
}


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_raiden_admits_every_point_leg_with_the_hnd_layout(path, monkeypatch):
    """With the validation README's step 2 environment, Raiden's P/D config
    check (the one the platform and the connector run at engine start) admits
    every leg of every point, rendered as launched, with the Qwen3.5 admission
    topology of its layout."""
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
        raiden_qwen35_admission_topology,
        validate_raiden_pd_config,
    )

    entry = _load(path)
    base = entry.get("base_point", entry["point"])
    for leg_name, leg in entry["legs"].items():
        with monkeypatch.context() as m:
            _leg_env(m, entry, leg_name, "HND")
            cfg = _raiden_view(leg)
            try:
                admission = validate_raiden_pd_config(cfg)
            except ValueError as e:
                pytest.fail(f"{leg_name}: Raiden refuses the leg at engine start: {e}")
            assert admission == "TPU_RAIDEN_QWEN35_ADMISSION"
            topology = raiden_qwen35_admission_topology(
                cfg, is_producer=cfg.kv_transfer_config.is_kv_producer
            )
            assert topology == TOPOLOGIES[base][leg_name]


def test_tp8_dcp4_decode_legs_need_the_hnd_layout(monkeypatch):
    """Without VLLM_KV_CACHE_LAYOUT=HND the same check refuses the TP8 + DCP4
    decode legs, so the validation README's step 2 sets it."""
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
        validate_raiden_pd_config,
    )

    entry = _load(entries.point_path(8))
    with monkeypatch.context() as m:
        _leg_env(m, entry, "decode", None)
        with pytest.raises(ValueError, match="dp\\{N\\}_decode"):
            validate_raiden_pd_config(_raiden_view(entry["legs"]["decode"]))


# Linux's default ephemeral port range, pinned so that the check below does
# not depend on the test host's sysctls.
EPHEMERAL_PORT_RANGE = (32768, 60999)


def _legs_as_launched(path: pathlib.Path):
    """(label, serve_args, env) of every leg an entry launches: a point's
    legs, and a gate's base point legs with the gate's serve argument
    overrides, once per arm."""
    if path in POINTS:
        for name, leg in _load(path)["legs"].items():
            yield name, leg["serve_args"], leg["env"]
        return
    gate = entries.load(path)
    base = entries.point(entries.point_path(gate["base_point"]))
    for arm, arm_override in gate["arm_serve_args_override"].items():
        for name, leg in base["legs"].items():
            args = entries.override_serve_args(
                leg["serve_args"],
                gate["legs"][name].get("serve_args_override", {}),
            )
            present = {k: v for k, v in arm_override.items() if k in args}
            args = entries.override_serve_args(args, present)
            yield f"{arm}/{name}", args, leg["env"]


def _connectors(transfer: dict):
    """A --kv-transfer-config and the connectors a TPUMultiConnector nests."""
    yield transfer
    for sub in transfer.get("kv_connector_extra_config", {}).get("connectors", []):
        yield from _connectors(sub)


@pytest.mark.parametrize("path", POINTS + GATES, ids=lambda p: p.stem)
def test_offload_controller_ports_start_on_this_tree(path, monkeypatch):
    """The Raiden offloading connector binds its controller on
    raiden_controller_port plus the engine's local DP rank, and refuses to
    start when that port is in the host's ephemeral range and not reserved
    (raiden_store.refuse_ephemeral_ports). Every offloading leg's controller
    ports must pass that check on an unreserved host with Linux's default
    range, and must not be a port the leg already listens on (its API port,
    its KV port, or its reshard and dispatch ports, one per local DP rank)."""
    from vllm_torchtpu.offload import raiden_store

    monkeypatch.setattr(
        raiden_store, "_get_ephemeral_port_range", lambda *_: EPHEMERAL_PORT_RANGE
    )
    monkeypatch.setattr(raiden_store, "_get_reserved_port_ranges", lambda *_: ())
    offloading_legs = 0
    for label, args, env in _legs_as_launched(path):
        connectors = list(_connectors(json.loads(_arg(args, "--kv-transfer-config"))))
        ranks = range(int(_flag(args, "--data-parallel-size-local", "1")))
        with monkeypatch.context() as m:
            for name in (
                "TPU_RAIDEN_RESHARD_PORT_BASE",
                "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE",
            ):
                m.delenv(name, raising=False)
                if name in env:
                    m.setenv(name, env[name])
            reshard = int(envs.TPU_RAIDEN_RESHARD_PORT_BASE)
            dispatch = int(envs.TPU_RAIDEN_STORE_DISPATCH_PORT_BASE)
        others = {int(_arg(args, "--port"))}
        others |= {int(c["kv_port"]) for c in connectors if "kv_port" in c}
        others |= {reshard + r for r in ranks} | {dispatch + r for r in ranks}
        for c in connectors:
            if c["kv_connector"] != "TPURaidenOffloadingConnector":
                continue
            offloading_legs += 1
            base = int(
                c.get("kv_connector_extra_config", {}).get(
                    "raiden_controller_port", raiden_store._DEFAULT_CONTROLLER_PORT
                )
            )
            ports = [base + r for r in ranks]
            try:
                raiden_store.refuse_ephemeral_ports(ports)
            except ValueError as e:
                pytest.fail(f"{label}: the leg would not start: {e}")
            assert not set(ports) & others, (label, ports, sorted(others))
    # Every entry runs at least one offloading prefill leg, so the check above
    # is never vacuous.
    assert offloading_legs > 0


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_point_legs_host_the_reshard_store_in_process(path, monkeypatch):
    """Every leg sets TPU_RAIDEN_RESHARD_IMPL=store: the engine serves its
    reshard store at TPU_RAIDEN_ADVERTISE_HOST, whatever
    TPU_RAIDEN_CONTROLLER_ADDRESS says, and refuses to start without it."""
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector

    entry = _load(path)
    for leg_name in entry["legs"]:
        with monkeypatch.context() as m:
            _leg_env(m, entry, leg_name, "HND")
            m.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "203.0.113.9:47000")
            assert tpu_connector._reshard_store_mode(), leg_name
            address = tpu_connector._resolved_reshard_controller_address(0)
            assert address.startswith("10.0.0.2:"), (leg_name, address)
            m.delenv("TPU_RAIDEN_ADVERTISE_HOST")
            with pytest.raises(ValueError, match="TPU_RAIDEN_ADVERTISE_HOST"):
                tpu_connector._resolved_reshard_controller_address(0)


@pytest.mark.parametrize(
    "point,ssm_dtype,page,expected",
    [
        (1, "bfloat16", None, 2560),
        (8, "bfloat16", None, 640),
        (1, "float32", None, 4608),
        (8, "float32", None, 1152),
        (1, "bfloat16", 128, 2560),
        (8, "bfloat16", 128, 640),
        (1, "float32", 128, 4608),
        (8, "float32", 128, 1152),
        (1, "bfloat16", 256, 2560),
        (8, "bfloat16", 256, 768),
        (1, "float32", 256, 4608),
        (8, "float32", 256, 1280),
    ],
    ids=[
        "p01-bf16-unset",
        "p08-bf16-unset",
        "p01-float32-unset",
        "p08-float32-unset",
        "p01-bf16-page128",
        "p08-bf16-page128",
        "p01-float32-page128",
        "p08-float32-page128",
        "p01-bf16-page256",
        "p08-bf16-page256",
        "p01-float32-page256",
        "p08-float32-page256",
    ],
)
def test_decode_legs_run_their_state_size_under_hnd(point, ssm_dtype, page, expected):
    """Validation README, "Record tree and main" and "Launching an entry":
    under HND a decode leg's page holds 512 bytes per token. With the points'
    bf16 SSM state p01's decode leg runs 2560 tokens (its 1280 is raised) and
    the TP8 decode legs run their 640. With the float32 state of the gates'
    tradeoffs_off arm (main's "auto", the checkpoint's dtype) they run 4608
    and 1152. A kernel page pinned with tpu_kv_transfer rounds the block up to
    a multiple of it: 256 turns the TP8 decode leg's 640 into 768 (20% more
    per block and GDN state slot) and its float32 1152 into 1280, and 128
    keeps every one of them."""
    args = entries.point(entries.point_path(point))["legs"]["decode"]["serve_args"]
    assert _arg(args, "--mamba-ssm-cache-dtype") == "bfloat16"
    block = platform_block_size(
        tp=int(_arg(args, "--tensor-parallel-size")),
        attention_backend=_arg(args, "--attention-backend"),
        block_size=int(_arg(args, "--block-size")),
        ssm_dtype=ssm_dtype,
        kv_cache_dtype=_arg(args, "--kv-cache-dtype"),
        num_speculative_tokens=json.loads(_arg(args, "--speculative-config"))[
            "num_speculative_tokens"
        ],
        kv_cache_layout="LBHNC",
        kernel_page_tokens=page,
    )
    assert block == expected, (point, ssm_dtype, page, block)
