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
"""Qwen3.5's kernel levers apply only where they were measured.

The kernel numerics rule (the quantize helpers' reciprocal scale, the grouped
matmul's streamed whole-expert slabs, its tuned FP8 MoE tiling and rhs-scale
hoist) and the few-token MoE kernel change the last bits of the forward pass.
They were measured for Qwen3.5-397B-A17B on TPU7x, the kernel at EP8. Every
other Qwen3.5 checkpoint, device and expert-parallel size (main's CI model,
Qwen3.5-35B-A3B at EP4, among them) keeps main's arithmetic and code. The
validation entries' legs take the kernel numerics; on their decode legs the
few-token kernel arms only once the sequence-parallel row threshold reaches
fused EP v3's gate, which in this tree takes a model that follows each step's
form on an engine without a draft (the legs run an MTP draft, so it is 0
there), and no leg arms the fused MoE decode kernels."""

import pathlib
from types import SimpleNamespace

import pytest
import yaml

import vllm_torchtpu.envs as envs
from tests.layers.adapter.quantization.test_fp8_fused_ep_v3_forward import _setenv
from tests.models.qwen3_5.test_qwen3_5_hooks import _set_moe_env
from vllm_torchtpu.kernels.quantized_matmul import util
from vllm_torchtpu.layers.adapter import fused_moe_ep_v3, sequence_parallel
from vllm_torchtpu.layers.adapter.quantization import moe_lowtok_scores as scores
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.models.qwen3_5 import hooks, settings

pytestmark = pytest.mark.cpu_test

VALIDATION = pathlib.Path(hooks.__file__).parent / "validation"
POINTS = sorted(VALIDATION.glob("p[0-9][0-9]-*.yaml"))
GATES = sorted(VALIDATION.glob("gate-*.yaml"))

QWEN3_5_ARCHS = sorted(settings.ARCHITECTURES)
SHAPE_397B = dict(hooks._CALIBRATED_SHAPE)
# Main's CI checkpoint, Qwen3.5-35B-A3B(-FP8): its text config's shape.
SHAPE_35B = {"num_experts": 256, "hidden_size": 2048, "num_hidden_layers": 40}
ON = (True, True, True)
MAINS = (False, False, False)


@pytest.fixture(autouse=True)
def _mains_default(monkeypatch):
    monkeypatch.setattr(util, "RECIPROCAL_SCALE", False)
    monkeypatch.setattr(
        fused_moe_gmm, "_GMM_FP8_MOE_SCHEDULE", fused_moe_gmm.GmmFp8MoeSchedule()
    )
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: "7x")
    # The few-token kernel's armed cap and the grouped path's routed-ids
    # switch it sets; both start unarmed and are restored after each test.
    monkeypatch.setattr(scores, "_LAYERS", [])
    monkeypatch.setattr(fused_moe_gmm, "_MOE_LOWTOK_MAX_TOKENS", 0)
    monkeypatch.setattr(fused_moe_gmm, "_LOWTOK_ROW_CAPS", {})


def _levers() -> tuple[bool, bool, bool]:
    return util.RECIPROCAL_SCALE, *fused_moe_gmm.gmm_fp8_moe_schedule()


def _model(shape: dict, arch: str = QWEN3_5_ARCHS[0]) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=arch,
        architectures=[arch],
        hf_text_config=SimpleNamespace(**shape),
    )


def _arm(monkeypatch, model, ep_size: int, sequence_parallel: bool = False) -> int:
    """The Qwen3.5 rule for `model` (the patch registry runs it before the
    weights load), then the few-token kernel's prebuild for one MoE layer at
    `ep_size` (1 without expert parallelism); returns the row cap the grouped
    path is armed with."""
    hooks.apply_kernel_numerics(model)
    layer = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        # Not expert-parallel itself, so the prebuild stops at the layer's
        # verdict after the rule has armed (or not armed) the kernel.
        moe_config=SimpleNamespace(
            ep_size=ep_size,
            is_sequence_parallel=sequence_parallel,
            moe_parallel_config=SimpleNamespace(use_ep=False, pcp_size=1),
        ),
    )
    assert scores.prebuild(SimpleNamespace(), layer, "silu") is None
    assert scores.armed_max_tokens() == fused_moe_gmm._MOE_LOWTOK_MAX_TOKENS
    return fused_moe_gmm._MOE_LOWTOK_MAX_TOKENS


# Kernel numerics.


@pytest.mark.parametrize("arch", QWEN3_5_ARCHS)
def test_measured_checkpoint_on_tpu7x_takes_the_kernel_numerics(arch):
    assert hooks.is_measured_target(_model(SHAPE_397B, arch)) is True
    assert hooks.apply_kernel_numerics(_model(SHAPE_397B, arch)) is True
    assert _levers() == ON


@pytest.mark.parametrize("arch", QWEN3_5_ARCHS)
def test_mains_ci_checkpoint_keeps_mains_arithmetic(arch):
    assert hooks.is_measured_target(_model(SHAPE_35B, arch)) is False
    assert hooks.apply_kernel_numerics(_model(SHAPE_35B, arch)) is False
    assert _levers() == MAINS


@pytest.mark.parametrize("key", sorted(SHAPE_397B))
def test_a_checkpoint_that_differs_in_one_dimension_keeps_mains_arithmetic(key):
    shape = dict(SHAPE_397B, **{key: SHAPE_397B[key] // 2})
    assert hooks.apply_kernel_numerics(_model(shape)) is False
    assert _levers() == MAINS


@pytest.mark.parametrize("chip", ["v6e", "v5p", "v5e", None])
def test_the_measured_checkpoint_on_another_device_keeps_mains_arithmetic(
    monkeypatch, chip
):
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: chip)
    assert hooks.apply_kernel_numerics(_model(SHAPE_397B)) is False
    assert _levers() == MAINS


def test_mains_ci_checkpoint_never_reads_the_device(monkeypatch):
    """The shape decides first, so a 35B engine does not query the chip."""

    def _fail():
        raise AssertionError("the chip was read for a checkpoint that is not measured")

    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", _fail)
    assert hooks.apply_kernel_numerics(_model(SHAPE_35B)) is False
    assert _levers() == MAINS


# The few-token MoE kernel.


@pytest.mark.parametrize(
    "shape,ep_size,chip,cap",
    [
        (SHAPE_397B, 8, "7x", 448),
        (SHAPE_397B, 4, "7x", 0),
        (SHAPE_397B, 2, "7x", 0),
        (SHAPE_397B, 8, "v6e", 0),
        (SHAPE_35B, 4, "7x", 0),
        (SHAPE_35B, 8, "7x", 0),
        (SHAPE_35B, 1, "7x", 0),
    ],
    ids=[
        "397b-ep8-tpu7x",
        "397b-ep4-tpu7x",
        "397b-ep2-tpu7x",
        "397b-ep8-v6e",
        "35b-ep4-tpu7x(main-ci)",
        "35b-ep8-tpu7x",
        "35b-ep1-tpu7x",
    ],
)
def test_few_token_kernel_is_armed_only_where_it_was_measured(
    monkeypatch, shape, ep_size, chip, cap
):
    monkeypatch.setattr(hooks.tpu_info, "get_tpu_type", lambda: chip)
    assert _arm(monkeypatch, _model(shape), ep_size) == cap
    # Unarmed, no layer is recorded either: main's MoE path, no summary line.
    assert len(scores._LAYERS) == (1 if cap else 0)


def test_few_token_kernel_needs_expert_parallelism(monkeypatch):
    """Without expert parallelism vLLM gives every MoE layer an
    expert-parallel size of 1, which no rule sets a cap for."""
    assert _arm(monkeypatch, _model(SHAPE_397B), 1) == 0
    assert scores._LAYERS == []


# The validation entries.


def _flag(args: list[str], name: str, default: str) -> str:
    return args[args.index(name) + 1] if name in args else default


def _expert_parallel_size(args: list[str]) -> int:
    """vLLM's expert-parallel size for a leg: its TP x DP x PCP ranks, or 1
    without --enable-expert-parallel."""
    if "--enable-expert-parallel" not in args:
        return 1
    return (
        int(_flag(args, "--tensor-parallel-size", "1"))
        * int(_flag(args, "--data-parallel-size", "1"))
        * int(_flag(args, "--prefill-context-parallel-size", "1"))
    )


def _legs(path: pathlib.Path) -> dict:
    with path.open() as f:
        entry = yaml.safe_load(f)
    if "base_point" not in entry:
        return entry["legs"]
    # A gate takes its legs from its base point; its overrides do not change
    # the layout.
    (point,) = [p for p in POINTS if p.name.startswith(f"p{entry['base_point']:02d}-")]
    overrides = entry["legs"]["decode"].get("serve_args_override", {})
    assert not {"--tensor-parallel-size", "--data-parallel-size"} & set(overrides)
    return _legs(point)


@pytest.mark.parametrize("path", POINTS + GATES, ids=lambda p: p.stem)
def test_validation_legs_take_the_levers_this_tree_gives_them(monkeypatch, path):
    legs = _legs(path)
    # Both legs serve the measured checkpoint on TPU7x: the kernel numerics.
    assert hooks.apply_kernel_numerics(_model(SHAPE_397B)) is True
    assert _levers() == ON
    # The decode leg: EP8 at TP2 or TP8, with its own MoE environment (fused
    # EP v3 and sequence-parallel MoE).
    decode = legs["decode"]
    decode_ep = _expert_parallel_size(decode["serve_args"])
    assert decode_ep == 8
    tp = int(_flag(decode["serve_args"], "--tensor-parallel-size", "1"))
    env = decode["env"]
    _set_moe_env(monkeypatch, env)
    _setenv(monkeypatch, "TPU_MOE_SEQUENCE_PARALLEL", env["TPU_MOE_SEQUENCE_PARALLEL"])
    monkeypatch.setattr(fused_moe_ep_v3, "_tensor_parallel_size", lambda: tp)
    assert tp > 1 and envs.MOE_FUSED_EP_KERNEL_IMPL == "v3"
    # The sequence-parallel row threshold is 0 here, as on these legs in this
    # tree: they run an MTP draft, whose proposer does not record each draft
    # forward's form (sequence_parallel.gates_rows). So fused EP v3 takes the
    # decode legs' sequence-parallel steps from one row, the two kernels
    # cannot meet and the few-token kernel stays off
    # (fused_moe_ep_v3.lowtok_cap_gap): the cap these legs get is 0.
    engine = _model(SHAPE_397B)
    assert _arm(monkeypatch, engine, decode_ep, sequence_parallel=True) == 0
    assert scores._LAYERS == []
    # A threshold below the fused kernel's gate per rank keeps it off too:
    # armed, fused EP v3's check would refuse the cap at weight load.
    gate = fused_moe_ep_v3.step_min_tokens()
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *args: gate * tp - 1)
    assert _arm(monkeypatch, engine, decode_ep, sequence_parallel=True) == 0
    # Once every sequence-parallel step reaches the gate, which the model sets
    # when it follows each step's form, the same leg arms the kernel at 448.
    monkeypatch.setattr(sequence_parallel, "min_rows", lambda *args: gate * tp)
    assert _arm(monkeypatch, engine, decode_ep, sequence_parallel=True) == 448
    fused_moe_ep_v3.check_kernel_threshold(decode_ep, tp, scores.armed_max_tokens())
    # The prefill leg is PP8 x TP1, one expert-parallel rank: no expert
    # parallelism, so the kernel does not serve it.
    assert _expert_parallel_size(legs["prefill"]["serve_args"]) == 1


@pytest.mark.parametrize("drafter", [False, True], ids=["no_draft", "mtp_draft"])
def test_the_dp4_tp2_leg_arms_the_kernel_once_the_model_follows_the_form(
    monkeypatch, drafter
):
    """With the row threshold as sequence_parallel gives it, not patched:
    once the model follows each step's form (the Qwen3.5 model patch calls
    follow_step_form at load) on an engine without a draft, the DP4 x TP2
    layout's threshold (64 rows, 32 per rank) meets fused EP v3's gate there
    (32 rows per rank), and the decode leg arms the few-token kernel at 448
    rows. With an MTP draft the threshold stays 0 until the draft records each
    forward's form (sequence_parallel.DRAFT_RECORDS_STEP_FORM), and the
    kernel stays off."""
    (path,) = [p for p in POINTS if "-dp4tp2-" in p.stem]
    decode = _legs(path)["decode"]
    _set_moe_env(monkeypatch, decode["env"])
    _setenv(
        monkeypatch,
        "TPU_MOE_SEQUENCE_PARALLEL",
        decode["env"]["TPU_MOE_SEQUENCE_PARALLEL"],
    )
    monkeypatch.setattr(fused_moe_ep_v3, "_tensor_parallel_size", lambda: 2)
    monkeypatch.setattr(sequence_parallel, "parallel_layout", lambda *args: (4, 2))
    monkeypatch.setattr(sequence_parallel, "_FOLLOWS_STEP_FORM", False)
    monkeypatch.setattr(sequence_parallel, "_HAS_DRAFTER", False)
    sequence_parallel.follow_step_form()
    sequence_parallel.set_has_drafter(drafter)
    assert sequence_parallel.min_rows() == (0 if drafter else 64)
    cap = _arm(monkeypatch, _model(SHAPE_397B), 8, sequence_parallel=True)
    assert cap == (0 if drafter else 448)


# Point entries whose decode leg is TP8 (their record runs took fused EP v3
# on those legs).
TP8_POINTS = [p for p in POINTS if "-tp8-" in p.stem]


@pytest.mark.parametrize("path", TP8_POINTS, ids=lambda p: p.stem)
def test_tp8_decode_legs_read_fused_ep_v3_from_their_environment(monkeypatch, path):
    """Through the real environment readers, not a patched attribute: each
    TP8 decode leg's environment selects fused EP v3, the MoE kernel its
    record run took."""
    _set_moe_env(monkeypatch, _legs(path)["decode"]["env"])
    assert envs.USE_MOE_FUSED_EP_KERNEL is True
    assert envs.MOE_FUSED_EP_KERNEL_IMPL == "v3"


@pytest.mark.parametrize("path", POINTS, ids=lambda p: p.stem)
def test_no_leg_arms_the_fused_moe_decode_kernels(path):
    """Neither leg sets the switches of the fused MoE decode kernel or the TP
    decode MoE kernel (both off by default), so arming them is a no-op on
    every leg and no layer takes either path."""
    for leg in _legs(path).values():
        env = leg.get("env", {})
        assert env.get("FUSED_MOE_DECODE_KERNEL", "0") in ("0", "false", "False")
        assert env.get("USE_MOE_TP_DECODE_KERNEL", "0") in ("0", "false", "False")
