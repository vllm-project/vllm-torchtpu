# SPDX-License-Identifier: Apache-2.0
"""Freeing the MTP layer's MLP on a pass-1-only worker (TPU_PP_MTP_PASS1_ONLY).

CPU tests of spec_decode/mtp_mlp_release.py on a module tree shaped like
vLLM's DeepSeekMTP: the MLP is freed once every reference the release knows
of is gone (the module, vLLM's MoE lists, the static forward context entry
and the shared-experts cycle); one it does not know of is named; on a TPU
device the free-memory change is measured after the deferred work settles;
and the runner's load-time step keys on the drafter's own flag.
"""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from vllm_torchtpu.spec_decode import mtp_mlp_release as release

HIDDEN = 8
NUM_EXPERTS = 4
RUNNER_NAME = "model.layers.78.mlp.experts"
ATTN_NAME = "model.layers.78.mtp_block.self_attn.attn"


class _SharedExperts(nn.Module):
    """vLLM's shared-experts wrapper: holds the shared-experts MLP, and its
    overlap check is a closure over the MoE runner that owns it."""

    def __init__(self, layer, can_overlap):
        super().__init__()
        self._layer = layer
        self._can_overlap = can_overlap


class _MoeRunner(nn.Module):
    """vLLM's MoE runner (the MLP's `experts`): routed experts with weights
    and scales, the gate, and shared experts whose closure points back at the
    runner. It registers itself in the static forward context under its vLLM
    prefix, which has no `mtp_block`."""

    layer_name = RUNNER_NAME

    def __init__(self, gate, shared_experts):
        super().__init__()
        self.gate = gate
        self.routed_experts = nn.Module()
        for name, shape in (
            ("w13_weight", (NUM_EXPERTS, 2 * HIDDEN, HIDDEN)),
            ("w2_weight", (NUM_EXPERTS, HIDDEN, HIDDEN)),
            ("w13_weight_scale", (NUM_EXPERTS, 2 * HIDDEN)),
            ("w2_weight_scale", (NUM_EXPERTS, HIDDEN)),
        ):
            self.routed_experts.register_parameter(
                name, nn.Parameter(torch.zeros(shape), requires_grad=False)
            )
        # The decode kernels' arming registers aliases of weights as buffers.
        self.routed_experts.register_buffer(
            "_w13_alias", self.routed_experts.w13_weight.data, persistent=False
        )
        self._shared_experts = _SharedExperts(shared_experts, lambda: self.gate)


def _mtp():
    """A one-layer MTP draft with a DeepseekV2MoE-shaped MLP, and the
    target's and draft's compilation configs. The draft's is a shallow copy
    of the target's, so the static forward context is the same dict."""
    block = nn.Module()
    block.input_layernorm = nn.RMSNorm(HIDDEN)
    block.self_attn = nn.Linear(HIDDEN, HIDDEN, bias=False)
    mlp = nn.Module()
    mlp.gate = nn.Linear(HIDDEN, NUM_EXPERTS, bias=False)
    mlp.shared_experts = nn.Linear(HIDDEN, HIDDEN, bias=False)
    mlp.experts = _MoeRunner(mlp.gate, mlp.shared_experts)
    block.mlp = mlp
    layer = nn.Module()
    layer.mtp_block = block
    predictor = nn.Module()
    predictor.layers = nn.ModuleDict({"78": layer})
    predictor.mtp_start_layer_idx = 78
    mtp = nn.Module()
    mtp.model = predictor
    mtp.moe_layers = [mlp.experts]
    mtp.moe_mlp_layers = [mlp]
    mtp.num_moe_layers = 1
    mtp.num_expert_groups = 1
    mtp.num_logical_experts = NUM_EXPERTS
    attn = object()
    context = {RUNNER_NAME: mlp.experts, ATTN_NAME: attn}
    target_config = SimpleNamespace(
        static_forward_context=context,
        static_all_moe_layers=[RUNNER_NAME, "model.layers.3.mlp.experts"],
    )
    draft_config = SimpleNamespace(
        static_forward_context=context,
        static_all_moe_layers=list(target_config.static_all_moe_layers),
    )
    return mtp, attn, target_config, draft_config


def _block(mtp):
    return mtp.model.layers["78"].mtp_block


def _logs(monkeypatch):
    logs = {"info": [], "warning": []}
    for level, seen in logs.items():
        monkeypatch.setattr(
            release.logger, level, lambda msg, *a, seen=seen: seen.append(msg % a)
        )
    return logs


def _alive(refs) -> int:
    # Bools, not the tensors: an assert's temporaries would keep them alive.
    return sum(ref() is not None for ref in refs)


def test_vllm_moe_runner_is_a_module_in_the_mlp_tree():
    """The release's premise, guarded on a vLLM pin bump: the MoE runner is a
    module in the MLP's tree, so identity also finds its context entry and
    the walk over the MLP's modules reaches its shared-experts cycle."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    assert issubclass(MoERunner, nn.Module)


def test_release_mtp_mlp_frees_the_experts(monkeypatch):
    """The MLP is freed once its references go: the module, vLLM's MoE lists
    and the runner entry in the shared static forward context."""
    logs = _logs(monkeypatch)
    mtp, attn, target_config, draft_config = _mtp()
    block = _block(mtp)
    refs = [weakref.ref(t) for t in block.mlp.parameters()]
    gc.collect()
    # The gate, the shared experts and four routed-expert tensors.
    assert _alive(refs) == 6

    survivors = release.release_mtp_mlp(mtp, (target_config, draft_config))

    assert survivors == 0
    assert _alive(refs) == 0
    assert logs["warning"] == []
    (released,) = logs["info"]
    assert released.startswith(
        "Released the MTP layer's MLP (model.layers.78.mtp_block.mlp, "
    )
    assert "survivors=0, shared_kept=0" in released
    assert "measured_free_delta" not in released
    assert released.endswith("this worker runs only the draft's KV-only pass.")
    assert mtp.moe_layers == [] and mtp.moe_mlp_layers == []
    assert mtp.num_moe_layers == mtp.num_expert_groups == 0
    assert mtp.num_logical_experts == 0
    assert target_config.static_forward_context == {ATTN_NAME: attn}
    assert target_config.static_all_moe_layers == ["model.layers.3.mlp.experts"]
    assert draft_config.static_all_moe_layers == ["model.layers.3.mlp.experts"]
    with pytest.raises(RuntimeError, match="TPU_PP_MTP_PASS1_ONLY=0"):
        block.mlp(torch.zeros(1, HIDDEN))
    # The rest of the layer, which pass 1 reads, is untouched.
    assert isinstance(block.input_layernorm, nn.RMSNorm)
    assert isinstance(block.self_attn, nn.Linear)


@pytest.mark.parametrize("found_by", ["name", "identity"])
def test_release_mtp_mlp_finds_the_runner_entry_by_name_or_identity(
    monkeypatch, found_by
):
    """Each check alone drops the entry: vLLM's key holding something other
    than the runner module, or the runner module under another key."""
    _logs(monkeypatch)
    mtp, attn, target_config, draft_config = _mtp()
    context = target_config.static_forward_context
    runner = context.pop(RUNNER_NAME)
    if found_by == "name":
        context[RUNNER_NAME] = object()
    else:
        context["model.layers.78.mtp_block.mlp.experts"] = runner
    del runner

    survivors = release.release_mtp_mlp(mtp, (target_config, draft_config))

    assert context == {ATTN_NAME: attn}
    assert survivors == 0


def test_release_mtp_mlp_names_what_it_could_not_free(monkeypatch):
    """A reference the release does not know of keeps the tensors alive; it
    says so, with their names, and the info line counts them."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _mtp()
    holder = [_block(mtp).mlp.experts.routed_experts]
    kept_bytes = sum(p.numel() * p.element_size() for p in holder[0].parameters())

    survivors = release.release_mtp_mlp(mtp, (target_config, draft_config))

    # Four parameters and the buffer aliasing one of them (its bytes once).
    assert survivors == 5
    (warning,) = logs["warning"]
    assert "are still referenced, so their memory is not freed" in warning
    assert "routed_experts.w13_weight" in warning
    assert "shared_experts.weight" not in warning
    assert f"({kept_bytes} bytes; referrer types:" in warning
    assert "survivors=5, shared_kept=0" in logs["info"][0]
    del holder


def test_release_mtp_mlp_counts_an_aliased_buffer_once():
    mtp, _, target_config, draft_config = _mtp()
    mlp = _block(mtp).mlp
    expected = sum(p.numel() * p.element_size() for p in mlp.parameters())
    del mlp

    _, nbytes, refs, num_shared = release._detach_mlp(
        mtp, (target_config, draft_config)
    )

    assert "experts.routed_experts._w13_alias" in refs
    assert nbytes == expected
    assert num_shared == 0


# What the TP decode MoE kernels' arming registers on every layer it arms
# (moe_tp_decode `_rank_tensor` / `_e0_tensor`): one process-wide rank tensor
# and one expert-offset tensor per offset, held by the module's globals.
_ARMED_RANK = torch.tensor([[0]], dtype=torch.int32)
_ARMED_E0 = torch.tensor([[0]], dtype=torch.int32)


def _arm(routed_experts):
    routed_experts.register_buffer("_tp_decode_rank", _ARMED_RANK, persistent=False)
    routed_experts.register_buffer("_tp_decode_e0", _ARMED_E0, persistent=False)


def _armed_target():
    """A target with one armed MoE layer, whose routed experts hold the same
    process-wide buffers."""
    routed = nn.Module()
    routed.register_parameter(
        "w13_weight", nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    )
    _arm(routed)
    layer = nn.Module()
    layer.routed_experts = routed
    target = nn.Module()
    target.layers = nn.ModuleList([layer])
    return target


def _armed_mtp():
    """`_mtp()` after the arming reached the drafter's MoE layer too."""
    mtp, attn, target_config, draft_config = _mtp()
    _arm(_block(mtp).mlp.experts.routed_experts)
    return mtp, attn, target_config, draft_config


def test_release_mtp_mlp_keeps_buffers_armed_layers_share(monkeypatch):
    """The arming's process-wide buffers on the drafter's routed experts are
    not the MLP's to free: the target's armed layers hold them too. They are
    kept and counted as shared, and the MLP's own tensors are freed, with
    survivors=0 and no warning."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _armed_mtp()
    target = _armed_target()
    refs = [weakref.ref(t) for t in _block(mtp).mlp.parameters()]

    survivors = release.release_mtp_mlp(
        mtp, (target_config, draft_config), shared_with=(target,)
    )

    assert survivors == 0
    assert _alive(refs) == 0
    assert logs["warning"] == []
    (released,) = logs["info"]
    assert "survivors=0, shared_kept=2" in released
    routed = target.layers[0].routed_experts
    assert routed._tp_decode_rank is _ARMED_RANK
    assert routed._tp_decode_e0 is _ARMED_E0


def test_release_mtp_mlp_leaves_shared_buffers_out_of_its_bytes():
    mtp, _, target_config, draft_config = _armed_mtp()
    mlp = _block(mtp).mlp
    expected = sum(p.numel() * p.element_size() for p in mlp.parameters())
    del mlp

    _, nbytes, refs, num_shared = release._detach_mlp(
        mtp, (target_config, draft_config), (_armed_target(),)
    )

    assert num_shared == 2
    assert nbytes == expected
    assert not any("_tp_decode_" in name for name in refs)


def test_release_mtp_mlp_counts_an_armed_buffer_no_module_shares(monkeypatch):
    """Without a module outside the MLP that holds them, the process-wide
    buffers are survivors like any other: the warning names them and their
    bytes. This is why the runner passes its target in."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _armed_mtp()

    survivors = release.release_mtp_mlp(mtp, (target_config, draft_config))

    assert survivors == 2
    (warning,) = logs["warning"]
    assert "are still referenced, so their memory is not freed" in warning
    assert "experts.routed_experts._tp_decode_rank" in warning
    assert "(8 bytes; referrer types:" in warning
    assert "survivors=2, shared_kept=0" in logs["info"][0]


def test_release_mtp_mlp_measures_the_device_after_a_sync(monkeypatch):
    """On a TPU device, earlier work settles before the first reading,
    deferred work is materialized before the collection, and the logged
    delta is what the device reports."""
    logs = _logs(monkeypatch)
    calls = []
    free = iter([10 * 2**30, 19 * 2**30])

    def free_bytes(device):
        calls.append("free")
        return next(free)

    monkeypatch.setattr(release, "_free_bytes", free_bytes)
    monkeypatch.setattr(
        release, "synchronize_tensors", lambda: calls.append("sync_tensors")
    )
    monkeypatch.setattr(
        release, "synchronize_device", lambda: calls.append("sync_device")
    )
    monkeypatch.setattr(release.gc, "collect", lambda: calls.append("collect"))
    mtp, _, target_config, draft_config = _mtp()

    survivors = release.release_mtp_mlp(
        mtp, (target_config, draft_config), SimpleNamespace(type="tpu")
    )

    assert calls == [
        "sync_tensors",
        "sync_device",
        "free",
        "sync_tensors",
        "collect",
        "sync_device",
        "free",
    ]
    # With the collection a no-op here, breaking the shared-experts cycle is
    # what frees the tensors.
    assert survivors == 0
    assert (
        "device free 10.00 -> 19.00 GiB, measured_free_delta=+9.00 GiB"
        in logs["info"][0]
    )


def _drafter(mtp, draft_config, pass1_only=True):
    from vllm_torchtpu.spec_decode.eagle3 import Eagle3Proposer

    drafter = MagicMock(spec=Eagle3Proposer)
    drafter._pass1_only = pass1_only
    drafter.draft_model = mtp
    drafter.draft_vllm_config = SimpleNamespace(compilation_config=draft_config)
    return drafter


def test_release_step_frees_the_mlp_with_shared_config_lists(monkeypatch):
    """The runner's load-time step on a pass-1-only drafter. The draft's
    compilation config is a shallow copy of the target's, so the static
    forward context and the MoE name list are the same objects."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, _ = _mtp()
    draft_config = SimpleNamespace(**vars(target_config))
    refs = [weakref.ref(t) for t in _block(mtp).mlp.parameters()]

    survivors = release.release_pass1_only_mtp_mlp(
        _drafter(mtp, draft_config),
        SimpleNamespace(compilation_config=target_config),
        SimpleNamespace(enable_eplb=False),
        torch.device("cpu"),
    )

    assert survivors == 0
    assert _alive(refs) == 0
    assert draft_config.static_all_moe_layers is target_config.static_all_moe_layers
    assert target_config.static_all_moe_layers == ["model.layers.3.mlp.experts"]
    assert "survivors=0" in logs["info"][0]


def test_release_step_counts_buffers_the_target_shares_as_kept(monkeypatch):
    """The runner passes its target in, so an armed drafter's release
    reports survivors=0."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _armed_mtp()

    survivors = release.release_pass1_only_mtp_mlp(
        _drafter(mtp, draft_config),
        SimpleNamespace(compilation_config=target_config),
        SimpleNamespace(enable_eplb=False),
        torch.device("cpu"),
        target_model=_armed_target(),
    )

    assert survivors == 0
    assert logs["warning"] == []
    assert "survivors=0, shared_kept=2" in logs["info"][0]


@pytest.mark.parametrize("case", ["no_drafter", "full_layer", "not_eagle3", "mock"])
def test_release_step_keeps_the_mlp_unless_the_drafter_runs_pass_1_alone(
    monkeypatch, case
):
    """A stage without a drafter, a drafter that fell back to the full layer
    (or runs with TPU_PP_MTP_PASS1_ONLY=0), and any other drafter keep it."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _mtp()
    drafter = {
        "no_drafter": None,
        "full_layer": _drafter(mtp, draft_config, pass1_only=False),
        "not_eagle3": SimpleNamespace(draft_model=mtp),
        # A flag that is not a bool is not a pass-1-only drafter.
        "mock": MagicMock(),
    }[case]
    refs = [weakref.ref(t) for t in _block(mtp).mlp.parameters()]

    survivors = release.release_pass1_only_mtp_mlp(
        drafter,
        SimpleNamespace(compilation_config=target_config),
        SimpleNamespace(enable_eplb=False),
        torch.device("cpu"),
    )

    assert survivors is None
    assert _alive(refs) == 6
    assert RUNNER_NAME in target_config.static_forward_context
    assert logs == {"info": [], "warning": []}


def test_release_step_keeps_the_mlp_under_eplb(monkeypatch):
    """EPLB walks the draft's MoE layers, so the MLP stays, with a warning."""
    logs = _logs(monkeypatch)
    mtp, _, target_config, draft_config = _mtp()
    refs = [weakref.ref(t) for t in _block(mtp).mlp.parameters()]

    survivors = release.release_pass1_only_mtp_mlp(
        _drafter(mtp, draft_config),
        SimpleNamespace(compilation_config=target_config),
        SimpleNamespace(enable_eplb=True),
        torch.device("cpu"),
    )

    assert survivors is None
    assert _alive(refs) == 6
    assert mtp.moe_layers and RUNNER_NAME in target_config.static_forward_context
    assert logs["info"] == []
    assert logs["warning"] == [
        "EPLB is on: the pass-1-only MTP draft keeps its MLP in HBM."
    ]
