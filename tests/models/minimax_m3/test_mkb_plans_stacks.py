# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_PLANS_STACKS: an extra MODE=full plan next to a MODE=ws main plan reads its o_proj / shared
weights at the layer row of the ws plan's MKB-only copies and its scales from exact f32 copies built for it. The
rows must hold the module's own tensors bit for bit, and the modules keep their tensors (the served XLA readers and
the ws program are unchanged)."""
import pytest
import torch
from torch import nn

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")
from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.layers.adapter import mkb_layout  # noqa: E402


@pytest.fixture(autouse=True)
def _reset():
    mkb_layout.reset()
    yield
    mkb_layout.reset()


def _lin(n_out, n_in, wdt=torch.bfloat16):
    m = nn.Module()
    m.weight = nn.Parameter(torch.randn(n_out, n_in).to(wdt), requires_grad=False)
    m.weight_scale = nn.Parameter((2.0 ** torch.randint(-8, 2, (n_out,))).to(torch.bfloat16) * torch.randn(
        n_out).to(torch.bfloat16), requires_grad=False)
    return m


def _layer(moe=True):
    ly = nn.Module()
    ly.self_attn = nn.Module()
    ly.self_attn.o_proj = _lin(64, 32)
    ly.is_moe_layer = moe
    if moe:
        ly.block_sparse_moe = nn.Module()
        sh = nn.Module()
        sh.gate_up_proj, sh.down_proj = _lin(48, 64), _lin(64, 24)
        ly.block_sparse_moe.shared_experts = sh
    return ly


def _ws_copies(layers):
    """What mkb_layout.arm builds under MODE=ws + XLA_STACKS=oproj+shared: MKB-only copies, o_proj rows = decoder
    layer, shared rows = MoE layer index."""
    moe = [ly for ly in layers if ly.is_moe_layer]
    mkb_layout.restack_linears("oproj", [ly.self_attn.o_proj for ly in layers], copy=True)
    mkb_layout.restack_linears("sh_gu", [ly.block_sparse_moe.shared_experts.gate_up_proj for ly in moe], copy=True)
    mkb_layout.restack_linears("sh_dn", [ly.block_sparse_moe.shared_experts.down_proj for ly in moe], copy=True)


def _model(n_dense=3, n_moe=6):
    return [_layer(False) for _ in range(n_dense)] + [_layer(True) for _ in range(n_moe)]


def test_flag_off_by_default():
    assert envs.TPU_MINIMAX_M3_MK_PLANS_STACKS is False
    assert envs.TPU_MINIMAX_M3_MK_PLANS_STACKS_WEIGHTS is False


def test_default_is_scales_only():
    """mb3b: the scale stacks win, the weight stacks lose; without PLANS_STACKS_WEIGHTS the ws weight copies stay
    unused even when they would qualify, and the modules keep their weights as per-layer operands."""
    layers = _model()
    _ws_copies(layers)
    assert dict(mb.build_plan_stacks(layers[3:])) == {"o_s": "pl_oproj_s", "s1": "pl_sh_gu_s", "s2": "pl_sh_dn_s"}


def test_weights_flag_adds_weight_stacks(monkeypatch):
    layers = _model()
    _ws_copies(layers)
    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_MK_PLANS_STACKS_WEIGHTS", True, raising=False)
    assert set(dict(mb.build_plan_stacks(layers[3:]))) == {"o_w", "o_s", "w1", "s1", "w2", "s2"}


def test_copy_rows_recorded_only_for_copies():
    a, b = _lin(8, 4), _lin(8, 4)
    mkb_layout.restack("cp", [(a, "weight"), (b, "weight")], copy=True)
    assert (mkb_layout.copy_row(a, "cp"), mkb_layout.copy_row(b, "cp")) == (0, 1)
    assert mkb_layout.row(a, "cp") is None and isinstance(a.weight, torch.Tensor)  # copy: no row, tensor stays
    c, d = _lin(8, 4), _lin(8, 4)
    mkb_layout.restack("mv", [(c, "weight"), (d, "weight")])
    assert mkb_layout.row(d, "mv") == 1 and mkb_layout.copy_row(d, "mv") is None


def test_plan_stacks_rows_are_the_modules_tensors():
    layers = _model()
    before = {(i, nm): (mb._linear_holder(ly, nm).weight.clone(), mb._linear_holder(ly, nm).weight_scale.clone())
              for i, ly in enumerate(layers) if ly.is_moe_layer for nm in ("o_w", "w1", "w2")}
    _ws_copies(layers)
    first = 3
    stacks = dict(mb.build_plan_stacks(layers[first:], weights=True))
    assert stacks == {"o_w": "oproj_w", "o_s": "pl_oproj_s", "w1": "sh_gu_w", "s1": "pl_sh_gu_s",
                      "w2": "sh_dn_w", "s2": "pl_sh_dn_s"}
    for nm in ("o_s", "s1", "s2"):
        assert mkb_layout.stack(stacks[nm]).dtype == torch.float32
    for i, ly in enumerate(layers[first:], start=first):
        for w, sc in (("o_w", "o_s"), ("w1", "s1"), ("w2", "s2")):
            mod = mb._linear_holder(ly, w)
            rw, rs = mb._stack_row(mod, stacks[w]), mb._stack_row(mod, stacks[sc])
            # the weight row: the ws copy (o_proj by decoder layer, shared by MoE index); the scale row: mkb_layers
            assert rw == (i if w == "o_w" else i - first) and rs == i - first
            assert torch.equal(mkb_layout.stack(stacks[w])[rw].view(torch.int16), before[(i, w)][0].view(torch.int16))
            assert torch.equal(mkb_layout.stack(stacks[sc])[rs], before[(i, w)][1].to(torch.float32))
            # the modules keep their own tensors, unchanged
            assert torch.equal(mod.weight.view(torch.int16), before[(i, w)][0].view(torch.int16))
            assert mod.weight_scale.dtype == torch.bfloat16 and torch.equal(mod.weight_scale, before[(i, w)][1])


def test_offsets_map_l0_to_the_rows():
    """_arm_full stores offs = row - l0 per name; the layer kernel reads stack[l0 + off]: the module's row."""
    layers = _model()
    _ws_copies(layers)
    first = 3
    stacks = dict(mb.build_plan_stacks(layers[first:], weights=True))
    for i, ly in enumerate(layers[first:], start=first):
        l0 = i - first  # RESTACK Kernel A row form (ka_row): MoE index
        for nm, g in stacks.items():
            mod = mb._linear_holder(ly, nm)
            off = int(mb._stack_row(mod, g)) - l0
            ref = mod.weight if nm in mb.PLAN_WEIGHT_STACKS else mod.weight_scale.to(torch.float32)
            assert torch.equal(mkb_layout.stack(g)[l0 + off].float(), ref.float())


def test_no_ws_copy_scales_only():
    layers = _model()
    stacks = dict(mb.build_plan_stacks(layers[3:], weights=True))
    assert set(stacks) == {"o_s", "s1", "s2"}


def test_weight_copy_of_another_dtype_is_not_used():
    layers = _model()
    moe = [ly for ly in layers if ly.is_moe_layer]
    mkb_layout.restack("oproj_w", [(ly.self_attn.o_proj, "weight") for ly in layers], copy=True, cast=torch.float32)
    mkb_layout.restack_linears("sh_gu", [ly.block_sparse_moe.shared_experts.gate_up_proj for ly in moe], copy=True)
    stacks = dict(mb.build_plan_stacks(layers[3:], weights=True))
    assert "o_w" not in stacks and stacks["w1"] == "sh_gu_w" and "w2" not in stacks


def test_weight_copy_missing_a_layer_is_not_used():
    layers = _model()
    mkb_layout.restack_linears("oproj", [ly.self_attn.o_proj for ly in layers[:-1]], copy=True)
    assert "o_w" not in dict(mb.build_plan_stacks(layers[3:], weights=True))


def test_stack_row_precedence():
    m = _lin(8, 4)
    m.__dict__[mkb_layout.COPY_ROWS_ATTR] = {"g": 5}
    assert mb._stack_row(m, "g") == 5
    m.__dict__[mb.SMALL_ROWS] = {"g": 3}
    assert mb._stack_row(m, "g") == 3
    m.__dict__[mkb_layout.ROWS_ATTR] = {"g": 1}
    assert mb._stack_row(m, "g") == 1


def test_site_operands_reads_plan_groups():
    """The extra plan's stacked operands come from plan.stack_groups, the main plan's from _XLA_STACK."""
    import inspect

    src = inspect.getsource(mb._site_operands)
    assert "plan.stack_groups" in src
    assert mb.Plan(first=0, sites=[], mesh=None, axis="x", n=1, mode="full", stack=()).stack_groups == ()
