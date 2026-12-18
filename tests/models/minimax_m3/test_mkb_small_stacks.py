"""TPU_MINIMAX_M3_MK_SMALL_STACKS: the MKB layers' o_proj / shared gate_up / shared down weight scales as exact f32
MKB-only stacks (mkb_layout copies) read at the layer row, instead of one PRECAST_SMALL f32 copy per layer."""
import pytest
import torch
from torch import nn

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")
from vllm_torchtpu.layers.adapter import mkb_layout  # noqa: E402


@pytest.fixture(autouse=True)
def _reset():
    mkb_layout.reset()
    yield
    mkb_layout.reset()


def _lin(n):
    m = nn.Module()
    m.weight_scale = nn.Parameter((2.0 ** torch.randint(-8, 2, (n,))).to(torch.bfloat16) * torch.randn(n).to(
        torch.bfloat16), requires_grad=False)
    return m


def _layer():
    ly = nn.Module()
    ly.self_attn = nn.Module()
    ly.self_attn.o_proj, ly.self_attn.qkv_proj = _lin(64), _lin(32)
    ly.block_sparse_moe = nn.Module()
    ly.block_sparse_moe.e_score_correction_bias = nn.Parameter(torch.randn(16), requires_grad=False)
    sh = nn.Module()
    sh.gate_up_proj, sh.down_proj = _lin(48), _lin(64)
    ly.block_sparse_moe.shared_experts = sh
    return ly


def test_stacks_are_exact_rows_and_originals_stay():
    layers = [_layer() for _ in range(5)]
    before = {(i, nm): mb._small_holder(ly, nm).weight_scale.clone() for i, ly in enumerate(layers)
              for nm in mb.SMALL_STACKS}
    assert mb.build_small_stacks(layers) == 3
    assert mb.build_small_stacks(layers) == 0  # idempotent (a second arm)
    for nm, g in mb.SMALL_STACKS.items():
        st = mkb_layout.stack(g)
        assert st.dtype == torch.float32 and tuple(st.shape) == (5, before[(0, nm)].numel())
        assert mkb_layout.stats()["groups"][g]["copy"]
        for i, ly in enumerate(layers):
            mod = mb._small_holder(ly, nm)
            assert mb._stack_row(mod, g) == i
            # the served path keeps its bf16 scale; the stack row is its exact f32 value
            assert mod.weight_scale.dtype == torch.bfloat16 and torch.equal(mod.weight_scale, before[(i, nm)])
            assert torch.equal(st[i], before[(i, nm)].to(torch.float32))


def test_stack_rows_equal_the_precast_copies():
    """Same values as the per-layer PRECAST_SMALL copies they replace (bitwise)."""
    ref = [_layer() for _ in range(3)]
    new = [_layer() for _ in range(3)]
    for a, b in zip(ref, new):
        b.load_state_dict(a.state_dict())
    mb.persist_small_f32(ref)
    mb.build_small_stacks(new)
    for i, (a, b) in enumerate(zip(ref, new)):
        for nm, g in mb.SMALL_STACKS.items():
            want = mb._f32(mb._small_holder(a, nm), "weight_scale").reshape(1, -1)
            got = mkb_layout.stack(g)[i:i + 1]  # the kernel's [L, X] row read (pl.ds(row, 1))
            assert got.dtype == want.dtype and torch.equal(got, want)


def test_persist_skips_stacked_scales_only():
    layers = [_layer() for _ in range(3)]
    mb.build_small_stacks(layers)
    n = mb.persist_small_f32(layers)
    assert n == 3  # only each layer's qkv scale (sq); bias is f32 already
    for ly in layers:
        for nm in mb.SMALL_STACKS:
            mod = mb._small_holder(ly, nm)
            assert mb.F32_COPY + "weight_scale" not in mod._buffers
            assert not any(b is not None and b.dtype == torch.float32 for b in mod._buffers.values())
        assert mb.F32_COPY + "weight_scale" in ly.self_attn.qkv_proj._buffers


def test_without_flag_rows_are_none():
    ly = _layer()
    assert mb._stack_row(ly.self_attn.o_proj, "oproj_s") is None


BASE = {"TPU_MINIMAX_M3_MK_BACKBONE": "1", "TPU_MINIMAX_M3_MK_SMALL_STACKS": "1"}


@pytest.mark.parametrize("extra, refused", [
    ({}, False),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_MODE": "ws"}, True),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_MODE": "attn"}, True),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS": "oproj"}, True),
    ({"TPU_MINIMAX_M3_MK_BACKBONE_PLANS": "x"}, True),
])
def test_env_refusals(extra, refused):
    out = mb.env_refusals({**BASE, **extra})
    assert any("TPU_MINIMAX_M3_MK_SMALL_STACKS" in o for o in out) == refused
