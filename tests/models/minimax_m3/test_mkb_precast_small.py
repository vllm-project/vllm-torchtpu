"""TPU_MINIMAX_M3_MK_PRECAST_SMALL: exact f32 copies of the MKB layers' small bf16 operands, registered at arm."""
import types

import pytest
import torch
from torch import nn

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")


def _lin(n):
    m = nn.Module()
    m.weight_scale = nn.Parameter(torch.randn(n).to(torch.bfloat16), requires_grad=False)
    return m


def _layer(moe=True):
    ly = nn.Module()
    ly.self_attn = nn.Module()
    ly.self_attn.o_proj, ly.self_attn.qkv_proj = _lin(64), _lin(32)
    if moe:
        ly.block_sparse_moe = nn.Module()
        ly.block_sparse_moe.e_score_correction_bias = nn.Parameter(torch.randn(16).to(torch.bfloat16),
                                                                   requires_grad=False)
        sh = nn.Module()
        sh.gate_up_proj, sh.down_proj = _lin(48), _lin(64)
        ly.block_sparse_moe.shared_experts = sh
    return ly


def test_precast_copies_are_exact_and_read():
    layers = [_layer(False), _layer(), _layer()]
    n = mb.persist_small_f32(layers)
    assert n == 2 + 5 + 5
    assert mb.persist_small_f32(layers) == 0  # idempotent
    for ly in layers:
        for mod, nm in mb._small_f32_targets(ly):
            got = mb._f32(mod, nm)
            assert got.dtype == torch.float32
            assert got.shape == (1, getattr(mod, nm).numel())  # the kernel operand shape: no relayout reshape
            assert torch.equal(got.reshape(-1), getattr(mod, nm).to(torch.float32))
            assert got._base is None  # owns its storage: a view buffer costs an eager as_strided per read on TPU
            assert got.is_contiguous()
            assert got is mod._buffers[mb.F32_COPY + nm]  # a buffer: the anchor list (named_buffers) reads it


def test_unarmed_reads_the_original():
    ly = _layer()
    assert mb._f32(ly.self_attn.o_proj, "weight_scale") is ly.self_attn.o_proj.weight_scale


def test_cast_small_is_noop_on_the_precast_shape():
    """_cast_small's reshape(1, -1) leaves the [1, N] f32 copy unchanged (same values, same shape) and still turns an
    unarmed 1-D bf16 operand into the same [1, N] f32 tensor."""
    jnp = pytest.importorskip("jax.numpy")
    ly = _layer()
    raw = ly.block_sparse_moe.shared_experts.gate_up_proj.weight_scale
    want = raw.to(torch.float32).numpy().reshape(1, -1)
    c = types.SimpleNamespace(plus_one=False, plus_one2=False)
    unarmed = {"s1": jnp.asarray(raw.to(torch.float32).numpy()).astype(jnp.bfloat16)}
    mb._cast_small(unarmed, 64, c)
    mb.persist_small_f32([ly])
    armed = {"s1": jnp.asarray(mb._f32(ly.block_sparse_moe.shared_experts.gate_up_proj, "weight_scale").numpy())}
    assert armed["s1"].shape == (1, 48)
    mb._cast_small(armed, 64, c)
    for d in (armed, unarmed):
        assert d["s1"].shape == (1, 48) and d["s1"].dtype == jnp.float32
        assert (d["s1"] == want).all()


def test_c32_oproj_scale_precast_same_bits():
    """The c32 call reads the o_proj scale as its [1, H] f32 copy: the split kernel's operand (reshape(1, -1) f32) and
    the fallback's served o_proj (scale cast to x's dtype) see the same values as from the raw [H] bf16 scale."""
    jnp = pytest.importorskip("jax.numpy")
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage

    ly = _layer()
    raw = ly.self_attn.o_proj.weight_scale
    raw.data = (2.0 ** torch.randint(-8, 2, raw.shape)).to(torch.bfloat16)  # served scales are powers of two
    mb.persist_small_f32([ly])
    cp = mb._f32(ly.self_attn.o_proj, "weight_scale")
    a = jnp.asarray(raw.to(torch.float32).numpy()).astype(jnp.bfloat16)
    b = jnp.asarray(cp.numpy())
    assert (a.reshape(1, -1).astype(jnp.float32) == b.reshape(1, -1).astype(jnp.float32)).all()
    x = jnp.asarray(torch.randn(8, 32).numpy()).astype(jnp.bfloat16)
    w = jnp.asarray(torch.randn(32, 64).numpy()).astype(jnp.float8_e4m3fn)
    ya = oproj_stage.served_oproj_at(x, w, a.reshape(-1))
    yb = oproj_stage.served_oproj_at(x, w, b.reshape(-1))
    assert ya.dtype == yb.dtype and (ya == yb).all()
