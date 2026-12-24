# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_WS_R3_STACKS: the ws op's small stacks (o_s, norms, bias, s1, s2, sq) come in as prebuilt
[R, 1, N] f32 copies (arm_ws), so the op body does no per-step [R, N] -> [R, 1, N] f32 relayout; flag off is the old
operand list and the old in-op cast."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.minimax_m3 import mkb_ws


@pytest.fixture(autouse=True)
def _clean():
    mkb_ws._R3.clear()
    yield
    mkb_ws._R3.clear()


def test_flag_off_passes_stacks_through(monkeypatch):
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", raising=False)
    x = torch.randn(60, 6144, dtype=torch.bfloat16)
    assert not mkb_ws.r3_on() and mkb_ws.r3_sub(x) is x


def test_build_and_sub(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1")
    a = torch.randn(60, 6144, dtype=torch.bfloat16)
    b = torch.randn(60, 768, dtype=torch.float32)
    mkb_ws.r3_build([a, b, a])
    assert len(mkb_ws._R3) == 2
    ya, yb = mkb_ws.r3_sub(a), mkb_ws.r3_sub(b)
    assert ya.shape == (60, 1, 6144) and ya.dtype == torch.float32 and ya.is_contiguous()
    assert torch.equal(ya[:, 0], a.float()) and torch.equal(yb[:, 0], b)
    with pytest.raises(RuntimeError, match="no \\[R, 1, N\\] copy"):
        mkb_ws.r3_sub(torch.zeros(4, 8))


def test_build_never_aliases_the_stack(monkeypatch):
    """An f32 stack's copy is new storage (reshape / .to(f32) / .contiguous alone return views): the anchor passes both
    the stack and the copy, and two graph inputs on one buffer are aliased program arguments."""
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1")
    b = torch.randn(60, 768, dtype=torch.float32)
    old = b.reshape(60, 1, -1).to(torch.float32).contiguous()
    assert old.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()  # the old build: a view (control)
    mkb_ws.r3_build([b])
    y = mkb_ws.r3_sub(b)
    assert y.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    assert torch.equal(y[:, 0], b)
    b.add_(1.0)  # no shared storage: the copy keeps the build-time values
    assert not torch.equal(y[:, 0], b)


def test_r3_arg_same_bits_both_forms():
    x = np.random.default_rng(0).standard_normal((60, 6144)).astype(np.float32)
    xb = jnp.asarray(x, jnp.bfloat16)
    old = mkb_ws.r3_arg(xb)  # flag off: the in-op cast
    pre = mkb_ws.r3_arg(jnp.asarray(np.asarray(xb.astype(jnp.float32)).reshape(60, 1, 6144)))  # flag on: identity
    assert old.shape == pre.shape == (60, 1, 6144) and old.dtype == pre.dtype == jnp.float32
    assert np.array_equal(np.asarray(old).view(np.uint32), np.asarray(pre).view(np.uint32))
    with pytest.raises(ValueError, match="must be f32"):
        mkb_ws.r3_arg(jnp.zeros((60, 1, 8), jnp.bfloat16))


def test_r3_args_are_ws_args():
    assert set(mkb_ws.R3_ARGS) <= set(mkb_ws.ws_args("ep")) and set(mkb_ws.R3_ARGS) <= set(mkb_ws.ws_args("tp"))


def test_r3_touch_reads_every_copy_and_keeps_h(monkeypatch):
    """Every trace reads the copies (one element each) and h is unchanged; flag off: h itself."""
    h = torch.randn(8, 64, dtype=torch.bfloat16)
    monkeypatch.delenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", raising=False)
    assert mkb_ws.r3_touch(h) is h
    monkeypatch.setenv("TPU_MINIMAX_M3_MK_WS_R3_STACKS", "1")
    a = torch.randn(5, 64, dtype=torch.float32)
    b = -torch.rand(5, 32, dtype=torch.bfloat16) - 1
    mkb_ws.r3_build([a, b])
    out = mkb_ws.r3_touch(h)
    assert out.dtype == h.dtype and torch.equal(out, h)
    f = torch.compile(mkb_ws.r3_touch, backend="eager", fullgraph=True)
    assert torch.equal(f(h), h)
    reads = []
    real = torch.Tensor.reshape

    def spy(self, *s):
        reads.append(self.data_ptr())
        return real(self, *s)

    monkeypatch.setattr(torch.Tensor, "reshape", spy)
    mkb_ws.r3_touch(h)
    assert sorted(reads) == sorted(y.data_ptr() for y in mkb_ws.r3_stacks())
