# SPDX-License-Identifier: Apache-2.0
"""EagerJaxOp: repeat calls launch what the jax_op itself launches."""

import jax
import pytest
import torch
from torch_tpu._internal import pallas
from torch_tpu._internal.pallas import pallas as pallas_impl

from vllm_torchtpu.layers.adapter.custom_ops.eager_jax_op import EagerJaxOp


def _scaled_add(x: jax.Array, y: jax.Array, scale: int) -> tuple[jax.Array, jax.Array]:
    return x + y * scale, x * 2


def _bump(cache: jax.Array, delta: jax.Array) -> tuple[jax.Array, jax.Array]:
    return cache + delta, delta * 3


_scaled_add_op = pallas.jax_op("test_eager_jax_op::scaled_add", _scaled_add)
_bump_op = pallas.jax_op("test_eager_jax_op::bump", _bump, donate_argnums=(0,))


def test_refuses_a_plain_callable():
    with pytest.raises(TypeError):
        EagerJaxOp(lambda x: x)


def test_repeat_calls_match_the_op(device):
    if device.type != "tpu":
        pytest.skip("the op launches a TPU kernel")
    fast = EagerJaxOp(_scaled_add_op)
    gen = torch.Generator().manual_seed(0)
    # Each (shape, static) signature is planned on its first call, then reused.
    for rows, scale in ((8, 1), (16, 1), (8, 3), (8, 1), (16, 1), (8, 3)):
        x = torch.randint(-50, 50, (rows, 128), generator=gen, dtype=torch.int32)
        y = torch.randint(-50, 50, (rows, 128), generator=gen, dtype=torch.int32)
        got = fast(x.to(device), y.to(device), scale)
        want = _scaled_add_op(x.to(device), y.to(device), scale)
        assert len(got) == 2
        for a, b in zip(got, want, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(a.cpu(), b.cpu())
        assert torch.equal(got[0].cpu(), x + y * scale)
    assert len(fast._plans) == 3


def test_repeat_calls_donate_like_the_op(device):
    if device.type != "tpu":
        pytest.skip("the op launches a TPU kernel")
    fast = EagerJaxOp(_bump_op)
    cache = torch.zeros(4, 128, dtype=torch.int32).to(device)
    expect = torch.zeros(4, 128, dtype=torch.int32)
    for step in range(1, 4):
        delta = torch.full((4, 128), step, dtype=torch.int32)
        new_cache, tripled = fast(cache, delta.to(device))
        cache = new_cache
        expect += delta
        assert torch.equal(cache.cpu(), expect)
        assert torch.equal(tripled.cpu(), delta * 3)
    assert len(fast._plans) == 1


def test_replans_a_kernel_dropped_from_the_registry(device, monkeypatch):
    if device.type != "tpu":
        pytest.skip("the op launches a TPU kernel")
    fast = EagerJaxOp(_scaled_add_op)
    x = torch.arange(8 * 128, dtype=torch.int32).reshape(8, 128).to(device)
    fast(x, x, 2)
    ((key, plan),) = fast._plans.items()
    registry = pallas_impl.tpu_torch_pallas
    lookup = registry.lookup_custom_kernel
    dropped = [True]

    def once_missing(name, fingerprint):
        if dropped:
            dropped.pop()
            return False
        return lookup(name, fingerprint)

    monkeypatch.setattr(registry, "lookup_custom_kernel", once_missing)
    got, _ = fast(x, x, 2)
    assert not dropped and fast._plans[key] is not plan
    assert torch.equal(got.cpu(), (x * 3).cpu())
