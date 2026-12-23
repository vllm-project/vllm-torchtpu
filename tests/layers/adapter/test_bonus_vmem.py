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
"""TPU_SAMPLER_BONUS_VMEM_KERNEL.

CPU: the kernel (interpret mode) returns the token of the XLA sampler it
replaces (`rejection_sampler.sample_bonus` with top-p, keyed uniforms, the
`topp_vmem` threshold), op for op in JAX, on random, tied and greedy rows,
for one row (one-row search order) and two rows (window order); a wrong key
must change tokens. TPU (torch_tpu): `sample_bonus_vmem` against
`sample_bonus` compiled by torch_tpu, bit for bit."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from vllm_torchtpu.layers.adapter.sample import bonus_vmem as bv
from vllm_torchtpu.layers.adapter.sample import topp_vmem as tv

V = 200064
_TINY = float(np.finfo(np.float32).tiny)
_EPS = float(np.finfo(np.float32).eps)


def _reference(logits, temps, top_p, keys):
    """`sample_bonus` (no top-k, TPU_SAMPLER_TOPP_VMEM_KERNEL) in JAX."""
    is_greedy = temps.astype(jnp.float32) <= jnp.asarray(1e-5, jnp.bfloat16).astype(
        jnp.float32
    )
    safe = jnp.where(temps == 0, jnp.ones_like(temps), temps)
    scaled = logits / safe
    m = jnp.max(scaled, axis=-1, keepdims=True).astype(jnp.float32)
    e = jnp.exp(scaled.astype(jnp.float32) - m)
    probs = (e * (1.0 / jnp.sum(e, axis=-1, keepdims=True))).astype(jnp.bfloat16)
    thr = tv.vmem_threshold(probs, top_p[:, 0], interpret=True)
    topp = jnp.where(
        probs.astype(jnp.float32) >= thr[:, None],
        scaled,
        jnp.full_like(scaled, bv.MASKED_LOGIT),
    )
    masked = jnp.where(top_p < 1.0, topp, scaled)
    ids = lax.broadcasted_iota(jnp.int32, (1, logits.shape[1]), 1)
    u = jnp.clip(bv.keyed_uniform(ids, keys[:, None]), _TINY, 1.0 - _EPS)
    noisy = masked.astype(jnp.float32) + (-jnp.log(-jnp.log(u)))
    final = jnp.where(is_greedy, logits.astype(jnp.float32), noisy)
    return jnp.argmax(final, axis=-1).astype(jnp.int32)


def _kernel(logits, temps, top_p, keys):
    """`rejection_sampler.sample_bonus_vmem`'s graph in JAX."""
    rows = logits.shape[0]
    is_greedy = temps.astype(jnp.float32) <= jnp.asarray(1e-5, jnp.bfloat16).astype(
        jnp.float32
    )
    safe = jnp.where(temps == 0, jnp.ones_like(temps), temps)
    scaled = logits / safe
    m = jnp.max(scaled, axis=-1, keepdims=True).astype(jnp.float32)
    s = jnp.sum(jnp.exp(scaled.astype(jnp.float32) - m), axis=-1, keepdims=True)
    tiles = V // bv.LANES
    slab = jnp.pad(
        logits.reshape(rows, tiles, bv.LANES),
        ((0, 0), (0, bv.slab_rows(V) - tiles), (0, 0)),
    )
    fscal = jnp.concatenate([safe.astype(jnp.float32), top_p, m, 1.0 / s], axis=1)
    iscal = jnp.concatenate(
        [keys[:, None], is_greedy.astype(jnp.int32), (top_p < 1.0).astype(jnp.int32)],
        axis=1,
    )
    return bv.bonus_sample(slab, fscal, iscal, vocab=V, interpret=True)


def _case(rng, kind, rows):
    if kind == "broad":
        x = rng.standard_normal((rows, V)) * 3
    elif kind == "ties":  # coarse values: many exact ties at the max
        x = np.round(rng.standard_normal((rows, V)) * 2) / 2
    else:  # all equal (greedy below): the lowest id wins
        x = np.full((rows, V), 1.5)
    logits = jnp.asarray(x, jnp.bfloat16)
    temps = np.array([[1.0], [0.7]][:rows], np.float32)
    if kind == "equal":
        temps[:] = 0.0
    top_p = np.array([[0.95], [0.5]][:rows], np.float32)
    keys = rng.integers(-(2**31), 2**31 - 1, size=(rows,), dtype=np.int64).astype(
        np.int32
    )
    return (
        logits,
        jnp.asarray(temps, jnp.bfloat16),
        jnp.asarray(top_p),
        jnp.asarray(keys),
    )


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("kind", ["broad", "ties", "equal"])
def test_kernel_matches_reference(rows, kind):
    rng = np.random.default_rng(rows * 7 + len(kind))
    logits, temps, top_p, keys = _case(rng, kind, rows)
    want = _reference(logits, temps, top_p, keys)
    got = _kernel(logits, temps, top_p, keys)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    if kind == "equal":
        np.testing.assert_array_equal(np.asarray(got), np.zeros(rows, np.int32))


def test_wrong_key_is_caught():
    """Negative control: the comparison sees the keyed noise."""
    rng = np.random.default_rng(11)
    logits, temps, top_p, keys = _case(rng, "broad", 2)
    want = _reference(logits, temps, top_p, keys)
    got = _kernel(logits, temps, top_p, keys + 1)
    assert np.any(np.asarray(got) != np.asarray(want))


def test_rejects_unknown_order():
    with pytest.raises(ValueError):
        bv.bonus_sample(
            jnp.zeros((3, bv.slab_rows(V), 128), jnp.bfloat16),
            jnp.zeros((3, 4), jnp.float32),
            jnp.zeros((3, 3), jnp.int32),
            vocab=V,
        )


def _torch_tpu():
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _torch_tpu(), reason="needs torch_tpu on a TPU")
@pytest.mark.parametrize("rows", [1, 2])
def test_torch_path_bitwise_on_tpu(rows, monkeypatch):
    """`sample_bonus_vmem` == `sample_bonus` on TPU, every token, over
    random / tied / greedy rows, top_p in {0.95, 1.0, 0.5}, several keys."""
    import torch

    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    monkeypatch.setenv("TPU_SAMPLER_TOPP_BF16_COARSE", "1")
    monkeypatch.setenv("TPU_SAMPLER_TOPP_VMEM_KERNEL", "1")
    monkeypatch.setenv("TPU_SAMPLER_BONUS_VMEM_KERNEL", "1")
    assert rs.arm_bonus_vmem_kernel(V)

    def base(logits, temps, keys, top_k, top_p):
        u = rs.keyed_uniform(keys, logits.shape[-1])
        return rs.sample_bonus(logits, temps, u, top_k, top_p, 0, True, False)

    def new(logits, temps, keys, top_p):
        return rs.sample_bonus_vmem(logits, temps, keys, top_p, True)

    base_c = torch.compile(base, backend="tpu", fullgraph=True, dynamic=False)
    new_c = torch.compile(new, backend="tpu", fullgraph=True, dynamic=False)
    gen = torch.Generator().manual_seed(rows)
    bad = 0
    total = 0
    for case in range(24):
        scale = (0.3, 1.0, 3.0, 6.0)[case % 4]
        x = torch.randn(rows, V, generator=gen) * scale
        if case % 6 == 4:
            x = torch.round(x * 2) / 2  # ties
        logits = x.to(torch.bfloat16)
        t = (1.0, 0.7, 1.3, 0.0, 1e-6, 0.5)[case % 6]
        temps = torch.full((rows, 1), t).to(torch.bfloat16)
        top_p = torch.full((rows, 1), (0.95, 1.0, 0.5)[case % 3])
        keys = torch.randint(
            -(2**31), 2**31 - 1, (rows,), generator=gen, dtype=torch.int32
        )
        top_k = torch.zeros((rows, 1), dtype=torch.int32)
        args = [a.to("tpu") for a in (logits, temps, keys, top_k, top_p)]
        want = base_c(*args).cpu()
        got = new_c(args[0], args[1], args[2], args[4]).cpu()
        bad += int((want != got).sum())
        total += rows
    assert bad == 0, f"{bad} of {total} bonus tokens differ"
