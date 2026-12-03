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
"""VLLM_TPU_MK_GDN_REC_BATCHED (batched norms, interleaved requests, head state in
vregs) == the row-at-a-time GDN recurrence, bitwise, in interpret mode (CPU)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.megakernel.test_qwen38_gdn_pool import LANES, TILES, _encode
from vllm_torchtpu import envs
from vllm_torchtpu.megakernel import kernel
from vllm_torchtpu.megakernel.blocks.gdn import recurrence
from vllm_torchtpu.megakernel.blocks.hc import RESIDUAL_OUT
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.models import qwen38
from vllm_torchtpu.megakernel.models.qwen38_inputs import (
    pack_segment,
    random_segment_inputs,
)
from vllm_torchtpu.megakernel.models.qwen38_pack import shard_step_inputs

G = qwen38.TINY


def _pool_step(T: int, NS: int, wide: bool) -> dict[str, np.ndarray]:
    """Residual and state checkpoints of one pool segment step (`T` rows a request)."""
    R, L = 2, qwen38.SEGMENT_LAYERS
    B, NL = NS * T, L - 1
    ex = ExecSpec(R=R, B=B, T=T, ctx=128, interpret=True, tiles=TILES)
    assert bool(ex.WIDE) is wide
    spec = qwen38.segment_spec(G, R, L=L, pool_gdn=True)
    inp = random_segment_inputs(jax.random.PRNGKey(11), G, ex, L, gain=0.25)
    rng = np.random.default_rng(7)
    rb = 1 + rng.permutation(NL * NS).astype(np.int32).reshape(NL, NS)
    has_state = (np.arange(NL * NS).reshape(NL, NS) % 3 != 1).astype(np.int32)
    raws = []
    for _ in range(R):
        raw = np.zeros(((1 + NL * NS) * 4, 128, 1, 4, LANES), np.uint8)
        for l in range(NL):  # noqa: E741
            for s in range(NS):
                ssm = rng.standard_normal((6, 128, 128)).astype(np.float32) * 0.05
                conv = rng.standard_normal((3, 1280)).astype(np.float32) * 0.05
                _encode(raw, rb[l, s], ssm, conv)
        raws.append(raw)
    w_mk, _, attn = pack_segment(spec, G, ex, inp)
    mesh = Mesh(np.array(jax.devices()[:R]), ("tp",))
    pos, hid, w_mk, st = shard_step_inputs(mesh, ex, inp.pos, inp.x, w_mk, {})
    tp, rep = NamedSharding(mesh, P("tp")), NamedSharding(mesh, P())
    pool = jnp.concatenate(
        [jax.lax.bitcast_convert_type(jnp.asarray(r), jnp.float8_e4m3fn) for r in raws]
    )
    extras = (
        jax.device_put(kernel.fold(attn), tp),
        jax.device_put(pool, tp),
        jax.device_put(jnp.asarray(rb), rep),
        jax.device_put(jnp.asarray(has_state), rep),
    )
    step, _ = kernel.make_step(mesh, spec, ex)
    _, outs = step(pos, hid, w_mk, st, *extras)
    states = ("rec_ckpt", "conv_ckpt", "rec", "conv")
    keys = [RESIDUAL_OUT] + [k for k in states if k in outs]
    return {k: np.asarray(outs[k]) for k in keys}


def test_rec_batched_flag(monkeypatch):
    assert "VLLM_TPU_MK_GDN_REC_BATCHED" in envs.environment_variables
    monkeypatch.delenv("VLLM_TPU_MK_GDN_REC_BATCHED", raising=False)
    assert recurrence.rec_batched() is False
    assert envs.VLLM_TPU_MK_GDN_REC_BATCHED is False
    monkeypatch.setenv("VLLM_TPU_MK_GDN_REC_BATCHED", "1")
    assert recurrence.rec_batched() is True and envs.VLLM_TPU_MK_GDN_REC_BATCHED is True


def _compare(T: int, NS: int, wide: bool) -> None:
    """Off vs on in this process; asserts the batched recurrence was traced."""
    import os

    calls = {"batched": 0}
    for name in ("_gdn_rec_batched", "_gdn_rec_chunked_batched"):
        fn = getattr(recurrence, name)

        def counted(*a, _fn=fn, **kw):
            calls["batched"] += 1
            return _fn(*a, **kw)

        setattr(recurrence, name, counted)
    os.environ["VLLM_TPU_MK_GDN_REC_BATCHED"] = "0"
    off = _pool_step(T, NS, wide)
    assert calls["batched"] == 0
    os.environ["VLLM_TPU_MK_GDN_REC_BATCHED"] = "1"
    on = _pool_step(T, NS, wide)
    assert calls["batched"] > 0  # the batched recurrence was traced
    for k in off:
        assert np.isfinite(off[k].astype(np.float32)).all(), k
        np.testing.assert_array_equal(on[k], off[k], err_msg=k)


@pytest.mark.parametrize(
    "T,NS,wide",
    [
        (4, 2, False),  # verify rows, key-major `gdn_rec`, interleaved order
        (4, 6, True),  # verify rows, chunked recurrence (`gdn_rec_chunked`)
    ],
)
def test_rec_batched_is_exact(T: int, NS: int, wide: bool):
    """Interpret mode on CPU without excess precision (as the TPU rounds), off vs on:
    same bits for the residual and every state checkpoint."""
    import os
    import subprocess
    import sys

    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=(
            f"{flags} --xla_allow_excess_precision=false --xla_cpu_max_isa=AVX"
        ).strip(),
    )
    code = (
        "from tests.megakernel.test_gdn_rec_batched import _compare; "
        f"_compare({T}, {NS}, {wide}); print('OK')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        timeout=2400,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-3000:] + r.stderr[-6000:]
