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
"""VLLM_TPU_MK_WHOLE_INPUTS_KERNEL: `qsa_step_inputs` from one Pallas call is the
batched XLA path bit for bit (CPU, Pallas interpret)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_inputs import qsa_step_inputs

P = pytest.param


@pytest.mark.parametrize(
    "n_req,nreq,Bq,main_w,comp_w,pps,max_groups,layer_major,L,fused",
    [
        P(16, 4, 4, 512, 128, 512, 16384, True, 12, True, id="served-1req"),
        P(16, 4, 16, 512, 128, 512, 16384, True, 12, True, id="served-4req"),
        P(16, 4, 8, 256, 128, 512, 16384, False, 12, True, id="narrow-main-zero-cols"),
        P(3, 4, 12, 512, 128, 256, 16384, True, 12, True, id="few-runner-reqs-cropped"),
        P(16, 4, 20, 512, 128, 512, 16384, True, 12, True, id="positions-past-rows"),
        P(16, 4, 8, 512, 128, 2048, 16384, True, 1, True, id="one-layer-tail-draft"),
        P(16, 8, 24, 512, 128, 512, 16384, True, 11, True, id="M32-L11"),
        P(16, 12, 40, 512, 128, 512, 16384, True, 12, True, id="M48-L12"),
        P(16, 16, 64, 512, 128, 512, 16384, True, 12, True, id="M64-L12"),
        P(16, 16, 60, 512, 128, 512, 16384, True, 1, True, id="M64-L1"),
        P(16, 8, 32, 512, 128, 2048, 16384, True, 1, True, id="M32-L1-draft-cap"),
        P(16, 4, 8, 64, 260, 64, 8192, True, 12, False, id="32k-cap-keeps-xla"),
    ],
)
def test_fused_inputs_are_the_batched_inputs(
    n_req, nreq, Bq, main_w, comp_w, pps, max_groups, layer_major, L, fused, monkeypatch
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu import envs

    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_BATCHED_INPUTS", True, raising=False)
    monkeypatch.setattr(
        envs, "VLLM_TPU_MK_WHOLE_RING_READ_CONCURRENT", True, raising=False
    )
    rng = np.random.default_rng(n_req * 100 + Bq)
    pool = jnp.asarray(rng.normal(0, 1, (64, 512, 1, 4, 256)), jnp.float8_e4m3fn)
    T = 4
    tables = [
        tuple(
            jnp.asarray(rng.integers(-1, 64, size=n_req * c), jnp.int32)
            for c in (32, main_w, comp_w)
        )
        for _ in range(L)
    ]
    live = rng.random(n_req) < 0.75
    live[0] = True
    q_len = np.where(live, T, 0)
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(q_len)]), jnp.int32)
    context = np.where(rng.random(n_req) < 0.25, 0, rng.integers(1, 9000, n_req))
    context[0] = 4097  # a partial group
    trig_rows = 8192
    positions = rng.integers(0, trig_rows, Bq)
    positions[-2:] = [-3, trig_rows + 5]  # wrapped, then clamped, like jnp indexing
    slots = [(o % 2 if o % 3 else -1, o % 2) for o in range(L)]
    args = (
        pool,
        tables,
        jnp.asarray(rng.standard_normal((trig_rows, 128)), jnp.bfloat16),
        jnp.asarray(positions, jnp.int32),
        starts,
        jnp.asarray(context, jnp.int32),
    )
    kw = dict(
        M=nreq * T,
        T=T,
        pages_per_seq=pps,
        max_groups=max_groups,
        layer_major_tables=layer_major,
    )
    outs = {}
    for flag in (False, True):
        monkeypatch.setattr(
            envs, "VLLM_TPU_MK_WHOLE_INPUTS_KERNEL", flag, raising=False
        )
        fn = jax.jit(lambda p, tb, *a: qsa_step_inputs(p, tb, slots, *a, **kw))
        outs[flag] = fn(*args)
        if flag:  # unsupported shapes take the XLA path
            assert (
                "qwen38_wholestep_qsa_inputs" in str(jax.make_jaxpr(fn)(*args))
            ) == fused
    want, got = outs[False], outs[True]
    assert np.asarray(want["qsa_ring"]).any() and np.asarray(want["ring_tags"]).any()
    assert want.keys() == got.keys()
    for k in want:
        a, b = np.asarray(want[k]), np.asarray(got[k])
        assert a.shape == b.shape and a.dtype == b.dtype, (k, a.shape, b.shape)
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8), err_msg=k)
