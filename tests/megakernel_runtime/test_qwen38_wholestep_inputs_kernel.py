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


def P(n_req, nreq, Bq, main_w, pps, L=12, fused=True, *, id, **kw):  # noqa: A002
    """A case: comp_w 128, max_groups 16384, layer-major tables, 32-column ring tables,
    contexts below 9000 and the writer's page lookups unless given."""
    kw = dict(
        comp_w=128, max_groups=16384, layer_major=True, ring_w=32, max_ctx=9000,
        writer_pages=True,
    ) | kw
    return pytest.param(n_req, nreq, Bq, main_w, pps, L, fused, kw, id=id)


@pytest.mark.parametrize(
    "n_req,nreq,Bq,main_w,pps,L,fused,kw",
    [
        P(16, 4, 4, 512, 512, id="served-1req"),
        P(16, 4, 4, 512, 512, writer_pages=False, id="served-1req-no-writer-pages"),
        P(16, 4, 16, 512, 512, id="served-4req"),
        P(16, 4, 8, 256, 512, layer_major=False, id="narrow-main-zero-cols"),
        P(3, 4, 12, 512, 256, id="few-runner-reqs-cropped"),
        P(16, 4, 20, 512, 512, id="positions-past-rows"),
        P(16, 4, 8, 512, 2048, 1, id="one-layer-tail-draft"),
        P(16, 8, 24, 512, 512, 11, id="M32-L11"),
        P(16, 12, 40, 512, 512, id="M48-L12"),
        P(16, 16, 64, 512, 512, id="M64-L12"),
        P(16, 16, 60, 512, 512, 1, id="M64-L1"),
        P(16, 8, 32, 512, 2048, 1, id="M32-L1-draft-cap"),
        P(16, 4, 8, 64, 64, 12, False, comp_w=260, max_groups=8192, id="32k-cap-xla"),
        P(16, 4, 8, 512, 512, 12, False, ring_w=2048, id="wide-ring-tables-xla"),
        # Writer lookups past both tables' last columns (clamped as a gather clamps).
        P(16, 4, 16, 128, 128, max_ctx=80000, id="contexts-past-the-tables"),
    ],
)
def test_fused_inputs_are_the_batched_inputs(
    n_req, nreq, Bq, main_w, pps, L, fused, kw, monkeypatch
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
            for c in (kw["ring_w"], main_w, kw["comp_w"])
        )
        for _ in range(L)
    ]
    live = rng.random(n_req) < 0.75
    live[0] = True
    q_len = np.where(live, T, 0)
    starts = jnp.asarray(np.concatenate([[0], np.cumsum(q_len)]), jnp.int32)
    context = np.where(
        rng.random(n_req) < 0.25, 0, rng.integers(1, kw["max_ctx"], n_req)
    )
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
    writer_pages = kw["writer_pages"]
    kw = dict(
        M=nreq * T,
        T=T,
        pages_per_seq=pps,
        max_groups=kw["max_groups"],
        layer_major_tables=kw["layer_major"],
        writer_pages=writer_pages,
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
    assert ("writer_pages" in got) == writer_pages
    if writer_pages:
        np.testing.assert_array_equal(
            got["writer_pages"], _writer_pages(tables, context, nreq, pool.shape[1])
        )


def _writer_pages(tables, context, nreq, block, group=4):
    """NumPy `writer_page_lookups`: main entries at columns ctx // block and the next,
    the compressed one at the completed group's last position; rows past the runner's
    requests 0."""
    out = np.zeros((3, len(tables), nreq), np.int32)
    last = context - context % group + group - 1
    for o, (_, main, comp) in enumerate(tables):
        main = np.asarray(main).reshape(len(context), -1)
        comp = np.asarray(comp).reshape(len(context), -1)
        for q in range(min(nreq, len(context))):
            for i, (tab, col) in enumerate(
                ((main, context[q] // block), (main, context[q] // block + 1),
                 (comp, last[q] // block))
            ):
                out[i, o, q] = tab[q, min(col, tab.shape[1] - 1)]
    return out
