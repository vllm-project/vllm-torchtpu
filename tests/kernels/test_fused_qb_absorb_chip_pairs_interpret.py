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
"""CPU Pallas TPU interpreter tests of ``fused_qb_absorb_chip_pairs`` at
GLM-5.2 decode shapes (64 heads, q_lora 2048, 8 cores), including token
counts below the q sublane tile."""

import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import absorb_q as aq

N = 8
AXIS = "dcp"
HEADS, HEAD_DIM, K_DIM, NOPE, RANK = 64, 256, 2048, 192, 512


def test_pairs_rows_pad_to_the_q_tile():
    assert [aq._pairs_rows(t, True) for t in (1, 4, 16, 17)] == [16, 16, 16, 32]
    assert [aq._pairs_rows(t, False) for t in (1, 4, 8, 9)] == [8, 8, 8, 16]


def test_chip_pairs_interpret_matches_reference():
    flags = os.environ.get("XLA_FLAGS", "")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N}",
    )
    proc = subprocess.run(
        [sys.executable, __file__, "worker"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    for key, val in json.loads(lines[-1][len("RESULT ") :]).items():
        assert val["err_o"] < 2e-2 and val["err_pe"] < 2e-2, (key, val)
        assert val["ranks_equal"] and not val["races"], (key, val)


def _reference(xq, w8, s_qb, w_uk):
    """float64 q_b (rounded to bf16, as the kernel hands it to the absorb)."""
    qb = xq @ (np.asarray(w8, np.float64) * s_qb)
    qb = np.asarray(jnp.asarray(qb, jnp.bfloat16), np.float64)
    qb = qb.reshape(xq.shape[0], HEADS, HEAD_DIM)
    ref_o = np.einsum("thn,hnr->thr", qb[..., :NOPE], np.asarray(w_uk, np.float64))
    return ref_o, qb[..., HEAD_DIM - aq.HEAD_TAIL_LANES :]


def _worker():
    from jax._src.pallas.mosaic import tpu_info
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    devices = sorted(jax.devices("cpu"), key=lambda d: d.id)
    assert len(devices) == N, devices
    tpu_info.registry[devices[0].device_kind] = lambda: (
        tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_7X, 1)
    )
    tpu_info.get_tpu_info.cache_clear()
    mesh = Mesh(np.asarray(devices), (AXIS,))
    result = {}

    def run(tokens, prequant):
        rng = np.random.default_rng(tokens * 2 + int(prequant))
        x = rng.standard_normal((tokens, K_DIM)).astype(np.float32)
        w8 = jnp.asarray(
            rng.standard_normal((K_DIM, HEADS * HEAD_DIM)) * 0.5, jnp.float8_e4m3fn
        )
        s_qb = (rng.uniform(0.5, 1.5, (1, HEADS * HEAD_DIM)) / 64).astype(np.float32)
        w_uk = jnp.asarray(rng.standard_normal((HEADS, NOPE, RANK)) * 0.1, jnp.bfloat16)
        fmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
        if prequant:
            q_s = (np.abs(x).max(1, keepdims=True) / fmax).astype(np.float32)
            q_in = jnp.asarray(x / q_s, jnp.float8_e4m3fn)
            xq = np.asarray(q_in, np.float64) * q_s
            extra = (jnp.asarray(q_s),)
        else:
            q_in = jnp.asarray(x, jnp.bfloat16)
            xb = np.asarray(q_in, np.float64)
            q_s = np.abs(xb).max(1, keepdims=True) / fmax
            xq = np.asarray(jnp.asarray(xb / q_s, jnp.float8_e4m3fn), np.float64) * q_s
            extra = ()

        def body(q, w, s, uk, rank, *qs):
            out = aq.fused_qb_absorb_chip_pairs(
                q, w, s, uk, rank, num_cores=N, axis=AXIS, q_scale=qs[0] if qs else None
            )
            return tuple(o[None] for o in out)

        specs = (P(), P(), P(), P(), P(AXIS)) + (P(),) * len(extra)
        fn = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=specs,
                out_specs=(P(AXIS), P(AXIS)),
                check_vma=False,
            )
        )
        rank = jnp.arange(N, dtype=jnp.int32)
        pltpu.reset_tpu_interpret_mode_state()
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            o, pe = jax.block_until_ready(
                fn(q_in, w8, jnp.asarray(s_qb), w_uk, rank, *extra)
            )
        races = bool(interpret_pallas_call.races.races_found)
        o, pe = np.asarray(o, np.float64), np.asarray(pe, np.float64)
        ref_o, ref_pe = _reference(xq, w8, s_qb, w_uk)
        return dict(
            err_o=float(np.abs(o - ref_o).max() / np.abs(ref_o).max()),
            err_pe=float(np.abs(pe - ref_pe).max() / np.abs(ref_pe).max()),
            ranks_equal=bool(np.array_equal(o, np.broadcast_to(o[:1], o.shape))),
            races=races,
            shape=list(o.shape[1:]),
        )

    for tokens, prequant in ((4, True), (1, True), (16, True), (4, False)):
        result[f"t{tokens}_{'pq' if prequant else 'bf16'}"] = run(tokens, prequant)
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["worker"]:
    _worker()
