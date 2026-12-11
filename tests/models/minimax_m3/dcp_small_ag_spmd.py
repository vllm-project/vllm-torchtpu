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
"""Worker of `test_dcp_small_ag.py`: `msa_dcp_heads._dcp_attend` with
TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES on against off, bit for bit, on the
full-world ``(lane, dcp)`` mesh of 8 host devices (2 lanes x DCP 4; 8 query
heads per rank, 2 KV heads per group, top-16, 4-bit caches).

    dcp_small_ag_spmd.py <num requests> <padding rows> [mode,mode,...]

modes: ``a2a`` (the all-to-all merge of the head-parallel decode rows),
``partial`` (a cap that takes the candidates and LSEs but not the query
heads), ``gathered`` (`q_gathered`), ``control`` (a gather whose remote copies land
one slot off must change the output).
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dcp4_fused_spmd import (  # noqa: E402
    DCP,
    HL,
    SCALE,
    TOPK,
    D,
    G,
    caches,
    step,
)

from vllm_torchtpu import envs  # noqa: E402
from vllm_torchtpu.kernels.collectives import axis_all_gather  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import (  # noqa: E402
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
)

ENV = "TPU_MINIMAX_M3_DCP_SMALL_AG_MAX_BYTES"
LANES = 2


def main():
    reqs = int(sys.argv[1])
    pad = int(sys.argv[2])
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    ctx = [1500 + 300 * (i % 16) for i in range(reqs)]
    rng = np.random.default_rng(reqs * 7 + pad)
    num_tokens, num_real, meta, pages = step(ctx, pad, rng)

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, DCP * HL, D)
    k, v, iq = (bf16(num_tokens, G, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, reqs], jnp.int32)
    kv, scale, cands = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(caches(pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2])
        cands.append(np.asarray(out[-1]))
    cand = jnp.asarray(np.stack(cands).reshape(DCP * num_tokens, -1))
    gathered = "gathered" in modes
    q_in = q if gathered else msa_fp4.rotate_queries(q)
    q_spec = P() if gathered else P(None, "dcp")
    mesh = Mesh(
        np.array(jax.devices()[: LANES * DCP]).reshape(LANES, DCP), ("lane", "dcp")
    )
    sh, rep = P("dcp"), P()
    ranks = jnp.arange(DCP, dtype=jnp.int32)
    kvs, scales = jnp.concatenate(kv), jnp.concatenate(scale)
    calls = []
    real_gather = axis_all_gather.all_gather

    def counted(xs, *a, **kw):
        calls.append(tuple(x.shape for x in xs))
        return real_gather(xs, *a, **kw)

    axis_all_gather.all_gather = counted

    def run(limit):
        envs.environment_variables[ENV] = lambda: limit

        def body(rank, q_, kv_, sc, c, sl, bt, cu):
            rank = msa_dcp.rank_array(rank)[0]
            return msa_dcp_heads._dcp_attend(
                q_, kv_, sc, c, sl, bt, cu, axis="dcp", rank=rank, dcp=DCP,
                sm_scale=SCALE, topk=TOPK, rs_out_precision=True,
                interpret=True, q_gathered=gathered, merge_a2a="a2a" in modes,
            )  # fmt: skip

        out = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(sh, q_spec, sh, sh, sh, rep, rep, rep),
                out_specs=P(None, "dcp"),
                check_vma=False,
            )
        )(ranks, q_in, kvs, scales, cand, *meta)
        return np.asarray(out.astype(jnp.float32))

    off = run(0)
    assert not calls, "flag off took the Pallas gather"
    assert np.isfinite(off).all() and np.abs(off[:num_real]).max() > 0
    q_bytes = num_tokens * HL * D * 2
    cand_bytes = num_tokens * G * 2 * TOPK * 4
    limit = cand_bytes if "partial" in modes else q_bytes
    on = run(limit)
    want_calls = 1 if "a2a" in modes else 2  # (q +) candidates; LSEs
    assert len(calls) == want_calls, calls
    if "partial" in modes or gathered:
        assert len(calls[0]) == 1, calls  # the candidates alone
    else:
        assert len(calls[0]) == 2, calls  # query heads + candidates
    differ = int((on != off).sum())
    assert differ == 0, f"differ {differ} of {off.size}"
    if "control" in modes:
        # Remote copies one slot off (the protocol still completes).
        with open(axis_all_gather.__file__) as f:
            src = f.read()
        old = "slot(o_refs[i], part, me),\n                    send_sem"
        assert src.count(old) == 1
        src = src.replace(
            old,
            "slot(o_refs[i], part, lax.rem(me + 1, n)),\n                    send_sem",
        )
        mutated = {}
        exec(compile(src, "axis_all_gather_mutated", "exec"), mutated)
        axis_all_gather.all_gather = mutated["all_gather"]
        bad = run(limit)
        assert not np.array_equal(bad, off), "control"
    print("OK", num_tokens, len(calls))


if __name__ == "__main__":
    main()
