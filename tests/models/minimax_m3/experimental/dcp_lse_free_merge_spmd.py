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
"""Worker of `test_msa_dcp_lse_free_merge.py` on a DCP mesh of host devices:
`msa_dcp_heads.merge_partials` with a score bound (the lse-free merge, one
reduce-scatter) against an f64 reference and against the LSE all-gather
merge, on partials whose LSEs span the bound's whole range, ranks that saw
nothing for a token and a token no rank saw.

    dcp_lse_free_merge_spmd.py <dcp> <tokens> <bf16|f32>
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse,
    msa_dcp_heads,
    msa_fp4,
)

HL, D, BOUND = 8, 128, 76.7


def main():
    pin_d_tree()  # the D tree's code paths (dcp_lse_free_merge)
    dcp, tokens, precision = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    heads = dcp * HL
    rng = np.random.default_rng(dcp * 1000 + tokens)
    parts = rng.standard_normal((dcp, heads, tokens, D)).astype(np.float32)
    parts = np.array(jnp.asarray(parts, jnp.bfloat16).astype(jnp.float32))
    # LSEs over the bound's range: per token a common level in [-B, B], ranks
    # spread around it; some (rank, token) pairs saw nothing (-inf, zero
    # partial); token 1 no rank saw.
    level = rng.uniform(-BOUND, BOUND + 7.0, (1, heads, tokens))
    lse = level + rng.uniform(-6.0, 0.0, (dcp, heads, tokens))
    lse = np.clip(lse, -BOUND, BOUND + 7.7)
    lse[:, 0, 0] = [BOUND + 7.7] + [-BOUND] * (dcp - 1)  # the extremes
    unseen = rng.random((dcp, heads, tokens)) < 0.3
    unseen[:, :, 1] = True
    lse[unseen] = -np.inf
    parts[unseen] = 0.0
    lse = lse.astype(np.float32)

    lse64 = lse.astype(np.float64)
    w = np.exp(lse64 - np.max(np.where(unseen, -1e300, lse64), 0))
    w = np.where(unseen, 0.0, w)
    tot = w.sum(0)
    ref = np.einsum("rhtd,rht->htd", parts.astype(np.float64), w)
    ref /= np.where(tot > 0, tot, 1)[..., None]
    ref = ref @ msa_fp4.hadamard(D).T.astype(np.float64) / D  # unrotated, [H, T, D]
    ref = ref.transpose(1, 0, 2)  # [T, H, D]

    mesh = Mesh(np.array(jax.devices()[:dcp]), ("dcp",))
    rs = precision == "bf16"

    def run():
        def body(o, lse_):
            return msa_dcp_heads.merge_partials(
                o[0], lse_[0], "dcp", rs_out_precision=rs, interpret=True
            )

        out = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(P("dcp"), P("dcp")),
                out_specs=P(None, "dcp"),
                check_vma=False,
            )
        )(jnp.asarray(parts, jnp.bfloat16), jnp.asarray(lse))
        return np.asarray(out.astype(jnp.float32))

    msa_attention_lse.SCORE_BOUND = None
    gather = run()
    msa_attention_lse.SCORE_BOUND = BOUND
    probe = jnp.zeros((heads, tokens, D), jnp.bfloat16)
    assert msa_dcp_heads.lse_free_merge_applies(probe), "lse-free merge not taken"
    free = run()
    msa_attention_lse.SCORE_BOUND = None

    assert np.isfinite(free).all(), "non-finite lse-free merge"
    assert not free[1].any() and not gather[1].any(), "token no rank saw"
    top = np.abs(ref).max()
    err_free = np.abs(free - ref).max()
    err_gather = np.abs(gather - ref).max()
    print(f"max err: lse-free {err_free:.3e}, gather {err_gather:.3e} (of {top:.3f})")
    assert err_free <= max(2.0 * err_gather, 1e-3 * top), "lse-free merge less exact"
    print("OK")


if __name__ == "__main__":
    main()
