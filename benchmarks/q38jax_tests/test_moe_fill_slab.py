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
"""layer.fill_slab (Pallas interpret) vs the slab scatter + unpack_slab, bitwise.

Routing: uniform, hot (every token on the same 10 experts) and mixed; E=512, 8 sources.
Env TL: tokens per source (default 128; 256 covers rank blocks past 128).
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src")
)
os.environ["Q38JAX_PALLAS_INTERPRET"] = "1"
import jax
import jax.numpy as jnp
import numpy as np

from q38jax.baseline_kernels.moe import host as H
from q38jax.baseline_kernels.moe import layer as L

if __name__ == "__main__":
    ep, E, K, cap = 8, 512, 10, 256
    tl = int(os.environ.get("TL", "128"))
    T, g = ep * tl, E // ep
    rng = np.random.default_rng(0)

    def uniform():
        return np.stack([rng.permutation(E)[:K] for _ in range(T)])

    hot = np.array([64, 65, 3, 200, 201, 300, 400, 450, 500, 7])
    mixed = uniform()
    mixed[::2] = np.array([64, 65, 66, 70, 127, 1, 2, 3, 300, 301])
    tok_bits = (T - 1).bit_length()
    stride, block, window = (
        H.ragged_stride_bound(T, K, E, cap),
        H.routing_block(tl, K),
        H.token_gather_window_rows(cap),
    )
    tok_rows, scale_rows = (stride + window) // 128, H.act_scale_slab_rows(stride)
    ok = True
    for name, idx in (
        ("uniform", uniform()),
        ("hot", np.tile(hot, (T, 1))),
        ("mixed", mixed),
    ):
        pairs = jnp.asarray(idx.astype(np.int32).reshape(ep, tl * K))
        counts = jnp.asarray(
            np.stack(
                [
                    np.bincount(idx[d * tl : (d + 1) * tl].ravel(), minlength=E)
                    for d in range(ep)
                ]
            ).astype(np.int32)
        )
        amax = rng.integers(0, 1 << 15, size=(T,)).astype(np.int32)
        ptok = jnp.asarray(
            ((amax << tok_bits) | np.arange(T)).reshape(ep, tl).astype(np.int32)
        )
        for me in (0, 1, 5):
            local = pairs[me].reshape(tl * K // block, block)
            gathered = H.GatheredPairs(
                pairs.reshape(T * K // block, block),
                local,
                H.pair_block_hist(local, E),
                counts,
                T,
                K,
            )
            rt = H.build_routing_tables_sharded(
                None,
                me,
                gathered=gathered,
                e_total=E,
                ep=ep,
                t_local=tl,
                block=block,
                tile_m=cap,
                shard_stride=stride,
            )
            row = H.local_slab_rows(rt, me, shard_stride=stride)
            packed = (
                jnp.zeros((stride,), jnp.int32)
                .at[row]
                .add(jnp.repeat(ptok, K, axis=1).reshape(-1), mode="drop")
            )
            tr, sr = L.unpack_slab(
                packed,
                tok_bits=tok_bits,
                n_tokens=T,
                tok_rows=tok_rows,
                scale_rows=scale_rows,
                pallas=False,
            )

            def mine(a, me=me):
                return a[me * g : (me + 1) * g]

            base = (
                mine(rt.expert_base)[:, None] - me * stride + mine(rt.run_start_aligned)
            )
            tf, sf = L.fill_slab(
                pairs.reshape(ep, tl, K).transpose(0, 2, 1),
                ptok,
                base.T.astype(jnp.int32),
                mine(rt.run_rows).T.astype(jnp.int32),
                jnp.int32(me * g),
                stride=stride,
                tok_bits=tok_bits,
                tok_rows=tok_rows,
                scale_rows=scale_rows,
                pallas=False,
            )
            same = bool(jnp.all(tr == tf)) and bool(
                jnp.all(
                    jax.lax.bitcast_convert_type(sr, jnp.int32)
                    == jax.lax.bitcast_convert_type(sf, jnp.int32)
                )
            )
            print(
                f"{name} shard {me}: live rows {int(jnp.sum(packed != 0))} "
                f"{'ok' if same else 'MISMATCH'}"
            )
            ok &= same
    print("ALL OK" if ok else "MISMATCH")
