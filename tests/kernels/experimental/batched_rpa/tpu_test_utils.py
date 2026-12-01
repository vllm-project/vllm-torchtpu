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
"""Helpers for batched RPA TPU tests that build caches from logical K/V.

Each test writes per-sequence K/V into a paged cache in the layout under test,
runs `wrapper.ragged_paged_attention`, and compares against a float32 reference
computed from the same dtype-rounded values.
"""

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

HAS = configs.KVLayout.HEAD_ALONG_SUBLANE
SAL = configs.KVLayout.SEQ_ALONG_LANE


def on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


def rounded(rng, shape, dtype, scale=0.5):
    """Random values already rounded to `dtype`, kept as float32."""
    x = rng.standard_normal(shape).astype(np.float32) * scale
    return np.asarray(jnp.asarray(x, dtype).astype(jnp.float32))


class Batch:
    """A ragged batch: per-sequence K/V history, queries, and a page table."""

    def __init__(
        self,
        rng,
        q_lens,
        kv_lens,
        *,
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_dtype,
        kv_dtype,
    ):
        assert len(q_lens) == len(kv_lens)
        assert all(q <= kv for q, kv in zip(q_lens, kv_lens))
        self.q_lens, self.kv_lens = list(q_lens), list(kv_lens)
        self.num_q_heads, self.num_kv_heads = num_q_heads, num_kv_heads
        self.head_dim, self.page_size = head_dim, page_size
        self.q_dtype, self.kv_dtype = q_dtype, kv_dtype
        self.num_seqs = len(q_lens)
        self.pages_per_seq = -(-max(kv_lens) // page_size) + 1
        self.num_pages = self.num_seqs * self.pages_per_seq + 1
        perm = rng.permutation(self.num_pages - 1).astype(np.int32)
        self.page_table = perm.reshape(self.num_seqs, self.pages_per_seq)
        self.k = [rounded(rng, (n, num_kv_heads, head_dim), kv_dtype) for n in kv_lens]
        self.v = [rounded(rng, (n, num_kv_heads, head_dim), kv_dtype) for n in kv_lens]
        total_q = sum(q_lens)
        self.q = rounded(rng, (total_q, num_q_heads, head_dim), q_dtype)
        self.cu_q_lens = np.cumsum([0, *q_lens]).astype(np.int32)

    def new_kv(self):
        """This step's K/V (the last q_len tokens of each sequence)."""
        k = np.concatenate([k[-q:] for k, q in zip(self.k, self.q_lens)])
        v = np.concatenate([v[-q:] for v, q in zip(self.v, self.q_lens)])
        return k, v

    def logical_cache(self, include_new: bool):
        """[num_pages, page_size, 2 * num_kv_heads, head_dim] slots K0, V0, ..."""
        cache = np.zeros(
            (self.num_pages, self.page_size, 2 * self.num_kv_heads, self.head_dim),
            np.float32,
        )
        for s in range(self.num_seqs):
            n = self.kv_lens[s] - (0 if include_new else self.q_lens[s])
            kv = np.stack([self.k[s][:n], self.v[s][:n]], axis=2).reshape(
                n, 2 * self.num_kv_heads, self.head_dim
            )
            for t in range(0, n, self.page_size):
                page = self.page_table[s, t // self.page_size]
                rows = kv[t : t + self.page_size]
                cache[page, : rows.shape[0]] = rows
        return cache

    def reference(self, sm_scale):
        """float32 causal attention per sequence, GQA over KV heads."""
        group = self.num_q_heads // self.num_kv_heads
        outs = []
        for s in range(self.num_seqs):
            q = self.q[self.cu_q_lens[s] : self.cu_q_lens[s + 1]]
            k = np.repeat(self.k[s], group, axis=1)
            v = np.repeat(self.v[s], group, axis=1)
            scores = np.einsum("qhd,khd->hqk", q, k) * sm_scale
            q_pos = self.kv_lens[s] - self.q_lens[s] + np.arange(self.q_lens[s])
            mask = q_pos[:, None] >= np.arange(self.kv_lens[s])[None, :]
            scores = np.where(mask[None], scores, -np.inf)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            outs.append(np.einsum("hqk,khd->qhd", probs, v))
        return np.concatenate(outs)

    def cache_array(self, logical, kv_layout):
        """Lays out a logical cache in the kernel's HBM layout and dtype."""
        num_kv_heads, head_dim = self.num_kv_heads, self.head_dim
        shape = wrapper.get_kv_cache_shape(
            self.num_pages,
            self.page_size,
            num_kv_heads,
            head_dim,
            self.kv_dtype,
            kv_layout=kv_layout,
        )
        if kv_layout == SAL:
            _, slots, d_packed, packing, _ = shape
            padded = np.zeros(
                (self.num_pages, self.page_size, slots, d_packed * packing),
                np.float32,
            )
            padded[..., :head_dim] = logical
            arr = padded.reshape(
                self.num_pages, self.page_size, slots, d_packed, packing
            ).transpose(0, 2, 3, 4, 1)
            return jnp.asarray(arr, self.kv_dtype)
        _, _, words, packing, lanes = shape
        padded = np.zeros(
            (self.num_pages, self.page_size, words * packing, lanes), np.float32
        )
        padded[:, :, : 2 * num_kv_heads, :head_dim] = logical
        return jnp.asarray(padded.reshape(shape), self.kv_dtype)

    def logical_from_array(self, arr, kv_layout):
        """Inverse of `cache_array`, as float32 logical slots."""
        x = np.asarray(arr.astype(jnp.float32))
        if kv_layout == SAL:
            p, slots, d_packed, packing, page = x.shape
            x = x.transpose(0, 4, 1, 2, 3).reshape(p, page, slots, d_packed * packing)
            return x[..., : self.head_dim]
        x = x.reshape(self.num_pages, self.page_size, -1, x.shape[-1])
        return x[:, :, : 2 * self.num_kv_heads, : self.head_dim]

    def args(self, cache, keys, values, distribution):
        return (
            jnp.asarray(self.q, self.q_dtype),
            jnp.asarray(keys, self.kv_dtype),
            jnp.asarray(values, self.kv_dtype),
            cache,
            jnp.asarray(self.kv_lens, jnp.int32),
            jnp.asarray(self.page_table.reshape(-1), jnp.int32),
            jnp.asarray(self.cu_q_lens, jnp.int32),
            jnp.asarray(distribution, jnp.int32),
        )

    def live_mask(self):
        """[num_pages, page_size] True where a sequence token is stored."""
        mask = np.zeros((self.num_pages, self.page_size), bool)
        for s in range(self.num_seqs):
            for t in range(self.kv_lens[s]):
                mask[self.page_table[s, t // self.page_size], t % self.page_size] = True
        return mask
