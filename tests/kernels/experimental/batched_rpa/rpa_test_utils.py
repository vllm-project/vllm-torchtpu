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
"""Helpers shared by the batched RPA tests."""

import jax
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

# (q_len, kv_len) of a MIXED call with q blocks of 512 rows (q-tail rungs 128,
# 256 and 512) over 256-token KV blocks, two lanes per step: a 512-row q block
# of 7 KV blocks, a 50-row one of 3, then a 400-row one of 2.
TWO_LANE_RUNG_SEQ_LENS = ((512, 1792), (50, 700), (400, 512))


def on_chip(device_kind: str = "TPU7x"):
    """A context in which `pltpu.get_tpu_info()` describes one TensorCore of
    the TPU of this device kind (e.g. "TPU7x", "TPU v6e"), with no TPU. The
    chip is part of jit's trace key, so a jitted call traced for one chip is
    traced afresh for another."""
    device = AbstractDevice(device_kind, 1, "tpu")
    return use_abstract_mesh(AbstractMesh((), (), (), abstract_device=device))


def _sub_jaxprs(eqn):
    """The jaxprs in an equation's parameters (jit and cond bodies, loop
    bodies, a kernel's body)."""
    for value in eqn.params.values():
        for sub in value if isinstance(value, (list, tuple)) else [value]:
            sub = getattr(sub, "jaxpr", sub)
            if hasattr(sub, "eqns"):
                yield sub


def rpa_kernels(fn, *args) -> list:
    """The pallas_call equations of the RPA kernels (not the schedule kernels)
    `fn(*args)` traces, in trace order. A kernel's name
    (``eqn.params["name"]``) carries its batch, bq and bkv tiles as
    "-b<batch>-q<bq>-k<bkv>". A non-causal kernel's name ends in "-nc";
    otherwise the tiles are its last field unless the kernel has a sliding
    window ("-sw<window>" follows)."""
    kernels = []

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                if eqn.params["name"].startswith("RPA"):
                    kernels.append(eqn)
                continue
            for sub in _sub_jaxprs(eqn):
                walk(sub)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return kernels


def rpa_kernel_dots(fn, *args, prefix: str) -> list:
    """The matmuls (dot_general equations) in the bodies of the RPA kernels
    `fn(*args)` traces whose names start with `prefix` (e.g. "RPAd" for the
    DECODE kernel)."""
    dots = []

    def walk(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                dots.append(eqn)
            for sub in _sub_jaxprs(eqn):
                walk(sub)

    for kernel in rpa_kernels(fn, *args):
        if kernel.params["name"].startswith(prefix):
            walk(kernel.params["jaxpr"])
    return dots


def rpa_kernels_of_a_16_token_bucket(
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE, **kwargs
) -> list:
    """`rpa_kernels` of the jitted wrapper called with `kwargs` on TPU7x for a
    16-token bucket with one new sequence (16 tokens behind 10): 12 q / 2 KV
    heads of 128, bf16 queries and cache, 8 sequence slots of 16 pages of
    128."""
    q_heads, kv_heads, head_dim = 12, 2, 128
    seqs, pages_per_seq, page, tokens = 8, 16, 128, 16
    cache_shape = wrapper.get_kv_cache_shape(
        seqs * pages_per_seq + 4,
        page,
        kv_heads,
        head_dim,
        jnp.bfloat16,
        kv_layout=kv_layout,
    )
    spec = jax.ShapeDtypeStruct

    def call(*args):
        return wrapper.ragged_paged_attention(
            *args, sm_scale=head_dim**-0.5, kv_layout=kv_layout, **kwargs
        )

    with on_chip():
        return rpa_kernels(
            call,
            spec((tokens, q_heads, head_dim), jnp.bfloat16),
            spec((tokens, kv_heads, head_dim), jnp.bfloat16),
            spec((tokens, kv_heads, head_dim), jnp.bfloat16),
            spec(cache_shape, jnp.bfloat16),
            spec((seqs,), jnp.int32),
            spec((seqs * pages_per_seq,), jnp.int32),
            spec((seqs + 1,), jnp.int32),
            spec((3,), jnp.int32),
        )
