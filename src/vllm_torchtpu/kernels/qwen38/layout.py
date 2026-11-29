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
"""Weight / state shapes and shardings on a 1-D mesh axis "x" (8 devices).

GDN is context-parallel (weights replicated, the recurrent state sharded by head: 6 v
heads per device), experts are split 64 per device, everything stream-wise (HC, PLE,
router, shared expert) is replicated. QSA is sequence-parallel: each device its own
tokens with all 24 heads against full replicated KV / indexer caches, paged as the q38mm
baseline's kernels read them (baseline_kernels).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8

AX = "x"
SP_PAGE = 512  # sequence-parallel QSA: KV page rows (tokens), one table entry each
CHUNK_ALIGN = (
    C.DCP * C.DCP_PAGE
)  # c0 and T: whole DCP page pairs (one dynamic_update_slice per device)


# Device d also holds the first MOE_DIAG experts of d ^ DIAG_XOR (the diagonal chip's
# same core), so their picks never cross the 2x2's diagonal (moe_route.slot_of).
MOE_DIAG = 16
DIAG_XOR = 6
MOE_KEYS = ("w13", "w13_s", "w2", "w2_s")


def _s(mesh: Mesh | None, shape, dtype, spec: P, row_major: bool = False):
    """A sharded ShapeDtypeStruct, or just the PartitionSpec when mesh is None.
    row_major pins the layout: the TPU default stores e.g. [V, 320] V-minor (320 pads
    its lanes), which a row gather reads only after a full SparseCore relayout per
    step."""
    if mesh is None:
        return spec
    sh = NamedSharding(mesh, spec)
    if row_major:
        sh = Format(Layout(major_to_minor=tuple(range(len(shape)))), sh)
    return jax.ShapeDtypeStruct(tuple(shape), dtype, sharding=sh)


def n_types(layers: int) -> tuple[int, int]:
    nq = sum(1 for i in range(layers) if C.is_qsa(i))
    return nq, layers - nq


def weight_specs(
    mesh: Mesh | None,
    layers: int = C.LAYERS,
    experts: int = C.E,
    canonical: bool = False,
) -> dict:
    """canonical: routed experts as [layers, experts, ...], without the diagonal
    copies."""
    nq, ng = n_types(layers)
    slots = experts if canonical else experts + C.NDEV * MOE_DIAG
    R = P()
    hc = {
        "norm": _s(mesh, (layers, 2, C.HS), BF16, R),
        "wd": _s(mesh, (layers, 2, C.HS, C.HC_RANK), BF16, R),
        "wu": _s(mesh, (layers, 2, C.HC_RANK, C.HS), BF16, R),
        "wi": _s(mesh, (layers, 2, C.HS, C.S), BF16, R),
    }
    final = {
        "norm": _s(mesh, (C.HS,), BF16, R),
        "wd": _s(mesh, (C.HS, C.HC_RANK), BF16, R),
        "wu": _s(mesh, (C.HC_RANK, C.HS), BF16, R),
    }
    qsa = {
        "wq": _s(mesh, (nq, C.H, C.NQ * 2 * C.HD), BF16, R),  # per head [q; gate]
        "wk": _s(mesh, (nq, C.H, C.NKV * C.HD), BF16, R),
        "wv": _s(mesh, (nq, C.H, C.NKV * C.HD), BF16, R),
        "q_norm": _s(mesh, (nq, C.HD), BF16, R),
        "k_norm": _s(mesh, (nq, C.HD), BF16, R),
        "widx": _s(mesh, (nq, C.H, (C.NIDX + 1) * C.DIDX), BF16, R),
        "iq_norm": _s(mesh, (nq, C.DIDX), BF16, R),
        "ik_norm": _s(mesh, (nq, C.DIDX), BF16, R),
        "wo": _s(mesh, (nq, C.NQ * C.HD, C.H), BF16, R),
    }
    gdn = {
        "wq": _s(mesh, (ng, C.H, C.KEY_DIM), BF16, R),
        "wk": _s(mesh, (ng, C.H, C.KEY_DIM), BF16, R),
        "wv": _s(mesh, (ng, C.H, C.VAL_DIM), BF16, R),
        "wz": _s(mesh, (ng, C.H, C.VAL_DIM), BF16, R),
        "wb": _s(mesh, (ng, C.H, C.HV), BF16, R),
        "wa": _s(mesh, (ng, C.H, C.HV), BF16, R),
        "conv_q": _s(mesh, (ng, C.CONV_K, C.KEY_DIM), BF16, R),
        "conv_k": _s(mesh, (ng, C.CONV_K, C.KEY_DIM), BF16, R),
        "conv_v": _s(mesh, (ng, C.CONV_K, C.VAL_DIM), BF16, R),
        "A_log": _s(mesh, (ng, C.HV), F32, R),
        "dt_bias": _s(mesh, (ng, C.HV), BF16, R),
        "norm": _s(mesh, (ng, C.DV), BF16, R),
        "wout": _s(mesh, (ng, C.VAL_DIM, C.H), BF16, R),
    }
    # Routed experts as the q38mm baseline serves them: fp8 with per-output-channel
    # scales.
    ex, exs = P(None, AX, None, None), P(None, AX, None)
    moe = {
        "router": _s(mesh, (layers, C.H, experts), BF16, R),
        "w13": _s(mesh, (layers, slots, C.H, 2 * C.FF), FP8, ex),
        "w13_s": _s(mesh, (layers, slots, 2 * C.FF), F32, exs),
        "w2": _s(mesh, (layers, slots, C.FF, C.H), FP8, ex),
        "w2_s": _s(mesh, (layers, slots, C.H), F32, exs),
        "sw13": _s(mesh, (layers, C.H, 2 * C.SHARED_FF), BF16, R),
        "sw2": _s(mesh, (layers, C.SHARED_FF, C.H), BF16, R),
        "sgate": _s(mesh, (layers, C.H, 1), BF16, R),
    }
    ple = {
        "wkey": _s(mesh, (C.H, C.HS), BF16, R),
        "wval": _s(mesh, (C.H, C.H), BF16, R),
        "norm_key": _s(mesh, (C.HS,), BF16, R),
        "norm_query": _s(mesh, (C.HS,), BF16, R),
        "norm_conv": _s(mesh, (C.HS,), BF16, R),
        "conv": _s(mesh, (C.PLE_CONV_K, C.HS), BF16, R),
    }
    return {
        "embed": _s(mesh, (C.VOCAB, C.H), BF16, P(None, AX), row_major=True),
        "hc": hc,
        "final": final,
        "qsa": qsa,
        "gdn": gdn,
        "moe": moe,
        "ple": ple,
    }


def mirror_experts(a: jax.Array) -> jax.Array:
    """Canonical [L, E, ...] -> slots [L, E + NDEV * MOE_DIAG, ...]: device d's slots
    hold its own experts, then the first MOE_DIAG of d ^ DIAG_XOR."""
    if a.shape[1] % C.NDEV or C.NDEV != 8 or DIAG_XOR != 6:
        raise ValueError(
            f"{a.shape[1]} experts: diag copies need E % NDEV == 0, 8 devices, "
            "2 per chip, DIAG_XOR 6"
        )
    # Block-wise: d ^ DIAG_XOR reverses the chip order (a flip, never a gather).
    x = a.reshape(a.shape[0], C.NDEV // 2, 2, -1, *a.shape[2:])
    mate = jnp.flip(x, axis=1)[:, :, :, :MOE_DIAG]
    return jnp.concatenate([x, mate], 3).reshape(a.shape[0], -1, *a.shape[2:])


def place_moe(moe: dict, specs: dict) -> dict:
    """Mirror a loaded canonical moe dict onto weight_specs(mesh)["moe"], one array at a
    time (each canonical array is dropped once mirrored)."""
    out = dict(moe)
    for k in MOE_KEYS:
        out[k] = jax.jit(mirror_experts, out_shardings=specs[k].sharding)(out.pop(k))
    return out


def check_replica_groups(devices) -> None:
    """Mesh devices 2i, 2i + 1 must be one chip's two TensorCores, and d, d ^ DIAG_XOR
    on diagonal chips, same core (the diag expert copies)."""
    if devices[0].platform != "tpu":
        return
    for i in range(0, len(devices), 2):
        a, b = devices[i], devices[i + 1]
        if tuple(a.coords) != tuple(b.coords) or a.core_on_chip == b.core_on_chip:
            raise ValueError(
                f"mesh devices {i}, {i + 1} ({a}, {b}) are not one chip's two cores"
            )
    for i, a in enumerate(devices):
        b = devices[i ^ DIAG_XOR]
        if a.core_on_chip != b.core_on_chip or any(
            u == v for u, v in zip(tuple(a.coords)[:2], tuple(b.coords)[:2])
        ):
            raise ValueError(
                f"mesh devices {i}, {i ^ DIAG_XOR} ({a}, {b}): not diagonal"
            )


def cache_specs(mesh: Mesh | None, max_len: int, layers: int | None = None) -> dict:
    """QSA kv / kc cache specs of one layer, or stacked [layers, ...] (one buffer the
    layer loop indexes in place) when layers is given: every device a full copy of
    max_len rows, all groups. max_len: cache rows, a multiple of DCP * DCP_PAGE."""
    dev = P(AX) if layers is None else P(None, AX)
    lead = () if layers is None else (layers,)
    if max_len % (C.DCP * C.DCP_PAGE):
        raise ValueError(
            f"max_len {max_len} must be a multiple of {C.DCP * C.DCP_PAGE}"
        )
    pages, kpages = max_len // SP_PAGE, max_len // (C.COMPRESS * C.KC_PAGE)
    return {
        "kv": _s(mesh, lead + (C.NDEV, pages, SP_PAGE, 1, C.KV_SLOTS, C.HD), FP8, dev),
        "kc": _s(
            mesh, lead + (C.NDEV, kpages, C.KC_PAGE // 2, 2, C.KC_LANES), BF16, dev
        ),
    }


def state_specs(mesh: Mesh | None, max_len: int, layers: int = C.LAYERS) -> dict:
    """max_len: cache rows (context + chunk), a multiple of 4."""
    nq, ng = n_types(layers)
    R = P()
    return {
        **cache_specs(mesh, max_len, nq),
        "conv_q": _s(mesh, (ng, C.CONV_K - 1, C.KEY_DIM), BF16, R),
        "conv_k": _s(mesh, (ng, C.CONV_K - 1, C.KEY_DIM), BF16, R),
        "conv_v": _s(mesh, (ng, C.CONV_K - 1, C.VAL_DIM), BF16, R),
        "gdn_ssm": _s(mesh, (ng, C.HV, C.DV, C.DK), F32, P(None, AX, None, None)),
        "ple_conv": _s(mesh, (C.PLE_STATE, C.HS), BF16, R),
    }


# --------------------------------------------------------------------------------------
# QSA cache views (global arrays; the reference's token-major views and chunk writes)


def max_len_of(kv: jax.Array) -> int:
    """Cache rows of a layer's kv state (global or per-device shape)."""
    return kv.shape[1] * SP_PAGE


def kv_rows_sp(k: jax.Array, v: jax.Array) -> jax.Array:
    """Sequence-parallel cache rows [..., 1, 4, HD] of fp8 K, V [..., NKV, HD]: K0, V0,
    K1, V1."""
    return jnp.stack([k, v], -2).reshape(*k.shape[:-2], 1, C.KV_SLOTS, C.HD)


def kc_chunk_sp(g: jax.Array) -> jax.Array:
    """Sequence-parallel: a chunk's groups [T/4, DIDX] -> pages [T/128, 16, 2,
    KC_LANES]."""
    x = jnp.pad(g, ((0, 0), (0, C.KC_LANES - C.DIDX)))
    return x.reshape(-1, C.KC_PAGE // 2, 2, C.KC_LANES)


# --------------------------------------------------------------------------------------
# Chunk bounds: dynamic_update_slice clamps an out-of-range start and embed[ids] clamps
# bad ids, so both would silently overwrite live cache rows. Static values raise; traced
# ones return a flag that poisons the chunk (anvil executables cannot carry host
# callbacks).


def token_align() -> int:
    """T granularity: SP_PAGE rows per device (whole DCP page pairs)."""
    return C.NDEV * SP_PAGE


def check_chunk(c0: jax.Array | int, tokens: int, max_len: int) -> jax.Array | None:
    """T a multiple of token_align(), c0 of CHUNK_ALIGN, 0 <= c0 and c0 + T <=
    max_len."""
    if tokens % token_align() or tokens > max_len:
        raise ValueError(
            f"chunk of {tokens} tokens: not a multiple of {token_align()} "
            f"or past {max_len}"
        )
    if not isinstance(c0, jax.core.Tracer):
        c = int(c0)
        if c % CHUNK_ALIGN or c < 0 or c + tokens > max_len:
            raise ValueError(
                f"chunk start c0={c} of {tokens} tokens: not a multiple of "
                f"{CHUNK_ALIGN} or outside [0, {max_len}]"
            )
        return None
    return (c0 % CHUNK_ALIGN != 0) | (c0 < 0) | (c0 + tokens > max_len)


def check_ids(ids: jax.Array) -> jax.Array | None:
    """Token ids inside [0, VOCAB)."""
    if not isinstance(ids, jax.core.Tracer):
        lo, hi = int(jnp.min(ids)), int(jnp.max(ids))
        if lo < 0 or hi >= C.VOCAB:
            raise ValueError(f"token ids span [{lo}, {hi}], outside [0, {C.VOCAB})")
        return None
    return jnp.any((ids < 0) | (ids >= C.VOCAB))


def any_bad(*flags: jax.Array | None) -> jax.Array | None:
    live = [f for f in flags if f is not None]
    if not live:
        return None
    out = live[0]
    for f in live[1:]:
        out = out | f
    return out


def poison(x: jax.Array, bad: jax.Array | None) -> jax.Array:
    """x, or NaN everywhere when a runtime check flag is set."""
    return x if bad is None else jnp.where(bad, jnp.nan, x).astype(x.dtype)
