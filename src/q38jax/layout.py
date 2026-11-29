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
router, shared expert) is replicated. QSA follows the q38mm baseline: q heads split 3
per device, KV and indexer caches split over DCP pairs (config.DCP_PAGE), paged as its
kernels read them (q38jax.baseline_kernels).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax.config import BF16, F32, FP8
from q38jax.env import env_choice

AX = "x"
SP_PAGE = 512  # sequence-parallel QSA: KV page rows (tokens), one table entry each
CHUNK_ALIGN = (
    C.DCP * C.DCP_PAGE
)  # c0 and T: whole DCP page pairs (one dynamic_update_slice per device)


def qsa_sp() -> bool:
    """Q38JAX_QSA_LAYOUT=sp: sequence-parallel QSA (each device its own tokens with all
    24 heads, full replicated KV / indexer caches, rows hold both kv heads: K0, V0, K1,
    V1); dcp: the q38mm baseline's head-parallel DCP-pair layout. Read per call (anvil
    applies --env after import)."""
    return env_choice("Q38JAX_QSA_LAYOUT", "sp", ("sp", "dcp")) == "sp"


# Each routed expert is held by moe_replicas() consecutive devices (a chip's two
# TensorCores at 2), so the MoE kernel can split a replica group's rows evenly between
# them (baseline_kernels/moe/layer.py).
def moe_replicas() -> int:
    """Q38JAX_MOE_REPLICAS (default 1: no gain on the whole chunk under either synthetic
    init, and 2 costs +15 GB / TC), read per call: anvil applies env after import."""
    return int(os.environ.get("Q38JAX_MOE_REPLICAS", "1"))


# Q38JAX_MOE_DIAG=k: device d also holds the first k experts of d ^ DIAG_XOR (the
# diagonal chip's same core), so their picks never cross the 2x2's diagonal
# (moe_route.slot_of).
DIAG_XOR = 6


def moe_diag() -> int:
    """Q38JAX_MOE_DIAG: experts per device with a diagonal copy (default 16 at R = 1,
    +3.75 GB / TC; 0: none), read per call."""
    k = int(os.environ.get("Q38JAX_MOE_DIAG", "16" if moe_replicas() == 1 else "0"))
    if not 0 <= k <= C.E // C.NDEV or (k and moe_replicas() != 1):
        raise ValueError(
            f"Q38JAX_MOE_DIAG={k}: needs 0..{C.E // C.NDEV} and Q38JAX_MOE_REPLICAS=1"
        )
    return k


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
    replicas: int | None = None,
) -> dict:
    """replicas: expert copies (default moe_replicas()); 1 gives the canonical [layers,
    experts, ...]."""
    nq, ng = n_types(layers)
    slots = experts * (moe_replicas() if replicas is None else replicas)
    if replicas is None:
        slots += C.NDEV * moe_diag()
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
    col = P(None, None, AX)
    qsa = {
        # per head [q; gate]; dcp: 3 heads / device, sp: all heads on every device
        "wq": _s(mesh, (nq, C.H, C.NQ * 2 * C.HD), BF16, R if qsa_sp() else col),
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


def mirror_experts(a: jax.Array, replicas: int, diag: int = 0) -> jax.Array:
    """Canonical [L, E, ...] -> slots [L, R * E (+ NDEV * diag), ...]: device d's slots
    hold the experts of its replica group d // R (canonical devices d // R * R .. d //
    R * R + R - 1); with diag (R = 1) its own experts, then the first diag of d ^
    DIAG_XOR."""
    if (
        replicas < 1
        or C.NDEV % replicas
        or a.shape[1] % C.NDEV
        or (diag and replicas != 1)
    ):
        raise ValueError(
            f"replicas {replicas}, diag {diag}, experts {a.shape[1]}: need "
            "NDEV % R == 0 == E % NDEV, diag only at R = 1"
        )
    if (
        diag
    ):  # block-wise: d ^ DIAG_XOR reverses the chip order (a flip, never a gather)
        if C.NDEV != 8 or DIAG_XOR != 6:
            raise ValueError("diag copies assume 8 devices, 2 per chip, DIAG_XOR 6")
        x = a.reshape(a.shape[0], C.NDEV // 2, 2, -1, *a.shape[2:])
        mate = jnp.flip(x, axis=1)[:, :, :, :diag]
        return jnp.concatenate([x, mate], 3).reshape(a.shape[0], -1, *a.shape[2:])
    ng = C.NDEV // replicas
    x = a.reshape(a.shape[0], ng, 1, -1, *a.shape[2:])
    x = jnp.broadcast_to(x, (x.shape[0], ng, replicas) + x.shape[3:])
    return x.reshape(a.shape[0], -1, *a.shape[2:])


def canonical_experts(a: jax.Array, experts: int) -> jax.Array:
    """Inverse of mirror_experts on one layer: slots [R * E (+ NDEV * diag), ...] -> [E,
    ...]."""
    diag = (a.shape[0] - experts) // C.NDEV if moe_diag() else 0
    if diag:
        if a.shape[0] != experts + C.NDEV * diag:
            raise ValueError(
                f"{a.shape[0]} expert slots are not {experts} experts + diag copies"
            )
        x = a.reshape(C.NDEV, -1, *a.shape[1:])
        return x[:, : experts // C.NDEV].reshape(experts, *a.shape[1:])
    replicas = a.shape[0] // experts
    if a.shape[0] % experts or C.NDEV % replicas:
        raise ValueError(
            f"{a.shape[0]} expert slots are not a replica set of {experts} experts"
        )
    if replicas == 1:
        return a
    return a.reshape(C.NDEV // replicas, replicas, -1, *a.shape[1:])[:, 0].reshape(
        experts, *a.shape[1:]
    )


def mirror_moe(moe: dict, replicas: int) -> dict:
    """mirror_experts over a canonical moe weight dict's expert arrays."""
    return {
        k: mirror_experts(v, replicas) if k in MOE_KEYS else v for k, v in moe.items()
    }


def place_moe(moe: dict, specs: dict) -> dict:
    """Mirror a loaded canonical moe dict onto weight_specs(mesh)["moe"], one array at a
    time (each canonical array is dropped once mirrored)."""
    out = dict(moe)
    diag = moe_diag()
    for k in MOE_KEYS:
        out[k] = jax.jit(
            lambda a, k=k: mirror_experts(
                a, (specs[k].shape[1] - C.NDEV * diag) // a.shape[1], diag
            ),
            out_shardings=specs[k].sharding,
        )(out.pop(k))
    return out


def check_replica_groups(devices, replicas: int | None = None) -> None:
    """At R = 2 or with diag copies, mesh devices 2i, 2i + 1 must be one chip's two
    TensorCores; diag copies also need d and d ^ DIAG_XOR on diagonal chips, same
    core."""
    r = moe_replicas() if replicas is None else replicas
    diag = moe_diag()
    if (r != 2 and not diag) or devices[0].platform != "tpu":
        return
    for i in range(0, len(devices), 2):
        a, b = devices[i], devices[i + 1]
        if tuple(a.coords) != tuple(b.coords) or a.core_on_chip == b.core_on_chip:
            raise ValueError(
                f"mesh devices {i}, {i + 1} ({a}, {b}) are not one chip's two cores"
            )
    for i, a in enumerate(devices if diag else ()):
        b = devices[i ^ DIAG_XOR]
        if a.core_on_chip != b.core_on_chip or any(
            u == v for u, v in zip(tuple(a.coords)[:2], tuple(b.coords)[:2])
        ):
            raise ValueError(
                f"mesh devices {i}, {i ^ DIAG_XOR} ({a}, {b}): not diagonal"
            )


def cache_specs(mesh: Mesh | None, max_len: int, layers: int | None = None) -> dict:
    """QSA kv / kc cache specs of one layer, or stacked [layers, ...] (one buffer the
    layer loop indexes in place) when layers is given. max_len: cache rows, a multiple
    of DCP * DCP_PAGE."""
    dev = P(AX) if layers is None else P(None, AX)
    lead = () if layers is None else (layers,)
    if max_len % (C.DCP * C.DCP_PAGE):
        raise ValueError(
            f"max_len {max_len} must be a multiple of {C.DCP * C.DCP_PAGE}"
        )
    pages = max_len // (C.DCP * C.DCP_PAGE)
    kpages = max_len // (C.DCP * C.COMPRESS * C.KC_PAGE)
    if qsa_sp():  # every device a full copy: max_len rows, all groups
        pages, kpages = max_len // SP_PAGE, max_len // (C.COMPRESS * C.KC_PAGE)
    page = SP_PAGE if qsa_sp() else C.DCP_PAGE
    return {
        "kv": _s(mesh, lead + (C.NDEV, pages, page, 1, C.KV_SLOTS, C.HD), FP8, dev),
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


SCALE_KEYS = ("w13_s", "w2_s")


# --------------------------------------------------------------------------------------
# QSA cache views (global arrays; the reference's token-major views and chunk writes)


def _kv_dev(x: jax.Array) -> jax.Array:
    """[NDEV, ...] -> [NKV, replica, DCP rank, ...]: device d = (d // 4, d // 2 % 2, d %
    2)."""
    return x.reshape(C.NKV, C.NDEV // (C.NKV * C.DCP), C.DCP, *x.shape[1:])


def max_len_of(kv: jax.Array) -> int:
    """Cache rows of a layer's kv state (global or per-device shape)."""
    return kv.shape[1] * (SP_PAGE if qsa_sp() else C.DCP * C.DCP_PAGE)


def kv_tokens(kv: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A layer's K, V [L, NKV, HD] from its cache kv [NDEV, pages, page, 1, 4, HD]."""
    if qsa_sp():
        x = kv[0].reshape(-1, C.KV_SLOTS, C.HD)
        return x[:, 0::2], x[:, 1::2]
    x = _kv_dev(kv)[:, 0, :, :, :, 0]  # [NKV, DCP, pages, DCP_PAGE, 4, HD]
    x = x.transpose(2, 1, 3, 0, 4, 5).reshape(-1, C.NKV, C.KV_SLOTS, C.HD)
    return x[:, :, 0], x[:, :, 1]


def kv_rows_sp(k: jax.Array, v: jax.Array) -> jax.Array:
    """Sequence-parallel cache rows [..., 1, 4, HD] of fp8 K, V [..., NKV, HD]: K0, V0,
    K1, V1."""
    return jnp.stack([k, v], -2).reshape(*k.shape[:-2], 1, C.KV_SLOTS, C.HD)


def kv_rows(k: jax.Array, v: jax.Array) -> jax.Array:
    """Cache rows [..., 1, 4, HD] of fp8 K, V [..., HD]: K, V, then the zero slots."""
    z = jnp.zeros_like(k)
    return jnp.stack([k, v, z, z], -2)[..., None, :, :]


def kv_write(kv: jax.Array, k: jax.Array, v: jax.Array, c0) -> jax.Array:
    """Write a chunk's fp8 K, V [T, NKV, HD] (c0, T multiples of DCP * DCP_PAGE) into
    every replica."""
    t = k.shape[0]
    if qsa_sp():
        x = kv_rows_sp(k, v).reshape(1, t // SP_PAGE, SP_PAGE, 1, C.KV_SLOTS, C.HD)
        x = jnp.broadcast_to(x, (kv.shape[0],) + x.shape[1:])
        return jax.lax.dynamic_update_slice(kv, x, (0, c0 // SP_PAGE, 0, 0, 0, 0))
    x = kv_rows(k, v).reshape(
        t // (C.DCP * C.DCP_PAGE), C.DCP, C.DCP_PAGE, C.NKV, 1, C.KV_SLOTS, C.HD
    )
    x = x.transpose(3, 1, 0, 2, 4, 5, 6)[
        :, None
    ]  # [NKV, 1, DCP, pages, DCP_PAGE, 1, 4, HD]
    x = jnp.broadcast_to(x, (C.NKV, C.NDEV // (C.NKV * C.DCP)) + x.shape[2:])
    x = x.reshape(C.NDEV, *x.shape[3:])
    return jax.lax.dynamic_update_slice(
        kv, x, (0, c0 // (C.DCP * C.DCP_PAGE), 0, 0, 0, 0)
    )


def kv_replicate(kv: jax.Array) -> jax.Array:
    """Copy replica 0 of every (kv head, DCP rank) to the other devices holding it (test
    inits)."""
    if qsa_sp():
        return jnp.broadcast_to(kv[:1], kv.shape)
    x = _kv_dev(kv)
    return jnp.broadcast_to(x[:, :1], x.shape).reshape(kv.shape)


def kc_replicate(kc: jax.Array) -> jax.Array:
    """Copy devices 0, 1 (DCP ranks 0, 1) to the other devices (test inits)."""
    if qsa_sp():
        return jnp.broadcast_to(kc[:1], kc.shape)
    return jnp.tile(kc[: C.DCP], (C.NDEV // C.DCP,) + (1,) * (kc.ndim - 1))


_KC_OWN = C.DCP_PAGE // C.COMPRESS  # consecutive groups one DCP rank owns


def kc_groups(kc: jax.Array) -> jax.Array:
    """Compressed keys [G, DIDX] from a layer's kc [NDEV, kpages, 16, 2, KC_LANES]."""
    if qsa_sp():
        return kc[0].reshape(-1, C.KC_LANES)[:, : C.DIDX]
    x = kc[: C.DCP].reshape(C.DCP, -1, _KC_OWN, C.KC_LANES)[
        ..., : C.DIDX
    ]  # device r holds rank r
    return x.transpose(1, 0, 2, 3).reshape(-1, C.DIDX)


def kc_chunk_sp(g: jax.Array) -> jax.Array:
    """Sequence-parallel: a chunk's groups [T/4, DIDX] -> pages [T/128, 16, 2,
    KC_LANES]."""
    x = jnp.pad(g, ((0, 0), (0, C.KC_LANES - C.DIDX)))
    return x.reshape(-1, C.KC_PAGE // 2, 2, C.KC_LANES)


def kc_chunk(g: jax.Array) -> jax.Array:
    """A chunk's groups [T/4, DIDX] -> per DCP rank pages [DCP, T/256, 16, 2,
    KC_LANES]."""
    x = g.reshape(-1, C.DCP, _KC_OWN, C.DIDX).transpose(1, 0, 2, 3)
    x = jnp.pad(x, ((0, 0),) * 3 + ((0, C.KC_LANES - C.DIDX),))
    return x.reshape(C.DCP, -1, C.KC_PAGE // 2, 2, C.KC_LANES)


def kc_write(kc: jax.Array, g: jax.Array, c0) -> jax.Array:
    """Write a chunk's groups [T/4, DIDX] (c0, T multiples of DCP * DCP_PAGE) into every
    replica."""
    if qsa_sp():
        x = jnp.broadcast_to(
            kc_chunk_sp(g)[None], (kc.shape[0],) + kc_chunk_sp(g).shape
        )
        return jax.lax.dynamic_update_slice(
            kc, x, (0, c0 // (C.COMPRESS * C.KC_PAGE), 0, 0, 0)
        )
    x = jnp.tile(kc_chunk(g), (C.NDEV // C.DCP, 1, 1, 1, 1))
    return jax.lax.dynamic_update_slice(
        kc, x, (0, c0 // (C.DCP * C.COMPRESS * C.KC_PAGE), 0, 0, 0)
    )


# --------------------------------------------------------------------------------------
# Chunk bounds: dynamic_update_slice clamps an out-of-range start and embed[ids] clamps
# bad ids, so both would silently overwrite live cache rows. Static values raise; traced
# ones return a flag that poisons the chunk (anvil executables cannot carry host
# callbacks).


def token_align() -> int:
    """T granularity: whole DCP page pairs; SP QSA also SP_PAGE rows per device."""
    return C.NDEV * SP_PAGE if qsa_sp() else CHUNK_ALIGN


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
