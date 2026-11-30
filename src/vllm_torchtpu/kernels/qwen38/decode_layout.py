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
"""Decode state layout: sequence-owner (SP) caches and states, shared with prefill.

Sequence b lives on device b // slots in slot b % slots (slots = B / NDEV). QSA KV /
indexer caches are per-slot page ranges of max_len rows; GDN ssm, conv, PLE and indexer
raw-key states are owner-sharded on their batch axis. MTP (k = 3) verifies VERIFY = 4
tokens per sequence; the previous step's VERIFY tokens stay as a log next to the
committed state and the next step replays the n_acc accepted ones (rejected tokens never
touch the committed state).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38 import layout
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8
from vllm_torchtpu.kernels.qwen38.layout import AX, SP_PAGE

VERIFY = 4  # MTP k = 3: verify T = 4 tokens per sequence
CONV_HIST = C.CONV_K - 1  # committed pre-conv rows the GDN conv taps need
KR_HIST = C.COMPRESS - 1  # committed raw indexer keys of the open group
PLE_HIST = C.PLE_STATE  # committed PLE conv inputs (dilation 3, 4 taps)
KC_ROWS = C.COMPRESS * C.KC_PAGE  # cache rows per indexer page (128)


def slots_of(batch: int) -> int:
    if batch % C.NDEV:
        raise ValueError(f"batch {batch} does not split over {C.NDEV} devices")
    return batch // C.NDEV


def check_max_len(max_len: int) -> None:
    if max_len % SP_PAGE or max_len % KC_ROWS:
        raise ValueError(
            f"slot rows {max_len}: not a multiple of {SP_PAGE} and {KC_ROWS}"
        )


def _s(
    mesh: Mesh | None, shape: tuple[int, ...], dtype: jnp.dtype, spec: P
) -> jax.ShapeDtypeStruct | P:
    if mesh is None:
        return spec
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))


def state_specs(
    mesh: Mesh | None, batch: int, max_len: int, layers: int = C.LAYERS
) -> dict[str, jax.ShapeDtypeStruct | P]:
    """kv / kc: [layers, NDEV, slots * pages, ...] (prefill's per-request cache is one
    slot); conv / kr / ple: committed history rows then the previous step's VERIFY log
    rows."""
    check_max_len(max_len)
    nq, ng = layout.n_types(layers)
    slots = slots_of(batch)
    own = P(None, AX)
    return {
        "kv": _s(
            mesh,
            (nq, C.NDEV, slots * max_len // SP_PAGE, SP_PAGE, 1, C.KV_SLOTS, C.HD),
            FP8,
            own,
        ),
        "kc": _s(
            mesh,
            (nq, C.NDEV, slots * max_len // KC_ROWS, C.KC_PAGE // 2, 2, C.KC_LANES),
            BF16,
            own,
        ),
        "kr": _s(mesh, (nq, batch, KR_HIST + VERIFY, C.DIDX), BF16, own),
        "conv": _s(mesh, (ng, batch, CONV_HIST + VERIFY, C.CONV_DIM), BF16, own),
        "gdn_ba": _s(mesh, (ng, batch, VERIFY, 2 * C.HV), BF16, own),
        "gdn_ssm": _s(mesh, (ng, batch, C.HV, C.DV, C.DK), F32, own),
        "ple": _s(mesh, (batch, PLE_HIST + VERIFY, C.HS), BF16, P(AX)),
    }


def input_specs(mesh: Mesh | None, batch: int) -> dict[str, jax.ShapeDtypeStruct | P]:
    """ids [B, VERIFY] (replicated: the column-sharded embedding needs every id); ple_e:
    looked-up PLE rows (host side, as in prefill); ctx: committed length = position of
    the first verify token; n_acc: accepted tokens of the logged previous step (0 ..
    VERIFY); dev: device_ids; live: False on padding rows (their tokens pick no
    expert, so they read no expert weights; their outputs are garbage)."""
    return {
        "dev": _s(mesh, (C.NDEV,), jnp.int32, P(AX)),
        "live": _s(mesh, (batch,), jnp.bool_, P(AX)),
        "ids": _s(mesh, (batch, VERIFY), jnp.int32, P()),
        "ple_e": _s(mesh, (batch * VERIFY, C.H), BF16, P(AX)),
        "ctx": _s(mesh, (batch,), jnp.int32, P(AX)),
        "n_acc": _s(mesh, (batch,), jnp.int32, P(AX)),
    }


def device_ids(mesh: Mesh) -> jax.Array:
    """arange(NDEV) sharded P(AX), built on host: the step's device index as data
    (axis_index / traced sharded iotas lower to partition-id; torch_tpu rejects it)."""
    return jax.device_put(np.arange(C.NDEV, dtype=np.int32), NamedSharding(mesh, P(AX)))


# Per-device views (inside a shard_map): caches flattened to pages


def flat_pages(cache: jax.Array) -> jax.Array:
    """Local [nq, 1, slots * pages, ...] -> [nq * slots * pages, ...] (a bitcast)."""
    return cache.reshape((-1,) + cache.shape[3:])


@dataclasses.dataclass(frozen=True)
class Geom:
    """Per-device cache geometry: slots sequences, spp KV pages and kpps indexer pages
    per slot."""

    slots: int
    spp: int
    kpps: int

    @staticmethod
    def of(kv_flat: jax.Array, kc_flat: jax.Array, nq: int, slots: int) -> Geom:
        spp, kpps = kv_flat.shape[0] // (nq * slots), kc_flat.shape[0] // (nq * slots)
        if spp * SP_PAGE != kpps * KC_ROWS:
            raise ValueError(
                f"kv {kv_flat.shape} / kc {kc_flat.shape}: slot lengths differ"
            )
        return Geom(slots, spp, kpps)

    @property
    def max_len(self) -> int:
        return self.spp * SP_PAGE

    def kv_page(
        self, li: int | jax.Array, slot: jax.Array, pos: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """(page, row) of token pos of slot in layer li of flat_pages(kv)."""
        return (li * self.slots + slot) * self.spp + pos // SP_PAGE, pos % SP_PAGE

    def kc_base(self, li: int | jax.Array, slot: jax.Array) -> jax.Array:
        """First page of slot in layer li of flat_pages(kc)."""
        return (li * self.slots + slot) * self.kpps


def committed(hist: jax.Array, n_acc: jax.Array, keep: int) -> jax.Array:
    """Per sequence the last keep committed rows of hist [Bl, keep + VERIFY, ...] after
    accepting n_acc [Bl] of the logged rows: rows n_acc .. n_acc + keep (selects: a
    batched dynamic slice lowers to a per-sequence loop)."""
    nb = n_acc.reshape((-1,) + (1,) * (hist.ndim - 1))
    out = hist[:, :keep]
    for n in range(1, VERIFY + 1):
        out = jnp.where(nb == n, hist[:, n : n + keep], out)
    return out


def check_step(
    ctx: jax.Array, n_acc: jax.Array, ids: jax.Array, max_len: int
) -> jax.Array:
    """Runtime flag: a bad step (ctx outside [0, max_len - VERIFY], n_acc outside [0,
    VERIFY], ids outside the vocab) poisons the step; scatters would clamp instead."""
    return (
        jnp.any((ctx < 0) | (ctx > max_len - VERIFY))
        | jnp.any((n_acc < 0) | (n_acc > VERIFY))
        | jnp.any((ids < 0) | (ids >= C.VOCAB))
    )
