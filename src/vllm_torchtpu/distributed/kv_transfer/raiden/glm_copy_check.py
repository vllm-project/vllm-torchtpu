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
"""Byte check of the GLM DCP identity transfer: every landed token row
against the producer's.

The identity transfer (TPU_RAIDEN_GLM_DCP_IDENTITY,
byte_spans.lower_glm_dcp_identity_spans) copies producer TP rank r's page o of
a request whole into decode TP rank r's page o. Under TPU_RAIDEN_GLM_COPY_CHECK
both peers log, for one load in N, a 32-bit digest of every token's row of
every copied page, per pool role (latent, rotary, index): the producer when it
registers the send (at the finish for a send registered ahead of it, after the
step's KV writes, the drafter's included), the decode when the load lands.
scripts/glm_copy_check_digests.py compares them token for token. A copy of
bytes is checked, so the reading is equality. Each record also carries the
KV cache layers its digests cover against the layers the runner allocates,
overall and for the drafter's layers (``coverage``): a transfer that read the
draft layer's pages before the drafter wrote them differs only there.

The switches are registered here and not in envs.py: traced layer code calls
functions of envs.py, so vLLM hashes its text into every program's compile
key, and every name envs.py registers enters the TPU compile hash. No compile
key reads this module, so the switches re-key nothing.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import json
import zlib
from collections.abc import Callable, Collection, Sequence
from typing import Any

import numpy as np

from vllm_torchtpu.envs import env_nonnegative_int

from .pool_manifest import TAG_DSA_IDX, TAG_MLA_NOPE, TAG_MLA_ROPE, PoolManifest
from .tags import class_tag

# One load in N (0 = off), picked by the producer's request id on both peers.
check_every = env_nonnegative_int("TPU_RAIDEN_GLM_COPY_CHECK", 0)
# The most loads one rank checks.
check_max = env_nonnegative_int("TPU_RAIDEN_GLM_COPY_CHECK_MAX", 200)

EVENT = "glm_copy_digest"
ROLES = ("latent", "rotary", "index")
_ROLE_OF_CLASS = {
    TAG_MLA_NOPE: "latent",
    TAG_MLA_ROPE: "rotary",
    TAG_DSA_IDX: "index",
}

# The token axis of a page. Token-major: the leading rows hold whole tokens in
# order, so a flat [P, -1] view is the token axis (the cache writers' own
# reshape(page, P, -1)); this covers the latent rows, the packed rotary rows
# and the packed-row indexer cache. Token-minor: the last axis holds one token
# a lane (the SEQ_ALONG_LANE indexer K cache).
TOKEN_MAJOR = "token_major"
TOKEN_MINOR = "token_minor"

# Blocks one digest call reads from every pool.
DIGEST_BLOCKS = 8


@dataclasses.dataclass(frozen=True)
class PoolForm:
    """What one digest program depends on besides the block count."""

    kind: str
    page_shape: tuple[int, ...]
    dtype: str

    @classmethod
    def of(cls, pool: Any, kind: str) -> PoolForm:
        return cls(
            kind=kind,
            page_shape=tuple(int(dim) for dim in pool.shape[1:]),
            dtype=str(pool.dtype).replace("torch.", ""),
        )


def page_kind(shape: Sequence[int], page_tokens: int, *, seq_along_lane: bool) -> str:
    """The token axis of one cache tensor ``[blocks, *page]``."""
    page = tuple(int(dim) for dim in shape[1:])
    if int(np.prod(page)) % page_tokens:
        raise ValueError(f"page {page} does not hold {page_tokens} tokens")
    if seq_along_lane:
        if page[-1] != page_tokens:
            raise ValueError(
                f"SEQ_ALONG_LANE page {page} must end in {page_tokens} tokens"
            )
        return TOKEN_MINOR
    if page_tokens % page[0]:
        raise ValueError(f"page {page} has no token-major row axis for {page_tokens}")
    return TOKEN_MAJOR


def check_pools(
    manifest: PoolManifest, page_tokens: int, *, indexer_seq_along_lane: bool
) -> dict[str, list[tuple[Any, PoolForm]]]:
    """The admitted storages by pool role, each storage once, in manifest
    order: the pools the transfer copies."""
    out: dict[str, list[tuple[Any, PoolForm]]] = {role: [] for role in ROLES}
    seen: set[int] = set()
    for pool in manifest.pools:
        role = _ROLE_OF_CLASS.get(class_tag(pool.tag))
        if role is None:
            raise ValueError(f"GLM copy check has no role for pool tag {pool.tag!r}")
        if pool.storage_index in seen:
            continue
        seen.add(pool.storage_index)
        tensor = manifest.storages[pool.storage_index]
        kind = page_kind(
            tensor.shape,
            page_tokens,
            seq_along_lane=indexer_seq_along_lane and role == "index",
        )
        out[role].append((tensor, PoolForm.of(tensor, kind)))
    missing = [role for role in ROLES if not out[role]]
    if missing:
        raise ValueError(f"GLM copy check found no pools for roles {missing}")
    return out


def coverage(
    manifest: PoolManifest,
    expected_layers: Collection[str] | None,
    draft_layers: Collection[str],
) -> dict[str, int]:
    """KV cache layers whose pages the digests read, against the layers
    expected: ``read`` / ``expected`` over all of them and ``draft_read`` /
    ``draft_expected`` over the drafter's. check_pools digests every storage
    of the manifest, so a layer is read when the manifest holds its cache.
    ``expected_layers`` None expects the manifest's own layers."""
    read = {pool.layer_name for pool in manifest.pools}
    expected = set(read if expected_layers is None else expected_layers)
    draft = expected & set(draft_layers)
    return {
        "read": len(read & expected),
        "expected": len(expected),
        "draft_read": len(read & draft),
        "draft_expected": len(draft),
    }


def token_digests_reference(
    pages: Sequence[np.ndarray], kinds: Sequence[str], page_tokens: int
) -> np.ndarray:
    """Per token of one block, a 32-bit digest of its rows over the given
    pools.

    ``pages[p]`` is pool p's page (any dtype). Each byte of a token's row is
    weighted by its position in the row and by the pool, and each pool's sum
    by the pool (odd weight 2 * p + 1), so a byte moved to another position,
    token or pool changes the digest.
    """
    total = np.zeros(page_tokens, dtype=np.uint64)
    for index, (page, kind) in enumerate(zip(pages, kinds)):
        raw = np.ascontiguousarray(page).view(np.uint8)
        if kind == TOKEN_MAJOR:
            tokens = raw.reshape(page_tokens, -1)
        else:
            tokens = raw.reshape(-1, page_tokens).T
        weight = np.uint64(2 * index + 1)
        weights = (
            2 * np.arange(tokens.shape[1], dtype=np.uint64)
            + 1
            + weight * np.uint64(65537)
        )
        total += (tokens.astype(np.uint64) * weights).sum(axis=1) * weight
    return (total & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def token_digest_part(page: Any, kind: str, page_tokens: int, weight: Any) -> Any:
    """One pool's term of the token digest for ``[B, *page]`` blocks
    (uint32), ``weight`` = 2 * pool index + 1 as in
    ``token_digests_reference``."""
    import jax
    import jax.numpy as jnp

    raw = (
        jax.lax.bitcast_convert_type(page, jnp.uint8)
        if page.dtype != jnp.uint8
        else page
    )
    blocks = raw.shape[0]
    if kind == TOKEN_MAJOR:
        tokens = raw.reshape(blocks, page_tokens, -1)
    else:
        tokens = jnp.swapaxes(raw.reshape(blocks, -1, page_tokens), 1, 2)
    weight = jnp.asarray(weight, dtype=jnp.uint32)
    weights = (
        2 * jnp.arange(tokens.shape[2], dtype=jnp.uint32)
        + 1
        + weight * jnp.uint32(65537)
    )
    per_token = (tokens.astype(jnp.uint32) * weights).sum(axis=2, dtype=jnp.uint32)
    return per_token * weight


def token_digests_jax(pages: Sequence[Any], kinds: Sequence[str], page_tokens: int):
    """``token_digests_reference`` for ``[B, *page]`` blocks, in uint32."""
    total = None
    for index, (page, kind) in enumerate(zip(pages, kinds)):
        part = token_digest_part(page, kind, page_tokens, 2 * index + 1)
        total = part if total is None else total + part
    return total


def _annotate_jax(fn: Any, names: Sequence[str]) -> Any:
    """Gives a JAX function the real (not string) annotations jax_op reads."""
    import jax

    fn.__annotations__ = {name: jax.Array for name in names}
    fn.__annotations__["return"] = jax.Array
    return fn


@functools.cache
def _digest_op(form: PoolForm, page_tokens: int):
    """Adds one pool's token digests of the given blocks to a running total."""
    from torch_tpu._internal import pallas

    def fn(pool, blocks, total, weight):
        import jax.numpy as jnp

        page = jnp.take(pool, blocks, axis=0)
        return total + token_digest_part(page, form.kind, page_tokens, weight[0])

    _annotate_jax(fn, ("pool", "blocks", "total", "weight"))
    shape = "x".join(map(str, form.page_shape))
    return pallas.jax_op(
        f"pallas::glm_copy_digest_{form.kind}_{shape}_{form.dtype}_p{page_tokens}",
        fn,
    )


def token_digests(
    pools: Sequence[Any],
    forms: Sequence[PoolForm],
    page_tokens: int,
    block_ids: Sequence[int],
) -> np.ndarray:
    """The token digests of ``block_ids`` over the given pools on device,
    ``[len(block_ids), page_tokens]`` uint32 (one host read at the end)."""
    import torch

    device = pools[0].device
    weights = [
        torch.tensor([2 * index + 1], dtype=torch.uint32).to(device)
        for index in range(len(pools))
    ]
    parts = []
    ids = [int(b) for b in block_ids]
    for start in range(0, len(ids), DIGEST_BLOCKS):
        chunk = ids[start : start + DIGEST_BLOCKS]
        chunk = chunk + [0] * (DIGEST_BLOCKS - len(chunk))
        blocks = torch.tensor(chunk, dtype=torch.int32).to(device)
        total = torch.zeros(
            (DIGEST_BLOCKS, page_tokens), dtype=torch.uint32, device=device
        )
        for pool, form, weight in zip(pools, forms, weights):
            total = _digest_op(form, page_tokens)(pool, blocks, total, weight)
        parts.append(total)
    rows = np.concatenate([t.cpu().numpy() for t in parts], axis=0)
    return rows[: len(ids)]


def selected(source_req_id: str, every: int) -> bool:
    """Whether a load joins the check. Both peers pick by the producer's
    request id, so the same loads are checked on both."""
    return every > 0 and zlib.crc32(str(source_req_id).encode()) % every == 0


def encode(rows: np.ndarray) -> str:
    """Base64 of little-endian uint32 rows, as the checker reads them."""
    return base64.b64encode(np.asarray(rows, dtype="<u4").tobytes()).decode()


class CopyCheck:
    """One rank's side of the check: picks loads, digests their pages and
    logs one ``glm_copy_digest`` record a load."""

    def __init__(
        self,
        *,
        manifest: PoolManifest,
        page_tokens: int,
        indexer_seq_along_lane: bool,
        tp_rank: int,
        dcp_size: int,
        interleave: int,
        every: int,
        limit: int,
        log: Callable[[str], None],
        digest: Callable[..., np.ndarray] = token_digests,
        expected_layers: Collection[str] | None = None,
        draft_layers: Collection[str] = (),
    ) -> None:
        if dcp_size <= 0 or interleave <= 0 or page_tokens % interleave:
            raise ValueError(
                f"GLM copy check geometry: dcp_size={dcp_size}, "
                f"interleave={interleave}, page_tokens={page_tokens}"
            )
        self.by_role = check_pools(
            manifest, page_tokens, indexer_seq_along_lane=indexer_seq_along_lane
        )
        self.coverage = coverage(manifest, expected_layers, draft_layers)
        self.page_tokens = int(page_tokens)
        self.tp_rank = int(tp_rank)
        self.dcp_size = int(dcp_size)
        self.interleave = int(interleave)
        self.every = int(every)
        self.limit = int(limit)
        self.checked = 0
        self._seen: set[tuple[str, str]] = set()
        self._log = log
        self._digest = digest

    def pool_counts(self) -> dict[str, int]:
        return {role: len(pools) for role, pools in self.by_role.items()}

    def record(
        self,
        side: str,
        source_req_id: str,
        num_tokens: int,
        ordinals: Sequence[int],
        block_ids: Sequence[int],
        dst_req_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Digests and logs a selected load's pages: on the producer
        (``side`` "src") its request's pages in order, on the decode ("dst")
        the landed ones. ``ordinals[i]`` is the request page that
        ``block_ids[i]`` holds. Returns the record, or None when the load is
        not checked."""
        key = (side, str(source_req_id))
        if (
            not block_ids
            or key in self._seen
            or self.checked >= self.limit
            or not selected(source_req_id, self.every)
        ):
            return None
        if len(ordinals) != len(block_ids):
            raise ValueError(
                f"{len(ordinals)} ordinals for {len(block_ids)} blocks of "
                f"{source_req_id}"
            )
        self._seen.add(key)
        self.checked += 1
        digests = {}
        for role in ROLES:
            pools = [tensor for tensor, _ in self.by_role[role]]
            forms = [form for _, form in self.by_role[role]]
            digests[role] = encode(
                self._digest(pools, forms, self.page_tokens, list(block_ids))
            )
        rec: dict[str, Any] = {
            "event": EVENT,
            "side": side,
            "req_id": str(source_req_id),
            "tp_rank": self.tp_rank,
            "dcp_rank": self.tp_rank % self.dcp_size,
            "dcp_size": self.dcp_size,
            "interleave": self.interleave,
            "page_tokens": self.page_tokens,
            "num_tokens": int(num_tokens),
            "ordinals": [int(o) for o in ordinals],
            "pools": self.pool_counts(),
            "coverage": dict(self.coverage),
            "digests": digests,
        }
        if dst_req_id is not None:
            rec["dst_req_id"] = str(dst_req_id)
        self._log(json.dumps(rec, sort_keys=True))
        return rec
