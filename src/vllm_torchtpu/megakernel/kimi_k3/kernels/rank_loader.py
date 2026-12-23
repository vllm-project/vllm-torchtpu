# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Streaming per-rank readers for the TP32 pre-shards (decode and prefill).

Both megakernels read the same pre-sharded rank directories
(``<presharded>/rankNN/{index.json, dense.bin, expert_*.bin}``); the prefill
additionally reads the SP projection cache
(``latent_down.bin``, ``latent_up.bin``, ``shared_{gu,down}_{0,1}.bin``).
Seeks and mmap page faults are slow on network storage, so reads are mostly
large sequential ``readinto`` calls on separate handles, straight into the
numpy array the caller keeps (the regrouped EP16 expert parts slice
memory-mapped shards instead).

The iterators yield ``(group, name, array)`` host arrays for one rank, in
the per-rank layout the kernels consume (no leading rank axis). They are
independent of JAX so a vLLM worker can upload them through torch.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vllm_torchtpu.megakernel.kimi_k3 import dsa
from vllm_torchtpu.megakernel.kimi_k3.config import active as _config
from vllm_torchtpu.megakernel.kimi_k3.kernels import (
    expert_replicas,
    routed_expert_layout,
)
from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2.layout import (
    v2_bytes_factor,
    v2_expert_layout,
)

CHUNK = 64 << 20
EXPERT_FAMILIES = ("expert_gu", "expert_gus", "expert_down", "expert_ds")
PREFILL_EXPERTS = "prefill-experts"  # a pre-shard's prefill-layout expert files (``preshard prefill-experts``)
PREFILL_COMMON = ("attn_res", "attn_norm", "mlp_res", "ffn_norm", "dense_gu", "dense_down")
PREFILL_IO = ("embedding", "lm_head", "output_res", "final_norm")
PREFILL_KDA = ("k_gate", "k_fb", "k_projection", "k_conv", "k_a_log", "k_dt", "k_norm", "k_o")
# The prefill stage's KDA families: also every head group's update-rate weight (:func:`kda_rate_weight`).
PREFILL_STAGE_KDA = PREFILL_KDA + ("k_rates",)
PREFILL_MLA = ("m_qa", "m_qb", "m_ka", "m_kb", "m_gate", "m_qnorm", "m_knorm", "m_o")
PREFILL_MOE_DENSE = ("router", "router_bias", "latent_norm")
# Prefill families that are the decoder's tensors as loaded (EP8 experts; k_o
# and m_o differ, and the latent and shared projections come from the SP cache).
PREFILL_SHARED = (PREFILL_IO + PREFILL_COMMON
                  + tuple(n for n in PREFILL_KDA if n != "k_o")
                  + tuple(n for n in PREFILL_MLA if n != "m_o")
                  + PREFILL_MOE_DENSE + EXPERT_FAMILIES)
# Kimi-K3.1's decoder holds these MLA families in another form: index-key
# columns appended to m_ka and m_qb, m_qnorm and m_knorm packed as m_norms.
K31_DECODE_ONLY = ("m_ka", "m_qb", "m_qnorm", "m_knorm")


def prefill_shared_families(dsa: bool, sparse_rows: bool) -> tuple[str, ...]:
    """The prefill families an aggregate engine takes from its decoder:
    :data:`PREFILL_SHARED`, without :data:`K31_DECODE_ONLY` for Kimi-K3.1
    (``dsa``) and without m_qb and m_kb when the prefill holds every head
    (``mla_sparse_prefill`` rows)."""
    other = set(K31_DECODE_ONLY if dsa else ()) | ({"m_qb", "m_kb"} if sparse_rows else set())
    return tuple(n for n in PREFILL_SHARED if n not in other)


def _dtype(name: str) -> np.dtype:
    if name == "bfloat16":
        import ml_dtypes
        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(name)


STREAMS = _config().read_streams  # handles per contiguous range
MIN_STREAM_BYTES = 256 << 20


def _read_range(path: Path, offset: int, view: memoryview) -> None:
    with open(path, "rb", buffering=0) as handle:
        handle.seek(offset)
        position = 0
        while position < len(view):
            count = handle.readinto(view[position:position + CHUNK])
            if not count:
                raise EOFError(f"{path}: short read at {offset + position}")
            position += count


def read_into(path: Path, offset: int, out: np.ndarray, streams: int | None = None) -> np.ndarray:
    """Fill ``out`` (C-contiguous) from ``path`` at ``offset``: ``streams``
    handles (default ``KernelConfig.read_streams``), each reading its own contiguous
    part sequentially. Network storage throughput scales with handles, not
    with threads sharing one."""
    view = memoryview(out.reshape(-1).view(np.uint8))
    streams = max(1, min(streams or STREAMS, len(view) // MIN_STREAM_BYTES))
    if streams == 1:
        _read_range(path, offset, view)
        return out
    step = -(-len(view) // streams)
    step = -(-step // CHUNK) * CHUNK
    parts = [(start, view[start:start + step]) for start in range(0, len(view), step)]
    with ThreadPoolExecutor(len(parts)) as pool:
        list(pool.map(lambda part: _read_range(path, offset + part[0], part[1]), parts))
    return out


def read_array(path: Path, offset: int, shape, dtype) -> np.ndarray:
    return read_into(path, offset, np.empty(tuple(shape), _dtype(dtype) if isinstance(dtype, str) else dtype))


class RankDir:
    """One rank's pre-shard directory and its index."""

    def __init__(self, presharded, rank: int, layers: int = 93):
        self.path = Path(presharded) / f"rank{rank:02d}"
        self.index = json.loads((self.path / "index.json").read_text())
        if self.index.get("rank") != rank or self.index.get("layers") != layers:
            raise ValueError(f"unexpected pre-shard index in {self.path}")
        self.families = self.index["families"]

    def spec(self, name):
        return self.families[name]

    def dense_names(self):
        return [name for name, spec in self.families.items() if spec.get("file") == "dense.bin"]

    def read_dense(self, name) -> np.ndarray:
        spec = self.families[name]
        return read_array(self.path / "dense.bin", spec["offset"], spec["shape"], spec["dtype"])

    def has_indexer(self) -> bool:
        """Whether the pre-shard carries Kimi-K3.1's indexer families."""
        return all(name in self.families for name in dsa.PRESHARD_INDEXER)

    def read_indexer(self, lo: int = 0, hi: int | None = None,
                     names: tuple[str, ...] = dsa.PRESHARD_INDEXER) -> dict[str, np.ndarray]:
        """The pre-shard's indexer families ``names`` (default all of
        ``dsa.PRESHARD_INDEXER``) as stored, MLA layers ``[lo, hi)`` (default
        all)."""
        out = {}
        for name in names:
            spec = self.families[name]
            shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
            end = shape[0] if hi is None else hi
            per_layer = int(np.prod(shape[1:])) * dtype.itemsize
            out[name] = read_array(self.path / spec["file"], spec["offset"] + lo * per_layer,
                                   (end - lo, *shape[1:]), dtype)
        return out

    def read_dense_all(self) -> dict[str, np.ndarray]:
        """Every dense family in one sequential pass over ``dense.bin``."""
        spec_of = {name: self.families[name] for name in self.dense_names()}
        order = sorted(spec_of, key=lambda n: spec_of[n]["offset"])
        end = max(spec_of[n]["offset"] + int(np.prod(spec_of[n]["shape"])) * _dtype(spec_of[n]["dtype"]).itemsize
                  for n in order)
        raw = read_into(self.path / "dense.bin", 0, np.empty(end, np.uint8))
        result = {}
        for name in order:
            spec = spec_of[name]
            dtype = _dtype(spec["dtype"])
            count = int(np.prod(spec["shape"]))
            result[name] = raw[spec["offset"]:spec["offset"] + count * dtype.itemsize].view(dtype).reshape(spec["shape"])
        return result

    def read_dense_layers(self, name, lo, hi) -> np.ndarray:
        """Layers [lo, hi) of a dense family with a leading layer axis."""
        spec = self.families[name]
        shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        return read_array(self.path / "dense.bin", spec["offset"] + lo * per_layer,
                          (hi - lo, *shape[1:]), dtype)

    def expert_layers(self, name, lo, hi, quarter_dirs) -> np.ndarray:
        """Layers [lo, hi) of an expert family, all of the EP8 group's
        experts over the TP4 quarters in ``quarter_dirs`` (gate quarters then
        up quarters along N; down and its scales along K)."""
        spec = self.families[name]
        shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        quarters = []
        for rank_dir in quarter_dirs:
            parts = []
            for filename, (first, last) in zip(spec["files"], spec["layer_ranges"]):
                a, b = max(lo, first), min(hi, last)
                if a < b:
                    parts.append(read_array(rank_dir.path / filename, (a - first) * per_layer,
                                            (b - a, *shape[1:]), dtype))
            quarters.append(np.concatenate(parts) if len(parts) > 1 else parts[0])
        return join_quarters(name, quarters)

    def expert_parts(self, name):
        """``(label, nbytes, reader)`` per file of an expert family, in layer
        order; ``label`` is ``name@index/count`` (see ``join_parts``)."""
        spec = self.families[name]
        shape = tuple(spec["shape"])
        dtype = _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        count = len(spec["files"])
        for index, (filename, (lo, hi)) in enumerate(zip(spec["files"], spec["layer_ranges"])):
            def reader(filename=filename, lo=lo, hi=hi):
                return read_into(self.path / filename, 0, np.empty((hi - lo, *shape[1:]), dtype))
            yield f"{name}@{index}/{count}", (hi - lo) * per_layer, reader

    def regrouped_expert_parts(self, name, quarter_dirs, part, parts):
        """An expert family regrouped from EP8/TP4 shards, per file like
        ``expert_parts``: experts ``part`` of ``parts`` equal slices of the EP8
        group's 112, over the TP4 quarters in ``quarter_dirs`` (two: half the
        intermediate, EP16/TP2) -- gate quarters then up quarters along N,
        down and its scales along K."""
        spec = self.families[name]
        shape = tuple(spec["shape"])  # [layers, 112, ...] per quarter
        dtype = _dtype(spec["dtype"])
        experts = shape[1] // parts
        count = len(spec["files"])
        nbytes = int(np.prod((experts,) + shape[2:])) * dtype.itemsize * len(quarter_dirs)
        for index, (filename, (lo, hi)) in enumerate(zip(spec["files"], spec["layer_ranges"])):
            def reader(filename=filename, lo=lo, hi=hi):
                quarters = []
                for rank_dir in quarter_dirs:
                    array = np.memmap(rank_dir.path / filename, dtype, "r", shape=(hi - lo, *shape[1:]))
                    quarters.append(np.array(array[:, part * experts:(part + 1) * experts]))
                return join_quarters(name, quarters)
            yield f"{name}@{index}/{count}", (hi - lo) * nbytes, reader


LATENT_TP2 = {"latent_down": 1792, "latent_up": 3584}  # a core's columns under moe_latent_tp2


def latent_half(read, name, parity):
    """``KernelConfig.moe_latent_tp2``: the core's ``parity`` half of the
    columns of the latent projection ``name`` (``read()``'s array; latent_down
    keeps only the 3584 latent columns of its 4096)."""
    width = LATENT_TP2[name]
    return np.ascontiguousarray(read()[..., parity * width:(parity + 1) * width])


def b3_layout(name, halves, parity):
    """``expert_down`` or ``expert_ds`` in the B3 layout (``KernelConfig.moe_b3``)
    of a core of ``parity``: the chip's two EP16/TP2 ``halves`` (the even core's,
    then the odd core's; K halves of the same 56 experts) joined along K, then
    the core's half of the output columns. The E8M0 scales pack four K blocks
    of a column into a little-endian uint32 (``[.., 96, 1792]`` uint8 to
    ``[.., 24, 1792]`` uint32): the bytes the kernel's word reads expect, in a
    second-minor dimension the XLA layout tiles as the kernel does."""
    joined = np.concatenate(halves, axis=2)
    half = joined.shape[-1] // 2
    joined = joined[..., parity * half:(parity + 1) * half]
    if name == "expert_down":
        return np.ascontiguousarray(joined)
    layers, experts, blocks, columns = joined.shape
    words = joined.reshape(layers, experts, blocks // 4, 4, columns).transpose(0, 1, 2, 4, 3)
    return np.ascontiguousarray(words).view(np.uint32).reshape(layers, experts, blocks // 4, columns)


def b3_parts(name, pair_dirs, parity, piece=4):
    """``(label, nbytes, reader)`` parts of ``expert_down`` or ``expert_ds`` in
    the B3 layout (:func:`b3_layout`) from the chip's two prefill expert
    directories ``pair_dirs`` (even core first), ``piece`` layers a part so
    that each read stays a bounded host buffer."""
    spec = pair_dirs[0].spec(name)
    shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
    per_layer = int(np.prod(shape[1:])) * dtype.itemsize
    pieces = [(filename, first, a, min(a + piece, last))
              for filename, (first, last) in zip(spec["files"], spec["layer_ranges"])
              for a in range(first, last, piece)]
    for index, (filename, first, a, b) in enumerate(pieces):
        def reader(filename=filename, first=first, a=a, b=b):
            halves = [read_array(d.path / filename, (a - first) * per_layer, (b - a, *shape[1:]), dtype)
                      for d in pair_dirs]
            return b3_layout(name, halves, parity)
        yield f"{name}@{index}/{len(pieces)}", 3 * (b - a) * per_layer, reader


def join_quarters(name, quarters):
    """An expert family's TP4 ``quarters`` of the same experts joined: gate
    quarters then up quarters along N (``expert_gu``, ``expert_gus``), down
    and its scales along K."""
    if name in ("expert_gu", "expert_gus"):
        half = quarters[0].shape[-1] // 2
        return np.concatenate([q[..., :half] for q in quarters] + [q[..., half:] for q in quarters], axis=-1)
    return np.concatenate(quarters, axis=2)


def prefill_quarters(rank: int) -> tuple[tuple[int, int], int, int]:
    """The prefill rank's expert sources: ``(TP4 quarter ranks, part,
    parts)``, EP16/TP2 -- experts ``part`` of ``parts`` of its EP8 group's,
    over the two quarters (same host) of its core parity."""
    group = 4 * (rank // 4)
    return (group + 2 * (rank % 2), group + 2 * (rank % 2) + 1), (rank // 2) % 2, 2


def prefill_expert_dir(presharded, rank: int, layers: int = 93) -> RankDir | None:
    """The prefill-layout expert files of ``rank`` (``PREFILL_EXPERTS`` in
    the pre-shard; ``preshard prefill-experts``), or None without them. Each
    family holds what :meth:`RankDir.regrouped_expert_parts` builds, in the
    same files and layer ranges."""
    root = Path(presharded) / PREFILL_EXPERTS
    if not (root / f"rank{rank:02d}" / "index.json").is_file():
        return None
    prefill = RankDir(root, rank, layers)
    check_prefill_layout(prefill, RankDir(presharded, rank, layers))
    return prefill


def check_prefill_layout(prefill: RankDir, own: RankDir) -> None:
    """Raise unless ``prefill``'s expert families are the prefill layout of
    ``own``'s (the same TP32 rank)."""
    quarters, _, parts = prefill_quarters(own.index["rank"])
    for name in EXPERT_FAMILIES:
        spec, source = prefill.spec(name), own.spec(name)
        joined = [source["shape"][0], source["shape"][1] // parts, *source["shape"][2:]]
        joined[-1 if name in ("expert_gu", "expert_gus") else 2] *= len(quarters)
        if (prefill.index["rank"] != own.index["rank"] or spec["shape"] != joined
                or spec["dtype"] != source["dtype"] or spec["files"] != source["files"]
                or spec["layer_ranges"] != source["layer_ranges"]):
            raise ValueError(f"{prefill.path}: {name} is not {own.path}'s prefill layout")


def split_kda_projection(families: dict) -> dict:
    """Split ``k_gate`` out of an older pre-shard's ``k_projection [.., 1792]``."""
    combined = families.get("k_projection")
    if combined is not None and combined.shape[-1] == 1792 and "k_gate" not in families:
        families["k_gate"] = np.ascontiguousarray(combined[..., 1152:1280])
        families["k_projection"] = np.ascontiguousarray(
            np.concatenate((combined[..., :1152], combined[..., 1280:]), axis=-1))
    return families


def kda_gate_source(rank_dir) -> str:
    """The family a rank's ``k_gate`` is read from: its own (Kimi-K3.1's
    pre-shard stores it apart) or an older pre-shard's ``k_projection``."""
    return "k_gate" if "k_gate" in rank_dir.families else "k_projection"


def read_kda_gate(rank_dir, lo: int, hi: int) -> np.ndarray:
    """KDA layers ``[lo, hi)``'s ``k_gate`` (:func:`kda_gate_source`)."""
    source = kda_gate_source(rank_dir)
    return split_kda_projection({source: rank_dir.read_dense_layers(source, lo, hi)})["k_gate"]


KDA_RATE_COLUMN = 4 * 384  # a head group's k_projection: q, k, v and output gate columns, then its update rates


def read_kda_rate_columns(rank_dir, lo: int, hi: int) -> np.ndarray:
    """KDA layers ``[lo, hi)``'s update-rate columns of ``rank_dir``'s
    ``k_projection`` (``[L, hidden, 3]``), read a layer at a time."""
    layers = []
    for layer in range(lo, hi):
        projection = split_kda_projection(
            {"k_projection": rank_dir.read_dense_layers("k_projection", layer, layer + 1)})["k_projection"]
        layers.append(projection[..., KDA_RATE_COLUMN:KDA_RATE_COLUMN + 3])
    return np.concatenate(layers)


def kda_rate_weight(columns) -> np.ndarray:
    """Every head group's update-rate columns (``[L, groups, hidden, 3]``, the
    TP32 ranks in order) as one ``[L, hidden, 128]`` weight: group ``j``'s at
    lanes ``3 j``, the rest zero."""
    layers, groups, hidden, heads = columns.shape
    if groups * heads > 128:
        raise ValueError(f"{groups} head groups' update rates do not fit 128 lanes")
    merged = np.transpose(columns, (0, 2, 1, 3)).reshape(layers, hidden, groups * heads)
    return np.ascontiguousarray(np.pad(merged, ((0, 0), (0, 0), (0, 128 - groups * heads))))


# Host bytes one rank may hold in flight while loading. Eight ranks share a
# host; larger budgets can push a NUMA node into direct reclaim and evict the
# page cache that keeps restarts warm.
INFLIGHT_BYTES = int(_config().load_inflight_gb * 2**30)


def _budgeted(jobs, *, budget: int = INFLIGHT_BYTES, workers: int = 8):
    """Run ``(key, nbytes, fn)`` jobs on threads with at most ``budget`` bytes
    in flight (one job always may run), yielding ``(key, result)`` in job
    order; a job's bytes are released when the caller resumes after it."""
    jobs = list(jobs)
    with ThreadPoolExecutor(workers) as pool:
        pending: list = []  # (key, nbytes, future) in submission order
        inflight = 0
        next_job = 0

        def fill():
            nonlocal inflight, next_job
            while next_job < len(jobs):
                key, nbytes, fn = jobs[next_job]
                if pending and inflight + nbytes > budget:
                    return
                pending.append((key, nbytes, pool.submit(fn)))
                inflight += nbytes
                next_job += 1

        fill()
        while pending:
            key, nbytes, future = pending.pop(0)
            result = future.result()
            yield key, result
            del result
            inflight -= nbytes
            fill()


def _dense_bytes(rank_dir: RankDir) -> int:
    specs = [rank_dir.families[n] for n in rank_dir.dense_names()]
    return max(s["offset"] + int(np.prod(s["shape"])) * _dtype(s["dtype"]).itemsize for s in specs)


def _family_bytes(spec) -> int:
    return int(np.prod(spec["shape"])) * _dtype(spec["dtype"]).itemsize


def _replica_dirs(rank_dir: RankDir, presharded, rank: int, layers: int):
    """Per replica slot (``KernelConfig.routed_expert_replica_shapes``), the pre-shard and local expert it copies."""
    replicas = expert_replicas.slots()
    out = []
    for slot in range(replicas):
        source_rank, local = expert_replicas.source(rank, slot, replicas)
        source = RankDir(presharded, source_rank, layers)
        for name in EXPERT_FAMILIES:
            fields = ("shape", "dtype", "files", "layer_ranges")
            if any(source.spec(name).get(f) != rank_dir.spec(name).get(f) for f in fields):
                raise ValueError(f"replica source rank {source_rank}'s {name} is laid out unlike rank {rank}'s")
        out.append((source, local))
    return out


def _expert_jobs(rank_dir: RankDir, presharded=None, rank: int = 0, layers: int = 93):
    """Expert families largest first, one job per file; repacked (``routed_expert_layout``, with any replica slots) when
    ``KernelConfig.routed_expert_repacked``."""
    if _config().routed_expert_repacked:
        replica_dirs = _replica_dirs(rank_dir, presharded, rank, layers) if expert_replicas.slots() else ()
        yield from routed_expert_layout.repack_jobs(rank_dir, read_into, read_array, _dtype, replica_dirs)
        return
    experts = sorted(EXPERT_FAMILIES, key=lambda n: -_family_bytes(rank_dir.spec(n)))
    for name in experts:
        yield from rank_dir.expert_parts(name)


def has_indexer(presharded, layers: int = 93) -> bool:
    """Whether the pre-shard at ``presharded`` carries Kimi-K3.1's indexer
    (False without a pre-shard there; ``dsa.presharded_has_indexer``)."""
    return dsa.presharded_has_indexer(presharded, layers)



def stage_indexer(presharded, lo: int, hi: int, *, layers: int = 93) -> dict[str, np.ndarray]:
    """The prefill stage's indexer families (``dsa.STAGE_DSA_FAMILIES``) of
    MLA layers ``[lo, hi)``: every head, from all 32 ranks' pre-shards (read
    on threads: each rank's is a few small reads)."""
    ranks = range(STAGE_HEAD_GROUPS * STAGE_RANKS)
    with ThreadPoolExecutor(len(ranks)) as pool:
        heads = list(pool.map(lambda rank: RankDir(presharded, rank, layers).read_indexer(lo, hi), ranks))
    return dsa.stage_presharded_indexer(heads)

def iter_decode_rank(presharded, rank: int, *, layers: int = 93,
                     attention_dp: int = 1,
                     synthetic_indexer: tuple[str, int] | None = None,
                     indexer: bool = False) -> Iterator[tuple[str, str, np.ndarray]]:
    """The decode megakernel's weights for ``rank`` (MXFP4 experts as stored).

    Yields ``("decode", name, array)``: the four packed expert families
    (largest first, one array per file, named ``family@index/count``, layer
    ranges in order -- the caller joins them),
    then every dense family (``k_projection`` split into ``k_gate`` and the
    rest), with at most ``KernelConfig.load_inflight_gb`` of host buffers in flight.
    With ``attention_dp`` > 1 the head-sharded attention families hold the
    rank's held TP32 shards (see :func:`attention_dp_families`).
    ``synthetic_indexer`` ``(mode, seed)`` appends K3.1's synthetic indexer
    families (this rank's index head; :func:`kimi_k3.dsa.with_synthetic_indexer`)
    and packs the MLA norm rows into one family (:func:`kimi_k3.dsa.pack_mla_norms`);
    without it, ``indexer`` does the same with the pre-shard's own indexer
    families (:func:`kimi_k3.dsa.with_presharded_indexer`). With attention DP
    each held shard carries its own index head (``m_qb`` columns 768:896 of
    each shard's block) and ``m_knorm`` every held shard's ``weights_proj``
    row in shard order (:data:`kimi_k3.dsa.INDEX_ROW_LANE`).
    """
    indexer = indexer or synthetic_indexer is not None
    with_head = _index_head(presharded, layers, synthetic_indexer) if indexer else None
    rank_dir = RankDir(presharded, rank, layers)
    jobs: list[tuple] = list(_expert_jobs(rank_dir, presharded, rank, layers))
    jobs.append(("dense", _dense_bytes(rank_dir), rank_dir.read_dense_all))
    for key, value in _budgeted(jobs):
        if key == "dense":
            families = split_kda_projection(value)
            if with_head is not None:
                families = with_head(families, rank)
            if attention_dp > 1:
                families.update(attention_dp_families(families, presharded, rank, layers, attention_dp,
                                                      with_head))
            if with_head is not None:
                families = dsa.pack_mla_norms(families)
            for name, family in families.items():
                yield "decode", name, family
        else:
            yield "decode", key, value


def _index_head(presharded, layers: int, synthetic_indexer: tuple[str, int] | None):
    """``(families, head) -> families`` with TP32 rank ``head``'s index head
    appended (:func:`kimi_k3.dsa.with_synthetic_indexer`, or that rank's
    pre-shard indexer families); ``families`` needs ``m_ka``, ``m_knorm``
    and ``m_qb``."""
    def with_head(families: dict, head: int) -> dict:
        if synthetic_indexer is not None:
            return dsa.with_synthetic_indexer(families, *synthetic_indexer, head=head)
        return dsa.with_presharded_indexer(
            {**families, **RankDir(presharded, head, layers).read_indexer()})
    return with_head


def attention_dp_families(families: dict, presharded, rank: int, layers: int, dp: int,
                          with_head=None) -> dict:
    """Attention DP's head-sharded families for ``rank``: its TP32 shards
    ``rank % (32 / dp) + k * (32 / dp)`` in order ``k``, concatenated or
    stacked per ``decode_megakernel.ATTENTION_DP_WEIGHTS``, the other shards
    read from their ranks' pre-shards. ``with_head`` (Kimi-K3.1,
    :func:`_index_head`; ``families`` already carry the rank's own head)
    gives each other shard its own index head, and ``m_knorm`` carries the
    shards' ``weights_proj`` rows in order ``k`` after its norms (no extra
    family: the decode op is at its argument limit)."""
    from vllm_torchtpu.megakernel.kimi_k3.kernels.decode_megakernel import (
        ATTENTION_DP_WEIGHTS,
    )

    group = 32 // dp
    wanted = set(ATTENTION_DP_WEIGHTS) | ({"m_ka", "m_knorm"} if with_head is not None else set())
    shards = []
    for shard in range(dp):
        source = rank % group + shard * group
        if source == rank:
            shards.append(families)
            continue
        peer = RankDir(presharded, source, layers)
        names = [name for name in wanted if name in peer.families]
        peer_families = split_kda_projection({name: peer.read_dense(name) for name in names})
        if with_head is not None:
            peer_families = with_head(peer_families, source)
        shards.append(peer_families)
    held = {}
    for name, (kind, axis) in ATTENTION_DP_WEIGHTS.items():
        parts = [shard[name] for shard in shards]
        if axis is None:  # "stack"
            held[name] = np.stack(parts, axis=1)
        else:
            held[name] = np.concatenate(parts, axis=1 + axis)
    if with_head is not None:
        held["m_knorm"] = np.ascontiguousarray(np.concatenate(
            [families["m_knorm"][..., :dsa.INDEX_ROW_LANE],
             *(shard["m_knorm"][..., dsa.INDEX_ROW_LANE:] for shard in shards)], axis=-1))
    return held


def _sequence_parallel_output(own: np.ndarray, peer_dir: RankDir, name: str, rank: int) -> np.ndarray:
    """Prefill TP32 output projection from the chip pair's decode shards."""
    pair, part = divmod(rank, 2)
    rows = slice(part * 384, (part + 1) * 384)
    peer = peer_dir.read_dense(name)
    halves = (own, peer) if rank % 2 == 0 else (peer, own)
    return np.ascontiguousarray(np.concatenate([h[:, rows] for h in halves], axis=-1))


def kda_output_family(presharded, layers: int, ranks: tuple[int, ...], columns: int) -> np.ndarray:
    """``k_o`` at ``KernelConfig.kda_output_group``: the o_proj contraction
    rows of the TP32 ranks ``ranks`` (384 each, in order) in column chunks,
    ``[kda layers, 7168 // columns, 384 * len(ranks), columns]``, from the
    decode shards' paired-rank halves (rank ``t``'s rows are rows ``t % 2``
    of the 768 in both files of the pair ``t // 2``). Each file's family is
    read whole: network storage serves one large read many times faster
    than a read per layer."""
    count, pair_rows, half = RankDir(presharded, 0, layers).spec("k_o")["shape"]
    out = np.empty((count, 2 * half // columns, 384 * len(ranks), columns), _dtype("bfloat16"))
    wanted: dict[int, list[tuple[int, int]]] = {}
    for index, rank in enumerate(ranks):
        wanted.setdefault(rank // 2, []).append((index, rank % 2))

    def fill(job):
        pair, side = job
        family = RankDir(presharded, 2 * pair + side, layers).read_dense("k_o")
        chunks = slice(side * half // columns, (side + 1) * half // columns)
        for index, part in wanted[pair]:
            rows = family[:, part * 384:(part + 1) * 384]
            out[:, chunks, index * 384:(index + 1) * 384] = rows.reshape(count, 384, -1, columns).transpose(0, 2, 1, 3)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fill, [(pair, side) for pair in wanted for side in range(2)]))
    return out


def _rows_output(presharded, layers: int, rank: int, span: tuple[int, int] | None = None) -> np.ndarray:
    """The MLA output projection at ``KernelConfig.mla_output_group`` 1 or 2: ``[L, 12288, 7168 / G]``, every
    head's features (in rank order, ``m_o``'s K order) over the whole output (G = 1) or over the output column half
    of this rank's chip core (G = 2: the half its decode shard holds). Chip pair p's decode shards hold its six heads'
    features over one output half each."""
    def shard(source):
        rank_dir = RankDir(presharded, source, layers)
        return rank_dir.read_dense("m_o") if span is None else rank_dir.read_dense_layers("m_o", *span)

    if _config().mla_output_group == 1:
        pairs = [np.concatenate([shard(2 * p), shard(2 * p + 1)], axis=-1) for p in range(16)]
    else:
        pairs = [shard(2 * p + rank % 2) for p in range(16)]
    return np.ascontiguousarray(np.concatenate(pairs, axis=1))


def _every_head(presharded, layers: int, name: str, span: tuple[int, int] | None = None) -> np.ndarray:
    """Every TP32 rank's head columns of the MLA family ``name`` (``m_qb`` or
    ``m_kb``) side by side, in rank order (the heads' order of ``m_o``): a
    rank that attends its own rows at every head (``mla_sparse_prefill``
    ``rows``). ``span``: only those layer slots."""
    parts = []
    for rank in range(32):
        rank_dir = RankDir(presharded, rank, layers)
        parts.append(rank_dir.read_dense(name) if span is None else rank_dir.read_dense_layers(name, *span))
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def iter_prefill_rank(presharded, projection_cache, rank: int, *,
                      layers: int = 93, span: tuple[int, int] | None = None,
                      skip: frozenset = frozenset(),
                      kda_output_ranks: tuple[int, ...] | None = None,
                      ) -> Iterator[tuple[str, str, np.ndarray]]:
    """The prefill stack's weights for ``rank``.

    Yields ``(group, name, array)`` with ``group`` in io/common/kda/mla/moe
    (per-rank arrays, without the rank axis); expert families first, per
    file, as EP16/TP2 parts regrouped from the EP8 group's shards. With
    ``span`` = (first, last), only those layers' slots of every family and no
    vocabulary or layer-0 FFN shards (a layer probe). Families in ``skip`` (a
    subset of :data:`PREFILL_SHARED`) are not read: the caller holds them.
    At ``prefill_expert_parallel`` 8 the experts must be skipped (the
    decoder's EP8 tensors). ``kda_output_ranks``: ``k_o`` is those TP ranks'
    rows (:func:`kda_output_family`, ``KernelConfig.kda_output_group``).
    """
    if not skip <= set(PREFILL_SHARED):
        raise ValueError(f"prefill families {sorted(skip - set(PREFILL_SHARED))} cannot be shared")
    shared_experts = bool(skip & set(EXPERT_FAMILIES))
    if shared_experts and not set(EXPERT_FAMILIES) <= skip:
        raise ValueError("the four expert families are shared together")
    if shared_experts != (_config().prefill_expert_parallel == 8):
        raise ValueError("the prefill shares the decoder's experts exactly at prefill_expert_parallel 8")
    if _config().mla_sparse_prefill == "rows" and skip & {"m_qb", "m_kb"}:
        raise ValueError("at mla_sparse_prefill rows the prefill holds every head of m_qb and m_kb")
    if span is not None:
        if skip or kda_output_ranks is not None:
            raise ValueError("a layer probe shares no families and holds its own k_o")
        yield from _iter_prefill_rank_span(presharded, projection_cache, rank, *span, layers=layers)
        return
    rank_dir = RankDir(presharded, rank, layers)
    peer_dir = RankDir(presharded, rank ^ 1, layers)
    cache = Path(projection_cache)
    layout = json.loads((cache / "layout.json").read_text())
    if layout.get("layers") != layers:
        raise ValueError(f"unexpected projection cache {cache}")

    def projection(name):
        spec = layout["families"][name]
        return read_array(cache / spec["file"], 0, spec["shape"], spec["dtype"])

    parity = rank % 2

    def cached(name):
        spec = layout["families"][name]
        return (int(np.prod(spec["shape"])) * _dtype(spec["dtype"]).itemsize,
                lambda: projection(name))

    # EP16/TP2: 56 experts, half the intermediate (TP2 within the chip):
    # the prefill layout's contiguous files, else regrouped from the EP8
    # group's quarters (same host).
    names = sorted(EXPERT_FAMILIES, key=lambda n: -_family_bytes(rank_dir.spec(n)))
    prefill_dir = prefill_expert_dir(presharded, rank, layers)
    if shared_experts:
        jobs: list[tuple] = []
    elif prefill_dir is not None and _config().moe_b3:
        # B3: the down projection by output columns, from the chip's two cores' files.
        pair_dirs = [prefill_expert_dir(presharded, r, layers) for r in (rank & ~1, rank | 1)]
        jobs = [job for name in names
                for job in (b3_parts(name, pair_dirs, parity) if name in ("expert_down", "expert_ds")
                            else prefill_dir.expert_parts(name))]
    elif prefill_dir is not None:
        jobs = [job for name in names for job in prefill_dir.expert_parts(name)]
    elif _config().moe_b3:
        raise ValueError("moe_b3 builds its down layout from the pre-shard's prefill expert files")
    else:
        quarters, part, parts = prefill_quarters(rank)
        quarter_dirs = [RankDir(presharded, q, layers) for q in quarters]
        jobs = [job for name in names for job in rank_dir.regrouped_expert_parts(name, quarter_dirs, part, parts)]
    jobs.append(("dense", _dense_bytes(rank_dir), rank_dir.read_dense_all))
    for name, source in (("latent_down", "latent_down"), ("latent_up", "latent_up"),
                         ("shared_gu", f"shared_gu_{parity}"), ("shared_down", f"shared_down_{parity}")):
        nbytes, fn = cached(source)
        if _config().moe_latent_tp2 and name in LATENT_TP2:
            fn = functools.partial(latent_half, fn, name, parity)
        jobs.append((name, nbytes, fn))
    for key, value in _budgeted(jobs):
        if key != "dense":
            yield "moe", key, value
            continue
        families = split_kda_projection(value)
        del value
        for name in PREFILL_IO:
            if name not in skip:
                yield "io", name, families[name]
        for name in PREFILL_COMMON:
            if name not in skip:
                yield "common", name, families[name]
        for name in PREFILL_KDA:
            if name in skip:
                continue
            family = families[name]
            if name == "k_o" and kda_output_ranks is not None:
                family = kda_output_family(presharded, layers, kda_output_ranks, _config().kda_output_columns)
            elif name == "k_o":
                family = _sequence_parallel_output(family, peer_dir, "k_o", rank)
            yield "kda", name, family
        for name in PREFILL_MLA:
            if name in skip:
                continue
            family = families[name]
            if name == "m_o" and _config().mla_output_group:
                family = _rows_output(presharded, layers, rank)
            elif name == "m_o":
                family = _sequence_parallel_output(family, peer_dir, "m_o", rank)
            elif name in ("m_qb", "m_kb") and _config().mla_sparse_prefill == "rows":
                family = _every_head(presharded, layers, name)
            yield "mla", name, family
        for name in PREFILL_MOE_DENSE:
            if name not in skip:
                yield "moe", name, families[name]
        del families


# A pipeline stage of the prefill: one host's 8 cores run a contiguous run
# of whole 4-layer groups. Stage rank j holds the 12 heads of TP32 ranks
# 4j..4j+3 (as four 3-head groups, each one TP32 rank's shard and layout) and,
# EP4 x TP2, its chip's two EP8 groups' 224 experts over the TP4 quarters of
# its core parity.
STAGE_RANKS = 8
STAGE_HEAD_GROUPS = 32 // STAGE_RANKS


def stage_slots(first: int, last: int) -> dict[str, tuple[int, int]]:
    """The family slots of layers [first, last): ``kda``, ``mla``, ``moe``
    and ``layer`` (per-layer families) as [lo, hi) ranges. MLA layers are
    3, 7, ..., 91 and 92; layer 0 has the dense FFN, layers 1..92 the MoE."""
    mla = [i for i in range(first, last) if i % 4 == 3 or i == 92]
    kda = [i for i in range(first, last) if i not in mla]

    def span(slots):
        return (slots[0], slots[-1] + 1) if slots else (0, 0)

    return {
        "layer": (first, last),
        "kda": span([i - (i + 1) // 4 for i in kda]),
        "mla": span([i // 4 if i < 92 else 23 for i in mla]),
        "moe": span([i - 1 for i in range(max(first, 1), last)]),
    }


def iter_prefill_stage_rank(presharded, projection_cache, core: int, first: int, last: int,
                            *, layers: int = 93) -> Iterator[tuple[str, str, np.ndarray]]:
    """The prefill stage weights of layers [first, last) for stage rank
    ``core`` (0..7), like :func:`iter_prefill_rank`: head-sharded attention
    families stacked as ``[L, 4, ...]`` head groups (KDA output projections
    ``[L, 1536, 7168]``, the groups' rows in order; the MLA output gate and
    projection of all 96 heads, ``[L, 7168, 12288]`` and ``[L, 12288, 7168]``
    in TP32 rank order), every head group's update-rate weight ``k_rates``
    (:func:`kda_rate_weight`, ``[L, hidden, 128]``), EP4 x TP2 experts
    ``[L, 224, ...]`` (per expert file, as ``family@index/count`` parts),
    the vocabulary shards of the first (embedding) and the last (LM head)
    stage. Reads run on threads with at most ``KernelConfig.load_inflight_gb``
    in flight."""
    slots = stage_slots(first, last)
    every = [RankDir(presharded, rank, layers) for rank in range(STAGE_HEAD_GROUPS * STAGE_RANKS)]
    heads = every[STAGE_HEAD_GROUPS * core:STAGE_HEAD_GROUPS * (core + 1)]
    own = heads[0]
    cache = Path(projection_cache)
    layout = json.loads((cache / "layout.json").read_text())
    if layout.get("layers") != layers:
        raise ValueError(f"unexpected projection cache {cache}")
    chip, parity = divmod(core, 2)
    quarter_dirs = [[RankDir(presharded, 4 * group + q, layers) for q in (2 * parity, 2 * parity + 1)]
                    for group in (2 * chip, 2 * chip + 1)]
    jobs: list[tuple] = []

    def layer_bytes(spec, count, copies=1):
        return int(np.prod(spec["shape"][1:])) * _dtype(spec["dtype"]).itemsize * count * copies

    def cached(name, lo, hi):
        spec = layout["families"][name]
        shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        return read_array(cache / spec["file"], lo * per_layer, (hi - lo, *shape[1:]), dtype)

    moe_lo, moe_hi = slots["moe"]
    v2, v2_pre = _config().prefill_moe_v2, _config().prefill_moe_v2_preexpand_scales      # experts in the v2 layout (prefill_moe/v2/layout.py)
    if moe_hi > moe_lo:
        for name in sorted(EXPERT_FAMILIES, key=lambda n: -_family_bytes(own.spec(n))):
            spec = own.spec(name)
            # Four-layer pieces within each expert file: bounded host buffers.
            ranges = [(c, min(c + 4, min(moe_hi, b))) for a, b in spec["layer_ranges"]
                      for c in range(max(moe_lo, a), min(moe_hi, b), 4)]
            for index, (a, b) in enumerate(ranges):
                def experts(name=name, a=a, b=b):
                    arr = np.concatenate(
                        [own.expert_layers(name, a, b, dirs) for dirs in quarter_dirs], axis=1)
                    return v2_expert_layout(name, arr, v2_pre) if v2 else arr
                jobs.append((("moe", f"{name}@{index}/{len(ranges)}"),
                             layer_bytes(spec, b - a, 4) * (v2_bytes_factor(name, v2_pre) if v2 else 1), experts))
        for name, source in (("latent_down", "latent_down"), ("latent_up", "latent_up"),
                             ("shared_gu", f"shared_gu_{parity}"),
                             ("shared_down", f"shared_down_{parity}")):
            jobs.append((("moe", name), layer_bytes(layout["families"][source], moe_hi - moe_lo),
                         functools.partial(cached, source, moe_lo, moe_hi)))
        for name in PREFILL_MOE_DENSE:
            jobs.append((("moe", name), layer_bytes(own.spec(name), moe_hi - moe_lo),
                         functools.partial(own.read_dense_layers, name, moe_lo, moe_hi)))

    def head_groups(name, lo, hi, axis, dirs=heads):
        parts = []
        for rank_dir in dirs:
            part = rank_dir.read_dense_layers(name, lo, hi)
            if name == "k_projection" and part.shape[-1] == 1792:
                part = np.concatenate((part[..., :1152], part[..., 1280:]), axis=-1)
            if name == "k_o":
                rank = rank_dir.index["rank"]
                peer = every[rank ^ 1].read_dense_layers(name, lo, hi)
                halves = (part, peer) if rank % 2 == 0 else (peer, part)
                rows = slice((rank % 2) * 384, (rank % 2 + 1) * 384)
                part = np.concatenate([h[:, rows] for h in halves], axis=-1)
            parts.append(part)
        if axis is None:
            return np.ascontiguousarray(np.stack(parts, axis=1))
        return np.ascontiguousarray(np.concatenate(parts, axis=axis))

    def every_output(lo, hi):
        # A chip pair's two decode shards side by side are its six heads' rows.
        pairs = [np.concatenate([d.read_dense_layers("m_o", lo, hi) for d in every[r:r + 2]], axis=-1)
                 for r in range(0, len(every), 2)]
        return np.ascontiguousarray(np.concatenate(pairs, axis=1))

    kda_lo, kda_hi = slots["kda"]
    if kda_hi > kda_lo:
        jobs.append((("kda", "k_gate"), layer_bytes(own.spec(kda_gate_source(own)), kda_hi - kda_lo),
                     functools.partial(read_kda_gate, own, kda_lo, kda_hi)))
        for name in PREFILL_KDA:
            if name != "k_gate":
                jobs.append((("kda", name), layer_bytes(own.spec(name), kda_hi - kda_lo, 8),
                             functools.partial(head_groups, name, kda_lo, kda_hi,
                                               1 if name == "k_o" else None)))

        def every_rate_weight():
            return kda_rate_weight(np.stack([read_kda_rate_columns(d, kda_lo, kda_hi) for d in every], axis=1))
        jobs.append((("kda", "k_rates"), layer_bytes(own.spec("k_projection"), 2), every_rate_weight))
    mla_lo, mla_hi = slots["mla"]
    if mla_hi > mla_lo:
        for name in PREFILL_MLA:
            copies = 4
            if name in ("m_qa", "m_ka", "m_qnorm", "m_knorm"):
                fn, copies = functools.partial(own.read_dense_layers, name, mla_lo, mla_hi), 1
            elif name == "m_gate":
                # Every head: the stage MLA gates and projects its own rows.
                fn, copies = functools.partial(head_groups, name, mla_lo, mla_hi, -1, every), len(every)
            elif name == "m_o":
                fn, copies = functools.partial(every_output, mla_lo, mla_hi), len(every)
            elif name in ("m_qb", "m_kb") and _config().mla_sparse_prefill == "rows":
                # Every head: the stage attends its own rows at all heads.
                fn, copies = functools.partial(head_groups, name, mla_lo, mla_hi, -1, every), len(every)
            else:
                fn = functools.partial(head_groups, name, mla_lo, mla_hi, -1)
            jobs.append((("mla", name), layer_bytes(own.spec(name), mla_hi - mla_lo, copies), fn))
    for name in ("attn_res", "attn_norm", "mlp_res", "ffn_norm"):
        jobs.append((("common", name), layer_bytes(own.spec(name), last - first),
                     functools.partial(own.read_dense_layers, name, first, last)))
    if first == 0:
        def dense_gu():
            # Each shard's gate and up halves, regrouped as all gates then all ups.
            shards = [np.split(d.read_dense("dense_gu"), 2, axis=-1) for d in heads]
            return np.concatenate([gate for gate, _ in shards] + [up for _, up in shards], axis=-1)
        jobs.append((("common", "dense_gu"), 4 * _family_bytes(own.spec("dense_gu")), dense_gu))
        for name, group in (("dense_down", "common"), ("embedding", "io")):
            jobs.append(((group, name), 4 * _family_bytes(own.spec(name)), functools.partial(
                lambda n: np.concatenate([d.read_dense(n) for d in heads], axis=0), name)))
    if last == layers:
        jobs.append((("io", "lm_head"), 4 * _family_bytes(own.spec("lm_head")),
                     lambda: np.concatenate([d.read_dense("lm_head") for d in heads], axis=-1)))
        for name in ("output_res", "final_norm"):
            jobs.append((("io", name), _family_bytes(own.spec(name)),
                         functools.partial(own.read_dense, name)))
    for (group, name), value in _budgeted(jobs):
        yield group, name, value


def _iter_prefill_rank_span(presharded, projection_cache, rank: int, first: int, last: int,
                            *, layers: int) -> Iterator[tuple[str, str, np.ndarray]]:
    """:func:`iter_prefill_rank`'s families for layers [first, last) only."""
    slots = stage_slots(first, last)
    rank_dir = RankDir(presharded, rank, layers)
    peer_dir = RankDir(presharded, rank ^ 1, layers)
    cache = Path(projection_cache)
    layout = json.loads((cache / "layout.json").read_text())
    parity = rank % 2
    moe_lo, moe_hi = slots["moe"]

    def cached(name, lo, hi):
        spec = layout["families"][name]
        shape, dtype = tuple(spec["shape"]), _dtype(spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        return read_array(cache / spec["file"], lo * per_layer, (hi - lo, *shape[1:]), dtype)

    if moe_hi > moe_lo:
        group = 4 * (rank // 4)
        quarter_dirs = [RankDir(presharded, group + q, layers)
                        for q in (2 * parity, 2 * parity + 1)]
        part = (rank // 2) % 2
        b3 = ("expert_down", "expert_ds") if _config().moe_b3 else ()
        for name in EXPERT_FAMILIES:
            # B3: the whole K (all four quarters), then the core's output columns.
            dirs = [RankDir(presharded, group + q, layers) for q in range(4)] if name in b3 else quarter_dirs
            experts = rank_dir.expert_layers(name, moe_lo, moe_hi, dirs)
            half = experts.shape[1] // 2
            experts = experts[:, part * half:(part + 1) * half]
            yield "moe", name, b3_layout(name, [experts], parity) if name in b3 else np.ascontiguousarray(experts)
        for name, source in (("latent_down", "latent_down"), ("latent_up", "latent_up"),
                             ("shared_gu", f"shared_gu_{parity}"),
                             ("shared_down", f"shared_down_{parity}")):
            read = functools.partial(cached, source, moe_lo, moe_hi)
            if _config().moe_latent_tp2 and name in LATENT_TP2:
                yield "moe", name, latent_half(read, name, parity)
            else:
                yield "moe", name, read()
        for name in PREFILL_MOE_DENSE:
            yield "moe", name, rank_dir.read_dense_layers(name, moe_lo, moe_hi)

    def sp_output(name, lo, hi):
        own = rank_dir.read_dense_layers(name, lo, hi)
        peer = peer_dir.read_dense_layers(name, lo, hi)
        halves = (own, peer) if rank % 2 == 0 else (peer, own)
        rows = slice(parity * 384, (parity + 1) * 384)
        return np.ascontiguousarray(np.concatenate([h[:, rows] for h in halves], axis=-1))

    kda_lo, kda_hi = slots["kda"]
    if kda_hi > kda_lo:
        projection = split_kda_projection(
            {"k_projection": rank_dir.read_dense_layers("k_projection", kda_lo, kda_hi)})["k_projection"]
        yield "kda", "k_gate", read_kda_gate(rank_dir, kda_lo, kda_hi)
        for name in PREFILL_KDA:
            if name == "k_gate":
                continue
            if name == "k_projection":
                yield "kda", name, projection
            elif name == "k_o":
                yield "kda", name, sp_output(name, kda_lo, kda_hi)
            else:
                yield "kda", name, rank_dir.read_dense_layers(name, kda_lo, kda_hi)
    mla_lo, mla_hi = slots["mla"]
    if mla_hi > mla_lo:
        for name in PREFILL_MLA:
            if name == "m_o" and _config().mla_output_group:
                yield "mla", name, _rows_output(presharded, layers, rank, (mla_lo, mla_hi))
            elif name == "m_o":
                yield "mla", name, sp_output(name, mla_lo, mla_hi)
            elif name in ("m_qb", "m_kb") and _config().mla_sparse_prefill == "rows":
                yield "mla", name, _every_head(presharded, layers, name, (mla_lo, mla_hi))
            else:
                yield "mla", name, rank_dir.read_dense_layers(name, mla_lo, mla_hi)
    for name in ("attn_res", "attn_norm", "mlp_res", "ffn_norm"):
        yield "common", name, rank_dir.read_dense_layers(name, first, last)
