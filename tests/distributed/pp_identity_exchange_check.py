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
"""Byte check of the PP identity exchange on 8 devices against a TP8 producer."""

import argparse
import json
import sys

import numpy as np
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity as ppi
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_exchange as pex
from vllm_torchtpu.distributed.kv_transfer.raiden import pp_identity_staging as pst

STAGES, STAGE_DCP, INTERLEAVE = 4, 2, 4
GEOMETRIES = {
    # j-83aa632f: SC nope [256, 128] u32, packed rope [32, 128] u32, SAL [33, 4, 256] u8
    "real": dict(page=256, nope=(256, 128), rope=(32, 128), idx=(33, 4, 256)),
    "small": dict(page=16, nope=(16, 4), rope=(2, 16), idx=(3, 4, 16)),
}
DTYPES = {"nope": torch.int32, "rope": torch.int32, "idx": torch.uint8}
TAGS = {"nope": "mla.nope", "rope": "mla.rope", "idx": "dsa.idx"}


def model_kinds(num_layers):
    """GLM-5.2's indexer rule (freq 4, offset 3) over layers incl. the MTP drafter."""
    return pst.decode_layer_kinds(num_layers, lambda i: max(i - 2, 0) % 4 == 0)


def stage_ranges(split):
    out, lo = [], 0
    for n in split:
        out.append((lo, lo + n))
        lo += n
    return out


def token_elems(geo, kind):
    shape = geo[kind]
    if kind == "idx":
        return shape[0] * shape[1]
    return shape[0] * shape[1] // geo["page"]


def token_data(geo, kinds, n, seed):
    gen = np.random.default_rng(seed)
    data = {}
    for name, kind in kinds.items():
        for part in ("nope", "rope") if kind == pst.MLA else ("idx",):
            hi = 255 if part == "idx" else 2**31 - 1
            data[name, part] = torch.from_numpy(
                gen.integers(1, hi, (n, token_elems(geo, part)))
            ).to(DTYPES[part])
    return data


def rank_tokens(n, dcp, rank):
    """Global token ids a DCP rank holds, in local order."""
    t = torch.arange(n)
    return t[(t // INTERLEAVE) % dcp == rank]


def rank_pages(geo, values, n, dcp, rank, part):
    """A rank's request pages in request order (zeros past the request)."""
    page = geo["page"]
    pages = ppi.request_pages(n, page, dcp)
    tokens = torch.zeros((pages * page, values.shape[1]), dtype=values.dtype)
    own = rank_tokens(n, dcp, rank)
    tokens[: own.numel()] = values[own]
    return ppi.tokens_to_pages(tokens, TAGS[part], page, geo[part])


def stage_pool(geo, data, names, n, rank, extra, seed):
    """One stage DCP rank's pools with the request on shuffled blocks."""
    pages = ppi.request_pages(n, geo["page"], STAGE_DCP)
    blocks = torch.randperm(
        pages + extra, generator=torch.Generator().manual_seed(seed)
    )
    blocks = blocks[:pages].tolist()
    caches = {}
    for name in names:
        parts = []
        for part in ("nope", "rope") if name.endswith(pst.ATTN_SUFFIX) else ("idx",):
            pool = torch.full((pages + extra, *geo[part]), 0x5A, dtype=DTYPES[part])
            pool[blocks] = rank_pages(geo, data[name, part], n, STAGE_DCP, rank, part)
            parts.append(pool)
        caches[name] = tuple(parts) if len(parts) == 2 else parts[0]
    return caches, blocks


def run(geo_name, n, split, chunk_pages, mode, positions=None):
    geo = GEOMETRIES[geo_name]
    page = geo["page"]
    kinds = model_kinds(sum(split))
    plan = pex.build_plan(
        kinds,
        stage_ranges(split),
        stage_dcp=STAGE_DCP,
        page_tokens=page,
        interleave=INTERLEAVE,
        chunk_pages=chunk_pages,
    )
    data = token_data(geo, kinds, n, seed=n)
    shapes = {k: (tuple(geo[k]), DTYPES[k]) for k in ("nope", "rope", "idx")}
    pools, blocks = {}, {}
    for s in range(STAGES):
        names = list(plan.mla[s]) + list(plan.idx[s])
        for d in range(STAGE_DCP):
            pools[s, d], blocks[s, d] = stage_pool(
                geo, data, names, n, d, extra=3, seed=10 * s + d
            )
    dst_pages = ppi.request_pages(n, page, plan.dst_dcp)
    staging, leases = {}, {}
    for u in range(plan.dst_dcp):
        staging[u] = pst.allocate_staging(kinds, shapes, dst_pages + 2, "cpu")
        lease = pst.StagingLeases(dst_pages + 2)
        lease.acquire("warm", 1)
        leases[u] = lease.acquire("req", dst_pages)
    idx_template = torch.zeros((1, *geo["idx"]), dtype=torch.uint8)
    fn = None
    if mode == "jax":
        import jax
        from jax.sharding import Mesh, PartitionSpec

        devices = np.asarray(jax.devices()[: STAGES * STAGE_DCP])
        mesh = Mesh(devices.reshape(STAGES, STAGE_DCP), ("pp", "dcp"))
        positions = tuple(range(STAGES)) if positions is None else tuple(positions)
        by_pos = [positions.index(p) for p in range(STAGES)]
        fn = pex.make_exchange_fn(
            plan, mesh, PartitionSpec("pp", "dcp"), lead=2, positions=positions
        )
    for chunk in range(pex.num_chunks(plan, n)):
        stacks, index = {}, {}
        for (s, d), caches in pools.items():
            src, _ = pex.chunk_source_blocks(plan, blocks[s, d], chunk)
            stacks[s, d] = pex.source_stacks(plan, s, caches, src, idx_template)
            index[s, d] = pex.chunk_token_index(plan, n, d, chunk)
        received = {}
        if mode == "jax":

            def glob(i, stacks=stacks):
                return np.stack(
                    [
                        np.stack([stacks[s, d][i].numpy() for d in range(STAGE_DCP)])
                        for s in by_pos
                    ]
                )

            ids = np.stack(
                [np.stack([index[s, d] for d in range(STAGE_DCP)]) for s in by_pos]
            )
            outs = fn(glob(0), glob(1), glob(2), ids)
            outs = [np.asarray(o) for o in outs]
            for k in range(STAGES):
                for d in range(STAGE_DCP):
                    row = positions[k]
                    received[k, d] = tuple(torch.from_numpy(o[row, d]) for o in outs)
        else:
            sent = {
                key: pex.host_repack(plan, stacks[key], index[key]) for key in stacks
            }
            for k in range(STAGES):
                for d in range(STAGE_DCP):
                    received[k, d] = tuple(
                        torch.stack([sent[j, d][i][k] for j in range(STAGES)])
                        for i in range(3)
                    )
        lo = chunk * plan.chunk_pages
        for (k, d), got in received.items():
            u = ppi.emulated_unit(k, d, STAGE_DCP)
            dst = leases[u][lo : lo + plan.chunk_pages]
            pex.scatter_to_staging(plan, staging[u], got, dst)
    bad = []
    for u in range(plan.dst_dcp):
        for name, kind in kinds.items():
            parts = ("nope", "rope") if kind == pst.MLA else ("idx",)
            have = staging[u][name] if kind == pst.MLA else (staging[u][name],)
            for part, tensor in zip(parts, have, strict=True):
                want = rank_pages(geo, data[name, part], n, plan.dst_dcp, u, part)
                got = tensor[list(leases[u])]
                if not torch.equal(got.view(torch.uint8), want.view(torch.uint8)):
                    bad.append((u, name, part))
    return {
        "geometry": geo_name,
        "num_tokens": n,
        "split": split,
        "mode": mode,
        "chunk_pages": chunk_pages,
        "units": plan.dst_dcp,
        "caches": len(kinds),
        "mismatches": bad[:10],
        "ok": not bad,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", default="small", choices=sorted(GEOMETRIES))
    parser.add_argument("--mode", default="jax", choices=("jax", "host"))
    parser.add_argument("--tokens", default="1,1000")
    parser.add_argument("--split", default="3,3,3,4")
    parser.add_argument("--chunk-pages", type=int, default=2)
    parser.add_argument("--positions", default="0,1,2,3")
    args = parser.parse_args(argv)
    split = tuple(int(x) for x in args.split.split(","))
    positions = tuple(int(x) for x in args.positions.split(","))
    results = [
        run(args.geometry, int(n), split, args.chunk_pages, args.mode, positions)
        for n in args.tokens.split(",")
    ]
    for r in results:
        print(json.dumps(r))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
