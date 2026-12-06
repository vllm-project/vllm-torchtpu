# SPDX-License-Identifier: Apache-2.0
"""Host models of a GLM-5.2 verify step's two paths, for the alternation
tests (test_mk_alternate.py).

Both write one DCP group's pools in the engine's forms and read them back to
produce each row's output:

- stock: the engine's own writers' pure-XLA goldens
  (kernels/mla/kv_cache_utils.update_sparse_mla_kv_cache_dcp_jax for the
  latent and rotary key, kv_cache_append.coalesced_kv_append_dcp's reference
  for the index records, compacted as served), then a read of every position
  the request holds, the step's own included, from the pools;
- the cut step (design 23.1): a read of the cached positions from the pools
  and of the step's own positions from its staged records, then its writes:
  latent and rotary words staged by owned token and scattered at the
  adapter's `nlrow` (serving-roofline sc_mlagather.scattered_ref's rule), the
  index records staged by step row through stock's writer.

The read is a small sparse attention on layer 0: index scores pick the top
positions, a softmax over unit latent and rotary keys weighs their unit
latents, and the row's own unit latent is added (a token's output depends
most on itself, so a row that reads a wrong own record shows it).

Mutants of the cut step (`HostKV.mutant`): "stale" leaves every request's row
0 unwritten (latent, rotary key and index record), "slot" writes each latent
and rotary row one slot late, "rope_lane" writes each rotary key at the
neighbouring slot, "index_stale" leaves row 0's index record unwritten;
`HostKV.read_mutant` "unmasked" has the cut step read its own positions from
the pools before it writes them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import torch

from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import kv_cache_append as KA
from vllm_torchtpu.kernels.mla import kv_cache_utils as MKV
from vllm_torchtpu.runner import mk_alternate as MA
from vllm_torchtpu.runner import mk_tables as MT

PAGE, DCP, IL = 256, 4, 4
NOPE_B, ROPE_B, IDX_B = 512, 64, 132
KSEL = 16
TEMP = 3.0
SAL = "seq_along_lane"


def finite_e4m3(b: np.ndarray) -> np.ndarray:
    b = b.copy()
    b[(b & 0x7F) == 0x7F] &= 0xFE
    return b


def token_records(keys: list[tuple[int, int, int]]) -> dict[str, np.ndarray]:
    """uint8 records of tokens (request key, position, token id): nope [n,
    512], rope [n, 64], index [n, 132] (128 e4m3 key bytes, a UE8M0 scale in
    2^[-7, 7], three zero bytes)."""
    n = len(keys)
    nope = np.zeros((n, NOPE_B), np.uint8)
    rope = np.zeros((n, ROPE_B), np.uint8)
    idx = np.zeros((n, IDX_B), np.uint8)
    for i, k in enumerate(keys):
        rng = np.random.default_rng([abs(int(x)) for x in k])
        nope[i] = finite_e4m3(rng.integers(0, 256, NOPE_B, dtype=np.uint8))
        rope[i] = finite_e4m3(rng.integers(0, 256, ROPE_B, dtype=np.uint8))
        idx[i, :128] = finite_e4m3(rng.integers(0, 256, 128, dtype=np.uint8))
        idx[i, 128] = rng.integers(120, 135, dtype=np.uint8)
    return {"nope": nope, "rope": rope, "index": idx}


def perturb(rec: dict[str, np.ndarray], seed: int, share: float = 0.125) -> dict:
    """Records as another arithmetic would round the same values: the low
    mantissa bit of about `share` of the value bytes flipped (never into a
    NaN code)."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind, r in rec.items():
        r = r.copy()
        body = r if kind != "index" else r[:, :128]
        flip = rng.random(body.shape) < share
        flip &= (body & 0x7F) < 0x7E
        body ^= flip.astype(np.uint8)
        out[kind] = r
    return out


def latent_words(b: np.ndarray) -> np.ndarray:
    """A token's 512 nope bytes as its SparseCore page row: word w = b[w] |
    b[128 + w] << 8 | b[256 + w] << 16 | b[384 + w] << 24."""
    b = b.astype(np.uint32)
    return b[:, 0:128] | b[:, 128:256] << 8 | b[:, 256:384] << 16 | b[:, 384:512] << 24


def rope_words(b: np.ndarray) -> np.ndarray:
    """A token's 64 rotary bytes as its 16 packed words: word w = b[w] |
    b[16 + w] << 8 | b[32 + w] << 16 | b[48 + w] << 24."""
    b = b.astype(np.uint32)
    return b[:, 0:16] | b[:, 16:32] << 8 | b[:, 32:48] << 16 | b[:, 48:64] << 24


def _np32(t: torch.Tensor) -> np.ndarray:
    return MA.storage(t).numpy().view(np.uint32)


def _put32(t: torch.Tensor, a) -> None:
    MA.storage(t).copy_(torch.from_numpy(np.asarray(a).view(np.int32)))


class HostKV:
    """One DCP group's pools (DCP 4, interleave 4, 256-token pages), layer 0
    a selecting layer (nope, rope, index), layer 1 not (nope, rope)."""

    def __init__(
        self, reqs: int = 8, width: int = 4, num_pages: int = 40, seed: int = 0
    ):
        self.R, self.W, self.P = reqs, width, num_pages
        self.S = reqs + 2
        rng = np.random.default_rng(seed)
        self.mutant: str | None = None
        self.read_mutant: str | None = None
        self.pools: list[dict[int, dict[str, torch.Tensor]]] = []
        self.members: list[MA.Member] = []
        for m in range(DCP):
            per = {}
            for layer in (0, 1):
                d = {
                    "nope": self._init((num_pages, PAGE, 128), rng),
                    "rope": self._init((num_pages, PAGE // 8, 128), rng),
                }
                if layer == 0:
                    d["index"] = torch.from_numpy(
                        finite_e4m3(
                            rng.integers(
                                0, 256, (num_pages, 33, 4, PAGE), dtype=np.uint8
                            )
                        )
                    )
                per[layer] = d
            self.pools.append(per)
            g = MT.TableGeometry.for_cap(
                ctx_cap=width * PAGE * DCP,
                num_pages=num_pages,
                page=PAGE,
                dcp=DCP,
                interleave=IL,
                member=m,
            )
            self.members.append(
                MA.Member(g, [MA.LayerPools(layer, per[layer]) for layer in (0, 1)])
            )
        # Virtual page ordinals: request q's page i resolves to physical page
        # 1 + q W + i on every member (virtual % num_pages), page 0 unused.
        bt = np.zeros((self.S, width), np.int32)
        for q in range(reqs):
            for i in range(width):
                bt[q, i] = 1 + q * width + i + num_pages * ((q + i) % 3)
        assert 1 + reqs * width <= num_pages
        self.bt = bt
        self.Wv = torch.from_numpy(
            np.random.default_rng(seed + 7)
            .standard_normal((NOPE_B, 101))
            .astype(np.float32)
        )
        self.nope_spec = MKV.SparseMLAKVCacheSpec.create(
            MKV.KVCacheType.NOPE, MKV.KVCacheLayout.SPARSECORE, num_pages, PAGE, 512, 4
        )
        self.rope_spec = MKV.SparseMLAKVCacheSpec.create(
            MKV.KVCacheType.ROPE,
            MKV.KVCacheLayout.SPARSECORE,
            num_pages,
            PAGE,
            64,
            4,
            packed_rope=True,
        )

    @staticmethod
    def _init(shape, rng) -> torch.Tensor:
        b = finite_e4m3(
            rng.integers(0, 256, shape[:-1] + (shape[-1] * 4,), dtype=np.uint8)
        )
        return torch.from_numpy(b.view(np.int32).copy()).view(torch.uint32)

    # ------------------------------------------------------------ metadata

    def metadata(self, ctx: np.ndarray, qlen: np.ndarray):
        """(seq_lens [S], query_start_loc [S + 1], block_tables [S W]) of a
        step whose request q holds ctx[q] cached tokens and qlen[q] rows."""
        seq = np.zeros(self.S, np.int32)
        ql = np.zeros(self.S, np.int32)
        seq[: self.R] = np.asarray(ctx) + np.asarray(qlen)
        ql[: self.R] = qlen
        qsl = np.concatenate([[0], np.cumsum(ql)]).astype(np.int32)
        return (
            torch.from_numpy(seq),
            torch.from_numpy(qsl),
            torch.from_numpy(self.bt.reshape(-1).copy()),
        )

    def records(self, ctx, qlen, tokens) -> dict[str, np.ndarray]:
        """The step rows' records, request-major (tokens[q][j] at position
        ctx[q] + j)."""
        keys = [
            (q, int(ctx[q]) + j, int(tokens[q][j]))
            for q in range(self.R)
            for j in range(int(qlen[q]))
        ]
        return token_records(keys)

    # ------------------------------------------------------------ writers

    def stock_write(self, rec, seq, qsl, bt) -> None:
        """The engine's writers' goldens, every member and layer."""
        s, q, b = (
            jnp.asarray(seq.numpy()),
            jnp.asarray(qsl.numpy()),
            jnp.asarray(bt.numpy()),
        )
        nope_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rec["nope"]), jnp.float8_e4m3fn
        )
        rope_v = jax.lax.bitcast_convert_type(
            jnp.asarray(rec["rope"]), jnp.float8_e4m3fn
        )
        for m in range(DCP):
            for layer, d in self.pools[m].items():
                n, r = MKV.update_sparse_mla_kv_cache_dcp_jax(
                    jnp.asarray(_np32(d["nope"])),
                    jnp.asarray(_np32(d["rope"])),
                    nope_v,
                    rope_v,
                    s,
                    b,
                    q,
                    jnp.int32(m),
                    nope_spec=self.nope_spec,
                    rope_spec=self.rope_spec,
                    dcp_size=DCP,
                    interleave_size=IL,
                )
                _put32(d["nope"], n)
                _put32(d["rope"], r)
                if "index" in d:
                    out = KA.coalesced_kv_append_dcp(
                        jnp.asarray(d["index"].numpy()),
                        jnp.asarray(rec["index"]),
                        s,
                        b,
                        q,
                        jnp.int32(m),
                        dcp_size=DCP,
                        interleave_size=IL,
                        kv_layout=SAL,
                        interpret=True,
                        compact=True,
                    )
                    d["index"].copy_(torch.from_numpy(np.asarray(out)))

    def cut_write(self, rec, seq, qsl, bt, rows: int) -> None:
        """The cut step's writes from the adapter's tables, every member."""
        for m, mem in enumerate(self.members):
            tb = MT.fill_tables(seq, qsl, bt, rows, mem.geometry)
            n = int(tb["nln"][0])
            tok = tb["nltok"][:n].numpy().astype(np.int64)
            row = tb["nlrow"][:n].numpy().astype(np.int64)
            keep = np.ones(n, bool)
            if self.mutant == "stale":
                keep = tok % 4 != 0
            tok, row = tok[keep], row[keep]
            stl = latent_words(rec["nope"][tok])
            str_ = rope_words(rec["rope"][tok])
            nrow = row + 1 if self.mutant == "slot" else row
            rrow = row ^ 1 if self.mutant == "rope_lane" else nrow
            dst = MA.index_writer_rows(tb, rows)
            if self.mutant in ("stale", "index_stale"):
                dst = np.where(np.arange(rows) % 4 == 0, -1, dst)
            assert not MA.sal_run_violations(dst, PAGE)
            for layer, d in self.pools[m].items():
                nope = _np32(d["nope"]).reshape(-1, 128).copy()
                rope = _np32(d["rope"]).reshape(-1, 16).copy()
                nope[nrow] = stl
                rope[rrow] = str_
                _put32(d["nope"], nope.reshape(d["nope"].shape))
                _put32(d["rope"], rope.reshape(d["rope"].shape))
                if "index" in d:
                    src = np.zeros((rows, IDX_B), np.uint8)
                    src[: rec["index"].shape[0]] = rec["index"]
                    out = KA.scatter_rows_reference(
                        jnp.asarray(d["index"].numpy()),
                        jnp.asarray(src),
                        jnp.asarray(dst.astype(np.int32)),
                        SAL,
                    )
                    d["index"].copy_(torch.from_numpy(np.asarray(out)))

    # ------------------------------------------------------------ reader

    def _layer0_values(self):
        out = []
        for m in range(DCP):
            d = self.pools[m][0]
            vals = {}
            for kind in ("nope", "rope", "index"):
                arr = MA.storage(d[kind]).numpy()
                tb = MA.token_bytes(arr, PAGE).reshape(self.P * PAGE, -1)
                vals[kind] = MA.values(kind, tb)
            out.append(vals)
        return out

    def read(self, path: str, rec, seq, qsl, rows: int, step_id: int) -> torch.Tensor:
        """Each live row's output from layer 0's pools (`path` "stock": every
        position from the pools; "mk": the step's own positions from `rec`)."""
        pools = self._layer0_values()
        rng = np.random.default_rng(1000 + step_id)
        qv = rng.standard_normal((rows, NOPE_B + ROPE_B)).astype(np.float32)
        qi = rng.standard_normal((rows, 128)).astype(np.float32)
        own = None
        if path == "mk":
            own = {
                k: MA.values(k, v if k == "index" else _raw_words(k, v))
                for k, v in rec.items()
            }
        out = np.zeros((rows, NOPE_B), np.float32)
        seqn, qn = seq.numpy(), qsl.numpy()
        cyc, vsize = DCP * IL, PAGE * DCP
        for q in range(self.R):
            ql = int(qn[q + 1] - qn[q])
            if not ql:
                continue
            ctx = int(seqn[q]) - ql
            p = np.arange(ctx + ql)
            owner = (p % cyc) // IL
            off = p % vsize
            slot = (off // cyc) * IL + off % IL
            page = self.bt[q, p // vsize] % self.P
            flat = page * PAGE + slot
            v = {
                k: np.stack([pools[int(o)][k][f] for o, f in zip(owner, flat)])
                for k in ("nope", "rope", "index")
            }
            if own is not None and self.read_mutant != "unmasked":
                r0 = int(qn[q])
                for k in v:
                    v[k][ctx:] = own[k][r0 : r0 + ql]
            key = _unit(np.concatenate([v["nope"], v["rope"]], axis=1))
            val = _unit(v["nope"])
            for j in range(ql):
                t = q * 4 + j
                n = ctx + j + 1
                sc = v["index"][:n] @ qi[t]
                top = np.argsort(-sc, kind="stable")[:KSEL]
                # Unit keys and values at a moderate temperature: every
                # selected position carries weight, as the cached context
                # does in the model.
                a = TEMP * (key[top] @ _unit(qv[t]))
                w = np.exp(a - a.max())
                w /= w.sum()
                out[t] = w @ val[top] + val[ctx + j]
        return torch.from_numpy(out)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.Wv

    # ------------------------------------------------------------ paths

    def run(self, rec_stock, rec_mk, seq, qsl, bt, rows: int, step_id: int) -> MA.Run:
        def stock():
            self.stock_write(rec_stock, seq, qsl, bt)
            return self.read("stock", rec_stock, seq, qsl, rows, step_id)

        def mk():
            out = self.read("mk", rec_mk, seq, qsl, rows, step_id)
            self.cut_write(rec_mk, seq, qsl, bt, rows)
            return out

        return {"stock": stock, "mk": mk}

    def prefill(self, ctx: np.ndarray, seed: int = 11) -> None:
        """Every request's positions [0, ctx[q]) written by the stock path."""
        rng = np.random.default_rng(seed)
        toks = [rng.integers(0, 50000, int(c)) for c in ctx]
        seq, qsl, bt = self.metadata(np.zeros(self.R, np.int64), np.asarray(ctx))
        rec = self.records(np.zeros(self.R, np.int64), np.asarray(ctx), toks)
        self.stock_write(rec, seq, qsl, bt)


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-30)


def _raw_words(kind: str, rec: np.ndarray) -> np.ndarray:
    """A record's bytes in its pool's word byte order (the inverse of
    `mk_alternate.unpack_words`)."""
    w = latent_words(rec) if kind == "nope" else rope_words(rec)
    return np.ascontiguousarray(w).view(np.uint8).reshape(rec.shape[0], -1)
