# SPDX-License-Identifier: Apache-2.0
"""Paired main-KV landing for the staged Qwen PD decode (QWEN4_EXP_PACK_MAIN_KV=1).

A paired decode pool (``pool_layout.pooled_cache_specs``) keeps two consecutive target
QSA layers in one main-KV row: member ``s`` of an owner holds K and V in head slots
``2s`` and ``2s + 1`` (FP8, one KV head per device). The TP1 producer never pairs: each
of its rows holds both KV heads (``K0 V0 K1 V1``) of one layer, and each layer is its
own producer owner with its own staging pages. A paired landing therefore writes, per
destination row of an owner, the rank's head pair of member 0's staging row into slots
0-1 and member 1's into slots 2-3 -- the same FP8 bytes the unpaired landing writes to
slots 0-1 of each layer's own row (slots 2-3 there are zero padding no kernel reads).

Every traced function of the flag-off landing (``make_repack``, ``make_repack_l2``,
``dma_row_gather``) stays in ``pd_staging`` untouched; this module builds the paired
variants, including the L2 descriptor program's PAIR kinds. Functions take the
``pd_staging`` module as ``st`` so the module also works when loaded by path (tests,
CPU proofs), as ``pd_staging`` itself does.
"""

import numpy as np

# L2 descriptor kinds of a paired main-KV run (head 0 / head 1 of the rank). A PAIR
# descriptor carries member 1's staging row in field 3 above the kind:
# ``kind | (src1 << L2_SRC1_SHIFT)``; the table keeps ``[dcap, 4]`` int32.
L2_PAIR0, L2_PAIR1 = 5, 6
L2_SRC1_SHIFT = 4
L2_SRC1_LIMIT = 1 << 27  # staging rows (128 GiB of 1 KiB rows); (LIMIT - 1) << 4 < 2^31


def main_pairs(layout) -> dict[str, tuple[str, ...]]:
    """Each paired main-KV owner's members in head-slot order (``layout.main_owners``).

    Empty when unpaired. The owner is member 0 and names the scheduler group; member
    ``s`` keeps K and V in head slots ``2s`` and ``2s + 1`` of the owner's rows.
    Owners missing here (an odd last target layer, the MTP draft) hold one layer in
    whole rows.
    """
    slots: dict[str, dict[int, str]] = {}
    for prefix, owner, slot in getattr(layout, "main_owners", ()) or ():
        slots.setdefault(owner, {})[int(slot)] = prefix
    out = {}
    for owner, members in slots.items():
        if (
            sorted(members) != list(range(len(members)))
            or len(members) > 2
            or members[0] != owner
        ):
            raise ValueError(f"paired main KV owner {owner} has members {members}")
        if any(m.startswith("mtp.") for m in members.values()):
            raise ValueError(
                f"paired main KV owner {owner} pairs an MTP draft layer: {members}"
            )
        out[owner] = tuple(members[s] for s in range(len(members)))
    return out


def main_sources(srcs, columns: int) -> np.ndarray:
    """One main-KV owner's staging rows as a segment of the repack's ``main_src``.

    ``srcs``: one array per member, in head-slot order, listing the same tokens in the
    same order. ``columns`` 1: ``[n]`` (the unpaired layout). ``columns`` 2:
    ``[n, 2]``, member ``s`` in column ``s``; an owner without a partner (the MTP
    draft) takes staging row 0, the never-reserved null page, so its slots 2-3 are
    zero.
    """
    if len(srcs) > columns:
        raise ValueError(f"{len(srcs)} main-KV members for {columns} source columns")
    if columns == 1:
        return np.asarray(srcs[0], dtype=np.int64)
    first = np.asarray(srcs[0], dtype=np.int64)
    cols = [np.asarray(x, dtype=np.int64) for x in srcs]
    if any(len(c) != len(first) for c in cols):
        raise ValueError("paired main-KV members must list the same tokens")
    cols += [np.zeros(len(first), dtype=np.int64)] * (columns - len(cols))
    return np.stack(cols, axis=1)


def cat_main(parts, columns: int, tile: int) -> np.ndarray:
    """Main-KV source segments, tile-aligned by repeating the last row, as one array.

    Returns ``[0, columns]`` when empty so every paired program keeps its 2-D shape.
    """
    parts = [np.asarray(p, dtype=np.int64) for p in parts if len(p)]
    if not parts:
        return np.zeros((0, columns) if columns > 1 else 0, dtype=np.int64)
    out = []
    for p in parts:
        pad = -len(p) % tile
        out.append(np.concatenate((p, np.repeat(p[-1:], pad, axis=0))) if pad else p)
    return np.concatenate(out)


# ------------------------------------------------------------------------------
# generic / v2 programs: make_repack with [n, 2] main sources


def make_repack_paired(st, *, kv_head: int, write=None, gather=None, **kwargs):
    """``pd_staging.make_repack``'s ``fn`` for a paired pool (``main_src`` ``[n, 2]``).

    Member ``s``'s head pair (staging row ``main_src[:, s]``, slots ``2h, 2h+1`` of the
    producer row) goes to head slots ``2s, 2s+1`` of the written row. Compressed keys,
    rings, PLE and GDN rows are ``make_repack``'s own; the write sequence is
    ``make_repack.fn``'s.
    """
    import functools

    import jax
    import jax.numpy as jnp

    if gather is None:
        if jax.default_backend() == "tpu":
            gather = functools.partial(st.dma_row_gather, out_dtype=jnp.uint8)
            gather.__name__ = "dma_row_gather_u8"
        else:

            def gather(rows, flat):
                return rows[flat]

    if write is None:
        from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pooled_qsa import (
            _write_main_cache_universal,
        )

        write = functools.partial(
            _write_main_cache_universal, tile=st.REPACK_TILE, overlap_edges=True
        )
    base = st.make_repack(kv_head=kv_head, write=write, gather=gather, **kwargs)
    dst_block = int(kwargs["dst_block"])
    src_gdn, dst_gdn = kwargs.get("src_gdn"), kwargs.get("dst_gdn")
    has_gdn = src_gdn is not None and dst_gdn is not None
    d_rows = dst_gdn.ssm_tokens + dst_gdn.conv_tokens if has_gdn else 0
    R, L = st.ROW_SUBLANES, st.ROW_LANES

    def rows(staging, main_src, copy_src, gdn_src):
        if main_src.ndim != 2 or main_src.shape[1] != 2:
            raise ValueError(
                f"paired main KV needs [n, 2] main sources, got {main_src.shape}"
            )
        stage = staging.reshape(-1, R, L)
        n = main_src.shape[0]
        got = gather(stage, main_src.T.reshape(-1))  # member 0's rows, then member 1's
        got = (
            got
            if got.dtype == jnp.uint8
            else jax.lax.bitcast_convert_type(got, jnp.uint8)
        )
        pairs = got[:, 2 * kv_head : 2 * kv_head + 2]
        main = jnp.concatenate([pairs[:n], pairs[n:]], axis=1)
        # make_repack's own copies / GDN rows (unpaired main output is unused)
        _, copies, gdn = base.rows(staging, main_src[:, 0], copy_src, gdn_src)
        return main, copies, gdn

    def fn(pool, staging, main_src, main_dst, copy_src, copy_dst, gdn_src, gdn_dst):
        main, copies, gdn = rows(staging, main_src, copy_src, gdn_src)
        values = [main, copies]
        flat = [main_dst, copy_dst]
        if has_gdn:
            values.append(gdn)
            flat.append((gdn_dst[:, None] * dst_block + jnp.arange(d_rows)).reshape(-1))
        values = jnp.concatenate(values)
        flat = jnp.concatenate(flat).astype(jnp.int32)
        valid = jnp.ones(flat.shape, jnp.bool_)
        # The writer takes whole tiles; the tail is masked out.
        tail = -len(flat) % st.REPACK_TILE
        values = jnp.pad(values, ((0, tail), (0, 0), (0, 0)))
        flat = jnp.pad(flat, (0, tail))
        valid = jnp.pad(valid, (0, tail))
        kernel_rows = pool.shape[1]
        values = jax.lax.bitcast_convert_type(values, pool.dtype).reshape(
            -1, *pool.shape[2:]
        )
        return write(pool, values, flat // kernel_rows, flat, valid)

    fn.rows = rows
    return fn


def paired_jax_op(fn, name: str):
    """Aliased jax op of a paired repack ``fn``, marking with ``main_src[0, 0]``."""
    import jax
    import torch
    from torch_tpu._internal import pallas

    # torch_tpu's jax_op requires every argument and return annotated.
    def repack_fn(
        pool: jax.Array,
        staging: jax.Array,
        main_src: jax.Array,
        main_dst: jax.Array,
        copy_src: jax.Array,
        copy_dst: jax.Array,
        gdn_src: jax.Array,
        gdn_dst: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        out = fn(
            pool, staging, main_src, main_dst, copy_src, copy_dst, gdn_src, gdn_dst
        )
        return out, main_src[0, 0]

    op = pallas.jax_op(name, repack_fn, donate_argnums=(0,))
    op.register_fake(
        lambda pool, staging, main_src, *rest: (
            torch.empty_like(pool),
            torch.empty((), dtype=main_src.dtype, device=main_src.device),
        )
    )
    return op


def paired_chunk_run(fn, name: str = "pallas::qwen4_pd_staged_repack_p"):
    """Compiled run for the paired ``fn`` (set as ``consumer._op``)."""
    import torch

    op = paired_jax_op(fn, name)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def run(pool, staging, main_src, main_dst, copy_src, copy_dst, gdn_src, gdn_dst):
        new_pool, marker = op(
            pool, staging, main_src, main_dst, copy_src, copy_dst, gdn_src, gdn_dst
        )
        pool.copy_(new_pool)
        return marker

    return run


# ------------------------------------------------------------------------------
# L2: paired main runs, pieces and descriptor packing (host)


def l2_paired_main_runs(
    st,
    *,
    g,
    rank,
    src_pages,
    dst_tables,
    num_tokens: int,
    skip: int,
    pairs: dict,
    dst_owner: dict,
    dst_block: int,
):
    """Paired owners' L2 runs ``[k, 5]`` and the main rows written.

    Columns: ``(member 0 staging row, dst pool row, rows, PAIRh, member 1 staging
    row)``. Mirrors ``pd_staging.l2_routed_runs``' non-draft main branch: this rank's
    DCP blocks ``ks``, one destination run of ``dst_block`` tokens per block at
    compact row ``(ks // dcp) * B - skip_rows``, cut at staging pages in compact space.
    Both members are routed alike (``pd_route.main_src_rows``), so one compact row maps
    to each member's own staging page; ``src1 - src0`` is constant along every cut run.
    Paired owners are never MTP draft owners, so no draft gap applies here.
    """
    S, B, N = int(g.stage_rows), int(dst_block), int(num_tokens)
    kind = L2_PAIR0 if rank.kv_head == 0 else L2_PAIR1
    dcp = int(g.dcp)
    if rank.main_dcp != dcp:
        raise ValueError("L2: the rank's main-KV DCP differs from the route's")
    c_skip = st.pd_route.skip_rows("main", skip, g)

    def flat(pages, c):
        pg = np.asarray(pages, dtype=np.int64)
        return pg[c // S] * S + c % S

    out, n_main = [], 0
    for owner, members in pairs.items():
        if len(members) != 2 or owner not in dst_owner or members[0] != owner:
            raise ValueError(f"L2 paired main KV: owner {owner} members {members}")
        if any(m.startswith("mtp.") for m in members):
            raise ValueError(
                f"L2 paired main KV pairs an MTP draft layer: {members}"
            )
        dst = np.asarray(dst_tables[dst_owner[owner]], dtype=np.int64)
        ks = np.arange(skip // B + rank.tp_rank % dcp, -(-N // B), dcp, dtype=np.int64)
        if not len(ks):
            continue
        ln = np.minimum(B, N - ks * B)
        c0 = (ks // dcp) * B - c_skip
        d0 = dst[ks // dcp] * B
        # Split as HEAD runs (the source advances), then mark them PAIR.
        runs = st._l2_split(
            np.stack([c0, d0, ln, np.full(len(ks), st.L2_HEAD0)], 1), S, space="src"
        )
        out.append(
            np.stack(
                [
                    flat(src_pages[members[0]], runs[:, 0]),
                    runs[:, 1],
                    runs[:, 2],
                    np.full(len(runs), kind),
                    flat(src_pages[members[1]], runs[:, 0]),
                ],
                1,
            )
        )
        n_main += int(ln.sum())
    runs5 = np.concatenate(out) if out else np.zeros((0, 5), dtype=np.int64)
    return runs5, n_main


def l2_pieces_paired(st, runs5, kernel_rows: int) -> np.ndarray:
    """``pd_staging.l2_pieces`` for PAIR runs ``[k, 5]``.

    No piece crosses a pool kernel page or exceeds the HEAD cap; member 1's row
    advances with member 0's (the per-run delta is carried, unchanged by cutting).
    """
    r = np.asarray(runs5, dtype=np.int64).reshape(-1, 5)
    if not len(r):
        return np.zeros((0, 5), dtype=np.int64)
    if not np.isin(r[:, 3], (L2_PAIR0, L2_PAIR1)).all():
        raise ValueError("l2_pieces_paired takes PAIR runs only")
    # columns: src0, dst, n, HEAD0 (advances src0), delta = src1 - src0, kind
    r = np.stack(
        [
            r[:, 0],
            r[:, 1],
            r[:, 2],
            np.full(len(r), st.L2_HEAD0),
            r[:, 4] - r[:, 0],
            r[:, 3],
        ],
        1,
    )
    r = st._l2_split(r, int(kernel_rows), space="dst")
    cap = st.l2_caps(kernel_rows)[st.L2_HEAD0]
    reps = -(-r[:, 2] // cap)
    idx = np.repeat(np.arange(len(r)), reps)
    off = (np.arange(len(idx)) - np.repeat(np.cumsum(reps) - reps, reps)) * cap
    p = r[idx].copy()
    p[:, 0] += off
    p[:, 1] += off
    p[:, 2] = np.minimum(cap, r[idx, 2] - off)
    return np.stack([p[:, 0], p[:, 1], p[:, 2], p[:, 5], p[:, 0] + p[:, 4]], 1)


def l2_pack(desc5) -> np.ndarray:
    """Descriptors ``[m, 5]`` (src, dst, rows, kind, src1) -> ``[m, 4]``.

    PAIR kinds carry ``src1`` above the kind in field 3; every other row is returned
    unchanged (its src1 column is ignored).
    """
    d = np.asarray(desc5, dtype=np.int64).reshape(-1, 5)
    if (d[:, 3] < 0).any() or (d[:, 3] >= (1 << L2_SRC1_SHIFT)).any():
        raise ValueError("L2 descriptor kind out of range")
    pair = np.isin(d[:, 3], (L2_PAIR0, L2_PAIR1))
    if (d[pair, 4] < 0).any() or (d[pair, 4] >= L2_SRC1_LIMIT).any():
        raise ValueError(
            f"L2 PAIR member-1 staging row outside [0, {L2_SRC1_LIMIT})"
        )
    out = d[:, :4].copy()
    out[pair, 3] = d[pair, 3] | (d[pair, 4] << L2_SRC1_SHIFT)
    return out


def l2_unpack(desc4) -> np.ndarray:
    """``l2_pack``'s inverse: ``[m, 4]`` -> ``[m, 5]`` (src1 0 on non-PAIR rows)."""
    d = np.asarray(desc4, dtype=np.int64).reshape(-1, 4)
    kind = d[:, 3] & ((1 << L2_SRC1_SHIFT) - 1)
    src1 = np.where(np.isin(kind, (L2_PAIR0, L2_PAIR1)), d[:, 3] >> L2_SRC1_SHIFT, 0)
    return np.stack([d[:, 0], d[:, 1], d[:, 2], kind, src1], 1)


def l2_with_pairs(st, base_desc, pair_pieces) -> np.ndarray:
    """One load's descriptors ``[m, 4]``: unpaired rows plus packed PAIR pieces."""
    base_desc = np.asarray(base_desc, dtype=np.int64).reshape(-1, 4)
    if not len(pair_pieces):
        return base_desc
    packed = l2_pack(np.asarray(pair_pieces, dtype=np.int64).reshape(-1, 5))
    return np.concatenate([base_desc, packed])


# ------------------------------------------------------------------------------
# L2: the paired descriptor program (device)


def _pair_select(x0, x1, head: int, impl: str):
    """Combine member 0 (``x0``) and member 1 (``x1``) into one paired row.

    Each input has shape ``(rows,) + row_shape`` of the pool dtype with the producer's
    4 sublanes ``K0 V0 K1 V1``. Output puts member 0's head pair in slots 0-1 and
    member 1's in slots 2-3. ``"u32"`` packs sublane bytes via 32-bit words:
    ``sel(w0) | (sel(w1) << 16)`` with ``sel`` = ``w & 0xFFFF`` (head 0) or
    ``w >> 16`` (head 1). ``"slice"`` takes the same bytes by sublane slices.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    dtype = x0.dtype
    if impl == "u32":
        w0 = pltpu.bitcast(x0, jnp.uint32)
        w1 = pltpu.bitcast(x1, jnp.uint32)
        if head == 0:
            w0, w1 = w0 & jnp.uint32(0xFFFF), w1 & jnp.uint32(0xFFFF)
        else:
            w0 = jax.lax.shift_right_logical(w0, jnp.uint32(16))
            w1 = jax.lax.shift_right_logical(w1, jnp.uint32(16))
        return pltpu.bitcast(w0 | jax.lax.shift_left(w1, jnp.uint32(16)), dtype)
    if impl == "slice":
        u0 = x0 if dtype == jnp.uint8 else pltpu.bitcast(x0, jnp.uint8)
        u1 = x1 if dtype == jnp.uint8 else pltpu.bitcast(x1, jnp.uint8)
        y = jnp.concatenate(
            [
                u0[..., 2 * head : 2 * head + 2, :],
                u1[..., 2 * head : 2 * head + 2, :],
            ],
            axis=-2,
        )
        return y if dtype == jnp.uint8 else pltpu.bitcast(y, dtype)
    raise ValueError(f"unknown L2 paired select {impl!r}")


_L2P_MARK: dict = {}


def make_repack_l2_paired(
    st, *, dcap=None, block=None, interpret: bool = False, head_impl: str = "u32"
):
    """``pd_staging.make_repack_l2`` for a paired decode pool.

    The same descriptor program (tables ``[dcap, 4]``, COPY / ZERO / FILL / HEAD0 /
    HEAD1 unchanged) plus PAIR0 / PAIR1 runs, whose field 3 is ``kind | (src1 << 4)``
    (``l2_pack``): member 0's staging rows from ``src`` into the HEAD slot buffer,
    member 1's from ``src1`` into a second VMEM buffer, both awaited, then each 32-row
    chunk becomes ``_pair_select(member 0, member 1)`` and is stored as a HEAD run is.
    A non-PAIR row's field 3 is its kind (``src1`` 0), so it decodes as before.

    A copy of ``make_repack_l2`` (pd_staging) with those deltas; ``make_repack_l2``
    itself stays untouched so the flag-off program is the base program.
    """
    dcap = st.L2_DCAP if dcap is None else int(dcap)
    block = st.L2_BLOCK if block is None else int(block)
    if dcap % block or dcap < 2:
        raise ValueError("L2 tables must be a whole number of SMEM blocks")
    L2_COPY, L2_HEAD0, L2_HEAD1, L2_FILL, L2_ZERO = (
        st.L2_COPY,
        st.L2_HEAD0,
        st.L2_HEAD1,
        st.L2_FILL,
        st.L2_ZERO,
    )
    kind_mask = (1 << L2_SRC1_SHIFT) - 1

    def fn(pool, staging, desc):
        import functools

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        row_shape = tuple(int(x) for x in pool.shape[2:])
        kr = int(pool.shape[1])
        if kr & (kr - 1):
            raise ValueError(
                f"L2 needs power-of-two pool kernel pages, got {kr} rows"
            )
        shift = kr.bit_length() - 1
        big = min(st.L2_MAX_RUN, kr)
        sizes = tuple(1 << b for b in range(big.bit_length() - 1, -1, -1))  # big .. 1
        ns = len(sizes)
        frows, zrows = min(st.L2_FILL_ROWS, big), min(st.L2_ZERO_ROWS, big)
        dt = pool.dtype
        if not _L2P_MARK.get("trace"):
            _L2P_MARK["trace"] = True
            st.logger.info(
                "Qwen PD staged repack L2: paired descriptor program traced "
                "(dcap %d, kernel rows %d, head %s, backend %s)",
                dcap,
                kr,
                head_impl,
                jax.default_backend(),
            )
        stage = staging.reshape((-1,) + row_shape)
        flat_desc = desc.reshape(-1).astype(jnp.int32)
        blk4 = 4 * block
        c_copy, c_vmem, c_hout, c_hseq, c_fill = 0, ns, 2 * ns, 4 * ns, 4 * ns + 1
        nctr = 4 * ns + 2
        chunk = min(32, big)

        def zeros(n):
            z = jnp.zeros((n,) + row_shape, jnp.uint8)
            return z if dt == jnp.uint8 else pltpu.bitcast(z, dt)

        def kernel(
            desc_hbm,
            stage_hbm,
            _pool_in,
            pool_out,
            done_ref,
            blk,
            ctr,
            csem,
            vsem,
            hin,
            hout,
            bsem,
            fsem,
            hbuf,
            fbuf,
            zbuf,
            pbuf,
            pin,
        ):
            for k in range(nctr):
                ctr[k] = 0
            zbuf[...] = zeros(zrows)
            first = pltpu.make_async_copy(desc_hbm.at[pl.ds(0, blk4)], blk, bsem)
            first.start()
            first.wait()
            n = blk[0]

            def drain(count_at, make):
                def body(_, c):
                    make().wait()
                    return c

                jax.lax.fori_loop(0, ctr[count_at], body, 0)
                ctr[count_at] = 0

            def copy_dma(s, size):
                return pltpu.make_async_copy(
                    stage_hbm.at[pl.ds(0, size)],
                    pool_out.at[0, pl.ds(0, size)],
                    csem.at[s],
                )

            def vmem_dma(s, size):
                return pltpu.make_async_copy(
                    fbuf.at[pl.ds(0, size)],
                    pool_out.at[0, pl.ds(0, size)],
                    vsem.at[s],
                )

            def hout_dma(sl, s, size):
                return pltpu.make_async_copy(
                    hbuf.at[sl, pl.ds(0, size)],
                    pool_out.at[0, pl.ds(0, size)],
                    hout.at[sl, s],
                )

            def issue(i, carry):
                src, dst, ln, raw = (
                    blk[4 * i],
                    blk[4 * i + 1],
                    blk[4 * i + 2],
                    blk[4 * i + 3],
                )
                kind = raw & kind_mask
                src1 = jax.lax.shift_right_logical(raw, L2_SRC1_SHIFT)
                page = jax.lax.shift_right_logical(dst, shift)
                off = dst & (kr - 1)
                paired = (kind == L2_PAIR0) | (kind == L2_PAIR1)

                def runs(limit, start):
                    for s, size in enumerate(sizes):
                        if size > limit:
                            continue

                        @pl.when((ln & size) != 0)
                        def _(s=s, size=size):
                            start(s, size, ln & ~(2 * size - 1))

                @pl.when(kind == L2_COPY)
                def _copy():
                    def start(s, size, done):
                        pltpu.make_async_copy(
                            stage_hbm.at[pl.ds(src + done, size)],
                            pool_out.at[page, pl.ds(off + done, size)],
                            csem.at[s],
                        ).start()
                        ctr[c_copy + s] = ctr[c_copy + s] + 1

                    runs(big, start)

                def from_vmem(buf):
                    def start(s, size, done):
                        pltpu.make_async_copy(
                            buf.at[pl.ds(0, size)],
                            pool_out.at[page, pl.ds(off + done, size)],
                            vsem.at[s],
                        ).start()
                        ctr[c_vmem + s] = ctr[c_vmem + s] + 1

                    return start

                @pl.when(kind == L2_ZERO)
                def _zero():
                    runs(zrows, from_vmem(zbuf))

                @pl.when(kind == L2_FILL)
                def _fill():
                    @pl.when(ctr[c_fill] == 0)
                    def _build():
                        for r in range(frows):
                            pltpu.make_async_copy(
                                stage_hbm.at[pl.ds(src, 1)],
                                fbuf.at[pl.ds(r, 1)],
                                fsem,
                            ).start()
                        for r in range(frows):
                            pltpu.make_async_copy(
                                stage_hbm.at[pl.ds(src, 1)],
                                fbuf.at[pl.ds(r, 1)],
                                fsem,
                            ).wait()
                        ctr[c_fill] = 1

                    runs(frows, from_vmem(fbuf))

                @pl.when((kind == L2_HEAD0) | (kind == L2_HEAD1) | paired)
                def _head():
                    slot = ctr[c_hseq] & 1
                    for sl in (0, 1):

                        @pl.when(slot == sl)
                        def _(sl=sl):
                            for s, size in enumerate(sizes):
                                drain(
                                    c_hout + sl * ns + s,
                                    functools.partial(hout_dma, sl, s, size),
                                )

                            def load(s, size, done):
                                pltpu.make_async_copy(
                                    stage_hbm.at[pl.ds(src + done, size)],
                                    hbuf.at[sl, pl.ds(done, size)],
                                    hin.at[s],
                                ).start()

                            def loaded(s, size, done):
                                pltpu.make_async_copy(
                                    stage_hbm.at[pl.ds(0, size)],
                                    hbuf.at[sl, pl.ds(0, size)],
                                    hin.at[s],
                                ).wait()

                            def load1(s, size, done):
                                pltpu.make_async_copy(
                                    stage_hbm.at[pl.ds(src1 + done, size)],
                                    pbuf.at[sl, pl.ds(done, size)],
                                    pin.at[s],
                                ).start()

                            def loaded1(s, size, done):
                                pltpu.make_async_copy(
                                    stage_hbm.at[pl.ds(0, size)],
                                    pbuf.at[sl, pl.ds(0, size)],
                                    pin.at[s],
                                ).wait()

                            runs(big, load)

                            @pl.when(paired)
                            def _load1():
                                runs(big, load1)

                            runs(big, loaded)

                            @pl.when(paired)
                            def _loaded1():
                                runs(big, loaded1)

                            nch = (ln + chunk - 1) // chunk
                            for h, kh in ((0, L2_HEAD0), (1, L2_HEAD1)):

                                @pl.when(kind == kh)
                                def _(h=h):
                                    def body(j, c):
                                        r = pl.multiple_of(j * chunk, chunk)
                                        hbuf[sl, pl.ds(r, chunk)] = st._l2_head_select(
                                            hbuf[sl, pl.ds(r, chunk)], h, head_impl
                                        )
                                        return c

                                    jax.lax.fori_loop(0, nch, body, 0)

                            for h, kh in ((0, L2_PAIR0), (1, L2_PAIR1)):

                                @pl.when(kind == kh)
                                def _(h=h):
                                    def body(j, c):
                                        r = pl.multiple_of(j * chunk, chunk)
                                        hbuf[sl, pl.ds(r, chunk)] = _pair_select(
                                            hbuf[sl, pl.ds(r, chunk)],
                                            pbuf[sl, pl.ds(r, chunk)],
                                            h,
                                            head_impl,
                                        )
                                        return c

                                    jax.lax.fori_loop(0, nch, body, 0)

                            def store(s, size, done):
                                pltpu.make_async_copy(
                                    hbuf.at[sl, pl.ds(done, size)],
                                    pool_out.at[page, pl.ds(off + done, size)],
                                    hout.at[sl, s],
                                ).start()
                                ctr[c_hout + sl * ns + s] = (
                                    ctr[c_hout + sl * ns + s] + 1
                                )

                            runs(big, store)

                    ctr[c_hseq] = ctr[c_hseq] + 1

                return carry

            def do_block(b, carry):
                @pl.when(b > 0)
                def _load():
                    cp = pltpu.make_async_copy(
                        desc_hbm.at[pl.ds(b * blk4, blk4)], blk, bsem
                    )
                    cp.start()
                    cp.wait()

                lo = jnp.where(b == 0, 1, 0)
                hi = jnp.minimum(block, n + 1 - b * block)
                jax.lax.fori_loop(lo, hi, issue, 0)
                for s, size in enumerate(sizes):
                    drain(c_copy + s, functools.partial(copy_dma, s, size))
                    if size <= frows:
                        drain(c_vmem + s, functools.partial(vmem_dma, s, size))
                return carry

            jax.lax.fori_loop(0, (n + block) // block, do_block, 0)
            for sl in (0, 1):
                for s, size in enumerate(sizes):
                    drain(
                        c_hout + sl * ns + s,
                        functools.partial(hout_dma, sl, s, size),
                    )
            done_ref[...] = jnp.full(done_ref.shape, n, jnp.int32)

        out_pool, done = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec((8, 128), lambda i: (0, 0)),
                ],
                scratch_shapes=[
                    pltpu.SMEM((blk4,), jnp.int32),
                    pltpu.SMEM((nctr,), jnp.int32),
                    pltpu.SemaphoreType.DMA((ns,)),
                    pltpu.SemaphoreType.DMA((ns,)),
                    pltpu.SemaphoreType.DMA((ns,)),
                    pltpu.SemaphoreType.DMA((2, ns)),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                    pltpu.VMEM((2, big) + row_shape, dt),
                    pltpu.VMEM((frows,) + row_shape, dt),
                    pltpu.VMEM((zrows,) + row_shape, dt),
                    # pbuf: member 1's rows of a PAIR run
                    pltpu.VMEM((2, big) + row_shape, dt),
                    pltpu.SemaphoreType.DMA((ns,)),  # pin: pbuf loads
                ],
            ),
            out_shape=[
                jax.ShapeDtypeStruct(pool.shape, dt),
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
            ],
            input_output_aliases={2: 0},
            name="qwen4_pd_staged_repack_l2p",
            **({"interpret": pltpu.InterpretParams()} if interpret else {}),
        )(flat_desc, stage, pool)
        return out_pool, done[0, 0]

    fn.dcap = dcap
    fn.paired = True
    return fn
