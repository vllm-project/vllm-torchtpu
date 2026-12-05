# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic inputs of one prefill window (``prefill_stack.PrefillOps``):
weights in the stock checkpoint forms packed for the kernels, window cases,
their requests and tables, and the Engram rows of the host path."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.deepseek_v41 import prefill_plan as pp
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_program as pprog
from vllm_torchtpu.megakernel.deepseek_v41 import prefill_stack as ps_
from vllm_torchtpu.megakernel.deepseek_v41.kernels import head, mhc, stack
from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_moe as pm

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, jnp.float8_e4m3fn

VOCAB = 2048  # synthetic embedding rows


def _fp8(rng, shape, s=64.0):
    return np.asarray((rng.standard_normal(shape) * s).astype(FP8))


def _scale(rng, n, e):
    return (rng.uniform(0.5, 1.0, n) * 2.0**e).astype(np.float32)


def _bf16(a) -> np.ndarray:
    return np.asarray(jnp.asarray(a, BF16))


def _bf16_normal(rng, shape, std=1.0, mean=0.0):
    return np.asarray((mean + std * rng.standard_normal(shape)).astype(BF16))


def boundary_weights(rng, boundaries: int):
    """Packed mHC boundaries."""
    fns, params = [], []
    for _ in range(boundaries):
        fn = (rng.standard_normal((24, 20480)) * 1e-2).astype(np.float32)
        scale = np.array([0.5, 0.7, 0.9], np.float32)
        base = (rng.standard_normal(24) * 0.1).astype(np.float32)
        norm = np.asarray(jnp.asarray(rng.uniform(0.5, 1.5, 5120), BF16).astype(F32))
        fns.append(mhc.pack_mix_weight(fn))
        params.append(mhc.pack_params(norm, scale, base))
    return jnp.asarray(np.stack(fns)), jnp.asarray(np.stack(params))


def attention_weights(rng) -> dict:
    """One layer of attention weights in vLLM's checkpoint forms: per-channel
    FP8 weights with FP32 scales, BF16 norm weights, FP32 sinks."""
    shapes = {
        "wqa_wkv": ((5120, 1792), 2.0**-9),
        "wq_b": ((1280, 32768), 2.0**-8),
        "wo_a": ((4096, 8192), 2.0**-9),
        "wo_b": ((8192, 5120), 2.0**-10),
    }
    out = {}
    for name, (shape, mult) in shapes.items():
        out[name] = (rng.standard_normal(shape, dtype=np.float32) * 24).astype(FP8)
        out[name + "_scale"] = (rng.uniform(0.5, 1.0, shape[1]) * mult).astype(
            np.float32
        )
    for name, n in (("q_norm", 1280), ("kv_norm", 512)):
        out[name] = rng.uniform(0.5, 1.5, n).astype(np.float32).astype(BF16)
    out["sink"] = rng.standard_normal(64).astype(np.float32)
    return out


def pack_attention(stock: dict) -> dict:
    """The encoder's full-copy ATTENTION family and ``sink`` [1, 64, 1]."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_attn as pa

    packed = {
        **pa.pack_qa(stock["wqa_wkv"], stock["wqa_wkv_scale"], stock["q_norm"],
                     stock["kv_norm"]),
        **pa.pack_qb(stock["wq_b"], stock["wq_b_scale"]),
        **pa.pack_out(stock["wo_a"], stock["wo_a_scale"], stock["wo_b"],
                      stock["wo_b_scale"]),
    }  # fmt: skip
    out = {n: jnp.asarray(np.asarray(packed[n])[None]) for n in ps_.ATTENTION}
    out["wa"] = out["wa"].reshape(-1, *out["wa"].shape[2:])  # [layers * 8, ...]
    out["sink"] = jnp.asarray(stock["sink"])[None, :, None]
    return out


def pack_attention_tp8(stock: dict, ranks: int) -> dict:
    """The decoder's TP8 families (``prefill_attn.pack_tp8_layer`` of each
    rank's shard): replicated ``qa_*`` [1, ...]; per rank (leading axis) the
    others [1, ...]."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_attn as pa

    per_rank: dict[str, list] = {}
    for g in range(ranks):
        heads = slice(g * 4096, (g + 1) * 4096)
        group = slice(g * 1024, (g + 1) * 1024)
        packed = pa.pack_tp8_layer(
            stock["wqa_wkv"], stock["wqa_wkv_scale"],
            stock["q_norm"], stock["kv_norm"],
            stock["wq_b"][:, heads], stock["wq_b_scale"][heads],
            stock["wo_a"][:, group], stock["wo_a_scale"][group],
            stock["wo_b"][group], stock["wo_b_scale"],
            stock["sink"][g * 8 : (g + 1) * 8],
        )  # fmt: skip
        for name, value in packed.items():
            per_rank.setdefault(name, []).append(np.asarray(value)[None])
    replicated = ("qa_w", "qa_s", "qa_g")
    out = {n: jnp.asarray(per_rank[n][0]) for n in replicated}
    out.update(
        {
            n: jnp.asarray(np.stack(v))
            for n, v in per_rank.items()
            if n not in replicated
        }
    )
    return out


def compressor_weights(rng, layers: int, ratio: int) -> dict:
    """``layers`` ratio-``ratio`` compressors: ``comp_w`` [layers, 5120,
    width], ``comp_norms`` and ``comp_wk`` (BF16)."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import compressor as cp
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_compressor as pc

    width = pc.PrefillCompressorSpec(window=128, ratio=ratio, fields=pp.FIELDS).width
    weight = _bf16(rng.standard_normal((layers, width, 5120)) * 0.02)
    gamma = _bf16(rng.uniform(0.5, 1.5, (layers, 512)))
    wk = _bf16(rng.standard_normal((layers, 128, 512)) * 0.05)
    k_norm = _bf16(rng.uniform(0.5, 1.5, (layers, 128)))
    return {
        f"comp_w{ratio}": _bf16(np.swapaxes(weight, 1, 2)),
        f"comp_norms{ratio}": np.stack(
            [cp.pack_norms(g, k) for g, k in zip(gamma, k_norm, strict=True)]
        ),
        f"comp_wk{ratio}": np.stack([cp.pack_wk(w) for w in wk]),
    }


def indexer_weights(rng, layers: int) -> dict:
    """``idx_w`` FP8 [layers, 1280, 4096], ``idx_s`` FP32 [layers, 32, 128],
    ``idx_proj`` BF16 [layers, 5120, 128]."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import indexer as dec

    wq_b = rng.standard_normal((layers, 1280, 4096)) * 16
    scale = rng.uniform(0.002, 0.02, (layers, 4096)).astype(np.float32)
    proj = _bf16(rng.standard_normal((layers, 32, 5120)) * 0.02)
    return {
        "idx_w": np.asarray(jnp.asarray(wq_b, F32).astype(FP8)),
        "idx_s": scale.reshape(layers, -1, 128),
        "idx_proj": np.stack([dec.pack_weights_proj(w) for w in proj]),
    }


def engram_weights(rng):
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import dense, engram

    wspec = engram.EngramSpec(rows=16, requests=1).wkv
    w = np.asarray(jnp.asarray(rng.standard_normal((6144, 25600)) * 0.05, FP8))
    ws = (rng.uniform(0.5, 1.5, 25600) * 0.02).astype(np.float32)

    def bf16(shape):
        return np.asarray(jnp.asarray(rng.uniform(0.5, 1.5, shape), BF16).astype(F32))

    qk = engram.pack_qk(bf16((4, 5120)), bf16((4, 5120)))
    return (
        jnp.asarray(np.stack([dense.pack_weight(wspec, w)] * 2)),
        jnp.asarray(np.stack([dense.pack_scales(wspec, ws)] * 2)),
        jnp.asarray(np.stack([qk] * 2)),
    )


def moe_weights(mesh, spec: pm.PrefillMoESpec, rng) -> dict:
    """One MoE layer on the devices: the router and the full shared expert
    replicated, the routed experts as the expert-TP blobs built from the
    stock EP arrays (a list of per-layer arrays sharded by rank)."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import moe, tp_weights

    h, e, ranks = spec.hidden, spec.experts, spec.ranks
    rep = NamedSharding(mesh, P())
    split = NamedSharding(mesh, P(mesh.axis_names[0]))
    gate = (rng.standard_normal((e, h), np.float32) * 0.02).astype(BF16)
    bias = rng.standard_normal(e, np.float32) * 0.1
    out = {
        "router_w": jax.device_put(np.ascontiguousarray(gate.T)[None], rep),
        "router_b": jax.device_put(bias[None, None], rep),
    }
    # Routed experts as the stock model holds them at EP (rank r: experts
    # [r * local, (r + 1) * local)): u8 words of random FP4 codes, zero past
    # the logical intermediate, and FP32 scales near the stock magnitudes.
    ep = pm.PrefillMoESpec(
        window=spec.window, shared=spec.shared, shard_of_rank=spec.shard_of_rank
    )
    order = [spec.shard(r) for r in range(ranks)]
    arrays = []
    for name, (shape, dtype) in ep.expert_spec().shapes(1).items():
        shape = (ranks, *shape[1:])
        if np.dtype(dtype) == np.uint8:
            v = rng.integers(0, 256, shape, dtype=np.uint8)
            if name == "w13":
                v[..., ep.logical : ep.intermediate] = 0
                v[..., ep.intermediate + ep.logical :] = 0
            else:
                v[..., ep.logical // 2 :, :] = 0
        else:
            v = (rng.uniform(0.5, 1.0, shape) * 2.0**-9).astype(np.float32)
        arrays.append(jax.device_put(v[order], split))
    site = moe.MoESpec(
        rows=8, layout="tp", ranks=ranks, shard_of_rank=spec.shard_of_rank
    )
    blobs = tp_weights.layer_fn(mesh, site, mesh.axis_names[0])(*arrays)
    out["x_w"] = [jax.device_put(blobs.reshape(-1, *blobs.shape[2:]), split)]
    # The full shared expert (TP1 on own rows): every TP rank's gate
    # columns, then every rank's up columns; the down rows in rank order.
    w = spec.shared_inter // ranks
    up = _fp8(rng, (ranks, h, 2 * w))
    up_s = _scale(rng, (ranks, 2 * w), -11)
    down = _fp8(rng, (ranks, w, h))
    down_s = _scale(rng, h, -11)

    def gate_then_up(a):  # [ranks, ..., 2 w] -> [..., 2 ranks w]
        a = np.moveaxis(a, 0, -2)
        a = a.reshape(*a.shape[:-2], ranks, 2, w)
        return np.swapaxes(a, -3, -2).reshape(*a.shape[:-3], 2 * ranks * w)

    shared = {
        "s_w13": gate_then_up(up)[None],
        "s_s13": gate_then_up(up_s)[None, None],
        "s_w2": down.reshape(1, ranks * w, h),
        "s_s2": down_s[None, None],
    }
    out.update({n: jax.device_put(v, rep) for n, v in shared.items()})
    return {n: out[n] for n in spec.shapes(1)}


def synthetic_weights(mesh, spec: ps_.PrefillSpec, rng) -> dict:
    """Every family of ``spec`` (one layer each; Engram: its two layers), on
    the devices."""
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import prefill_dspark as pds

    rep = NamedSharding(mesh, P())
    split = NamedSharding(mesh, P(mesh.axis_names[0]))
    w: dict = {}
    embed = np.asarray(jnp.asarray(rng.standard_normal((VOCAB, 5120)), BF16))
    w["embed"] = head.pack_embedding(embed)
    w["first_table"] = head.pack_first_table(
        rng.uniform(0, 1, (VOCAB // 4, 128)).astype(np.float32)
    )
    w["mhc_fn"], w["mhc_params"] = boundary_weights(rng, 2 * spec.stacked(40))
    attention = attention_weights(rng)
    w.update(pack_attention(attention))
    layers = spec.stacked(len(ps_.SOURCES))
    w.update(compressor_weights(rng, layers, 2))
    w.update(compressor_weights(rng, layers, 1))
    w["pub_norm"] = _bf16(rng.uniform(0.3, 2.0, (layers, 1, 5120)))
    w.update(indexer_weights(rng, layers))
    w.update(zip(ps_.ENGRAM_W, engram_weights(rng)))
    out = {k: jax.device_put(v, rep) for k, v in w.items()}
    out.update(moe_weights(mesh, spec.moe, rng))
    if spec.decoder:
        ctx_spec = ps_.context_spec(spec)  # the kernel's own spec
        # As the stock draft model holds it: [out, in].
        main_w = _fp8(rng, (pds.HIDDEN, pds.FEATURES))
        main_s = _scale(rng, pds.HIDDEN, -12)
        layer = (_fp8(rng, (pds.HIDDEN, 1792)), _scale(rng, 1792, -12))
        packed = ctx_spec.pack(main_w, main_s, [layer] * 3)
        main_norm = _bf16_normal(rng, (pds.HIDDEN,), 0.1, 1.0)
        gamma_kv = _bf16_normal(rng, (3, pds.KV), 0.1, 1.0)
        out["ctx_main_norm"] = jax.device_put(jnp.asarray(main_norm[None]), rep)
        out["ctx_gamma_kv"] = jax.device_put(jnp.asarray(gamma_kv), rep)
        out["ctx_main_w"] = jax.device_put(jnp.asarray(packed["main_w"]), split)
        out["ctx_main_s"] = jax.device_put(jnp.asarray(packed["main_s"]), split)
        out["ctx_w"] = jax.device_put(jnp.asarray(packed["ctx_w"]), rep)
        out["ctx_s"] = jax.device_put(jnp.asarray(packed["ctx_s"]), rep)
        if ps_.moe_names(spec.decoder_moe) != ps_.moe_names(spec.moe):
            raise ValueError("decoder MoE families differ from the encoder's")
        tp8 = pack_attention_tp8(attention, mesh.devices.size)
        for name, value in tp8.items():
            ranked = "d" + name in ps_.DECODER_RANKED
            out["d" + name] = jax.device_put(value, split if ranked else rep)
    return out


def engram_send(window, token_rows, spec, ranks: int, rng) -> np.ndarray:
    """The window's Engram rows of both layers through the host path (hashes,
    shard gathers, per-destination packing) from synthetic tables, as
    ``engram_call`` takes them: ``[2, ranks * ranks, rows, 128]``."""
    from vllm_torchtpu.megakernel.deepseek_v41 import prefill_engram_host as peh
    from vllm_torchtpu.megakernel.deepseek_v41.kernels import engram

    vocab, sentinel, pad_id = 129280, 129264, 2
    tables = engram.layout_tables((1, 14), 20000, 99092)
    token_map = rng.integers(3, 99092, vocab).astype(np.int64)
    total = int(np.asarray(tables.primes).sum(1).max())
    raw = rng.integers(0, 256, (2, total, 256), np.uint8)
    raw[(raw & 0x7F) == 0x7F] -= 1  # no FP8 NaN codes
    scl = rng.integers(100, 150, (2, total, 8), np.uint8)
    scl[rng.uniform(size=scl.shape) < 0.02] = 255  # invalid blocks read 0
    rows_of = [
        token_rows.get(r, np.zeros(1, np.int64)) for r in range(max(token_rows) + 1)
    ]
    hashed = peh.window_hashes(
        window, rows_of, token_map, tables, pad_id=pad_id, sentinel=sentinel
    )
    sends = []
    for rank in range(ranks):
        shard_raw, shard_scl = [], []
        for layer in range(2):
            start = tables.shard_start(layer, rank, spec.cols)
            n = tables.shard_rows(layer, rank, spec.cols)
            shard_raw.append(raw[layer, start : start + n])
            shard_scl.append(scl[layer, start : start + n])
        got = peh.gather_rows(hashed, tables, rank, shard_raw, shard_scl, ranks)
        sends.append(peh.pack_rows(got, ranks, spec.tile))
    return np.stack([np.concatenate([sd[layer] for sd in sends]) for layer in range(2)])


def window_pool(blocks: int = 1024, banks: int = 1) -> stack.BoundPool:
    """``blocks`` 1024-row blocks in ``banks`` equal banks, in the serving
    pool's block layout (record, key and ring offsets)."""
    return stack.BoundPool(
        bank_rows=(blocks // banks * 1024,) * banks,
        block_rows=1024,
        records=(256, 384, 512, 0),
        keys=(712, 752, 792, 640),
        rings=(0, 64, 128),
    )


def window_case(size: int, case: str) -> list[pp.PromptChunk]:
    """``final``: one prompt ending in the window (N - 1 = W - 4 rows);
    ``final{k}``: k prompts ending in it; ``middle``: a chunk of a long
    prompt (no decoder rows). With ``@{context}``: after ``context`` tokens,
    a final window after a prefix hit (the stock recomputes the last 128
    cached tokens: they start the window), a middle chunk at that position;
    ``pack{k}x{rows}@{context}``: k prompts of ``rows`` tokens ending in the
    window, each after the context."""
    case, _, ctx = case.partition("@")
    context = int(ctx or 0)
    if case == "middle":
        n = 400_000
        start = context if ctx else 4096 + 7
        return [pp.PromptChunk(0, start, start + size - 4, n, n)]
    replay = max(context - pp.SWA_WINDOW, 0)
    if case.startswith("pack"):
        k, rows = (int(v) for v in case[4:].split("x"))
    else:
        k = int(case[5:] or 1)
        rows = size // k - 16
    return [
        pp.PromptChunk(
            i,
            replay,
            replay + rows,
            replay + rows + 1,
            replay + rows + 1,
            replay_start=replay,
        )
        for i in range(k)
    ]


RANKED_TABLES = ("ids", "keep", "meta", "tiles", "rope_swa", "rope_comp", "rope_comp2",
                 "row_slots", "ends", "send", "source", "dec_slots",
                 "dec_rope_own")  # fmt: skip


def table_sharding(mesh, name: str) -> NamedSharding:
    """How each window table sits on the mesh (per-rank tables by rank)."""
    axis = mesh.axis_names[0]
    if name == "engram_send":
        return NamedSharding(mesh, P(None, axis))
    return NamedSharding(mesh, P(axis) if name in RANKED_TABLES else P())


def window_requests(window: pp.Window, pool: stack.BoundPool, columns: int, rng):
    """The window's requests (random tokens) on fresh blocks of every KV
    group (one SWA group per 8 layers, the compressed group, the rings) and
    the binding of those groups."""
    from vllm_torchtpu.megakernel.program import RequestInput

    sizes = [64] * 6 + [256, 8]
    requests_ = range(max(p.request for p in window.pieces) + 1)
    pieces = [next(p for p in window.pieces if p.request == r) for r in requests_]

    def extent(piece, size):
        """Blocks ``[first, count)`` of a piece's table in a group of
        ``size``-token blocks: SWA and ring groups hold a sliding window
        (blocks of positions well before the piece stay the null block 0)."""
        count = -(-(min(piece.num_tokens, piece.end) + 8) // size)
        first = 0 if size == 256 else max(piece.start - 4 * pp.SWA_WINDOW, 0) // size
        return first, count

    # Each group's blocks from its own slice of the pool (every bank holds
    # some), sliced in proportion to what the requests need.
    need = [sum(c - f for f, c in (extent(p, s) for p in pieces)) for s in sizes]
    total = sum(pool.bank_rows) // pool.block_rows - 1
    if sum(need) > total:
        raise ValueError(
            f"the requests need {sum(need)} blocks; the pool holds {total}"
        )
    share = [n * total // sum(need) for n in need]
    starts = np.cumsum([1] + share[:-1]).tolist()
    next_blocks = list(starts)
    requests = []
    for request, piece in zip(requests_, pieces):
        n = piece.num_tokens
        tables = []
        for g, size in enumerate(sizes):
            first, count = extent(piece, size)
            row = np.zeros(max(4096, columns, count), np.int64)
            row[first:count] = np.arange(next_blocks[g], next_blocks[g] + count - first)
            next_blocks[g] += count - first
            if next_blocks[g] > starts[g] + share[g]:
                raise ValueError(f"group {g}: blocks past its slice of the pool")
            tables.append(row)
        tokens = rng.integers(0, VOCAB, n + 8).astype(np.int32)
        requests.append(
            RequestInput(
                req_id=f"r{request}",
                computed=piece.start,
                scheduled=piece.length,
                token_ids=tokens,
                num_tokens=n,
                num_prompt_tokens=piece.prompt_len,
                block_tables=tuple(tables),
            )
        )
    swa = tuple(pp.SwaLayer(layer // 8, 8, layer % 8) for layer in range(40))
    draft = tuple(pp.SwaLayer(5, 8, d) for d in range(3))
    binding = pprog.Binding(
        swa=swa,
        draft=draft,
        record_group=6,
        ring_group=7,
        record_columns=columns,
        ring_base=pool.ring_base,
    )
    return requests, binding
