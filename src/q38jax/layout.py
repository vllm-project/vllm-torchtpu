"""Weight / state shapes and shardings on a 1-D mesh axis "x" (8 devices).

GDN is head-parallel (2 qk + 6 v heads per device), QSA is sequence-parallel (weights replicated), experts are split
64 per device, everything stream-wise (HC, PLE, router, shared expert) is replicated. KV and
indexer caches are replicated: 3.2 GB per device at 256k, and any attention split stays local.
"""
from __future__ import annotations

import jax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from q38jax import config as C
from q38jax.config import BF16, F32, FP8

AX = "x"


def _s(mesh: Mesh | None, shape, dtype, spec: P):
    """A sharded ShapeDtypeStruct, or just the PartitionSpec when mesh is None."""
    if mesh is None:
        return spec
    return jax.ShapeDtypeStruct(tuple(shape), dtype, sharding=NamedSharding(mesh, spec))


def n_types(layers: int) -> tuple[int, int]:
    nq = sum(1 for i in range(layers) if C.is_qsa(i))
    return nq, layers - nq


def weight_specs(mesh: Mesh | None, layers: int = C.LAYERS, experts: int = C.E) -> dict:
    nq, ng = n_types(layers)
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
        "wq": _s(mesh, (nq, C.H, C.NQ * 2 * C.HD), BF16, R),  # per head [q; gate]; QSA is SP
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
        "wq": _s(mesh, (ng, C.H, C.KEY_DIM), BF16, col),
        "wk": _s(mesh, (ng, C.H, C.KEY_DIM), BF16, col),
        "wv": _s(mesh, (ng, C.H, C.VAL_DIM), BF16, col),
        "wz": _s(mesh, (ng, C.H, C.VAL_DIM), BF16, col),
        "wb": _s(mesh, (ng, C.H, C.HV), BF16, col),
        "wa": _s(mesh, (ng, C.H, C.HV), BF16, col),
        "conv_q": _s(mesh, (ng, C.CONV_K, C.KEY_DIM), BF16, col),
        "conv_k": _s(mesh, (ng, C.CONV_K, C.KEY_DIM), BF16, col),
        "conv_v": _s(mesh, (ng, C.CONV_K, C.VAL_DIM), BF16, col),
        "A_log": _s(mesh, (ng, C.HV), F32, P(None, AX)),
        "dt_bias": _s(mesh, (ng, C.HV), BF16, P(None, AX)),
        "norm": _s(mesh, (ng, C.DV), BF16, R),
        "wout": _s(mesh, (ng, C.VAL_DIM, C.H), BF16, R),  # out_proj runs token-parallel
    }
    # Routed experts as the q38mm baseline serves them: fp8 with per-output-channel scales.
    ex, exs = P(None, AX, None, None), P(None, AX, None)
    moe = {
        "router": _s(mesh, (layers, C.H, experts), BF16, R),
        "w13": _s(mesh, (layers, experts, C.H, 2 * C.FF), FP8, ex),
        "w13_s": _s(mesh, (layers, experts, 2 * C.FF), F32, exs),
        "w2": _s(mesh, (layers, experts, C.FF, C.H), FP8, ex),
        "w2_s": _s(mesh, (layers, experts, C.H), F32, exs),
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
    return {"embed": _s(mesh, (C.VOCAB, C.H), BF16, P(AX, None)), "hc": hc, "final": final,
            "qsa": qsa, "gdn": gdn, "moe": moe, "ple": ple}


def state_specs(mesh: Mesh | None, max_len: int, layers: int = C.LAYERS) -> dict:
    """max_len: cache rows (context + chunk), a multiple of 4."""
    nq, ng = n_types(layers)
    R = P()
    return {
        # Group-major (4 tokens x 2 heads x 256 per row): QSA gathers whole groups.
        "kv_k": _s(mesh, (nq, max_len // C.COMPRESS, C.KV_ROW), FP8, R),
        "kv_v": _s(mesh, (nq, max_len // C.COMPRESS, C.KV_ROW), FP8, R),
        "kc": _s(mesh, (nq, max_len // C.COMPRESS, C.DIDX), BF16, R),
        "conv_q": _s(mesh, (ng, C.CONV_K - 1, C.KEY_DIM), BF16, P(None, None, AX)),
        "conv_k": _s(mesh, (ng, C.CONV_K - 1, C.KEY_DIM), BF16, P(None, None, AX)),
        "conv_v": _s(mesh, (ng, C.CONV_K - 1, C.VAL_DIM), BF16, P(None, None, AX)),
        "gdn_ssm": _s(mesh, (ng, C.HV, C.DV, C.DK), F32, P(None, AX, None, None)),
        "ple_conv": _s(mesh, (C.PLE_STATE, C.HS), BF16, R),
    }


SCALE_KEYS = ("w13_s", "w2_s")
