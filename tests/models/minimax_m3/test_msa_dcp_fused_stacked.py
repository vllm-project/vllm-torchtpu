# SPDX-License-Identifier: Apache-2.0
"""Stacked-layer caches (`kernels.stacked`, layer=) for the fused DCP decode attention (`msa_dcp_fused`): kv
``[L, ...]`` (row = decoder layer) and 4-bit scale ``[L / share, ...]`` stacks (row = layer // share, the static
row0 = 2 * (layer % share) of a shared scale page) give the per-layer call's bits, for a static and a traced layer
(L = 3, the middle layer), the served c16 options (rows+mt+pk+rp+et+cs, from scores) and the default (unpacked,
candidates) path, and through parts=True run by a parent kernel (`mkb.attn_stage.fused_standalone`); the wrong
layer is caught. Pallas interpret mode over CPU devices.
Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from tests.models.minimax_m3 import dcp_fused_spmd as spmd  # noqa: E402
from vllm_torchtpu.kernels.experimental.mkb import attn_stage  # noqa: E402
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_dcp, msa_dcp_fused, msa_fp4  # noqa: E402

N, DCP, HL, D, TOPK, L, LAYER = 8, 2, 8, 128, 16, 3, 1
FROM = dict(init_blocks=0, local_blocks=1, depth=6)
SERVED = "rows+mt+pk+rp+et+cs"


@pytest.fixture(params=["served", "default"])
def opt(request, monkeypatch):
    if request.param == "served":
        monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, SERVED)
        monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    else:
        monkeypatch.delenv(msa_dcp_fused.FUSED_OPT_ENV, raising=False)
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    yield request.param


def _inputs(ctx, cs, seed=0):
    """Per DCP rank: the layer's written caches + scores (cs) or packed candidates, and L-layer stacks around them
    (the other layers random)."""
    rng = np.random.default_rng(seed)
    num_tokens, _, meta, pages = spmd.step(ctx, 0, rng, 128)
    bf = lambda *s: jnp.asarray(rng.standard_normal(s)).astype(jnp.bfloat16)  # noqa: E731
    q = bf(num_tokens, 2 * HL, D)
    k, v, iq = (bf(num_tokens, 1, D) for _ in range(3))
    ik = bf(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, sel = [], [], []
    extra = dict(return_scores=True, decode_rows=8) if cs else {}
    for r, (kv_r, index_r, scale_r) in enumerate(spmd.caches(True, pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist, topk=TOPK, init_blocks=0, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True, **extra)
        kv.append(out[0]); scale.append(out[2]); sel.append(out[3] if cs else out[-1])
    others = [spmd.caches(True, pages, rng) for _ in range(L - 1)]  # [layer][rank] (kv, index, scale)
    kv_stack = [jnp.stack([others[0][r][0], kv[r], others[1][r][0]]) for r in range(DCP)]
    # share 4: one shared page, the layer's K/V rows at row0 = 2 * (LAYER % 4), the other rows random
    row0 = 2 * (LAYER % 4)
    shared = [jnp.asarray(rng.uniform(0.5, 3.0, scale[r].shape), jnp.float32).at[:, row0:row0 + 2]
              .set(scale[r][:, :2])[None] for r in range(DCP)]
    # share 1: a page per layer
    own = [jnp.stack([others[0][r][2], scale[r], others[1][r][2]]) for r in range(DCP)]
    qh = msa_fp4.rotate_queries(q).transpose(1, 0, 2)  # [2 HL, T, D]
    return dict(q=[qh[r * HL:(r + 1) * HL] for r in range(DCP)], kv=kv, scale=scale, sel=sel, kv_stack=kv_stack,
                shared=shared, own=own, meta=meta, row0=row0, had=jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16))


def _run(x, cs, *, kv, scale, row0, layer=None, share=None, parts=False):
    """The fused call on every rank (parts: through a parent kernel over the 8-rank 1-D mesh, else the served
    call on one DCP pair); `layer`: None (per-layer), an int (static) or "t<n>" (traced n)."""
    n = N if parts else DCP
    per = lambda xs: jnp.stack([xs[r % DCP] for r in range(n)])  # noqa: E731
    traced = isinstance(layer, str)
    lay = jnp.asarray([int(layer[1:]) if traced else 0], jnp.int32)
    kw = dict(dcp=DCP, sm_scale=D ** -0.5, topk=TOPK, interpret=True)
    if cs:
        kw["from_scores"] = FROM
    if share is not None:
        kw["scale_share"] = share

    def body(rank, q, kv_, sel, scale_, sl, bt, cu, had, lay_):
        if layer is not None:
            kw["layer"] = lay_[0] if traced else layer
        args = (rank[0], q[0], kv_[0], sel[0], sl, bt, cu, msa_fp4.with_row0(scale_[0], row0), had)
        if parts:
            p = msa_dcp_fused.fused_attend_and_merge(*args, axis=attn_stage.dcp_partner("x"), parts=True, **kw)
            me = jax.lax.axis_index("x").reshape(1).astype(jnp.int32)
            return attn_stage.fused_standalone(p, me=me, interpret=True)[None]
        return msa_dcp_fused.fused_attend_and_merge(*args, axis="dcp", **kw)[None]

    mesh = Mesh(np.array(jax.devices()[:n]), ("x",) if parts else ("dcp",))
    spec, rep = P(mesh.axis_names[0]), P()
    f = jax.shard_map(body, mesh=mesh, in_specs=(spec,) * 5 + (rep,) * 5, out_specs=spec, check_vma=False)
    rank = jnp.asarray([[r % DCP] for r in range(n)], jnp.int32)
    out = jax.jit(f)(rank, per(x["q"]), per(kv), per(x["sel"]), per(scale), *x["meta"], x["had"], lay)
    out = np.asarray(out.astype(jnp.float32))
    return out[:DCP]


@pytest.mark.parametrize("share", [4, 1])
def test_fused_stacked_matches_per_layer(opt, share):
    cs = opt == "served"
    if share == 1 and not cs:
        pytest.skip("share 1 on the served options only (the scale-row path is the same)")
    x = _inputs([900, 40], cs)
    if share == 4:  # today's per-layer call: the layer's cache and its view of the shared page
        stack, row0 = x["shared"], x["row0"]
        want = _run(x, cs, kv=x["kv"], scale=[s[0] for s in stack], row0=row0)
    else:
        stack, row0 = x["own"], 0
        want = _run(x, cs, kv=x["kv"], scale=x["scale"], row0=0)
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    st = dict(kv=x["kv_stack"], scale=stack, row0=row0, share=share)
    for layer in (LAYER, f"t{LAYER}"):
        np.testing.assert_array_equal(_run(x, cs, layer=layer, **st), want, err_msg=str(layer))
    # negative control: a traced wrong layer reads another layer's rows
    assert not np.array_equal(_run(x, cs, layer="t0", **st), want)
    if share == 4:  # a static layer whose row0 is not the given one is refused
        with pytest.raises(ValueError, match="row0"):
            _run(x, cs, layer=0, **st)


def test_fused_stacked_parts(monkeypatch):
    """parts=True with layer=: the kern takes the layer as its last scalar operand and indexes the stacks; run by
    the MKB stage parent on the 8-rank mesh, the same bits as the served per-layer call; the wrong layer differs."""
    monkeypatch.setenv(msa_dcp_fused.FUSED_OPT_ENV, SERVED)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS", "6")
    msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
    x = _inputs([900, 40], True)
    want = _run(x, True, kv=x["kv"], scale=[s[0] for s in x["shared"]], row0=x["row0"])
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    st = dict(kv=x["kv_stack"], scale=x["shared"], row0=x["row0"], parts=True)
    np.testing.assert_array_equal(_run(x, True, layer=f"t{LAYER}", **st), want)
    assert not np.array_equal(_run(x, True, layer="t2", **st), want)

