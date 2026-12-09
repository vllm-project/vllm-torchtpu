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
"""TPU_MINIMAX_M3_QK_NORM_ROPE_ROTATE_Q: the fused qk norm + rope kernel
rotates q (`msa_fp4.rotate_queries`) and the 4-bit DCP op skips its own
rotation on those steps.

- (interpret) The kernel's rotated q equals `rotate_queries` of its unrotated
  q bit for bit, at whole and partial token blocks, head-major and
  token-major; k, v, index_q and index_k are unchanged. A one-ulp poison is
  caught by the same comparison.
- (op, jax bodies) The scoring op's rotation-free variant returns the scoring
  op's caches and candidates, and the scoring op's rotated q equals the
  kernel's: the attention ops after it read the same bits.
- (op, torch_tpu) The gate: steps of at least the threshold (raised past the
  split and fused decode windows), off with the early query gather or index
  reuse; the compiled region keeps its placeholder lists with the flag off
  and on, and traces under ``torch.compile(fullgraph=True)`` with it on.
"""

import numpy as np
import pytest

ENV = "TPU_MINIMAX_M3_QK_NORM_ROPE_ROTATE_Q"


def _inputs(tokens, seed=0):
    import jax.numpy as jnp

    rng = np.random.default_rng(seed + tokens)
    qkv = jnp.asarray(rng.standard_normal((tokens, 12 * 128)) * 2, jnp.bfloat16)
    cs = jnp.asarray(rng.uniform(-1, 1, (tokens, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (11, 128)), jnp.float32)
    return qkv, cs, w


def _bits(x):
    return np.asarray(x).view(np.uint16)


@pytest.mark.parametrize(
    "tokens,block,head_major",
    [
        (1024, 256, True),
        (1024, 1024, True),
        (1040, 256, True),
        (1040, 1024, True),
        (200, 256, True),  # one whole-array block
        (1040, 256, False),
    ],
)
def test_kernel_rotated_q_same_bits(tokens, block, head_major):
    import jax

    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K

    qkv, cs, w = _inputs(tokens)
    kw = dict(
        num_heads=8, num_kv_heads=1, head_dim=128, eps=1e-6,
        q_head_major=head_major, block_tokens=block, interpret=True,
    )  # fmt: skip
    ref = K.qk_norm_rope(qkv, cs, w, **kw)
    got = K.qk_norm_rope(qkv, cs, w, rotate_q=True, **kw)
    q = ref[0] if head_major else ref[0].reshape(tokens, 8, 128)
    # The XLA rotation the scoring op runs today (K23 "rot" off: the dot).
    want = jax.jit(msa_fp4.rotate_queries)(q)
    if not head_major:
        want = want.reshape(tokens, 8 * 128)
    assert got[0].shape == want.shape and got[0].dtype == want.dtype
    np.testing.assert_array_equal(_bits(got[0]), _bits(want))
    for a, b in zip(got[1:], ref[1:]):
        np.testing.assert_array_equal(_bits(a), _bits(b))
    # Poison control: one element off by one ulp is caught.
    bad = _bits(got[0]).copy().reshape(-1)
    bad[tokens // 3] ^= 1
    assert not np.array_equal(bad.reshape(want.shape), _bits(want))
    # Not a no-op: the rotated q differs from the unrotated one.
    assert not np.array_equal(_bits(got[0]), _bits(ref[0]))


def test_kernel_rotated_q_k23_rot_same_bits(monkeypatch):
    """With K23 "rot" on a token-major rotation takes the Pallas row kernel;
    head-major q keeps the XLA dot (`_rot_rows_ok` sees 8 rows). Both give
    the kernel's bits."""
    import jax

    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K

    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_K23", "rot")
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    tokens = 4096
    qkv, cs, w = _inputs(tokens, seed=5)
    kw = dict(num_heads=8, num_kv_heads=1, head_dim=128, eps=1e-6, interpret=True)
    hm = K.qk_norm_rope(qkv, cs, w, q_head_major=True, block_tokens=1024, **kw)[0]
    hm_rot = K.qk_norm_rope(
        qkv, cs, w, q_head_major=True, rotate_q=True, block_tokens=1024, **kw
    )[0]
    jax.clear_caches()
    want = jax.jit(msa_fp4.rotate_queries)(hm)
    np.testing.assert_array_equal(_bits(hm_rot), _bits(want))
    tm = hm.transpose(1, 0, 2)
    tm_rot = jax.jit(msa_fp4.rotate_queries)(tm)
    np.testing.assert_array_equal(_bits(tm_rot), _bits(hm_rot.transpose(1, 0, 2)))


# --- the 4-bit DCP op (torch_tpu) ---


def _build(monkeypatch, env, early="0", spy=None):
    pytest.importorskip("torch_tpu")
    from tests.models.minimax_m3 import test_msa_index_reuse_fake_tracing as ft
    from vllm_torchtpu.distributed import dcp as dcp_mod
    from vllm_torchtpu.models.minimax_m3.ops import msa as msa_ops

    monkeypatch.setenv(ENV, env)
    monkeypatch.setenv("TPU_MINIMAX_M3_DCP_EARLY_Q_GATHER", early)
    if spy is not None:
        real_jax_op = msa_ops.pallas.jax_op

        def jax_op(name, fn, *a, **kw):
            spy[name.split("_t")[0]] = fn
            return real_jax_op(name, fn, *a, **kw)

        monkeypatch.setattr(msa_ops.pallas, "jax_op", jax_op)
    shape = dict(ft.SERVED["c48"])
    monkeypatch.setattr(dcp_mod, "get_dcp_group", lambda: ft._Group(shape["dcp"]))
    msa_ops.get_msa_dcp_op.cache_clear()
    try:
        built = msa_ops.get_msa_dcp_op(
            ft.SCALE * 3.625, ft.TOPK, 0, 1, shape["dcp"], shape["reps"],
            fp4=True, decode_rows=8,
        )  # fmt: skip
    finally:
        msa_ops.get_msa_dcp_op.cache_clear()
    return built, shape, ft


def test_gate(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "224")
    built, _, _ = _build(monkeypatch, "")
    assert not built.takes_rotated_q(8192)
    built, _, _ = _build(monkeypatch, "4096")
    assert built.takes_rotated_q(4096) and built.takes_rotated_q(8192)
    assert not built.takes_rotated_q(4095)
    # Raised past the decode-sized windows (split scoring, fused call).
    built, _, _ = _build(monkeypatch, "1")
    assert not built.takes_rotated_q(256) and built.takes_rotated_q(257)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_INDEX_SPLIT_MAX_TOKENS", "512")
    built, _, _ = _build(monkeypatch, "1")
    assert not built.takes_rotated_q(512) and built.takes_rotated_q(513)
    # The early query gather reads q unrotated.
    built, _, _ = _build(monkeypatch, "4096", early="1")
    assert not built.takes_rotated_q(8192)


def test_score_rot_body_same_bits(monkeypatch):
    """The rotation-free scoring body returns the scoring body's caches and
    candidates; the scoring body's rotated q is the kernel's rotated q."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as K

    spy = {}
    _build(monkeypatch, "4096", spy=spy)
    score = spy["pallas::minimax_m3_msa_dcp_fp4_score"]
    score_rot = spy["pallas::minimax_m3_msa_dcp_fp4_score_rot"]

    def fake_write(k, v, index_q, index_k, kv_cache, index_cache, *meta, **kw):
        # Deterministic stand-in for the write + candidates (no q).
        packed = (k.astype(jnp.float32).sum(-1) + index_q.astype(jnp.float32).sum(-1))
        return kv_cache + 1, index_cache + 2, kw["scale_cache"] * 2, packed

    monkeypatch.setattr(msa_dcp, "msa_write_and_candidates_dcp", fake_write)
    tokens = 1040
    qkv, cs, w = _inputs(tokens, seed=9)
    kw = dict(
        num_heads=8, num_kv_heads=1, head_dim=128, eps=1e-6, q_head_major=True,
        interpret=True,
    )  # fmt: skip
    q, k, v, iq, ik = K.qk_norm_rope(qkv, cs, w, **kw)
    q_rot = K.qk_norm_rope(qkv, cs, w, rotate_q=True, **kw)[0]
    rng = np.random.default_rng(1)
    args = (
        k.reshape(tokens, 1, 128), v.reshape(tokens, 1, 128),
        iq.reshape(tokens, 1, 128), ik,
        jnp.asarray(rng.integers(0, 255, (4, 16, 4, 256)), jnp.uint8),
        jnp.asarray(rng.integers(0, 255, (4, 128, 72)), jnp.uint8),
        jnp.asarray(rng.uniform(0, 1, (4, 8, 128)), jnp.float32),
        jnp.zeros((3,), jnp.int32), jnp.zeros((12,), jnp.int32),
        jnp.zeros((4,), jnp.int32), jnp.zeros((3,), jnp.int32),
        jnp.zeros((1,), jnp.int32),
    )  # fmt: skip
    ref = jax.jit(score)(*args, q)
    got = jax.jit(score_rot)(*args)
    assert len(ref) == 5 and len(got) == 4
    for a, b in zip(got, ref[:4]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(_bits(ref[4]), _bits(q_rot))


NUM_TOKENS = (8192, 16384)


def _op_call(built, shape, ft):
    meta = ft._Metadata(
        *[t.to("meta") for t in ft._meta(shape)], ft._empty((3,), ft.I32).to("meta")
    )
    caches = [ft._kv(shape).to("meta"), ft._index(shape).to("meta")]
    extra = dict(
        dcp_rank=ft._empty((1,), ft.I32).to("meta"),
        scale_cache=ft._scale(shape).to("meta"),
        hadamard=ft._empty((ft.HEAD_DIM, ft.HEAD_DIM), ft.BF16).to("meta"),
    )

    def fn(q, k, v, iq, ik):
        return built(q, k, v, iq, ik, *caches, meta, **extra)

    def make_args(t):
        return [
            # q token-major as the other compiled-region checks of this op
            # (`test_msa_fp4_write_rot`): only k's length gates the flag.
            ft._empty((t, shape["heads"], ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, 1, ft.HEAD_DIM), ft.BF16).to("meta"),
            ft._empty((t, ft.HEAD_DIM), ft.BF16).to("meta"),
        ]

    return fn, make_args


def test_keeps_placeholders(monkeypatch):
    from tests.utils.placeholder_signature import assert_same_placeholders

    paths = {}
    for env in ("", "4096"):
        built, shape, ft = _build(monkeypatch, env)
        paths[env or "off"], make_args = _op_call(built, shape, ft)
    # 2048: below the threshold (unrotated q); 8192, 16384: rotated.
    assert_same_placeholders(paths, make_args, num_tokens=(2048,) + NUM_TOKENS)


def test_dynamo_fullgraph(monkeypatch):
    import torch

    built, shape, ft = _build(monkeypatch, "4096")
    fn, make_args = _op_call(built, shape, ft)
    num = NUM_TOKENS[0]
    assert built.takes_rotated_q(num)
    torch._dynamo.reset()
    out = torch.compile(lambda *a: fn(*a) + 1, backend="eager", fullgraph=True)(
        *make_args(num)
    )
    assert out.numel() == num * shape["heads"] * ft.HEAD_DIM


def test_attention_picks_rotating_kernel(monkeypatch):
    """The layer runs the rotating kernel exactly on the steps its attention
    op takes rotated q on, and the plain kernel without the op's gate."""
    pytest.importorskip("torch_tpu")
    import torch
    from torch import nn

    from vllm_torchtpu.models.minimax_m3 import attention as attn_mod

    class _Stop(Exception):
        pass

    seen = []

    def stop(qkv, positions, *args):
        seen.append(args[-2])  # the op
        raise _Stop

    monkeypatch.setattr(attn_mod, "norm_rope_heads", stop)
    attn = object.__new__(attn_mod.MiniMaxM3SparseAttention)
    nn.Module.__init__(attn)
    for name in ("num_heads", "num_kv_heads", "head_dim", "rotary_emb"):
        object.__setattr__(attn, name, None)
    for name in ("q_norm", "k_norm", "index_q_norm", "index_k_norm"):
        object.__setattr__(attn, name, None)
    object.__setattr__(attn, "norm_rope_op", "plain")
    for norm_rot, gate, tokens, want in (
        ("rot", lambda n: n >= 4096, 8192, "rot"),
        ("rot", lambda n: n >= 4096, 2048, "plain"),
        (None, None, 8192, "plain"),  # op without the gate
    ):
        object.__setattr__(attn, "norm_rope_rot_op", norm_rot)
        object.__setattr__(attn, "takes_rotated_q", gate)
        with pytest.raises(_Stop):
            attn.forward(torch.arange(tokens), None, qkv=torch.zeros(tokens, 4))
        assert seen[-1] == want, (tokens, want)
    # A layer built without the attribute (older pickles, test doubles).
    attn.__dict__.pop("norm_rope_rot_op")
    with pytest.raises(_Stop):
        attn.forward(torch.arange(8), None, qkv=torch.zeros(8, 4))
    assert seen[-1] == "plain"
