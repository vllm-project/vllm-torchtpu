# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_PREFILL_SEQ_PARALLEL's model forward, no TPU needed: 16 TP ranks as
threads run a small DeepseekV2 stack (two dense layers, then MoE layers)
through upstream's DeepseekV2Model.forward and DeepseekV2DecoderLayer.forward,
and through prefill_token_split's split forward, and get the same hidden
states.

The rank threads exchange tensors through a barrier; the attention and MoE
stand-ins keep the contracts of the TPU MLA wrapper (`token_split`: project
the core's rows, all-gather the latents, reduce-scatter o_proj) and of
moe_tp_decode's split op (all-gather the rows, reduce-scatter the sum into the
MoE kernel's chunk blocks). The attention mixes tokens (a causal running
mean), so a row in the wrong place shows. Positive controls: a split that
takes another core's rows, and one whose o_proj reduce-scatter uses contiguous
blocks instead of the MoE's chunk blocks, both fail."""

import threading
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.model_executor.models import deepseek_v2

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as v2,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.layers.adapter import prefill_token_split
from vllm_torchtpu.layers.adapter.linear_common import PrequantSlot

RANKS = 16
H, LATENT, KEYS, HEAD, INTER = 64, 48, 16, 8, 8
DENSE, MOE = 2, 3


def own(x, rank):
    chunks = v2.token_chunks(x.shape[0])
    return x.reshape(chunks, RANKS, -1, *x.shape[1:])[:, rank].reshape(-1, *x.shape[1:])


def contiguous(x, rank):
    return x.reshape(RANKS, -1, *x.shape[1:])[rank]


def put_back(parts):
    chunks = v2.token_chunks(parts[0].shape[0] * RANKS)
    blocks = [p.reshape(chunks, -1, *p.shape[1:]) for p in parts]
    return torch.stack(blocks, 1).reshape(-1, *parts[0].shape[1:])


class Group:
    def __init__(self):
        self.barrier = threading.Barrier(RANKS, timeout=120)
        self.slots = [None] * RANKS

    def exchange(self, rank, x):
        self.slots[rank] = x
        self.barrier.wait()
        parts = list(self.slots)
        self.barrier.wait()
        return parts

    def all_reduce(self, rank, x):
        parts = self.exchange(rank, x)
        total = parts[0].clone()
        for part in parts[1:]:
            total += part
        return total


class Norm:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x, residual=None):
        if residual is not None:
            x = x + residual
            residual = x
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
        return y if residual is None else (y, residual)


class RowParallel:
    def __init__(self, weight):
        self.weight = weight
        self.quant_method = self

    def apply(self, layer, x, bias):
        assert bias is None
        return x @ layer.weight


class Attention:
    """The TPU MLA wrapper's contract with a token-mixing core."""

    def __init__(self, w, rank, group):
        self.w, self.rank, self.group = w, rank, group
        self.o_proj = RowParallel(w["o"][rank])

    def __call__(
        self, positions, hidden_states, llama_4_scaling=None, token_split=None
    ):
        assert llama_4_scaling is None
        latent = hidden_states @ self.w["latent"]
        keys = hidden_states @ self.w["keys"]
        if token_split is not None:
            latent, keys = token_split.gather_columns(positions.shape[0], latent, keys)
        steps = torch.arange(1, latent.shape[0] + 1, dtype=latent.dtype)[:, None]
        mixed = torch.cumsum(latent, 0) / steps + positions[:, None] * 1e-3
        out = torch.tanh(mixed @ self.w["v"][self.rank] + keys @ self.w["k"][self.rank])
        if token_split is not None:
            return token_split.project_reduce_scatter(out, self.o_proj)
        return self.group.all_reduce(self.rank, out @ self.o_proj.weight)


class SelfAttention:
    def __init__(self, mla_attn):
        self.mla_attn = mla_attn

    def __call__(self, positions, hidden_states, llama_4_scaling):
        return self.mla_attn(positions, hidden_states, llama_4_scaling)


class Experts:
    """moe_tp_decode's contract: a full TP partial summed over the ranks, or,
    with the split slot filled, the ranks' rows gathered and the sum
    reduce-scattered into the MoE kernel's chunk blocks."""

    def __init__(self, w1, w2, rank, group, slot):
        self.w1, self.w2, self.rank, self.group, self.slot = w1, w2, rank, group, slot

    def __call__(self, x):
        split = self.slot is not None and self.slot.value is not None
        if split:
            self.slot.value = None
            x = put_back(self.group.exchange(self.rank, x))
        partial = torch.nn.functional.silu(x @ self.w1) @ self.w2
        total = self.group.all_reduce(self.rank, partial)
        return own(total, self.rank) if split else total


class Layer:
    def __init__(self, index, w, rank, group, slot):
        self.layer_idx = index
        self.use_sequence_parallel_moe = False
        self.use_mha = False
        self.routed_scaling_factor = 1.0
        self.input_layernorm = Norm(w["norm_in"][index])
        self.post_attention_layernorm = Norm(w["norm_post"][index])
        self.self_attn = SelfAttention(Attention(w["attn"][index], rank, group))
        moe_slot = slot if index >= DENSE else None
        self.mlp = Experts(
            w["w1"][index][rank], w["w2"][index][rank], rank, group, moe_slot
        )

    def __call__(self, positions, hidden_states, residual, llama_4_scaling):
        return deepseek_v2.DeepseekV2DecoderLayer.forward(
            self, positions, hidden_states, residual, llama_4_scaling
        )


class Model:
    def __init__(self, w, rank, group, slot):
        self.embedding = w["embed"]
        self.layers = [Layer(i, w, rank, group, slot) for i in range(DENSE + MOE)]
        self.start_layer, self.end_layer = 0, len(self.layers)
        self.norm = Norm(w["norm_final"])
        self.aux_hidden_state_layers = ()
        self.config = SimpleNamespace()

    def embed_input_ids(self, input_ids):
        return self.embedding[input_ids]


# Token counts each rank's chunked o_proj op (projection_scatter_fn) was called with.
PROJECTION_CALLS: list[int] = []


class Split(prefill_token_split.TokenSplit):
    """TokenSplit with its three collectives on the rank threads."""

    def __init__(self, rank, group, slot, take=own, scatter=own, per_chunk=True):
        self.ranks = RANKS
        self.first_layer = DENSE
        self.edge = 128
        self.moe_slot = slot
        self.rotated = False
        self.fused_projection = False
        self.chunked_projection = per_chunk
        self._rank = rank
        self._own = take
        self._gather = lambda x: put_back(group.exchange(rank, x))
        self._scatter = lambda x: scatter(group.all_reduce(rank, x), rank)
        self._projection_scatter = self._chunked_projection

    def _chunked_projection(self, x, w, s):
        # The patched _fused_projection_weights gives (weight, None): the scale
        # must reach the op as given.
        assert s is None
        PROJECTION_CALLS.append(x.shape[0])
        return self._scatter(x @ w)

    def rank_of(self, layer):
        return self._rank


def _weights():
    g = torch.Generator().manual_seed(0)

    def rand(*shape, scale=0.3):
        return torch.randn(*shape, generator=g, dtype=torch.float64) * scale

    layers = range(DENSE + MOE)
    return {
        "embed": rand(512, H, scale=1.0),
        "norm_in": [1 + rand(H, scale=0.1) for _ in layers],
        "norm_post": [1 + rand(H, scale=0.1) for _ in layers],
        "norm_final": 1 + rand(H, scale=0.1),
        "attn": [
            {
                "latent": rand(H, LATENT),
                "keys": rand(H, KEYS),
                "v": rand(RANKS, LATENT, HEAD),
                "k": rand(RANKS, KEYS, HEAD),
                "o": rand(RANKS, HEAD, H),
            }
            for _ in layers
        ],
        "w1": [rand(RANKS, H, INTER) for _ in layers],
        "w2": [rand(RANKS, INTER, H) for _ in layers],
    }


@pytest.fixture
def upstream(monkeypatch):
    first_and_last = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(deepseek_v2, "get_pp_group", lambda: first_and_last)
    monkeypatch.setattr(
        prefill_token_split,
        "_UPSTREAM_MODEL_FORWARD",
        deepseek_v2.DeepseekV2Model.forward,
    )


def _run(tokens, **split_kwargs):
    """Per rank: (today's hidden states, the split forward's)."""
    w = _weights()
    group = Group()
    input_ids = torch.randint(
        0, 512, (tokens,), generator=torch.Generator().manual_seed(1)
    )
    positions = torch.arange(tokens, dtype=torch.float64)
    results, errors = [None] * RANKS, []

    def rank_main(rank):
        try:
            slot = PrequantSlot()
            model = Model(w, rank, group, slot)
            today = deepseek_v2.DeepseekV2Model.forward(
                model, input_ids, positions, None
            )
            setattr(
                model,
                prefill_token_split.TOKEN_SPLIT_ATTR,
                Split(rank, group, slot, **split_kwargs),
            )
            split = prefill_token_split._model_forward(
                model, input_ids, positions, None
            )
            results[rank] = (today, split)
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(RANKS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


# 384 tokens with 128-token combine chunks: three chunk blocks per core.
# `projected`: o_proj taken as a per-channel fp8 projection. With several
# combine chunks only the projection + reduce-scatter op
# (projection_scatter_fn) may run it; with one chunk that op must not run.
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("tokens,chunk_tokens", [(256, 2048), (384, 128)])
def test_split_forward_matches_today(
    upstream, monkeypatch, tokens, chunk_tokens, projected
):
    monkeypatch.setattr(v2, "_COMBINE_CHUNK_TOKENS", chunk_tokens)
    if projected:
        monkeypatch.setattr(
            prefill_token_split,
            "_fused_projection_weights",
            lambda projection, x: (projection.weight, None),
        )
        if v2.token_chunks(tokens) > 1:
            monkeypatch.setattr(
                RowParallel,
                "apply",
                lambda *a: pytest.fail("o_proj ran outside the op"),
            )
    PROJECTION_CALLS.clear()
    results = _run(tokens)
    chunked = projected and v2.token_chunks(tokens) > 1
    assert bool(PROJECTION_CALLS) == chunked, PROJECTION_CALLS
    today0 = results[0][0]
    assert today0.shape == (tokens, H)
    for today, split in results:
        torch.testing.assert_close(today, today0, rtol=0, atol=0)
        assert split.shape == (tokens, H)
        torch.testing.assert_close(split, today, rtol=1e-12, atol=1e-12)


def test_flag_off_keeps_todays_o_proj_path(upstream, monkeypatch):
    """TPU_PREFILL_OPROJ_PER_CHUNK off: a step with three combine chunks never
    reads o_proj's weights for the chunked op nor calls it; o_proj runs as
    today and the split forward still matches today's."""
    monkeypatch.setattr(v2, "_COMBINE_CHUNK_TOKENS", 128)
    monkeypatch.setattr(
        prefill_token_split,
        "_fused_projection_weights",
        lambda projection, x: pytest.fail("o_proj weights read with the flag off"),
    )
    PROJECTION_CALLS.clear()
    results = _run(384, per_chunk=False)
    assert PROJECTION_CALLS == []
    for today, split in results:
        torch.testing.assert_close(split, today, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
def test_chunked_projection_needs_the_flag_and_no_rotated_collectives(
    monkeypatch, flag, rotated
):
    """TokenSplit builds the chunked o_proj op only with
    TPU_PREFILL_OPROJ_PER_CHUNK on and the rotated collectives off; flag off,
    it builds nothing beyond today's ops. Flag on with the rotated collectives,
    it warns that the flag cannot act."""
    from vllm_torchtpu import envs

    built = []
    warned = []
    monkeypatch.setattr(
        prefill_token_split.logger,
        "warning_once",
        lambda msg, *a, **k: warned.append(msg),
    )
    monkeypatch.setattr(envs, "TPU_PREFILL_OPROJ_PER_CHUNK", flag)
    monkeypatch.setattr(envs, "TPU_PREFILL_FUSED_OPROJ_RS", False)
    monkeypatch.setattr(envs, "TPU_PREFILL_LATENT_GATHER_FP8", False)
    monkeypatch.setattr(prefill_token_split, "_token_op", lambda mesh, kind: kind)
    monkeypatch.setattr(
        prefill_token_split, "_rotated_op", lambda mesh, kind, places: kind
    )
    monkeypatch.setattr(
        prefill_token_split,
        "_projection_scatter_op",
        lambda mesh: built.append("projection") or "projection",
    )
    split = prefill_token_split.TokenSplit(
        SimpleNamespace(size=RANKS),
        DENSE,
        128,
        PrequantSlot(),
        "rank",
        places=[object()] if rotated else None,
    )
    on = flag and not rotated
    assert split.chunked_projection is on
    assert built == (["projection"] if on else [])
    assert hasattr(split, "_projection_scatter") is on
    assert bool(warned) is (flag and rotated), warned


@pytest.mark.parametrize("flag", [False, True])
def test_flag_without_seq_parallel_warns_and_patches_nothing(monkeypatch, flag):
    """TPU_PREFILL_OPROJ_PER_CHUNK cannot act without TPU_PREFILL_SEQ_PARALLEL:
    the patch entry says so once and installs nothing."""
    from vllm_torchtpu import envs

    warned = []
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL", False)
    monkeypatch.setattr(envs, "TPU_PREFILL_OPROJ_PER_CHUNK", flag)
    monkeypatch.setattr(
        prefill_token_split.logger,
        "warning_once",
        lambda msg, *a, **k: warned.append(msg),
    )
    before = prefill_token_split._UPSTREAM_MODEL_FORWARD
    assert prefill_token_split.maybe_patch_deepseek_v2() is None
    assert prefill_token_split._UPSTREAM_MODEL_FORWARD is before
    assert bool(warned) is flag, warned


def test_small_buckets_keep_todays_forward(upstream):
    for today, split in _run(64):
        torch.testing.assert_close(split, today, rtol=0, atol=0)


def _other_core(x, rank):
    return own(x, (rank + 1) % RANKS)


@pytest.mark.parametrize(
    "broken",
    [dict(take=_other_core), dict(scatter=contiguous)],
    ids=["take", "scatter"],
)
def test_a_broken_split_fails(upstream, monkeypatch, broken):
    monkeypatch.setattr(v2, "_COMBINE_CHUNK_TOKENS", 128)
    results = _run(384, **broken)
    worst = max((split - today).abs().max().item() for today, split in results)
    assert worst > 1e-3


def test_flag_off_keeps_the_stock_rmsnorm():
    """Importing this module at startup (patch_registry) registers no
    out-of-tree RMSNorm while TPU_FUSED_ADD_RMSNORM is off."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "TPU_FUSED_ADD_RMSNORM"}
    probe = (
        "import sys\n"
        "from vllm.model_executor.custom_op import op_registry_oot\n"
        "import vllm_torchtpu.layers.adapter.prefill_token_split\n"
        "assert 'RMSNorm' not in op_registry_oot, op_registry_oot.get('RMSNorm')\n"
        "assert 'vllm_torchtpu.layers.adapter.rmsnorm' not in sys.modules\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_chunked_projection_branch_is_token_chunks_above_one():
    """Guards the assumption behind project_reduce_scatter's range test: a
    step has more than _COMBINE_CHUNK_TOKENS tokens exactly when token_chunks
    returns more than one chunk, for every token count."""
    limit = v2._COMBINE_CHUNK_TOKENS
    for tokens in range(1, 4 * limit + 1):
        assert (v2.token_chunks(tokens) > 1) == (tokens > limit), tokens


class _TracedSplit(prefill_token_split.TokenSplit):
    """TokenSplit for one Dynamo trace on one thread: torch stand-ins for its
    ops, with the ops' row arithmetic (n // ranks) and no Python control flow
    on the token count, as the real ops' fake implementations."""

    def __init__(self, calls):
        self.ranks = RANKS
        self.first_layer = 0
        self.edge = 128
        self.moe_slot = PrequantSlot()
        self.rotated = False
        self.fused_projection = False
        self.chunked_projection = True
        self._calls = calls
        self._own = lambda x, rank: x[: x.shape[0] // RANKS]
        self._gather = lambda x: x.repeat(RANKS, *([1] * (x.dim() - 1)))
        self._scatter = self._whole_scatter
        self._projection_scatter = self._chunked_projection

    def _whole_scatter(self, x):
        self._calls.append("scatter")
        return x[: x.shape[0] // RANKS]

    def _chunked_projection(self, x, w, s):
        self._calls.append("chunked")
        return (x @ w)[: x.shape[0] // RANKS]

    def rank_of(self, layer):
        return 0


def _traced_model(split, calls):
    def norm(x, residual=None):
        if residual is None:
            return x
        return x + residual, x + residual

    o_proj = RowParallel(torch.eye(H, dtype=torch.float32))

    def mla_attn(positions, hidden_states, _scaling, token_split):
        # As the MLA wrapper: every core's rows back in token order, exactly
        # the step's token count of them (the symbolic size itself).
        out = token_split.gather(hidden_states, positions.shape[0])
        return token_split.project_reduce_scatter(out, o_proj)

    layer = SimpleNamespace(
        input_layernorm=norm,
        post_attention_layernorm=norm,
        self_attn=SimpleNamespace(mla_attn=mla_attn),
        mlp=lambda x: x,
    )
    embed = torch.randn(512, H, generator=torch.Generator().manual_seed(2))
    model = SimpleNamespace(
        aux_hidden_state_layers=(),
        layers=[layer],
        norm=norm,
        embed_input_ids=lambda input_ids: embed[input_ids],
    )
    setattr(model, prefill_token_split.TOKEN_SPLIT_ATTR, split)
    return model


def _dynamic_trace(monkeypatch, sizes, attn=None, backend="eager", options=None):
    """Compile _model_forward the way vLLM does (support_torch_compile marks
    input_ids / positions dim 0 dynamic; its wrapper compiles with
    fullgraph=True, dynamic=False, so only the marked dim is symbolic and
    specializing it raises) and call it at each size. Returns the ops each
    call ran and every token_chunks call made while tracing."""
    calls, chunk_reads = [], []
    real_token_chunks = prefill_token_split.token_chunks

    def counted_token_chunks(tokens):
        chunk_reads.append(tokens)
        return real_token_chunks(tokens)

    monkeypatch.setattr(prefill_token_split, "token_chunks", counted_token_chunks)
    monkeypatch.setattr(prefill_token_split.small_all_reduce_op, "retain", lambda t: t)
    monkeypatch.setattr(
        prefill_token_split,
        "_fused_projection_weights",
        lambda projection, x: (projection.weight, None),
    )
    monkeypatch.setattr(
        prefill_token_split,
        "_UPSTREAM_MODEL_FORWARD",
        lambda self, input_ids, positions, intermediate, embeds=None: (
            calls.append("today"),
            self.embed_input_ids(input_ids),
        )[1],
    )
    model = _traced_model(_TracedSplit(calls), calls)
    if attn is not None:
        model.layers[0].self_attn.mla_attn = attn

    def forward(input_ids, positions):
        # One token count for both inputs, as the model's own ops tie them.
        torch._check(input_ids.shape[0] == positions.shape[0])
        return prefill_token_split._model_forward(model, input_ids, positions, None)

    torch._dynamo.reset()
    compiled = torch.compile(
        forward, backend=backend, fullgraph=True, dynamic=False, options=options
    )
    ran = []
    try:
        for tokens in sizes:
            input_ids = torch.arange(tokens) % 512
            positions = torch.arange(tokens)
            torch._dynamo.mark_dynamic(input_ids, 0)
            torch._dynamo.mark_dynamic(positions, 0)
            calls.clear()
            out = compiled(input_ids, positions)
            assert out.shape == (tokens, H)
            ran.append(list(calls))
    finally:
        torch._dynamo.reset()
    return ran, chunk_reads


def test_split_forward_traces_with_a_dynamic_token_dim(monkeypatch):
    """vLLM compiles the model forward with the token dim of input_ids and
    positions marked dynamic. The split forward must keep that dim symbolic:
    a decode bucket (stock forward), a one-chunk split bucket (o_proj, then
    the reduce-scatter) and a several-chunk split bucket (the chunked o_proj
    op) all trace without specializing it (a specialized marked-dynamic dim
    raises ConstraintViolationError), and no token_chunks call reads the
    symbolic size."""
    limit = v2._COMBINE_CHUNK_TOKENS
    ran, chunk_reads = _dynamic_trace(monkeypatch, [64, 256, 2 * limit])
    assert ran == [["today"], ["scatter"], ["chunked"]]
    assert chunk_reads == []


def test_dynamic_trace_catches_a_specialized_token_count(monkeypatch):
    """Positive control: an attention stand-in that branches on token_chunks
    of the symbolic token count (the old o_proj test) fails the same trace."""

    def specializing_attn(positions, hidden_states, _scaling, token_split):
        out = token_split.gather(hidden_states, positions.shape[0])
        if v2.token_chunks(out.shape[0]) > 1:
            return out[: out.shape[0] // RANKS] * 2
        return out[: out.shape[0] // RANKS]

    with pytest.raises(
        Exception, match="ConstraintViolation|specializ|marked as dynamic"
    ):
        _dynamic_trace(monkeypatch, [256], attn=specializing_attn)


def _guard_free_trace_shape_env(monkeypatch, tokens):
    """Trace once at `tokens` with every guard dropped, as vLLM's wrapper does
    (guard_filter_fn=skip_all_guards_unsafe), and return the trace's ShapeEnv,
    which shape_variants reads to decide the buckets this trace may build."""
    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    ran, _ = _dynamic_trace(
        monkeypatch,
        [tokens],
        backend=capture,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    return ran[0], shape_variants.trace_shape_env(graphs[0])


def test_guard_free_traces_split_the_buckets_at_both_branches(monkeypatch):
    """Serving traces once with guards dropped and builds every bucket from
    that graph, except the buckets shape_variants proves the trace's shape
    guards reject; those get their own trace. The split test (tokens > edge)
    and the chunked o_proj test (tokens > _COMBINE_CHUNK_TOKENS) must both
    leave such a guard, so no bucket inherits another bucket's branch."""
    limit = v2._COMBINE_CHUNK_TOKENS
    expect = {
        64: (["today"], {64}, {256, limit, 2 * limit}),
        256: (["scatter"], {256, limit}, {64, 2 * limit}),
        2 * limit: (["chunked"], {2 * limit}, {64, 256, limit}),
    }
    for tokens, (path, accepted, refused) in expect.items():
        ran, shape_env = _guard_free_trace_shape_env(monkeypatch, tokens)
        assert ran == path, (tokens, ran)
        assert shape_env is not None
        for size in accepted:
            assert shape_variants.unsupported_reason(shape_env, size) is None, (
                tokens,
                size,
            )
        for size in refused:
            assert shape_variants.unsupported_reason(shape_env, size), (tokens, size)


# -------------------------------------------- o_proj weights; the torch op on TPU


def _bits(x):
    return np.asarray(x).view(np.uint16 if x.dtype == jnp.bfloat16 else np.uint32)


def _tpu_devices(n):
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < n:
        pytest.skip(f"requires {n} TPU cores")
    return devices[:n]


def _projection_operands(tokens, k=2048, n=6144, seed=0):
    """bf16 rows with per-row scales over four decades, integer fp8 weights
    and per-channel scales: one o_proj on one core."""
    rng = np.random.default_rng(seed + tokens)
    rows = rng.standard_normal((tokens, k)) * rng.uniform(0.01, 30.0, (tokens, 1))
    x = jnp.asarray(rows, jnp.bfloat16)
    w_q = jnp.asarray(rng.integers(-4, 5, (k, n)), jnp.float8_e4m3fn)
    w_s = jnp.asarray(rng.uniform(0.01, 0.03, (n,)), jnp.float32)
    return x, w_q, w_s


def _fp8_row_parallel(k=256, n=128):
    """A minimal o_proj as `is_xla_fp8_projection` reads it: the TPU fp8
    linear method, a per-channel fp8 weight in (k, n) layout, no bias."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    layer = torch.nn.Module()
    layer.quant_method = object.__new__(VllmFp8LinearMethodTPU)
    layer.weight = torch.nn.Parameter(
        torch.zeros(k, n, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(torch.ones(n), requires_grad=False)
    layer.bias = None
    return layer


def test_projection_weights_only_for_an_xla_fp8_projection():
    """`_fused_projection_weights` gives (weight, scale) for an XLA
    per-channel fp8 o_proj on bf16 rows, and None when the projection runs a
    Pallas weight copy, has a bias, or the rows are not bf16 [T, k]: the
    chunked o_proj then keeps today's path."""
    from vllm_torchtpu.layers.adapter.linear_common import FP8_PALLAS_WEIGHT

    x = torch.zeros(64, 256, dtype=torch.bfloat16)
    layer = _fp8_row_parallel()
    weights = prefill_token_split._fused_projection_weights(layer, x)
    assert weights is not None
    assert weights[0] is layer.weight and weights[1] is layer.weight_scale
    assert prefill_token_split._fused_projection_weights(layer, x.float()) is None
    setattr(layer, FP8_PALLAS_WEIGHT, torch.zeros(1))
    assert prefill_token_split._fused_projection_weights(layer, x) is None
    layer = _fp8_row_parallel()
    layer.bias = torch.nn.Parameter(torch.zeros(128), requires_grad=False)
    assert prefill_token_split._fused_projection_weights(layer, x) is None


@pytest.mark.tpu_test
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("tokens", [2048, 4096])
def test_projection_scatter_op_through_the_torch_bridge_on_tpu(tokens, compiled):
    """The torch op `_projection_scatter_op` (the `pallas.jax_op` registration
    and its fake shape) on one TPU core, eager and under torch.compile (eager
    backend, so Dynamo checks the fake shape and nothing else lowers it), at
    one (2048) and two (4096) combine chunks: bit for bit the whole-step
    projection (`xla_quantized_matmul`) on the same core, which is what one
    core's reduce-scatter leaves. MXU accumulation, not CPU's."""
    mesh = Mesh(np.asarray(_tpu_devices(1)), ("d",))
    x, w_q, w_s = _projection_operands(tokens)
    want = np.asarray(jax.jit(xla_quantized_matmul)(x, w_q, w_s))

    def to_tpu(a, dtype, view):
        return torch.from_numpy(np.asarray(a).view(view)).view(dtype).to("tpu")

    op = prefill_token_split._projection_scatter_op(mesh)
    run = op
    if compiled:
        torch._dynamo.reset()
        run = torch.compile(
            lambda a, b, c: op(a, b, c), backend="eager", fullgraph=True, dynamic=False
        )
    got = run(
        to_tpu(x, torch.bfloat16, np.int16),
        to_tpu(w_q, torch.float8_e4m3fn, np.uint8),
        to_tpu(w_s, torch.float32, np.float32),
    ).cpu()
    assert tuple(got.shape) == want.shape
    np.testing.assert_array_equal(
        got.view(torch.int16).numpy().view(np.uint16), _bits(want)
    )
    assert np.abs(want.astype(np.float32)).max() > 0
